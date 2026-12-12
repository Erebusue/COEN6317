"""Reproducible calibration and held-out filtered-ANN benchmarks."""

from __future__ import annotations

import csv
import json
import os
import platform
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from time import perf_counter_ns

import faiss
import numpy as np
import scipy
from threadpoolctl import threadpool_info

from . import value_errors
from .datasets import Dataset
from .index import IVFIndex, SearchResult
from .planner import GlobalPolicy, Observation, StagedPolicy, fit_global, fit_staged
from .workload import SELECTIVITY_TARGETS, QueryCase, build_workload


METHODS = ("pre_exact", "ivf_post", "global_adaptive", "staged")


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    nlists: tuple[int, ...] = (32, 64)
    nprobes: tuple[int, ...] = (4, 8, 16)
    k: int = 10
    overfetch: int = 10
    target_recall: float = 0.9
    histogram_bins: int = 32
    seed: int = 0
    train_size: int | None = None
    repetitions: int = 1
    validation_fraction: float = 0.5
    selectivity_targets: tuple[float, ...] = SELECTIVITY_TARGETS
    queries_per_case: int | None = None
    staged_recall_floor: float = 0.92

    def __post_init__(self) -> None:
        value_errors.validate_benchmark_config(self)


def run_benchmark(dataset: Dataset, config: BenchmarkConfig) -> BenchmarkResult:
    """Calibrate on validation queries and time competing methods on the same held-out queries."""
    value_errors.validate_benchmark_size(dataset, config)
    workload = build_workload(
        dataset, seed=config.seed, validation_fraction=config.validation_fraction,
        targets=config.selectivity_targets, queries_per_case=config.queries_per_case,
    )
    validation_query_count, test_query_count = value_errors.validate_benchmark_splits(workload)

    queries, builds, calibration, policies = [], [], [], []
    rng = np.random.default_rng(config.seed)
    for nlist in config.nlists:
        started = perf_counter_ns()
        index = IVFIndex(
            dataset.vectors, dataset.attributes, nlist=nlist, bins=config.histogram_bins,
            seed=config.seed, training_size=config.train_size,
        )
        build_ms = (perf_counter_ns() - started) / 1e6
        builds.append(IndexBuild(
            dataset=dataset.name,
            nlist=nlist,
            build_ms=build_ms,
            statistics_build_ms=index.stats_build_seconds * 1000,
            vector_bytes=index.vector_bytes,
            metadata_bytes=index.attributes.memory_bytes,
            ivf_structure_bytes=index.structure_bytes,
            statistics_bytes=index.stats.memory_bytes,
            retained_bytes=index.memory_bytes,
        ))
        for nprobe in config.nprobes:
            if nprobe > nlist:
                continue
            # Exercise each primitive before recording calibration timings.
            _calibrate_query(dataset.name, index, workload.validation[0], nprobe, config)
            measurements = [
                _calibrate_query(dataset.name, index, case, nprobe, config)
                for case in workload.validation
            ]
            calibration.extend(measurements)
            eligible = value_errors.eligible_calibration_rows(measurements)
            observations = [row.observation() for row in eligible]
            global_policy = fit_global(observations, config.target_recall)
            staged_policy = fit_staged(
                observations, max(config.target_recall, config.staged_recall_floor), config.k,
            )
            policies.append({
                "dataset": dataset.name, "nlist": nlist, "nprobe": nprobe,
                "validation_cases": len(measurements), "calibration_cases": len(eligible),
                "global_adaptive": asdict(global_policy), "staged": asdict(staged_policy),
            })
            for case in workload.test:
                queries.extend(_evaluate_query(
                    dataset.name, index, case, nprobe, config, global_policy, staged_policy, rng,
                ))
        del index

    metadata = {
        "dataset": dataset.name,
        "metric": "cosine",
        "index_backend": "faiss.IndexIVFFlat",
        "local_planner": "staged",
        "provenance": dataset.provenance,
        "vectors": len(dataset.vectors),
        "dimension": dataset.vectors.shape[1],
        "available_query_vectors": len(dataset.queries),
        "validation_query_vectors": validation_query_count,
        "test_query_vectors": test_query_count,
        "validation_cases": len(workload.validation),
        "test_cases": len(workload.test),
        "configuration": asdict(config),
        "strata": [asdict(stratum) for stratum in workload.strata],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "faiss": faiss.__version__,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "faiss_threads": faiss.omp_get_max_threads(),
        "threadpools": [
            {key: value for key, value in pool.items() if key != "filepath"}
            for pool in threadpool_info()
        ],
        "thread_environment": {
            key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    return BenchmarkResult(
        queries=queries,
        summary=_summarize(queries),
        builds=builds,
        calibration=calibration,
        policies=policies,
        metadata=metadata,
    )


def _calibrate_query(
    dataset_name: str, index: IVFIndex, case: QueryCase, nprobe: int, config: BenchmarkConfig
) -> CalibrationMeasurement:
    global_times, probe_times, local_times = [], [], []
    search_times = defaultdict(list)
    results = {}
    for repetition in range(config.repetitions):
        started = perf_counter_ns()
        global_estimate = index.stats.estimate_global(case.predicate)
        global_times.append(perf_counter_ns() - started)

        started = perf_counter_ns()
        lists = index.probe(case.vector, nprobe)
        probe_times.append(perf_counter_ns() - started)

        started = perf_counter_ns()
        local_estimate = index.stats.estimate_local(case.predicate, lists)
        local_times.append(perf_counter_ns() - started)

        order = ("pre_exact", "ivf_post", "post_with_probes")
        offset = (case.query_index + repetition) % len(order)
        order = order[offset:] + order[:offset]
        for path in order:
            selected_lists = lists if path == "post_with_probes" else None
            started = perf_counter_ns()
            if path == "pre_exact":
                result = index.pre_filter(case.vector, case.predicate, config.k)
            else:
                result = index.post_filter(
                    case.vector, case.predicate, config.k, nprobe,
                    overfetch=config.overfetch, lists=selected_lists,
                )
            elapsed = perf_counter_ns() - started
            search_times[path].append(elapsed)
            results[path] = result

    pre, post = results["pre_exact"], results["ivf_post"]
    value_errors.validate_calibration_results(
        index, case, pre, post, results["post_with_probes"], config.k,
    )
    return CalibrationMeasurement(
        dataset=dataset_name,
        nlist=index.nlist,
        nprobe=nprobe,
        query_index=case.query_index,
        predicate_kind=case.kind,
        predicate=_predicate_json(case),
        target_selectivity=case.target_selectivity,
        actual_global_selectivity=case.actual_selectivity,
        estimated_global_selectivity=global_estimate,
        estimated_local_selectivity=local_estimate,
        expected_local_matches=local_estimate * int(index.list_sizes[lists].sum()),
        global_estimate_ns=int(np.median(global_times)),
        probe_ns=int(np.median(probe_times)),
        local_estimate_ns=int(np.median(local_times)),
        pre_exact_ns=int(np.median(search_times["pre_exact"])),
        ivf_post_ns=int(np.median(search_times["ivf_post"])),
        post_scan_ns=int(np.median(search_times["post_with_probes"])),
        post_recall=_recall(pre, post),
    )


def _evaluate_query(
    dataset_name: str,
    index: IVFIndex,
    case: QueryCase,
    nprobe: int,
    config: BenchmarkConfig,
    global_policy: GlobalPolicy,
    staged_policy: StagedPolicy,
    rng: np.random.Generator,
) -> list[QueryTrial]:
    trials = []
    for _ in range(config.repetitions):
        # Interleave methods so they share warm-cache and cold-cache positions.
        order = rng.permutation(len(METHODS))
        trials.append({
            METHODS[position]: _measure_trial(
                index, case, nprobe, config, METHODS[position], global_policy, staged_policy,
            )
            for position in order
        })

    # Measure estimator accuracy for reporting after the timed searches.
    lists = index.probe(case.vector, nprobe)
    global_estimate = index.stats.estimate_global(case.predicate)
    local_estimate, expected_matches = _local_features(index, case, lists)
    probed_rows = index.rows_for_lists(lists)
    local_matches = int(index.attributes.match(case.predicate, probed_rows).sum())
    local_actual = local_matches / probed_rows.size if probed_rows.size else 0.0
    predicate_json = _predicate_json(case)

    rows = []
    for repetition, methods in enumerate(trials):
        truth = value_errors.validate_test_results(index, case, methods, METHODS, config.k)
        for method in METHODS:
            timed = methods[method]
            rows.append(QueryTrial(
                dataset=dataset_name,
                nlist=index.nlist,
                nprobe=nprobe,
                query_index=case.query_index,
                predicate_kind=case.kind,
                predicate=predicate_json,
                target_selectivity=case.target_selectivity,
                actual_global_selectivity=case.actual_selectivity,
                estimated_global_selectivity=global_estimate,
                actual_local_selectivity=local_actual,
                estimated_local_selectivity=local_estimate,
                expected_local_matches=expected_matches,
                probed_vectors=int(probed_rows.size),
                local_matches=local_matches,
                method=method,
                chosen_path=timed.path,
                used_local_estimate=timed.used_local_estimate,
                repetition=repetition,
                latency_ms=timed.latency_ns / 1e6,
                planning_ms=timed.planning_ns / 1e6,
                distance_evaluations=timed.result.distance_evaluations,
                centroid_evaluations=timed.centroid_evaluations,
                returned=timed.result.ids.size,
                ground_truth_size=truth.ids.size,
                filtered_recall=_recall(truth, timed.result),
            ))
    return rows


def _measure_trial(
    index: IVFIndex,
    case: QueryCase,
    nprobe: int,
    config: BenchmarkConfig,
    method: str,
    global_policy: GlobalPolicy,
    staged_policy: StagedPolicy,
) -> _TimedResult:
    lists = None
    planning_ns = 0
    path = method
    started = perf_counter_ns()
    if method == "global_adaptive":
        global_estimate = index.stats.estimate_global(case.predicate)
        path = global_policy.choose(global_estimate)
        planning_ns = perf_counter_ns() - started
    elif method == "staged":
        path = "pre_exact"
        if staged_policy.lower_global_threshold is not None:
            global_estimate = index.stats.estimate_global(case.predicate)
            path = staged_policy.choose_global(global_estimate)
            if path is None:
                lists = index.probe(case.vector, nprobe)
                local_estimate, expected_matches = _local_features(index, case, lists)
                path = staged_policy.choose_local(local_estimate, expected_matches)
        planning_ns = perf_counter_ns() - started

    if path == "pre_exact":
        result = index.pre_filter(case.vector, case.predicate, config.k)
    else:
        result = index.post_filter(
            case.vector, case.predicate, config.k, nprobe,
            overfetch=config.overfetch, lists=lists,
        )
    elapsed = perf_counter_ns() - started
    centroid_evaluations = index.nlist if path == "ivf_post" or lists is not None else 0
    return _TimedResult(result, path, elapsed, planning_ns, centroid_evaluations, lists is not None)


def _local_features(index: IVFIndex, case: QueryCase, lists: np.ndarray) -> tuple[float, float]:
    selectivity = index.stats.estimate_local(case.predicate, lists)
    return selectivity, selectivity * int(index.list_sizes[lists].sum())


def _recall(truth: SearchResult, answer: SearchResult) -> float | None:
    if truth.ids.size == 0:
        return None
    retrieved = np.intersect1d(truth.ids, answer.ids, assume_unique=True)
    return retrieved.size / truth.ids.size


# Benchmark records and reporting


@dataclass(frozen=True, slots=True)
class IndexBuild:
    dataset: str
    nlist: int
    build_ms: float
    statistics_build_ms: float
    vector_bytes: int
    metadata_bytes: int
    ivf_structure_bytes: int
    statistics_bytes: int
    retained_bytes: int


@dataclass(frozen=True, slots=True)
class CalibrationMeasurement:
    dataset: str
    nlist: int
    nprobe: int
    query_index: int
    predicate_kind: str
    predicate: str
    target_selectivity: float
    actual_global_selectivity: float
    estimated_global_selectivity: float
    estimated_local_selectivity: float
    expected_local_matches: float
    global_estimate_ns: int
    probe_ns: int
    local_estimate_ns: int
    pre_exact_ns: int
    ivf_post_ns: int
    post_scan_ns: int
    post_recall: float | None

    def observation(self) -> Observation:
        value_errors.validate_calibration_truth(self.post_recall)
        return Observation(
            global_selectivity=self.estimated_global_selectivity,
            local_selectivity=self.estimated_local_selectivity,
            post_recall=self.post_recall,
            expected_local_matches=self.expected_local_matches,
            pre_exact_ns=self.pre_exact_ns,
            ivf_post_ns=self.ivf_post_ns,
            post_scan_ns=self.post_scan_ns,
            global_estimate_ns=self.global_estimate_ns,
            probe_ns=self.probe_ns,
            local_estimate_ns=self.local_estimate_ns,
        )


@dataclass(frozen=True, slots=True)
class QueryTrial:
    dataset: str
    nlist: int
    nprobe: int
    query_index: int
    predicate_kind: str
    predicate: str
    target_selectivity: float
    actual_global_selectivity: float
    estimated_global_selectivity: float
    actual_local_selectivity: float
    estimated_local_selectivity: float
    expected_local_matches: float
    probed_vectors: int
    local_matches: int
    method: str
    chosen_path: str
    used_local_estimate: bool
    repetition: int
    latency_ms: float
    planning_ms: float
    distance_evaluations: int
    centroid_evaluations: int
    returned: int
    ground_truth_size: int
    filtered_recall: float | None


@dataclass(frozen=True, slots=True)
class Summary:
    dataset: str
    nlist: int
    nprobe: int
    method: str
    predicate_kind: str
    target_selectivity: float | None
    queries: int
    trials: int
    empty_ground_truth_trials: int
    mean_filtered_recall: float | None
    mean_latency_ms: float
    p50_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    mean_planning_ms: float
    mean_distance_evaluations: float
    mean_centroid_evaluations: float
    post_filter_fraction: float
    local_estimate_fraction: float
    result_shortfall_fraction: float
    mean_actual_global_selectivity: float
    mean_actual_local_selectivity: float
    mean_global_estimation_error: float
    mean_local_estimation_error: float


@dataclass(slots=True)
class BenchmarkResult:
    queries: list[QueryTrial]
    summary: list[Summary]
    builds: list[IndexBuild]
    calibration: list[CalibrationMeasurement]
    policies: list[dict]
    metadata: dict

    def write(self, output_dir: str | Path) -> None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for filename, row_type, rows in (
            ("query_trials.csv", QueryTrial, self.queries),
            ("summary.csv", Summary, self.summary),
            ("builds.csv", IndexBuild, self.builds),
            ("calibration.csv", CalibrationMeasurement, self.calibration),
        ):
            with (directory / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                columns = [field.name for field in fields(row_type)]
                writer.writerow(columns)
                writer.writerows([getattr(row, name) for name in columns] for row in rows)
        for filename, data in (("policies.json", self.policies), ("metadata.json", self.metadata)):
            serialized = json.dumps(data, indent=2, default=_json_value, allow_nan=False)
            (directory / filename).write_text(serialized + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class _TimedResult:
    result: SearchResult
    path: str
    latency_ns: int
    planning_ns: int
    centroid_evaluations: int
    used_local_estimate: bool


def _summarize(trials: list[QueryTrial]) -> list[Summary]:
    grouped = defaultdict(list)
    for trial in trials:
        configuration = (trial.dataset, trial.nlist, trial.nprobe, trial.method)
        grouped[(*configuration, "all", None)].append(trial)
        grouped[(*configuration, trial.predicate_kind, trial.target_selectivity)].append(trial)
        grouped[(*configuration, "all", trial.target_selectivity)].append(trial)

    summary = []
    for group, rows in grouped.items():
        dataset, nlist, nprobe, method, predicate_kind, target_selectivity = group
        recalls = [row.filtered_recall for row in rows if row.filtered_recall is not None]
        latencies = [row.latency_ms for row in rows]
        p50, p90, p95 = np.percentile(latencies, (50, 90, 95))
        summary.append(Summary(
            dataset=dataset,
            nlist=nlist,
            nprobe=nprobe,
            method=method,
            predicate_kind=predicate_kind,
            target_selectivity=target_selectivity,
            queries=len({(row.query_index, row.predicate) for row in rows}),
            trials=len(rows),
            empty_ground_truth_trials=len(rows) - len(recalls),
            mean_filtered_recall=float(np.mean(recalls)) if recalls else None,
            mean_latency_ms=float(np.mean(latencies)),
            p50_latency_ms=float(p50),
            p90_latency_ms=float(p90),
            p95_latency_ms=float(p95),
            mean_planning_ms=float(np.mean([row.planning_ms for row in rows])),
            mean_distance_evaluations=float(np.mean([row.distance_evaluations for row in rows])),
            mean_centroid_evaluations=float(np.mean([row.centroid_evaluations for row in rows])),
            post_filter_fraction=float(np.mean([row.chosen_path == "ivf_post" for row in rows])),
            local_estimate_fraction=float(np.mean([row.used_local_estimate for row in rows])),
            result_shortfall_fraction=float(np.mean([row.returned < row.ground_truth_size for row in rows])),
            mean_actual_global_selectivity=float(np.mean([row.actual_global_selectivity for row in rows])),
            mean_actual_local_selectivity=float(np.mean([row.actual_local_selectivity for row in rows])),
            mean_global_estimation_error=float(np.mean([
                abs(row.actual_global_selectivity - row.estimated_global_selectivity) for row in rows
            ])),
            mean_local_estimation_error=float(np.mean([
                abs(row.actual_local_selectivity - row.estimated_local_selectivity) for row in rows
            ])),
        ))
    return summary


def _predicate_json(case: QueryCase) -> str:
    terms = [dict(type=type(term).__name__, **asdict(term)) for term in case.predicate]
    return json.dumps(terms, default=_json_value, allow_nan=False)


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    value_errors.unsupported_json_value(value)
