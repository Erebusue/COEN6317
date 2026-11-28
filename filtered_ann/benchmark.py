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
from typing import Protocol

import faiss
import numpy as np
import scipy
from threadpoolctl import threadpool_info

from .datasets import Dataset
from .index import IVFIndex, SearchResult
from .planner import Observation, fit_global, fit_local
from .workload import SELECTIVITY_TARGETS, QueryCase, build_workload


METHODS = ("pre_exact", "ivf_post", "global_adaptive", "local_adaptive")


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

    def __post_init__(self) -> None:
        for name in ("nlists", "nprobes"):
            values = getattr(self, name)
            if not values or min(values) < 1 or len(set(values)) != len(values):
                raise ValueError(f"{name} must contain distinct positive integers")
        for name in ("k", "overfetch", "histogram_bins", "repetitions"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.target_recall <= 1:
            raise ValueError("target_recall must be in [0, 1]")
        if min(self.nprobes) > min(self.nlists):
            raise ValueError("each nlist must have at least one nprobe <= nlist")
        if self.train_size is not None and self.train_size < max(self.nlists):
            raise ValueError("train_size must be at least the largest nlist")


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

    def observation(self, *, use_local: bool) -> Observation:
        if self.post_recall is None:
            raise ValueError("planner calibration requires nonempty ground truth")
        planning_ns = self.global_estimate_ns
        post_ns = self.ivf_post_ns
        if use_local:
            planning_ns += self.probe_ns + self.local_estimate_ns
            post_ns = self.post_scan_ns
        return Observation(
            self.estimated_global_selectivity,
            self.estimated_local_selectivity,
            self.expected_local_matches,
            self.pre_exact_ns + planning_ns,
            post_ns + planning_ns,
            self.post_recall,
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
    p95_latency_ms: float
    mean_planning_ms: float
    mean_distance_evaluations: float
    mean_centroid_evaluations: float
    post_filter_fraction: float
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


class _Policy(Protocol):
    def choose(
        self,
        global_selectivity: float,
        local_selectivity: float = 0.0,
        expected_local_matches: float = 0.0,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class _TimedResult:
    result: SearchResult
    path: str
    latency_ns: int
    planning_ns: int
    centroid_evaluations: int


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    raise TypeError(f"Cannot write {type(value).__name__} as JSON")


def _predicate_json(case: QueryCase) -> str:
    terms = [dict(type=type(term).__name__, **asdict(term)) for term in case.predicate]
    return json.dumps(terms, default=_json_value, allow_nan=False)


def _recall(truth: SearchResult, answer: SearchResult) -> float | None:
    if truth.ids.size == 0:
        return None
    retrieved = np.intersect1d(truth.ids, answer.ids, assume_unique=True)
    return retrieved.size / truth.ids.size


def _local_features(index: IVFIndex, case: QueryCase, lists: np.ndarray) -> tuple[float, float]:
    selectivity = index.stats.estimate_local(case.predicate, lists)
    return selectivity, selectivity * int(index.list_sizes[lists].sum())


def _validate(index: IVFIndex, case: QueryCase, result: SearchResult, k: int) -> None:
    ids = result.ids
    if ids.size > k or np.unique(ids).size != ids.size:
        raise RuntimeError(f"query {case.query_index} returned too many or duplicate IDs")
    if ids.size and (ids.min() < 0 or ids.max() >= index.attributes.size):
        raise RuntimeError(f"query {case.query_index} returned an out-of-bounds ID")
    if not index.attributes.match(case.predicate, ids).all():
        raise RuntimeError(f"query {case.query_index} returned IDs that failed the predicate")


def _validate_truth(index: IVFIndex, case: QueryCase, result: SearchResult, k: int) -> None:
    matches = round(case.actual_selectivity * index.size)
    if result.distance_evaluations != matches or result.ids.size != min(k, matches):
        raise RuntimeError(f"query {case.query_index} exact search disagrees with the workload count")


def _calibrate_query(
    dataset_name: str, index: IVFIndex, case: QueryCase, nprobe: int, config: BenchmarkConfig
) -> CalibrationMeasurement:
    global_times, probe_times, local_times = [], [], []
    pre_times, post_times, scan_times = [], [], []
    for repetition in range(config.repetitions):
        started = perf_counter_ns()
        global_estimate = index.stats.estimate_global(case.predicate)
        global_times.append(perf_counter_ns() - started)

        started = perf_counter_ns()
        lists = index.probe(case.vector, nprobe)
        probe_times.append(perf_counter_ns() - started)

        started = perf_counter_ns()
        local_estimate, expected_matches = _local_features(index, case, lists)
        local_times.append(perf_counter_ns() - started)

        order = ("pre_exact", "ivf_post", "post_with_probes")
        offset = (case.query_index + repetition) % len(order)
        order = order[offset:] + order[:offset]
        for path in order:
            started = perf_counter_ns()
            if path == "pre_exact":
                pre = index.pre_filter(case.vector, case.predicate, config.k)
                pre_times.append(perf_counter_ns() - started)
            elif path == "ivf_post":
                post = index.post_filter(
                    case.vector, case.predicate, config.k, nprobe, overfetch=config.overfetch,
                )
                post_times.append(perf_counter_ns() - started)
            else:
                post_with_probes = index.post_filter(
                    case.vector, case.predicate, config.k, nprobe,
                    overfetch=config.overfetch, lists=lists,
                )
                scan_times.append(perf_counter_ns() - started)

    _validate(index, case, pre, config.k)
    _validate_truth(index, case, pre, config.k)
    _validate(index, case, post, config.k)
    if not np.array_equal(post.ids, post_with_probes.ids):
        raise RuntimeError(f"query {case.query_index} precomputed probes changed IVF results")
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
        expected_local_matches=expected_matches,
        global_estimate_ns=int(np.median(global_times)),
        probe_ns=int(np.median(probe_times)),
        local_estimate_ns=int(np.median(local_times)),
        pre_exact_ns=int(np.median(pre_times)),
        ivf_post_ns=int(np.median(post_times)),
        post_scan_ns=int(np.median(scan_times)),
        post_recall=_recall(pre, post),
    )


def _measure_trial(
    index: IVFIndex,
    case: QueryCase,
    nprobe: int,
    config: BenchmarkConfig,
    method: str,
    global_policy: _Policy,
    local_policy: _Policy,
) -> _TimedResult:
    lists = None
    planning_ns = 0
    started = perf_counter_ns()
    if method == "global_adaptive":
        global_estimate = index.stats.estimate_global(case.predicate)
        path = global_policy.choose(global_estimate)
        planning_ns = perf_counter_ns() - started
    elif method == "local_adaptive":
        lists = index.probe(case.vector, nprobe)
        global_estimate = index.stats.estimate_global(case.predicate)
        local_estimate, expected_matches = _local_features(index, case, lists)
        path = local_policy.choose(global_estimate, local_estimate, expected_matches)
        planning_ns = perf_counter_ns() - started
    else:
        path = method

    if path == "pre_exact":
        result = index.pre_filter(case.vector, case.predicate, config.k)
    else:
        result = index.post_filter(
            case.vector, case.predicate, config.k, nprobe,
            overfetch=config.overfetch, lists=lists,
        )
    elapsed = perf_counter_ns() - started
    centroid_evaluations = index.nlist if path == "ivf_post" or lists is not None else 0
    return _TimedResult(result, path, elapsed, planning_ns, centroid_evaluations)


def _evaluate_query(
    dataset_name: str,
    index: IVFIndex,
    case: QueryCase,
    nprobe: int,
    config: BenchmarkConfig,
    global_policy: _Policy,
    local_policy: _Policy,
    rng: np.random.Generator,
) -> list[QueryTrial]:
    trials = []
    for _ in range(config.repetitions):
        # Interleave methods so they share warm-cache and cold-cache positions.
        order = rng.permutation(len(METHODS))
        trials.append({
            METHODS[position]: _measure_trial(
                index, case, nprobe, config, METHODS[position], global_policy, local_policy,
            )
            for position in order
        })

    lists = index.probe(case.vector, nprobe)
    global_estimate = index.stats.estimate_global(case.predicate)
    local_estimate, expected_matches = _local_features(index, case, lists)
    probed_rows = index.rows_for_lists(lists)
    local_matches = int(index.attributes.match(case.predicate, probed_rows).sum())
    local_actual = local_matches / probed_rows.size if probed_rows.size else 0.0
    predicate_json = _predicate_json(case)

    rows = []
    for repetition, methods in enumerate(trials):
        truth = methods["pre_exact"].result
        _validate_truth(index, case, truth, config.k)
        for method in METHODS:
            timed = methods[method]
            _validate(index, case, timed.result, config.k)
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
            p50_latency_ms=float(np.median(latencies)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            mean_planning_ms=float(np.mean([row.planning_ms for row in rows])),
            mean_distance_evaluations=float(np.mean([row.distance_evaluations for row in rows])),
            mean_centroid_evaluations=float(np.mean([row.centroid_evaluations for row in rows])),
            post_filter_fraction=float(np.mean([row.chosen_path == "ivf_post" for row in rows])),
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


def run_benchmark(dataset: Dataset, config: BenchmarkConfig) -> BenchmarkResult:
    """Calibrate on validation queries and time competing methods on the same held-out queries."""
    if max(config.nlists) > len(dataset.vectors):
        raise ValueError("the largest nlist exceeds the number of base vectors")
    if config.train_size is not None and config.train_size > len(dataset.vectors):
        raise ValueError("train_size exceeds the number of base vectors")
    workload = build_workload(
        dataset, seed=config.seed, validation_fraction=config.validation_fraction,
        targets=config.selectivity_targets, queries_per_case=config.queries_per_case,
    )
    if not workload.validation or not workload.test:
        raise ValueError("need at least one feasible query in each of the validation and test splits")
    validation_ids = {case.query_index for case in workload.validation}
    test_ids = {case.query_index for case in workload.test}
    if not validation_ids.isdisjoint(test_ids):
        raise RuntimeError("validation and test queries overlap")

    queries, builds, calibration, policies = [], [], [], []
    rng = np.random.default_rng(config.seed)
    for nlist in config.nlists:
        started = perf_counter_ns()
        index = IVFIndex(
            dataset.vectors, dataset.attributes, nlist=nlist, bins=config.histogram_bins,
            metric=dataset.metric, seed=config.seed, training_size=config.train_size,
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
            eligible = [row for row in measurements if row.post_recall is not None]
            if not eligible:
                raise ValueError("validation queries have no feasible neighbors for planner calibration")
            global_policy = fit_global(
                [row.observation(use_local=False) for row in eligible], config.target_recall,
            )
            local_policy = fit_local(
                [row.observation(use_local=True) for row in eligible], config.target_recall, k=config.k,
            )
            policies.append({
                "dataset": dataset.name, "nlist": nlist, "nprobe": nprobe,
                "validation_cases": len(measurements), "calibration_cases": len(eligible),
                "global_adaptive": asdict(global_policy), "local_adaptive": asdict(local_policy),
            })
            for case in workload.test:
                queries.extend(_evaluate_query(
                    dataset.name, index, case, nprobe, config, global_policy, local_policy, rng,
                ))
        del index

    metadata = {
        "dataset": dataset.name,
        "metric": dataset.metric,
        "provenance": dataset.provenance,
        "vectors": len(dataset.vectors),
        "dimension": dataset.vectors.shape[1],
        "available_query_vectors": len(dataset.queries),
        "validation_query_vectors": len(validation_ids),
        "test_query_vectors": len(test_ids),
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
