"""Construct filtered query workloads from held-out vectors and observed metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .attributes import Attributes, Equality, Predicate, Range

if TYPE_CHECKING:
    from .datasets import Dataset


SELECTIVITY_TARGETS = (0.5, 0.1, 0.01, 0.001, 0.0001)
SELECTIVITY_TOLERANCE = 2.0
MAX_PREDICATES = 16
MAX_COMPOUND_LABELS = 8


@dataclass(frozen=True)
class QueryCase:
    query_index: int
    vector: np.ndarray
    predicate: Predicate
    target_selectivity: float
    actual_selectivity: float
    kind: str


@dataclass(frozen=True)
class WorkloadStratum:
    kind: str
    target_selectivity: float
    nearest_selectivity: float | None
    min_selectivity: float | None
    max_selectivity: float | None
    predicate_count: int
    validation_queries: int
    test_queries: int


@dataclass(frozen=True)
class Workload:
    validation: tuple[QueryCase, ...]
    test: tuple[QueryCase, ...]
    strata: tuple[WorkloadStratum, ...]


@dataclass(frozen=True)
class _Filter:
    predicate: Predicate
    count: int


@dataclass(frozen=True)
class _Labels:
    field: str
    values: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class _Values:
    field: str
    values: np.ndarray
    prefix: np.ndarray

    @classmethod
    def from_values(cls, field: str, values: np.ndarray) -> _Values:
        unique, counts = np.unique(values[np.isfinite(values)], return_counts=True)
        return cls(field, unique, np.r_[0, counts.cumsum(dtype=np.int64)])

    def windows(
        self, target_count: float, *, compound: tuple[_Values, int] | None = None
    ) -> list[_Filter]:
        if not self.values.size:
            return []

        # For a fixed lower endpoint, the closest count lies on one side or
        # the other of the target in cumulative-count order. Include ties whole.
        start = np.arange(self.values.size)
        end_upper = np.searchsorted(self.prefix, self.prefix[:-1] + target_count)
        starts = np.repeat(start, 2)
        ends = np.column_stack((end_upper - 1, end_upper)).ravel()
        ends = np.clip(ends, starts + 1, self.values.size)
        counts = self.prefix[ends] - self.prefix[starts]
        endpoints = self.values
        lows, highs = starts, ends - 1
        if compound is not None:
            # Expand an interval by one global value when it includes only
            # rows from the selected label and the adjacent value has no label match.
            global_values, label_count = compound
            endpoints = global_values.values
            positions = np.searchsorted(endpoints, self.values)
            global_lows, global_highs = positions[lows], positions[highs]
            global_counts = global_values.prefix[global_highs + 1] - global_values.prefix[global_lows]
            needs_expansion = counts == global_counts
            left_limits = np.r_[0, positions[:-1] + 1][lows]
            right_limits = np.r_[positions[1:], endpoints.size][highs] - 1
            expand_left = needs_expansion & (global_lows > left_limits)
            expand_right = needs_expansion & ~expand_left & (global_highs < right_limits)
            effective = (counts < label_count) & (~needs_expansion | expand_left | expand_right)
            lows = (global_lows - expand_left)[effective]
            highs = (global_highs + expand_right)[effective]
            counts = counts[effective]

        options = []
        for position in _representatives(counts, target_count):
            low = endpoints[lows[position]].item()
            high = endpoints[highs[position]].item()
            options.append(_Filter((Range(self.field, low, high),), int(counts[position])))
        return list(dict.fromkeys(options))


def _representatives(counts: np.ndarray, target_count: float) -> np.ndarray:
    """Sample tied nearest counts in source order to keep interval endpoints diverse."""
    positive = np.flatnonzero(counts > 0)
    if not positive.size:
        return positive
    errors = np.abs(np.log(counts[positive] / target_count))
    closest = positive[np.isclose(errors, errors.min(), atol=1e-12, rtol=0)]
    if closest.size <= MAX_PREDICATES:
        return closest
    return closest[np.linspace(0, closest.size - 1, MAX_PREDICATES, dtype=np.int64)]


def _label_columns(attributes: Attributes) -> list[_Labels]:
    columns = []
    for field, column in sorted(attributes.categorical.items()):
        values, counts = np.unique(column, return_counts=True)
        columns.append(_Labels(field, values, counts))
    for field, column in sorted(attributes.multilabel.items()):
        columns.append(_Labels(field, column.labels, column.counts))
    return columns


def _categorical_options(labels: list[_Labels], target_count: float) -> list[_Filter]:
    options = []
    for column in labels:
        for position in _representatives(column.counts, target_count):
            predicate = (Equality(column.field, column.values[position].item()),)
            options.append(_Filter(predicate, int(column.counts[position])))
    return options


def _compound_options(
    attributes: Attributes,
    labels: list[_Labels],
    values: list[_Values],
    target_count: float,
) -> list[_Filter]:
    if not values:
        return []

    # Favor labels broader than the target so the numeric range has room to cut.
    label_target = min(4 * target_count, 0.9 * attributes.size)
    options = []
    for column in labels:
        eligible = np.flatnonzero(
            (column.counts >= max(2, target_count / SELECTIVITY_TOLERANCE))
            & (column.counts < attributes.size)
        )
        errors = np.abs(np.log(column.counts[eligible] / label_target))
        order = np.argsort(errors, kind="stable")[:MAX_COMPOUND_LABELS]
        for position in eligible[order]:
            label = (Equality(column.field, column.values[position].item()),)
            rows = attributes.match(label)
            for numeric in values:
                within_label = _Values.from_values(
                    numeric.field, attributes.numerical[numeric.field][rows]
                )
                for window in within_label.windows(
                    target_count, compound=(numeric, int(column.counts[position]))
                ):
                    options.append(_Filter(label + window.predicate, window.count))
    return options


def _query_cases(
    indices: np.ndarray,
    queries: np.ndarray,
    options: list[_Filter],
    kind: str,
    target: float,
    size: int,
    queries_per_case: int | None,
    rng: np.random.Generator,
) -> list[QueryCase]:
    if not options:
        return []

    chosen = rng.permutation(indices)[:queries_per_case]
    option_order = rng.permutation(len(options))
    cases = []
    for position, query_index in enumerate(chosen):
        option = options[option_order[position % len(options)]]
        cases.append(
            QueryCase(
                int(query_index), queries[query_index], option.predicate,
                target, option.count / size, kind,
            )
        )
    return cases


def build_workload(
    dataset: Dataset,
    *,
    seed: int = 0,
    validation_fraction: float = 0.5,
    targets: tuple[float, ...] = SELECTIVITY_TARGETS,
    queries_per_case: int | None = None,
) -> Workload:
    """Build disjoint vector splits and choose predicates near each requested rate.

    Rates are exact metadata counts divided by database size. A stratum is
    skipped if its nearest candidate differs from the target by over a factor
    of two. The recorded nearest rate exposes that shortfall to the benchmark.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if queries_per_case is not None and queries_per_case < 1:
        raise ValueError("queries_per_case must be positive")
    if not targets or len(set(targets)) != len(targets) or any(not 0 < rate <= 1 for rate in targets):
        raise ValueError("targets must contain unique rates between zero and one")
    if len(dataset.queries) < 2:
        raise ValueError("the workload needs at least two held-out query vectors")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset.queries))
    split = max(1, min(len(indices) - 1, round(len(indices) * validation_fraction)))
    validation_indices, test_indices = indices[:split], indices[split:]
    attributes = dataset.attributes
    if not attributes.size:
        raise ValueError("the workload needs database rows with metadata")

    labels = _label_columns(attributes)
    values = [
        _Values.from_values(field, column)
        for field, column in sorted(attributes.numerical.items())
    ]
    validation, test, strata = [], [], []
    for target in targets:
        target_count = target * attributes.size
        candidates_by_kind = {
            "categorical": _categorical_options(labels, target_count),
            "range": [window for numeric in values for window in numeric.windows(target_count)],
            "compound": _compound_options(attributes, labels, values, target_count),
        }
        for kind, candidates in candidates_by_kind.items():
            counts = np.array([candidate.count for candidate in candidates], dtype=np.int64)
            best = [candidates[position] for position in _representatives(counts, target_count)]
            nearest = best[0].count / attributes.size if best else None
            options = [
                option for option in best
                if (
                    target_count / SELECTIVITY_TOLERANCE
                    <= option.count
                    <= target_count * SELECTIVITY_TOLERANCE
                )
            ]
            validation_cases = _query_cases(
                validation_indices, dataset.queries, options, kind, target,
                attributes.size, queries_per_case, rng,
            )
            test_cases = _query_cases(
                test_indices, dataset.queries, options, kind, target,
                attributes.size, queries_per_case, rng,
            )
            validation.extend(validation_cases)
            test.extend(test_cases)
            rates = [option.count / attributes.size for option in options]
            strata.append(
                WorkloadStratum(
                    kind, target, nearest, min(rates, default=None), max(rates, default=None),
                    len(options), len(validation_cases), len(test_cases),
                )
            )

    if not validation or not test:
        raise ValueError("no metadata predicates meet the requested selectivity targets")
    return Workload(tuple(validation), tuple(test), tuple(strata))
