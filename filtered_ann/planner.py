"""Fit global and local routing rules against a validation recall target."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np

Strategy = Literal["pre_exact", "ivf_post"]


@dataclass(frozen=True, slots=True)
class Observation:
    global_selectivity: float
    local_selectivity: float
    expected_local_matches: float
    pre_latency_ns: float
    post_latency_ns: float
    post_recall: float


@dataclass(frozen=True, slots=True)
class RoutingPolicy:
    global_threshold: float
    local_threshold: float
    minimum_expected_matches: float
    validation_recall: float
    validation_mean_latency_ns: float
    validation_post_fraction: float
    target_recall: float

    def choose(
        self,
        global_selectivity: float,
        local_selectivity: float = 0.0,
        expected_local_matches: float = 0.0,
    ) -> Strategy:
        if (
            global_selectivity >= self.global_threshold
            and local_selectivity >= self.local_threshold
            and expected_local_matches >= self.minimum_expected_matches
        ):
            return "ivf_post"
        return "pre_exact"


def _thresholds(values: np.ndarray, limit: int) -> np.ndarray:
    observed = np.unique(values)
    indices = np.linspace(0, len(observed) - 1, min(len(observed), limit), dtype=int)
    return np.unique(np.concatenate(([0.0], observed[indices])))


def _fit(
    observations: Sequence[Observation], target_recall: float, k: int | None
) -> RoutingPolicy:
    if not observations:
        raise ValueError("provide at least one validation observation")
    if not 0 <= target_recall <= 1:
        raise ValueError("target_recall must be between 0 and 1")

    global_sel, local_sel, expected, pre_ns, post_ns, post_recall = np.asarray(
        [
            (
                row.global_selectivity,
                row.local_selectivity,
                row.expected_local_matches,
                row.pre_latency_ns,
                row.post_latency_ns,
                row.post_recall,
            )
            for row in observations
        ],
        dtype=np.float64,
    ).T
    fractions = np.stack((global_sel, local_sel, post_recall))
    if (
        not np.isfinite(fractions).all()
        or np.any((fractions < 0) | (fractions > 1))
        or not np.isfinite([expected, pre_ns, post_ns]).all()
        or np.any(np.stack((expected, pre_ns, post_ns)) < 0)
    ):
        raise ValueError("validation requires finite selectivities, counts, latencies, and recalls")

    # Above one is the explicit exact-only rule. It is feasible for any recall target.
    global_grid = [*_thresholds(global_sel, 32), 2.0]
    local_grid = [0.0] if k is None else _thresholds(local_sel, 15)
    count_grid = [0.0] if k is None else [0.0, 0.5 * k, k, 2 * k, 4 * k, 8 * k]
    winner = None
    best_score = (float("inf"),)
    for global_cutoff, local_cutoff, count_cutoff in product(global_grid, local_grid, count_grid):
        post = (global_sel >= global_cutoff) & (local_sel >= local_cutoff) & (expected >= count_cutoff)
        recall = float(np.mean(np.where(post, post_recall, 1.0)))
        if recall + 1e-12 < target_recall:
            continue
        latency = float(np.mean(np.where(post, post_ns, pre_ns)))
        post_fraction = float(post.mean())
        score = (latency, -recall, post_fraction, float(local_cutoff), float(count_cutoff))
        if score < best_score:
            best_score = score
            winner = RoutingPolicy(
                float(global_cutoff), float(local_cutoff), float(count_cutoff),
                recall, latency, post_fraction, target_recall,
            )
    assert winner is not None  # The exact-only policy always meets the target.
    return winner


def fit_global(observations: Sequence[Observation], target_recall: float) -> RoutingPolicy:
    """Fit a single threshold on global selectivity."""
    return _fit(observations, target_recall, k=None)


def fit_local(
    observations: Sequence[Observation], target_recall: float, *, k: int
) -> RoutingPolicy:
    """Fit thresholds on global selectivity, local selectivity, and expected local matches."""
    if k <= 0:
        raise ValueError("k must be positive")
    return _fit(observations, target_recall, k=k)
