"""Fit global and local routing rules against a validation recall target."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np

from . import value_errors

Strategy = Literal["pre_exact", "ivf_post"]


@dataclass(frozen=True, slots=True)
class Observation:
    global_selectivity: float
    local_selectivity: float
    post_recall: float
    pre_exact_ns: float
    ivf_post_ns: float
    post_scan_ns: float
    global_estimate_ns: float
    probe_ns: float
    local_estimate_ns: float


@dataclass(frozen=True, slots=True)
class GlobalPolicy:
    global_threshold: float
    validation_recall: float
    validation_mean_latency_ns: float
    validation_post_fraction: float
    target_recall: float

    def choose(self, global_selectivity: float) -> Strategy:
        return "ivf_post" if global_selectivity >= self.global_threshold else "pre_exact"


@dataclass(frozen=True, slots=True)
class TwoCutoffPolicy:
    lower_local_threshold: float | None
    upper_local_threshold: float | None
    validation_recall: float
    validation_mean_latency_ns: float
    validation_post_fraction: float
    target_recall: float

    def choose(
        self, local_selectivity: float, global_selectivity: float | None = None,
    ) -> Strategy | None:
        """Route the query, or request a global estimate by returning None."""
        lower, upper = self.lower_local_threshold, self.upper_local_threshold
        if lower is None or upper is None:
            return "pre_exact"
        if local_selectivity >= upper:
            return "ivf_post"
        if local_selectivity <= lower:
            return "pre_exact"
        if global_selectivity is None:
            return None
        return "pre_exact" if global_selectivity > local_selectivity else "ivf_post"


def _thresholds(values: np.ndarray, limit: int) -> np.ndarray:
    observed = np.unique(values)
    indices = np.linspace(0, len(observed) - 1, min(len(observed), limit), dtype=int)
    return np.unique(np.concatenate(([0.0], observed[indices])))


def fit_global(observations: Sequence[Observation], target_recall: float) -> GlobalPolicy:
    """Fit the global-only baseline on the same validation cases."""
    global_sel, _, post_recall, pre_ns, post_ns, _, global_ns, _, _ = (
        value_errors.prepare_fit_observations(observations, target_recall)
    )
    exact_time = float(np.mean(pre_ns + global_ns))
    winner = GlobalPolicy(2.0, 1.0, exact_time, 0.0, target_recall)
    best_score = (exact_time, -1.0, 0.0, 2.0)
    for cutoff in _thresholds(global_sel, 32):
        post = global_sel >= cutoff
        recall = float(np.where(post, post_recall, 1.0).mean())
        if recall + 1e-12 < target_recall:
            continue
        latency = float(np.where(post, post_ns + global_ns, pre_ns + global_ns).mean())
        fraction = float(post.mean())
        score = (latency, -recall, fraction, float(cutoff))
        if score < best_score:
            best_score = score
            winner = GlobalPolicy(float(cutoff), recall, latency, fraction, target_recall)
    return winner


def fit_two_cutoff(observations: Sequence[Observation], target_recall: float) -> TwoCutoffPolicy:
    """Fit local cutoffs, charging for a global estimate only between them."""
    global_sel, local_sel, post_recall, pre_ns, _, scan_ns, global_ns, probe_ns, local_ns = (
        value_errors.prepare_fit_observations(observations, target_recall)
    )
    thresholds = np.unique(np.r_[_thresholds(local_sel, 32), 0.2, 0.8, 1.0])
    exact_time = float(pre_ns.mean())
    winner = TwoCutoffPolicy(None, None, 1.0, exact_time, 0.0, target_recall)
    best_score = (exact_time, -1.0, 0.0)
    for lower, upper in combinations(thresholds, 2):
        middle = (local_sel > lower) & (local_sel < upper)
        post = (local_sel >= upper) | (middle & (local_sel >= global_sel))
        recall = float(np.where(post, post_recall, 1.0).mean())
        if recall + 1e-12 < target_recall:
            continue
        costs = np.where(post, scan_ns, pre_ns) + middle * global_ns + (probe_ns + local_ns)
        latency = float(costs.mean())
        fraction = float(post.mean())
        score = (latency, -recall, fraction)
        if score < best_score:
            best_score = score
            winner = TwoCutoffPolicy(float(lower), float(upper), recall, latency, fraction, target_recall)
    return winner
