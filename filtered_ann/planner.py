"""Fit global-only and global-first staged search policies on validation data."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from typing import Literal

import numpy as np

from . import value_errors

Strategy = Literal["pre_exact", "ivf_post"]


@dataclass(frozen=True, slots=True)
class Observation:
    global_selectivity: float
    local_selectivity: float
    post_recall: float
    expected_local_matches: float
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
class StagedPolicy:
    lower_global_threshold: float | None
    upper_global_threshold: float | None
    local_threshold: float
    minimum_expected_matches: float
    validation_recall: float
    validation_mean_latency_ns: float
    validation_post_fraction: float
    target_recall: float

    def choose_global(self, global_selectivity: float) -> Strategy | None:
        """Choose from global selectivity, returning None inside the local-check band."""
        lower, upper = self.lower_global_threshold, self.upper_global_threshold
        if lower is None or upper is None or global_selectivity < lower:
            return "pre_exact"
        if global_selectivity >= upper:
            return "ivf_post"
        return None

    def choose_local(self, local_selectivity: float, expected_matches: float) -> Strategy:
        """Complete a middle-band decision using the probed lists."""
        if local_selectivity >= self.local_threshold and expected_matches >= self.minimum_expected_matches:
            return "ivf_post"
        return "pre_exact"


def _thresholds(values: np.ndarray, limit: int) -> np.ndarray:
    observed = np.unique(values)
    indices = np.linspace(0, len(observed) - 1, min(len(observed), limit), dtype=int)
    return np.unique(np.concatenate(([0.0], observed[indices])))


def fit_global(observations: Sequence[Observation], target_recall: float) -> GlobalPolicy:
    """Fit the global-only baseline on the same validation cases."""
    global_sel, _, post_recall, _, pre_ns, post_ns, _, global_ns, _, _ = (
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


def fit_staged(observations: Sequence[Observation], target_recall: float, k: int) -> StagedPolicy:
    """Fit a global band and its local rule using the measured costs of each path."""
    global_sel, local_sel, post_recall, expected, pre_ns, post_ns, scan_ns, global_ns, probe_ns, local_ns = (
        value_errors.prepare_fit_observations(observations, target_recall)
    )
    global_thresholds = np.r_[_thresholds(global_sel, 12), 2.0]  # 2.0 is above every selectivity.
    local_thresholds = _thresholds(local_sel, 15)
    minimum_counts = (0, 0.5 * k, k, 2 * k, 4 * k, 8 * k)
    local_rules = [
        (local, minimum, (local_sel >= local) & (expected >= minimum))
        for local, minimum in product(local_thresholds, minimum_counts)
    ]
    exact_time = float(pre_ns.mean())
    winner = StagedPolicy(None, None, 0.0, 0.0, 1.0, exact_time, 0.0, target_recall)
    best_score = (exact_time, -1.0, 0.0)
    for lower, upper in combinations_with_replacement(global_thresholds, 2):
        direct_ivf = global_sel >= upper
        middle = (global_sel >= lower) & ~direct_ivf
        # Middle-band IVF reuses the lists that were found for the local estimate.
        ivf_time = np.where(middle, scan_ns, post_ns)
        planning_time = middle * (probe_ns + local_ns)
        for local, minimum, passes_local in local_rules:
            post = direct_ivf | (middle & passes_local)
            recall = float(np.where(post, post_recall, 1.0).mean())
            if recall + 1e-12 < target_recall:
                continue
            latency = float((np.where(post, ivf_time, pre_ns) + global_ns + planning_time).mean())
            fraction = float(post.mean())
            score = (latency, -recall, fraction)
            if score < best_score:
                best_score = score
                winner = StagedPolicy(float(lower), float(upper), float(local), float(minimum),
                                      recall, latency, fraction, target_recall)
    return winner
