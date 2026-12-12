"""Decision rules from the earlier filtered ANN planner experiments."""

from typing import Literal

Strategy = Literal["pre_exact", "ivf_post"]


def route_conjunctive(
    global_selectivity: float,
    local_selectivity: float,
    expected_matches: float,
    *,
    global_cutoff: float,
    local_cutoff: float,
    minimum_matches: float,
) -> Strategy:
    """Require all three fitted cutoffs."""
    if (
        global_selectivity >= global_cutoff
        and local_selectivity >= local_cutoff
        and expected_matches >= minimum_matches
    ):
        return "ivf_post"
    return "pre_exact"


def route_two_cutoff(
    local_selectivity: float,
    *,
    lower_local_cutoff: float | None,
    upper_local_cutoff: float | None,
    global_selectivity: float | None = None,
) -> Strategy | None:
    """Start with local selectivity and request the global estimate inside the band."""
    if lower_local_cutoff is None or upper_local_cutoff is None:
        return "pre_exact"
    if local_selectivity >= upper_local_cutoff:
        return "ivf_post"
    if local_selectivity <= lower_local_cutoff:
        return "pre_exact"
    if global_selectivity is None:
        return None
    return "ivf_post" if local_selectivity >= global_selectivity else "pre_exact"


def route_local_override(
    global_selectivity: float,
    local_selectivity: float,
    expected_matches: float,
    *,
    global_cutoff: float,
    local_cutoff: float,
    minimum_matches: float,
    override_cutoff: float | None,
) -> Strategy:
    """Let a higher local cutoff bypass the global cutoff after checking match count."""
    if expected_matches < minimum_matches:
        return "pre_exact"
    if override_cutoff is not None and local_selectivity >= override_cutoff:
        return "ivf_post"
    if local_selectivity >= local_cutoff and global_selectivity >= global_cutoff:
        return "ivf_post"
    return "pre_exact"


def route_local_only(
    local_selectivity: float,
    expected_matches: float,
    *,
    local_cutoff: float,
    minimum_matches: float,
) -> Strategy:
    """Route using only the estimates over the probed IVF lists."""
    if local_selectivity >= local_cutoff and expected_matches >= minimum_matches:
        return "ivf_post"
    return "pre_exact"


def route_selectivity_gap(
    global_selectivity: float,
    local_selectivity: float,
    expected_matches: float,
    *,
    local_cutoff: float,
    minimum_matches: float,
    gap_cutoff: float,
) -> Strategy:
    """Require a minimum difference between the local and global estimates."""
    if local_selectivity - global_selectivity < gap_cutoff:
        return "pre_exact"
    return route_local_only(
        local_selectivity, expected_matches, local_cutoff=local_cutoff, minimum_matches=minimum_matches,
    )


def route_selectivity_ratio(
    global_selectivity: float,
    local_selectivity: float,
    expected_matches: float,
    *,
    local_cutoff: float,
    minimum_matches: float,
    ratio_cutoff: float,
) -> Strategy:
    """Require local selectivity to be a multiple of the global estimate."""
    if local_selectivity < ratio_cutoff * max(global_selectivity, 1e-6):
        return "pre_exact"
    return route_local_only(
        local_selectivity, expected_matches, local_cutoff=local_cutoff, minimum_matches=minimum_matches,
    )
