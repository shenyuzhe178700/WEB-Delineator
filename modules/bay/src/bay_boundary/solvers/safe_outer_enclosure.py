"""Safe parent-basin selection for optional headland-boundary expansion.

The selector receives already evaluated mouth candidates.  It deliberately
does not generate geometry or know a bay name: an outer candidate may replace
the reliable inner basin only when it inherits that basin and passes every
boundary-safety gate.  Otherwise the baseline is returned unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _rejection_reasons(
    candidate: dict[str, Any], baseline: dict[str, Any], retained: float
) -> list[str]:
    """Return non-compensable safety failures for an outer candidate."""
    tests = (
        (retained >= 0.98, "inner_basin_not_retained"),
        (candidate["coverage"] >= baseline["coverage"] - 0.02, "core_coverage_declined"),
        (candidate["area_ratio"] >= 1.02 * baseline["area_ratio"], "no_effective_expansion"),
        (candidate["headland_quality"] >= 0.55, "insufficient_headland_control"),
        (candidate["edge_clearance"] >= 0.50, "insufficient_edge_clearance"),
        (candidate["border_touch"] <= 0.05, "bay_touches_scene_edge"),
        (candidate["scene_length_penalty"] <= 0.25, "mouth_spans_scene_too_far"),
        (candidate["mouth_area_scale"] <= 1.85, "abnormal_mouth_scale"),
        (candidate["mouth_px"] <= 2.60 * baseline["mouth_px"], "mouth_too_wide_vs_baseline"),
        (candidate["area_ratio"] <= 0.55, "open_ocean_envelope"),
        (len(candidate.get("auxiliary_segments", [])) <= 2, "too_many_auxiliary_seals"),
    )
    return [reason for passed, reason in tests if not passed]


def select_largest_safe_enclosure(
    candidates: list[dict[str, Any]], baseline: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose the largest safe parent basin, or retain ``baseline``.

    Selection order is fixed: topology inheritance, core coverage, local
    headland and scene-frame safety, ocean-envelope protection, then area.
    Area therefore can never compensate for a safety failure.
    """
    baseline_pixels = max(float(baseline["bay_mask"].sum()), 1.0)
    eligible: list[dict[str, Any]] = []
    rejected: dict[str, int] = {}
    for candidate in candidates:
        if candidate is baseline or candidate.get("auxiliary_segments"):
            continue
        retained = float(
            np.count_nonzero(candidate["bay_mask"] & baseline["bay_mask"])
        ) / baseline_pixels
        reasons = _rejection_reasons(candidate, baseline, retained)
        if reasons:
            for reason in reasons:
                rejected[reason] = rejected.get(reason, 0) + 1
            continue
        candidate["outer_baseline_retention"] = retained
        candidate["safe_outer_enclosure_accepted"] = True
        eligible.append(candidate)

    diagnostic: dict[str, Any] = {
        "policy": "safe_parent_basin_then_largest_reasonable_extent",
        "baseline_area_ratio": float(baseline["area_ratio"]),
        "eligible_count": len(eligible),
        "rejected_reason_counts": rejected,
    }
    if not eligible:
        diagnostic["decision"] = "retain_inner_baseline"
        return baseline, diagnostic

    winner = max(
        eligible,
        key=lambda item: (
            item["area_ratio"],
            item["outer_baseline_retention"],
            item["headland_quality"],
            item["score"],
        ),
    )
    diagnostic.update(
        {
            "decision": "promote_safe_parent_basin",
            "selected_area_ratio": float(winner["area_ratio"]),
            "selected_retention": float(winner["outer_baseline_retention"]),
        }
    )
    return winner, diagnostic
