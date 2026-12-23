"""Feature-only production routing rules promoted from the isolated v2 study.

Keep this free of solver imports. The public router adapts the decision to the
shared RouteDecision contract and retains the former router as a rollback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class RouteV2:
    detected_bay_type: str
    selected_algorithm: str
    proposed_solver: str
    confidence: str
    review_required: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def route(features: Mapping[str, Any]) -> RouteV2:
    """Choose by scene geometry; neither bay name nor archived result is read."""
    raw = features.get("raw_metrics") or {}

    def metric(name: str, fallback: float = 0.0) -> float:
        value = features.get(name, raw.get(name, fallback))
        return float(fallback if value is None else value)

    headland = metric("headland_score")
    bottleneck = metric("channel_bottleneck_score")
    narrow = metric("long_narrow_connector_score")
    multichannel = metric("multichannel_score")
    width = metric("connector_width_ratio")
    basin = metric("detached_basin_ratio")
    island_area = metric("island_area_ratio")
    dependency = metric("island_chain_boundary_dependency")
    chain_evidence = metric("island_chain_evidence")
    spread = metric("island_spread")
    anchors = metric("island_chain_mainland_anchor_count")
    coverage = metric("island_chain_graph_coverage")
    anchor_separation = metric("island_chain_anchor_separation")
    two_shore = bool(features.get("island_chain_two_shore_anchored", False))

    chain_geometry = (
        metric("significant_island_count") >= 3
        and island_area >= 0.06
        and spread >= 0.42
        and anchors >= 2
        and anchor_separation >= 0.10
        and coverage >= 0.15
        and two_shore
        and chain_evidence >= 0.65
    )
    dominant_channel = (
        headland >= 0.55
        and bottleneck >= 0.40
        and narrow >= 0.50
        and 0 < width <= 0.035
        and multichannel >= 0.45
        and dependency < 0.42
    )
    if chain_geometry and not dominant_channel:
        return RouteV2(
            "island_chain", "island_chain", "island_chain_v3", "medium", True,
            ("双岸锚定的岛链结构成立", "必须复核求解后水域覆盖和连通性"),
        )

    compound_channel = dominant_channel or (
        multichannel >= 0.60
        and bottleneck >= 0.60
        and narrow >= 0.65
        and basin >= 0.25
    )
    strict_single_channel = (
        narrow >= 0.60
        and bottleneck >= 0.55
        and basin >= 0.10
        and 0 < width <= 0.06
    )
    if compound_channel or strict_single_channel:
        kind = "headland_multichannel" if compound_channel else "narrow_connector_strict"
        return RouteV2(
            kind, "headland_channel", "headland_channel_v19", "medium", True,
            ("水道与湾盆瓶颈证据要求特殊岬角求解器", "求解后须统一 QA；普通岬角对照尚待独立核查"),
        )

    if headland >= 0.20 or bottleneck >= 0.25 or narrow >= 0.35:
        return RouteV2(
            "headland_single", "headland_channel", "coastline_headland_v1",
            "medium", False, ("普通岬角证据成立",),
        )
    return RouteV2(
        "uncertain", "dual", "none", "low", True,
        ("形态证据不足，不自动确认具体求解器",),
    )
