# -*- coding: utf-8 -*-
"""Automatic feature router for bay-boundary specialist solvers.

Routing is based on scene geometry only.  A bay name is metadata and is never
used as a whitelist or a special-case switch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
import inspect
from pathlib import Path
from typing import Any, Mapping

from .analyzer import analyze_scene, features_to_dict
from .router_v2 import route as route_v2


try:
    from .models import RouteDecision as RouteDecision  # type: ignore

    _EXTERNAL_ROUTE_DECISION = True
except (ImportError, AttributeError):
    _EXTERNAL_ROUTE_DECISION = False

    @dataclass(frozen=True)
    class RouteDecision:
        detected_bay_type: str = "uncertain"
        selected_algorithm: str = "dual"
        route_confidence: float = 0.0
        route_reasons: list[str] | None = None
        candidate_scores: dict[str, float] | None = None
        run_dual: bool = True
        deferred: bool = False
        warnings: list[str] | None = None

        def to_dict(self) -> dict[str, Any]:
            return asdict(self)


DEFAULT_ROUTING_CONFIG: dict[str, Any] = {
    "island_chain_min_count": 3,
    "island_chain_min_area_ratio": 0.012,
    "island_chain_min_span_ratio": 0.42,
    "island_chain_min_bridge_score": 0.52,
    "island_chain_min_anchor_separation": 0.10,
    "island_chain_min_graph_coverage": 0.15,
    "island_chain_min_area_diversity": 0.25,
    # A small group near the mouth is not a control chain unless removing it
    # materially changes the enclosing boundary.  A genuinely large island
    # group is allowed to satisfy the same condition through area instead.
    "island_chain_min_boundary_dependency": 0.42,
    "island_chain_large_area_override": 0.06,
    "island_chain_outer_position": 0.45,
    "island_chain_near_min_area_ratio": 0.06,
    "strict_multichannel_min_narrow": 0.58,
    "strict_multichannel_min_bottleneck": 0.48,
    "strict_multichannel_min_score": 0.45,
    "strict_multichannel_max_width_ratio": 0.045,
    "strict_multichannel_min_basin_ratio": 0.045,
    "strict_multichannel_min_dominant_island_share": 0.72,
    "strict_single_min_narrow": 0.78,
    "strict_single_min_bottleneck": 0.72,
    "strict_single_min_basin_ratio": 0.60,
    "strict_single_min_width_ratio": 0.035,
    "strict_single_max_width_ratio": 0.12,
    "strict_single_max_island_count": 3,
    "single_solver_confidence": 0.72,
    "dual_run_margin": 0.14,
}


def _clip01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    return float(min(1.0, max(0.0, number)))


def _value(features: Mapping[str, Any], *names: str, default: Any = 0.0) -> Any:
    for name in names:
        value = features.get(name)
        if value is not None:
            return value
    return default


def _make_decision(payload: dict[str, Any]) -> Any:
    model = RouteDecision
    try:
        signature = inspect.signature(model)
        has_kwargs = any(
            item.kind == inspect.Parameter.VAR_KEYWORD
            for item in signature.parameters.values()
        )
        if has_kwargs:
            return model(**payload)
        accepted = set(signature.parameters)
        return model(**{key: value for key, value in payload.items() if key in accepted})
    except Exception:
        if not _EXTERNAL_ROUTE_DECISION:
            accepted = {item.name for item in fields(RouteDecision)}
            return RouteDecision(
                **{key: value for key, value in payload.items() if key in accepted}
            )
        return payload


def decision_to_dict(decision: Any) -> dict[str, Any]:
    if isinstance(decision, Mapping):
        return dict(decision)
    if hasattr(decision, "to_dict"):
        return dict(decision.to_dict())
    if is_dataclass(decision):
        return asdict(decision)
    if hasattr(decision, "__dict__"):
        return dict(vars(decision))
    raise TypeError("decision must be a mapping or dataclass-like object")


def _routing_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    result = dict(DEFAULT_ROUTING_CONFIG)
    if config:
        nested = config.get("routing")
        if isinstance(nested, Mapping):
            result.update(nested)
        else:
            result.update(config)
    return result


def choose_route_legacy(
    features: Any,
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Choose ``headland_channel``, ``island_chain``, dual, or deferred.

    High-confidence scenes run one specialist.  Ambiguous scenes return
    ``selected_algorithm='dual'`` and ``run_dual=True`` so the pipeline can run
    both specialists and let common QA select the better result.
    """

    if isinstance(features, (str, Path)):
        features = analyze_scene(features)
    values = features_to_dict(features)
    cfg = _routing_config(config)

    island_count = int(
        _value(values, "significant_island_count", "big_island_count", default=0)
    )
    island_area = _clip01(
        _value(
            values,
            "island_area_ratio",
            "significant_island_area_ratio",
            default=0.0,
        )
    )
    island_spread = _clip01(
        _value(values, "island_spread", "island_outer_spread", default=0.0)
    )
    island_outer = _clip01(
        _value(
            values,
            "island_outer_control_score",
            "island_outer_position",
            default=0.0,
        )
    )
    island_outer_position = _clip01(
        _value(values, "island_outer_position", default=island_outer)
    )
    island_bridge = _clip01(
        _value(
            values,
            "mainland_island_connection_score",
            "island_bridge_evidence",
            default=0.0,
        )
    )
    island_dependency = _clip01(
        _value(values, "island_chain_boundary_dependency", default=0.0)
    )
    explicit_chain = _clip01(
        _value(values, "island_chain_evidence", default=0.0)
    )
    largest_island_area = _clip01(
        _value(values, "largest_island_area_ratio", default=0.0)
    )
    anchor_count = int(
        _value(values, "island_chain_mainland_anchor_count", default=0)
    )
    anchor_separation = _clip01(
        _value(values, "island_chain_anchor_separation", default=0.0)
    )
    graph_coverage = _clip01(
        _value(values, "island_chain_graph_coverage", default=0.0)
    )
    two_shore_anchored = bool(
        _value(values, "island_chain_two_shore_anchored", default=False)
    )

    headland = _clip01(
        _value(values, "headland_score", "headland_evidence", default=0.0)
    )
    bottleneck = _clip01(
        _value(
            values,
            "channel_bottleneck_score",
            "headland_separation_evidence",
            default=0.0,
        )
    )
    narrow_connector = _clip01(
        _value(
            values,
            "long_narrow_connector_score",
            "narrow_connector_evidence",
            "narrow_connection_evidence",
            default=0.0,
        )
    )
    multichannel = _clip01(_value(values, "multichannel_score", default=0.0))
    connector_width_ratio = _clip01(
        _value(values, "connector_width_ratio", default=0.0)
    )
    detached_basin_ratio = _clip01(
        _value(values, "detached_basin_ratio", default=0.0)
    )
    min_count = max(2, int(cfg["island_chain_min_count"]))
    min_area = max(float(cfg["island_chain_min_area_ratio"]), 1e-6)
    min_span = max(float(cfg["island_chain_min_span_ratio"]), 1e-6)
    min_bridge = max(float(cfg["island_chain_min_bridge_score"]), 1e-6)
    count_support = _clip01((island_count - 1.0) / max(min_count - 1.0, 1.0))
    area_support = _clip01(island_area / min_area)
    spread_support = _clip01(island_spread / min_span)
    bridge_support = _clip01(island_bridge / min_bridge)
    largest_island_share = _clip01(
        largest_island_area / max(island_area, 1e-9)
    )
    island_area_diversity = _clip01(1.0 - largest_island_share)
    anchor_support = _clip01(
        anchor_separation
        / max(float(cfg["island_chain_min_anchor_separation"]), 1e-6)
    )
    coverage_support = _clip01(
        graph_coverage
        / max(float(cfg["island_chain_min_graph_coverage"]), 1e-6)
    )
    diversity_support = _clip01(
        island_area_diversity
        / max(float(cfg["island_chain_min_area_diversity"]), 1e-6)
    )

    island_score = _clip01(
        0.10 * count_support
        + 0.10 * area_support
        + 0.12 * spread_support
        + 0.13 * bridge_support
        + 0.12 * island_outer
        + 0.08 * island_dependency
        + 0.08 * explicit_chain
        + 0.12 * anchor_support
        + 0.08 * coverage_support
        + 0.07 * diversity_support
    )
    channel_alternative = max(
        headland,
        bottleneck,
        narrow_connector,
        0.80 * multichannel,
    )
    anchored_chain_geometry = bool(
        two_shore_anchored
        and anchor_count >= 2
        and anchor_separation
        >= float(cfg["island_chain_min_anchor_separation"])
        and graph_coverage >= float(cfg["island_chain_min_graph_coverage"])
    )
    outer_chain_location = bool(
        island_outer_position >= float(cfg["island_chain_outer_position"])
        and island_spread >= min_span
        and channel_alternative < 0.60
    )
    near_bay_chain_location = bool(
        island_area >= float(cfg["island_chain_near_min_area_ratio"])
        and explicit_chain >= 0.68
        and anchor_separation >= 0.18
    )
    valid_control_chain = bool(
        island_count >= min_count
        and island_area >= min_area
        and island_spread >= min_span
        and island_bridge >= min_bridge * 0.80
        and island_area_diversity
        >= float(cfg["island_chain_min_area_diversity"])
        and (
            island_dependency
            >= float(cfg["island_chain_min_boundary_dependency"])
            or island_area
            >= float(cfg["island_chain_large_area_override"])
        )
        and anchored_chain_geometry
        and (outer_chain_location or near_bay_chain_location)
    )
    strict_multichannel_pattern = bool(
        island_count >= 2
        and narrow_connector >= float(cfg["strict_multichannel_min_narrow"])
        and bottleneck >= float(cfg["strict_multichannel_min_bottleneck"])
        and multichannel >= float(cfg["strict_multichannel_min_score"])
        and 0.0 < connector_width_ratio
        <= float(cfg["strict_multichannel_max_width_ratio"])
        and detached_basin_ratio
        >= float(cfg["strict_multichannel_min_basin_ratio"])
        and largest_island_share
        >= float(cfg["strict_multichannel_min_dominant_island_share"])
    )
    strict_single_channel_pattern = bool(
        not strict_multichannel_pattern
        and island_count <= int(cfg["strict_single_max_island_count"])
        and narrow_connector >= float(cfg["strict_single_min_narrow"])
        and bottleneck >= float(cfg["strict_single_min_bottleneck"])
        and detached_basin_ratio >= float(cfg["strict_single_min_basin_ratio"])
        and connector_width_ratio
        >= float(cfg["strict_single_min_width_ratio"])
        and connector_width_ratio
        <= float(cfg["strict_single_max_width_ratio"])
    )
    island_chain_essential = bool(
        valid_control_chain and not strict_multichannel_pattern
    )
    if not island_chain_essential:
        # The presence of islands alone must never force the island-chain
        # solver.  This keeps bays with one main mouth plus island bypasses
        # (such as the Sanmen/Meizhou structural family) on the headland solver.
        island_score = min(island_score, 0.64)

    headland_score = _clip01(
        0.38 * headland
        + 0.25 * bottleneck
        + 0.15 * narrow_connector
        + 0.12 * multichannel
        + 0.10 * (1.0 - island_dependency)
    )
    bypass_island_pattern = bool(
        island_count > 0
        and multichannel >= 0.42
        and (
            headland >= 0.40
            or bottleneck >= 0.28
            or narrow_connector >= 0.35
        )
        and island_dependency < 0.65
        and not valid_control_chain
    )
    if bypass_island_pattern:
        # This is a structural veto, not a weight tweak: a usable main channel
        # plus island bypasses is exactly what the headland solver's minimal
        # multi-cut set is designed for.  Island presence must not replace the
        # main mouth with an outer island-chain envelope.
        island_chain_essential = False
        island_score = min(island_score, 0.58)
        headland_score = max(headland_score, 0.76)

    ordinary_headland_pattern = bool(
        headland >= 0.20
        or bottleneck >= 0.25
        or narrow_connector >= 0.35
    )
    if strict_multichannel_pattern:
        island_chain_essential = False
        island_score = min(island_score, 0.46)
        headland_score = max(headland_score, 0.84)
    elif island_chain_essential:
        island_score = max(island_score, 0.82)
    elif ordinary_headland_pattern:
        island_score = min(island_score, 0.54)
        headland_score = max(headland_score, 0.76)

    candidate_scores = {
        "headland_channel": round(headland_score, 6),
        "island_chain": round(island_score, 6),
    }
    feature_warnings = list(values.get("warnings") or [])
    reasons: list[str] = []

    scores = {
        "headland_channel": headland_score,
        "island_chain": island_score,
    }
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    winner, winner_score = ordered[0]
    runner_score = ordered[1][1]
    margin = winner_score - runner_score
    confidence = _clip01(0.88 * winner_score + 0.12 * max(margin, 0.0))
    single_threshold = float(cfg["single_solver_confidence"])
    margin_threshold = float(cfg["dual_run_margin"])

    winner_gate = (
        island_chain_essential
        if winner == "island_chain"
        else ordinary_headland_pattern
    )
    high_confidence = bool(
        winner_score >= single_threshold
        and margin >= margin_threshold
        and winner_gate
    )

    if high_confidence:
        if winner == "island_chain":
            detected_type = "island_chain"
            reasons.extend(
                [
                    "多个岛屿形成连续控制链，链两端分别锚定在相距足够远的大陆岸段",
                    "岛屿面积、链内面积分散度和外缘/近湾控制位置均达到岛链门槛",
                ]
            )
        elif strict_multichannel_pattern:
            detected_type = "headland_multichannel"
            reasons.append(
                "没有稳定的大尺度单湾口，湾内主体依赖岛旁多条极窄水道连接外海"
            )
        elif strict_single_channel_pattern:
            detected_type = "narrow_connector_strict"
            reasons.append(
                "主湾盆高度依赖单一狭长水道，强瓶颈、连接宽度和湾盆占比同时达到严格门槛"
            )
        else:
            detected_type = "headland_single"
            if narrow_connector >= 0.45:
                reasons.append(
                    "存在湾颈或港口水道，但内侧湾盆依赖不足以判为严格单狭水道，采用传统岬角控制"
                )
            else:
                reasons.append("普通双岸岬角证据成立，优先采用岬角控制")

        reasons.append(
            f"候选分差 {margin:.3f} 达到单求解器阈值 {margin_threshold:.3f}"
        )
        return _make_decision(
            {
                "detected_bay_type": detected_type,
                "selected_algorithm": winner,
                "route_confidence": round(confidence, 6),
                "route_reasons": reasons,
                "candidate_scores": candidate_scores,
                "run_dual": False,
                "deferred": False,
                "warnings": feature_warnings,
            }
        )

    strong_narrow_channel_structure = bool(
        not island_chain_essential
        and strict_single_channel_pattern
    )
    if strong_narrow_channel_structure:
        reasons.extend(
            [
                "稳定狭水道与主湾盆瓶颈证据同时成立",
                "少量普通岛屿不改变主湾通过狭水道连接外海的结构判断",
            ]
        )
        return _make_decision(
            {
                "detected_bay_type": "narrow_connector_strict",
                "selected_algorithm": "headland_channel",
                "route_confidence": round(max(confidence, 0.76), 6),
                "route_reasons": reasons,
                "candidate_scores": candidate_scores,
                "run_dual": False,
                "deferred": False,
                "warnings": feature_warnings,
            }
        )

    near_island_chain_boundary = bool(
        anchored_chain_geometry
        and island_count >= max(2, min_count - 1)
        and island_area >= min_area * 0.80
        and (
            island_dependency
            >= float(cfg["island_chain_min_boundary_dependency"])
            or island_area
            >= float(cfg["island_chain_large_area_override"])
        )
        and island_area_diversity
        >= float(cfg["island_chain_min_area_diversity"]) * 0.85
        and island_spread >= min_span * 0.88
        and island_bridge >= min_bridge * 0.75
        and island_score >= 0.54
        and not bypass_island_pattern
    )
    if not island_chain_essential and not near_island_chain_boundary:
        if strict_multichannel_pattern:
            detected_type = "headland_multichannel"
            reasons.append("严格多狭水道条件成立，按东山湾型岬角通道处理")
        elif strict_single_channel_pattern:
            detected_type = "narrow_connector_strict"
            reasons.append("岛链必要条件不成立，严格单狭水道按岬角横截处理")
        else:
            detected_type = "headland_single"
            if narrow_connector >= 0.45:
                reasons.append(
                    "水道证据仅达到宽松湾颈范围，未达到严格单狭水道门槛，按传统岬角海湾处理"
                )
            else:
                reasons.append("未形成双岸锚定控制链，按普通岬角海湾处理")
        reasons.append("保留岛屿特征用于求解器内部旁路检查，但不据此改走岛链外围闭合")
        return _make_decision(
            {
                "detected_bay_type": detected_type,
                "selected_algorithm": "headland_channel",
                "route_confidence": round(max(confidence, 0.52), 6),
                "route_reasons": reasons,
                "candidate_scores": candidate_scores,
                "run_dual": False,
                "deferred": False,
                "warnings": feature_warnings,
            }
        )

    if island_count and not island_chain_essential:
        reasons.append("检测到岛屿，但外缘展开、桥接或外围依赖证据不足，不能直接判为岛链型")
    if bypass_island_pattern:
        reasons.append("特征更像主湾口加岛间旁路，岬角通道求解器仍是重要候选")
    reasons.append(
        f"两类候选证据接近或最高分不足：headland={headland_score:.3f}, "
        f"island_chain={island_score:.3f}"
    )
    reasons.append("自动运行两个候选，并由统一几何与水体质检选择结果")
    return _make_decision(
        {
            "detected_bay_type": "uncertain",
            "selected_algorithm": "dual",
            "route_confidence": round(confidence, 6),
            "route_reasons": reasons,
            "candidate_scores": candidate_scores,
            "run_dual": True,
            "deferred": False,
            "warnings": feature_warnings,
        }
    )


def choose_route(
    features: Any,
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Public router: v2 by default, legacy only on explicit rollback."""
    settings = config.get("routing", config) if config else {}
    strategy = str(settings.get("strategy", "v2"))
    if strategy == "legacy":
        return choose_route_legacy(features, settings)
    if strategy != "v2":
        raise ValueError(f"Unknown routing strategy: {strategy}")
    if isinstance(features, (str, Path)):
        features = analyze_scene(features)
    values = features_to_dict(features)
    proposed = route_v2(values)
    # v2 confidence is categorical. These numeric values are compatibility
    # placeholders for the shared result schema, not calibrated probabilities.
    confidence = {"medium": 0.65, "low": 0.30}[proposed.confidence]
    return _make_decision({
        "detected_bay_type": proposed.detected_bay_type,
        "selected_algorithm": proposed.selected_algorithm,
        "route_confidence": confidence,
        "route_reasons": list(proposed.reasons),
        "candidate_scores": {},
        "run_dual": proposed.selected_algorithm == "dual",
        "deferred": False,
        "warnings": list(values.get("warnings") or []),
        "router_version": "v2",
        "proposed_solver": proposed.proposed_solver,
        "review_required": proposed.review_required,
        "confidence_label": proposed.confidence,
    })


__all__ = [
    "DEFAULT_ROUTING_CONFIG",
    "RouteDecision",
    "choose_route",
    "choose_route_legacy",
    "decision_to_dict",
]
