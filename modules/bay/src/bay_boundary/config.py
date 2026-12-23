from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "routing": {
        "strategy": "v2",
        "island_chain_min_count": 3,
        "island_chain_min_area_ratio": 0.012,
        "island_chain_min_span_ratio": 0.42,
        "island_chain_min_bridge_score": 0.52,
        "island_chain_min_anchor_separation": 0.10,
        "island_chain_min_graph_coverage": 0.15,
        "island_chain_min_area_diversity": 0.25,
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
    },
    "analysis": {
        "max_analysis_size": 1200,
        "edge_band_ratio": 0.025,
        "min_island_area_km2": 0.08,
        "min_island_pixels": 24,
        "significant_island_max_count": 24,
    },
    "headland": {
        "prominence_scales_px": [8, 16, 32],
        "min_headland_support": 0.35,
        "max_headland_candidates": 36,
        "headland_nms_radius_px": 12,
        "min_mouth_px": 8.0,
        "max_mouth_to_scene": 0.82,
        "min_line_water_ratio": 0.96,
        "barrier_radius_px": 2,
        "min_bay_area_px": 80,
        "min_depth_width_ratio": 0.06,
        "min_endpoint_edge_clearance": 0.06,
        "concavity_coverage_saturation": 0.25,
        "concavity_weight": 0.34,
        "weaker_headland_weight": 0.30,
        "mean_headland_weight": 0.12,
        "depth_weight": 0.10,
        "edge_safety_weight": 0.08,
        "compactness_weight": 0.06,
        "remove_estuary_channels": False,
        "boundary_coupling_enabled": True,
        "boundary_coupling_search_width_px": 3.5,
        "boundary_coupling_maximum_angle_deg": 40.0,
        "boundary_coupling_minimum_length_ratio": 0.05,
        "boundary_coupling_maximum_length_ratio": 1.65,
        "coastal_fringe_regularization": True,
        "coastal_fringe_probe_radius_px": 2,
        "coastal_fringe_max_radius_px": 12,
        "coastal_fringe_max_area_loss": 0.13,
        "coastal_fringe_max_simplify_px": 3.0,
        "coastal_mosaic_regularization": True,
        "coastal_mosaic_min_low_confidence_ratio": 0.14,
        "coastal_mosaic_min_component_density_per_k": 12.0,
        "coastal_mosaic_max_largest_low_component_share": 0.25,
        "coastal_mosaic_min_high_main_share": 0.85,
        "coastal_mosaic_max_area_loss": 0.20,
        "coastal_mosaic_min_core_retention": 0.80,
        "coastal_mosaic_max_low_confidence_ratio": 0.095,
    },
    "legacy_special_headland": {
        "force": False,
        "solver_overrides": {
            "ENABLE_SAFE_OUTER_ENCLOSURE": True,
        },
        "remove_estuary_channels": False,
        "coastal_fringe_regularization": True,
        "coastal_fringe_probe_radius_px": 2,
        "coastal_fringe_max_radius_px": 12,
        "coastal_fringe_max_area_loss": 0.13,
        "coastal_fringe_max_simplify_px": 3.0,
        "coastal_mosaic_regularization": True,
        "coastal_mosaic_min_low_confidence_ratio": 0.14,
        "coastal_mosaic_min_component_density_per_k": 12.0,
        "coastal_mosaic_max_largest_low_component_share": 0.25,
        "coastal_mosaic_min_high_main_share": 0.85,
        "coastal_mosaic_max_area_loss": 0.20,
        "coastal_mosaic_min_core_retention": 0.80,
        "coastal_mosaic_max_low_confidence_ratio": 0.095,
    },
    "island_chain": {
        "min_island_area_km2": 0.08,
        "max_control_islands": 24,
        "constraint_alpha_factor": 2.5,
        "remove_estuary_channels": False,
        "min_pass_core_coverage": 0.75,
    },
    "special_multi_bay": {
        "enable_island_same_shore": False,
        "enable_mainland_traditional": False,
        "island_manifest": None,
        "mainland_manifest": None,
    },
    "qa": {
        "minimum_water_fraction": 0.90,
        "maximum_land_overlap_ratio": 0.10,
        "maximum_edge_touch_ratio": 0.10,
        "minimum_mouth_water_ratio": 0.80,
        "maximum_mouth_boundary_outside_ratio": 0.02,
        "dual_winner_margin": 0.08,
    },
    "output": {
        "write_preview": True,
        "write_route_report": True,
    },
}


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _validate_user_config(value: dict[str, Any], source: Path) -> None:
    unknown_sections = sorted(set(value) - set(DEFAULT_CONFIG))
    if unknown_sections:
        raise ValueError(
            f"配置文件含未知顶层节 {unknown_sections}：{source}"
        )
    for key, expected in DEFAULT_CONFIG.items():
        if (
            isinstance(expected, dict)
            and key in value
            and not isinstance(value[key], dict)
        ):
            raise ValueError(f"配置节 {key} 必须是对象：{source}")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 JSON 配置并递归覆盖默认配置。"""
    config = deepcopy(DEFAULT_CONFIG)
    if path is None:
        project_default = (
            Path(__file__).resolve().parents[2] / "config" / "default.json"
        )
        if not project_default.is_file():
            return config
        config_path = project_default
    else:
        config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        user_config = json.load(handle)
    if not isinstance(user_config, dict):
        raise ValueError(f"配置文件顶层必须是对象：{config_path}")
    _validate_user_config(user_config, config_path)
    return _merge(config, user_config)


def merge_config(
    base: dict[str, Any], overrides: dict[str, Any] | None
) -> dict[str, Any]:
    config = deepcopy(base)
    if overrides:
        _merge(config, overrides)
    return config
