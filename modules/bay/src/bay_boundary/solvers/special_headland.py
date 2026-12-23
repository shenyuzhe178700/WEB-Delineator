"""Adapter for the restored special-type v19 headland/channel solver.

This module is deliberately isolated from the ordinary two-headland solver.
Only compound multi-channel and strict narrow-connector routes may call it.
The vendored implementation is unchanged and calls are serialised because its
winning trial cut is stored in module globals.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator, Mapping

from bay_boundary.models import ExtractionResult


_VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
_V19_PATH = _VENDOR_DIR / "headland_channel_v19.py"
_BASE_PATH = _VENDOR_DIR / "headland_base.py"
_MODULE_NAME = "_bay_boundary_vendor_headland_channel_v19"
_MODULE: ModuleType | None = None
_SOLVER_LOCK = threading.RLock()


def _load_vendor() -> ModuleType:
    """Load the script by path after pinning its external base dependency."""
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    if not _V19_PATH.is_file() or not _BASE_PATH.is_file():
        raise FileNotFoundError(
            f"岬角求解器文件不完整：{_V19_PATH} / {_BASE_PATH}"
        )

    previous_base = os.environ.get("HEADLAND_BASE_SCRIPT")
    previous_bytecode = sys.dont_write_bytecode
    try:
        os.environ["HEADLAND_BASE_SCRIPT"] = str(_BASE_PATH)
        spec = importlib.util.spec_from_file_location(_MODULE_NAME, _V19_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法创建岬角求解器加载器：{_V19_PATH}")
        module = importlib.util.module_from_spec(spec)
        # Register before execution to make repeated/package-relative imports safe.
        sys.modules[_MODULE_NAME] = module
        spec.loader.exec_module(module)
        _MODULE = module
        return module
    except Exception:
        sys.modules.pop(_MODULE_NAME, None)
        raise
    finally:
        sys.dont_write_bytecode = previous_bytecode
        if previous_base is None:
            os.environ.pop("HEADLAND_BASE_SCRIPT", None)
        else:
            os.environ["HEADLAND_BASE_SCRIPT"] = previous_base


@contextmanager
def _temporary_attributes(
    target: object,
    overrides: Mapping[str, Any] | None,
) -> Iterator[None]:
    """Apply explicitly requested legacy globals only for one solver call."""
    if not overrides:
        yield
        return
    previous: dict[str, Any] = {}
    missing: list[str] = []
    for name, value in overrides.items():
        if hasattr(target, name):
            previous[name] = getattr(target, name)
        else:
            missing.append(name)
        setattr(target, name, value)
    try:
        yield
    finally:
        for name, value in previous.items():
            setattr(target, name, value)
        for name in missing:
            delattr(target, name)


def _existing(path: str | Path | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    return str(candidate.resolve()) if candidate.exists() else None


def _prepare_wgs84_input(
    source: Path,
    target_root: Path,
) -> tuple[Path, bool]:
    """给固定版求解器提供 EPSG:4326 输入，同时保留公开输入路径。

    v19 的地理距离与输出逻辑以经纬度为契约。项目入口允许任意带 CRS 的
    GeoTIFF，因此适配层在必要时生成一次受控的 WGS84 中间影像，避免把
    投影坐标误当经纬度或直接报错。
    """
    import numpy as np
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    destination_crs = CRS.from_epsg(4326)
    with rasterio.open(source) as source_raster:
        if source_raster.crs is None:
            raise ValueError("岬角求解器输入必须带有效 CRS")
        if source_raster.crs == destination_crs:
            return source, False
        if source_raster.count < 1:
            raise ValueError("岬角求解器输入至少需要一个波段")

        transform, width, height = calculate_default_transform(
            source_raster.crs,
            destination_crs,
            source_raster.width,
            source_raster.height,
            *source_raster.bounds,
        )
        nodata = source_raster.nodata
        if nodata is None:
            dtype = np.dtype(source_raster.dtypes[0])
            nodata = -9999.0 if np.issubdtype(dtype, np.floating) else 0
        profile = source_raster.profile.copy()
        for key in ("blockxsize", "blockysize"):
            profile.pop(key, None)
        profile.update(
            driver="GTiff",
            crs=destination_crs,
            transform=transform,
            width=width,
            height=height,
            count=1,
            nodata=nodata,
            compress="lzw",
            tiled=False,
        )

        normalized_dir = target_root / "_normalized_input"
        normalized_dir.mkdir(parents=True, exist_ok=True)
        destination = normalized_dir / f"{source.stem}_EPSG4326.tif"
        with rasterio.open(destination, "w", **profile) as target_raster:
            reproject(
                source=rasterio.band(source_raster, 1),
                destination=rasterio.band(target_raster, 1),
                src_transform=source_raster.transform,
                src_crs=source_raster.crs,
                src_nodata=source_raster.nodata,
                dst_transform=transform,
                dst_crs=destination_crs,
                dst_nodata=nodata,
                resampling=Resampling.bilinear,
            )
    return destination, True


def _artifact_paths(
    raw: Mapping[str, Any],
    bay_name: str,
) -> tuple[dict[str, str], dict[str, str | None]]:
    output_dir_value = raw.get("输出文件夹")
    output_dir = Path(output_dir_value) if output_dir_value else None

    def local(suffix: str) -> str | None:
        if output_dir is None:
            return None
        return _existing(output_dir / f"{bay_name}_{suffix}")

    boundary = _existing(raw.get("输出边界")) or local("最终海湾边界.shp")
    primary_mouth = local("湾口线.shp")
    grouped_mouth = _existing(raw.get("输出分组湾口线"))
    compound_mouth = _existing(raw.get("输出复合湾口线"))
    mouth = grouped_mouth or compound_mouth or primary_mouth
    polygon = local("最终海湾水体面.shp")
    auxiliary_diagnostic = _existing(raw.get("输出辅助水道截断线"))
    leak_seals = _existing(raw.get("输出测漏通道封堵线"))
    auxiliary = (
        leak_seals
        if "测漏通道封堵线数量" in raw
        else auxiliary_diagnostic
    )
    preview = local("岬角控制型预览.png") or local("边界预览.png")

    candidates = {
        "boundary": boundary,
        "mouth_line": mouth,
        "primary_mouth_line": primary_mouth,
        "compound_mouth_line": compound_mouth,
        "grouped_mouth_line": grouped_mouth,
        "water_polygon": polygon,
        "auxiliary_channel_cuts": auxiliary_diagnostic,
        "leak_channel_seals": leak_seals,
        "headland_points": local("岬角点.shp"),
        "closed_polygon_check": local("闭合面外边界_检查.shp"),
        "evaluation": local("评估结果.txt"),
        "run_log": local("运行日志.txt"),
        "preview": preview,
    }
    artifacts = {
        name: value for name, value in candidates.items() if value is not None
    }
    paths = {
        "boundary": boundary,
        "mouth": mouth,
        "polygon": polygon,
        "auxiliary": auxiliary,
        "preview": preview,
    }
    return artifacts, paths


def _geometry_checks(
    boundary_path: str | None,
    polygon_path: str | None,
) -> tuple[bool | None, bool | None, list[str]]:
    """Inspect generated geometries without making geopandas a hard dependency."""
    warnings: list[str] = []
    try:
        import shapefile
        from shapely.geometry import shape
        from shapely.ops import unary_union
    except ImportError:
        return None, None, ["未安装几何检查依赖，跳过输出拓扑复核"]

    geometry_valid: bool | None = None
    closed_boundary: bool | None = None
    try:
        if boundary_path:
            boundary_geoms = [
                shape(item.__geo_interface__)
                for item in shapefile.Reader(boundary_path).shapes()
            ]
            geometry_valid = bool(
                boundary_geoms
                and all(not item.is_empty and item.is_valid for item in boundary_geoms)
            )
    except Exception as exc:  # QA must not erase an otherwise usable solver result.
        warnings.append(f"主边界几何复核失败：{exc}")

    try:
        if polygon_path:
            polygon_geoms = [
                shape(item.__geo_interface__)
                for item in shapefile.Reader(polygon_path).shapes()
            ]
            merged = unary_union(polygon_geoms) if polygon_geoms else None
            closed_boundary = bool(
                merged is not None
                and not merged.is_empty
                and merged.is_valid
                and merged.geom_type in {"Polygon", "MultiPolygon"}
            )
            geometry_valid = (
                closed_boundary
                if geometry_valid is None
                else bool(geometry_valid and closed_boundary)
            )
    except Exception as exc:
        warnings.append(f"海湾水体面闭合性复核失败：{exc}")
    return geometry_valid, closed_boundary, warnings


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_string_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item is not None and item != ""]
    return [str(value)]


def _as_score_mapping(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    scores: dict[str, float] = {}
    for key, item in value.items():
        converted = _as_float(item)
        if converted is not None:
            scores[str(key)] = converted
    return scores


def _normalise_success(
    raw: Mapping[str, Any],
    input_tif: Path,
    bay_name: str,
    config: Mapping[str, Any],
) -> ExtractionResult:
    mouth_info_value = raw.get("岬角信息")
    mouth_info = (
        dict(mouth_info_value)
        if isinstance(mouth_info_value, Mapping)
        else {}
    )
    artifacts, paths = _artifact_paths(raw, bay_name)
    geometry_valid, closed_boundary, geometry_warnings = _geometry_checks(
        paths["boundary"],
        paths["polygon"],
    )

    method = str(mouth_info.get("method") or "local_channel_neck_opposite_headlands")
    auxiliary_count = _as_int(
        raw.get(
            "辅助水道截断线数量",
            mouth_info.get("auxiliary_channel_count", 0),
        )
    )
    has_clustered_compound = bool(raw.get("包含岛岸复合湾口"))
    leak_seal_count = _as_int(raw.get("测漏通道封堵线数量"))
    if has_clustered_compound:
        bay_type = "headland_multichannel_clustered"
    elif leak_seal_count > 0:
        bay_type = "headland_single_with_leak_seals"
    elif method in {
        "stable_outer_connector_channel_bottleneck",
        "exterior_confluence_headland",
    }:
        bay_type = "narrow_connector_single_channel"
    else:
        bay_type = "headland_single"

    solver_status = str(raw.get("状态") or "")
    selection_status = str(
        mouth_info.get("main_bay_status")
        or mouth_info.get("selection_quality")
        or ""
    )
    if solver_status not in {"成功", "SUCCESS", "PASS"}:
        status = "FAILED"
    else:
        status = selection_status or "PASS"

    warnings: list[str] = []
    raw_warnings = raw.get("质量提示")
    if isinstance(raw_warnings, (list, tuple)):
        warnings.extend(str(item) for item in raw_warnings if item)
    elif raw_warnings:
        warnings.append(str(raw_warnings))
    warnings.extend(geometry_warnings)
    if status.startswith("REVIEW") or status in {
        "MULTI_CHANNEL_REQUIRED",
        "UNRESOLVED_MAIN_BAY",
    }:
        warnings.append(f"岬角求解器要求复核：{status}")
    if paths["boundary"] is None:
        warnings.append("求解器报告成功，但未找到最终海湾边界文件")

    route_reasons = config.get("route_reasons", [])
    candidate_scores = config.get("candidate_scores", {})
    return ExtractionResult(
        bay_name=str(raw.get("海湾名称") or bay_name),
        input_tif=str(input_tif.resolve()),
        detected_bay_type=str(
            bay_type
            if has_clustered_compound or leak_seal_count > 0
            else (config.get("detected_bay_type") or bay_type)
        ),
        selected_algorithm="headland_channel_v19",
        route_confidence=float(config.get("route_confidence", 0.0) or 0.0),
        route_reasons=_as_string_list(route_reasons),
        candidate_scores=_as_score_mapping(candidate_scores),
        status=status,
        solver_status=solver_status,
        quality_grade=(
            str(raw["质量等级"]) if raw.get("质量等级") is not None else None
        ),
        quality_score=_as_float(raw.get("综合得分")),
        method=method,
        output_dir=_existing(raw.get("输出文件夹")),
        boundary_path=paths["boundary"],
        water_polygon_path=paths["polygon"],
        mouth_line_path=paths["mouth"],
        control_line_path=paths["auxiliary"],
        preview_path=paths["preview"],
        artifacts=artifacts,
        area_km2=_as_float(raw.get("海湾面积_km2")),
        boundary_length_km=_as_float(raw.get("最终边界总长度_km")),
        mouth_length_km=_as_float(
            raw.get(
                "分组湾口线总长度_km",
                raw.get("复合湾口线长度_km", raw.get("湾口线长度_km")),
            )
        ),
        coastline_length_km=_as_float(raw.get("湾内海岸线长度_km")),
        mouth_water_ratio=_as_float(raw.get("湾口跨水比例")),
        water_fraction=_as_float(raw.get("水体比例")),
        land_overlap_ratio=_as_float(raw.get("陆地侵占率")),
        core_coverage=_as_float(mouth_info.get("core_coverage")),
        edge_touch_ratio=_as_float(raw.get("裁剪边污染比例")),
        auxiliary_channel_count=auxiliary_count,
        geometry_valid=geometry_valid,
        closed_boundary=closed_boundary,
        fallback_used=False,
        runtime_s=_as_float(raw.get("运行时间_s")),
        warnings=list(dict.fromkeys(warnings)),
        raw_metrics={
            "solver_family": "headland_channel",
            "solver_version": "headland_channel_v19",
            "mndwi_threshold": raw.get("MNDWI阈值"),
            "ocean_edges": raw.get("外海边"),
            "edge_water_ratios": raw.get("外海边水体比例"),
            "depth_width_ratio": raw.get("深宽比"),
            "compactness": raw.get("紧凑度"),
            "endpoint_gap_m": raw.get("湾口端点最大连接误差_m"),
            "headland_candidate_count": raw.get("岬角候选点数量"),
            "mouth_info": mouth_info,
            "mouth_side_info": raw.get("湾口分侧信息"),
            "coastal_fringe_regularization": raw.get("岸线规则化信息"),
            "coastal_mosaic_regularization": raw.get(
                "低置信岸带规则化信息"
            ),
            "compound_mouth": bool(raw.get("包含岛岸复合湾口")),
            "grouped_mouth": bool(raw.get("输出分组湾口线")),
            "independent_single_channel_count": raw.get(
                "独立单水道截断数量"
            ),
            "clustered_multi_channel_group_count": raw.get(
                "多水道复合组数量"
            ),
            "leak_channel_seal_count": leak_seal_count,
            "mouth_role": raw.get("湾口角色"),
            "mouth_geometry_semantics": (
                "independent_cuts_plus_group_local_island_shoreline"
                if raw.get("包含岛岸复合湾口")
                and raw.get("独立单水道截断数量", 0)
                else (
                    "water_cuts_plus_inner_island_shoreline"
                    if raw.get("包含岛岸复合湾口")
                    else "independent_water_cuts"
                )
            ),
        },
        raw_result=dict(raw),
    )


def solve_special_headland(
    input_tif: str | Path,
    output_dir: str | Path,
    bay_name: str,
    config: Mapping[str, Any] | None = None,
) -> ExtractionResult:
    """Run and normalise v19 for a confirmed or explicitly forced special type.

    ``config`` may contain ``base_overrides`` and ``solver_overrides`` for
    controlled experiments.  They are restored after the call.  By default a
    solver error becomes a ``FAILED`` result; set ``raise_on_error`` to re-raise.
    """
    settings: Mapping[str, Any] = config or {}
    source = Path(input_tif).expanduser()
    target_root = Path(output_dir).expanduser()
    resolved_name = str(bay_name or source.stem).strip()
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入 MNDWI 影像：{source}")
    if not resolved_name:
        raise ValueError("海湾名称不能为空")
    target_root.mkdir(parents=True, exist_ok=True)

    try:
        run_source, input_reprojected = _prepare_wgs84_input(
            source.resolve(),
            target_root.resolve(),
        )
        # The legacy solver's winning cut is module-global: protect the full run.
        with _SOLVER_LOCK:
            module = _load_vendor()
            base_module = module.base
            # Estuary/river-mouth handling is deliberately deferred in this
            # project.  Do not let the legacy default silently alter a scene.
            base_overrides = {
                "remove_estuary_channels": bool(
                    settings.get("remove_estuary_channels", False)
                ),
                "coastal_fringe_regularization": bool(
                    settings.get("coastal_fringe_regularization", True)
                ),
                "coastal_fringe_probe_radius_px": int(
                    settings.get("coastal_fringe_probe_radius_px", 2)
                ),
                "coastal_fringe_max_radius_px": int(
                    settings.get("coastal_fringe_max_radius_px", 12)
                ),
                "coastal_fringe_max_area_loss": float(
                    settings.get("coastal_fringe_max_area_loss", 0.13)
                ),
                "coastal_fringe_max_simplify_px": float(
                    settings.get("coastal_fringe_max_simplify_px", 3.0)
                ),
                "coastal_mosaic_regularization": bool(
                    settings.get("coastal_mosaic_regularization", True)
                ),
                "coastal_mosaic_min_low_confidence_ratio": float(
                    settings.get(
                        "coastal_mosaic_min_low_confidence_ratio", 0.14
                    )
                ),
                "coastal_mosaic_min_component_density_per_k": float(
                    settings.get(
                        "coastal_mosaic_min_component_density_per_k", 12.0
                    )
                ),
                "coastal_mosaic_max_largest_low_component_share": float(
                    settings.get(
                        "coastal_mosaic_max_largest_low_component_share", 0.25
                    )
                ),
                "coastal_mosaic_min_high_main_share": float(
                    settings.get("coastal_mosaic_min_high_main_share", 0.85)
                ),
                "coastal_mosaic_max_area_loss": float(
                    settings.get("coastal_mosaic_max_area_loss", 0.20)
                ),
                "coastal_mosaic_min_core_retention": float(
                    settings.get("coastal_mosaic_min_core_retention", 0.80)
                ),
                "coastal_mosaic_max_low_confidence_ratio": float(
                    settings.get(
                        "coastal_mosaic_max_low_confidence_ratio", 0.095
                    )
                ),
                **dict(settings.get("base_overrides") or {}),
            }
            with _temporary_attributes(
                base_module,
                base_overrides,
            ), _temporary_attributes(
                module,
                settings.get("solver_overrides"),
            ):
                raw = module.run_one(run_source, target_root, resolved_name)
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"岬角求解器返回了非字典结果：{type(raw).__name__}"
            )
        result = _normalise_success(raw, source, resolved_name, settings)
        if input_reprojected:
            result.artifacts["normalized_wgs84_input"] = str(
                run_source.resolve()
            )
            result.raw_metrics["input_reprojected_to_epsg4326"] = True
            result.warnings.append(
                "输入影像已在适配层重投影为 EPSG:4326 后运行岬角求解器"
            )
        return result
    except Exception as exc:
        if settings.get("raise_on_error"):
            raise
        return ExtractionResult(
            bay_name=resolved_name,
            input_tif=str(source.resolve()),
            detected_bay_type=str(
                settings.get("detected_bay_type") or "headland_channel"
            ),
            selected_algorithm="headland_channel_v19",
            route_confidence=float(
                settings.get("route_confidence", 0.0) or 0.0
            ),
            route_reasons=_as_string_list(settings.get("route_reasons")),
            candidate_scores=_as_score_mapping(settings.get("candidate_scores")),
            status="FAILED",
            solver_status="异常",
            output_dir=str(target_root.resolve()),
            errors=[f"{type(exc).__name__}: {exc}"],
            raw_metrics={
                "solver_family": "headland_channel",
                "solver_version": "headland_channel_v19",
            },
        )


__all__ = ["solve_special_headland"]
