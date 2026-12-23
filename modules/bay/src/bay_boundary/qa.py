# -*- coding: utf-8 -*-
"""Common geometry and raster QA for all bay-boundary solver outputs."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from rasterio.features import rasterize
from shapely.geometry import LineString, MultiLineString, Polygon, mapping
from shapely.ops import polygonize, unary_union

from .analyzer import RasterScene, load_mndwi_scene


DEFAULT_QA_CONFIG: dict[str, float] = {
    "minimum_water_fraction": 0.90,
    "maximum_land_overlap_ratio": 0.10,
    "maximum_edge_touch_ratio": 0.10,
    "minimum_mouth_water_ratio": 0.80,
    "maximum_mouth_boundary_outside_ratio": 0.02,
    "dual_winner_margin": 0.08,
}


def _clip01(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if not math.isfinite(number):
        number = default
    return float(min(1.0, max(0.0, number)))


def _candidate_dict(candidate: Any) -> dict[str, Any]:
    if isinstance(candidate, Mapping):
        result = dict(candidate)
    elif hasattr(candidate, "to_dict"):
        result = dict(candidate.to_dict())
    elif is_dataclass(candidate):
        result = asdict(candidate)
    elif hasattr(candidate, "__dict__"):
        result = dict(vars(candidate))
    else:
        raise TypeError("candidate must be a mapping or dataclass-like object")

    for nested_name in ("raw_result", "raw_metrics", "metrics"):
        nested = result.get(nested_name)
        if isinstance(nested, Mapping):
            for key, value in nested.items():
                result.setdefault(str(key), value)
    artifacts = result.get("artifacts")
    if isinstance(artifacts, Mapping):
        for key, value in artifacts.items():
            result.setdefault(str(key), value)
    return result


def _value(values: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        value = values.get(name)
        if value not in (None, ""):
            return value
    return default


def _qa_config(config: Mapping[str, Any] | None) -> dict[str, float]:
    result = dict(DEFAULT_QA_CONFIG)
    if config:
        nested = config.get("qa")
        source = nested if isinstance(nested, Mapping) else config
        for key in result:
            if key in source:
                result[key] = float(source[key])
    for key in (
        "minimum_water_fraction",
        "maximum_land_overlap_ratio",
        "maximum_edge_touch_ratio",
        "minimum_mouth_water_ratio",
        "maximum_mouth_boundary_outside_ratio",
    ):
        result[key] = max(result[key], 1e-6)
    result["dual_winner_margin"] = _clip01(result["dual_winner_margin"])
    return result


def _existing_path(
    values: Mapping[str, Any],
    names: Sequence[str],
    *,
    glob_patterns: Sequence[str] = (),
) -> Path | None:
    output_dir_value = _value(
        values, "output_dir", "输出文件夹", "输出目录", default=None
    )
    output_dir = Path(str(output_dir_value)) if output_dir_value else None
    for name in names:
        raw = values.get(name)
        if raw in (None, ""):
            continue
        path = Path(str(raw))
        if not path.is_absolute() and output_dir is not None:
            path = output_dir / path
        if path.exists():
            return path
    if output_dir is not None and output_dir.is_dir():
        for pattern in glob_patterns:
            matches = sorted(output_dir.glob(pattern))
            if matches:
                return matches[0]
    return None


def _resolve_artifacts(values: Mapping[str, Any]) -> dict[str, Path | None]:
    boundary = _existing_path(
        values,
        (
            "boundary_path",
            "output_boundary",
            "final_boundary",
            "输出边界",
            "最终边界",
            "最终海湾边界",
        ),
        glob_patterns=("*最终海湾边界.shp", "*最终闭合海湾边界.shp", "*边界_线.shp"),
    )
    polygon = _existing_path(
        values,
        (
            "water_polygon_path",
            "polygon_path",
            "output_polygon",
            "final_water_polygon",
            "输出水体面",
            "输出海湾水体面",
            "最终海湾水体面",
        ),
        glob_patterns=("*最终海湾水体面.shp", "*最终海湾边界_面.shp"),
    )
    mouth = _existing_path(
        values,
        (
            "mouth_line_path",
            "mouth_path",
            "output_mouth_line",
            "输出湾口线",
            "湾口线",
        ),
        glob_patterns=("*湾口线.shp",),
    )
    control = _existing_path(
        values,
        (
            "control_line_path",
            "island_control_line_path",
            "输出控制线",
            "岛链控制线",
        ),
        glob_patterns=("*岛链控制线.shp", "*外围限制线.shp"),
    )
    return {
        "boundary": boundary,
        "polygon": polygon,
        "mouth": mouth,
        "control": control,
    }


def _read_vector(path: Path, target_crs: Any = None) -> tuple[Any, Any]:
    """Return unary-unioned geometry and CRS, importing geopandas lazily."""

    try:
        import geopandas as gpd

        frame = gpd.read_file(path)
        if frame.empty:
            return None, frame.crs
        frame = frame[frame.geometry.notna() & (~frame.geometry.is_empty)]
        if frame.empty:
            return None, frame.crs
        if target_crs is not None and frame.crs is not None:
            try:
                if frame.crs != target_crs:
                    frame = frame.to_crs(target_crs)
            except Exception:
                pass
        return unary_union(list(frame.geometry)), frame.crs
    except ImportError:
        import fiona
        from shapely.geometry import shape

        geometries = []
        source_crs = None
        with fiona.open(path) as source:
            source_crs = source.crs_wkt or source.crs
            for feature in source:
                if feature.get("geometry"):
                    geometries.append(shape(feature["geometry"]))
        return (unary_union(geometries) if geometries else None), source_crs


def _polygon_from_geometry(geometry: Any) -> Any:
    if geometry is None or getattr(geometry, "is_empty", True):
        return None
    geom_type = getattr(geometry, "geom_type", "")
    if geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    try:
        polygons = list(polygonize(unary_union(geometry)))
    except Exception:
        polygons = []
    if not polygons:
        return None
    return unary_union(polygons)


def _geodesic_area_km2(geometry: Any, crs: Any) -> float:
    if geometry is None or geometry.is_empty:
        return 0.0
    try:
        crs_is_geographic = bool(getattr(crs, "is_geographic", False))
    except Exception:
        crs_is_geographic = False
    if crs_is_geographic:
        try:
            from pyproj import Geod

            geod = Geod(ellps="WGS84")
            # MultiPolygon 各部分的环方向可能不一致。先求和再取绝对值会
            # 让方向相反的合法岛间水体彼此抵消，因此必须逐面取绝对值。
            polygon_parts = (
                list(geometry.geoms)
                if geometry.geom_type == "MultiPolygon"
                else [geometry]
            )
            area_m2 = 0.0
            for part in polygon_parts:
                if part.geom_type != "Polygon":
                    continue
                signed_area, _ = geod.geometry_area_perimeter(part)
                area_m2 += abs(float(signed_area))
            return float(area_m2 / 1_000_000.0)
        except Exception:
            return 0.0
    try:
        factor = 1.0
        unit_factor = getattr(crs, "linear_units_factor", None)
        if isinstance(unit_factor, tuple):
            factor = float(unit_factor[-1])
        elif unit_factor:
            factor = float(unit_factor)
        return float(abs(geometry.area) * factor * factor / 1_000_000.0)
    except Exception:
        return 0.0


def _raster_mask(geometry: Any, scene: RasterScene) -> np.ndarray:
    if geometry is None or geometry.is_empty:
        return np.zeros_like(scene.valid, dtype=bool)
    return rasterize(
        [(mapping(geometry), 1)],
        out_shape=scene.valid.shape,
        transform=scene.transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)


def _line_mask(geometry: Any, scene: RasterScene) -> np.ndarray:
    if geometry is None or geometry.is_empty:
        return np.zeros_like(scene.valid, dtype=bool)
    return rasterize(
        [(mapping(geometry), 1)],
        out_shape=scene.valid.shape,
        transform=scene.transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)


def _water_coverage(polygon_geometry: Any, scene: RasterScene) -> tuple[float | None, float | None]:
    inside = _raster_mask(polygon_geometry, scene) & scene.valid
    if not inside.any():
        return None, None
    water_fraction = float(scene.water[inside].mean())
    return water_fraction, float(1.0 - water_fraction)


def _edge_touch_ratio(boundary_geometry: Any, scene: RasterScene) -> float | None:
    boundary_pixels = _line_mask(boundary_geometry, scene)
    count = int(boundary_pixels.sum())
    if not count:
        return None
    h, w = boundary_pixels.shape
    band = max(2, int(round(min(h, w) * 0.015)))
    edge = np.zeros_like(boundary_pixels, dtype=bool)
    edge[:band, :] = True
    edge[-band:, :] = True
    edge[:, :band] = True
    edge[:, -band:] = True
    return float((boundary_pixels & edge).sum() / count)


def _mouth_water_ratio(mouth_geometry: Any, scene: RasterScene) -> float | None:
    mouth_pixels = _line_mask(mouth_geometry, scene) & scene.valid
    count = int(mouth_pixels.sum())
    if not count:
        return None
    return float(scene.water[mouth_pixels].mean())


def _algorithm_name(values: Mapping[str, Any], explicit: str | None) -> str:
    return str(
        explicit
        or _value(
            values,
            "selected_algorithm",
            "algorithm",
            "solver",
            "method_family",
            default="",
        )
        or ""
    )


def evaluate_candidate(
    candidate: Any,
    *,
    input_tif: str | Path | None = None,
    scene: RasterScene | None = None,
    algorithm: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one normalized or legacy solver result.

    Missing mouth geometry is not a failure for an island-chain result because
    its outer control boundary may be represented by several segments rather
    than one semantic mouth line.
    """

    values = _candidate_dict(candidate)
    cfg = _qa_config(config)
    solver = _algorithm_name(values, algorithm)
    island_solver = "island" in solver.lower()
    compound_mouth = bool(_value(values, "compound_mouth", default=False))
    mouth_geometry_semantics = str(
        _value(
            values,
            "mouth_geometry_semantics",
            default=(
                "water_cuts_plus_inner_island_shoreline"
                if compound_mouth
                else "single_water_cut"
            ),
        )
    )
    artifacts = _resolve_artifacts(values)
    warnings: list[str] = []
    errors: list[str] = []

    raster_path = input_tif or _value(
        values, "input_tif", "input_image", "输入影像", default=None
    )
    if scene is None and raster_path:
        try:
            scene = load_mndwi_scene(
                raster_path,
                max_analysis_size=1800,
                edge_band_ratio=0.02,
            )
        except Exception as error:
            warnings.append(f"无法加载输入影像进行栅格质检：{type(error).__name__}: {error}")

    target_crs = scene.crs if scene is not None else None
    boundary_geometry = None
    boundary_crs = None
    polygon_geometry = None
    polygon_crs = None
    mouth_geometry = None

    if artifacts["boundary"] is not None:
        try:
            boundary_geometry, boundary_crs = _read_vector(
                artifacts["boundary"], target_crs
            )
        except Exception as error:
            errors.append(f"边界文件读取失败：{type(error).__name__}: {error}")
    if artifacts["polygon"] is not None:
        try:
            polygon_geometry, polygon_crs = _read_vector(
                artifacts["polygon"], target_crs
            )
        except Exception as error:
            errors.append(f"水体面文件读取失败：{type(error).__name__}: {error}")
    if artifacts["mouth"] is not None:
        try:
            mouth_geometry, _ = _read_vector(artifacts["mouth"], target_crs)
        except Exception as error:
            warnings.append(f"湾口线读取失败：{type(error).__name__}: {error}")

    if polygon_geometry is None:
        polygon_geometry = _polygon_from_geometry(boundary_geometry)
        polygon_crs = boundary_crs
    if boundary_geometry is None and polygon_geometry is not None:
        boundary_geometry = polygon_geometry.boundary
        boundary_crs = polygon_crs

    boundary_line_closed = None
    if boundary_geometry is not None and not getattr(boundary_geometry, "is_empty", True):
        if boundary_geometry.geom_type == "LineString":
            boundary_line_closed = bool(boundary_geometry.is_closed)
        elif boundary_geometry.geom_type == "MultiLineString":
            boundary_line_closed = bool(
                boundary_geometry.geoms
                and all(g.is_closed for g in boundary_geometry.geoms)
            )
        else:
            boundary_line_closed = False

    geometry_exists = bool(
        boundary_geometry is not None
        and not getattr(boundary_geometry, "is_empty", True)
    )
    geometry_valid = bool(
        geometry_exists
        and getattr(boundary_geometry, "is_valid", False)
        and (
            polygon_geometry is None
            or getattr(polygon_geometry, "is_valid", False)
        )
    )
    closed_boundary = bool(
        polygon_geometry is not None
        and not getattr(polygon_geometry, "is_empty", True)
        and getattr(polygon_geometry, "is_valid", False)
    )

    mouth_boundary_outside_ratio = None
    if (
        not island_solver
        and mouth_geometry is not None
        and boundary_geometry is not None
        and not getattr(mouth_geometry, "is_empty", True)
        and not getattr(boundary_geometry, "is_empty", True)
    ):
        scale = max(
            abs(float(value))
            for value in [*boundary_geometry.bounds, *mouth_geometry.bounds]
        )
        tolerance = max(scale * 1e-10, 1e-9)
        outside_length = mouth_geometry.difference(
            boundary_geometry.buffer(tolerance)
        ).length
        mouth_boundary_outside_ratio = _clip01(
            outside_length / max(mouth_geometry.length, tolerance)
        )

    if not geometry_exists:
        errors.append("未找到可读取的最终边界几何")
    elif not geometry_valid:
        errors.append("最终边界或水体面几何无效")
    if geometry_exists and not closed_boundary:
        errors.append("最终边界未形成可 polygonize 的闭合面")

    area_km2 = _geodesic_area_km2(
        polygon_geometry, polygon_crs or boundary_crs or target_crs
    )
    if area_km2 <= 0:
        supplied_area = _value(
            values, "area_km2", "海湾面积_km2", "面积_km2", default=None
        )
        if supplied_area is not None:
            try:
                area_km2 = max(0.0, float(supplied_area))
            except (TypeError, ValueError):
                area_km2 = 0.0
    if closed_boundary and area_km2 <= 0:
        errors.append("闭合几何面积为零或无法计算")

    water_fraction = None
    land_overlap = None
    edge_touch = None
    mouth_water = None
    if scene is not None:
        water_fraction, land_overlap = _water_coverage(polygon_geometry, scene)
        edge_touch = _edge_touch_ratio(boundary_geometry, scene)
        if mouth_geometry is not None:
            mouth_water = _mouth_water_ratio(mouth_geometry, scene)

    if water_fraction is None:
        supplied = _value(
            values, "water_fraction", "水体比例", default=None
        )
        water_fraction = (
            _clip01(supplied) if supplied is not None else None
        )
    if land_overlap is None:
        supplied = _value(
            values, "land_overlap_ratio", "land_overlap", "陆地侵占率", default=None
        )
        land_overlap = _clip01(supplied) if supplied is not None else (
            1.0 - water_fraction if water_fraction is not None else None
        )
    if edge_touch is None:
        supplied = _value(
            values, "edge_touch_ratio", "裁剪边污染比例", default=None
        )
        edge_touch = _clip01(supplied) if supplied is not None else None
    if mouth_water is None:
        supplied = _value(
            values, "mouth_water_ratio", "湾口跨水比例", default=None
        )
        mouth_water = _clip01(supplied) if supplied is not None else None
    supplied_core = _value(values, "core_coverage", default=None)
    core_coverage = (
        _clip01(supplied_core) if supplied_core is not None else None
    )
    water_area_fraction = None
    if scene is not None and area_km2 > 0:
        scene_water_area_m2 = float(scene.water.sum()) * float(
            scene.pixel_area_m2
        )
        if scene_water_area_m2 > 0:
            water_area_fraction = _clip01(
                area_km2 * 1_000_000.0 / scene_water_area_m2
            )

    if water_fraction is None:
        warnings.append("缺少水体面覆盖率，无法完整核验边界是否包入陆地")
    elif water_fraction < cfg["minimum_water_fraction"]:
        warnings.append(
            f"水体覆盖率 {water_fraction:.3f} 低于阈值 "
            f"{cfg['minimum_water_fraction']:.3f}"
        )
    if land_overlap is not None and land_overlap > cfg["maximum_land_overlap_ratio"]:
        warnings.append(
            f"陆地侵占率 {land_overlap:.3f} 高于阈值 "
            f"{cfg['maximum_land_overlap_ratio']:.3f}"
        )
    if edge_touch is None:
        warnings.append("缺少裁剪边污染指标")
    elif edge_touch > cfg["maximum_edge_touch_ratio"]:
        warnings.append(
            f"边界贴近影像边缘比例 {edge_touch:.3f} 高于阈值 "
            f"{cfg['maximum_edge_touch_ratio']:.3f}"
        )

    if mouth_geometry is None and mouth_water is None:
        if island_solver:
            warnings.append("岛链型结果未提供单一湾口线；按外围控制边界处理，不作失败扣分")
        else:
            warnings.append("岬角通道结果缺少湾口线，不能核验跨陆风险")
    elif (
        not compound_mouth
        and mouth_water is not None
        and mouth_water < cfg["minimum_mouth_water_ratio"]
    ):
        warnings.append(
            f"湾口线跨水比例 {mouth_water:.3f} 低于阈值 "
            f"{cfg['minimum_mouth_water_ratio']:.3f}"
        )
    if (
        mouth_boundary_outside_ratio is not None
        and mouth_boundary_outside_ratio
        > cfg["maximum_mouth_boundary_outside_ratio"]
    ):
        warnings.append(
            f"正式湾口线有 {mouth_boundary_outside_ratio:.3f} 的长度不属于最终海湾边界，"
            f"高于阈值 {cfg['maximum_mouth_boundary_outside_ratio']:.3f}"
        )

    land_crossing_risk = (
        float(1.0 - mouth_water) if mouth_water is not None else None
    )
    if compound_mouth:
        # 复合湾口按定义包含岛屿内侧岸线，不能再用“全线跨水率”判断穿陆。
        land_crossing_risk = None
    fatal = bool(errors)
    review = False
    if water_fraction is not None and water_fraction < cfg["minimum_water_fraction"]:
        review = True
    if land_overlap is not None and land_overlap > cfg["maximum_land_overlap_ratio"]:
        review = True
    if edge_touch is not None and edge_touch > cfg["maximum_edge_touch_ratio"]:
        review = True
    if (
        not compound_mouth
        and mouth_water is not None
        and mouth_water < cfg["minimum_mouth_water_ratio"]
    ):
        review = True
    if not island_solver and mouth_geometry is None and mouth_water is None:
        review = True
    if (
        mouth_boundary_outside_ratio is not None
        and mouth_boundary_outside_ratio
        > cfg["maximum_mouth_boundary_outside_ratio"]
    ):
        review = True

    status = "FAIL" if fatal else ("REVIEW" if review else "PASS")
    existence_score = 1.0 if geometry_exists else 0.0
    validity_score = 1.0 if geometry_valid else 0.0
    closure_score = 1.0 if closed_boundary else 0.0
    area_score = 1.0 if area_km2 > 0 else 0.0
    water_score = (
        _clip01(water_fraction / cfg["minimum_water_fraction"])
        if water_fraction is not None
        else 0.65
    )
    edge_score = (
        _clip01(1.0 - edge_touch / max(cfg["maximum_edge_touch_ratio"], 1e-6))
        if edge_touch is not None
        else 0.65
    )
    land_score = (
        _clip01(1.0 - land_overlap / max(cfg["maximum_land_overlap_ratio"], 1e-6))
        if land_overlap is not None
        else 0.65
    )
    if compound_mouth:
        # 水道切口已由最小必要切断验证；岸线连接段不应降低跨水得分。
        mouth_score = 1.0
    elif mouth_water is not None:
        mouth_score = _clip01(mouth_water / cfg["minimum_mouth_water_ratio"])
    elif island_solver:
        # No deduction: an island-chain boundary has no obligation to expose
        # one semantic mouth segment.
        mouth_score = 1.0
    else:
        mouth_score = 0.50
    qa_score = _clip01(
        0.13 * existence_score
        + 0.14 * validity_score
        + 0.16 * closure_score
        + 0.07 * area_score
        + 0.18 * water_score
        + 0.10 * edge_score
        + 0.10 * land_score
        + 0.12 * mouth_score
    )

    return {
        "status": status,
        "qa_passed": status == "PASS",
        "qa_score": round(qa_score, 6),
        "selected_algorithm": solver,
        "geometry_exists": geometry_exists,
        "geometry_valid": geometry_valid,
        "closed_boundary": closed_boundary,
        "boundary_line_closed": boundary_line_closed,
        "area_km2": round(float(area_km2), 6),
        "water_coverage": (
            round(float(water_fraction), 6)
            if water_fraction is not None
            else None
        ),
        "water_fraction": (
            round(float(water_fraction), 6)
            if water_fraction is not None
            else None
        ),
        "land_overlap_ratio": (
            round(float(land_overlap), 6)
            if land_overlap is not None
            else None
        ),
        "edge_touch_ratio": (
            round(float(edge_touch), 6) if edge_touch is not None else None
        ),
        "mouth_water_ratio": (
            round(float(mouth_water), 6) if mouth_water is not None else None
        ),
        "mouth_boundary_outside_ratio": (
            round(float(mouth_boundary_outside_ratio), 6)
            if mouth_boundary_outside_ratio is not None
            else None
        ),
        "mouth_geometry_semantics": mouth_geometry_semantics,
        "core_coverage": (
            round(float(core_coverage), 6)
            if core_coverage is not None
            else None
        ),
        "scene_water_area_fraction": (
            round(float(water_area_fraction), 6)
            if water_area_fraction is not None
            else None
        ),
        "land_crossing_risk": (
            round(float(land_crossing_risk), 6)
            if land_crossing_risk is not None
            else None
        ),
        "boundary_path": (
            str(artifacts["boundary"]) if artifacts["boundary"] else None
        ),
        "water_polygon_path": (
            str(artifacts["polygon"]) if artifacts["polygon"] else None
        ),
        "mouth_line_path": (
            str(artifacts["mouth"]) if artifacts["mouth"] else None
        ),
        "control_line_path": (
            str(artifacts["control"]) if artifacts["control"] else None
        ),
        "warnings": warnings,
        "errors": errors,
    }


def rank_candidates(
    candidates: Iterable[Any],
    *,
    input_tif: str | Path | None = None,
    scene: RasterScene | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[Any | None, list[dict[str, Any]]]:
    """Evaluate and rank dual-run candidates using the same QA contract."""

    candidate_list = list(candidates)
    reports: list[dict[str, Any]] = []
    if scene is None and input_tif is not None:
        try:
            scene = load_mndwi_scene(
                input_tif,
                max_analysis_size=1800,
                edge_band_ratio=0.02,
            )
        except Exception:
            scene = None

    for index, candidate in enumerate(candidate_list):
        candidate_values = _candidate_dict(candidate)
        report = evaluate_candidate(
            candidate,
            input_tif=input_tif,
            scene=scene,
            config=config,
        )
        report["candidate_index"] = index
        solver_status = str(
            _value(
                candidate_values,
                "status",
                "solver_status",
                "状态",
                default="",
            )
            or ""
        ).upper()
        candidate_errors = list(candidate_values.get("errors") or [])
        if candidate_errors or solver_status in {
            "FAILED",
            "FAIL",
            "ERROR",
            "异常",
        }:
            effective_status = "FAIL"
        elif (
            solver_status.startswith("REVIEW")
            or solver_status
            in {
                "MULTI_CHANNEL_REQUIRED",
                "UNRESOLVED_MAIN_BAY",
            }
        ):
            effective_status = (
                "FAIL" if report["status"] == "FAIL" else "REVIEW"
            )
        else:
            effective_status = str(report["status"])
        report["solver_result_status"] = solver_status
        report["effective_status"] = effective_status
        selected_algorithm = str(
            _value(
                candidate_values,
                "selected_algorithm",
                default=report.get("selected_algorithm", ""),
            )
        ).lower()
        family = (
            "island_chain"
            if "island" in selected_algorithm
            else "headland_channel"
        )
        candidate_scores = candidate_values.get("candidate_scores")
        if isinstance(candidate_scores, Mapping):
            route_compatibility = _clip01(
                candidate_scores.get(family, 0.5),
                default=0.5,
            )
        else:
            route_compatibility = 0.5
        core_support = (
            _clip01(report["core_coverage"])
            if report.get("core_coverage") is not None
            else 0.65
        )
        area_support = (
            _clip01(
                float(report["scene_water_area_fraction"]) / 0.01
            )
            if report.get("scene_water_area_fraction") is not None
            else 0.65
        )
        selection_score = _clip01(
            0.72 * float(report["qa_score"])
            + 0.10 * core_support
            + 0.12 * route_compatibility
            + 0.06 * area_support
        )
        report["route_compatibility"] = round(route_compatibility, 6)
        report["selection_score"] = round(selection_score, 6)
        reports.append(report)

    if not reports:
        return None, []
    status_rank = {"PASS": 2, "REVIEW": 1, "FAIL": 0}
    ordered = sorted(
        reports,
        key=lambda report: (
            status_rank.get(str(report["effective_status"]), -1),
            # When both solvers are conservatively marked for review, a
            # candidate that actually passes the shared geometric/water QA
            # must outrank one that still fails those common checks.  Route
            # priors remain a tie-breaker inside the same QA class.
            status_rank.get(str(report["status"]), -1),
            float(report["selection_score"]),
            float(report["qa_score"]),
            float(report.get("water_fraction") or 0.0),
            -float(report.get("edge_touch_ratio") or 0.0),
        ),
        reverse=True,
    )
    winner_report = ordered[0]
    winner_index = int(winner_report["candidate_index"])
    return candidate_list[winner_index], reports


def choose_best_candidate(
    candidates: Iterable[Any],
    *,
    input_tif: str | Path | None = None,
    scene: RasterScene | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[Any | None, list[dict[str, Any]]]:
    """Alias with pipeline-oriented naming."""

    return rank_candidates(
        candidates,
        input_tif=input_tif,
        scene=scene,
        config=config,
    )


__all__ = [
    "DEFAULT_QA_CONFIG",
    "choose_best_candidate",
    "evaluate_candidate",
    "rank_candidates",
]
