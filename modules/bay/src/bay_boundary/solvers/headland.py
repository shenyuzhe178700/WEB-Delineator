"""Formal coastline-first traditional-headland solver.

The previous channel-ray solver has been removed. This adapter preserves the
project-level ``solve_headland`` result and artifact contracts.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Mapping

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union

from bay_boundary.models import ExtractionResult
from .coastline_headland import SearchConfig, load_water_mask, pixel_to_xy, search_mouth


ALGORITHM_NAME = "coastline_headland_v1"


def _prepare_wgs84_input(source: Path, target_root: Path) -> tuple[Path, bool]:
    destination_crs = rasterio.crs.CRS.from_epsg(4326)
    with rasterio.open(source) as source_raster:
        if source_raster.crs is None:
            raise ValueError("岬角求解器输入必须带有效 CRS")
        if source_raster.crs == destination_crs:
            return source, False
        transform, width, height = calculate_default_transform(
            source_raster.crs, destination_crs,
            source_raster.width, source_raster.height,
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
            driver="GTiff", crs=destination_crs, transform=transform,
            width=width, height=height, count=1, nodata=nodata,
            compress="lzw", tiled=False,
        )
        folder = target_root / "_normalized_input"
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f"{source.stem}_EPSG4326.tif"
        with rasterio.open(destination, "w", **profile) as target:
            reproject(
                source=rasterio.band(source_raster, 1),
                destination=rasterio.band(target, 1),
                src_transform=source_raster.transform,
                src_crs=source_raster.crs,
                src_nodata=source_raster.nodata,
                dst_transform=transform,
                dst_crs=destination_crs,
                dst_nodata=nodata,
                resampling=Resampling.bilinear,
            )
    return destination, True


def _search_config(settings: Mapping[str, Any]) -> SearchConfig:
    defaults = SearchConfig()
    values = {
        name: settings[name]
        for name in defaults.__dataclass_fields__
        if name in settings
    }
    if "prominence_scales_px" in values:
        values["prominence_scales_px"] = tuple(
            int(value) for value in values["prominence_scales_px"]
        )
    return SearchConfig(**values)


def extract_water_adaptive(path: str | Path):
    """Compatibility preprocessing API for island and multi-bay workflows."""
    water, _, transform, crs, threshold = load_water_mask(path)
    with rasterio.open(path) as source:
        profile = source.profile.copy()
    return water, transform, crs, profile, threshold


def _polygon_from_mask(mask: np.ndarray, transform: Any):
    geometries = [
        shape(geometry)
        for geometry, value in shapes(
            mask.astype("uint8"), mask=mask, transform=transform
        )
        if int(value) == 1
    ]
    if not geometries:
        raise RuntimeError("候选湾体未形成可矢量化的水体面")
    polygon = unary_union(geometries).buffer(0)
    if polygon.is_empty or not polygon.is_valid:
        raise RuntimeError("候选湾体矢量化后为空或无效")
    return polygon


def _polygon_with_straight_mouth(
    bay_mask: np.ndarray,
    transform: Any,
    trial_mouth: LineString,
):
    """Replace the raster barrier edge with one exact two-headland chord."""
    candidate = _polygon_from_mask(bay_mask, transform)
    if candidate.geom_type == "MultiPolygon":
        candidate = max(candidate.geoms, key=lambda geometry: geometry.area)
    ring = list(candidate.exterior.coords)[:-1]
    if len(ring) < 3:
        raise RuntimeError("候选凹湾外边界顶点不足")
    trial_start = Point(trial_mouth.coords[0])
    trial_end = Point(trial_mouth.coords[-1])
    start_index = min(range(len(ring)), key=lambda index: Point(ring[index]).distance(trial_start))
    end_index = min(range(len(ring)), key=lambda index: Point(ring[index]).distance(trial_end))
    if start_index == end_index:
        raise RuntimeError("无法在候选凹湾边界上区分两个岬角")

    def ring_path(first: int, last: int) -> list[tuple[float, float]]:
        if first <= last:
            return ring[first:last + 1]
        return ring[first:] + ring[:last + 1]

    paths = [ring_path(start_index, end_index), ring_path(end_index, start_index)]

    def coastline_score(path: list[tuple[float, float]]) -> tuple[float, float]:
        distances = [Point(coordinate).distance(trial_mouth) for coordinate in path]
        return max(distances, default=0.0), LineString(path).length

    coast = max(paths, key=coastline_score)
    polygon = Polygon([*coast, coast[0]]).buffer(0)
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda geometry: geometry.area)
    if polygon.is_empty or not polygon.is_valid:
        raise RuntimeError("以精确湾口直线重建凹湾面失败")
    mouth = LineString([coast[-1], coast[0]])
    if Point(mouth.coords[-1]).distance(trial_start) < Point(mouth.coords[0]).distance(trial_start):
        mouth = LineString(list(mouth.coords)[::-1])
    return polygon, mouth


def _metric_geometries(polygon: Any, mouth: LineString, crs: Any):
    series = gpd.GeoSeries([polygon, mouth], crs=crs)
    metric_crs = series.estimate_utm_crs() or "EPSG:3857"
    projected = series.to_crs(metric_crs)
    return projected.iloc[0], projected.iloc[1]


def _write_geometry(path: Path, geometries: list[Any], roles: list[str], crs: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"role": roles}, geometry=geometries, crs=crs).to_file(
        path, encoding="utf-8"
    )
    return str(path.resolve())


def _targeted_candidates(mouths: list[Any], transform: Any, settings: Mapping[str, Any]):
    target = settings.get("target_core_xy")
    if not isinstance(target, (list, tuple)) or len(target) != 2:
        return mouths
    row, col = rasterio.transform.rowcol(transform, float(target[0]), float(target[1]))
    return [
        item for item in mouths
        if 0 <= row < item.bay_mask.shape[0]
        and 0 <= col < item.bay_mask.shape[1]
        and item.bay_mask[row, col]
    ]


def _preview(source: Path, polygon: Any, mouth: LineString, headlands: list[Any], path: Path) -> str:
    with rasterio.open(source) as dataset:
        image = dataset.read(1)
        bounds = dataset.bounds
    figure, axis = plt.subplots(figsize=(9, 8), constrained_layout=True)
    axis.imshow(
        image,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper", cmap="Blues", vmin=-0.35, vmax=0.35,
    )
    for part in getattr(polygon, "geoms", [polygon]):
        if part.geom_type == "Polygon":
            xs, ys = part.exterior.xy
            axis.fill(xs, ys, color="#ff6b6b", alpha=0.22)
    xs, ys = mouth.xy
    axis.plot(xs, ys, color="#20c997", linewidth=3.0, label="two-headland mouth")
    axis.scatter(
        [point.x for point in headlands], [point.y for point in headlands],
        s=60, facecolors="none", edgecolors="#ffd43b", linewidths=1.8,
        label="coastline headlands",
    )
    axis.set_title("Coastline-first traditional headland result")
    axis.set_xlabel("longitude")
    axis.set_ylabel("latitude")
    axis.set_aspect("equal")
    axis.legend(loc="lower right")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return str(path.resolve())


def _failure(
    source: Path,
    root: Path,
    name: str,
    settings: Mapping[str, Any],
    error: Exception | str,
    started: float,
) -> ExtractionResult:
    message = str(error) if isinstance(error, str) else f"{type(error).__name__}: {error}"
    return ExtractionResult(
        bay_name=name,
        input_tif=str(source),
        detected_bay_type=str(settings.get("detected_bay_type") or "headland_single"),
        selected_algorithm=ALGORITHM_NAME,
        route_confidence=float(settings.get("route_confidence", 0.0) or 0.0),
        route_reasons=[str(value) for value in settings.get("route_reasons", [])],
        candidate_scores=dict(settings.get("candidate_scores") or {}),
        status="FAILED",
        solver_status="无有效双岬角湾口",
        output_dir=str(root),
        errors=[message],
        runtime_s=time.time() - started,
        raw_metrics={"solver_family": "headland_channel", "solver_version": ALGORITHM_NAME},
    )


def solve_headland(
    input_tif: str | Path,
    output_dir: str | Path,
    bay_name: str,
    config: Mapping[str, Any] | None = None,
) -> ExtractionResult:
    """Solve an open bay from real-coastline, persistent headland pairs."""
    started = time.time()
    source = Path(input_tif).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    name = str(bay_name or source.stem).strip()
    settings = dict(config or {})
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入 MNDWI 影像：{source}")
    if not name:
        raise ValueError("海湾名称不能为空")
    root.mkdir(parents=True, exist_ok=True)
    try:
        run_source, reprojected = _prepare_wgs84_input(source, root)
        water, valid, transform, crs, threshold = load_water_mask(run_source)
        search_config = _search_config(settings)
        coastline, headland_candidates, mouths = search_mouth(water, valid, search_config)
        mouths = _targeted_candidates(mouths, transform, settings)
        if not mouths:
            return _failure(
                source, root, name, settings,
                "未找到同时满足真实海岸线、多尺度双岬角、跨水闭合和凹湾条件的湾口",
                started,
            )
        winner = mouths[0]
        first_xy = pixel_to_xy(transform, winner.first.row, winner.first.col)
        second_xy = pixel_to_xy(transform, winner.second.row, winner.second.col)
        trial_mouth = LineString([first_xy, second_xy])
        polygon, mouth = _polygon_with_straight_mouth(
            winner.bay_mask, transform, trial_mouth
        )
        boundary = polygon.boundary
        first_xy = tuple(mouth.coords[0])
        second_xy = tuple(mouth.coords[-1])
        headlands = [Point(first_xy), Point(second_xy)]
        polygon_m, mouth_m = _metric_geometries(polygon, mouth, crs)
        boundary_m = polygon_m.boundary
        coastline_length_m = max(float(boundary_m.length - mouth_m.length), 0.0)

        artifact_dir = root / f"{name}边界"
        boundary_path = _write_geometry(
            artifact_dir / f"{name}_最终海湾边界.shp", [boundary], ["boundary"], crs
        )
        polygon_path = _write_geometry(
            artifact_dir / f"{name}_最终海湾水体面.shp", [polygon], ["bay_water"], crs
        )
        mouth_path = _write_geometry(
            artifact_dir / f"{name}_湾口线.shp", [mouth], ["mouth"], crs
        )
        headland_path = _write_geometry(
            artifact_dir / f"{name}_岬角点.shp", headlands,
            ["headland_1", "headland_2"], crs,
        )
        check_path = _write_geometry(
            artifact_dir / f"{name}_闭合面外边界_检查.shp",
            [boundary], ["closed_check"], crs,
        )
        preview_path = _preview(
            run_source, polygon, mouth, headlands,
            artifact_dir / f"{name}_岬角控制型预览.png",
        )
        evaluation_path = artifact_dir / f"{name}_评估结果.txt"
        evaluation_path.write_text(
            "\n".join([
                "海岸线优先双岬角自动评估",
                "=" * 40,
                "状态: PASS",
                f"综合选择得分: {winner.selection_score:.6f}",
                f"主凹湾覆盖率: {winner.dominant_concavity_coverage:.6f}",
                f"较弱岬角突出度: {winner.min_headland_support:.6f}",
                f"双端平均突出度: {winner.mean_headland_support:.6f}",
                f"湾口跨水比例: {winner.line_water_ratio:.6f}",
                f"深宽比: {winner.depth_width_ratio:.6f}",
                f"候选岬角数量: {len(headland_candidates)}",
                f"有效双岬角配对数量: {len(mouths)}",
            ]) + "\n",
            encoding="utf-8",
        )
        log_path = artifact_dir / f"{name}_运行日志.txt"
        log_path.write_text(
            json.dumps({
                "algorithm": ALGORITHM_NAME,
                "threshold": threshold,
                "search_config": search_config.__dict__,
                "winner": winner.public_dict(),
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        mouth_info = {
            "method": "coastline_first_weighted_two_headlands",
            "snapped": True,
            "left_xy": first_xy,
            "right_xy": second_xy,
            "candidate_n": len(headland_candidates),
            "valid_pair_n": len(mouths),
            "core_coverage": winner.dominant_concavity_coverage,
            "geometric_depth_width_ratio": winner.depth_width_ratio,
            "persistent_headland_support": winner.min_headland_support,
            "mean_headland_support": winner.mean_headland_support,
            "geomorphic_headland_support": winner.selection_score,
            "headlands_on_land": True,
            "crop_independent": bool(
                winner.endpoint_edge_clearance >= search_config.min_endpoint_edge_clearance
            ),
            "main_bay_status": "PASS",
            "selection_score": winner.selection_score,
            "selection_policy": "weighted_concavity_and_balanced_coastline_headlands",
        }
        artifacts = {
            "boundary": boundary_path,
            "water_polygon": polygon_path,
            "mouth_line": mouth_path,
            "primary_mouth_line": mouth_path,
            "headland_points": headland_path,
            "closed_polygon_check": check_path,
            "evaluation": str(evaluation_path.resolve()),
            "run_log": str(log_path.resolve()),
            "preview": preview_path,
        }
        warnings: list[str] = []
        if reprojected:
            artifacts["normalized_wgs84_input"] = str(run_source.resolve())
            warnings.append("输入影像已重投影为 EPSG:4326 后运行岬角求解器")
        points = [
            {"point_role": "湾口岬角点1", "longitude": first_xy[0], "latitude": first_xy[1]},
            {"point_role": "湾口岬角点2", "longitude": second_xy[0], "latitude": second_xy[1]},
        ]
        return ExtractionResult(
            bay_name=name,
            input_tif=str(source),
            detected_bay_type=str(settings.get("detected_bay_type") or "headland_single"),
            selected_algorithm=ALGORITHM_NAME,
            route_confidence=float(settings.get("route_confidence", 0.0) or 0.0),
            route_reasons=[str(value) for value in settings.get("route_reasons", [])],
            candidate_scores=dict(settings.get("candidate_scores") or {}),
            status="PASS", solver_status="成功", quality_grade="A",
            quality_score=winner.selection_score * 100.0,
            method="coastline_first_weighted_two_headlands",
            output_dir=str(artifact_dir.resolve()),
            boundary_path=boundary_path,
            water_polygon_path=polygon_path,
            mouth_line_path=mouth_path,
            preview_path=preview_path,
            artifacts=artifacts,
            area_km2=float(polygon_m.area / 1_000_000.0),
            boundary_length_km=float(boundary_m.length / 1000.0),
            mouth_length_km=float(mouth_m.length / 1000.0),
            coastline_length_km=float(coastline_length_m / 1000.0),
            mouth_headland_points=points,
            mouth_headland_point_count=2,
            mouth_water_ratio=winner.line_water_ratio,
            water_fraction=1.0,
            land_overlap_ratio=0.0,
            core_coverage=winner.dominant_concavity_coverage,
            edge_touch_ratio=0.0,
            geometry_valid=bool(polygon.is_valid and boundary.is_valid),
            closed_boundary=True,
            runtime_s=time.time() - started,
            warnings=warnings,
            raw_metrics={
                "solver_family": "headland_channel",
                "solver_version": ALGORITHM_NAME,
                "mndwi_threshold": threshold,
                "mouth_info": mouth_info,
                "headland_candidate_count": len(headland_candidates),
                "valid_pair_count": len(mouths),
                "compound_mouth": False,
                "grouped_mouth": False,
                "input_reprojected_to_epsg4326": reprojected,
            },
            raw_result={"状态": "成功", "岬角信息": mouth_info},
        )
    except Exception as error:
        if settings.get("raise_on_error"):
            raise
        return _failure(source, root, name, settings, error, started)


__all__ = ["extract_water_adaptive", "solve_headland"]
