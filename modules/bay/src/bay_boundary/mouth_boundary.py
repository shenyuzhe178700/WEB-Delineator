"""Reconcile a single headland mouth with the final bay boundary.

The solver's candidate line is a trial cut. A formal mouth is derived only
after the final water polygon exists and is an exact subset of its boundary.
Clustered/compound mouths remain under their specialised solver logic.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import geopandas as gpd
import rasterio
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import snap, unary_union

from .models import ExtractionResult


def _angle_difference(left: LineString, right: LineString) -> float:
    def angle(line: LineString) -> float:
        start, end = line.coords[0], line.coords[-1]
        return math.atan2(end[1] - start[1], end[0] - start[0])

    difference = abs((angle(left) - angle(right) + math.pi) % (2 * math.pi) - math.pi)
    return min(difference, math.pi - difference)


def _ring_runs(ring: Any, control: LineString, search_width: float) -> list[list[LineString]]:
    coordinates = list(ring.coords)
    segments = [LineString([start, end]) for start, end in zip(coordinates, coordinates[1:])]
    start, end = control.coords[0], control.coords[-1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    squared_length = max(dx * dx + dy * dy, 1e-12)
    selected = []
    for segment in segments:
        midpoint = segment.interpolate(0.5, normalized=True)
        projection = (
            (midpoint.x - start[0]) * dx + (midpoint.y - start[1]) * dy
        ) / squared_length
        selected.append(
            midpoint.distance(control) <= search_width
            and -0.03 <= projection <= 1.03
        )
    if selected and selected[0] and selected[-1] and not all(selected):
        shift = selected.index(False) + 1
        segments = segments[shift:] + segments[:shift]
        selected = selected[shift:] + selected[:shift]
    runs: list[list[LineString]] = []
    current: list[LineString] = []
    for segment, keep in zip(segments, selected):
        if keep:
            current.append(segment)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _run_line(run: Iterable[LineString]) -> LineString:
    segments = list(run)
    coordinates = [segments[0].coords[0]]
    coordinates.extend(segment.coords[-1] for segment in segments)
    return LineString(coordinates)


def derive_coupled_mouth(
    polygon: Any,
    trial_control_line: LineString,
    *,
    search_width: float,
    maximum_angle_degrees: float = 40.0,
    minimum_length_ratio: float = 0.05,
    maximum_length_ratio: float = 1.65,
) -> LineString:
    """Return the longest plausible cut face in ``polygon.boundary``."""
    polygons = list(polygon.geoms) if polygon.geom_type == "MultiPolygon" else [polygon]
    candidates: list[LineString] = []
    for item in polygons:
        for ring in [item.exterior, *item.interiors]:
            candidates.extend(
                _run_line(run)
                for run in _ring_runs(ring, trial_control_line, search_width)
                if run
            )
    trial_length = max(float(trial_control_line.length), 1e-9)
    maximum_angle = math.radians(maximum_angle_degrees)
    plausible = [
        line
        for line in candidates
        if minimum_length_ratio <= line.length / trial_length <= maximum_length_ratio
        and _angle_difference(line, trial_control_line) <= maximum_angle
    ]
    if not plausible:
        raise RuntimeError("未找到方向、长度和邻近关系同时合格的湾口边界段")

    def score(line: LineString) -> float:
        mean_distance = sum(
            Point(coordinate).distance(trial_control_line) for coordinate in line.coords
        ) / max(len(line.coords), 1)
        return line.length / (1.0 + mean_distance / max(search_width, 1e-9))

    formal = max(plausible, key=score)
    outside = formal.difference(polygon.boundary.buffer(max(search_width * 1e-6, 1e-6)))
    if outside.length > max(formal.length * 1e-8, 1e-6):
        raise RuntimeError("反求湾口线不是最终海湾边界的子集")
    return formal


def _pixel_size_metres(input_tif: Path, metric_crs: Any) -> float:
    with rasterio.open(input_tif) as dataset:
        row, column = dataset.height // 2, dataset.width // 2
        points = [
            rasterio.transform.xy(dataset.transform, row, column, offset="center"),
            rasterio.transform.xy(dataset.transform, row, column + 1, offset="center"),
            rasterio.transform.xy(dataset.transform, row + 1, column, offset="center"),
        ]
        transformer = Transformer.from_crs(dataset.crs, metric_crs, always_xy=True)
        projected = [transformer.transform(*point) for point in points]
    horizontal = math.hypot(projected[1][0] - projected[0][0], projected[1][1] - projected[0][1])
    vertical = math.hypot(projected[2][0] - projected[0][0], projected[2][1] - projected[0][1])
    return max(horizontal, vertical, 1.0)


def _write(path: Path, geometry: Any, crs: Any, role: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"role": [role]}, geometry=[geometry], crs=crs).to_file(path, encoding="utf-8")
    return str(path.resolve())


def couple_headland_mouth_to_boundary(
    result: ExtractionResult,
    *,
    input_tif: str | Path,
    output_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> ExtractionResult:
    """Replace one headland trial cut with a boundary-derived formal mouth."""
    settings = dict(config or {})
    if not bool(settings.get("boundary_coupling_enabled", True)):
        return result
    if "headland" not in str(result.selected_algorithm).lower():
        return result
    if result.errors or not result.water_polygon_path or not result.mouth_line_path:
        return result
    if bool(result.raw_metrics.get("compound_mouth")) or result.detected_bay_type == "headland_multichannel_clustered":
        result.raw_metrics["mouth_boundary_coupling"] = {"status": "skipped_compound"}
        return result

    polygon_frame = gpd.read_file(result.water_polygon_path)
    trial_frame = gpd.read_file(result.mouth_line_path)
    polygon = unary_union([geometry for geometry in polygon_frame.geometry if geometry is not None])
    trial = unary_union([geometry for geometry in trial_frame.geometry if geometry is not None])
    if trial.geom_type != "LineString":
        result.raw_metrics["mouth_boundary_coupling"] = {"status": "skipped_non_single_line"}
        return result
    metric_crs = polygon_frame.estimate_utm_crs() or "EPSG:3857"
    polygon_metric = gpd.GeoSeries([polygon], crs=polygon_frame.crs).to_crs(metric_crs).iloc[0]
    trial_metric = gpd.GeoSeries([trial], crs=trial_frame.crs).to_crs(metric_crs).iloc[0]
    tolerance = max(polygon_metric.bounds[2] - polygon_metric.bounds[0], 1.0) * 1e-9
    already_outside = trial_metric.difference(polygon_metric.boundary.buffer(tolerance)).length
    if already_outside <= max(trial_metric.length * 1e-8, 0.01):
        result.raw_metrics["mouth_boundary_coupling"] = {
            "status": "already_consistent",
            "mouth_outside_boundary_m": float(already_outside),
        }
        return result

    pixel_size_m = _pixel_size_metres(Path(input_tif), metric_crs)
    search_width_m = pixel_size_m * float(settings.get("boundary_coupling_search_width_px", 3.5))
    formal_metric = derive_coupled_mouth(
        polygon_metric,
        trial_metric,
        search_width=search_width_m,
        maximum_angle_degrees=float(settings.get("boundary_coupling_maximum_angle_deg", 40.0)),
        minimum_length_ratio=float(settings.get("boundary_coupling_minimum_length_ratio", 0.05)),
        maximum_length_ratio=float(settings.get("boundary_coupling_maximum_length_ratio", 1.65)),
    )
    boundary_metric = polygon_metric.boundary
    coastline_metric = boundary_metric.difference(formal_metric)
    outside_m = formal_metric.difference(boundary_metric.buffer(0.05)).length
    recomposition_gap_m = boundary_metric.difference(
        unary_union([coastline_metric, formal_metric]).buffer(0.05)
    ).length
    if outside_m > 0.1 or recomposition_gap_m > 0.1:
        raise RuntimeError(
            f"湾口—边界协同校验失败：outside={outside_m:.3f}m, gap={recomposition_gap_m:.3f}m"
        )

    target_crs = polygon_frame.crs
    formal_reprojected = gpd.GeoSeries([formal_metric], crs=metric_crs).to_crs(target_crs).iloc[0]
    target_boundary = polygon.boundary
    target_scale = max(
        abs(float(value)) for value in [*target_boundary.bounds, *formal_reprojected.bounds]
    )
    formal = snap(
        formal_reprojected,
        target_boundary,
        max(target_scale * 1e-8, 1e-9),
    )
    coastline = target_boundary.difference(formal)
    headlands = unary_union([Point(formal.coords[0]), Point(formal.coords[-1])])
    root = Path(output_dir).resolve() / "mouth_boundary_coupling"
    formal_path = _write(root / "协同反求正式湾口线.shp", formal, target_crs, "formal_mouth")
    coastline_path = _write(root / "协同湾内海岸线.shp", coastline, target_crs, "coastline")
    headland_path = _write(root / "协同湾口岬角点.shp", headlands, target_crs, "headlands")

    original_mouth_path = result.mouth_line_path
    result.mouth_line_path = formal_path
    if not result.control_line_path:
        result.control_line_path = original_mouth_path
    result.mouth_length_km = formal_metric.length / 1000.0
    result.boundary_length_km = boundary_metric.length / 1000.0
    result.coastline_length_km = coastline_metric.length / 1000.0
    result.artifacts = {
        **result.artifacts,
        "mouth_line": formal_path,
        "trial_mouth_control_line": original_mouth_path,
        "formal_mouth_line": formal_path,
        "coupled_coastline": coastline_path,
        "headland_points": headland_path,
    }
    result.raw_metrics = {
        **result.raw_metrics,
        "mouth_boundary_coupling": {
            "status": "applied",
            "pixel_size_m": pixel_size_m,
            "search_width_m": search_width_m,
            "trial_control_length_km": trial_metric.length / 1000.0,
            "formal_mouth_length_km": formal_metric.length / 1000.0,
            "mouth_outside_boundary_m": outside_m,
            "boundary_recomposition_gap_m": recomposition_gap_m,
        },
    }
    result.warnings = list(dict.fromkeys([
        *result.warnings,
        "正式湾口线已在最终水体面确定后从闭合边界协同反求；原候选线仅保留为试切控制线",
    ]))
    return result


__all__ = ["couple_headland_mouth_to_boundary", "derive_coupled_mouth"]
