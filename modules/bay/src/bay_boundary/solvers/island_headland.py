"""Single-island concavity solver.

Unlike the mainland headland solver, this solver starts with one explicitly
selected island.  A bay is a water-filled concavity of that island's own
shoreline: the concavity's opening on the island convex hull is the mouth and
its two endpoints are therefore headlands on the same island.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union
from skimage import measure

from bay_boundary.io_utils import safe_name, write_json
from bay_boundary.models import ExtractionResult
from bay_boundary.solvers.headland import extract_water_adaptive


def _target_island(water: np.ndarray, transform: Any, anchor_xy: tuple[float, float]) -> tuple[np.ndarray, int]:
    labels = measure.label(~water, connectivity=2)
    _, nearest = ndi.distance_transform_edt(water, return_indices=True)
    row, col = rasterio.transform.rowcol(transform, *anchor_xy)
    row = int(np.clip(row, 0, water.shape[0] - 1))
    col = int(np.clip(col, 0, water.shape[1] - 1))
    island_id = int(labels[nearest[0, row, col], nearest[1, row, col]])
    if island_id == 0:
        raise ValueError("无法将目标坐标贴合到岛屿陆地")
    return labels == island_id, island_id


def _polygon(mask: np.ndarray, transform: Any):
    pieces = [shape(geom) for geom, value in shapes(mask.astype("uint8"), mask=mask, transform=transform) if value]
    if not pieces:
        raise ValueError("目标岛屿掩膜未形成面")
    return unary_union(pieces)


def _metric_frame(geometry, crs: str):
    frame = gpd.GeoDataFrame({"id": [1]}, geometry=[geometry], crs=crs)
    metric_crs = frame.estimate_utm_crs() or "EPSG:6933"
    return frame.to_crs(metric_crs), metric_crs


def _water_fraction(geometry, water: np.ndarray, transform: Any) -> float:
    mask = rasterize([(geometry, 1)], out_shape=water.shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    return float(water[mask].mean()) if mask.any() else 0.0


def solve_island_headland(
    input_tif: str | Path,
    output_dir: str | Path,
    bay_name: str,
    config: Mapping[str, Any] | None = None,
) -> ExtractionResult:
    """Extract the largest water-filled concavity on one selected island."""

    started = time.time()
    source = Path(input_tif).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    settings = dict(config or {})
    anchor = settings.get("island_anchor_xy")
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入影像：{source}")
    if not isinstance(anchor, (list, tuple)) or len(anchor) != 2:
        raise ValueError("岛屿求解器需要 island_anchor_xy=[经度,纬度]")
    root.mkdir(parents=True, exist_ok=True)
    water, transform, _, _, threshold = extract_water_adaptive(source)
    with rasterio.open(source) as dataset:
        crs = str(dataset.crs or "EPSG:4326")
    island_mask, island_id = _target_island(water, transform, (float(anchor[0]), float(anchor[1])))
    island = _polygon(island_mask, transform)
    island_metric, metric_crs = _metric_frame(island, crs)
    island_m = island_metric.geometry.iloc[0]
    concavity = island_m.convex_hull.difference(island_m)
    minimum_area_km2 = float(settings.get("minimum_area_km2", 0.0))
    candidates = []
    for part in getattr(concavity, "geoms", [concavity]):
        if part.is_empty or part.geom_type != "Polygon":
            continue
        area_km2 = float(part.area / 1_000_000.0)
        if area_km2 < minimum_area_km2:
            continue
        geographic = gpd.GeoSeries([part], crs=metric_crs).to_crs(crs).iloc[0]
        water_fraction = _water_fraction(geographic, water, transform)
        hull_contact = part.boundary.intersection(island_m.convex_hull.boundary)
        lines = [item for item in getattr(hull_contact, "geoms", [hull_contact]) if item.geom_type == "LineString"]
        if not lines:
            continue
        mouth = max(lines, key=lambda item: item.length)
        if mouth.length <= 0 or water_fraction < float(settings.get("minimum_water_fraction", 0.70)):
            continue
        candidates.append((part, geographic, mouth, water_fraction))
    if not candidates:
        return ExtractionResult(
            bay_name=bay_name, input_tif=str(source), detected_bay_type="island_same_shore_headland",
            selected_algorithm="island_headland_concavity_v1", status="FAILED", solver_status="无岛岸凹入候选",
            output_dir=str(root), runtime_s=time.time() - started,
            errors=["目标岛屿未发现满足水体覆盖与面积条件的完整岸线凹入"],
            raw_metrics={"target_island_component_id": island_id, "mndwi_threshold": float(threshold)},
        )
    candidates.sort(key=lambda item: item[0].area, reverse=True)
    candidate_index = max(0, int(settings.get("candidate_index", 0)))
    if candidate_index >= len(candidates):
        return ExtractionResult(
            bay_name=bay_name, input_tif=str(source), detected_bay_type="island_same_shore_headland",
            selected_algorithm="island_headland_concavity_v1", status="FAILED", solver_status="候选索引超出范围",
            output_dir=str(root), runtime_s=time.time() - started,
            errors=[f"目标岛屿仅发现 {len(candidates)} 个合格凹入候选"],
            raw_metrics={"target_island_component_id": island_id, "candidate_count": len(candidates)},
        )
    part_m, bay, mouth_m, water_fraction = candidates[candidate_index]
    mouth = gpd.GeoSeries([mouth_m], crs=metric_crs).to_crs(crs).iloc[0]
    coords = list(mouth.coords)
    headlands = [Point(coords[0]), Point(coords[-1])]
    name = safe_name(bay_name)
    artifact_dir = root / f"{name}边界"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    boundary_path = artifact_dir / f"{name}_最终海湾边界.shp"
    polygon_path = artifact_dir / f"{name}_最终海湾水体面.shp"
    mouth_path = artifact_dir / f"{name}_湾口线.shp"
    headland_path = artifact_dir / f"{name}_岬角点.shp"
    gpd.GeoDataFrame({"bay_name": [name]}, geometry=[bay.boundary], crs=crs).to_file(boundary_path, encoding="utf-8")
    gpd.GeoDataFrame({"bay_name": [name]}, geometry=[bay], crs=crs).to_file(polygon_path, encoding="utf-8")
    gpd.GeoDataFrame({"bay_name": [name]}, geometry=[mouth], crs=crs).to_file(mouth_path, encoding="utf-8")
    gpd.GeoDataFrame({"role": ["湾口岬角点1", "湾口岬角点2"]}, geometry=headlands, crs=crs).to_file(headland_path, encoding="utf-8")
    preview = root / f"{name}_最终预览.png"
    with rasterio.open(source) as dataset:
        bounds = dataset.bounds
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(
        water,
        cmap="Blues",
        origin="upper",
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
    )
    gpd.GeoSeries([island], crs=crs).boundary.plot(ax=ax, color="#ffffff", linewidth=1.2)
    gpd.GeoSeries([bay], crs=crs).boundary.plot(ax=ax, color="#ff3333", linewidth=2.5)
    gpd.GeoSeries([mouth], crs=crs).plot(ax=ax, color="#ffbf22", linewidth=3.0)
    ax.set_title(f"{name} | island_headland_concavity_v1")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(preview, dpi=160)
    plt.close(fig)
    result = ExtractionResult(
        bay_name=name, input_tif=str(source), detected_bay_type="island_same_shore_headland",
        selected_algorithm="island_headland_concavity_v1", route_confidence=1.0,
        route_reasons=["先锁定单一岛屿，再以同岛岸线凹入识别湾口"],
        status="PASS", solver_status="成功", method="island_convex_hull_concavity_same_island_headlands",
        output_dir=str(root), boundary_path=str(boundary_path), water_polygon_path=str(polygon_path),
        mouth_line_path=str(mouth_path), preview_path=str(preview),
        artifacts={"boundary": str(boundary_path), "water_polygon": str(polygon_path), "mouth_line": str(mouth_path), "headland_points": str(headland_path), "preview": str(preview)},
        area_km2=float(part_m.area / 1_000_000.0), boundary_length_km=float(part_m.boundary.length / 1000.0),
        mouth_length_km=float(mouth_m.length / 1000.0), coastline_length_km=float((part_m.boundary.length - mouth_m.length) / 1000.0),
        mouth_headland_points=[{"point_role": "湾口岬角点1", "longitude": coords[0][0], "latitude": coords[0][1]}, {"point_role": "湾口岬角点2", "longitude": coords[-1][0], "latitude": coords[-1][1]}],
        mouth_headland_point_count=2, water_fraction=water_fraction, land_overlap_ratio=1.0 - water_fraction,
        geometry_valid=bool(bay.is_valid), closed_boundary=bool(bay.is_valid), runtime_s=time.time() - started,
        raw_metrics={"target_island_component_id": island_id, "mndwi_threshold": float(threshold), "metric_crs": str(metric_crs), "candidate_count": len(candidates), "candidate_rank": candidate_index + 1, "island_area_km2": float(island_m.area / 1_000_000.0), "water_fraction": water_fraction},
    )
    write_json(root / "result.json", result.to_dict())
    return result


__all__ = ["solve_island_headland"]
