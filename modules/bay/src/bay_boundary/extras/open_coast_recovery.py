"""Isolated manual-hint recovery for small or broadly open coastal bays.

This module is deliberately not imported by the production pipeline.  It is a
review-only fallback for a short explicit manifest of scenes where the normal
headland solver cannot discover a stable bay core or mouth search corridor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio import features
from scipy.ndimage import binary_dilation, label
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import unary_union

from ..analyzer import load_mndwi_scene
from ..io_utils import safe_name, write_json
from ..mouth_boundary import derive_coupled_mouth
from ..preview import create_preview
from ..reporting import enrich_basic_statistics


def _to_source_xy(
    longitude: float,
    latitude: float,
    crs: Any,
) -> tuple[float, float]:
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = transformer.transform(float(longitude), float(latitude))
    return float(x), float(y)


def _nearest_mask_point(
    mask: np.ndarray,
    transform: Any,
    xy: tuple[float, float],
    *,
    maximum_pixels: float,
) -> tuple[int, int]:
    rows, columns = np.where(mask)
    if rows.size == 0:
        raise RuntimeError("搜索掩膜为空，无法吸附提示点")
    hint_row, hint_column = rasterio.transform.rowcol(transform, *xy)
    distances = np.hypot(rows - hint_row, columns - hint_column)
    index = int(np.argmin(distances))
    if float(distances[index]) > float(maximum_pixels):
        raise RuntimeError(
            f"提示点距目标掩膜 {float(distances[index]):.2f} 像元，超过 {maximum_pixels:.2f} 像元"
        )
    return int(rows[index]), int(columns[index])


def _pixel_xy(transform: Any, row: int, column: int) -> tuple[float, float]:
    x, y = rasterio.transform.xy(transform, row, column, offset="center")
    return float(x), float(y)


def _polygon_from_mask(mask: np.ndarray, transform: Any) -> Any:
    polygons = [
        shape(geometry)
        for geometry, value in features.shapes(
            mask.astype(np.uint8),
            mask=mask,
            transform=transform,
        )
        if int(value) == 1
    ]
    if not polygons:
        raise RuntimeError("试切后没有形成可矢量化的湾内水体")
    polygon = unary_union(polygons)
    if polygon.is_empty:
        raise RuntimeError("试切后的湾内水体为空")
    return polygon.buffer(0)


def _write_geometry(path: Path, geometry: Any, crs: Any, **columns: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame([columns], geometry=[geometry], crs=crs)
    frame.to_file(path, encoding="utf-8")
    return str(path)


def recover_open_coast_bay(
    input_tif: str | Path,
    output_dir: str | Path,
    *,
    bay_name: str,
    mouth_hints_wgs84: Iterable[Iterable[float]],
    bay_seed_wgs84: Iterable[float],
    auxiliary_seal_hints_wgs84: Iterable[Iterable[Iterable[float]]] = (),
    maximum_snap_pixels: float = 40.0,
    barrier_radius_pixels: int = 2,
    threshold_offset: float = 0.0,
) -> dict[str, Any]:
    source = Path(input_tif).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = safe_name(bay_name)
    scene = load_mndwi_scene(source, threshold_offset=threshold_offset)
    water = scene.water.astype(bool)
    land = scene.valid & ~water
    coastline_water = water & binary_dilation(land, iterations=1)

    hints = [list(item) for item in mouth_hints_wgs84]
    if len(hints) != 2 or any(len(item) != 2 for item in hints):
        raise ValueError("mouth_hints_wgs84 必须包含两个 [longitude, latitude]")
    snapped_rc = []
    for longitude, latitude in hints:
        xy = _to_source_xy(longitude, latitude, scene.crs)
        snapped_rc.append(
            _nearest_mask_point(
                coastline_water,
                scene.transform,
                xy,
                maximum_pixels=maximum_snap_pixels,
            )
        )
    if snapped_rc[0] == snapped_rc[1]:
        raise RuntimeError("两个湾口提示吸附到了同一个岸线像元")
    snapped_xy = [_pixel_xy(scene.transform, *item) for item in snapped_rc]
    trial_mouth_line = LineString(snapped_xy)
    auxiliary_lines = []
    auxiliary_records = []
    for pair in auxiliary_seal_hints_wgs84:
        pair_values = [list(item) for item in pair]
        if len(pair_values) != 2 or any(len(item) != 2 for item in pair_values):
            raise ValueError("每条 auxiliary_seal_hints_wgs84 必须包含两个坐标点")
        pair_rc = []
        for longitude, latitude in pair_values:
            pair_rc.append(
                _nearest_mask_point(
                    coastline_water,
                    scene.transform,
                    _to_source_xy(longitude, latitude, scene.crs),
                    maximum_pixels=maximum_snap_pixels,
                )
            )
        auxiliary_lines.append(
            LineString([_pixel_xy(scene.transform, *item) for item in pair_rc])
        )
        auxiliary_records.append(
            {"hints_wgs84": pair_values, "snapped_pixels_rc": [list(item) for item in pair_rc]}
        )
    cut_lines = [trial_mouth_line, *auxiliary_lines]
    barrier = features.rasterize(
        [(line, 1) for line in cut_lines],
        out_shape=water.shape,
        transform=scene.transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    ).astype(bool)
    barrier = binary_dilation(
        barrier,
        iterations=max(0, int(barrier_radius_pixels)),
    )
    open_water = water & ~barrier
    seed_values = list(bay_seed_wgs84)
    if len(seed_values) != 2:
        raise ValueError("bay_seed_wgs84 必须是 [longitude, latitude]")
    seed_xy = _to_source_xy(seed_values[0], seed_values[1], scene.crs)
    seed_rc = _nearest_mask_point(
        open_water,
        scene.transform,
        seed_xy,
        maximum_pixels=maximum_snap_pixels,
    )
    labels, count = label(open_water, structure=np.ones((3, 3), dtype=np.uint8))
    selected_id = int(labels[seed_rc])
    if count == 0 or selected_id == 0:
        raise RuntimeError("湾内种子没有落入试切后的水体连通域")
    bay_mask = labels == selected_id
    edge_touch = int(
        bay_mask[0, :].sum()
        + bay_mask[-1, :].sum()
        + bay_mask[:, 0].sum()
        + bay_mask[:, -1].sum()
    )
    if edge_touch > 0:
        raise RuntimeError(
            f"提示湾口未封闭目标水体，湾内候选仍接触裁剪边 {edge_touch} 个像元"
        )
    polygon = _polygon_from_mask(bay_mask, scene.transform)
    search_width = max(abs(float(scene.transform.a)), abs(float(scene.transform.e))) * 3.5
    mouth_line = derive_coupled_mouth(
        polygon,
        trial_mouth_line,
        search_width=search_width,
        maximum_length_ratio=1.65,
    )
    formal_mouth_xy = [mouth_line.coords[0], mouth_line.coords[-1]]

    polygon_path = _write_geometry(
        root / f"{name}_补救海湾水体面.shp",
        polygon,
        scene.crs,
        bay_name=name,
        method="manual_hint_trial_cut",
    )
    boundary_path = _write_geometry(
        root / f"{name}_补救海湾边界.shp",
        polygon.boundary,
        scene.crs,
        bay_name=name,
    )
    mouth_path = _write_geometry(
        root / f"{name}_补救湾口线.shp",
        mouth_line,
        scene.crs,
        bay_name=name,
    )
    trial_mouth_path = _write_geometry(
        root / f"{name}_初始试切控制线.shp",
        trial_mouth_line,
        scene.crs,
        bay_name=name,
    )
    headlands_path = _write_geometry(
        root / f"{name}_补救岬角点.shp",
        unary_union([Point(value) for value in formal_mouth_xy]),
        scene.crs,
        bay_name=name,
    )
    auxiliary_path = None
    if auxiliary_lines:
        auxiliary_path = _write_geometry(
            root / f"{name}_补救测漏封堵线.shp",
            MultiLineString(auxiliary_lines),
            scene.crs,
            bay_name=name,
        )
    if auxiliary_lines:
        preview_control_path = _write_geometry(
            root / f"{name}_补救全部试切控制线.shp",
            MultiLineString([trial_mouth_line, *auxiliary_lines]),
            scene.crs,
            bay_name=name,
        )
        preview_control_label = "试切与测漏控制线（非正式湾口线）"
    else:
        preview_control_path = trial_mouth_path
        preview_control_label = "初始试切控制线（非正式湾口线）"
    preview_path = root / f"{name}_补救预览.png"
    create_preview(
        source,
        preview_path,
        boundary_path=boundary_path,
        polygon_path=polygon_path,
        mouth_line_path=mouth_path,
        control_line_path=preview_control_path,
        control_label=preview_control_label,
        title=f"{name}｜isolated_open_coast_recovery｜REVIEW",
    )
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "bay_name": name,
        "input_tif": str(source),
        "status": "REVIEW",
        "selected_algorithm": "isolated_open_coast_recovery_v1",
        "detected_bay_type": "manual_hint_open_coast",
        "method": "manual_hint_coast_snap_and_trial_cut",
        "geometry_valid": bool(polygon.is_valid),
        "closed_boundary": bool(polygon.boundary.is_closed),
        "boundary_path": boundary_path,
        "water_polygon_path": polygon_path,
        "mouth_line_path": mouth_path,
        "control_line_path": preview_control_path,
        "preview_path": str(preview_path),
        "warnings": [
            "独立补救脚本使用名单中的近似湾口与湾内种子；结果必须人工复核",
            "该结果不参与主程序路由、参数标定或正式版本回归",
        ],
        "errors": [],
        "raw_metrics": {
            "water_threshold": float(scene.threshold),
            "mouth_hints_wgs84": hints,
            "bay_seed_wgs84": seed_values,
            "snapped_mouth_pixels_rc": [list(item) for item in snapped_rc],
            "formal_mouth_endpoints_xy": [list(item) for item in formal_mouth_xy],
            "mouth_boundary_coupling": {
                "status": "applied",
                "trial_control_length": float(trial_mouth_line.length),
                "formal_mouth_length": float(mouth_line.length),
                "mouth_outside_boundary": float(
                    mouth_line.difference(
                        polygon.boundary.buffer(search_width * 1e-6)
                    ).length
                ),
            },
            "seed_pixel_rc": list(seed_rc),
            "barrier_radius_pixels": int(barrier_radius_pixels),
            "auxiliary_seals": auxiliary_records,
            "edge_touch_pixels": edge_touch,
        },
        "artifacts": {
            "headland_points": headlands_path,
            "preview": str(preview_path),
            "trial_mouth_control_line": trial_mouth_path,
            "formal_mouth_line": mouth_path,
            **({"auxiliary_seals": auxiliary_path} if auxiliary_path else {}),
        },
    }
    result_path = root / "result.json"
    enrich_basic_statistics(result, result_path=result_path)
    result["result_json"] = str(result_path)
    write_json(result_path, result)
    return result


def run_recovery_manifest(
    manifest_path: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    manifest_file = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for scene in manifest.get("scenes", []):
        if not bool(scene.get("enabled", True)):
            continue
        name = safe_name(str(scene["scene_name"]))
        try:
            result = recover_open_coast_bay(
                scene["input_tif"],
                root / name,
                bay_name=name,
                mouth_hints_wgs84=scene["mouth_hints_wgs84"],
                bay_seed_wgs84=scene["bay_seed_wgs84"],
                auxiliary_seal_hints_wgs84=scene.get("auxiliary_seal_hints_wgs84") or [],
                maximum_snap_pixels=float(scene.get("maximum_snap_pixels", 40.0)),
                barrier_radius_pixels=int(scene.get("barrier_radius_pixels", 2)),
                threshold_offset=float(scene.get("threshold_offset", 0.0)),
            )
        except Exception as error:
            result = {
                "bay_name": name,
                "input_tif": scene.get("input_tif"),
                "status": "FAILED",
                "selected_algorithm": "isolated_open_coast_recovery_v1",
                "errors": [f"{type(error).__name__}: {error}"],
            }
            write_json(root / name / "result.json", result)
        records.append(result)
    summary = {
        "schema_version": "1.0",
        "workflow": "isolated_open_coast_recovery",
        "manifest": str(manifest_file),
        "scene_count": len(records),
        "review_count": sum(item.get("status") == "REVIEW" for item in records),
        "failed_count": sum(item.get("status") == "FAILED" for item in records),
        "records": records,
    }
    path = write_json(root / "recovery_summary.json", summary)
    summary["summary_json"] = str(path)
    write_json(path, summary)
    return summary


__all__ = ["recover_open_coast_bay", "run_recovery_manifest"]
