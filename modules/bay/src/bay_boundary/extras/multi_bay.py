"""Whitelist-driven multi-bay extraction for exceptional raster scenes.

This module is deliberately separate from :mod:`bay_boundary.pipeline`.  The
normal CLI still returns one bay.  Only the standalone special-scene script
imports this module and asks the pinned headland solver to solve each distinct
terminal basin-core group in turn.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import rowcol, xy
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation

from bay_boundary.io_utils import safe_name, write_json
from bay_boundary.pipeline import extract_bay_boundary
from bay_boundary.solvers.headland import extract_water_adaptive
from bay_boundary.solvers.coastline_headland import ocean_geodesic_distance


@dataclass(slots=True)
class CoreGroup:
    """One spatially independent terminal-basin group."""

    group_id: int
    cores: list[np.ndarray]
    union: np.ndarray
    centroid_row: float
    centroid_col: float
    support: float
    host_type: str = "mainland"


def _distance_from_open_ocean(water: np.ndarray) -> np.ndarray:
    """Use the same inward-band ocean distance as the new headland solver."""
    return ocean_geodesic_distance(water)


def _discover_core_groups(
    water: np.ndarray,
    dist: np.ndarray,
    *,
    minimum_basin_pixels: int = 64,
    peak_prominence_ratio: float = 0.04,
) -> list[CoreGroup]:
    """Split independent inland distance peaks into candidate bay basins.

    A lower, configurable prominence threshold keeps several substantial bays
    on an island-rich coast from collapsing into one broad watershed basin.
    The downstream area threshold and polygon-IoU de-duplication still remove
    minor inlets and repeated solutions.
    """

    water = np.asarray(water, dtype=bool)
    dist = np.asarray(dist, dtype=float)
    vals = dist[water & np.isfinite(dist) & (dist >= 0)]
    if vals.size == 0:
        return []
    global_max = float(vals.max())
    surface = np.where(water, dist, -1_000_000.0)
    peak_mask = morphology.h_maxima(
        surface,
        max(3.0, float(peak_prominence_ratio) * global_max),
    )
    peak_mask &= water & (dist >= float(np.quantile(vals, 0.35)))
    margin = max(3, int(round(min(water.shape) * 0.035)))
    # A distance maximum on a crop edge is a truncation endpoint, not a bay
    # interior.  Remove every edge band even when another part of that edge is
    # used as a trusted ocean seed.
    peak_mask[:margin, :] = False
    peak_mask[-margin:, :] = False
    peak_mask[:, :margin] = False
    peak_mask[:, -margin:] = False

    markers = measure.label(peak_mask, connectivity=2)
    if int(markers.max()) == 0:
        return []
    basin_labels = segmentation.watershed(-dist, markers, mask=water)
    result: list[CoreGroup] = []
    minimum_core_pixels = max(8, int(water.sum() * 0.00008))
    for region in measure.regionprops(basin_labels):
        if int(region.area) < max(int(minimum_basin_pixels), 1):
            continue
        basin = basin_labels == region.label
        basin_values = dist[basin]
        peak = float(basin_values.max())
        cutoff = max(
            float(np.quantile(basin_values, 0.82)),
            peak - max(4.0, 0.14 * peak),
        )
        union = basin & (dist >= cutoff)
        if int(union.sum()) < minimum_core_pixels:
            continue
        rr, cc = np.where(union)
        if rr.size == 0:
            continue
        support = float(region.area) * math.sqrt(
            max(peak / max(global_max, 1.0), 1e-9)
        )
        result.append(
            CoreGroup(
                group_id=int(region.label),
                cores=[union],
                union=union,
                centroid_row=float(rr.mean()),
                centroid_col=float(cc.mean()),
                support=float(support),
            )
        )
    result.sort(key=lambda item: (item.centroid_row, item.centroid_col))
    for index, item in enumerate(result, start=1):
        item.group_id = index
    return result


def _classify_host_land(water: np.ndarray, groups: Sequence[CoreGroup]) -> None:
    """Classify a group by whether its nearest substantial shore is an island."""

    land = ~np.asarray(water, dtype=bool)
    labels = measure.label(land, connectivity=2)
    edge_ids = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))
    edge_ids.discard(0)
    if not land.any():
        return
    _, nearest = ndi.distance_transform_edt(~land, return_indices=True)
    nearest_labels = labels[nearest[0], nearest[1]]
    for group in groups:
        expanded = ndi.binary_dilation(group.union, iterations=2) & water
        votes = nearest_labels[expanded]
        votes = votes[votes > 0]
        if votes.size == 0:
            group.host_type = "mainland"
            continue
        island_share = float(np.count_nonzero(~np.isin(votes, list(edge_ids)))) / float(votes.size)
        group.host_type = "island" if island_share >= 0.55 else "mainland"


def _same_island_headlands(
    result: Mapping[str, Any],
    water: np.ndarray,
    transform: Any,
    island_anchor_xy: tuple[float, float] | None = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Require both formal mouth headlands to belong to one interior island.

    Candidate-core proximity alone is not sufficient on archipelagos: it can
    select a core near an island while the final mouth spans open sea or joins
    another landmass.  This check maps the two reported mouth headlands back
    to the nearest raster land component and accepts only one shared component
    that does not touch any raster edge (the operational definition of an
    island in a scene crop).
    """

    points = result.get("mouth_headland_points") or []
    if len(points) != 2:
        return False, "未形成两个正式湾口岬角点", {"headland_land_component_ids": []}
    land = ~np.asarray(water, dtype=bool)
    labels = measure.label(land, connectivity=2)
    edge_ids = set(
        np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))).tolist()
    )
    edge_ids.discard(0)
    _, nearest = ndi.distance_transform_edt(~land, return_indices=True)
    component_ids: list[int] = []
    for point in points:
        try:
            rr, cc = rowcol(
                transform,
                float(point["longitude"]),
                float(point["latitude"]),
            )
        except (KeyError, TypeError, ValueError):
            return False, "正式湾口岬角点坐标缺失", {"headland_land_component_ids": []}
        rr = int(np.clip(rr, 0, water.shape[0] - 1))
        cc = int(np.clip(cc, 0, water.shape[1] - 1))
        component_ids.append(int(labels[nearest[0, rr, cc], nearest[1, rr, cc]]))
    details = {
        "headland_land_component_ids": component_ids,
        "same_island": len(set(component_ids)) == 1 and component_ids[0] != 0,
        "island_touches_scene_edge": bool(component_ids and component_ids[0] in edge_ids),
    }
    if island_anchor_xy is not None:
        anchor_row, anchor_col = rowcol(transform, *island_anchor_xy)
        anchor_row = int(np.clip(anchor_row, 0, water.shape[0] - 1))
        anchor_col = int(np.clip(anchor_col, 0, water.shape[1] - 1))
        anchor_id = int(
            labels[
                nearest[0, anchor_row, anchor_col],
                nearest[1, anchor_row, anchor_col],
            ]
        )
        details["target_island_component_id"] = anchor_id
        if component_ids != [anchor_id, anchor_id]:
            return False, "正式湾口岬角未落在预先选定的目标岛屿上", details
    if not details["same_island"]:
        return False, "两个正式湾口岬角不属于同一座岛", details
    if details["island_touches_scene_edge"]:
        return False, "湾口岬角所属陆地连通体接触影像边界，按大陆/裁剪陆地排除", details
    return True, None, details


def _normalised_centroid(group: CoreGroup, shape: tuple[int, int]) -> tuple[float, float]:
    return (
        group.centroid_row / max(shape[0] - 1, 1),
        group.centroid_col / max(shape[1] - 1, 1),
    )


def _target_name(
    group: CoreGroup,
    transform: Any,
    scene_name: str,
    targets: Sequence[Mapping[str, Any]],
) -> tuple[str, str | None]:
    gx, gy = xy(transform, group.centroid_row, group.centroid_col)
    compatible = [
        target
        for target in targets
        if str(target.get("host_type", "any")) in {"any", group.host_type}
    ]
    seeded = [target for target in compatible if target.get("seed") is not None]
    if seeded:
        def distance(target: Mapping[str, Any]) -> float:
            seed = target.get("seed") or [gx, gy]
            return math.hypot(float(seed[0]) - float(gx), float(seed[1]) - float(gy))
        chosen = min(seeded, key=distance)
        return safe_name(str(chosen.get("name") or f"{scene_name}_海湾{group.group_id:02d}")), str(chosen.get("name") or "") or None
    unseeded = [target for target in compatible if target.get("seed") is None]
    if 0 < group.group_id <= len(unseeded):
        chosen = unseeded[group.group_id - 1]
        return safe_name(str(chosen.get("name") or f"{scene_name}_海湾{group.group_id:02d}")), str(chosen.get("name") or "") or None
    return safe_name(f"{scene_name}_海湾{group.group_id:02d}"), None


def _polygon(path: str | None):
    if not path or not Path(path).is_file():
        return None
    frame = gpd.read_file(path)
    if frame.empty:
        return None
    geometry = frame.geometry.unary_union
    return geometry if not geometry.is_empty else None


def _deduplicate(records: list[dict[str, Any]], threshold: float) -> None:
    accepted = [item for item in records if item.get("accepted")]
    accepted.sort(
        key=lambda item: (
            1 if item.get("status") == "PASS" else 0,
            float(item.get("qa_score") or 0.0),
            float(item.get("area_km2") or 0.0),
        ),
        reverse=True,
    )
    kept: list[tuple[dict[str, Any], Any]] = []
    for item in accepted:
        geometry = _polygon(item.get("water_polygon_path"))
        if geometry is None:
            item["accepted"] = False
            item["rejection_reason"] = "缺少可读取的海湾水体面"
            continue
        duplicate_of = None
        for previous, previous_geometry in kept:
            union_area = geometry.union(previous_geometry).area
            iou = geometry.intersection(previous_geometry).area / max(union_area, 1e-12)
            if iou >= threshold:
                duplicate_of = previous
                break
        if duplicate_of is not None:
            item["accepted"] = False
            item["rejection_reason"] = f"与 {duplicate_of['bay_name']} 重复"
            item["duplicate_of"] = duplicate_of["bay_name"]
        else:
            kept.append((item, geometry))


def _candidate_shape_gate(
    result: Mapping[str, Any],
    *,
    host_type: str,
    maximum_mouth_area_scale: float = 1.75,
    maximum_mouth_boundary_ratio: float = 0.32,
    maximum_open_ocean_depth_width_ratio: float = 0.012,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Reject solved polygons that are more exposed sea sector than bay.

    No single metric is decisive because compound mouths and island bays can
    legitimately have long control geometry.  Rejection therefore requires a
    long mouth at both area and perimeter scales *and* very weak inland depth.
    Island-hosted candidates receive a deliberately looser gate.
    """

    area = float(result.get("area_km2") or 0.0)
    mouth = float(result.get("mouth_length_km") or 0.0)
    boundary = float(result.get("boundary_length_km") or 0.0)
    raw_metrics = result.get("raw_metrics") or {}
    depth_width_value = raw_metrics.get("depth_width_ratio")
    depth_width = (
        float(depth_width_value)
        if depth_width_value is not None
        else None
    )
    mouth_area_scale = mouth / math.sqrt(area) if area > 0.0 else None
    mouth_boundary_ratio = mouth / boundary if boundary > 0.0 else None

    island_factor = 1.5 if str(host_type).lower() == "island" else 1.0
    area_limit = float(maximum_mouth_area_scale) * island_factor
    boundary_limit = min(
        0.80,
        float(maximum_mouth_boundary_ratio) * (1.25 if island_factor > 1.0 else 1.0),
    )
    depth_limit = float(maximum_open_ocean_depth_width_ratio) * (
        0.75 if island_factor > 1.0 else 1.0
    )
    metrics = {
        "mouth_area_scale": (
            round(float(mouth_area_scale), 6)
            if mouth_area_scale is not None
            else None
        ),
        "mouth_boundary_ratio": (
            round(float(mouth_boundary_ratio), 6)
            if mouth_boundary_ratio is not None
            else None
        ),
        "depth_width_ratio": (
            round(float(depth_width), 6) if depth_width is not None else None
        ),
        "maximum_mouth_area_scale": round(area_limit, 6),
        "maximum_mouth_boundary_ratio": round(boundary_limit, 6),
        "maximum_open_ocean_depth_width_ratio": round(depth_limit, 6),
    }
    exposed = (
        mouth_area_scale is not None
        and mouth_boundary_ratio is not None
        and depth_width is not None
        and mouth_area_scale > area_limit
        and mouth_boundary_ratio > boundary_limit
        and depth_width < depth_limit
    )
    if exposed:
        return (
            False,
            "开放外海伪候选：湾口相对湾体及总边界过长，且内陆凹入深宽比过低",
            metrics,
        )
    return True, None, metrics


def run_multi_bay_scene(
    input_tif: str | Path,
    output_dir: str | Path,
    *,
    scene_name: str | None = None,
    minimum_area_km2: float = 10.0,
    maximum_area_km2: float | None = None,
    minimum_basin_area_fraction: float = 0.35,
    include_island_bays: bool = True,
    host_type_filter: str = "any",
    maximum_candidates: int = 24,
    duplicate_iou: float = 0.55,
    maximum_mouth_area_scale: float = 1.75,
    maximum_mouth_boundary_ratio: float = 0.32,
    maximum_open_ocean_depth_width_ratio: float = 0.012,
    peak_prominence_ratio: float = 0.04,
    traditional_headland_only: bool = False,
    same_island_headlands_only: bool = False,
    island_anchor_xy: tuple[float, float] | None = None,
    allow_subminimum_area: bool = False,
    targets: Sequence[Mapping[str, Any]] | None = None,
    pipeline_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract multiple bays from one explicitly whitelisted scene."""

    source = Path(input_tif).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"找不到多海湾场景影像：{source}")
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    minimum_area_km2 = max(0.0, float(minimum_area_km2))
    if not allow_subminimum_area:
        minimum_area_km2 = max(10.0, minimum_area_km2)
    resolved_scene = safe_name(scene_name or source.stem.replace("_MNDWI_100m", ""))
    water, transform, _, _, threshold = extract_water_adaptive(source)
    dist = _distance_from_open_ocean(water)
    with rasterio.open(source) as dataset:
        source_transform = dataset.transform
        source_crs = str(dataset.crs or "")
        from bay_boundary.analyzer import _pixel_metrics

        _, _, pixel_area_m2 = _pixel_metrics(
            dataset.transform,
            dataset.crs,
            dataset.height,
            dataset.width,
        )
    # The preliminary watershed need only retain a plausible fraction of a
    # 10 km² bay.  The final polygon is still checked against the full hard
    # threshold after solving.
    minimum_basin_pixels = max(
        64,
        int(round(
            float(minimum_area_km2)
            * 1_000_000.0
            / pixel_area_m2
            * max(0.01, float(minimum_basin_area_fraction))
        )),
    )
    groups = _discover_core_groups(
        water,
        dist,
        minimum_basin_pixels=minimum_basin_pixels,
        peak_prominence_ratio=peak_prominence_ratio,
    )
    _classify_host_land(water, groups)
    host_filter = str(host_type_filter or "any").strip().lower()
    if host_filter not in {"any", "mainland", "island"}:
        raise ValueError("host_type_filter 必须是 any/mainland/island")
    if host_filter != "any":
        groups = [item for item in groups if item.host_type == host_filter]
    elif not include_island_bays:
        groups = [item for item in groups if item.host_type != "island"]
    if island_anchor_xy is not None:
        anchor_x, anchor_y = island_anchor_xy
        groups = sorted(
            groups,
            key=lambda item: math.hypot(
                float(xy(source_transform, item.centroid_row, item.centroid_col)[0]) - anchor_x,
                float(xy(source_transform, item.centroid_row, item.centroid_col)[1]) - anchor_y,
            ),
        )[: max(int(maximum_candidates), 1)]
    else:
        groups = sorted(groups, key=lambda item: item.support, reverse=True)[: max(int(maximum_candidates), 1)]
    groups.sort(key=lambda item: (item.centroid_row, item.centroid_col))
    for index, item in enumerate(groups, start=1):
        item.group_id = index

    target_records = list(targets or [])
    records: list[dict[str, Any]] = []
    for group in groups:
        bay_name, matched_name = _target_name(group, source_transform, resolved_scene, target_records)
        candidate_dir = root / "candidates" / f"{group.group_id:02d}_{bay_name}"
        center_x, center_y = xy(source_transform, group.centroid_row, group.centroid_col)
        try:
            saved_result = candidate_dir / "result.json"
            if saved_result.is_file():
                # Multi-bay scenes can have several expensive independent
                # groups.  A restart must continue at the next unresolved
                # group instead of recomputing accepted candidates.
                result = json.loads(saved_result.read_text(encoding="utf-8"))
            else:
                target_config = dict(pipeline_config or {})
                target_config["headland"] = {
                    **dict(target_config.get("headland") or {}),
                    "target_core_xy": [float(center_x), float(center_y)],
                }
                result = extract_bay_boundary(
                    source,
                    candidate_dir,
                    bay_name=bay_name,
                    mode="headland",
                    config=target_config,
                )
        except Exception as exc:
            records.append(
                {
                    "group_id": group.group_id,
                    "bay_name": bay_name,
                    "host_type": group.host_type,
                    "core_center": [float(center_x), float(center_y)],
                    "accepted": False,
                    "status": "FAILED",
                    "rejection_reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        area = float(result.get("area_km2") or 0.0)
        status = str(result.get("status") or "FAILED").upper()
        shape_ok, shape_reason, shape_metrics = _candidate_shape_gate(
            result,
            host_type=group.host_type,
            maximum_mouth_area_scale=maximum_mouth_area_scale,
            maximum_mouth_boundary_ratio=maximum_mouth_boundary_ratio,
            maximum_open_ocean_depth_width_ratio=(
                maximum_open_ocean_depth_width_ratio
            ),
        )
        method = str(result.get("method") or "")
        bay_type = str(result.get("detected_bay_type") or "")
        traditional_headland_ok = (
            not traditional_headland_only
            or (
                method == "local_channel_neck_opposite_headlands"
                and bay_type == "headland_single"
            )
        )
        same_island_ok = True
        island_details: dict[str, Any] | None = None
        island_reason: str | None = None
        if same_island_headlands_only:
            same_island_ok, island_reason, island_details = _same_island_headlands(
                result, water, source_transform, island_anchor_xy
            )
        accepted = (
            area >= float(minimum_area_km2)
            and (maximum_area_km2 is None or area <= float(maximum_area_km2))
            and status != "FAILED"
            and shape_ok
            and traditional_headland_ok
            and same_island_ok
        )
        if shape_reason:
            rejection_reason = shape_reason
        elif not traditional_headland_ok:
            rejection_reason = "非传统两岬角单湾口结果：已排除组合/多通道湾口"
        elif not same_island_ok:
            rejection_reason = island_reason
        elif area < float(minimum_area_km2):
            rejection_reason = (
                f"面积 {area:.6f} km² 小于 {minimum_area_km2:.6f} km²"
            )
        elif maximum_area_km2 is not None and area > float(maximum_area_km2):
            rejection_reason = (
                f"面积 {area:.6f} km² 大于局部个体海湾上限 "
                f"{float(maximum_area_km2):.6f} km²"
            )
        elif status == "FAILED":
            rejection_reason = "求解失败"
        else:
            rejection_reason = None
        records.append(
            {
                "group_id": group.group_id,
                "bay_name": bay_name,
                "matched_target_name": matched_name,
                "host_type": group.host_type,
                "core_center": [float(center_x), float(center_y)],
                "core_support": round(group.support, 6),
                "island_membership": island_details,
                "shape_gate": shape_metrics,
                "accepted": bool(accepted),
                "status": status,
                "qa_score": result.get("qa_score"),
                "area_km2": area,
                "detected_bay_type": result.get("detected_bay_type"),
                "method": result.get("method"),
                "boundary_path": result.get("boundary_path"),
                "water_polygon_path": result.get("water_polygon_path"),
                "mouth_line_path": result.get("mouth_line_path"),
                "preview_path": result.get("preview_path"),
                "result_json": result.get("result_json"),
                "rejection_reason": rejection_reason,
            }
        )

    _deduplicate(records, float(duplicate_iou))
    payload = {
        "schema_version": "1.0",
        "workflow": "multi_bay_special",
        "acceptance_policy_version": "open_ocean_shape_gate_v1",
        "scene_name": resolved_scene,
        "input_tif": str(source),
        "source_crs": source_crs,
        "water_threshold": float(threshold),
        "minimum_area_km2": float(minimum_area_km2),
        "maximum_area_km2": float(maximum_area_km2) if maximum_area_km2 is not None else None,
        "minimum_basin_area_fraction": float(minimum_basin_area_fraction),
        "peak_prominence_ratio": float(peak_prominence_ratio),
        "traditional_headland_only": bool(traditional_headland_only),
        "same_island_headlands_only": bool(same_island_headlands_only),
        "island_anchor_xy": list(island_anchor_xy) if island_anchor_xy else None,
        "allow_subminimum_area": bool(allow_subminimum_area),
        "shape_gate": {
            "maximum_mouth_area_scale": float(maximum_mouth_area_scale),
            "maximum_mouth_boundary_ratio": float(maximum_mouth_boundary_ratio),
            "maximum_open_ocean_depth_width_ratio": float(
                maximum_open_ocean_depth_width_ratio
            ),
            "island_thresholds_are_relaxed": True,
        },
        "include_island_bays": bool(include_island_bays),
        "host_type_filter": host_filter,
        "discovered_core_group_count": len(groups),
        "accepted_bay_count": sum(bool(item.get("accepted")) for item in records),
        "records": records,
    }
    summary_json = write_json(root / "multi_bay_summary.json", payload)
    summary_csv = root / "multi_bay_summary.csv"
    fields = [
        "group_id", "bay_name", "host_type", "accepted", "status", "qa_score",
        "area_km2", "detected_bay_type", "method", "rejection_reason",
        "preview_path", "result_json",
    ]
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    payload["summary_json"] = str(summary_json)
    payload["summary_csv"] = str(summary_csv)
    write_json(summary_json, payload)
    return payload


def run_multi_bay_manifest(
    manifest_path: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    """Run only scenes explicitly listed and enabled in a JSON manifest."""

    manifest_file = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    global_minimum = float(manifest.get("minimum_area_km2", 10.0))
    allow_subminimum_area = bool(manifest.get("allow_subminimum_area", False))
    if global_minimum < 10.0 and not allow_subminimum_area:
        raise ValueError("特殊多海湾工作流要求 minimum_area_km2 不得小于 10")
    scene_results = []
    for scene in manifest.get("scenes", []):
        if not bool(scene.get("enabled", True)):
            continue
        source_value = scene.get("input_tif")
        if not source_value:
            raise ValueError("名单中的每个场景都必须提供 input_tif")
        source = Path(str(source_value)).expanduser()
        if not source.is_absolute():
            source = manifest_file.parent / source
        name = safe_name(str(scene.get("scene_name") or source.stem))
        minimum = max(0.0, float(scene.get("minimum_area_km2", global_minimum)))
        if not allow_subminimum_area:
            minimum = max(10.0, minimum)
        scene_results.append(
            run_multi_bay_scene(
                source,
                root / name,
                scene_name=name,
                minimum_area_km2=minimum,
                maximum_area_km2=(
                    float(scene["maximum_area_km2"])
                    if scene.get("maximum_area_km2") is not None
                    else None
                ),
                minimum_basin_area_fraction=float(
                    scene.get("minimum_basin_area_fraction", 0.35)
                ),
                include_island_bays=bool(scene.get("include_island_bays", True)),
                host_type_filter=str(scene.get("host_type_filter", "any")),
                maximum_candidates=int(scene.get("maximum_candidates", 24)),
                duplicate_iou=float(scene.get("duplicate_iou", 0.55)),
                maximum_mouth_area_scale=float(
                    scene.get("maximum_mouth_area_scale", 1.75)
                ),
                maximum_mouth_boundary_ratio=float(
                    scene.get("maximum_mouth_boundary_ratio", 0.32)
                ),
                maximum_open_ocean_depth_width_ratio=float(
                    scene.get("maximum_open_ocean_depth_width_ratio", 0.012)
                ),
                peak_prominence_ratio=float(
                    scene.get("peak_prominence_ratio", 0.04)
                ),
                traditional_headland_only=bool(
                    scene.get("traditional_headland_only", False)
                ),
                same_island_headlands_only=bool(
                    scene.get("same_island_headlands_only", False)
                ),
                allow_subminimum_area=allow_subminimum_area,
                targets=scene.get("targets") or [],
                pipeline_config=scene.get("pipeline_config") or {},
            )
        )
    result = {
        "schema_version": "1.0",
        "workflow": "multi_bay_special_manifest",
        "acceptance_policy_version": "open_ocean_shape_gate_v1",
        "manifest": str(manifest_file),
        "minimum_area_km2": global_minimum,
        "scene_count": len(scene_results),
        "accepted_bay_count": sum(int(item["accepted_bay_count"]) for item in scene_results),
        "scenes": scene_results,
    }
    result_path = write_json(root / "multi_bay_manifest_summary.json", result)
    result["summary_json"] = str(result_path)
    write_json(result_path, result)
    return result


__all__ = [
    "CoreGroup",
    "run_multi_bay_manifest",
    "run_multi_bay_scene",
]
