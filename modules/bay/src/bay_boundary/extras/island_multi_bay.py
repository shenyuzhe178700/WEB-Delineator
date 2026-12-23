"""Island-first multi-bay extraction using the same-shore headland solver."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.transform import xy
from rasterio.windows import Window, transform as window_transform

from bay_boundary.io_utils import safe_name, write_json
from bay_boundary.solvers import headland as headland_adapter
from bay_boundary.solvers import solve_island_headland


def _island_windows(water: np.ndarray, minimum_pixels: int, buffer_pixels: int):
    from skimage import measure

    labels = measure.label(~water, connectivity=2)
    edge_ids = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))
    for region in measure.regionprops(labels):
        if region.label in edge_ids or region.area < minimum_pixels:
            continue
        r0, c0, r1, c1 = region.bbox
        row0, col0 = max(0, r0 - buffer_pixels), max(0, c0 - buffer_pixels)
        row1, col1 = min(water.shape[0], r1 + buffer_pixels), min(water.shape[1], c1 + buffer_pixels)
        # A crop may legitimately reach a raster edge when an otherwise
        # independent island lies close to the scene boundary.  Island status
        # is determined above from the *original* land-component labels, not
        # from whether a configurable water buffer fits inside the crop.
        rows, cols = np.where(labels == region.label)
        yield region, Window(col0, row0, col1 - col0, row1 - row0), float(rows.mean()), float(cols.mean())


def _write_crop(source: Path, destination: Path, window: Window) -> None:
    import rasterio

    with rasterio.open(source) as src:
        profile = src.profile.copy()
        profile.update(height=int(window.height), width=int(window.width), transform=window_transform(window, src.transform))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(destination, "w", **profile) as dst:
            dst.write(src.read(window=window))


def run_island_multi_bay_manifest(manifest_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    scene_results = []
    for scene in manifest.get("scenes", []):
        if not scene.get("enabled", True):
            continue
        source = Path(scene["input_tif"])
        if not source.is_absolute():
            source = (manifest_file.parent / source).resolve()
        water, transform, _, _, threshold = headland_adapter.extract_water_adaptive(source)
        import rasterio
        from bay_boundary.analyzer import _pixel_metrics
        with rasterio.open(source) as dataset:
            _, _, pixel_area_m2 = _pixel_metrics(dataset.transform, dataset.crs, dataset.height, dataset.width)
        minimum_pixels = int(np.ceil(float(manifest["island_minimum_area_km2"]) * 1_000_000 / pixel_area_m2))
        islands = sorted(_island_windows(water, minimum_pixels, int(manifest.get("island_buffer_pixels", 160))), key=lambda item: item[0].area, reverse=True)
        dense_island_threshold = int(manifest.get("dense_island_count_threshold", 10))
        dense_bay_minimum = float(manifest.get("dense_island_bay_minimum_area_km2", 10.0))
        # A scene may override the shared default when its bay-size distribution
        # has a clear, locally appropriate break point.
        scene_bay_minimum = float(scene.get("bay_minimum_area_km2", manifest.get("bay_minimum_area_km2", 0.0)))
        if len(islands) > dense_island_threshold:
            scene_bay_minimum = max(scene_bay_minimum, dense_bay_minimum)
        scene_root = root / safe_name(scene["scene_name"])
        island_records = []
        bay_index = 0
        for island_index, (region, window, center_row, center_col) in enumerate(islands, start=1):
            island_name = f"岛屿{island_index:02d}"
            center_x, center_y = xy(transform, center_row, center_col)
            crop = scene_root / "island_inputs" / f"{island_name}.tif"
            _write_crop(source, crop, window)
            common = {"island_anchor_xy": [center_x, center_y], "minimum_area_km2": scene_bay_minimum, "minimum_water_fraction": float(manifest.get("minimum_water_fraction", 0.70))}
            work_root = scene_root / "_work" / island_name
            probe = solve_island_headland(crop, work_root / "探测", f"{scene['scene_name']}_{island_name}_探测", common)
            bays = []
            for rank in range(int(probe.raw_metrics.get("candidate_count", 0))):
                bay_index += 1
                bay_name = f"海湾{bay_index:02d}"
                result = solve_island_headland(
                    crop,
                    scene_root / bay_name,
                    f"{scene['scene_name']}_{bay_name}",
                    {**common, "candidate_index": rank},
                )
                if result.status == "PASS":
                    record = result.to_dict()
                    record["source_island_id"] = island_name
                    record["source_island_area_km2"] = round(region.area * pixel_area_m2 / 1_000_000, 6)
                    bays.append(record)
            island_records.append({"island_id": island_name, "area_km2": round(region.area * pixel_area_m2 / 1_000_000, 6), "island_center": [center_x, center_y], "bay_count": len(bays), "bays": bays})
        shutil.rmtree(scene_root / "_work", ignore_errors=True)
        scene_results.append({"scene_name": scene["scene_name"], "input_tif": str(source), "water_threshold": float(threshold), "retained_island_count": len(island_records), "bay_minimum_area_km2": scene_bay_minimum, "dense_island_rule_applied": len(islands) > dense_island_threshold, "accepted_bay_count": sum(len(item["bays"]) for item in island_records), "islands": island_records})
    result = {"schema_version": "1.0", "workflow": "island_same_shore_headland_multi_bay", "island_minimum_area_km2": float(manifest["island_minimum_area_km2"]), "scene_count": len(scene_results), "accepted_bay_count": sum(item["accepted_bay_count"] for item in scene_results), "scenes": scene_results}
    summary = write_json(root / "island_multi_bay_manifest_summary.json", result)
    result["summary_json"] = str(summary)
    write_json(summary, result)
    return result


__all__ = ["run_island_multi_bay_manifest"]
