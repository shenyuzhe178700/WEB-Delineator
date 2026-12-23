# -*- coding: utf-8 -*-
"""Download a cloud-masked Sentinel-2 MNDWI median for one tidal ROI."""

from __future__ import annotations

import argparse
from datetime import date
import json
import math
from pathlib import Path
import sys
import time

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.merge import merge
from shapely.geometry import mapping


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from importlib import import_module  # noqa: E402

gee_io = import_module("02_export_gee_water_timeseries")
NODATA = -9999.0
SCL_EXCLUDE = (0, 1, 3, 8, 9, 10, 11)


def parse_date(value: str) -> str:
    date.fromisoformat(value)
    return value


def load_roi(path: Path) -> tuple[gpd.GeoSeries, str]:
    frame = gpd.read_file(path)
    if frame.empty or frame.crs is None:
        raise ValueError(f"ROI is empty or has no CRS: {path}")
    frame = frame.to_crs("EPSG:4326")
    geometry = frame.geometry.union_all() if hasattr(frame.geometry, "union_all") else frame.unary_union
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError(f"ROI geometry is empty or invalid: {path}")
    centroid = geometry.centroid
    zone = min(60, max(1, math.floor((centroid.x + 180) / 6) + 1))
    epsg = 32600 + zone if centroid.y >= 0 else 32700 + zone
    return gpd.GeoSeries([geometry], crs="EPSG:4326"), f"EPSG:{epsg}"


def build_mndwi(ee, region, start_date: str, end_date: str, cloud_max: float):
    collection = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                  .filterBounds(region).filterDate(start_date, end_date)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max)))
    scene_count = int(collection.size().getInfo())
    if scene_count == 0:
        raise RuntimeError("No Sentinel-2 scenes match the ROI, dates and cloud filter")

    def per_scene(image):
        scl = image.select("SCL")
        valid = scl.neq(SCL_EXCLUDE[0])
        for value in SCL_EXCLUDE[1:]:
            valid = valid.And(scl.neq(value))
        green = image.select("B3").toFloat()
        swir = image.select("B11").resample("bilinear").toFloat()
        denominator = green.add(swir)
        index = green.subtract(swir).divide(denominator).rename("MNDWI")
        return index.updateMask(valid.And(denominator.neq(0)))

    return collection.map(per_scene).median().clip(region), scene_count


def drive_files(session, folder_id: str, prefix: str) -> list[dict]:
    query = f"'{folder_id}' in parents and name contains '{prefix}' and trashed = false"
    files = []
    page_token = None
    while True:
        params = {"q": query, "fields": "nextPageToken,files(id,name)", "pageSize": 1000}
        if page_token:
            params["pageToken"] = page_token
        response = session.get("https://www.googleapis.com/drive/v3/files", params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        files.extend(item for item in payload.get("files", [])
                     if item.get("name", "").startswith(prefix) and item.get("name", "").lower().endswith(".tif"))
        page_token = payload.get("nextPageToken")
        if not page_token:
            return sorted(files, key=lambda item: item["name"])


def download_parts(session, folder_id: str, prefix: str, directory: Path,
                   wait_seconds: int, retries: int = 8) -> list[Path]:
    files = []
    for attempt in range(retries):
        files = drive_files(session, folder_id, prefix)
        if files:
            break
        print(f"Waiting for Drive GeoTIFF ({attempt + 1}/{retries})", flush=True)
        time.sleep(wait_seconds)
    if not files:
        raise RuntimeError(f"No Drive GeoTIFF found for export {prefix}")
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in files:
        target = directory / item["name"]
        if not target.is_file() or target.stat().st_size == 0:
            temporary = target.with_suffix(target.suffix + ".part")
            with session.get(f"https://www.googleapis.com/drive/v3/files/{item['id']}",
                             params={"alt": "media"}, stream=True, timeout=120) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
            if temporary.stat().st_size == 0:
                raise RuntimeError(f"Empty Drive download: {item['name']}")
            temporary.replace(target)
        paths.append(target)
    return paths


def write_clipped_mndwi(parts: list[Path], roi: gpd.GeoSeries, output: Path) -> dict:
    datasets = [rasterio.open(path) for path in parts]
    try:
        if any(dataset.count != 1 for dataset in datasets):
            raise ValueError("Expected one MNDWI band per exported GeoTIFF")
        crs = datasets[0].crs
        if crs is None or any(dataset.crs != crs for dataset in datasets):
            raise ValueError("Exported GeoTIFF parts have inconsistent or missing CRS")
        pixels, transform = merge(datasets, nodata=NODATA)
        pixel_size = (abs(transform.a), abs(transform.e))
        if any(abs(value - 10.0) > 0.1 for value in pixel_size):
            raise ValueError(f"Export is not a 10 m grid: {pixel_size}")
        geometry = roi.to_crs(crs).iloc[0]
        inside = geometry_mask([mapping(geometry)], out_shape=pixels.shape[1:],
                               transform=transform, invert=True)
        values = pixels[0].astype("float32", copy=False)
        valid = inside & np.isfinite(values) & (values != NODATA)
        values[~valid] = NODATA
        if not valid.any():
            raise RuntimeError("MNDWI export has no valid pixels inside the ROI")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".part.tif")
        with rasterio.open(temporary, "w", driver="GTiff", width=values.shape[1],
                           height=values.shape[0], count=1, dtype="float32", crs=crs,
                           transform=transform, nodata=NODATA, compress="deflate",
                           tiled=True, BIGTIFF="IF_SAFER") as dst:
            dst.write(values, 1)
            dst.set_band_description(1, "MNDWI")
        temporary.replace(output)
        return {"width": values.shape[1], "height": values.shape[0],
                "valid_pixels": int(valid.sum()), "crs": str(crs),
                "pixel_size_m": list(pixel_size)}
    finally:
        for dataset in datasets:
            dataset.close()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roi", type=Path, required=True, help="tidal_roi.shp")
    p.add_argument("--output", type=Path, required=True, help="Single-band 10 m MNDWI GeoTIFF")
    p.add_argument("--config", type=Path, default=SCRIPT_DIR / "twr_config.json")
    p.add_argument("--start-date", type=parse_date)
    p.add_argument("--end-date", type=parse_date, help="Exclusive end date")
    p.add_argument("--cloud-max", type=float)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    config = gee_io.load_config(args.config)["gee"]
    start_date = args.start_date or config["start_date"]
    end_date = args.end_date or config["end_date"]
    cloud_max = args.cloud_max if args.cloud_max is not None else float(config["cloud_cover_max"])
    if start_date >= end_date or not 0 <= cloud_max <= 100:
        raise ValueError("Invalid date window or cloud-max")
    roi, export_crs = load_roi(args.roi)
    gee_io.setup_proxy(config)
    ee = gee_io.init_gee(config)
    region = ee.Geometry(mapping(roi.iloc[0]))
    image, scene_count = build_mndwi(ee, region, start_date, end_date, cloud_max)
    print(f"Scenes: {scene_count}; export grid: {export_crs}, 10 m", flush=True)
    prefix = gee_io.safe_description(f"TWR_MNDWI_{args.output.stem}_{int(time.time())}")
    task = ee.batch.Export.image.toDrive(
        image=image.unmask(NODATA).toFloat(), description=prefix,
        folder=config["drive_folder"], fileNamePrefix=prefix,
        region=region, scale=10, crs=export_crs, maxPixels=1e13,
        fileFormat="GeoTIFF", fileDimensions=8192, skipEmptyTiles=True,
        formatOptions={"noData": NODATA, "cloudOptimized": True},
    )
    task.start()
    print(f"GEE task: {task.id}", flush=True)
    gee_io.wait_task(task, prefix, int(config["task_poll_seconds"]))
    session = gee_io.init_drive(ee)
    folder_id = gee_io.get_drive_folder_id(session, config["drive_folder"])
    record_dir = args.output.parent / "mndwi_parts" / prefix
    parts = download_parts(session, folder_id, prefix, record_dir,
                           int(config["drive_sync_wait_seconds"]))
    raster = write_clipped_mndwi(parts, roi, args.output)
    metadata = {"source": "COPERNICUS/S2_SR_HARMONIZED", "index": "MNDWI",
                "formula": "(B3-B11)/(B3+B11)", "composite": "median_of_scene_MNDWI",
                "start_date": start_date, "end_date_exclusive": end_date,
                "cloud_cover_max": cloud_max, "scene_count": scene_count,
                "output_resolution_m": 10, "B11_native_resolution_m": 20,
                "B11_resampling": "bilinear", "roi": str(args.roi.resolve()),
                "output": str(args.output.resolve()), "gee_task_id": task.id,
                "raw_parts": [str(path) for path in parts], **raster}
    record = args.output.with_suffix(".json")
    record.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MNDWI: {args.output}", flush=True)


if __name__ == "__main__":
    main()
