# -*- coding: utf-8 -*-
"""Export per-image, per-segment water statistics from GEE to local CSV.

The Earth Engine credentials are also used for Google Drive downloads.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "twr_config.json"
RUN_TAG = time.strftime("%Y%m%d_%H%M%S")


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def resolve_workspace(config: dict) -> Path:
    return Path(config.get("workspace_root") or SCRIPT_DIR.parent).resolve()


def setup_proxy(gee_config: dict) -> None:
    if not gee_config.get("use_proxy", False):
        return
    proxy_url = f"http://{gee_config.get('proxy_host', '127.0.0.1')}:{gee_config.get('proxy_port', 9910)}"
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.setdefault(key, proxy_url)


def safe_description(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")
    return (safe or "twr")[:80]


def init_gee(gee_config: dict):
    import ee

    try:
        ee.Initialize(project=gee_config["project_id"])
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=gee_config["project_id"])
    print("GEE initialized")
    return ee


def init_drive(ee):
    from google.auth.transport.requests import AuthorizedSession

    return AuthorizedSession(ee.data.get_persistent_credentials())


def get_drive_folder_id(drive, folder_name: str) -> str:
    response = drive.get(
        "https://www.googleapis.com/drive/v3/files",
        params={
            "q": f"name = '{folder_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
            "fields": "nextPageToken,files(id,name)",
            "pageSize": 100,
        },
        timeout=30,
    )
    response.raise_for_status()
    folders = response.json().get("files", [])
    if not folders:
        raise FileNotFoundError(f"Drive export folder not found: {folder_name}")
    return folders[0]["id"]


def wait_task(task, name: str, interval_seconds: int) -> None:
    while True:
        status = task.status()
        state = status.get("state", "UNKNOWN")
        print(f"{name}: {state}")
        if state == "COMPLETED":
            return
        if state in {"FAILED", "CANCELLED"}:
            raise RuntimeError(f"GEE task failed: {status}")
        time.sleep(interval_seconds)


def download_csv_from_drive(drive, folder_id: str, file_prefix: str, output_csv: Path, wait_seconds: int, max_retry: int = 8):
    query = f"'{folder_id}' in parents and name contains '{file_prefix}' and trashed = false"
    for attempt in range(max_retry):
        response = drive.get(
            "https://www.googleapis.com/drive/v3/files",
            params={"q": query, "fields": "nextPageToken,files(id,name,createdTime)", "pageSize": 100},
            timeout=30,
        )
        response.raise_for_status()
        files = response.json().get("files", [])
        csv_files = [item for item in files if item.get("name", "").lower().endswith(".csv")]
        if csv_files:
            csv_files = sorted(csv_files, key=lambda item: item["createdTime"], reverse=True)
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            temporary = output_csv.with_suffix(output_csv.suffix + ".part")
            with drive.get(
                f"https://www.googleapis.com/drive/v3/files/{csv_files[0]['id']}",
                params={"alt": "media"},
                stream=True,
                timeout=120,
            ) as download:
                download.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in download.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
            temporary.replace(output_csv)
            print(f"downloaded: {output_csv}")
            return
        print(f"waiting for Drive CSV sync: {file_prefix} ({attempt + 1}/{max_retry})")
        time.sleep(wait_seconds)
    raise RuntimeError(f"CSV not found on Drive: {file_prefix}")


def output_dir(config: dict, workspace: Path, bay: str, river_id: str) -> Path:
    root = Path(config["output_root"])
    if not root.is_absolute():
        root = workspace / root
    return root / bay / str(river_id)


def build_landsat_collection(ee, segments_fc, gee_config: dict):
    start = gee_config["start_date"]
    end = gee_config["end_date"]
    cloud_max = float(gee_config["cloud_cover_max"])
    collections = [
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2"),
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"),
    ]
    merged = collections[0].merge(collections[1])
    return (
        merged.filterBounds(segments_fc.geometry())
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUD_COVER", cloud_max))
        .sort("system:time_start")
    )


def build_sentinel2_collection(ee, segments_fc, gee_config: dict):
    return (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(segments_fc.geometry())
        .filterDate(gee_config["start_date"], gee_config["end_date"])
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", float(gee_config["cloud_cover_max"])))
        .sort("system:time_start")
    )


def add_water_area_bands(ee, image):
    qa = image.select("QA_PIXEL")
    # Landsat C2 QA_PIXEL: bit 7 is water; cloud/shadow/snow bits are masked.
    water = qa.bitwiseAnd(1 << 7).neq(0)
    invalid = (
        qa.bitwiseAnd(1 << 1).neq(0)
        .Or(qa.bitwiseAnd(1 << 2).neq(0))
        .Or(qa.bitwiseAnd(1 << 3).neq(0))
        .Or(qa.bitwiseAnd(1 << 4).neq(0))
        .Or(qa.bitwiseAnd(1 << 5).neq(0))
    )
    valid = invalid.Not()
    pixel_area = ee.Image.pixelArea()
    water_area = pixel_area.updateMask(valid.And(water)).rename("water_area_m2")
    valid_area = pixel_area.updateMask(valid).rename("valid_area_m2")
    water_count = ee.Image.constant(1).updateMask(valid.And(water)).rename("water_pixel_count")
    valid_count = ee.Image.constant(1).updateMask(valid).rename("valid_pixel_count")
    return image.addBands([water_area, valid_area, water_count, valid_count])


def add_sentinel2_water_area_bands(ee, image):
    scl = image.select("SCL")
    valid = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    mndwi = image.normalizedDifference(["B3", "B11"])
    water = mndwi.gt(0)
    pixel_area = ee.Image.pixelArea()
    water_area = pixel_area.updateMask(valid.And(water)).rename("water_area_m2")
    valid_area = pixel_area.updateMask(valid).rename("valid_area_m2")
    water_count = ee.Image.constant(1).updateMask(valid.And(water)).rename("water_pixel_count")
    valid_count = ee.Image.constant(1).updateMask(valid).rename("valid_pixel_count")
    return image.addBands([water_area, valid_area, water_count, valid_count])


def build_water_collection(ee, segments_fc, config: dict):
    gee_config = config["gee"]
    source = str(config.get("water_source", "sentinel2")).lower()
    if source in {"sentinel2", "sentinel-2", "s2"}:
        return build_sentinel2_collection(ee, segments_fc, gee_config).map(
            lambda image: add_sentinel2_water_area_bands(ee, image)
        )
    if source in {"landsat", "landsat_c2", "landsat-c2"}:
        return build_landsat_collection(ee, segments_fc, gee_config).map(
            lambda image: add_water_area_bands(ee, image)
        )
    raise ValueError(f"unknown water_source: {source}")


def build_timeseries_fc(ee, segments_fc, config: dict):
    gee_config = config["gee"]
    collection = build_water_collection(ee, segments_fc, config)
    scale = int(gee_config["export_scale_m"])
    reducer = ee.Reducer.sum()

    def reduce_one(image):
        image = ee.Image(image)
        stats = image.select([
            "water_area_m2",
            "valid_area_m2",
            "water_pixel_count",
            "valid_pixel_count",
        ]).reduceRegions(
            collection=segments_fc,
            reducer=reducer,
            scale=scale,
            tileScale=4,
        )
        image_time = ee.Date(image.get("system:time_start")).format("YYYY-MM-dd'T'HH:mm:ss'Z'")
        property_names = image.propertyNames()
        image_id = ee.Algorithms.If(
            property_names.contains("LANDSAT_PRODUCT_ID"),
            image.get("LANDSAT_PRODUCT_ID"),
            ee.Algorithms.If(
                property_names.contains("PRODUCT_ID"),
                image.get("PRODUCT_ID"),
                image.get("system:index"),
            ),
        )
        sensor = ee.Algorithms.If(
            property_names.contains("SPACECRAFT_ID"),
            image.get("SPACECRAFT_ID"),
            ee.Algorithms.If(
                property_names.contains("SPACECRAFT_NAME"),
                image.get("SPACECRAFT_NAME"),
                "Sentinel-2",
            ),
        )
        cloud_cover = ee.Algorithms.If(
            property_names.contains("CLOUD_COVER"),
            image.get("CLOUD_COVER"),
            ee.Algorithms.If(
                property_names.contains("CLOUDY_PIXEL_PERCENTAGE"),
                image.get("CLOUDY_PIXEL_PERCENTAGE"),
                -1,
            ),
        )
        return stats.map(lambda feature: feature.set({
            "image_id": image_id,
            "image_time_utc": image_time,
            "sensor": sensor,
            "cloud_cover": cloud_cover,
            "water_source": config.get("water_source", "sentinel2"),
        }))

    return ee.FeatureCollection(collection.map(reduce_one)).flatten()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export TWR water timeseries from GEE")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--segments-geojson", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--water-source", choices=("sentinel2", "landsat"))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--submit-only", action="store_true", help="Submit GEE export and save task metadata without Drive download")
    parser.add_argument("--download-submitted", action="store_true", help="Download a completed export recorded in gee_export_task.json")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.water_source:
        config["water_source"] = args.water_source
    workspace = resolve_workspace(config)
    gee_config = config["gee"]
    out_dir = output_dir(config, workspace, args.bay, args.river_id)
    segments_geojson = args.segments_geojson or out_dir / "segments.geojson"
    output_csv = args.output_csv or out_dir / "water_timeseries.csv"
    if args.skip_existing and output_csv.exists():
        print(f"exists, skip: {output_csv}")
        return
    if not segments_geojson.exists():
        raise FileNotFoundError(f"segments geojson not found: {segments_geojson}")
    if args.dry_run:
        print(f"segments: {segments_geojson}")
        print(f"output: {output_csv}")
        return

    setup_proxy(gee_config)
    ee = init_gee(gee_config)
    if args.download_submitted:
        manifest = json.loads((out_dir / "gee_export_task.json").read_text(encoding="utf-8"))
        status = ee.data.getTaskStatus(manifest["task_id"])[0]
        if status.get("state") != "COMPLETED":
            raise RuntimeError(f"GEE export not completed: {status.get('state')} {status.get('error_message', '')}")
        drive = init_drive(ee)
        folder_id = get_drive_folder_id(drive, manifest["drive_folder"])
        download_csv_from_drive(
            drive, folder_id, manifest["description"], output_csv,
            int(gee_config["drive_sync_wait_seconds"]),
        )
        return

    with segments_geojson.open("r", encoding="utf-8") as stream:
        segments_json = json.load(stream)
    segments_fc = ee.FeatureCollection(segments_json)
    timeseries_fc = build_timeseries_fc(ee, segments_fc, config)
    description = safe_description(f"twr_{args.bay}_{args.river_id}_{RUN_TAG}")
    task = ee.batch.Export.table.toDrive(
        collection=timeseries_fc,
        description=description,
        folder=gee_config["drive_folder"],
        fileNamePrefix=description,
        fileFormat="CSV",
    )
    task.start()
    print(f"started table export: {description}")
    if args.submit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = out_dir / "gee_export_task.json"
        manifest.write_text(json.dumps({
            "task_id": task.id,
            "description": description,
            "drive_folder": gee_config["drive_folder"],
            "output_csv": str(output_csv),
            "bay": args.bay,
            "river_id": str(args.river_id),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"task id: {task.id}")
        print(f"wrote: {manifest}")
        return
    wait_task(task, description, int(gee_config["task_poll_seconds"]))
    drive = init_drive(ee)
    folder_id = get_drive_folder_id(drive, gee_config["drive_folder"])
    time.sleep(int(gee_config["drive_sync_wait_seconds"]))
    download_csv_from_drive(
        drive,
        folder_id,
        description,
        output_csv,
        int(gee_config["drive_sync_wait_seconds"]),
    )


if __name__ == "__main__":
    main()
