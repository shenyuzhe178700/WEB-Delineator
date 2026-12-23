# -*- coding: utf-8 -*-
"""GEE 多时相光谱+水体指数堆叠导出（专利实施例 S1/S2 的数据准备）。

与 auto3.py 的区别：
1. 不再把多年影像预先合成一张 MNDWI，而是保留逐景真实成像时刻；
2. 每期保留 Sentinel-2 B2/B3/B4/B5/B8/B11/B12 与 SCL，
   并预计算 MNDWI，全部期次 addBands 成“多时相堆叠 GeoTIFF”
   （band 名 B3_YYYYMM / B4_YYYYMM / B8_YYYYMM / B11_YYYYMM / MNDWI_YYYYMM）；
3. 同时写出 time_table.csv（band, bands, band_offset, datetime, cloud_percent），
   供 run_temporal_pipeline.py 使用（bands 列声明每期波段名与顺序）；
4. 本地严格裁剪为 bbox，断点续跑：已有成果的区域自动跳过。

用法：
    python export_multitemporal.py
    python export_multitemporal.py --txt "data/海湾坐标.txt" --output "data/多时相MNDWI" --mode best
    python export_multitemporal.py --bay "厦门港" --scale 100 --mode median --bands all
"""

import argparse
import csv
import hashlib
import os
import re
import sys
import time
import urllib.request
import zipfile
import requests
from contextlib import ExitStack
from shutil import copyfileobj
from datetime import datetime
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]  # 项目根（scripts/ 的上一级）
if str(CODE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "src"))

try:
    from project_config import (
        CLIENT_SECRET_FILE as PROJECT_CLIENT_SECRET_FILE,
        DRIVE_CREDENTIAL_FILE,
        configure_proxy,
        project_path,
    )

    configure_proxy()
except ModuleNotFoundError:
    DATA_ROOT = Path(os.environ.get("BAY_DATA_ROOT") or CODE_ROOT)
    _credential_roots = [
        *(
            [Path(os.environ["BAY_DATA_ROOT"])]
            if os.environ.get("BAY_DATA_ROOT", "").strip()
            else []
        ),
        CODE_ROOT / "区域sentinel数据下载",
        CODE_ROOT,
    ]
    CREDENTIAL_ROOT = next(
        (p for p in _credential_roots if (p / "client_secrets.json").is_file()),
        CODE_ROOT / "区域sentinel数据下载",
    )
    PROJECT_CLIENT_SECRET_FILE = CREDENTIAL_ROOT / "client_secrets.json"
    DRIVE_CREDENTIAL_FILE = CREDENTIAL_ROOT / "credentials.json"

    def project_path(*parts):
        return DATA_ROOT.joinpath(*parts)

    # 不覆盖用户网络设置；只有显式配置 BAY_PROXY 才启用指定代理。
    if os.environ.get("BAY_PROXY"):
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[key] = os.environ["BAY_PROXY"]

import ee
from google.auth.transport.requests import AuthorizedSession
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling
from pydrive2.auth import GoogleAuth
from pydrive2.drive import GoogleDrive

PROJECT_ID = os.environ.get("EE_PROJECT")
BASE_DIR = str(project_path())
DEFAULT_TXT = str(project_path("海湾坐标.txt"))
RAW_DIR = str(project_path("GEE_raw_temp"))
DRIVE_FOLDER = "GEE_Export"
CLIENT_SECRET = str(PROJECT_CLIENT_SECRET_FILE)
CREDENTIAL_FILE = str(DRIVE_CREDENTIAL_FILE)
MNDWI_NODATA = -9999.0

RUN_TAG = time.strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# 授权
# ---------------------------------------------------------------------------
def init_gee():
    try:
        ee.Initialize(project=PROJECT_ID)
        print("GEE 初始化成功")
    except Exception:
        print("GEE 需要重新授权...")
        ee.Authenticate()
        ee.Initialize(project=PROJECT_ID)
        print("GEE 初始化成功")


def init_drive(max_retry=2):
    """与 auto3.py 相同的增强版 Google Drive 授权。"""
    for attempt in range(max_retry + 1):
        try:
            gauth = GoogleAuth()
            gauth.settings["get_refresh_token"] = True
            gauth.LoadClientConfigFile(CLIENT_SECRET)
            if os.path.exists(CREDENTIAL_FILE):
                try:
                    gauth.LoadCredentialsFile(CREDENTIAL_FILE)
                except Exception:
                    print("授权文件无法读取，重新授权成功后再保存...")
                    gauth.credentials = None
            if gauth.credentials is None:
                print("首次授权 Google Drive，请在浏览器中登录 Google 账号...")
                gauth.GetFlow()
                gauth.flow.params.pop("approval_prompt", None)
                gauth.flow.params.update({"access_type": "offline", "prompt": "consent"})
                gauth.LocalWebserverAuth()
            elif gauth.access_token_expired:
                try:
                    print("Google Drive token 已过期，正在刷新...")
                    gauth.Refresh()
                except Exception as error:
                    print("token 刷新失败，需要重新授权：", error)
                    gauth = GoogleAuth()
                    gauth.settings["get_refresh_token"] = True
                    gauth.LoadClientConfigFile(CLIENT_SECRET)
                    gauth.GetFlow()
                    gauth.flow.params.update({"access_type": "offline", "prompt": "consent"})
                    gauth.LocalWebserverAuth()
            else:
                gauth.Authorize()
            gauth.SaveCredentialsFile(CREDENTIAL_FILE)
            print("Google Drive 授权成功")
            return GoogleDrive(gauth)
        except Exception as error:
            print(f"Google Drive 授权失败，第 {attempt + 1} 次：{error}")
            if attempt < max_retry:
                time.sleep(5)
    raise RuntimeError("Google Drive 授权失败")


# ---------------------------------------------------------------------------
# bbox / 区域 / 去云 / 指数
# ---------------------------------------------------------------------------
def build_region(region_spec):
    """由 bbox 或 download_regions 区域记录创建真实下载多边形。"""
    if isinstance(region_spec, dict) and region_spec.get("geometry"):
        return ee.Geometry.Polygon(
            region_spec["geometry"]["coordinates"],
            proj="EPSG:4326",
            geodesic=False,
        )
    bbox = region_spec.get("bbox") if isinstance(region_spec, dict) else region_spec
    return ee.Geometry.Rectangle(bbox, proj="EPSG:4326", geodesic=False)


def mask_s2_clouds(image, cloud_probability_max=60.0):
    scl = image.select("SCL")
    mask = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    cloud_image = ee.Image(image.get("cloud_probability"))
    cloud_mask = cloud_image.select("probability").lt(cloud_probability_max)
    return image.updateMask(mask.And(cloud_mask))


def _mndwi_of(image):
    return image.normalizedDifference(["B3", "B11"]).rename("MNDWI")


# Sentinel-2 核心光谱波段（S1 多光谱辅助修正只用这四个，其余波段不引入）
SPECTRAL_BANDS = ["B2", "B3", "B4", "B5", "B8", "B11", "B12"]


def period_band_names(period_suffix, with_spectral=True):
    """返回某一期的全部波段名（与堆叠内顺序一致）。"""
    if not with_spectral:
        return [f"MNDWI_{period_suffix}"]
    return [f"{band}_{period_suffix}" for band in [*SPECTRAL_BANDS, "SCL", "MNDWI"]]


def _build_period_image(month_image, period_suffix, with_spectral=True):
    """把一期影像组装成（B3,B4,B8,B11[,MNDWI]）_YYYYMM 多波段影像。"""
    if not with_spectral:
        return _mndwi_of(month_image).rename(f"MNDWI_{period_suffix}")
    spectral = month_image.select(SPECTRAL_BANDS).multiply(0.0001)
    scl = month_image.select("SCL").toFloat()
    mndwi = _mndwi_of(month_image).rename("MNDWI")
    period = spectral.addBands(scl).addBands(mndwi)
    return period.rename(period_band_names(period_suffix, with_spectral=True))


def _monthly_images(
    region,
    start_date,
    end_date,
    cloud_percent,
    mode,
    with_spectral=True,
    cloud_probability_max=60.0,
):
    """逐月生成一期（B3,B4,B8,B11[,MNDWI]）影像，返回 (images, records)。

    mode=best：每月取云量最低的一期；mode=median：每月中值合成。
    records 为 [{band, bands, band_offset, datetime, cloud_percent}]，
    bands 为该期全部波段名（| 分隔，与堆叠内顺序一致），
    band_offset 为该期第一个波段在堆叠中的 0 基索引。
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    surface_reflectance = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_percent))
    )
    cloud_probability = (
        ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
        .filterBounds(region)
        .filterDate(start_date, end_date)
    )
    collection = ee.ImageCollection(
        ee.Join.saveFirst("cloud_probability").apply(
            primary=surface_reflectance,
            secondary=cloud_probability,
            condition=ee.Filter.equals(
                leftField="system:index", rightField="system:index"
            ),
        )
    ).filter(ee.Filter.notNull(["cloud_probability"]))
    images = []
    records = []
    cursor = datetime(start.year, start.month, 1)
    band_offset = 0
    while cursor < end:
        next_month = _next_month(cursor)
        month_col = collection.filterDate(cursor.strftime("%Y-%m-%d"), next_month.strftime("%Y-%m-%d"))
        size = int(month_col.size().getInfo())
        if size <= 0:
            cursor = next_month
            continue
        suffix = cursor.strftime("%Y%m")
        if mode == "coverage":
            # 先以成像时刻分组；同轨相邻瓦片具有相同潮位时刻，
            # 不能把不同日期影像混合成一期再赋予单一潮位。
            scene_ids = month_col.aggregate_array("system:index").getInfo()
            groups = {}
            for scene_id in scene_ids:
                groups.setdefault(str(scene_id)[:15], []).append(scene_id)
            region_area = region.area(100)
            candidates = []
            for timestamp, ids in groups.items():
                group = month_col.filter(ee.Filter.inList("system:index", ids))
                fraction = float(group.geometry().intersection(region, ee.ErrorMargin(100)).area(100).divide(region_area).getInfo())
                cloud = float(group.aggregate_mean("CLOUDY_PIXEL_PERCENTAGE").getInfo())
                candidates.append((fraction, -cloud, timestamp, ids))
            fraction, negative_cloud, timestamp, ids = max(candidates)
            selected = month_col.filter(ee.Filter.inList("system:index", ids))
            # mosaic 最后一景优先，故按云量降序排列，使较低云量瓦片在重叠处优先。
            mosaic = selected.sort("CLOUDY_PIXEL_PERCENTAGE", False).map(
                lambda image: mask_s2_clouds(image, cloud_probability_max)
            ).mosaic()
            representative = datetime.strptime(timestamp, "%Y%m%dT%H%M%S")
            band_names = period_band_names(suffix, with_spectral)
            period_items = [(_build_period_image(mosaic, suffix, with_spectral),
                             representative, -negative_cloud,
                             "|".join(ids), band_names)]
            print(f"[{suffix}] 同时刻瓦片 {len(ids)} 景，范围覆盖 {fraction:.1%}", flush=True)
        elif mode == "best":
            best = ee.Image(month_col.sort("CLOUDY_PIXEL_PERCENTAGE").first())
            cloud = float(best.get("CLOUDY_PIXEL_PERCENTAGE").getInfo())
            scene_time = int(best.get("system:time_start").getInfo())
            month_image = _build_period_image(
                mask_s2_clouds(best, cloud_probability_max), suffix, with_spectral
            )
            representative = datetime.utcfromtimestamp(scene_time / 1000.0)
            scene_id = str(best.get("system:index").getInfo())
            band_names = period_band_names(suffix, with_spectral)
            period_items = [(month_image, representative, cloud, scene_id, band_names)]
        elif mode == "median":
            cloud = float(month_col.aggregate_mean("CLOUDY_PIXEL_PERCENTAGE").getInfo())
            median_image = month_col.map(
                lambda image: mask_s2_clouds(image, cloud_probability_max)
            ).median()
            month_image = _build_period_image(median_image, suffix, with_spectral)
            representative = datetime(cursor.year, cursor.month, 15)
            band_names = period_band_names(suffix, with_spectral)
            period_items = [(month_image, representative, cloud, f"median_{suffix}", band_names)]
        else:
            period_items = []
            scene_list = month_col.sort("system:time_start").toList(size)
            for scene_index in range(size):
                scene = ee.Image(scene_list.get(scene_index))
                scene_time = int(scene.get("system:time_start").getInfo())
                representative = datetime.utcfromtimestamp(scene_time / 1000.0)
                scene_suffix = representative.strftime("%Y%m%dT%H%M%S")
                scene_id = str(scene.get("system:index").getInfo())
                cloud = float(scene.get("CLOUDY_PIXEL_PERCENTAGE").getInfo())
                band_names = period_band_names(scene_suffix, with_spectral)
                period_items.append((
                    _build_period_image(
                        mask_s2_clouds(scene, cloud_probability_max),
                        scene_suffix,
                        with_spectral,
                    ),
                    representative,
                    cloud,
                    scene_id,
                    band_names,
                ))
        for period_image, representative, cloud, scene_id, band_names in period_items:
            images.append(period_image)
            records.append(
                {
                    "scene_id": scene_id,
                    "band": next(
                        (name for name in band_names if name.startswith("MNDWI_")),
                        band_names[0],
                    ),
                    "bands": "|".join(band_names),
                    "band_offset": band_offset,
                    "datetime": representative.strftime("%Y-%m-%dT%H:%M:%S"),
                    "cloud_percent": round(cloud, 2),
                    "composite_mode": mode,
                }
            )
            band_offset += len(band_names)
        cursor = next_month
    return images, records


def _next_month(moment):
    year, month = moment.year, moment.month
    if month == 12:
        return datetime(year + 1, 1, 1)
    return datetime(year, month + 1, 1)


# ---------------------------------------------------------------------------
# 导出 / 下载 / 严格裁剪（沿用 auto3.py 流程）
# ---------------------------------------------------------------------------
def start_export(image, description, region, scale, *, band_count=1):
    if not re.fullmatch(r"[A-Za-z0-9._,:;\-]{1,100}", description):
        raise ValueError(f"GEE description 非法：{description}")
    if band_count < 1:
        raise ValueError("导出波段数须为正整数")
    # Earth Engine limits each uncompressed export shard to 16 GiB. Keep a
    # fourfold safety margin because a temporal stack may have hundreds of bands.
    max_side = int(np.sqrt((4 * 1024 ** 3) / (4 * band_count)))
    file_dimensions = min(8192, max(256, (max_side // 256) * 256))
    task = ee.batch.Export.image.toDrive(
        image=image.toFloat().unmask(MNDWI_NODATA),
        description=description,
        folder=DRIVE_FOLDER,
        fileNamePrefix=description,
        region=region,
        scale=scale,
        crs="EPSG:4326",
        maxPixels=1e13,
        fileFormat="GeoTIFF",
        fileDimensions=file_dimensions,
        formatOptions={"cloudOptimized": False, "noData": MNDWI_NODATA},
    )
    task.start()
    print(f"已提交导出任务：{description}")
    return task


def wait_task(task, name, interval=10, timeout_s=21600):
    print(f"等待任务完成：{name}")
    deadline = time.monotonic() + timeout_s
    while True:
        status = task.status()
        state = status.get("state", "UNKNOWN")
        print(f"{name} 当前状态：{state}")
        if state == "COMPLETED":
            return
        if state in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"{name} 失败：{status}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待导出超时：{name}；GEE 任务仍可能运行，请在任务面板检查")
        time.sleep(interval)


def get_or_create_drive_folder_id(drive, folder_name):
    query = (
        f"title='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    )
    folders = drive.ListFile({"q": query}).GetList()
    if folders:
        return folders[0]["id"]
    folder = drive.CreateFile({"title": folder_name, "mimeType": "application/vnd.google-apps.folder"})
    folder.Upload()
    return folder["id"]


def init_drive_api():
    """Reuse Earth Engine's Drive-scoped credentials, without a second OAuth flow."""
    return AuthorizedSession(ee.data.get_persistent_credentials())


def _drive_api_files(session, query, *, fields="nextPageToken,files(id,name)"):
    files = []
    page_token = None
    while True:
        params = {"q": query, "fields": fields, "pageSize": 1000}
        if page_token:
            params["pageToken"] = page_token
        for retry in range(5):
            try:
                response = session.get("https://www.googleapis.com/drive/v3/files", params=params, timeout=60)
                response.raise_for_status()
                payload = response.json()
                break
            except requests.exceptions.RequestException:
                if retry == 4:
                    raise
                time.sleep(2 * (retry + 1))
        files.extend(payload.get("files", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            return files


def get_drive_folder_id_api(session, folder_name):
    safe_name = folder_name.replace("'", "\\'")
    folders = _drive_api_files(
        session,
        f"name = '{safe_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
    )
    if not folders:
        raise FileNotFoundError(f"Drive 导出文件夹不存在：{folder_name}")
    if len(folders) != 1:
        raise RuntimeError(f"Drive 存在多个同名导出文件夹：{folder_name}")
    return folders[0]["id"]


def download_from_drive_api(session, folder_id, file_prefix, raw_path,
                            *, max_retry=8, wait_seconds=10):
    """Stream all GeoTIFF export parts through Drive v3 and merge them."""
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    safe_prefix = file_prefix.replace("'", "\\'")
    query = f"'{folder_id}' in parents and name contains '{safe_prefix}' and trashed = false"
    pattern = re.compile(re.escape(file_prefix) + r"(?:-\d+-\d+)?\.tif$", re.IGNORECASE)
    files = []
    for attempt in range(max_retry):
        files = sorted(
            (item for item in _drive_api_files(session, query, fields="nextPageToken,files(id,name,size)")
             if pattern.fullmatch(item.get("name", ""))),
            key=lambda item: item["name"],
        )
        if files:
            break
        print(f"等待 Drive GeoTIFF 同步：{file_prefix} ({attempt + 1}/{max_retry})", flush=True)
        time.sleep(wait_seconds)
    if not files:
        raise FileNotFoundError(f"Drive 中找不到 GeoTIFF：{file_prefix}")
    if len({item["name"] for item in files}) != len(files):
        raise RuntimeError(f"Drive 中存在重复导出分片：{file_prefix}")

    parts = []
    for index, item in enumerate(files):
        part = raw_path.with_name(f"{raw_path.stem}.part{index}.tif")
        expected_size = int(item["size"])
        if not part.is_file() or part.stat().st_size != expected_size:
            temporary = part.with_suffix(".download")
            offset = temporary.stat().st_size if temporary.is_file() else 0
            if offset > expected_size:
                raise RuntimeError(f"Drive 分片超过预期大小：{item['name']}")
            while offset < expected_size:
                end = min(expected_size, offset + 16 * 1024 * 1024) - 1
                for retry in range(3):
                    try:
                        if temporary.is_file() and temporary.stat().st_size != offset:
                            with temporary.open("r+b") as stream:
                                stream.truncate(offset)
                        with session.get(
                            f"https://www.googleapis.com/drive/v3/files/{item['id']}",
                            params={"alt": "media"},
                            headers={"Range": f"bytes={offset}-{end}"},
                            stream=True, timeout=(30, 120),
                        ) as response:
                            response.raise_for_status()
                            if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-{end}/"):
                                raise RuntimeError(f"Drive 未按范围返回：{item['name']} {response.status_code}")
                            with temporary.open("ab") as stream:
                                for chunk in response.iter_content(chunk_size=1024 * 1024):
                                    if chunk:
                                        stream.write(chunk)
                        if temporary.stat().st_size != end + 1:
                            raise RuntimeError(f"Drive 分片下载长度不符：{item['name']}")
                        offset = end + 1
                        if offset == expected_size or offset % (256 * 1024 * 1024) == 0:
                            print(f"Drive 下载 {item['name']}：{offset}/{expected_size} 字节", flush=True)
                        break
                    except Exception:
                        if retry == 2:
                            raise
                        time.sleep(2 * (retry + 1))
            temporary.replace(part)
        with rasterio.open(part) as dataset:
            if dataset.count < 1 or dataset.width < 1 or dataset.height < 1:
                raise RuntimeError(f"Drive 导出分片无效：{item['name']}")
        parts.append(part)

    if len(parts) == 1:
        parts[0].replace(raw_path)
    else:
        from rasterio.merge import merge

        merged = raw_path.with_suffix(".merged.tif")
        with ExitStack() as context:
            datasets = [context.enter_context(rasterio.open(part)) for part in parts]
            if len({dataset.count for dataset in datasets}) != 1 or len({str(dataset.crs) for dataset in datasets}) != 1:
                raise RuntimeError("Drive 导出分片波段数或坐标系不一致")
            merge(
                datasets, dst_path=str(merged), nodata=MNDWI_NODATA,
                mem_limit=64,
                dst_kwds={"BIGTIFF": "YES", "tiled": True, "compress": "deflate",
                           "blockxsize": 256, "blockysize": 256},
            )
        merged.replace(raw_path)
        for part in parts:
            part.unlink()
    return raw_path


def collect_bay_api(info, session, folder_id, *, task_completed=False):
    """Complete an existing Earth Engine export using the Drive API transport."""
    description = info["description"]
    if not task_completed:
        wait_task(info["task"], description)
    download_from_drive_api(session, folder_id, description, info["raw_path"])
    force_exact_bbox(info["raw_path"], str(info["final_tif"]), info["bbox"], info["scale"], MNDWI_NODATA)
    if info.get("geometry"):
        from rasterio.features import geometry_mask

        with rasterio.open(info["final_tif"], "r+") as dataset:
            inside = geometry_mask(
                [info["geometry"]], out_shape=(dataset.height, dataset.width),
                transform=dataset.transform, invert=True,
            )
            for index in range(1, dataset.count + 1):
                layer = dataset.read(index)
                layer[~inside] = MNDWI_NODATA
                dataset.write(layer, index)
            dataset.update_tags(region_mask="input_polygon")
    with info["final_csv"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "scene_id", "band", "bands", "band_offset", "datetime",
            "cloud_percent", "composite_mode",
        ])
        writer.writeheader()
        writer.writerows(info["records"])
    print(f"[完成] {info['name']} -> {info['final_tif']}（{len(info['records'])} 期，Drive API）")


def download_from_drive(drive, folder_id, file_prefix, raw_path, max_retry=6):
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(max_retry):
        try:
            query = (
                f"title contains '{file_prefix}' and '{folder_id}' in parents and trashed=false"
            )
            files = drive.ListFile({"q": query}).GetList()
            if not files:
                print(f"暂未找到文件：{file_prefix}，等待 Google Drive 同步...")
                time.sleep(10)
                continue
            pattern = re.compile(re.escape(file_prefix) + r'(?:-\d+-\d+)?\.tif$')
            files = [item for item in files if pattern.fullmatch(item['title'])]
            files.sort(key=lambda item: item['title'])
            if not files:
                raise RuntimeError("Drive 中尚未出现匹配的 GeoTIFF")
            if len({item['title'] for item in files}) != len(files):
                raise RuntimeError("Drive 中存在同名导出文件，请先确认导出任务")
            parts = []
            for index, item in enumerate(files):
                part = Path(raw_path).with_name(Path(raw_path).stem + f'.part{index}.tif')
                print(f"正在下载：{item['title']}")
                item.GetContentFile(str(part))
                if not part.is_file() or not part.stat().st_size:
                    raise RuntimeError("下载分片为空")
                parts.append(part)
            if len(parts) == 1:
                parts[0].replace(raw_path)
            else:
                from contextlib import ExitStack
                from rasterio.merge import merge
                merged = Path(raw_path).with_suffix('.merged.tif')
                with ExitStack() as context:
                    datasets = [context.enter_context(rasterio.open(part)) for part in parts]
                    merge(datasets, dst_path=str(merged))
                merged.replace(raw_path)
                for part in parts:
                    part.unlink()
            if not os.path.exists(raw_path) or os.path.getsize(raw_path) == 0:
                raise RuntimeError("下载文件缺失或为空。")
            print(f"已保存到：{raw_path}")
            return
        except Exception as error:
            print(f"下载失败，第 {attempt + 1} 次：{error}")
            if attempt < max_retry - 1:
                time.sleep(10)
    raise RuntimeError(f"多次重试后仍无法下载文件：{file_prefix}")


def force_exact_bbox(input_tif, output_tif, bbox, scale_m=100, nodata_value=None):
    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lat = (min_lat + max_lat) / 2.0
    yres = scale_m / 111320.0
    xres = scale_m / (111320.0 * np.cos(np.deg2rad(mid_lat)))
    width = int(np.ceil((max_lon - min_lon) / xres))
    height = int(np.ceil((max_lat - min_lat) / yres))
    dst_transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    with rasterio.open(input_tif) as src:
        if nodata_value is None:
            nodata_value = src.nodata
        if nodata_value is None:
            nodata_value = 0
        profile = src.profile.copy()
        # Source strips may be shorter than 16 pixels. Switching to tiled
        # output must not inherit an invalid source block size.
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update({
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": src.count,
            "crs": "EPSG:4326",
            "transform": dst_transform,
            "nodata": nodata_value,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "BIGTIFF": "YES",
        })
        with rasterio.open(output_tif, "w", **profile) as dst:
            for index in range(1, src.count + 1):
                description = src.descriptions[index - 1]
                reproject(
                    source=rasterio.band(src, index),
                    destination=rasterio.band(dst, index),
                    src_nodata=src.nodata,
                    dst_nodata=nodata_value,
                    resampling=Resampling.nearest if description and description.startswith("SCL_") else Resampling.bilinear,
                )
                if description:
                    dst.set_band_description(index, description)
    print("严格裁剪完成：", output_tif)


# ---------------------------------------------------------------------------
# bbox 解析（兼容 海湾坐标.txt 与 海湾坐标集1.txt）
# ---------------------------------------------------------------------------
def parse_bbox(text):
    numbers = [float(item) for item in re.findall(r"[\d.]+", text)]
    if len(numbers) < 4:
        return None
    numbers = numbers[:4]
    # 优先按“经度绝对值>90、纬度绝对值<=90”分组（中国海域均适用），
    # 兼容 经纬交替 / 经度在前 / 纬度在前 任意顺序
    lats = sorted(item for item in numbers if abs(item) <= 90)
    lons = sorted(item for item in numbers if abs(item) > 90)
    if len(lats) == 2 and len(lons) == 2:
        return [lons[0], lats[0], lons[1], lats[1]]
    # 回退原逻辑：前两个为同一坐标范围、后两个为另一范围
    lat_lo, lat_hi, lon_lo, lon_hi = numbers[0], numbers[1], numbers[2], numbers[3]
    if lat_lo > 90 or lat_hi > 90:
        lat_lo, lon_lo = lon_lo, lat_lo
        lat_hi, lon_hi = lon_hi, lat_hi
    return [min(lon_lo, lon_hi), min(lat_lo, lat_hi), max(lon_lo, lon_hi), max(lat_lo, lat_hi)]


def load_bays(txt_file):
    bays = []
    with Path(txt_file).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line or "|" not in line or line.startswith("| 海湾"):
                continue
            parts = [part.strip() for part in line.strip("|").split("|")]
            if len(parts) < 3:
                continue
            name = parts[0]
            bbox = parse_bbox(parts[1] + " " + parts[2])
            if bbox:
                bays.append({"name": name, "bbox": bbox})
    return bays


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def submit_bay(bay, args):
    """阶段一：检查断点、构建多时相堆叠并提交 GEE 导出任务。

    返回 info dict（供 collect_bay 收尾）；断点跳过或无影像时返回 None。
    """
    name = str(bay["name"]).strip()
    safe = re.sub(r"[\\/:*?\"<>|\s]+", "_", name)
    out_dir = Path(args.output) / safe
    final_tif = out_dir / f"{safe}_MNDWI_stack.tif"
    final_csv = out_dir / "time_table.csv"
    if final_tif.is_file() and final_csv.is_file() and not args.force:
        print(f"[跳过] 已存在成果：{final_tif}")
        return None
    out_dir.mkdir(parents=True, exist_ok=True)

    region = build_region(bay)
    # GEE description 只允许 [A-Za-z0-9._,:;\-]：中文名转 ASCII + 短哈希
    safe_ascii = re.sub(r"[^A-Za-z0-9_]", "_", safe).strip("_") or "bay"
    name_hash = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
    description = f"MT_{safe_ascii}_{name_hash}_{RUN_TAG}"
    images, records = _monthly_images(
        region, args.start, args.end, args.cloud, args.mode,
        with_spectral=args.bands == "all",
        cloud_probability_max=args.cloud_probability,
    )
    if not images:
        print(f"[跳过] {name} 在时间范围内无有效影像")
        return None
    stack = ee.Image(images[0])
    for image in images[1:]:
        stack = stack.addBands(image)
    stack = stack.clip(region)

    raw_path = str(out_dir / "_drive_raw" / f"{description}.tif")
    band_count = sum(len(record["bands"].split("|")) for record in records)
    task = start_export(stack, description, region, args.scale, band_count=band_count)
    print(f"[已提交] {name}：{description}（{len(records)} 期，{args.bands} 波段模式）")
    return {
        "name": name,
        "description": description,
        "raw_path": raw_path,
        "final_tif": final_tif,
        "final_csv": final_csv,
        "records": records,
        "bbox": bay["bbox"],
        "geometry": bay.get("geometry"),
        "scale": int(args.scale),
        "task": task,
    }


def collect_bay(info, drive, folder_id):
    """阶段二：等待任务完成、下载、严格裁剪并写出 time_table.csv。"""
    description = info["description"]
    wait_task(info["task"], description)
    download_from_drive(drive, folder_id, description, info["raw_path"])
    force_exact_bbox(
        info["raw_path"], str(info["final_tif"]), info["bbox"], info["scale"], MNDWI_NODATA
    )
    if info.get("geometry"):
        from rasterio.features import geometry_mask

        with rasterio.open(info["final_tif"], "r+") as dataset:
            inside = geometry_mask(
                [info["geometry"]],
                out_shape=(dataset.height, dataset.width),
                transform=dataset.transform,
                invert=True,
            )
            data = dataset.read()
            data[:, ~inside] = MNDWI_NODATA
            dataset.write(data)
            dataset.update_tags(region_mask="input_polygon")
    if os.path.exists(info["raw_path"]):
        os.remove(info["raw_path"])
    with info["final_csv"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scene_id", "band", "bands", "band_offset", "datetime",
                "cloud_percent", "composite_mode",
            ],
        )
        writer.writeheader()
        for record in info["records"]:
            writer.writerow(record)
    print(f"[完成] {info['name']} -> {info['final_tif']}（{len(info['records'])} 期）")


def _direct_download_file(image, tile_bbox, scale, target):
    """通过 Earth Engine 临时下载地址取得一个受控尺寸的多波段瓦片。"""
    region = ee.Geometry.Rectangle(tile_bbox, proj="EPSG:4326", geodesic=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        try:
            with rasterio.open(target) as dataset:
                if dataset.count > 0 and dataset.width > 0 and dataset.height > 0:
                    return
        except Exception:
            pass
    downloaded = target.with_suffix(".partial")
    last_error = None
    for attempt in range(1, 5):
        try:
            url = image.unmask(MNDWI_NODATA).getDownloadURL({
                "region": region,
                "scale": int(scale),
                "crs": "EPSG:4326",
                "format": "GEO_TIFF",
                "filePerBand": False,
            })
            request = urllib.request.Request(url, headers={"User-Agent": "BayBoundaryDirectDownload/2.2.1"})
            with urllib.request.urlopen(request, timeout=180) as response, downloaded.open("wb") as handle:
                copyfileobj(response, handle)
            if downloaded.stat().st_size == 0:
                raise RuntimeError("GEE直下返回空文件")
            downloaded.replace(target)
            break
        except Exception as error:
            last_error = error
            if downloaded.exists():
                downloaded.unlink()
            if attempt == 4:
                raise RuntimeError(
                    f"GEE直下瓦片连续失败：{tile_bbox}；底层错误："
                    f"{type(last_error).__name__}: {last_error}"
                ) from error
            time.sleep(attempt * 4)
    if zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".tif")]
            if len(members) != 1:
                raise RuntimeError(f"GEE 直下压缩包内TIF数量异常：{members}")
            extracted = target.with_suffix(".unzipped.tif")
            with archive.open(members[0]) as source, extracted.open("wb") as destination:
                destination.write(source.read())
        target.unlink()
        extracted.replace(target)
    with rasterio.open(target) as dataset:
        if dataset.count <= 0 or dataset.width <= 0 or dataset.height <= 0:
            raise RuntimeError(f"GEE 直下瓦片无效：{target}")


def direct_download_bay(bay, args, *, tile_grid=2):
    """不经Google Drive，按期次和空间瓦片直接下载并组装堆叠。"""
    name = str(bay["name"]).strip()
    safe = re.sub(r"[\/:*?\"<>|\s]+", "_", name)
    out_dir = Path(args.output) / safe
    final_tif = out_dir / f"{safe}_MNDWI_stack.tif"
    final_csv = out_dir / "time_table.csv"
    if final_tif.is_file() and final_csv.is_file() and not args.force:
        print(f"[跳过] 已存在成果：{final_tif}")
        return {"final_tif": str(final_tif), "final_csv": str(final_csv), "resumed": True}
    out_dir.mkdir(parents=True, exist_ok=True)
    region = build_region(bay)
    images, records = _monthly_images(
        region, args.start, args.end, args.cloud, args.mode,
        with_spectral=args.bands == "all",
        cloud_probability_max=args.cloud_probability,
    )
    if not images:
        raise RuntimeError(f"{name} 在时间范围内无有效影像")
    min_lon, min_lat, max_lon, max_lat = map(float, bay["bbox"])
    grid = max(1, int(tile_grid))
    lon_edges = np.linspace(min_lon, max_lon, grid + 1)
    lat_edges = np.linspace(min_lat, max_lat, grid + 1)
    temp_root = out_dir / "_direct_tiles"
    period_paths = []
    for period_index, image in enumerate(images):
        period_path = temp_root / f"period_{period_index:03d}.tif"
        expected_count = len(records[period_index]["bands"].split("|"))
        # --force 表示空间范围、时间或处理条件可能已变更；此时不得复用
        # 旧分期瓦片，否则最终栅格可能与当前 bbox 不一致。
        if period_path.is_file() and not args.force:
            try:
                with rasterio.open(period_path) as completed_period:
                    if completed_period.count == expected_count:
                        period_paths.append(period_path)
                        print(f"[复用] {name} 第 {period_index + 1}/{len(images)} 期")
                        continue
            except Exception:
                pass
        tile_paths = []
        print(f"[直下] {name} 第 {period_index + 1}/{len(images)} 期")
        for row in range(grid):
            for col in range(grid):
                tile = temp_root / f"p{period_index:03d}_r{row}_c{col}.tif"
                tile_bbox = [
                    float(lon_edges[col]), float(lat_edges[row]),
                    float(lon_edges[col + 1]), float(lat_edges[row + 1]),
                ]
                _direct_download_file(image, tile_bbox, args.scale, tile)
                tile_paths.append(tile)
        with ExitStack() as context:
            datasets = [context.enter_context(rasterio.open(path)) for path in tile_paths]
            from rasterio.merge import merge
            merge(datasets, dst_path=str(period_path), nodata=MNDWI_NODATA)
        period_paths.append(period_path)

    mid_lat = (min_lat + max_lat) / 2.0
    yres = args.scale / 111320.0
    xres = args.scale / (111320.0 * np.cos(np.deg2rad(mid_lat)))
    width = int(np.ceil((max_lon - min_lon) / xres))
    height = int(np.ceil((max_lat - min_lat) / yres))
    dst_transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    total_bands = sum(len(record["bands"].split("|")) for record in records)
    profile = {
        "driver": "GTiff", "height": height, "width": width,
        "count": total_bands, "dtype": "float32", "crs": "EPSG:4326",
        "transform": dst_transform, "nodata": MNDWI_NODATA,
        "compress": "deflate", "tiled": True, "BIGTIFF": "YES",
    }
    with rasterio.open(final_tif, "w", **profile) as destination:
        destination_index = 1
        for period_path, record in zip(period_paths, records):
            names = record["bands"].split("|")
            with rasterio.open(period_path) as source:
                if source.count != len(names):
                    raise RuntimeError(
                        f"直下期次波段数不一致：{source.count} != {len(names)}"
                    )
                for source_index, band_name in enumerate(names, start=1):
                    layer = np.full((height, width), MNDWI_NODATA, dtype=np.float32)
                    reproject(
                        source=rasterio.band(source, source_index), destination=layer,
                        src_transform=source.transform, src_crs=source.crs,
                        src_nodata=source.nodata, dst_transform=dst_transform,
                        dst_crs="EPSG:4326", dst_nodata=MNDWI_NODATA,
                        resampling=Resampling.nearest if band_name.startswith("SCL_") else Resampling.bilinear,
                    )
                    destination.write(layer, destination_index)
                    destination.set_band_description(destination_index, band_name)
                    destination_index += 1
        destination.update_tags(
            source="COPERNICUS/S2_SR_HARMONIZED",
            download_transport="earth_engine_direct_tiled",
            period_count=len(records),
        )
    with final_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "scene_id", "band", "bands", "band_offset", "datetime",
            "cloud_percent", "composite_mode",
        ])
        writer.writeheader()
        writer.writerows(records)
    print(f"[完成] {name} -> {final_tif}（{len(records)} 期，GEE直下）")
    return {"final_tif": str(final_tif), "final_csv": str(final_csv), "resumed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description="GEE 多时相光谱+MNDWI 堆叠导出")
    parser.add_argument("--txt", default=DEFAULT_TXT, help="海湾坐标文件（与 --bbox 二选一）")
    parser.add_argument("--bbox", default="", help="直接指定经纬度范围，如 --bbox \"115.48,22.58,115.89,23.03\"（lon_lo,lat_lo,lon_hi,lat_hi，也可 lat 在前自动识别）")
    parser.add_argument("--bay-name", default="", help="--bbox 模式下的海湾名称（用于命名成果）")
    parser.add_argument("--output", default=str(project_path("多时相MNDWI")), help="成果目录")
    parser.add_argument("--start", default="2021-05-20")
    parser.add_argument("--end", default="2026-05-20")
    parser.add_argument("--scale", type=int, default=20)
    parser.add_argument("--cloud", type=float, default=40.0)
    parser.add_argument(
        "--mode", choices=("all-valid", "best", "coverage", "median"), default="best",
        help="coverage 每月选同一成像时刻的相邻瓦片拼接；best 最低云量单景；all-valid 适合较短时段；median 仅供旧流程",
    )
    parser.add_argument(
        "--cloud-probability", type=float, default=60.0,
        help="像元级云概率上限（0-100）",
    )
    parser.add_argument(
        "--bands",
        choices=("all", "mndwi"),
        default="all",
        help="all：每期导出 B2/B3/B4/B5/B8/B11/B12/SCL+MNDWI（默认）；"
             "mndwi：仅导出 MNDWI（旧版单波段堆叠，兼容旧流程）",
    )
    parser.add_argument("--bay", default="", help="只处理指定海湾名称（模糊匹配）")
    parser.add_argument("--index", type=int, default=-1, help="只处理指定序号（从 0 开始）")
    parser.add_argument("--force", action="store_true", help="忽略断点续跑强制重跑")
    args = parser.parse_args(argv)
    if args.mode == "median":
        print("提示：median 没有唯一成像潮位，仅供旧流程使用；潮位约束处理请用 all-valid 或 best")

    bays = []
    if args.bbox:
        parsed_bbox = parse_bbox(args.bbox)
        if not parsed_bbox:
            print("无法解析 --bbox，请提供 4 个数字（lon_lo,lat_lo,lon_hi,lat_hi）")
            return 2
        bays = [{"name": args.bay_name or "自定义海湾", "bbox": parsed_bbox}]
    else:
        bays = load_bays(args.txt)
    if not bays:
        print("未解析到任何海湾坐标")
        return 2
    init_gee()
    selected = bays
    if not args.bbox and args.bay:
        selected = [bay for bay in bays if args.bay in str(bay["name"])]
    elif not args.bbox and args.index >= 0:
        selected = [bays[args.index]]
    if not selected:
        print("未匹配到指定海湾")
        return 2
    # 两阶段批量：先全部提交导出任务（GEE 侧并行处理），再统一等待/下载
    submitted = []
    for bay in selected:
        try:
            info = submit_bay(bay, args)
            if info:
                submitted.append(info)
        except Exception as error:
            print(f"[失败] {bay['name']}：{type(error).__name__}: {error}")
    if not submitted:
        print("没有需要导出的海湾（全部为断点跳过或无影像）")
        return 0
    drive = init_drive()
    folder_id = get_or_create_drive_folder_id(drive, DRIVE_FOLDER)
    for info in submitted:
        try:
            collect_bay(info, drive, folder_id)
        except Exception as error:
            print(f"[失败] {info['name']}：{type(error).__name__}: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
