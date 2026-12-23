# -*- coding: utf-8 -*-
"""多时相输入读取与通用输出工具。

支持两类输入组织方式：
1. 多时相堆叠 GeoTIFF（band = 时相）+ time_table.csv；
2. 目录内每期一个 GeoTIFF + time_table.csv（file 列指向各期文件）。
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.transform import from_bounds


# ---------------------------------------------------------------------------
# 名称与 JSON
# ---------------------------------------------------------------------------
def safe_name(value: Any) -> str:
    """把任意名称转为安全文件名片段。"""
    text = str(value or "").strip()
    text = re.sub(r"[\\/:*?\"<>|\s]+", "_", text)
    return text.strip("_") or "scene"


def json_ready(value: Any) -> Any:
    """把 numpy / tuple 等转换为可 JSON 序列化的结构。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, Iterable):
        return [json_ready(item) for item in value]
    return str(value)


def write_json(path: str | Path, payload: Mapping[str, Any]) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, ensure_ascii=False, indent=2)
    return str(target)


# ---------------------------------------------------------------------------
# 时间表
# ---------------------------------------------------------------------------
_TIME_ALIASES = {
    "band": ("band", "band_name", "bandname", "layer"),
    "file": ("file", "path", "tif", "filename", "影像"),
    "datetime": ("datetime", "date", "time", "acq_time", "成像时间", "时间"),
    "cloud": ("cloud", "cloud_percent", "cloudy", "cloudy_pixel_percentage", "云量"),
    "tide": ("tide", "tide_level", "water_level", "潮位"),
}


def _first(row: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in row and str(row[name]).strip() != "":
            return row[name]
    return default


def read_time_table(path: str | Path) -> list[dict[str, Any]]:
    """读取 time_table.csv，返回规范化记录列表。"""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"时间表不存在：{source}")
    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"时间表为空：{source}")
    for index, row in enumerate(rows):
        band = _first(row, _TIME_ALIASES["band"])
        file_ = _first(row, _TIME_ALIASES["file"])
        datetime_ = _first(row, _TIME_ALIASES["datetime"])
        cloud = _first(row, _TIME_ALIASES["cloud"], default="")
        tide = _first(row, _TIME_ALIASES["tide"], default="")
        bands = _first(row, ("bands", "band_list", "波段"), default="")
        band_offset = _first(row, ("band_offset", "offset"), default="")
        if datetime_ is None:
            raise ValueError(f"时间表第 {index + 1} 行缺少时间列：{row}")
        record: dict[str, Any] = {
            "row": index + 1,
            "band": str(band).strip() if band is not None else None,
            "file": str(file_).strip() if file_ is not None else None,
            "datetime": str(datetime_).strip(),
            "cloud_percent": _to_float(cloud, 0.0),
            "tide_level": _to_float(tide, None),
        }
        for optional_name in ("scene_id", "composite_mode", "tide_source"):
            value = row.get(optional_name)
            if value is not None and str(value).strip():
                record[optional_name] = str(value).strip()
        if str(bands).strip():
            record["bands"] = [
                name.strip() for name in str(bands).split("|") if name.strip()
            ]
        if str(band_offset).strip() != "":
            record["band_offset"] = _to_float(band_offset, None)
        records.append(record)
    records.sort(key=lambda item: item["datetime"])
    return records


def _to_float(value: Any, default: Any = None) -> Any:
    try:
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# 栅格读写
# ---------------------------------------------------------------------------
def write_geotiff(
    path: str | Path,
    data: np.ndarray,
    transform: Any,
    crs: Any,
    *,
    nodata: Any = None,
    dtype: Any = None,
    count: int | None = None,
    tags: Mapping[str, Any] | None = None,
) -> str:
    """把数组写入 GeoTIFF。data 可为 2D（单波段）或 3D（波段, 高, 宽）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(data)
    if array.ndim == 2:
        array = array[np.newaxis, :, :]
    if array.ndim != 3:
        raise ValueError(f"data 维度必须为 2 或 3：{array.shape}")
    if count is not None and array.shape[0] != int(count):
        raise ValueError(f"波段数与 count 不一致：{array.shape[0]} != {count}")
    if dtype is None:
        dtype = array.dtype
    profile = {
        "driver": "GTiff",
        "height": int(array.shape[1]),
        "width": int(array.shape[2]),
        "count": int(array.shape[0]),
        "dtype": np.dtype(dtype).name,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "lzw",
    }
    with rasterio.open(target, "w", **profile) as dst:
        dst.write(array.astype(profile["dtype"]))
        if tags:
            dst.update_tags(**{str(key): str(value) for key, value in tags.items()})
    return str(target)


def write_geojson_shapefile(
    path: str | Path,
    geometries: Sequence[Any],
    crs: Any,
    *,
    columns: Mapping[str, Sequence[Any]] | None = None,
) -> str:
    """用 geopandas 写 shp（不可用时退化为 GeoJSON）。"""
    import geopandas as gpd
    from shapely.geometry.base import BaseGeometry

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = [geometry for geometry in geometries if isinstance(geometry, BaseGeometry) and not geometry.is_empty]
    if not clean:
        clean = [None]
    frame = gpd.GeoDataFrame({"geometry": clean}, crs=crs)
    if columns:
        for key, values in columns.items():
            frame[str(key)] = list(values)[: len(frame)]
    try:
        frame.to_file(target, driver="ESRI Shapefile", encoding="utf-8")
        return str(target)
    except Exception:
        fallback = target.with_suffix(".geojson")
        frame.to_file(fallback, driver="GeoJSON")
        return str(fallback)


# ---------------------------------------------------------------------------
# 多时相输入解析
# ---------------------------------------------------------------------------
def resolve_scene_inputs(
    scene_input: str | Path,
    time_table_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], Path | None]:
    """解析多时相输入，返回排序后的期次记录和影像所在目录。

    返回 (records, source_dir)：
    - records 的每条包含 datetime / cloud_percent / tide_level / file（可选）。
    - 若输入是堆叠 tif，则各期记录只有 datetime/band，没有 file。
    """
    source = Path(scene_input).expanduser()
    if source.is_file():
        records = read_time_table(time_table_path) if time_table_path else None
        if records is None:
            raise ValueError("单文件输入必须提供 --time-table")
        for record in records:
            if not record["file"]:
                record["file"] = str(source)
        return records, source.parent
    if source.is_dir():
        table = Path(time_table_path) if time_table_path else source / "time_table.csv"
        records = read_time_table(table)
        for record in records:
            if not record["file"]:
                raise ValueError(f"目录输入的第 {record['row']} 行缺少 file 列")
            record_path = Path(str(record["file"])).expanduser()
            if not record_path.is_absolute():
                record_path = source / record_path
            record["file"] = str(record_path.resolve())
        return records, source
    raise FileNotFoundError(f"多时相输入不存在：{source}")


def read_multiband_first(source_tif: str | Path) -> np.ndarray:
    """读取堆叠 tif 的全部波段（用于 band = 时相的堆叠输入）。"""
    with rasterio.open(source_tif) as src:
        return src.read()


def read_single_band(source_tif: str | Path, band: int = 1) -> np.ndarray:
    with rasterio.open(source_tif) as src:
        return src.read(band)


def make_grid_from_bbox(
    bbox: Sequence[float], resolution_m: float
) -> tuple[Any, int, int, str]:
    """按 4326 等经纬度网格由 bbox 生成 transform 与宽高。"""
    min_lon, min_lat, max_lon, max_lat = [float(item) for item in bbox]
    mid_lat = (min_lat + max_lat) / 2.0
    yres = resolution_m / 111320.0
    xres = resolution_m / (111320.0 * math.cos(math.radians(mid_lat)))
    width = max(1, int(math.ceil((max_lon - min_lon) / xres)))
    height = max(1, int(math.ceil((max_lat - min_lat) / yres)))
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
    return transform, height, width, "EPSG:4326"
