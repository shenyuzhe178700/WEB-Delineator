# -*- coding: utf-8 -*-
"""水体指数计算（S1 光谱判别特征）。

针对近岸海域海水、养殖水体、潮滩、湿地植被及裸露滩面的光谱差异，
综合可见光、近红外与短波红外构建水体判别特征。波段命名兼容 Sentinel-2
（B3 绿、B8 近红外、B11/B12 短波红外）与通用别名（green/nir/swir1/swir2）。
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


_BAND_ALIASES = {
    "green": ("B3", "GREEN", "green", "b3"),
    "red": ("B4", "RED", "red", "b4"),
    "nir": ("B8", "NIR", "nir", "b8", "B8A"),
    "swir1": ("B11", "SWIR1", "swir1", "b11"),
    "swir2": ("B12", "SWIR2", "swir2", "b12"),
}


def _band(data: Mapping[str, np.ndarray], key: str) -> np.ndarray | None:
    for alias in _BAND_ALIASES[key]:
        if alias in data and data[alias] is not None:
            return np.asarray(data[alias], dtype=np.float32)
    return None


def mndwi(green: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    """归一化差值水体指数 MNDWI = (G - SWIR1) / (G + SWIR1)。"""
    return _normalized_difference(green, swir1)


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """归一化差值水体指数 NDWI = (G - NIR) / (G + NIR)。"""
    return _normalized_difference(green, nir)


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """归一化差值植被指数 NDVI = (NIR - R) / (NIR + R)。"""
    return _normalized_difference(nir, red)


def awei_nsh(green: np.ndarray, nir: np.ndarray, swir1: np.ndarray, swir2: np.ndarray) -> np.ndarray:
    """自动化水体提取指数（无阴影版）AWEI_nsh。"""
    return 4.0 * (green - swir1) - (0.25 * nir + 2.75 * swir2)


def _normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denominator = a + b
    out = np.full_like(a, np.nan, dtype=np.float32)
    np.divide(a - b, denominator, out=out, where=np.abs(denominator) > 1e-6)
    return out


def compute_water_index(
    bands: Mapping[str, np.ndarray],
    index: str = "MNDWI",
) -> np.ndarray:
    """按名称计算水体指数。

    支持 index：MNDWI（默认）/ NDWI / AWEI_nsh / NDVI（辅助）。
    若输入 bands 本身已含该指数名（如 MNDWI 单波段），则直接返回。
    """
    upper = str(index).upper()
    if upper in bands and bands[upper] is not None:
        return np.asarray(bands[upper], dtype=np.float32)
    green = _band(bands, "green")
    nir = _band(bands, "nir")
    swir1 = _band(bands, "swir1")
    if upper == "MNDWI":
        if green is None or swir1 is None:
            raise ValueError("计算 MNDWI 需要 green(B3) 与 swir1(B11) 波段")
        return mndwi(green, swir1)
    if upper == "NDWI":
        if green is None or nir is None:
            raise ValueError("计算 NDWI 需要 green(B3) 与 nir(B8) 波段")
        return ndwi(green, nir)
    if upper == "NDVI":
        red = _band(bands, "red")
        if nir is None or red is None:
            raise ValueError("计算 NDVI 需要 red(B4) 与 nir(B8) 波段")
        return ndvi(nir, red)
    if upper == "AWEI_NSH":
        swir2 = _band(bands, "swir2")
        if any(item is None for item in (green, nir, swir1, swir2)):
            raise ValueError("计算 AWEI_nsh 需要 B3/B8/B11/B12 波段")
        return awei_nsh(green, nir, swir1, swir2)
    raise ValueError(f"不支持的水体指数：{index}")


def as_float_bands(values: np.ndarray, band_names: list[str]) -> dict[str, np.ndarray]:
    """把多波段数组按波段名列表转为 {band_name: array}。"""
    if values.ndim == 2:
        values = values[np.newaxis, :, :]
    count = int(values.shape[0])
    if len(band_names) < count:
        raise ValueError(f"波段名不足：{len(band_names)} < {count}")
    return {
        name: np.asarray(values[index], dtype=np.float32)
        for index, name in enumerate(band_names[:count])
    }
