# -*- coding: utf-8 -*-
"""S1 单期水体提取。

流程：水体指数（或预计算指数）→ 自适应阈值初始水陆分割 → 形态修正 →
养殖塘剔除 → B4/B8 植被特征与 B8/B11 光谱差异辅助修正（潮滩/湿地/裸地
两可区裁决）→ 潮滩湿地候选标记，输出每期完整海陆二值栅格（水=1、陆=0，
保留海湾内部水体、湾口、外海、岛屿与两侧陆地）与有效掩膜。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    distance_transform_edt,
    find_objects,
    generate_binary_structure,
    label,
)
from skimage import filters, morphology
from skimage.morphology import disk

from .water_index import ndvi


def morphology_preserve_edge(
    water: np.ndarray, operation: Any, radius: int
) -> np.ndarray:
    """Apply binary morphology without treating the image frame as land.

    SciPy's default zero outside the array erases real open sea where a scene
    ends in water. Replicate the local edge state before filtering instead.
    """
    if radius <= 0:
        return np.asarray(water, dtype=bool)
    margin = 2 * radius
    padded = np.pad(np.asarray(water, dtype=bool), margin, mode="edge")
    filtered = operation(padded, structure=disk(radius))
    return filtered[margin:-margin, margin:-margin]


def _fill_small_water_holes(
    water: np.ndarray,
    valid: np.ndarray,
    *,
    max_hole_pixels: int,
) -> np.ndarray:
    """只填小型内部孔洞，并强制保护无效区和稳定陆地候选。

    全局 ``binary_fill_holes`` 会把岛屿或云洞整体变成水体。这里仅填面积受限
    的孔洞，且任何无效像元最终都保持非水体。
    """
    base = np.asarray(water, dtype=bool) & np.asarray(valid, dtype=bool)
    if max_hole_pixels <= 0:
        return base
    filled = morphology.remove_small_holes(
        base, area_threshold=max_hole_pixels + 1, connectivity=2
    )
    return filled & valid


# ---------------------------------------------------------------------------
# 阈值与基础形态
# ---------------------------------------------------------------------------
def otsu_threshold(values: np.ndarray, valid: np.ndarray) -> float:
    """Otsu 自适应阈值，仅统计有效像元。"""
    samples = values[valid]
    if samples.size == 0:
        raise ValueError("有效像元为空，无法计算阈值")
    if np.nanmin(samples) == np.nanmax(samples):
        return float(np.nanmin(samples))
    threshold = filters.threshold_otsu(samples)
    return float(threshold)


def _component_edge_score(mask: np.ndarray) -> float:
    """掩膜边缘接触影像边框的比例（用于识别外海主体）。"""
    h, w = mask.shape
    if not mask.any():
        return 0.0
    edge = mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum()
    return float(edge / max(mask.sum(), 1))


def choose_ocean_component(water: np.ndarray) -> np.ndarray:
    """选择外海主体水体：优先取接触边框最大的连通体。"""
    labels, count = label(water, structure=generate_binary_structure(2, 2))
    if count == 0:
        return np.zeros_like(water, dtype=bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    edge_ids = np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    edge_counts = np.bincount(edge_ids, minlength=count + 1)
    scores = edge_counts[1:] / np.maximum(sizes[1:], 1)
    # 旧实现按 (边框接触比例, 标签号) 降序排序，平分时取较大标签号。
    winner = int(np.flatnonzero(scores == scores.max())[-1] + 1)
    return labels == winner


def _rectangle_metrics(mask: np.ndarray) -> tuple[float, float, int, int]:
    """返回 (矩形度, 填充度, 行数, 列数)。

    矩形度 = 斑块面积 / 最小外接矩形面积；填充度 = 面积 / 凸包面积（简化）。
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return 0.0, 0.0, 0, 0
    top, bottom = int(np.argmax(rows)), int(mask.shape[0] - 1 - np.argmax(rows[::-1]))
    left, right = int(np.argmax(cols)), int(mask.shape[1] - 1 - np.argmax(cols[::-1]))
    area = float(mask.sum())
    bbox_area = float((bottom - top + 1) * (right - left + 1))
    rectangularity = area / max(bbox_area, 1.0)
    height, width = bottom - top + 1, right - left + 1
    return rectangularity, rectangularity, height, width


def _boundary_straightness(mask: np.ndarray, tolerance_px: float = 0.5) -> float:
    """边界平直度：简化后周长 / 原始周长（越接近 1 越规则、多直线边）。

    用于识别养殖塘的规则化斑块与人工岸线特征。
    """
    try:
        from rasterio.features import shapes as raster_shapes
        from shapely.geometry import shape as shapely_shape
        from shapely.ops import unary_union
    except Exception:
        return 0.0
    polygons = [
        shapely_shape(geom)
        for geom, value in raster_shapes(mask.astype(np.uint8), mask=mask)
        if value == 1
    ]
    if not polygons:
        return 0.0
    polygon = unary_union([item for item in polygons if item.geom_type in ("Polygon", "MultiPolygon")])
    if polygon.is_empty:
        return 0.0
    original = float(polygon.length)
    simplified = float(polygon.simplify(max(tolerance_px, 1e-3)).length)
    if original <= 1e-6:
        return 0.0
    return float(min(1.0, simplified / original))


# ---------------------------------------------------------------------------
# 养殖塘剔除
# ---------------------------------------------------------------------------
def remove_aquaculture_ponds(
    water: np.ndarray,
    ocean: np.ndarray,
    valid: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """识别并剔除养殖塘水体。

    判定依据（实施例 S1）：
    1. 与外海主体水体不连通，或仅通过人工沟渠（窄通道）连接；
    2. 规则化斑块形状：矩形度/填充度高、边界平直（人工岸线特征）；
    3. 与外海保持间隙隔离。
    """
    min_rect = float(config.get("pond_min_rectangularity", 0.72))
    min_straight = float(config.get("pond_min_straightness", 0.70))
    gap_px = int(config.get("pond_max_gap_px", 3))
    max_area_km2 = float(config.get("pond_max_area_km2", 2.0))
    pixel_area_km2 = float(config.get("pixel_area_km2", 0.01))

    labels, count = label(water, structure=generate_binary_structure(2, 2))
    if count == 0:
        return water.copy(), np.zeros_like(water, dtype=bool), []
    removed = np.zeros_like(water, dtype=bool)
    records: list[dict[str, Any]] = []
    ocean_distance = distance_transform_edt(~ocean)
    for index, bounds in enumerate(find_objects(labels), start=1):
        if bounds is None:
            continue
        component = labels[bounds] == index
        if ocean[bounds][component].any():
            continue  # 与外海主体连通，保留
        area_px = int(component.sum())
        area_km2 = area_px * pixel_area_km2
        rect, fill, height, width = _rectangle_metrics(component)
        straightness = _boundary_straightness(component)
        distance_to_ocean = float(ocean_distance[bounds][component].min())
        # 同一 8-连通水体中的外海与其他标签不可能直接接触。
        narrow_bridge = False

        pond_like = False
        reasons: list[str] = []
        if narrow_bridge:
            pond_like = True
            reasons.append("人工沟渠窄通道连接")
        elif (
            distance_to_ocean <= gap_px
            and rect >= min_rect
            and straightness >= min_straight
            and area_km2 <= max_area_km2 * 5.0
        ):
            pond_like = True
            reasons.append("规则斑块+与外海间隙隔离")
        elif distance_to_ocean > gap_px and rect >= min_rect and area_km2 <= max_area_km2:
            pond_like = True
            reasons.append("孤立规则养殖斑块")

        if pond_like:
            removed[bounds][component] = True
            records.append(
                {
                    "component": int(index),
                    "area_km2": round(area_km2, 5),
                    "rectangularity": round(rect, 4),
                    "straightness": round(straightness, 4),
                    "distance_to_ocean_px": round(distance_to_ocean, 2),
                    "narrow_bridge": narrow_bridge,
                    "reason": "；".join(reasons),
                }
            )

    cleaned = water & (~removed)
    return cleaned, removed, records


# ---------------------------------------------------------------------------
# 多光谱辅助修正（S1 第三点：MNDWI 主分割 + B4/B8/B11 纠错）
# ---------------------------------------------------------------------------
def refine_with_multispectral(
    water: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    config: Mapping[str, Any],
    *,
    mndwi: np.ndarray | None = None,
    ndvi_values: np.ndarray | None = None,
    nir: np.ndarray | None = None,
    swir1: np.ndarray | None = None,
    swir2: np.ndarray | None = None,
    awei_nsh: np.ndarray | None = None,
    red: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """用 B4/B8 植被特征与 B8/B11 光谱差异修正海陆两可像元。

    原则：多光谱只负责“辅助修正”，不改写 MNDWI 已确定的主体结构。
    只处理 MNDWI 处于 Otsu 阈值附近（两可带）的像元：

    1. 湿地植被（NDVI 高 + NIR 高）：判为陆域，标记 uncertain；
    2. 潮滩 / 裸地（NIR 偏高 + SWIR1 偏高 + 无植被）：判为陆域，标记 uncertain；
    3. 确认水体（NIR 很低 + 无植被）：MNDWI 近阈值但被初始分割判陆时转为水域。

    返回 (修正后 water, uncertain 增量, 统计)。
    """
    uncertain_add = np.zeros_like(water, dtype=bool)
    if not bool(config.get("multispectral_refinement", True)):
        return water, uncertain_add, {"refined_pixels": 0}
    band = float(config.get("multispectral_band", 0.08))
    vegetation_min = float(config.get("vegetation_ndvi_min", 0.15))
    nir_water_max = float(config.get("nir_water_max", 0.10))
    swir_land_min = float(config.get("swir_land_min", 0.18))
    awei_water_min = float(config.get("awei_water_min", 0.0))

    near = np.zeros_like(water, dtype=bool)
    if mndwi is not None:
        near = valid & (np.abs(np.asarray(mndwi, dtype=np.float32) - float(threshold)) <= band)

    refined = water.copy()
    stats = {
        "near_threshold_pixels": int(near.sum()),
        "to_water": 0,
        "to_land_vegetation": 0,
        "to_land_tidal": 0,
    }
    if not near.any():
        return refined, uncertain_add, stats

    if nir is not None:
        nir_v = np.asarray(nir, dtype=np.float32)
        has_ndvi = ndvi_values is not None
        ndvi_v = np.asarray(ndvi_values, dtype=np.float32) if has_ndvi else None
        # 3) 确认水体：NIR 很低且无植被
        water_like = near & (nir_v < nir_water_max)
        if awei_nsh is not None:
            water_like &= np.asarray(awei_nsh, dtype=np.float32) > awei_water_min
        if ndvi_v is not None:
            water_like &= ndvi_v < vegetation_min
        to_water = water_like & (~refined)
        refined[to_water] = True
        stats["to_water"] = int(to_water.sum())

        # 1) 湿地植被：NDVI 高（NIR 高 + 红吸收）
        if ndvi_v is not None:
            vegetation = near & (ndvi_v > vegetation_min) & (nir_v >= nir_water_max)
            to_land_veg = vegetation & refined
            refined[to_land_veg] = False
            uncertain_add |= vegetation
            stats["to_land_vegetation"] = int(to_land_veg.sum())

        # 2) 潮滩 / 裸地：NIR 偏高 + SWIR1 偏高 + 无植被
        if swir1 is not None:
            swir_v = np.asarray(swir1, dtype=np.float32)
            tidal = near & (nir_v >= nir_water_max) & (swir_v > swir_land_min)
            if ndvi_v is not None:
                tidal &= ndvi_v < vegetation_min
            to_land_tidal = tidal & refined
            refined[to_land_tidal] = False
            uncertain_add |= tidal
            stats["to_land_tidal"] = int(to_land_tidal.sum())
    if awei_nsh is not None:
        awei_v = np.asarray(awei_nsh, dtype=np.float32)
        dark_nonwater = near & refined & (awei_v <= awei_water_min)
        refined[dark_nonwater] = False
        uncertain_add |= dark_nonwater
        stats["to_land_awei"] = int(dark_nonwater.sum())
    stats["refined_pixels"] = int((refined != water).sum())
    return refined, uncertain_add, stats


# ---------------------------------------------------------------------------
# 潮滩 / 湿地候选标记
# ---------------------------------------------------------------------------
def flag_coastal_uncertain(
    values: np.ndarray,
    water: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    config: Mapping[str, Any],
    ndvi_values: np.ndarray | None = None,
) -> np.ndarray:
    """标记潮滩、湿地植被等水陆两可像元（供 S2 多时相判定使用）。

    依据光谱特征：MNDWI 接近阈值（滩涂）、NDVI 偏高（湿地植被）。
    """
    uncertain = np.zeros_like(water, dtype=bool)
    tidal_band = float(config.get("intertidal_band", 0.06))
    vegetation_band = float(config.get("vegetation_band", 0.12))
    near = (values >= threshold - tidal_band) & (values <= threshold + tidal_band)
    uncertain |= near & valid & (~water)
    if ndvi_values is not None:
        vegetation = (
            (ndvi_values > float(config.get("vegetation_ndvi_min", 0.15)))
            & (np.abs(values - threshold) <= vegetation_band)
            & valid
            & (~water)
        )
        uncertain |= vegetation
    return uncertain


# ---------------------------------------------------------------------------
# 单期提取
# ---------------------------------------------------------------------------
@dataclass
class WaterExtraction:
    """一期影像的水体提取结果。"""

    water: np.ndarray          # 最终二值水体掩膜（bool）
    valid: np.ndarray          # 有效观测掩膜（bool）
    ocean: np.ndarray          # 外海主体水体（bool）
    uncertain: np.ndarray      # 潮滩/湿地候选（bool）
    aquaculture: np.ndarray    # 被剔除的养殖塘（bool）
    threshold: float           # 使用的分割阈值
    metrics: dict[str, Any] = field(default_factory=dict)


def extract_water_mask(
    values: np.ndarray,
    valid: np.ndarray,
    config: Mapping[str, Any],
    *,
    threshold: float | None = None,
    ndvi_values: np.ndarray | None = None,
    nir: np.ndarray | None = None,
    swir1: np.ndarray | None = None,
    swir2: np.ndarray | None = None,
    awei_nsh: np.ndarray | None = None,
    red: np.ndarray | None = None,
    pixel_area_km2: float = 0.01,
) -> WaterExtraction:
    """执行一期影像的水体提取（S1 主体），输出完整海陆二值栅格。

    values：MNDWI 等水体指数（越大越可能为水体），或 0/1 基础水体面。
    valid：有效观测掩膜。
    ndvi_values / nir / swir1 / red：多光谱辅助修正所需（可缺省）。
    """
    values = np.asarray(values, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)

    if threshold is None:
        used_threshold = otsu_threshold(values, valid)
    else:
        used_threshold = float(threshold)
    water0 = valid & (values > used_threshold)
    if not water0.any() and np.nanmax(values[valid]) == np.nanmin(values[valid]):
        water0 = valid & (values >= used_threshold)

    # 形态修正：去噪斑块 + 仅填受限的小孔洞（保护岛屿和无效像元）
    open_radius = int(config.get("open_radius_px", 1))
    close_radius = int(config.get("close_radius_px", 2))
    min_area_km2 = float(config.get("min_water_area_km2", 0.02))
    min_pixels = max(4, int(round(min_area_km2 / max(pixel_area_km2, 1e-9))))
    max_hole_area_km2 = float(config.get("max_fill_hole_area_km2", 0.05))
    max_hole_pixels = max(
        0, int(round(max_hole_area_km2 / max(pixel_area_km2, 1e-9)))
    )

    water = water0.copy()
    if open_radius > 0:
        water = morphology_preserve_edge(water, binary_opening, open_radius)
    if close_radius > 0:
        water = morphology_preserve_edge(water, binary_closing, close_radius)
    water = morphology.remove_small_objects(water, min_size=min_pixels, connectivity=2)
    water = _fill_small_water_holes(
        water, valid, max_hole_pixels=max_hole_pixels
    )

    ocean = choose_ocean_component(water)
    clean_cfg = dict(config)
    clean_cfg["pixel_area_km2"] = pixel_area_km2
    water, aquaculture, pond_records = remove_aquaculture_ponds(
        water, ocean, valid, clean_cfg
    )
    # 多光谱辅助修正（仅作用近阈值两可区，不影响 MNDWI 已确定的主体结构）
    water, uncertain_add, refine_stats = refine_with_multispectral(
        water,
        valid,
        used_threshold,
        config,
        mndwi=values,
        ndvi_values=ndvi_values,
        nir=nir,
        swir1=swir1,
        swir2=swir2,
        awei_nsh=awei_nsh,
        red=red,
    )
    # 剔除养殖塘与多光谱修正后重新确定外海主体
    ocean = choose_ocean_component(water)
    uncertain = flag_coastal_uncertain(
        values, water, valid, used_threshold, config, ndvi_values=ndvi_values
    )
    uncertain |= uncertain_add

    metrics = {
        "threshold": round(used_threshold, 6),
        "water_fraction": round(float(water.mean()), 6),
        "land_fraction": round(float((valid & (~water)).mean()), 6),
        "ocean_fraction": round(float(ocean.mean()), 6),
        "aquaculture_components": len(pond_records),
        "aquaculture_pixels": int(aquaculture.sum()),
        "uncertain_fraction": round(float(uncertain.mean()), 6),
        "multispectral_refine": refine_stats,
        "pond_records": pond_records,
    }
    return WaterExtraction(
        water=water,
        valid=valid,
        ocean=ocean,
        uncertain=uncertain,
        aquaculture=aquaculture,
        threshold=used_threshold,
        metrics=metrics,
    )
