# -*- coding: utf-8 -*-
"""S2 长时序水体频率与潮位约束的平均高潮线近似反演。

1. 逐像元统计水体出现频率（水体频率栅格）；
2. 建立潮位与水体淹没概率的单调关系（受约束线性概率模型）；
3. 估计平均高潮潮位下的淹没状态；
4. 稳定水域保持水域、稳定陆域（含岛屿）保持陆域，仅对陆海过渡带
   按模型重判，输出平均高潮态 100 m 完整海陆基础栅格（水=1/陆=0，
   保留海湾内部水体、湾口、外海、岛屿与两侧陆地）与基础岸线。
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_opening,
    generate_binary_structure,
    label,
)
from skimage.morphology import remove_small_objects

from .water_extraction import choose_ocean_component, morphology_preserve_edge


def build_water_frequency(
    water_stack: np.ndarray, valid_stack: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """统计水体出现频率与有效观测次数。

    freq = 水体次数 / 有效观测次数，仅统计有效像元。
    """
    water_stack = np.asarray(water_stack, dtype=bool)
    valid_stack = np.asarray(valid_stack, dtype=bool)
    if water_stack.ndim != 3:
        raise ValueError(f"需要 3D 堆叠（期次, 高, 宽）：{water_stack.shape}")
    if water_stack.shape != valid_stack.shape:
        raise ValueError(
            f"水体堆叠与有效掩膜形状不一致：{water_stack.shape} != {valid_stack.shape}"
        )
    # 无效像元即使在上游形态处理中被临时置水，也绝不能进入频率分子。
    water_count = (water_stack & valid_stack).sum(axis=0)
    valid_count = valid_stack.sum(axis=0)
    frequency = np.zeros(water_stack.shape[1:], dtype=np.float32)
    np.divide(
        water_count.astype(np.float32),
        valid_count.astype(np.float32),
        out=frequency,
        where=valid_count > 0,
    )
    return frequency, valid_count


def _batch_monotonic_probability(
    water_stack: np.ndarray,
    valid_stack: np.ndarray,
    tide_levels: np.ndarray,
    mhw: float,
    min_obs: int,
    tide_range_min: float,
) -> tuple[np.ndarray, int, int]:
    """批量单调线性概率模型 ``P(水|潮位)=a*潮位+b``。

    水位升高时淹没概率不应下降，因此把最小二乘得到的负斜率约束为 0。
    斜率被约束的像元退化为其有效期水体频率，避免产生物理方向相反的
    MHW 预测。返回 ``(p_mhw, 拟合像元数, 负斜率约束像元数)``。
    """
    frequency, valid_count = build_water_frequency(water_stack, valid_stack)
    transitional = (
        (valid_count >= min_obs)
        & (frequency > 0.05)
        & (frequency < 0.95)
    )
    n_time = water_stack.shape[0]
    p_mhw = np.full(water_stack.shape[1:], np.nan, dtype=np.float32)

    rows, cols = np.where(transitional)
    if len(rows) == 0:
        return p_mhw, 0, 0

    # 构造每个像元的观测向量（有效观测填充，无效为 NaN）
    t = np.broadcast_to(
        tide_levels.astype(np.float32)[:, np.newaxis, np.newaxis],
        water_stack.shape,
    ).copy()
    t_valid = np.where(valid_stack, t, np.nan)
    y_valid = np.where(valid_stack, water_stack.astype(np.float32), np.nan)

    y_pix = y_valid[:, rows, cols]          # (n_time, M)
    t_pix = t_valid[:, rows, cols]          # (n_time, M)
    with np.errstate(all="ignore"):
        count = np.sum(~np.isnan(y_pix), axis=0)
        sum_t = np.nansum(t_pix, axis=0)
        sum_y = np.nansum(y_pix, axis=0)
        sum_tt = np.nansum(t_pix * t_pix, axis=0)
        sum_ty = np.nansum(t_pix * y_pix, axis=0)
        denominator = count * sum_tt - sum_t * sum_t
        tide_span = np.nanmax(t_pix, axis=0) - np.nanmin(t_pix, axis=0)
        valid_fit = (
            (count >= min_obs)
            & (np.abs(denominator) > 1e-6)
            & (tide_span >= tide_range_min)
        )
        safe_denominator = np.where(valid_fit, denominator, 1.0)
        raw_slope = np.where(
            valid_fit,
            (count * sum_ty - sum_t * sum_y) / safe_denominator,
            np.nan,
        )
        negative_slope = valid_fit & (raw_slope < 0.0)
        slope = np.where(valid_fit, np.maximum(raw_slope, 0.0), np.nan)
        intercept = np.where(
            valid_fit,
            (sum_y - slope * sum_t) / np.where(valid_fit, count, 1.0),
            np.nan,
        )
    fitted = np.where(
        valid_fit,
        np.clip(slope * float(mhw) + intercept, 0.0, 1.0),
        np.nan,
    )
    p_mhw[rows, cols] = fitted
    return p_mhw, int(valid_fit.sum()), int(negative_slope.sum())


# 保留旧内部名称，避免已有脚本导入后失效。
def _batch_linear_probability(*args: Any, **kwargs: Any) -> tuple[np.ndarray, int]:
    probability, fitted, _ = _batch_monotonic_probability(*args, **kwargs)
    return probability, fitted


def fit_submergence(
    water_stack: np.ndarray,
    valid_stack: np.ndarray,
    tide_levels: np.ndarray,
    mhw: float,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """建立潮位-淹没概率关系并估计平均高潮潮位下的淹没概率栅格。"""
    min_obs = int(config.get("submergence_min_obs", 8))
    tide_range_min = float(config.get("submergence_tide_range_min_m", 0.5))
    p_mhw, fitted_count, constrained_count = _batch_monotonic_probability(
        water_stack,
        valid_stack,
        np.asarray(tide_levels, dtype=np.float32),
        float(mhw),
        min_obs,
        tide_range_min,
    )
    frequency, valid_count = build_water_frequency(water_stack, valid_stack)
    p_final = np.where(
        np.isnan(p_mhw),
        np.where(
            frequency >= 0.95,
            1.0,
            np.where(frequency <= 0.05, 0.0, np.nan),
        ),
        p_mhw,
    )
    diagnostics = {
        "mhw": round(float(mhw), 4),
        "fitted_pixels": int(fitted_count),
        "model": "monotonic_linear_probability",
        "negative_slope_constrained_pixels": int(constrained_count),
        "transitional_pixels": int(
            np.count_nonzero(
                (valid_count >= min_obs) & (frequency > 0.05) & (frequency < 0.95)
            )
        ),
        "tide_levels_used": int(water_stack.shape[0]),
        "tide_range_m": round(
            float(np.nanmax(tide_levels) - np.nanmin(tide_levels)), 4
        ),
    }
    return p_final, diagnostics


def derive_mhw_candidate(
    p_mhw: np.ndarray,
    frequency: np.ndarray,
    valid_count: np.ndarray,
    config: Mapping[str, Any],
) -> np.ndarray:
    """平均高潮潮位候选水体 = 高潮淹没概率 >= 0.5 或多年频率 >= 稳定阈值。"""
    min_obs = int(config.get("submergence_min_obs", 8))
    stable_water_freq = float(config.get("stable_water_frequency", 0.9))
    observed = valid_count >= max(2, min_obs)
    water_candidate = np.zeros_like(frequency, dtype=bool)
    water_candidate |= observed & (frequency >= stable_water_freq)
    probability_threshold = float(config.get("mhw_probability_threshold", 0.5))
    water_candidate |= (~np.isnan(p_mhw)) & (p_mhw >= probability_threshold)
    return water_candidate


def derive_full_land_water(
    p_mhw: np.ndarray,
    frequency: np.ndarray,
    valid_count: np.ndarray,
    config: Mapping[str, Any],
    *,
    pixel_area_km2: float = 0.01,
) -> tuple[np.ndarray, dict[str, Any]]:
    """平均高潮态完整海陆基础栅格（水=1 / 陆=0）。

    原则（S2 第二点）：
    - 稳定水域（多年频率高）保持水域；
    - 稳定陆域（多年频率低，含岛屿、两侧陆地）保持陆域；
    - 只有陆海过渡带按“潮位-淹没概率”模型重判；
    - 不做“仅保留外海连通体”的裁剪：海湾内部水体、湾口、邻近外海、
      岛屿、两侧陆地全部保留，供主项目做岬角/岛链/狭水道/岸线分析。
    """
    min_obs = int(config.get("submergence_min_obs", 8))
    stable_water_freq = float(config.get("stable_water_frequency", 0.9))
    stable_land_freq = float(config.get("stable_land_frequency", 0.1))
    probability_threshold = float(config.get("mhw_probability_threshold", 0.5))
    close_radius = int(config.get("base_close_radius_px", 2))
    open_radius = int(config.get("base_open_radius_px", 1))
    min_area_km2 = float(config.get("min_base_water_area_km2", 0.5))
    min_pixels = max(4, int(round(min_area_km2 / max(pixel_area_km2, 1e-9))))

    observed = valid_count >= max(2, min_obs)
    stable_water = observed & (frequency >= stable_water_freq)
    stable_land = observed & (frequency <= stable_land_freq)
    model_water = (~np.isnan(p_mhw)) & (p_mhw >= probability_threshold)
    # 观测不足的像元：按多年多数频率兜底（≥0.5 视为水）
    sparse_water = (valid_count > 0) & (~observed) & (frequency >= 0.5)

    water = np.zeros_like(frequency, dtype=bool)
    water |= stable_water
    water |= (~stable_land) & model_water
    water |= sparse_water

    if open_radius > 0:
        water = morphology_preserve_edge(water, binary_opening, open_radius)
    water = remove_small_objects(water, min_size=min_pixels, connectivity=2)
    if close_radius > 0:
        water = morphology_preserve_edge(water, binary_closing, close_radius)
    # 保护稳定陆域（岛屿等）：任何稳定陆像元强制为陆
    water &= ~stable_land
    # 保护稳定水域：恢复被形态运算误删的稳定水像元
    water |= stable_water

    labels, count = label(water, structure=generate_binary_structure(2, 2))
    transition = observed & (~stable_water) & (~stable_land)
    diagnostics = {
        "mode": "full_land_water",
        "stable_water_pixels": int(stable_water.sum()),
        "stable_land_pixels": int(stable_land.sum()),
        "transition_pixels": int(transition.sum()),
        "model_water_pixels": int(model_water.sum()),
        "sparse_water_pixels": int(sparse_water.sum()),
        "water_fraction": round(float(water.mean()), 6),
        "land_fraction": round(float((~water).mean()), 6),
        "water_components": int(count),
        "area_km2": round(float(water.sum()) * pixel_area_km2, 4),
    }
    return water, diagnostics


def connect_to_ocean_and_clean(
    water_candidate: np.ndarray,
    config: Mapping[str, Any],
    *,
    min_area_km2: float | None = None,
    pixel_area_km2: float = 0.01,
) -> tuple[np.ndarray, dict[str, Any]]:
    """保留与外海主体水体连续连通区域，并做孔洞/小斑块/岸线平滑修正。"""
    close_radius = int(config.get("base_close_radius_px", 2))
    open_radius = int(config.get("base_open_radius_px", 1))
    if min_area_km2 is None:
        min_area_km2 = float(config.get("min_base_water_area_km2", 0.5))
    min_pixels = max(8, int(round(min_area_km2 / max(pixel_area_km2, 1e-9))))

    base = water_candidate.copy()
    if close_radius > 0:
        base = morphology_preserve_edge(base, binary_closing, close_radius)
    base = binary_fill_holes(base)
    base = remove_small_objects(base, min_size=min_pixels, connectivity=2)
    if open_radius > 0:
        base = morphology_preserve_edge(base, binary_opening, open_radius)
    base = choose_ocean_component(base)
    base = binary_fill_holes(base)

    labels, count = label(base, structure=generate_binary_structure(2, 2))
    diagnostics = {
        "components": int(count),
        "area_km2": round(float(base.sum()) * pixel_area_km2, 4),
        "ocean_connected": bool(base.any()),
    }
    return base, diagnostics
