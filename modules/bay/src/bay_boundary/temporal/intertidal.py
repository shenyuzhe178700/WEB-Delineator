# -*- coding: utf-8 -*-
"""无验潮站时的潮间带约束分支。

该模块只把有出处的潮间带范围作为空间约束，并不把它解释成验潮记录、
潮高或法定 MHW。输出语义是 ``MHW_approx_intertidal_constrained``。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from .frequency import build_water_frequency


def load_intertidal_mask(
    source: str | Path | Sequence[str | Path],
    *,
    transform: Any,
    crs: Any,
    shape: tuple[int, int],
    threshold: float = 0.5,
    rule: str = "threshold",
) -> tuple[np.ndarray, dict[str, Any]]:
    """读取潮间带 GeoTIFF 并以最近邻方式对齐到 Sentinel 网格。

    ``rule=threshold`` 时大于等于 ``threshold`` 的有效像元为潮间带；
    ``rule=valid_data`` 时全部有效像元为潮间带，适用于只在潮滩覆盖区
    提供高程值的潮滩地形产品。使用最近邻以免分类范围被平滑。
    """
    sources = [source] if isinstance(source, (str, Path)) else list(source)
    if not sources:
        raise ValueError("至少需要一个潮间带参考栅格")
    aligned = np.full(shape, np.nan, dtype=np.float32)
    paths: list[str] = []
    for source_item in sources:
        path = Path(source_item)
        if not path.is_file():
            raise FileNotFoundError(f"潮间带参考栅格不存在：{path}")
        paths.append(str(path.resolve()))
        with rasterio.open(path) as src:
            data = src.read(1, masked=True).astype(np.float32)
            source_data = data.filled(np.nan)
            part = np.full(shape, np.nan, dtype=np.float32)
            reproject(
                source=source_data,
                destination=part,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
        aligned[np.isfinite(part)] = part[np.isfinite(part)]
    valid = np.isfinite(aligned)
    normalized_rule = str(rule).strip().lower()
    if normalized_rule == "valid_data":
        mask = valid
    elif normalized_rule == "threshold":
        mask = valid & (aligned >= float(threshold))
    else:
        raise ValueError(f"未知潮间带参考规则：{rule}")
    if not mask.any():
        raise ValueError("潮间带参考栅格与研究范围无重叠，或未包含潮间带像元")
    return mask, {
        "mode": "MHW_approx_intertidal_constrained",
        "source_files": paths,
        "threshold": float(threshold),
        "rule": normalized_rule,
        "aligned_valid_pixels": int(valid.sum()),
        "intertidal_pixels": int(mask.sum()),
    }


def derive_intertidal_constrained_water(
    water_stack: np.ndarray,
    valid_stack: np.ndarray,
    intertidal_mask: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """以稳定水域与潮间带范围构造近似平均高潮态。

    潮间带内的像元在近似高潮态中视为水；研究期的稳定水域始终保留。
    这避免用虚构潮位去拟合逐景观测，同时仍保留多时相的稳定水体证据。
    """
    frequency, valid_count = build_water_frequency(water_stack, valid_stack)
    observed = valid_count > 0
    stable_water_frequency = float(config.get("stable_water_frequency", 0.9))
    stable_water = observed & (frequency >= stable_water_frequency)
    constrained = observed & np.asarray(intertidal_mask, dtype=bool)
    water = stable_water | constrained
    # p_mhw 仅供统一的不确定带与候选线输出使用，非潮位回归概率。
    p_approx = np.where(observed, frequency, np.nan).astype(np.float32)
    p_approx[constrained] = 1.0
    diagnostics = {
        "mode": "MHW_approx_intertidal_constrained",
        "method": "stable_multitemporal_water_plus_intertidal_extent",
        "stable_water_pixels": int(stable_water.sum()),
        "intertidal_constrained_pixels": int(constrained.sum()),
        "observed_pixels": int(observed.sum()),
        "tide_levels_used": 0,
        "tide_range_m": None,
    }
    return water, p_approx, diagnostics
