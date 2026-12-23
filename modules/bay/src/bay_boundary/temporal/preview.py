# -*- coding: utf-8 -*-
"""S1/S2 结果预览图（水体频率、平均高潮淹没概率、基础水体面与岸线）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as _font_manager

    _CANDIDATE_FONTS = (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyh.ttf",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    )
    for _font_path in _CANDIDATE_FONTS:
        if __import__("os").path.exists(_font_path):
            try:
                _font_manager.fontManager.addfont(_font_path)
                _name = _font_manager.FontProperties(fname=_font_path).get_name()
                plt.rcParams["font.family"] = _name
                plt.rcParams["axes.unicode_minus"] = False
                break
            except Exception:
                continue
except Exception:  # pragma: no cover - 无显示环境时预览可选
    plt = None


def _frame(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=np.float32)
    low, high = np.nanpercentile(array[finite], 2), np.nanpercentile(array[finite], 98)
    if high <= low:
        high = low + 1e-6
    display = np.clip((array - low) / (high - low), 0.0, 1.0)
    return np.where(finite, display, 0.0)


def create_preview(
    frequency: np.ndarray,
    base_water: np.ndarray,
    p_mhw: np.ndarray,
    shoreline_path: str | Path | None,
    transform: Any,
    output_path: str | Path,
    *,
    title: str = "",
) -> str:
    """生成三面板预览：频率 / 平均高潮淹没概率 / 基础水体面与岸线。"""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if plt is None:
        return str(target)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    figure.suptitle(title or "S1/S2 多时相水体提取与平均高潮线", fontsize=12)

    axes[0].imshow(_frame(frequency), cmap="Blues", interpolation="nearest")
    axes[0].set_title("水体出现频率")
    axes[0].axis("off")

    p_display = np.nan_to_num(p_mhw, nan=0.0)
    axes[1].imshow(np.clip(p_display, 0.0, 1.0), cmap="RdYlBu", interpolation="nearest", vmin=0.0, vmax=1.0)
    axes[1].set_title("平均高潮淹没概率")
    axes[1].axis("off")

    rgb = np.zeros((*base_water.shape, 3), dtype=np.float32)
    background = _frame(frequency)
    rgb[:, :, 0] = 0.82 * background + 0.18 * base_water
    rgb[:, :, 1] = 0.92 * background + 0.08 * base_water
    rgb[:, :, 2] = 0.95 * background + 0.05 * base_water
    axes[2].imshow(np.clip(rgb, 0.0, 1.0), interpolation="nearest")
    axes[2].set_title("基础水体面（白/青）")
    axes[2].axis("off")

    if shoreline_path and Path(shoreline_path).is_file():
        try:
            import geopandas as gpd

            frame = gpd.read_file(shoreline_path)
            if len(frame) and transform is not None:
                from rasterio.transform import rowcol

                xs: list[float] = []
                ys: list[float] = []
                for geometry in frame.geometry:
                    if geometry is None:
                        continue
                    for point in _geometry_points(geometry):
                        row, col = rowcol(transform, point.x, point.y)
                        if 0 <= row < base_water.shape[0] and 0 <= col < base_water.shape[1]:
                            xs.append(col)
                            ys.append(row)
                if xs:
                    axes[2].plot(xs, ys, color="red", linewidth=0.6)
        except Exception:
            pass

    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(target, dpi=110, bbox_inches="tight")
    plt.close(figure)
    return str(target)


def _geometry_points(geometry: Any):
    if geometry.geom_type == "Point":
        return [geometry]
    if geometry.geom_type in ("LineString", "LinearRing"):
        return list(geometry.coords)
    if geometry.geom_type == "MultiLineString":
        points = []
        for part in geometry.geoms:
            points.extend(list(part.coords))
        return points
    if geometry.geom_type == "Polygon":
        return list(geometry.exterior.coords)
    if geometry.geom_type == "MultiPolygon":
        points = []
        for part in geometry.geoms:
            points.extend(list(part.exterior.coords))
        return points
    return []