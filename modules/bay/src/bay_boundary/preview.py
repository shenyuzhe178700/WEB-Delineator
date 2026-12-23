from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib import font_manager


def _configure_cjk_font() -> None:
    candidates = (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            font_manager.fontManager.addfont(str(candidate))
            name = font_manager.FontProperties(fname=str(candidate)).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return
        except Exception:
            continue


_configure_cjk_font()


def _plot_vector(
    axis: Any,
    path: str | Path | None,
    raster_crs: Any,
    *,
    color: str,
    linewidth: float,
    label: str,
    linestyle: str = "-",
) -> bool:
    if not path or not Path(path).exists():
        return False
    frame = gpd.read_file(path)
    if frame.empty:
        return False
    if raster_crs and frame.crs and frame.crs != raster_crs:
        frame = frame.to_crs(raster_crs)
    geometry_types = set(frame.geometry.geom_type.dropna().tolist())
    plot_frame = (
        frame.boundary
        if geometry_types and geometry_types <= {"Polygon", "MultiPolygon"}
        else frame
    )
    plot_frame.plot(
        ax=axis,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        label=label,
        zorder=5,
    )
    return True


def create_preview(
    input_tif: str | Path,
    destination: str | Path,
    *,
    boundary_path: str | Path | None = None,
    polygon_path: str | Path | None = None,
    mouth_line_path: str | Path | None = None,
    control_line_path: str | Path | None = None,
    control_label: str = "控制线",
    title: str | None = None,
) -> Path:
    """绘制统一预览图；只展示输入水体指数与最终几何。"""
    input_path = Path(input_tif)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as source:
        array = source.read(1, masked=True)
        bounds = source.bounds
        crs = source.crs

    finite = np.asarray(array.compressed(), dtype=float)
    if finite.size:
        lower, upper = np.nanpercentile(finite, [3.0, 97.0])
        if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
            lower, upper = float(np.nanmin(finite)), float(np.nanmax(finite))
    else:
        lower, upper = -1.0, 1.0

    figure, axis = plt.subplots(figsize=(10, 9), constrained_layout=True)
    axis.imshow(
        array,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
        cmap="Blues",
        vmin=lower,
        vmax=upper,
        interpolation="nearest",
    )

    shown = []
    if _plot_vector(
        axis,
        polygon_path,
        crs,
        color="#65d6a6",
        linewidth=1.0,
        label="海湾水体面",
    ):
        shown.append("海湾水体面")
    if _plot_vector(
        axis,
        boundary_path,
        crs,
        color="#ef3340",
        linewidth=2.0,
        label="最终海湾边界",
    ):
        shown.append("最终海湾边界")
    if _plot_vector(
        axis,
        mouth_line_path,
        crs,
        color="#ffd23f",
        linewidth=2.8,
        label="湾口线",
    ):
        shown.append("湾口线")
    if _plot_vector(
        axis,
        control_line_path,
        crs,
        color="#8b5cf6",
        linewidth=1.8,
        label=control_label,
        linestyle="--",
    ):
        shown.append("岛链控制线")

    axis.set_title(title or input_path.stem)
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_aspect("equal", adjustable="box")
    if shown:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, loc="best", framealpha=0.88)
    figure.savefig(destination_path, dpi=180)
    plt.close(figure)
    return destination_path
