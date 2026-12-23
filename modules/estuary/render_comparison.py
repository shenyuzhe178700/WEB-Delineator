"""Whole-river T2 / frozen E5 / fresh T3 comparison; references are read-only."""
import argparse
import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    t2 = root / "TWR上界判定项目/data/paper_figures_two_cases_20261010/a3b2t2_verified"
    e5 = root / "岸缘优化测试_E1/runs/20261018_125153_322475"
    status = json.loads((args.run / "pipeline_status.json").read_text(encoding="utf-8"))
    for case in status["cases"]:
        rid = case["river_id"]
        folder = args.run / "results" / rid
        image = args.run / "inputs" / f"case_{rid}" / "imagery/sentinel2_mndwi_10m.tif"
        with rasterio.open(image) as src:
            data = src.read(1, masked=True)
            lo, hi = np.quantile(data.compressed(), [.02, .98])
            extent = src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top
            fig, axes = plt.subplots(1, 3, figsize=(18, 12), constrained_layout=True)
            versions = [("T2 reference", t2 / rid, "banks.shp", "#16966e"),
                        ("E5 frozen-axis reference", e5 / rid, "experimental_banks.gpkg", "#e58227"),
                        ("T3 | " + case["status"], folder, "experimental_banks.gpkg", "#c03268")]
            for ax, (label, directory, filename, color) in zip(axes, versions):
                ax.imshow(data, extent=extent, cmap="gray", vmin=lo, vmax=hi)
                banks = directory / filename
                if banks.exists():
                    gpd.read_file(banks).to_crs(src.crs).plot(ax=ax, color=color, linewidth=.8)
                axis = directory / "axis.shp"
                if axis.exists():
                    gpd.read_file(axis).to_crs(src.crs).plot(ax=ax, color="#287ebc", linewidth=.5)
                shores = directory / "island_shores.gpkg"
                if shores.exists():
                    gpd.read_file(shores).to_crs(src.crs).plot(ax=ax, color="#dfb51d", linewidth=1)
                ax.set_xlim(extent[:2])
                ax.set_ylim(extent[2:])
                ax.set_aspect("equal")
                ax.set_axis_off()
                ax.set_title(label, fontsize=11)
            fig.suptitle(f"{rid} | Whole River | Gold: internal land shores", fontsize=13)
            path = folder / "whole_river_comparison.png"
            fig.savefig(path, dpi=190, facecolor="white")
            plt.close(fig)
            print(path, flush=True)


if __name__ == "__main__":
    main()
