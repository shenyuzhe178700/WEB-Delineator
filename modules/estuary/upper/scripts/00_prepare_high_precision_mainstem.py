# -*- coding: utf-8 -*-
"""Import a connected high-precision mainstem for a separate TWR comparison."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import linemerge


def prepare(
    source: Path,
    reference_mouth_csv: Path | None,
    output_root: Path,
    bay: str,
    river_id: str,
    river_order: int,
    buffer_m: float,
) -> None:
    source = source.resolve()
    if buffer_m <= 0:
        raise ValueError("buffer-m must be positive")
    lines = gpd.read_file(source)
    if lines.empty or lines.crs is None or not lines.geom_type.eq("LineString").all():
        raise ValueError("source must contain georeferenced LineString features")
    metric_crs = lines.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("could not estimate a metric CRS")
    merged = linemerge(list(lines.to_crs(metric_crs).geometry))
    if not isinstance(merged, LineString):
        raise ValueError("source features do not form one connected mainstem")

    if reference_mouth_csv is not None:
        row = pd.read_csv(reference_mouth_csv).iloc[0]
        reference = gpd.GeoSeries([Point(float(row["lon"]), float(row["lat"]))], crs="EPSG:4326")
        mouth = reference.to_crs(metric_crs).iloc[0]
    else:
        mouth = Point(lines.to_crs(metric_crs).geometry.iloc[0].coords[0])
    start_distance = Point(merged.coords[0]).distance(mouth)
    end_distance = Point(merged.coords[-1]).distance(mouth)
    if start_distance > end_distance:
        merged = LineString(list(merged.coords)[::-1])

    target = output_root / bay / str(river_id)
    target.mkdir(parents=True, exist_ok=True)
    source_copy = target / "source"
    source_copy.mkdir(exist_ok=True)
    for path in source.parent.glob(f"{source.stem}.*"):
        if path.is_file():
            shutil.copy2(path, source_copy / path.name)

    prefix = f"{bay}_{river_id}"
    mainstem = gpd.GeoDataFrame(
        [{"RIVER_ID": str(river_id), "BAY": bay, "RIV_ORDER": river_order, "geometry": merged}],
        crs=metric_crs,
    ).to_crs("EPSG:4326")
    mainstem.to_file(target / f"{prefix}_mainstem.shp", encoding="utf-8")
    roi = gpd.GeoDataFrame(
        [{"BUFFER_M": buffer_m, "geometry": merged.buffer(buffer_m)}], crs=metric_crs
    ).to_crs("EPSG:4326")
    roi.to_file(target / f"{prefix}_roi.shp", encoding="utf-8")
    print(f"mainstem length: {merged.length / 1000:.3f} km")
    print(f"reference mouth offset: {min(start_distance, end_distance):.1f} m")
    print(f"wrote: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference-mouth-csv", type=Path,
                        help="Optional mouth anchor; otherwise the first feature's first vertex is the mouth")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--river-order", type=int, required=True)
    parser.add_argument("--buffer-m", type=float, required=True)
    args = parser.parse_args()
    prepare(
        args.source, args.reference_mouth_csv, args.output_root,
        args.bay, args.river_id, args.river_order, args.buffer_m,
    )


if __name__ == "__main__":
    main()
