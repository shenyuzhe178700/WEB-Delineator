# -*- coding: utf-8 -*-
"""Build fixed chainage segments for TWR analysis.

The output segment polygons are local corridor buffers around each mainstem
piece. GEE uses these polygons as reduceRegions units.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import union_all, voronoi_polygons
from shapely.geometry import LineString, MultiLineString, MultiPoint
from shapely.ops import linemerge, substring


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "twr_config.json"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def resolve_workspace(config: dict) -> Path:
    return Path(config.get("workspace_root") or SCRIPT_DIR.parent).resolve()


def normalize_line(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, LineString):
        return geom
    if isinstance(geom, MultiLineString):
        merged = linemerge(geom)
        if isinstance(merged, LineString):
            return merged
        parts = list(merged.geoms) if hasattr(merged, "geoms") else list(geom.geoms)
        return max(parts, key=lambda part: part.length) if parts else None
    return None


def merge_mainstem(gdf: gpd.GeoDataFrame) -> LineString:
    if "CHAIN_NO" in gdf.columns:
        gdf = gdf.sort_values("CHAIN_NO")
    lines = [normalize_line(geom) for geom in gdf.geometry]
    lines = [line for line in lines if line is not None and not line.is_empty]
    if not lines:
        raise ValueError("mainstem has no valid line geometry")
    if len(lines) == 1:
        return lines[0]
    merged = linemerge(lines)
    line = normalize_line(merged)
    if line is None or line.is_empty:
        raise ValueError("failed to merge mainstem lines")
    return line


def reverse_line(line: LineString) -> LineString:
    return LineString(list(line.coords)[::-1])


def discover_mainstem(roi_root: Path, bay: str, river_id: str) -> Path:
    path = roi_root / bay / str(river_id) / f"{bay}_{river_id}_mainstem.shp"
    if not path.exists():
        raise FileNotFoundError(f"mainstem not found: {path}")
    return path


def segment_buffer_from_roi(mainstem: Path) -> float:
    roi_path = mainstem.with_name(mainstem.name.replace("_mainstem.shp", "_roi.shp"))
    roi = gpd.read_file(roi_path)
    if roi.empty or "BUFFER_M" not in roi.columns:
        raise ValueError(f"ROI is missing BUFFER_M: {roi_path}")
    values = pd.to_numeric(roi["BUFFER_M"], errors="coerce").dropna().unique()
    if len(values) != 1 or values[0] <= 0:
        raise ValueError(f"ROI must have one positive BUFFER_M: {roi_path}")
    return float(values[0])


def output_dir(config: dict, workspace: Path, bay: str, river_id: str) -> Path:
    root = Path(config["output_root"])
    if not root.is_absolute():
        root = workspace / root
    return root / bay / str(river_id)


def partition_corridor(line: LineString, bounds: list[tuple[float, float]], buffer_m: float):
    corridor = substring(line, 0.0, bounds[-1][1]).buffer(buffer_m, cap_style=2, join_style=2)
    sites = []
    owners = []
    for index, (start_m, end_m) in enumerate(bounds):
        count = max(1, math.ceil((end_m - start_m) / 100.0))
        for sample in range(count):
            station = start_m + (sample + 0.5) * (end_m - start_m) / count
            sites.append(line.interpolate(station))
            owners.append(index)
    cells = voronoi_polygons(MultiPoint(sites), extend_to=corridor.envelope, ordered=True).geoms
    if len(cells) != len(sites):
        raise ValueError("corridor partition failed: duplicate or missing sample sites")
    by_segment = [[] for _ in bounds]
    for owner, cell in zip(owners, cells):
        by_segment[owner].append(cell)
    return [union_all(cells).intersection(corridor) for cells in by_segment]


def build_segments(
    mainstem_path: Path,
    bay: str,
    river_id: str,
    segment_length_m: float,
    buffer_m: float,
    reverse: bool,
    analysis_upstream_km: float | None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    source = gpd.read_file(mainstem_path)
    if source.empty or source.crs is None:
        raise ValueError(f"invalid mainstem: {mainstem_path}")
    metric_crs = source.estimate_utm_crs() or "EPSG:3857"
    metric = source.to_crs(metric_crs)
    line = merge_mainstem(metric)
    if reverse:
        line = reverse_line(line)

    total_m = float(line.length)
    mouth_point = line.interpolate(0.0)
    usable_m = total_m
    if analysis_upstream_km is not None:
        usable_m = min(total_m, max(0.0, float(analysis_upstream_km) * 1000.0))

    bounds = []
    start_m = 0.0
    while start_m < usable_m - 1e-6:
        end_m = min(start_m + segment_length_m, usable_m)
        bounds.append((start_m, end_m))
        start_m = end_m

    if not bounds:
        raise ValueError("no segment generated")
    polygons = partition_corridor(line, bounds, buffer_m)
    rows = []
    point_rows = []
    for segment_index, ((start_m, end_m), polygon) in enumerate(zip(bounds, polygons), start=1):
        if polygon.is_empty:
            raise ValueError(f"empty segment polygon: {segment_index}")
        mid_m = 0.5 * (start_m + end_m)
        center_point = line.interpolate(mid_m)
        segment_id = f"{river_id}_{segment_index:05d}"
        base = {
            "bay": bay,
            "river_id": str(river_id),
            "segment_id": segment_id,
            "segment_no": segment_index,
            "station_start_km": start_m / 1000.0,
            "station_end_km": end_m / 1000.0,
            "station_mid_km": mid_m / 1000.0,
            "segment_length_m": end_m - start_m,
            "buffer_m": buffer_m,
            "mainstem_length_km": total_m / 1000.0,
            "metric_crs": str(metric_crs),
        }
        rows.append({**base, "geometry": polygon})
        point_rows.append({**base, "geometry": center_point})
    segments = gpd.GeoDataFrame(rows, crs=metric_crs).to_crs("EPSG:4326")
    points = gpd.GeoDataFrame(point_rows, crs=metric_crs).to_crs("EPSG:4326")
    mouth = gpd.GeoDataFrame(
        [{
            "bay": bay,
            "river_id": str(river_id),
            "station_km": 0.0,
            "role": "mouth",
            "mainstem_length_km": total_m / 1000.0,
            "metric_crs": str(metric_crs),
            "geometry": mouth_point,
        }],
        crs=metric_crs,
    ).to_crs("EPSG:4326")
    return segments, points, mouth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TWR mainstem segments")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--segment-length-m", type=float)
    parser.add_argument("--segment-buffer-m", type=float)
    parser.add_argument("--analysis-upstream-km", type=float)
    parser.add_argument("--reverse-mainstem", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    workspace = resolve_workspace(config)
    roi_root = Path(config["roi_root"])
    if not roi_root.is_absolute():
        roi_root = workspace / roi_root
    mainstem = discover_mainstem(roi_root, args.bay, args.river_id)
    segment_length = args.segment_length_m or float(config["segment_length_m"])
    if args.segment_buffer_m is not None:
        buffer_m = args.segment_buffer_m
    elif config.get("segment_buffer_mode") == "roi":
        buffer_m = segment_buffer_from_roi(mainstem)
    else:
        buffer_m = float(config["segment_buffer_m"])
    analysis_km = (
        args.analysis_upstream_km
        if args.analysis_upstream_km is not None
        else config.get("analysis_upstream_km")
    )
    reverse = bool(config.get("reverse_mainstem", False) or args.reverse_mainstem)

    segments, points, mouth = build_segments(
        mainstem,
        args.bay,
        args.river_id,
        segment_length,
        buffer_m,
        reverse,
        analysis_km,
    )
    out_dir = output_dir(config, workspace, args.bay, args.river_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpkg = out_dir / "segments.gpkg"
    geojson = out_dir / "segments.geojson"
    csv_path = out_dir / "segments.csv"
    if gpkg.exists():
        gpkg.unlink()
    segments.to_file(gpkg, layer="segments", driver="GPKG")
    points.to_file(gpkg, layer="segment_points", driver="GPKG")
    mouth.to_file(gpkg, layer="mouth_point", driver="GPKG")
    segments.to_file(geojson, driver="GeoJSON")
    pd.DataFrame(segments.drop(columns="geometry")).to_csv(csv_path, index=False, encoding="utf-8-sig")
    mouth_csv = out_dir / "mouth_point.csv"
    mouth_table = pd.DataFrame(mouth.drop(columns="geometry"))
    mouth_table["lon"] = mouth.geometry.x
    mouth_table["lat"] = mouth.geometry.y
    mouth_table.to_csv(mouth_csv, index=False, encoding="utf-8-sig")
    print(f"segments: {len(segments)}")
    print(f"wrote: {gpkg}")
    print(f"wrote: {geojson}")
    print(f"wrote: {csv_path}")
    print(f"wrote: {mouth_csv}")


if __name__ == "__main__":
    main()
