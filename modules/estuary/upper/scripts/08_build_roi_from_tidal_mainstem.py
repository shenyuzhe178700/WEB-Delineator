# -*- coding: utf-8 -*-
"""Build a Sentinel-2 download ROI from the clipped tidal mainstem.

Inputs:
  data/output/TWR/<bay>/<river_id>/tidal_mainstem.shp
  data/input/roi_shp/<bay>/<river_id>/<bay>_<river_id>_mainstem.shp

Outputs:
  data/output/TWR/<bay>/<river_id>/tidal_roi.shp
  data/output/TWR/<bay>/<river_id>/tidal_roi.geojson

Rule:
  1. Buffer the clipped tidal mainstem by river-order-dependent distance,
     with round caps at both the mouth and upstream ends.
  2. Add a seaward half-disk sector at the mouth end, also order-dependent.
  3. Union both geometries into one ROI polygon.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import linemerge, substring, unary_union


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BUFFER_M = {
    3: 1000.0,
    4: 1500.0,
    5: 2000.0,
    6: 2500.0,
    7: 3000.0,
    8: 3500.0,
}


def buffer_for_order(order: int) -> float:
    if order <= 3:
        return BUFFER_M[3]
    if order >= 8:
        return BUFFER_M[8]
    return BUFFER_M[order]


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
        return max(parts, key=lambda item: item.length) if parts else None
    return None


def merge_lines(gdf: gpd.GeoDataFrame) -> LineString:
    lines = [normalize_line(geom) for geom in gdf.geometry]
    lines = [line for line in lines if line is not None and not line.is_empty]
    if not lines:
        raise ValueError("no valid line geometry")
    if len(lines) == 1:
        return lines[0]
    merged = normalize_line(linemerge(lines))
    if merged is None or merged.is_empty:
        raise ValueError("failed to merge line geometry")
    return merged


def read_river_order(original_mainstem: Path, fallback: int = 3) -> int:
    if not original_mainstem.exists():
        return fallback
    gdf = gpd.read_file(original_mainstem)
    for column in ("RIV_ORDER", "ORD_STRA"):
        if column in gdf.columns and not gdf.empty and pd.notna(gdf[column].iloc[0]):
            return int(round(float(gdf[column].iloc[0])))
    return fallback


def sector_polygon(center, direction_angle: float, radius: float, half_angle_deg: float = 90.0, steps: int = 48) -> Polygon:
    half = math.radians(half_angle_deg)
    angles = [
        direction_angle - half + (2.0 * half * i / steps)
        for i in range(steps + 1)
    ]
    arc = [
        (
            center.x + radius * math.cos(angle),
            center.y + radius * math.sin(angle),
        )
        for angle in angles
    ]
    return Polygon([(center.x, center.y), *arc, (center.x, center.y)]).buffer(0)


def build_roi(
    tidal_mainstem: Path,
    original_mainstem: Path,
    mouth_at: str,
    fan_radius_multiplier: float,
    fallback_order: int,
) -> tuple[gpd.GeoDataFrame, dict]:
    tidal = gpd.read_file(tidal_mainstem)
    if tidal.empty or tidal.crs is None:
        raise ValueError(f"invalid tidal mainstem: {tidal_mainstem}")
    metric_crs = tidal.estimate_utm_crs() or "EPSG:3857"
    metric = tidal.to_crs(metric_crs)
    line = merge_lines(metric)
    if mouth_at == "end":
        line = LineString(list(line.coords)[::-1])

    order = read_river_order(original_mainstem, fallback_order)
    buffer_m = buffer_for_order(order)
    if fan_radius_multiplier <= 0:
        raise ValueError("fan-radius-multiplier must be positive")
    fan_radius_m = buffer_m * fan_radius_multiplier

    corridor = line.buffer(buffer_m, cap_style=1, join_style=1)
    mouth = line.interpolate(0.0)
    lookahead = line.interpolate(min(250.0, line.length))
    upstream_angle = math.atan2(lookahead.y - mouth.y, lookahead.x - mouth.x)
    seaward_angle = upstream_angle + math.pi
    fan = sector_polygon(mouth, seaward_angle, fan_radius_m)
    mouth_reach = substring(line, 0.0, min(2.0 * buffer_m, line.length))
    mouth_corridor = mouth_reach.buffer(buffer_m, cap_style=1, join_style=1)
    mouth_join = unary_union([fan, mouth_corridor]).convex_hull
    roi_geom = unary_union([corridor, mouth_join]).buffer(0)

    attrs = {
        "BAY": tidal.get("bay", pd.Series([""])).iloc[0] if "bay" in tidal.columns else "",
        "RIVER_ID": tidal.get("river_id", pd.Series([""])).iloc[0] if "river_id" in tidal.columns else "",
        "RIV_ORDER": order,
        "BUFFER_M": buffer_m,
        "FAN_R_M": fan_radius_m,
        "FAN_MULT": fan_radius_multiplier,
        "MOUTH_AT": mouth_at,
    }
    roi = gpd.GeoDataFrame([{**attrs, "geometry": roi_geom}], crs=metric_crs).to_crs("EPSG:4326")
    metadata = {
        **attrs,
        "source_tidal_mainstem": str(tidal_mainstem),
        "source_original_mainstem": str(original_mainstem),
    }
    return roi, metadata


def write_stage2_geojson(roi: gpd.GeoDataFrame, path: Path, metadata: dict) -> None:
    geom = roi.geometry.iloc[0]
    area_km2 = float(roi.to_crs(roi.estimate_utm_crs()).area.iloc[0] / 1_000_000.0)
    feature = json.loads(gpd.GeoSeries([geom], crs="EPSG:4326").to_json())["features"][0]
    feature["properties"] = {
        "bay_name": str(metadata.get("BAY", "")),
        "HYRIV_ID": str(metadata.get("RIVER_ID", "")),
        "hybas_l12": "",
        "roi_area_km2": round(area_km2, 4),
        "wet_months": list(range(1, 13)),
        "dry_months": list(range(1, 13)),
        "season_profile": "tidal_mainstem_roi",
        "season_rule_source": "08_build_roi_from_tidal_mainstem",
        **{key: value for key, value in metadata.items() if isinstance(value, (str, int, float))},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ROI from clipped tidal mainstem")
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--tidal-mainstem", type=Path)
    parser.add_argument("--original-mainstem", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mouth-at", choices=("start", "end"), default="start")
    parser.add_argument("--fan-radius-multiplier", type=float, default=2.5)
    parser.add_argument("--fallback-order", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project = args.project_root.resolve()
    out_dir = args.output_dir or project / "data" / "output" / "TWR" / args.bay / str(args.river_id)
    tidal_mainstem = args.tidal_mainstem or out_dir / "tidal_mainstem.shp"
    original_mainstem = (
        args.original_mainstem
        or project / "data" / "input" / "roi_shp" / args.bay / str(args.river_id) / f"{args.bay}_{args.river_id}_mainstem.shp"
    )
    if not tidal_mainstem.exists():
        raise FileNotFoundError(f"tidal_mainstem.shp not found: {tidal_mainstem}")

    roi, metadata = build_roi(
        tidal_mainstem,
        original_mainstem,
        args.mouth_at,
        args.fan_radius_multiplier,
        args.fallback_order,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    shp_path = out_dir / "tidal_roi.shp"
    gpkg_path = out_dir / "tidal_roi.gpkg"
    geojson_path = out_dir / "tidal_roi.geojson"
    if gpkg_path.exists():
        gpkg_path.unlink()
    roi.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")
    roi.to_file(gpkg_path, layer="tidal_roi", driver="GPKG")
    write_stage2_geojson(roi, geojson_path, metadata)
    print(f"wrote: {shp_path}")
    print(f"wrote: {gpkg_path}")
    print(f"wrote: {geojson_path}")


if __name__ == "__main__":
    main()
