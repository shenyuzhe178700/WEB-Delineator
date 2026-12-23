# -*- coding: utf-8 -*-
"""Export final spatial products.

Final deliverables:
  1. tidal_mainstem.shp / gpkg: mainstem clipped from mouth to final upper km.
  2. upper_boundary_point.shp / gpkg: formal upper point on mainstem centerline.
  3. upper_boundary_transect.shp / gpkg: cross-section line at the formal upper point.
  4. upper_boundary_coordinates.csv: lon/lat and chainage of the formal upper point.

Run records:
  final_upper_boundary_points_record.gpkg and final_upper_coordinates_record.csv
  keep both projected and evidence coordinates for auditing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge, substring
import math


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "twr_config.json"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def resolve_workspace(config: dict) -> Path:
    return Path(config.get("workspace_root") or SCRIPT_DIR.parent).resolve()


def output_dir(config: dict, workspace: Path, bay: str, river_id: str) -> Path:
    root = Path(config["output_root"])
    if not root.is_absolute():
        root = workspace / root
    return root / bay / str(river_id)


def mainstem_path(config: dict, workspace: Path, bay: str, river_id: str) -> Path:
    root = Path(config["roi_root"])
    if not root.is_absolute():
        root = workspace / root
    path = root / bay / str(river_id) / f"{bay}_{river_id}_mainstem.shp"
    if not path.exists():
        raise FileNotFoundError(f"mainstem not found: {path}")
    return path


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
    line = normalize_line(linemerge(lines))
    if line is None or line.is_empty:
        raise ValueError("failed to merge mainstem")
    return line


def reverse_line(line: LineString) -> LineString:
    return LineString(list(line.coords)[::-1])


def transect_at(line: LineString, distance_m: float, length_m: float) -> LineString:
    total = float(line.length)
    epsilon = min(max(total * 1e-6, 0.1), 10.0)
    before = max(0.0, distance_m - epsilon)
    after = min(total, distance_m + epsilon)
    if after <= before:
        before = max(0.0, distance_m - 1.0)
        after = min(total, distance_m + 1.0)
    p0 = line.interpolate(before)
    p1 = line.interpolate(after)
    dx = p1.x - p0.x
    dy = p1.y - p0.y
    norm = math.hypot(dx, dy)
    if norm == 0:
        raise ValueError("cannot build transect at zero-length local tangent")
    nx = -dy / norm
    ny = dx / norm
    center = line.interpolate(distance_m)
    half = length_m / 2.0
    return LineString([
        (center.x - nx * half, center.y - ny * half),
        (center.x + nx * half, center.y + ny * half),
    ])


def read_final_decision(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"final upper CSV not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"empty final upper CSV: {path}")
    row = frame.iloc[0].to_dict()
    for key in ("final_upper_km", "u_twr_likely_km", "u_dam_km"):
        if key in row and pd.notna(row[key]):
            try:
                row[key] = float(row[key])
            except (TypeError, ValueError):
                pass
    if pd.isna(row.get("final_upper_km")):
        raise ValueError("final_upper_km is missing; run 06_evaluate_dam_influence.py first")
    return row


def evidence_point(out_dir: Path, boundary_segment_id: str | None):
    if not boundary_segment_id:
        return None
    gpkg = out_dir / "segments.gpkg"
    if not gpkg.exists():
        return None
    segments = gpd.read_file(gpkg, layer="segments")
    selected = segments[segments["segment_id"].astype(str).eq(str(boundary_segment_id))]
    if selected.empty:
        return None
    metric_crs = selected.estimate_utm_crs() or "EPSG:3857"
    centroid = selected.to_crs(metric_crs).geometry.iloc[0].centroid
    return gpd.GeoSeries([centroid], crs=metric_crs).to_crs("EPSG:4326").iloc[0]


def export_outputs(
    config: dict,
    workspace: Path,
    bay: str,
    river_id: str,
    decision: dict,
    out_dir: Path,
    write_shp: bool,
) -> None:
    source = gpd.read_file(mainstem_path(config, workspace, bay, river_id))
    if source.empty or source.crs is None:
        raise ValueError("invalid mainstem source")
    metric_crs = source.estimate_utm_crs() or "EPSG:3857"
    metric = source.to_crs(metric_crs)
    line = merge_mainstem(metric)
    if bool(config.get("reverse_mainstem", False)):
        line = reverse_line(line)

    upper_km = max(0.0, min(float(decision["final_upper_km"]), line.length / 1000.0))
    upper_m = upper_km * 1000.0
    clipped = substring(line, 0.0, upper_m)
    projected_point = line.interpolate(upper_m)
    evidence = evidence_point(out_dir, decision.get("boundary_segment_id"))

    base_attrs = {
        "bay": bay,
        "river_id": str(river_id),
        "final_km": upper_km,
        "method": decision.get("final_method", decision.get("method")),
        "source": decision.get("final_source"),
        "confidence": decision.get("confidence"),
    }
    tidal_line = gpd.GeoDataFrame([{**base_attrs, "geometry": clipped}], crs=metric_crs).to_crs("EPSG:4326")
    projected_wgs84 = gpd.GeoSeries([projected_point], crs=metric_crs).to_crs("EPSG:4326").iloc[0]

    record_point_rows = [
        {
            **base_attrs,
            "point_role": "projected_upper_on_mainstem",
            "lon": projected_wgs84.x,
            "lat": projected_wgs84.y,
            "geometry": projected_wgs84,
        }
    ]
    evidence_lon = None
    evidence_lat = None
    if evidence is not None:
        evidence_lon = evidence.x
        evidence_lat = evidence.y
        record_point_rows.append({
            **base_attrs,
            "point_role": "evidence_segment_centroid",
            "lon": evidence.x,
            "lat": evidence.y,
            "geometry": evidence,
        })
    record_points = gpd.GeoDataFrame(record_point_rows, crs="EPSG:4326")
    upper_point_layer = gpd.GeoDataFrame([{
        **base_attrs,
        "point_role": "formal_upper_on_mainstem",
        "upper_lon": projected_wgs84.x,
        "upper_lat": projected_wgs84.y,
        "geometry": projected_wgs84,
    }], crs="EPSG:4326")
    transect_length = float(config.get("upper_transect_length_m", config.get("segment_buffer_m", 1000) * 2.0))
    transect = transect_at(line, upper_m, transect_length)
    transect_layer = gpd.GeoDataFrame([{
        **base_attrs,
        "transect_m": transect_length,
        "geometry": transect,
    }], crs=metric_crs).to_crs("EPSG:4326")

    upper_coords = {
        **base_attrs,
        "upper_lon": projected_wgs84.x,
        "upper_lat": projected_wgs84.y,
        "point_role": "formal_upper_on_mainstem",
        "boundary_segment_id": decision.get("boundary_segment_id"),
        "note": "formal upper point is located on the mainstem centerline; upper_boundary_transect is the spatial boundary expression",
    }
    record_coords = {
        **base_attrs,
        "projected_upper_lon": projected_wgs84.x,
        "projected_upper_lat": projected_wgs84.y,
        "evidence_upper_lon": evidence_lon,
        "evidence_upper_lat": evidence_lat,
        "boundary_segment_id": decision.get("boundary_segment_id"),
        "note": "projected point is used to clip mainstem; evidence point is the TWR segment centroid",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    line_gpkg = out_dir / "tidal_mainstem.gpkg"
    upper_point_gpkg = out_dir / "upper_boundary_point.gpkg"
    transect_gpkg = out_dir / "upper_boundary_transect.gpkg"
    record_point_gpkg = out_dir / "final_upper_boundary_points_record.gpkg"
    for path in (line_gpkg, upper_point_gpkg, transect_gpkg, record_point_gpkg):
        if path.exists():
            path.unlink()
    tidal_line.to_file(line_gpkg, layer="tidal_mainstem", driver="GPKG")
    upper_point_layer.to_file(upper_point_gpkg, layer="upper_point", driver="GPKG")
    transect_layer.to_file(transect_gpkg, layer="upper_transect", driver="GPKG")
    record_points.to_file(record_point_gpkg, layer="upper_points_record", driver="GPKG")
    pd.DataFrame([upper_coords]).to_csv(out_dir / "upper_boundary_coordinates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([record_coords]).to_csv(out_dir / "final_upper_coordinates_record.csv", index=False, encoding="utf-8-sig")

    if write_shp:
        tidal_line.to_file(out_dir / "tidal_mainstem.shp", driver="ESRI Shapefile", encoding="utf-8")
        upper_point_layer.to_file(out_dir / "upper_boundary_point.shp", driver="ESRI Shapefile", encoding="utf-8")
        transect_layer.to_file(out_dir / "upper_boundary_transect.shp", driver="ESRI Shapefile", encoding="utf-8")

    print(f"wrote: {line_gpkg}")
    print(f"wrote: {upper_point_gpkg}")
    print(f"wrote: {transect_gpkg}")
    print(f"wrote: {out_dir / 'upper_boundary_coordinates.csv'}")
    print(f"record: {record_point_gpkg}")
    print(f"record: {out_dir / 'final_upper_coordinates_record.csv'}")
    if write_shp:
        print(f"wrote: {out_dir / 'tidal_mainstem.shp'}")
        print(f"wrote: {out_dir / 'upper_boundary_point.shp'}")
        print(f"wrote: {out_dir / 'upper_boundary_transect.shp'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export final TWR spatial outputs")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--final-csv", type=Path)
    parser.add_argument("--no-shp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    workspace = resolve_workspace(config)
    out_dir = output_dir(config, workspace, args.bay, args.river_id)
    final_csv = args.final_csv or out_dir / "final_upper_boundary.csv"
    decision = read_final_decision(final_csv)
    export_outputs(config, workspace, args.bay, args.river_id, decision, out_dir, not args.no_shp)


if __name__ == "__main__":
    main()
