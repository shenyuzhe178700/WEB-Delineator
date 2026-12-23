# -*- coding: utf-8 -*-
"""Record nearby dam points and their projected mainstem chainage for review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "twr_config.json"


def resolved_root(config: dict, key: str) -> Path:
    workspace = Path(config.get("workspace_root") or SCRIPT_DIR.parent).resolve()
    root = Path(config[key])
    return root if root.is_absolute() else workspace / root


def locate(config: dict, bay: str, river_id: str, dam_shp: Path, max_offset_m: float) -> tuple[Path, int]:
    if max_offset_m <= 0:
        raise ValueError("max_offset_m must be positive")
    mainstem = resolved_root(config, "roi_root") / bay / str(river_id) / f"{bay}_{river_id}_mainstem.shp"
    source = gpd.read_file(mainstem)
    if len(source) != 1 or source.crs is None or not isinstance(source.geometry.iloc[0], LineString):
        raise ValueError("prepared mainstem must contain one georeferenced LineString")
    crs = source.estimate_utm_crs()
    line = source.to_crs(crs).geometry.iloc[0]
    if config.get("reverse_mainstem", False):
        line = LineString(list(line.coords)[::-1])
    dams = gpd.read_file(dam_shp)
    if dams.crs is None or not dams.geom_type.eq("Point").all():
        raise ValueError("dam source must contain georeferenced points")
    if "MAIN_RIV" in dams.columns and str(river_id).isdigit():
        dams = dams[pd.to_numeric(dams["MAIN_RIV"], errors="coerce").eq(int(river_id))]
    dams = dams.to_crs(crs).copy()
    dams["offset_m"] = dams.geometry.distance(line)
    dams = dams[dams["offset_m"] <= max_offset_m].copy()
    rows = []
    for _, dam in dams.iterrows():
        km = line.project(dam.geometry) / 1000.0
        projected = line.interpolate(km * 1000.0)
        projected_wgs = gpd.GeoSeries([projected], crs=crs).to_crs("EPSG:4326").iloc[0]
        original_wgs = gpd.GeoSeries([dam.geometry], crs=crs).to_crs("EPSG:4326").iloc[0]
        rows.append({
            "bay": bay,
            "river_id": str(river_id),
            "dam_id": str(dam.get("ID", "")),
            "dam_type": str(dam.get("Type", "")),
            "dam_source": str(dam.get("src", "")),
            "station_km": km,
            "offset_m": float(dam["offset_m"]),
            "dam_lon": original_wgs.x,
            "dam_lat": original_wgs.y,
            "projected_lon": projected_wgs.x,
            "projected_lat": projected_wgs.y,
            "status": "unverified_candidate",
            "geometry": original_wgs,
        })
    out_dir = resolved_root(config, "output_root") / bay / str(river_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).sort_values("station_km") if rows else pd.DataFrame(columns=[
        "bay", "river_id", "dam_id", "dam_type", "dam_source", "station_km", "offset_m",
        "dam_lon", "dam_lat", "projected_lon", "projected_lat", "status",
    ])
    csv_path = out_dir / "dam_candidates_review.csv"
    table.drop(columns="geometry", errors="ignore").to_csv(csv_path, index=False, encoding="utf-8-sig")
    if rows:
        gpkg_path = out_dir / "dam_candidates_review.gpkg"
        points = gpd.GeoDataFrame(rows, crs="EPSG:4326")
        if gpkg_path.exists():
            gpkg_path.unlink()
        points.to_file(gpkg_path, layer="dam_candidates", driver="GPKG")
    return csv_path, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--dam-shp", type=Path)
    parser.add_argument("--max-offset-m", type=float, default=1000.0)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    workspace = Path(config.get("workspace_root") or SCRIPT_DIR.parent).resolve()
    dam_shp = args.dam_shp or workspace / "data/input/dams/Both_networks_combined_covered.shp"
    path, count = locate(config, args.bay, args.river_id, dam_shp, args.max_offset_m)
    print(f"dam candidates: {count}")
    print(f"wrote: {path}")


if __name__ == "__main__":
    main()
