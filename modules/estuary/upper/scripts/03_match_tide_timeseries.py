# -*- coding: utf-8 -*-
"""Match GEE water observations with mouth tide time series."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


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


def normalize_water_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"segment_id", "image_time_utc"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"water table missing columns: {sorted(missing)}")
    for column in ("water_area_m2", "valid_area_m2", "water_pixel_count", "valid_pixel_count"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["image_time_utc"] = pd.to_datetime(frame["image_time_utc"], utc=True, errors="coerce")
    frame = frame[frame["image_time_utc"].notna()].copy()
    if "valid_area_m2" in frame.columns:
        frame = frame[frame["valid_area_m2"] > 0].copy()
        frame = frame.sort_values("valid_area_m2", ascending=False)
    frame = frame.drop_duplicates(["segment_id", "image_time_utc"], keep="first")
    return frame.sort_values("image_time_utc")


def normalize_tide_table(path: Path) -> pd.DataFrame:
    tide = pd.read_csv(path)
    rename_map = {}
    for column in tide.columns:
        key = column.strip().lower()
        if key in {"time", "datetime", "date_time", "time_utc", "timestamp"}:
            rename_map[column] = "time_utc"
        elif key in {"tide", "tide_m", "water_level", "water_level_m"}:
            rename_map[column] = "tide_m"
    tide = tide.rename(columns=rename_map)
    required = {"time_utc", "tide_m"}
    missing = required - set(tide.columns)
    if missing:
        raise ValueError(f"tide table missing columns: {sorted(missing)}")
    tide["time_utc"] = pd.to_datetime(tide["time_utc"], utc=True, errors="coerce")
    tide["tide_m"] = pd.to_numeric(tide["tide_m"], errors="coerce")
    tide = tide[tide["time_utc"].notna() & tide["tide_m"].notna()].copy()
    return tide.sort_values("time_utc")


def assign_tide_groups(frame: pd.DataFrame, high_q: float, low_q: float) -> pd.DataFrame:
    frame = frame.copy()
    unique_tides = frame.drop_duplicates("image_time_utc")["tide_m"]
    high_threshold = unique_tides.quantile(high_q)
    low_threshold = unique_tides.quantile(low_q)
    frame["tide_percentile"] = frame["tide_m"].map(
        unique_tides.rank(pct=True).groupby(unique_tides).mean()
    )
    frame["tide_group"] = "middle"
    frame.loc[frame["tide_m"] >= high_threshold, "tide_group"] = "high"
    frame.loc[frame["tide_m"] <= low_threshold, "tide_group"] = "low"
    frame["tide_high_threshold_m"] = high_threshold
    frame["tide_low_threshold_m"] = low_threshold
    frame["year"] = frame["image_time_utc"].dt.year
    frame["month"] = frame["image_time_utc"].dt.month
    frame["year_month"] = frame["image_time_utc"].dt.strftime("%Y-%m")
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Match water timeseries with tide records")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--water-csv", type=Path)
    parser.add_argument("--tide-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    workspace = resolve_workspace(config)
    out_dir = output_dir(config, workspace, args.bay, args.river_id)
    water_csv = args.water_csv or out_dir / "water_timeseries.csv"
    output_csv = args.output_csv or out_dir / "water_tide_timeseries.csv"
    water = normalize_water_table(water_csv)
    tide = normalize_tide_table(args.tide_csv)
    tolerance = pd.Timedelta(minutes=float(config["tide_matching"]["nearest_tolerance_minutes"]))
    matched = pd.merge_asof(
        water,
        tide.rename(columns={"time_utc": "matched_tide_time_utc"}),
        left_on="image_time_utc",
        right_on="matched_tide_time_utc",
        direction="nearest",
        tolerance=tolerance,
    )
    matched["tide_match_delta_minutes"] = (
        matched["image_time_utc"] - matched["matched_tide_time_utc"]
    ).abs().dt.total_seconds() / 60.0
    matched = matched[matched["tide_m"].notna()].copy()
    matched = assign_tide_groups(
        matched,
        float(config["tide_matching"]["high_tide_percentile"]),
        float(config["tide_matching"]["low_tide_percentile"]),
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    matched.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"matched rows: {len(matched)}")
    print(f"wrote: {output_csv}")


if __name__ == "__main__":
    main()

