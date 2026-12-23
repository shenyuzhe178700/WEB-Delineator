# -*- coding: utf-8 -*-
"""Calculate segment-level TWR metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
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


def repeat_score(group: pd.DataFrame) -> tuple[float, int]:
    usable = group[group["tide_group"].isin(["high", "low"])].copy()
    if usable.empty:
        return np.nan, 0
    monthly = (
        usable.groupby(["year_month", "tide_group"])["water_area_m2"]
        .median()
        .unstack()
    )
    monthly = monthly.dropna(subset=["high", "low"], how="any")
    if monthly.empty:
        return np.nan, 0
    score = float((monthly["high"] > monthly["low"]).mean())
    return score, int(len(monthly))


def classify_metric(row: pd.Series, config: dict) -> str:
    metrics = config["metrics"]
    if row["n_high"] < metrics["min_high_obs"] or row["n_low"] < metrics["min_low_obs"]:
        return "insufficient_data"
    if (
        row["delta_a_norm"] >= metrics["strict_delta_a_norm"]
        and row["r_tide"] >= metrics["strict_r_tide"]
        and row["s_repeat"] >= metrics["strict_s_repeat"]
    ):
        return "tide_strict"
    if (
        row["delta_a_norm"] >= metrics["likely_delta_a_norm"]
        and row["r_tide"] >= metrics["likely_r_tide"]
        and row["s_repeat"] >= metrics["likely_s_repeat"]
    ):
        return "tide_likely"
    return "no_tide"


def calculate_metrics(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    for segment_id, group in frame.groupby("segment_id"):
        group = group.copy()
        group["water_area_m2"] = pd.to_numeric(group["water_area_m2"], errors="coerce")
        group["valid_area_m2"] = pd.to_numeric(group["valid_area_m2"], errors="coerce")
        high = group[group["tide_group"].eq("high")]
        low = group[group["tide_group"].eq("low")]
        area_high = float(high["water_area_m2"].median()) if not high.empty else np.nan
        area_low = float(low["water_area_m2"].median()) if not low.empty else np.nan
        typical = float(group["water_area_m2"].median()) if not group.empty else np.nan
        delta = area_high - area_low if np.isfinite(area_high) and np.isfinite(area_low) else np.nan
        denom = typical if np.isfinite(typical) and typical > 0 else np.nan
        delta_norm = delta / denom if np.isfinite(delta) and np.isfinite(denom) else np.nan
        valid_corr = group[["water_area_m2", "tide_m"]].dropna()
        if len(valid_corr) >= int(config["metrics"]["min_total_obs_for_correlation"]):
            r_tide = float(valid_corr["water_area_m2"].corr(valid_corr["tide_m"]))
        else:
            r_tide = np.nan
        s_repeat, repeat_months = repeat_score(group)
        first = group.iloc[0]
        rows.append({
            "bay": first.get("bay"),
            "river_id": str(first.get("river_id")),
            "segment_id": segment_id,
            "segment_no": int(first.get("segment_no")) if "segment_no" in group.columns and pd.notna(first.get("segment_no")) else np.nan,
            "station_start_km": float(first.get("station_start_km")) if "station_start_km" in group.columns else np.nan,
            "station_end_km": float(first.get("station_end_km")) if "station_end_km" in group.columns else np.nan,
            "station_mid_km": float(first.get("station_mid_km")) if "station_mid_km" in group.columns else np.nan,
            "n_obs": int(len(group)),
            "n_high": int(len(high)),
            "n_low": int(len(low)),
            "n_middle": int(group["tide_group"].eq("middle").sum()),
            "n_pair": int(min(len(high), len(low))),
            "repeat_months": repeat_months,
            "area_high_median_m2": area_high,
            "area_low_median_m2": area_low,
            "typical_water_area_m2": typical,
            "delta_a_m2": delta,
            "delta_a_norm": delta_norm,
            "r_tide": r_tide,
            "s_repeat": s_repeat,
            "median_valid_area_m2": float(group["valid_area_m2"].median()),
        })
    result = pd.DataFrame(rows).sort_values(["station_mid_km", "segment_id"])
    result["twr_class"] = result.apply(lambda row: classify_metric(row, config), axis=1)
    return result


def filter_by_valid_coverage(frame: pd.DataFrame, segments_gpkg: Path, minimum: float) -> pd.DataFrame:
    if not 0 < minimum <= 1:
        raise ValueError("min-valid-coverage must be in (0, 1]")
    segments = gpd.read_file(segments_gpkg, layer="segments")
    if segments.empty or segments["segment_id"].duplicated().any():
        raise ValueError("segments layer is empty or has duplicate segment_id values")
    metric_crs = segments["metric_crs"].unique()
    if len(metric_crs) != 1:
        raise ValueError("segments layer must use one metric_crs")
    areas = segments.to_crs(metric_crs[0]).geometry.area
    if (areas <= 0).any():
        raise ValueError("segments layer contains non-positive polygon area")
    area_by_id = pd.Series(areas.to_numpy(), index=segments["segment_id"].astype(str))
    area = frame["segment_id"].astype(str).map(area_by_id)
    if area.isna().any():
        raise ValueError("matched observations contain segment_id values absent from segments.gpkg")
    coverage = pd.to_numeric(frame["valid_area_m2"], errors="coerce") / area
    filtered = frame.loc[coverage >= minimum].copy()
    missing = set(area_by_id.index) - set(filtered["segment_id"].astype(str))
    if missing:
        raise ValueError(
            f"{len(missing)} segments have no observations after coverage filtering; "
            "cannot safely solve the upper boundary with gaps"
        )
    return filtered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate TWR segment metrics")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--min-valid-coverage", type=float, help="Minimum valid fraction of each segment polygon")
    parser.add_argument("--segments-gpkg", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    workspace = resolve_workspace(config)
    out_dir = output_dir(config, workspace, args.bay, args.river_id)
    input_csv = args.input_csv or out_dir / "water_tide_timeseries.csv"
    if args.min_valid_coverage is not None and args.output_csv is None:
        suffix = f"cov{round(args.min_valid_coverage * 100):02d}"
        output_csv = out_dir / f"twr_segment_metrics_{suffix}.csv"
    else:
        output_csv = args.output_csv or out_dir / "twr_segment_metrics.csv"
    frame = pd.read_csv(input_csv)
    if args.min_valid_coverage is not None:
        original_count = len(frame)
        frame = filter_by_valid_coverage(
            frame,
            args.segments_gpkg or out_dir / "segments.gpkg",
            args.min_valid_coverage,
        )
        print(f"coverage >= {args.min_valid_coverage:.0%}: {len(frame)}/{original_count} observations")
    metrics = calculate_metrics(frame, config)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(metrics["twr_class"].value_counts(dropna=False).to_string())
    print(f"wrote: {output_csv}")


if __name__ == "__main__":
    main()

