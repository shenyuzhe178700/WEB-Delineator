# -*- coding: utf-8 -*-
"""Generate mouth tide time series with FES2022b and PyFES.

The default mode reads unique image acquisition times from water_timeseries.csv
and predicts tide exactly at those times. This keeps TWR tied to the remote
sensing observations and avoids creating unnecessary hourly files.
"""

from __future__ import annotations

import argparse
import json
import os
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


def read_mouth_point(path: Path) -> tuple[float, float]:
    if not path.exists():
        raise FileNotFoundError(f"mouth point CSV not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty or not {"lon", "lat"}.issubset(frame.columns):
        raise ValueError(f"mouth point CSV must contain lon,lat: {path}")
    row = frame.iloc[0]
    return float(row["lon"]), float(row["lat"])


def read_prediction_times(args: argparse.Namespace, out_dir: Path, config: dict) -> pd.DatetimeIndex:
    if args.times_csv:
        frame = pd.read_csv(args.times_csv)
        time_col = "image_time_utc" if "image_time_utc" in frame.columns else frame.columns[0]
        times = pd.to_datetime(frame[time_col], utc=True, errors="coerce").dropna()
        return pd.DatetimeIndex(sorted(times.unique()))
    water_csv = args.water_csv or out_dir / "water_timeseries.csv"
    if water_csv.exists():
        frame = pd.read_csv(water_csv, usecols=lambda col: col == "image_time_utc")
        times = pd.to_datetime(frame["image_time_utc"], utc=True, errors="coerce").dropna()
        return pd.DatetimeIndex(sorted(times.unique()))
    if not args.start or not args.end:
        raise ValueError("Provide water_timeseries.csv, --times-csv, or both --start and --end")
    step = int(config["fes2022b"].get("default_time_step_minutes", 60))
    return pd.date_range(args.start, args.end, freq=f"{step}min", tz="UTC")


def normalize_longitude(lon: float, convention: str) -> float:
    if convention == "0_360":
        return lon % 360.0
    if convention == "-180_180":
        return ((lon + 180.0) % 360.0) - 180.0
    if convention == "auto":
        return lon % 360.0 if lon < 0 else lon
    raise ValueError(f"unknown longitude convention: {convention}")


def evaluate_fes_tide(fes_yaml: Path, lon: float, lat: float, times: pd.DatetimeIndex, config: dict) -> pd.DataFrame:
    try:
        import pyfes
    except ImportError as exc:
        raise RuntimeError(
            "PyFES is not installed. Install it in this environment, for example: "
            "conda install -c conda-forge pyfes"
        ) from exc
    if not fes_yaml.exists():
        raise FileNotFoundError(
            f"FES YAML not found: {fes_yaml}. Set fes2022b.fes_yaml in twr_config.json."
        )

    lon_eval = normalize_longitude(lon, config["fes2022b"].get("longitude_convention", "auto"))
    half_width = float(config["fes2022b"].get("bbox_half_width_deg", 1.0))
    fes_yaml = fes_yaml.resolve()
    previous_cwd = Path.cwd()
    try:
        os.chdir(fes_yaml.parent)
        fes_config = pyfes.config.load(
            str(fes_yaml),
            bbox=(lon_eval - half_width, lat - half_width, lon_eval + half_width, lat + half_width),
        )
    finally:
        os.chdir(previous_cwd)
    model = fes_config.models["tide"]
    settings = fes_config.settings

    dates = times.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    lons = np.full(dates.shape, lon_eval, dtype=float)
    lats = np.full(dates.shape, lat, dtype=float)
    tide, lp, flags = pyfes.evaluate_tide(model, dates, lons, lats, settings=settings)
    scale = float(config["fes2022b"].get("tide_unit_scale", 1.0))
    tide_m = (np.asarray(tide, dtype=float) + np.asarray(lp, dtype=float)) * scale
    if not np.isfinite(tide_m).any():
        raise ValueError(f"FES2022b returned no finite tide at mouth ({lon}, {lat}); check sea-side sampling point")
    return pd.DataFrame({
        "time_utc": times.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tide_m": tide_m,
        "tide_short_period": np.asarray(tide, dtype=float) * scale,
        "tide_long_period": np.asarray(lp, dtype=float) * scale,
        "fes_flag": np.asarray(flags).astype(str),
        "lon": lon,
        "lat": lat,
        "lon_eval": lon_eval,
        "source": config["fes2022b"].get("source", "FES2022b"),
        "fes_yaml": str(fes_yaml),
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate FES2022b tide table for TWR")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--mouth-csv", type=Path)
    parser.add_argument("--water-csv", type=Path)
    parser.add_argument("--times-csv", type=Path)
    parser.add_argument("--fes-yaml", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--start", help="Fallback start time, e.g. 2014-01-01T00:00:00Z")
    parser.add_argument("--end", help="Fallback end time, e.g. 2026-12-31T23:00:00Z")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    workspace = resolve_workspace(config)
    out_dir = output_dir(config, workspace, args.bay, args.river_id)
    mouth_csv = args.mouth_csv or out_dir / "mouth_point.csv"
    output_csv = args.output_csv or out_dir / "fes2022b_tide_timeseries.csv"
    fes_yaml = args.fes_yaml or Path(config["fes2022b"]["fes_yaml"])
    lon, lat = read_mouth_point(mouth_csv)
    times = read_prediction_times(args, out_dir, config)
    if len(times) == 0:
        raise ValueError("no prediction times found")
    result = evaluate_fes_tide(fes_yaml, lon, lat, times, config)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"mouth: lon={lon:.6f}, lat={lat:.6f}")
    print(f"times: {len(result)}")
    print(f"wrote: {output_csv}")


if __name__ == "__main__":
    main()

