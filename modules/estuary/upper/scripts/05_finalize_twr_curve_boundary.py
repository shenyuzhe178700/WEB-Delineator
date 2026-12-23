# -*- coding: utf-8 -*-
"""Promote a reviewed TWR curve candidate to an operational upper boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "twr_config.json"


def output_dir(config: dict, bay: str, river_id: str) -> Path:
    workspace = Path(config.get("workspace_root") or SCRIPT_DIR.parent).resolve()
    root = Path(config["output_root"])
    if not root.is_absolute():
        root = workspace / root
    return root / bay / str(river_id)


def finalize(config: dict, bay: str, river_id: str, automatic: bool = False) -> Path:
    out_dir = output_dir(config, bay, river_id)
    curve = json.loads((out_dir / "upper_boundary_curve_test.json").read_text(encoding="utf-8"))
    if curve.get("status") != "consistent_exploratory_candidate":
        raise ValueError("curve candidate must agree across all coverage gates")
    if curve.get("bay") != bay or str(curve.get("river_id")) != str(river_id):
        raise ValueError("curve result belongs to a different river")
    km = float(curve["candidate_median_km"])
    metrics = pd.read_csv(out_dir / "twr_segment_metrics_cov90.csv")
    previous = metrics[np.isclose(metrics["station_end_km"], km, atol=0.001)]
    if len(previous) != 1:
        raise ValueError("candidate does not align with exactly one segment end")
    segment = previous.iloc[0]
    decision = {
        "method": "twr_longitudinal_response",
        "confidence": "moderate",
        "twr_status": "accepted_working_upper",
        "u_twr_strict_km": km,
        "u_twr_likely_km": km,
        "u_twr_stop_km": km,
        "boundary_segment_id": str(segment["segment_id"]),
        "bay": bay,
        "river_id": str(river_id),
        "review_status": "automatic_consistent_candidate" if automatic else "user_accepted",
        "boundary_meaning": "operational_tidal_area_response_upper",
        "method_version": curve.get("method_version", "1.0"),
    }
    path = out_dir / "twr_upper_boundary.csv"
    if path.exists():
        raise FileExistsError(f"boundary decision already exists: {path}")
    pd.DataFrame([decision]).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--automatic", action="store_true",
                        help="Promote only a consistent curve candidate without claiming human review")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print(f"wrote: {finalize(config, args.bay, args.river_id, args.automatic)}")


if __name__ == "__main__":
    main()
