# -*- coding: utf-8 -*-
"""Reusable whole-river TWR response curve and transition scan.

This test does not write the formal step-05/06/07 boundary products.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "twr_config.json"


def resolve_output(config: dict, bay: str, river_id: str) -> Path:
    workspace = Path(config.get("workspace_root") or SCRIPT_DIR.parent).resolve()
    root = Path(config["output_root"])
    if not root.is_absolute():
        root = workspace / root
    return root / bay / str(river_id)


def scan_transition(frame: pd.DataFrame, settings: dict, after_km: float = -1.0) -> dict:
    ordered = frame.sort_values("station_mid_km").reset_index(drop=True)
    required = ["station_start_km", "station_end_km", "n_obs", "r_tide"]
    if ordered.empty or ordered[required].isna().any().any():
        return {"status": "insufficient_data", "candidate_km": None}
    if (ordered["n_obs"] < settings["min_observations"]).any():
        return {"status": "insufficient_data", "candidate_km": None}
    if not np.allclose(
        ordered["station_end_km"].to_numpy()[:-1],
        ordered["station_start_km"].to_numpy()[1:],
        atol=0.001,
    ):
        return {"status": "non_contiguous_segments", "candidate_km": None}

    first_weak = int(settings["first_weak_segments"])
    strong_r = float(settings["strong_r"])
    strong_delta = float(settings["strong_delta_a_norm"])
    weak_r = float(settings["weak_r"])
    for index in range(1, len(ordered) - first_weak + 1):
        km = float(ordered.loc[index, "station_start_km"])
        if km <= after_km + 0.001:
            continue
        downstream = ordered[
            (ordered["station_end_km"] <= km + 0.001)
            & (ordered["station_start_km"] >= km - settings["downstream_window_km"] - 0.001)
        ]
        upstream = ordered.iloc[index:]
        if downstream.empty or upstream.empty:
            continue
        if km - float(downstream.iloc[0]["station_start_km"]) < settings["downstream_window_km"] - 0.001:
            continue
        if float(upstream.iloc[-1]["station_end_km"]) - km < settings["min_upstream_km"]:
            continue
        first = upstream.iloc[:first_weak]
        downstream_r = float(downstream["r_tide"].median())
        downstream_delta = float(downstream["delta_a_norm"].median())
        upstream_r = float(upstream["r_tide"].median())
        upstream_strong_fraction = float((upstream["r_tide"] >= strong_r).mean())
        if (
            downstream_r >= strong_r
            and np.isfinite(downstream_delta) and downstream_delta >= strong_delta
            and (first["r_tide"] < weak_r).all()
            and upstream_r < weak_r
            and upstream_strong_fraction <= settings["max_upstream_strong_fraction"]
        ):
            return {
                "status": "candidate_transition",
                "candidate_km": km,
                "downstream_median_r": downstream_r,
                "downstream_median_delta_a_norm": downstream_delta,
                "upstream_median_r": upstream_r,
                "upstream_strong_r_fraction": upstream_strong_fraction,
                "upstream_length_km": float(upstream.iloc[-1]["station_end_km"]) - km,
                "upstream_segments": len(upstream),
            }
    return {"status": "no_transition_found", "candidate_km": None}


def common_date_check(
    observations: pd.DataFrame,
    metrics: pd.DataFrame,
    area_by_id: pd.Series,
    km: float,
    gate: int,
    settings: dict,
) -> dict:
    down_km = float(settings["downstream_window_km"])
    up_km = float(settings["min_upstream_km"])
    downstream = metrics[
        (metrics["station_start_km"] >= km - down_km - 0.001)
        & (metrics["station_end_km"] <= km + 0.001)
    ]
    upstream = metrics[
        (metrics["station_start_km"] >= km - 0.001)
        & (metrics["station_end_km"] <= km + up_km + 0.001)
    ]
    if downstream.empty or upstream.empty:
        return {"status": "insufficient_segments"}
    if km - float(downstream["station_start_km"].min()) < down_km - 0.001:
        return {"status": "insufficient_segments"}
    if float(upstream["station_end_km"].max()) - km < up_km - 0.001:
        return {"status": "insufficient_segments"}
    down_ids = downstream["segment_id"].astype(str).tolist()
    up_ids = upstream["segment_id"].astype(str).tolist()
    selected = down_ids + up_ids
    local = observations[observations["segment_id"].astype(str).isin(selected)].copy()
    local["area_m2"] = local["segment_id"].astype(str).map(area_by_id)
    if local["area_m2"].isna().any():
        raise ValueError("observation segment_id absent from segments.gpkg")
    local = local[local["valid_area_m2"] / local["area_m2"] >= gate / 100.0]
    if local.duplicated(["segment_id", "image_time_utc"]).any():
        return {"status": "duplicate_segment_time"}
    water = local.pivot(index="image_time_utc", columns="segment_id", values="water_area_m2")
    water = water.reindex(columns=selected).dropna()
    if len(water) < int(settings["min_common_dates"]):
        return {"status": "insufficient_common_dates", "n_common_dates": len(water)}
    metadata = local.drop_duplicates("image_time_utc").set_index("image_time_utc").loc[water.index]
    tide = metadata["tide_m"]
    r = water.corrwith(tide)
    high = water.loc[metadata["tide_group"].eq("high")].median()
    low = water.loc[metadata["tide_group"].eq("low")].median()
    typical = water.median().replace(0, np.nan)
    delta = (high - low) / typical
    down_r = float(r.loc[down_ids].median())
    up_r = float(r.loc[up_ids].median())
    down_delta = float(delta.loc[down_ids].median())
    up_strong_fraction = float((r.loc[up_ids] >= settings["strong_r"]).mean())
    supported = (
        np.isfinite(down_r) and down_r >= settings["strong_r"]
        and np.isfinite(down_delta) and down_delta >= settings["strong_delta_a_norm"]
        and np.isfinite(up_r) and up_r < settings["weak_r"]
        and up_strong_fraction <= settings["max_upstream_strong_fraction"]
    )
    return {
        "status": "supported" if supported else "not_supported",
        "n_common_dates": len(water),
        "n_downstream_segments": len(down_ids),
        "n_upstream_segments": len(up_ids),
        "downstream_median_r": down_r,
        "upstream_median_r": up_r,
        "downstream_median_delta_a_norm": down_delta,
        "upstream_strong_r_fraction": up_strong_fraction,
        "segment_r": {str(key): float(value) for key, value in r.items()},
    }


def plot_curve(curves: pd.DataFrame, decisions: dict, paired_checks: dict, dam_candidates: pd.DataFrame,
               path: Path, settings: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    colors = {70: "#287d8e", 80: "#c47b19", 90: "#a63339"}
    for gate, group in curves.groupby("coverage_gate"):
        group = group.sort_values("station_mid_km")
        color = colors.get(int(gate), "#555555")
        alpha = 0.75 if int(gate) == 90 else 0.35
        axes[0].plot(group["station_mid_km"], group["r_tide"], ".-", color=color, alpha=alpha, label=f"coverage >= {gate}%")
        axes[1].plot(group["station_mid_km"], group["delta_a_norm"], ".-", color=color, alpha=alpha)
        if int(gate) == 90:
            axes[0].plot(group["station_mid_km"], group["r_rolling_median"], color="#202020", linewidth=2, label="90% rolling median")
            axes[1].plot(group["station_mid_km"], group["delta_rolling_median"], color="#202020", linewidth=2)
    common_90 = paired_checks.get("90", {})
    if common_90.get("status") in {"supported", "not_supported"}:
        mids = curves[curves["coverage_gate"].eq(90)].set_index("segment_id")["station_mid_km"]
        paired_r = common_90["segment_r"]
        x = [float(mids.loc[key]) for key in paired_r]
        y = list(paired_r.values())
        axes[0].scatter(x, y, facecolors="none", edgecolors="#202020", s=38, linewidths=1.2,
                        label="90% common-date check", zorder=5)
    axes[0].axhline(settings["weak_r"], color="#777777", linestyle="--", linewidth=1, label="test weak-r threshold")
    axes[0].axhline(settings["strong_r"], color="#777777", linestyle=":", linewidth=1, label="test strong-r threshold")
    axes[1].axhline(settings["strong_delta_a_norm"], color="#777777", linestyle=":", linewidth=1)
    locations = [value["candidate_km"] for value in decisions.values() if value["candidate_km"] is not None]
    if locations:
        for axis in axes:
            axis.axvspan(min(locations), max(locations), color="#62a768", alpha=0.20)
            axis.axvline(float(np.median(locations)), color="#2e713e", linewidth=1.5)
    for index, dam in dam_candidates.iterrows():
        km = float(dam["station_km"])
        for axis in axes:
            axis.axvline(km, color="#8b5b25", linestyle="--", linewidth=1.1, alpha=0.85,
                         label="mapped dam candidate" if axis is axes[0] and index == dam_candidates.index[0] else None)
        if index == dam_candidates.index[0]:
            axes[0].annotate(
                f"Dam candidate (offset {float(dam['offset_m']):.0f} m)",
                xy=(km, 0.74), xytext=(km + 0.6, 0.91), fontsize=8,
                arrowprops={"arrowstyle": "->", "color": "#8b5b25"}, color="#8b5b25",
            )
    axes[0].set_ylabel("Pearson r: water area vs mouth tide")
    axes[1].set_ylabel("High-low water area / median water area")
    axes[1].set_xlabel("Distance upstream from input mainstem downstream end (km)")
    axes[0].legend(loc="upper left", ncol=2, fontsize=8)
    axes[0].grid(alpha=0.18)
    axes[1].grid(alpha=0.18)
    axes[0].set_title("Exploratory TWR longitudinal response (not a formal head-of-tide point)")
    fig.savefig(path, dpi=170)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def run(config: dict, bay: str, river_id: str, dam_candidates_csv: Path | None = None) -> dict:
    out_dir = resolve_output(config, bay, river_id)
    settings = config["curve_test"]
    dam_candidates = pd.read_csv(dam_candidates_csv) if dam_candidates_csv else pd.DataFrame()
    observations = pd.read_csv(out_dir / "water_tide_timeseries.csv")
    segments = gpd.read_file(out_dir / "segments.gpkg", layer="segments")
    metric_crs = segments["metric_crs"].unique()
    if len(metric_crs) != 1 or segments["segment_id"].duplicated().any():
        raise ValueError("segments.gpkg must contain unique segment IDs and one metric CRS")
    areas = segments.to_crs(metric_crs[0]).geometry.area
    area_by_id = pd.Series(areas.to_numpy(), index=segments["segment_id"].astype(str))
    curves = []
    decisions = {}
    paired_checks = {}
    rejected_candidates = {}
    for gate in settings["coverage_gates"]:
        path = out_dir / f"twr_segment_metrics_cov{gate}.csv"
        frame = pd.read_csv(path)
        frame = frame.sort_values("station_mid_km").copy()
        span = int(settings["rolling_segments"])
        frame["r_rolling_median"] = frame["r_tide"].rolling(span, center=True, min_periods=2).median()
        frame["delta_rolling_median"] = frame["delta_a_norm"].rolling(span, center=True, min_periods=2).median()
        frame["coverage_gate"] = gate
        curves.append(frame)
        rejected_candidates[str(gate)] = []
        after_km = -1.0
        while True:
            decision = scan_transition(frame, settings, after_km=after_km)
            km = decision["candidate_km"]
            check = (common_date_check(observations, frame, area_by_id, km, gate, settings)
                     if km is not None else {"status": "no_candidate"})
            if km is None or check["status"] == "supported":
                decisions[str(gate)] = decision
                paired_checks[str(gate)] = check
                break
            rejected_candidates[str(gate)].append({"candidate_km": km, "check_status": check["status"]})
            after_km = km
    combined = pd.concat(curves, ignore_index=True)
    locations = [value["candidate_km"] for value in decisions.values() if value["candidate_km"] is not None]
    if (
        len(locations) == len(decisions)
        and max(locations) - min(locations) <= 0.5
        and all(check["status"] == "supported" for check in paired_checks.values())
    ):
        status = "consistent_exploratory_candidate"
    elif locations:
        status = "coverage_sensitive_or_incomplete_candidate"
    else:
        status = "no_candidate"
    result = {
        "method_version": "1.1",
        "bay": bay,
        "river_id": str(river_id),
        "chainage_origin": "downstream_end_of_prepared_mainstem",
        "mainstem_length_km": float(combined["station_end_km"].max()),
        "unique_image_times": int(observations["image_time_utc"].nunique()),
        "status": status,
        "candidate_range_km": [min(locations), max(locations)] if locations else None,
        "candidate_median_km": float(np.median(locations)) if locations else None,
        "coverage_decisions": decisions,
        "common_date_checks": paired_checks,
        "rejected_candidates": rejected_candidates,
        "mapped_dam_candidates": dam_candidates[["dam_id", "station_km", "offset_m", "status"]].to_dict("records") if not dam_candidates.empty else [],
        "test_settings": settings,
        "caveats": [
            "Response is Sentinel-2 water-area response to FES2022b mouth tide, not the water-level tide limit or saltwater limit.",
            "FES mouth tide is paired at image time; propagation lag is not corrected.",
            "Candidate range is coverage-gate agreement, not a statistical confidence interval.",
            "Common-date checks use the same image times only within the local transition window; they do not prove a physical tidal limit.",
            "No formal boundary or spatial clipping is produced by this test.",
        ],
    }
    combined.to_csv(out_dir / "twr_response_curve.csv", index=False, encoding="utf-8-sig")
    plot_curve(combined, decisions, paired_checks, dam_candidates, out_dir / "twr_response_curve.png", settings)
    (out_dir / "upper_boundary_curve_test.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Test whole-river TWR response curve")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bay", required=True)
    parser.add_argument("--river-id", required=True)
    parser.add_argument("--dam-candidates-csv", type=Path, help="Optional mapped dam candidates for figure annotation only")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = run(config, args.bay, args.river_id, args.dam_candidates_csv)
    out_dir = resolve_output(config, args.bay, args.river_id)
    print(f"status: {result['status']}")
    print(f"candidate_km: {result['candidate_median_km']}")
    print(f"wrote: {out_dir / 'twr_response_curve.csv'}")
    print(f"wrote: {out_dir / 'twr_response_curve.png'}")
    print(f"wrote: {out_dir / 'twr_response_curve.pdf'}")
    print(f"wrote: {out_dir / 'upper_boundary_curve_test.json'}")


if __name__ == "__main__":
    main()
