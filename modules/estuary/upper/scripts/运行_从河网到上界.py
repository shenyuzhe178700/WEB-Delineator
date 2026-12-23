# -*- coding: utf-8 -*-
"""Run TWR from one mainstem SHP to the complete four-layer T3 handoff."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import geopandas as gpd
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
FINAL_LAYERS = ("tidal_mainstem", "upper_boundary_point", "upper_boundary_transect", "tidal_roi")


def infer_metadata(source: Path, bay: str | None, river_id: str | None,
                   river_order: int | None) -> tuple[str, str, int, dict]:
    frame = gpd.read_file(source)
    if frame.empty or frame.crs is None:
        raise ValueError("source SHP must contain georeferenced lines")

    def unique_value(*columns: str):
        for column in columns:
            if column in frame.columns:
                values = frame[column].dropna().astype(str).str.strip().unique()
                if len(values) == 1 and values[0]:
                    return values[0], column
        return None, None

    bay_value, bay_column = unique_value("BAY")
    id_value, id_column = unique_value("RIVER_ID", "MAIN_RIV")
    order_value, order_column = unique_value("RIV_ORDER", "ORD_STRA")
    chosen_bay = bay or bay_value or "未分类"
    chosen_id = river_id or id_value or source.stem
    chosen_order = river_order if river_order is not None else int(round(float(order_value))) if order_value else 5
    if chosen_order <= 0:
        raise ValueError("river order must be positive")
    origins = {
        "bay": "argument" if bay else bay_column or "default_unclassified",
        "river_id": "argument" if river_id else id_column or "source_filename",
        "river_order": "argument" if river_order is not None else order_column or "default_5",
    }
    return str(chosen_bay), str(chosen_id), int(chosen_order), origins


def collect_final_shapefiles(record_dir: Path, results_dir: Path) -> list[str]:
    for name in FINAL_LAYERS:
        for suffix in (".shp", ".shx", ".dbf", ".prj"):
            if not (record_dir / f"{name}{suffix}").is_file():
                raise FileNotFoundError(f"missing final SHP sidecar: {name}{suffix}")
    results_dir.mkdir(parents=True, exist_ok=False)
    for name in FINAL_LAYERS:
        for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
            source = record_dir / f"{name}{suffix}"
            if source.is_file():
                shutil.copy2(source, results_dir / source.name)
    return [str(results_dir / f"{name}.shp") for name in FINAL_LAYERS]


def final_shapefiles_complete(results_dir: Path) -> bool:
    return all((results_dir / f"{name}{suffix}").is_file()
               for name in FINAL_LAYERS for suffix in (".shp", ".shx", ".dbf", ".prj"))


def run_step(script: str, *args: object) -> None:
    command = [sys.executable, str(SCRIPT_DIR / script), *map(str, args)]
    print(f"\nRunning {script}", flush=True)
    subprocess.run(command, check=True)


def run_if_missing(script: str, expected: tuple[Path, ...], *args: object) -> None:
    if all(path.is_file() and path.stat().st_size > 0 for path in expected):
        print(f"Skipping completed {script}", flush=True)
        return
    run_step(script, *args)


def run_gee_with_retries(expected: Path, *args: object) -> None:
    if expected.is_file() and expected.stat().st_size > 0:
        print("Skipping completed GEE export", flush=True)
        return
    for attempt in range(1, 4):
        try:
            run_step("02_export_gee_water_timeseries.py", *args)
            return
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            print(f"GEE connection/export failed; retrying ({attempt}/3)", flush=True)
            time.sleep(10 * attempt)


def assess_dams(curve_km: float, candidates: pd.DataFrame, metrics: pd.DataFrame,
                settings: dict) -> tuple[dict, list[dict]]:
    """Only a close, well-located dam with a strong-to-weak TWR transition can move the point."""
    verdicts = []
    selected = None
    window = float(settings["window_km"])
    tolerance = float(settings["near_tolerance_km"])
    max_offset = float(settings.get("max_confirmed_offset_m", 100.0))
    for row in candidates.to_dict("records"):
        km = float(row["station_km"])
        offset = float(row["offset_m"])
        downstream = metrics[(metrics["station_mid_km"] >= km - window)
                             & (metrics["station_mid_km"] < km)]
        upstream = metrics[(metrics["station_mid_km"] > km)
                           & (metrics["station_mid_km"] <= km + window)]
        downstream_r = downstream["r_tide"].median()
        downstream_d = downstream["delta_a_norm"].median()
        upstream_r = upstream["r_tide"].median()
        if len(downstream) < 2 or len(upstream) < 2 or pd.isna(downstream_r) or pd.isna(upstream_r):
            status = "insufficient_local_data"
        elif upstream_r >= float(settings.get("upstream_weak_r", 0.20)):
            status = "tide_detected_upstream"
        elif (abs(km - curve_km) <= tolerance and offset <= max_offset
              and downstream_r >= float(settings.get("downstream_strong_r", 0.30))
              and pd.notna(downstream_d) and downstream_d >= float(settings.get("downstream_strong_d", 0.08))):
            status = "dam_supported_by_twr"
        elif offset > max_offset:
            status = "dam_position_uncertain"
        else:
            status = "dam_not_confirmed"
        verdict = {
            "dam_id": str(row.get("dam_id", "")), "station_km": km, "offset_m": offset,
            "downstream_r_median": None if pd.isna(downstream_r) else float(downstream_r),
            "upstream_r_median": None if pd.isna(upstream_r) else float(upstream_r),
            "status": status,
        }
        verdicts.append(verdict)
        if status == "dam_supported_by_twr" and (
            selected is None or abs(km - curve_km) < abs(selected["station_km"] - curve_km)
        ):
            selected = verdict
    return selected or {}, verdicts


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="Connected mainstem SHP")
    p.add_argument("--bay", help="Optional; inferred from BAY, else '未分类'")
    p.add_argument("--river-id", help="Optional; inferred from RIVER_ID/MAIN_RIV, else SHP filename")
    p.add_argument("--river-order", type=int, help="Optional; inferred from RIV_ORDER/ORD_STRA, else 5")
    p.add_argument("--mouth-reference", type=Path,
                   help="CSV with lon,lat; otherwise first feature's first vertex is treated as downstream")
    p.add_argument("--dam-shp", type=Path,
                   help="Optional dam point SHP; default is the project's dam inventory")
    p.add_argument("--no-dams", action="store_true")
    p.add_argument("--buffer-m", type=float, default=2000.0)
    p.add_argument("--roi-fan-multiplier", type=float, default=2.5)
    p.add_argument("--config", type=Path, default=SCRIPT_DIR / "twr_config.json")
    p.add_argument("--run-dir", type=Path, help="New empty directory; default is data/runs/<river>_<timestamp>")
    p.add_argument("--resume-run", type=Path, help="Continue a failed run directory with the same source SHP")
    p.add_argument("--skip-mndwi", action="store_true",
                   help="Skip the default 10 m Sentinel-2 MNDWI download after ROI creation")
    p.add_argument("--mndwi-start-date", help="MNDWI period start, YYYY-MM-DD; default from config")
    p.add_argument("--mndwi-end-date", help="MNDWI period exclusive end, YYYY-MM-DD; default from config")
    return p


def main() -> None:
    args = parser().parse_args()
    source = args.source.resolve()
    if not source.is_file() or source.suffix.lower() != ".shp":
        raise ValueError("--source must be an existing SHP file")
    if args.buffer_m <= 0:
        raise ValueError("--buffer-m must be positive")
    if args.roi_fan_multiplier <= 0:
        raise ValueError("--roi-fan-multiplier must be positive")
    if args.no_dams and args.dam_shp:
        raise ValueError("--no-dams and --dam-shp cannot be combined")
    if args.dam_shp and not args.dam_shp.is_file():
        raise FileNotFoundError(f"dam SHP not found: {args.dam_shp}")
    if args.resume_run and args.run_dir:
        raise ValueError("--resume-run and --run-dir cannot be combined")
    if args.skip_mndwi and (args.mndwi_start_date or args.mndwi_end_date):
        raise ValueError("MNDWI dates cannot be combined with --skip-mndwi")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
        manifest_path = run_dir / "run_status.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["source_sha256"] != source_hash:
            raise ValueError("source SHP changed since this run; start a new run")
        bay, river_id, river_order = manifest["bay"], manifest["river_id"], int(manifest["river_order"])
        if ((args.bay and args.bay != bay) or (args.river_id and args.river_id != river_id)
                or (args.river_order and args.river_order != river_order)):
            raise ValueError("resume metadata differs from the original run")
        config_path = run_dir / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        options = manifest.get("run_options", {})
    else:
        bay, river_id, river_order, origins = infer_metadata(
            source, args.bay, args.river_id, args.river_order
        )
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = (args.run_dir or PROJECT / "data" / "runs" / f"{river_id}_{stamp}").resolve()
        if run_dir.exists():
            raise FileExistsError(f"run directory already exists: {run_dir}")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if "curve_test" not in config:
            raise ValueError("config must include fixed curve_test settings")
        config.update({
            "workspace_root": str(PROJECT), "roi_root": str(run_dir / "input"),
            "output_root": str(run_dir / "records"), "segment_buffer_mode": "roi",
            "segment_buffer_m": args.buffer_m, "reverse_mainstem": False,
            "water_source": "sentinel2", "analysis_upstream_km": None,
        })
        run_dir.mkdir(parents=True)
        config_path = run_dir / "config.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_path = run_dir / "run_status.json"
        manifest = {
            "status": "running", "source": str(source), "source_sha256": source_hash,
            "bay": bay, "river_id": river_id, "river_order": river_order,
            "metadata_origins": origins, "run_dir": str(run_dir),
            "mouth_reference": str(args.mouth_reference.resolve()) if args.mouth_reference else None,
            "run_options": {
                "no_dams": args.no_dams,
                "dam_shp": str(args.dam_shp.resolve()) if args.dam_shp else None,
                "roi_fan_multiplier": args.roi_fan_multiplier,
                "download_mndwi": not args.skip_mndwi,
                "mndwi_start_date": args.mndwi_start_date,
                "mndwi_end_date": args.mndwi_end_date,
            },
            "deliverables": [],
        }
        options = manifest["run_options"]
    out_dir = run_dir / "records" / bay / river_id

    def save(status: str, **extra: object) -> None:
        if status == "running":
            manifest.pop("error", None)
        manifest.update(status=status, **extra)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    save("running")
    base = ("--config", config_path, "--bay", bay, "--river-id", river_id)
    try:
        prep = ("--source", source, "--output-root", run_dir / "input", "--bay", bay,
                "--river-id", river_id, "--river-order", river_order,
                "--buffer-m", args.buffer_m)
        mouth_reference = args.mouth_reference or (Path(manifest["mouth_reference"]) if manifest["mouth_reference"] else None)
        if mouth_reference:
            prep += ("--reference-mouth-csv", mouth_reference.resolve())
        prepared_mainstem = run_dir / "input" / bay / river_id / f"{bay}_{river_id}_mainstem.shp"
        run_if_missing("00_prepare_high_precision_mainstem.py", (prepared_mainstem,), *prep)
        run_if_missing("01_build_twr_segments.py",
                       tuple(out_dir / name for name in ("segments.gpkg", "segments.geojson", "mouth_point.csv")), *base)
        run_gee_with_retries(out_dir / "water_timeseries.csv", *base)
        run_if_missing("03_generate_fes2022b_tide_timeseries.py", (out_dir / "fes2022b_tide_timeseries.csv",), *base)
        run_if_missing("03_match_tide_timeseries.py", (out_dir / "water_tide_timeseries.csv",),
                       *base, "--tide-csv", out_dir / "fes2022b_tide_timeseries.csv")
        for gate in config["curve_test"]["coverage_gates"]:
            run_if_missing("04_calculate_twr_metrics.py", (out_dir / f"twr_segment_metrics_cov{gate}.csv",),
                           *base, "--min-valid-coverage", gate / 100.0)

        dam_source = Path(options["dam_shp"]) if options.get("dam_shp") else PROJECT / "data/input/dams/Both_networks_combined_covered.shp"
        dam_csv = None
        if not options.get("no_dams", False) and dam_source.is_file():
            run_if_missing("06_locate_dam_candidates.py", (out_dir / "dam_candidates_review.csv",),
                           *base, "--dam-shp", dam_source.resolve())
            dam_csv = out_dir / "dam_candidates_review.csv"
        curve_args = (*base, "--dam-candidates-csv", dam_csv) if dam_csv else base
        run_if_missing("05_analyze_twr_response_curve.py", (out_dir / "upper_boundary_curve_test.json",),
                       *curve_args)
        curve = json.loads((out_dir / "upper_boundary_curve_test.json").read_text(encoding="utf-8"))
        if curve["status"] != "consistent_exploratory_candidate":
            save("insufficient_evidence", curve_status=curve["status"], diagnostics=str(out_dir))
            print(f"No formal boundary: {curve['status']}. Diagnostics: {out_dir}")
            return

        run_if_missing("05_finalize_twr_curve_boundary.py", (out_dir / "twr_upper_boundary.csv",),
                       *base, "--automatic")
        decision = pd.read_csv(out_dir / "twr_upper_boundary.csv").iloc[0].to_dict()
        decision.update(final_upper_km=float(curve["candidate_median_km"]),
                        final_method="twr_longitudinal_response", final_source="twr",
                        dam_influence_status="no_dam_candidate")
        verdicts = []
        if dam_csv is not None:
            dams = pd.read_csv(dam_csv)
            if not dams.empty:
                metrics = pd.read_csv(out_dir / "twr_segment_metrics_cov90.csv")
                selected, verdicts = assess_dams(float(curve["candidate_median_km"]), dams, metrics,
                                                  config["dam_influence"])
                if selected:
                    decision.update(final_upper_km=selected["station_km"],
                                    final_method="dam_supported_twr_upper",
                                    final_source="dam_supported_by_twr",
                                    dam_id=selected["dam_id"],
                                    dam_influence_status="twr_signal_attenuates_at_dam")
                else:
                    decision["dam_influence_status"] = "dam_reviewed_twr_retained"
        pd.DataFrame([decision]).to_csv(out_dir / "final_upper_boundary.csv", index=False, encoding="utf-8-sig")
        (out_dir / "dam_signal_review.json").write_text(
            json.dumps(verdicts, ensure_ascii=False, indent=2), encoding="utf-8")
        run_if_missing("07_export_final_spatial_outputs.py",
                       tuple(out_dir / f"{name}{suffix}"
                             for name in FINAL_LAYERS if name != "tidal_roi"
                             for suffix in (".shp", ".shx", ".dbf", ".prj")), *base)
        run_if_missing("08_build_roi_from_tidal_mainstem.py", (out_dir / "tidal_roi.shp",),
                       "--bay", bay, "--river-id", river_id,
                       "--tidal-mainstem", out_dir / "tidal_mainstem.shp",
                       "--original-mainstem", prepared_mainstem,
                       "--output-dir", out_dir,
                       "--fan-radius-multiplier", options.get("roi_fan_multiplier", args.roi_fan_multiplier))
        results_dir = run_dir / "results"
        if results_dir.is_dir() and not final_shapefiles_complete(results_dir):
            raise RuntimeError(f"results directory is incomplete: {results_dir}")
        deliverables = ([str(results_dir / f"{name}.shp") for name in FINAL_LAYERS]
                        if results_dir.is_dir() else collect_final_shapefiles(out_dir, results_dir))
        imagery = None
        if options.get("download_mndwi", False) and not args.skip_mndwi:
            mndwi_tif = run_dir / "imagery" / "sentinel2_mndwi_10m.tif"
            mndwi_args = ["--roi", results_dir / "tidal_roi.shp", "--output", mndwi_tif,
                          "--config", config_path]
            if options.get("mndwi_start_date"):
                mndwi_args.extend(("--start-date", options["mndwi_start_date"]))
            if options.get("mndwi_end_date"):
                mndwi_args.extend(("--end-date", options["mndwi_end_date"]))
            run_if_missing("10_download_roi_mndwi.py", (mndwi_tif, mndwi_tif.with_suffix(".json")),
                           *mndwi_args)
            imagery = str(mndwi_tif)
        save("completed", curve_status=curve["status"], final_upper_km=decision["final_upper_km"],
             final_source=decision["final_source"], deliverables=deliverables, imagery=imagery)
        print("\nCompleted: " + ", ".join(deliverables))
    except Exception as exc:
        save("failed", error=f"{type(exc).__name__}: {exc}", diagnostics=str(out_dir))
        raise


if __name__ == "__main__":
    main()
