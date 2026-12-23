"""Unified upper handoff -> retained mouth/route support -> E5 -> A3B2T3."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from t3.channel import ChannelT3
from t3.mouth_route import load_contract
import rasterio

PACKAGE = Path(__file__).resolve().parent
LAYERS = ("tidal_mainstem", "upper_boundary_point", "upper_boundary_transect", "tidal_roi")
SIDECARS = (".shp", ".shx", ".dbf", ".prj")
UPPER_STEPS = (
    ("00_prepare_high_precision_mainstem.py", "定向连通干流与原始 ROI"),
    ("01_build_twr_segments.py", "500 m 分段与口门参考点"),
    ("02_export_gee_water_timeseries.py", "GEE 逐景水面观测"),
    ("03_generate_fes2022b_tide_timeseries.py", "FES2022b 同期口门潮位"),
    ("03_match_tide_timeseries.py", "水面与潮位匹配"),
    ("04_calculate_twr_metrics.py", "70/80/90% 有效覆盖门槛指标"),
    ("06_locate_dam_candidates.py", "可选闸坝定位；候选确定后由入口核查信号"),
    ("05_analyze_twr_response_curve.py", "整河曲线、共同日期与一致性判定"),
    ("05_finalize_twr_curve_boundary.py", "提升一致候选为工作上界并条件核查闸坝"),
    ("07_export_final_spatial_outputs.py", "干流、上界点与上界断面"),
    ("08_build_roi_from_tidal_mainstem.py", "感潮河段与口门搜索 ROI"),
    ("10_download_roi_mndwi.py", "10 m 连续 MNDWI"),
)


def pipeline_plan(args):
    """Describe wiring only; never read source data or invoke a processing step."""
    scripts = [PACKAGE / "upper/scripts" / name for name, _ in UPPER_STEPS]
    modules = [PACKAGE / "t3" / name for name in (
        "mouth_route.py", "channel.py", "island_model.py", "edge_model.py",
        "e5_context.py", "bank_search.py")]
    for path in (*scripts, *modules):
        if not path.is_file():
            raise FileNotFoundError(f"Pipeline component missing: {path}")
    run = args.output.resolve() / "upper_run"
    return {
        "version": "TWR+A3B2T3", "status": "planned", "executed": False,
        "input_mode": "source" if args.source else "upper_run" if args.upper_run else "case_root",
        "input": str((args.source or args.upper_run or args.case_root).resolve()),
        "upper_command": build_upper_command(args, run) if args.source else None,
        "upper_steps": [{"script": str(path), "purpose": purpose}
                        for path, (_, purpose) in zip(scripts, UPPER_STEPS)],
        "upper_gate": "completed + four SHP layers + MNDWI; otherwise stop before T3",
        "handoff_layers": list(LAYERS),
        "handoff_image": "imagery/sentinel2_mndwi_10m.tif",
        "lower_steps": ["local mouth candidate and guide axis", "island boundaries",
                        "outer-bank evidence and joint topology search", "closed extent with holes"],
        "lower_modules": [str(path) for path in modules],
        "final_layers": ["estuary_extent", "river_water", "banks", "axis", "lower_boundary", *LAYERS],
        "exit_codes": {"completed_or_planned": 0, "failed": 1,
                       "insufficient_evidence_or_requires_review": 2},
        "verification_scope": "Wiring only; no source data, GEE, FES model or geometries evaluated",
    }


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_layer(source, destination):
    for suffix in SIDECARS:
        if not source.with_suffix(suffix).is_file():
            raise FileNotFoundError(f"Missing SHP component: {source.with_suffix(suffix)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (*SIDECARS, ".cpg"):
        part = source.with_suffix(suffix)
        if part.is_file():
            shutil.copy2(part, destination.with_suffix(suffix))


def check_id(river_id):
    if not river_id or river_id in (".", "..") or any(c in river_id for c in '/\\:'):
        raise ValueError(f"Invalid river ID: {river_id!r}")
    return river_id


def upper_case(run, override_transect=None):
    status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "completed":
        raise ValueError(f"Upper workflow is not completed: {status['status']}")
    river_id = check_id(str(status["river_id"]))
    results = run / "results"
    records = run / "records" / status["bay"] / river_id
    paths = {name: results / f"{name}.shp" for name in LAYERS}
    paths["upper_boundary_transect"] = (
        override_transect or (results / "upper_boundary_transect.shp"
                             if (results / "upper_boundary_transect.shp").is_file()
                             else records / "upper_boundary_transect.shp")
    )
    image = run / "imagery" / "sentinel2_mndwi_10m.tif"
    return river_id, paths, image


def prepare_case(root, river_id, paths, image):
    river_id = check_id(river_id)
    destination = root / f"case_{river_id}"
    if not image.is_file():
        raise FileNotFoundError(f"ROI MNDWI image missing: {image}")
    for name in LAYERS:
        copy_layer(paths[name], destination / f"{name}.shp")
    target = destination / "imagery" / "sentinel2_mndwi_10m.tif"
    target.parent.mkdir(parents=True)
    shutil.copy2(image, target)
    if image.with_suffix(".json").is_file():
        shutil.copy2(image.with_suffix(".json"), target.with_suffix(".json"))
    with rasterio.open(target) as src:
        if src.count != 1 or src.crs is None or not src.crs.is_projected:
            raise ValueError("MNDWI must be one georeferenced band in a projected metre CRS")
        if not src.dtypes[0].startswith("float") or src.nodata is None:
            raise ValueError("MNDWI must be continuous floating-point data with explicit NoData")
        if abs(src.transform.a - 10) > 0.01 or abs(src.transform.e + 10) > 0.01:
            raise ValueError("Validated T3 input requires a north-up 10 m grid")
        if abs(src.transform.b) > 1e-8 or abs(src.transform.d) > 1e-8:
            raise ValueError("Rotated rasters must be reprojected before T3")
        if not any(unit.lower() in ("metre", "meter") for unit in src.crs.linear_units.split()):
            raise ValueError("Projected CRS must use metres")
        load_contract(root, river_id, src.crs)
    files = [p for p in destination.rglob("*") if p.is_file()]
    handoff = {
        "river_id": river_id,
        "source_layers": {k: str(v.resolve()) for k, v in paths.items()},
        "source_image": str(image.resolve()),
        "files_sha256": {str(p.relative_to(destination)): fingerprint(p) for p in files},
    }
    write_json(destination / "handoff.json", handoff)
    return handoff


def build_upper_command(args, run):
    options = args.upper_options
    if options[:1] == ["--"]:
        options = options[1:]
    reserved = ("--source", "--run-dir", "--resume-run", "--skip-mndwi", "--river-id")
    if any(option.split("=", 1)[0] in reserved for option in options):
        raise ValueError("Upper options cannot override source/run directory/river ID or skip MNDWI")
    command = [str(args.upper_python), str(PACKAGE / "upper/scripts/运行_从河网到上界.py"),
               "--source", str(args.source.resolve()), "--run-dir", str(run)]
    if args.river_id:
        command.extend(("--river-id", args.river_id))
    if getattr(args, "upper_config", None):
        if any(option.split("=", 1)[0] == "--config" for option in options):
            raise ValueError("Use either --upper-config or --upper-options --config, not both")
        command.extend(("--config", str(args.upper_config.resolve())))
    return command + options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Raw connected mainstem; executes upper workflow first")
    mode.add_argument("--upper-run", type=Path, help="Completed upper workflow run directory")
    mode.add_argument("--case-root", type=Path, help="Directory containing prepared case_<river_id> inputs")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; never overwrite")
    parser.add_argument("--river-id", help="Select one case, or set raw source river ID")
    parser.add_argument("--transect", type=Path, help="Explicit transect override for --upper-run")
    parser.add_argument("--transect-map", type=Path, help="JSON mapping case IDs to explicit transect SHPs")
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/a3b2t3.json")
    parser.add_argument("--upper-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--upper-config", type=Path, help="TWR configuration; separate from the T3 --config")
    parser.add_argument("--plan-only", action="store_true",
                        help="Write pipeline_plan.json only; no source data read, downloads or processing")
    parser.add_argument("--upper-options", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args(argv)
    if args.transect and not args.upper_run:
        parser.error("--transect is only for --upper-run; use --transect-map for cases")
    if args.transect_map and not args.case_root:
        parser.error("--transect-map is only for --case-root")
    if args.upper_options and not args.source:
        parser.error("--upper-options is only for --source")
    if args.upper_config and not args.source:
        parser.error("--upper-config is only for --source")
    output = args.output.resolve()
    if args.plan_only:
        plan = pipeline_plan(args)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "pipeline_plan.json", plan)
        print(f"planned (no processing): {output / 'pipeline_plan.json'}", flush=True)
        return 0
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"version": "TWR+A3B2T3", "status": "running",
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "handoffs": [], "cases": []}
    manifest_path = output / "pipeline_status.json"
    write_json(manifest_path, manifest)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        write_json(output / "t3_config.json", config)
        jobs = []
        if args.source or args.upper_run:
            run = args.upper_run.resolve() if args.upper_run else output / "upper_run"
            manifest["upper_run"] = str(run)
            write_json(manifest_path, manifest)
            if args.source:
                command = build_upper_command(args, run)
                manifest["upper_command"] = command
                write_json(manifest_path, manifest)
                subprocess.run(command, check=True)
            upper_status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
            manifest["upper_status"] = upper_status
            if upper_status.get("status") in ("insufficient_evidence", "requires_review"):
                manifest.update(status=upper_status["status"], stopped_at="upper_boundary",
                                reason="Upper evidence did not pass; T3 was not started")
                write_json(output / "summary.json", [])
                write_json(manifest_path, manifest)
                print(f"{manifest['status']}: {output}", flush=True)
                return 2
            job = upper_case(run, args.transect)
            if args.river_id and job[0] != check_id(args.river_id):
                raise ValueError("--river-id does not match the completed upper run")
            jobs.append(job)
        else:
            transects = json.loads(args.transect_map.read_text(encoding="utf-8")) if args.transect_map else {}
            cases = ([args.case_root / f"case_{check_id(args.river_id)}"] if args.river_id
                     else sorted(p for p in args.case_root.glob("case_*") if p.is_dir()))
            for directory in cases:
                river_id = check_id(directory.name.removeprefix("case_"))
                paths = {name: directory / f"{name}.shp" for name in LAYERS}
                if river_id in transects:
                    paths["upper_boundary_transect"] = Path(transects[river_id]).resolve()
                jobs.append((river_id, paths, directory / "imagery/sentinel2_mndwi_10m.tif"))
        if not jobs:
            raise ValueError("No river inputs found")
        solver = ChannelT3(config)
        for river_id, paths, image in jobs:
            print(f"TWR -> A3B2T3: {river_id}", flush=True)
            try:
                handoff = prepare_case(output / "inputs", river_id, paths, image)
                manifest["handoffs"].append(handoff)
                record = solver.run(output / "inputs", river_id, output / "results")
                result_dir = output / "results" / river_id
                if record["status"] == "completed":
                    copy_layer(result_dir / "river_water.shp", result_dir / "estuary_extent.shp")
                    record["estuary_extent"] = str(result_dir / "estuary_extent.shp")
                for name in LAYERS:
                    copy_layer(output / "inputs" / f"case_{river_id}" / f"{name}.shp",
                               result_dir / f"{name}.shp")
                result_dir.mkdir(parents=True, exist_ok=True)
                record["upper_boundary_source"] = str(paths["upper_boundary_transect"].resolve())
                write_json(result_dir / "result.json", record)
                manifest["cases"].append(record)
            except Exception as exc:
                failure = {"river_id": river_id, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
                manifest["cases"].append(failure)
                case_record = output / "results" / river_id / "result.json"
                if case_record.exists():
                    previous = json.loads(case_record.read_text(encoding="utf-8"))
                    write_json(case_record, {**previous, **failure})
            write_json(manifest_path, manifest)
        failed = any(r["status"] == "failed" for r in manifest["cases"])
        review = any(r["status"] == "requires_review" for r in manifest["cases"])
        manifest["status"] = "failed" if failed else "requires_review" if review else "completed"
        manifest["lower_boundary_semantics"] = "Local-evidence candidate, not surveyed ground truth"
        write_json(output / "summary.json", manifest["cases"])
        write_json(manifest_path, manifest)
        print(f"{manifest['status']}: {output}", flush=True)
        return 1 if failed else 2 if review else 0
    except Exception as exc:
        manifest.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
