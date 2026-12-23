"""通用全流程入口：范围或影像 → 潮位约束影像 → 自动海湾边界。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .case_study import fetch_noaa_tide
from .config import load_config
from .download_regions import load_regions, region_from_bbox, region_from_polygon, write_regions
from .io_utils import write_json
from .noaa_station import choose_noaa_station
from .temporal_cli import _load_config
from .workflow import _write_report, portable_path, run_image_workflow, workflow_exit_code

CODE_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="已有单波段合成MNDWI；直接自动提取边界")
    inputs.add_argument("--scene", help="已有多时相堆叠或含time_table.csv的目录；先合成再提取")
    inputs.add_argument("--bbox", help="最小经度,最小纬度,最大经度,最大纬度")
    inputs.add_argument("--polygon", help="[[经度,纬度],...]多边形")
    inputs.add_argument("--coordinates", help="海湾范围CSV/TXT，支持批量")
    parser.add_argument("--bay-name", default="自定义海湾")
    parser.add_argument("--output", required=True, help="统一成果根目录")
    parser.add_argument("--time-table", help="本地多时相影像的真实UTC时间表")
    tides = parser.add_mutually_exclusive_group()
    tides.add_argument("--tide", help="潮位CSV，datetime,tide；时间UTC、单位m")
    tides.add_argument("--noaa-station", help="用户指定NOAA站号，自动下载潮位及官方MHW")
    tides.add_argument("--auto-noaa-station", action="store_true", help="根据海湾范围自动寻找NOAA实测站并下载；代表性标记REVIEW")
    tides.add_argument("--intertidal-reference", help="权威潮间带范围栅格，采用无站近似分支")
    tides.add_argument("--fes-yaml", help="FES2022b 配置文件；按真实成像时刻预测模型潮位")
    parser.add_argument("--fes-python", default=os.environ.get("PYFES_PYTHON", sys.executable),
                        help="安装了 pyfes、numpy、scipy 的 Python；默认当前解释器")
    parser.add_argument("--fes-point", help="可选海水采样点，经度,纬度；缺省自动选择范围内有效点")
    parser.add_argument("--datum", default="MLLW", help="NOAA垂直基准，默认MLLW")
    parser.add_argument("--temporal-config", help="时序配置JSON；其中相对数据路径按配置文件位置解析")
    parser.add_argument("--boundary-config", help="边界配置JSON")
    parser.add_argument("--reference", help="可选独立参考矢量，只用于单湾指标对比")
    parser.add_argument("--process-record", action="store_true", help="输出流程计划、阶段记录与参数快照（默认关闭）")
    parser.add_argument("--report", action="store_true", help="输出流程报告.md（默认关闭）")
    parser.add_argument("--compare-reference", action="store_true", help="计算独立参考面积误差、IoU和边界距离；须配合--reference（默认关闭）")
    parser.add_argument("--allow-approximate-tide", action="store_true", help="明确允许简化分潮近似，成果须复核")
    parser.add_argument("--start", help="范围下载或NOAA开始日期，YYYY-MM-DD")
    parser.add_argument("--end", help="结束日期（不含），YYYY-MM-DD")
    parser.add_argument("--scale", type=int, default=20)
    parser.add_argument("--cloud", type=float, default=40.0)
    parser.add_argument("--cloud-probability", type=float, default=60.0)
    parser.add_argument("--mode", choices=("best", "coverage", "all-valid"), default="coverage", help="影像选景模式；coverage按同一成像时刻拼接相邻瓦片并优先覆盖范围")
    parser.add_argument("--project", default=os.environ.get("EE_PROJECT"), help="GEE项目ID，或设置EE_PROJECT")
    parser.add_argument("--transport", choices=("drive-api", "direct", "drive"), default="drive-api")
    parser.add_argument("--direct-tile-grid", type=int, default=2)
    parser.add_argument("--client-secrets", help="Google OAuth客户端文件；Drive传输使用")
    parser.add_argument("--credentials", help="Google Drive凭证文件")
    parser.add_argument("--force", action="store_true", help="强制重新下载；处理阶段每次重新计算")
    parser.add_argument("--reuse-download", action="store_true", help="复用输出目录中已完成的影像下载，不重新连接GEE")
    parser.add_argument("--reuse-optimized-stack", action="store_true", help="复用已转换为波段交错的影像栈，须配合--reuse-download")
    parser.add_argument("--dry-run", action="store_true", help="仅校验输入并写出流程计划，不联网、不提取")
    return parser


def _temporal_config(args) -> dict:
    config = _load_config(args.temporal_config)
    if args.temporal_config:
        parent = Path(args.temporal_config).resolve().parent
        for key in ("intertidal_reference_path", "tide_model_csv", "tide_harmonics_csv"):
            value = config.get(key)
            if value:
                def resolve(item):
                    path = Path(item).expanduser()
                    return str((path if path.is_absolute() else parent / path).resolve())
                config[key] = [resolve(item) for item in value] if isinstance(value, list) else resolve(value)
    if args.intertidal_reference:
        config.update(temporal_mode="intertidal_constrained",
                      intertidal_reference_path=str(Path(args.intertidal_reference).resolve()))
    if args.allow_approximate_tide:
        config["allow_synthetic_tide_fallback"] = True
    else:
        config["allow_synthetic_tide_fallback"] = False
    return config


def _validate(args, config):
    downloading = not (args.input or args.scene)
    if args.reuse_download and not downloading:
        raise ValueError("--reuse-download 仅适用于范围输入")
    if args.reuse_download and args.force:
        raise ValueError("--reuse-download 与 --force 不能同时使用")
    if args.reuse_optimized_stack and not args.reuse_download:
        raise ValueError("--reuse-optimized-stack 须配合 --reuse-download")
    if downloading or args.noaa_station or args.auto_noaa_station:
        if not args.start or not args.end:
            raise ValueError("范围下载或NOAA潮位下载必须明确提供 --start 和 --end")
        start, end = (datetime.strptime(v, "%Y-%m-%d") for v in (args.start, args.end))
        if start >= end:
            raise ValueError("开始日期必须早于结束日期")
    if downloading and not args.reuse_download and not args.project:
        raise ValueError("范围下载须提供 --project 或设置 EE_PROJECT，不使用案例固定项目ID")
    if args.auto_noaa_station and not downloading:
        raise ValueError("--auto-noaa-station 需要 --bbox、--polygon 或 --coordinates 提供海湾范围")
    if args.scale <= 0 or not 0 < args.cloud <= 100 or not 0 <= args.cloud_probability <= 100 or args.direct_tile_grid < 1:
        raise ValueError("下载尺度、云阈值或瓦片数无效")
    if args.input and (args.tide or args.noaa_station or args.auto_noaa_station or args.intertidal_reference or args.time_table):
        raise ValueError("--input 已是合成影像，潮位/时间表选项只适用于 --scene 或范围下载")
    if not args.input:
        if (args.noaa_station or args.auto_noaa_station) and config.get("temporal_mode") == "intertidal_constrained":
            raise ValueError("NOAA潮位与潮间带近似模式不能同时启用")
        intertidal = config.get("temporal_mode") == "intertidal_constrained"
        if intertidal and not config.get("intertidal_reference_path"):
            raise ValueError("潮间带模式必须提供参考范围")
        if not intertidal and not any((args.tide, args.noaa_station, args.auto_noaa_station, args.fes_yaml, config.get("tide_model_csv"), config.get("tide_harmonics_csv"), args.allow_approximate_tide)):
            raise ValueError("须提供潮位CSV、NOAA站号、潮汐模型或潮间带范围；近似分潮须显式允许")
    if args.fes_yaml and (config.get("tide_model_csv") or config.get("tide_harmonics_csv") or config.get("temporal_mode") == "intertidal_constrained"):
        raise ValueError("FES 模式不能同时配置其他潮汐模型或潮间带模式")
    if args.fes_yaml and config.get("official_mean_high_water_m") is not None:
        raise ValueError("FES 模型高度零点与本地官方 MHW 基准未对齐，不能直接混用")
    if args.fes_point and not args.fes_yaml:
        raise ValueError("--fes-point 须配合 --fes-yaml")
    if args.fes_yaml and args.input:
        raise ValueError("FES 仅适用于多时相影像或范围下载")
    if args.compare_reference and not args.reference:
        raise ValueError("--compare-reference 须同时提供 --reference")
    for value in (args.input, args.scene, args.time_table, args.tide, args.fes_yaml,
                  args.fes_python if args.fes_yaml else None,
                  args.reference if args.compare_reference else None, args.client_secrets, args.credentials):
        if value and not Path(value).expanduser().exists():
            raise FileNotFoundError(f"输入不存在：{value}")
    if not args.input:
        for key in ("intertidal_reference_path", "tide_model_csv", "tide_harmonics_csv"):
            value = config.get(key)
            for item in (value if isinstance(value, list) else [value]) if value else []:
                if not Path(item).is_file():
                    raise FileNotFoundError(f"{key} 不存在：{item}")


def _download(region, args, root):
    area = root / "data" / region["safe_name"]
    stack = area / f"{region['safe_name']}_MNDWI_stack.tif"
    table = area / "time_table.csv"
    if args.reuse_download:
        manifest_path = area / "download_manifest.json"
        if not manifest_path.is_file() or not stack.is_file() or not table.is_file():
            raise FileNotFoundError(f"复用下载缺少影像、时间表或清单：{area}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "DATA_READY":
            raise ValueError(f"下载清单不是 DATA_READY：{manifest_path}")
        if manifest.get("period") != [args.start, args.end]:
            raise ValueError(f"下载时段与本次请求不同：{manifest.get('period')}")
        saved_bbox = manifest.get("requested_bbox_lonlat")
        if (not isinstance(saved_bbox, list) or len(saved_bbox) != 4 or
                any(abs(a - b) > 1e-4 for a, b in zip(saved_bbox, region["bbox"]))):
            raise ValueError("已下载范围与本次请求不同")
        import csv
        import rasterio
        with table.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        with rasterio.open(stack) as src:
            if (len(rows) != manifest.get("time_records") or src.count != manifest.get("bands") or
                    [src.height, src.width] != manifest.get("shape") or
                    src.count != 9 * len(rows)):
                raise ValueError("已下载影像、时间表与清单不一致")
            if args.reuse_optimized_stack:
                optimized = area / f"{region['safe_name']}_MNDWI_stack_band.tif"
                if not optimized.is_file():
                    raise FileNotFoundError(f"波段交错影像不存在：{optimized}")
                with rasterio.open(optimized) as converted:
                    if (converted.profile.get("interleave") != "band" or
                            converted.count != src.count or
                            converted.width != src.width or converted.height != src.height or
                            converted.crs != src.crs or
                            not converted.transform.almost_equals(src.transform)):
                        raise ValueError("波段交错影像与原始影像不匹配")
                stack = optimized
        return stack, table
    script = CODE_ROOT / "scripts" / "download_tide_constrained.py"
    if not script.is_file():
        raise FileNotFoundError("范围下载需使用包含 scripts/download_tide_constrained.py 的完整项目目录")
    # 保存原始多边形，不把任意多边形退化成bbox。
    coordinates = region["geometry"]["coordinates"][0]
    command = [
        sys.executable, str(script), "--polygon", json.dumps(coordinates),
        "--bay-name", region["name"], "--output", str(root / "data"),
        "--start", args.start, "--end", args.end, "--scale", str(args.scale),
        "--cloud", str(args.cloud), "--cloud-probability", str(args.cloud_probability),
        "--mode", args.mode, "--project", args.project, "--transport", args.transport,
        "--direct-tile-grid", str(args.direct_tile_grid), "--download-only",
    ]
    for option in ("client_secrets", "credentials"):
        if getattr(args, option):
            command.extend(["--" + option.replace("_", "-"), str(Path(getattr(args, option)).resolve())])
    if args.force:
        command.append("--force")
    completed = subprocess.run(command, cwd=CODE_ROOT)
    if completed.returncode:
        raise RuntimeError(f"影像下载失败，退出码 {completed.returncode}")
    area = root / "data" / region["safe_name"]
    return area / f"{region['safe_name']}_MNDWI_stack.tif", area / "time_table.csv"


def _predict_fes(region, args, root, time_table, scene):
    """用独立 PyFES 环境预测；不将模型序列冒充验潮站观测。"""
    if region is None:
        if not args.fes_point:
            raise ValueError("--scene 使用 FES 时须提供 --fes-point 经度,纬度，或改用范围输入")
        import rasterio
        from rasterio.warp import transform_bounds

        with rasterio.open(scene) as raster:
            if raster.crs is None:
                raise ValueError("FES 模式需要带 CRS 的影像")
            bbox = list(transform_bounds(raster.crs, "EPSG:4326", *raster.bounds))
    else:
        bbox = region["bbox"]
    table = Path(time_table) if time_table else Path(args.scene) / "time_table.csv"
    if not table.is_file():
        raise FileNotFoundError(f"FES 需要真实成像时间表：{table}")
    output = root / "tide"
    command = [str(Path(args.fes_python).resolve()), str(CODE_ROOT / "scripts" / "predict_fes2022.py"),
               "--yaml", str(Path(args.fes_yaml).resolve()),
               "--time-table", str(table.resolve()),
               "--scene", str(Path(scene).resolve()),
               "--bbox", ",".join(map(str, bbox)), "--output", str(output)]
    if args.fes_point:
        command.extend(["--point", args.fes_point])
    if args.start and args.end:
        command.extend(["--start", args.start, "--end", args.end])
    completed = subprocess.run(command, cwd=CODE_ROOT, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"FES 预测失败：{completed.stderr.strip() or completed.stdout.strip()}")
    provenance = json.loads((output / "fes2022_provenance.json").read_text(encoding="utf-8"))
    return output / "fes2022_tide.csv", provenance


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.output).expanduser().resolve()
    try:
        config = _temporal_config(args)
        boundary_config = load_config(args.boundary_config)
        _validate(args, config)
        regions = None
        if args.coordinates:
            regions = load_regions(args.coordinates)
        elif args.bbox:
            regions = [region_from_bbox(args.bay_name, args.bbox)]
        elif args.polygon:
            regions = [region_from_polygon(args.bay_name, args.polygon)]
        if regions is not None and not regions:
            raise ValueError("范围列表为空")
        if args.fes_point and regions and len(regions) > 1:
            raise ValueError("批量范围不能共用单一 FES 采样点；请分湾运行或使用自动选点")
        if args.compare_reference and regions and len(regions) > 1:
            raise ValueError("批量范围不能共用单湾参考边界；请分湾运行参考比较")
        if args.process_record:
            write_json(root / "workflow_plan.json", {
                "version": "2.2.1", "options": vars(args),
                "regions": regions, "temporal_config": config,
                "boundary_config": boundary_config,
                "stages": (["station_selection"] if args.auto_noaa_station else []) +
                          (["tide"] if args.noaa_station or args.auto_noaa_station else []) +
                          (["download"] if regions else []) +
                          (["fes_tide"] if args.fes_yaml else []) +
                          ([] if args.input else ["temporal"]) +
                          ["boundary"] + (["comparison"] if args.compare_reference else []) +
                          (["report"] if args.report else []),
            })
        if args.dry_run:
            print("流程检查通过；未联网、未运行提取" +
                  (f"；计划：{root / 'workflow_plan.json'}" if args.process_record else ""))
            return 0
        records = []
        jobs = regions if regions else [None]
        for region in jobs:
            name = region["name"] if region else args.bay_name
            job_root = root / "bays" / region["safe_name"] if region else root
            preparation = {}
            stage = "station_selection" if args.auto_noaa_station else "tide" if args.noaa_station else "download"
            try:
                job_config = dict(config)
                tide = args.tide
                station_id = args.noaa_station
                if args.auto_noaa_station:
                    decision = choose_noaa_station(
                        region, args.start, args.end, job_root / "tide",
                        datum=args.datum, write_record=args.process_record,
                    )
                    station_id = decision["selected"]
                    preparation["station_selection"] = "REVIEW"
                    stage = "tide"
                if station_id:
                    # 每次校核本次站号/时段/基准，避免复用旧案例潮位元数据。
                    provenance = fetch_noaa_tide(
                        station_id, args.start, args.end, job_root / "tide",
                        datum=args.datum, force=True,
                    )
                    if args.auto_noaa_station:
                        expected_hours = (datetime.strptime(args.end, "%Y-%m-%d") -
                                          datetime.strptime(args.start, "%Y-%m-%d")).days * 24
                        if provenance["record_count"] < expected_hours * 0.8:
                            raise RuntimeError(
                                f"自动选站 {station_id} 全时段潮位覆盖不足80%："
                                f"{provenance['record_count']}/{expected_hours}小时"
                            )
                    tide = provenance["normalized_csv"]
                    job_config.update({
                        "official_mean_high_water_m": provenance["official_mhw_m_relative_to_datum"],
                        "official_mean_high_water_reference": provenance["official_mhw_source"],
                        "tide_vertical_datum": f"NOAA {station_id} {provenance['vertical_datum']} epoch {provenance.get('datum_epoch')}",
                    })
                    preparation["tide"] = "COMPLETED"
                stage = "download" if region else "input"
                source, table = (_download(region, args, job_root) if region else
                                 (args.input or args.scene, args.time_table))
                if region:
                    preparation["download"] = "COMPLETED"
                if args.fes_yaml:
                    stage = "fes_tide"
                    tide, fes = _predict_fes(region, args, job_root, table, source)
                    job_config.update({
                        "tide_series_source": "fes2022_model",
                        "tide_vertical_datum": fes["height_reference"],
                        "model_mean_high_water_m": fes["model_mhw_m"],
                        "model_mean_high_water_reference": "tide/fes2022_provenance.json",
                    })
                    preparation["fes_tide"] = "REVIEW"
                record = run_image_workflow(
                    source, job_root, input_kind="mndwi" if args.input else "temporal",
                    bay_name=name, time_table=table, tide_csv=tide,
                    temporal_config=job_config, boundary_config=boundary_config,
                    reference=args.reference if args.compare_reference else None,
                    preparation_stages=preparation,
                    process_record=args.process_record, report=args.report,
                    compare_reference=args.compare_reference,
                )
                if region:
                    write_regions(job_root / "下载范围.geojson", [region])
                if station_id:
                    record.setdefault("artifacts", {})["tide_provenance"] = "tide/noaa_tide_provenance.json"
                if args.fes_yaml:
                    record.setdefault("artifacts", {})["tide_provenance"] = "tide/fes2022_provenance.json"
                    record.setdefault("warnings", []).append(
                        "潮位及 MHW 来自 FES2022b 模型，未经目标海湾实测站校验；成果须复核"
                    )
                if args.auto_noaa_station and args.process_record:
                    record["artifacts"]["station_selection"] = "tide/auto_station_selection.json"
                if args.auto_noaa_station:
                    record.setdefault("warnings", []).append(
                        "站点自动选择基于空间距离、官方MHW与观测抽样；潮位能否代表目标海湾仍需复核"
                    )
                if args.process_record:
                    write_json(job_root / "workflow_result.json", record)
                if args.report:
                    _write_report(job_root, record)
            except Exception as error:
                record = {
                    "schema_version": "1.0", "workflow_version": "2.2.1", "bay_name": name,
                    "input_kind": "download" if region else "mndwi" if args.input else "temporal",
                    "input": str(args.input or args.scene or "范围下载"),
                    "status": "FAILED", "stages": {**preparation, stage: "FAILED"},
                    "artifacts": {"report": "流程报告.md"} if args.report else {}, "warnings": [],
                    "error": f"{type(error).__name__}: {error}",
                }
                if args.process_record:
                    write_json(job_root / "workflow_result.json", record)
                if args.report:
                    job_root.mkdir(parents=True, exist_ok=True)
                    _write_report(job_root, record)
            records.append({"bay_name": name, "status": record["status"],
                            "result": portable_path(job_root / "workflow_result.json", root) if args.process_record else None,
                            "error": record.get("error")})
            print(f"{name}：{record['status']}；成果目录：{job_root}")
        statuses = {r["status"] for r in records}
        status = "FAILED" if "FAILED" in statuses else "REVIEW" if "REVIEW" in statuses else "PASS"
        if args.process_record:
            write_json(root / "workflow_summary.json", {"status": status, "scenes": records})
        return workflow_exit_code(status)
    except Exception as error:
        print(f"流程未启动：{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
