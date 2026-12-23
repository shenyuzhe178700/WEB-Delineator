"""范围输入 → 逐景 Sentinel-2 下载 → 潮位约束合成 MNDWI。

默认弹出范围输入框；也支持坐标列表、bbox 和任意多边形。下载保留每景真实
UTC 时间及 B2/B3/B4/B5/B8/B11/B12/SCL/MNDWI，随后运行平均高潮状态
反演。只有 ``--download-only`` 会在逐景堆叠下载完成后停止。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "src"))

from bay_boundary.download_dialog import show_region_dialog
from bay_boundary.download_regions import (
    load_regions,
    region_from_bbox,
    region_from_polygon,
    write_regions,
)
from bay_boundary.temporal_cli import _load_config
from bay_boundary.temporal.pipeline import run_temporal_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--dialog", action="store_true", help="弹出范围输入框（默认）")
    inputs.add_argument("--coordinates", "--txt", dest="coordinates", help="CSV/TXT 坐标列表")
    inputs.add_argument("--bbox", help="最小经度,最小纬度,最大经度,最大纬度")
    inputs.add_argument("--polygon", help="[[经度,纬度],...] JSON 多边形顶点")
    parser.add_argument("--bay-name", default="自定义海湾")
    parser.add_argument("--bay", help="坐标列表中的海湾名称，精确匹配")
    parser.add_argument("--output", default=str(CODE_ROOT / "outputs" / "潮位约束数据"))
    parser.add_argument("--start", default="2021-05-20")
    parser.add_argument("--end", default="2026-05-20")
    parser.add_argument("--scale", type=int, default=20, help="逐期分析尺度，默认20米")
    parser.add_argument("--cloud", type=float, default=40.0, help="景级云量上限")
    parser.add_argument("--cloud-probability", type=float, default=60.0, help="像元云概率上限")
    parser.add_argument(
        "--mode", choices=("all-valid", "best", "coverage"), default="best",
        help="best 每月最低云量单景；coverage 同时刻相邻瓦片拼接并优先范围覆盖；all-valid 建议配合较短日期范围",
    )
    parser.add_argument("--tide", help="验潮站 CSV；潮间带分支不需要该参数")
    parser.add_argument("--intertidal-reference", help="权威潮间带范围 GeoTIFF；启用无验潮站近似MHW分支")
    parser.add_argument("--config", help="潮位与分类参数 JSON")
    parser.add_argument("--project", default=os.environ.get("EE_PROJECT", ""))
    parser.add_argument("--client-secrets", default=str(CODE_ROOT / "区域sentinel数据下载" / "client_secrets.json"))
    parser.add_argument("--credentials", default=str(CODE_ROOT / "区域sentinel数据下载" / "credentials.json"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--transport", choices=("drive-api", "drive", "direct"), default="drive-api",
        help="GEE成果传输方式；drive-api复用GEE凭证下载Drive导出，direct按期次瓦片直下",
    )
    parser.add_argument(
        "--direct-tile-grid", type=int, default=2,
        help="direct 传输的每方向瓦片数；大范围多波段下载可提高至 3 或 4",
    )
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _regions(args: argparse.Namespace) -> list[dict]:
    if args.coordinates:
        regions = load_regions(args.coordinates)
    elif args.bbox:
        regions = [region_from_bbox(args.bay_name, args.bbox)]
    elif args.polygon:
        regions = [region_from_polygon(args.bay_name, args.polygon)]
    else:
        region = show_region_dialog(
            name=args.bay_name,
            dry_run=args.dry_run,
            start=args.start,
            end=args.end,
            output=str(Path(args.output).resolve()),
        )
        if region is None:
            return []
        # 对话框当前返回 bbox；转换后形成闭合多边形。
        regions = [region_from_bbox(region["name"], region["bbox"])]
    if args.bay:
        regions = [item for item in regions if item["name"] == args.bay]
        if not regions:
            raise ValueError(f"列表中未找到区域：{args.bay}")
    return regions


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = Path(args.output).expanduser().resolve()
    try:
        start = datetime.strptime(args.start, "%Y-%m-%d")
        end = datetime.strptime(args.end, "%Y-%m-%d")
        if start >= end:
            raise ValueError("开始日期必须早于结束日期")
        if args.scale <= 0 or not 0 < args.cloud <= 100:
            raise ValueError("尺度须大于0，景级云量须在(0,100]内")
        if not 0 <= args.cloud_probability <= 100:
            raise ValueError("像元云概率须在[0,100]内")
        if args.direct_tile_grid < 1:
            raise ValueError("--direct-tile-grid 须为正整数")
        regions = _regions(args)
        if not regions:
            print("已取消范围输入，未启动下载。")
            return 0
        write_regions(output / "下载范围.geojson", regions)
        if args.dry_run:
            print(f"范围检查通过，未联网：{output / '下载范围.geojson'}")
            return 0

        import export_multitemporal as transport

        transport.PROJECT_ID = args.project
        transport.CLIENT_SECRET = str(Path(args.client_secrets).resolve())
        transport.CREDENTIAL_FILE = str(Path(args.credentials).resolve())
        if args.transport == "drive" and not Path(transport.CLIENT_SECRET).is_file():
            raise FileNotFoundError("找不到 Google OAuth 客户端文件，请设置 --client-secrets")
        export_args = SimpleNamespace(
            output=str(output), start=args.start, end=args.end, scale=args.scale,
            cloud=args.cloud, cloud_probability=args.cloud_probability,
            mode=args.mode, bands="all", force=args.force,
        )
        transport.init_gee()
        if args.transport == "direct":
            for region in regions:
                transport.direct_download_bay(
                    region, export_args, tile_grid=args.direct_tile_grid
                )
        elif args.transport == "drive-api":
            submitted = [
                info for region in regions
                if (info := transport.submit_bay(region, export_args)) is not None
            ]
            if submitted:
                session = transport.init_drive_api()
                for info in submitted:
                    transport.wait_task(info["task"], info["description"])
                    folder_id = transport.get_drive_folder_id_api(session, transport.DRIVE_FOLDER)
                    transport.collect_bay_api(info, session, folder_id, task_completed=True)
        else:
            submitted = [
                info for region in regions
                if (info := transport.submit_bay(region, export_args)) is not None
            ]
            if submitted:
                drive = transport.init_drive()
                folder_id = transport.get_or_create_drive_folder_id(drive, transport.DRIVE_FOLDER)
                for info in submitted:
                    transport.collect_bay(info, drive, folder_id)

        if args.download_only:
            print("逐景多光谱数据下载完成。")
            return 0

        config = _load_config(args.config)
        if args.intertidal_reference:
            config["temporal_mode"] = "intertidal_constrained"
            config["intertidal_reference_path"] = str(Path(args.intertidal_reference).resolve())
        results = []
        for region in regions:
            area_dir = output / region["safe_name"]
            stack = area_dir / f"{region['safe_name']}_MNDWI_stack.tif"
            table = area_dir / "time_table.csv"
            if not stack.is_file() or not table.is_file():
                raise FileNotFoundError(f"缺少逐景下载成果：{stack}")
            payload = run_temporal_pipeline(
                stack,
                config,
                area_dir / "潮位约束成果",
                time_table=table,
                tide_csv=args.tide,
                bay_name=region["name"],
            )
            results.append({
                "name": region["name"],
                "status": payload["status"],
                "tide_mndwi": payload["artifacts"]["tide_mndwi"],
                "result_json": payload["result_json"],
            })
        (output / "潮位约束处理汇总.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 1 if any(item["status"] == "FAILED" for item in results) else 0
    except Exception as error:
        print(f"潮位约束处理未完成：{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
