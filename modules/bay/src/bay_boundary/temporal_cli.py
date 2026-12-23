# -*- coding: utf-8 -*-
"""S1/S2 多时相水体提取与平均高潮线反演 —— 命令行入口。

用法示例：
    python -m bay_boundary.temporal_cli ^
        --scene "./数据\\某海湾_多时相" ^
        --time-table "./数据\\某海湾_time_table.csv" ^
        --tide "./数据\\验潮站.csv" ^
        --output "./结果\\某海湾_S1S2" ^
        --bay-name "某海湾"
    python -m bay_boundary.temporal_cli --scene "./数据\\某海湾_MNDWI_stack.tif" --time-table "./数据\\某海湾_time_table.csv" --output "./结果\\某海湾"

--scene 可为：
  1. 目录：内含 time_table.csv（file,datetime[,cloud_percent][,tide_level]）与各期 tif；
  2. 多时相堆叠 tif：band=时相，配合 --time-table（band,datetime）使用。
--tide 验潮站 CSV（datetime,tide）可选；缺省时用半日分潮近似并标记 REVIEW。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bay_boundary.temporal.io_utils import json_ready
from bay_boundary.temporal.pipeline import run_temporal_pipeline


def _load_config(path: str | Path | None) -> dict:
    default_path = Path(__file__).resolve().parent / "temporal" / "config" / "temporal_default.json"
    with default_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if path:
        with Path(path).expanduser().open("r", encoding="utf-8") as handle:
            config.update(json.load(handle))
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bay-boundary-temporal",
        description="专利实施例 S1/S2：多时相水体提取与平均高潮线近似反演",
    )
    parser.add_argument("--scene", required=True, help="多时相影像目录或堆叠 tif")
    parser.add_argument("--time-table", help="time_table.csv 路径（目录输入缺省取 scene/time_table.csv）")
    parser.add_argument("--tide", help="验潮站潮位 CSV（datetime,tide）")
    parser.add_argument("--output", required=True, help="结果输出目录")
    parser.add_argument("--bay-name", default="", help="海湾名称（仅用于命名）")
    parser.add_argument("--config", help="可选 JSON 配置覆盖")
    parser.add_argument("--json", action="store_true", help="终端输出完整 JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = _load_config(args.config)
    try:
        payload = run_temporal_pipeline(
            args.scene,
            config,
            args.output,
            time_table=args.time_table,
            tide_csv=args.tide,
            bay_name=args.bay_name,
        )
    except Exception as error:
        print(f"S1/S2 处理失败：{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(json_ready(payload), ensure_ascii=False, indent=2))
    else:
        print(f"状态：{payload.get('status')}")
        print(f"有效期次：{payload.get('scene_count_used')}/{payload.get('scene_count_total')}")
        print(f"基础水体面：{payload['artifacts']['base_water_surface']}")
        print(f"基础岸线：{payload['artifacts']['base_shoreline']}")
        print(f"MNDWI 形式（供主项目）：{payload['artifacts']['mndwi_form']}")
        for warning in payload.get("warnings", []):
            print(f"提示：{warning}")
    return 1 if payload.get("status") == "FAILED" else 0


if __name__ == "__main__":
    raise SystemExit(main())