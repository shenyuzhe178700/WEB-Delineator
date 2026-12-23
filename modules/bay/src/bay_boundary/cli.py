from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import analyze_scene
from .config import load_config
from .io_utils import json_ready
from .pipeline import extract_bay_boundary
from .router import choose_route


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bay-boundary",
        description="多个特征型求解器 + 自动路由器的海湾边界提取",
    )
    parser.add_argument("--input", required=True, help="合成 MNDWI 单波段 GeoTIFF（非多时相波段堆叠）")
    parser.add_argument("--bay-name", help="海湾名称；默认取输入文件名")
    parser.add_argument(
        "--output",
        help="本次结果输出根目录；仅 --analyze-only 时可省略",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "headland", "headland_special", "island_chain"),
        default="auto",
        help=(
            "auto 自动路由；headland 使用新普通双岬角算法；"
            "headland_special 强制使用复合/狭水道 v19；island_chain 使用岛链算法"
        ),
    )
    parser.add_argument("--config", help="可选 JSON 配置文件")
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="只做特征分析和路由判断，不运行求解器",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="不生成统一预览图",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="在终端输出完整 JSON；默认输出简要结果",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        print(f"错误：输入影像不存在：{input_path}", file=sys.stderr)
        return 2

    try:
        if not args.analyze_only and not args.output:
            print("错误：运行求解器时必须提供 --output", file=sys.stderr)
            return 2
        config = load_config(args.config)
        if args.no_preview:
            config["output"]["write_preview"] = False
        if args.analyze_only:
            features = analyze_scene(input_path, config.get("analysis", {}))
            decision = choose_route(features, config.get("routing", {}))
            payload = {
                "input_tif": str(input_path),
                "features": json_ready(features),
                "route": json_ready(decision),
            }
        else:
            payload = extract_bay_boundary(
                input_tif=input_path,
                output_dir=Path(args.output).expanduser().resolve(),
                bay_name=args.bay_name,
                mode=args.mode,
                config=config,
            )
            payload = json_ready(payload)
    except Exception as error:
        print(f"提取失败：{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    if args.json or args.analyze_only:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"状态：{payload.get('status', 'UNKNOWN')}")
        print(f"类型：{payload.get('detected_bay_type', 'unknown')}")
        print(f"求解器：{payload.get('selected_algorithm', 'none')}")
        print(f"结果：{payload.get('result_json', payload.get('output_dir', ''))}")
        if payload.get("preview_path"):
            print(f"预览：{payload['preview_path']}")
        for warning in payload.get("warnings", []):
            print(f"提示：{warning}")
    return 1 if payload.get("status") == "FAILED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
