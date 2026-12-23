from __future__ import annotations

import argparse
import json

from .multi_bay import run_multi_bay_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="名单驱动的特殊多海湾提取（不改变主程序单海湾行为）"
    )
    parser.add_argument("--manifest", required=True, help="特殊场景 JSON 名单")
    parser.add_argument("--output", required=True, help="多海湾结果根目录")
    parser.add_argument("--json", action="store_true", help="在终端打印完整 JSON")
    args = parser.parse_args(argv)
    result = run_multi_bay_manifest(args.manifest, args.output)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"场景数：{result['scene_count']}")
        print(f"通过 10 km² 门槛的海湾数：{result['accepted_bay_count']}")
        print(f"汇总：{result['summary_json']}")
    return 0


__all__ = ["main"]
