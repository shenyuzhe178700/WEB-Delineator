from __future__ import annotations

import argparse
import json
from pathlib import Path

from .batch import run_project_batch
from .config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="完整项目批处理：常规单湾 + 名单特殊多湾")
    parser.add_argument("--input-root", required=True, help="水体指数 TIFF 根目录")
    parser.add_argument("--output", required=True, help="整批结果目录")
    parser.add_argument("--special-manifest", help="特殊多海湾 JSON 名单")
    parser.add_argument("--island-multi-bay-manifest", help="启用岛屿同岸凹入多湾专项的 JSON 名单")
    parser.add_argument("--mainland-multi-bay-manifest", help="启用大陆传统岬角多湾专项的 JSON 名单")
    parser.add_argument("--manual-headland-manifest", help="强制传统岬角且需人工修改的 JSON 名单")
    parser.add_argument("--deferred-manifest", help="用户明确指定的延期场景 JSON 名单")
    parser.add_argument("--config", help="主流程 JSON 配置")
    parser.add_argument("--no-resume", action="store_true", help="不复用已有 result.json")
    parser.add_argument("--dry-run", action="store_true", help="只核对任务清单，不运行求解器")
    parser.add_argument("--max-regular", type=int, help="仅运行前 N 个常规场景，用于冒烟测试")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = run_project_batch(
        args.input_root,
        args.output,
        special_manifest=args.special_manifest,
        island_multi_bay_manifest=args.island_multi_bay_manifest,
        mainland_multi_bay_manifest=args.mainland_multi_bay_manifest,
        manual_headland_manifest=args.manual_headland_manifest,
        deferred_manifest=args.deferred_manifest,
        config=load_config(args.config),
        resume=not args.no_resume,
        dry_run=args.dry_run,
        maximum_regular_scenes=args.max_regular,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"总 TIFF：{result['total_tif_count']}")
        print(f"常规场景：{result['regular_scene_count']}")
        print(f"特殊场景：{result['special_scene_count']}")
        print(f"岛屿多湾专项：{result['island_multi_bay_scene_count']}")
        print(f"大陆多湾专项：{result['mainland_multi_bay_scene_count']}")
        print(f"人工岬角：{result['manual_headland_scene_count']}")
        print(f"范围外延期：{result['deferred_scene_count']}")
        print(f"汇总：{result['summary_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
