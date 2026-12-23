"""与海湾名称、案例名单无关的影像到边界编排。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .case_study import compare_polygons
from .config import load_config, merge_config
from .io_utils import write_json
from .pipeline import extract_bay_boundary
from .temporal.pipeline import run_temporal_pipeline
from .temporal_cli import _load_config


def workflow_exit_code(status: str) -> int:
    """0=通过，1=失败，2=需要复核；供自动任务明确区分。"""
    return {"PASS": 0, "REVIEW": 2}.get(status, 1)


def portable_path(path: str | Path, root: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def run_image_workflow(
    source: str | Path,
    output: str | Path,
    *,
    input_kind: str = "mndwi",
    bay_name: str = "",
    time_table: str | Path | None = None,
    tide_csv: str | Path | None = None,
    temporal_config: dict | None = None,
    boundary_config: dict | None = None,
    reference: str | Path | None = None,
    preparation_stages: dict | None = None,
    process_record: bool = False,
    report: bool = False,
    compare_reference: bool = False,
) -> dict[str, Any]:
    """不复用历史 result.json；每次以本次输入、参数重新计算。"""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = Path(source).resolve()
    result: dict[str, Any] = {
        "schema_version": "1.0", "workflow_version": "2.2.1",
        "bay_name": bay_name or source.stem,
        "input_kind": input_kind, "input": portable_path(source, root),
        "status": "FAILED", "stages": dict(preparation_stages or {}), "artifacts": {}, "warnings": [],
    }
    stage = "input"
    try:
        if not source.exists():
            raise FileNotFoundError(f"输入不存在：{source}")
        if input_kind not in {"mndwi", "temporal"}:
            raise ValueError(f"未知输入类型：{input_kind}")
        temporal = None
        image = source
        if input_kind == "temporal":
            stage = "temporal"
            config = _load_config(None)
            config.update(temporal_config or {})
            if process_record:
                write_json(root / "temporal_config.json", config)
            temporal = run_temporal_pipeline(
                source, config, root / "temporal", time_table=time_table,
                tide_csv=tide_csv, bay_name=result["bay_name"],
            )
            result["stages"][stage] = temporal.get("status", "FAILED")
            result["warnings"].extend(temporal.get("warnings", []))
            result["artifacts"]["temporal_result"] = "temporal/result.json"
            if result["stages"][stage] == "FAILED":
                raise RuntimeError("时序处理失败，不启动下游边界提取")
            image = Path(temporal["artifacts"]["tide_mndwi"])
        if not image.is_file():
            raise FileNotFoundError(f"缺少合成影像：{image}")
        result["artifacts"]["mndwi"] = portable_path(image, root)

        stage = "boundary"
        config = load_config(None)
        if boundary_config:
            config = merge_config(config, boundary_config)
        config.setdefault("output", {})["write_route_report"] = process_record
        if process_record:
            write_json(root / "boundary_config.json", config)
        boundary = extract_bay_boundary(
            image, root / "boundary", bay_name=result["bay_name"],
            mode="auto", config=config,
        )
        result["stages"][stage] = boundary.get("status", "FAILED")
        result["warnings"].extend(boundary.get("warnings", []))
        result.update({
            "selected_algorithm": boundary.get("selected_algorithm"),
            "detected_bay_type": boundary.get("detected_bay_type"),
            "qa_passed": boundary.get("qa_passed"),
            "qa_score": boundary.get("qa_score"),
            "area_km2": boundary.get("area_km2"),
        })
        for key in ("boundary_path", "water_polygon_path", "mouth_line_path", "preview_path", "result_json"):
            if boundary.get(key):
                result["artifacts"][key] = portable_path(boundary[key], root)
        for key, name in (("route", "route.json"), ("statistics", "basic_statistics.json")):
            if (root / "boundary" / name).is_file():
                result["artifacts"][key] = f"boundary/{name}"
        if result["stages"][stage] == "FAILED":
            raise RuntimeError("边界提取未通过，详见 boundary/result.json")
        for key in ("boundary_path", "water_polygon_path"):
            if not boundary.get(key) or not Path(boundary[key]).is_file():
                raise RuntimeError(f"边界流程缺少必要成果：{key}")
        if compare_reference:
            if not reference:
                raise ValueError("独立参考对比已开启，但缺少参考矢量")
            stage = "comparison"
            result["comparison"] = compare_polygons(
                boundary["water_polygon_path"], reference, root / "comparison.json",
            )
            result["stages"][stage] = "COMPLETED"
            result["artifacts"]["comparison"] = "comparison.json"
            result["warnings"].append("独立参考指标仅供比较；未配置外部精度验收门槛")
        result["status"] = (
            "PASS" if all(s == "PASS" for s in result["stages"].values() if s != "COMPLETED")
            else "REVIEW"
        )
    except Exception as error:
        result["status"] = "FAILED"
        result["stages"][stage] = "FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
    result["warnings"] = list(dict.fromkeys(result["warnings"]))
    if report:
        result["artifacts"]["report"] = "流程报告.md"
        _write_report(root, result)
    if process_record:
        write_json(root / "workflow_result.json", result)
    return result


def _write_report(root: Path, result: dict) -> None:
    lines = [
        f"# {result['bay_name']}影像到边界流程报告", "",
        f"整体状态：`{result['status']}`。整体状态同时考虑上游时序质量和边界QA。",
        f"输入类型：`{result['input_kind']}`；输入：`{result['input']}`。",
        f"算法：`{result.get('selected_algorithm', '未完成')}`；面积：{result.get('area_km2')} km²。",
        f"边界QA：{result.get('qa_score')}；分阶段状态：`{result['stages']}`。", "",
        "## 成果", "",
    ]
    lines.extend(f"- [{key}]({path})" for key, path in result["artifacts"].items() if key != "report")
    preview = result["artifacts"].get("preview_path")
    if preview:
        lines.extend(["", f"![边界预览]({preview})"])
    if result.get("comparison"):
        lines.extend(["", "## 独立参考比较", "",
                      f"IoU：{result['comparison'].get('iou')}。详见 comparison.json；未设置精度通过门槛。"])
    else:
        lines.extend(["", "未提供独立参考边界，本报告不声明外部精度。"])
    lines.extend(["", "## 待复核与失败条件", "",
                  "上游或边界标记 REVIEW 时整体为 REVIEW；输入缺失、处理异常或必要边界成果缺失时为 FAILED。",
                  "已有合成影像模式只验证边界阶段，其潮位来源与合成质量由输入提供者负责。"])
    lines.extend(f"- {warning}" for warning in result["warnings"])
    if result.get("error"):
        lines.extend(["", f"失败原因：{result['error']}"])
    (root / "流程报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
