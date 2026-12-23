"""Adapter for the Aug 8 island-chain kernel with promoted outer control.

The vendored script ``vendor/island_chain_pipeline.py`` derives from the
"岛链控制型" implementation: it is a linear two-phase procedure (外围限制线
生成 -> 外围约束面内最终海湾边界提取) whose top-level statements run the whole
pipeline, and whose CONFIG is driven by environment variables.  To honour the
project rule "importing a solver module must not execute anything", the adapter
compiles the vendored source once and re-executes it inside a fresh namespace
for each solver call, with CONFIG injected through the environment.

Output shapefiles and the QA/summary text files written under ``output_dir``
are then normalised into the shared :class:`ExtractionResult` contract, so the
automatic router and the unified QA keep working unchanged.

Public API:
    solve_island_chain(input_tif, output_dir, bay_name, config=None) -> ExtractionResult
"""

from __future__ import annotations

import csv
import json
import os
import re
import threading
import traceback
from pathlib import Path
from types import CodeType
from typing import Any, Mapping, Sequence

from bay_boundary.models import ExtractionResult

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
_VENDOR_SCRIPT = _VENDOR_DIR / "island_chain_pipeline.py"
_SOLVER_FAMILY = "island_chain"
_SOLVER_VERSION = "island_chain_v3"
_SOLVER_LOCK = threading.RLock()

# Pipeline config keys that map 1:1 to the vendored script's env CONFIG.
# Other keys (route metadata, qa thresholds, ...) are metadata and ignored.
_CONFIG_TO_ENV = {
    "min_island_area_km2": "ISLAND_MIN_AREA_KM2",
    "max_control_islands": "MAX_CONTROL_ISLANDS",
    "outer_control_mode": "OUTER_CONTROL_MODE",
}
# Keys that are part of the project contract but do not configure this solver.
_IGNORED_KEYS = {
    "min_pass_core_coverage",
    "constraint_alpha_factor",
    "route_confidence",
    "route_reasons",
    "candidate_scores",
    "detected_bay_type",
    "raise_on_error",
    "remove_estuary_channels",
}

_COMPILED_SOURCE: CodeType | None = None


def _safe_name(value: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value).strip())
    text = text.strip(" ._")
    return text or "bay"


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_string_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item is not None and item != ""]
    return [str(value)]


def _as_score_mapping(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    scores: dict[str, float] = {}
    for key, item in value.items():
        converted = _as_float(item)
        if converted is not None:
            scores[str(key)] = converted
    return scores


def _existing(path: str | Path | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    return str(candidate.resolve()) if candidate.exists() else None


def _env_overrides(
    source: Path,
    target_root: Path,
    bay_name: str,
    settings: Mapping[str, Any],
) -> tuple[dict[str, str], list[str]]:
    """Translate pipeline config into the vendored script's env CONFIG."""
    if bool(settings.get("remove_estuary_channels")):
        raise ValueError(
            "island_chain_v3 不单独处理河口专项切割；"
            "如需实验可经 solver_env 控制 vendor 脚本的 RIVER_MOUTH_* 开关"
        )

    env: dict[str, str] = {
        "BAY_NAME": bay_name,
        "INPUT_NMDWI_TIF": str(source.resolve()),
        "BASE_OUT_DIR": str(target_root.resolve()),
    }
    ignored: list[str] = []
    for key, value in (settings or {}).items():
        env_name = _CONFIG_TO_ENV.get(key)
        if env_name is not None:
            env[env_name] = str(value)
        elif key in _IGNORED_KEYS:
            continue
        elif key == "solver_env":
            if isinstance(value, Mapping):
                env.update({str(k): str(v) for k, v in value.items()})
            else:
                raise ValueError("solver_env 必须是字典")
        else:
            ignored.append(f"未知岛链配置项已忽略: {key}")
    return env, ignored


def _load_source() -> CodeType:
    """Compile the vendored script once; no side effects on import."""
    global _COMPILED_SOURCE
    if _COMPILED_SOURCE is None:
        if not _VENDOR_SCRIPT.is_file():
            raise FileNotFoundError(
                f"岛链求解器文件缺失：{_VENDOR_SCRIPT}"
            )
        _COMPILED_SOURCE = compile(
            _VENDOR_SCRIPT.read_text(encoding="utf-8"),
            str(_VENDOR_SCRIPT),
            "exec",
        )
    return _COMPILED_SOURCE


def _run_vendored(env: Mapping[str, str]) -> None:
    """Execute the vendored two-phase pipeline in a fresh namespace."""
    with _SOLVER_LOCK:
        previous = {key: os.environ.get(key) for key in env}
        try:
            os.environ.update(env)
            namespace = {
                "__name__": "_bay_boundary_vendor_island_chain_pipeline",
            }
            exec(_load_source(), namespace)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _summary_values(summary_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not summary_path.is_file():
        return values
    for line in summary_path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(": ")
        values[key.strip()] = value.strip()
    return values


def _qa_csv_rows(qa_path: Path) -> list[dict[str, str]]:
    if not qa_path.is_file():
        return []
    with qa_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            {str(k).strip(): str(v).strip() for k, v in row.items() if k}
            for row in reader
        ]


def _geometry_checks(
    boundary_path: str | None,
    polygon_path: str | None,
) -> tuple[bool | None, bool | None, list[str]]:
    """Inspect generated geometries without making geopandas a hard dependency."""
    warnings: list[str] = []
    try:
        import shapefile
        from shapely.geometry import shape
        from shapely.ops import unary_union
    except ImportError:
        return None, None, ["未安装几何检查依赖，跳过输出拓扑复核"]

    geometry_valid: bool | None = None
    closed_boundary: bool | None = None
    try:
        if boundary_path:
            boundary_geoms = [
                shape(item.__geo_interface__)
                for item in shapefile.Reader(boundary_path).shapes()
            ]
            geometry_valid = bool(
                boundary_geoms
                and all(not item.is_empty and item.is_valid for item in boundary_geoms)
            )
    except Exception as exc:
        warnings.append(f"主边界几何复核失败：{exc}")

    try:
        if polygon_path:
            polygon_geoms = [
                shape(item.__geo_interface__)
                for item in shapefile.Reader(polygon_path).shapes()
            ]
            merged = unary_union(polygon_geoms) if polygon_geoms else None
            closed_boundary = bool(
                merged is not None
                and not merged.is_empty
                and merged.is_valid
                and merged.geom_type in {"Polygon", "MultiPolygon"}
            )
            geometry_valid = (
                closed_boundary
                if geometry_valid is None
                else bool(geometry_valid and closed_boundary)
            )
    except Exception as exc:
        warnings.append(f"海湾水体面闭合性复核失败：{exc}")
    return geometry_valid, closed_boundary, warnings


def _normalise_success(
    source: Path,
    target_root: Path,
    bay_name: str,
    settings: Mapping[str, Any],
    env: Mapping[str, str],
    ignored: Sequence[str],
) -> ExtractionResult:
    outer_dir = target_root / "01_外围限制线"
    final_dir = target_root / "02_最终海湾边界"

    def local(suffix: str) -> str | None:
        return _existing(final_dir / f"{bay_name}{suffix}")

    def outer(suffix: str) -> str | None:
        return _existing(outer_dir / f"{bay_name}{suffix}")

    boundary = local("_最终闭合海湾边界.shp")
    polygon = local("_最终海湾边界_面.shp") or local("_最终海湾水体面.shp")
    control = outer("_外围限制线.shp")
    summary = _summary_values(final_dir / f"{bay_name}_统计与日志.txt")
    qa_rows = _qa_csv_rows(final_dir / f"{bay_name}_island_chain_universal_qa.csv")
    decision_path = outer_dir / f"{bay_name}_外围控制决策.json"
    outer_control_decision = (
        json.loads(decision_path.read_text(encoding="utf-8"))
        if decision_path.is_file() else None
    )

    geometry_valid, closed_boundary, geometry_warnings = _geometry_checks(
        boundary,
        polygon,
    )
    solver_status = str(summary.get("状态") or "成功")
    bad_statuses = {
        row.get("status", "ok")
        for row in qa_rows
        if str(row.get("status", "ok")) != "ok"
    }
    status = "REVIEW" if bad_statuses else "PASS"

    artifacts = {
        name: value
        for name, value in {
            "boundary": boundary,
            "water_polygon": polygon,
            "control_line": control,
            "final_boundary_lines": local("_最终海湾边界_线.shp"),
            "internal_coastline": local("_边界内全部水陆岸线.shp"),
            "constraint_polygon": local("_外围限制面_用于裁剪.shp"),
            "outer_key_points": outer("_外围关键点.shp"),
            "outer_control_decision": _existing(decision_path),
            "outer_connections": outer("_大陆岛链锚点连接线.shp"),
            "qa_report": _existing(final_dir / f"{bay_name}_island_chain_universal_qa.csv"),
            "summary": _existing(final_dir / f"{bay_name}_统计与日志.txt"),
            "debug_cut_lines": local("_诊断割线.shp"),
            "debug_islands": local("_识别大岛.shp"),
            "debug_big_island_inner_coast": local("_大岛内侧海岸线.shp"),
            "debug_structure": local("_人工结构候选.shp"),
            "debug_port_candidate": local("_港区候选陆域结构.shp"),
            "test9_water_polygon": local("_最终海湾水体面.shp"),
        }.items()
        if value is not None
    }

    warnings: list[str] = [
        "NO_EXPLICIT_MOUTH_LINE",
        "ESTUARY_PROCESSING_DISABLED",
        *geometry_warnings,
        *(str(item) for item in ignored if item),
    ]
    if status == "REVIEW":
        warnings.append("岛链求解器自检存在非 ok 指标，按 REVIEW 保守返回")
    if boundary is None:
        warnings.append("求解器执行完成，但未找到最终闭合海湾边界文件")

    summary_metrics = {
        str(key): value
        for key, value in summary.items()
        if value not in ("", None)
    }
    qa_metrics = {
        str(row.get("metric")): row.get("value")
        for row in qa_rows
        if row.get("metric")
    }
    return ExtractionResult(
        bay_name=bay_name,
        input_tif=str(source.resolve()),
        detected_bay_type=_SOLVER_FAMILY,
        selected_algorithm=_SOLVER_VERSION,
        route_confidence=float(settings.get("route_confidence", 0.0) or 0.0),
        route_reasons=_as_string_list(settings.get("route_reasons")),
        candidate_scores=_as_score_mapping(settings.get("candidate_scores")),
        status=status,
        solver_status=solver_status,
        method="outer_control_line_constrained_bay",
        output_dir=str(target_root.resolve()),
        boundary_path=boundary,
        water_polygon_path=polygon,
        mouth_line_path=None,
        control_line_path=control,
        preview_path=None,
        artifacts=artifacts,
        area_km2=_as_float(summary.get("海湾面积_km2")),
        boundary_length_km=_as_float(summary.get("最终边界总长度_km")),
        mouth_length_km=_as_float(summary.get("湾口线长度_km")),
        coastline_length_km=_as_float(summary.get("湾内海岸线长度_km")),
        island_count=_as_int(summary.get("识别大岛数量"), 0),
        auxiliary_channel_count=_as_int(summary.get("采用割线数量"), 0),
        geometry_valid=geometry_valid,
        closed_boundary=closed_boundary,
        fallback_used=False,
        runtime_s=_as_float(summary.get("运行时间_s")),
        warnings=list(dict.fromkeys(warnings)),
        raw_metrics={
            "solver_family": _SOLVER_FAMILY,
            "solver_version": _SOLVER_VERSION,
            "stage2_base": "aug08_20260808",
            "vendored_script": _VENDOR_SCRIPT.name,
            "env_overrides": dict(env),
            "summary": summary_metrics,
            "qa_rows": qa_rows,
            "nmdwi_threshold": summary.get("NMDWI阈值"),
            "best_score": summary.get("最佳评分"),
            "coast_length_km": summary.get("湾内海岸线长度_km"),
            "control_area_km2": summary.get("外围限制面面积_km2"),
            "outer_control_decision": outer_control_decision,
            "control_to_bay_area_ratio": summary.get("外围限制面面积比"),
            "output_layout": "01_外围限制线/02_最终海湾边界",
        },
        raw_result={
            "summary": summary_metrics,
            "qa_rows": qa_rows,
        },
    )


def _failure_result(
    source: Path,
    target_root: Path,
    bay_name: str,
    settings: Mapping[str, Any],
    exc: Exception,
) -> ExtractionResult:
    error_payload = {
        "bay_name": bay_name,
        "input_tif": str(source.resolve()),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }
    try:
        error_path = target_root / f"{_safe_name(bay_name)}_岛链控制型失败.json"
        error_path.write_text(
            json.dumps(error_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        error_path = None
    result = ExtractionResult(
        bay_name=bay_name,
        input_tif=str(source.resolve()),
        detected_bay_type=_SOLVER_FAMILY,
        selected_algorithm=_SOLVER_VERSION,
        route_confidence=float(settings.get("route_confidence", 0.0) or 0.0),
        route_reasons=_as_string_list(settings.get("route_reasons")),
        candidate_scores=_as_score_mapping(settings.get("candidate_scores")),
        status="FAILED",
        solver_status="异常",
        output_dir=str(target_root.resolve()),
        errors=[f"{type(exc).__name__}: {exc}"],
        raw_metrics={
            "solver_family": _SOLVER_FAMILY,
            "solver_version": _SOLVER_VERSION,
        },
    )
    if error_path is not None:
        result.artifacts["error_report"] = str(error_path.resolve())
    return result


def solve_island_chain(
    input_tif: str | Path,
    output_dir: str | Path,
    bay_name: str,
    config: Mapping[str, Any] | None = None,
) -> ExtractionResult:
    """提取岛链控制型海湾边界并归一化为统一结果契约。

    Parameters
    ----------
    input_tif:
        单波段 MNDWI/NMDWI GeoTIFF。有效像元值越大越偏向水体。
    output_dir:
        本候选求解器的独立输出目录；外围限制线写 ``01_外围限制线``，
        最终结果写 ``02_最终海湾边界``。
    bay_name:
        仅用于结果属性和输出文件名，不参与路由或几何判定。
    config:
        可选配置覆盖。``min_island_area_km2`` / ``max_control_islands`` 会
        映射到 vendor 脚本环境变量；``outer_control_mode`` 可设为 ``auto``
        （默认）、``legacy`` 或 ``paired_island_shores_east_v1``；
        ``solver_env`` 可透传任意 vendor 环境
        变量；其余项目级键（路由元数据、QA 阈值等）仅作为元数据忽略。
        ``remove_estuary_channels=True`` 会抛错：河口专项切割不在岛链求解器
        范围内。默认可预期失败会转换为 ``FAILED`` 结果；设置
        ``raise_on_error=True`` 时保留原始异常。

    Notes
    -----
    - 本函数无 ``input()``、窗口交互和人工选点。
    - 岛链结果没有唯一显式湾口线，``mouth_line_path`` 始终为 ``None``。
    """
    settings: Mapping[str, Any] = config or {}
    source = Path(input_tif).expanduser()
    target_root = Path(output_dir).expanduser()
    resolved_name = _safe_name(str(bay_name or source.stem).strip())
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入 MNDWI 影像：{source}")
    if not resolved_name:
        raise ValueError("海湾名称不能为空")
    target_root.mkdir(parents=True, exist_ok=True)

    try:
        env, ignored = _env_overrides(
            source, target_root, resolved_name, settings
        )
        _run_vendored(env)
        return _normalise_success(
            source, target_root, resolved_name, settings, env, ignored
        )
    except Exception as exc:
        if settings.get("raise_on_error"):
            raise
        return _failure_result(
            source, target_root, resolved_name, settings, exc
        )


__all__ = ["solve_island_chain"]
