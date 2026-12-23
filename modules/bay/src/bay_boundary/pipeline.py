from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from .analyzer import analyze_scene, load_mndwi_scene
from .bay_types import LEGACY_SPECIAL_ROUTE_LABELS, PROTECTED_SOLVER_ROLES
from .config import load_config, merge_config
from .io_utils import json_ready, safe_name, write_json
from .models import ExtractionResult, RouteDecision
from .mouth_boundary import couple_headland_mouth_to_boundary
from .preview import create_preview
from .qa import evaluate_candidate, rank_candidates
from .reporting import enrich_basic_statistics
from .router import choose_route
from .solvers import solve_headland, solve_island_chain, solve_special_headland


def _result(value: ExtractionResult | Mapping[str, Any]) -> ExtractionResult:
    if isinstance(value, ExtractionResult):
        return value
    if isinstance(value, Mapping):
        return ExtractionResult.from_dict(value)
    raise TypeError(f"求解器返回类型不受支持：{type(value).__name__}")


def _resolve_detected_bay_type(
    route_type: str,
    solver_type: str,
    *,
    mode: str,
    run_dual: bool,
) -> str:
    """合并路由形态标签和求解器内部角色标签。

    复合湾口和独立测漏封堵是求解后才能确认的结构角色，应保留；
    其余单求解器自动结果使用路由器的规范形态标签，避免求解器内部
    ``narrow_connector_single_channel`` 再次把宽松湾颈冒充严格单狭水道。
    """
    if solver_type in PROTECTED_SOLVER_ROLES:
        return solver_type
    if mode == "auto" and not run_dual:
        return route_type or solver_type
    if mode != "auto":
        return route_type or solver_type
    return solver_type


def _manual_decision(
    automatic: RouteDecision,
    family: str,
) -> RouteDecision:
    label = "岬角/主通道" if family == "headland_channel" else "岛链"
    return RouteDecision(
        detected_bay_type=automatic.detected_bay_type,
        selected_algorithm=family,
        route_confidence=1.0,
        route_reasons=[
            *automatic.route_reasons,
            f"调用方使用 --mode 显式指定{label}求解器",
        ],
        candidate_scores=dict(automatic.candidate_scores),
        run_dual=False,
        deferred=False,
        warnings=list(automatic.warnings),
        router_version=automatic.router_version,
        proposed_solver=family,
        review_required=False,
        confidence_label="manual",
    )


def _fallback_is_allowed(
    primary_family: str,
    alternate_family: str,
    automatic: RouteDecision,
) -> bool:
    """Keep a failed solver from changing the scene's physical route class.

    An island-chain run is not a generic fallback for a failed headland run.
    It is valid only when the automatic router itself established an island
    control chain.  Ambiguous scenes already run both families up front, so
    this guard does not remove their dual-solver comparison.
    """
    if alternate_family != "island_chain":
        return True
    return bool(
        automatic.detected_bay_type == "island_chain"
        or automatic.selected_algorithm == "island_chain"
    )


def _run_solver(
    family: str,
    *,
    input_tif: Path,
    candidate_root: Path,
    bay_name: str,
    config: dict[str, Any],
    decision: RouteDecision,
) -> ExtractionResult:
    route_context = {
        "route_confidence": decision.route_confidence,
        "route_reasons": decision.route_reasons,
        "candidate_scores": decision.candidate_scores,
    }
    if family == "headland_channel":
        legacy_settings = dict(config.get("legacy_special_headland", {}))
        use_legacy_special = bool(
            legacy_settings.get("force", False)
            or decision.detected_bay_type in LEGACY_SPECIAL_ROUTE_LABELS
        )
        solver_config = {
            **(
                legacy_settings
                if use_legacy_special
                else dict(config.get("headland", {}))
            ),
            **route_context,
            "detected_bay_type": decision.detected_bay_type,
        }
        solver = solve_special_headland if use_legacy_special else solve_headland
        return _result(
            solver(
                input_tif,
                candidate_root,
                bay_name,
                solver_config,
            )
        )
    if family == "island_chain":
        solver_config = {
            **config.get("island_chain", {}),
            **route_context,
        }
        return _result(
            solve_island_chain(
                input_tif,
                candidate_root,
                bay_name,
                solver_config,
            )
        )
    raise ValueError(f"未知求解器家族：{family}")


def _apply_mouth_boundary_coupling(
    candidate: ExtractionResult,
    *,
    family: str,
    input_tif: Path,
    candidate_root: Path,
    settings: Mapping[str, Any],
) -> ExtractionResult:
    if family != "headland_channel":
        return candidate
    try:
        return couple_headland_mouth_to_boundary(
            candidate,
            input_tif=input_tif,
            output_dir=candidate_root,
            config=settings.get("headland", {}),
        )
    except Exception as error:
        candidate.warnings.append(
            f"湾口线—最终边界协同反求失败，保留候选线并要求复核：{type(error).__name__}: {error}"
        )
        candidate.raw_metrics = {
            **candidate.raw_metrics,
            "mouth_boundary_coupling": {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            },
        }
        return candidate


def _apply_qa(
    result: ExtractionResult,
    report: Mapping[str, Any],
) -> None:
    result.qa_passed = bool(report.get("qa_passed", False))
    score = report.get("qa_score")
    result.qa_score = float(score) if score is not None else None
    for field_name in (
        "geometry_valid",
        "closed_boundary",
        "area_km2",
        "edge_touch_ratio",
        "mouth_water_ratio",
        "land_overlap_ratio",
    ):
        value = report.get(field_name)
        if value is not None:
            setattr(result, field_name, value)
    if report.get("water_coverage") is not None:
        result.water_fraction = float(report["water_coverage"])
    result.warnings = list(
        dict.fromkeys(
            [
                *result.warnings,
                *(str(item) for item in report.get("warnings", []) if item),
            ]
        )
    )
    result.errors = list(
        dict.fromkeys(
            [
                *result.errors,
                *(str(item) for item in report.get("errors", []) if item),
            ]
        )
    )
    result.raw_metrics = {
        **result.raw_metrics,
        "unified_qa": json_ready(dict(report)),
    }


def _normalise_final_status(result: ExtractionResult) -> str:
    solver_status = str(result.status or "").upper()
    if result.errors or solver_status.startswith(("FAILED", "FAIL", "ERROR")):
        return "FAILED"
    if result.qa_passed is False:
        return "REVIEW"
    if solver_status.startswith("PASS") or solver_status in {"成功", "SUCCESS"}:
        return "PASS"
    if solver_status.startswith("REVIEW") or solver_status in {
        "MULTI_CHANNEL_REQUIRED",
        "UNRESOLVED_MAIN_BAY",
    }:
        return "REVIEW"
    return "PASS" if result.qa_passed else "REVIEW"


def extract_bay_boundary(
    input_tif: str | Path,
    output_dir: str | Path,
    bay_name: str | None = None,
    *,
    mode: str = "auto",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """分析场景、自动选择求解器并输出统一海湾边界结果。

    Parameters
    ----------
    input_tif:
        单波段 MNDWI/NMDWI GeoTIFF。
    output_dir:
        本次运行目录。候选结果会隔离写入 ``candidates`` 子目录。
    bay_name:
        可读名称；不参与路由判断。
    mode:
        ``auto``、``headland``、``headland_special`` 或 ``island_chain``。
        ``headland`` 固定使用海岸线优先普通双岬角算法；
        ``headland_special`` 显式调用恢复的 v19 复合/狭水道专用内核。
    config:
        递归覆盖默认配置的字典。
    """
    started = time.time()
    source = Path(input_tif).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入 MNDWI 影像：{source}")
    if mode not in {"auto", "headland", "headland_special", "island_chain"}:
        raise ValueError(
            "mode 必须是 auto/headland/headland_special/island_chain，"
            f"收到：{mode}"
        )

    name = safe_name(bay_name or source.stem.replace("_MNDWI_100m", ""))
    run_root = Path(output_dir).expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    settings = merge_config(load_config(), config)
    if mode == "headland_special":
        settings["legacy_special_headland"]["force"] = True

    features = analyze_scene(source, settings.get("analysis", {}))
    if hasattr(features, "bay_name") and not getattr(features, "bay_name", ""):
        features.bay_name = name
    automatic = choose_route(features, settings.get("routing", {}))
    decision = (
        automatic
        if mode == "auto"
        else _manual_decision(
            automatic,
            (
                "headland_channel"
                if mode in {"headland", "headland_special"}
                else "island_chain"
            ),
        )
    )

    route_path = None
    if settings.get("output", {}).get("write_route_report", True):
        route_path = write_json(
            run_root / "route.json",
            {
                "schema_version": "1.0",
                "bay_name": name,
                "input_tif": str(source),
                "mode": mode,
                "features": json_ready(features),
                "automatic_decision": json_ready(automatic),
                "effective_decision": json_ready(decision),
            },
        )

    selected_family = decision.selected_algorithm
    run_dual = bool(
        decision.run_dual
        or selected_family in {"dual", "uncertain", ""}
    )
    families = (
        ["headland_channel", "island_chain"]
        if run_dual
        else [selected_family]
    )

    candidates: list[ExtractionResult] = []
    qa_reports: dict[str, dict[str, Any]] = {}
    try:
        qa_scene = load_mndwi_scene(
            source,
            max_analysis_size=1800,
            edge_band_ratio=0.02,
        )
    except Exception:
        qa_scene = None
    for family in families:
        candidate_root = run_root / "candidates" / family
        try:
            candidate = _run_solver(
                family,
                input_tif=source,
                candidate_root=candidate_root,
                bay_name=name,
                config=settings,
                decision=decision,
            )
            candidate = _apply_mouth_boundary_coupling(
                candidate,
                family=family,
                input_tif=source,
                candidate_root=candidate_root,
                settings=settings,
            )
        except Exception as error:
            candidate = ExtractionResult(
                bay_name=name,
                input_tif=str(source),
                detected_bay_type=family,
                selected_algorithm=family,
                status="FAILED",
                output_dir=str(candidate_root),
                errors=[f"{type(error).__name__}: {error}"],
            )
        report = evaluate_candidate(
            candidate,
            input_tif=source,
            scene=qa_scene,
            algorithm=family,
            config=settings.get("qa", {}),
        )
        _apply_qa(candidate, report)
        candidates.append(candidate)
        qa_reports[family] = dict(report)
        write_json(
            candidate_root / "candidate_result.json",
            candidate.to_dict(),
        )

    fallback_attempted = False
    if len(candidates) == 1 and mode == "auto":
        first_status = str(candidates[0].status or "").upper()
        first_report = qa_reports.get(families[0], {})
        first_failed = bool(
            candidates[0].errors
            or first_status.startswith(("FAILED", "FAIL", "ERROR"))
            or str(first_report.get("status")) == "FAIL"
        )
        alternate = (
            "island_chain"
            if families[0] == "headland_channel"
            else "headland_channel"
        )
        if first_failed and _fallback_is_allowed(
            families[0],
            alternate,
            automatic,
        ):
            families.append(alternate)
            candidate_root = run_root / "candidates" / alternate
            try:
                alternate_candidate = _run_solver(
                    alternate,
                    input_tif=source,
                    candidate_root=candidate_root,
                    bay_name=name,
                    config=settings,
                    decision=decision,
                )
                alternate_candidate = _apply_mouth_boundary_coupling(
                    alternate_candidate,
                    family=alternate,
                    input_tif=source,
                    candidate_root=candidate_root,
                    settings=settings,
                )
            except Exception as error:
                alternate_candidate = ExtractionResult(
                    bay_name=name,
                    input_tif=str(source),
                    detected_bay_type=alternate,
                    selected_algorithm=alternate,
                    status="FAILED",
                    output_dir=str(candidate_root),
                    errors=[f"{type(error).__name__}: {error}"],
                )
            alternate_report = evaluate_candidate(
                alternate_candidate,
                input_tif=source,
                scene=qa_scene,
                algorithm=alternate,
                config=settings.get("qa", {}),
            )
            _apply_qa(alternate_candidate, alternate_report)
            candidates.append(alternate_candidate)
            qa_reports[alternate] = dict(alternate_report)
            write_json(
                candidate_root / "candidate_result.json",
                alternate_candidate.to_dict(),
            )
            run_dual = True
            fallback_attempted = True

    if len(candidates) == 1:
        selected = candidates[0]
    else:
        selected_value, ranked_reports = rank_candidates(
            candidates,
            input_tif=source,
            scene=qa_scene,
            config=settings.get("qa", {}),
        )
        selected = _result(selected_value)
        # Preserve any richer reports returned by the ranker.
        if isinstance(ranked_reports, Mapping):
            for key, value in ranked_reports.items():
                if isinstance(value, Mapping):
                    qa_reports[str(key)] = dict(value)

    solver_resolved_bay_type = selected.detected_bay_type
    selected.detected_bay_type = _resolve_detected_bay_type(
        automatic.detected_bay_type,
        selected.detected_bay_type,
        mode=mode,
        run_dual=run_dual,
    )

    dual_scores = []
    for family, candidate in zip(families, candidates):
        report = qa_reports.get(family, {})
        solver_status = str(candidate.status or "").upper()
        solver_pass = bool(
            solver_status.startswith("PASS")
            or solver_status in {"成功", "SUCCESS"}
        )
        if solver_pass and str(report.get("status")) == "PASS":
            dual_scores.append(float(report.get("qa_score", 0.0)))
    dual_scores.sort(reverse=True)
    dual_close = bool(
        run_dual
        and len(dual_scores) >= 2
        and dual_scores[0] - dual_scores[1]
        < float(settings.get("qa", {}).get("dual_winner_margin", 0.08))
    )

    selected.route_confidence = decision.route_confidence
    selected.route_reasons = list(decision.route_reasons)
    selected.candidate_scores = dict(decision.candidate_scores)
    selected.status = _normalise_final_status(selected)
    if mode == "auto" and decision.review_required and selected.status == "PASS":
        selected.status = "REVIEW"
        selected.warnings.append(
            "路由 v2 将该结构标记为需复核；内部 QA 通过不等于湾口或岛链覆盖已经独立确认"
        )
    selected.fallback_used = bool(
        selected.fallback_used or fallback_attempted
    )
    if fallback_attempted:
        selected.warnings.append(
            "首选求解器失败，已自动运行另一特征型求解器作为回退"
        )
    if dual_close and selected.status == "PASS":
        selected.status = "REVIEW"
        selected.warnings.append(
            "两个求解器的统一质检分差不足，保留最高分结果但要求复核"
        )
    selected.output_dir = str(run_root)
    selected.runtime_s = round(time.time() - started, 3)
    selected.warnings = list(
        dict.fromkeys([*decision.warnings, *selected.warnings])
    )
    if route_path is not None:
        selected.artifacts = {**selected.artifacts, "route_report": str(route_path)}
    selected.raw_metrics = {
        **selected.raw_metrics,
        "scene_features": json_ready(features),
        "qa_candidates": json_ready(qa_reports),
        "dual_run": run_dual,
        "fallback_attempted": fallback_attempted,
        "route_detected_bay_type": automatic.detected_bay_type,
        "router_version": automatic.router_version,
        "router_proposed_solver": automatic.proposed_solver,
        "router_review_required": automatic.review_required,
        "solver_resolved_bay_type": solver_resolved_bay_type,
    }

    if settings.get("output", {}).get("write_preview", True):
        preview_path = run_root / f"{name}_最终预览.png"
        coupling = selected.raw_metrics.get("mouth_boundary_coupling", {})
        trial_control = selected.artifacts.get("trial_mouth_control_line")
        if (
            coupling.get("status") == "applied"
            and trial_control
            and str(selected.control_line_path) == str(trial_control)
        ):
            control_label = "初始试切控制线（非正式湾口线）"
        elif "island_chain" in selected.selected_algorithm:
            control_label = "岛链控制线"
        else:
            control_label = "辅助水道截断线"
        try:
            create_preview(
                source,
                preview_path,
                boundary_path=selected.boundary_path,
                polygon_path=selected.water_polygon_path,
                mouth_line_path=selected.mouth_line_path,
                control_line_path=selected.control_line_path,
                control_label=control_label,
                title=f"{name}｜{selected.selected_algorithm}｜{selected.status}",
            )
            selected.preview_path = str(preview_path)
            selected.artifacts["preview"] = str(preview_path)
        except Exception as error:
            selected.warnings.append(
                f"统一预览图生成失败：{type(error).__name__}: {error}"
            )

    result_path = run_root / "result.json"
    enriched = selected.to_dict()
    enrich_basic_statistics(enriched, result_path=result_path)
    selected.area_km2 = enriched.get("area_km2")
    selected.boundary_length_km = enriched.get("boundary_length_km")
    selected.mouth_length_km = enriched.get("mouth_length_km")
    selected.coastline_length_km = enriched.get("coastline_length_km")
    selected.mouth_headland_points = list(
        enriched.get("mouth_headland_points") or []
    )
    selected.mouth_headland_point_count = int(
        enriched.get("mouth_headland_point_count") or 0
    )
    selected.basic_statistics_path = enriched.get("basic_statistics_path")
    selected.artifacts = dict(enriched.get("artifacts") or selected.artifacts)
    selected.artifacts["result_json"] = str(result_path)
    payload = selected.to_dict()
    payload["result_json"] = str(result_path)
    write_json(result_path, payload)
    return payload


__all__ = ["extract_bay_boundary"]
