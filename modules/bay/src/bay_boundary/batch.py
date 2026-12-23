"""Project-level batch orchestration for regular and exceptional scenes."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping

from .extras.multi_bay import run_multi_bay_manifest
from .extras.island_multi_bay import run_island_multi_bay_manifest
from .io_utils import safe_name, write_json
from .pipeline import extract_bay_boundary
from .reporting import (
    append_process_event,
    collect_problem,
    copy_preview,
    enrich_basic_statistics,
    flatten_statistics,
    write_batch_review_documents,
)


def _load_manifest(path: Path | None) -> tuple[dict[str, Any], set[Path]]:
    if path is None:
        return {"scenes": []}, set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    special: set[Path] = set()
    for scene in payload.get("scenes", []):
        if not bool(scene.get("enabled", True)) or not scene.get("input_tif"):
            continue
        source = Path(str(scene["input_tif"])).expanduser()
        if not source.is_absolute():
            source = path.parent / source
        special.add(source.resolve())
    return payload, special


def _existing_result(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _force_manual_headland_review(
    result: Mapping[str, Any],
    result_path: Path,
) -> dict[str, Any]:
    """Persist the operational rule that a forced-headland result is not final."""

    value = dict(result)
    metrics = dict(value.get("raw_metrics") or {})
    original_status = str(
        metrics.get("pre_manual_review_status")
        or value.get("status", "UNKNOWN")
    ).upper()
    metrics.setdefault("pre_manual_review_status", original_status)
    metrics["manual_edit_required"] = True
    metrics["batch_route_override"] = "headland"
    value["raw_metrics"] = metrics
    warnings = list(value.get("warnings") or [])
    notice = "用户指定采用传统岬角控制；自动结果仅作初稿，必须人工修改与验收"
    if notice not in warnings:
        warnings.append(notice)
    value["warnings"] = warnings
    # A valid automatic draft is always held for manual review, but a solver
    # failure must remain FAILED because there is no geometry to edit.
    value["status"] = "FAILED" if original_status == "FAILED" else "REVIEW"
    value["manual_edit_required"] = True
    value["result_json"] = str(result_path)
    write_json(result_path, value)
    return value


def _current_special_summary(value: dict[str, Any] | None) -> dict[str, Any] | None:
    """Do not resume summaries created before the open-ocean shape gate."""

    if not value:
        return None
    if value.get("acceptance_policy_version") != "open_ocean_shape_gate_v1":
        return None
    scenes = value.get("scenes") or []
    if any(
        scene.get("acceptance_policy_version") != "open_ocean_shape_gate_v1"
        for scene in scenes
        if isinstance(scene, dict)
    ):
        return None
    return value


def _enrich_saved_result(
    result: Mapping[str, Any],
    result_path: Path,
) -> dict[str, Any]:
    value = dict(result)
    enrich_basic_statistics(value, result_path=result_path)
    value["result_json"] = str(result_path)
    write_json(result_path, value)
    return value


def _result_record(
    result: Mapping[str, Any],
    *,
    scene_kind: str,
    input_tif: str | Path,
    result_path: Path,
    resumed: bool,
) -> dict[str, Any]:
    return {
        "scene_kind": scene_kind,
        "bay_name": result.get("bay_name") or safe_name(Path(input_tif).stem),
        "input_tif": str(input_tif),
        "status": result.get("status", "UNKNOWN"),
        "solver_status": result.get("solver_status"),
        "detected_bay_type": result.get("detected_bay_type"),
        "selected_algorithm": result.get("selected_algorithm"),
        "qa_score": result.get("qa_score"),
        "area_km2": result.get("area_km2"),
        **flatten_statistics(result),
        "preview_path": result.get("preview_path"),
        "result_json": str(result_path),
        "resumed": resumed,
        "error": None,
    }


def _append_island_multi_bay_records(
    summary: Mapping[str, Any],
    records: list[dict[str, Any]],
    problems: list[dict[str, Any]],
    process_log: Path,
    preview_root: Path,
) -> None:
    """Append results from the independent island same-shore multi-bay solver."""
    for scene in summary.get("scenes", []):
        if not isinstance(scene, Mapping):
            continue
        for island in scene.get("islands", []):
            if not isinstance(island, Mapping):
                continue
            for item in island.get("bays", []):
                if not isinstance(item, Mapping):
                    continue
                result_path = Path(str(item.get("output_dir") or "")) / "result.json"
                saved = _existing_result(result_path)
                if saved is None:
                    continue
                record = _result_record(
                    _enrich_saved_result(saved, result_path),
                    scene_kind="island_same_shore_multi_bay",
                    input_tif=scene.get("input_tif") or saved.get("input_tif") or "",
                    result_path=result_path,
                    resumed=False,
                )
                record["preview_archive_path"] = copy_preview(
                    record.get("preview_path"), preview_root,
                    scene_kind="island_same_shore_multi_bay", bay_name=str(record.get("bay_name") or "special"),
                )
                records.append(record)
                problems.extend(collect_problem(record))
                append_process_event(process_log, "island_same_shore_multi_bay_completed", **record)


def _append_mainland_multi_bay_records(
    summary: Mapping[str, Any],
    records: list[dict[str, Any]],
    problems: list[dict[str, Any]],
    process_log: Path,
    preview_root: Path,
) -> None:
    """Append accepted results from the independent mainland multi-bay solver."""
    for scene in summary.get("scenes", []):
        if not isinstance(scene, Mapping):
            continue
        for item in scene.get("records", []):
            if not isinstance(item, Mapping) or not item.get("accepted"):
                continue
            result_path = Path(str(item.get("result_json") or ""))
            saved = _existing_result(result_path)
            if saved is None:
                continue
            record = _result_record(
                _enrich_saved_result(saved, result_path),
                scene_kind="mainland_traditional_multi_bay",
                input_tif=scene.get("input_tif") or saved.get("input_tif") or "",
                result_path=result_path,
                resumed=False,
            )
            record["preview_archive_path"] = copy_preview(
                record.get("preview_path"), preview_root,
                scene_kind="mainland_traditional_multi_bay", bay_name=str(record.get("bay_name") or "special"),
            )
            records.append(record)
            problems.extend(collect_problem(record))
            append_process_event(process_log, "mainland_traditional_multi_bay_completed", **record)


def run_project_batch(
    input_root: str | Path,
    output_root: str | Path,
    *,
    special_manifest: str | Path | None = None,
    island_multi_bay_manifest: str | Path | None = None,
    mainland_multi_bay_manifest: str | Path | None = None,
    manual_headland_manifest: str | Path | None = None,
    deferred_manifest: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    resume: bool = True,
    dry_run: bool = False,
    maximum_regular_scenes: int | None = None,
) -> dict[str, Any]:
    """Run regular, forced-headland, special multi-bay and deferred scenes."""

    started = time.time()
    source_root = Path(input_root).expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"输入数据目录不存在：{source_root}")
    target_root = Path(output_root).expanduser().resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    config = dict(config or {})
    special_solver_config = dict(config.get("special_multi_bay") or {})
    manifest_path = (
        Path(special_manifest).expanduser().resolve()
        if special_manifest is not None
        else None
    )
    _, special_paths = _load_manifest(manifest_path)
    island_manifest_value = island_multi_bay_manifest or (
        special_solver_config.get("island_manifest")
        if special_solver_config.get("enable_island_same_shore") else None
    )
    mainland_manifest_value = mainland_multi_bay_manifest or (
        special_solver_config.get("mainland_manifest")
        if special_solver_config.get("enable_mainland_traditional") else None
    )
    island_manifest_path = Path(island_manifest_value).expanduser().resolve() if island_manifest_value else None
    mainland_manifest_path = Path(mainland_manifest_value).expanduser().resolve() if mainland_manifest_value else None
    _, island_multi_bay_paths = _load_manifest(island_manifest_path)
    _, mainland_multi_bay_paths = _load_manifest(mainland_manifest_path)
    manual_manifest_path = (
        Path(manual_headland_manifest).expanduser().resolve()
        if manual_headland_manifest is not None
        else None
    )
    _, manual_headland_paths = _load_manifest(manual_manifest_path)
    deferred_manifest_path = (
        Path(deferred_manifest).expanduser().resolve()
        if deferred_manifest is not None
        else None
    )
    _, deferred_paths = _load_manifest(deferred_manifest_path)
    all_tifs = sorted(
        (item.resolve() for item in source_root.rglob("*.tif")),
        key=lambda item: str(item).lower(),
    )
    memberships = {
        "特殊多湾": special_paths,
        "岛屿同岸多湾": island_multi_bay_paths,
        "大陆传统多湾": mainland_multi_bay_paths,
        "人工岬角": manual_headland_paths,
        "范围外延期": deferred_paths,
    }
    overlaps: list[str] = []
    labels = list(memberships)
    for index, left in enumerate(labels):
        for right in labels[index + 1:]:
            for item in sorted(memberships[left] & memberships[right]):
                overlaps.append(f"{left}/{right}: {item}")
    if overlaps:
        raise ValueError(
            "同一影像不能同时属于多个批处理名单：" + ", ".join(overlaps)
        )
    regular_tifs = [
        item
        for item in all_tifs
        if item not in special_paths
        and item not in island_multi_bay_paths
        and item not in mainland_multi_bay_paths
        and item not in manual_headland_paths
        and item not in deferred_paths
    ]
    if maximum_regular_scenes is not None:
        regular_tifs = regular_tifs[: max(int(maximum_regular_scenes), 0)]

    if dry_run:
        payload = {
            "schema_version": "1.0",
            "workflow": "project_batch",
            "dry_run": True,
            "input_root": str(source_root),
            "output_root": str(target_root),
            "special_manifest": str(manifest_path) if manifest_path else None,
            "island_multi_bay_manifest": str(island_manifest_path) if island_manifest_path else None,
            "mainland_multi_bay_manifest": str(mainland_manifest_path) if mainland_manifest_path else None,
            "manual_headland_manifest": (
                str(manual_manifest_path) if manual_manifest_path else None
            ),
            "deferred_manifest": (
                str(deferred_manifest_path) if deferred_manifest_path else None
            ),
            "total_tif_count": len(all_tifs),
            "regular_scene_count": len(regular_tifs),
            "special_scene_count": len(special_paths),
            "island_multi_bay_scene_count": len(island_multi_bay_paths),
            "mainland_multi_bay_scene_count": len(mainland_multi_bay_paths),
            "manual_headland_scene_count": len(manual_headland_paths),
            "deferred_scene_count": len(deferred_paths),
            "missing_special_inputs": [
                str(item) for item in sorted(special_paths) if not item.is_file()
            ],
            "regular_inputs": [str(item) for item in regular_tifs],
            "special_inputs": [str(item) for item in sorted(special_paths)],
            "island_multi_bay_inputs": [str(item) for item in sorted(island_multi_bay_paths)],
            "mainland_multi_bay_inputs": [str(item) for item in sorted(mainland_multi_bay_paths)],
            "manual_headland_inputs": [
                str(item) for item in sorted(manual_headland_paths)
            ],
            "missing_manual_headland_inputs": [
                str(item)
                for item in sorted(manual_headland_paths)
                if not item.is_file()
            ],
            "deferred_inputs": [str(item) for item in sorted(deferred_paths)],
            "missing_deferred_inputs": [
                str(item) for item in sorted(deferred_paths) if not item.is_file()
            ],
        }
        path = write_json(target_root / "batch_dry_run.json", payload)
        payload["summary_json"] = str(path)
        write_json(path, payload)
        return payload

    records: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []
    process_log = target_root / "运行过程.jsonl"
    preview_root = target_root / "全部海湾预览图"
    append_process_event(
        process_log,
        "batch_started",
        total_tif_count=len(all_tifs),
        regular_scene_count=len(regular_tifs),
        manual_headland_scene_count=len(manual_headland_paths),
        special_scene_count=len(special_paths),
        island_multi_bay_scene_count=len(island_multi_bay_paths),
        mainland_multi_bay_scene_count=len(mainland_multi_bay_paths),
    )
    for source in sorted(deferred_paths):
        record = {
                "scene_kind": "deferred",
                "bay_name": safe_name(source.stem.replace("_MNDWI_100m", "")),
                "input_tif": str(source),
                "status": "DEFERRED_SCOPE",
                "resumed": False,
                "error": None,
            }
        records.append(record)
        append_process_event(process_log, "scene_deferred", **record)
    manual_root = target_root / "manual_headland"
    for source in sorted(manual_headland_paths):
        name = safe_name(source.stem.replace("_MNDWI_100m", ""))
        run_root = manual_root / name
        result_path = run_root / "result.json"
        existing = _existing_result(result_path) if resume else None
        append_process_event(process_log, "scene_started", scene_kind="manual_headland", bay_name=name, input_tif=str(source), resumed=existing is not None)
        try:
            result = existing or extract_bay_boundary(
                source,
                run_root,
                bay_name=name,
                mode="headland",
                config=dict(config or {}),
            )
            result = _force_manual_headland_review(result, result_path)
            result = _enrich_saved_result(result, result_path)
            solver_status = str(
                (result.get("raw_metrics") or {}).get(
                    "pre_manual_review_status", "UNKNOWN"
                )
            ).upper()
            record = _result_record(
                result,
                scene_kind="manual_headland",
                input_tif=source,
                result_path=result_path,
                resumed=existing is not None,
            )
            record["solver_status"] = solver_status
            record["manual_edit_required"] = True
        except Exception as exc:
            record = {
                    "scene_kind": "manual_headland",
                    "bay_name": name,
                    "input_tif": str(source),
                    "status": "FAILED",
                    "manual_edit_required": True,
                    "resumed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        record["preview_archive_path"] = copy_preview(record.get("preview_path"), preview_root, scene_kind="manual_headland", bay_name=str(record.get("bay_name") or name))
        records.append(record)
        found = collect_problem(record)
        problems.extend(found)
        append_process_event(process_log, "scene_completed", **record)
        for problem in found:
            append_process_event(process_log, "problem_detected", **problem)
    regular_root = target_root / "regular"
    for source in regular_tifs:
        name = safe_name(source.stem.replace("_MNDWI_100m", ""))
        run_root = regular_root / name
        result_path = run_root / "result.json"
        existing = _existing_result(result_path) if resume else None
        append_process_event(process_log, "scene_started", scene_kind="regular", bay_name=name, input_tif=str(source), resumed=existing is not None)
        try:
            result = existing or extract_bay_boundary(
                source,
                run_root,
                bay_name=name,
                mode="auto",
                config=dict(config or {}),
            )
            result = _enrich_saved_result(result, result_path)
            record = _result_record(
                result,
                scene_kind="regular",
                input_tif=source,
                result_path=result_path,
                resumed=existing is not None,
            )
        except Exception as exc:
            record = {
                    "scene_kind": "regular",
                    "bay_name": name,
                    "input_tif": str(source),
                    "status": "FAILED",
                    "resumed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        record["preview_archive_path"] = copy_preview(record.get("preview_path"), preview_root, scene_kind="regular", bay_name=str(record.get("bay_name") or name))
        records.append(record)
        found = collect_problem(record)
        problems.extend(found)
        append_process_event(process_log, "scene_completed", **record)
        for problem in found:
            append_process_event(process_log, "problem_detected", **problem)

    special_summary = None
    if manifest_path is not None and special_paths:
        saved = _current_special_summary(
            _existing_result(
                target_root / "special" / "multi_bay_manifest_summary.json"
            )
        ) if resume else None
        try:
            special_summary = saved or run_multi_bay_manifest(
                manifest_path,
                target_root / "special",
            )
        except Exception as exc:
            special_summary = {
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
                "accepted_bay_count": 0,
            }
        for scene in (special_summary or {}).get("scenes", []):
            if not isinstance(scene, Mapping):
                continue
            for item in scene.get("records", []):
                if not isinstance(item, Mapping) or not bool(item.get("accepted")):
                    continue
                result_path_value = item.get("result_json")
                if not result_path_value:
                    continue
                result_path = Path(str(result_path_value))
                saved_result = _existing_result(result_path)
                if saved_result is None:
                    continue
                try:
                    saved_result = _enrich_saved_result(saved_result, result_path)
                    record = _result_record(
                        saved_result,
                        scene_kind="special_multi_bay",
                        input_tif=scene.get("input_tif") or saved_result.get("input_tif") or "",
                        result_path=result_path,
                        resumed=saved is not None,
                    )
                except Exception as exc:
                    record = {
                        "scene_kind": "special_multi_bay",
                        "bay_name": item.get("bay_name"),
                        "input_tif": scene.get("input_tif"),
                        "status": "FAILED",
                        "result_json": str(result_path),
                        "resumed": saved is not None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                record["preview_archive_path"] = copy_preview(
                    record.get("preview_path"),
                    preview_root,
                    scene_kind="special_multi_bay",
                    bay_name=str(record.get("bay_name") or item.get("bay_name") or "special"),
                )
                records.append(record)
                found = collect_problem(record)
                problems.extend(found)
                append_process_event(process_log, "special_bay_completed", **record)
                for problem in found:
                    append_process_event(process_log, "problem_detected", **problem)

    island_multi_bay_summary = None
    if island_manifest_path is not None and island_multi_bay_paths:
        try:
            island_multi_bay_summary = run_island_multi_bay_manifest(
                island_manifest_path,
                target_root / "island_same_shore_multi_bay",
            )
            _append_island_multi_bay_records(
                island_multi_bay_summary, records, problems, process_log, preview_root,
            )
        except Exception as exc:
            island_multi_bay_summary = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "accepted_bay_count": 0}

    mainland_multi_bay_summary = None
    if mainland_manifest_path is not None and mainland_multi_bay_paths:
        try:
            mainland_multi_bay_summary = run_multi_bay_manifest(
                mainland_manifest_path,
                target_root / "mainland_traditional_multi_bay",
            )
            _append_mainland_multi_bay_records(
                mainland_multi_bay_summary, records, problems, process_log, preview_root,
            )
        except Exception as exc:
            mainland_multi_bay_summary = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "accepted_bay_count": 0}

    documents = write_batch_review_documents(target_root, records, problems)
    append_process_event(
        process_log,
        "batch_completed",
        record_count=len(records),
        problem_count=len(problems),
        runtime_s=round(time.time() - started, 3),
    )

    payload = {
        "schema_version": "1.0",
        "workflow": "project_batch",
        "dry_run": False,
        "input_root": str(source_root),
        "output_root": str(target_root),
        "special_manifest": str(manifest_path) if manifest_path else None,
        "island_multi_bay_manifest": str(island_manifest_path) if island_manifest_path else None,
        "mainland_multi_bay_manifest": str(mainland_manifest_path) if mainland_manifest_path else None,
        "manual_headland_manifest": (
            str(manual_manifest_path) if manual_manifest_path else None
        ),
        "deferred_manifest": (
            str(deferred_manifest_path) if deferred_manifest_path else None
        ),
        "total_tif_count": len(all_tifs),
        "regular_scene_count": len(regular_tifs),
        "special_scene_count": len(special_paths),
        "island_multi_bay_scene_count": len(island_multi_bay_paths),
        "mainland_multi_bay_scene_count": len(mainland_multi_bay_paths),
        "manual_headland_scene_count": len(manual_headland_paths),
        "deferred_scene_count": len(deferred_paths),
        "regular_failed_count": sum(
            item["scene_kind"] == "regular" and item["status"] == "FAILED"
            for item in records
        ),
        "regular_pass_count": sum(
            item["scene_kind"] == "regular" and item["status"] == "PASS"
            for item in records
        ),
        "regular_review_count": sum(
            item["scene_kind"] == "regular" and item["status"] == "REVIEW"
            for item in records
        ),
        "manual_headland_failed_count": sum(
            item["scene_kind"] == "manual_headland" and item["status"] == "FAILED"
            for item in records
        ),
        "manual_headland_review_count": sum(
            item["scene_kind"] == "manual_headland" and item["status"] == "REVIEW"
            for item in records
        ),
        "manual_headland_solver_failed_count": sum(
            item["scene_kind"] == "manual_headland"
            and item.get("solver_status") == "FAILED"
            for item in records
        ),
        "special_accepted_bay_count": int(
            (special_summary or {}).get("accepted_bay_count", 0)
        ),
        "island_same_shore_multi_bay_accepted_count": int(
            (island_multi_bay_summary or {}).get("accepted_bay_count", 0)
        ),
        "mainland_traditional_multi_bay_accepted_count": int(
            (mainland_multi_bay_summary or {}).get("accepted_bay_count", 0)
        ),
        "runtime_s": round(time.time() - started, 3),
        "records": records,
        "problems": problems,
        "review_documents": documents,
        "preview_archive": str(preview_root),
        "process_log": str(process_log),
        "special_summary": special_summary,
        "island_same_shore_multi_bay_summary": island_multi_bay_summary,
        "mainland_traditional_multi_bay_summary": mainland_multi_bay_summary,
    }
    summary_json = write_json(target_root / "batch_summary.json", payload)
    summary_csv = target_root / "batch_summary.csv"
    fields = [
        "scene_kind", "bay_name", "input_tif", "status",
        "detected_bay_type", "selected_algorithm", "qa_score", "area_km2",
        "boundary_length_km", "mouth_length_km", "coastline_length_km",
        "mouth_headland_1_longitude", "mouth_headland_1_latitude",
        "mouth_headland_2_longitude", "mouth_headland_2_latitude",
        "solver_status", "manual_edit_required", "resumed", "error",
        "preview_path", "preview_archive_path", "basic_statistics_path", "result_json",
    ]
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    payload["summary_json"] = str(summary_json)
    payload["summary_csv"] = str(summary_csv)
    write_json(summary_json, payload)
    return payload


__all__ = ["run_project_batch"]
