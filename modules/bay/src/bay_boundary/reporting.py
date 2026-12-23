"""Basic geometry statistics and batch-review artifacts."""

from __future__ import annotations

import csv
import json
import math
import shutil
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping

import geopandas as gpd
from pyproj import Geod
from shapely.geometry import GeometryCollection, LineString, MultiLineString

from .io_utils import safe_name, write_json


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _line_parts(geometry: Any) -> Iterable[LineString]:
    if geometry is None or geometry.is_empty:
        return
    if isinstance(geometry, LineString):
        yield geometry
    elif isinstance(geometry, (MultiLineString, GeometryCollection)):
        for part in geometry.geoms:
            yield from _line_parts(part)


def _metric_total(path: str | Path | None, *, area: bool = False) -> float | None:
    if not path or not Path(path).is_file():
        return None
    frame = gpd.read_file(path)
    frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty]
    if frame.empty or frame.crs is None:
        return None
    metric_crs = frame.estimate_utm_crs()
    if metric_crs is None:
        return None
    metric = frame.to_crs(metric_crs)
    value = float(metric.geometry.area.sum() if area else metric.geometry.length.sum())
    return value / (1_000_000.0 if area else 1000.0)


def mouth_headland_points(path: str | Path | None) -> list[dict[str, float | str]]:
    """Return the two outermost formal-mouth endpoints in WGS84 coordinates."""

    if not path or not Path(path).is_file():
        return []
    frame = gpd.read_file(path)
    frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty]
    if frame.empty or frame.crs is None:
        return []
    geographic = frame.to_crs("EPSG:4326")
    endpoints: list[tuple[float, float]] = []
    for geometry in geographic.geometry:
        for line in _line_parts(geometry):
            coordinates = list(line.coords)
            if len(coordinates) >= 2:
                endpoints.extend(
                    [
                        (float(coordinates[0][0]), float(coordinates[0][1])),
                        (float(coordinates[-1][0]), float(coordinates[-1][1])),
                    ]
                )
    unique = list(dict.fromkeys(endpoints))
    if len(unique) < 2:
        return []
    geod = Geod(ellps="WGS84")
    left, right = max(
        combinations(unique, 2),
        key=lambda pair: abs(
            geod.inv(pair[0][0], pair[0][1], pair[1][0], pair[1][1])[2]
        ),
    )
    ordered = sorted((left, right), key=lambda point: (point[0], point[1]))
    return [
        {
            "point_role": f"湾口岬角点{index}",
            "longitude": round(point[0], 8),
            "latitude": round(point[1], 8),
        }
        for index, point in enumerate(ordered, start=1)
    ]


def enrich_basic_statistics(
    result: MutableMapping[str, Any],
    *,
    result_path: str | Path | None = None,
) -> dict[str, Any]:
    """Add consistently defined basic bay statistics and optionally persist them."""

    boundary = _finite(result.get("boundary_length_km"))
    mouth = _finite(result.get("mouth_length_km"))
    area = _finite(result.get("area_km2"))
    if boundary is None:
        boundary = _metric_total(result.get("boundary_path"))
    if mouth is None:
        mouth = _metric_total(result.get("mouth_line_path"))
    if not result.get("mouth_line_path"):
        # Island-chain results intentionally have no unique formal mouth.
        # A legacy numeric zero must not be mistaken for a measured mouth.
        mouth = None
    if area is None:
        area = _metric_total(result.get("water_polygon_path"), area=True)
    raw_metrics = dict(result.get("raw_metrics") or {})
    coast = _finite(result.get("coastline_length_km"))
    if coast is None:
        coast = _finite(raw_metrics.get("coast_length_km"))
    if coast is None and boundary is not None:
        coast = max(0.0, boundary - (mouth or 0.0))
    points = mouth_headland_points(result.get("mouth_line_path"))

    result["area_km2"] = area
    result["boundary_length_km"] = boundary
    result["mouth_length_km"] = mouth
    result["coastline_length_km"] = coast
    result["mouth_headland_points"] = points
    result["mouth_headland_point_count"] = len(points)
    statistics = {
        "schema_version": "1.0",
        "bay_name": result.get("bay_name"),
        "status": result.get("status"),
        "detected_bay_type": result.get("detected_bay_type"),
        "selected_algorithm": result.get("selected_algorithm"),
        "area_km2": area,
        "boundary_length_km": boundary,
        "mouth_length_km": mouth,
        "coastline_length_km": coast,
        "coastline_definition": "优先采用求解器实测湾内海岸线；旧结果缺失时以最终闭合边界总长减正式湾口线长度回退",
        "mouth_headland_points_crs": "EPSG:4326",
        "mouth_headland_points": points,
        "mouth_line_path": result.get("mouth_line_path"),
        "boundary_path": result.get("boundary_path"),
        "water_polygon_path": result.get("water_polygon_path"),
        "preview_path": result.get("preview_path"),
    }
    if result_path is not None:
        destination = Path(result_path).resolve().parent / "basic_statistics.json"
        write_json(destination, statistics)
        result["basic_statistics_path"] = str(destination)
        result["artifacts"] = {
            **dict(result.get("artifacts") or {}),
            "basic_statistics": str(destination),
        }
    return statistics


def flatten_statistics(result: Mapping[str, Any]) -> dict[str, Any]:
    points = list(result.get("mouth_headland_points") or [])
    first = points[0] if len(points) > 0 else {}
    second = points[1] if len(points) > 1 else {}
    return {
        "boundary_length_km": result.get("boundary_length_km"),
        "mouth_length_km": result.get("mouth_length_km"),
        "coastline_length_km": result.get("coastline_length_km"),
        "mouth_headland_1_longitude": first.get("longitude"),
        "mouth_headland_1_latitude": first.get("latitude"),
        "mouth_headland_2_longitude": second.get("longitude"),
        "mouth_headland_2_latitude": second.get("latitude"),
        "mouth_headland_point_count": len(points),
        "basic_statistics_path": result.get("basic_statistics_path"),
    }


def append_process_event(path: Path, event: str, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "event": event,
        **values,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def collect_problem(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    status = str(record.get("status") or "UNKNOWN").upper()
    common = {
        "scene_kind": record.get("scene_kind"),
        "bay_name": record.get("bay_name"),
        "status": status,
        "result_json": record.get("result_json"),
    }
    if status == "FAILED":
        problems.append({**common, "severity": "ERROR", "problem_type": "求解失败", "detail": record.get("error") or "结果状态为 FAILED"})
    elif status == "REVIEW":
        problems.append({**common, "severity": "WARNING", "problem_type": "需要复核", "detail": "统一 QA 或求解器要求人工复核"})
    if not record.get("preview_path") and status not in {"DEFERRED_SCOPE", "FAILED"}:
        problems.append({**common, "severity": "WARNING", "problem_type": "缺少预览图", "detail": "结果没有可集中归档的预览图"})
    if record.get("area_km2") is None and status not in {"DEFERRED_SCOPE", "FAILED"}:
        problems.append({**common, "severity": "WARNING", "problem_type": "缺少面积", "detail": "海湾面积未能计算"})
    if "headland" in str(record.get("selected_algorithm") or "").lower() and record.get("mouth_headland_point_count") != 2 and status != "FAILED":
        problems.append({**common, "severity": "WARNING", "problem_type": "湾口岬角点不完整", "detail": "岬角型结果未获得两个正式湾口外侧端点"})
    if record.get("error") and status != "FAILED":
        problems.append({**common, "severity": "WARNING", "problem_type": "运行异常", "detail": record.get("error")})
    return problems


def copy_preview(
    preview_path: str | Path | None,
    destination_root: Path,
    *,
    scene_kind: str,
    bay_name: str,
) -> str | None:
    if not preview_path or not Path(preview_path).is_file():
        return None
    destination_root.mkdir(parents=True, exist_ok=True)
    source = Path(preview_path)
    destination = destination_root / f"{safe_name(scene_kind)}__{safe_name(bay_name)}.png"
    if destination.resolve() != source.resolve():
        shutil.copy2(source, destination)
    return str(destination)


def write_batch_review_documents(
    output_root: Path,
    records: list[dict[str, Any]],
    problems: list[dict[str, Any]],
) -> dict[str, str]:
    statistics_csv = output_root / "海湾基础信息统计.csv"
    statistics_json = output_root / "海湾基础信息统计.json"
    stats_fields = [
        "scene_kind", "bay_name", "input_tif", "status", "detected_bay_type",
        "selected_algorithm", "qa_score", "area_km2", "boundary_length_km",
        "mouth_length_km", "coastline_length_km", "mouth_headland_1_longitude",
        "mouth_headland_1_latitude", "mouth_headland_2_longitude",
        "mouth_headland_2_latitude", "preview_path", "preview_archive_path",
        "result_json", "basic_statistics_path",
    ]
    with statistics_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    write_json(statistics_json, {"schema_version": "1.0", "records": records})

    problems_csv = output_root / "问题记录.csv"
    problem_fields = ["severity", "problem_type", "scene_kind", "bay_name", "status", "detail", "result_json"]
    with problems_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=problem_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(problems)
    problem_counts: dict[str, int] = {}
    for item in problems:
        key = str(item.get("problem_type") or "其他")
        problem_counts[key] = problem_counts.get(key, 0) + 1
    process_md = output_root / "运行过程与问题说明.md"
    lines = [
        "# 运行过程与问题说明",
        "",
        "## 统计口径",
        "",
        "- 面积：最终海湾水体面面积。",
        "- 湾口线长度：正式湾口线总长度；岛链型没有唯一湾口线时留空。",
        "- 海岸线长度：优先采用求解器实测湾内海岸线；旧结果缺失时以最终闭合边界总长减正式湾口线长度回退。",
        "- 湾口岬角点：正式湾口线全部线段端点中相距最远的一对，统一转换为 EPSG:4326。",
        "",
        "## 本轮问题汇总",
        "",
    ]
    if problem_counts:
        lines.extend(f"- {key}：{value}" for key, value in sorted(problem_counts.items()))
    else:
        lines.append("- 当前没有检测到问题。")
    lines.extend([
        "",
        "详细逐景问题见 `问题记录.csv`，逐事件过程见 `运行过程.jsonl`，全部预览图见 `全部海湾预览图/`。",
        "",
    ])
    process_md.write_text("\n".join(lines), encoding="utf-8")
    return {
        "statistics_csv": str(statistics_csv),
        "statistics_json": str(statistics_json),
        "problems_csv": str(problems_csv),
        "process_report": str(process_md),
    }


__all__ = [
    "append_process_event",
    "collect_problem",
    "copy_preview",
    "enrich_basic_statistics",
    "flatten_statistics",
    "mouth_headland_points",
    "write_batch_review_documents",
]
