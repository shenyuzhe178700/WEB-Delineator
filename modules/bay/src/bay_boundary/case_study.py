"""真实海湾案例的数据溯源、独立比较、图件与报告工具。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.lines import Line2D
from shapely.geometry import Point, shape
from shapely.ops import unary_union


NOAA_DATA_API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
NOAA_META_API = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations"


def _get_json(url: str, *, timeout: int = 60) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "BayBoundaryCaseStudy/2.2.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _date_chunks(start: datetime, end: datetime, days: int = 350) -> Iterable[tuple[datetime, datetime]]:
    cursor = start
    while cursor < end:
        chunk_end = min(end, cursor + timedelta(days=days))
        yield cursor, chunk_end
        cursor = chunk_end


def normalize_noaa_hourly(payloads: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """把 NOAA ``t``/``v`` 小时值转换为项目的 ``datetime``/``tide`` 契约。"""
    records: dict[str, dict[str, Any]] = {}
    for payload in payloads:
        if payload.get("error"):
            raise ValueError(str(payload["error"]))
        for item in payload.get("data", []):
            moment = str(item.get("t") or "").strip()
            value = str(item.get("v") or "").strip()
            if not moment or not value:
                continue
            try:
                tide = float(value)
                parsed = datetime.strptime(moment, "%Y-%m-%d %H:%M")
            except ValueError:
                continue
            if math.isfinite(tide):
                iso = parsed.strftime("%Y-%m-%dT%H:%M:%S")
                records[iso] = {
                    "datetime": iso,
                    "tide": tide,
                    "sigma": item.get("s"),
                    "flags": item.get("f"),
                }
    return [records[key] for key in sorted(records)]


def fetch_noaa_tide(
    station: str,
    start_date: str,
    end_date: str,
    output_dir: str | Path,
    *,
    datum: str = "MLLW",
    force: bool = False,
) -> dict[str, Any]:
    """下载 NOAA 已核验小时潮位、站点元数据和正式潮位基准。"""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    normalized_path = root / "noaa_hourly_normalized.csv"
    provenance_path = root / "noaa_tide_provenance.json"
    if normalized_path.is_file() and provenance_path.is_file() and not force:
        return json.loads(provenance_path.read_text(encoding="utf-8"))

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    payloads: list[dict[str, Any]] = []
    urls: list[str] = []
    for chunk_start, chunk_end in _date_chunks(start, end):
        params = {
            "begin_date": chunk_start.strftime("%Y%m%d"),
            "end_date": (chunk_end - timedelta(days=1)).strftime("%Y%m%d"),
            "station": station,
            "product": "hourly_height",
            "datum": datum,
            "time_zone": "gmt",
            "units": "metric",
            "application": "BayBoundaryCaseStudy",
            "format": "json",
        }
        url = NOAA_DATA_API + "?" + urllib.parse.urlencode(params)
        urls.append(url)
        payloads.append(_get_json(url))
    records = normalize_noaa_hourly(payloads)
    if not records:
        raise RuntimeError("NOAA 未返回有效小时潮位记录")

    datum_url = f"{NOAA_META_API}/{station}/datums.json?units=metric"
    station_url = f"{NOAA_META_API}/{station}.json"
    datum_payload = _get_json(datum_url)
    station_payload = _get_json(station_url)
    datum_values = {
        str(item["name"]).upper(): float(item["value"])
        for item in datum_payload.get("datums", [])
        if item.get("name") and item.get("value") is not None
    }
    if "MHW" not in datum_values or datum.upper() not in datum_values:
        raise RuntimeError(f"NOAA 基准表缺少 MHW 或 {datum}")
    official_mhw = datum_values["MHW"] - datum_values[datum.upper()]

    raw_path = _write_json(root / "noaa_hourly_raw.json", payloads)
    _write_json(root / "noaa_datums_raw.json", datum_payload)
    _write_json(root / "noaa_station_raw.json", station_payload)
    with normalized_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["datetime", "tide", "sigma", "flags"])
        writer.writeheader()
        writer.writerows(records)

    provenance = {
        "provider": "NOAA CO-OPS",
        "station_id": station,
        "station_name": station_payload.get("stations", [{}])[0].get("name", ""),
        "start_date": start_date,
        "end_date_exclusive": end_date,
        "record_count": len(records),
        "time_reference": "UTC",
        "units": "m",
        "vertical_datum": datum.upper(),
        "datum_epoch": datum_payload.get("epoch"),
        "official_mhw_m_relative_to_datum": round(official_mhw, 6),
        "official_mhw_source": datum_url,
        "data_urls": urls,
        "station_metadata_url": station_url,
        "normalized_csv": str(normalized_path),
        "raw_json": str(raw_path),
        "normalized_csv_sha256": sha256_file(normalized_path),
        "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    _write_json(provenance_path, provenance)
    return provenance


def fetch_arcgis_reference(
    service_url: str,
    where: str,
    output_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """下载公开 ArcGIS FeatureServer 图层为 WGS84 GeoJSON。"""
    target = Path(output_path).resolve()
    params = {
        "where": where,
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "geojson",
    }
    url = service_url.rstrip("/") + "/query?" + urllib.parse.urlencode(params)
    if not target.is_file() or force:
        payload = _get_json(url)
        if not payload.get("features"):
            raise RuntimeError("独立参考服务未返回要素")
        _write_json(target, payload)
    payload = json.loads(target.read_text(encoding="utf-8"))
    return {
        "provider": "SANDAG/SanGIS",
        "query_url": url,
        "feature_count": len(payload.get("features", [])),
        "reference_path": str(target),
        "sha256": sha256_file(target),
        "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _union_geometry(path: str | Path):
    frame = gpd.read_file(path)
    frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty]
    if frame.empty or frame.crs is None:
        raise ValueError(f"矢量文件为空或无坐标系：{path}")
    return frame, unary_union([geom.buffer(0) for geom in frame.geometry])


def _sample_boundary(boundary, spacing: float, cap: int = 100_000) -> list[Point]:
    parts = list(boundary.geoms) if hasattr(boundary, "geoms") else [boundary]
    total = sum(float(part.length) for part in parts)
    effective = max(float(spacing), total / max(1, cap))
    points: list[Point] = []
    for part in parts:
        count = max(1, int(math.ceil(part.length / effective)))
        points.extend(part.interpolate(min(i * effective, part.length)) for i in range(count + 1))
    return points


def compare_polygons(
    extracted_path: str | Path,
    reference_path: str | Path,
    output_path: str | Path,
    *,
    sample_spacing_m: float = 20.0,
) -> dict[str, Any]:
    """计算面积、IoU及双向边界距离。"""
    extracted_frame, _ = _union_geometry(extracted_path)
    reference_frame, _ = _union_geometry(reference_path)
    reference_wgs = reference_frame.to_crs("EPSG:4326")
    metric_crs = reference_wgs.estimate_utm_crs()
    if metric_crs is None:
        raise RuntimeError("无法为独立参考估计米制坐标系")
    extracted = unary_union([g.buffer(0) for g in extracted_frame.to_crs(metric_crs).geometry])
    reference = unary_union([g.buffer(0) for g in reference_frame.to_crs(metric_crs).geometry])
    intersection = extracted.intersection(reference).area
    union = extracted.union(reference).area
    extracted_area = extracted.area / 1_000_000.0
    reference_area = reference.area / 1_000_000.0
    ext_points = _sample_boundary(extracted.boundary, sample_spacing_m)
    ref_points = _sample_boundary(reference.boundary, sample_spacing_m)
    ext_to_ref = np.asarray([reference.boundary.distance(point) for point in ext_points])
    ref_to_ext = np.asarray([extracted.boundary.distance(point) for point in ref_points])
    symmetric = np.concatenate([ext_to_ref, ref_to_ext])
    payload = {
        "schema_version": "1.0",
        "metric_crs": str(metric_crs),
        "extracted_area_km2": round(extracted_area, 6),
        "reference_area_km2": round(reference_area, 6),
        "signed_area_error_km2": round(extracted_area - reference_area, 6),
        "absolute_area_error_km2": round(abs(extracted_area - reference_area), 6),
        "absolute_area_error_percent": round(abs(extracted_area - reference_area) / reference_area * 100.0, 4),
        "intersection_km2": round(intersection / 1_000_000.0, 6),
        "union_km2": round(union / 1_000_000.0, 6),
        "iou": round(intersection / union if union else 0.0, 6),
        "area_precision": round(intersection / extracted.area if extracted.area else 0.0, 6),
        "area_recall": round(intersection / reference.area if reference.area else 0.0, 6),
        "boundary_sample_spacing_m": sample_spacing_m,
        "boundary_sample_count": int(symmetric.size),
        "boundary_distance_median_m": round(float(np.percentile(symmetric, 50)), 3),
        "boundary_distance_p95_m": round(float(np.percentile(symmetric, 95)), 3),
        "boundary_distance_hausdorff_sampled_m": round(float(np.max(symmetric)), 3),
        "directional_distance": {
            "extracted_to_reference_mean_m": round(float(ext_to_ref.mean()), 3),
            "reference_to_extracted_mean_m": round(float(ref_to_ext.mean()), 3),
        },
        "extracted_path": str(Path(extracted_path).resolve()),
        "reference_path": str(Path(reference_path).resolve()),
    }
    _write_json(Path(output_path).resolve(), payload)
    return payload


def create_case_figure(
    raster_path: str | Path,
    extracted_path: str | Path,
    reference_path: str | Path,
    comparison: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str,
) -> str:
    """绘制潮位约束指数底图、提取边界与独立参考叠加图。"""
    with rasterio.open(raster_path) as src:
        values = src.read(1, masked=True)
        bounds = src.bounds
        crs = src.crs
    extracted = gpd.read_file(extracted_path).to_crs(crs)
    reference = gpd.read_file(reference_path).to_crs(crs)
    fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
    finite = values.compressed()
    vmin, vmax = (np.percentile(finite, [2, 98]) if finite.size else (-1, 1))
    ax.imshow(
        values,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
        cmap="BrBG",
        vmin=vmin,
        vmax=vmax,
    )
    reference.boundary.plot(ax=ax, color="#1f5b99", linewidth=1.8, linestyle="--", zorder=3)
    extracted.boundary.plot(ax=ax, color="#d97706", linewidth=1.8, zorder=4)
    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(color="#d1d5db", linewidth=0.5, alpha=0.65)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#d97706", lw=2, label="Extracted boundary"),
            Line2D([0], [0], color="#1f5b99", lw=2, ls="--", label="Independent reference"),
        ],
        loc="upper right",
        frameon=True,
    )
    metrics = (
        f"Extracted area: {comparison['extracted_area_km2']:.2f} km²\n"
        f"Reference area: {comparison['reference_area_km2']:.2f} km²\n"
        f"IoU: {comparison['iou']:.3f}\n"
        f"Boundary P95: {comparison['boundary_distance_p95_m']:.0f} m"
    )
    ax.text(
        0.02, 0.02, metrics, transform=ax.transAxes, va="bottom", ha="left",
        fontsize=10, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "#9ca3af"},
    )
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, facecolor="white")
    plt.close(fig)
    return str(target)


def write_case_report(
    case: Mapping[str, Any],
    tide: Mapping[str, Any],
    temporal: Mapping[str, Any],
    extraction: Mapping[str, Any],
    comparison: Mapping[str, Any] | None,
    reference: Mapping[str, Any] | None,
    figure_path: str | Path | None,
    output_path: str | Path,
) -> str:
    """生成面向复核的真实案例 Markdown 报告。"""
    periods = temporal.get("periods", [])
    status = str(extraction.get("status", "UNKNOWN"))
    figure_rel = None
    if figure_path:
        figure_abs = Path(figure_path).resolve()
        report_parent = Path(output_path).resolve().parent
        try:
            figure_rel = figure_abs.relative_to(report_parent).as_posix()
        except ValueError:
            figure_rel = str(figure_abs)
    if comparison:
        conclusion = (
            f"提取面积 **{comparison['extracted_area_km2']:.3f} km²**，独立参考面积 "
            f"**{comparison['reference_area_km2']:.3f} km²**，IoU为 **{comparison['iou']:.3f}**，"
            f"双向边界距离P95为 **{comparison['boundary_distance_p95_m']:.1f} m**。"
        )
        comparison_lines = [
            f"- 面积误差：{comparison['signed_area_error_km2']:.3f} km²，绝对相对误差 {comparison['absolute_area_error_percent']:.2f}%。",
            f"- IoU：{comparison['iou']:.4f}；面积精确率：{comparison['area_precision']:.4f}；面积召回率：{comparison['area_recall']:.4f}。",
            f"- 双向边界距离：中位数 {comparison['boundary_distance_median_m']:.1f} m，P95 {comparison['boundary_distance_p95_m']:.1f} m，采样Hausdorff {comparison['boundary_distance_hausdorff_sampled_m']:.1f} m。",
            f"- 独立参考查询：{reference['query_url']}。参考仅作辅助验证，不视为法定MHW真值。",
        ]
    else:
        conclusion = f"提取面积 **{float(extraction.get('area_km2') or 0):.3f} km²**；本案例未配置独立边界参考。"
        comparison_lines = ["- 未配置独立边界参考；面积、边界长度和QA指标按程序原始结果报告。"]
    lines = [
        f"# {case['display_name']}真实案例报告",
        "",
        "## 技术结论",
        "",
        f"本案例使用真实 Sentinel-2 逐景影像和 NOAA 已核验潮位运行完整流程。最终内部QA为 **{status}**，{conclusion}",
        "",
        "## 范围、日期和输入影像",
        "",
        f"- 范围（WGS84 bbox）：`{case['bbox']}`。",
        f"- 日期：{case['start_date']} 至 {case['end_date']}（结束日期不含）。",
        f"- Sentinel-2 数据集：`COPERNICUS/S2_SR_HARMONIZED`。",
        f"- 逐景输入：共 {temporal.get('scene_count_total')} 期，实际使用 {temporal.get('scene_count_used')} 期。",
        f"- 成像时间：{', '.join(str(item.get('datetime')) for item in periods)}。",
        "",
        "## 潮位来源和正式基准",
        "",
        f"- 来源：NOAA CO-OPS 站 {tide['station_id']}（{tide.get('station_name') or 'San Diego'}）。",
        f"- 潮位记录：{tide['record_count']} 条已核验逐小时值，时间基准UTC，单位m。",
        f"- 垂直基准：{tide['vertical_datum']}，基准期 {tide.get('datum_epoch')}。",
        f"- 官方MHW：相对于{tide['vertical_datum']}为 {tide['official_mhw_m_relative_to_datum']:.3f} m；"
        "算法使用该正式值，不使用逐日最高值代理。",
        f"- NOAA数据：{tide['data_urls'][0]}",
        f"- NOAA基准：{tide['official_mhw_source']}",
        "",
        "## 关键参数",
        "",
        f"- 空间分辨率：{case['scale_m']} m；月份模式：`{case['mode']}`。",
        f"- 景级云量上限：{case['cloud_percent']}%；像元云概率上限：{case['cloud_probability']}%。",
        f"- 最少场景数：{case['temporal_overrides'].get('minimum_scenes', 6)}；"
        f"潮位回归最少观测：{case['temporal_overrides'].get('submergence_min_obs', 8)}；"
        f"最小潮差：{case['temporal_overrides'].get('submergence_tide_range_min_m', 0.5)} m。",
        "- 边界求解采用自动路由，海湾名称不参与求解器选择。",
        "",
        "## 输出结果",
        "",
        f"- 提取算法：`{extraction.get('selected_algorithm')}`；路由类型：`{extraction.get('detected_bay_type')}`。",
        f"- 内部QA分数：{extraction.get('qa_score')}；结果状态：`{status}`。",
        *comparison_lines,
        "",
        "## 边界示意",
        "",
        f"![海湾边界结果]({figure_rel})" if figure_rel else "- 未生成预览图。",
        "",
        "## 使用限制",
        "",
        f"- 程序内部QA状态为 `{status}`；此状态独立于面积、IoU和边界距离的参考对比。",
        "- 本案例不设置面积误差、IoU或边界距离的预设通过/失败门槛；这些数值仅原样报告，"
        "由使用者结合参考图层的比例尺、年份和边界定义判断。",
        "- 未配置参考边界时，本案例只验证真实数据主链、边界输出和内部QA，不声明外部精度。",
        "",
        "## 局限与可复现性",
        "",
        "该案例证明的是当前范围、日期、输入质量和参考定义下的可运行性与一致性，"
        "不等于对所有海湾类型的全国精度证明。原始响应、标准化潮位、时间表、参数、"
        "结果JSON、独立参考和SHA-256摘要均保留在案例目录。",
    ]
    target = Path(output_path).resolve()
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(target)


__all__ = [
    "compare_polygons",
    "create_case_figure",
    "fetch_arcgis_reference",
    "fetch_noaa_tide",
    "normalize_noaa_hourly",
    "sha256_file",
    "write_case_report",
]
