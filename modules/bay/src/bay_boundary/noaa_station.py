"""根据海湾范围选择有实测水位与官方MHW的 NOAA 站。"""
from __future__ import annotations

import math
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pyproj import CRS, Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform

from .case_study import NOAA_DATA_API, NOAA_META_API, _get_json, normalize_noaa_hourly
from .io_utils import write_json

STATION_CATALOG_URL = f"{NOAA_META_API}.json?type=historicwl"


def _sample_days(start: datetime, end: datetime) -> list[datetime]:
    last = end - timedelta(days=1)
    midpoint = start + timedelta(days=(last - start).days // 2)
    return list(dict.fromkeys([start, midpoint, last]))


def _hourly_probe(station: str, day: datetime, datum: str) -> dict[str, Any]:
    parameters = {
        "begin_date": day.strftime("%Y%m%d"),
        "end_date": day.strftime("%Y%m%d"),
        "station": station,
        "product": "hourly_height",
        "datum": datum,
        "time_zone": "gmt",
        "units": "metric",
        "application": "BayBoundaryAutoStation",
        "format": "json",
    }
    url = NOAA_DATA_API + "?" + urllib.parse.urlencode(parameters)
    rows = normalize_noaa_hourly([_get_json(url)])
    return {"date": day.date().isoformat(), "record_count": len(rows), "url": url}


def choose_noaa_station(
    region: dict,
    start_date: str,
    end_date: str,
    output_dir: str | Path,
    *,
    datum: str = "MLLW",
    max_distance_km: float = 25.0,
    max_candidates: int = 8,
    min_probe_records_per_day: int = 18,
    write_record: bool = False,
) -> dict[str, Any]:
    """自动选可用站；代表性仍需复核，不凭最近距离宣称正式通过。"""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    if start >= end:
        raise ValueError("潮位选站开始日期必须早于结束日期")
    polygon = shape(region["geometry"])
    if polygon.is_empty or not polygon.is_valid:
        raise ValueError("海湾范围多边形无效")
    center = polygon.centroid
    projection = CRS.from_proj4(
        f"+proj=aeqd +lat_0={center.y} +lon_0={center.x} +datum=WGS84 +units=m +no_defs"
    )
    transformer = Transformer.from_crs("EPSG:4326", projection, always_xy=True)
    project = lambda geometry: transform(transformer.transform, geometry)
    projected_polygon = project(polygon)
    projected_center = project(center)

    listing = _get_json(STATION_CATALOG_URL)
    stations = listing.get("stations", listing.get("stationList", []))
    if not isinstance(stations, list):
        raise RuntimeError("NOAA站点目录缺少站点列表")
    candidates = []
    for station in stations:
        if not station.get("id"):
            continue
        if not station.get("tidal", False) or station.get("greatlakes", False):
            continue
        try:
            latitude, longitude = float(station["lat"]), float(station["lng"])
            if not math.isfinite(latitude) or not math.isfinite(longitude):
                continue
            point = project(Point(longitude, latitude))
        except (KeyError, TypeError, ValueError):
            continue
        distance_to_area = point.distance(projected_polygon) / 1000.0
        if distance_to_area > max_distance_km:
            continue
        candidates.append({
            "station_id": str(station["id"]),
            "name": station.get("name", ""),
            "lat": latitude, "lon": longitude,
            "in_study_area": distance_to_area < 0.001,
            "distance_to_area_km": round(distance_to_area, 3),
            "distance_to_center_km": round(point.distance(projected_center) / 1000.0, 3),
            "affiliations": station.get("affiliations"),
        })
    candidates.sort(key=lambda item: (
        not item["in_study_area"],
        item["distance_to_area_km"],
        item["distance_to_center_km"],
        item["station_id"],
    ))
    decision: dict[str, Any] = {
        "provider": "NOAA CO-OPS",
        "catalog_url": STATION_CATALOG_URL,
        "bay_name": region.get("name"),
        "study_bounds_wgs84": list(polygon.bounds),
        "start_date": start_date, "end_date_exclusive": end_date,
        "datum": datum.upper(), "max_distance_km": max_distance_km,
        "min_probe_records_per_day": min_probe_records_per_day,
        "candidates_within_distance": len(candidates),
        "candidates_checked": [], "selected": None,
        "status": "FAILED",
        "limitation": "按范围、基准与抽样观测自动选择；未证明该站潮位可代表整个海湾，必须复核。",
    }
    destination = Path(output_dir) / "auto_station_selection.json"
    if not candidates:
        decision["reason"] = f"范围附近{max_distance_km:g}km内无NOAA历史实测潮位站"
        if write_record:
            write_json(destination, decision)
        raise RuntimeError(decision["reason"] + (f"；详见{destination}" if write_record else ""))
    for candidate in candidates[:max_candidates]:
        checked = dict(candidate)
        decision["candidates_checked"].append(checked)
        try:
            datums_url = f"{NOAA_META_API}/{candidate['station_id']}/datums.json?units=metric"
            datums = _get_json(datums_url)
            values = {
                str(item.get("name", "")).upper(): float(item["value"])
                for item in datums.get("datums", [])
                if item.get("value") is not None
            }
            if "MHW" not in values or datum.upper() not in values:
                checked["reason"] = "缺少官方MHW或指定垂直基准"
                continue
            checked["official_mhw_m_relative_to_datum"] = round(
                values["MHW"] - values[datum.upper()], 6
            )
            checked["datum_epoch"] = datums.get("epoch")
            checked["datums_url"] = datums_url
            probes = [_hourly_probe(candidate["station_id"], day, datum) for day in _sample_days(start, end)]
            checked["hourly_probes"] = probes
            if any(item["record_count"] < min_probe_records_per_day for item in probes):
                checked["reason"] = "目标日期的逐小时实测潮位抽样不足"
                continue
            checked["reason"] = "范围距离、MHW基准与日期抽样均通过"
            decision["selected"] = candidate["station_id"]
            decision["status"] = "REVIEW"
            decision["reason"] = "已自动找到可用站；潮位代表性仍需人工核对"
            break
        except (ValueError, KeyError, TypeError, OSError) as error:
            checked["reason"] = f"候选查询失败：{type(error).__name__}: {error}"
    if decision["selected"] is None:
        decision["reason"] = "附近候选站均未同时满足官方MHW基准和目标日期实测潮位要求"
    if write_record:
        write_json(destination, decision)
    if decision["selected"] is None:
        raise RuntimeError(decision["reason"] + (f"；详见{destination}" if write_record else ""))
    return decision
