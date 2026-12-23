# -*- coding: utf-8 -*-
"""潮位读取与平均高潮潮位统计（S2 潮位约束）。

潮位来源优先级（专利“根据验潮资料或潮汐模型获取成像时刻潮位”）：
1. 验潮站实测序列（CSV：datetime, tide）→ 线性插值；
2. 正规潮汐模型（调和常数 CSV：constituent, amplitude_m, phase_deg，
   可由 TPXO/FES 等模型提取该湾调和常数）→ 分潮叠加预测；
3. M2+S2 简化分潮模型仅作为最后备用，并在结果中明确标记来源。

平均高潮潮位（MHW）：验潮站按每日最高潮位均值；仅模型可用时由模型
预测序列统计，不再直接使用配置兜底值。
"""

from __future__ import annotations

import csv
import bisect
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_TIDE_ALIASES = {
    "datetime": ("datetime", "time", "date", "观测时间", "时间"),
    "level": ("tide", "tide_level", "water_level", "level", "潮位", "水位"),
}


def _parse_time(value: Any) -> datetime:
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    except ValueError:
        pass
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y%m%d%H%M%S",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"无法解析时间：{text}")


def load_tide_series(path: str | Path) -> list[dict[str, Any]]:
    """读取验潮站潮位序列，返回按时间排序的 [{datetime, tide}]。"""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"潮位文件不存在：{source}")
    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            datetime_value = None
            for alias in _TIDE_ALIASES["datetime"]:
                if alias in row and str(row[alias]).strip():
                    datetime_value = _parse_time(row[alias])
                    break
            tide_value = None
            for alias in _TIDE_ALIASES["level"]:
                if alias in row and str(row[alias]).strip():
                    try:
                        tide_value = float(row[alias])
                    except ValueError:
                        tide_value = None
                    break
            if datetime_value is None or tide_value is None:
                continue
            records.append({"datetime": datetime_value, "tide": float(tide_value)})
    if not records:
        raise ValueError(f"潮位文件没有有效记录：{source}")
    records.sort(key=lambda item: item["datetime"])
    return records


def tide_at(
    records: Sequence[dict[str, Any]],
    moment: datetime,
    *,
    max_gap_hours: float | None = None,
    allow_extrapolation: bool = True,
) -> float | None:
    """按线性插值取潮位，并可限制插值间隔与端点外推。"""
    if not records:
        return None
    times = [item["datetime"] for item in records]
    levels = [float(item["tide"]) for item in records]
    if moment <= times[0]:
        if not allow_extrapolation and moment < times[0]:
            return None
        gap_h = abs((times[0] - moment).total_seconds()) / 3600.0
        return levels[0] if max_gap_hours is None or gap_h <= max_gap_hours else None
    if moment >= times[-1]:
        if not allow_extrapolation and moment > times[-1]:
            return None
        gap_h = abs((moment - times[-1]).total_seconds()) / 3600.0
        return levels[-1] if max_gap_hours is None or gap_h <= max_gap_hours else None
    right_index = bisect.bisect_left(times, moment)
    if times[right_index] == moment:
        return levels[right_index]
    left_index = max(0, right_index - 1)
    left, right = times[left_index], times[right_index]
    span = (right - left).total_seconds()
    if span <= 0:
        return levels[left_index]
    if max_gap_hours is not None and span / 3600.0 > max_gap_hours:
        return None
    ratio = (moment - left).total_seconds() / span
    return levels[left_index] * (1.0 - ratio) + levels[right_index] * ratio


def mean_daily_highest_water(
    records: Sequence[dict[str, Any]],
) -> tuple[float, int] | None:
    """返回每日最高观测值的均值及参与天数。

    该统计量是缺少正式潮位基准时的代理量，不等同于水文机构按完整基准期
    发布的 MHW；混合潮海区尤其不能将它直接标作正式 MHW。
    """
    daily: dict[str, float] = {}
    for item in records:
        day = item["datetime"].date().isoformat()
        level = float(item["tide"])
        if day not in daily or level > daily[day]:
            daily[day] = level
    if not daily:
        return None
    levels = list(daily.values())
    return float(np.mean(levels)), len(levels)


# 兼容旧调用名称。结果语义由元数据明确标为 daily-highest proxy。
mean_high_water = mean_daily_highest_water


# ---------------------------------------------------------------------------
# 正规潮汐模型（分潮调和常数，例如 TPXO/FES 模型提取的 M2/S2/N2/K1/O1 常数）
# ---------------------------------------------------------------------------
# 分潮角速度（度/小时），取自标准潮汐调和常数表
_DEFAULT_SPEEDS_DEG_H = {
    "M2": 28.9841042,
    "S2": 30.0,
    "N2": 28.4397295,
    "K1": 15.0410686,
    "O1": 13.9430356,
    "Q1": 13.3986609,
    "P1": 14.9589314,
    "K2": 30.0821373,
    "M4": 57.9682084,
}
_MODEL_EPOCH = datetime(2000, 1, 1)


class TideModel:
    """由分潮调和常数构成的正规潮汐模型。

    CSV 格式（UTF-8，表头）：
        constituent,amplitude_m,phase_deg[,speed_deg_h,mean_level_m]
    - constituent：分潮名（M2/S2/N2/K1/O1/...），speed_deg_h 缺省用标准值；
    - phase_deg：相对 2000-01-01 00:00 UTC 的初始相位（度）；
    - mean_level_m 可选，缺省 0.0。
    """

    def __init__(
        self,
        constituents: Sequence[dict[str, Any]],
        *,
        mean_level_m: float = 0.0,
    ) -> None:
        self._items: list[tuple[float, float, float]] = []
        for item in constituents:
            name = str(item.get("constituent") or "").strip().upper()
            amplitude = float(item["amplitude_m"])
            phase_deg = float(item["phase_deg"])
            speed = float(
                item.get("speed_deg_h")
                or _DEFAULT_SPEEDS_DEG_H.get(name, 28.9841042)
            )
            self._items.append((speed, amplitude, math.radians(phase_deg)))
        if not self._items:
            raise ValueError("潮汐模型没有有效分潮常数")
        self.mean_level_m = float(mean_level_m)

    def tide_at(self, moment: datetime) -> float:
        hours = (moment - _MODEL_EPOCH).total_seconds() / 3600.0
        level = self.mean_level_m
        for speed, amplitude, phase in self._items:
            level += amplitude * math.cos(2.0 * math.pi * speed * hours / 360.0 - phase)
        return float(level)


def load_tide_model(path: str | Path) -> TideModel:
    """读取正规潮汐模型调和常数 CSV。"""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"潮汐模型文件不存在：{source}")
    constituents: list[dict[str, Any]] = []
    mean_level = 0.0
    with source.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = (row.get("constituent") or row.get("分潮") or "").strip()
            if not name:
                continue
            amplitude = (row.get("amplitude_m") or row.get("振幅_m") or "").strip()
            phase = (row.get("phase_deg") or row.get("相位_deg") or "").strip()
            if not amplitude or not phase:
                continue
            item: dict[str, Any] = {
                "constituent": name,
                "amplitude_m": float(amplitude),
                "phase_deg": float(phase),
            }
            speed = (row.get("speed_deg_h") or "").strip()
            if speed:
                item["speed_deg_h"] = float(speed)
            constituents.append(item)
            mean = (row.get("mean_level_m") or "").strip()
            if mean:
                mean_level = float(mean)
    return TideModel(constituents, mean_level_m=mean_level)


def model_mean_high_water(
    model: TideModel, moments: Sequence[datetime]
) -> tuple[float, int] | None:
    """由正规潮汐模型统计平均高潮潮位（每日最高潮位均值）。

    在影像覆盖时间范围内，以 30 分钟采样预测每日最高潮位并取均值。
    """
    if not moments:
        return None
    start = min(moments).replace(hour=0, minute=0, second=0, microsecond=0)
    end = max(moments).replace(hour=0, minute=0, second=0, microsecond=0)
    daily: dict[str, float] = {}
    cursor = start
    while cursor <= end:
        day = cursor.date().isoformat()
        level = model.tide_at(cursor)
        if day not in daily or level > daily[day]:
            daily[day] = level
        cursor += timedelta(minutes=30)
    if not daily:
        return None
    levels = list(daily.values())
    return float(np.mean(levels)), len(levels)


def synthetic_tide(moment: datetime, *, amplitude_m: float = 2.0, mean_level_m: float = 0.0) -> float:
    """半日分潮近似：M2 主太阴半日分潮（12.42 h）加 S2 太阳半日分潮。"""
    epoch = datetime(2000, 1, 1)
    hours = (moment - epoch).total_seconds() / 3600.0
    m2 = amplitude_m * 0.85 * math.sin(2.0 * math.pi * hours / 12.42)
    s2 = amplitude_m * 0.25 * math.sin(2.0 * math.pi * hours / 12.0)
    return mean_level_m + m2 + s2


def resolve_tide_levels(
    datetimes: Sequence[datetime],
    tide_csv: str | Path | None,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """为每期影像解析潮位。

    优先级（S2 第一点）：
    1. 验潮站实测序列（tide_csv）→ 线性插值；
    2. 正规潮汐模型（config.tide_model_csv，分潮调和常数）→ 分潮叠加；
    3. M2+S2 简化分潮模型仅作为最后备用。
    返回 (每期潮位数组, 元数据)，meta.source ∈ station_csv / tidal_model / synthetic。
    """
    levels: list[float] = []
    meta: dict[str, Any] = {
        "source": "synthetic",
        "missing_interpolation": 0,
        "vertical_datum": str(config.get("tide_vertical_datum", "unknown")),
        "time_reference": "UTC",
    }
    records: list[dict[str, Any]] = []
    model: TideModel | None = None

    model_path = config.get("tide_model_csv") or config.get("tide_harmonics_csv")
    if tide_csv:
        records = load_tide_series(tide_csv)
        meta["source"] = str(config.get("tide_series_source") or "station_csv")
        meta["station_file"] = str(Path(tide_csv))
    if model_path:
        model = load_tide_model(model_path)
        meta["model_file"] = str(Path(model_path))
        if not records:
            meta["source"] = "tidal_model"

    def _synthetic(moment: datetime) -> float:
        return synthetic_tide(
            moment,
            amplitude_m=float(config.get("synthetic_tide_amplitude_m", 2.0)),
            mean_level_m=float(config.get("synthetic_tide_mean_level_m", 0.0)),
        )

    max_gap_hours = float(config.get("max_tide_interpolation_gap_hours", 6.0))
    allow_extrapolation = bool(config.get("allow_tide_extrapolation", False))
    allow_synthetic_fallback = bool(config.get("allow_synthetic_tide_fallback", True))
    fallback_sources: list[str] = []
    for moment in datetimes:
        if records:
            level = tide_at(
                records,
                moment,
                max_gap_hours=max_gap_hours,
                allow_extrapolation=allow_extrapolation,
            )
            if level is None:
                meta["missing_interpolation"] += 1
                if model is not None:
                    level = model.tide_at(moment)
                    fallback_sources.append("tidal_model")
                elif allow_synthetic_fallback:
                    level = _synthetic(moment)
                    fallback_sources.append("synthetic")
                else:
                    raise ValueError(
                        f"验潮站在成像时刻 {moment.isoformat()} 无可用潮位，"
                        "且未允许潮位回退"
                    )
            levels.append(float(level))
        elif model is not None:
            levels.append(model.tide_at(moment))
        else:
            levels.append(_synthetic(moment))

    array = np.asarray(levels, dtype=np.float32)
    meta["mean_level"] = round(float(array.mean()), 4)
    meta["min_level"] = round(float(array.min()), 4)
    meta["max_level"] = round(float(array.max()), 4)
    meta["interpolation_max_gap_hours"] = max_gap_hours
    meta["allow_extrapolation"] = allow_extrapolation
    if fallback_sources:
        unique_fallbacks = sorted(set(fallback_sources))
        meta["fallback_sources"] = unique_fallbacks
        meta["fallback_count"] = len(fallback_sources)
        meta["source"] = "station_csv_with_fallback"

    if records:
        proxy = mean_daily_highest_water(records)
        if proxy and meta["source"] != "fes2022_model":
            meta["mean_high_water"] = round(float(proxy[0]), 4)
            meta["mean_high_water_proxy"] = round(float(proxy[0]), 4)
            meta["mhw_days"] = int(proxy[1])
            meta["mhw_source"] = "station_series_daily_highest_proxy"
    elif model is not None:
        mhw = model_mean_high_water(model, list(datetimes))
        if mhw:
            meta["mean_high_water"] = round(float(mhw[0]), 4)
            meta["mhw_days"] = int(mhw[1])
            meta["mhw_source"] = "tidal_model"
    elif datetimes:
        start = min(datetimes).replace(hour=0, minute=0, second=0, microsecond=0)
        end = max(datetimes).replace(hour=23, minute=30, second=0, microsecond=0)
        sampled: list[dict[str, Any]] = []
        cursor = start
        while cursor <= end:
            sampled.append({"datetime": cursor, "tide": _synthetic(cursor)})
            cursor += timedelta(minutes=30)
        mhw = mean_daily_highest_water(sampled)
        if mhw:
            meta["mean_high_water"] = round(float(mhw[0]), 4)
            meta["mhw_days"] = int(mhw[1])
            meta["mhw_source"] = "synthetic_harmonics"

    model_mhw = config.get("model_mean_high_water_m")
    if model_mhw is not None:
        meta["mean_high_water"] = round(float(model_mhw), 4)
        meta["mhw_source"] = "fes2022_model_all_high_water_peaks"
        meta["mhw_reference"] = str(config.get("model_mean_high_water_reference") or "FES2022b")
    official_mhw = config.get("official_mean_high_water_m")
    if official_mhw is not None:
        if "mean_high_water" in meta:
            meta.setdefault("mean_high_water_proxy", meta["mean_high_water"])
        meta["mean_high_water"] = round(float(official_mhw), 4)
        meta["mhw_source"] = "official_published_datum"
        meta["mhw_reference"] = str(
            config.get("official_mean_high_water_reference") or "configured official source"
        )
    return array, meta
