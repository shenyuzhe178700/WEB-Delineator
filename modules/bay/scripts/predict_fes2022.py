"""从本地 FES2022b 按真实成像时刻生成模型潮位与模型 MHW。

需要在安装了 pyfes、numpy、scipy 的 Python 环境运行；不下载模型数据。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


def utc_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def read_times(path: Path) -> list[datetime]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    times = sorted({utc_datetime(row["datetime"]) for row in rows})
    if not times:
        raise ValueError("时间表没有成像时刻")
    return times


def evaluate(model, settings, lon: float, lat: float, dates: np.ndarray):
    import pyfes

    levels = []
    flags = []
    for first in range(0, len(dates), 5000):
        batch = dates[first:first + 5000]
        tide, long_period, quality = pyfes.evaluate_tide(
            model, batch,
            np.full(len(batch), lon), np.full(len(batch), lat), settings=settings,
        )
        # FES2022b NetCDF 振幅以厘米存储；项目既有 TWR 流程也采用 0.01。
        levels.extend(((np.asarray(tide) + np.asarray(long_period)) * 0.01).tolist())
        flags.extend(np.asarray(quality).tolist())
    return np.asarray(levels, dtype=float), np.asarray(flags, dtype=int)


def water_fraction(scene: Path, table: Path, lon: float, lat: float) -> tuple[float, int]:
    """用已下载的逐期 MNDWI 验证候选点为水面，而非 FES 陆上外推。"""
    import rasterio
    from rasterio.warp import transform

    with table.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indices = []
    for index, row in enumerate(rows):
        names = [part.strip() for part in (row.get("bands") or "").split("|") if part.strip()]
        if names:
            mndwi = next((i for i, name in enumerate(names) if name.startswith("MNDWI")), None)
            if mndwi is not None:
                indices.append(int(float(row.get("band_offset") or 0)) + mndwi + 1)
        elif row.get("band", "").startswith("MNDWI"):
            indices.append(index + 1)
    with rasterio.open(scene) as source:
        if not indices:
            raise ValueError("时间表缺少 MNDWI 波段，无法自动核验 FES 海水点")
        x, y = transform("EPSG:4326", source.crs, [lon], [lat])
        values = next(source.sample([(x[0], y[0])], indexes=indices, masked=True))
    finite = np.asarray(values.compressed(), dtype=float)
    finite = finite[np.isfinite(finite) & (finite >= -1) & (finite <= 1)]
    return (float(np.mean(finite > 0)) if len(finite) else 0.0), len(finite)


def choose_point(model, settings, bbox: list[float], when: np.ndarray, explicit: str | None,
                 scene: Path | None, table: Path):
    xmin, ymin, xmax, ymax = bbox
    if explicit:
        lon, lat = map(float, explicit.split(","))
        if not (xmin <= lon <= xmax and ymin <= lat <= ymax):
            raise ValueError("FES 点必须位于输入范围内")
        candidates = [(lon, lat)]
    else:
        # 中央优先；仅选 FES 正值质量标志（实际插值，不采用外推点）。
        fractions = [(0.5, 0.5), (0.65, 0.5), (0.8, 0.5), (0.35, 0.5),
                     (0.5, 0.65), (0.5, 0.35), (0.65, 0.65),
                     (0.65, 0.35), (0.8, 0.65), (0.8, 0.35),
                     (0.35, 0.65), (0.35, 0.35)]
        candidates = [(xmin + fx * (xmax - xmin), ymin + fy * (ymax - ymin))
                      for fx, fy in fractions]
    for lon, lat in candidates:
        fraction, count = water_fraction(scene, table, lon, lat) if scene else (None, 0)
        if scene and (count < 4 or fraction < 0.6):
            continue
        levels, flags = evaluate(model, settings, lon, lat, when)
        if np.isfinite(levels).all() and (flags > 0).all():
            return lon, lat, fraction, count
    raise ValueError("范围内候选点无有效 FES 插值；需提供海水采样点 --fes-point")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--time-table", type=Path, required=True)
    parser.add_argument("--scene", type=Path, help="多时相堆叠，用于自动选点海水核验")
    parser.add_argument("--bbox", required=True, help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--point", help="可选海水点，经度,纬度")
    parser.add_argument("--start", help="MHW 统计起始日期，UTC，YYYY-MM-DD")
    parser.add_argument("--end", help="MHW 统计结束日期（不含）")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import pyfes

    times = read_times(args.time_table)
    bbox = [float(x) for x in args.bbox.split(",")]
    if len(bbox) != 4 or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise ValueError("无效 bbox")
    start = utc_datetime(args.start) if args.start else times[0].replace(hour=0, minute=0, second=0, microsecond=0)
    end = utc_datetime(args.end) if args.end else (times[-1].replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1))
    if start >= end:
        raise ValueError("MHW 统计时段为空")
    yaml_path = args.yaml.resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)
    previous = Path.cwd()
    try:
        os.chdir(yaml_path.parent)
        config = pyfes.config.load(str(yaml_path), bbox=(bbox[0], bbox[1], bbox[2], bbox[3]))
    finally:
        os.chdir(previous)
    model, settings = config.models["tide"], config.settings
    image_dates = np.asarray([np.datetime64(t.replace(tzinfo=None), "ns") for t in times])
    lon, lat, water_share, water_count = choose_point(
        model, settings, bbox, image_dates[:min(4, len(image_dates))],
        args.point, args.scene, args.time_table,
    )
    image_levels, image_flags = evaluate(model, settings, lon, lat, image_dates)
    if not np.isfinite(image_levels).all() or (image_flags <= 0).any():
        raise ValueError("部分影像时刻的 FES 潮位无效或属于外推")
    start64 = np.datetime64(start.replace(tzinfo=None), "m")
    end64 = np.datetime64(end.replace(tzinfo=None), "m")
    grid = np.arange(start64, end64, np.timedelta64(15, "m")).astype("datetime64[ns]")
    if len(grid) < 96:
        raise ValueError("MHW 统计至少需要完整一天")
    model_levels, model_flags = evaluate(model, settings, lon, lat, grid)
    if not np.isfinite(model_levels).all() or (model_flags <= 0).any():
        raise ValueError("MHW 统计时段的 FES 预测不完整")
    # 每个高潮峰均参与均值；与“每日最高峰均值”（MHHW 代理）严格区分。
    peaks, _ = find_peaks(model_levels, distance=16, prominence=0.1)
    if len(peaks) < 2:
        raise ValueError("无法识别足够的模型高潮峰")
    mhw = float(np.mean(model_levels[peaks]))
    args.output.mkdir(parents=True, exist_ok=True)
    tide_path = args.output / "fes2022_tide.csv"
    with tide_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["datetime", "tide"])
        for moment, value in zip(times, image_levels):
            writer.writerow([moment.isoformat().replace("+00:00", "Z"), f"{value:.6f}"])
    provenance = {
        "source": "FES2022b_ocean_tide_extrapolated", "fes_yaml": str(yaml_path),
        "python": os.sys.executable, "point_lon_lat": [lon, lat],
        "point_selection": "explicit" if args.point else "automatic_valid_water_candidate" if args.scene else "model_only_unverified",
        "water_scene_fraction": water_share, "water_scene_count": water_count,
        "height_reference": "FES model tide zero; not local chart datum or official MHW",
        "unit": "m", "time_reference": "UTC", "image_count": len(times),
        "image_flags": sorted(set(image_flags.tolist())),
        "model_mhw_m": round(mhw, 6), "mhw_definition": "mean of all 15-minute sampled high-water peaks",
        "mhw_peak_count": len(peaks), "mhw_start_utc": start.isoformat(),
        "mhw_end_exclusive_utc": end.isoformat(), "validation": "no local tide-gauge validation",
    }
    (args.output / "fes2022_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(provenance, ensure_ascii=False))


if __name__ == "__main__":
    main()
