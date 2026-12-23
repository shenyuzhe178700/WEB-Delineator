# -*- coding: utf-8 -*-
"""S1 + S2 总编排。

S1 逐期提取二值水体掩膜与有效观测掩膜；S2 统计长时序水体频率、匹配潮位、
反演平均高潮线并做连通/形态修正，最终输出基础水体面与基础岸线。
"""

from __future__ import annotations

import time
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

from .frequency import (
    build_water_frequency,
    connect_to_ocean_and_clean,
    derive_full_land_water,
    derive_mhw_candidate,
    fit_submergence,
)
from .intertidal import load_intertidal_mask, derive_intertidal_constrained_water
from .io_utils import (
    json_ready,
    read_time_table,
    resolve_scene_inputs,
    safe_name,
    write_geojson_shapefile,
    write_geotiff,
    write_json,
)
from .preview import create_preview
from .tide import mean_high_water, resolve_tide_levels
from .water_extraction import extract_water_mask
from .water_index import compute_water_index, as_float_bands, ndvi


# ---------------------------------------------------------------------------
# 栅格统一
# ---------------------------------------------------------------------------
def _open_raster(
    source: str | Path, indexes: list[int] | None = None
) -> tuple[np.ndarray, Any, Any, dict[str, Any]]:
    with rasterio.open(source) as src:
        if indexes and (min(indexes) < 1 or max(indexes) > src.count):
            raise ValueError(f"时间表波段索引超出影像范围：{source}")
        data = src.read(indexes=indexes)
        return data, src.transform, src.crs, dict(src.profile)


def _resample_to_grid(
    data: np.ndarray,
    src_transform: Any,
    src_crs: Any,
    ref_transform: Any,
    ref_crs: Any,
    ref_shape: tuple[int, int],
    resampling: Any = Resampling.bilinear,
) -> np.ndarray:
    out_height, out_width = ref_shape
    out = np.full((data.shape[0], out_height, out_width), np.nan, dtype=np.float32)
    for index in range(data.shape[0]):
        reproject(
            source=data[index],
            destination=out[index],
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return out


def _pixel_area_km2(transform: Any, crs: Any, shape: tuple[int, int]) -> float:
    """由实际栅格网格计算中心附近单像元面积，避免20米数据沿用100米参数。"""
    determinant = abs(transform.a * transform.e - transform.b * transform.d)
    if crs is not None and getattr(crs, "is_projected", False):
        factor = 1.0
        try:
            unit_factor = crs.linear_units_factor
            factor = float(unit_factor[-1] if isinstance(unit_factor, tuple) else unit_factor)
        except Exception:
            factor = 1.0
        return max(determinant * factor * factor / 1_000_000.0, 1e-12)
    height, width = shape
    _, center_lat = transform * (width / 2.0, height / 2.0)
    x_m = abs(transform.a) * 111_320.0 * max(0.05, abs(math.cos(math.radians(center_lat))))
    y_m = abs(transform.e) * 111_320.0
    return max(x_m * y_m / 1_000_000.0, 1e-12)


def _band_names_of(source: str | Path) -> list[str]:
    with rasterio.open(source) as src:
        names = list(src.descriptions) if src.descriptions else []
        if all(name for name in names):
            return names
        return [f"B{index + 1}" for index in range(src.count)]


_NIR_ALIASES = ("B8", "NIR", "nir", "b8", "B8A")
_SWIR1_ALIASES = ("B11", "SWIR1", "swir1", "b11")
_SWIR2_ALIASES = ("B12", "SWIR2", "swir2", "b12")
_RED_ALIASES = ("B4", "RED", "red", "b4")


def _canonical_band_name(name: str) -> str:
    """去掉 GEE 期次后缀（B3_202401 -> B3），映射到规范波段名。"""
    text = str(name).strip()
    import re as _re

    return _re.sub(r"_(?:\d{6}|\d{8}T\d{6})$", "", text)


def _band_by_aliases(bands: Mapping[str, np.ndarray], aliases) -> np.ndarray | None:
    for alias in aliases:
        if alias in bands and bands[alias] is not None:
            return np.asarray(bands[alias], dtype=np.float32)
    return None


def _spectral_aux(bands: Mapping[str, np.ndarray]) -> dict[str, np.ndarray | None]:
    """从多光谱波段字典提取辅助修正所需特征（NDVI/NIR/SWIR1/RED）。"""
    aux: dict[str, np.ndarray | None] = {
        "ndvi": None,
        "nir": _band_by_aliases(bands, _NIR_ALIASES),
        "swir1": _band_by_aliases(bands, _SWIR1_ALIASES),
        "swir2": _band_by_aliases(bands, _SWIR2_ALIASES),
        "red": _band_by_aliases(bands, _RED_ALIASES),
    }
    try:
        aux["ndvi"] = compute_water_index(bands, "NDVI")
    except ValueError:
        aux["ndvi"] = None
    try:
        aux["awei_nsh"] = compute_water_index(bands, "AWEI_nsh")
    except ValueError:
        aux["awei_nsh"] = None
    return aux


def _load_scene(
    record: Mapping[str, Any],
    config: Mapping[str, Any],
    reference: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """读取一期影像并返回 (指数, 有效掩膜, 光谱辅助dict, 网格信息)。

    支持：
    - 旧单波段指数堆叠（每期 1 band，band 名 MNDWI_YYYYMM 或无名）；
    - 新多波段堆叠（每期 B3/B4/B8/B11[,MNDWI] 共 5/4 band，
      record.bands 声明波段名、record.band_offset 指向期首）；
    - 目录内每期一个 tif（单波段或多波段，按 config.bands/描述取指数）。

    辅助 dict 含 ndvi / nir / swir1 / red（可缺省），供多光谱辅助修正。
    """
    source = Path(str(record["file"]))
    record_bands = record.get("bands")
    band_indexes = None
    if record_bands and record.get("band_offset") is not None:
        offset = int(record["band_offset"])
        band_indexes = list(range(offset + 1, offset + len(record_bands) + 1))
    data, transform, crs, profile = _open_raster(source, band_indexes)
    nodata = profile.get("nodata")
    data = np.asarray(data, dtype=np.float32)
    if nodata is not None:
        data[data == nodata] = np.nan

    if data.shape[0] == 1:
        values = data[0]
        aux = {
            "ndvi": None, "nir": None, "swir1": None, "swir2": None,
            "red": None, "awei_nsh": None,
        }
    else:
        names: list[str]
        if record_bands:
            names = list(record_bands)
        else:
            names = list(config.get("bands") or _band_names_of(source))
        if len(names) < data.shape[0]:
            names = [f"B{index + 1}" for index in range(data.shape[0])]
        names = names[: data.shape[0]]
        bands = {
            _canonical_band_name(name): np.asarray(data[index], dtype=np.float32)
            for index, name in enumerate(names)
        }
        index_name = str(config.get("water_index", "MNDWI"))
        values = compute_water_index(bands, index_name)
        aux = _spectral_aux(bands)

    valid = np.isfinite(values)
    if reference is not None:
        ref_shape = reference["shape"]
        same_crs = str(crs) == str(reference["crs"])
        same_transform = transform.almost_equals(reference["transform"])
        if values.shape != ref_shape or not same_crs or not same_transform:
            values = _resample_to_grid(
                values[np.newaxis, :, :],
                transform,
                crs,
                reference["transform"],
                reference["crs"],
                ref_shape,
            )[0]
            valid = _resample_to_grid(
                valid.astype(np.uint8)[np.newaxis, :, :],
                transform,
                crs,
                reference["transform"],
                reference["crs"],
                ref_shape,
                resampling=Resampling.nearest,
            )[0].astype(bool)
            for key in ("ndvi", "nir", "swir1", "swir2", "red", "awei_nsh"):
                if aux.get(key) is not None:
                    aux[key] = _resample_to_grid(
                        aux[key][np.newaxis, :, :],
                        transform,
                        crs,
                        reference["transform"],
                        reference["crs"],
                        ref_shape,
                    )[0]
            transform = reference["transform"]
            crs = reference["crs"]
    grid = {"transform": transform, "crs": crs, "profile": profile}
    return values, valid, aux, grid


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def run_temporal_pipeline(
    scene_input: str | Path,
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    time_table: str | Path | None = None,
    tide_csv: str | Path | None = None,
    bay_name: str = "",
) -> dict[str, Any]:
    """执行 S1 + S2，输出基础水体面 / 基础岸线 / 频率栅格 / result.json。"""
    started = time.time()
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    # 始终通过统一解析器补齐 file。此前显式传入 time_table 时会绕过补齐逻辑，
    # 导致堆叠输入尝试打开 ``None``。
    records, _ = resolve_scene_inputs(scene_input, time_table)
    median_records = [
        item for item in records if str(item.get("composite_mode", "")).lower() == "median"
    ]
    if median_records and not bool(config.get("allow_median_tide_input", False)):
        raise ValueError(
            "时间表包含月中值合成影像，无法对应唯一成像潮位；"
            "请使用 export_multitemporal.py --mode all-valid 或 best"
        )

    max_cloud = float(config.get("max_cloud_percent", 40.0))
    min_valid_fraction = float(config.get("min_valid_fraction", 0.5))
    configured_pixel_area = config.get("pixel_area_km2")
    pixel_area_km2 = (
        float(configured_pixel_area) if configured_pixel_area is not None else None
    )
    write_masks = bool(config.get("write_intermediate_masks", True))

    mask_dir = output_root / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- S1：逐期水体提取 ----------------
    reference: dict[str, Any] | None = None
    water_stack: list[np.ndarray] = []
    valid_stack: list[np.ndarray] = []
    aquaculture_stack: list[np.ndarray] = []
    mndwi_stack: list[np.ndarray] = []
    periods: list[dict[str, Any]] = []
    warnings: list[str] = []
    skipped: list[dict[str, Any]] = []

    for record in records:
        moment = _parse_moment(record["datetime"])
        if moment is None:
            skipped.append({**record, "reason": "成像时间无法解析"})
            continue
        cloud = float(record.get("cloud_percent") or 0.0)
        if cloud > max_cloud:
            skipped.append({**record, "reason": f"云量 {cloud:.0f}% 超阈值"})
            continue
        try:
            values, valid, aux, grid = _load_scene(record, config, reference)
        except Exception as error:
            skipped.append({**record, "reason": f"读取失败：{type(error).__name__}: {error}"})
            continue
        if reference is None:
            reference = {
                "transform": grid["transform"],
                "crs": grid["crs"],
                "profile": grid["profile"],
                "shape": (values.shape[0], values.shape[1]),
            }
            ref_transform = grid["transform"]
            ref_crs = grid["crs"]
            if pixel_area_km2 is None:
                pixel_area_km2 = _pixel_area_km2(
                    grid["transform"], grid["crs"], values.shape
                )
        valid_fraction = float(valid.mean())
        if valid_fraction < min_valid_fraction:
            skipped.append({**record, "reason": f"有效像元比例 {valid_fraction:.2f} 过低"})
            continue
        extraction = extract_water_mask(
            values,
            valid,
            config,
            threshold=config.get("fixed_threshold"),
            ndvi_values=aux.get("ndvi"),
            nir=aux.get("nir"),
            swir1=aux.get("swir1"),
            swir2=aux.get("swir2"),
            awei_nsh=aux.get("awei_nsh"),
            red=aux.get("red"),
            pixel_area_km2=float(pixel_area_km2),
        )
        water_stack.append(extraction.water)
        valid_stack.append(extraction.valid)
        aquaculture_stack.append(extraction.aquaculture)
        mndwi_stack.append(np.asarray(values, dtype=np.float32))
        period = {
            "datetime": record["datetime"],
            "band": record.get("band"),
            "file": record.get("file"),
            "cloud_percent": round(cloud, 2),
            "threshold": extraction.threshold,
            "water_fraction": extraction.metrics["water_fraction"],
            "land_fraction": extraction.metrics["land_fraction"],
            "aquaculture_components": extraction.metrics["aquaculture_components"],
            "uncertain_fraction": extraction.metrics["uncertain_fraction"],
            "multispectral_refine": extraction.metrics["multispectral_refine"],
        }
        periods.append(period)
        if write_masks:
            stamp = moment.strftime("%Y%m%d_%H%M%S") if moment else f"p{len(periods):03d}"
            write_geotiff(
                mask_dir / f"water_{stamp}.tif",
                extraction.water.astype(np.uint8),
                grid["transform"],
                grid["crs"],
                nodata=255,
                tags={"datetime": record["datetime"]},
            )
            write_geotiff(
                mask_dir / f"valid_{stamp}.tif",
                extraction.valid.astype(np.uint8),
                grid["transform"],
                grid["crs"],
                nodata=255,
                tags={"datetime": record["datetime"]},
            )
            write_geotiff(
                mask_dir / f"aquaculture_{stamp}.tif",
                extraction.aquaculture.astype(np.uint8),
                grid["transform"],
                grid["crs"],
                nodata=255,
                tags={"datetime": record["datetime"]},
            )

    if len(water_stack) < int(config.get("minimum_scenes", 6)):
        raise ValueError(
            f"有效期次不足：{len(water_stack)} < {config.get('minimum_scenes', 6)}"
        )

    water_stack_arr = np.stack(water_stack, axis=0)
    valid_stack_arr = np.stack(valid_stack, axis=0)
    aquaculture_stack_arr = np.stack(aquaculture_stack, axis=0)
    datetimes = [_parse_moment(item["datetime"]) for item in periods]

    # ---------------- S2：频率 + 潮位 + 平均高潮线 ----------------
    frequency, valid_count = build_water_frequency(water_stack_arr, valid_stack_arr)

    temporal_mode = str(config.get("temporal_mode", "tide_constrained")).strip().lower()
    intertidal_meta: dict[str, Any] | None = None
    if temporal_mode == "intertidal_constrained":
        reference_path = config.get("intertidal_reference_path")
        if not reference_path:
            raise ValueError("intertidal_constrained 模式必须提供 intertidal_reference_path")
        intertidal_mask, intertidal_meta = load_intertidal_mask(
            reference_path, transform=reference["transform"], crs=reference["crs"],
            shape=frequency.shape,
            threshold=float(config.get("intertidal_reference_threshold", 0.5)),
            rule=str(config.get("intertidal_reference_rule", "threshold")),
        )
        if config.get("intertidal_reference_provenance"):
            intertidal_meta["provenance"] = config["intertidal_reference_provenance"]
        base_water, p_mhw, submergence_meta = derive_intertidal_constrained_water(
            water_stack_arr, valid_stack_arr, intertidal_mask, config
        )
        tide_meta = {
            "source": "intertidal_reference_no_tide_station",
            "vertical_datum": "not_applicable",
            "mhw_source": "intertidal_reference_approximation",
            "product_semantics": "MHW_approx_intertidal_constrained",
        }
        mhw = None
        candidate = base_water.copy()
        warnings.append("无验潮站：成果为潮间带约束的近似平均高潮线，不含潮高或垂直基准")
    elif temporal_mode == "tide_constrained":
        tide_levels, tide_meta = resolve_tide_levels(datetimes, tide_csv, config)
        mhw = float(tide_meta.get("mean_high_water") or config.get("fallback_mhw_m", 0.5))
        if "mean_high_water" not in tide_meta:
            tide_meta["mean_high_water"] = round(mhw, 4)
            warnings.append("无验潮站与潮汐模型资料，平均高潮潮位使用配置兜底值")
        if tide_meta["source"] == "tidal_model":
            warnings.append("无验潮站数据，潮位使用正规潮汐模型（分潮调和常数）")
        elif tide_meta["source"] == "fes2022_model":
            warnings.append("潮位与平均高潮位来自 FES2022b 模型，未经当地实测站校验")
        elif tide_meta["source"] == "station_csv_with_fallback":
            warnings.append("部分成像时刻超出验潮站可插值范围，已按配置回退至潮汐模型或简化分潮")
        elif tide_meta["source"] == "synthetic":
            warnings.append("无验潮站与潮汐模型数据，潮位使用 M2+S2 简化分潮近似（精度受限）")
        if str(tide_meta.get("vertical_datum", "unknown")).strip().lower() in {"", "unknown", "none"}:
            warnings.append("潮位垂直基准未声明，正式成果需核对验潮站或模型基准")
        if tide_meta.get("source", "").startswith("station_csv") and int(tide_meta.get("mhw_days", 0)) < int(config.get("minimum_mhw_days", 29)):
            warnings.append("验潮站用于估计MHW的有效天数不足，平均高潮位需复核")
        if tide_meta.get("mhw_source") == "station_series_daily_highest_proxy":
            warnings.append("未提供官方MHW，当前目标潮位为逐日最高观测均值代理，需复核")
        p_mhw, submergence_meta = fit_submergence(
            water_stack_arr, valid_stack_arr, tide_levels, mhw, config
        )
        candidate = derive_mhw_candidate(p_mhw, frequency, valid_count, config)
        base_water, base_meta = derive_full_land_water(
            p_mhw, frequency, valid_count, config, pixel_area_km2=float(pixel_area_km2)
        )
    else:
        raise ValueError(f"未知 temporal_mode：{temporal_mode}")
    # S2 第二点：输出平均高潮态完整海陆基础栅格（水=1/陆=0），
    # 稳定水域保持水域、稳定陆域（岛屿/两侧陆地）保持陆域，只重判过渡带。
    if temporal_mode == "intertidal_constrained":
        base_meta = dict(submergence_meta)

    ref_transform = reference["transform"]
    ref_crs = reference["crs"]

    base_path = output_root / "基础水体面.tif"
    write_geotiff(
        base_path, base_water.astype(np.uint8), ref_transform, ref_crs,
        nodata=255, tags={"role": "mean_high_water_full_land_water"},
    )
    # 供主项目 bay-boundary 直接消费的“伪 MNDWI”：水体=1，陆地=0
    mndwi_form = np.where(base_water, 1.0, 0.0).astype(np.float32)
    valid_any = valid_stack_arr.any(axis=0)
    mndwi_form[~valid_any] = -9999.0
    # 潮位概率决定水陆符号，多年中值 MNDWI 保留内部光谱纹理。水陆两类被
    # 强制分置于 0 两侧，供下游按 classification_threshold=0 稳定复现。
    values_stack = np.stack(mndwi_stack, axis=0).astype(np.float32)
    import warnings as _warnings

    with np.errstate(all="ignore"), _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        median_mndwi = np.nanmedian(values_stack, axis=0)
    probability_weight = float(config.get("synthetic_probability_weight", 0.75))
    spectral_weight = float(config.get("synthetic_spectral_weight", 0.25))
    weight_total = max(probability_weight + spectral_weight, 1e-6)
    probability_weight /= weight_total
    spectral_weight /= weight_total
    class_margin = abs(float(config.get("synthetic_class_margin", 0.2)))
    synthetic_mndwi = np.full(frequency.shape, -9999.0, dtype=np.float32)
    probability = np.where(np.isfinite(p_mhw), p_mhw, frequency)
    probability = np.clip(probability, 0.0, 1.0)
    signed_probability = 2.0 * probability - 1.0
    spectral = np.clip(np.nan_to_num(median_mndwi, nan=0.0), -1.0, 1.0)
    body = probability_weight * signed_probability + spectral_weight * spectral
    body[base_water] = np.maximum(body[base_water], class_margin)
    body[~base_water] = np.minimum(body[~base_water], -class_margin)
    body = np.clip(body, -1.0, 1.0).astype(np.float32)
    synthetic_mndwi[valid_any] = body[valid_any]
    mndwi_path = output_root / "基础水体面_MNDWI形式.tif"
    write_geotiff(
        mndwi_path, mndwi_form, ref_transform, ref_crs,
        nodata=-9999.0,
        tags={
            "role": "mndwi_form_base_water",
            "classification_threshold": 0.0,
            "water_rule": "value>classification_threshold",
        },
    )
    tide_mndwi_path = output_root / "潮位约束合成MNDWI.tif"
    write_geotiff(
        tide_mndwi_path, synthetic_mndwi, ref_transform, ref_crs,
        nodata=-9999.0,
        tags={
            "role": "tide_constrained_synthetic_mndwi",
            "product_type": "intertidal_constrained_mhw_approx_index" if temporal_mode == "intertidal_constrained" else "tide_constrained_mhw_proxy_index",
            "classification_threshold": 0.0,
            "water_rule": "value>classification_threshold",
            "mean_high_water_m": "not_applicable" if mhw is None else round(mhw, 4),
            "tide_source": tide_meta.get("source", "unknown"),
        },
    )
    freq_path = output_root / "水体频率.tif"
    frequency_output = np.where(valid_count > 0, frequency, -9999.0).astype(np.float32)
    write_geotiff(freq_path, frequency_output, ref_transform, ref_crs, nodata=-9999.0)
    valid_count_path = output_root / "有效观测次数.tif"
    write_geotiff(
        valid_count_path, valid_count.astype(np.uint16), ref_transform, ref_crs,
        nodata=0,
    )
    pmhw_path = output_root / "平均高潮淹没概率.tif"
    write_geotiff(
        pmhw_path, np.nan_to_num(p_mhw, nan=-9999.0), ref_transform, ref_crs,
        nodata=-9999.0,
    )
    uncertainty_low = float(config.get("mhw_uncertainty_low", 0.25))
    uncertainty_high = float(config.get("mhw_uncertainty_high", 0.75))
    uncertainty = (
        np.isfinite(p_mhw)
        & (p_mhw >= uncertainty_low)
        & (p_mhw <= uncertainty_high)
    )
    uncertainty_path = output_root / "平均高潮线不确定带.tif"
    write_geotiff(
        uncertainty_path, uncertainty.astype(np.uint8), ref_transform, ref_crs,
        nodata=255,
    )
    aquaculture_count = (aquaculture_stack_arr & valid_stack_arr).sum(axis=0)
    aquaculture_frequency = np.zeros_like(frequency, dtype=np.float32)
    np.divide(
        aquaculture_count.astype(np.float32),
        valid_count.astype(np.float32),
        out=aquaculture_frequency,
        where=valid_count > 0,
    )
    aquaculture_path = output_root / "养殖塘出现频率.tif"
    write_geotiff(
        aquaculture_path,
        np.where(valid_count > 0, aquaculture_frequency, -9999.0),
        ref_transform,
        ref_crs,
        nodata=-9999.0,
    )

    # 岸线矢量（从掩膜边界提取）
    shoreline_path, mhw_line_path = _extract_shorelines(
        base_water,
        candidate,
        ref_transform,
        ref_crs,
        output_root,
        config,
    )

    # ---------------- 结果契约与预览 ----------------
    payload: dict[str, Any] = {
        "schema": "temporal_tide_constrained_v2",
        "bay_name": str(bay_name or Path(scene_input).name),
        "status": "PASS",
        "scene_input": str(scene_input),
        "scene_count_total": len(records),
        "scene_count_used": len(periods),
        "scene_count_skipped": len(skipped),
        "skipped": skipped,
        "periods": periods,
        "s1": {
            "method": "MNDWI + adaptive_threshold + bounded_morphology + aquaculture_removal + multispectral_refinement(B2/B3/B4/B5/B8/B11/B12)",
            "index": str(config.get("water_index", "MNDWI")),
            "max_cloud_percent": max_cloud,
            "min_valid_fraction": min_valid_fraction,
            "pixel_area_km2": float(pixel_area_km2),
        },
        "s2": {
            "frequency_pixels": int(np.count_nonzero(valid_count > 0)),
            "mean_frequency": round(float(frequency[frequency >= 0].mean()), 6)
            if (frequency >= 0).any()
            else 0.0,
            "tide": tide_meta,
            "submergence": submergence_meta,
            "base_water": base_meta,
            "temporal_mode": temporal_mode,
            "intertidal_reference": intertidal_meta,
        },
        "artifacts": {
            "full_land_water_raster": str(base_path),
            "base_water_surface": str(base_path),
            "mndwi_form": str(mndwi_path),
            "tide_mndwi": str(tide_mndwi_path),
            "water_frequency": str(freq_path),
            "valid_observation_count": str(valid_count_path),
            "p_mhw": str(pmhw_path),
            "mhw_uncertainty_band": str(uncertainty_path),
            "aquaculture_frequency": str(aquaculture_path),
            "base_shoreline": str(shoreline_path),
            "mhw_candidate_line": str(mhw_line_path),
            "masks_dir": str(mask_dir),
        },
        "warnings": warnings,
        "runtime_s": round(time.time() - started, 3),
    }
    if not base_water.any():
        payload["status"] = "FAILED"
        warnings.append("基础水体面为空")
    elif len(warnings) or skipped:
        payload["status"] = "REVIEW"
    payload["warnings"] = list(dict.fromkeys(warnings))

    result_path = output_root / "result.json"
    payload["result_json"] = write_json(result_path, payload)

    try:
        preview_path = output_root / f"{safe_name(bay_name or 'scene')}_S1S2_预览.png"
        create_preview(
            frequency,
            base_water,
            p_mhw,
            shoreline_path,
            ref_transform,
            preview_path,
            title=str(bay_name or Path(scene_input).name),
        )
        payload["artifacts"]["preview"] = str(preview_path)
        payload["preview_path"] = str(preview_path)
        write_json(result_path, payload)
    except Exception as error:
        warnings.append(f"预览图生成失败：{type(error).__name__}: {error}")
        payload["warnings"] = list(dict.fromkeys(warnings))
        write_json(result_path, payload)
    return payload


def _parse_moment(value: str) -> datetime | None:
    try:
        from .tide import _parse_time
        return _parse_time(value)
    except Exception:
        return None


def _extract_shorelines(
    base_water: np.ndarray,
    candidate: np.ndarray,
    transform: Any,
    crs: Any,
    output_root: Path,
    config: Mapping[str, Any],
) -> tuple[str, str]:
    """从基础水体面与平均高潮线候选提取边界矢量（simplify 平滑）。"""
    tolerance = float(config.get("shoreline_simplify_m", 0.0))
    line_candidate = _mask_boundary_lines(candidate, transform, tolerance)
    line_base = _mask_boundary_lines(base_water, transform, tolerance)
    base_path = write_geojson_shapefile(
        output_root / "基础岸线.shp",
        [line_base] if line_base is not None else [],
        crs,
        columns={"role": ["base_shoreline"]},
    )
    mhw_path = write_geojson_shapefile(
        output_root / "平均高潮线候选.shp",
        [line_candidate] if line_candidate is not None else [],
        crs,
        columns={"role": ["mhw_candidate"]},
    )
    return base_path, mhw_path


def _mask_boundary_lines(
    mask: np.ndarray, transform: Any, tolerance_m: float
) -> Any | None:
    from rasterio.features import shapes as raster_shapes
    from shapely.geometry import shape as shapely_shape
    from shapely.ops import unary_union

    if not mask.any():
        return None
    polygons = [
        shapely_shape(geom)
        for geom, value in raster_shapes(mask.astype(np.uint8), mask=mask, transform=transform)
        if value == 1
    ]
    if not polygons:
        return None
    union = unary_union([item for item in polygons if item.geom_type in ("Polygon", "MultiPolygon")])
    if union.is_empty:
        return None
    boundary = union.boundary
    if tolerance_m and tolerance_m > 0:
        boundary = boundary.simplify(tolerance_m)
    return boundary
