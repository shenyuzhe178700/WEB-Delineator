# -*- coding: utf-8 -*-
"""
单个海湾边界提取：纯岬角湾口线 + 突出性优先版
============================================================
目标：解决最终边界混入影像裁剪边、polygon 外环斜线、湾口线不能稳定连接海岸线的问题。

核心原则：
1. 最终边界只由两类线组成：
   - 湾口线：两个岬角点直连，最高优先级；
   - 湾内真实水陆交界线：从水体侧岸线像元提取，不直接使用 polygon.boundary。
2. 严格过滤影像边缘，避免裁剪框边界进入最终结果。
3. 湾口线只能由真实海岸线上的两个突出岬角点连线生成；PCA 只辅助分侧，绝不作为最终线。
4. 输出最终海湾边界 shp，同时输出调试图层，便于检查。

依赖：
pip install rasterio shapely scikit-image pyshp pyproj numpy scipy

使用：
修改 MNDWI_TIF、OUTPUT_ROOT、BAY_NAME 后直接运行。
"""

from __future__ import annotations

import os
import re
import math
import time
import traceback
import gc
import csv
from pathlib import Path
from collections import deque

import numpy as np
import rasterio
import shapefile
from rasterio.features import shapes, rasterize
from shapely.geometry import shape, LineString, MultiLineString, Point, Polygon, GeometryCollection
from shapely.ops import unary_union, nearest_points
from skimage import measure, morphology
from skimage.filters import threshold_otsu
from pyproj import Geod

try:
    from scipy.ndimage import binary_dilation, binary_erosion, uniform_filter1d, label as ndi_label
except Exception:
    binary_dilation = None
    binary_erosion = None
    uniform_filter1d = None
    ndi_label = None

GEOD = Geod(ellps="WGS84")

# =========================================================
# 1. 输入输出路径
# =========================================================
INPUT_DIR = Path(os.environ.get("INPUT_DIR", "data"))
OUTPUT_ROOT = Path(os.environ.get(
    "OUTPUT_ROOT",
    os.environ.get("BASE_OUT_DIR", "outputs/headland_base")
))
SINGLE_MNDWI_TIF = os.environ.get("INPUT_MNDWI_TIF") or os.environ.get("MNDWI_TIF")
SINGLE_BAY_NAME = os.environ.get("BAY_NAME")

# 自动批量：默认处理 INPUT_DIR 下所有 tif/tiff。
# 若只想测试单个文件，可在 main() 里临时改 tif_files 列表。
PARALLEL_WORKERS = int(os.environ.get("PARALLEL_WORKERS", "1"))  # Windows 建议先用 1；内存足够可改 2，但大影像不建议过高。

# =========================================================
# 2. 参数区
# =========================================================
# 水体阈值：最终阈值 = Otsu + mndwi_offset
mndwi_offset = -0.08
min_water_size = 300
hole_size = 12000
closing_radius = 1
opening_radius = 1

# 外海边识别
edge_water_ratio_th = 0.25
use_all_boundary_water_if_no_edge = True

# 距离场与湾口搜索
core_q = 0.70                  # 主湾核心取远离外海的水体分位数
mouth_low_q = 0.08             # 湾口搜索下限，避免过外海
mouth_high_q = 0.65            # 湾口搜索上限，避免切进内湾
smooth_window = 9
min_bay_ratio = 0.06           # 主湾主体至少占外海连通水体比例
max_bay_ratio = 0.75           # 防止把外海全部圈入

# 岬角端点搜索
headland_buffer_px = 70        # 只限定在 PCA 候选断面周围一定距离；速度优先建议 50~80
headland_end_q = 0.22          # 左右两端候选比例，适当放宽
min_cut_pixels = 6
max_mouth_expand_ratio = 3.0   # 湾口线长度相对初始断面最大扩张倍数

# 突出岬角识别：突出性最高，外海性只是弱加分
protrusion_radius_px = 12      # 局部窗口半径，用于判断陆地突出程度
headland_topk_each_side = 35   # 每侧保留前 N 个候选点做组合评分；越小越快
min_mouth_water_ratio = 0.30   # 岬角连线应主要跨过水体，允许少量穿岛/陆地
min_mouth_proj_span_factor = 0.65  # 两岬角投影跨度至少达到切口跨度的比例
headland_endpoint_edge_exclude_px = 10  # 湾口岬角端点不得贴近影像裁剪边
mouth_line_edge_ratio_max = 0.03        # 湾口线采样点贴图幅边的最大比例
mouth_center_dist_norm_max = 0.28       # 初始切口中心到湾口线的归一化距离上限
mouth_length_ratio_target = 1.35        # 湾口线长度相对初始切口的偏好值
mouth_length_ratio_penalty = 0.35       # 长口门惩罚权重
mouth_endpoint_cut_dist_ratio_max = 0.80  # 湾口端点到当前切口的最大距离/搜索缓冲
max_mouth_length_km = float(os.environ.get("MAX_MOUTH_LENGTH_KM", "30.0"))
ENABLE_MOUTH_TOPOLOGY_VALIDATION = os.environ.get("ENABLE_MOUTH_TOPOLOGY_VALIDATION", "1") != "0"
MOUTH_TRIAL_AREA_INIT_RATIO_MAX = float(os.environ.get("MOUTH_TRIAL_AREA_INIT_RATIO_MAX", "2.40"))
MOUTH_TRIAL_AREA_TOTAL_RATIO_MAX = float(os.environ.get("MOUTH_TRIAL_AREA_TOTAL_RATIO_MAX", "0.58"))
MOUTH_TRIAL_AREA_SCALE_MAX = float(os.environ.get("MOUTH_TRIAL_AREA_SCALE_MAX", "2.80"))
ALLOW_WEAK_TOPOLOGY_MOUTH = os.environ.get("ALLOW_WEAK_TOPOLOGY_MOUTH", "1") != "0"
MOUTH_TRIAL_AREA_SCALE_WEAK_MAX = float(os.environ.get("MOUTH_TRIAL_AREA_SCALE_WEAK_MAX", "4.20"))
MOUTH_TRIAL_EDGE_RATIO_MAX = float(os.environ.get("MOUTH_TRIAL_EDGE_RATIO_MAX", "0.015"))
ENABLE_LOCAL_CUT_ENDPOINT_MOUTH = os.environ.get("ENABLE_LOCAL_CUT_ENDPOINT_MOUTH", "1") != "0"
LOCAL_ENDPOINT_BAND_FACTOR = float(os.environ.get("LOCAL_ENDPOINT_BAND_FACTOR", "0.34"))
LOCAL_ENDPOINT_TOPK = int(os.environ.get("LOCAL_ENDPOINT_TOPK", "45"))
LOCAL_ENDPOINT_MAX_DIST_FACTOR = float(os.environ.get("LOCAL_ENDPOINT_MAX_DIST_FACTOR", "1.35"))
ENABLE_NECK_ENDPOINT_MOUTH = os.environ.get("ENABLE_NECK_ENDPOINT_MOUTH", "1") != "0"
NECK_ENDPOINT_TOPK = int(os.environ.get("NECK_ENDPOINT_TOPK", "36"))
NECK_ENDPOINT_MAX_DIST_FACTOR = float(os.environ.get("NECK_ENDPOINT_MAX_DIST_FACTOR", "2.60"))
NECK_MIN_MOUTH_WATER_RATIO = float(os.environ.get("NECK_MIN_MOUTH_WATER_RATIO", "0.22"))
AUTO_SELECT_MOUTH_SIDE = os.environ.get("AUTO_SELECT_MOUTH_SIDE", "1") != "0"
MOUTH_SIDE_EDGE_RATIO_WEIGHT = float(os.environ.get("MOUTH_SIDE_EDGE_RATIO_WEIGHT", "4.0"))
MOUTH_SIDE_REFERENCE_WEIGHT = float(os.environ.get("MOUTH_SIDE_REFERENCE_WEIGHT", "1.2"))
MOUTH_SIDE_AREA_TARGET_RATIO = float(os.environ.get("MOUTH_SIDE_AREA_TARGET_RATIO", "0.30"))

# 岬角点附近岸线强制保留，解决岬角点在旧 bay_mask 外导致边界断开
headland_anchor_px = 10
# 方案1：湾口线附近真实岸线额外保留半径，解决岬角端点孤立/断裂
mouth_coast_buffer_px = 25

# 速度优化参数
initial_mouth_search_step = 2      # 初始湾口距离层搜索步长，1最精细，2~3更快
mouth_opt_search_step = 3          # 外扩优化搜索步长，建议 2~4
max_search_zone_candidates = 2600  # 岬角候选岸线点上限；过大运行慢，过小可能漏岬角
line_sample_n = 120                # 岬角连线水体比例采样数；原 240，降低可提速
cut_distance_block = 1000          # 候选点到切口距离分块计算大小

# 最终边界过滤
image_edge_filter_px = 2       # 过滤距离影像边界 <= 2 像元的线段
endpoint_connector_px = 12     # 湾口端点与海岸线小缝隙补线最大距离
mouth_side_clip_tolerance_px = 2.0  # 最终输出前按湾口线分侧裁剪：允许保留贴近湾口线的海湾侧边界

# 新方案：湾口线先作为阻断带切断水体，再从封闭后的海湾水体提取海岸线
mouth_barrier_width_px = 3        # 湾口线栅格化阻断带宽度，100m 数据建议 2~3
mouth_jag_remove_px = 2.5         # 提取 final_bay 海岸线时，删除湾口线附近栅格锯齿边
final_bay_side_tolerance_px = 2.0  # 湾口线分侧保留海湾侧水体的容差
final_coast_near_px = 1           # final_bay 外扩邻域，用于提取水陆交界

# 新增：借鉴“先闭合 polygon，再输出边界”的思路
# 目的：最终边界不再由散线拼接，而由 final_bay polygon 的外边界直接生成，天然闭合。
OUTPUT_CLOSED_POLYGON_BOUNDARY = True
WRITE_FINAL_POLYGON = True

# 河口/河道/潮沟剔除：在湾口线阻断后、polygonize 前执行
remove_estuary_channels = True
estuary_open_radius_px = 2       # 腐蚀半径；100m数据建议 1~3，越大越容易切断狭长河道
estuary_restore_radius_px = 3    # 膨胀恢复半径；一般 >= open_radius
estuary_keep_components = 1      # 保留主海湾主体连通域数量，默认1
estuary_hole_size = 5000

# 滩涂、潮沟和水产养殖塘岸线规则化。
# 只在“少量面积带来大量周长”的细碎岸线场景触发；普通自然岸线保持原样。
coastal_fringe_regularization = True
coastal_fringe_probe_radius_px = 2
coastal_fringe_max_radius_px = 12
coastal_fringe_radius_scene_ratio = 0.009
coastal_fringe_min_complexity = 10.0
coastal_fringe_min_probe_perimeter_gain = 0.12
coastal_fringe_max_probe_area_loss = 0.06
coastal_fringe_max_area_loss = 0.13
# 旧核心区可能把滩涂养殖塘本身纳入深水核心，因此不能要求近乎100%保留；
# 与13%的总面积损失上限共同约束时，0.84仍能保护主湾主体。
coastal_fringe_min_core_retention = 0.84
coastal_fringe_min_final_perimeter_gain = 0.18
coastal_fringe_area_loss_weight = 1.35
coastal_fringe_simplify_radius_ratio = 0.25
coastal_fringe_max_simplify_px = 3.0
coastal_fringe_max_simplify_change_ratio = 0.02

# 大片养殖塘/湿地马赛克岸带。它与“小面积换大量周长”的细碎岸线
# 入口相互独立：仅在低置信水体占比高、碎片密度高且高置信开放水体
# 仍形成单一主体时触发。
coastal_mosaic_regularization = True
coastal_mosaic_min_low_confidence_ratio = 0.14
coastal_mosaic_min_component_density_per_k = 12.0
coastal_mosaic_max_largest_low_component_share = 0.25
coastal_mosaic_min_high_main_share = 0.85
coastal_mosaic_max_area_loss = 0.20
coastal_mosaic_min_core_retention = 0.80
coastal_mosaic_max_low_confidence_ratio = 0.095

simplify_tolerance = 0.00005   # WGS84 下约 5m，100m数据可设 0.00005~0.0001

# 输出调试图层
WRITE_DEBUG = False   # 内存不足时建议关闭；需要检查中间结果再改 True


# =========================================================
# 3. 基础工具
# =========================================================
def safe_name(name: str) -> str:
    name = re.sub(r"_?MNDWI_?100m$", "", name, flags=re.I)
    name = re.sub(r"_?MNDWI$", "", name, flags=re.I)
    return name.strip("_ -") or name


def remove_small_objects(mask: np.ndarray, size: int) -> np.ndarray:
    try:
        return morphology.remove_small_objects(mask.astype(bool), min_size=size)
    except TypeError:
        return morphology.remove_small_objects(mask.astype(bool), max_size=size)


def remove_small_holes(mask: np.ndarray, size: int) -> np.ndarray:
    try:
        return morphology.remove_small_holes(mask.astype(bool), area_threshold=size)
    except TypeError:
        return morphology.remove_small_holes(mask.astype(bool), max_size=size)


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """内存友好膨胀：避免 morphology.disk 大结构元素一次性产生大临时数组。"""
    if radius <= 0:
        return mask.astype(bool, copy=False)
    out = mask.astype(bool, copy=True)
    if binary_dilation is not None:
        # 使用 iterations 交给 scipy 内部处理，避免 Python 循环反复生成临时数组。
        return binary_dilation(out, structure=np.ones((3, 3), dtype=bool), iterations=int(radius))
    for _ in range(int(radius)):
        out = morphology.binary_dilation(out)
    return out


def erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool, copy=False)
    out = mask.astype(bool, copy=True)
    if binary_erosion is not None:
        return binary_erosion(out, structure=np.ones((3, 3), dtype=bool), iterations=int(radius))
    for _ in range(int(radius)):
        out = morphology.binary_erosion(out)
    return out


def smooth1d(arr: np.ndarray, window: int) -> np.ndarray:
    arr = arr.astype(float)
    if window <= 1:
        return arr
    if uniform_filter1d is not None:
        return uniform_filter1d(arr, size=window, mode="nearest")
    k = np.ones(window, dtype=float) / window
    return np.convolve(arr, k, mode="same")


def geodesic_line_length_m(geom) -> float:
    if geom is None or getattr(geom, "is_empty", True):
        return 0.0
    if geom.geom_type == "LineString":
        coords = list(geom.coords)
        if len(coords) < 2:
            return 0.0
        xs, ys = zip(*coords)
        return abs(GEOD.line_length(xs, ys))
    if geom.geom_type in ("MultiLineString", "GeometryCollection"):
        return sum(geodesic_line_length_m(g) for g in geom.geoms)
    return 0.0


def geodesic_polygon_area_m2(poly) -> float:
    if poly is None or poly.is_empty:
        return 0.0
    if poly.geom_type == "MultiPolygon":
        return sum(geodesic_polygon_area_m2(g) for g in poly.geoms)
    area, _ = GEOD.geometry_area_perimeter(poly)
    return abs(area)


def collect_lines(geom):
    if geom is None:
        return []
    if isinstance(geom, (list, tuple)):
        out = []
        for g in geom:
            out.extend(collect_lines(g))
        return out
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom] if len(geom.coords) >= 2 else []
    if geom.geom_type in ("MultiLineString", "GeometryCollection"):
        out = []
        for g in geom.geoms:
            out.extend(collect_lines(g))
        return out
    return []


def pixel_size(transform) -> float:
    vals = [abs(float(transform.a)), abs(float(transform.e))]
    vals = [v for v in vals if v > 0]
    return max(vals) if vals else 0.001


def xy_to_rc(x, y, transform, shape_hw):
    try:
        r, c = rasterio.transform.rowcol(transform, float(x), float(y))
        h, w = shape_hw
        if 0 <= r < h and 0 <= c < w:
            return int(r), int(c)
    except Exception:
        pass
    return None


def rc_to_xy(rows, cols, transform):
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    return np.column_stack([np.asarray(xs), np.asarray(ys)])


def near_image_edge_xy(x, y, transform, shape_hw, edge_px=image_edge_filter_px) -> bool:
    rc = xy_to_rc(x, y, transform, shape_hw)
    if rc is None:
        return True
    r, c = rc
    h, w = shape_hw
    return r <= edge_px or c <= edge_px or r >= h - 1 - edge_px or c >= w - 1 - edge_px


# =========================================================
# 4. 水体、外海连通、距离场
# =========================================================
def extract_water(mndwi_tif: str):
    with rasterio.open(mndwi_tif) as src:
        arr = src.read(1).astype("float32")
        transform = src.transform
        crs = src.crs
        nodata = src.nodata
        profile = src.profile

    if crs is None or crs.to_epsg() != 4326:
        raise ValueError("请先将 MNDWI 影像重投影到 EPSG:4326。")

    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    if valid.sum() == 0:
        raise RuntimeError("影像中没有有效像元。")

    th = float(threshold_otsu(arr[valid])) + float(mndwi_offset)
    water = (arr > th) & valid
    water = remove_small_objects(water, min_water_size)
    water = remove_small_holes(water, hole_size)
    if closing_radius > 0:
        water = morphology.closing(water, morphology.disk(closing_radius))
    if opening_radius > 0:
        water = morphology.opening(water, morphology.disk(opening_radius))
    water = water.astype(bool, copy=False)
    del arr, valid
    gc.collect()
    return water, transform, crs, profile, th


def find_ocean_seed(water: np.ndarray):
    h, w = water.shape
    ratios = {
        "left": water[:, 0].mean(),
        "right": water[:, -1].mean(),
        "top": water[0, :].mean(),
        "bottom": water[-1, :].mean(),
    }
    edges = [k for k, v in ratios.items() if v >= edge_water_ratio_th]
    if not edges:
        edges = [max(ratios, key=ratios.get)]

    seed = np.zeros_like(water, dtype=bool)
    if "left" in edges:
        seed[:, 0] = water[:, 0]
    if "right" in edges:
        seed[:, -1] = water[:, -1]
    if "top" in edges:
        seed[0, :] = water[0, :]
    if "bottom" in edges:
        seed[-1, :] = water[-1, :]

    if seed.sum() == 0 and use_all_boundary_water_if_no_edge:
        seed[:, 0] |= water[:, 0]
        seed[:, -1] |= water[:, -1]
        seed[0, :] |= water[0, :]
        seed[-1, :] |= water[-1, :]
    return seed, edges, ratios


def bfs_water_distance(water: np.ndarray, seed: np.ndarray) -> np.ndarray:
    water = water.astype(bool)
    seed = seed.astype(bool) & water
    h, w = water.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    q = deque()
    ys, xs = np.where(seed)
    for r, c in zip(ys.tolist(), xs.tolist()):
        dist[r, c] = 0
        q.append((r, c))
    if not q:
        raise RuntimeError("没有外海种子像元，请检查裁剪范围边缘是否接触外海。")

    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1
        for dr, dc in neigh:
            rr, cc = r + dr, c + dc
            if rr < 0 or rr >= h or cc < 0 or cc >= w:
                continue
            if not water[rr, cc] or dist[rr, cc] >= 0:
                continue
            dist[rr, cc] = nd
            q.append((rr, cc))
    return dist


def component_containing(mask: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    """取包含 seed_mask 的连通域。用 scipy.ndimage.label，避免 skimage 默认 int64 label 占用过大。"""
    m = mask.astype(bool, copy=False)
    if ndi_label is not None:
        structure = np.ones((3, 3), dtype=np.uint8)
        lab, nlab = ndi_label(m, structure=structure)
        if nlab == 0:
            return np.zeros_like(m, dtype=bool)
        ids = lab[seed_mask.astype(bool, copy=False)]
        ids = ids[ids > 0]
        if ids.size == 0:
            del lab
            return np.zeros_like(m, dtype=bool)
        cid = int(np.bincount(ids.astype(np.int64)).argmax())
        out = (lab == cid)
        del lab, ids
        return out
    lab = measure.label(m, connectivity=2)
    ids = lab[seed_mask.astype(bool, copy=False)]
    ids = ids[ids > 0]
    if ids.size == 0:
        return np.zeros_like(m, dtype=bool)
    cid = int(np.bincount(ids).argmax())
    out = lab == cid
    del lab, ids
    return out


# =========================================================
# 5. 主湾主体和湾口线识别
# =========================================================
def choose_core(ocean_water: np.ndarray, dist: np.ndarray) -> np.ndarray:
    d = dist[ocean_water & (dist >= 0)]
    if d.size == 0:
        raise RuntimeError("外海连通水体为空。")
    qd = int(np.quantile(d, core_q))
    core = ocean_water & (dist >= qd)
    core = remove_small_objects(core, max(50, min_water_size))
    lab = measure.label(core, connectivity=2)
    if lab.max() == 0:
        qd = int(np.quantile(d, 0.60))
        core = ocean_water & (dist >= qd)
        lab = measure.label(core, connectivity=2)
    if lab.max() == 0:
        raise RuntimeError("未能识别主湾核心区，可降低 core_q。")
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == int(np.argmax(counts))


def choose_initial_mouth(ocean_water: np.ndarray, dist: np.ndarray, core: np.ndarray):
    valid = ocean_water & (dist >= 0)
    ds = dist[valid]
    maxd = int(ds.max())
    hist = np.bincount(ds.astype(np.int32), minlength=maxd + 1).astype(float)
    hist_s = smooth1d(hist, smooth_window)

    low = max(2, int(np.quantile(ds, mouth_low_q)))
    high = int(np.quantile(ds, mouth_high_q))
    if core.any():
        high = min(high, int(dist[core].min()) - 2)
    if high <= low:
        low, high = max(2, int(maxd * 0.08)), max(3, int(maxd * 0.60))

    total = float(valid.sum())
    best_t, best_score = None, None
    for t in range(low, high + 1, max(1, int(initial_mouth_search_step))):
        bay = component_containing(valid & (dist >= t), core)
        ratio = bay.sum() / max(total, 1.0)
        if ratio < min_bay_ratio or ratio > max_bay_ratio:
            continue
        pos = (t - low) / max(high - low, 1)
        score = hist_s[t] + abs(pos - 0.40) * hist_s.mean() * 0.45
        if best_score is None or score < best_score:
            best_score, best_t = score, t

    if best_t is None:
        best_t = int(np.quantile(ds, 0.30))
    bay = component_containing(valid & (dist >= best_t), core)
    if bay.sum() == 0:
        raise RuntimeError("初始主湾主体为空。")
    return int(best_t), bay, hist, hist_s


def water_side_coast_mask(water: np.ndarray) -> np.ndarray:
    """水体侧海岸线像元：水体且邻接陆地。"""
    land = ~water.astype(bool)
    return water.astype(bool) & dilate(land, 1)


def get_cut_mask(bay: np.ndarray, ocean_water: np.ndarray, dist: np.ndarray, t: int) -> np.ndarray:
    outside = ocean_water & (~bay) & (dist >= 0)
    cut = bay & dilate(outside, 1)
    near = cut & (np.abs(dist - t) <= max(2, smooth_window))
    if near.sum() >= min_cut_pixels:
        cut = near
    lab = measure.label(cut, connectivity=2)
    if lab.max() > 0:
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        cut = lab == int(np.argmax(counts))
    return cut.astype(bool)


def pca_axis_from_cut(cut: np.ndarray, transform):
    rows, cols = np.where(cut)
    pts = rc_to_xy(rows, cols, transform)
    if pts.shape[0] < 2:
        raise RuntimeError("湾口切口像元不足。")
    center = pts.mean(axis=0)
    pts0 = pts - center
    try:
        _, _, vh = np.linalg.svd(pts0, full_matrices=False)
        axis = vh[0]
    except Exception:
        axis = np.array([1.0, 0.0])
    proj = pts0 @ axis
    p1 = center + axis * proj.min()
    p2 = center + axis * proj.max()
    return center, axis, float(proj.min()), float(proj.max()), LineString([tuple(p1), tuple(p2)])


def nearest_coast_water_dist(rows, cols, dist, water, radius=2):
    """候选岸线点邻近水体的最小水路距离；只作为弱加分，不作为硬约束。"""
    vals = np.full(rows.shape, np.inf, dtype=float)
    h, w = water.shape
    for i, (r, c) in enumerate(zip(rows.tolist(), cols.tolist())):
        r0, r1 = max(0, r - radius), min(h, r + radius + 1)
        c0, c1 = max(0, c - radius), min(w, c + radius + 1)
        local = dist[r0:r1, c0:c1]
        m = water[r0:r1, c0:c1] & (local >= 0)
        if m.any():
            vals[i] = float(local[m].min())
    return vals


def _normalize01(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.any():
        return out
    mn, mx = float(x[finite].min()), float(x[finite].max())
    if mx - mn <= 1e-12:
        out[finite] = 0.5
    else:
        out[finite] = (x[finite] - mn) / (mx - mn)
    return out


def point_to_segment_distance_xy(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-15:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy)


def local_protrusion_scores(rows, cols, water, radius_px=12):
    """
    给真实水陆交界候选点计算“突出岬角”得分。

    核心不是“靠外海”，而是候选点是否处在局部陆地向水体突出的端部：
    - 候选点距局部陆地质心越远，越可能是突出端部；
    - 候选点周围水体越开阔，越可能是岬角；
    - 局部陆地样本太少则降权。
    """
    h, w = water.shape
    land = ~water.astype(bool, copy=False)
    scores = np.zeros(rows.shape, dtype=float)
    rr_grid_cache = {}

    for i, (r, c) in enumerate(zip(rows.tolist(), cols.tolist())):
        r0, r1 = max(0, r - radius_px), min(h, r + radius_px + 1)
        c0, c1 = max(0, c - radius_px), min(w, c + radius_px + 1)
        local_land = land[r0:r1, c0:c1]
        if local_land.sum() < 4:
            continue

        key = local_land.shape
        if key not in rr_grid_cache:
            yy, xx = np.indices(key)
            rr_grid_cache[key] = (yy, xx)
        yy, xx = rr_grid_cache[key]

        ly = yy[local_land] + r0
        lx = xx[local_land] + c0
        cy = float(ly.mean())
        cx = float(lx.mean())

        # 与局部陆地质心距离：突出端部通常离质心更远。
        centroid_dist = math.hypot(r - cy, c - cx) / max(float(radius_px), 1.0)
        centroid_score = min(1.0, centroid_dist)

        # 水体开阔度：候选点周围水体比例越高，越像伸向水体的岬角端部。
        local_water = water[r0:r1, c0:c1]
        openness = float(local_water.mean())

        # 陆地支撑度：窗口里必须有足够陆地，否则可能只是噪声水陆边。
        land_support = min(1.0, float(local_land.sum()) / max((2 * radius_px + 1), 1))

        scores[i] = 0.55 * centroid_score + 0.30 * openness + 0.15 * land_support
    return scores


def line_water_ratio(line: LineString, water: np.ndarray, transform, sample_n=240):
    if line is None or line.is_empty or line.length <= 0:
        return 0.0, 0
    hits, total = 0, 0
    for k in range(sample_n):
        p = line.interpolate((k + 0.5) / sample_n, normalized=True)
        rc = xy_to_rc(p.x, p.y, transform, water.shape)
        if rc is None:
            continue
        total += 1
        if water[rc]:
            hits += 1
    return hits / max(total, 1), total


def line_edge_touch_ratio(line: LineString, shape_hw, transform, sample_n=120, edge_px=2):
    if line is None or line.is_empty or line.length <= 0:
        return 1.0
    hits, total = 0, 0
    for k in range(sample_n):
        p = line.interpolate((k + 0.5) / sample_n, normalized=True)
        total += 1
        if near_image_edge_xy(p.x, p.y, transform, shape_hw, edge_px=edge_px):
            hits += 1
    return hits / max(total, 1)


def select_local_cut_endpoint_mouth_line(
    r,
    c,
    pts,
    proj,
    protr,
    cut_near_dist,
    center,
    axis,
    pmin,
    pmax,
    init_line,
    cut_span,
    active_buffer_px,
    ocean_water,
    transform,
):
    """
    Build a mouth line from coast points closest to the two local cut endpoints.

    This is a stricter, geography-first fallback for open coast bays: the two
    endpoints must sit near the current cut's two ends, not merely at the far
    projection extremes inside a large search buffer.
    """
    if not ENABLE_LOCAL_CUT_ENDPOINT_MOUTH or len(r) == 0:
        return None, None

    init_len = max(geodesic_line_length_m(init_line), 1.0)
    endpoint_a = center + axis * pmin
    endpoint_b = center + axis * pmax
    band = max(cut_span * LOCAL_ENDPOINT_BAND_FACTOR, 1e-9)
    protr_n = _normalize01(protr)

    def local_side(is_left):
        target_proj = pmin if is_left else pmax
        target = endpoint_a if is_left else endpoint_b
        side_mask = np.abs(proj - target_proj) <= band
        idxs = np.where(side_mask)[0]
        if idxs.size == 0:
            return np.array([], dtype=int), np.array([], dtype=float)

        dxy = np.sqrt(np.sum((pts[idxs] - target) ** 2, axis=1))
        endpoint_near = 1.0 - np.clip(dxy / max(init_line.length * 0.55, 1e-12), 0, 1)
        cut_near = 1.0 - np.clip(cut_near_dist[idxs] / max(active_buffer_px * LOCAL_ENDPOINT_MAX_DIST_FACTOR, 1.0), 0, 1)
        score = 2.20 * endpoint_near + 1.25 * cut_near + 1.35 * protr_n[idxs]
        order = np.argsort(score)[::-1]
        keep = order[:min(LOCAL_ENDPOINT_TOPK, order.size)]
        return idxs[keep], score[keep]

    left_idxs, left_scores = local_side(True)
    right_idxs, right_scores = local_side(False)
    if left_idxs.size == 0 or right_idxs.size == 0:
        return None, None

    best = None
    for ii, li in enumerate(left_idxs.tolist()):
        for jj, ri in enumerate(right_idxs.tolist()):
            if li == ri:
                continue
            p1, p2 = pts[li], pts[ri]
            line = LineString([tuple(p1), tuple(p2)])
            if line.is_empty or line.length <= 0:
                continue
            if (
                near_image_edge_xy(p1[0], p1[1], transform, ocean_water.shape, edge_px=headland_endpoint_edge_exclude_px)
                or near_image_edge_xy(p2[0], p2[1], transform, ocean_water.shape, edge_px=headland_endpoint_edge_exclude_px)
            ):
                continue
            if line_edge_touch_ratio(line, ocean_water.shape, transform, sample_n=max(60, line_sample_n // 2), edge_px=headland_endpoint_edge_exclude_px) > mouth_line_edge_ratio_max:
                continue

            mouth_len = geodesic_line_length_m(line)
            if mouth_len / 1000.0 > max_mouth_length_km:
                continue
            len_ratio = mouth_len / init_len
            if len_ratio <= 0 or len_ratio > max_mouth_expand_ratio:
                continue
            if max(float(cut_near_dist[li]), float(cut_near_dist[ri])) > active_buffer_px * LOCAL_ENDPOINT_MAX_DIST_FACTOR:
                continue

            wr, _ = line_water_ratio(line, ocean_water, transform, sample_n=line_sample_n)
            if wr < min_mouth_water_ratio:
                continue
            center_dist = point_to_segment_distance_xy(center[0], center[1], p1[0], p1[1], p2[0], p2[1])
            center_dist_norm = center_dist / max(line.length, 1e-12)
            if center_dist_norm > mouth_center_dist_norm_max:
                continue

            proj_span = abs(float(proj[ri] - proj[li]))
            pair_score = (
                float(left_scores[ii]) + float(right_scores[jj])
                + 0.60 * wr
                - 0.50 * abs(len_ratio - mouth_length_ratio_target)
                - 0.70 * center_dist_norm
            )
            if best is None or pair_score > best[0]:
                best = (pair_score, line, li, ri, wr, len_ratio, proj_span)

    if best is None:
        return None, None

    score, line, li, ri, wr, len_ratio, proj_span = best
    p1, p2 = pts[li], pts[ri]
    info = {
        "snapped": True,
        "method": "local_cut_endpoint_headland_pair",
        "left_xy": (float(p1[0]), float(p1[1])),
        "right_xy": (float(p2[0]), float(p2[1])),
        "pair_score": float(score),
        "left_protrusion": float(protr[li]),
        "right_protrusion": float(protr[ri]),
        "water_ratio": float(wr),
        "length_ratio": float(len_ratio),
        "proj_span_factor": float(proj_span / max(cut_span, 1e-9)),
        "candidate_n": int(len(r)),
        "active_buffer_px": int(active_buffer_px),
        "relaxed_pass": "local_endpoint",
    }
    return line, info


def select_neck_endpoint_mouth_line(
    r,
    c,
    pts,
    proj,
    protr,
    cut_near_dist,
    cut,
    ocean_water,
    transform,
    center,
    axis,
    pmin,
    pmax,
    init_line,
    cut_span,
    active_buffer_px,
):
    if not ENABLE_NECK_ENDPOINT_MOUTH or len(r) == 0:
        return None, None

    init_len = max(geodesic_line_length_m(init_line), 1.0)
    endpoint_a = center + axis * pmin
    endpoint_b = center + axis * pmax
    max_near = max(float(active_buffer_px) * NECK_ENDPOINT_MAX_DIST_FACTOR, 1.0)
    protr_n = _normalize01(protr)

    d_left = np.sqrt(np.sum((pts - endpoint_a) ** 2, axis=1))
    d_right = np.sqrt(np.sum((pts - endpoint_b) ** 2, axis=1))
    cut_near_score = 1.0 - np.clip(cut_near_dist / max_near, 0, 1)
    left_score = 2.80 * (1.0 - np.clip(d_left / max(init_line.length * 0.75, 1e-12), 0, 1)) + 1.40 * cut_near_score + 0.45 * protr_n
    right_score = 2.80 * (1.0 - np.clip(d_right / max(init_line.length * 0.75, 1e-12), 0, 1)) + 1.40 * cut_near_score + 0.45 * protr_n

    left_order = np.argsort(left_score)[::-1][:min(NECK_ENDPOINT_TOPK, len(r))]
    right_order = np.argsort(right_score)[::-1][:min(NECK_ENDPOINT_TOPK, len(r))]
    best = None

    for li in left_order.tolist():
        for ri in right_order.tolist():
            if li == ri:
                continue
            if max(float(cut_near_dist[li]), float(cut_near_dist[ri])) > max_near:
                continue
            p1, p2 = pts[li], pts[ri]
            line = LineString([tuple(p1), tuple(p2)])
            if line.is_empty or line.length <= 0:
                continue
            if (
                near_image_edge_xy(p1[0], p1[1], transform, ocean_water.shape, edge_px=headland_endpoint_edge_exclude_px)
                or near_image_edge_xy(p2[0], p2[1], transform, ocean_water.shape, edge_px=headland_endpoint_edge_exclude_px)
            ):
                continue
            if line_edge_touch_ratio(line, ocean_water.shape, transform, sample_n=max(60, line_sample_n // 2), edge_px=headland_endpoint_edge_exclude_px) > mouth_line_edge_ratio_max:
                continue

            mouth_len = geodesic_line_length_m(line)
            if mouth_len / 1000.0 > max_mouth_length_km:
                continue
            len_ratio = mouth_len / init_len
            if len_ratio <= 0 or len_ratio > max_mouth_expand_ratio:
                continue
            wr, _ = line_water_ratio(line, ocean_water, transform, sample_n=line_sample_n)
            if wr < NECK_MIN_MOUTH_WATER_RATIO:
                continue
            center_dist = point_to_segment_distance_xy(center[0], center[1], p1[0], p1[1], p2[0], p2[1])
            center_dist_norm = center_dist / max(line.length, 1e-12)
            if center_dist_norm > max(mouth_center_dist_norm_max, 0.38):
                continue
            proj_span = abs(float(proj[ri] - proj[li]))
            if proj_span / max(cut_span, 1e-9) < 0.45:
                continue

            length_penalty = max(0.0, len_ratio - 1.15) * 0.80
            pair_score = (
                float(left_score[li]) + float(right_score[ri])
                + 0.75 * wr
                - 0.85 * center_dist_norm
                - length_penalty
                - 0.20 * abs((proj_span / max(cut_span, 1e-9)) - 1.0)
            )
            if best is None or pair_score > best[0]:
                best = (pair_score, line, li, ri, wr, len_ratio, proj_span)

    if best is None:
        return None, None

    score, line, li, ri, wr, len_ratio, proj_span = best
    p1, p2 = pts[li], pts[ri]
    info = {
        "snapped": True,
        "method": "neck_endpoint_headland_pair",
        "left_xy": (float(p1[0]), float(p1[1])),
        "right_xy": (float(p2[0]), float(p2[1])),
        "pair_score": float(score),
        "left_protrusion": float(protr[li]),
        "right_protrusion": float(protr[ri]),
        "water_ratio": float(wr),
        "length_ratio": float(len_ratio),
        "proj_span_factor": float(proj_span / max(cut_span, 1e-9)),
        "candidate_n": int(len(r)),
        "active_buffer_px": int(active_buffer_px),
        "relaxed_pass": "neck_endpoint",
    }
    return line, info


def select_headland_line(cut: np.ndarray, water: np.ndarray, ocean_water: np.ndarray, dist: np.ndarray, transform):
    """
    只输出“真实海岸线上的两个突出岬角点连线”。

    PCA 在这里仅用于：
    1) 给出候选断面的局部方向；
    2) 把真实岸线候选点分成左右两端。

    注意：本函数绝不返回 PCA 线；若找不到两个可靠岬角，直接返回 None。
    """
    center, axis, pmin, pmax, init_line = pca_axis_from_cut(cut, transform)
    init_len = max(geodesic_line_length_m(init_line), 1.0)
    cut_span = max(float(pmax - pmin), 1e-9)

    coast = water_side_coast_mask(ocean_water)
    search_buffers = []
    for scale in (1.0, 1.5, 2.25, 3.0):
        buf = int(round(headland_buffer_px * scale))
        if buf not in search_buffers:
            search_buffers.append(buf)

    r = c = None
    active_buffer_px = int(headland_buffer_px)
    tried_candidates = []
    for buffer_px in search_buffers:
        search_zone = dilate(cut, buffer_px) & coast
        rr, cc = np.where(search_zone)
        tried_candidates.append({"buffer_px": int(buffer_px), "candidate_n": int(rr.size)})
        if rr.size >= 8:
            r, c = rr, cc
            active_buffer_px = int(buffer_px)
            break

    if r is None or c is None:
        last_n = tried_candidates[-1]["candidate_n"] if tried_candidates else 0
        return None, {
            "snapped": False,
            "reason": "真实岸线候选点过少，不能生成岬角湾口线",
            "candidate_n": int(last_n),
            "tried_buffers": tried_candidates,
        }

    pts = rc_to_xy(r, c, transform)
    proj = (pts - center) @ axis

    # 速度优化：候选岸线点过多时，只保留投影两端的代表性点。
    # 这样仍然保留湾口两侧岬角候选，但避免对几万岸线像元逐点计算突出性。
    if r.size > max_search_zone_candidates:
        half = max(50, int(max_search_zone_candidates) // 2)
        order = np.argsort(proj)
        keep_idx = np.unique(np.concatenate([order[:half], order[-half:]]))
        r, c = r[keep_idx], c[keep_idx]
        pts = pts[keep_idx]
        proj = proj[keep_idx]

    left_th = np.quantile(proj, headland_end_q)
    right_th = np.quantile(proj, 1.0 - headland_end_q)
    left_mask = proj <= left_th
    right_mask = proj >= right_th
    if left_mask.sum() == 0 or right_mask.sum() == 0:
        return None, {"snapped": False, "reason": "候选岸线无法分成湾口两侧"}

    # 点级评分：突出性最高；端部性次之；外海性只是弱加分。
    protr = local_protrusion_scores(r, c, ocean_water, radius_px=protrusion_radius_px)
    protr_n = _normalize01(protr)

    dvals = nearest_coast_water_dist(r, c, dist, ocean_water, radius=2)
    ocean_n = 1.0 - _normalize01(dvals)   # dist 小略加分，但权重很低

    # 与切口距离：允许在 PCA 周围一定距离，不要求贴着切口。太远略惩罚。
    cut_rows, cut_cols = np.where(cut)
    if cut_rows.size > 600:
        step = max(1, cut_rows.size // 600)
        cut_rows2, cut_cols2 = cut_rows[::step], cut_cols[::step]
    else:
        cut_rows2, cut_cols2 = cut_rows, cut_cols
    cand_rc = np.column_stack([r, c]).astype(float)
    cut_rc = np.column_stack([cut_rows2, cut_cols2]).astype(float)
    # 分块算最小距离，避免候选多时内存暴涨
    cut_near_dist = np.empty(r.shape, dtype=float)
    block = int(cut_distance_block)
    for s in range(0, cand_rc.shape[0], block):
        e = min(cand_rc.shape[0], s + block)
        diff = cand_rc[s:e, None, :] - cut_rc[None, :, :]
        cut_near_dist[s:e] = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)
    near_score = 1.0 - np.clip(cut_near_dist / max(float(active_buffer_px), 1.0), 0, 1)

    def side_candidates(mask, is_left):
        idxs = np.where(mask)[0]
        pp = proj[idxs]
        if is_left:
            end = pp.max() - pp
        else:
            end = pp - pp.min()
        end_n = _normalize01(end)
        score = (
            2.50 * protr_n[idxs] +
            1.15 * end_n +
            0.55 * near_score[idxs] +
            0.20 * ocean_n[idxs]
        )
        order = np.argsort(score)[::-1]
        keep = order[:min(headland_topk_each_side, order.size)]
        return idxs[keep], score[keep]

    left_idxs, left_scores = side_candidates(left_mask, True)
    right_idxs, right_scores = side_candidates(right_mask, False)
    if left_idxs.size == 0 or right_idxs.size == 0:
        return None, {"snapped": False, "reason": "两侧突出岬角候选为空"}

    best = None
    relaxed_pass = None
    pair_passes = [
        (float(min_mouth_water_ratio), float(min_mouth_proj_span_factor), float(max_mouth_expand_ratio), "strict"),
        (max(0.26, float(min_mouth_water_ratio) - 0.04), max(0.56, float(min_mouth_proj_span_factor) * 0.90), float(max_mouth_expand_ratio) * 1.12, "relaxed"),
        (max(0.22, float(min_mouth_water_ratio) - 0.08), max(0.50, float(min_mouth_proj_span_factor) * 0.80), float(max_mouth_expand_ratio) * 1.25, "wide"),
    ]
    fail_stats = []
    for water_min, span_factor, expand_ratio, pass_name in pair_passes:
        tested_pairs = 0
        span_reject = 0
        length_reject = 0
        water_reject = 0
        edge_reject = 0
        center_reject = 0
        cut_dist_reject = 0
        for ii, li in enumerate(left_idxs.tolist()):
            for jj, ri in enumerate(right_idxs.tolist()):
                if li == ri:
                    continue
                tested_pairs += 1
                p1, p2 = pts[li], pts[ri]
                line = LineString([tuple(p1), tuple(p2)])
                if line.is_empty or line.length <= 0:
                    continue

                if (
                    near_image_edge_xy(p1[0], p1[1], transform, ocean_water.shape, edge_px=headland_endpoint_edge_exclude_px)
                    or near_image_edge_xy(p2[0], p2[1], transform, ocean_water.shape, edge_px=headland_endpoint_edge_exclude_px)
                ):
                    edge_reject += 1
                    continue
                edge_ratio = line_edge_touch_ratio(
                    line,
                    ocean_water.shape,
                    transform,
                    sample_n=max(60, line_sample_n // 2),
                    edge_px=headland_endpoint_edge_exclude_px,
                )
                if edge_ratio > mouth_line_edge_ratio_max:
                    edge_reject += 1
                    continue

                # 两点必须在切口方向上足够分离，避免选到同一局部岸线。
                proj_span = abs(float(proj[ri] - proj[li]))
                if proj_span < cut_span * span_factor:
                    span_reject += 1
                    continue

                mouth_len = geodesic_line_length_m(line)
                if mouth_len / 1000.0 > max_mouth_length_km:
                    length_reject += 1
                    continue
                len_ratio = mouth_len / init_len
                if len_ratio <= 0 or len_ratio > expand_ratio:
                    length_reject += 1
                    continue
                if max(float(cut_near_dist[li]), float(cut_near_dist[ri])) > active_buffer_px * mouth_endpoint_cut_dist_ratio_max:
                    cut_dist_reject += 1
                    continue

                wr, sample_count = line_water_ratio(line, ocean_water, transform, sample_n=line_sample_n)
                if wr < water_min:
                    water_reject += 1
                    continue

                # 线不应过分偏离切口中心，否则可能选到缓冲区外的普通岸线点。
                center_dist = point_to_segment_distance_xy(center[0], center[1], p1[0], p1[1], p2[0], p2[1])
                center_dist_norm = center_dist / max(line.length, 1e-12)
                if center_dist_norm > mouth_center_dist_norm_max:
                    center_reject += 1
                    continue

                # 长度偏好：不追求越长越好，偏向能封闭主湾口的中等长度。
                length_penalty = abs(len_ratio - mouth_length_ratio_target) * mouth_length_ratio_penalty
                pair_score = (
                    float(left_scores[ii]) + float(right_scores[jj]) +
                    0.65 * wr +
                    0.35 * min(1.0, proj_span / max(cut_span, 1e-9)) -
                    0.80 * center_dist_norm -
                    1.10 * edge_ratio -
                    length_penalty
                )
                if best is None or pair_score > best[0]:
                    best = (pair_score, line, li, ri, wr, len_ratio, proj_span)
                    relaxed_pass = pass_name
        fail_stats.append({
            "pass": pass_name,
            "tested_pairs": int(tested_pairs),
            "span_reject": int(span_reject),
            "length_reject": int(length_reject),
            "water_reject": int(water_reject),
            "edge_reject": int(edge_reject),
            "center_reject": int(center_reject),
            "cut_dist_reject": int(cut_dist_reject),
            "water_min": float(water_min),
            "span_factor": float(span_factor),
        })
        if best is not None:
            break

    if best is None:
        local_line, local_info = select_local_cut_endpoint_mouth_line(
            r=r,
            c=c,
            pts=pts,
            proj=proj,
            protr=protr,
            cut_near_dist=cut_near_dist,
            center=center,
            axis=axis,
            pmin=pmin,
            pmax=pmax,
            init_line=init_line,
            cut_span=cut_span,
            active_buffer_px=active_buffer_px,
            ocean_water=ocean_water,
            transform=transform,
        )
        if local_line is not None and local_info is not None:
            local_info["pair_fail_stats"] = fail_stats
            return local_line, local_info

        neck_line, neck_info = select_neck_endpoint_mouth_line(
            r=r,
            c=c,
            pts=pts,
            proj=proj,
            protr=protr,
            cut_near_dist=cut_near_dist,
            cut=cut,
            ocean_water=ocean_water,
            transform=transform,
            center=center,
            axis=axis,
            pmin=pmin,
            pmax=pmax,
            init_line=init_line,
            cut_span=cut_span,
            active_buffer_px=active_buffer_px,
        )
        if neck_line is not None and neck_info is not None:
            neck_info["pair_fail_stats"] = fail_stats
            return neck_line, neck_info

        return None, {
            "snapped": False,
            "reason": "未找到满足突出性、两侧分离和水体穿越比例的岬角对；不回退 PCA 线",
            "candidate_n": int(r.size),
            "left_n": int(left_idxs.size),
            "right_n": int(right_idxs.size),
            "cut_span": float(cut_span),
            "active_buffer_px": int(active_buffer_px),
            "tried_buffers": tried_candidates,
            "pair_fail_stats": fail_stats,
        }

    score, line, li, ri, wr, len_ratio, proj_span = best
    p1, p2 = pts[li], pts[ri]
    return line, {
        "snapped": True,
        "method": "coastline_headland_pair_only",
        "left_xy": (float(p1[0]), float(p1[1])),
        "right_xy": (float(p2[0]), float(p2[1])),
        "pair_score": float(score),
        "left_protrusion": float(protr[li]),
        "right_protrusion": float(protr[ri]),
        "water_ratio": float(wr),
        "length_ratio": float(len_ratio),
        "proj_span_factor": float(proj_span / max(cut_span, 1e-9)),
        "candidate_n": int(r.size),
        "active_buffer_px": int(active_buffer_px),
        "relaxed_pass": relaxed_pass or "strict",
    }


def validate_mouth_candidate_topology(mouth_line, info, valid, core, transform, init_area, total_area, reference_mask=None):
    """
    Rebuild a trial bay from the mouth line and reject geometrically plausible
    but topologically wrong mouth lines. This is the new gate that prevents long
    open-sea diagonals from being accepted just because they cross water.
    """
    if not ENABLE_MOUTH_TOPOLOGY_VALIDATION:
        return True, 0.0, {"enabled": False}

    try:
        trial_bay, _ = final_bay_mask_by_mouth_barrier(valid, core, mouth_line, transform, reference_mask=reference_mask)
        side_info = getattr(final_bay_mask_by_mouth_barrier, "last_side_info", {})
    except Exception as exc:
        return False, -999.0, {"reason": f"trial_bay_failed:{exc}"}

    trial_area_pix = float(trial_bay.sum())
    init_ratio = trial_area_pix / max(float(init_area), 1.0)
    total_ratio = trial_area_pix / max(float(total_area), 1.0)
    trial_poly_area_km2 = geodesic_mask_area_m2(trial_bay, transform) / 1_000_000.0
    mouth_km = geodesic_line_length_m(mouth_line) / 1000.0
    area_scale = mouth_km / max(math.sqrt(max(trial_poly_area_km2, 1e-9)), 1e-9)
    edge_ratio = line_edge_touch_ratio(
        mouth_line,
        valid.shape,
        transform,
        sample_n=max(60, line_sample_n // 2),
        edge_px=headland_endpoint_edge_exclude_px,
    )

    reject_reasons = []
    if init_ratio > MOUTH_TRIAL_AREA_INIT_RATIO_MAX:
        reject_reasons.append("trial_area_expands_too_much_from_initial")
    if total_ratio > MOUTH_TRIAL_AREA_TOTAL_RATIO_MAX:
        reject_reasons.append("trial_area_too_much_of_ocean_water")
    if area_scale > MOUTH_TRIAL_AREA_SCALE_MAX:
        reject_reasons.append("mouth_too_long_for_trial_area")
    if edge_ratio > MOUTH_TRIAL_EDGE_RATIO_MAX:
        reject_reasons.append("mouth_line_too_close_to_image_edge")

    weak_accept_reasons = []
    hard_reject_reasons = list(reject_reasons)
    if (
        ALLOW_WEAK_TOPOLOGY_MOUTH
        and hard_reject_reasons == ["mouth_too_long_for_trial_area"]
        and area_scale <= MOUTH_TRIAL_AREA_SCALE_WEAK_MAX
    ):
        weak_accept_reasons = hard_reject_reasons
        hard_reject_reasons = []

    penalty = (
        max(0.0, init_ratio - 1.0) * 0.35
        + max(0.0, total_ratio - 0.35) * 0.50
        + max(0.0, area_scale - 1.25) * 0.20
        + edge_ratio * 2.0
    )
    detail = {
        "trial_area_pix": int(trial_area_pix),
        "trial_area_km2": round(trial_poly_area_km2, 6),
        "trial_init_ratio": round(init_ratio, 6),
        "trial_total_ratio": round(total_ratio, 6),
        "trial_mouth_area_scale": round(area_scale, 6),
        "trial_mouth_edge_ratio": round(edge_ratio, 6),
        "trial_side_selection": side_info,
        "reject_reasons": reject_reasons,
        "hard_reject_reasons": hard_reject_reasons,
        "weak_accept_reasons": weak_accept_reasons,
        "topology_grade": "C_weak_mouth" if weak_accept_reasons else "strict",
    }
    return len(hard_reject_reasons) == 0, -penalty, detail


def optimize_mouth(ocean_water, dist, core, initial_t, initial_bay, transform):
    """从初始断面向外海侧搜索，选择最稳定的突出岬角连线；不允许 PCA 线回退。"""
    valid = ocean_water & (dist >= 0)
    ds = dist[valid]
    low_limit = int(np.quantile(ds, mouth_low_q))
    total = float(valid.sum())
    init_area = max(float(initial_bay.sum()), 1.0)

    best = None
    fail_infos = []
    search_step = max(1, int(mouth_opt_search_step))
    for t in range(int(initial_t), max(1, low_limit) - 1, -search_step):
        bay = component_containing(valid & (dist >= t), core)
        if bay.sum() == 0:
            continue
        area_ratio_total = bay.sum() / max(total, 1.0)
        area_ratio_init = bay.sum() / init_area
        if area_ratio_total < min_bay_ratio or area_ratio_total > max_bay_ratio:
            continue
        if area_ratio_init > 3.5:
            continue

        cut = get_cut_mask(bay, valid, dist, t)
        if cut.sum() < min_cut_pixels:
            continue

        mouth_line, info = select_headland_line(cut, valid, valid, dist, transform)
        if mouth_line is None or not info.get("snapped", False):
            fail_infos.append({"t": int(t), "reason": info.get("reason", "unknown")})
            continue

        mouth_len = geodesic_line_length_m(mouth_line)
        if mouth_len <= 0:
            continue

        topo_ok, topo_adjust, topo_detail = validate_mouth_candidate_topology(
            mouth_line=mouth_line,
            info=info,
            valid=valid,
            core=core,
            transform=transform,
            init_area=init_area,
            total_area=total,
            reference_mask=bay,
        )
        info["topology_validation"] = topo_detail
        if not topo_ok:
            fail_infos.append({
                "t": int(t),
                "reason": "topology_validation_failed",
                "detail": topo_detail,
            })
            continue

        # 评分：突出岬角线已经通过硬约束，这里只决定哪个距离层更合理。
        outward = (initial_t - t) / max(initial_t - low_limit, 1)
        width_penalty = cut.sum() / max(math.sqrt(init_area), 1.0)
        area_penalty = max(0.0, area_ratio_init - 1.0)
        protr_bonus = 0.25 * (info.get("left_protrusion", 0.0) + info.get("right_protrusion", 0.0))
        water_bonus = 0.80 * info.get("water_ratio", 0.0)
        length_ratio = float(info.get("length_ratio", 1.0) or 1.0)
        length_penalty = max(0.0, length_ratio - mouth_length_ratio_target) * 0.35
        score = protr_bonus + water_bonus + 0.12 * outward - 0.45 * width_penalty - 0.30 * area_penalty - length_penalty + topo_adjust
        if best is None or score > best[0]:
            best = (score, t, bay, mouth_line, cut, info)

    if best is None:
        msg = "未找到可靠的海岸线突出岬角对，已禁止回退 PCA 切线。"
        if fail_infos:
            msg += " 最近失败原因：" + str(fail_infos[:5])
        raise RuntimeError(msg)

    _, t, bay, line, cut, info = best
    return int(t), bay.astype(bool), line, cut, info


# =========================================================
# 6. 用锁定湾口线确定海湾侧，只提取湾内真实海岸线
# =========================================================
# =========================================================
# 6. 用锁定湾口线确定海湾侧，只提取湾内真实海岸线
# =========================================================
def final_bay_mask_by_mouth_line(water: np.ndarray, core: np.ndarray, mouth_line: LineString, transform):
    coords = list(mouth_line.coords)
    if len(coords) < 2:
        raise RuntimeError("湾口线无效。")
    (x1, y1), (x2, y2) = coords[0], coords[-1]
    dx, dy = x2 - x1, y2 - y1
    if abs(dx) + abs(dy) <= 0:
        raise RuntimeError("湾口线长度为 0。")

    rows, cols = np.where(water)
    xs = transform.c + transform.a * (cols + 0.5) + transform.b * (rows + 0.5)
    ys = transform.f + transform.d * (cols + 0.5) + transform.e * (rows + 0.5)
    sign = (xs - x1) * dy - (ys - y1) * dx

    cr, cc = np.where(core & water)
    if cr.size == 0:
        raise RuntimeError("核心区为空，无法判断湾口线内侧。")
    cxs = transform.c + transform.a * (cc + 0.5) + transform.b * (cr + 0.5)
    cys = transform.f + transform.d * (cc + 0.5) + transform.e * (cr + 0.5)
    csign = np.median((cxs - x1) * dy - (cys - y1) * dx)
    if abs(csign) < 1e-15:
        csign = 1.0

    side = np.zeros_like(water, dtype=bool)
    denom = math.sqrt(dx * dx + dy * dy)
    signed_dist = sign / max(denom, 1e-15)
    tol = pixel_size(transform) * 2.0
    keep = (sign * csign >= 0) | (np.abs(signed_dist) <= tol)
    side[rows[keep], cols[keep]] = True
    side &= water
    final = component_containing(side, core)
    if final.sum() == 0:
        raise RuntimeError("根据湾口线未能得到海湾内侧水体。")
    return final.astype(bool)



def rasterize_mouth_barrier(mouth_line: LineString, shape_hw, transform, width_px=3):
    """
    将最终湾口线栅格化为阻断带。

    作用：
    - 让湾口线不只是最后叠加的矢量线；
    - 而是先在水体 mask 中形成一道真正的“切断带”；
    - 后续只保留 core 所在连通水体，从根源避免湾口外海岸线被带入。
    """
    pix = pixel_size(transform)
    width = max(float(width_px) * pix, pix * 1.0)
    try:
        geom = mouth_line.buffer(width, cap_style=2, join_style=2)
        if geom.is_empty:
            geom = mouth_line.buffer(width, cap_style=1, join_style=1)
    except Exception:
        geom = mouth_line

    barrier = rasterize(
        [(geom, 1)],
        out_shape=shape_hw,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)
    return barrier


def mouth_side_mask_like(water: np.ndarray, core: np.ndarray, mouth_line: LineString, transform, tol_px=2.0):
    """
    根据湾口线判断哪一侧为海湾侧，返回水体中的海湾侧 half-plane mask。
    core 所在侧即为海湾侧。
    """
    coords = list(mouth_line.coords)
    if len(coords) < 2:
        raise RuntimeError("湾口线无效，无法分侧。")
    (x1, y1), (x2, y2) = coords[0], coords[-1]
    dx, dy = x2 - x1, y2 - y1
    denom = math.sqrt(dx * dx + dy * dy)
    if denom <= 1e-15:
        raise RuntimeError("湾口线长度为 0，无法分侧。")

    cr, cc = np.where(core & water)
    if cr.size == 0:
        raise RuntimeError("core 与 water 无重叠，无法判断海湾侧。")
    cxs = transform.c + transform.a * (cc + 0.5) + transform.b * (cr + 0.5)
    cys = transform.f + transform.d * (cc + 0.5) + transform.e * (cr + 0.5)
    core_sign = float(np.median((cxs - x1) * dy - (cys - y1) * dx))
    if abs(core_sign) < 1e-15:
        core_sign = 1.0

    rows, cols = np.where(water)
    xs = transform.c + transform.a * (cols + 0.5) + transform.b * (rows + 0.5)
    ys = transform.f + transform.d * (cols + 0.5) + transform.e * (rows + 0.5)
    sign = (xs - x1) * dy - (ys - y1) * dx
    signed_dist = sign / max(denom, 1e-15)
    tol = pixel_size(transform) * float(tol_px)

    side = np.zeros_like(water, dtype=bool)
    keep = (sign * core_sign >= 0) | (np.abs(signed_dist) <= tol)
    side[rows[keep], cols[keep]] = True
    return side & water


def mouth_side_masks(water: np.ndarray, mouth_line: LineString, transform, tol_px=2.0):
    coords = list(mouth_line.coords)
    if len(coords) < 2:
        raise RuntimeError("湾口线无效，无法分侧。")
    (x1, y1), (x2, y2) = coords[0], coords[-1]
    dx, dy = x2 - x1, y2 - y1
    denom = math.sqrt(dx * dx + dy * dy)
    if denom <= 1e-15:
        raise RuntimeError("湾口线长度为 0，无法分侧。")

    rows, cols = np.where(water)
    xs = transform.c + transform.a * (cols + 0.5) + transform.b * (rows + 0.5)
    ys = transform.f + transform.d * (cols + 0.5) + transform.e * (rows + 0.5)
    sign = (xs - x1) * dy - (ys - y1) * dx
    signed_dist = sign / max(denom, 1e-15)
    tol = pixel_size(transform) * float(tol_px)

    pos = np.zeros_like(water, dtype=bool)
    neg = np.zeros_like(water, dtype=bool)
    pos_keep = (sign >= 0) | (np.abs(signed_dist) <= tol)
    neg_keep = (sign <= 0) | (np.abs(signed_dist) <= tol)
    pos[rows[pos_keep], cols[pos_keep]] = True
    neg[rows[neg_keep], cols[neg_keep]] = True
    return pos & water, neg & water


def side_component_candidates(blocked, reference_mask=None, keep_top=4):
    lab = measure.label(blocked.astype(bool), connectivity=2)
    if lab.max() == 0:
        return []
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    order = np.argsort(counts)[::-1][:max(1, keep_top)]
    out = []
    for lid in order:
        if counts[lid] <= 0:
            continue
        comp = lab == int(lid)
        ref_overlap = 0.0
        if reference_mask is not None and reference_mask.any():
            ref_overlap = float(np.sum(comp & reference_mask)) / max(float(np.sum(reference_mask)), 1.0)
        out.append((comp, int(counts[lid]), ref_overlap))
    return out


def choose_bay_side_component(water, barrier, mouth_line, transform, reference_mask=None):
    pos, neg = mouth_side_masks(water, mouth_line, transform, tol_px=final_bay_side_tolerance_px)
    total = max(float(water.sum()), 1.0)
    best = None
    for side_name, side in (("pos", pos), ("neg", neg)):
        blocked = water & side & (~barrier)
        for comp, area_pix, ref_overlap in side_component_candidates(blocked, reference_mask=reference_mask):
            area_ratio = float(area_pix) / total
            try:
                comp_poly = mask_to_polygon(comp, transform)
                edge_ratio = boundary_edge_touch_ratio(
                    polygon_boundary_lines(comp_poly),
                    transform,
                    comp.shape,
                    edge_px=image_edge_filter_px,
                )
            except Exception:
                edge_ratio = 1.0
            area_penalty = abs(area_ratio - MOUTH_SIDE_AREA_TARGET_RATIO)
            score = (
                MOUTH_SIDE_REFERENCE_WEIGHT * ref_overlap
                - area_penalty
                - MOUTH_SIDE_EDGE_RATIO_WEIGHT * edge_ratio
            )
            rec = {
                "side": side_name,
                "area_pix": area_pix,
                "area_ratio": round(area_ratio, 6),
                "reference_overlap": round(ref_overlap, 6),
                "edge_ratio": round(edge_ratio, 6),
                "score": round(score, 6),
            }
            if best is None or score > best[0]:
                best = (score, comp, rec)
    if best is None:
        return None, {"reason": "no_side_component"}
    return best[1].astype(bool), best[2]


def final_bay_mask_by_mouth_barrier(water: np.ndarray, core: np.ndarray, mouth_line: LineString, transform, reference_mask=None):
    """
    新核心方案：湾口线先切断水体，再保留海湾侧 core 连通域。

    流程：
    1. mouth_line 栅格化为 barrier；
    2. 原始水体 water 扣除 barrier，形成被湾口线切断后的水体；
    3. 同时按湾口线分侧，只保留 core 所在海湾侧水体；
    4. 在剩余水体中取包含 core 的连通域，得到 final_bay。

    这样 final_bay 是“湾口线约束后的海湾水体”，后续海岸线只从 final_bay 提取，
    不再从原始 ocean_water 中直接保留海岸线，因此不会把湾口外侧海岸线带入最终边界。
    """
    water = water.astype(bool, copy=False)
    core = core.astype(bool, copy=False)

    barrier = rasterize_mouth_barrier(
        mouth_line,
        water.shape,
        transform,
        width_px=mouth_barrier_width_px,
    )

    if AUTO_SELECT_MOUTH_SIDE:
        selected, side_info = choose_bay_side_component(
            water,
            barrier,
            mouth_line,
            transform,
            reference_mask=reference_mask if reference_mask is not None else core,
        )
        if selected is not None and selected.any():
            final_bay_mask_by_mouth_barrier.last_side_info = side_info
            return selected, barrier

    bay_side = mouth_side_mask_like(
        water,
        core,
        mouth_line,
        transform,
        tol_px=final_bay_side_tolerance_px,
    )

    blocked = water & bay_side & (~barrier)
    seed = core & blocked

    # 如果 barrier 过宽把 core 边缘切掉，尝试用未阻断但同侧的 core 作为连通域种子。
    if seed.sum() == 0:
        seed = core & bay_side
    if seed.sum() == 0:
        raise RuntimeError("湾口线阻断后找不到 core 种子，可减小 mouth_barrier_width_px。")

    final = component_containing(blocked, seed)
    if final.sum() == 0:
        raise RuntimeError("湾口线阻断后未能得到海湾侧连通水体。")

    # 做一次轻微闭合，修复 barrier 与栅格边界带来的单像元小断裂，但不跨过湾口线。
    final = final.astype(bool, copy=False)
    final_bay_mask_by_mouth_barrier.last_side_info = {"side": "core_fallback"}
    return final, barrier



def keep_largest_components_mask(mask: np.ndarray, keep_n: int = 1) -> np.ndarray:
    """保留面积最大的 keep_n 个连通域。"""
    m = mask.astype(bool, copy=False)
    lab = measure.label(m, connectivity=2)
    if lab.max() == 0:
        return np.zeros_like(m, dtype=bool)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    keep_ids = np.argsort(counts)[::-1][:max(1, int(keep_n))]
    return np.isin(lab, keep_ids)


def clean_final_bay_remove_estuary_channels(final_bay: np.ndarray, core: np.ndarray) -> np.ndarray:
    """
    在最终海湾水体 polygonize 之前剔除狭长河口/河道/潮沟。

    逻辑借鉴旧版“敞口型自动2”代码：
    腐蚀 -> 保留主海湾核心连通域 -> 膨胀恢复 -> 回裁原 final_bay。

    这样不会输出散线，而是得到一个更干净的闭合海湾水体面。
    """
    if not remove_estuary_channels:
        return final_bay.astype(bool, copy=False)

    r_open = int(estuary_open_radius_px)
    r_restore = int(estuary_restore_radius_px)
    if r_open <= 0:
        return final_bay.astype(bool, copy=False)

    final_bay = final_bay.astype(bool, copy=False)
    core = core.astype(bool, copy=False)
    selem_open = morphology.disk(r_open)
    eroded = morphology.erosion(final_bay, selem_open)
    if eroded.sum() == 0:
        return final_bay

    # 优先保留与 core 对应的海湾主体；如果 core 在腐蚀后完全消失，则退化为最大水体核心。
    seed = eroded & dilate(core, r_open + 1)
    if seed.sum() > 0:
        main_core = component_containing(eroded, seed)
    else:
        main_core = keep_largest_components_mask(eroded, keep_n=estuary_keep_components)

    if main_core.sum() == 0:
        return final_bay

    selem_restore = morphology.disk(max(r_restore, r_open))
    restored = morphology.dilation(main_core, selem_restore)
    cleaned = restored & final_bay

    # 回裁后再保留与原 core 连通的主体，避免孤立小水体进入。
    seed2 = cleaned & dilate(core, max(r_restore, r_open) + 1)
    if seed2.sum() > 0:
        cleaned = component_containing(cleaned, seed2)
    else:
        cleaned = keep_largest_components_mask(cleaned, keep_n=1)

    cleaned = remove_small_holes(cleaned, estuary_hole_size)
    cleaned = remove_small_objects(cleaned, max(50, min_water_size))
    return cleaned.astype(bool)


def _opened_main_bay_component(mask: np.ndarray, core: np.ndarray, radius: int) -> np.ndarray:
    """切断窄颈附属水体，再按主湾核心恢复海湾主体。"""
    radius = max(1, int(radius))
    eroded = morphology.erosion(mask.astype(bool), morphology.disk(radius))
    if not eroded.any():
        return mask.astype(bool, copy=True)

    seed = eroded & dilate(core.astype(bool), radius + 1)
    if seed.any():
        main = component_containing(eroded, seed)
    else:
        main = keep_largest_components_mask(eroded, keep_n=1)
    if not main.any():
        return mask.astype(bool, copy=True)

    restored = morphology.dilation(main, morphology.disk(radius + 1)) & mask
    seed2 = restored & dilate(core.astype(bool), radius + 2)
    if seed2.any():
        restored = component_containing(restored, seed2)
    else:
        restored = keep_largest_components_mask(restored, keep_n=1)
    return restored.astype(bool)


def regularize_coastal_fringe(
    final_bay: np.ndarray,
    core: np.ndarray,
    *,
    allow: bool = True,
):
    """抑制滩涂、潮沟和养殖塘造成的高曲折岸线。

    算法不识别地物名称，而识别一种稳定的几何特征：附属水体只占很少
    面积，却通过窄颈把大量边界长度带入主湾。先用小半径探测这种特征，
    只有探测通过后才搜索更大半径，并在面积损失、主湾核心保留和周长
    收益约束下选择尺度。因此自然开阔支湾不会仅因岸线弯曲而被截掉。
    """
    mask = final_bay.astype(bool, copy=False)
    area0 = int(mask.sum())
    perimeter0 = float(measure.perimeter(mask, neighborhood=8))
    complexity = float(perimeter0 / max(math.sqrt(area0), 1.0))
    info = {
        "enabled": bool(coastal_fringe_regularization),
        "allowed": bool(allow),
        "applied": False,
        "reason": "not_evaluated",
        "base_area_pixels": area0,
        "base_perimeter_pixels": perimeter0,
        "base_complexity": complexity,
        "selected_radius_px": 0,
        "area_loss_ratio": 0.0,
        "perimeter_reduction_ratio": 0.0,
        "core_retention_ratio": 1.0,
    }
    if not coastal_fringe_regularization:
        info["reason"] = "disabled"
        return mask.copy(), info
    if not allow:
        info["reason"] = "protected_multichannel_geometry"
        return mask.copy(), info
    if area0 <= 0 or perimeter0 <= 0:
        info["reason"] = "empty_mask"
        return mask.copy(), info
    if complexity < float(coastal_fringe_min_complexity):
        info["reason"] = "shoreline_not_fragmented"
        return mask.copy(), info

    probe_radius = max(1, int(coastal_fringe_probe_radius_px))
    scene_cap = max(
        probe_radius,
        int(round(min(mask.shape) * float(coastal_fringe_radius_scene_ratio))),
    )
    max_radius = max(
        probe_radius,
        min(int(coastal_fringe_max_radius_px), scene_cap),
    )
    core_area = max(int(np.sum(mask & core.astype(bool))), 1)

    def evaluate(radius):
        candidate = _opened_main_bay_component(mask, core, radius)
        area = int(candidate.sum())
        perimeter = float(measure.perimeter(candidate, neighborhood=8))
        area_loss = float(max(0, area0 - area)) / max(float(area0), 1.0)
        perimeter_gain = float(max(0.0, perimeter0 - perimeter)) / max(
            perimeter0, 1.0
        )
        core_retention = float(np.sum(candidate & core)) / float(core_area)
        return candidate, area_loss, perimeter_gain, core_retention, perimeter

    probe = evaluate(probe_radius)
    info.update(
        {
            "probe_radius_px": probe_radius,
            "probe_area_loss_ratio": probe[1],
            "probe_perimeter_reduction_ratio": probe[2],
            "probe_core_retention_ratio": probe[3],
        }
    )
    if (
        probe[2] < float(coastal_fringe_min_probe_perimeter_gain)
        or probe[1] > float(coastal_fringe_max_probe_area_loss)
        or probe[3] < float(coastal_fringe_min_core_retention)
    ):
        info["reason"] = "probe_did_not_match_fragmented_fringe"
        return mask.copy(), info

    radii = list(range(probe_radius, max_radius + 1, 2))
    if radii[-1] != max_radius:
        radii.append(max_radius)
    best = None
    trials = []
    for radius in radii:
        candidate, area_loss, perimeter_gain, core_retention, perimeter = evaluate(
            radius
        )
        accepted = bool(
            area_loss <= float(coastal_fringe_max_area_loss)
            and core_retention >= float(coastal_fringe_min_core_retention)
            and perimeter_gain >= float(coastal_fringe_min_final_perimeter_gain)
        )
        score = (
            perimeter_gain
            - float(coastal_fringe_area_loss_weight) * area_loss
            + 0.03 * float(radius) / max(float(max_radius), 1.0)
        )
        trials.append(
            {
                "radius_px": int(radius),
                "area_loss_ratio": float(area_loss),
                "perimeter_reduction_ratio": float(perimeter_gain),
                "core_retention_ratio": float(core_retention),
                "accepted": accepted,
                "score": float(score),
            }
        )
        if accepted and (best is None or score > best[0]):
            best = (
                score,
                candidate,
                int(radius),
                float(area_loss),
                float(perimeter_gain),
                float(core_retention),
                float(perimeter),
            )
    info["trials"] = trials
    if best is None:
        info["reason"] = "no_safe_regularization_scale"
        return mask.copy(), info

    _, cleaned, radius, area_loss, perimeter_gain, core_retention, perimeter = best
    info.update(
        {
            "applied": True,
            "reason": "fragmented_coastal_fringe_removed",
            "selected_radius_px": radius,
            "area_loss_ratio": area_loss,
            "perimeter_reduction_ratio": perimeter_gain,
            "core_retention_ratio": core_retention,
            "regularized_perimeter_pixels": perimeter,
        }
    )
    return cleaned.astype(bool), info


def regularize_low_confidence_coastal_mosaic(
    final_bay: np.ndarray,
    core: np.ndarray,
    values: np.ndarray | None,
    high_confidence_threshold: float | None,
    *,
    protected_mask: np.ndarray | None = None,
):
    """跨越大片低置信、网格化养殖湿地岸带。

    求解器使用略低于 Otsu 的阈值保持浅水连通性；统一 QA 使用 Otsu
    水体作为高置信参照。若两者差异表现为大量小型低置信斑块，而高
    置信水体仍由一个主体控制，则从该主体重建制图水体面。自然浅滩
    通常形成少数连续低值区，不满足碎片密度和最大斑块占比条件。
    """
    mask = final_bay.astype(bool, copy=False)
    area0 = int(mask.sum())
    info = {
        "enabled": bool(coastal_mosaic_regularization),
        "applied": False,
        "reason": "not_evaluated",
        "base_area_pixels": area0,
    }
    if not coastal_mosaic_regularization:
        info["reason"] = "disabled"
        return mask.copy(), info
    if (
        area0 <= 0
        or values is None
        or high_confidence_threshold is None
        or values.shape != mask.shape
    ):
        info["reason"] = "missing_confidence_surface"
        return mask.copy(), info

    finite = np.isfinite(values)
    high = mask & finite & (values > float(high_confidence_threshold))
    low = mask & ~high
    high_n = int(high.sum())
    low_n = int(low.sum())
    if high_n <= 0 or low_n <= 0:
        info["reason"] = "no_confidence_contrast"
        return mask.copy(), info

    low_labels = measure.label(low, connectivity=2)
    low_regions = measure.regionprops(low_labels)
    low_component_n = len(low_regions)
    largest_low = max(
        (int(region.area) for region in low_regions),
        default=0,
    )
    low_ratio = float(low_n) / float(area0)
    component_density = 1000.0 * float(low_component_n) / float(area0)
    largest_low_share = float(largest_low) / max(float(low_n), 1.0)

    high_labels = measure.label(high, connectivity=2)
    high_regions = measure.regionprops(high_labels)
    if not high_regions:
        info["reason"] = "no_high_confidence_component"
        return mask.copy(), info
    main_region = max(high_regions, key=lambda region: int(region.area))
    high_main = high_labels == int(main_region.label)
    high_main_share = float(main_region.area) / max(float(high_n), 1.0)
    info.update({
        "high_confidence_threshold": float(high_confidence_threshold),
        "low_confidence_ratio": low_ratio,
        "low_component_count": int(low_component_n),
        "low_component_density_per_k": component_density,
        "largest_low_component_share": largest_low_share,
        "high_main_share": high_main_share,
    })
    if (
        low_ratio < float(coastal_mosaic_min_low_confidence_ratio)
        or component_density
        < float(coastal_mosaic_min_component_density_per_k)
        or largest_low_share
        > float(coastal_mosaic_max_largest_low_component_share)
        or high_main_share < float(coastal_mosaic_min_high_main_share)
    ):
        info["reason"] = "not_low_confidence_mosaic_fringe"
        return mask.copy(), info

    protected = (
        protected_mask.astype(bool, copy=False) & mask
        if protected_mask is not None
        and protected_mask.shape == mask.shape
        else np.zeros_like(mask, dtype=bool)
    )
    core_in_bay = core.astype(bool, copy=False) & mask
    core_area = max(int(core_in_bay.sum()), 1)
    limits = sorted({
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        max(16, int(round(area0 * 0.025))),
    })
    trials = []
    best = None
    for hole_limit in limits:
        candidate = morphology.remove_small_holes(
            high_main,
            area_threshold=int(hole_limit),
        ) & mask
        candidate |= protected
        # 端点保护可能带入孤立像元；只保留与高置信主体8邻接相连的面。
        labels = measure.label(candidate, connectivity=2)
        main_ids = labels[high_main]
        main_ids = main_ids[main_ids > 0]
        if main_ids.size:
            keep_id = int(np.bincount(main_ids).argmax())
            candidate = labels == keep_id
        area = int(candidate.sum())
        area_loss = float(max(0, area0 - area)) / float(area0)
        candidate_low_ratio = float((candidate & low).sum()) / max(
            float(area),
            1.0,
        )
        core_retention = float((candidate & core_in_bay).sum()) / float(
            core_area
        )
        accepted = bool(
            area_loss <= float(coastal_mosaic_max_area_loss)
            and core_retention >= float(coastal_mosaic_min_core_retention)
            and candidate_low_ratio
            <= float(coastal_mosaic_max_low_confidence_ratio)
        )
        trial = {
            "hole_area_limit_px": int(hole_limit),
            "area_loss_ratio": area_loss,
            "remaining_low_confidence_ratio": candidate_low_ratio,
            "core_retention_ratio": core_retention,
            "accepted": accepted,
        }
        trials.append(trial)
        if accepted and (
            best is None
            or area > best[0]
            or (area == best[0] and candidate_low_ratio < best[1])
        ):
            best = (
                area,
                candidate_low_ratio,
                candidate.copy(),
                int(hole_limit),
                area_loss,
                core_retention,
            )
    info["trials"] = trials
    if best is None:
        info["reason"] = "no_safe_mosaic_regularization"
        return mask.copy(), info

    area, remaining_low, cleaned, hole_limit, area_loss, core_retention = best
    info.update({
        "applied": True,
        "reason": "low_confidence_mosaic_fringe_removed",
        "selected_hole_area_limit_px": int(hole_limit),
        "regularized_area_pixels": int(area),
        "area_loss_ratio": float(area_loss),
        "remaining_low_confidence_ratio": float(remaining_low),
        "core_retention_ratio": float(core_retention),
    })
    return cleaned.astype(bool), info


def regularize_final_polygon(poly, transform, fringe_info):
    """在栅格窄颈清理后跨越小尺度岸线锯齿，保持拓扑与面积。"""
    info = dict(fringe_info or {})
    if not info.get("applied") or poly is None or poly.is_empty:
        info["polygon_simplified"] = False
        info["simplify_tolerance_px"] = 0.0
        return poly, info

    radius = float(info.get("selected_radius_px", 0.0) or 0.0)
    tolerance_px = min(
        float(coastal_fringe_max_simplify_px),
        radius * float(coastal_fringe_simplify_radius_ratio),
    )
    if tolerance_px <= 0:
        info["polygon_simplified"] = False
        info["simplify_tolerance_px"] = 0.0
        return poly, info

    tolerance = tolerance_px * pixel_size(transform)
    candidate = poly.simplify(tolerance, preserve_topology=True).buffer(0)
    if candidate.geom_type == "MultiPolygon":
        candidate = max(candidate.geoms, key=lambda geom: geom.area).buffer(0)
    symmetric_change = float(candidate.symmetric_difference(poly).area) / max(
        float(poly.area), 1e-18
    )
    area_change = float(candidate.area - poly.area) / max(float(poly.area), 1e-18)
    if (
        candidate.is_empty
        or not candidate.is_valid
        or symmetric_change > float(coastal_fringe_max_simplify_change_ratio)
    ):
        info.update(
            {
                "polygon_simplified": False,
                "simplify_tolerance_px": tolerance_px,
                "simplify_rejected_change_ratio": symmetric_change,
            }
        )
        return poly, info

    info.update(
        {
            "polygon_simplified": True,
            "simplify_tolerance_px": tolerance_px,
            "simplify_symmetric_change_ratio": symmetric_change,
            "simplify_area_change_ratio": area_change,
            "vertices_before": len(poly.exterior.coords),
            "vertices_after": len(candidate.exterior.coords),
        }
    )
    return candidate, info


def write_polygon_shp_simple(path, polygon, attrs=None):
    """输出最终海湾水体面，便于检查闭合边界。"""
    attrs = attrs or {}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base = os.path.splitext(path)[0]
    if polygon is None or polygon.is_empty:
        raise RuntimeError(f"面为空，无法输出：{path}")
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda g: g.area)

    w = shapefile.Writer(base, shapeType=shapefile.POLYGON)
    w.field("id", "N")
    w.field("area_km2", "F", decimal=6)
    w.field("bd_km", "F", decimal=6)
    parts = [list(polygon.exterior.coords)]
    for interior in polygon.interiors:
        parts.append(list(interior.coords))
    w.poly(parts)
    w.record(1, attrs.get("area_km2", 0.0), attrs.get("boundary_km", 0.0))
    w.close()
    write_prj(base)


def polygon_boundary_lines(poly):
    """只取 polygon 外边界作为海湾闭合边界；孔洞边界不作为海湾外边界输出。"""
    if poly is None or poly.is_empty:
        return GeometryCollection()
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return LineString(list(poly.exterior.coords))


def extract_coastline_from_final_bay(final_bay: np.ndarray, mouth_line: LineString, transform):
    """
    只从 final_bay 提取水陆交界线。

    与旧 extract_inner_coastline 不同：
    - 不再从 ocean_water 原始海岸线中额外保留湾口附近岸线；
    - 不再使用 headland_anchor / mouth_coast_buffer；
    - final_bay 已经被湾口线切断，所以这里提取出来的岸线天然属于海湾内侧；
    - 删除 mouth_line 附近的栅格锯齿边，最终由真实直线 mouth_line 取代。
    """
    water = final_bay.astype(bool, copy=False)
    h, w = water.shape
    parts = []
    pix = pixel_size(transform)
    mouth_remove_dist = max(float(mouth_jag_remove_px) * pix, pix)

    def add_seg(r0, c0, r1, c1):
        if r0 <= image_edge_filter_px or r1 >= h - image_edge_filter_px:
            return
        if c0 <= image_edge_filter_px or c1 >= w - image_edge_filter_px:
            return
        x0, y0 = transform * (c0, r0)
        x1, y1 = transform * (c1, r1)
        seg = LineString([(x0, y0), (x1, y1)])
        if seg.is_empty or seg.length <= 0:
            return
        # 湾口线附近的栅格化锯齿边删除，由真实 mouth_line 替代。
        try:
            if seg.distance(mouth_line) <= mouth_remove_dist:
                return
        except Exception:
            pass
        parts.append(seg)

    # final_bay 与非 final_bay 的边界就是最终海湾水陆边界。
    diff_lr = (water[:, :-1] != water[:, 1:])
    rr, cc = np.where(diff_lr)
    for r, c in zip(rr.tolist(), cc.tolist()):
        add_seg(r, c + 1, r + 1, c + 1)
    del diff_lr, rr, cc

    diff_ud = (water[:-1, :] != water[1:, :])
    rr, cc = np.where(diff_ud)
    for r, c in zip(rr.tolist(), cc.tolist()):
        add_seg(r + 1, c, r + 1, c + 1)
    del diff_ud, rr, cc

    if not parts:
        return GeometryCollection()
    return MultiLineString(parts) if len(parts) > 1 else parts[0]

def mask_to_polygon(mask: np.ndarray, transform):
    geoms = []
    m = mask.astype(bool)
    for geom, val in shapes(m.astype("uint8"), mask=m, transform=transform):
        if val == 1:
            g = shape(geom)
            if not g.is_empty and g.is_valid:
                geoms.append(g)
    if not geoms:
        raise RuntimeError("mask 矢量化为空。")
    u = unary_union(geoms).buffer(0)
    if u.geom_type == "MultiPolygon":
        u = max(u.geoms, key=lambda g: g.area).buffer(0)
    if simplify_tolerance > 0:
        u = u.simplify(simplify_tolerance, preserve_topology=True).buffer(0)
    return u


def near_mask_xy(x, y, mask, transform, radius=2):
    rc = xy_to_rc(x, y, transform, mask.shape)
    if rc is None:
        return False
    r, c = rc
    h, w = mask.shape
    r0, r1 = max(0, r - radius), min(h, r + radius + 1)
    c0, c1 = max(0, c - radius), min(w, c + radius + 1)
    return bool(mask[r0:r1, c0:c1].any())


def small_segments_from_ring(coords):
    segs = []
    coords = list(coords)
    for a, b in zip(coords[:-1], coords[1:]):
        if a == b:
            continue
        try:
            seg = LineString([a, b])
            if not seg.is_empty and seg.length > 0:
                segs.append(seg)
        except Exception:
            pass
    return segs


def _sample_line_intersects_mouth(seg: LineString, mouth_line: LineString, transform) -> bool:
    """快速判断小线段是否靠近湾口线，避免使用大量 shapely buffer。"""
    if mouth_line is None or mouth_line.is_empty:
        return False
    try:
        return seg.distance(mouth_line) <= pixel_size(transform) * 2.5
    except Exception:
        return False


def extract_inner_coastline(water: np.ndarray, final_bay: np.ndarray, mouth_line: LineString, transform, headland_points=None):
    """
    方案1修改版：final_bay附近真实海岸线 + 湾口线附近真实海岸线。

    解决问题：
    - 岬角点虽然选对，但落在 final_bay 外侧时，端点附近岸线会被删掉；
    - 导致湾口线端点孤立、断裂、需要 connector 强行补线。

    新规则：
    1. 常规保留：final_bay 邻域内的真实水陆交界线；
    2. 额外保留：mouth_line 附近 mouth_coast_buffer_px 像元范围内的真实水陆交界线；
    3. 强制保留：两个岬角点附近 headland_anchor_px 像元范围内的真实水陆交界线；
    4. 仍然过滤影像裁剪边，避免裁剪框边界进入最终结果。
    """
    water = water.astype(bool, copy=False)
    final_bay = final_bay.astype(bool, copy=False)
    h, w = water.shape
    parts = []

    if headland_points is None:
        headland_points = [list(mouth_line.coords)[0], list(mouth_line.coords)[-1]]

    headland_rc = []
    for x, y in headland_points:
        rc = xy_to_rc(x, y, transform, water.shape)
        if rc is not None:
            headland_rc.append(rc)

    pix = pixel_size(transform)
    mouth_keep_dist = max(float(mouth_coast_buffer_px) * pix, pix * 2.0)

    def near_headland_rc(r, c):
        if not headland_rc:
            return False
        for hr, hc in headland_rc:
            if abs(r - hr) <= headland_anchor_px and abs(c - hc) <= headland_anchor_px:
                return True
        return False

    def near_mouth_line_seg(seg: LineString) -> bool:
        """判断真实水陆边界小线段是否处于湾口线缓冲区内。"""
        try:
            return seg.distance(mouth_line) <= mouth_keep_dist
        except Exception:
            return False

    def add_seg(r0, c0, r1, c1, keep_by_bay=False, ref_r=None, ref_c=None):
        # 边界过滤：不允许影像裁剪边进入最终海岸线
        if r0 <= image_edge_filter_px or r1 >= h - image_edge_filter_px:
            return
        if c0 <= image_edge_filter_px or c1 >= w - image_edge_filter_px:
            return

        x0, y0 = transform * (c0, r0)
        x1, y1 = transform * (c1, r1)
        seg = LineString([(x0, y0), (x1, y1)])
        if seg.is_empty or seg.length <= 0:
            return

        rr = ref_r if ref_r is not None else r0
        cc = ref_c if ref_c is not None else c0
        anchored = near_headland_rc(rr, cc)
        mouth_zone = near_mouth_line_seg(seg)

        # 方案1核心：final_bay附近 或 湾口线附近 或 岬角锚定附近，均保留真实岸线。
        # 因为这里的 seg 来自 water/land 像元差异，所以不是 PCA 线，也不是 polygon 外环线。
        if keep_by_bay or mouth_zone or anchored:
            parts.append(seg)

    bay_near = dilate(final_bay, 2)

    # 左右相邻：只要水陆不同，就是真实水陆交界。
    diff_lr = (water[:, :-1] != water[:, 1:])
    keep_lr = diff_lr & (bay_near[:, :-1] | bay_near[:, 1:])
    rr, cc = np.where(diff_lr)
    keep_flat = keep_lr[rr, cc]
    for r, c, keep0 in zip(rr.tolist(), cc.tolist(), keep_flat.tolist()):
        add_seg(r, c + 1, r + 1, c + 1, keep_by_bay=bool(keep0), ref_r=r, ref_c=c)
    del diff_lr, keep_lr, rr, cc, keep_flat

    # 上下相邻：只要水陆不同，就是真实水陆交界。
    diff_ud = (water[:-1, :] != water[1:, :])
    keep_ud = diff_ud & (bay_near[:-1, :] | bay_near[1:, :])
    rr, cc = np.where(diff_ud)
    keep_flat = keep_ud[rr, cc]
    for r, c, keep0 in zip(rr.tolist(), cc.tolist(), keep_flat.tolist()):
        add_seg(r + 1, c, r + 1, c + 1, keep_by_bay=bool(keep0), ref_r=r, ref_c=c)
    del diff_ud, keep_ud, rr, cc, keep_flat, bay_near

    if not parts:
        return GeometryCollection()
    return MultiLineString(parts) if len(parts) > 1 else parts[0]


def _mouth_side_value(x, y, mouth_line: LineString):
    """点相对湾口线的有符号侧值。"""
    coords = list(mouth_line.coords)
    if len(coords) < 2:
        return 0.0, 1.0
    (x1, y1), (x2, y2) = coords[0], coords[-1]
    dx, dy = x2 - x1, y2 - y1
    denom = math.sqrt(dx * dx + dy * dy)
    if denom <= 1e-15:
        return 0.0, 1.0
    val = (x - x1) * dy - (y - y1) * dx
    return val, denom


def clip_coastline_by_mouth_side(coastline, mouth_line: LineString, core: np.ndarray, transform):
    """
    最终输出前的湾口线截断毛刺：
    - 利用湾口线把候选海岸线分成海湾侧/外海侧；
    - 只保留与 core 同侧的海岸线；
    - 外海侧由方案1缓冲带带入的“小耳朵/毛刺”直接删除；
    - 湾口线附近给少量容差，避免100m像元锯齿导致端点断开。
    """
    lines = collect_lines(coastline)
    if not lines:
        return GeometryCollection()

    coords = list(mouth_line.coords)
    if len(coords) < 2:
        return coastline
    (x1, y1), (x2, y2) = coords[0], coords[-1]
    dx, dy = x2 - x1, y2 - y1
    denom = math.sqrt(dx * dx + dy * dy)
    if denom <= 1e-15:
        return coastline

    cr, cc = np.where(core)
    if cr.size == 0:
        return coastline
    cxs = transform.c + transform.a * (cc + 0.5) + transform.b * (cr + 0.5)
    cys = transform.f + transform.d * (cc + 0.5) + transform.e * (cr + 0.5)
    core_side = float(np.median((cxs - x1) * dy - (cys - y1) * dx))
    if abs(core_side) < 1e-15:
        core_side = 1.0

    # WGS84 像元单位下的距离容差。只允许贴近湾口线的边界不过度裁剪。
    tol = pixel_size(transform) * float(mouth_side_clip_tolerance_px) * denom

    kept = []
    for ln in lines:
        if ln.is_empty or ln.length <= 0:
            continue

        # 对每条小线段取 3 个采样点，判断多数是否在海湾侧。
        vals = []
        for frac in (0.25, 0.50, 0.75):
            try:
                p = ln.interpolate(frac, normalized=True)
                vals.append((p.x - x1) * dy - (p.y - y1) * dx)
            except Exception:
                pass
        if not vals:
            continue

        bay_votes = sum((v * core_side) >= -tol for v in vals)
        if bay_votes >= 2:
            kept.append(ln)

    if not kept:
        return GeometryCollection()
    return MultiLineString(kept) if len(kept) > 1 else kept[0]


def build_connectors(mouth_line: LineString, coastline, transform):
    if coastline is None or coastline.is_empty:
        return []
    coords = list(mouth_line.coords)
    pix = pixel_size(transform)
    maxd = endpoint_connector_px * pix
    connectors = []
    for pxy in [coords[0], coords[-1]]:
        p = Point(pxy)
        try:
            _, q = nearest_points(p, coastline)
            d = p.distance(q)
            if pix * 0.30 < d <= maxd:
                connectors.append(LineString([(p.x, p.y), (q.x, q.y)]))
        except Exception:
            pass
    return connectors


# =========================================================
# 7. shp 输出
# =========================================================
def write_prj(base):
    prj = 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
    with open(base + ".prj", "w", encoding="utf-8") as f:
        f.write(prj)


def write_line_shp(path, geom, attrs=None):
    attrs = attrs or {}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base = os.path.splitext(path)[0]
    lines = collect_lines(geom)
    if not lines:
        raise RuntimeError(f"线为空，无法输出：{path}")
    w = shapefile.Writer(base, shapeType=shapefile.POLYLINE)
    w.field("id", "N")
    w.field("type", "C", size=30)
    w.field("len_km", "F", decimal=6)
    w.field("area_km2", "F", decimal=6)
    w.field("mouth_km", "F", decimal=6)
    w.field("coast_km", "F", decimal=6)
    for i, ln in enumerate(lines, 1):
        w.line([list(ln.coords)])
        if attrs.get("boundary_only", False):
            typ = "bay_boundary"
        elif i == 1:
            typ = "mouth_line"
        elif attrs.get("connector_start", 10**9) <= i:
            typ = "connector"
        else:
            typ = "inner_coast"
        w.record(
            i, typ,
            geodesic_line_length_m(ln) / 1000.0,
            attrs.get("area_km2", 0.0),
            attrs.get("mouth_km", 0.0),
            attrs.get("coast_km", 0.0),
        )
    w.close()
    write_prj(base)


def write_point_shp(path, mouth_line, info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base = os.path.splitext(path)[0]
    w = shapefile.Writer(base, shapeType=shapefile.POINT)
    w.field("id", "N")
    w.field("type", "C", size=20)
    w.field("snapped", "C", size=10)
    pts = list(mouth_line.coords)
    for i, p in enumerate([pts[0], pts[-1]], 1):
        w.point(float(p[0]), float(p[1]))
        w.record(i, "headland", str(bool(info.get("snapped"))))
    w.close()
    write_prj(base)


def write_mask_tif(path, mask, profile):
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, nodata=0, compress="lzw")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(mask.astype("uint8"), 1)


def geodesic_mask_area_m2(mask: np.ndarray, transform) -> float:
    """按行估算 EPSG:4326 栅格面积，避免 final_bay polygon 矢量化占内存。"""
    mask = mask.astype(bool, copy=False)
    rows_count = mask.sum(axis=1)
    total = 0.0
    for r, n in enumerate(rows_count.tolist()):
        if n <= 0:
            continue
        x0, y0 = transform * (0, r)
        x1, y1 = transform * (1, r + 1)
        # 单像元四角，适配 north-up WGS84；带旋转时仍用仿射角点近似。
        p00 = transform * (0, r)
        p10 = transform * (1, r)
        p11 = transform * (1, r + 1)
        p01 = transform * (0, r + 1)
        poly = Polygon([p00, p10, p11, p01, p00])
        area, _ = GEOD.geometry_area_perimeter(poly)
        total += abs(area) * int(n)
    return float(total)


def write_summary(path, result):
    with open(path, "w", encoding="utf-8") as f:
        for k, v in result.items():
            f.write(f"{k}: {v}\n")


def write_eval_txt(path, assessment):
    """写出独立评估报告，便于批量后逐湾检查。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write("海湾边界自动评估结果\n")
        f.write("=" * 40 + "\n")
        for k, v in assessment.items():
            if isinstance(v, list):
                f.write(f"{k}: {'；'.join(v) if v else '无'}\n")
            else:
                f.write(f"{k}: {v}\n")


def _score_from_range(value, good_min=None, good_max=None, warn_min=None, warn_max=None):
    """返回 0~100 分。good 为理想范围，warn 为可接受范围。"""
    try:
        x = float(value)
    except Exception:
        return 0.0
    if not math.isfinite(x):
        return 0.0

    if good_min is not None and x < good_min:
        if warn_min is None or x <= warn_min:
            return 0.0
        return max(0.0, 100.0 * (x - warn_min) / max(good_min - warn_min, 1e-12))
    if good_max is not None and x > good_max:
        if warn_max is None or x >= warn_max:
            return 0.0
        return max(0.0, 100.0 * (warn_max - x) / max(warn_max - good_max, 1e-12))
    return 100.0


def evaluate_bay_result(metrics: dict) -> dict:
    """
    四类自动评估体系：
    1) 几何合理性：面积、湾口、深宽比、紧凑度；
    2) 拓扑正确性：闭合、湾口端点连接、影像边缘污染；
    3) 水体合理性：水体比例、陆地侵占率、外海风险；
    4) 识别稳定性：岬角吸附、湾口跨水比例、候选点数、运行过程。

    说明：这是批量自动质检，不替代《中国海湾志》记载值核验；
    若后续提供参考面积/口宽/岸线，可继续叠加相对误差指标。
    """
    area = float(metrics.get("area_km2", 0.0))
    mouth = float(metrics.get("mouth_km", 0.0))
    coast = float(metrics.get("coast_km", 0.0))
    total = float(metrics.get("total_km", 0.0))
    ratio = float(metrics.get("depth_width_ratio", 0.0))
    compactness = float(metrics.get("compactness", 0.0))
    water_fraction = float(metrics.get("water_fraction", 0.0))
    land_overlap = float(metrics.get("land_overlap", 1.0))
    mouth_water_ratio = float(metrics.get("mouth_water_ratio", 0.0))
    endpoint_gap_m = float(metrics.get("endpoint_gap_m", 999999.0))
    edge_touch_ratio = float(metrics.get("edge_touch_ratio", 1.0))
    candidate_n = int(metrics.get("headland_candidate_n", 0) or 0)
    snapped = bool(metrics.get("headland_snapped", False))
    mouth_area_scale = mouth / max(math.sqrt(max(area, 1e-9)), 1e-9)

    warnings = []
    suggestions = []

    # 几何合理性
    geom_scores = []
    geom_scores.append(_score_from_range(area, good_min=1, good_max=5000, warn_min=0.05, warn_max=10000))
    geom_scores.append(_score_from_range(mouth, good_min=0.1, good_max=300, warn_min=0.01, warn_max=600))
    geom_scores.append(_score_from_range(ratio, good_min=0.08, good_max=2.50, warn_min=0.02, warn_max=5.00))
    geom_scores.append(_score_from_range(compactness, good_min=0.001, good_max=0.80, warn_min=0.0, warn_max=1.0))
    geometry_score = sum(geom_scores) / len(geom_scores)

    if area < 1:
        warnings.append("面积异常小，可能只截取了局部水体或河口段")
    if area > 5000:
        warnings.append("面积异常大，可能划入外海")
    if mouth <= 0:
        warnings.append("湾口线长度异常")
    if coast > 0 and mouth > 0.8 * coast:
        warnings.append("湾口线相对湾内海岸线过长")
    if mouth_area_scale > 2.2:
        warnings.append("湾口线相对海湾面积尺度过长，可能斜跨外海")
    if ratio < 0.08:
        warnings.append("深宽比偏低，可能只是外海浅凹陷")

    # 拓扑正确性
    closed_ok = bool(metrics.get("closed_polygon_ok", False))
    endpoint_ok = endpoint_gap_m <= min(500.0, float(metrics.get("endpoint_gap_threshold_m", 500.0)))
    topo_scores = [100.0 if closed_ok else 0.0, 100.0 if endpoint_ok else 40.0]
    topo_scores.append(_score_from_range(edge_touch_ratio, good_min=0.0, good_max=0.02, warn_min=0.0, warn_max=0.10))
    topology_score = sum(topo_scores) / len(topo_scores)

    if not closed_ok:
        warnings.append("闭合面生成异常")
    if not endpoint_ok:
        warnings.append("湾口端点与最终边界连接距离偏大")
    if edge_touch_ratio > 0.02:
        warnings.append("边界靠近影像裁剪边比例偏高，可能混入裁剪框边界")

    # 水体合理性
    water_scores = [
        _score_from_range(water_fraction, good_min=0.92, good_max=1.00, warn_min=0.75, warn_max=1.00),
        _score_from_range(land_overlap, good_min=0.0, good_max=0.03, warn_min=0.0, warn_max=0.15),
        _score_from_range(mouth_water_ratio, good_min=0.45, good_max=1.00, warn_min=0.25, warn_max=1.00),
    ]
    water_score = sum(water_scores) / len(water_scores)
    if water_fraction < 0.92:
        warnings.append("闭合区域水体比例偏低，可能圈入陆地/湿地/河道")
    if land_overlap > 0.03:
        warnings.append("陆地侵占率偏高")
    if mouth_water_ratio < 0.45:
        warnings.append("湾口线跨越水体比例偏低，可能穿陆或穿岛")

    # 识别稳定性
    stability_scores = [
        100.0 if snapped else 30.0,
        _score_from_range(candidate_n, good_min=100, good_max=100000, warn_min=10, warn_max=100000),
    ]
    stability_score = sum(stability_scores) / len(stability_scores)
    if not snapped:
        warnings.append("岬角点未可靠吸附到真实海岸线")
    if candidate_n < 20:
        warnings.append("岬角候选点数量偏少，结果稳定性不足")

    # 加权综合分
    overall = (
        0.30 * geometry_score +
        0.30 * topology_score +
        0.25 * water_score +
        0.15 * stability_score
    )

    if overall >= 85 and not warnings:
        level = "A"
        action = "无需人工修正，仅抽样核验"
    elif overall >= 70 and len(warnings) <= 2:
        level = "B"
        action = "建议快速目视检查"
    elif overall >= 55:
        level = "C"
        action = "建议进入人工校正或调参复算"
    else:
        level = "D"
        action = "建议重新提取，重点检查湾口线、外海边和水体阈值"

    if area > 5000 or edge_touch_ratio > 0.10:
        suggestions.append("优先检查是否把外海或裁剪框边界纳入结果")
    if mouth_area_scale > 2.2:
        suggestions.append("优先检查湾口线是否过长斜跨外海，应收缩到同一口门两侧相邻岬角")
    if water_fraction < 0.92 or land_overlap > 0.03:
        suggestions.append("检查河口、湿地、潮滩和狭长河道是否需要更强剔除")
    if mouth_water_ratio < 0.45 or endpoint_gap_m > 500:
        suggestions.append("检查岬角点是否偏离真实湾口，必要时增大 headland_buffer_px 或降低 min_mouth_water_ratio")
    if ratio < 0.08:
        suggestions.append("检查该对象是否满足海湾形态条件，或是否需要放宽深宽比阈值")
    if not suggestions:
        suggestions.append("结果整体正常，可与《中国海湾志》面积、岸线、湾口长度继续核验")

    return {
        "质量等级": level,
        "综合得分": round(overall, 2),
        "几何合理性得分": round(geometry_score, 2),
        "拓扑正确性得分": round(topology_score, 2),
        "水体合理性得分": round(water_score, 2),
        "识别稳定性得分": round(stability_score, 2),
        "处理建议": action,
        "质量提示": warnings,
        "修正建议": suggestions,
        "面积_km2": round(area, 6),
        "湾口线_km": round(mouth, 6),
        "湾口面积尺度比": round(mouth_area_scale, 6),
        "湾内海岸线_km": round(coast, 6),
        "闭合边界总长_km": round(total, 6),
        "深宽比": round(ratio, 6),
        "紧凑度": round(compactness, 6),
        "水体比例": round(water_fraction, 6),
        "陆地侵占率": round(land_overlap, 6),
        "湾口跨水比例": round(mouth_water_ratio, 6),
        "湾口端点最大连接误差_m": round(endpoint_gap_m, 3),
        "裁剪边污染比例": round(edge_touch_ratio, 6),
        "岬角候选点数量": candidate_n,
    }


def boundary_edge_touch_ratio(boundary, transform, shape_hw, edge_px=2) -> float:
    """估计边界采样点落在影像边缘附近的比例。"""
    lines = collect_lines(boundary)
    total = 0
    hit = 0
    if not lines:
        return 1.0
    for ln in lines:
        n = max(5, min(200, int(ln.length / max(pixel_size(transform), 1e-12)) + 1))
        for i in range(n):
            p = ln.interpolate((i + 0.5) / n, normalized=True)
            total += 1
            if near_image_edge_xy(p.x, p.y, transform, shape_hw, edge_px=edge_px):
                hit += 1
    return hit / max(total, 1)


def max_endpoint_gap_m(mouth_line: LineString, coastline) -> float:
    """湾口线两个端点到湾内海岸线的最大距离，单位近似米。"""
    if coastline is None or coastline.is_empty:
        return 999999.0
    gaps = []
    for xy in [list(mouth_line.coords)[0], list(mouth_line.coords)[-1]]:
        p = Point(xy)
        try:
            _, q = nearest_points(p, coastline)
            gaps.append(geodesic_line_length_m(LineString([(p.x, p.y), (q.x, q.y)])))
        except Exception:
            gaps.append(999999.0)
    return max(gaps) if gaps else 999999.0


def write_batch_summary_csv(path, rows):
    fields = [
        "海湾名称", "状态", "质量等级", "综合得分", "处理建议", "输出文件夹",
        "海湾面积_km2", "湾口线长度_km", "湾内海岸线长度_km", "最终边界总长度_km",
        "深宽比", "紧凑度", "水体比例", "陆地侵占率", "湾口跨水比例",
        "湾口端点最大连接误差_m", "裁剪边污染比例", "岬角候选点数量",
        "运行时间_s", "质量提示", "修正建议", "错误信息"
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            row = {k: r.get(k, "") for k in fields}
            if isinstance(row.get("质量提示"), list):
                row["质量提示"] = "；".join(row["质量提示"])
            if isinstance(row.get("修正建议"), list):
                row["修正建议"] = "；".join(row["修正建议"])
            writer.writerow(row)


# =========================================================
# 8. 主流程
# =========================================================
def run_one(mndwi_tif: str | Path, out_root: str | Path, bay_name: str | None = None):
    t0 = time.time()
    mndwi_tif = Path(mndwi_tif)
    bay_name = bay_name or safe_name(mndwi_tif.stem)
    out_dir = Path(out_root) / f"{bay_name}边界"
    out_dir.mkdir(parents=True, exist_ok=True)

    water, transform, crs, profile, threshold = extract_water(str(mndwi_tif))
    seed, ocean_edges, edge_ratios = find_ocean_seed(water)
    dist = bfs_water_distance(water, seed)
    ocean_water = dist >= 0
    del seed
    gc.collect()

    core = choose_core(ocean_water, dist)
    mouth_t0, initial_bay, hist, hist_s = choose_initial_mouth(ocean_water, dist, core)
    mouth_t, bay_mask, mouth_line, cut_mask, mouth_info = optimize_mouth(ocean_water, dist, core, mouth_t0, initial_bay, transform)

    # 新核心：湾口线先栅格化为阻断带，切断原始水体；
    # 然后只保留 core 所在海湾侧连通水体，得到真正封闭的 final_bay。
    final_bay, mouth_barrier = final_bay_mask_by_mouth_barrier(
        ocean_water,
        core,
        mouth_line,
        transform,
        reference_mask=bay_mask,
    )
    mouth_side_info = getattr(final_bay_mask_by_mouth_barrier, "last_side_info", {})

    # 关键新增：在 polygonize 前剔除与海湾主体相连的狭长河口/河道/潮沟。
    # 这样后续输出的是“海湾主体闭合面”的外边界，而不是散乱海岸线。
    final_bay = clean_final_bay_remove_estuary_channels(final_bay, core)

    # 第二类岸带：大片低置信养殖塘/湿地马赛克。使用求解阶段缓存的
    # 原始 MNDWI 和 Otsu 高置信阈值；湾口阻断带邻域强制保护。
    raw_values = getattr(extract_water, "last_values", None)
    high_confidence_threshold = getattr(
        extract_water,
        "last_high_confidence_threshold",
        None,
    )
    mouth_protection = morphology.binary_dilation(
        mouth_barrier,
        morphology.disk(max(2, int(math.ceil(mouth_barrier_width_px)))),
    ) & final_bay
    final_bay, coastal_mosaic_info = (
        regularize_low_confidence_coastal_mosaic(
            final_bay,
            core,
            raw_values,
            high_confidence_threshold,
            protected_mask=mouth_protection,
        )
    )

    # 滩涂、潮沟和养殖塘只占较少面积，却可能通过窄颈把大量曲折边界
    # 带入主湾。复合多通道湾口必须保护其通道几何，其余场景按面积损失
    # 和周长收益自适应选择规则化尺度。
    protect_multichannel = bool(
        mouth_info.get("multi_channel_resolved", False)
        or int(mouth_info.get("mouth_segment_count", 1) or 1) > 1
    )
    final_bay, coastal_fringe_info = regularize_coastal_fringe(
        final_bay,
        core,
        allow=not protect_multichannel,
    )
    gc.collect()

    # 新核心：将 final_bay 直接矢量化为 polygon，再取 polygon 外边界。
    # 这一步借鉴旧代码的思想：先形成闭合面，再输出闭合边界。
    final_poly = mask_to_polygon(final_bay, transform)
    final_poly, coastal_fringe_info = regularize_final_polygon(
        final_poly,
        transform,
        coastal_fringe_info,
    )

    # 方案2：面边界只用于闭合面检查；最终线边界直接采用闭合环
    # （polygon_exterior_boundary 外环 + final_poly 内洞环），天然闭合；
    # 精确湾口线/连接线不再拼入最终边界，仍独立输出到 _湾口线.shp 等图层。
    polygon_exterior_boundary = polygon_boundary_lines(final_poly)
    inner_coastline = extract_coastline_from_final_bay(final_bay, mouth_line, transform)
    inner_coastline = clip_coastline_by_mouth_side(inner_coastline, mouth_line, core, transform)
    connectors = build_connectors(mouth_line, inner_coastline, transform)
    hole_lines = []
    for interior in getattr(final_poly, "interiors", ()):
        try:
            hole_line = LineString(list(interior.coords))
            if hole_line.is_closed and hole_line.is_valid:
                hole_lines.append(hole_line)
        except Exception:
            continue
    if hole_lines:
        final_boundary = MultiLineString([polygon_exterior_boundary] + hole_lines)
    else:
        final_boundary = polygon_exterior_boundary
    area_km2 = geodesic_polygon_area_m2(final_poly) / 1_000_000.0
    mouth_km = geodesic_line_length_m(mouth_line) / 1000.0
    coast_km = geodesic_line_length_m(inner_coastline) / 1000.0
    connector_km = sum(geodesic_line_length_m(g) for g in connectors) / 1000.0
    total_km = mouth_km + coast_km + connector_km
    depth_width_ratio = float(mouth_info.get("proj_span_factor", 0.0))
    if depth_width_ratio <= 0:
        depth_width_ratio = float(mouth_t) / max(float(geodesic_line_length_m(mouth_line)), 1.0)
    compactness = 4.0 * math.pi * area_km2 / max(total_km * total_km, 1e-12)

    # 评估所需指标
    poly_area_raw = max(final_poly.area, 1e-18)
    water_part = final_poly.intersection(mask_to_polygon(ocean_water, transform)).buffer(0)
    water_fraction = min(1.0, max(0.0, water_part.area / poly_area_raw)) if not water_part.is_empty else 0.0
    land_overlap = max(0.0, 1.0 - water_fraction)
    mouth_water_ratio, _ = line_water_ratio(mouth_line, ocean_water, transform, sample_n=line_sample_n)
    endpoint_gap = max_endpoint_gap_m(mouth_line, inner_coastline)
    edge_touch = boundary_edge_touch_ratio(final_boundary, transform, final_bay.shape, edge_px=image_edge_filter_px)

    attrs = {
        "area_km2": area_km2,
        "mouth_km": mouth_km,
        "coast_km": coast_km,
        "connector_start": 2 + len(collect_lines(inner_coastline)),
        "boundary_only": False,
    }

    final_attrs = dict(attrs)
    final_attrs["boundary_only"] = True
    final_shp = out_dir / f"{bay_name}_最终海湾边界.shp"
    write_line_shp(str(final_shp), final_boundary, final_attrs)
    write_line_shp(str(out_dir / f"{bay_name}_湾口线.shp"), mouth_line, attrs)
    write_point_shp(str(out_dir / f"{bay_name}_岬角点.shp"), mouth_line, mouth_info)
    write_line_shp(str(out_dir / f"{bay_name}_闭合面外边界_检查.shp"), polygon_exterior_boundary, {**attrs, "boundary_only": True})

    if WRITE_FINAL_POLYGON:
        write_polygon_shp_simple(
            str(out_dir / f"{bay_name}_最终海湾水体面.shp"),
            final_poly,
            {"area_km2": area_km2, "boundary_km": total_km}
        )

    if WRITE_DEBUG:
        write_mask_tif(str(out_dir / f"{bay_name}_water_debug.tif"), ocean_water, profile)
        write_mask_tif(str(out_dir / f"{bay_name}_final_bay_mask_debug.tif"), final_bay, profile)
        write_mask_tif(str(out_dir / f"{bay_name}_mouth_barrier_debug.tif"), mouth_barrier, profile)
        write_mask_tif(str(out_dir / f"{bay_name}_cut_mask_debug.tif"), cut_mask, profile)

    runtime = round(time.time() - t0, 2)
    metrics_for_eval = {
        "area_km2": area_km2,
        "mouth_km": mouth_km,
        "coast_km": coast_km,
        "total_km": total_km,
        "depth_width_ratio": depth_width_ratio,
        "compactness": compactness,
        "water_fraction": water_fraction,
        "land_overlap": land_overlap,
        "mouth_water_ratio": mouth_water_ratio,
        "endpoint_gap_m": endpoint_gap,
        "endpoint_gap_threshold_m": endpoint_connector_px * pixel_size(transform) * 111320.0,
        "edge_touch_ratio": edge_touch,
        "headland_candidate_n": int(mouth_info.get("candidate_n", 0) or 0),
        "headland_snapped": bool(mouth_info.get("snapped", False)),
        "closed_polygon_ok": bool(final_poly.is_valid and (not final_poly.is_empty)),
    }
    assessment = evaluate_bay_result(metrics_for_eval)
    write_eval_txt(out_dir / f"{bay_name}_评估结果.txt", assessment)

    result = {
        "海湾名称": bay_name,
        "状态": "成功",
        "输入影像": str(mndwi_tif),
        "输出文件夹": str(out_dir),
        "输出边界": str(final_shp),
        "输出类型": "closed_exterior_ring_with_holes",
        "边界闭合_重建": True,
        "边界闭合方法": "exterior_ring_direct",
        "MNDWI阈值": round(threshold, 6),
        "外海边": ",".join(ocean_edges),
        "外海边水体比例": {k: round(float(v), 3) for k, v in edge_ratios.items()},
        "初始湾口距离": int(mouth_t0),
        "最终湾口距离": int(mouth_t),
        "湾口阻断带_px": int(mouth_barrier_width_px),
        "湾口锯齿删除_px": float(mouth_jag_remove_px),
        "河口河道剔除": bool(remove_estuary_channels),
        "河道腐蚀半径_px": int(estuary_open_radius_px),
        "河道恢复半径_px": int(estuary_restore_radius_px),
        "岸线细碎化规则化": bool(coastal_fringe_info.get("applied", False)),
        "岸线规则化信息": coastal_fringe_info,
        "低置信养殖湿地岸带规则化": bool(
            coastal_mosaic_info.get("applied", False)
        ),
        "低置信岸带规则化信息": coastal_mosaic_info,
        "岬角吸附": bool(mouth_info.get("snapped", False)),
        "岬角信息": mouth_info,
        "湾口分侧信息": mouth_side_info,
        "海湾面积_km2": round(area_km2, 6),
        "湾口线长度_km": round(mouth_km, 6),
        "湾内海岸线长度_km": round(coast_km, 6),
        "连接线长度_km": round(connector_km, 6),
        "最终边界总长度_km": round(total_km, 6),
        "深宽比": round(depth_width_ratio, 6),
        "紧凑度": round(compactness, 6),
        "水体比例": round(water_fraction, 6),
        "陆地侵占率": round(land_overlap, 6),
        "湾口跨水比例": round(mouth_water_ratio, 6),
        "湾口端点最大连接误差_m": round(endpoint_gap, 3),
        "裁剪边污染比例": round(edge_touch, 6),
        "岬角候选点数量": int(mouth_info.get("candidate_n", 0) or 0),
        "质量等级": assessment["质量等级"],
        "综合得分": assessment["综合得分"],
        "处理建议": assessment["处理建议"],
        "质量提示": assessment["质量提示"],
        "修正建议": assessment["修正建议"],
        "运行时间_s": runtime,
    }
    write_summary(out_dir / f"{bay_name}_运行日志.txt", result)
    return result


def list_mndwi_files(input_dir: str | Path):
    input_dir = Path(input_dir)
    files = []
    for p in input_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".tif", ".tiff"):
            continue
        # 优先处理 MNDWI 文件；如果文件夹里全是水体指数，也允许普通 tif。
        files.append(p)
    files.sort(key=lambda x: x.name)
    return files


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if SINGLE_MNDWI_TIF:
        tif = Path(SINGLE_MNDWI_TIF)
        bay_name = SINGLE_BAY_NAME or safe_name(tif.stem)
        print("单湾岬角控制提取模式")
        print(f"输入影像：{tif}")
        print(f"海湾名称：{bay_name}")
        print(f"输出文件夹：{OUTPUT_ROOT}")
        try:
            res = run_one(tif, OUTPUT_ROOT, bay_name)
        except Exception as e:
            out_dir = OUTPUT_ROOT / f"{bay_name}边界"
            out_dir.mkdir(parents=True, exist_ok=True)
            err_text = traceback.format_exc()
            with open(out_dir / f"{bay_name}_失败日志.txt", "w", encoding="utf-8") as f:
                f.write(str(e) + "\n\n")
                f.write(err_text)
            res = {
                "海湾名称": bay_name,
                "状态": "失败",
                "输出文件夹": str(out_dir),
                "错误信息": f"{type(e).__name__}: {e}",
                "质量等级": "失败",
            }
        summary_csv = OUTPUT_ROOT / "批量统计与评估汇总.csv"
        write_batch_summary_csv(summary_csv, [res])
        if res.get("状态") == "失败":
            print(f"失败：{res.get('错误信息')}")
        else:
            print(
                f"完成：{res['质量等级']}，得分 {res['综合得分']}，"
                f"面积 {res['海湾面积_km2']:.3f} km2，湾口 {res['湾口线长度_km']:.3f} km"
            )
        print("汇总表：", summary_csv)
        return

    tif_files = list_mndwi_files(INPUT_DIR)
    if not tif_files:
        print(f"未在 {INPUT_DIR} 找到 tif/tiff 文件。")
        return

    print(f"共发现 {len(tif_files)} 个水体指数影像，开始批量提取。")
    print(f"输入文件夹：{INPUT_DIR}")
    print(f"输出文件夹：{OUTPUT_ROOT}")

    rows = []
    failed_path = OUTPUT_ROOT / "批量失败记录.txt"
    if failed_path.exists():
        failed_path.unlink()

    for idx, tif in enumerate(tif_files, 1):
        bay_name = safe_name(tif.stem)
        print(f"[{idx}/{len(tif_files)}] 处理：{bay_name}")
        try:
            res = run_one(tif, OUTPUT_ROOT, bay_name)
            rows.append(res)
            print(
                f"  成功：{res['质量等级']}，得分 {res['综合得分']}，"
                f"面积 {res['海湾面积_km2']:.3f} km2，湾口 {res['湾口线长度_km']:.3f} km"
            )
        except Exception as e:
            out_dir = OUTPUT_ROOT / f"{bay_name}边界"
            out_dir.mkdir(parents=True, exist_ok=True)
            err_text = traceback.format_exc()
            err_path = out_dir / f"{bay_name}_失败日志.txt"
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(str(e) + "\n\n")
                f.write(err_text)
            with open(failed_path, "a", encoding="utf-8") as f:
                f.write(f"{bay_name}\t失败\t{type(e).__name__}: {e}\n")
                f.write(err_text + "\n" + "=" * 80 + "\n")
            rows.append({
                "海湾名称": bay_name,
                "状态": "失败",
                "输出文件夹": str(out_dir),
                "错误信息": f"{type(e).__name__}: {e}",
                "质量等级": "失败",
            })
            print(f"  失败：{type(e).__name__}: {e}")
        gc.collect()

    summary_csv = OUTPUT_ROOT / "批量统计与评估汇总.csv"
    write_batch_summary_csv(summary_csv, rows)
    print("批量处理完成。")
    print("汇总表：", summary_csv)
    print("失败记录：", failed_path)


if __name__ == "__main__":
    main()
