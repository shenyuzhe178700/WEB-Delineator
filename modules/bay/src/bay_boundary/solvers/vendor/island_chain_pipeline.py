# -*- coding: utf-8 -*-
"""
岛链控制型海湾边界提取一体化脚本
------------------------------------------------
适用场景：外海存在多个大岛/岛链，且这些岛屿应参与海湾外缘封闭。

流程：
1. 自动识别大陆、大岛、桥梁/跨水锚点，生成外围限制线；
2. 将外围限制线转为约束面；
3. 仅在约束面内部提取海湾主体水体；
4. 大岛陆体从水体中扣除，岛屿内侧海岸线参与最终边界；
5. 输出最终海湾面、最终边界线、内部岸线和诊断文件。

使用方法：只需要修改 CONFIG 区的 INPUT_NMDWI_TIF、BAY_NAME、BASE_OUT_DIR。
"""

import os
import json

# ============================================================
# 0. CONFIG：只改这里
# ============================================================

BAY_NAME = os.environ.get("BAY_NAME", "宁波舟山港")
INPUT_NMDWI_TIF = os.environ.get("INPUT_NMDWI_TIF", "data/composite.tif")
BASE_OUT_DIR = os.environ.get("BASE_OUT_DIR", "outputs/island_chain_pipeline")

OUTER_DIR = os.path.join(BASE_OUT_DIR, "01_外围限制线")
FINAL_DIR = os.path.join(BASE_OUT_DIR, "02_最终海湾边界")
os.makedirs(OUTER_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)

OUTER_LINE_SHP = os.path.join(OUTER_DIR, f"{BAY_NAME}_外围限制线.shp")
OUTER_KEY_POINTS_SHP = os.path.join(OUTER_DIR, f"{BAY_NAME}_外围关键点.shp")
OUTER_CONNECTIONS_SHP = os.path.join(OUTER_DIR, f"{BAY_NAME}_大陆岛链锚点连接线.shp")
OUTER_CONTROL_DECISION_JSON = os.path.join(OUTER_DIR, f"{BAY_NAME}_外围控制决策.json")
OUTER_CONTROL_MODE = os.environ.get("OUTER_CONTROL_MODE", "auto")

FINAL_BOUNDARY_POLYGON_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_最终海湾边界_面.shp")
FINAL_BOUNDARY_LINES_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_最终海湾边界_线.shp")
INTERNAL_COASTLINE_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_边界内全部水陆岸线.shp")
CONSTRAINT_POLYGON_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_外围限制面_用于裁剪.shp")
DEBUG_CUT_LINES_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_诊断割线.shp")
DEBUG_ISLANDS_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_识别大岛.shp")
DEBUG_BIG_ISLAND_COAST_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_大岛内侧海岸线.shp")
DEBUG_STRUCTURE_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_人工结构候选.shp")
DEBUG_PORT_CANDIDATE_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_港区候选陆域结构.shp")

print("=" * 70)
print("岛链控制型海湾边界提取开始")
print("输入影像:", INPUT_NMDWI_TIF)
print("输出目录:", BASE_OUT_DIR)
print("=" * 70)


# ============================================================
# 第一阶段：自动生成外围限制线
# ============================================================

"""
宁波舟山港 —— 外围限制线自动生成（混合桥梁锚点稳定版）
------------------------------------------------
目标：
1. 只输出外围限制线 shp；
2. 不追踪细碎岸线，不 polygonize；
3. 只识别大陆与 5 km² 以上大岛；
4. 大陆上的两个锚点优先来自“真实桥梁/堤坝细长结构”与大陆的接触点；
5. 若桥梁在 NMDWI 中识别不到，则自动回退为“大陆—岛屿最窄跨水连接通道”；
6. 两条连接线的岛屿端点强制加入外围节点；
7. 岛屿突出点逻辑保持原版；
8. 若候选线向外侧延伸会碰到影像边界，则直接舍弃；
9. 最终输出一个约 20–40 个点组成的闭合外围限制线。
"""

import os
import math
import time
import warnings
import numpy as np
import rasterio
import geopandas as gpd

from rasterio.transform import xy
from shapely.geometry import LineString, Polygon, Point

from skimage import filters, measure, morphology
from skimage.draw import line as draw_line

from pyproj import Geod
from scipy.ndimage import binary_fill_holes, binary_erosion, binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

RUN_START_TIME = time.time()
GEOD = Geod(ellps="WGS84")


# ============================================================
# 1. 输入输出（由顶部 CONFIG 统一控制）
# ============================================================

nmdwi_tif = INPUT_NMDWI_TIF
out_dir = OUTER_DIR
os.makedirs(out_dir, exist_ok=True)
out_outer_line = OUTER_LINE_SHP
out_key_points = OUTER_KEY_POINTS_SHP
out_bridge_shp = OUTER_CONNECTIONS_SHP

# ============================================================
# 2. 参数
# ============================================================

NMDWI_THRESHOLD = None
THRESHOLD_OFFSET = 0.0

MIN_WATER_SIZE = 200
MIN_LAND_SIZE = 100

# 岛屿识别面积
ISLAND_MIN_AREA_KM2 = float(os.environ.get("ISLAND_MIN_AREA_KM2", "5.0"))
CONTROL_ISLAND_MIN_AREA_KM2 = float(os.environ.get("CONTROL_ISLAND_MIN_AREA_KM2", "5.0"))

# 图像边缘排除
EDGE_EXCLUDE_PIX = int(os.environ.get("EDGE_EXCLUDE_PIX", "50"))

# 线段延长碰边硬约束
EXTEND_TO_EDGE_FACTOR = 3.0

# 每个岛最多保留的突出点数
MAX_POINTS_PER_OBJECT = int(os.environ.get("MAX_POINTS_PER_OBJECT", "10"))

# 最终外围线最多点数
MAX_FINAL_POINTS = int(os.environ.get("MAX_FINAL_POINTS", "60"))
MIN_FINAL_OUTER_POINTS = int(os.environ.get("MIN_FINAL_OUTER_POINTS", "4"))

# 关键点去重距离
POINT_DEDUP_DIST_PIX = 30

# 是否输出诊断
WRITE_KEY_POINTS = True
WRITE_BRIDGE_DEBUG = True
ENABLE_BRIDGE_CONTROL_POINTS = os.environ.get("ENABLE_BRIDGE_CONTROL_POINTS", "0") != "0"
ENABLE_STRUCTURE_DIRECT_BURN = os.environ.get("ENABLE_STRUCTURE_DIRECT_BURN", "0") != "0"


# ---------- 真实桥梁/堤坝候选识别参数 ----------
BRIDGE_COAST_BUFFER_PIX = 55
BRIDGE_MAINLAND_CORE_ERODE_PIX = 8
BRIDGE_TOUCH_MAINLAND_PIX = 4
BRIDGE_MIN_AREA = 15
BRIDGE_MAX_AREA = 80000
BRIDGE_MIN_LENGTH_PIX = 25
BRIDGE_MIN_ELONGATION = 2.0
BRIDGE_MAX_WIDTH_PIX = 100
BRIDGE_WATER_CONTACT_MIN = 0.05
BRIDGE_ANCHOR_SEPARATION_PIX = 250


# ---------- 大陆—岛屿跨水连接回退参数 ----------
# 注意：这里不是说真实桥面一定可见，而是找“大陆到大岛的合理跨水连接关系”
CROSS_MIN_DIST_PIX = 80
CROSS_MAX_DIST_PIX = 2600
CROSS_WATER_RATIO_MIN = 0.35
CROSS_LAND_RATIO_MAX = 0.55
CROSS_ANCHOR_SEPARATION_PIX = 300
CROSS_ISLAND_ENDPOINT_SEPARATION_PIX = 220
MAINLAND_BOUNDARY_SAMPLE_TARGET = 4500
ISLAND_BOUNDARY_SAMPLE_TARGET = 1200
TOP_CANDIDATES_PER_ISLAND = 25

# 是否允许真实桥梁不足时回退到跨水连接关系
ALLOW_CROSS_WATER_FALLBACK = True

# ---------- Island-side waterway control ----------
# Only supplements island-side outer-control points. Each control island first
# looks for the nearest mainland or large island across a water-dominated gap.
ENABLE_ISLAND_SIDE_WATERWAY_CONTROL = os.environ.get("ENABLE_ISLAND_SIDE_WATERWAY_CONTROL", "1") != "0"
ISLAND_SIDE_WATERWAY_MAX_POINTS = int(os.environ.get("ISLAND_SIDE_WATERWAY_MAX_POINTS", "14"))
ISLAND_SIDE_WATERWAY_BIG_ISLAND_KM2 = float(os.environ.get("ISLAND_SIDE_WATERWAY_BIG_ISLAND_KM2", "8.0"))
ISLAND_SIDE_WATERWAY_MIN_DIST_PIX = int(os.environ.get("ISLAND_SIDE_WATERWAY_MIN_DIST_PIX", "35"))
ISLAND_SIDE_WATERWAY_MAX_DIST_PIX = int(os.environ.get("ISLAND_SIDE_WATERWAY_MAX_DIST_PIX", "2600"))
ISLAND_SIDE_WATERWAY_WATER_RATIO_MIN = float(os.environ.get("ISLAND_SIDE_WATERWAY_WATER_RATIO_MIN", "0.45"))
ISLAND_SIDE_WATERWAY_LAND_RATIO_MAX = float(os.environ.get("ISLAND_SIDE_WATERWAY_LAND_RATIO_MAX", "0.38"))
ISLAND_SIDE_WATERWAY_TARGET_SAMPLE = int(os.environ.get("ISLAND_SIDE_WATERWAY_TARGET_SAMPLE", "1800"))
ISLAND_SIDE_WATERWAY_ISLAND_SAMPLE = int(os.environ.get("ISLAND_SIDE_WATERWAY_ISLAND_SAMPLE", "900"))

# ---------- 通用岛链融合开关：前段外围线生成也会使用 ----------
ENABLE_UNIVERSAL_MAINLAND_PRIORITY = os.environ.get("ENABLE_UNIVERSAL_MAINLAND_PRIORITY", "1") != "0"
ENABLE_BIG_ISLAND_PRIORITY = os.environ.get("ENABLE_BIG_ISLAND_PRIORITY", "1") != "0"
ENABLE_AUTO_CONTROL_POLYGON_QA = os.environ.get("ENABLE_AUTO_CONTROL_POLYGON_QA", "1") != "0"
MAX_CONTROL_ISLANDS = int(os.environ.get("MAX_CONTROL_ISLANDS", "8"))
SMALL_ISLAND_DOWNWEIGHT_AREA_KM2 = float(os.environ.get("SMALL_ISLAND_DOWNWEIGHT_AREA_KM2", "8.0"))

# ---------- 大陆西侧约束 ----------
# 宁波大陆位于影像左/西侧；用于防止舟山主岛或南部岛屿被误判为大陆。
MAINLAND_WEST_EDGE_FACTOR = 2          # 接触左边界 EDGE_EXCLUDE_PIX*2 内的陆地优先作为大陆
MAINLAND_ANCHOR_MAX_COL_RATIO = 0.45   # 大陆锚点必须位于影像左侧 45% 范围内

# ---------- 大陆优先增强 ----------
# 湛江港等港湾的大陆岸线可能同时位于影像西侧、南侧和东侧。
# 旧版只信任西侧大陆，会把南岸/东岸大陆岬角排除在外围约束外。
MAINLAND_EDGE_PRIORITIES = ("left", "bottom", "right")
MAINLAND_ALLOW_FULL_COAST_ANCHORS = True
MAINLAND_SHORE_CONTROL_POINTS = int(os.environ.get("MAINLAND_SHORE_CONTROL_POINTS", "8"))
ENABLE_MAINLAND_HEADLAND_POINT_PRIORITY = os.environ.get("ENABLE_MAINLAND_HEADLAND_POINT_PRIORITY", "1") != "0"
MAINLAND_HEADLAND_CANDIDATE_MULTIPLIER = int(os.environ.get("MAINLAND_HEADLAND_CANDIDATE_MULTIPLIER", "6"))
MAINLAND_HEADLAND_WATER_WINDOW_PIX = int(os.environ.get("MAINLAND_HEADLAND_WATER_WINDOW_PIX", "18"))
MAINLAND_HEADLAND_EDGE_EXCLUDE_PIX = int(os.environ.get("MAINLAND_HEADLAND_EDGE_EXCLUDE_PIX", "50"))
MAINLAND_SHORE_CONTROL_MIN_SEPARATION_PIX = 160
MAINLAND_SHORE_CONTROL_BUFFER_PIX = 6
MAINLAND_SHORE_EDGE_EXCLUDE_PIX = 5
OUTER_CONTROL_EDGE_EXCLUDE_PIX = 5
MAINLAND_HEADLAND_PRIORITY_INSERT = os.environ.get("MAINLAND_HEADLAND_PRIORITY_INSERT", "0") != "0"
MAINLAND_HEADLAND_INSERT_MAX_DIST_RATIO = float(os.environ.get("MAINLAND_HEADLAND_INSERT_MAX_DIST_RATIO", "0.42"))
MAX_MAINLAND_HEADLAND_INSERT_POINTS = int(os.environ.get("MAX_MAINLAND_HEADLAND_INSERT_POINTS", "12"))
MAX_MAINLAND_ISLAND_CONNECTIONS = int(os.environ.get("MAX_MAINLAND_ISLAND_CONNECTIONS", "5"))
MAINLAND_INLAND_PUSH_PIX = int(os.environ.get("MAINLAND_INLAND_PUSH_PIX", "150"))
MAINLAND_INLAND_PUSH_WINDOW_PIX = int(os.environ.get("MAINLAND_INLAND_PUSH_WINDOW_PIX", "320"))
MAINLAND_DEEP_INLAND_PUSH_PIX = int(os.environ.get("MAINLAND_DEEP_INLAND_PUSH_PIX", "280"))
MAINLAND_DEEP_INLAND_PUSH_WINDOW_PIX = int(os.environ.get("MAINLAND_DEEP_INLAND_PUSH_WINDOW_PIX", "520"))
MAINLAND_DEEP_SUPPORT_MAX_POINTS = int(os.environ.get("MAINLAND_DEEP_SUPPORT_MAX_POINTS", "10"))

# ---------- 大陆侧闭合边控制 ----------
# 如果两个大陆锚点直接闭合的边过长，则自动在大陆近水岸线上插入一个中间控制点。
# 目的：避免外围线从大陆锚点直接斜穿港区/南部水域。
AUTO_INSERT_MAINLAND_MIDPOINT = True
MAX_MAINLAND_CLOSING_LENGTH_RATIO = 0.35   # 最大大陆闭合边长度 = 0.35 * 图像对角线
MAINLAND_MIDPOINT_SEARCH_BUFFER_PIX = 80   # 搜索大陆岸线中间点时的行列范围缓冲


# ============================================================
# 3. 基础函数
# ============================================================

def estimate_pixel_area_m2(transform, crs, h, w):
    px_w = abs(float(transform.a))
    px_h = abs(float(transform.e))

    if crs is not None and getattr(crs, "is_projected", False):
        return px_w * px_h

    _, center_lat = xy(transform, h // 2, w // 2)
    lat_rad = math.radians(float(center_lat))
    return px_w * 111320.0 * math.cos(lat_rad) * px_h * 111320.0


def clean_mask(mask, min_size):
    return morphology.remove_small_objects(mask.astype(bool), min_size=min_size)


def component_props(mask):
    lab = measure.label(mask.astype(bool), connectivity=2)
    props = measure.regionprops(lab)
    return lab, props


def rc_to_xy(transform, r, c):
    x, y = xy(transform, int(round(r)), int(round(c)))
    return x, y


def xy_to_rc(transform, x, y):
    col, row = ~transform * (x, y)
    return int(round(row)), int(round(col))


def is_near_image_edge(p, h, w, edge=50):
    r, c = p
    return r < edge or c < edge or r > h - edge or c > w - edge


def line_extension_hits_image_edge(p1, p2, h, w, factor=3.0):
    """
    判断线段方向向两端延长后是否碰到影像边界。
    若碰边，认为该线可能向外海开放延伸，直接弃用。
    """
    r1, c1 = float(p1[0]), float(p1[1])
    r2, c2 = float(p2[0]), float(p2[1])

    dr = r2 - r1
    dc = c2 - c1

    if abs(dr) + abs(dc) < 1e-6:
        return True

    q1 = (r1 - dr * factor, c1 - dc * factor)
    q2 = (r2 + dr * factor, c2 + dc * factor)

    def outside(q):
        r, c = q
        return r <= 0 or c <= 0 or r >= h - 1 or c >= w - 1

    return outside(q1) or outside(q2)


def sample_line_values(mask, p1, p2):
    rr, cc = draw_line(int(round(p1[0])), int(round(p1[1])), int(round(p2[0])), int(round(p2[1])))

    valid = (
        (rr >= 0) &
        (rr < mask.shape[0]) &
        (cc >= 0) &
        (cc < mask.shape[1])
    )

    rr = rr[valid]
    cc = cc[valid]

    if len(rr) == 0:
        return np.array([], dtype=bool), rr, cc

    return mask[rr, cc], rr, cc


def sample_line_ratio(mask, p1, p2):
    vals, _, _ = sample_line_values(mask, p1, p2)

    if len(vals) == 0:
        return 0.0

    return float(np.mean(vals))


def boundary_pixels(mask):
    edge = mask & (~binary_erosion(mask, morphology.disk(1)))
    coords = np.column_stack(np.where(edge))
    if coords.shape[0] == 0:
        coords = np.column_stack(np.where(mask))
    return coords


def reduce_points_by_angle(points_rc, max_points=6):
    """
    对对象边界点提取少量凸包/方向性关键点。
    保持原版思路：极值点 + 角度分箱外侧点。
    """
    pts = np.asarray(points_rc)
    if len(pts) == 0:
        return []

    center = pts.mean(axis=0)
    rel = pts - center

    key = []
    key.append(tuple(pts[np.argmin(pts[:, 1])]))  # west
    key.append(tuple(pts[np.argmax(pts[:, 1])]))  # east
    key.append(tuple(pts[np.argmin(pts[:, 0])]))  # north
    key.append(tuple(pts[np.argmax(pts[:, 0])]))  # south

    angles = np.arctan2(rel[:, 0], rel[:, 1])
    bins = np.linspace(-math.pi, math.pi, max_points + 1)

    for i in range(max_points):
        m = (angles >= bins[i]) & (angles < bins[i + 1])
        if not np.any(m):
            continue
        sub_pts = pts[m]
        sub_rel = sub_pts - center
        dist = np.sqrt(np.sum(sub_rel ** 2, axis=1))
        key.append(tuple(sub_pts[np.argmax(dist)]))

    out = []
    seen = set()
    for p in key:
        p = (int(p[0]), int(p[1]))
        if p not in seen:
            seen.add(p)
            out.append(p)

    return out


def sort_points_clockwise(points_rc):
    pts = np.asarray(points_rc, dtype=float)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 0] - center[0], pts[:, 1] - center[1])
    order = np.argsort(angles)
    return [tuple(map(int, pts[i])) for i in order]


def remove_near_duplicate_points(points, min_dist=20):
    out = []
    for p in points:
        keep = True
        for q in out:
            if np.hypot(p[0] - q[0], p[1] - q[1]) < min_dist:
                keep = False
                break
        if keep:
            out.append(p)
    return out


def line_from_points(transform, points_rc, close=True):
    coords = []
    for r, c in points_rc:
        coords.append(rc_to_xy(transform, r, c))

    if close and len(coords) > 2:
        coords.append(coords[0])

    return LineString(coords)


def line_to_geom(transform, p1, p2):
    return LineString([
        rc_to_xy(transform, p1[0], p1[1]),
        rc_to_xy(transform, p2[0], p2[1])
    ])


def point_list_contains_near(points, p, dist_pix):
    for q in points:
        if np.hypot(p[0] - q[0], p[1] - q[1]) < dist_pix:
            return True
    return False


def point_to_segment_distance_and_t(p, a, b):
    """返回点 p 到线段 a-b 的距离，以及投影参数 t。坐标均为 (row, col)。"""
    p = np.asarray(p, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(p - a)), 0.0

    t = float(np.dot(p - a, ab) / denom)
    t_clip = max(0.0, min(1.0, t))
    proj = a + t_clip * ab
    dist = float(np.linalg.norm(p - proj))
    return dist, t


def component_touches_mainland_edge(prop, h, w, edge_pix, edge_priorities):
    minr, minc, maxr, maxc = prop.bbox
    touches = {
        "left": minc <= edge_pix,
        "right": maxc >= w - edge_pix,
        "top": minr <= edge_pix,
        "bottom": maxr >= h - edge_pix,
    }
    return any(touches.get(edge, False) for edge in edge_priorities)


def select_mainland_component(land_props, h, w, edge_pix, edge_priorities):
    edge_props = [
        p for p in land_props
        if component_touches_mainland_edge(p, h, w, edge_pix, edge_priorities)
    ]

    if edge_props:
        return max(edge_props, key=lambda p: p.area), "多边缘大陆陆地区块"

    west_props = []
    for p in land_props:
        minr, minc, maxr, maxc = p.bbox
        if minc <= edge_pix:
            west_props.append(p)

    if west_props:
        return max(west_props, key=lambda p: p.area), "西侧边界陆地区块"

    return max(land_props, key=lambda p: p.area), "最大陆地区块（回退）"


def select_mainland_components(land_props, h, w, edge_pix, edge_priorities):
    edge_props = [
        p for p in land_props
        if component_touches_mainland_edge(p, h, w, edge_pix, edge_priorities)
    ]

    if edge_props:
        return edge_props, "多边缘大陆陆地区块集合"

    prop, method = select_mainland_component(land_props, h, w, edge_pix, edge_priorities)
    return [prop], method


def is_valid_mainland_anchor(p, h, w):
    if MAINLAND_ALLOW_FULL_COAST_ANCHORS:
        return True
    return p[1] <= w * MAINLAND_ANCHOR_MAX_COL_RATIO


def local_water_exposure_score(point, main_water, h, w, window_pix=18):
    r, c = int(point[0]), int(point[1])
    r0 = max(0, r - window_pix)
    r1 = min(h, r + window_pix + 1)
    c0 = max(0, c - window_pix)
    c1 = min(w, c + window_pix + 1)
    local = main_water[r0:r1, c0:c1]
    if local.size == 0:
        return 0.0
    return float(local.mean())


def rank_mainland_headland_points(
    coords,
    mainland,
    main_water,
    h,
    w,
    max_points=8,
    edge_exclude_pix=5,
    water_window_pix=18,
):
    coords = np.asarray(coords)
    if coords.shape[0] == 0:
        return []

    candidate_count = max(max_points * max(2, MAINLAND_HEADLAND_CANDIDATE_MULTIPLIER), max_points + 8)
    candidate_points = reduce_points_by_angle(coords, max_points=candidate_count)

    # Add strict coastline extremes so narrow protruding capes are not missed by angular bins.
    for idx in (np.argmin(coords[:, 0]), np.argmax(coords[:, 0]), np.argmin(coords[:, 1]), np.argmax(coords[:, 1])):
        candidate_points.append(tuple(map(int, coords[int(idx)])))

    effective_edge_exclude_pix = max(edge_exclude_pix, MAINLAND_HEADLAND_EDGE_EXCLUDE_PIX)
    candidate_points = remove_near_duplicate_points(candidate_points, min_dist=max(8, effective_edge_exclude_pix // 2))
    shore_center = coords.mean(axis=0)
    mainland_coords = np.column_stack(np.where(mainland))
    mainland_center = mainland_coords.mean(axis=0) if mainland_coords.shape[0] else shore_center

    radial_values = []
    for p in candidate_points:
        radial_values.append(float(np.linalg.norm(np.asarray(p, dtype=float) - shore_center)))
    radial_max = max(radial_values) if radial_values else 1.0
    radial_max = radial_max if radial_max > 1e-6 else 1.0

    ranked = []
    for p, radial in zip(candidate_points, radial_values):
        p = (int(p[0]), int(p[1]))
        if is_near_image_edge(p, h, w, effective_edge_exclude_pix):
            continue

        p_vec = np.asarray(p, dtype=float)
        outward = p_vec - mainland_center
        outward_norm = float(np.linalg.norm(outward))
        if outward_norm > 1e-6:
            outward = outward / outward_norm

        r, c = p
        r0 = max(0, r - water_window_pix)
        r1 = min(h, r + water_window_pix + 1)
        c0 = max(0, c - water_window_pix)
        c1 = min(w, c + water_window_pix + 1)
        local_water = np.column_stack(np.where(main_water[r0:r1, c0:c1]))
        water_exposure = local_water_exposure_score(p, main_water, h, w, water_window_pix)
        water_outward = 0.0
        if local_water.shape[0] > 0 and outward_norm > 1e-6:
            water_center = local_water.mean(axis=0) + np.array([r0, c0], dtype=float)
            water_vec = water_center - p_vec
            water_norm = float(np.linalg.norm(water_vec))
            if water_norm > 1e-6:
                water_outward = max(0.0, float(np.dot(water_vec / water_norm, outward)))

        radial_score = radial / radial_max
        edge_margin = min(r, c, h - 1 - r, w - 1 - c)
        edge_score = min(1.0, max(0.0, edge_margin / max(1.0, effective_edge_exclude_pix * 2.0)))
        score = radial_score * 0.30 + water_exposure * 0.45 + water_outward * 0.20 + edge_score * 0.05
        ranked.append((score, p, radial_score, water_exposure, water_outward))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def extract_mainland_shore_control_points(
    mainland,
    main_water,
    h,
    w,
    max_points=8,
    min_separation_pix=160,
    shore_buffer_pix=6,
    edge_exclude_pix=5,
):
    """
    Add a few mainland-side outer control points.

    Mainland-side vertices stay sparse, but are ranked as exposed headlands first:
    protruding coastline geometry, high water exposure, and outward-facing water
    are preferred before ordinary directional extremes.
    """
    shore = mainland & binary_dilation(main_water, morphology.disk(shore_buffer_pix))
    coords = boundary_pixels(shore)
    coords = np.asarray([
        p for p in coords
        if not is_near_image_edge(tuple(p), h, w, edge_exclude_pix)
    ])

    if coords.shape[0] == 0:
        return []

    if ENABLE_MAINLAND_HEADLAND_POINT_PRIORITY:
        ranked = rank_mainland_headland_points(
            coords,
            mainland=mainland,
            main_water=main_water,
            h=h,
            w=w,
            max_points=max_points,
            edge_exclude_pix=edge_exclude_pix,
            water_window_pix=MAINLAND_HEADLAND_WATER_WINDOW_PIX,
        )
        selected = []
        for _score, p, _radial, _water, _outward in ranked:
            if point_list_contains_near(selected, p, min_separation_pix):
                continue
            selected.append(p)
            if len(selected) >= max_points:
                break
        if selected:
            print("Mainland headland-priority points:", selected)
            return selected[:max_points]

    candidate_points = reduce_points_by_angle(coords, max_points=max_points)
    selected = []
    for p in candidate_points:
        if is_near_image_edge(p, h, w, edge_exclude_pix):
            continue
        if point_list_contains_near(selected, p, min_separation_pix):
            continue
        selected.append(p)

    return selected[:max_points]

def push_point_into_mainland(point, mainland, h, w, push_pix=45, window_pix=90):
    """
    Move a mainland-side control point into the mainland body.

    The mainland side of the control polygon should lie inland, not trace the
    coastline. This keeps the water-side boundary governed by the final water
    mask/coastline while the outer control polygon simply contains enough land.
    """
    if point is None or push_pix <= 0:
        return point

    r, c = int(point[0]), int(point[1])
    r0 = max(0, r - window_pix)
    r1 = min(h, r + window_pix + 1)
    c0 = max(0, c - window_pix)
    c1 = min(w, c + window_pix + 1)
    local = mainland[r0:r1, c0:c1].astype(bool)
    if not local.any():
        return point

    dist = distance_transform_edt(local)
    target = min(float(push_pix), float(dist.max()))
    candidates = np.column_stack(np.where((dist >= target * 0.75) & local))
    if candidates.shape[0] == 0:
        candidates = np.column_stack(np.where(dist == dist.max()))
    if candidates.shape[0] == 0:
        return point

    origin = np.array([r - r0, c - c0], dtype=float)
    ds = np.sum((candidates.astype(float) - origin) ** 2, axis=1)
    rr, cc = candidates[int(np.argmin(ds))]
    pushed = (int(rr + r0), int(cc + c0))
    if 0 <= pushed[0] < h and 0 <= pushed[1] < w and mainland[pushed]:
        return pushed
    return point


def push_points_into_mainland(points, mainland, h, w, push_pix=45, window_pix=90):
    pushed = []
    for p in points:
        pushed.append(push_point_into_mainland(p, mainland, h, w, push_pix, window_pix))
    return pushed


def find_mainland_midpoint_between_anchors(
    mainland,
    main_water,
    anchor_a,
    anchor_b,
    h,
    w,
    edge_exclude_pix=50,
    search_buffer_pix=80,
):
    """
    在大陆近水岸线上寻找 anchor_a 与 anchor_b 之间的一个中间控制点。
    选择原则：
    1. 必须位于大陆近水边界；
    2. 必须位于西侧大陆范围；
    3. 投影应落在两个锚点之间；
    4. 尽量远离 anchor_a-anchor_b 直线，使大陆闭合边从直线变为 A-M-B 折线。
    """
    shore = mainland & binary_dilation(main_water, morphology.disk(5))
    coords = boundary_pixels(shore)

    if coords.shape[0] == 0:
        return None

    a = np.asarray(anchor_a, dtype=float)
    b = np.asarray(anchor_b, dtype=float)

    minr = min(anchor_a[0], anchor_b[0]) - search_buffer_pix
    maxr = max(anchor_a[0], anchor_b[0]) + search_buffer_pix
    minc = min(anchor_a[1], anchor_b[1]) - search_buffer_pix
    maxc = max(anchor_a[1], anchor_b[1]) + search_buffer_pix

    candidates = []

    for r, c in coords:
        p = (int(r), int(c))

        if is_near_image_edge(p, h, w, edge_exclude_pix):
            continue

        # 默认允许整条大陆近水岸线参与；旧宁波式西侧限制可通过参数恢复。
        if not is_valid_mainland_anchor(p, h, w):
            continue

        # 限定在两个锚点大致包围的行列范围附近，避免找太远的岸线点
        if r < minr or r > maxr or c < minc or c > maxc:
            continue

        dist, t = point_to_segment_distance_and_t(p, anchor_a, anchor_b)

        # 投影要在两个端点之间，避免选到端点外延方向
        if t < 0.08 or t > 0.92:
            continue

        # 距离端点太近没有意义
        if np.hypot(r - anchor_a[0], c - anchor_a[1]) < POINT_DEDUP_DIST_PIX * 2:
            continue
        if np.hypot(r - anchor_b[0], c - anchor_b[1]) < POINT_DEDUP_DIST_PIX * 2:
            continue

        # 分数：优先选择离直线更远的大陆岸线点，避免两个锚点之间直线截断大陆海岸。
        score = dist

        candidates.append((score, p))

    if len(candidates) == 0:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def insert_mainland_midpoint_if_needed(
    final_points,
    mainland_key_points,
    mainland,
    main_water,
    h,
    w,
):
    """
    若两个大陆锚点之间形成的闭合边过长，自动插入大陆近水岸线中间点。
    只在两个大陆锚点在最终点序列中相邻时插入，避免改变其它岛链段逻辑。
    """
    if not AUTO_INSERT_MAINLAND_MIDPOINT:
        return final_points

    if len(mainland_key_points) < 2 or len(final_points) < 5:
        return final_points

    a = mainland_key_points[0]
    b = mainland_key_points[1]

    image_diagonal = float(np.hypot(h, w))
    max_len = MAX_MAINLAND_CLOSING_LENGTH_RATIO * image_diagonal

    direct_len = float(np.hypot(a[0] - b[0], a[1] - b[1]))

    if direct_len <= max_len:
        print(f"大陆闭合边长度 {direct_len:.1f} pix，未超过阈值 {max_len:.1f} pix，不插入中间点。")
        return final_points

    # 找 final_points 中最接近两个大陆锚点的位置
    def nearest_index(points, p):
        ds = [np.hypot(q[0] - p[0], q[1] - p[1]) for q in points]
        idx = int(np.argmin(ds))
        return idx, float(ds[idx])

    ia, da = nearest_index(final_points, a)
    ib, db = nearest_index(final_points, b)

    if da > POINT_DEDUP_DIST_PIX * 3 or db > POINT_DEDUP_DIST_PIX * 3:
        print("大陆锚点未稳定进入最终外围点序列，跳过大陆中间点插入。") 
        return final_points

    n = len(final_points)

    # 只处理两个大陆锚点相邻的边，包括首尾闭合边
    adjacent_ab = ((ia + 1) % n == ib)
    adjacent_ba = ((ib + 1) % n == ia)

    if not (adjacent_ab or adjacent_ba):
        print("两个大陆锚点在最终序列中不相邻，跳过大陆中间点插入。") 
        return final_points

    mid = find_mainland_midpoint_between_anchors(
        mainland=mainland,
        main_water=main_water,
        anchor_a=a,
        anchor_b=b,
        h=h,
        w=w,
        edge_exclude_pix=EDGE_EXCLUDE_PIX,
        search_buffer_pix=MAINLAND_MIDPOINT_SEARCH_BUFFER_PIX,
    )

    if mid is None:
        print("未找到合适的大陆岸线中间控制点，保持原外围线。") 
        return final_points

    if point_list_contains_near(final_points, mid, POINT_DEDUP_DIST_PIX):
        print("大陆中间控制点与已有点过近，保持原外围线。") 
        return final_points

    print(f"大陆闭合边过长 {direct_len:.1f} pix > {max_len:.1f} pix，插入大陆中间点: {mid}")

    new_points = list(final_points)

    if adjacent_ab:
        insert_pos = ib
        new_points.insert(insert_pos, mid)
    else:
        insert_pos = ia
        new_points.insert(insert_pos, mid)

    return new_points


def insert_priority_points_into_ring(
    ring_points,
    priority_points,
    h,
    w,
    max_insert_points=12,
    max_segment_dist_ratio=0.42,
    min_dist_pix=30,
):
    """
    Insert mainland headland/control points back into the outer ring.

    The convex hull is stable, but it can skip mainland headlands that lie
    inside the hull. Island-chain control should prefer mainland headlands
    before letting distant islands expand the outer polygon.
    """
    if not MAINLAND_HEADLAND_PRIORITY_INSERT:
        return ring_points
    if not ring_points or not priority_points or len(ring_points) < 3:
        return ring_points

    image_diag = float(np.hypot(h, w))
    max_seg_dist = max_segment_dist_ratio * image_diag
    candidates = []

    for p in priority_points:
        if is_near_image_edge(p, h, w, MAINLAND_SHORE_EDGE_EXCLUDE_PIX):
            continue
        if point_list_contains_near(ring_points, p, min_dist_pix):
            continue

        best = None
        n = len(ring_points)
        for i in range(n):
            a = ring_points[i]
            b = ring_points[(i + 1) % n]
            dist, t = point_to_segment_distance_and_t(p, a, b)
            if t < -0.05 or t > 1.05:
                continue
            if best is None or dist < best[0]:
                best = (dist, i, max(0.0, min(1.0, t)))

        if best is None:
            continue

        dist, seg_idx, t = best
        if dist > max_seg_dist:
            continue
        candidates.append({
            "point": p,
            "dist": float(dist),
            "seg_idx": int(seg_idx),
            "t": float(t),
        })

    if not candidates:
        return ring_points

    candidates = sorted(candidates, key=lambda x: x["dist"])[:max_insert_points]
    by_seg = {}
    for item in candidates:
        by_seg.setdefault(item["seg_idx"], []).append(item)
    for items in by_seg.values():
        items.sort(key=lambda x: x["t"])

    out = []
    n = len(ring_points)
    inserted = 0
    for i in range(n):
        out.append(ring_points[i])
        for item in by_seg.get(i, []):
            p = item["point"]
            if not point_list_contains_near(out, p, min_dist_pix):
                out.append(p)
                inserted += 1

    if inserted:
        print(f"大陆岬角优先: 已插入 {inserted} 个大陆岸线控制点到外围环。")
    return out


# ============================================================
# 4. 桥梁/跨水连接识别函数
# ============================================================

def find_physical_mainland_bridges(
    land,
    mainland,
    main_water,
    h,
    w,
    edge_exclude_pix=50,
    coast_buffer_pix=55,
    mainland_core_erode_pix=8,
    touch_mainland_pix=4,
    min_area=15,
    max_area=80000,
    min_length_pix=25,
    min_elongation=2.0,
    max_width_pix=100,
    water_contact_min=0.05,
    anchor_separation_pix=250,
    max_records=2,
):
    """
    方法A：真实桥梁/堤坝候选识别。
    在大陆岸线附近搜索与大陆相连的细长陆地结构，取最长两个。
    """

    water_edge = main_water & (~binary_erosion(main_water, morphology.disk(1)))
    coast_buffer = binary_dilation(water_edge, morphology.disk(coast_buffer_pix))

    mainland_core = binary_erosion(mainland, morphology.disk(mainland_core_erode_pix))
    mainland_contact_zone = binary_dilation(mainland_core, morphology.disk(touch_mainland_pix))

    bridge_candidate = land & coast_buffer & (~mainland_core)
    bridge_candidate = clean_mask(bridge_candidate, min_area)

    lab, props = component_props(bridge_candidate)
    records = []

    for p in props:
        area = int(p.area)
        if area < min_area or area > max_area:
            continue

        minr, minc, maxr, maxc = p.bbox
        if (
            minr < edge_exclude_pix or minc < edge_exclude_pix or
            maxr > h - edge_exclude_pix or maxc > w - edge_exclude_pix
        ):
            continue

        height = maxr - minr
        width = maxc - minc
        long_axis = max(height, width)
        short_axis = max(1, min(height, width))
        elongation = long_axis / short_axis

        if long_axis < min_length_pix:
            continue
        if elongation < min_elongation:
            continue
        if short_axis > max_width_pix:
            continue

        obj = lab == p.label

        touch = obj & mainland_contact_zone
        if touch.sum() == 0:
            continue

        obj_dil = binary_dilation(obj, morphology.disk(2))
        ring = obj_dil & (~obj)
        if ring.sum() == 0:
            continue

        water_contact = float(np.sum(ring & main_water) / ring.sum())
        if water_contact < water_contact_min:
            continue

        touch_coords = np.column_stack(np.where(touch))
        anchor = tuple(map(int, np.round(touch_coords.mean(axis=0))))

        if is_near_image_edge(anchor, h, w, edge_exclude_pix):
            continue

        # 大陆锚点默认允许来自整条大陆岸线；旧西侧限制可通过参数恢复。
        if not is_valid_mainland_anchor(anchor, h, w):
            continue

        coords = np.column_stack(np.where(obj))
        d = np.sqrt((coords[:, 0] - anchor[0]) ** 2 + (coords[:, 1] - anchor[1]) ** 2)
        far = tuple(map(int, coords[int(np.argmax(d))]))
        length_pix = float(np.max(d))

        if line_extension_hits_image_edge(anchor, far, h, w, factor=EXTEND_TO_EDGE_FACTOR):
            continue

        records.append({
            "method": "physical_bridge",
            "anchor": anchor,
            "island_point": far,  # 真实桥梁无法确定岛端时，用远端作为强制控制点
            "far_point": far,
            "length_pix": length_pix,
            "elongation": float(elongation),
            "area": area,
            "water_contact": water_contact,
            "score": length_pix + 20.0 * elongation + 100.0 * water_contact,
        })

    records = sorted(records, key=lambda x: x["score"], reverse=True)
    selected = []

    for rec in records:
        a = rec["anchor"]
        if point_list_contains_near([s["anchor"] for s in selected], a, anchor_separation_pix):
            continue
        selected.append(rec)
        if len(selected) >= max_records:
            break

    return selected, bridge_candidate


def find_cross_water_mainland_island_connections(
    mainland,
    island_objects,
    main_water,
    land,
    structure_hint_mask,
    h,
    w,
    edge_exclude_pix=50,
    min_dist_pix=80,
    max_dist_pix=2600,
    water_ratio_min=0.35,
    land_ratio_max=0.55,
    extend_factor=3.0,
    anchor_separation_pix=300,
    island_endpoint_separation_pix=220,
    mainland_sample_target=4500,
    island_sample_target=1200,
    top_candidates_per_island=25,
    max_records=2,
):
    """
    方法B：大陆—岛屿最窄跨水通道搜索。
    即使真实桥梁在 NMDWI 里断裂/不可见，也能找出合理的大陆锚点。
    """

    mainland_boundary = boundary_pixels(mainland & binary_dilation(main_water, morphology.disk(5)))
    mainland_boundary = np.asarray([
        p for p in mainland_boundary
        if not is_near_image_edge(tuple(p), h, w, edge_exclude_pix)
    ])

    if len(mainland_boundary) == 0:
        return []

    step_m = max(1, len(mainland_boundary) // mainland_sample_target)
    mainland_sample = mainland_boundary[::step_m]
    mainland_tree = cKDTree(mainland_sample.astype(float))

    records = []

    hint_dil = binary_dilation(structure_hint_mask, morphology.disk(3)) if structure_hint_mask is not None and structure_hint_mask.any() else None

    for obj in island_objects:
        coords = boundary_pixels(obj["mask"])
        coords = np.asarray([
            p for p in coords
            if not is_near_image_edge(tuple(p), h, w, edge_exclude_pix)
        ])

        if len(coords) == 0:
            continue

        step_i = max(1, len(coords) // island_sample_target)
        island_sample = coords[::step_i]

        dist, idx = mainland_tree.query(island_sample.astype(float), k=1)

        if len(dist) == 0:
            continue

        # 每个岛只保留若干个距离较长且合格的候选，避免计算爆炸
        order = np.argsort(dist)[::-1]  # 长距离优先，符合“最长两个连接”目标
        used_count = 0

        for k in order:
            d = float(dist[k])
            if d < min_dist_pix or d > max_dist_pix:
                continue

            p_island = tuple(map(int, island_sample[int(k)]))
            p_mainland = tuple(map(int, mainland_sample[int(idx[k])]))

            # 大陆端点默认允许来自整条大陆岸线；旧西侧限制可通过参数恢复。
            if not is_valid_mainland_anchor(p_mainland, h, w):
                continue

            if is_near_image_edge(p_mainland, h, w, edge_exclude_pix):
                continue
            if is_near_image_edge(p_island, h, w, edge_exclude_pix):
                continue

            if line_extension_hits_image_edge(p_mainland, p_island, h, w, factor=extend_factor):
                continue

            water_ratio = sample_line_ratio(main_water, p_mainland, p_island)
            land_ratio = sample_line_ratio(land, p_mainland, p_island)

            if water_ratio < water_ratio_min:
                continue
            if land_ratio > land_ratio_max:
                continue

            hint_ratio = 0.0
            if hint_dil is not None:
                hint_ratio = sample_line_ratio(hint_dil, p_mainland, p_island)

            # 分数：长连接优先，穿水比例合理优先，若附近有细长人工结构残片则加分
            score = (
                d
                + 350.0 * water_ratio
                - 180.0 * land_ratio
                + 500.0 * hint_ratio
            )

            records.append({
                "method": "cross_water_connection",
                "anchor": p_mainland,
                "island_point": p_island,
                "far_point": p_island,
                "length_pix": d,
                "water_ratio": water_ratio,
                "land_ratio": land_ratio,
                "hint_ratio": hint_ratio,
                "score": score,
                "island_name": obj.get("name", "island")
            })

            used_count += 1
            if used_count >= top_candidates_per_island:
                break

    records = sorted(records, key=lambda x: x["score"], reverse=True)
    selected = []

    for rec in records:
        a = rec["anchor"]
        pi = rec["island_point"]

        if point_list_contains_near([s["anchor"] for s in selected], a, anchor_separation_pix):
            continue
        if point_list_contains_near([s["island_point"] for s in selected], pi, island_endpoint_separation_pix):
            continue

        selected.append(rec)
        if len(selected) >= max_records:
            break

    return selected


def select_mainland_anchor_connections(
    land,
    mainland,
    main_water,
    island_objects,
    h,
    w,
):
    """
    综合策略：
    1. 先试真实桥梁/堤坝细长结构；
    2. 若不足两条，自动使用大陆—岛屿跨水连接补足；
    3. 返回两条连接记录，记录中 anchor 是大陆锚点，island_point 是强制加入的岛端点。
    """

    physical_records, bridge_hint_mask = find_physical_mainland_bridges(
        land=land,
        mainland=mainland,
        main_water=main_water,
        h=h,
        w=w,
        edge_exclude_pix=EDGE_EXCLUDE_PIX,
        coast_buffer_pix=BRIDGE_COAST_BUFFER_PIX,
        mainland_core_erode_pix=BRIDGE_MAINLAND_CORE_ERODE_PIX,
        touch_mainland_pix=BRIDGE_TOUCH_MAINLAND_PIX,
        min_area=BRIDGE_MIN_AREA,
        max_area=BRIDGE_MAX_AREA,
        min_length_pix=BRIDGE_MIN_LENGTH_PIX,
        min_elongation=BRIDGE_MIN_ELONGATION,
        max_width_pix=BRIDGE_MAX_WIDTH_PIX,
        water_contact_min=BRIDGE_WATER_CONTACT_MIN,
        anchor_separation_pix=BRIDGE_ANCHOR_SEPARATION_PIX,
        max_records=2,
    )

    selected = list(physical_records)

    if len(selected) < 2 and ALLOW_CROSS_WATER_FALLBACK:
        cross_records = find_cross_water_mainland_island_connections(
            mainland=mainland,
            island_objects=island_objects,
            main_water=main_water,
            land=land,
            structure_hint_mask=bridge_hint_mask,
            h=h,
            w=w,
            edge_exclude_pix=EDGE_EXCLUDE_PIX,
            min_dist_pix=CROSS_MIN_DIST_PIX,
            max_dist_pix=CROSS_MAX_DIST_PIX,
            water_ratio_min=CROSS_WATER_RATIO_MIN,
            land_ratio_max=CROSS_LAND_RATIO_MAX,
            extend_factor=EXTEND_TO_EDGE_FACTOR,
            anchor_separation_pix=CROSS_ANCHOR_SEPARATION_PIX,
            island_endpoint_separation_pix=CROSS_ISLAND_ENDPOINT_SEPARATION_PIX,
            mainland_sample_target=MAINLAND_BOUNDARY_SAMPLE_TARGET,
            island_sample_target=ISLAND_BOUNDARY_SAMPLE_TARGET,
            top_candidates_per_island=TOP_CANDIDATES_PER_ISLAND,
            max_records=8,
        )

        for rec in cross_records:
            if len(selected) >= MAX_MAINLAND_ISLAND_CONNECTIONS:
                break
            if point_list_contains_near([s["anchor"] for s in selected], rec["anchor"], CROSS_ANCHOR_SEPARATION_PIX):
                continue
            selected.append(rec)

    return selected[:MAX_MAINLAND_ISLAND_CONNECTIONS], bridge_hint_mask


def select_island_side_waterway_control_points(
    mainland,
    island_objects,
    main_water,
    land,
    h,
    w,
    pixel_area_m2,
):
    """
    Add island-side outer-control points from nearest waterway relationships.

    For mainland targets only the island endpoint is returned, so mainland-side
    control logic remains governed by mainland headlands and inland buffers. For
    large-island targets both endpoints are island-side points.
    """
    if not ENABLE_ISLAND_SIDE_WATERWAY_CONTROL or not island_objects:
        return [], []

    mainland_boundary = boundary_pixels(mainland & binary_dilation(main_water, morphology.disk(5)))
    mainland_boundary = np.asarray([
        p for p in mainland_boundary
        if not is_near_image_edge(tuple(p), h, w, EDGE_EXCLUDE_PIX)
    ])
    if mainland_boundary.shape[0] > 0:
        step = max(1, mainland_boundary.shape[0] // ISLAND_SIDE_WATERWAY_TARGET_SAMPLE)
        mainland_boundary = mainland_boundary[::step]

    big_island_min_pix = max(1, int(ISLAND_SIDE_WATERWAY_BIG_ISLAND_KM2 * 1_000_000.0 / pixel_area_m2))
    target_objects = []
    if mainland_boundary.shape[0] > 0:
        target_objects.append({
            "name": "mainland",
            "type": "mainland",
            "coords": mainland_boundary,
            "area": int(mainland.sum()),
        })

    for obj in island_objects:
        if int(obj.get("area", 0)) < big_island_min_pix:
            continue
        coords = boundary_pixels(obj["mask"])
        coords = np.asarray([
            p for p in coords
            if not is_near_image_edge(tuple(p), h, w, EDGE_EXCLUDE_PIX)
        ])
        if coords.shape[0] == 0:
            continue
        step = max(1, coords.shape[0] // ISLAND_SIDE_WATERWAY_TARGET_SAMPLE)
        target_objects.append({
            "name": obj.get("name", "big_island"),
            "type": "island",
            "coords": coords[::step],
            "area": int(obj.get("area", 0)),
        })

    for target in target_objects:
        target["tree"] = cKDTree(target["coords"].astype(float))

    selected_points = []
    selected_records = []

    for obj in sorted(island_objects, key=lambda x: int(x.get("area", 0)), reverse=True):
        coords = boundary_pixels(obj["mask"])
        coords = np.asarray([
            p for p in coords
            if not is_near_image_edge(tuple(p), h, w, EDGE_EXCLUDE_PIX)
        ])
        if coords.shape[0] == 0:
            continue
        step = max(1, coords.shape[0] // ISLAND_SIDE_WATERWAY_ISLAND_SAMPLE)
        island_sample = coords[::step]

        best = None
        for target in target_objects:
            if target["type"] == "island" and target["name"] == obj.get("name"):
                continue

            dist, idx = target["tree"].query(island_sample.astype(float), k=1)
            if dist.size == 0:
                continue

            order = np.argsort(dist)[:min(40, dist.size)]
            for k in order:
                d = float(dist[int(k)])
                if d < ISLAND_SIDE_WATERWAY_MIN_DIST_PIX or d > ISLAND_SIDE_WATERWAY_MAX_DIST_PIX:
                    continue

                p_island = tuple(map(int, island_sample[int(k)]))
                p_target = tuple(map(int, target["coords"][int(idx[int(k)])]))

                if line_extension_hits_image_edge(p_island, p_target, h, w, factor=EXTEND_TO_EDGE_FACTOR):
                    continue

                water_ratio = sample_line_ratio(main_water, p_island, p_target)
                land_ratio = sample_line_ratio(land, p_island, p_target)
                if water_ratio < ISLAND_SIDE_WATERWAY_WATER_RATIO_MIN:
                    continue
                if land_ratio > ISLAND_SIDE_WATERWAY_LAND_RATIO_MAX:
                    continue

                target_bonus = 35.0 if target["type"] == "mainland" else 20.0
                score = 1000.0 / (d + 1.0) + 120.0 * water_ratio - 80.0 * land_ratio + target_bonus
                rec = {
                    "island_name": obj.get("name", "island"),
                    "target_name": target["name"],
                    "target_type": target["type"],
                    "island_point": p_island,
                    "target_point": p_target,
                    "length_pix": d,
                    "water_ratio": water_ratio,
                    "land_ratio": land_ratio,
                    "score": score,
                }
                if best is None or rec["score"] > best["score"]:
                    best = rec

        if best is None:
            continue

        if not point_list_contains_near(selected_points, best["island_point"], POINT_DEDUP_DIST_PIX):
            selected_points.append(best["island_point"])

        if best["target_type"] == "island" and not point_list_contains_near(selected_points, best["target_point"], POINT_DEDUP_DIST_PIX):
            selected_points.append(best["target_point"])

        selected_records.append(best)
        if len(selected_points) >= ISLAND_SIDE_WATERWAY_MAX_POINTS:
            break

    return selected_points[:ISLAND_SIDE_WATERWAY_MAX_POINTS], selected_records


# ============================================================
# 5. 读取影像与水陆分割
# ============================================================

print("读取影像...")

with rasterio.open(nmdwi_tif) as src:
    nmdwi = src.read(1).astype("float32")
    transform = src.transform
    crs = src.crs
    nodata = src.nodata

if nodata is not None:
    nmdwi[nmdwi == nodata] = np.nan

valid = np.isfinite(nmdwi)
h, w = nmdwi.shape

if valid.sum() == 0:
    raise RuntimeError("影像没有有效像元。")

if NMDWI_THRESHOLD is None:
    threshold = filters.threshold_otsu(nmdwi[valid]) + THRESHOLD_OFFSET
else:
    threshold = NMDWI_THRESHOLD + THRESHOLD_OFFSET

print(f"NMDWI 阈值: {threshold:.4f}")

water = np.zeros_like(nmdwi, dtype=bool)
water[valid] = nmdwi[valid] > threshold
water = clean_mask(water, MIN_WATER_SIZE)

land = valid & (~water)
land = clean_mask(land, MIN_LAND_SIZE)


# ============================================================
# 6. 主水体
# ============================================================

print("提取主水体...")

water_lab, water_props = component_props(water)
if len(water_props) == 0:
    raise RuntimeError("未识别到水体。")

main_water_prop = max(water_props, key=lambda p: p.area)
main_water = water_lab == main_water_prop.label


# ============================================================
# 7. 大陆与大岛识别
# ============================================================

print("识别大陆与大岛...")

pixel_area_m2 = estimate_pixel_area_m2(transform, crs, h, w)

island_min_pix = max(1, int(ISLAND_MIN_AREA_KM2 * 1_000_000 / pixel_area_m2))
control_island_min_pix = max(1, int(CONTROL_ISLAND_MIN_AREA_KM2 * 1_000_000 / pixel_area_m2))

print(f"像元面积: {pixel_area_m2:.2f} m2")
print(f"岛屿最小面积: {ISLAND_MIN_AREA_KM2} km2 ~= {island_min_pix} 像元")

land_lab, land_props = component_props(land)
if len(land_props) == 0:
    raise RuntimeError("未识别到陆地。")

# 大陆识别：优先选择接触多方向影像边缘的陆地区块。
# 对湛江港这类南岸/东岸也是大陆的港湾，避免把大陆岬角误当岛链外侧对象。
mainland_props, mainland_method = select_mainland_components(
    land_props=land_props,
    h=h,
    w=w,
    edge_pix=EDGE_EXCLUDE_PIX * MAINLAND_WEST_EDGE_FACTOR,
    edge_priorities=MAINLAND_EDGE_PRIORITIES,
)
print("大陆识别方式：", mainland_method)

mainland_labels = {p.label for p in mainland_props}
mainland_prop = max(mainland_props, key=lambda p: p.area)
mainland = np.isin(land_lab, list(mainland_labels))
print("Mainland component count:", len(mainland_labels))
print("Mainland area:", int(mainland.sum()))
print("Mainland bbox:", mainland_prop.bbox)

# 岛屿：主水体孔洞法
filled_main_water = binary_fill_holes(main_water)
island_mask_raw = filled_main_water & (~main_water) & land
island_mask_raw = clean_mask(island_mask_raw, island_min_pix)

island_lab, island_props = component_props(island_mask_raw)

island_objects = []
island_count = 0

for p in island_props:
    if p.area < control_island_min_pix:
        continue

    minr, minc, maxr, maxc = p.bbox

    # 不要贴影像边缘的岛
    if (
        minr < EDGE_EXCLUDE_PIX or
        minc < EDGE_EXCLUDE_PIX or
        maxr > h - EDGE_EXCLUDE_PIX or
        maxc > w - EDGE_EXCLUDE_PIX
    ):
        continue

    obj = island_lab == p.label
    coords = boundary_pixels(obj)

    coords = coords[
        [
            not is_near_image_edge(tuple(q), h, w, EDGE_EXCLUDE_PIX)
            for q in coords
        ]
    ]

    if len(coords) < 10:
        continue

    key_points = reduce_points_by_angle(coords, max_points=MAX_POINTS_PER_OBJECT)

    if len(key_points) == 0:
        continue

    island_objects.append({
        "name": f"island_{island_count}",
        "type": "island",
        "mask": obj,
        "points": key_points,
        "area": p.area,
        "centroid": p.centroid
    })

    island_count += 1

print(f"参与外围控制的大岛数量: {island_count}")

if ENABLE_BIG_ISLAND_PRIORITY and len(island_objects) > 0:
    mainland_boundary_for_rank = boundary_pixels(mainland & binary_dilation(main_water, morphology.disk(5)))
    mainland_tree_for_rank = None
    if len(mainland_boundary_for_rank) > 0:
        step_rank = max(1, len(mainland_boundary_for_rank) // 5000)
        mainland_tree_for_rank = cKDTree(mainland_boundary_for_rank[::step_rank].astype(float))

    ranked_islands = []
    small_island_pix = max(1, int(SMALL_ISLAND_DOWNWEIGHT_AREA_KM2 * 1_000_000.0 / pixel_area_m2))
    for obj in island_objects:
        centroid = np.asarray(obj.get("centroid", (h / 2, w / 2)), dtype=float)
        nearest_mainland = 0.0
        if mainland_tree_for_rank is not None:
            nearest_mainland = float(mainland_tree_for_rank.query(centroid, k=1)[0])
        area_pix = float(obj.get("area", 0.0))
        big_bonus = 1.0 if area_pix >= small_island_pix else 0.35
        near_bonus = 1.0 / (nearest_mainland + 1.0)
        obj["control_score"] = area_pix * big_bonus + near_bonus * 20000.0
        obj["nearest_mainland_pix"] = nearest_mainland
        ranked_islands.append(obj)

    ranked_islands = sorted(ranked_islands, key=lambda x: x.get("control_score", 0.0), reverse=True)
    if MAX_CONTROL_ISLANDS > 0 and len(ranked_islands) > MAX_CONTROL_ISLANDS:
        print(f"通用大岛优先: 控制岛由 {len(ranked_islands)} 个限制为 {MAX_CONTROL_ISLANDS} 个，远海小岛降权保留为诊断对象。")
        island_objects = ranked_islands[:MAX_CONTROL_ISLANDS]
    else:
        island_objects = ranked_islands


# ============================================================
# 8. 识别大陆锚点连接线
# ============================================================

print("识别大陆锚点：真实桥梁优先，失败则回退大陆—岛屿跨水通道...")

if ENABLE_BRIDGE_CONTROL_POINTS:
    anchor_records, bridge_hint_mask = select_mainland_anchor_connections(
        land=land,
        mainland=mainland,
        main_water=main_water,
        island_objects=island_objects,
        h=h,
        w=w,
    )
else:
    anchor_records = []
    bridge_hint_mask = np.zeros_like(main_water, dtype=bool)
    print("Bridge/cross-water control points disabled: no mainland or island-side bridge points are used.")

# Bridge/cross-water logic is used only on the island side. Mainland-side
# outer-control nodes come from detected mainland headlands, then get pushed
# inland to create a broad land-side buffer.
forced_island_points = []
if ENABLE_BRIDGE_CONTROL_POINTS:
    forced_island_points = [
        rec["island_point"]
        for rec in anchor_records
        if rec.get("island_point") is not None
    ]

island_side_waterway_points, island_side_waterway_records = select_island_side_waterway_control_points(
    mainland=mainland,
    island_objects=island_objects,
    main_water=main_water,
    land=land,
    h=h,
    w=w,
    pixel_area_m2=pixel_area_m2,
)

mainland_key_points = []
mainland_headland_anchor_candidates = extract_mainland_shore_control_points(
    mainland=mainland,
    main_water=main_water,
    h=h,
    w=w,
    max_points=max(8, MAX_MAINLAND_ISLAND_CONNECTIONS * 3),
    min_separation_pix=CROSS_ANCHOR_SEPARATION_PIX,
    shore_buffer_pix=MAINLAND_SHORE_CONTROL_BUFFER_PIX,
    edge_exclude_pix=EDGE_EXCLUDE_PIX,
)
for hp in mainland_headland_anchor_candidates:
    if len(mainland_key_points) >= MAX_MAINLAND_ISLAND_CONNECTIONS:
        break
    if not point_list_contains_near(mainland_key_points, hp, CROSS_ANCHOR_SEPARATION_PIX):
        mainland_key_points.append(hp)

if len(mainland_key_points) < 2:
    relaxed_headland_points = extract_mainland_shore_control_points(
        mainland=mainland,
        main_water=main_water,
        h=h,
        w=w,
        max_points=12,
        min_separation_pix=max(80, CROSS_ANCHOR_SEPARATION_PIX // 2),
        shore_buffer_pix=MAINLAND_SHORE_CONTROL_BUFFER_PIX,
        edge_exclude_pix=EDGE_EXCLUDE_PIX,
    )
    for hp in relaxed_headland_points:
        if len(mainland_key_points) >= 2:
            break
        if not point_list_contains_near(mainland_key_points, hp, max(80, CROSS_ANCHOR_SEPARATION_PIX // 2)):
            mainland_key_points.append(hp)

print(f"Mainland headland anchor count: {len(mainland_key_points)}")
print(f"Island-side bridge/cross-water forced points: {len(forced_island_points)}")
print(f"Island-side nearest-waterway control points: {len(island_side_waterway_points)}")
for i, rec in enumerate(anchor_records):
    print(
        f"Island-side control hint {i+1}: method={rec.get('method')}, "
        f"bridge_anchor_ignored_on_mainland={rec.get('anchor')}, "
        f"island_point={rec.get('island_point')}, length={rec.get('length_pix', 0):.1f}, "
        f"score={rec.get('score', 0):.2f}"
    )
for i, rec in enumerate(island_side_waterway_records):
    print(
        f"Island-side waterway hint {i+1}: island={rec.get('island_name')}, "
        f"target={rec.get('target_type')}:{rec.get('target_name')}, "
        f"island_point={rec.get('island_point')}, target_point={rec.get('target_point')}, "
        f"length={rec.get('length_pix', 0):.1f}, water={rec.get('water_ratio', 0):.2f}, "
        f"land={rec.get('land_ratio', 0):.2f}, score={rec.get('score', 0):.2f}"
    )

# ============================================================
# 9. 汇总关键点，生成候选点集
# ============================================================

print("提取外围关键点...")

all_points = []

mainland_shore_points = extract_mainland_shore_control_points(
    mainland=mainland,
    main_water=main_water,
    h=h,
    w=w,
    max_points=MAINLAND_SHORE_CONTROL_POINTS,
    min_separation_pix=MAINLAND_SHORE_CONTROL_MIN_SEPARATION_PIX,
    shore_buffer_pix=MAINLAND_SHORE_CONTROL_BUFFER_PIX,
    edge_exclude_pix=MAINLAND_SHORE_EDGE_EXCLUDE_PIX,
)

# Mainland side uses sparse headland shore supports plus inland buffer supports.
# The shore supports keep the control polygon from cutting into the bay; the
# pushed supports make the land-side polygon extend inland.
mainland_shore_support_points = []
for p in list(mainland_key_points[:MAX_MAINLAND_ISLAND_CONNECTIONS]) + list(mainland_shore_points):
    if is_near_image_edge(p, h, w, MAINLAND_SHORE_EDGE_EXCLUDE_PIX):
        continue
    if point_list_contains_near(mainland_shore_support_points, p, POINT_DEDUP_DIST_PIX):
        continue
    mainland_shore_support_points.append(p)
    all_points.append(p)

mainland_polygon_points = push_points_into_mainland(
    mainland_key_points[:MAX_MAINLAND_ISLAND_CONNECTIONS],
    mainland,
    h,
    w,
    push_pix=MAINLAND_INLAND_PUSH_PIX,
    window_pix=MAINLAND_INLAND_PUSH_WINDOW_PIX,
)
for p in mainland_polygon_points:
    if not is_near_image_edge(p, h, w, EDGE_EXCLUDE_PIX):
        all_points.append(p)

mainland_shore_polygon_points = push_points_into_mainland(
    mainland_shore_points,
    mainland,
    h,
    w,
    push_pix=MAINLAND_INLAND_PUSH_PIX,
    window_pix=MAINLAND_INLAND_PUSH_WINDOW_PIX,
)
for p in mainland_shore_polygon_points:
    if not is_near_image_edge(p, h, w, MAINLAND_SHORE_EDGE_EXCLUDE_PIX):
        all_points.append(p)

mainland_deep_source_points = mainland_shore_support_points[:MAINLAND_DEEP_SUPPORT_MAX_POINTS]
mainland_deep_polygon_points = push_points_into_mainland(
    mainland_deep_source_points,
    mainland,
    h,
    w,
    push_pix=MAINLAND_DEEP_INLAND_PUSH_PIX,
    window_pix=MAINLAND_DEEP_INLAND_PUSH_WINDOW_PIX,
)
for p in mainland_deep_polygon_points:
    if not is_near_image_edge(p, h, w, EDGE_EXCLUDE_PIX):
        all_points.append(p)
print(
    f"Mainland sparse shore supports={len(mainland_shore_support_points)}, "
    f"inland pushed anchors={len(mainland_polygon_points)}, shore={len(mainland_shore_polygon_points)}, "
    f"deep inland supports={len(mainland_deep_polygon_points)}"
)

for p in forced_island_points[:MAX_MAINLAND_ISLAND_CONNECTIONS]:
    if not is_near_image_edge(p, h, w, EDGE_EXCLUDE_PIX):
        all_points.append(p)

for p in island_side_waterway_points[:ISLAND_SIDE_WATERWAY_MAX_POINTS]:
    if not is_near_image_edge(p, h, w, EDGE_EXCLUDE_PIX):
        all_points.append(p)

for obj in island_objects:
    for p in obj["points"]:
        if not is_near_image_edge(p, h, w, EDGE_EXCLUDE_PIX):
            all_points.append(p)

all_points = remove_near_duplicate_points(all_points, min_dist=POINT_DEDUP_DIST_PIX)

print(f"初始关键点数量: {len(all_points)}")

if len(all_points) < MIN_FINAL_OUTER_POINTS:
    raise RuntimeError("外围关键点过少，无法构建外围限制线。")


# ============================================================
# 10. 通过凸包获得外围点顺序
# ============================================================

print("构建外围点序列...")

xy_points = [rc_to_xy(transform, r, c) for r, c in all_points]
point_poly = Polygon(xy_points).convex_hull

if point_poly.geom_type != "Polygon":
    raise RuntimeError("关键点无法形成有效外围多边形。")

if ENABLE_AUTO_CONTROL_POLYGON_QA:
    point_poly_valid = point_poly.is_valid
    point_poly_area_raw = float(point_poly.area)
    print(f"通用控制面QA: valid={point_poly_valid}, raw_area={point_poly_area_raw:.6f}, points={len(xy_points)}")
    if not point_poly_valid:
        point_poly = point_poly.buffer(0)

hull_coords = list(point_poly.exterior.coords)[:-1]

hull_points_rc = []

for x, y in hull_coords:
    r, c = xy_to_rc(transform, x, y)
    if 0 <= r < h and 0 <= c < w:
        if not is_near_image_edge((r, c), h, w, OUTER_CONTROL_EDGE_EXCLUDE_PIX):
            hull_points_rc.append((r, c))

hull_points_rc = remove_near_duplicate_points(hull_points_rc, min_dist=POINT_DEDUP_DIST_PIX)

if len(hull_points_rc) > MAX_FINAL_POINTS:
    idx = np.linspace(0, len(hull_points_rc) - 1, MAX_FINAL_POINTS).astype(int)
    hull_points_rc = [hull_points_rc[i] for i in idx]

print(f"外围凸包关键点数量: {len(hull_points_rc)}")


# ============================================================
# 11. 连线硬约束过滤
# ============================================================

print("过滤向外海/影像边界延伸的线段...")

filtered_points = []

n = len(hull_points_rc)

for i in range(n):
    p1 = hull_points_rc[i]
    p2 = hull_points_rc[(i + 1) % n]

    if is_near_image_edge(p1, h, w, OUTER_CONTROL_EDGE_EXCLUDE_PIX):
        continue
    if is_near_image_edge(p2, h, w, OUTER_CONTROL_EDGE_EXCLUDE_PIX):
        continue

    # 大陆两个锚点之间的闭合边允许存在，不做延长碰边剔除
    is_mainland_closing = False
    if len(mainland_key_points) >= 2:
        a, b = mainland_key_points[0], mainland_key_points[1]
        if (p1 == a and p2 == b) or (p1 == b and p2 == a):
            is_mainland_closing = True

    if not is_mainland_closing:
        if line_extension_hits_image_edge(
            p1,
            p2,
            h,
            w,
            factor=EXTEND_TO_EDGE_FACTOR
        ):
            print("舍弃外海延伸线:", p1, p2)
            continue

    filtered_points.append(p1)

if len(filtered_points) >= MIN_FINAL_OUTER_POINTS:
    final_points = filtered_points
else:
    print("警告：外海延伸过滤后点过少，回退到边缘过滤后的凸包点。")
    final_points = hull_points_rc

final_points = sort_points_clockwise(final_points)
final_points = remove_near_duplicate_points(final_points, min_dist=POINT_DEDUP_DIST_PIX)

mainland_priority_points = list(mainland_shore_points) + list(mainland_key_points[:MAX_MAINLAND_ISLAND_CONNECTIONS])
final_points = insert_priority_points_into_ring(
    ring_points=final_points,
    priority_points=mainland_priority_points,
    h=h,
    w=w,
    max_insert_points=MAX_MAINLAND_HEADLAND_INSERT_POINTS,
    max_segment_dist_ratio=MAINLAND_HEADLAND_INSERT_MAX_DIST_RATIO,
    min_dist_pix=POINT_DEDUP_DIST_PIX,
)
final_points = remove_near_duplicate_points(final_points, min_dist=POINT_DEDUP_DIST_PIX)

print(f"最终外围控制点数量: {len(final_points)}")

if len(final_points) < MIN_FINAL_OUTER_POINTS:
    raise RuntimeError("最终外围控制点过少，无法输出闭合线。")

# 如果两个大陆锚点直接闭合边过长，则自动插入大陆近水岸线中间控制点
final_points = insert_mainland_midpoint_if_needed(
    final_points=final_points,
    mainland_key_points=mainland_key_points[:2],
    mainland=mainland,
    main_water=main_water,
    h=h,
    w=w,
)

final_points = remove_near_duplicate_points(
    final_points,
    min_dist=POINT_DEDUP_DIST_PIX
)

print(f"插入大陆中间点后外围控制点数量: {len(final_points)}")

if len(final_points) < MIN_FINAL_OUTER_POINTS:
    raise RuntimeError("插入大陆中间点后外围控制点过少，无法输出闭合线。")


# ============================================================
# 12. 输出外围限制线
# ============================================================

from bay_boundary.solvers.island_chain_outer_control import optimize_outer_control

final_points, outer_control_decision = optimize_outer_control(
    final_points, land, water, mode=OUTER_CONTROL_MODE
)
outer_control_decision["bay_name"] = BAY_NAME
outer_control_decision["input_tif"] = INPUT_NMDWI_TIF
outer_control_decision["threshold"] = float(threshold)
with open(OUTER_CONTROL_DECISION_JSON, "w", encoding="utf-8") as decision_file:
    json.dump(outer_control_decision, decision_file, ensure_ascii=False, indent=2)
print("外围控制规则:", outer_control_decision["algorithm"], outer_control_decision["reason"])

print("输出外围限制线 shp...")

outer_line = line_from_points(transform, final_points, close=True)

gdf = gpd.GeoDataFrame(
    {
        "type": ["outer_constraint"],
        "n_points": [len(final_points)]
    },
    geometry=[outer_line],
    crs=crs
)

gdf.to_file(out_outer_line, encoding="utf-8")

print("外围限制线输出完成:")
print(out_outer_line)


# ============================================================
# 13. 输出关键点
# ============================================================

if WRITE_KEY_POINTS:
    point_geoms = []
    point_ids = []
    ptypes = []

    mainland_anchor_set = set(mainland_key_points[:2])
    mainland_shore_set = set(mainland_shore_points)
    forced_island_set = set(forced_island_points[:2])

    for i, (r, c) in enumerate(final_points):
        x, y = rc_to_xy(transform, r, c)
        point_geoms.append(Point(x, y))
        point_ids.append(i)

        p = (r, c)
        if p in mainland_anchor_set:
            ptypes.append("mainland_anchor")
        elif p in mainland_shore_set:
            ptypes.append("mainland_shore_control")
        elif p in forced_island_set:
            ptypes.append("forced_island_end")
        else:
            ptypes.append("outer_key")

    point_gdf = gpd.GeoDataFrame(
        {
            "id": point_ids,
            "type": ptypes
        },
        geometry=point_geoms,
        crs=crs
    )

    point_gdf.to_file(out_key_points, encoding="utf-8")

    print("外围关键点输出完成:")
    print(out_key_points)


# ============================================================
# 14. 输出大陆锚点连接线诊断
# ============================================================

if WRITE_BRIDGE_DEBUG and len(anchor_records) > 0:
    bridge_geoms = []
    ids = []
    methods = []
    lengths = []
    scores = []

    for i, rec in enumerate(anchor_records):
        bridge_geoms.append(line_to_geom(transform, rec["anchor"], rec["island_point"]))
        ids.append(i)
        methods.append(rec.get("method", "unknown"))
        lengths.append(rec.get("length_pix", 0.0))
        scores.append(rec.get("score", 0.0))

    bridge_gdf = gpd.GeoDataFrame(
        {
            "id": ids,
            "method": methods,
            "len_pix": lengths,
            "score": scores
        },
        geometry=bridge_geoms,
        crs=crs
    )

    bridge_gdf.to_file(out_bridge_shp, encoding="utf-8")
    print("大陆锚点连接线诊断输出完成:")
    print(out_bridge_shp)

print("处理完成。")


print("\n第一阶段完成，外围限制线：", OUTER_LINE_SHP)

# ============================================================
# 第二阶段：外围约束内提取最终海湾边界
# ============================================================

"""
宁波舟山港 —— 基于外围限制线的港区边界提取（V5：内部水域海岸线边界增强版）
------------------------------------------------
输入：
1. NMDWI / MNDWI 水体指数影像
2. 已生成的外围限制线 shp

输出：
1. 最终港区边界 shp
2. 诊断用：外围约束面、采用割线、岛屿、大陆锚点/人工结构候选等

核心逻辑：
1. 外围限制线作为最高优先级硬约束；
2. 只在外围限制线内部识别港区水体；
3. 大岛作为边界控制对象，岛体不纳入最终水体；
4. 取消岛屿—岛屿、岛屿—大陆等岛屿直线连线；
5. 图像边缘不参与闭合；
6. 保留港区主体水体，输出最终面边界；7. 对最终边界内所有非陆地（水体）的海岸线另行输出为边界线。
"""

import os
import math
import warnings
import numpy as np
import rasterio
import geopandas as gpd

from rasterio.features import shapes, rasterize, sieve
from rasterio.transform import xy
from shapely.geometry import shape, LineString, Polygon, MultiPolygon
from shapely.ops import unary_union, polygonize

from skimage import filters, measure, morphology
from skimage.draw import line as draw_line

from scipy.ndimage import (
    binary_fill_holes,
    binary_dilation,
    binary_erosion,
    binary_opening,
    label as ndi_label,
)
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")


# ============================================================
# 1. 输入输出（由顶部 CONFIG 统一控制）
# ============================================================

nmdwi_tif = INPUT_NMDWI_TIF
outer_constraint_shp = OUTER_LINE_SHP
out_dir = FINAL_DIR
os.makedirs(out_dir, exist_ok=True)

out_final_boundary = FINAL_BOUNDARY_POLYGON_SHP
out_constraint_polygon = CONSTRAINT_POLYGON_SHP
out_cut_lines = DEBUG_CUT_LINES_SHP
out_islands = DEBUG_ISLANDS_SHP
out_big_island_inner_coast = DEBUG_BIG_ISLAND_COAST_SHP
out_structure = DEBUG_STRUCTURE_SHP
out_port_candidate = DEBUG_PORT_CANDIDATE_SHP
out_final_boundary_lines = FINAL_BOUNDARY_LINES_SHP
out_internal_coastline = INTERNAL_COASTLINE_SHP

TEST9_STYLE_FINAL_BOUNDARY_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_最终闭合海湾边界.shp")
TEST9_STYLE_FINAL_POLYGON_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_最终海湾水体面.shp")
TEST9_STYLE_SUMMARY_TXT = os.path.join(FINAL_DIR, f"{BAY_NAME}_统计与日志.txt")

WRITE_DEBUG = True


# ============================================================
# 2. 参数区
# ============================================================

NMDWI_THRESHOLD = None
THRESHOLD_OFFSET = 0.0

# 基础清理
MIN_WATER_SIZE = 200
MIN_LAND_SIZE = 100
MIN_MAIN_WATER_SIZE = 1000

# 外围约束
EDGE_EXCLUDE_PIX = int(os.environ.get("EDGE_EXCLUDE_PIX", "50"))
OUTER_MASK_BUFFER_PIX = 0       # 若外围线略偏小，可设 1~3；一般保持 0
STRICT_OUTER_CLIP = True        # 最终结果强制裁剪在外围约束内

# 岛屿
ISLAND_MIN_AREA_KM2 = float(os.environ.get("ISLAND_MIN_AREA_KM2", "5.0"))
ISLAND_MAX_AREA_KM2 = float(os.environ.get("ISLAND_MAX_AREA_KM2", "1000.0"))
ISLAND_SURROUND_WATER_RATIO_MIN = 0.20
ISLAND_WATER_RING_PIX = 3
EXCLUDE_ISLAND_BODY_FROM_FINAL = True
ISLAND_EXCLUSION_BUFFER_PIX = 1

# 大岛内侧海岸线优先：
# 大岛不再优先用长直线跨越，而是让最终边界自然沿其港区内侧海岸线走；
# 只有大岛之间/大岛与大陆之间存在较短缺口时，才允许短割线补接。
BIG_ISLAND_MIN_AREA_KM2 = float(os.environ.get("BIG_ISLAND_MIN_AREA_KM2", "20.0"))
BIG_ISLAND_GAP_MAX_PIX = 120
BIG_ISLAND_TO_MAINLAND_GAP_MAX_PIX = 180
BIG_ISLAND_COAST_PRIORITY = True

# V4 边界优先级：
# 1）外围限制线 outer_constraint_shp 优先级最高；
# 2）大岛屿在外围划定范围内的海岸线优先作为边界线；
# 3）取消所有岛屿直线连线：岛屿—岛屿、岛屿—大陆、岛屿—人工结构均不再作为边界线。
ENABLE_ISLAND_CONNECTION_LINES = False
ENABLE_MAINLAND_ISLAND_LINES = False
ENABLE_ISLAND_STRUCTURE_LINES = False

# 大岛海岸线硬约束：
# 将大岛外围约束内海岸线烧入水体切分，使其优先于任何直线补线。
BIG_ISLAND_HARD_COAST_BURN = True
BIG_ISLAND_COAST_BURN_WIDTH_PIX = 2

# 大陆海岸线硬约束：
# 大陆侧海岸线优先级高于岛链闭合线，防止南岸/东岸大陆被最终水体平滑吃掉。
EXCLUDE_MAINLAND_BODY_FROM_FINAL = True
MAINLAND_EXCLUSION_BUFFER_PIX = 0
MAINLAND_HARD_COAST_BURN = True
MAINLAND_COAST_BURN_WIDTH_PIX = 1

# 保留诊断割线时的外边界距离阈值；
# 由于 V4 取消岛屿连线，正常情况下 selected_lines 应为空或只含非岛屿辅助线。
OUTER_LINE_KEEP_BUFFER_PIX = 12
INTERIOR_LINE_REMOVE_BUFFER_PIX = 8

# 最终边界平滑，去除细长突出/锯齿
SMOOTH_FINAL_MASK = True
SMOOTH_OPEN_CLOSE_PIX = 3
VECTOR_SIMPLIFY_PIX = 1.5

# V5：在最终边界内部补充所有非陆地（水体）的海岸线作为边界线
OUTPUT_INTERNAL_WATER_COASTLINE = True
INTERNAL_COAST_DILATE_PIX = 1
INTERNAL_COAST_MIN_PIX = 5

# 大陆
MAINLAND_WEST_EDGE_FACTOR = 2
MAINLAND_ANCHOR_MAX_COL_RATIO = 0.55

# 岛屿/大陆割线
CONNECT_MAX_DIST_PIX = 900
CONNECT_MIN_DIST_PIX = 4
LINE_WATER_RATIO_MIN = 0.40
LINE_LAND_RATIO_MAX = 0.50
LINE_MAX_LENGTH_FOR_BURN = 900
MAX_SELECTED_LINES = 28
BURN_WIDTH_PIX = 2

# 约束：割线延长碰影像边缘则舍弃
EXTEND_TO_EDGE_FACTOR = 2.5

# 人工结构/港口候选
COAST_BUFFER_PIX = 30
STRUCTURE_MIN_AREA = 15
STRUCTURE_MAX_AREA = 30000
STRUCTURE_MIN_ELONGATION = 2.0
STRUCTURE_MAX_WIDTH_PIX = 60
STRUCTURE_MIN_LENGTH_PIX = 8

PORT_BUFFER_PIX = 30
PORT_MIN_SIZE = 50
PORT_EDGE_DENSITY_MIN = 0.035

# 最终连通域评分
MIN_BAY_WATER_AREA = 500
W_PORT_COVER = 12.0
W_STRUCTURE_COVER = 6.0
W_OUTER_CENTER = 200.0
W_AREA = 0.02
# Edge contact is a weak warning, not a hard rejection. Large island-chain bays
# often legitimately touch the raster frame or the outer-control frame.
W_EDGE_PENALTY = float(os.environ.get("W_EDGE_PENALTY", "500.0"))
W_ISLAND_OVERLAP = 1e7

# ---------- Universal island-chain fusion switches ----------
ENABLE_UNIVERSAL_MAINLAND_PRIORITY = os.environ.get("ENABLE_UNIVERSAL_MAINLAND_PRIORITY", "1") != "0"
ENABLE_BIG_ISLAND_PRIORITY = os.environ.get("ENABLE_BIG_ISLAND_PRIORITY", "1") != "0"
ENABLE_AUTO_CONTROL_POLYGON_QA = os.environ.get("ENABLE_AUTO_CONTROL_POLYGON_QA", "1") != "0"
ENABLE_NARROW_CHANNEL_CANDIDATES = os.environ.get("ENABLE_NARROW_CHANNEL_CANDIDATES", "0") != "0"
ENABLE_NARROW_CHANNEL_DIRECT_CUT = os.environ.get("ENABLE_NARROW_CHANNEL_DIRECT_CUT", "1") != "0"
PROTECT_INTERNAL_CONNECTED_NARROW_WATER = os.environ.get("PROTECT_INTERNAL_CONNECTED_NARROW_WATER", "1") != "0"
ENABLE_RIVER_MOUTH_DIRECT_CUT = os.environ.get("ENABLE_RIVER_MOUTH_DIRECT_CUT", "1") != "0"
ENABLE_ISLAND_HOLE_CARVE = os.environ.get("ENABLE_ISLAND_HOLE_CARVE", "1") != "0"
ENABLE_COMPAT_OUTPUTS = os.environ.get("ENABLE_COMPAT_OUTPUTS", "1") != "0"
ENABLE_ISLAND_CHAIN_QA = os.environ.get("ENABLE_ISLAND_CHAIN_QA", "1") != "0"

MAX_CONTROL_ISLANDS = int(os.environ.get("MAX_CONTROL_ISLANDS", "8"))
SMALL_ISLAND_DOWNWEIGHT_AREA_KM2 = float(os.environ.get("SMALL_ISLAND_DOWNWEIGHT_AREA_KM2", "8.0"))
NARROW_CHANNEL_OPEN_PIX = int(os.environ.get("NARROW_CHANNEL_OPEN_PIX", "5"))
NARROW_CHANNEL_MIN_PIX = int(os.environ.get("NARROW_CHANNEL_MIN_PIX", "80"))
NARROW_CHANNEL_BURN_WIDTH_PIX = int(os.environ.get("NARROW_CHANNEL_BURN_WIDTH_PIX", "1"))
NARROW_CHANNEL_OUTER_EDGE_BUFFER_PIX = int(os.environ.get("NARROW_CHANNEL_OUTER_EDGE_BUFFER_PIX", "18"))
RIVER_MOUTH_OPEN_PIX = int(os.environ.get("RIVER_MOUTH_OPEN_PIX", "9"))
RIVER_MOUTH_MIN_PIX = int(os.environ.get("RIVER_MOUTH_MIN_PIX", "120"))
RIVER_MOUTH_MIN_LENGTH_PIX = int(os.environ.get("RIVER_MOUTH_MIN_LENGTH_PIX", "80"))
RIVER_MOUTH_MAX_WIDTH_PIX = int(os.environ.get("RIVER_MOUTH_MAX_WIDTH_PIX", "70"))
RIVER_MOUTH_MAINLAND_BUFFER_PIX = int(os.environ.get("RIVER_MOUTH_MAINLAND_BUFFER_PIX", "24"))
RIVER_MOUTH_BURN_WIDTH_PIX = int(os.environ.get("RIVER_MOUTH_BURN_WIDTH_PIX", "2"))
ISLAND_HOLE_MIN_AREA_KM2 = float(os.environ.get("ISLAND_HOLE_MIN_AREA_KM2", "0.03"))
QA_REPORT_CSV = os.path.join(FINAL_DIR, f"{BAY_NAME}_island_chain_universal_qa.csv")
DEBUG_NARROW_CHANNEL_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_narrow_channel_candidates.shp")
COMPAT_FINAL_WATER_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_最终海湾水体面.shp")
COMPAT_FINAL_BOUNDARY_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_最终海湾边界.shp")
COMPAT_MOUTH_LINE_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_湾口线.shp")
COMPAT_CONTROL_LINE_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_岛链控制线.shp")
COMPAT_CONTROL_POLYGON_SHP = os.path.join(FINAL_DIR, f"{BAY_NAME}_岛链控制面.shp")


# ============================================================
# 3. 工具函数
# ============================================================

def estimate_pixel_area_m2(transform, crs, height, width):
    px_w = abs(float(transform.a))
    px_h = abs(float(transform.e))

    if crs is not None and getattr(crs, "is_projected", False):
        return px_w * px_h

    _, center_lat = xy(transform, height / 2.0, width / 2.0)
    lat_rad = math.radians(float(center_lat))
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * max(0.01, math.cos(lat_rad))
    return px_w * m_per_deg_lon * px_h * m_per_deg_lat


def fast_remove_small(mask, min_size=100):
    mask = mask.astype(bool)

    if min_size is None or min_size <= 1 or not mask.any():
        return mask

    try:
        return sieve(mask.astype(np.uint8), size=int(min_size), connectivity=8).astype(bool)
    except Exception:
        compact = binary_opening(mask, morphology.disk(1))
        lab, n = ndi_label(compact.astype(bool))
        if n == 0:
            return compact.astype(bool)
        if n > 2_000_000:
            return compact.astype(bool)
        counts = np.bincount(lab.ravel())
        keep = counts >= min_size
        keep[0] = False
        return keep[lab]


def clean_mask(mask, min_size=100, fill=False):
    mask = fast_remove_small(mask.astype(bool), min_size)
    if fill:
        mask = binary_fill_holes(mask)
    return mask.astype(bool)


def component_props(mask):
    lab = measure.label(mask.astype(bool), connectivity=2)
    props = measure.regionprops(lab)
    return lab, props


def touches_border(prop, h, w, pix=2):
    minr, minc, maxr, maxc = prop.bbox
    return minr <= pix or minc <= pix or maxr >= h - pix or maxc >= w - pix


def is_near_image_edge(p, h, w, edge=50):
    r, c = p
    return r < edge or c < edge or r > h - edge or c > w - edge


def line_extension_hits_image_edge(p1, p2, h, w, factor=2.5):
    r1, c1 = float(p1[0]), float(p1[1])
    r2, c2 = float(p2[0]), float(p2[1])

    dr = r2 - r1
    dc = c2 - c1

    if abs(dr) + abs(dc) < 1e-6:
        return True

    q1 = (r1 - dr * factor, c1 - dc * factor)
    q2 = (r2 + dr * factor, c2 + dc * factor)

    def outside(q):
        r, c = q
        return r <= 0 or c <= 0 or r >= h - 1 or c >= w - 1

    return outside(q1) or outside(q2)


def rc_to_xy(transform, r, c):
    x, y = xy(transform, int(round(r)), int(round(c)))
    return x, y


def line_from_rc(transform, p1, p2):
    x1, y1 = rc_to_xy(transform, p1[0], p1[1])
    x2, y2 = rc_to_xy(transform, p2[0], p2[1])
    return LineString([(x1, y1), (x2, y2)])


def sample_line(mask, p1, p2):
    rr, cc = draw_line(
        int(round(p1[0])),
        int(round(p1[1])),
        int(round(p2[0])),
        int(round(p2[1]))
    )

    valid = (
        (rr >= 0) &
        (rr < mask.shape[0]) &
        (cc >= 0) &
        (cc < mask.shape[1])
    )

    rr = rr[valid]
    cc = cc[valid]

    if len(rr) == 0:
        return np.array([], dtype=bool), rr, cc

    return mask[rr, cc], rr, cc


def sample_line_ratio(mask, p1, p2):
    vals, _, _ = sample_line(mask, p1, p2)
    if vals.size == 0:
        return 0.0
    return float(np.mean(vals))


def burn_line(mask, p1, p2, width=2):
    vals, rr, cc = sample_line(mask, p1, p2)
    if rr.size == 0:
        return mask

    burn = np.zeros_like(mask, dtype=bool)
    burn[rr, cc] = True

    if width > 1:
        burn = binary_dilation(burn, morphology.disk(width))

    out = mask.copy()
    out[burn] = False
    return out


def boundary_pixels(obj_mask):
    edge = obj_mask & (~binary_erosion(obj_mask, morphology.disk(1)))
    coords = np.column_stack(np.where(edge))
    if coords.shape[0] == 0:
        coords = np.column_stack(np.where(obj_mask))
    return coords


def raster_to_polygons(mask, transform, crs):
    geoms = []
    vals = []

    mask_u8 = mask.astype(np.uint8)

    for geom, val in shapes(mask_u8, mask=mask.astype(bool), transform=transform):
        if val == 1:
            geoms.append(shape(geom))
            vals.append(1)

    if not geoms:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    return gpd.GeoDataFrame({"value": vals}, geometry=geoms, crs=crs)


def safe_write(gdf, path, encoding="utf-8"):
    if gdf is not None and len(gdf) > 0:
        gdf = gdf.copy()
        gdf["geometry"] = gdf.geometry.apply(
            lambda geom: LineString(geom.coords)
            if geom is not None and not geom.is_empty and geom.geom_type == "LinearRing"
            else geom
        )
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
        if len(gdf) == 0:
            return
        gdf.to_file(path, encoding=encoding)
        print("输出:", path)


def closed_line_to_polygon(geom):
    """
    外围约束 shp 可能是 Polygon，也可能是闭合 LineString。
    此函数统一转换为 Polygon/MultiPolygon。
    """
    if geom is None or geom.is_empty:
        return None

    if geom.geom_type == "Polygon":
        return geom

    if geom.geom_type == "MultiPolygon":
        return geom

    if geom.geom_type == "LineString":
        coords = list(geom.coords)
        if len(coords) < 3:
            return None
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly

    if geom.geom_type == "MultiLineString":
        merged = unary_union(geom)
        polys = list(polygonize(merged))
        if len(polys) > 0:
            return max(polys, key=lambda p: p.area)

        # 回退：取所有坐标构造凸包
        coords = []
        for g in geom.geoms:
            coords.extend(list(g.coords))
        if len(coords) >= 3:
            return Polygon(coords).convex_hull
        return None

    return None


def load_outer_constraint_polygon(shp_path, target_crs):
    gdf = gpd.read_file(shp_path)

    if gdf.empty:
        raise RuntimeError("外围限制 shp 为空。")

    if gdf.crs is not None and target_crs is not None and gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)

    geom = unary_union(gdf.geometry)

    poly = closed_line_to_polygon(geom)

    if poly is None or poly.is_empty:
        raise RuntimeError("无法从外围限制线构造有效面，请检查 shp 是否为闭合线。")

    if not poly.is_valid:
        poly = poly.buffer(0)

    return poly


def make_edge_mask(h, w, edge_pix):
    m = np.zeros((h, w), dtype=bool)
    m[:edge_pix, :] = True
    m[-edge_pix:, :] = True
    m[:, :edge_pix] = True
    m[:, -edge_pix:] = True
    return m


def filter_selected_lines_to_outer_boundary(selected_lines, bay_poly, transform, keep_buffer_pix=12):
    """
    V4：取消岛屿直线连线后，正常情况下不会再有 island 相关割线。
    此函数仅用于诊断输出：只保留贴近最终 polygon 外边界的非岛屿辅助线。
    """
    if not selected_lines or bay_poly is None or bay_poly.is_empty:
        return selected_lines

    pix = max(abs(float(transform.a)), abs(float(transform.e)))
    keep_dist = pix * keep_buffer_pix

    if not bay_poly.is_valid:
        bay_poly = bay_poly.buffer(0)

    exterior = bay_poly.boundary
    kept = []

    for item in selected_lines:
        geom = item.get("geometry")
        if geom is None or geom.is_empty:
            continue

        # 再次硬过滤：任何涉及 island 的线都不输出
        if "island" in (item.get("type_a"), item.get("type_b")):
            continue

        if geom.distance(exterior) <= keep_dist:
            kept.append(item)

    return kept



def raster_mask_boundary_lines(mask, transform, crs, min_area_pix=5, line_type="coastline"):
    """
    将二值水体 mask 转为边界线。
    输出包括外边界和内部洞边界，用于把最终范围内所有非陆地（水体）的海岸线画成线。
    """
    gdf = raster_to_polygons(mask, transform, crs)

    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    records = []

    for idx, geom in enumerate(gdf.geometry):
        if geom is None or geom.is_empty:
            continue

        if not geom.is_valid:
            geom = geom.buffer(0)

        if geom.is_empty:
            continue

        # 过滤过小碎水体
        if geom.area <= 0:
            continue

        boundary = geom.boundary

        if boundary is None or boundary.is_empty:
            continue

        records.append({
            "id": idx,
            "type": line_type,
            "geometry": boundary
        })

    if not records:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    return gpd.GeoDataFrame(records, geometry="geometry", crs=crs)


def polygon_boundary_lines(gdf, crs, line_type="final_boundary"):
    """
    将最终 polygon 的 exterior/interior 都输出为线。
    这样最终边界内的岛屿洞边界也会作为边界线显示。
    """
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    records = []

    for idx, geom in enumerate(gdf.geometry):
        if geom is None or geom.is_empty:
            continue

        if not geom.is_valid:
            geom = geom.buffer(0)

        if geom.geom_type == "Polygon":
            records.append({
                "id": idx,
                "type": line_type,
                "geometry": LineString(geom.exterior.coords)
            })

            for j, interior in enumerate(geom.interiors):
                records.append({
                    "id": idx,
                    "type": "internal_hole_boundary",
                    "geometry": LineString(interior.coords)
                })

        elif geom.geom_type == "MultiPolygon":
            k = 0
            for poly in geom.geoms:
                records.append({
                    "id": idx,
                    "type": line_type,
                    "geometry": LineString(poly.exterior.coords)
                })
                for interior in poly.interiors:
                    records.append({
                        "id": idx,
                        "type": "internal_hole_boundary",
                        "geometry": LineString(interior.coords)
                    })
                k += 1

    if not records:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    return gpd.GeoDataFrame(records, geometry="geometry", crs=crs)


def smooth_polygon_geometry(geom, simplify_tol):
    """
    轻微矢量简化，保留主体外边界，减少锯齿。
    """
    if geom is None or geom.is_empty:
        return geom

    g = geom
    if not g.is_valid:
        g = g.buffer(0)

    if simplify_tol and simplify_tol > 0:
        g = g.simplify(simplify_tol, preserve_topology=True)

    if not g.is_valid:
        g = g.buffer(0)

    return g


def exterior_boundary_line(geom):
    """
    与 test9.py 保持一致：最终闭合边界只取最大 polygon 的外环。
    """
    if geom is None or geom.is_empty:
        return None

    g = geom
    if not g.is_valid:
        g = g.buffer(0)

    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda p: p.area)

    if g.geom_type != "Polygon" or g.is_empty:
        return None

    return LineString(list(g.exterior.coords))


def geometry_line_length_m(geom, crs):
    if geom is None or geom.is_empty:
        return 0.0

    if crs is not None and getattr(crs, "is_projected", False):
        return float(geom.length)

    try:
        if geom.geom_type == "LineString":
            xs, ys = zip(*list(geom.coords))
            return abs(float(GEOD.line_length(xs, ys)))
        if geom.geom_type in ("MultiLineString", "GeometryCollection"):
            return sum(geometry_line_length_m(g, crs) for g in geom.geoms)
    except Exception:
        pass

    return float(geom.length)


def geometry_area_m2(geom, crs):
    if geom is None or geom.is_empty:
        return 0.0

    if crs is not None and getattr(crs, "is_projected", False):
        return abs(float(geom.area))

    try:
        area, _ = GEOD.geometry_area_perimeter(geom)
        return abs(float(area))
    except Exception:
        return abs(float(geom.area))


def largest_polygon_geom(geom):
    if geom is None or geom.is_empty:
        return geom
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda p: p.area).buffer(0)
    return geom


def write_simple_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(fieldnames) + "\n")
        for row in rows:
            values = []
            for name in fieldnames:
                value = row.get(name, "")
                text = str(value).replace('"', '""')
                if "," in text or "\n" in text:
                    text = f'"{text}"'
                values.append(text)
            f.write(",".join(values) + "\n")


def carve_island_holes_from_polygon(bay_poly, island_mask, transform, crs, min_area_km2=0.03):
    if bay_poly is None or bay_poly.is_empty or island_mask is None or not island_mask.any():
        return bay_poly, []

    island_gdf = raster_to_polygons(island_mask, transform, crs)
    if island_gdf is None or len(island_gdf) == 0:
        return bay_poly, []

    min_area_m2 = float(min_area_km2) * 1_000_000.0
    carved = bay_poly
    carved_islands = []

    for geom in island_gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            continue
        inter = geom.intersection(carved)
        if inter.is_empty:
            continue
        if geometry_area_m2(inter, crs) < min_area_m2:
            continue
        carved = carved.difference(inter).buffer(0)
        carved_islands.append(inter)

    return largest_polygon_geom(carved), carved_islands


def carve_inner_land_holes_from_polygon(bay_poly, land_mask, mainland_mask, outer_mask, transform, crs, min_area_km2=0.03):
    if bay_poly is None or bay_poly.is_empty or land_mask is None or not land_mask.any():
        return bay_poly, []

    candidate = land_mask.astype(bool).copy()
    if outer_mask is not None:
        candidate &= outer_mask.astype(bool)
    if mainland_mask is not None and mainland_mask.any():
        candidate &= ~mainland_mask.astype(bool)

    if not candidate.any():
        return bay_poly, []

    land_gdf = raster_to_polygons(candidate, transform, crs)
    if land_gdf is None or len(land_gdf) == 0:
        return bay_poly, []

    pix = max(abs(float(transform.a)), abs(float(transform.e)))
    boundary_tol = pix * 2.5
    min_area_m2 = float(min_area_km2) * 1_000_000.0
    carved = bay_poly
    carved_islands = []
    bay_boundary = bay_poly.boundary

    for geom in land_gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        inter = geom.intersection(carved)
        if inter.is_empty:
            continue
        if geometry_area_m2(inter, crs) < min_area_m2:
            continue
        # Mainland fragments and shore-attached land should shape the outer
        # coastline, not become interior holes.
        if inter.distance(bay_boundary) <= boundary_tol:
            continue
        carved = carved.difference(inter).buffer(0)
        carved_islands.append(inter)

    return largest_polygon_geom(carved), carved_islands


def river_mouth_cut_mask(
    water_mask,
    mainland_mask,
    outer_mask,
    open_pix=9,
    min_pix=120,
    min_length_pix=80,
    max_width_pix=70,
    mainland_buffer_pix=24,
):
    """
    Detect river-mouth / river-channel water entering the bay and burn it away.

    The goal is not to trace the river inward. Narrow, elongated water branches
    attached to the mainland side are treated as mouth-crossing cut masks, so the
    final bay water stops at the mouth.
    """
    if water_mask is None or not water_mask.any() or open_pix <= 0:
        return np.zeros_like(water_mask, dtype=bool)

    work_water = water_mask.astype(bool)
    if outer_mask is not None:
        work_water &= outer_mask.astype(bool)

    opened = morphology.binary_opening(work_water, morphology.disk(open_pix))
    narrow = work_water & (~opened)
    narrow = clean_mask(narrow, min_size=min_pix, fill=False)
    if not narrow.any():
        return np.zeros_like(work_water, dtype=bool)

    mainland_near = binary_dilation(mainland_mask.astype(bool), morphology.disk(mainland_buffer_pix))
    lab, props = component_props(narrow)
    out = np.zeros_like(work_water, dtype=bool)

    for prop in props:
        if prop.area < min_pix:
            continue
        minr, minc, maxr, maxc = prop.bbox
        height = maxr - minr
        width = maxc - minc
        long_axis = max(height, width)
        short_axis = max(1, min(height, width))
        if long_axis < min_length_pix:
            continue
        if short_axis > max_width_pix:
            continue
        obj = lab == prop.label
        mainland_contact = int(np.sum(obj & mainland_near))
        if mainland_contact <= 0:
            continue
        # Prefer river-like branches over broad bay coves.
        elongation = float(long_axis / short_axis)
        if elongation < 1.6 and prop.area > min_pix * 3:
            continue
        out |= obj

    return out


def narrow_channel_cut_mask(
    water_mask,
    open_pix=5,
    min_pix=80,
    outer_mask=None,
    protect_internal=True,
    outer_edge_buffer_pix=18,
):
    if water_mask is None or not water_mask.any() or open_pix <= 0:
        return np.zeros_like(water_mask, dtype=bool)

    work_water = water_mask.astype(bool)
    opened = morphology.binary_opening(work_water, morphology.disk(open_pix))
    narrow = work_water & (~opened)
    narrow = clean_mask(narrow, min_size=min_pix, fill=False)

    if not protect_internal or outer_mask is None or not narrow.any():
        return narrow

    # Keep internally connected narrow water inside the bay. Only narrow pieces
    # touching the outer control edge are burned here; mainland river mouths are
    # handled by river_mouth_cut_mask before this step.
    om = outer_mask.astype(bool)
    outer_edge = om & (~binary_erosion(om, morphology.disk(1)))
    outer_edge_zone = binary_dilation(outer_edge, morphology.disk(max(1, outer_edge_buffer_pix)))

    lab, props = component_props(narrow)
    out = np.zeros_like(narrow, dtype=bool)
    protected_count = 0
    cut_count = 0
    for prop in props:
        obj = lab == prop.label
        if np.any(obj & outer_edge_zone):
            out |= obj
            cut_count += 1
        else:
            protected_count += 1

    if protected_count:
        print(f"Protected internal connected narrow-water components: {protected_count}; outer-edge narrow cuts: {cut_count}")
    return out


def narrow_channel_candidate_gdf(bay_water_mask, transform, crs, open_pix=5, min_pix=80):
    if bay_water_mask is None or not bay_water_mask.any() or open_pix <= 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    narrow = narrow_channel_cut_mask(bay_water_mask, open_pix=open_pix, min_pix=min_pix, protect_internal=False)
    gdf = mask_to_gdf(narrow, transform, crs)
    if len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    gdf["type"] = "narrow_channel_candidate"
    gdf["area_m2"] = gdf.geometry.apply(lambda g: geometry_area_m2(g, crs))
    return gdf

def island_chain_quality_rows(bay_poly, control_poly, selected_lines, carved_islands, narrow_channels, crs):
    bay_area = geometry_area_m2(bay_poly, crs) / 1_000_000.0 if bay_poly is not None else 0.0
    control_area = geometry_area_m2(control_poly, crs) / 1_000_000.0 if control_poly is not None else 0.0
    boundary = bay_poly.boundary if bay_poly is not None and not bay_poly.is_empty else None
    boundary_km = geometry_line_length_m(boundary, crs) / 1000.0 if boundary is not None else 0.0
    valid = bool(bay_poly is not None and not bay_poly.is_empty and bay_poly.is_valid)
    ratio = control_area / bay_area if bay_area > 0 else 0.0
    narrow_count = 0 if narrow_channels is None else len(narrow_channels)

    rows = [
        {"metric": "bay_area_km2", "value": round(bay_area, 6), "status": "ok" if bay_area > 0 else "fail"},
        {"metric": "boundary_length_km", "value": round(boundary_km, 6), "status": "ok" if boundary_km > 0 else "fail"},
        {"metric": "polygon_valid", "value": int(valid), "status": "ok" if valid else "warn"},
        {"metric": "control_area_km2", "value": round(control_area, 6), "status": "ok" if control_area > 0 else "warn"},
        {"metric": "control_to_bay_area_ratio", "value": round(ratio, 6), "status": "ok" if 1.0 <= ratio <= 20.0 else "warn"},
        {"metric": "selected_cut_lines", "value": len(selected_lines or []), "status": "ok"},
        {"metric": "carved_island_count", "value": len(carved_islands or []), "status": "ok"},
        {"metric": "narrow_channel_candidate_count", "value": narrow_count, "status": "review" if narrow_count else "ok"},
    ]
    return rows


def write_summary_txt(path, result):
    with open(path, "w", encoding="utf-8") as f:
        for k, v in result.items():
            f.write(f"{k}: {v}\n")


def write_test9_style_outputs(
    bay_polygon_geom,
    crs,
    bay_name,
    input_tif,
    threshold,
    best_score,
    selected_lines_count,
    island_count,
):
    """
    额外输出一套与 test9.py 一致的主结果：
    1. {bay}_最终闭合海湾边界.shp
    2. {bay}_最终海湾水体面.shp
    3. {bay}_统计与日志.txt
    """
    if bay_polygon_geom is None or bay_polygon_geom.is_empty:
        raise RuntimeError("最终海湾面为空，无法输出 test9 风格结果。")

    if not bay_polygon_geom.is_valid:
        bay_polygon_geom = bay_polygon_geom.buffer(0)

    if bay_polygon_geom.geom_type == "MultiPolygon":
        bay_polygon_geom = max(bay_polygon_geom.geoms, key=lambda p: p.area).buffer(0)

    final_boundary = exterior_boundary_line(bay_polygon_geom)
    if final_boundary is None or final_boundary.is_empty:
        raise RuntimeError("最终闭合边界为空，无法输出 test9 风格结果。")

    area_km2 = geometry_area_m2(bay_polygon_geom, crs) / 1_000_000.0
    total_km = geometry_line_length_m(final_boundary, crs) / 1000.0
    mouth_km = 0.0
    coast_km = total_km

    boundary_gdf = gpd.GeoDataFrame(
        [{
            "id": 1,
            "type": "bay_boundary",
            "len_km": total_km,
            "area_km2": area_km2,
            "mouth_km": mouth_km,
            "coast_km": coast_km,
            "geometry": final_boundary,
        }],
        geometry="geometry",
        crs=crs,
    )
    safe_write(boundary_gdf, TEST9_STYLE_FINAL_BOUNDARY_SHP)

    polygon_gdf = gpd.GeoDataFrame(
        [{
            "id": 1,
            "type": "final_bay",
            "area_km2": area_km2,
            "boundary_km": total_km,
            "geometry": bay_polygon_geom,
        }],
        geometry="geometry",
        crs=crs,
    )
    safe_write(polygon_gdf, TEST9_STYLE_FINAL_POLYGON_SHP)

    result = {
        "海湾名称": bay_name,
        "状态": "成功",
        "输入影像": input_tif,
        "输出边界": TEST9_STYLE_FINAL_BOUNDARY_SHP,
        "输出类型": "final_bay_polygon_exterior_boundary",
        "NMDWI阈值": round(float(threshold), 6),
        "外围限制线": OUTER_LINE_SHP,
        "外围限制面": CONSTRAINT_POLYGON_SHP,
        "岛链控制型": True,
        "采用割线数量": int(selected_lines_count),
        "识别大岛数量": int(island_count),
        "最佳评分": round(float(best_score), 6),
        "海湾面积_km2": round(area_km2, 6),
        "湾口线长度_km": round(mouth_km, 6),
        "湾内海岸线长度_km": round(coast_km, 6),
        "最终边界总长度_km": round(total_km, 6),
        "运行时间_s": round(time.time() - RUN_START_TIME, 2),
    }
    write_summary_txt(TEST9_STYLE_SUMMARY_TXT, result)

    return TEST9_STYLE_FINAL_BOUNDARY_SHP, TEST9_STYLE_FINAL_POLYGON_SHP, TEST9_STYLE_SUMMARY_TXT


# ============================================================
# 4. 读取影像
# ============================================================

print("读取 NMDWI 影像...")

with rasterio.open(nmdwi_tif) as src:
    nmdwi = src.read(1).astype("float32")
    transform = src.transform
    crs = src.crs
    nodata = src.nodata
    out_shape = (src.height, src.width)

h, w = out_shape

if nodata is not None:
    nmdwi[nmdwi == nodata] = np.nan

valid = np.isfinite(nmdwi)

if valid.sum() == 0:
    raise RuntimeError("输入影像没有有效像元。")

if NMDWI_THRESHOLD is None:
    threshold = filters.threshold_otsu(nmdwi[valid]) + THRESHOLD_OFFSET
else:
    threshold = NMDWI_THRESHOLD + THRESHOLD_OFFSET

print(f"NMDWI 阈值: {threshold:.4f}")


# ============================================================
# 5. 外围限制线转面并栅格化
# ============================================================

print("读取并栅格化外围限制线...")

outer_polygon = load_outer_constraint_polygon(outer_constraint_shp, crs)

outer_gdf = gpd.GeoDataFrame(
    {"type": ["outer_constraint_polygon"]},
    geometry=[outer_polygon],
    crs=crs
)

safe_write(outer_gdf, out_constraint_polygon)

outer_mask = rasterize(
    [(outer_polygon, 1)],
    out_shape=(h, w),
    transform=transform,
    fill=0,
    dtype="uint8",
    all_touched=True
).astype(bool)

if OUTER_MASK_BUFFER_PIX > 0:
    outer_mask = binary_dilation(outer_mask, morphology.disk(OUTER_MASK_BUFFER_PIX))

outer_mask &= valid

print("外围约束像元数:", int(outer_mask.sum()))

if outer_mask.sum() == 0:
    raise RuntimeError("外围约束面与影像无重叠，请检查 shp 坐标系或路径。")


# ============================================================
# 6. 水陆分割并裁剪到外围约束
# ============================================================

print("水陆分割并裁剪到外围约束...")

water_raw = np.zeros_like(nmdwi, dtype=bool)
water_raw[valid] = nmdwi[valid] > threshold

water = clean_mask(water_raw, MIN_WATER_SIZE, fill=False)
water = water & outer_mask

land = valid & (~water_raw)
land = clean_mask(land, MIN_LAND_SIZE, fill=False)
land = land & outer_mask

edge_mask = make_edge_mask(h, w, EDGE_EXCLUDE_PIX)

pixel_area_m2 = estimate_pixel_area_m2(transform, crs, h, w)
island_min_pix = max(1, int(round(ISLAND_MIN_AREA_KM2 * 1_000_000.0 / pixel_area_m2)))
island_max_pix = max(island_min_pix + 1, int(round(ISLAND_MAX_AREA_KM2 * 1_000_000.0 / pixel_area_m2)))
big_island_min_pix = max(1, int(round(BIG_ISLAND_MIN_AREA_KM2 * 1_000_000.0 / pixel_area_m2)))

print(f"像元面积: {pixel_area_m2:.2f} m2")
print(f"岛屿最小面积: {ISLAND_MIN_AREA_KM2:.2f} km2 ~= {island_min_pix} 像元")
print(f"大岛海岸线优先阈值: {BIG_ISLAND_MIN_AREA_KM2:.2f} km2 ~= {big_island_min_pix} 像元")


# ============================================================
# 7. 主水体
# ============================================================

print("提取约束内主水体...")

water_lab, water_props = component_props(water)

if not water_props:
    raise RuntimeError("外围约束范围内未识别到水体。")

large_water_props = [p for p in water_props if p.area >= MIN_MAIN_WATER_SIZE]

if large_water_props:
    main_water_prop = max(large_water_props, key=lambda p: p.area)
else:
    main_water_prop = max(water_props, key=lambda p: p.area)

main_water = water_lab == main_water_prop.label
main_water &= outer_mask

print("主水体像元数:", int(main_water.sum()))


# ============================================================
# 8. 大陆与岛屿识别
# ============================================================

print("识别大陆与大岛...")

land_lab, land_props = component_props(land)

if not land_props:
    raise RuntimeError("外围约束范围内未识别到陆地。")

# 大陆：优先选择接触多方向影像边缘的陆地区块，兼容南岸/东岸大陆。
mainland_props, mainland_method = select_mainland_components(
    land_props=land_props,
    h=h,
    w=w,
    edge_pix=EDGE_EXCLUDE_PIX * MAINLAND_WEST_EDGE_FACTOR,
    edge_priorities=MAINLAND_EDGE_PRIORITIES,
)
print("大陆识别方式：", mainland_method)

mainland_labels = {p.label for p in mainland_props}
mainland_prop = max(mainland_props, key=lambda p: p.area)
mainland = np.isin(land_lab, list(mainland_labels))
mainland &= outer_mask

print("大陆块数量:", len(mainland_labels))
print("大陆 bbox:", mainland_prop.bbox)
print("大陆面积像元:", int(mainland.sum()))

mainland_exclude_mask = mainland.copy()
if EXCLUDE_MAINLAND_BODY_FROM_FINAL and MAINLAND_EXCLUSION_BUFFER_PIX > 0:
    mainland_exclude_mask = binary_dilation(
        mainland_exclude_mask,
        morphology.disk(MAINLAND_EXCLUSION_BUFFER_PIX)
    )
mainland_exclude_mask &= outer_mask

mainland_inner_coast_mask = np.zeros_like(water, dtype=bool)
if mainland.any():
    mainland_boundary_mask = mainland & (~binary_erosion(mainland, morphology.disk(1)))
    mainland_inner_coast_mask = (
        mainland_boundary_mask
        & outer_mask
        & binary_dilation(main_water, morphology.disk(max(2, COAST_BUFFER_PIX // 3)))
    )
    print("大陆内侧海岸线硬约束像元数:", int(mainland_inner_coast_mask.sum()))

# 岛屿孔洞法：在主水体内找孔洞，并与 land 相交。
filled_main_water = binary_fill_holes(main_water)
island_holes = filled_main_water & (~main_water) & land
island_holes = clean_mask(island_holes, island_min_pix, fill=False)

hole_lab, hole_props = component_props(island_holes)

island_mask = np.zeros_like(water, dtype=bool)
island_records = []

for p in hole_props:
    if not (island_min_pix <= p.area <= island_max_pix):
        continue

    if touches_border(p, h, w, EDGE_EXCLUDE_PIX):
        continue

    obj = hole_lab == p.label

    ring = binary_dilation(obj, morphology.disk(ISLAND_WATER_RING_PIX)) & (~obj)
    ring_valid = ring & outer_mask

    if ring_valid.sum() == 0:
        continue

    surround_water_ratio = np.sum(ring_valid & main_water) / ring_valid.sum()

    if surround_water_ratio < ISLAND_SURROUND_WATER_RATIO_MIN:
        continue

    island_mask[obj] = True

    island_records.append({
        "label": int(p.label),
        "area": int(p.area),
        "centroid": p.centroid,
        "source": "hole",
        "mask": obj,
        "is_big": int(p.area) >= big_island_min_pix,
    })

# 兜底：外围约束内非大陆的大陆块，如果面积够大且靠近水，也作为岛。
for p in land_props:
    if p.label in mainland_labels:
        continue

    if not (island_min_pix <= p.area <= island_max_pix):
        continue

    if touches_border(p, h, w, EDGE_EXCLUDE_PIX):
        continue

    obj = land_lab == p.label

    if np.any(obj & island_mask):
        continue

    near = binary_dilation(obj, morphology.disk(3))
    near_ratio = np.sum(near & main_water) / max(1, np.sum(near))

    if near_ratio < 0.05:
        continue

    island_mask[obj] = True

    island_records.append({
        "label": int(p.label),
        "area": int(p.area),
        "centroid": p.centroid,
        "source": "near_water_land",
        "mask": obj,
        "is_big": int(p.area) >= big_island_min_pix,
    })

print("识别大岛数量:", len(island_records))
print("其中大岛海岸线优先对象数量:", sum(1 for r in island_records if r.get("is_big", False)))

# 大岛内侧海岸线优先掩膜：这些岛的岸线应优先作为最终边界的一部分，
# 后续割线只允许跨越较短缺口，避免长直线截断大岛海岸。
big_island_mask = np.zeros_like(water, dtype=bool)
for rec in island_records:
    if rec.get("is_big", False):
        big_island_mask |= rec["mask"]

big_island_inner_coast_mask = np.zeros_like(water, dtype=bool)
if big_island_mask.any():
    big_island_boundary = big_island_mask & (~binary_erosion(big_island_mask, morphology.disk(1)))

    # V4：先识别所有大岛屿在外围划定范围内的海岸线。
    # 外围边界优先级最高，其次是这些大岛海岸线；
    # 岛屿—岛屿/岛屿—大陆直线连线取消，不再作为边界线。
    big_island_inner_coast_mask = (
        big_island_boundary
        & binary_dilation(water, morphology.disk(2))
        & outer_mask
    )


# ============================================================
# 9. 岸线人工结构与港口候选
# ============================================================

print("识别岸线人工结构和港区候选...")

water_edge = main_water & (~binary_erosion(main_water, morphology.disk(1)))
land_edge = land & (~binary_erosion(land, morphology.disk(1)))
coast_edge = (water_edge | land_edge) & outer_mask
coast_buffer = binary_dilation(coast_edge, morphology.disk(COAST_BUFFER_PIX)) & outer_mask

mainland_core = binary_erosion(mainland, morphology.disk(max(2, COAST_BUFFER_PIX // 3)))
island_core = binary_erosion(island_mask, morphology.disk(2)) if island_mask.any() else island_mask

structure_candidate = land & coast_buffer & (~mainland_core) & (~island_core) & outer_mask
structure_candidate = clean_mask(structure_candidate, STRUCTURE_MIN_AREA, fill=False)

structure_lab, structure_props = component_props(structure_candidate)

structure_mask = np.zeros_like(water, dtype=bool)
structure_lines = []

for p in structure_props:
    area = int(p.area)

    if not (STRUCTURE_MIN_AREA <= area <= STRUCTURE_MAX_AREA):
        continue

    if touches_border(p, h, w, EDGE_EXCLUDE_PIX):
        continue

    minr, minc, maxr, maxc = p.bbox
    height = maxr - minr
    width = maxc - minc
    long_axis = max(height, width)
    short_axis = max(1, min(height, width))
    elongation = long_axis / short_axis

    if long_axis < STRUCTURE_MIN_LENGTH_PIX:
        continue
    if elongation < STRUCTURE_MIN_ELONGATION:
        continue
    if short_axis > STRUCTURE_MAX_WIDTH_PIX:
        continue

    obj = structure_lab == p.label

    near_water_ratio = np.sum(binary_dilation(obj, morphology.disk(2)) & main_water) / max(1, np.sum(binary_dilation(obj, morphology.disk(2))))

    if near_water_ratio < 0.05:
        continue

    structure_mask[obj] = True

    coords = p.coords

    if width >= height:
        p1 = coords[np.argmin(coords[:, 1])]
        p2 = coords[np.argmax(coords[:, 1])]
    else:
        p1 = coords[np.argmin(coords[:, 0])]
        p2 = coords[np.argmax(coords[:, 0])]

    structure_lines.append({
        "geometry": line_from_rc(transform, p1, p2),
        "area_pix": area,
        "elong": float(elongation),
        "length_pix": int(long_axis),
    })

print("人工结构候选数量:", len(structure_lines))

# 港口候选陆域结构
water_dil = binary_dilation(main_water, morphology.disk(PORT_BUFFER_PIX)) & outer_mask
near_water_land = land & water_dil

edge_dil = binary_dilation(coast_edge, morphology.disk(3)) & outer_mask
structure_dil = binary_dilation(structure_mask, morphology.disk(5)) if structure_mask.any() else np.zeros_like(land, dtype=bool)

port_candidate = near_water_land & (edge_dil | structure_dil) & outer_mask
port_candidate = clean_mask(port_candidate, PORT_MIN_SIZE, fill=False)

port_lab, port_props = component_props(port_candidate)
port_mask = np.zeros_like(port_candidate, dtype=bool)

for p in port_props:
    if p.area < PORT_MIN_SIZE:
        continue

    minr, minc, maxr, maxc = p.bbox

    local = coast_edge[
        max(0, minr - 5):min(h, maxr + 5),
        max(0, minc - 5):min(w, maxc + 5)
    ]

    edge_density = float(np.mean(local)) if local.size else 0.0

    obj = port_lab == p.label

    struct_overlap = np.sum(binary_dilation(obj, morphology.disk(3)) & structure_mask) if structure_mask.any() else 0

    if edge_density >= PORT_EDGE_DENSITY_MIN or struct_overlap > 0:
        port_mask[obj] = True

print("港区候选陆域结构像元数:", int(port_mask.sum()))


# ============================================================
# 10. 生成岛屿—岛屿、岛屿—大陆候选割线
# ============================================================

print("生成岛屿/大陆候选割线...")

objects = []

# 大陆岸线对象，只取靠水部分。
mainland_boundary = boundary_pixels(mainland & binary_dilation(main_water, morphology.disk(COAST_BUFFER_PIX)))
mainland_boundary = np.asarray([
    p for p in mainland_boundary
    if not is_near_image_edge(tuple(p), h, w, EDGE_EXCLUDE_PIX)
    and tuple(p) is not None
])

if mainland_boundary.shape[0] > 0:
    step = max(1, mainland_boundary.shape[0] // 6000)
    objects.append({
        "id": "mainland",
        "type": "mainland",
        "coords": mainland_boundary[::step],
        "area": int(mainland.sum()),
        "is_big": False,
    })

for idx, rec in enumerate(island_records):
    coords = boundary_pixels(rec["mask"])

    coords = np.asarray([
        p for p in coords
        if not is_near_image_edge(tuple(p), h, w, EDGE_EXCLUDE_PIX)
    ])

    if coords.shape[0] == 0:
        continue

    step = max(1, coords.shape[0] // 1200)

    objects.append({
        "id": f"island_{idx}",
        "type": "island",
        "coords": coords[::step],
        "area": int(rec["area"]),
        "is_big": bool(rec.get("is_big", False)),
    })

# 人工结构也可作为辅助端点。
structure_boundary = boundary_pixels(structure_mask) if structure_mask.any() else np.empty((0, 2), dtype=int)

if structure_boundary.shape[0] > 0:
    structure_boundary = np.asarray([
        p for p in structure_boundary
        if not is_near_image_edge(tuple(p), h, w, EDGE_EXCLUDE_PIX)
    ])

if structure_boundary.shape[0] > 0:
    step = max(1, structure_boundary.shape[0] // 4000)
    objects.append({
        "id": "structure",
        "type": "structure",
        "coords": structure_boundary[::step],
        "area": int(structure_mask.sum()),
        "is_big": False,
    })

for obj in objects:
    obj["tree"] = cKDTree(obj["coords"].astype(float))

candidate_lines = []
seen_pairs = set()

for i, obj_a in enumerate(objects):
    if obj_a["type"] not in ("island", "mainland"):
        continue

    for j, obj_b in enumerate(objects):
        if i == j:
            continue

        pair_key = tuple(sorted([obj_a["id"], obj_b["id"]]))

        if pair_key in seen_pairs:
            continue

        seen_pairs.add(pair_key)

        # V4 硬规则：取消所有岛屿直线连线。
        # 岛屿—岛屿、岛屿—大陆、岛屿—人工结构均不再作为边界线。
        pair_types_current = set([obj_a["type"], obj_b["type"]])
        if "island" in pair_types_current:
            continue

        if set([obj_a["type"], obj_b["type"]]) == set(["mainland", "structure"]):
            continue

        dist, idx_b = obj_b["tree"].query(obj_a["coords"].astype(float), k=1)

        if dist.size == 0:
            continue

        min_idx_a = int(np.argmin(dist))
        min_dist = float(dist[min_idx_a])

        if min_dist < CONNECT_MIN_DIST_PIX or min_dist > CONNECT_MAX_DIST_PIX:
            continue

        # 大岛内侧海岸线优先：
        # 对涉及大岛的连接线，只允许短缺口补接；
        # 避免用长直线截断大岛港区侧海岸线。
        if BIG_ISLAND_COAST_PRIORITY:
            a_big = bool(obj_a.get("is_big", False))
            b_big = bool(obj_b.get("is_big", False))
            pair_types = set([obj_a["type"], obj_b["type"]])

            if a_big or b_big:
                if pair_types == set(["island"]):
                    if min_dist > BIG_ISLAND_GAP_MAX_PIX:
                        continue
                elif "mainland" in pair_types:
                    if min_dist > BIG_ISLAND_TO_MAINLAND_GAP_MAX_PIX:
                        continue
                else:
                    if min_dist > BIG_ISLAND_GAP_MAX_PIX:
                        continue

        p1 = tuple(map(int, obj_a["coords"][min_idx_a]))
        p2 = tuple(map(int, obj_b["coords"][int(idx_b[min_idx_a])]))

        if is_near_image_edge(p1, h, w, EDGE_EXCLUDE_PIX) or is_near_image_edge(p2, h, w, EDGE_EXCLUDE_PIX):
            continue

        if line_extension_hits_image_edge(p1, p2, h, w, factor=EXTEND_TO_EDGE_FACTOR):
            continue

        # 大岛海岸线优先保护：
        # 如果一条候选线穿过大岛邻近岸线较长距离，说明它可能在截断大岛海岸线，舍弃。
        if BIG_ISLAND_COAST_PRIORITY and big_island_mask.any():
            big_near = binary_dilation(big_island_mask, morphology.disk(2))
            big_cross_ratio = sample_line_ratio(big_near, p1, p2)
            if big_cross_ratio > 0.08 and min_dist > BIG_ISLAND_GAP_MAX_PIX:
                continue

        # 线段必须主要位于外围约束内
        outer_ratio = sample_line_ratio(outer_mask, p1, p2)
        if outer_ratio < 0.95:
            continue

        water_ratio = sample_line_ratio(main_water, p1, p2)
        land_ratio = sample_line_ratio(land, p1, p2)
        structure_ratio = sample_line_ratio(binary_dilation(structure_mask, morphology.disk(2)), p1, p2) if (ENABLE_STRUCTURE_DIRECT_BURN and structure_mask.any()) else 0.0

        if water_ratio < LINE_WATER_RATIO_MIN and structure_ratio < 0.20:
            continue

        if land_ratio > LINE_LAND_RATIO_MAX and structure_ratio < 0.20:
            continue

        # 分数：短线、穿水、贴结构、外围约束内优先。
        type_bonus = 0.0

        if "mainland" in (obj_a["type"], obj_b["type"]):
            type_bonus += 40.0

        if "structure" in (obj_a["type"], obj_b["type"]):
            type_bonus += 30.0

        score = (
            1000.0 / (min_dist + 1.0)
            + 120.0 * water_ratio
            + 140.0 * structure_ratio
            + 50.0 * outer_ratio
            + type_bonus
        )

        candidate_lines.append({
            "p1": p1,
            "p2": p2,
            "dist_pix": min_dist,
            "water_ratio": water_ratio,
            "land_ratio": land_ratio,
            "struct_rat": structure_ratio,
            "outer_rat": outer_ratio,
            "type_a": obj_a["type"],
            "type_b": obj_b["type"],
            "big_a": bool(obj_a.get("is_big", False)),
            "big_b": bool(obj_b.get("is_big", False)),
            "score": score,
            "geometry": line_from_rc(transform, p1, p2),
        })

candidate_lines = sorted(candidate_lines, key=lambda x: x["score"], reverse=True)

print("候选割线数量:", len(candidate_lines))
print("V4规则：所有涉及岛屿的直线连线已取消。")


# ============================================================
# 11. 烧入割线，切分水体
# ============================================================

print("烧入割线并切分水体...")

water_cut = main_water.copy()
water_cut &= outer_mask

# 大陆陆体作为最高优先级非水体，先从切分水体中扣除。
if EXCLUDE_MAINLAND_BODY_FROM_FINAL and mainland_exclude_mask.any():
    water_cut[mainland_exclude_mask] = False

# 人工结构作为非水体烧入。
if ENABLE_STRUCTURE_DIRECT_BURN and structure_mask.any():
    water_cut[binary_dilation(structure_mask, morphology.disk(BURN_WIDTH_PIX))] = False

# 大陆内侧海岸线硬约束：防止南岸/东岸大陆岸线被岛链外围线或平滑步骤截断。
if MAINLAND_HARD_COAST_BURN and mainland_inner_coast_mask.any():
    hard_mainland_coast = binary_dilation(
        mainland_inner_coast_mask,
        morphology.disk(MAINLAND_COAST_BURN_WIDTH_PIX)
    )
    water_cut[hard_mainland_coast] = False
    print("已烧入大陆内侧海岸线硬约束，像元数:", int(hard_mainland_coast.sum()))

# V4：大岛海岸线硬约束。
# 将外围限制范围内的大岛海岸线烧入为不可跨越边界，
# 使“大岛海岸线”优先于任何直线补线；岛屿直线连线已取消。
if BIG_ISLAND_COAST_PRIORITY and BIG_ISLAND_HARD_COAST_BURN and big_island_inner_coast_mask.any():
    hard_coast = binary_dilation(
        big_island_inner_coast_mask,
        morphology.disk(BIG_ISLAND_COAST_BURN_WIDTH_PIX)
    )
    water_cut[hard_coast] = False
    print("已烧入大岛外围约束内海岸线硬约束，像元数:", int(hard_coast.sum()))

river_mouth_direct_mask = np.zeros_like(water_cut, dtype=bool)
if ENABLE_RIVER_MOUTH_DIRECT_CUT:
    river_mouth_direct_mask = river_mouth_cut_mask(
        water_cut & outer_mask,
        mainland_mask=mainland,
        outer_mask=outer_mask,
        open_pix=RIVER_MOUTH_OPEN_PIX,
        min_pix=RIVER_MOUTH_MIN_PIX,
        min_length_pix=RIVER_MOUTH_MIN_LENGTH_PIX,
        max_width_pix=RIVER_MOUTH_MAX_WIDTH_PIX,
        mainland_buffer_pix=RIVER_MOUTH_MAINLAND_BUFFER_PIX,
    )
    if RIVER_MOUTH_BURN_WIDTH_PIX > 0 and river_mouth_direct_mask.any():
        river_mouth_direct_mask = binary_dilation(
            river_mouth_direct_mask,
            morphology.disk(RIVER_MOUTH_BURN_WIDTH_PIX),
        )
        river_mouth_direct_mask &= outer_mask
    if river_mouth_direct_mask.any():
        water_cut[river_mouth_direct_mask] = False
        print("River-mouth direct cut burned pixels:", int(river_mouth_direct_mask.sum()))

narrow_channel_direct_mask = np.zeros_like(water_cut, dtype=bool)
if ENABLE_NARROW_CHANNEL_DIRECT_CUT:
    narrow_channel_direct_mask = narrow_channel_cut_mask(
        water_cut & outer_mask,
        open_pix=NARROW_CHANNEL_OPEN_PIX,
        min_pix=NARROW_CHANNEL_MIN_PIX,
        outer_mask=outer_mask,
        protect_internal=PROTECT_INTERNAL_CONNECTED_NARROW_WATER,
        outer_edge_buffer_pix=NARROW_CHANNEL_OUTER_EDGE_BUFFER_PIX,
    )
    if NARROW_CHANNEL_BURN_WIDTH_PIX > 0 and narrow_channel_direct_mask.any():
        narrow_channel_direct_mask = binary_dilation(
            narrow_channel_direct_mask,
            morphology.disk(NARROW_CHANNEL_BURN_WIDTH_PIX),
        )
        narrow_channel_direct_mask &= outer_mask
    if narrow_channel_direct_mask.any():
        water_cut[narrow_channel_direct_mask] = False
        print("Narrow-channel direct cut burned pixels:", int(narrow_channel_direct_mask.sum()))

selected_lines = []

for item in candidate_lines:
    # V4 兜底：任何涉及 island 的候选线都不烧入水体。
    if "island" in (item.get("type_a"), item.get("type_b")):
        continue

    if len(selected_lines) >= MAX_SELECTED_LINES:
        break

    if item["dist_pix"] > LINE_MAX_LENGTH_FOR_BURN:
        continue

    before_num = measure.label(water_cut, connectivity=2).max()
    test = burn_line(water_cut, item["p1"], item["p2"], width=BURN_WIDTH_PIX)
    test &= outer_mask
    after_num = measure.label(test, connectivity=2).max()

    # 接受能够温和切分水体的割线，避免切得过碎。
    if after_num <= before_num + 3:
        water_cut = test
        selected_lines.append(item)

print("最终采用割线数量:", len(selected_lines))


# ============================================================
# 12. 最终港区水体连通域筛选
# ============================================================

print("筛选最终港区主体水体...")

cut_lab, cut_props = component_props(water_cut)

best_label = None
best_score = -1e30

outer_coords = np.column_stack(np.where(outer_mask))
outer_center = outer_coords.mean(axis=0) if outer_coords.shape[0] > 0 else np.array([h / 2, w / 2])

for p in cut_props:
    if p.area < MIN_BAY_WATER_AREA:
        continue

    comp = cut_lab == p.label
    comp &= outer_mask

    if comp.sum() == 0:
        continue

    # 硬约束：不能贴影像边缘。
    if np.any(comp & edge_mask):
        edge_penalty = W_EDGE_PENALTY
    else:
        edge_penalty = 0.0

    comp_dil = binary_dilation(comp, morphology.disk(10)) & outer_mask

    port_cover = int(np.sum(comp_dil & port_mask))
    structure_cover = int(np.sum(comp_dil & structure_mask)) if structure_mask.any() else 0

    # 与外围中心距离越近越好，避免只取边缘小水块。
    cy, cx = p.centroid
    dist_to_outer_center = np.hypot(cy - outer_center[0], cx - outer_center[1])
    center_score = 1.0 / (dist_to_outer_center + 1.0)

    island_overlap = int(np.sum(comp & island_mask))

    score = (
        port_cover * W_PORT_COVER
        + structure_cover * W_STRUCTURE_COVER
        + center_score * W_OUTER_CENTER
        + p.area * W_AREA
        - edge_penalty
        - island_overlap * W_ISLAND_OVERLAP
    )

    if score > best_score:
        best_score = score
        best_label = p.label

if best_label is None:
    raise RuntimeError("未找到合理港区主体水体，请检查外围约束线或调小割线限制。")

bay_water = cut_lab == best_label
bay_water &= outer_mask

# 大陆本体从最终水体中扣除，优先级高于岛链闭合线。
if EXCLUDE_MAINLAND_BODY_FROM_FINAL and mainland_exclude_mask.any():
    bay_water[mainland_exclude_mask] = False

# 岛体从最终水体中扣除。
if EXCLUDE_ISLAND_BODY_FROM_FINAL and island_mask.any():
    exclude_island = island_mask.copy()
    if ISLAND_EXCLUSION_BUFFER_PIX > 0:
        exclude_island = binary_dilation(exclude_island, morphology.disk(ISLAND_EXCLUSION_BUFFER_PIX))
    bay_water[exclude_island] = False

# 最终再做一次清理。
bay_water = clean_mask(bay_water, MIN_BAY_WATER_AREA, fill=False)
bay_water &= outer_mask

# V4：平滑最终边界，过滤细长突出和锯齿。
if SMOOTH_FINAL_MASK:
    bay_water = binary_dilation(bay_water, morphology.disk(SMOOTH_OPEN_CLOSE_PIX))
    bay_water = binary_erosion(bay_water, morphology.disk(SMOOTH_OPEN_CLOSE_PIX))
    bay_water = binary_fill_holes(bay_water)
    bay_water &= outer_mask

    # 平滑后再次扣除大陆体，防止南岸/东岸大陆被吃进水体。
    if EXCLUDE_MAINLAND_BODY_FROM_FINAL and mainland_exclude_mask.any():
        bay_water[mainland_exclude_mask] = False

    # 平滑后再次扣除岛体，防止大岛/小岛被吃进水体。
    if EXCLUDE_ISLAND_BODY_FROM_FINAL and island_mask.any():
        exclude_island2 = island_mask.copy()
        if ISLAND_EXCLUSION_BUFFER_PIX > 0:
            exclude_island2 = binary_dilation(exclude_island2, morphology.disk(ISLAND_EXCLUSION_BUFFER_PIX))
        bay_water[exclude_island2] = False

    bay_water = clean_mask(bay_water, MIN_BAY_WATER_AREA, fill=False)
    bay_water &= outer_mask

print("最终港区水体像元数:", int(bay_water.sum()))
print("最佳评分:", best_score)

narrow_channel_gdf = gpd.GeoDataFrame(geometry=[], crs=crs)
if ENABLE_NARROW_CHANNEL_CANDIDATES:
    narrow_channel_gdf = narrow_channel_candidate_gdf(
        bay_water,
        transform,
        crs,
        open_pix=NARROW_CHANNEL_OPEN_PIX,
        min_pix=NARROW_CHANNEL_MIN_PIX,
    )
    if len(narrow_channel_gdf) > 0:
        print(f"通用狭窄水道候选数量: {len(narrow_channel_gdf)}")
        safe_write(narrow_channel_gdf, DEBUG_NARROW_CHANNEL_SHP)


# ============================================================
# 13. 输出结果
# ============================================================

print("输出结果...")

bay_gdf = raster_to_polygons(bay_water, transform, crs)

if len(bay_gdf) == 0:
    raise RuntimeError("最终港区边界为空。")

bay_gdf["type"] = "final_port_bay"
bay_gdf["area"] = bay_gdf.geometry.area
bay_gdf = bay_gdf.sort_values("area", ascending=False).head(1)

carved_islands = []
if ENABLE_ISLAND_HOLE_CARVE and len(bay_gdf) > 0:
    bay_poly_before_carve = largest_polygon_geom(unary_union(bay_gdf.geometry))
    bay_poly_after_carve, carved_islands = carve_island_holes_from_polygon(
        bay_poly_before_carve,
        island_mask,
        transform,
        crs,
        min_area_km2=ISLAND_HOLE_MIN_AREA_KM2,
    )
    bay_poly_after_carve, carved_inner_land = carve_inner_land_holes_from_polygon(
        bay_poly_after_carve,
        land,
        mainland_exclude_mask,
        outer_mask,
        transform,
        crs,
        min_area_km2=ISLAND_HOLE_MIN_AREA_KM2,
    )
    carved_islands = list(carved_islands) + list(carved_inner_land)
    if bay_poly_after_carve is not None and not bay_poly_after_carve.is_empty:
        bay_gdf = gpd.GeoDataFrame(
            [{
                "type": "final_port_bay",
                "area": bay_poly_after_carve.area,
                "carved_n": len(carved_islands),
                "geometry": bay_poly_after_carve,
            }],
            geometry="geometry",
            crs=crs,
        )
        print(f"通用岛屿孔洞扣除数量: {len(carved_islands)}")

# V4：最终只输出 polygon 外边界；岛屿直线连线已取消。
# 同时做轻微矢量简化，减少锯齿。
if len(bay_gdf) > 0:
    simplify_tol = max(abs(float(transform.a)), abs(float(transform.e))) * VECTOR_SIMPLIFY_PIX
    bay_gdf.geometry = bay_gdf.geometry.apply(lambda g: smooth_polygon_geometry(g, simplify_tol))
    bay_gdf["area"] = bay_gdf.geometry.area

# 清理调试割线：只保留贴近最终外边界的非岛屿辅助线。
# 岛屿直线连线已在候选阶段和烧入阶段取消。
bay_poly_for_line_filter = unary_union(bay_gdf.geometry)
selected_lines = filter_selected_lines_to_outer_boundary(
    selected_lines,
    bay_poly_for_line_filter,
    transform,
    keep_buffer_pix=OUTER_LINE_KEEP_BUFFER_PIX
)

safe_write(bay_gdf, out_final_boundary)

test9_boundary_shp, test9_polygon_shp, test9_summary_txt = write_test9_style_outputs(
    bay_polygon_geom=bay_poly_for_line_filter,
    crs=crs,
    bay_name=BAY_NAME,
    input_tif=INPUT_NMDWI_TIF,
    threshold=threshold,
    best_score=best_score,
    selected_lines_count=len(selected_lines),
    island_count=len(island_records),
)

if ENABLE_COMPAT_OUTPUTS and "write_compat_outputs" in globals():
    write_compat_outputs(
        bay_poly=bay_poly_for_line_filter,
        outer_line=outer_line,
        crs=crs,
    )

if ENABLE_ISLAND_CHAIN_QA:
    qa_rows = island_chain_quality_rows(
        bay_poly=bay_poly_for_line_filter,
        control_poly=outer_polygon,
        selected_lines=selected_lines,
        carved_islands=carved_islands,
        narrow_channels=narrow_channel_gdf,
        crs=crs,
    )
    write_simple_csv(QA_REPORT_CSV, qa_rows, ["metric", "value", "status"])
    print("通用岛链质检报告:", QA_REPORT_CSV)

# ============================================================
# V5：输出最终边界线 + 边界内部所有非陆地（水体）海岸线
# ============================================================

if OUTPUT_INTERNAL_WATER_COASTLINE:
    # 1）最终 polygon 的边界线，包括外边界和内部洞边界。
    final_line_gdf = polygon_boundary_lines(
        bay_gdf,
        crs,
        line_type="final_boundary_outer"
    )

    safe_write(final_line_gdf, out_final_boundary_lines)

    # 2）基于最终 bay_water mask，输出所有水体-陆地接触边界。
    # 由于 bay_water 已经扣除了岛体，所以它的 boundary 会自然包含岛屿海岸线。
    internal_coast_gdf = raster_mask_boundary_lines(
        bay_water,
        transform,
        crs,
        min_area_pix=INTERNAL_COAST_MIN_PIX,
        line_type="internal_water_coastline"
    )

    safe_write(internal_coast_gdf, out_internal_coastline)

if WRITE_DEBUG:
    island_gdf = raster_to_polygons(island_mask, transform, crs)
    if len(island_gdf) > 0:
        island_gdf["type"] = "island_5km2"
        island_gdf["area"] = island_gdf.geometry.area
        safe_write(island_gdf, out_islands)

    # 输出大岛内侧海岸线优先段，便于检查图1所示区域是否被识别。
    if big_island_inner_coast_mask.any():
        coast_gdf = raster_to_polygons(big_island_inner_coast_mask, transform, crs)
        if len(coast_gdf) > 0:
            coast_gdf["type"] = "big_island_inner_coast"
            safe_write(coast_gdf, out_big_island_inner_coast)

    if selected_lines:
        line_gdf = gpd.GeoDataFrame([
            {
                "geometry": item["geometry"],
                "dist_pix": item["dist_pix"],
                "water_rat": item["water_ratio"],
                "land_rat": item["land_ratio"],
                "struct": item["struct_rat"],
                "outer_rat": item["outer_rat"],
                "type_a": item["type_a"],
                "type_b": item["type_b"],
                "big_a": item.get("big_a", False),
                "big_b": item.get("big_b", False),
                "score": item["score"],
            }
            for item in selected_lines
        ], geometry="geometry", crs=crs)
        safe_write(line_gdf, out_cut_lines)

    if structure_lines:
        structure_gdf = gpd.GeoDataFrame(structure_lines, geometry="geometry", crs=crs)
        safe_write(structure_gdf, out_structure)

    port_gdf = raster_to_polygons(port_mask, transform, crs)
    if len(port_gdf) > 0:
        port_gdf["type"] = "port_candidate"
        safe_write(port_gdf, out_port_candidate)

print("处理完成。")


print("\n全部完成。")
print("最终海湾面：", FINAL_BOUNDARY_POLYGON_SHP)
print("最终边界线：", FINAL_BOUNDARY_LINES_SHP)
print("边界内全部岸线：", INTERNAL_COASTLINE_SHP)
print("test9风格闭合边界：", test9_boundary_shp)
print("test9风格海湾水体面：", test9_polygon_shp)
print("test9风格统计日志：", test9_summary_txt)
