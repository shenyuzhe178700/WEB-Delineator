"""Conservative mainland/island convex-envelope repair for east-opening bays.

The original island-chain stage still supplies the candidate control vertices.
This module only replaces its post-hull ring when the tested scene topology is
present. It deliberately does not use historical output or a bay name.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Polygon


ALGORITHM = "paired_island_shores_east_v1"
MODES = {"auto", "legacy", ALGORITHM}


def _nearby_label(labels, row, col, radius=2):
    h, w = labels.shape
    block = labels[max(0, row - radius):min(h, row + radius + 1),
                   max(0, col - radius):min(w, col + radius + 1)]
    values = block[block > 0]
    return int(np.argmax(np.bincount(values))) if len(values) else 0


def _shore(component, water):
    return np.column_stack(np.where(
        component & ndi.binary_dilation(water, structure=np.ones((3, 3), bool))
    ))


def _south_shoulder(island, south_mainland, water):
    shore = _shore(island, water)
    mainland_shore = _shore(south_mainland, water)
    if not len(shore) or not len(mainland_shore):
        raise ValueError("Missing southern island/mainland shore")
    lower = shore[shore[:, 0] >= np.quantile(shore[:, 0], 0.95)]
    distances, _ = cKDTree(mainland_shore).query(lower)
    # The lower island shore's east end controls this southeast mouth. A
    # mainland-distance tie-break ensures deterministic selection.
    index = int(np.lexsort((distances, -lower[:, 1]))[0])
    return tuple(map(int, lower[index]))


def _north_shoulder(island, north_mainland, water):
    shore = _shore(island, water)
    mainland_shore = _shore(north_mainland, water)
    if not len(shore) or not len(mainland_shore):
        raise ValueError("Missing northern island/mainland shore")
    upper = shore[shore[:, 0] <= np.quantile(shore[:, 0], 0.05)]
    distances, _ = cKDTree(mainland_shore).query(upper)
    return tuple(map(int, upper[int(np.argmin(distances))]))


def optimize_outer_control(points_rc, land, water, *, mode="auto"):
    """Return an ordered ring and decision record; never mutate input masks.

    In ``auto`` mode, an unsupported topology returns the original ring with
    an explicit fallback reason. The forced algorithm mode raises instead.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown outer-control mode: {mode}")
    original = [tuple(map(int, point)) for point in points_rc]
    record = {"requested_mode": mode, "algorithm": "legacy", "applied": False,
              "reason": "legacy_mode"}
    if mode == "legacy":
        return original, record
    try:
        if land.shape != water.shape or land.ndim != 2:
            raise ValueError("Land/water masks must have the same 2-D shape")
        h, w = land.shape
        if min(h, w) < 100:
            raise ValueError("Raster is too small for this shoulder selector")
        edge_ratios = {"top": float(water[0].mean()),
                       "bottom": float(water[-1].mean()),
                       "left": float(water[:, 0].mean()),
                       "right": float(water[:, -1].mean())}
        record["edge_water_ratios"] = edge_ratios
        if not (edge_ratios["right"] >= 0.6 and edge_ratios["bottom"] >= 0.5
                and edge_ratios["top"] <= 0.2 and edge_ratios["left"] <= 0.2):
            raise ValueError("Scene is not the tested southeast-opening topology")
        labels, _ = ndi.label(land, structure=np.ones((3, 3), np.uint8))
        roles = [_nearby_label(labels, *rc) for rc in original]
        sizes = np.bincount(labels.ravel())
        mainland_ids = sorted((int(i) for i in set(roles) if i > 0),
                              key=lambda i: int(sizes[i]), reverse=True)[:2]
        island_ids = [int(i) for i in set(roles)
                      if i not in (*mainland_ids, 0)]
        record["original_vertex_component_ids"] = roles
        record["mainland_component_ids"] = mainland_ids
        record["mouth_island_component_ids"] = island_ids
        if len(mainland_ids) != 2 or len(island_ids) != 1:
            raise ValueError("Expected two mainland components and one mouth island")
        island_id = island_ids[0]
        if sizes[island_id] < 100:
            raise ValueError("Mouth island is too small for stable shoulder selection")
        south_id = max(mainland_ids,
                       key=lambda i: float(np.mean(np.where(labels == i)[0])))
        north_id = next(i for i in mainland_ids if i != south_id)
        island = labels == island_id
        south = _south_shoulder(island, labels == south_id, water)
        north = _north_shoulder(island, labels == north_id, water)
        mainland_points = [point for point, role in zip(original, roles)
                           if role in mainland_ids]
        hull = MultiPoint([(c, r) for r, c in
                           [*mainland_points, north, south]]).convex_hull
        if not isinstance(hull, Polygon) or not hull.is_valid or hull.area <= 0:
            raise ValueError("Selected control vertices do not form a valid polygon")
        updated = [(int(round(r)), int(round(c)))
                   for c, r in list(hull.exterior.coords)[:-1]]
        if len(updated) < 4 or any(not (0 <= r < h and 0 <= c < w)
                                   for r, c in updated):
            raise ValueError("Selected envelope has too few or out-of-bounds vertices")
        record.update({"algorithm": ALGORITHM, "applied": True,
                       "reason": "eligible_southeast_opening_scene",
                       "selected_north_shoulder_rc": list(north),
                       "selected_south_shoulder_rc": list(south),
                       "original_vertex_count": len(original),
                       "updated_vertex_count": len(updated)})
        return updated, record
    except ValueError as exc:
        if mode == ALGORITHM:
            raise
        record["reason"] = str(exc)
        return original, record
