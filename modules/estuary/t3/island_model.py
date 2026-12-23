"""Verify internal land proposals and distinguish their shores from outer banks."""
from __future__ import annotations

import numpy as np
from rasterio.features import rasterize, shapes
from rasterio.windows import Window, from_bounds
from rasterio.transform import xy
from scipy.stats import mannwhitneyu
from scipy.ndimage import binary_erosion, label, distance_transform_edt
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union
from shapely import intersects_xy
from skimage.graph import route_through_array
from skimage.segmentation import random_walker


def spectral_separation(inside, surrounding):
    inside = np.asarray(inside, float)
    surrounding = np.asarray(surrounding, float)
    inside = inside[np.isfinite(inside)]
    surrounding = surrounding[np.isfinite(surrounding)]
    if min(len(inside), len(surrounding)) < 10:
        return None
    inside = inside[::max(1, len(inside) // 2000)]
    surrounding = surrounding[::max(1, len(surrounding) // 2000)]
    # Effect size, not an absolute MNDWI water threshold.
    lower_rank = 1 - float(mannwhitneyu(inside, surrounding).statistic) / (len(inside) * len(surrounding))
    return dict(nonwater_rank=lower_rank,
                inside_median=float(np.median(inside)), surrounding_median=float(np.median(surrounding)),
                nonwater_supported=bool(lower_rank >= .8 and np.quantile(inside, .75) < np.quantile(surrounding, .25)))


def ring_proposals(water, minimum_area=2500, minimum_separation=20):
    polygons = list(water.geoms) if water.geom_type == "MultiPolygon" else [water]
    proposals = []
    for polygon in polygons:
        exterior = Polygon(polygon.exterior)
        for ring in polygon.interiors:
            land = Polygon(ring)
            if land.area >= minimum_area and land.distance(exterior.boundary) >= minimum_separation:
                proposals.append(land)
    return sorted(proposals, key=lambda p: p.area, reverse=True)


def local_masks(src, array, valid, water, land):
    window = from_bounds(*land.buffer(40).bounds, transform=src.transform).round_offsets().round_lengths()
    window = window.intersection(Window(0, 0, src.width, src.height))
    rows, cols = window.toslices()
    transform = src.window_transform(window)
    local_shape = array[rows, cols].shape
    inner = rasterize([(land, 1)], out_shape=local_shape, transform=transform).astype(bool)
    surround = rasterize([(land.buffer(40).difference(land).intersection(water), 1)],
                         out_shape=local_shape, transform=transform).astype(bool)
    return array[rows, cols], valid[rows, cols], inner, surround


def verify_islands(src, array, valid, water):
    records = []
    for island_id, land in enumerate(ring_proposals(water), 1):
        values, good, inner, surround = local_masks(src, array, valid, water, land)
        supported = float((inner & good).sum() / max(inner.sum(), 1))
        separation = spectral_separation(values[inner & good], values[surround & good])
        accepted = supported >= .95 and separation is not None and separation["nonwater_supported"]
        records.append(dict(island_id=island_id, geometry=land, area_m2=float(land.area),
                            valid_fraction=supported, spectral_verified=bool(accepted),
                            **(separation or {})))
    return records


def segment_island(values, valid, proposal, surrounding):
    """Seeded image segmentation; enclosed land is required, not a route waypoint."""
    valid = np.asarray(valid, bool) & np.isfinite(values)
    evidence = spectral_separation(values[proposal & valid], values[surrounding & valid])
    if evidence is None or not evidence["nonwater_supported"]:
        return None, "insufficient_spectral_separation"
    land_reference = np.median(values[proposal & valid])
    water_reference = np.median(values[surrounding & valid])
    contrast = max(water_reference - land_reference, .015)
    normalized = np.clip((values - land_reference) / contrast, -2, 3)
    normalized[~valid] = 0
    core = binary_erosion(proposal, iterations=2) & valid
    if not core.any():
        return None, "no_supported_land_seed"
    # Strong water seeds come from the observed surround, not every old water pixel.
    water_seed = surrounding & valid & (values >= np.quantile(values[surrounding & valid], .25))
    markers = np.zeros(values.shape, np.int32)
    markers[~valid] = -1
    markers[core & (values <= land_reference)] = 1
    markers[water_seed] = 2
    if not (markers == 1).any() or not water_seed.any():
        return None, "missing_segmentation_seeds"
    result = random_walker(normalized, markers, beta=90, mode="bf")
    components, _ = label((result == 1) & valid)
    ids = np.unique(components[markers == 1])
    ids = ids[ids != 0]
    if not len(ids):
        return None, "no_seed_connected_land"
    mask = np.isin(components, ids)
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None, "land_reaches_context_boundary"
    # Unknown pixels next to the boundary cannot prove a closed island.
    outside = ~mask & (distance_transform_edt(~mask) <= 1.5)
    if not valid[outside].all():
        return None, "unknown_island_surround"
    return mask, "image_boundary_verified"


def extract_islands(src, array, valid, water):
    """Extract boundaries before bank sampling; old holes provide seeds only."""
    records = []
    for item in verify_islands(src, array, valid, water):
        proposal = item["geometry"]
        item["proposal_area_m2"] = item["area_m2"]
        item["boundary_verified"] = False
        if not item["spectral_verified"]:
            item["boundary_status"] = "insufficient_spectral_separation"
            records.append(item)
            continue
        window = from_bounds(*proposal.buffer(150).bounds, transform=src.transform).round_offsets().round_lengths()
        window = window.intersection(Window(0, 0, src.width, src.height))
        rows, cols = window.toslices()
        transform = src.window_transform(window)
        local = array[rows, cols]
        initial = rasterize([(proposal, 1)], out_shape=local.shape, transform=transform).astype(bool)
        surround = rasterize([(proposal.buffer(100).difference(proposal).intersection(water), 1)],
                             out_shape=local.shape, transform=transform).astype(bool)
        mask, status = segment_island(local, valid[rows, cols], initial, surround)
        item["boundary_status"] = status
        if mask is not None:
            pieces = [shape(g) for g, value in shapes(mask.astype("uint8"), mask=mask, transform=transform) if value == 1]
            land = unary_union(pieces)
            item["boundary_components"] = len(pieces)
            exteriors = [Polygon(p.exterior) for p in (water.geoms if water.geom_type == "MultiPolygon" else [water])]
            enclosing = [p for p in exteriors if p.contains(land) and p.boundary.distance(land) >= 10]
            if land.is_valid and enclosing:
                item.update(geometry=land, area_m2=float(land.area), boundary_verified=True,
                            boundary_change_m2=float(land.symmetric_difference(proposal).area))
            else:
                item["boundary_status"] = "not_separate_from_outer_shore"
        records.append(item)
    return records


def outer_bank_signal(values, valid, xy, internal_land):
    """Separate the outer-bank profile from independently extracted internal land.

    Raw observations remain unchanged. Unknown gaps and unbracketed land stay unknown.
    """
    signal = np.asarray(values, float).copy()
    good = np.asarray(valid, bool).copy()
    inside = intersects_xy(internal_land, xy[:, 0], xy[:, 1]) if not internal_land.is_empty else np.zeros(len(xy), bool)
    components, count = label(inside)
    for component in range(1, count + 1):
        indices = np.flatnonzero(components == component)
        first, last = int(indices[0]), int(indices[-1])
        if first > 0 and last + 1 < len(signal) and good[first - 1:last + 2].all():
            signal[indices] = np.interp(indices, [first - 1, last + 1], signal[[first - 1, last + 1]])
        else:
            good[indices] = False
    return signal, good, inside


def two_passages(src, valid, water, axis, land):
    """Check two geometric water paths around land using the frozen water proposal.

    Paths are diagnostics, not independent hydraulic observations or replacement axes.
    """
    polygons = land.geoms if land.geom_type == "MultiPolygon" else [land]
    boundary = np.vstack([np.asarray(p.exterior.coords) for p in polygons])
    stations = [axis.project(Point(xy)) for xy in boundary]
    begin, end = max(0, min(stations) - 200), min(axis.length, max(stations) + 200)
    middle = axis.project(land.centroid)
    center = np.asarray(axis.interpolate(middle).coords[0])
    a = np.asarray(axis.interpolate(max(0, middle - 200)).coords[0])
    b = np.asarray(axis.interpolate(min(axis.length, middle + 200)).coords[0])
    tangent = b - a
    tangent /= max(np.linalg.norm(tangent), 1e-9)
    normal = np.array([-tangent[1], tangent[0]])
    offsets = (boundary - center) @ normal
    targets = [center + normal * (offsets.max() + 50), center + normal * (offsets.min() - 50)]
    source, finish = axis.interpolate(begin), axis.interpolate(end)
    context = land.buffer(max(400, np.sqrt(land.area)))
    bounds = context.union(source.buffer(120)).union(finish.buffer(120)).bounds
    window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
    window = window.intersection(Window(0, 0, src.width, src.height))
    rows, cols = window.toslices()
    transform = src.window_transform(window)
    shape = valid[rows, cols].shape
    wet = rasterize([(water, 1)], out_shape=shape, transform=transform).astype(bool) & valid[rows, cols]
    island = rasterize([(land, 1)], out_shape=shape, transform=transform).astype(bool)
    wet &= ~island
    cells = np.argwhere(wet)
    if not len(cells):
        return []

    def snap(point):
        point = np.asarray(point)
        col, row = (~transform) * tuple(point)
        distances = np.linalg.norm(cells - [row - .5, col - .5], axis=1)
        i = int(np.argmin(distances))
        return tuple(cells[i]) if distances[i] <= 12 else None

    start = snap(source.coords[0])
    stop = snap(finish.coords[0])
    if start is None or stop is None:
        return []
    costs = np.where(wet, 1., np.inf)
    result = []
    for side, target in zip(("left_passage", "right_passage"), targets):
        waypoint = snap(target)
        if waypoint is None:
            continue
        try:
            first, _ = route_through_array(costs, start, waypoint, fully_connected=False)
            last, _ = route_through_array(costs, waypoint, stop, fully_connected=False)
        except (ValueError, RuntimeError):
            continue
        path = np.asarray(first + last[1:])
        if not wet[path[:, 0], path[:, 1]].all():
            continue
        xs, ys = xy(transform, path[:, 0], path[:, 1])
        line = LineString(zip(xs, ys))
        if line.is_simple and line.disjoint(land.buffer(-1)):
            result.append((side, line))
    if len(result) == 2:
        unique = result[0][1].difference(result[1][1].buffer(15)).length
        if unique < 100:
            return []
    return result


def island_role(point, islands, tolerance=20):
    point = Point(point)
    for island in islands:
        if island.get("boundary_verified", False) and island["geometry"].distance(point) <= tolerance:
            return island["island_id"]
    return None


def subtract_internal_land(envelope, islands):
    """Keep internal land as holes, without cutting an island open to the bank."""
    if not envelope.is_valid:
        raise ValueError("Invalid outer envelope cannot be repaired by island subtraction")
    result = envelope
    for island in islands:
        land = island["geometry"]
        if island.get("boundary_verified", False) and envelope.contains(land):
            result = result.difference(land)
    return result
