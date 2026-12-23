"""Production coastline-first headland mouth search.

The central contract is:

1. candidate endpoints are LAND pixels on the land/water coastline;
2. both endpoints must be persistent multi-scale shoreline protrusions;
3. a pair must close a water basin without crossing land; and
4. coverage of the dominant concave-water signal is the first ranking key.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
from scipy.ndimage import binary_dilation, maximum_filter, uniform_filter
from skimage import measure, morphology
from skimage.draw import line as raster_line
from skimage.filters import threshold_otsu


@dataclass(frozen=True)
class SearchConfig:
    prominence_scales_px: tuple[int, ...] = (8, 16, 32)
    min_headland_support: float = 0.35
    max_headland_candidates: int = 36
    headland_nms_radius_px: int = 12
    min_mouth_px: float = 8.0
    max_mouth_to_scene: float = 0.82
    min_line_water_ratio: float = 0.96
    barrier_radius_px: int = 2
    min_bay_area_px: int = 80
    min_depth_width_ratio: float = 0.06
    min_endpoint_edge_clearance: float = 0.06
    concavity_coverage_saturation: float = 0.25
    concavity_weight: float = 0.34
    weaker_headland_weight: float = 0.30
    mean_headland_weight: float = 0.12
    depth_weight: float = 0.10
    edge_safety_weight: float = 0.08
    compactness_weight: float = 0.06


@dataclass
class HeadlandCandidate:
    row: int
    col: int
    support: float
    scale_support: list[float]
    edge_clearance: float


@dataclass
class MouthCandidate:
    first: HeadlandCandidate
    second: HeadlandCandidate
    mouth_px: float
    line_water_ratio: float
    bay_area_px: int
    dominant_concavity_coverage: float
    depth_width_ratio: float
    min_headland_support: float
    mean_headland_support: float
    endpoint_edge_clearance: float
    concavity_support: float
    compactness_support: float
    selection_score: float
    bay_mask: np.ndarray
    line_rows: np.ndarray
    line_cols: np.ndarray

    def public_dict(self) -> dict:
        value = asdict(self)
        value.pop("bay_mask")
        value.pop("line_rows")
        value.pop("line_cols")
        return value


def load_water_mask(path: str | Path) -> tuple[np.ndarray, np.ndarray, object, object, float]:
    """Load MNDWI and reproduce its declared water semantics when available."""
    with rasterio.open(path) as source:
        values = source.read(1).astype("float32")
        transform = source.transform
        crs = source.crs
        nodata = source.nodata
        tags = source.tags()
    valid = np.isfinite(values)
    if nodata is not None:
        valid &= values != nodata
    tagged = tags.get("classification_threshold")
    threshold = float(tagged) if tagged is not None else float(threshold_otsu(values[valid]))
    water = (values > threshold) & valid
    minimum = min(256, max(12, int(valid.sum() * 0.002)))
    water = morphology.remove_small_objects(water, min_size=minimum) & valid
    return water.astype(bool), valid.astype(bool), transform, crs, threshold


def _edge_clearance(row: int, col: int, shape: tuple[int, int]) -> float:
    height, width = shape
    raw = min(row, col, height - 1 - row, width - 1 - col)
    saturation = max(4.0, min(height, width) * 0.10)
    return float(np.clip(raw / saturation, 0.0, 1.0))


def mainland_coastline(water: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return LAND-side coastline pixels belonging to frame-connected land."""
    land = valid & ~water
    labels = measure.label(land, connectivity=2)
    edge_labels = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    edge_labels.discard(0)
    mainland = np.isin(labels, list(edge_labels))
    return mainland & binary_dilation(water, structure=morphology.disk(1))


def headland_support_field(
    water: np.ndarray,
    coastline: np.ndarray,
    scales: Iterable[int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Estimate cape prominence by water wrapping around a land shoreline tip.

    A straight coast sees roughly half water in a centred neighbourhood.  A
    land cape has water wrapping around it and therefore a persistently larger
    water fraction.  Taking the minimum across scales suppresses one-pixel
    spikes and small artificial corners.
    """
    scale_fields: list[np.ndarray] = []
    numeric_water = water.astype("float32")
    for radius in scales:
        fraction = uniform_filter(
            numeric_water,
            size=2 * int(radius) + 1,
            mode="nearest",
        )
        support = np.clip((fraction - 0.46) / 0.28, 0.0, 1.0)
        support[~coastline] = 0.0
        scale_fields.append(support)
    stack = np.stack(scale_fields)
    persistent = 0.65 * np.min(stack, axis=0) + 0.35 * np.mean(stack, axis=0)
    persistent[~coastline] = 0.0
    return persistent, scale_fields


def find_headlands(
    water: np.ndarray,
    valid: np.ndarray,
    config: SearchConfig,
) -> tuple[np.ndarray, list[HeadlandCandidate]]:
    coastline = mainland_coastline(water, valid)
    support, scale_fields = headland_support_field(
        water, coastline, config.prominence_scales_px
    )
    local_max = maximum_filter(
        support,
        size=2 * config.headland_nms_radius_px + 1,
        mode="nearest",
    )
    peak_mask = coastline & (support >= config.min_headland_support) & (support >= local_max - 1e-8)
    rows, cols = np.where(peak_mask)
    ordered = sorted(
        zip(rows.tolist(), cols.tolist()),
        key=lambda rc: float(support[rc]),
        reverse=True,
    )
    selected: list[HeadlandCandidate] = []
    for row, col in ordered:
        if any(
            math.hypot(row - item.row, col - item.col)
            < config.headland_nms_radius_px
            for item in selected
        ):
            continue
        selected.append(
            HeadlandCandidate(
                row=int(row),
                col=int(col),
                support=float(support[row, col]),
                scale_support=[float(field[row, col]) for field in scale_fields],
                edge_clearance=_edge_clearance(row, col, water.shape),
            )
        )
        if len(selected) >= config.max_headland_candidates:
            break
    return coastline, selected


def ocean_seed_band(water: np.ndarray) -> np.ndarray:
    """Return water in an inward frame band as the observable open-ocean seed.

    Exported rasters commonly contain a 1--3 pixel nodata collar, so using only
    the literal outermost row/column incorrectly makes the whole sea enclosed.
    """
    height, width = water.shape
    band = max(4, int(round(min(height, width) * 0.025)))
    seed = np.zeros_like(water, dtype=bool)
    seed[:band] = water[:band]
    seed[-band:] = water[-band:]
    seed[:, :band] |= water[:, :band]
    seed[:, -band:] |= water[:, -band:]
    return seed


def ocean_geodesic_distance(water: np.ndarray) -> np.ndarray:
    """Four-neighbour water distance from the inward open-ocean seed band."""
    height, width = water.shape
    distance = np.full(water.shape, -1, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()
    seed_rows, seed_cols = np.where(ocean_seed_band(water))
    for row, col in zip(seed_rows.tolist(), seed_cols.tolist()):
        distance[row, col] = 0
        queue.append((row, col))
    while queue:
        row, col = queue.popleft()
        next_distance = distance[row, col] + 1
        for rr, cc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= rr < height and 0 <= cc < width and water[rr, cc] and distance[rr, cc] < 0:
                distance[rr, cc] = next_distance
                queue.append((rr, cc))
    return distance


def dominant_concavity_weights(water: np.ndarray) -> np.ndarray:
    """Weight the water most deeply recessed from the open frame ocean."""
    distance = ocean_geodesic_distance(water)
    values = distance[distance >= 0]
    if values.size == 0:
        return np.zeros(water.shape, dtype="float32")
    floor = float(np.quantile(values, 0.70))
    scale = max(float(np.quantile(values, 0.95)) - floor, 1.0)
    weights = np.clip((distance.astype("float32") - floor) / scale, 0.0, 1.0) ** 2
    weights[~water] = 0.0
    return weights


def _enclosed_bay(
    water: np.ndarray,
    ocean_seed: np.ndarray,
    line_rows: np.ndarray,
    line_cols: np.ndarray,
    barrier_radius: int,
    min_area: int,
) -> np.ndarray | None:
    line_mask = np.zeros(water.shape, dtype=bool)
    line_mask[line_rows, line_cols] = True
    barrier = binary_dilation(line_mask, structure=morphology.disk(barrier_radius))
    cut_water = water & ~barrier
    labels = measure.label(cut_water, connectivity=2)
    if labels.max() == 0:
        return None
    ocean_labels = set(labels[ocean_seed & cut_water].tolist())
    ocean_labels.discard(0)
    candidates: list[tuple[int, int]] = []
    for region in measure.regionprops(labels):
        if region.label not in ocean_labels and region.area >= min_area:
            candidates.append((int(region.area), int(region.label)))
    if not candidates:
        return None
    _, label_id = max(candidates)
    bay = labels == label_id
    bay |= barrier & binary_dilation(bay, structure=morphology.disk(barrier_radius + 1))
    return bay & water


def _depth_width_ratio(
    bay_mask: np.ndarray,
    first: HeadlandCandidate,
    second: HeadlandCandidate,
) -> float:
    rows, cols = np.where(bay_mask)
    if rows.size == 0:
        return 0.0
    ax, ay = float(first.col), float(first.row)
    bx, by = float(second.col), float(second.row)
    vx, vy = bx - ax, by - ay
    width = math.hypot(vx, vy)
    if width <= 1e-9:
        return 0.0
    perpendicular = np.abs(vx * (rows - ay) - vy * (cols - ax)) / width
    return float(np.percentile(perpendicular, 95.0) / width)


def evaluate_pair(
    first: HeadlandCandidate,
    second: HeadlandCandidate,
    water: np.ndarray,
    concavity_weights: np.ndarray,
    config: SearchConfig,
) -> MouthCandidate | None:
    mouth_px = math.hypot(first.row - second.row, first.col - second.col)
    min_dim = min(water.shape)
    if not (config.min_mouth_px <= mouth_px <= config.max_mouth_to_scene * min_dim):
        return None
    if min(first.edge_clearance, second.edge_clearance) < config.min_endpoint_edge_clearance:
        return None
    rr, cc = raster_line(first.row, first.col, second.row, second.col)
    if rr.size < 3:
        return None
    interior = water[rr[1:-1], cc[1:-1]]
    water_ratio = float(interior.mean()) if interior.size else 0.0
    if water_ratio < config.min_line_water_ratio:
        return None
    bay = _enclosed_bay(
        water,
        ocean_seed_band(water),
        rr,
        cc,
        config.barrier_radius_px,
        config.min_bay_area_px,
    )
    if bay is None:
        return None
    depth_width = _depth_width_ratio(bay, first, second)
    if depth_width < config.min_depth_width_ratio:
        return None
    total_weight = float(concavity_weights.sum())
    coverage = (
        float(concavity_weights[bay].sum()) / total_weight
        if total_weight > 1e-9
        else float(bay.sum()) / max(float(water.sum()), 1.0)
    )
    min_headland = float(min(first.support, second.support))
    mean_headland = float(0.5 * (first.support + second.support))
    endpoint_clearance = float(min(first.edge_clearance, second.edge_clearance))
    concavity_support = float(
        1.0
        - math.exp(
            -max(coverage, 0.0)
            / max(config.concavity_coverage_saturation, 1e-6)
        )
    )
    depth_support = float(np.clip(depth_width / 0.40, 0.0, 1.0))
    compactness_support = float(
        np.clip(
            1.0 - mouth_px / max(config.max_mouth_to_scene * min_dim, 1.0),
            0.0,
            1.0,
        )
    )
    selection_score = weighted_selection_score(
        concavity_support=concavity_support,
        min_headland_support=min_headland,
        mean_headland_support=mean_headland,
        depth_support=depth_support,
        endpoint_edge_clearance=endpoint_clearance,
        compactness_support=compactness_support,
        config=config,
    )
    return MouthCandidate(
        first=first,
        second=second,
        mouth_px=float(mouth_px),
        line_water_ratio=water_ratio,
        bay_area_px=int(bay.sum()),
        dominant_concavity_coverage=float(coverage),
        depth_width_ratio=float(depth_width),
        min_headland_support=min_headland,
        mean_headland_support=mean_headland,
        endpoint_edge_clearance=endpoint_clearance,
        concavity_support=concavity_support,
        compactness_support=compactness_support,
        selection_score=selection_score,
        bay_mask=bay,
        line_rows=rr,
        line_cols=cc,
    )


def weighted_selection_score(
    *,
    concavity_support: float,
    min_headland_support: float,
    mean_headland_support: float,
    depth_support: float,
    endpoint_edge_clearance: float,
    compactness_support: float,
    config: SearchConfig,
) -> float:
    """Combine basin completeness with an explicit, balanced cape pair."""
    return float(
        config.concavity_weight * concavity_support
        + config.weaker_headland_weight * min_headland_support
        + config.mean_headland_weight * mean_headland_support
        + config.depth_weight * depth_support
        + config.edge_safety_weight * endpoint_edge_clearance
        + config.compactness_weight * compactness_support
    )


def mouth_rank_key(item: MouthCandidate) -> tuple[float, float, float, float, float, float]:
    """Weighted quality first; coverage remains a high-value tie-breaker."""
    return (
        item.selection_score,
        item.dominant_concavity_coverage,
        item.min_headland_support,
        item.depth_width_ratio,
        item.endpoint_edge_clearance,
        -item.mouth_px,
    )


def search_mouth(
    water: np.ndarray,
    valid: np.ndarray,
    config: SearchConfig | None = None,
) -> tuple[np.ndarray, list[HeadlandCandidate], list[MouthCandidate]]:
    settings = config or SearchConfig()
    coastline, headlands = find_headlands(water, valid, settings)
    weights = dominant_concavity_weights(water)
    mouths: list[MouthCandidate] = []
    for index, first in enumerate(headlands):
        for second in headlands[index + 1 :]:
            candidate = evaluate_pair(first, second, water, weights, settings)
            if candidate is not None:
                mouths.append(candidate)
    # Concavity coverage is the largest single soft weight, not an absolute
    # veto over much stronger, safer and more compact two-cape geometry.
    mouths.sort(key=mouth_rank_key, reverse=True)
    return coastline, headlands, mouths


def pixel_to_xy(transform, row: int, col: int) -> tuple[float, float]:
    x, y = rasterio.transform.xy(transform, row, col, offset="center")
    return float(x), float(y)
