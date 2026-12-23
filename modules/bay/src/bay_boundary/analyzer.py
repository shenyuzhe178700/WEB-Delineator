# -*- coding: utf-8 -*-
"""Scene analysis for automatic bay-boundary solver routing.

The analyzer deliberately uses only raster morphology and topology.  It never
looks at a bay name or a geographic whitelist.  All pixel-scale parameters are
derived from the raster resolution and scene size so that the same code can be
used with different MNDWI products.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
import inspect
import math
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
)
from scipy.spatial import cKDTree
from skimage import draw, filters, measure, morphology


try:  # The project-level models module may be assembled independently.
    from .models import SceneFeatures as SceneFeatures  # type: ignore

    _EXTERNAL_SCENE_FEATURES = True
except (ImportError, AttributeError):
    _EXTERNAL_SCENE_FEATURES = False

    @dataclass
    class SceneFeatures(Mapping[str, Any]):
        """Fallback model used when ``bay_boundary.models`` is unavailable."""

        input_tif: str = ""
        threshold: float = 0.0
        width: int = 0
        height: int = 0
        resolution_m: float = 0.0
        pixel_area_m2: float = 0.0
        valid_fraction: float = 0.0
        water_fraction: float = 0.0
        ocean_water_fraction: float = 0.0
        edge_water_fraction: float = 0.0
        edge_water_ratios: dict[str, float] | None = None
        trusted_ocean_edges: tuple[str, ...] = ()
        significant_island_count: int = 0
        significant_island_area_km2: float = 0.0
        significant_island_area_ratio: float = 0.0
        largest_island_area_ratio: float = 0.0
        island_outer_spread: float = 0.0
        island_outer_position: float = 0.0
        island_bridge_count: int = 0
        island_bridge_evidence: float = 0.0
        island_chain_boundary_dependency: float = 0.0
        island_chain_evidence: float = 0.0
        island_chain_mainland_anchor_count: int = 0
        island_chain_anchor_separation: float = 0.0
        island_chain_graph_coverage: float = 0.0
        island_chain_max_link_ratio: float = 1.0
        island_chain_two_shore_anchored: bool = False
        shoreline_concavity: float = 0.0
        headland_evidence: float = 0.0
        narrow_connector_evidence: float = 0.0
        narrow_connector_radius_m: float = 0.0
        narrow_passage_count: int = 0
        connector_width_ratio: float = 0.0
        detached_basin_ratio: float = 0.0
        warnings: tuple[str, ...] = ()
        diagnostics: dict[str, Any] | None = None

        def to_dict(self) -> dict[str, Any]:
            result = asdict(self)
            result.update(_feature_aliases(result))
            return result

        def __getitem__(self, key: str) -> Any:
            return self.to_dict()[key]

        def __iter__(self) -> Iterator[str]:
            return iter(self.to_dict())

        def __len__(self) -> int:
            return len(self.to_dict())


@dataclass(frozen=True)
class RasterScene:
    """Raster data shared by the analyzer and the QA module."""

    input_tif: str
    values: np.ndarray
    valid: np.ndarray
    water: np.ndarray
    land: np.ndarray
    ocean_water: np.ndarray
    transform: Any
    crs: Any
    profile: dict[str, Any]
    threshold: float
    resolution_x_m: float
    resolution_y_m: float
    pixel_area_m2: float
    edge_water_ratios: dict[str, float]
    trusted_ocean_edges: tuple[str, ...]


def _clip01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _feature_aliases(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compatibility names used by the former selector and early adapters."""

    return {
        "big_island_count": int(payload.get("significant_island_count", 0)),
        "island_area_ratio": float(
            payload.get("significant_island_area_ratio", 0.0)
        ),
        "island_spread": float(payload.get("island_outer_spread", 0.0)),
        "mainland_island_connection_count": int(
            payload.get("island_bridge_count", 0)
        ),
        "coast_concavity": float(payload.get("shoreline_concavity", 0.0)),
        "narrow_connection_evidence": float(
            payload.get("narrow_connector_evidence", 0.0)
        ),
        "headland_score": float(payload.get("headland_evidence", 0.0)),
    }


def features_to_dict(features: Any) -> dict[str, Any]:
    """Convert dict-like or dataclass feature objects to a plain dictionary."""

    if isinstance(features, Mapping):
        result = dict(features)
    elif hasattr(features, "to_dict"):
        result = dict(features.to_dict())
    elif is_dataclass(features):
        result = asdict(features)
    elif hasattr(features, "__dict__"):
        result = dict(vars(features))
    else:
        raise TypeError("features must be a mapping or dataclass-like object")

    for nested_name in ("features", "metrics", "raw_metrics", "diagnostics"):
        nested = result.get(nested_name)
        if isinstance(nested, Mapping):
            for key, value in nested.items():
                result.setdefault(str(key), value)
    result.update(
        {
            key: value
            for key, value in _feature_aliases(result).items()
            if key not in result
        }
    )
    return result


def _make_scene_features(payload: dict[str, Any]) -> Any:
    """Instantiate a project model when possible, otherwise the fallback."""

    payload = dict(payload)
    payload.update(
        {
            key: value
            for key, value in _feature_aliases(payload).items()
            if key not in payload
        }
    )
    model = SceneFeatures
    try:
        signature = inspect.signature(model)
        has_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in signature.parameters.values()
        )
        if has_kwargs:
            return model(**payload)

        accepted = set(signature.parameters)
        kwargs = {k: v for k, v in payload.items() if k in accepted}
        if "features" in accepted and "features" not in kwargs:
            kwargs["features"] = payload
        if "metrics" in accepted and "metrics" not in kwargs:
            kwargs["metrics"] = payload
        if "diagnostics" in accepted and "diagnostics" not in kwargs:
            kwargs["diagnostics"] = payload.get("diagnostics", {})
        return model(**kwargs)
    except Exception:
        if not _EXTERNAL_SCENE_FEATURES:
            known = {item.name for item in fields(SceneFeatures)}
            return SceneFeatures(**{k: v for k, v in payload.items() if k in known})
        # Keep analysis usable even while a separately developed model changes.
        return payload


def _pixel_metrics(transform: Any, crs: Any, height: int, width: int) -> tuple[float, float, float]:
    x_units = abs(float(transform.a))
    y_units = abs(float(transform.e))
    if crs is not None and getattr(crs, "is_projected", False):
        factor = 1.0
        try:
            unit_factor = getattr(crs, "linear_units_factor", None)
            if isinstance(unit_factor, tuple):
                factor = float(unit_factor[-1])
            elif unit_factor:
                factor = float(unit_factor)
        except Exception:
            factor = 1.0
        x_m = x_units * factor
        y_m = y_units * factor
    else:
        center_x, center_y = transform * (width / 2.0, height / 2.0)
        del center_x
        lat = math.radians(float(center_y))
        x_m = x_units * 111_320.0 * max(0.05, abs(math.cos(lat)))
        y_m = y_units * 111_320.0
    return float(x_m), float(y_m), float(max(x_m * y_m, 1e-9))


def _otsu_threshold(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("MNDWI raster contains no valid pixels")
    low = float(np.min(finite))
    high = float(np.max(finite))
    if math.isclose(low, high, rel_tol=0.0, abs_tol=1e-12):
        return low
    return float(filters.threshold_otsu(finite))


def _edge_slices(shape: tuple[int, int], band: int) -> dict[str, tuple[slice, slice]]:
    h, w = shape
    band = max(1, min(int(band), max(1, min(h, w) // 4)))
    return {
        "top": (slice(0, band), slice(0, w)),
        "bottom": (slice(h - band, h), slice(0, w)),
        "left": (slice(0, h), slice(0, band)),
        "right": (slice(0, h), slice(w - band, w)),
    }


def _edge_ratios(mask: np.ndarray, valid: np.ndarray, band: int) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, index in _edge_slices(mask.shape, band).items():
        valid_n = int(valid[index].sum())
        result[name] = (
            float((mask[index] & valid[index]).sum()) / valid_n
            if valid_n
            else 0.0
        )
    return result


def _component_edge_score(mask: np.ndarray, band: int = 1) -> float:
    score = 0.0
    for index in _edge_slices(mask.shape, band).values():
        score += float(mask[index].sum())
    return score


def _choose_ocean_component(water: np.ndarray) -> np.ndarray:
    labels = measure.label(water, connectivity=2)
    props = measure.regionprops(labels)
    if not props:
        return np.zeros_like(water, dtype=bool)
    touching = [
        prop
        for prop in props
        if _component_edge_score(labels == prop.label, band=1) > 0
    ]
    pool = touching or props
    winner = max(
        pool,
        key=lambda prop: float(prop.area)
        * (1.0 + 0.15 * _component_edge_score(labels == prop.label, band=1)),
    )
    return labels == winner.label


def load_mndwi_scene(
    input_tif: str | Path,
    *,
    threshold: float | None = None,
    threshold_offset: float = 0.0,
    max_analysis_size: int | None = None,
    edge_band_ratio: float = 0.025,
) -> RasterScene:
    """Read and adaptively segment one MNDWI raster."""

    input_path = Path(input_tif)
    with rasterio.open(input_path) as src:
        source_tags = src.tags()
        source_height, source_width = src.height, src.width
        if max_analysis_size and max(source_height, source_width) > max_analysis_size:
            scale = max(source_height, source_width) / max(float(max_analysis_size), 1.0)
            out_height = max(1, int(round(source_height / scale)))
            out_width = max(1, int(round(source_width / scale)))
            band = src.read(
                1,
                out_shape=(out_height, out_width),
                masked=True,
                resampling=Resampling.bilinear,
            )
            transform = src.transform * src.transform.scale(
                source_width / float(out_width),
                source_height / float(out_height),
            )
        else:
            band = src.read(1, masked=True)
            out_height, out_width = source_height, source_width
            transform = src.transform
        values = np.asarray(band.filled(np.nan), dtype=np.float32)
        valid = (~np.ma.getmaskarray(band)) & np.isfinite(values)
        crs = src.crs
        profile = dict(src.profile)
        profile.update(
            height=int(out_height), width=int(out_width), transform=transform
        )

    if not valid.any():
        raise ValueError(f"MNDWI raster has no valid pixels: {input_path}")

    tagged_threshold = source_tags.get("classification_threshold")
    if threshold is None and tagged_threshold is not None:
        try:
            threshold = float(tagged_threshold)
        except (TypeError, ValueError):
            threshold = None
    used_threshold = (
        _otsu_threshold(values[valid]) if threshold is None else float(threshold)
    ) + float(threshold_offset)
    water = valid & (values > used_threshold)
    # Constant positive masks are useful in synthetic tests and simple products.
    if not water.any() and np.nanmax(values[valid]) == np.nanmin(values[valid]):
        water = valid & (values >= used_threshold)

    h, w = water.shape
    x_m, y_m, pixel_area_m2 = _pixel_metrics(transform, crs, h, w)
    # Remove roughly sub-0.04 km² speckles, bounded by scene-relative limits.
    physical_min = int(round(40_000.0 / pixel_area_m2))
    scene_min = int(round(valid.sum() * 0.000005))
    min_water_pixels = max(8, min(1500, max(physical_min, scene_min)))
    water = morphology.remove_small_objects(
        water.astype(bool), min_size=min_water_pixels, connectivity=2
    )
    ocean_water = _choose_ocean_component(water)
    land = valid & (~water)

    edge_band = max(1, int(round(min(h, w) * max(0.001, edge_band_ratio))))
    edge_band = min(edge_band, max(1, min(h, w) // 8))
    ratios = _edge_ratios(ocean_water, valid, edge_band)
    max_ratio = max(ratios.values(), default=0.0)
    trust_floor = max(0.06, 0.30 * max_ratio)
    trusted = tuple(
        edge for edge, ratio in ratios.items() if ratio >= trust_floor and ratio > 0
    )

    return RasterScene(
        input_tif=str(input_path),
        values=values,
        valid=valid,
        water=water.astype(bool),
        land=land.astype(bool),
        ocean_water=ocean_water.astype(bool),
        transform=transform,
        crs=crs,
        profile=profile,
        threshold=float(used_threshold),
        resolution_x_m=x_m,
        resolution_y_m=y_m,
        pixel_area_m2=pixel_area_m2,
        edge_water_ratios=ratios,
        trusted_ocean_edges=trusted,
    )


def _boundary_pixels(mask: np.ndarray, max_points: int = 2200) -> np.ndarray:
    if not mask.any():
        return np.empty((0, 2), dtype=np.int32)
    boundary = mask & (~binary_erosion(mask, structure=np.ones((3, 3), bool)))
    points = np.column_stack(np.where(boundary))
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
        points = points[indices]
    return points.astype(np.int32)


def _line_water_ratio(
    water: np.ndarray, point_a: tuple[int, int], point_b: tuple[int, int]
) -> float:
    rr, cc = draw.line(
        int(point_a[0]), int(point_a[1]), int(point_b[0]), int(point_b[1])
    )
    keep = (
        (rr >= 0)
        & (rr < water.shape[0])
        & (cc >= 0)
        & (cc < water.shape[1])
    )
    rr, cc = rr[keep], cc[keep]
    if len(rr) <= 2:
        return 0.0
    # Endpoints lie on land boundaries; assess the corridor between them.
    rr, cc = rr[1:-1], cc[1:-1]
    return float(water[rr, cc].mean()) if len(rr) else 0.0


def _nearest_water_bridge(
    source_points: np.ndarray,
    target_points: np.ndarray,
    water: np.ndarray,
    min_distance: float,
    max_distance: float,
) -> dict[str, Any] | None:
    if not len(source_points) or not len(target_points):
        return None
    tree = cKDTree(target_points.astype(float))
    distances, neighbours = tree.query(source_points.astype(float), k=1)
    order = np.argsort(distances)
    best: dict[str, Any] | None = None
    best_quality = -1.0
    for source_index in order[: min(80, len(order))]:
        distance = float(distances[source_index])
        if distance < min_distance or distance > max_distance:
            continue
        source = tuple(map(int, source_points[int(source_index)]))
        target = tuple(map(int, target_points[int(neighbours[source_index])]))
        ratio = _line_water_ratio(water, source, target)
        if ratio < 0.68:
            continue
        distance_quality = math.exp(-distance / max(max_distance * 0.55, 1.0))
        quality = ratio * (0.55 + 0.45 * distance_quality)
        if quality > best_quality:
            best_quality = quality
            best = {
                "distance_pixels": distance,
                "water_ratio": ratio,
                "source_point": [int(source[0]), int(source[1])],
                "target_point": [int(target[0]), int(target[1])],
                "quality": quality,
            }
    return best


def _anchored_island_chain_metrics(
    islands: list[dict[str, Any]],
    bridges: list[dict[str, Any]],
    shape: tuple[int, int],
) -> dict[str, Any]:
    """Measure whether islands form a real mainland-island-mainland chain.

    A large island count or several possible water-crossing lines is not
    enough.  A usable control chain must contain at least two connected
    islands and terminate at two well-separated mainland shoreline anchors.
    """

    count = len(islands)
    min_dim = max(1.0, float(min(shape)))
    maximum_link_ratio = 0.24
    adjacency: dict[int, set[int]] = {index: set() for index in range(count)}
    edge_ratios: dict[tuple[int, int], float] = {}
    mainland_attachments: list[dict[str, Any]] = []

    for record in bridges:
        distance_ratio = float(record.get("distance_pixels", 0.0)) / min_dim
        nodes = [int(item) for item in record.get("islands", [])]
        if record.get("kind") == "mainland_island" and len(nodes) == 1:
            if distance_ratio <= maximum_link_ratio:
                mainland_attachments.append(record)
            continue
        if record.get("kind") != "island_island" or len(nodes) != 2:
            continue
        left, right = nodes
        if left == right or distance_ratio > maximum_link_ratio:
            continue
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
        edge_ratios[tuple(sorted((left, right)))] = distance_ratio

    components: list[set[int]] = []
    unseen = set(range(count))
    while unseen:
        seed = unseen.pop()
        component = {seed}
        stack = [seed]
        while stack:
            node = stack.pop()
            for neighbour in adjacency.get(node, set()):
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    component.add(neighbour)
                    stack.append(neighbour)
        components.append(component)

    best: dict[str, Any] = {
        "island_chain_mainland_anchor_count": 0,
        "island_chain_anchor_separation": 0.0,
        "island_chain_graph_coverage": 0.0,
        "island_chain_max_link_ratio": 1.0,
        "island_chain_two_shore_anchored": False,
        "island_chain_component_islands": [],
    }
    best_quality = -1.0
    for component in components:
        if len(component) < 2:
            continue
        attachments = [
            item
            for item in mainland_attachments
            if int(item["islands"][0]) in component
        ]
        attached_islands = {int(item["islands"][0]) for item in attachments}
        if len(attached_islands) < 2:
            continue

        anchor_separation = 0.0
        for left in range(len(attachments)):
            left_node = int(attachments[left]["islands"][0])
            left_point = np.asarray(attachments[left]["target_point"], dtype=float)
            for right in range(left + 1, len(attachments)):
                if left_node == int(attachments[right]["islands"][0]):
                    continue
                right_point = np.asarray(
                    attachments[right]["target_point"], dtype=float
                )
                anchor_separation = max(
                    anchor_separation,
                    float(np.linalg.norm(left_point - right_point) / min_dim),
                )

        component_edges = [
            ratio
            for (left, right), ratio in edge_ratios.items()
            if left in component and right in component
        ]
        maximum_component_link = max(component_edges, default=0.0)
        coverage = len(component) / max(count, 1)
        separation_support = _clip01((anchor_separation - 0.10) / 0.28)
        link_support = _clip01(
            1.0 - maximum_component_link / maximum_link_ratio
        )
        quality = (
            0.50 * separation_support
            + 0.30 * coverage
            + 0.20 * link_support
        )
        if quality > best_quality:
            best_quality = quality
            best = {
                "island_chain_mainland_anchor_count": len(attached_islands),
                "island_chain_anchor_separation": anchor_separation,
                "island_chain_graph_coverage": coverage,
                "island_chain_max_link_ratio": maximum_component_link,
                "island_chain_two_shore_anchored": bool(
                    anchor_separation >= 0.10
                ),
                "island_chain_component_islands": sorted(component),
            }
    return best


def _island_features(
    scene: RasterScene, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    config = config or {}
    ocean = scene.ocean_water
    h, w = ocean.shape
    filled = binary_fill_holes(ocean)
    island_candidates = filled & scene.land
    labels = measure.label(island_candidates, connectivity=2)
    props = measure.regionprops(labels)

    scene_area_km2 = (
        float(scene.valid.sum()) * scene.pixel_area_m2 / 1_000_000.0
    )
    default_min_area_km2 = min(5.0, max(0.25, scene_area_km2 * 0.0005))
    configured_area = config.get("min_island_area_km2")
    min_area_km2 = (
        max(0.001, float(configured_area))
        if configured_area is not None
        else default_min_area_km2
    )
    configured_pixels = int(config.get("min_island_pixels", 12))
    min_pixels = max(
        max(4, configured_pixels),
        int(round(min_area_km2 * 1_000_000 / scene.pixel_area_m2)),
    )
    islands: list[dict[str, Any]] = []
    for prop in props:
        if prop.area < min_pixels:
            continue
        mask = labels == prop.label
        if _component_edge_score(mask, band=1) > 0:
            continue
        islands.append(
            {
                "mask": mask,
                "area_pixels": int(prop.area),
                "area_km2": float(prop.area * scene.pixel_area_m2 / 1_000_000.0),
                "centroid": (float(prop.centroid[0]), float(prop.centroid[1])),
                "boundary": _boundary_pixels(mask),
            }
        )
    islands.sort(key=lambda item: item["area_pixels"], reverse=True)
    islands = islands[: max(1, int(config.get("significant_island_max_count", 24)))]

    count = len(islands)
    total_pixels = sum(item["area_pixels"] for item in islands)
    area_ratio = float(total_pixels / max(int(ocean.sum()), 1))
    total_area_km2 = float(
        sum(float(item["area_km2"]) for item in islands)
    )
    largest_area_ratio = (
        float(islands[0]["area_pixels"] / max(int(ocean.sum()), 1))
        if islands
        else 0.0
    )

    if count >= 2:
        centers = np.asarray([item["centroid"] for item in islands], dtype=float)
        row_span = float(np.ptp(centers[:, 0]) / max(h, 1))
        col_span = float(np.ptp(centers[:, 1]) / max(w, 1))
        spread = _clip01(math.hypot(row_span, col_span) / math.sqrt(2.0))
    else:
        spread = 0.0

    trusted = scene.trusted_ocean_edges or ("top", "bottom", "left", "right")
    outer_scores: list[float] = []
    for item in islands:
        row, col = item["centroid"]
        distances = {
            "top": row,
            "bottom": h - 1 - row,
            "left": col,
            "right": w - 1 - col,
        }
        nearest = min(distances[edge] for edge in trusted)
        outer_scores.append(_clip01(1.0 - nearest / max(0.55 * min(h, w), 1.0)))
    outer_position = float(np.mean(outer_scores)) if outer_scores else 0.0

    # Border-connected land is mainland.  Several components are retained
    # because a crop may split one physical mainland at corners.
    land_labels = measure.label(scene.land, connectivity=2)
    land_props = measure.regionprops(land_labels)
    mainland_masks = [
        land_labels == prop.label
        for prop in land_props
        if _component_edge_score(land_labels == prop.label, band=1) > 0
    ]
    mainland = (
        np.logical_or.reduce(mainland_masks)
        if mainland_masks
        else np.zeros_like(scene.land, dtype=bool)
    )
    mainland_boundary = _boundary_pixels(mainland, max_points=3500)

    min_dim = max(1, min(h, w))
    mean_resolution = max(
        1e-6, (scene.resolution_x_m + scene.resolution_y_m) / 2.0
    )
    min_distance = max(2.0, 120.0 / mean_resolution)
    max_distance = max(min_distance + 1.0, min_dim * 0.38)
    bridges: list[dict[str, Any]] = []
    covered_islands: set[int] = set()

    for index, island in enumerate(islands[:12]):
        bridge = _nearest_water_bridge(
            island["boundary"],
            mainland_boundary,
            ocean,
            min_distance,
            max_distance,
        )
        if bridge is not None:
            bridges.append(
                {
                    "kind": "mainland_island",
                    "islands": [index],
                    **bridge,
                }
            )
            covered_islands.add(index)

    for left in range(min(count, 10)):
        for right in range(left + 1, min(count, 10)):
            bridge = _nearest_water_bridge(
                islands[left]["boundary"],
                islands[right]["boundary"],
                ocean,
                min_distance,
                max_distance,
            )
            if bridge is None:
                continue
            bridges.append(
                {
                    "kind": "island_island",
                    "islands": [left, right],
                    **bridge,
                }
            )
            covered_islands.update((left, right))

    bridge_count = len(bridges)
    if count:
        coverage = len(covered_islands) / count
        count_support = min(1.0, bridge_count / max(2.0, float(count)))
        mean_quality = (
            float(np.mean([item["water_ratio"] for item in bridges]))
            if bridges
            else 0.0
        )
        bridge_evidence = _clip01(
            0.45 * coverage + 0.30 * count_support + 0.25 * mean_quality
        )
    else:
        bridge_evidence = 0.0

    count_score = _clip01((count - 1.0) / 4.0)
    area_score = _clip01(area_ratio / 0.08)
    dependency = _clip01(
        bridge_evidence
        * math.sqrt(max(spread * outer_position, 0.0))
        * (0.55 + 0.45 * area_score)
    )
    chain_evidence = _clip01(
        0.22 * count_score
        + 0.18 * area_score
        + 0.22 * spread
        + 0.23 * bridge_evidence
        + 0.15 * outer_position
    )
    # An isolated island can affect a mouth, but is not an island chain.
    if count < 2:
        chain_evidence = min(chain_evidence, 0.32)
        dependency = min(dependency, 0.25)
    elif count == 2:
        chain_evidence = min(chain_evidence, 0.70)

    anchored_chain = _anchored_island_chain_metrics(
        islands,
        bridges,
        ocean.shape,
    )

    return {
        "significant_island_count": count,
        "significant_island_area_km2": total_area_km2,
        "significant_island_area_ratio": area_ratio,
        "largest_island_area_ratio": largest_area_ratio,
        "island_outer_spread": spread,
        "island_outer_position": outer_position,
        "island_bridge_count": bridge_count,
        "island_bridge_evidence": bridge_evidence,
        "island_chain_boundary_dependency": dependency,
        "island_chain_evidence": chain_evidence,
        **anchored_chain,
        "island_min_area_km2": min_area_km2,
        "bridge_records": bridges,
        "mainland_mask": mainland,
    }


def _opened_ocean_component(
    opened: np.ndarray, trusted_edges: tuple[str, ...], band: int
) -> tuple[np.ndarray, list[Any], np.ndarray]:
    labels = measure.label(opened, connectivity=2)
    props = measure.regionprops(labels)
    if not props:
        return np.zeros_like(opened, dtype=bool), [], labels
    edge_indices = _edge_slices(opened.shape, max(1, band))
    trusted = trusted_edges or tuple(edge_indices)

    def support(prop: Any) -> tuple[float, float]:
        component = labels == prop.label
        edge_support = sum(
            float(component[edge_indices[name]].sum()) for name in trusted
        )
        return edge_support, float(prop.area)

    supported = [prop for prop in props if support(prop)[0] > 0]
    winner = max(supported or props, key=support)
    return labels == winner.label, props, labels


def _opening_radii(scene: RasterScene) -> list[int]:
    h, w = scene.water.shape
    min_dim = max(1, min(h, w))
    resolution = max(
        1e-6, (scene.resolution_x_m + scene.resolution_y_m) / 2.0
    )
    physical = [200.0, 400.0, 800.0, 1500.0, 2500.0]
    radii = {max(1, int(round(value / resolution))) for value in physical}
    radii.update(
        max(1, int(round(min_dim * ratio)))
        for ratio in (0.004, 0.008, 0.015, 0.025, 0.04)
    )
    max_radius = max(2, min(36, int(round(min_dim * 0.07))))
    return sorted(radius for radius in radii if 1 <= radius <= max_radius)


def _connector_features(scene: RasterScene) -> dict[str, Any]:
    ocean = scene.ocean_water
    h, w = ocean.shape
    ocean_area = max(int(ocean.sum()), 1)
    min_dim = max(1, min(h, w))
    radii = _opening_radii(scene)
    profiles: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for radius in radii:
        opened = morphology.binary_opening(ocean, morphology.disk(radius))
        outside, props, labels = _opened_ocean_component(
            opened, scene.trusted_ocean_edges, band=radius + 2
        )
        if not props or not outside.any():
            continue
        outside_ids = labels[outside]
        outside_id = int(np.bincount(outside_ids[outside_ids > 0]).argmax())
        detached_props = [
            prop
            for prop in props
            if prop.label != outside_id
            and prop.area >= max(24, int(round(ocean_area * 0.008)))
        ]
        if not detached_props:
            continue
        detached_prop = max(detached_props, key=lambda item: item.area)
        detached = labels == detached_prop.label
        connector_reach = max(2, int(radius) + 2)
        connector_zone = (
            ocean
            & binary_dilation(outside, structure=morphology.disk(connector_reach))
            & binary_dilation(detached, structure=morphology.disk(connector_reach))
        )
        connector_labels = measure.label(connector_zone, connectivity=2)
        minimum_connector_pixels = max(3, int(round(radius * 0.75)))
        narrow_passage_count = sum(
            1
            for prop in measure.regionprops(connector_labels)
            if prop.area >= minimum_connector_pixels
        )
        basin_ratio = float(detached_prop.area / ocean_area)
        equivalent_radius = math.sqrt(float(detached_prop.area) / math.pi)
        narrowness = _clip01(1.0 - radius / max(equivalent_radius, 1.0))
        basin_support = _clip01((basin_ratio - 0.008) / 0.22)
        scale_support = _clip01(
            1.0 - radius / max(max(radii, default=radius) + 1.0, 1.0)
        )
        narrow_evidence = _clip01(
            0.45 * narrowness + 0.40 * basin_support + 0.15 * scale_support
        )
        headland_separation = _clip01(
            0.55 * basin_support + 0.25 * narrowness + 0.20 * scale_support
        )
        record = {
            "radius_pixels": int(radius),
            "radius_m": float(
                radius
                * (scene.resolution_x_m + scene.resolution_y_m)
                / 2.0
            ),
            "detached_basin_ratio": basin_ratio,
            "narrow_evidence": narrow_evidence,
            "headland_separation": headland_separation,
            "narrow_passage_count": int(narrow_passage_count),
            "connector_width_ratio": float(2.0 * radius / max(min_dim, 1)),
        }
        profiles.append(dict(record))
        if best is None or (
            record["narrow_evidence"],
            record["headland_separation"],
            record["detached_basin_ratio"],
        ) > (
            best["narrow_evidence"],
            best["headland_separation"],
            best["detached_basin_ratio"],
        ):
            best = record

    if best is None:
        return {
            "narrow_connector_evidence": 0.0,
            "narrow_connector_radius_m": 0.0,
            "detached_basin_ratio": 0.0,
            "headland_separation_evidence": 0.0,
            "narrow_passage_count": 0,
            "connector_width_ratio": 0.0,
            "opening_profiles": profiles,
        }

    return {
        "narrow_connector_evidence": float(best["narrow_evidence"]),
        "narrow_connector_radius_m": float(best["radius_m"]),
        "detached_basin_ratio": float(best["detached_basin_ratio"]),
        "headland_separation_evidence": float(best["headland_separation"]),
        "narrow_passage_count": int(best["narrow_passage_count"]),
        "connector_width_ratio": float(best["connector_width_ratio"]),
        "opening_profiles": profiles,
    }


def _shoreline_features(scene: RasterScene, mainland_mask: np.ndarray) -> dict[str, float]:
    ocean = scene.ocean_water
    coast = ocean & binary_dilation(scene.land, structure=np.ones((3, 3), bool))
    coast_pixels = float(coast.sum())
    equivalent_perimeter = 2.0 * math.sqrt(math.pi * max(float(ocean.sum()), 1.0))
    complexity = _clip01((coast_pixels / max(equivalent_perimeter, 1.0) - 1.5) / 7.0)

    labels = measure.label(mainland_mask, connectivity=2)
    props = measure.regionprops(labels)
    if props:
        prop = max(props, key=lambda item: item.area)
        solidity = float(getattr(prop, "solidity", 1.0) or 1.0)
        land_concavity = _clip01((1.0 - solidity) / 0.35)
    else:
        land_concavity = 0.0
    concavity = _clip01(0.65 * land_concavity + 0.35 * complexity)
    return {
        "shoreline_concavity": concavity,
        "shoreline_complexity": complexity,
        "mainland_concavity": land_concavity,
    }


def analyze_scene(
    input_tif: str | Path,
    config: Mapping[str, Any] | None = None,
    *,
    threshold: float | None = None,
    threshold_offset: float = 0.0,
    bay_name: str | None = None,
) -> Any:
    """Analyze one MNDWI scene and return routing features.

    The result is the project's :class:`SceneFeatures` model when that model is
    importable.  During partial project assembly it falls back to a compatible
    mapping dataclass (or, as a final compatibility fallback, a plain dict).
    """

    config = dict(config or {})
    if threshold is None and config.get("threshold") is not None:
        threshold = float(config["threshold"])
    threshold_offset = float(config.get("threshold_offset", threshold_offset))
    scene = load_mndwi_scene(
        input_tif,
        threshold=threshold,
        threshold_offset=threshold_offset,
        max_analysis_size=int(config.get("max_analysis_size", 1200) or 0)
        or None,
        edge_band_ratio=float(config.get("edge_band_ratio", 0.025)),
    )
    islands = _island_features(scene, config)
    connectors = _connector_features(scene)
    shoreline = _shoreline_features(scene, islands["mainland_mask"])

    headland_evidence = _clip01(
        0.58 * connectors["headland_separation_evidence"]
        + 0.42 * shoreline["shoreline_concavity"]
    )
    edge_fraction = float(np.mean(list(scene.edge_water_ratios.values())))
    warnings: list[str] = []
    if not scene.trusted_ocean_edges:
        warnings.append("未形成可信外海边，路由置信度应降低")
    if scene.ocean_water.sum() < max(32, scene.valid.sum() * 0.01):
        warnings.append("主外海连通水体过小，可能存在阈值或裁剪问题")
    if edge_fraction > 0.92:
        warnings.append("影像边缘几乎全为水体，外海方向判定较弱")

    outer_control_score = _clip01(
        0.42 * islands["island_outer_spread"]
        + 0.28 * islands["island_outer_position"]
        + 0.30 * islands["island_chain_boundary_dependency"]
    )
    multichannel_score = _clip01(
        min(1.0, islands["significant_island_count"] / 3.0)
        * islands["island_bridge_evidence"]
        * (0.55 + 0.45 * headland_evidence)
        * (1.0 - 0.45 * islands["island_chain_boundary_dependency"])
    )
    raw_metrics: dict[str, Any] = {
        "threshold": float(scene.threshold),
        "resolution_m": float(
            (scene.resolution_x_m + scene.resolution_y_m) / 2.0
        ),
        "pixel_area_m2": float(scene.pixel_area_m2),
        "valid_fraction": float(scene.valid.mean()),
        "ocean_water_fraction": float(
            scene.ocean_water.sum() / max(scene.valid.sum(), 1)
        ),
        "edge_water_fraction": edge_fraction,
        "significant_island_area_km2": float(
            islands["significant_island_area_km2"]
        ),
        "island_outer_position": float(islands["island_outer_position"]),
        "island_bridge_count": int(islands["island_bridge_count"]),
        "island_bridge_evidence": float(islands["island_bridge_evidence"]),
        "island_chain_boundary_dependency": float(
            islands["island_chain_boundary_dependency"]
        ),
        "island_chain_evidence": float(islands["island_chain_evidence"]),
        "island_chain_mainland_anchor_count": int(
            islands["island_chain_mainland_anchor_count"]
        ),
        "island_chain_anchor_separation": float(
            islands["island_chain_anchor_separation"]
        ),
        "island_chain_graph_coverage": float(
            islands["island_chain_graph_coverage"]
        ),
        "island_chain_max_link_ratio": float(
            islands["island_chain_max_link_ratio"]
        ),
        "island_chain_two_shore_anchored": bool(
            islands["island_chain_two_shore_anchored"]
        ),
        "shoreline_concavity": float(shoreline["shoreline_concavity"]),
        "narrow_connector_evidence": float(
            connectors["narrow_connector_evidence"]
        ),
        "narrow_connector_radius_m": float(
            connectors["narrow_connector_radius_m"]
        ),
        "narrow_passage_count": int(connectors["narrow_passage_count"]),
        "connector_width_ratio": float(connectors["connector_width_ratio"]),
        "detached_basin_ratio": float(connectors["detached_basin_ratio"]),
        "adaptive_island_min_area_km2": float(
            islands["island_min_area_km2"]
        ),
        "shoreline_complexity": float(shoreline["shoreline_complexity"]),
        "mainland_concavity": float(shoreline["mainland_concavity"]),
        "headland_separation_evidence": float(
            connectors["headland_separation_evidence"]
        ),
        "opening_profiles": connectors["opening_profiles"],
        "island_bridge_records": islands["bridge_records"],
    }
    payload: dict[str, Any] = {
        "bay_name": str(bay_name or ""),
        "input_tif": str(input_tif),
        "crs": str(scene.crs) if scene.crs is not None else None,
        "raster_width": int(scene.water.shape[1]),
        "raster_height": int(scene.water.shape[0]),
        "pixel_size_x": float(scene.resolution_x_m),
        "pixel_size_y": float(scene.resolution_y_m),
        "valid_pixel_count": int(scene.valid.sum()),
        "water_pixel_count": int(scene.water.sum()),
        "ocean_edges": list(scene.trusted_ocean_edges),
        "threshold": float(scene.threshold),
        "width": int(scene.water.shape[1]),
        "height": int(scene.water.shape[0]),
        "resolution_m": float(
            (scene.resolution_x_m + scene.resolution_y_m) / 2.0
        ),
        "pixel_area_m2": float(scene.pixel_area_m2),
        "valid_fraction": float(scene.valid.mean()),
        "water_fraction": float(scene.water.sum() / max(scene.valid.sum(), 1)),
        "ocean_water_fraction": float(
            scene.ocean_water.sum() / max(scene.valid.sum(), 1)
        ),
        "edge_water_fraction": edge_fraction,
        "edge_water_ratios": dict(scene.edge_water_ratios),
        "trusted_ocean_edges": tuple(scene.trusted_ocean_edges),
        "significant_island_count": int(islands["significant_island_count"]),
        "significant_island_area_km2": float(
            islands["significant_island_area_km2"]
        ),
        "significant_island_area_ratio": float(
            islands["significant_island_area_ratio"]
        ),
        "island_area_ratio": float(islands["significant_island_area_ratio"]),
        "largest_island_area_ratio": float(
            islands["largest_island_area_ratio"]
        ),
        "island_outer_spread": float(islands["island_outer_spread"]),
        "island_spread": float(islands["island_outer_spread"]),
        "island_outer_position": float(islands["island_outer_position"]),
        "island_outer_control_score": outer_control_score,
        "island_bridge_count": int(islands["island_bridge_count"]),
        "island_bridge_evidence": float(islands["island_bridge_evidence"]),
        "mainland_island_connection_score": float(
            islands["island_bridge_evidence"]
        ),
        "island_chain_boundary_dependency": float(
            islands["island_chain_boundary_dependency"]
        ),
        "island_chain_evidence": float(islands["island_chain_evidence"]),
        "island_chain_mainland_anchor_count": int(
            islands["island_chain_mainland_anchor_count"]
        ),
        "island_chain_anchor_separation": float(
            islands["island_chain_anchor_separation"]
        ),
        "island_chain_graph_coverage": float(
            islands["island_chain_graph_coverage"]
        ),
        "island_chain_max_link_ratio": float(
            islands["island_chain_max_link_ratio"]
        ),
        "island_chain_two_shore_anchored": bool(
            islands["island_chain_two_shore_anchored"]
        ),
        "shoreline_concavity": float(shoreline["shoreline_concavity"]),
        "headland_evidence": headland_evidence,
        "headland_score": headland_evidence,
        "headland_candidate_count": int(len(connectors["opening_profiles"])),
        "channel_bottleneck_score": float(
            connectors["headland_separation_evidence"]
        ),
        "narrow_connector_evidence": float(
            connectors["narrow_connector_evidence"]
        ),
        "long_narrow_connector_score": float(
            connectors["narrow_connector_evidence"]
        ),
        "narrow_passage_count": int(connectors["narrow_passage_count"]),
        "connector_width_ratio": float(connectors["connector_width_ratio"]),
        "multichannel_score": multichannel_score,
        "narrow_connector_radius_m": float(
            connectors["narrow_connector_radius_m"]
        ),
        "detached_basin_ratio": float(connectors["detached_basin_ratio"]),
        "warnings": list(warnings),
        "raw_metrics": raw_metrics,
        "diagnostics": {
            "feature_version": "geometry_router_v1",
            "adaptive_island_min_area_km2": float(
                islands["island_min_area_km2"]
            ),
            "shoreline_complexity": float(shoreline["shoreline_complexity"]),
            "mainland_concavity": float(shoreline["mainland_concavity"]),
            "headland_separation_evidence": float(
                connectors["headland_separation_evidence"]
            ),
            "opening_profiles": connectors["opening_profiles"],
            "island_bridge_records": islands["bridge_records"],
        },
    }
    return _make_scene_features(payload)


def analyze_mndwi(
    input_tif: str | Path,
    config: Mapping[str, Any] | None = None,
    *,
    threshold: float | None = None,
    threshold_offset: float = 0.0,
    bay_name: str | None = None,
) -> Any:
    """Backward-friendly alias for :func:`analyze_scene`."""

    return analyze_scene(
        input_tif,
        config,
        threshold=threshold,
        threshold_offset=threshold_offset,
        bay_name=bay_name,
    )


__all__ = [
    "RasterScene",
    "SceneFeatures",
    "analyze_mndwi",
    "analyze_scene",
    "features_to_dict",
    "load_mndwi_scene",
]
