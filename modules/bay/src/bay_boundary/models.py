"""Public data contracts used by the bay-boundary pipeline.

The solvers in this project originate from independent research scripts.  This
module deliberately keeps their public result contract small, stable and JSON
serialisable so that routing and QA do not have to depend on solver internals.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "1.0"


def _json_ready(value: Any) -> Any:
    """Convert common scientific-Python values to JSON-compatible objects."""
    if is_dataclass(value):
        return _json_ready(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _json_ready(tolist())
        except (TypeError, ValueError):
            pass
    # NumPy scalars expose ``item``; avoid importing NumPy in the contract layer.
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_ready(item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


class JsonModelMixin:
    """Shared helpers for writing durable, UTF-8 JSON manifests."""

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(asdict(self))

    # ``as_dict`` is kept as a convenient alias for callers that use that name.
    as_dict = to_dict

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=indent,
            allow_nan=False,
        )

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return target


@dataclass(slots=True)
class SceneFeatures(JsonModelMixin):
    """Cheap scene-level evidence used by the automatic router."""

    schema_version: str = SCHEMA_VERSION
    bay_name: str = ""
    input_tif: str = ""
    crs: str | None = None
    raster_width: int | None = None
    raster_height: int | None = None
    pixel_size_x: float | None = None
    pixel_size_y: float | None = None
    valid_pixel_count: int = 0
    water_pixel_count: int = 0
    water_fraction: float | None = None
    ocean_edges: list[str] = field(default_factory=list)
    edge_water_ratios: dict[str, float] = field(default_factory=dict)
    significant_island_count: int = 0
    island_area_ratio: float = 0.0
    largest_island_area_ratio: float = 0.0
    island_spread: float = 0.0
    island_outer_control_score: float = 0.0
    mainland_island_connection_score: float = 0.0
    island_chain_mainland_anchor_count: int = 0
    island_chain_anchor_separation: float = 0.0
    island_chain_graph_coverage: float = 0.0
    island_chain_max_link_ratio: float = 1.0
    island_chain_two_shore_anchored: bool = False
    headland_score: float = 0.0
    headland_candidate_count: int = 0
    channel_bottleneck_score: float = 0.0
    long_narrow_connector_score: float = 0.0
    multichannel_score: float = 0.0
    narrow_passage_count: int = 0
    connector_width_ratio: float = 0.0
    warnings: list[str] = field(default_factory=list)
    raw_metrics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "SceneFeatures":
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in allowed})


@dataclass(slots=True)
class RouteDecision(JsonModelMixin):
    """Router decision before any production solver is executed."""

    schema_version: str = SCHEMA_VERSION
    detected_bay_type: str = "uncertain"
    selected_algorithm: str = "dual"
    route_confidence: float = 0.0
    route_reasons: list[str] = field(default_factory=list)
    candidate_scores: dict[str, float] = field(default_factory=dict)
    run_dual: bool = True
    deferred: bool = False
    warnings: list[str] = field(default_factory=list)
    router_version: str = "legacy"
    proposed_solver: str = ""
    review_required: bool = False
    confidence_label: str = ""

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "RouteDecision":
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in allowed})


@dataclass(slots=True)
class ExtractionResult(JsonModelMixin):
    """Normalised output shared by every feature-family solver."""

    schema_version: str = SCHEMA_VERSION
    bay_name: str = ""
    input_tif: str = ""
    detected_bay_type: str = "unknown"
    selected_algorithm: str = ""
    route_confidence: float = 0.0
    route_reasons: list[str] = field(default_factory=list)
    candidate_scores: dict[str, float] = field(default_factory=dict)

    status: str = "FAILED"
    solver_status: str = ""
    qa_passed: bool | None = None
    qa_score: float | None = None
    quality_grade: str | None = None
    quality_score: float | None = None
    method: str | None = None

    output_dir: str | None = None
    boundary_path: str | None = None
    water_polygon_path: str | None = None
    mouth_line_path: str | None = None
    control_line_path: str | None = None
    preview_path: str | None = None
    artifacts: dict[str, str] = field(default_factory=dict)

    area_km2: float | None = None
    boundary_length_km: float | None = None
    mouth_length_km: float | None = None
    coastline_length_km: float | None = None
    mouth_headland_points: list[dict[str, Any]] = field(default_factory=list)
    mouth_headland_point_count: int = 0
    basic_statistics_path: str | None = None
    mouth_water_ratio: float | None = None
    water_fraction: float | None = None
    land_overlap_ratio: float | None = None
    core_coverage: float | None = None
    edge_touch_ratio: float | None = None
    island_count: int | None = None
    auxiliary_channel_count: int = 0
    control_segment_count: int = 0

    geometry_valid: bool | None = None
    closed_boundary: bool | None = None
    fallback_used: bool = False
    runtime_s: float | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    raw_metrics: dict[str, Any] = field(default_factory=dict)
    raw_result: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ExtractionResult":
        """Build a result while retaining unknown future metrics."""
        allowed = {item.name for item in fields(cls)}
        known = {key: value for key, value in values.items() if key in allowed}
        unknown = {key: value for key, value in values.items() if key not in allowed}
        if unknown:
            metrics = dict(known.get("raw_metrics") or {})
            metrics.update(unknown)
            known["raw_metrics"] = metrics
        return cls(**known)
