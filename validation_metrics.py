"""Compute pre-registered polygon accuracy metrics against independent references."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely import hausdorff_distance, union_all
from shapely.geometry.base import BaseGeometry

METRIC_KEYS = {
    "iou_min",
    "abs_area_error_pct_max",
    "boundary_hausdorff_m_max",
}
POLYGON_TYPES = {"Polygon", "MultiPolygon"}


def _read_polygon(path: Path, layer: str | None) -> tuple[BaseGeometry, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Vector dataset does not exist: {path}")
    frame = gpd.read_file(path, layer=layer)
    if frame.empty or frame.crs is None:
        raise ValueError(f"Dataset must contain features and a declared CRS: {path}")
    if not frame.geom_type.isin(POLYGON_TYPES).all():
        raise ValueError(f"All features must be Polygon or MultiPolygon: {path}")
    if frame.geometry.is_empty.any() or not frame.geometry.is_valid.all():
        raise ValueError(f"Empty or invalid geometry found; repair and document it upstream: {path}")
    crs = frame.crs
    if not crs.is_projected:
        raise ValueError(f"Accuracy metrics require a projected CRS: {path}")
    axes = crs.axis_info
    if not axes or any(abs(axis.unit_conversion_factor - 1.0) > 1e-9 for axis in axes[:2]):
        raise ValueError(f"Projected CRS axes must use metres: {path}")
    return union_all(frame.geometry.array), crs


def _dataset_hashes(path: Path) -> dict[str, str]:
    files = sorted(path.parent.glob(f"{path.stem}.*")) if path.suffix.lower() == ".shp" else [path]
    hashes = {}
    for item in files:
        if not item.is_file():
            continue
        digest = hashlib.sha256()
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[item.name] = digest.hexdigest()
    return hashes


def score_comparison(comparison: dict[str, Any], reference_metadata: dict[str, Any]) -> dict[str, Any]:
    if reference_metadata.get("independent") is not True:
        raise ValueError("Reference data must be explicitly declared independent.")
    if not reference_metadata.get("source") or not reference_metadata.get("method"):
        raise ValueError("Reference metadata must include source and method.")

    thresholds = comparison.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise ValueError(f"{comparison.get('id', '<unnamed>')}: pre-register at least one threshold.")
    if not comparison.get("threshold_rationale"):
        raise ValueError(f"{comparison.get('id', '<unnamed>')}: record the pre-registered threshold rationale.")
    unknown = set(thresholds) - METRIC_KEYS
    if unknown:
        raise ValueError(f"Unsupported threshold(s): {', '.join(sorted(unknown))}")
    for key, value in thresholds.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Threshold {key} must be a numeric value.")
        if value < 0 or (key == "iou_min" and value > 1):
            raise ValueError(f"Threshold {key} is outside its valid range.")

    prediction_path = Path(comparison["prediction"])
    reference_path = Path(comparison["reference"])
    prediction, prediction_crs = _read_polygon(prediction_path, comparison.get("prediction_layer"))
    reference, reference_crs = _read_polygon(reference_path, comparison.get("reference_layer"))
    if prediction_crs != reference_crs:
        raise ValueError(f"CRS mismatch in comparison {comparison.get('id')}; reproject explicitly first.")
    reference_area = float(reference.area)
    if reference_area <= 0:
        raise ValueError("Reference geometry has zero area.")

    intersection_area = float(prediction.intersection(reference).area)
    union_area = float(prediction.union(reference).area)
    prediction_area = float(prediction.area)
    area_error_pct = abs(prediction_area - reference_area) / reference_area * 100.0
    unit_to_metre = prediction_crs.axis_info[0].unit_conversion_factor
    boundary_distance_m = float(
        hausdorff_distance(prediction.boundary, reference.boundary, densify=0.1) * unit_to_metre
    )
    metrics = {
        "iou": intersection_area / union_area if union_area else 1.0,
        "abs_area_error_pct": area_error_pct,
        "boundary_hausdorff_m": boundary_distance_m,
        "prediction_area_m2": prediction_area,
        "reference_area_m2": reference_area,
    }

    passed = {}
    for key, threshold in thresholds.items():
        metric = key.removesuffix("_min").removesuffix("_max")
        observed = metrics[metric]
        passed[metric] = observed >= threshold if key.endswith("_min") else observed <= threshold
    return {
        "id": comparison["id"],
        "status": "passed" if all(passed.values()) else "failed",
        "metrics": metrics,
        "thresholds": thresholds,
        "metric_checks": passed,
        "prediction": str(prediction_path),
        "reference": str(reference_path),
        "reference_source": reference_metadata["source"],
        "reference_method": reference_metadata["method"],
        "threshold_rationale": comparison["threshold_rationale"],
        "crs": prediction_crs.to_string(),
        "prediction_sha256": _dataset_hashes(prediction_path),
        "reference_sha256": _dataset_hashes(reference_path),
    }


def evaluate_manifest(manifest_path: Path, output_path: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.1":
        raise ValueError("manifest schema_version must be '1.1'.")
    reference_metadata = manifest.get("reference_metadata", {})
    comparisons = manifest.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        raise ValueError("Manifest must contain at least one comparison.")
    resolved_comparisons = []
    for item in comparisons:
        current = dict(item)
        for key in ("prediction", "reference"):
            path = Path(current[key])
            if not path.is_absolute():
                current[key] = str((manifest_path.parent / path).resolve())
        resolved_comparisons.append(current)
    results = [score_comparison(item, reference_metadata) for item in resolved_comparisons]
    report = {
        "schema_version": "1.1",
        "case_id": manifest.get("case_id"),
        "status": "passed" if all(item["status"] == "passed" for item in results) else "failed",
        "external_accuracy": "evaluated",
        "reference_metadata": reference_metadata,
        "comparisons": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = evaluate_manifest(args.manifest, args.output)
    print(json.dumps({"status": report["status"], "output": str(args.output)}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
