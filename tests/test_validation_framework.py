import json
from pathlib import Path
import tempfile
import unittest

import geopandas as gpd
from shapely.geometry import Polygon

from prepare_sensitivity import prepare
from validation_metrics import evaluate_manifest, score_comparison


class ValidationMetricsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.prediction = self.root / "prediction.gpkg"
        self.reference = self.root / "reference.gpkg"
        square = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
        self._write(self.prediction, square, "EPSG:32650")
        self._write(self.reference, square, "EPSG:32650")
        self.reference_metadata = {
            "independent": True,
            "source": "synthetic independent reference",
            "method": "unit-test geometry",
        }

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write(path, geometry, crs):
        gpd.GeoDataFrame({"id": [1]}, geometry=[geometry], crs=crs).to_file(
            path, driver="GPKG"
        )

    def _comparison(self, thresholds=None):
        return {
            "id": "test-polygon",
            "prediction": str(self.prediction),
            "reference": str(self.reference),
            "threshold_rationale": "Synthetic test threshold.",
            "thresholds": thresholds or {
                "iou_min": 1.0,
                "abs_area_error_pct_max": 0.0,
                "boundary_hausdorff_m_max": 0.0,
            },
        }

    def test_identical_polygons_pass_pre_registered_thresholds(self):
        result = score_comparison(self._comparison(), self.reference_metadata)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["metrics"]["iou"], 1.0)
        self.assertEqual(result["metrics"]["abs_area_error_pct"], 0.0)

    def test_metrics_can_fail_threshold_without_conflating_execution(self):
        shifted = Polygon([(10, 0), (110, 0), (110, 100), (10, 100)])
        self._write(self.prediction, shifted, "EPSG:32650")
        result = score_comparison(self._comparison({"iou_min": 0.99}), self.reference_metadata)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["metric_checks"]["iou"])

    def test_non_independent_reference_is_rejected(self):
        metadata = {**self.reference_metadata, "independent": False}
        with self.assertRaisesRegex(ValueError, "independent"):
            score_comparison(self._comparison(), metadata)

    def test_crs_mismatch_is_rejected(self):
        self._write(self.prediction, Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]), "EPSG:4326")
        with self.assertRaisesRegex(ValueError, "projected CRS"):
            score_comparison(self._comparison(), self.reference_metadata)

    def test_manifest_resolves_relative_paths_and_writes_report(self):
        manifest_path = self.root / "accuracy.json"
        manifest = {
            "schema_version": "1.1",
            "case_id": "synthetic-case",
            "reference_metadata": self.reference_metadata,
            "comparisons": [{
                "id": "test-polygon",
                "prediction": self.prediction.name,
                "reference": self.reference.name,
                "threshold_rationale": "Synthetic exact-match test.",
                "thresholds": {"iou_min": 1.0},
            }],
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        output = self.root / "out" / "results.json"
        report = evaluate_manifest(manifest_path, output)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(output.is_file())
        self.assertIn("prediction_sha256", report["comparisons"][0])

    def test_missing_threshold_is_rejected_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "numeric"):
            score_comparison(self._comparison({"iou_min": None}), self.reference_metadata)


class SensitivityPreparationTests(unittest.TestCase):
    def test_creates_planned_one_factor_at_a_time_configs_only(self):
        root = Path(__file__).resolve().parents[1]
        project = root / "configs" / "project.example.json"
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "sensitivity"
            manifest = prepare(project, output)
            self.assertEqual(manifest["execution_status"], "planned")
            self.assertTrue(all(
                row["execution_status"] == "not_run"
                for row in manifest["scenarios"]
            ))
            self.assertTrue((output / "sensitivity_plan.json").is_file())
            config = json.loads((output / "min_order_4.json").read_text(encoding="utf-8"))
            self.assertEqual(config["river_selection"]["min_order"], 4)
            self.assertEqual(config["version"], "1.1.0")

    def test_refuses_to_overwrite_existing_output_directory(self):
        root = Path(__file__).resolve().parents[1]
        project = root / "configs" / "project.example.json"
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "sensitivity"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                prepare(project, output)


if __name__ == "__main__":
    unittest.main()
