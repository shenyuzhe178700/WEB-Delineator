"""Validate T3 handoffs, frozen-method provenance and actual completed geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, Polygon, LineString

from t3.mouth_route import MouthRouteSupport


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(run):
    package = Path(__file__).resolve().parent
    provenance = json.loads((package / "source_provenance.json").read_text(encoding="utf-8"))
    for name in ("edge_model.py", "island_model.py"):
        assert digest(package / "t3" / name) == provenance[name]["sha256"]
        assert digest(Path(provenance[name]["source"])) == provenance[name]["sha256"]
    source_checks = {}
    for name, entry in provenance.items():
        expected = entry.get("source_sha256", entry["sha256"])
        source_checks[name] = digest(Path(entry["source"])) == expected
        assert source_checks[name], "Referenced T2/E5 source changed since extraction"
    (run / "source_checks.json").write_text(json.dumps(source_checks, indent=2), encoding="utf-8")
    for name in ("segment", "banks", "run", "profile"):
        assert not hasattr(MouthRouteSupport, name), "Old whole-river bank generation remains"
    status = json.loads((run / "pipeline_status.json").read_text(encoding="utf-8"))
    for handoff in status["handoffs"]:
        case = run / "inputs" / f"case_{handoff['river_id']}"
        for name, sha in handoff["files_sha256"].items():
            assert digest(case / name) == sha, "Prepared input changed during run"
    reports = []
    for case in status["cases"]:
        folder = run / "results" / case["river_id"]
        row = dict(river_id=case["river_id"], status=case["status"], final_output_present=(folder / "river_water.shp").exists())
        assert row["final_output_present"] == (case["status"] == "completed"), "Unaccepted result exposed as final water"
        if case["status"] == "completed":
            polygon = gpd.read_file(folder / "river_water.shp").geometry.union_all()
            banks = gpd.read_file(folder / "banks.shp")
            assert len(banks) == 2 and all(g.is_simple for g in banks.geometry)
            assert banks.geometry.iloc[0].disjoint(banks.geometry.iloc[1])
            assert polygon.is_valid and polygon.geom_type == "Polygon"
            islands_path = folder / "internal_land_candidates.gpkg"
            if islands_path.exists():
                islands = gpd.read_file(islands_path)
                islands = islands[islands.boundary_verified]
                land = islands.geometry.union_all()
                assert banks.geometry.union_all().intersection(land.buffer(-1)).length < .01
                envelope = gpd.read_file(folder / "channel_envelope.gpkg").geometry.union_all()
                contained = islands[islands.geometry.map(envelope.contains)].geometry.union_all()
                assert polygon.intersection(contained).area < 1.
            upper = gpd.read_file(folder / "upper_boundary_transect.shp").to_crs(banks.crs).geometry.union_all()
            a, b = upper.coords[0], upper.coords[-1]
            vector = (b[0] - a[0], b[1] - a[1])
            extended = LineString([(a[0] - 100 * vector[0], a[1] - 100 * vector[1]),
                                   (b[0] + 100 * vector[0], b[1] + 100 * vector[1])])
            for bank in banks.geometry:
                assert Point(bank.coords[0]).distance(extended) <= 1.01
            lower = gpd.read_file(folder / "lower_boundary.shp").geometry.union_all()
            assert all(Point(bank.coords[-1]).distance(lower) < .01 for bank in banks.geometry)
            row.update(checks_passed=True, water_area_km2=polygon.area / 1e6,
                       holes=len(polygon.interiors), banks_simple_disjoint=True)
        else:
            row.update(checks_passed=True, reason=case.get("reason"),
                       note="Review/failure was not silently converted into a final extent")
        reports.append(row)
    (run / "validation.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(validate(parser.parse_args().run), indent=2, ensure_ascii=False))
