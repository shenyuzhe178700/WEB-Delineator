"""Prepare one-factor-at-a-time project configurations without running analyses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from configuration import project_config

SCENARIOS = (
    ("min_order", ("river_selection", "min_order"), [4, 5]),
    ("mouth_proximity_m", ("river_selection", "mouth_proximity_m"), [1000, 4000]),
    ("tolerance_m", ("spatial", "tolerance_m"), [50, 200]),
    ("max_gap_km2", ("spatial", "max_gap_km2"), [2.5, 10]),
)


def _set_nested(config: dict[str, Any], keys: tuple[str, str], value: Any) -> None:
    section, key = keys
    config.setdefault(section, {})[key] = value


def prepare(project_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    baseline = project_config(project_path)
    baseline["version"] = "1.1.0"
    output_dir.mkdir(parents=True)

    entries = [{
        "scenario_id": "baseline",
        "changed_parameter": None,
        "baseline_value": None,
        "value": None,
        "execution_status": "not_run",
        "external_accuracy": "not_evaluated",
    }]
    configurations = [("baseline", baseline)]
    for parameter, keys, values in SCENARIOS:
        section, key = keys
        base_value = baseline.get(section, {}).get(key)
        if base_value is None:
            defaults = {
                ("river_selection", "min_order"): 3,
                ("river_selection", "mouth_proximity_m"): 2000,
                ("spatial", "tolerance_m"): 100,
                ("spatial", "max_gap_km2"): 5,
            }
            base_value = defaults[keys]
            _set_nested(baseline, keys, base_value)
        for value in values:
            if value == base_value:
                continue
            if parameter == "min_order" and value < 3:
                raise ValueError("Candidate Strahler threshold cannot be below 3.")
            if parameter != "min_order" and value <= 0:
                raise ValueError(f"Sensitivity values for {parameter} must be positive.")
            scenario_id = f"{parameter}_{str(value).replace('.', 'p')}"
            scenario_config = json.loads(json.dumps(baseline))
            _set_nested(scenario_config, keys, value)
            scenario_config["version"] = "1.1.0"
            configurations.append((scenario_id, scenario_config))
            entries.append({
                "scenario_id": scenario_id,
                "changed_parameter": f"{section}.{key}",
                "baseline_value": base_value,
                "value": value,
                "execution_status": "not_run",
                "external_accuracy": "not_evaluated",
            })

    for scenario_id, config in configurations:
        (output_dir / f"{scenario_id}.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    manifest = {
        "schema_version": "1.1",
        "design": "one-factor-at-a-time",
        "source_project": str(project_path.resolve()),
        "execution_status": "planned",
        "scenarios": entries,
        "interpretation": "Configurations only; no workflow or scientific analysis was executed.",
    }
    (output_dir / "sensitivity_plan.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = prepare(args.project, args.output)
    print(json.dumps({
        "status": manifest["execution_status"],
        "scenarios": len(manifest["scenarios"]),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
