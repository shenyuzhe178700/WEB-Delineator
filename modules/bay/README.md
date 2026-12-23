# Bay delineation

This module maps the water extent of a bay and closes its seaward boundary. It accepts a composite raster, a multitemporal image stack with tidal observations, or a geographic extent for online retrieval.

From the repository root, run `python modules/bay/scripts/run_workflow.py --help` for the standalone options. For a linked run, use `python toolbox.py workflow` with the [project configuration](../../configs/project.example.json).

The [pipeline](src/bay_boundary/pipeline.py) analyzes the input, selects a solver, checks the resulting geometry and writes spatial layers. The [solver notes](src/bay_boundary/solvers/vendor/README.md) record the source hashes. Inspect the water polygon and closure line before using them for watershed tracing.

See the [main guide](../../README.md) for environments, project inputs and workflow controls.
