# WEB-Delineator

**Version 1.1.0** · Python · Windows desktop and command line

WEB-Delineator maps a bay, its contributing watershed and the estuaries of selected inflowing rivers. It links these features by identifier and can build a separate, non-overlapping partition for spatial aggregation.

[3.1 Architecture](#31-web-delineator-architecture) · [3.2 Inputs and parameters](#32-input-data-and-parameter-settings) · [3.3 Workflow and outputs](#33-workflow-and-outputs)

## 3.1 WEB-Delineator architecture

The [desktop application](gui.py) and [command line](toolbox.py) share the same [workflow](workflow.py). Each stage reads its inputs from the project configuration or the preceding stage. Use the commands below from the repository root in PowerShell. Desktop controls, some messages and some generated filenames are in Chinese.

| Stage | Code | What passes to the next stage |
| --- | --- | --- |
| Bay delineation | [Adapter](bay.py) · [Bay module](modules/bay/) | The water polygon defines the receiving area for upstream tracing. |
| Watershed delineation | [Adapter](catchment.py) · [Steps 2–11](modules/catchment/) | The contributing units and retained river network provide the basis for channel screening. |
| Candidate river screening | [Catalogue and selection](rivers.py) | Each confirmed river has an ID, a main channel and a mouth reference. |
| Estuary delineation | [Adapter](estuary.py) · [Upper boundary](modules/estuary/upper/) · [Water extent](modules/estuary/t3/) | The per-river outputs include boundary lines, banks and water polygons. |
| Spatial linkage | [Stage](spatial_stage.py) · [Object matching](spatial.py) · [Partition](vendor/three_layer_continuity.py) | Relationship records preserve object IDs. A separate partition supports area summaries. |

### Try the planner without data

With Python 3.11, run the following commands in a fresh checkout. The planner uses a placeholder image path. It writes the proposed stages without opening an image, signing in to a service or running GIS operations.

```powershell
python toolbox.py --help
python toolbox.py workflow --project configs/plan.example.json --output runs/preview
Get-Content runs/preview/plan.json
```

Look for `"status": "planned"` and `"executed": false`. Use a new output directory each time. For actual processing, start with the full project template in Section 3.2.

### Set up the environments

Install the local GIS dependencies in a dedicated Python environment. The desktop application also requires Tkinter. Run the tests from this environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

| Processing route | Environment |
| --- | --- |
| Bay, river catalogue, prepared estuary inputs and spatial linkage | Use the local environment above. Set the corresponding interpreter paths in `environments`. |
| Watershed | Set `arcgis_python` to an ArcGIS Pro Python executable with ArcPy and the required GIS licenses. Keep this environment separate. |
| Online bay imagery | Run `python -m pip install -r modules/bay/requirements-download.txt` in the bay environment. Configure Earth Engine access and the chosen transfer method. |
| Online upper estuary boundary | Run `python -m pip install -r modules/estuary/requirements.txt` in the upper-boundary environment. Configure Earth Engine, PyFES and external FES model files. |

## 3.2 Input data and parameter settings

Copy the templates once. Keep the copies in `configs/` so their relative paths still resolve. The project copy points to the local watershed and upper-boundary copies after the edits described below.

```powershell
Copy-Item configs/project.example.json configs/project.json
Copy-Item configs/catchment.example.json configs/catchment.json
Copy-Item configs/upper.example.json configs/upper.json
```

In `project.json`, change `catchment_config` to `"catchment.json"` and `estuary.upper_config` to `"upper.json"`. Set the same `bay_name` in the project and catchment files. Relative paths resolve from the JSON file that declares them. Forward slashes work in Windows JSON paths.

| Configuration | What to set |
| --- | --- |
| [Project](configs/project.example.json) | Leave `modules` pointing to the bundled code. Set `bay_python`, `arcgis_python`, `estuary_python` and, for online processing, `upper_python`. The catalogue and spatial stages can share the active interpreter. |
| [Watershed](configs/catchment.example.json) | Supply HydroBASINS level 12, HydroRIVERS, a reference coastline, a reference river network and a DEM covering the required drainage area. Preserve network identifiers and topology fields. Leave `water_polygon` empty for the linked workflow. Supply it for a standalone watershed run. |
| [Upper boundary](configs/upper.example.json) | Set the imagery period, segmentation, minimum observation counts and coverage gates. The example uses 70%, 80% and 90% coverage gates. |
| [Estuary extent](modules/estuary/config/a3b2t3.json) | The project field `estuary.config` selects the downstream settings. Copy the file to a local configuration before tuning it and update the path. |

### Select one input route per module

**Bay.** For an existing composite, set `bay.input` to a georeferenced MNDWI GeoTIFF, for example `"../data/composite.tif"`. For multitemporal imagery, use `bay.scene` with a time table and a tide source. For online imagery, use `bay.bbox` in west, south, east, north order or `bay.polygon` with longitude–latitude pairs. Set `bay.start`, `bay.end` and `gee.project_id`. Choose one tidal reference, such as a tide table or `bay.tide_source` set to `"fes"` with `resources.fes_yaml`. Clear unused source fields. The linked workflow processes one bay at a time.

**Estuary.** Set `estuary.mode` to one of the following values.

| Mode | Required inputs |
| --- | --- |
| `online` | Confirmed channels and mouths, an authorized Earth Engine project and a local FES YAML file with its model grids. Set `resources.dams` to the dam layer when `dams_enabled` is true. |
| `upper_run` | Set `estuary.upper_run` to a completed upper-boundary run for one selected river. |
| `case_root` | Set `estuary.case_root` to a directory of prepared `case_<river_id>` folders. Each needs `tidal_mainstem.shp`, `upper_boundary_point.shp`, `upper_boundary_transect.shp`, `tidal_roi.shp` and `imagery/sentinel2_mndwi_10m.tif`. Include the Shapefile sidecars. |

**Screening and linkage.** The example screens channels by their maximum Strahler order (`ORD_STRA`, minimum 3) and uses a 2,000 m mouth proximity setting. The optional spatial stage uses `tolerance_m` for matching and `max_gap_km2` for infilling. The example values are 100 m and 5 km². Check these values against the scale of the study area.

Keep datasets, project identifiers, private configuration files, authentication material and run directories outside version control. The repository contains source code and configuration templates only.

## 3.3 Workflow and outputs

### Check the project and start a run

Launch the desktop application with `python toolbox.py gui`, or use the commands below. The inventory lists configured inputs. The runtime check tests imports in the selected interpreters. Confirm service permissions, model coverage and ArcGIS tool licenses separately.

```powershell
python toolbox.py inventory --project configs/project.json --output runs/inventory01
python toolbox.py check --project configs/project.json --runtime --output runs/check01.json
python toolbox.py workflow --project configs/project.json --output runs/plan01
python toolbox.py workflow --project configs/project.json --output runs/run01 --execute
```

Resolve missing inputs and failed checks before execution. Use `python toolbox.py bay --help` or replace `bay` with `catchment`, `rivers`, `estuary` or `spatial` for a single stage.

### Confirm rivers and resume

1. Read `runs/run01/status.json`. When the status is `awaiting_selection`, open the HTML file named by `selection_page`.
2. Compare each candidate with its spatial preview. Select target rivers, confirm each mouth reference and export `selection.csv`. Save it in `runs/` for the command below.
3. Resume the same run. The workflow checks the saved configuration, inputs and completed stages before processing each selected river.

```powershell
python toolbox.py workflow --project configs/project.json --output runs/run01 --execute --resume --selection-csv runs/selection.csv
```

If no river meets the threshold, the workflow skips estuary extraction. With `workflow.review_policy` set to `"pause"`, an `awaiting_review` status requires inspection of the flagged stage. To accept its output, resume with `--accept-review bay` or `--accept-review catchment`. The example policy `"continue"` preserves review flags. Start a new run directory after changing inputs, settings or previously confirmed selections.

### Inspect the results

| Location within the run | What to inspect |
| --- | --- |
| `plan.json` and `status.json` | Stage order, execution state, review flags and paths to the active attempts. |
| `bay/result/` | The reference shoreline, bay-mouth closure and bay water polygon. |
| `catchment/` | Contributing watersheds, coastal drainage units and retained river network. |
| `catalogue/` and `selected_rivers.json` | Candidate IDs, previews, selection records and mouth references. |
| `estuary_attempt_*/` | Per-river summaries and layers including `estuary_extent.shp`, `river_water.shp`, `banks.shp`, `upper_boundary_transect.shp` and `lower_boundary.shp`. |
| `spatial_attempt_*/` | `relationships.csv`, `original_objects.gpkg` and the derived partition when available. |

Use the paths recorded in the run status after retries. Inspect flagged geometries before spatial aggregation. Internal checks cover execution and geometry. Independent accuracy assessment requires reference data.

The optional [validation utility](validation_metrics.py) compares polygons against reference data. The [sensitivity utility](prepare_sensitivity.py) writes configurations for one-factor-at-a-time experiments. Run either script with `--help` for its arguments.

## License

WEB-Delineator is released under the [MIT License](LICENSE).

Copyright (c) 2026 Yuzhe Shen.

External datasets, model files and third-party software are subject to their own license terms.
