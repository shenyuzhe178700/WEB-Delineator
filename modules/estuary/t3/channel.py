"""Fresh inputs -> retained mouth/route support -> E5 islands -> E5 outer banks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from scipy import ndimage
from skimage.segmentation import watershed
from shapely import intersects_xy
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union

from .mouth_route import MouthRouteSupport, load_contract, probability, point_tangent, local_cut
from .island_model import extract_islands, island_role, outer_bank_signal, subtract_internal_land, two_passages
from .edge_model import edge_candidates, region_scores
from .e5_context import sample, spatial_evidence, link_evidence, vector, candidate_lines
from .bank_search import topology_path


def proposal_water(src, water, axis, snap):
    """Water proposal for island seeds only; it never constrains the final banks."""
    guide = rasterize([(axis, 1)], out_shape=water.shape, transform=src.transform,
                      all_touched=True).astype(bool)
    clearance = ndimage.distance_transform_edt(water) * abs(src.transform.a)
    support = clearance[guide & water]
    radius = float(np.clip(np.quantile(support, .25) * .2, 15, 40)) if support.size else 15.
    cores, _ = ndimage.label(water & (clearance >= radius), np.ones((3, 3), bool))
    seed_neighborhood = ndimage.binary_dilation(guide, iterations=2)
    target_cores = np.unique(cores[seed_neighborhood & water])
    markers = np.zeros(water.shape, dtype="int32")
    markers[(cores > 0) & ~np.isin(cores, target_cores)] = 2
    markers[(cores > 0) & np.isin(cores, target_cores)] = 1
    markers[guide & water] = 1
    ownership = watershed(-clearance, markers=markers, mask=water, connectivity=np.ones((3, 3), bool))
    mask = water & (ownership == 1)
    polygons = [shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask, transform=src.transform) if v == 1]
    if not polygons:
        raise ValueError("No water observations support the mainstem proposal")
    return unary_union(polygons)


def gate_tangent(gate, direction):
    vector = np.asarray(gate.coords[-1]) - gate.coords[0]
    tangent = np.array([vector[1], -vector[0]])
    tangent /= max(np.linalg.norm(tangent), 1e-9)
    return tangent if tangent @ direction >= 0 else -tangent


def bank_stations(src, index, valid, axis, upper, lower, islands, config):
    land = unary_union([i["geometry"] for i in islands if i["boundary_verified"]])
    distances = np.arange(0, config["search_m"] + config["sample_step_m"], config["sample_step_m"])
    chains = np.r_[np.arange(0, axis.length, config["station_step_m"]), axis.length]
    stations, geoms, rows = [], [], []
    for chain in chains:
        point = np.asarray(axis.interpolate(float(chain)).coords[0])
        a = np.asarray(axis.interpolate(max(0, chain - 200)).coords[0])
        b = np.asarray(axis.interpolate(min(axis.length, chain + 200)).coords[0])
        tangent = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        if chain == 0 or chain == axis.length:
            tangent = gate_tangent(upper if chain == 0 else lower, tangent)
        normal = np.array([-tangent[1], tangent[0]])
        core_xy = point + np.arange(-20, 21, 10)[:, None] * normal
        core, core_valid = sample(src, index, valid, core_xy)
        core_valid &= ~intersects_xy(land, core_xy[:, 0], core_xy[:, 1])
        reference = float(np.median(core[core_valid])) if core_valid.any() else None
        station = dict(chain_m=float(chain), center=point.tolist(), reference=reference)
        for side, sign in (("left", 1), ("right", -1)):
            xy = point + sign * distances[:, None] * normal
            raw, good = sample(src, index, valid, xy)
            signal, signal_good, _ = outer_bank_signal(raw, good, xy, land)
            candidates = edge_candidates(signal, signal_good, reference, config["sample_step_m"], config["candidate_count"]) if reference is not None else []
            invalid = np.flatnonzero(~good)
            stop = int(invalid[0]) if invalid.size else len(raw)
            scale = max(.04, .2 * float(np.quantile(raw[:stop], .9) - np.quantile(raw[:stop], .1))) if stop else .04
            outer = []
            for candidate in candidates:
                candidate["xy"] = xy[candidate["index"]].tolist()
                if island_role(candidate["xy"], islands) is not None:
                    continue
                candidate.update(spatial_evidence(src, index, valid, candidate, tangent, sign * normal, reference, scale))
                candidate.update(shore_role="outer_bank_candidate", used_for_outer_bank=True)
                outer.append(candidate)
            region_scores(outer)
            for candidate in outer:
                geoms.append(Point(candidate["xy"]))
                rows.append({"chain_m": float(chain), "side": side,
                             **{k: v for k, v in candidate.items() if k not in ("xy", "index")}})
            station[side] = outer
        if stations and reference is not None and stations[-1]["reference"] is not None:
            station["links"] = {side: link_evidence(src, index, valid.astype("float32"), stations[-1], station, side, land)
                                for side in ("left", "right")}
        stations.append(station)
    return stations, geoms, rows, land


class ChannelT3:
    def __init__(self, config):
        self.config = config
        self.support = MouthRouteSupport(config)

    @staticmethod
    def output_vector(path, geometries, roles, crs, river_id, status):
        if not geometries:
            return
        driver = "ESRI Shapefile" if path.suffix.lower() == ".shp" else "GPKG"
        gpd.GeoDataFrame([{"river_id": river_id, "version": "A3B2T3", "status": status, "role": role}
                          for role in roles], geometry=geometries, crs=crs).to_file(path, driver=driver, encoding="UTF-8")

    def run(self, root, river_id, output):
        folder = output / river_id
        folder.mkdir(parents=True, exist_ok=False)
        image = root / f"case_{river_id}" / "imagery/sentinel2_mndwi_10m.tif"
        record = dict(version="A3B2T3", river_id=river_id, status="running",
                      final_bank_method="E5_island_boundary_first", legacy_whole_bank_calls=0,
                      outputs=str(folder))

        def save():
            (folder / "result.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

        save()
        with rasterio.open(image) as src:
            mainstem, anchor, roi, upper, inputs = load_contract(root, river_id, src.crs)
            data = src.read(1, masked=True).astype("float32")
            index = data.filled(np.nan)
            valid = ~np.ma.getmaskarray(data) & np.isfinite(index)
            valid &= rasterize([(roi, 1)], out_shape=valid.shape, transform=src.transform).astype(bool)
            prob, rough_water, threshold = probability(index, valid)
            best, candidates, baseline, window = self.support.mouth_candidates(src, mainstem, valid, rough_water)
            (folder / "mouth_candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")
            if best is None:
                record.update(status="requires_review", reason="No locally supported mouth candidate")
                save()
                return record
            lower_prior = LineString([best["left_xy"], best["right_xy"]])
            axis, _ = self.support.route(src, mainstem, best["chain_m"], valid, rough_water, prob)
            proposal = proposal_water(src, rough_water, axis, self.config["maximum_route_snap_m"])
            # A coastal peninsula crossing an end cap is an outer shore, not an island.
            proposal = local_cut(proposal, upper, axis.interpolate(min(25, axis.length / 2)), 400)
            proposal = local_cut(proposal, lower_prior, axis.interpolate(max(0, axis.length - 25)),
                                 max(200, best["width_m"] * 1.5))
            vector(folder / "initial_water_proposal.gpkg", [proposal], [{"role": "island_seeds_only_not_final_water"}], src.crs)
            print(f"{river_id}: extracting island boundaries before bank search", flush=True)
            islands = extract_islands(src, index, valid, proposal)
            branches, branch_rows = [], []
            for island in islands:
                paths = two_passages(src, valid, proposal, axis, island["geometry"]) if island["boundary_verified"] else []
                island["two_passages_verified"] = len(paths) == 2
                for side, path in paths:
                    branches.append(path)
                    branch_rows.append(dict(island_id=island["island_id"], role=side, status="diagnostic_only"))
            vector(folder / "internal_land_candidates.gpkg", [i["geometry"] for i in islands],
                   [{k: v for k, v in i.items() if k != "geometry"} for i in islands], src.crs)
            verified = [i for i in islands if i["boundary_verified"]]
            self.output_vector(folder / "island_shores.gpkg", [i["geometry"].boundary for i in verified],
                               ["internal_land_shore"] * len(verified), src.crs, river_id, "diagnostic")
            vector(folder / "island_passages.gpkg", branches, branch_rows, src.crs)
            print(f"{river_id}: E5 outer-bank evidence", flush=True)
            e5 = self.config["e5"]
            stations, candidate_geoms, candidate_rows, land = bank_stations(src, index, valid, axis, upper, lower_prior, islands, e5)
            vector(folder / "edge_candidates.gpkg", candidate_geoms, candidate_rows, src.crs)
            serial = [{**{k: v for k, v in s.items() if k != "links"},
                       "links": {side: [[float(v) if np.isfinite(v) else None for v in row] for row in costs]
                                 for side, costs in s.get("links", {}).items()}} for s in stations]
            (folder / "bank_stations.json").write_text(json.dumps(serial), encoding="utf-8")
            print(f"{river_id}: joint candidate selection and topology checks", flush=True)
            selected, spans, topology = topology_path(stations, e5["continuity_weights"][0],
                                                     e5["station_step_m"], e5["topology_search_limit"])
            lines = candidate_lines(selected, spans)
            self.output_vector(folder / "experimental_banks.gpkg", [line for _, line in lines],
                               [side for side, _ in lines], src.crs, river_id, "requires_validation")
            self.output_vector(folder / "axis.shp", [axis], ["river_axis"], src.crs, river_id, "diagnostic")
            self.output_vector(folder / "lower_candidate.shp", [lower_prior], ["mouth_prior_section"], src.crs, river_id, "candidate")
            (folder / "bank_selection.json").write_text(json.dumps(dict(
                selected=selected, spans=spans, topology=topology), indent=2), encoding="utf-8")
            record.update(inputs={**{k: str(p) for k, p in inputs.items()}, "image": str(image)},
                          config=self.config, proposal_threshold=threshold,
                          proposal_semantics="Only island seeds and retained mouth/route support, never final river banks",
                          mouth_candidate=best, mouth_baseline_width_m=baseline, mouth_search_window_m=window,
                          axis_length_km=axis.length / 1000, axis_start_offset_m=anchor.distance(Point(axis.coords[0])),
                          island_proposals=len(islands), extracted_island_groups=len(verified),
                          stations=len(stations), missing_stations=sum(s is None for s in selected), topology=topology)
            polygon = None
            if topology["topology_valid"]:
                envelope = Polygon([s["left"]["xy"] for s in selected] + [s["right"]["xy"] for s in selected[::-1]])
                polygon = subtract_internal_land(envelope, islands)
                crossing = sum(line.intersection(land.buffer(-1)).length for _, line in lines)
                supported_mask = rasterize([(polygon, 1)], out_shape=valid.shape, transform=src.transform).astype(bool)
                unknown_fraction = float((supported_mask & ~valid).sum() / max(supported_mask.sum(), 1))
                route_coverage = axis.intersection(polygon.buffer(abs(src.transform.a))).length / axis.length
                if crossing > .01 or unknown_fraction > 0 or route_coverage < .99:
                    record.update(reason="Final geometry fails land/observation/axis coverage checks",
                                  bank_crossing_land_m=crossing, unknown_water_fraction=unknown_fraction,
                                  route_covered_fraction=route_coverage)
                    polygon = None
                else:
                    final_lower = LineString([selected[-1]["left"]["xy"], selected[-1]["right"]["xy"]])
                    for name, geoms, roles in (("river_water.shp", [polygon], ["river_water"]),
                                               ("banks.shp", [line for _, line in lines], [s for s, _ in lines]),
                                               ("lower_boundary.shp", [final_lower], ["E5_section_at_supported_mouth_chain"]),
                                               ("channel_envelope.gpkg", [envelope], ["outer_bank_envelope"])):
                        self.output_vector(folder / name, geoms, roles, src.crs, river_id, "completed")
                    with rasterio.open(folder / "water_evidence.tif", "w", driver="GTiff", width=src.width, height=src.height,
                                       count=1, crs=src.crs, transform=src.transform, dtype="uint8", nodata=255, compress="deflate") as dst:
                        evidence = np.where(valid, 0, 255).astype("uint8")
                        evidence[supported_mask & rough_water] = 1
                        evidence[supported_mask & ~rough_water & valid] = 2
                        dst.write(evidence, 1)
                    record.update(status="completed", water_area_km2=polygon.area / 1e6,
                                  route_covered_fraction=route_coverage, unknown_water_fraction=unknown_fraction,
                                  bank_crossing_land_m=crossing, banks_simple_disjoint=True,
                                  water_holes=len(polygon.interiors) if polygon.geom_type == "Polygon" else None)
            if polygon is None:
                record["status"] = "requires_review"
                record.setdefault("reason", topology.get("reason") or "E5 final geometry is unavailable")
            record["limitations"] = [
                "Island seeds originate from a fresh index-based proposal, not complete independent island discovery",
                "A single index composite does not identify land classes or independently verify water at every tidal stage",
                "Mouth expansion profile retains T2 local support; final outer banks are E5 only",
                "Evidence value 2 denotes E5 envelope pixels not supported by the rough water proposal, not observed water certainty",
                "Topology search is bounded; unresolved geometry is reported without repair or T2 fallback"]
            record["code_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
            self.preview(folder / "preview.png", src, index, valid, axis, upper, lower_prior, lines, verified, polygon, river_id, record["status"])
            record["preview"] = str(folder / "preview.png")
            save()
            return record

    @staticmethod
    def preview(path, src, index, valid, axis, upper, lower, lines, islands, polygon, river_id, status):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 13), constrained_layout=True)
        extent = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
        lo, hi = np.quantile(index[valid], [.02, .98])
        ax.imshow(np.ma.masked_where(~valid, index), extent=extent, cmap="gray", vmin=lo, vmax=hi)
        if polygon is not None:
            gpd.GeoSeries([polygon]).plot(ax=ax, color="#63cfa8", alpha=.3)
        if lines:
            gpd.GeoSeries([line for _, line in lines]).plot(ax=ax, color="#c03268", linewidth=.85)
        if islands:
            gpd.GeoSeries([i["geometry"].boundary for i in islands]).plot(ax=ax, color="#e6bf23", linewidth=1.1)
        gpd.GeoSeries([axis]).plot(ax=ax, color="#287ebc", linewidth=.6)
        gpd.GeoSeries([upper, lower]).plot(ax=ax, color="#a951ca", linewidth=1.2)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"{river_id} | A3B2T3 | {status}\nMagenta: E5 outer banks | Gold: internal land shores", fontsize=11)
        fig.savefig(path, dpi=180, facecolor="white")
        plt.close(fig)
