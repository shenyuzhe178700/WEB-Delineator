from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import linemerge, split, substring, unary_union
from skimage.filters import threshold_otsu
from skimage.graph import route_through_array
from skimage.segmentation import watershed

def read_geometry(path, crs):
    frame = gpd.read_file(path)
    if frame.empty or frame.crs is None:
        raise ValueError(f'Empty geometry or missing CRS: {path}')
    return frame.to_crs(crs).geometry.union_all()

def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-09)

def point_tangent(line, chain, reach=100.0):
    if chain > line.length:
        end = np.asarray(line.coords[-1])
        tangent = unit(end - np.asarray(line.interpolate(max(0, line.length - 300)).coords[0]))
        return (end + tangent * (chain - line.length), tangent)
    point = np.asarray(line.interpolate(max(0, chain)).coords[0])
    before = np.asarray(line.interpolate(max(0, chain - reach)).coords[0])
    after = np.asarray(line.interpolate(min(line.length, chain + reach)).coords[0])
    return (point, unit(after - before))

def local_cut(geometry, gate, interior, radius):
    """Cut a local end cap without cutting remote river meanders."""
    a, b = (np.asarray(gate.coords[0]), np.asarray(gate.coords[-1]))
    midpoint = (a + b) / 2
    tangent = unit(b - a)
    cap = geometry.intersection(Point(midpoint).buffer(radius))
    cutter = LineString([midpoint - tangent * radius * 3, midpoint + tangent * radius * 3])
    pieces = list(split(cap, cutter).geoms)
    chosen = [part for part in pieces if part.covers(interior)]
    if len(pieces) < 2 or len(chosen) != 1:
        raise ValueError('Boundary cannot unambiguously split its local end cap')
    return geometry.difference(cap.difference(chosen[0]))

def load_contract(root, river_id, crs):
    directory = root / f'case_{river_id}'
    paths = {name: directory / f'{name}.shp' for name in ('tidal_mainstem', 'upper_boundary_point', 'tidal_roi')}
    line = read_geometry(paths['tidal_mainstem'], crs)
    if line.geom_type != 'LineString':
        line = linemerge(line)
    anchor = read_geometry(paths['upper_boundary_point'], crs)
    if line.geom_type != 'LineString' or anchor.geom_type != 'Point':
        raise ValueError('One connected mainstem and one upper point are required')
    distances = [anchor.distance(Point(line.coords[i])) for i in (0, -1)]
    if min(distances) > 1.0:
        raise ValueError('Upper point is not a mainstem endpoint within 1 m')
    if distances[1] < distances[0]:
        line = LineString(list(line.coords)[::-1])
    roi = read_geometry(paths['tidal_roi'], crs)
    transect_path = directory / 'upper_boundary_transect.shp'
    if not transect_path.is_file():
        raise FileNotFoundError(f'Explicit formal upper transect required: {transect_path}')
    transect = read_geometry(transect_path, crs)
    if transect.geom_type != 'LineString' or transect.distance(anchor) > 1:
        raise ValueError('Upper transect does not intersect the formal upper point')
    paths['upper_boundary_transect'] = transect_path
    return (line, anchor, roi, transect, paths)

def probability(index, valid):
    values = index[valid]
    if not len(values):
        raise ValueError('No valid water-index observations')
    threshold = float(np.clip(threshold_otsu(values[::max(1, len(values) // 300000)]), -0.05, 0.04))
    result = np.zeros(index.shape, np.float32)
    result[valid] = 1 / (1 + np.exp(-np.clip((index[valid] - threshold) / 0.06, -20, 20)))
    observed = ndimage.binary_propagation(valid & (result >= 0.7), mask=valid & (result >= 0.23))
    return (result, observed, threshold)

class MouthRouteSupport:

    def __init__(self, config):
        self.config = config

    def sample(self, src, xy, valid, water):
        xy = np.asarray(xy)
        rows, cols = rasterio.transform.rowcol(src.transform, xy[:, 0], xy[:, 1])
        rows, cols = (np.asarray(rows), np.asarray(cols))
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        good = np.zeros(len(rows), bool)
        wet = good.copy()
        good[inside] = valid[rows[inside], cols[inside]]
        wet[inside] = good[inside] & water[rows[inside], cols[inside]]
        return (good, wet)

    def mouth_profile(self, src, point, tangent, valid, water, search=None):
        pixel = abs(src.transform.a)
        search = search or self.config['bank_search_m']
        normal = np.asarray([-tangent[1], tangent[0]])
        offsets = np.arange(-search, search + pixel / 2, pixel)
        xy = point + offsets[:, None] * normal
        good, wet = self.sample(src, xy, valid, water)
        middle = int(np.argmin(abs(offsets)))
        nearby = np.flatnonzero(wet & (abs(offsets) <= 100))
        record = {'center_water': bool(wet[middle]), 'width_m': None, 'banks_valid': False, 'profile_valid_fraction': float(good.mean())}
        if not len(nearby):
            return record
        center = int(nearby[np.argmin(abs(offsets[nearby]))])
        persistence = max(2, int(round(self.config['land_persistence_m'] / pixel)))
        endpoints = []
        for sign in (-1, 1):
            endpoint = None
            for step in range(1, len(offsets)):
                i = center + sign * step
                probes = i + sign * np.arange(persistence)
                if np.any(probes < 0) or np.any(probes >= len(offsets)):
                    break
                if not good[i]:
                    break
                if np.all(good[probes] & ~wet[probes]):
                    endpoint = i
                    break
            endpoints.append(endpoint)
        if any((i is None for i in endpoints)):
            return record
        left, right = endpoints
        record.update(width_m=float(offsets[right] - offsets[left]), banks_valid=True, water_fraction=float(wet[left:right + 1].mean()), left_xy=xy[right].tolist(), right_xy=xy[left].tolist())
        return record

    def mouth_candidates(self, src, mainstem, valid, water):
        near = [self.mouth_profile(src, *point_tangent(mainstem, mainstem.length - d), valid, water) for d in (400, 700, 1000, 1300)]
        widths = [p['width_m'] for p in near if p['width_m'] is not None]
        baseline = float(np.median(widths)) if widths else 300.0
        window = float(np.clip(2 * baseline, self.config['mouth_window_min_m'], self.config['mouth_window_max_m']))
        step = self.config['profile_step_m']
        deltas = np.arange(-window - 600, window + 601, step)
        records = []
        for delta in deltas:
            point, tangent = point_tangent(mainstem, mainstem.length + delta)
            record = self.mouth_profile(src, point, tangent, valid, water)
            record.update(offset_from_mouth_m=float(delta), chain_m=float(mainstem.length + delta), xy=point.tolist(), score=None, verified=False)
            records.append(record)
        for i, record in enumerate(records):
            delta = record['offset_from_mouth_m']
            if abs(delta) > window or not record['banks_valid'] or (not record['center_water']):
                continue
            upstream = [p['width_m'] for p in records[max(0, i - 5):i] if p['banks_valid'] and p['center_water']]
            downstream = records[i + 2:i + 13]
            down_widths = [p['width_m'] for p in downstream if p['banks_valid'] and p['center_water'] and (p.get('water_fraction', 0) >= 0.65)]
            if len(upstream) < 3 or len(down_widths) < 3:
                continue
            expansion = float(np.median(down_widths) / max(np.median(upstream), 1))
            widened = sum((w > self.config['minimum_expansion'] * np.median(upstream) for w in down_widths))
            prior = float(np.exp(-0.5 * (delta / max(500, window / 2)) ** 2))
            record.update(expansion_ratio=expansion, downstream_widened_count=int(widened), score=float(0.55 * min(max(expansion - 1, 0), 2) / 2 + 0.25 * prior + 0.2 * record.get('water_fraction', 0)), verified=bool(expansion >= self.config['minimum_expansion'] and widened >= 3 and (record.get('water_fraction', 0) >= 0.65)))
        eligible = [r for r in records if r['verified']]
        if not eligible:
            return (None, records, baseline, window)
        best = max(eligible, key=lambda r: r['score'])
        best['confidence'] = 'candidate_supported_by_local_expansion'
        return (best, records, baseline, window)

    def route(self, src, line, gate_chain, valid, water, prob):
        limit = min(gate_chain, line.length)
        coords = list(substring(line, 0, limit).coords)
        if gate_chain > line.length:
            coords.append(tuple(point_tangent(line, gate_chain)[0]))
        guide = LineString(coords)
        pixel = abs(src.transform.a)
        line_mask = rasterize([(guide, 1)], out_shape=water.shape, transform=src.transform, all_touched=True, dtype=np.uint8).astype(bool)
        lateral = ndimage.distance_transform_edt(~line_mask) * pixel
        clearance = ndimage.distance_transform_edt(water) * pixel
        chains = np.r_[np.arange(0, guide.length, self.config['route_waypoint_m']), guide.length]
        anchors = []
        for chain in chains:
            p = guide.interpolate(float(chain))
            row, col = src.index(p.x, p.y)
            radius = int(self.config['maximum_route_snap_m'] / pixel)
            r0, r1 = (max(0, row - radius), min(src.height, row + radius + 1))
            c0, c1 = (max(0, col - radius), min(src.width, col + radius + 1))
            rr, cc = np.nonzero(water[r0:r1, c0:c1])
            if not len(rr):
                if not (0 <= row < src.height and 0 <= col < src.width and valid[row, col]):
                    raise ValueError('River waypoint has no valid observations')
                anchors.append((row, col))
                continue
            rr, cc = (rr + r0, cc + c0)
            distance = np.hypot(rr - row, cc - col) * pixel
            rank = distance - np.minimum(clearance[rr, cc], 80) * 0.25
            hit = int(np.argmin(rank))
            anchors.append((int(rr[hit]), int(cc[hit])))
        path = []
        for first, last in zip(anchors[:-1], anchors[1:]):
            margin = int(self.config['route_margin_m'] / pixel)
            r0, r1 = (max(0, min(first[0], last[0]) - margin), min(src.height, max(first[0], last[0]) + margin + 1))
            c0, c1 = (max(0, min(first[1], last[1]) - margin), min(src.width, max(first[1], last[1]) + margin + 1))
            local_valid = valid[r0:r1, c0:c1]
            local_water = water[r0:r1, c0:c1]
            cost = (1 + 4 * (1 - prob[r0:r1, c0:c1]) ** 2 + 3 * (lateral[r0:r1, c0:c1] / self.config['route_margin_m']) ** 2 + 60 * ~local_water).astype(np.float64)
            cost[~local_valid] = np.inf
            segment, _ = route_through_array(cost, (first[0] - r0, first[1] - c0), (last[0] - r0, last[1] - c0), fully_connected=True)
            absolute = [(r + r0, c + c0) for r, c in segment]
            path.extend(absolute if not path else absolute[1:])
        rc = np.asarray(path, dtype=int)
        xy = [src.xy(int(r), int(c)) for r, c in path]
        xy[0] = tuple(line.coords[0])
        xy[-1] = tuple(point_tangent(line, gate_chain)[0])
        axis = LineString(xy).simplify(pixel * 0.4)
        if not axis.is_simple:
            raise ValueError('Waypoint route self-intersects; review mainstem and local water')
        return (axis, rc)
