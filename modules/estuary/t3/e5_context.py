from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from scipy.ndimage import map_coordinates
from shapely import linestrings, intersects, intersects_xy
from .edge_model import edge_candidates, joint_path, bypass_evidence, region_scores
from .island_model import extract_islands, two_passages, island_role, subtract_internal_land, outer_bank_signal

def spatial_evidence(src, array, valid, candidate, tangent, outward, reference, scale):
    observed = []
    normal_offsets = np.arange(-80, 161, 10)
    for radius in (160, 480):
        along = np.arange(-radius, radius + 1, 10)
        xy = np.asarray(candidate['xy'])[None, None, :] + along[:, None, None] * tangent + normal_offsets[None, :, None] * outward
        values, supported = sample(src, array, valid, xy.reshape(-1, 2))
        result = bypass_evidence(values.reshape(len(along), len(normal_offsets)), supported.reshape(len(along), len(normal_offsets)), reference, scale, len(along) // 2)
        observed.append(result)
    best = max(observed, key=lambda r: r['bypass'])
    return {**best, 'bypass_small': observed[0]['bypass'], 'bypass_large': observed[1]['bypass']}

def link_evidence(src, array, valid, previous, current, side, internal_land=None):
    """Score 2D boundary evidence along each candidate-to-candidate chord."""
    now = current[side]
    before = previous[side]
    if not now or not before:
        return np.zeros((len(now), len(before)))
    end = np.array([c['xy'] for c in now])[:, None, None, :]
    start = np.array([c['xy'] for c in before])[None, :, None, :]
    t = np.linspace(0, 1, 9)[None, None, :, None]
    xy = start * (1 - t) + end * t
    centers = np.asarray(previous['center']) * (1 - t) + np.asarray(current['center']) * t
    inward = centers - xy
    inward /= np.maximum(np.linalg.norm(inward, axis=-1, keepdims=True), 1e-09)

    def interpolate(points):
        inv = ~src.transform
        cols = inv.a * points[..., 0] + inv.b * points[..., 1] + inv.c - 0.5
        rows = inv.d * points[..., 0] + inv.e * points[..., 1] + inv.f - 0.5
        coords = np.array([rows, cols])
        supported = map_coordinates(valid, coords, order=1, mode='constant', cval=0) >= 0.999999
        values = map_coordinates(array, coords, order=1, mode='constant', cval=np.nan)
        return (values, supported & np.isfinite(values))
    inner, inner_valid = interpolate(xy + inward * 20)
    outer, outer_valid = interpolate(xy - inward * 20)
    support = inner_valid & outer_valid
    ref_scale = max(0.03, abs(current['reference'] - previous['reference']))
    strength = np.where(support, np.clip((inner - outer) / ref_scale, 0, 1), 0)
    costs = 1.2 * (1 - strength.mean(axis=-1)) + 1.5 * (1 - support.mean(axis=-1))
    length = np.linalg.norm(end[:, :, 0, :] - start[:, :, 0, :], axis=-1)
    center_gap = np.linalg.norm(np.asarray(current['center']) - previous['center'])
    costs += 0.25 * np.maximum(0, length / max(center_gap, 20) - 2)
    if internal_land is not None and (not internal_land.is_empty):
        endpoints = np.stack(np.broadcast_arrays(start[:, :, 0, :], end[:, :, 0, :]), axis=-2)
        chords = linestrings(endpoints)
        costs[intersects(chords, internal_land.buffer(-1))] = np.inf
    return costs

def sample(src, array, valid, xy):
    rows, cols = rasterio.transform.rowcol(src.transform, xy[:, 0], xy[:, 1])
    rows, cols = (np.asarray(rows), np.asarray(cols))
    inside = (rows >= 0) & (cols >= 0) & (rows < src.height) & (cols < src.width)
    good = np.zeros(len(xy), bool)
    values = np.full(len(xy), np.nan)
    good[inside] = valid[rows[inside], cols[inside]]
    values[good] = array[rows[good], cols[good]]
    return (values, good)

def vector(path, geometries, records, crs):
    if geometries:
        gpd.GeoDataFrame(records, geometry=geometries, crs=crs).to_file(path, driver='GPKG')

def candidate_lines(selected, spans):
    lines = []
    for start, end in spans:
        if end - start < 2:
            continue
        for side in ('left', 'right'):
            lines.append((side, LineString([selected[i][side]['xy'] for i in range(start, end)])))
    return lines
