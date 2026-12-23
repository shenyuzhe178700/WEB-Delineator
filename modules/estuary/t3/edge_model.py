"""Experimental bank evidence and joint along-river candidate selection.

No T2 decision imports and no absolute water-index threshold.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from skimage.morphology import reconstruction


def bypass_evidence(values, valid, reference, scale, center_row):
    """Continuous maximum-bottleneck water affinity; no binary water cutoff."""
    valid = np.asarray(valid, bool) & np.isfinite(values)
    affinity = np.zeros(values.shape, float)
    affinity[valid] = np.exp(-np.square((values[valid] - reference) / max(scale, .04)))
    seed = np.zeros_like(affinity)
    # Columns represent -80..160 m across an edge; sources are 40..60 m inside.
    rows = slice(max(0, center_row - 2), min(len(values), center_row + 3))
    seed[rows, 2:5] = affinity[rows, 2:5]
    reach = reconstruction(seed, affinity, method="dilation")
    targets = valid[rows, 14:23]
    supported = float(targets.mean())
    if not targets.any():
        return {"bypass": 0., "outside_affinity": 0., "topology_support": 0.}
    return {"bypass": float(np.median(reach[rows, 14:23][targets])),
            "outside_affinity": float(np.mean(affinity[rows, 14:23][targets])),
            "topology_support": supported}


def region_scores(candidates):
    """Only persistent spatial barriers penalize crossing into a side region."""
    barrier = 0.
    for candidate in sorted(candidates, key=lambda c: c["distance_m"]):
        support = candidate.get("topology_support", 0.)
        bypass = candidate.get("bypass", 0.)
        internal = bypass * candidate.get("outside_affinity", 0.) * support
        candidate["internal_structure_evidence"] = internal
        candidate["prior_side_boundary_evidence"] = barrier
        candidate["score"] = candidate["local_score"] - 3.0 * internal - 1.6 * barrier
        entry = ((1 - bypass) * np.clip(candidate["contrast"], 0, 1)
                 * candidate["inside_match"] * support)
        barrier = max(barrier, float(entry))
    return candidates


def edge_candidates(values, valid, reference, step=10, count=8):
    values = np.asarray(values, float)
    valid = np.asarray(valid, bool) & np.isfinite(values)
    invalid = np.flatnonzero(~valid)
    stop = int(invalid[0]) if invalid.size else len(values)
    if stop < 12:
        return []
    x = values[:stop]
    smooth = gaussian_filter1d(x, 1)
    scale = max(float(np.quantile(x, .9) - np.quantile(x, .1)), .015)
    reference = float(reference)
    falling = -np.gradient(smooth) / scale
    score = np.full(stop, -np.inf)
    terms = {}
    for i in range(4, stop - 4):
        inner = x[max(0, i - 6):i]
        outer = x[i + 1:min(stop, i + 5)]
        contrast = (np.median(inner) - np.median(outer)) / scale
        inside_match = np.exp(-abs(np.median(inner) - reference) / scale)
        outer_change = abs(np.median(outer) - reference) / scale
        texture = np.std(outer) / scale
        corridor = smooth[:max(1, i - 2)]
        deficit = np.clip((reference - corridor) / scale, 0, 1)
        corridor_loss = float(np.mean(deficit))
        # Repeated water/embankment oscillations differ from one bank transition.
        drops = float(np.maximum(-np.diff(corridor), 0).sum())
        net_drop = max(float(corridor[0] - corridor[-1]), 0)
        repetition = min(3., max(0., drops - net_drop) / scale)
        value = 2 * falling[i] + .9 * contrast + .3 * inside_match + .15 * outer_change
        score[i] = value
        terms[i] = dict(local_score=float(value), gradient=float(falling[i]), contrast=float(contrast),
                        inside_match=float(inside_match), outside_change=float(outer_change),
                        texture=float(texture), corridor_loss=corridor_loss,
                        repeated_barriers=float(repetition))
    peaks, _ = find_peaks(np.round(score, 12), distance=3)
    peaks = [int(i) for i in peaks if falling[i] > 0 and np.isfinite(score[i])]
    peaks = sorted(peaks, key=lambda i: score[i], reverse=True)[:count]
    return [dict(distance_m=float(i * step), score=float(score[i]), index=i, **terms[i])
            for i in sorted(peaks)]


def joint_path(stations, weight=.4, station_step=80):
    """Viterbi selection over left/right pairs; gaps stay unconnected."""
    selected = [None] * len(stations)
    spans = []
    start = None
    for i in range(len(stations) + 1):
        complete = i < len(stations) and stations[i]["left"] and stations[i]["right"]
        if complete and start is None:
            start = i
        elif not complete and start is not None:
            spans.append((start, i))
            start = None
    for start, end in spans:
        states, scores, back = [], [], []
        for i in range(start, end):
            station = stations[i]
            pairs = [(l, r) for l in range(len(station["left"]))
                     for r in range(len(station["right"]))]
            distances = np.array([[station["left"][l]["distance_m"],
                                   station["right"][r]["distance_m"]] for l, r in pairs])
            evidence = np.array([station["left"][l]["score"] + station["right"][r]["score"]
                                 for l, r in pairs], dtype=float)
            local = -evidence
            if states:
                previous = states[-1][1]
                jump = np.abs(distances[:, None, :] - previous[None, :, :]).sum(axis=2) / station_step
                width_change = np.abs(distances.sum(axis=1)[:, None] - previous.sum(axis=1)[None, :]) / station_step
                links = station.get("links")
                link_cost = np.zeros_like(jump)
                if links is not None:
                    current_pairs = np.asarray(pairs)
                    previous_pairs = np.asarray(states[-1][0])
                    link_cost = (links["left"][current_pairs[:, 0, None], previous_pairs[None, :, 0]]
                                 + links["right"][current_pairs[:, 1, None], previous_pairs[None, :, 1]])
                costs = scores[-1][None, :] + weight * (jump + .25 * width_change) + link_cost
                choice = np.argmin(costs, axis=1)
                local += costs[np.arange(len(pairs)), choice]
                back.append(choice)
            else:
                back.append(None)
            if not np.isfinite(local).any():
                raise ValueError("No physically permitted candidate transition; do not force a bank through internal land")
            states.append((pairs, distances))
            scores.append(local)
        state = int(np.argmin(scores[-1]))
        for j in range(end - start - 1, -1, -1):
            l, r = states[j][0][state]
            selected[start + j] = {"left": stations[start + j]["left"][l],
                                   "right": stations[start + j]["right"][r]}
            if j:
                state = int(back[j][state])
    return selected, spans
