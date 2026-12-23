"""E5 candidate evidence with explicit topology constraints, not polygon repair."""
from __future__ import annotations
import copy
import heapq
import itertools

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon

from .edge_model import joint_path


def path_cost(stations, selected, weight, step):
    total = 0.
    for i, current in enumerate(selected):
        if current is None:
            continue
        total -= sum(current[s]["score"] for s in ("left", "right"))
        if i == 0 or selected[i - 1] is None:
            continue
        previous = selected[i - 1]
        now = np.array([current[s]["distance_m"] for s in ("left", "right")])
        before = np.array([previous[s]["distance_m"] for s in ("left", "right")])
        total += weight * (abs(now - before).sum() + .25 * abs(now.sum() - before.sum())) / step
        for side in ("left", "right"):
            a = stations[i][side].index(current[side])
            b = stations[i - 1][side].index(previous[side])
            total += stations[i]["links"][side][a, b]
    return float(total)


def path_conflicts(stations, selected):
    lines, identities = [], []
    for side in ("left", "right"):
        for i in range(1, len(selected)):
            if selected[i] is None or selected[i - 1] is None:
                continue
            lines.append(LineString([selected[i - 1][side]["xy"], selected[i][side]["xy"]]))
            identities.append((i, side, stations[i][side].index(selected[i][side]),
                               stations[i - 1][side].index(selected[i - 1][side])))
    tree = STRtree(lines)
    conflicts = []
    for a, line in enumerate(lines):
        for b in sorted(tree.query(line, predicate="intersects")):
            if b <= a:
                continue
            ia, sa, _, _ = identities[a]
            ib, sb, _, _ = identities[b]
            if sa == sb and abs(ia - ib) == 1:
                overlap = line.intersection(lines[b])
                if overlap.geom_type == "Point":
                    continue
            conflicts.append((identities[a], identities[b]))
    return conflicts


def first_conflict(stations, selected):
    conflicts = path_conflicts(stations, selected)
    return conflicts[0] if conflicts else None


def topology_path(stations, weight, step, limit=64):
    """Branch on crossing candidate transitions, reselecting whole paths each time.

    Never simplify, delete a loop, buffer(0), or use the T2 bank as a fallback.
    Search is bounded; exhaustion is a review result, not a repaired polygon.
    """
    queue, seen, counter = [], set(), itertools.count()

    def solve(bans):
        local = copy.deepcopy(stations)
        for i, side, now, before in bans:
            local[i]["links"][side][now, before] = np.inf
        try:
            selected, spans = joint_path(local, weight, step)
        except ValueError:
            return
        cost = path_cost(local, selected, weight, step)
        conflicts = path_conflicts(stations, selected)
        heapq.heappush(queue, (len(conflicts), cost, next(counter), bans, selected, spans, conflicts))

    solve(frozenset())
    initial = None
    for explored in range(1, limit + 1):
        if not queue:
            break
        _, cost, _, bans, selected, spans, conflicts = heapq.heappop(queue)
        if initial is None:
            initial = (selected, spans)
        conflict = conflicts[0] if conflicts else None
        if conflict is None:
            complete = spans == [(0, len(stations))]
            envelope = Polygon([s["left"]["xy"] for s in selected] +
                               [s["right"]["xy"] for s in selected[::-1]]) if complete else None
            valid = envelope is not None and envelope.is_valid and not envelope.is_empty
            return selected, spans, dict(search_nodes=explored, transition_bans=len(bans),
                                         topology_valid=bool(valid), objective=cost,
                                         reason=None if valid else "incomplete_or_invalid_end_closure")
        for edge in conflict:
            child = bans | {edge}
            if child not in seen:
                seen.add(child)
                solve(child)
    if initial is None:
        raise ValueError("No E5 candidate path avoids extracted internal land")
    return *initial, dict(search_nodes=min(limit, len(seen) + 1), transition_bans=None,
                          topology_valid=False, reason="topology_search_exhausted")
