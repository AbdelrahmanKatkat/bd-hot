"""Crossing connectivity: is each crossing restored in the other map?

Theory. The number a mapper reads first is how many bridges were restored and how many false crossings were added. A
crossing bridge b (two ends or more, not collapsed) of the source map is restored in the target map when

1. both ends of its crossing (the pair farthest apart along the deck) are placed on the target within `snap_m`, on two
   distinct nodes, and
2. their route in the target is at most delta_b + `slack_m`.

A route between two distinct points cannot be shorter than the straight line between them, so (1) also bounds the route
from below: ends that collapse onto one point never restore a crossing. The slack is additive, not a ratio: a correct box
offset sideways by x lengthens the route by about 2x through its connectors whatever the deck length, while a missing
bridge leaves the detour to the next crossing (tens of metres or more). A ratio such as 1.25 delta_b would fail a 10 m
bridge offset by 2 m.

Needs the ``eval`` extra (scipy, shapely).
"""

import numpy as np

from bd_hot.road_graph import EPS, Bridge, RoadGraph, path_lengths, place


def crossing_connectivity(
    source: RoadGraph, bridges: list[Bridge], target: RoadGraph, *, snap_m: float = 4.0, slack_m: float = 20.0
) -> list:
    """Per bridge of `source`: (restored, excess route over the deck in metres, inf when not joined) against `target`, or
    None when it is not a crossing (loose or collapsed)."""
    keep = [b for b in bridges if b.kind == "crossing"]
    ends = np.asarray([b.ends[k] for b in keep for k in b.crossing], dtype=np.intp)
    matrix, placed = place(target, source.xy[ends], snap_m, deck_first=True)
    out = []
    k = 0
    for b in bridges:
        if b.kind != "crossing":
            out.append(None)
            continue
        pi, pj = int(placed[k]), int(placed[k + 1])
        k += 2
        if pi < 0 or pj < 0 or pi == pj:
            out.append((False, float("inf")))
            continue
        excess = float(path_lengths(matrix, [pi], columns=[pj])[0, 0]) - b.span
        out.append((bool(excess <= slack_m + EPS), excess))
    return out
