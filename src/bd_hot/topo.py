"""Bridge-TOPO: holes and marbles (Biagioni and Eriksson 2012) around each bridge.

Theory. TOPO drops "marbles" every few metres along the map under test and checks that they fill the "holes" dropped
along the reference map, both reached from the same origin within a radius: what can be reached, not only how far. Here
the origins and holes are tied to a bridge:

- endpoint TOPO (the headline): origins are control points within `topo_radius_m` of an end (along the context graph);
  the holes of origin u are the source samples at most `topo_radius_m` beyond the far end e_j whose shortest route from u
  goes over the deck, d(u, s) = d(u, e_i) + delta_b(e_i, e_j) + d(e_j, s) for some i != j (never a deck sample); the
  marbles are the target samples within R_u = min_i d(u, e_i) + max delta_b + topo_radius_m of u placed on the target
  (the farthest a hole can be; for a two-ended bridge, the near end plus the deck plus the radius).
  The radius runs beyond the far end, so a bridge longer than the radius still has holes;
- deck TOPO (diagnostic): origins are control points inside the deck, holes every source sample within
  R_u = max_i d(u, e_i) + topo_radius_m. Deck origins must find the predicted axis within `tolerance_m`, so deck TOPO
  judges the box's position again, with a cliff at `tolerance_m`; it is a diagnostic of placement, not of connectivity;
- combined: both sets of origins pooled.

A hole is matched by at most one marble within `tolerance_m`, by an exact maximum one-to-one matching. A bridge's score is
matched holes / holes, pooled over its origins.

Needs the ``eval`` extra (scipy, shapely).
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from bd_hot.apls import TIE
from bd_hot.road_graph import EPS, Bridge, RoadGraph, near_ends, path_lengths, place

ORIGINS = ("end", "deck", "both")


def matched(holes_xy, marbles_xy, tolerance_m: float) -> int:
    """Size of a maximum one-to-one matching between holes and marbles closer than `tolerance_m` (Hopcroft-Karp)."""
    holes, marbles = np.asarray(holes_xy, float).reshape(-1, 2), np.asarray(marbles_xy, float).reshape(-1, 2)
    if not len(holes) or not len(marbles):
        return 0
    pairs = cKDTree(holes).query_ball_tree(cKDTree(marbles), r=tolerance_m)
    rows = np.repeat(np.arange(len(holes)), [len(p) for p in pairs])
    cols = np.fromiter((c for p in pairs for c in p), dtype=np.intp, count=len(rows))
    if not len(rows):
        return 0
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(holes), len(marbles))).tocsr()
    return int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())


def _end_group(source: RoadGraph, b: Bridge, topo_radius_m: float):
    """(origins, hole mask over the source samples, reach R_u) for endpoint TOPO."""
    d_ctx, origins = near_ends(source, b, topo_radius_m)
    if not len(origins):
        return None
    span = float(np.max(b.delta[np.isfinite(b.delta)]))
    d = path_lengths(source.full, origins, limit=2 * topo_radius_m + span + 1.0)
    d_oe = d[:, b.ends]
    far = source.sample[(d_ctx[:, source.sample] <= topo_radius_m + EPS).any(axis=0)]
    d_es, d_os = d_ctx[:, far], d[:, far]
    hole = np.zeros(d_os.shape, bool)
    k = len(b.ends)
    for i in range(k):
        for j in range(k):
            if i != j:
                via = d_oe[:, i][:, None] + b.delta[i, j] + d_es[j][None, :]
                with np.errstate(invalid="ignore"):
                    cross = np.isfinite(d_os) & (np.abs(d_os - via) <= TIE * np.maximum(1.0, d_os))
                hole |= cross & (d_es[j][None, :] <= topo_radius_m + EPS)
    # every hole lies within d(u, nearest end) + longest deck route + topo_radius_m of u: the marbles' reach
    near = d_oe.min(axis=1)
    reach = np.where(np.isfinite(near), near, topo_radius_m) + span + topo_radius_m
    return origins, far, hole, reach


def _deck_group(source: RoadGraph, b: Bridge, topo_radius_m: float):
    """(origins, hole mask over all source samples, reach R_u) for deck TOPO."""
    origins = b.nodes[source.inside_deck[b.nodes]]
    origins = np.intersect1d(origins, source.control)
    if not len(origins):
        return None
    span = float(np.max(b.delta[np.isfinite(b.delta)]))
    to_ends = path_lengths(source.full, origins, limit=span + 1.0, columns=b.ends).max(axis=1)
    reach = np.where(np.isfinite(to_ends), to_ends, span) + topo_radius_m
    d = path_lengths(source.full, origins, limit=float(reach.max()) + EPS, columns=source.sample)
    return origins, source.sample, d <= reach[:, None] + EPS, reach


def bridge_topo(
    source: RoadGraph,
    bridges: list[Bridge],
    target: RoadGraph,
    *,
    topo_radius_m: float = 50.0,
    tolerance_m: float = 4.0,
    origins: str = "end",
) -> list:
    """Per bridge of `source`: (matched holes, holes) against `target`, or None when it has no hole (not a crossing, or
    no origin and sample around it)."""
    if origins not in ORIGINS:
        raise ValueError(f"origins must be one of {ORIGINS}, not {origins!r}")
    groups = []
    for b in bridges:
        g = []
        if b.kind == "crossing":
            if origins in ("end", "both"):
                g.append(_end_group(source, b, topo_radius_m))
            if origins in ("deck", "both"):
                g.append(_deck_group(source, b, topo_radius_m))
        groups.append([x for x in g if x is not None and x[2].any()])
    points = np.unique(np.concatenate([x[0] for g in groups for x in g] or [np.zeros(0, np.intp)]))
    matrix, placed = place(target, source.xy[points], tolerance_m)
    node = dict(zip(points.tolist(), placed.tolist(), strict=True))
    out = []
    for g in groups:
        hits, holes = 0, 0
        for orig, cols, hole, reach in g:
            holes += int(hole.sum())
            pu = np.asarray([node[o] for o in orig.tolist()], dtype=np.intp)
            ok = np.flatnonzero((pu >= 0) & hole.any(axis=1))
            if not len(ok):
                continue
            d = path_lengths(matrix, pu[ok], limit=float(reach[ok].max()) + EPS, columns=target.sample)
            for row, r in zip(d, ok.tolist(), strict=True):
                marbles = target.sample[row <= reach[r] + EPS]
                hits += matched(source.xy[cols[hole[r]]], target.xy[marbles], tolerance_m)
        out.append((hits, holes) if holes else None)
    return out
