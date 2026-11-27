"""Bridge-APLS: the APLS credit of SpaceNet, on the routes that cross a bridge.

Theory. APLS (Van Etten et al. 2018, eq. 3) compares the lengths of shortest routes between the same two points in two
road maps: credit(u, v) = max(0, 1 - |L - L'| / L), and 0 when the second map does not join the points. To a road network a
bridge is worth the detour it saves, so only routes that cross a bridge are scored here:

- candidates of bridge b: control points within `radius_m` of one of its ends along the context graph (no deck crossed),
  not inside a deck, so each bridge is judged on its own banks;
- a pair (u, v) of candidates crosses b when its shortest route goes over the deck,
  d(u, v) = min over ends i != j of d(u, e_i) + delta_b(e_i, e_j) + d(e_j, v), and d(u, v) >= `min_path_m`.
  Ties count: when twin bridges give equally short routes, the pair crosses both (a missed twin costs little: transport
  utility, not instance completeness);
- u and v are placed on the target map within `snap_m` (SpaceNet's 4 m insertion buffer), and the credit compares routes.

A bridge's score is the mean credit over its crossing pairs, so each bridge counts once whatever its number of pairs (the
pair count grows with the square of the road length around it).

Needs the ``eval`` extra (scipy, shapely).
"""

import numpy as np

from bd_hot.road_graph import EPS, Bridge, RoadGraph, near_ends, path_lengths, place, via_deck

TIE = (
    1e-6  # relative: two routes are equally short within this fraction of their length (float rounding only)
)


def crossing_pairs(
    graph: RoadGraph,
    bridge: Bridge,
    *,
    radius_m: float = 100.0,
    min_path_m: float = 10.0,
    max_candidates: int = 1_000,
):
    """(candidates, first and second candidate of each crossing pair (positions), route lengths) of one bridge."""
    _, cand = near_ends(graph, bridge, radius_m)
    if len(cand) > max_candidates:
        x, y = bridge.centre
        raise ValueError(
            f"{len(cand)} candidates around the bridge at ({x:.1f}, {y:.1f}): more than "
            f"max_candidates = {max_candidates}"
        )
    empty = (cand, np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0))
    if len(cand) < 2:
        return empty
    span = float(np.max(bridge.delta[np.isfinite(bridge.delta)]))
    d = path_lengths(graph.full, cand, limit=2 * radius_m + span + 1.0)
    dc, de = d[:, cand], d[:, bridge.ends]
    iu, ju = np.triu_indices(len(cand), 1)
    length = dc[iu, ju]
    via = via_deck(de, bridge.delta, de)[iu, ju]
    cross = np.isfinite(length) & (np.abs(length - via) <= TIE * np.maximum(1.0, length))
    cross &= length >= min_path_m - EPS
    return cand, iu[cross], ju[cross], length[cross]


def bridge_apls(
    source: RoadGraph,
    bridges: list[Bridge],
    target: RoadGraph,
    *,
    radius_m: float = 100.0,
    min_path_m: float = 10.0,
    snap_m: float = 4.0,
    max_candidates: int = 1_000,
) -> list:
    """Per bridge of `source`: (mean credit, number of crossing pairs) against `target`, or None when it has no crossing
    pair (loose, collapsed, or redundant: no shortest route uses it)."""
    pairs = []
    for b in bridges:
        if b.kind != "crossing":
            pairs.append(None)
            continue
        cand, i, j, length = crossing_pairs(
            source, b, radius_m=radius_m, min_path_m=min_path_m, max_candidates=max_candidates
        )
        pairs.append((cand, i, j, length) if len(length) else None)
    points = np.unique(np.concatenate([p[0] for p in pairs if p is not None] or [np.zeros(0, np.intp)]))
    matrix, placed = place(target, source.xy[points], snap_m)
    node = dict(zip(points.tolist(), placed.tolist(), strict=True))
    out = []
    for p in pairs:
        if p is None:
            out.append(None)
            continue
        cand, i, j, length = p
        pu = np.asarray([node[c] for c in cand[i].tolist()], dtype=np.intp)
        pv = np.asarray([node[c] for c in cand[j].tolist()], dtype=np.intp)
        credit = np.zeros(len(length))
        ok = (pu >= 0) & (pv >= 0)
        if ok.any():
            rows = np.unique(pu[ok])
            row_of = {r: k for k, r in enumerate(rows.tolist())}
            # beyond 2L the credit is 0 anyway, so the target search stops there
            dt = path_lengths(matrix, rows, limit=2.0 * float(length.max()) + 1.0)
            other = dt[[row_of[r] for r in pu[ok].tolist()], pv[ok]]
            credit[ok] = np.maximum(0.0, 1.0 - np.abs(other - length[ok]) / length[ok])
        out.append((float(credit.mean()), len(length)))
    return out
