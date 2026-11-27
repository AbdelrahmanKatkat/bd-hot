"""Attach predicted bridges (oriented boxes) to a road network.

Theory. A box is not a line: its deck is a straight axis between two ends, and a bridge restores a crossing only if both
ends meet the roads on either bank. Each end therefore joins one road point within `join_m` through a straight connector;
the axis and its connectors are the predicted deck. Three rules keep the join honest:

- Both axes. Short bridges are often wider than long (a wide road over a narrow stream), so the long axis of their box lies
  across the road. Both the long and the cross axis are tried; the one whose two ends find a road is kept (the shorter
  connectors if both do; the long axis if neither does).
- Under-deck filter. A line that crosses the box shrunk to half its size (same centre and direction) passes under or over
  the deck, never into its end, and is not joined.
- Oriented ranking. A bridge continues its approach road, so a candidate road is ranked by distance x (2 - |cos a|), a the
  angle between the axis and the road at the joining point: a road along the axis keeps its distance, a road at a right
  angle (a riverside road passing the bridge head) counts double.

Needs the ``eval`` extra (shapely).
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import shapely

from bd_hot.road_graph import EPS, Line

RANKINGS = ("nearest", "oriented")
CORE = 0.5  # the under-deck filter shrinks the box to this fraction of its size: the middle half of a deck is never an end


@dataclass(frozen=True)
class Axis:
    """A candidate deck line of a box: its two ends, the box side across it (width) and which side of the box it follows."""

    a: tuple[float, float]
    b: tuple[float, float]
    width: float
    kind: str  # "long" or "cross"


@dataclass(frozen=True, eq=False)
class Attachment:
    """The hypothesis lines (context with joining points inserted, axes, connectors) and what happened to each box."""

    lines: list[Line]
    axes: list[Axis]  # the kept axis per box
    ends_joined: list[int]  # 0, 1 or 2 per box


def _rectangle(box) -> np.ndarray:
    """Four corners of the oriented box of `box` (a shapely polygon or a (4, 2) array of corners)."""
    geom = box if isinstance(box, shapely.Geometry) else shapely.Polygon(np.asarray(box, dtype=float))
    rect = shapely.oriented_envelope(geom)
    if rect.geom_type != "Polygon":
        raise ValueError("a predicted box has no area")
    return shapely.get_coordinates(rect.exterior)[:4]


def box_axes(box) -> tuple[Axis, Axis]:
    """(long axis, cross axis) of an oriented box: the segments through its centre along its long and short sides."""
    c = _rectangle(box)
    centre = c.mean(axis=0)
    s1, s2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = float(np.hypot(*s1)), float(np.hypot(*s2))
    (lv, ll), (sv, sl) = ((s1, l1), (s2, l2)) if l1 >= l2 else ((s2, l2), (s1, l1))
    t, n = lv / ll, sv / sl
    end = lambda v: (float(v[0]), float(v[1]))
    return (
        Axis(end(centre - t * ll / 2), end(centre + t * ll / 2), sl, "long"),
        Axis(end(centre - n * sl / 2), end(centre + n * sl / 2), ll, "cross"),
    )


def _core(box) -> shapely.Polygon:
    c = _rectangle(box)
    centre = c.mean(axis=0)
    return shapely.Polygon(centre + CORE * (c - centre))


def _direction(line: shapely.LineString, s: float) -> np.ndarray:
    """Unit direction of a line around station `s` (over 1 m, so a vertex reads as the chord across it)."""
    a = shapely.get_coordinates(line.interpolate(max(s - 0.5, 0.0)))[0]
    b = shapely.get_coordinates(line.interpolate(min(s + 0.5, line.length)))[0]
    v = b - a
    n = float(np.hypot(*v))
    return v / n if n > 0 else v


def _candidates(p, own: int, geoms, tree, skip: set, join_m: float, t=None) -> list:
    """Targets within `join_m` of end `p`: (rank, distance, target index, joining point), best first. `t` (the axis
    direction) switches on the oriented ranking; points (prior targets) rank by distance."""
    out = []
    pt = shapely.Point(p)
    for i in sorted(int(k) for k in tree.query(pt, predicate="dwithin", distance=join_m)):
        if i == own or i in skip:
            continue
        g = geoms[i]
        d = float(g.distance(pt))
        if d > join_m:
            continue
        if g.geom_type == "Point":
            q, rank = (g.x, g.y), d
        else:
            s = float(g.project(pt))
            qq = shapely.get_coordinates(g.interpolate(s))[0]
            q = (float(qq[0]), float(qq[1]))
            rank = d if t is None else d * (2.0 - abs(float(_direction(g, s) @ t)))
        out.append((rank, d, i, q))
    out.sort(key=lambda c: (c[0], c[2]))
    return out


def attach(
    boxes,
    context: list[Line],
    *,
    join_m: float = 8.0,
    ranking: str = "oriented",
    approaches: list[tuple] | None = None,
) -> Attachment:
    """Join the axes of `boxes` to the `context` lines (and to each other) within `join_m`.

    Each end joins one point: the best-ranked point of the context lines and of the other boxes' axes (for each line, its
    nearest point to the end). The point becomes a vertex of its line, so the layer-aware network joins them; an end closer
    than EPS moves onto it instead of growing a connector. An end with nothing in reach stays loose.

    `approaches` (the oracle "prior" variant): a list of (xy, key) points, the dangling road ends left by removing the
    reference decks. Ends may then join only these points or another axis; the context lines are kept but never joined.
    It isolates the box geometry from the attach, and cannot create a false shortcut away from a real bridge, so it hides
    false bridges: report it beside the main score, never instead of it.
    """
    if ranking not in RANKINGS:
        raise ValueError(f"ranking must be one of {RANKINGS}, not {ranking!r}")
    context = list(context)
    n_box = len(boxes)
    pairs = [box_axes(b) for b in boxes]
    cores = [_core(b) for b in boxes]
    ctx_geoms = [shapely.LineString(line.xy) for line in context]
    if approaches is None:
        base, base_lines = ctx_geoms, True
    else:
        base, base_lines = [shapely.Point(xy) for xy, _ in approaches], False
    off = len(base)

    # 1. choose the axis of each box against the context and the other boxes' long axes
    longs = [shapely.LineString([p[0].a, p[0].b]) for p in pairs]
    pool = base + longs
    tree = shapely.STRtree(pool) if pool else None
    chosen: list[Axis] = []
    for k, (long_, cross) in enumerate(pairs):
        skip = {int(i) for i in tree.query(cores[k], predicate="intersects")} if tree else set()
        skip = {i for i in skip if pool[i].geom_type != "Point"}
        best = None
        for ax in (long_, cross):
            if tree is None:
                continue
            found = [_candidates(p, off + k, pool, tree, skip, join_m) for p in (ax.a, ax.b)]
            if all(found):
                cost = found[0][0][1] + found[1][0][1]
                if best is None or cost < best[0] - 1e-12:
                    best = (cost, ax)
        chosen.append(best[1] if best else long_)

    # 2. join each end of the kept axes to the best-ranked target
    axis_geoms = [shapely.LineString([ax.a, ax.b]) for ax in chosen]
    targets = base + axis_geoms
    tree = shapely.STRtree(targets) if targets else None
    axis_keys = [[("axis", k, 0), ("axis", k, 1)] for k in range(n_box)]
    axis_xy = [[ax.a, ax.b] for ax in chosen]
    inserts = defaultdict(dict)  # target index -> {key: (station, xy)}
    connectors: list[Line] = []
    joined = [0] * n_box
    for k, ax in enumerate(chosen):
        a, b = np.asarray(ax.a), np.asarray(ax.b)
        t = (b - a) / max(float(np.hypot(*(b - a))), 1e-12)
        skip = {int(i) for i in tree.query(cores[k], predicate="intersects")} if tree else set()
        skip = {i for i in skip if targets[i].geom_type != "Point"}
        for end, p in enumerate((ax.a, ax.b)):
            cand = (
                _candidates(p, off + k, targets, tree, skip, join_m, t if ranking == "oriented" else None)
                if tree
                else []
            )
            if not cand:
                continue
            joined[k] += 1
            _, d, i, q = cand[0]
            g = targets[i]
            if g.geom_type == "Point":
                key = approaches[i][1]
            else:
                line_xy = shapely.get_coordinates(g)
                line_keys = context[i].keys if i < off else axis_keys[i - off]
                hit = np.flatnonzero(np.hypot(*(line_xy - np.asarray(q)).T) <= EPS)
                if len(hit):
                    q, key = (float(line_xy[hit[0], 0]), float(line_xy[hit[0], 1])), line_keys[hit[0]]
                else:
                    key = ("join", i, q)
                    inserts[i][key] = (float(g.project(shapely.Point(q))), q)
            if d > EPS:
                connectors.append(Line(np.asarray([p, q], dtype=float), (axis_keys[k][end], key), True))
            else:
                axis_xy[k][end], axis_keys[k][end] = q, key

    lines = []
    for i, line in enumerate(context):
        lines.append(_insert(line, inserts.get(i)) if base_lines else line)
    for k in range(n_box):
        axis = Line(np.asarray(axis_xy[k], dtype=float), tuple(axis_keys[k]), True)
        lines.append(_insert(axis, inserts.get(off + k)))
    return Attachment(lines + connectors, chosen, joined)


def _insert(line: Line, points: dict | None) -> Line:
    """`line` with new vertices at the given stations (joining points), in order along it."""
    if not points:
        return line
    step = np.hypot(*np.diff(line.xy, axis=0).T)
    stations = np.r_[0.0, np.cumsum(step)]
    items = [
        (float(s), 0, tuple(xy), key)
        for s, xy, key in zip(stations, line.xy.tolist(), line.keys, strict=True)
    ]
    items += [(s, 1, q, key) for key, (s, q) in points.items()]
    items.sort(key=lambda it: (it[0], it[1]))
    xy = [it[2] for it in items]
    keys = [it[3] for it in items]
    return Line(np.asarray(xy, dtype=float), tuple(keys), line.deck)
