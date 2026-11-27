"""Layer-aware road network, its routing graph, the bridges in it, and the placing of points on it.

Theory. A road map is a graph: roads are edges, and a traveller can turn only where two roads share a node. A bridge carries
one road over water or over another road without a junction, so two lines that cross on a 2-D map must not be joined just
because they cross. OSM records the difference: ways that meet share a node id, a bridge passing over a road does not, and
SpaceNet's labelling rules ask the same of road labels (overpasses "should not share a point of connection", Van Etten et al.
2018, appendix B). Here lines are joined only at shared node ids, or at equal vertex coordinates for lines that carry no ids
(predicted roads and axes). That is "layer-aware" noding, against "planar" noding, which joins every crossing.

Everything is in metres in a projected CRS. Needs the ``eval`` extra (scipy, shapely).
"""

import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

EPS = 1e-6  # metres: two points closer than this are one place. Far above float64 rounding of UTM coordinates
# (about 2e-10 m at 2,000 km) and far below any road feature.
MAX_PASSES = 100  # cleaning passes before giving up; a real network settles in two or three
BATCH = 32  # Dijkstra sources per call: memory stays at BATCH x nodes distances (128 MB for 500,000 nodes)


@dataclass(frozen=True, eq=False)
class Way:
    """One input line: vertex coordinates (metres), optional OSM node ids (one per vertex), and the bridge flag."""

    coords: np.ndarray
    nodes: tuple[int, ...] | None = None
    bridge: bool = False

    def __post_init__(self) -> None:
        xy = np.asarray(self.coords, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
            raise ValueError("a way needs at least two (x, y) vertices")
        if not np.isfinite(xy).all():
            raise ValueError("way coordinates must be finite")
        object.__setattr__(self, "coords", xy)
        if self.nodes is not None:
            nodes = tuple(int(n) for n in self.nodes)
            if len(nodes) != len(xy):
                raise ValueError(f"{len(nodes)} node ids for {len(xy)} vertices")
            object.__setattr__(self, "nodes", nodes)


@dataclass(frozen=True, eq=False)
class Line:
    """A line of a network being built: vertices, one identity key per vertex (lines meet where keys are equal), deck flag."""

    xy: np.ndarray
    keys: tuple
    deck: bool = False

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.xy, axis=0).T).sum())


def node_key(node_id: int) -> tuple:
    """Identity of an OSM node: two ways meet here only if both carry this id."""
    return ("n", int(node_id))


def coord_key(x: float, y: float) -> tuple:
    """Identity of a vertex without a node id: its coordinates (the fallback for predicted lines)."""
    return ("c", float(x), float(y))


def lines_from_ways(ways) -> list[Line]:
    """Keyed lines from ways: by node id where given, by coordinates otherwise."""
    out = []
    for w in ways:
        if w.nodes is not None:
            keys = tuple(node_key(n) for n in w.nodes)
        else:
            keys = tuple(coord_key(x, y) for x, y in w.coords.tolist())
        out.append(Line(w.coords, keys, bool(w.bridge)))
    return out


# --------------------------------------------------------------------------------------------------- layer-aware network
class _Keys:
    """Union-find over vertex keys. Two vertices of one line at the same coordinates are one place even with two ids."""

    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, k):
        root = k
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(k, k) != root:
            self.parent[k], k = root, self.parent[k]
        return root

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb, key=repr)] = min(ra, rb, key=repr)


def _dedupe(lines: list[Line]) -> list[Line]:
    """Consecutive vertices at equal coordinates become one vertex (their keys are united everywhere)."""
    keys = _Keys()
    for line in lines:
        same = np.flatnonzero((np.diff(line.xy, axis=0) == 0).all(axis=1))
        for k in same.tolist():
            keys.union(line.keys[k], line.keys[k + 1])
    out = []
    for line in lines:
        ks = [keys.find(k) for k in line.keys]
        keep = np.r_[True, ~(np.diff(line.xy, axis=0) == 0).all(axis=1)]
        xy = line.xy[keep]
        if len(xy) >= 2:
            out.append(Line(xy, tuple(k for k, f in zip(ks, keep.tolist(), strict=True) if f), line.deck))
    return out


def _clip(lines: list[Line], area) -> list[Line]:
    """Each line clipped to the area on its own (no union, so crossings stay unjoined). A point where a line leaves the
    area gets a key of its own: it is a dead end, never a junction."""
    if area is None or not lines:
        return list(lines)
    shapely.prepare(area)
    geoms = shapely.linestrings(
        np.concatenate([line.xy for line in lines]),
        indices=np.repeat(np.arange(len(lines)), [len(line.xy) for line in lines]),
    )
    inside = shapely.contains(area, geoms)
    cut = itertools.count()
    out = []
    for line, whole in zip(lines, inside.tolist(), strict=True):
        if whole:
            out.append(line)
        else:
            out.extend(_clip_line(line, area, cut))
    return out


def _clip_line(line: Line, area, cut) -> list[Line]:
    xy, keys = line.xy, line.keys
    segs = shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))
    whole = shapely.contains(area, segs).tolist()
    out: list[Line] = []
    cur_xy: list = []
    cur_keys: list = []

    def close() -> None:
        if len(cur_xy) >= 2:
            out.append(Line(np.asarray(cur_xy, dtype=float), tuple(cur_keys), line.deck))
        cur_xy.clear()
        cur_keys.clear()

    for k, inside in enumerate(whole):
        a, b = xy[k], xy[k + 1]
        if inside:
            if not cur_xy:
                cur_xy.append(a)
                cur_keys.append(keys[k])
            cur_xy.append(b)
            cur_keys.append(keys[k + 1])
            continue
        d = b - a
        seg_len = float(np.hypot(*d))
        spans = []
        for g in shapely.get_parts(shapely.intersection(segs[k], area)):
            if g.geom_type != "LineString" or g.length <= 0:
                continue
            c = shapely.get_coordinates(g)
            p, q = c[0], c[-1]
            tp, tq = float((p - a) @ d) / seg_len**2, float((q - a) @ d) / seg_len**2
            spans.append((tp, tq, p, q) if tp <= tq else (tq, tp, q, p))
        spans.sort(key=lambda s: s[0])
        if not spans:
            close()
            continue
        for t0, t1, p, q in spans:
            at_a = t0 * seg_len <= EPS
            at_b = (1 - t1) * seg_len <= EPS
            if not (at_a and cur_xy):
                close()
                cur_xy.append(a if at_a else p)
                cur_keys.append(keys[k] if at_a else ("cut", next(cut)))
            if at_b:
                cur_xy.append(b)
                cur_keys.append(keys[k + 1])
            else:
                cur_xy.append(q)
                cur_keys.append(("cut", next(cut)))
                close()
    close()
    return out


def _split(lines: list[Line]) -> list[Line]:
    """Every line split at each vertex whose key occurs more than once over all lines: lines then meet only at their ends."""
    count = Counter(k for line in lines for k in line.keys)
    out = []
    for line in lines:
        start = 0
        for k in range(1, len(line.keys) - 1):
            if count[line.keys[k]] > 1:
                out.append(Line(line.xy[start : k + 1], line.keys[start : k + 1], line.deck))
                start = k
        out.append(Line(line.xy[start:], line.keys[start:], line.deck))
    return out


def _merge(pieces: list[Line]) -> list[Line]:
    """Pieces meeting two at a node (and of the same kind, deck or road) joined into one: a road between junctions is one
    piece, whatever the number of ways it was drawn with. The cleaning rules then measure roads, not ways."""
    ends = defaultdict(list)
    for i, p in enumerate(pieces):
        ends[p.keys[0]].append(i)
        ends[p.keys[-1]].append(i)

    def follow(i: int, key):
        e = ends[key]
        if len(e) != 2 or e[0] == e[1]:
            return None
        j = e[1] if e[0] == i else e[0]
        return j if not used[j] and pieces[j].deck == pieces[i].deck else None

    used = [False] * len(pieces)
    out = []
    for i, p in enumerate(pieces):
        if used[i]:
            continue
        used[i] = True
        xy, keys = [p.xy], list(p.keys)
        for forward in (True, False):
            cur, key = i, keys[-1] if forward else keys[0]
            while (j := follow(cur, key)) is not None:
                used[j] = True
                q = pieces[j]
                jxy, jkeys = (q.xy, list(q.keys)) if q.keys[0] == key else (q.xy[::-1], list(q.keys[::-1]))
                if forward:
                    xy.append(jxy[1:])
                    keys.extend(jkeys[1:])
                    key = keys[-1]
                else:
                    xy.insert(0, jxy[::-1][:-1])
                    keys[:0] = jkeys[::-1][:-1]
                    key = keys[0]
                cur = j
        out.append(Line(np.concatenate(xy), tuple(keys), p.deck))
    return out


def _clean_pass(pieces: list[Line], loop_m: float, spur_m: float, piece_m: float, counts: dict, kept: set):
    """One pass of the cleaning rules; None when nothing was removed. A deck piece is never removed (`kept` records it)."""
    length = [p.length for p in pieces]
    degree = Counter(k for p in pieces for k in (p.keys[0], p.keys[-1]))
    remove: dict[int, str] = {}

    def drop(i: int, rule: str) -> None:
        if pieces[i].deck:
            kept.add(pieces[i].keys)
        else:
            remove.setdefault(i, rule)

    # loops and bubbles: a closed piece, or two pieces between the same two nodes, together shorter than loop_m
    bubbles = defaultdict(list)
    for i, p in enumerate(pieces):
        a, b = p.keys[0], p.keys[-1]
        if a == b:
            if length[i] < loop_m:
                drop(i, "loops")
        else:
            bubbles[frozenset((a, b))].append(i)
    for group in bubbles.values():
        if len(group) > 1:
            group = sorted(group, key=lambda i: (length[i], i))
            for i in group[1:]:
                if length[group[0]] + length[i] < loop_m:
                    drop(i, "loops")
    # spurs: a dead end shorter than spur_m hanging from a junction
    for i, p in enumerate(pieces):
        da, db = degree[p.keys[0]], degree[p.keys[-1]]
        if (
            length[i] < spur_m
            and p.keys[0] != p.keys[-1]
            and ((da == 1 and db >= 3) or (db == 1 and da >= 3))
        ):
            drop(i, "spurs")
    # pieces: connected parts of the network shorter than piece_m in all
    keys = _Keys()
    for p in pieces:
        keys.union(p.keys[0], p.keys[-1])
    total = Counter()
    for i, p in enumerate(pieces):
        total[keys.find(p.keys[0])] += length[i]
    for i, p in enumerate(pieces):
        if total[keys.find(p.keys[0])] < piece_m:
            drop(i, "pieces")
    if not remove:
        return None
    for rule in remove.values():
        counts[rule] += 1
    return [p for i, p in enumerate(pieces) if i not in remove]


def layer_network(
    lines: list[Line], area=None, *, loop_m: float = 2.0, spur_m: float = 2.0, piece_m: float = 5.0
):
    """The layer-aware network of `lines` inside `area` (a shapely polygon, or None for no clipping).

    1. Clip each line to the area on its own. 2. Split each line at every vertex it shares (same key) with another line or
    with itself. 3. Clean: loops and bubbles under `loop_m`, dead-end spurs under `spur_m` and isolated parts under `piece_m`
    are removed, and roads meeting two at a node are merged, until nothing changes. The rules look only at line ends, so
    they never join crossing lines. 4. Decks are protected: no rule removes a deck piece, so a short bridge always survives.

    The defaults treat features under 2 m as digitising noise (a loop or spur shorter than a lane is not a road) and
    fragments under 5 m (about one car length) as clipping debris. Returns (pieces, counts of removals by rule).
    """
    counts = {"loops": 0, "spurs": 0, "pieces": 0, "decks_kept": 0}
    current = _merge(_split(_dedupe(_clip(_dedupe(list(lines)), area))))
    kept: set = set()
    for _ in range(MAX_PASSES):
        cleaned = _clean_pass(current, loop_m, spur_m, piece_m, counts, kept)
        if cleaned is None:
            break
        current = _merge(cleaned)
    else:
        raise ValueError("the network did not settle within the cleaning passes")
    counts["decks_kept"] = len(kept)
    return current, counts


# ---------------------------------------------------------------------------------------------------------------- graph
def adjacency(n: int, u, v, w) -> csr_matrix:
    """Symmetric sparse adjacency (both directions stored, so Dijkstra can run as directed, which is faster)."""
    u, v, w = np.asarray(u, dtype=np.intp), np.asarray(v, dtype=np.intp), np.asarray(w, dtype=float)
    return coo_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()


@dataclass(eq=False)
class RoadGraph:
    """Routing graph of a network: nodes (vertices, control points, TOPO samples), weighted edges with a deck flag."""

    xy: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    deck: np.ndarray
    control: np.ndarray
    sample: np.ndarray
    keys: list  # vertex key per node; None for an interpolated point
    full: csr_matrix = field(init=False)
    context: csr_matrix = field(init=False)
    inside_deck: np.ndarray = field(init=False)
    _tree: object = field(init=False, default=None)

    def __post_init__(self) -> None:
        n = len(self.xy)
        self.full = adjacency(n, self.u, self.v, self.w)
        road = ~self.deck
        self.context = adjacency(n, self.u[road], self.v[road], self.w[road])
        on_deck, on_road = np.zeros(n, bool), np.zeros(n, bool)
        on_deck[self.u[self.deck]] = on_deck[self.v[self.deck]] = True
        on_road[self.u[road]] = on_road[self.v[road]] = True
        self.inside_deck = on_deck & ~on_road

    @property
    def edge_tree(self) -> shapely.STRtree:
        if self._tree is None:
            self._tree = shapely.STRtree(
                shapely.linestrings(np.stack([self.xy[self.u], self.xy[self.v]], axis=1))
            )
        return self._tree


def build_graph(
    pieces: list[Line], *, control_m: float = 10.0, sample_m: float = 2.0, max_nodes: int = 500_000
) -> RoadGraph:
    """Graph of a cleaned network. Only vertices are shared between pieces (by key); a control point or sample
    interpolated inside a piece belongs to that piece alone, even where another piece passes through the same coordinates
    (sharing interpolated points by coordinates would join an overpass wherever two such points coincide).

    Control points (APLS candidates, TOPO origins) are spread evenly at most `control_m` apart, ends included. Samples (TOPO
    holes and marbles) sit at the centres of equal steps of at most `sample_m`, so none falls on a junction twice.
    """
    node_of: dict = {}
    xy: list = []
    keys: list = []
    eu: list = []
    ev: list = []
    ew: list = []
    ed: list = []
    control: list = []
    sample: list = []
    for p in pieces:
        step = np.hypot(*np.diff(p.xy, axis=0).T)
        stations = np.r_[0.0, np.cumsum(step)]
        length = float(stations[-1])
        if length <= 0:
            continue
        control_at = np.linspace(0.0, length, max(1, math.ceil(length / control_m)) + 1)
        n_samples = max(1, math.ceil(length / sample_m))
        sample_at = (np.arange(n_samples) + 0.5) * (length / n_samples)
        at = np.unique(np.r_[stations, control_at, sample_at])
        is_vertex = np.isin(at, stations)
        vx = np.interp(at, stations, p.xy[:, 0])
        vy = np.interp(at, stations, p.xy[:, 1])
        where = np.searchsorted(stations, at[is_vertex])
        vx[is_vertex], vy[is_vertex] = p.xy[where, 0], p.xy[where, 1]
        vkeys = iter([p.keys[k] for k in where.tolist()])
        ids = np.empty(len(at), dtype=np.intp)
        for k, (x, y, vert) in enumerate(zip(vx.tolist(), vy.tolist(), is_vertex.tolist(), strict=True)):
            if vert:
                key = next(vkeys)
                i = node_of.get(key)
                if i is None:
                    i = node_of[key] = len(xy)
                    xy.append((x, y))
                    keys.append(key)
            else:
                i = len(xy)
                xy.append((x, y))
                keys.append(None)
            ids[k] = i
        if len(xy) > max_nodes:
            raise ValueError(f"more than max_graph_nodes = {max_nodes} graph nodes")
        good = ids[:-1] != ids[1:]
        eu.append(ids[:-1][good])
        ev.append(ids[1:][good])
        ew.append(np.diff(at)[good])
        ed.append(np.full(int(good.sum()), p.deck))
        control.append(ids[np.searchsorted(at, control_at)])
        sample.append(ids[np.searchsorted(at, sample_at)])
    cat = lambda parts, dt: np.concatenate(parts).astype(dt) if parts else np.zeros(0, dt)
    return RoadGraph(
        np.asarray(xy, dtype=float).reshape(-1, 2),
        cat(eu, np.intp),
        cat(ev, np.intp),
        cat(ew, float),
        cat(ed, bool),
        np.unique(cat(control, np.intp)),
        np.unique(cat(sample, np.intp)),
        keys,
    )


# -------------------------------------------------------------------------------------------------------------- routing
def path_lengths(matrix: csr_matrix, sources, *, limit: float = np.inf, columns=None) -> np.ndarray:
    """Shortest route lengths from `sources` (rows) to every node or to `columns`, inf beyond `limit`; in batches."""
    sources = np.asarray(sources, dtype=np.intp)
    width = matrix.shape[0] if columns is None else len(columns)
    if not len(sources):
        return np.zeros((0, width))
    rows = []
    for k in range(0, len(sources), BATCH):
        d = dijkstra(matrix, directed=True, indices=sources[k : k + BATCH], limit=limit)
        rows.append(d if columns is None else d[:, columns])
    return np.vstack(rows)


def place(
    graph: RoadGraph, points, tolerance: float, *, deck_first: bool = False
) -> tuple[csr_matrix, np.ndarray]:
    """Each point put on the nearest edge of `graph` within `tolerance`; the edge is split at the projection, so the point
    becomes a node (SpaceNet's insertion of control points into the proposal graph). A 2-D map cannot tell which of two
    equally near edges is the right layer, so ties go to the same kind of edge the point came from: a road edge first for
    road points (a point on a road under a deck stays on the road), a deck edge first with `deck_first` (bridge ends: an
    end under the overlapping end of a too-long predicted deck goes on that deck); then to the lower edge index.

    Returns the full adjacency with the new nodes appended after the existing ones, and the node of each point (-1: no edge
    within the tolerance).
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.full(len(pts), -1, dtype=np.intp)
    n = len(graph.xy)
    if not len(pts) or not len(graph.u):
        return graph.full, out
    pi, ei = graph.edge_tree.query(shapely.points(pts), predicate="dwithin", distance=tolerance)
    if not len(pi):
        return graph.full, out
    a, b = graph.xy[graph.u[ei]], graph.xy[graph.v[ei]]
    d = b - a
    l2 = (d * d).sum(axis=1)
    t = np.clip(((pts[pi] - a) * d).sum(axis=1) / np.where(l2 > 0, l2, 1.0), 0.0, 1.0)
    dist = np.hypot(*(pts[pi] - (a + t[:, None] * d)).T)
    order = np.lexsort((dist, pi))
    pi, ei, t, dist = pi[order], ei[order], t[order], dist[order]
    first = np.r_[True, pi[1:] != pi[:-1]]
    group = np.cumsum(first) - 1
    near = dist <= dist[first][group] + EPS
    pi, ei, t = pi[near], ei[near], t[near]
    order = np.lexsort((ei, graph.deck[ei] != deck_first, pi))
    pi, ei, t = pi[order], ei[order], t[order]
    first = np.r_[True, pi[1:] != pi[:-1]]
    pi, ei, t = pi[first], ei[first], t[first]
    length = graph.w[ei]
    at_u = t * length <= EPS
    at_v = ~at_u & ((1 - t) * length <= EPS)
    out[pi[at_u]] = graph.u[ei[at_u]]
    out[pi[at_v]] = graph.v[ei[at_v]]
    inner = ~(at_u | at_v)
    if not inner.any():
        return graph.full, out
    split = defaultdict(list)
    for p, e, s in zip(pi[inner].tolist(), ei[inner].tolist(), (t * length)[inner].tolist(), strict=True):
        split[e].append((s, p))
    keep = np.ones(len(graph.u), bool)
    nu, nv, nw = [], [], []
    m = n
    for e, items in sorted(split.items()):
        keep[e] = False
        items.sort()
        chain, stations = [int(graph.u[e])], [0.0]
        for s, p in items:
            if s - stations[-1] > EPS or len(chain) == 1:
                chain.append(m)
                stations.append(s)
                m += 1
            out[p] = chain[-1]
        chain.append(int(graph.v[e]))
        stations.append(float(graph.w[e]))
        nu.extend(chain[:-1])
        nv.extend(chain[1:])
        nw.extend(np.diff(stations).tolist())
    u = np.r_[graph.u[keep], np.asarray(nu, dtype=np.intp)]
    v = np.r_[graph.v[keep], np.asarray(nv, dtype=np.intp)]
    w = np.r_[graph.w[keep], np.asarray(nw, dtype=float)]
    return adjacency(m, u, v, w), out


# -------------------------------------------------------------------------------------------------------------- bridges
@dataclass(eq=False)
class Bridge:
    """A connected component of deck edges, with its ends (deck nodes that also touch a road edge)."""

    nodes: np.ndarray
    ends: np.ndarray
    delta: np.ndarray  # route lengths between ends along the deck only (ends x ends)
    length: float  # total deck length
    centre: tuple[float, float]
    crossing: tuple[int, int] | None  # positions in `ends` of the pair farthest apart along the deck
    kind: str  # "loose" (fewer than two ends), "collapsed" (crossing ends under min_crossing_m apart) or "crossing"

    @property
    def span(self) -> float:
        """Deck route length of the crossing (0 without one)."""
        return float(self.delta[self.crossing]) if self.crossing else 0.0


def find_bridges(graph: RoadGraph, min_crossing_m: float = 2.0) -> list[Bridge]:
    """The bridges of a graph. Several bridge ways of one viaduct form one bridge; twin decks that do not touch are two.
    A bridge whose crossing ends are less than `min_crossing_m` apart (in a straight line) is "collapsed": it joins two
    places that are already one, so it is not a crossing."""
    if not graph.deck.any():
        return []
    n = len(graph.xy)
    du, dv, dw = graph.u[graph.deck], graph.v[graph.deck], graph.w[graph.deck]
    dm = adjacency(n, du, dv, dw)
    _, label = connected_components(dm, directed=False)
    on_deck = np.zeros(n, bool)
    on_deck[du] = on_deck[dv] = True
    end_node = on_deck & ~graph.inside_deck
    deck_nodes = np.flatnonzero(on_deck)
    order = np.argsort(label[deck_nodes], kind="stable")
    deck_nodes = deck_nodes[order]
    cuts = np.flatnonzero(np.diff(label[deck_nodes])) + 1
    edge_label = label[du]
    out = []
    for nodes in np.split(deck_nodes, cuts):
        ends = nodes[end_node[nodes]]
        delta = path_lengths(dm, ends, columns=ends)
        crossing, kind = None, "loose"
        if len(ends) >= 2:
            k = np.unravel_index(int(np.argmax(np.where(np.isfinite(delta), delta, -1.0))), delta.shape)
            i, j = sorted((int(k[0]), int(k[1])))
            crossing = (i, j)
            gap = float(np.hypot(*(graph.xy[ends[i]] - graph.xy[ends[j]])))
            kind = "collapsed" if gap < min_crossing_m else "crossing"
        c = graph.xy[nodes].mean(axis=0)
        out.append(
            Bridge(
                nodes,
                ends,
                delta,
                float(dw[edge_label == label[nodes[0]]].sum()),
                (float(c[0]), float(c[1])),
                crossing,
                kind,
            )
        )
    return out


def near_ends(graph: RoadGraph, bridge: Bridge, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Route lengths from the bridge's ends along the context graph (no deck crossed, this one's or another's), up to
    `radius`, and the control points within `radius` of an end that are not inside a deck: the bridge's own banks."""
    d = path_lengths(graph.context, bridge.ends, limit=radius + EPS)
    ctrl = graph.control[~graph.inside_deck[graph.control]]
    return d, ctrl[(d[:, ctrl] <= radius + EPS).any(axis=0)]


def via_deck(d_u: np.ndarray, delta: np.ndarray, d_v: np.ndarray) -> np.ndarray:
    """min over ends i != j of d_u[:, i] + delta[i, j] + d_v[:, j]: the shortest route that goes over the deck."""
    k = delta.shape[0]
    best = np.full((d_u.shape[0], d_v.shape[0]), np.inf)
    for i in range(k):
        for j in range(k):
            if i != j:
                best = np.minimum(best, d_u[:, i][:, None] + delta[i, j] + d_v[:, j][None, :])
    return best
