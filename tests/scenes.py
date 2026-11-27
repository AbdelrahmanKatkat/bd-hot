"""Tiny synthetic scenes for the bridge network metrics (metres, no node ids: lines join at equal vertex coordinates).

Ground roads are noded among themselves; bridge ways share only their end vertices with the approach roads, so a road
passing under a bridge has no junction with it.
"""

import numpy as np
import shapely
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, Point, box

from bd_hot.road_graph import Way


def axis_box(a, b, width: float) -> shapely.Polygon:
    """The oriented box of an axis segment and a width."""
    return LineString([a, b]).buffer(width / 2, cap_style="flat")


def _with_vertices(line: LineString, points) -> LineString:
    """`line` with extra vertices at `points` (which lie on it)."""
    coords = [tuple(c) for c in line.coords]
    extra = [(line.project(Point(p)), tuple(p)) for p in points if tuple(p) not in coords]
    if not extra:
        return line
    stations = [line.project(Point(c)) for c in coords]
    merged = sorted([(s, c) for s, c in zip(stations, coords, strict=True)] + extra)
    return LineString([c for _, c in merged])


class Scene:
    def __init__(self, name, ground, bridges, area, width=8.0):
        """ground: polylines (noded here); bridges: structures, each a list of ways (polylines)."""
        self.name = name
        noded = list(shapely.get_parts(shapely.union_all([LineString(p) for p in ground]))) if ground else []
        ends = [tuple(map(float, w[k])) for ways in bridges for w in ways for k in (0, -1)]
        noded = [_with_vertices(g, [e for e in ends if g.distance(Point(e)) < 1e-9]) for g in noded]
        self.ways = [Way(np.asarray(g.coords)) for g in noded]
        self.structures = []
        for ways in bridges:
            ids = []
            for w in ways:
                ids.append(len(self.ways))
                self.ways.append(Way(np.asarray(w, dtype=float), bridge=True))
            self.structures.append(ids)
        self.area = area
        self.width = width

    def axis(self, k):
        """(a, b) of structure k: first and last point of its ways (straight bridges)."""
        ways = [LineString(self.ways[i].coords) for i in self.structures[k]]
        merged = shapely.line_merge(shapely.MultiLineString(ways))
        line = merged if merged.geom_type == "LineString" else ways[0]
        return np.asarray(line.coords[0]), np.asarray(line.coords[-1])

    def boxes(self, *, keep=None, shift=0.0, angle=0.0, cut_a=0.0, cut_b=0.0, width=None):
        out = []
        for k in range(len(self.structures)):
            if keep is not None and k not in keep:
                continue
            a, b = self.axis(k)
            t = (b - a) / np.hypot(*(b - a))
            poly = axis_box(tuple(a + t * cut_a), tuple(b - t * cut_b), width or self.width)
            c = poly.centroid
            if angle:
                poly = rotate(poly, angle, origin=(c.x, c.y))
            if shift:
                poly = translate(poly, *(np.array([-t[1], t[0]]) * shift))
            out.append(poly)
        return out


AREA = box(-320, -320, 320, 320)


def one_bridge():
    ground = [[(0, -300), (0, -20)], [(0, 20), (0, 300)], [(-300, -60), (300, -60)], [(-300, 60), (300, 60)]]
    return Scene("one bridge", ground, [[[(0, -20), (0, 20)]]], AREA)


def river():
    """The one-bridge scene without its bridge."""
    ground = [[(0, -300), (0, -20)], [(0, 20), (0, 300)], [(-300, -60), (300, -60)], [(-300, 60), (300, 60)]]
    return Scene("river without a bridge", ground, [], AREA)


def two_far():
    ground = [
        [(0, -300), (0, -20)],
        [(0, 20), (0, 300)],
        [(400, -300), (400, -20)],
        [(400, 20), (400, 300)],
        [(-300, -60), (700, -60)],
        [(-300, 60), (700, 60)],
    ]
    return Scene(
        "two bridges 400 m apart",
        ground,
        [[[(0, -20), (0, 20)]], [[(400, -20), (400, 20)]]],
        box(-320, -320, 720, 320),
    )


def twins(gap=15.0):
    ground = [
        [(0, -300), (0, -20)],
        [(0, 20), (0, 300)],
        [(gap, -300), (gap, -20)],
        [(gap, 20), (gap, 300)],
        [(-300, -60), (300, -60)],
        [(-300, 60), (300, 60)],
    ]
    return Scene(
        f"twin bridges {gap:g} m apart", ground, [[[(0, -20), (0, 20)]], [[(gap, -20), (gap, 20)]]], AREA
    )


def overpass(half=15.0):
    """Road B (x = 0) on a bridge over road A (y = 0), no junction; two ramps join them 100 m away."""
    ground = [
        [(-300, 0), (300, 0)],
        [(0, half), (0, 300)],
        [(0, -300), (0, -half)],
        [(100, 0), (0, 100)],
        [(-100, 0), (0, -100)],
    ]
    return Scene(f"overpass, deck {2 * half:g} m", ground, [[[(0, -half), (0, half)]]], AREA)


def viaduct():
    """A 300 m viaduct in three ways over two ground roads; a parallel road 200 m away joins the approaches far out."""
    ground = [
        [(0, -300), (0, -150)],
        [(0, 150), (0, 300)],
        [(-300, -100), (300, -100)],
        [(-300, 80), (300, 80)],
        [(200, -300), (200, 300)],
        [(0, 300), (200, 300)],
        [(0, -300), (200, -300)],
    ]
    ways = [[(0, -150), (0, -50)], [(0, -50), (0, 50)], [(0, 50), (0, 150)]]
    return Scene("viaduct 300 m, 3 ways", ground, [ways], AREA)


def grid_town(bridges_x=(-180, 0, 180)):
    """Streets every 60 m on both banks of a 60 m river; riverside streets at y = +-40; bridges 60 m plus approaches."""
    ground = []
    for sgn in (1, -1):
        for y in (40, 100, 160, 220, 280):
            ground.append([(-300, sgn * y), (300, sgn * y)])
        for x in range(-300, 301, 60):
            ground.append([(x, sgn * 40), (x, sgn * 280)])
    structures = []
    for x in bridges_x:
        ground.append([(x, 30), (x, 40)])
        ground.append([(x, -40), (x, -30)])
        structures.append([[(x, -30), (x, 30)]])
    return Scene("grid town, 3 bridges", ground, structures, box(-320, -300, 320, 300))


def under_abutment(inside=5.0):
    """Deck y -30..30; riverside roads at y = +-(30 - inside) pass under the deck near its ends (no junction); diagonal
    ramps join them to the main road 60 m away."""
    yr = 30 - inside
    ground = [
        [(0, 30), (0, 300)],
        [(0, -300), (0, -30)],
        [(-300, yr), (300, yr)],
        [(-300, -yr), (300, -yr)],
        [(-60, yr), (0, 90)],
        [(-60, -yr), (0, -90)],
    ]
    return Scene(
        f"riverside road under the deck, {inside:g} m inside its end", ground, [[[(0, -30), (0, 30)]]], AREA
    )


def t_head():
    """Bridge ends on riverside roads (T junctions at both ends)."""
    ground = [
        [(-300, 20), (300, 20)],
        [(-300, -20), (300, -20)],
        [(100, 20), (100, 300)],
        [(-100, -20), (-100, -300)],
    ]
    return Scene("T-junction bridge heads", ground, [[[(0, -20), (0, 20)]]], AREA)


def wide_short(length=8.0, width=20.0):
    """A wide road (one centreline) over a stream: deck `length` along the road, `width` across; another crossing 300 m
    away."""
    h = length / 2
    ground = [
        [(0, -300), (0, -h)],
        [(0, h), (0, 300)],
        [(300, -300), (300, 300)],
        [(0, -300), (300, -300)],
        [(0, 300), (300, 300)],
    ]
    return Scene(
        f"short wide bridge {length:g} x {width:g} m", ground, [[[(0, -h), (0, h)]]], AREA, width=width
    )


def dual_carriageway(gap=12.0):
    """Two one-way carriageways `gap` apart on one structure; they merge 80 m beyond each end."""
    g2 = gap / 2
    ground = [
        [(-g2, 20), (-g2, 100)],
        [(g2, 20), (g2, 100)],
        [(-g2, 100), (0, 120)],
        [(g2, 100), (0, 120)],
        [(0, 120), (0, 300)],
        [(-g2, -20), (-g2, -100)],
        [(g2, -20), (g2, -100)],
        [(-g2, -100), (0, -120)],
        [(g2, -100), (0, -120)],
        [(0, -120), (0, -300)],
        [(-300, 60), (300, 60)],
        [(-300, -60), (300, -60)],
    ]
    return Scene(
        f"dual carriageway, ways {gap:g} m apart",
        ground,
        [[[(-g2, -20), (-g2, 20)]], [[(g2, -20), (g2, 20)]]],
        AREA,
    )
