"""Layer-aware network, graph, placing and matching (offline, tiny fixtures)."""

import numpy as np
import pytest
from shapely.geometry import box

from bd_hot.road_graph import (
    Way,
    build_graph,
    find_bridges,
    layer_network,
    lines_from_ways,
    path_lengths,
    place,
)
from bd_hot.topo import matched


def graph_of(ways, area=None, **kw):
    pieces, counts = layer_network(lines_from_ways(ways), area)
    return build_graph(pieces, **kw), counts


def route(g, p, q):
    """Route length between the nodes at coordinates p and q."""
    i = int(np.flatnonzero(np.hypot(*(g.xy - p).T) < 1e-9)[0])
    j = int(np.flatnonzero(np.hypot(*(g.xy - q).T) < 1e-9)[0])
    return float(path_lengths(g.full, [i], columns=[j])[0, 0])


def overpass_ways():
    """Road B (x = 0) on a deck over road A (y = 0), no shared node; ramps join them 100 m out."""
    return [
        Way([(-300, 0), (-100, 0), (100, 0), (300, 0)]),
        Way([(0, 15), (0, 100), (0, 300)]),
        Way([(0, -300), (0, -100), (0, -15)]),
        Way([(100, 0), (0, 100)]),
        Way([(-100, 0), (0, -100)]),
        Way([(0, -15), (0, 15)], bridge=True),
    ]


def test_crossing_lines_without_a_shared_vertex_stay_apart():
    g, _ = graph_of(overpass_ways())
    # road A has a control point at (0, 0) and the deck a sample there: interpolated points are never shared
    assert (np.hypot(*g.xy.T) < 1e-9).sum() == 2
    # from A to B the route goes by the ramp (70 + 141.4 m), not through a junction at the crossing (130 m)
    assert route(g, (30, 0), (0, 100)) == pytest.approx(70 + np.hypot(100, 100))


def test_node_ids_decide_over_coordinates():
    # two ways cross at (0, 0); both have a vertex there
    a = [(-50, 0), (0, 0), (50, 0)]
    b = [(0, -50), (0, 0), (0, 50)]
    apart, _ = graph_of([Way(a, nodes=(1, 2, 3)), Way(b, nodes=(4, 5, 6))])
    joined, _ = graph_of([Way(a, nodes=(1, 2, 3)), Way(b, nodes=(4, 2, 6))])
    assert route(apart, (-50, 0), (0, 50)) == np.inf
    assert route(joined, (-50, 0), (0, 50)) == pytest.approx(100)
    # without ids, equal coordinates join
    coords, _ = graph_of([Way(a), Way(b)])
    assert route(coords, (-50, 0), (0, 50)) == pytest.approx(100)


def test_clipping_keeps_each_line_apart():
    g, _ = graph_of(overpass_ways(), box(-50, -50, 50, 50))
    assert g.xy[:, 0].min() >= -50 - 1e-9 and g.xy[:, 1].max() <= 50 + 1e-9
    assert route(g, (30, 0), (0, 50)) == np.inf  # the ramps are outside the area


def test_cleaning_removes_noise_but_never_a_deck():
    # a 0.97 m bent bridge and a 0.95 m ford between the same two nodes: a 1.92 m bubble
    ways = [
        Way([(-100, 0), (0, 0)]),
        Way([(0.95, 0), (100, 0)]),
        Way([(0, 0), (0.95, 0)]),
        Way([(0, 0), (0.475, 0.1), (0.95, 0)], bridge=True),
    ]
    g, counts = graph_of(ways)
    assert counts["decks_kept"] == 1
    assert len(find_bridges(g)) == 1
    # the same bubble without the bridge flag loses its longer side
    plain = ways[:3] + [Way(ways[3].coords)]
    _, counts = graph_of(plain)
    assert counts["loops"] == 1
    # a 1.5 m spur at a junction and a 3 m isolated fragment are removed
    noisy = [
        Way([(-100, 0), (0, 0), (100, 0)]),
        Way([(0, -100), (0, 0)]),
        Way([(0, 0), (0, 1.5)]),
        Way([(50, 50), (53, 50)]),
    ]
    _, counts = graph_of(noisy)
    assert counts["spurs"] == 1 and counts["pieces"] == 1


def test_bridges_ends_and_classes():
    g, _ = graph_of(overpass_ways())
    (b,) = find_bridges(g)
    assert b.kind == "crossing" and len(b.ends) == 2 and b.span == pytest.approx(30)
    # a 1 m bridge joins two places that are already one
    tiny = [Way([(0, -100), (0, -0.5)]), Way([(0, 0.5), (0, 100)]), Way([(0, -0.5), (0, 0.5)], bridge=True)]
    g, _ = graph_of(tiny)
    assert find_bridges(g, min_crossing_m=2.0)[0].kind == "collapsed"
    # a deck with a dead end has fewer than two ends
    loose = [Way([(0, -100), (0, -15)]), Way([(0, -15), (0, 15)], bridge=True)]
    g, _ = graph_of(loose)
    assert find_bridges(g)[0].kind == "loose"


def test_place_splits_edges_and_prefers_roads_on_ties():
    g, _ = graph_of(overpass_ways(), control_m=1000.0, sample_m=1000.0)
    matrix, nodes = place(g, [(37.3, 1.0), (0.0, 0.0), (500.0, 0.0)], 4.0)
    assert nodes[2] == -1
    # (37.3, 1) splits an edge of road A: one new node, joined to both ends of that edge
    assert nodes[0] == len(g.xy) and matrix.shape[0] == len(g.xy) + 1
    assert matrix[nodes[0]].sum() == pytest.approx(100.0)
    # (0, 0) is a node of road A and a node of the deck (two samples, never shared): it goes on the road
    assert int(nodes[1]) in np.flatnonzero(~g.inside_deck) and abs(g.xy[nodes[1]]).sum() < 1e-9


def test_matching_is_one_to_one_and_maximum():
    holes = [(0, 0), (3, 0)]
    # a greedy match of the first marble to the first hole would leave the second hole unmatched
    marbles = [(1.5, 0), (-2.5, 0)]
    assert matched(holes, marbles, 4.0) == 2
    assert matched(holes, [(1.5, 0)], 4.0) == 1
    assert matched(holes, [(10, 0)], 4.0) == 0
    assert matched([], marbles, 4.0) == 0


def test_way_checks_its_input():
    with pytest.raises(ValueError):
        Way([(0, 0)])
    with pytest.raises(ValueError):
        Way([(0, 0), (1, 1)], nodes=(1,))
    with pytest.raises(ValueError):
        Way([(0, 0), (np.nan, 1)])
