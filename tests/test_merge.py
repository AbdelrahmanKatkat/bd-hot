"""Cross-window duplicate suppression and fragment join, in metres (offline, synthetic boxes).

The seeded scene generator below is a compact copy of the research prototype ``m4_join.py`` (docs/postprocessing.md
3.5): truth bridges cut into pieces with per-piece jitter in angle, lateral offset, width and end position. The port of
the join was checked against the prototype on 300 scenes per case (scratch ``build_postprocess/parity_join.py``).
"""

import logging
import math

import numpy as np
import pytest

from bd_hot.merge import (
    CROSS_WINDOW_IOU,
    MAX_JOIN_BOXES,
    _reach_factor,
    fit_axis,
    join_fragments,
    suppress_duplicates,
)
from bd_hot.obb import batch_probiou, canonical, greedy_nms
from bd_hot.params import MergeParams

DEFAULT = MergeParams()
NO_EDGE_RULE = MergeParams(merge_requires_edge=False)


def _unit(t):
    return np.array([math.cos(t), math.sin(t)])


def _normal(t):
    return np.array([-math.sin(t), math.cos(t)])


def _pieces(cx, cy, length, width, theta, cuts, *, jitter_deg=(), lateral=()):
    """Cut a bridge at fractions ``cuts`` of its length; each cut is ``(fraction, gap_m)`` (negative gap = overlap)."""
    edges0, edges1 = [0.0], []
    for fraction, gap in cuts:
        edges1.append(fraction * length - gap / 2)
        edges0.append(fraction * length + gap / 2)
    edges1.append(length)
    out = []
    for k, (s0, s1) in enumerate(zip(edges0, edges1, strict=True)):
        mid = (s0 + s1) / 2 - length / 2
        off = lateral[k] if k < len(lateral) else 0.0
        c = np.array([cx, cy]) + _unit(theta) * mid + _normal(theta) * off
        t = theta + math.radians(jitter_deg[k] if k < len(jitter_deg) else 0.0)
        out.append([c[0], c[1], s1 - s0, width, t])
    return np.array(out)


# ---------------------------------------------------------------------------------------------- duplicates


def test_reach_bound_holds_on_random_pairs():
    rng = np.random.default_rng(0)
    k = _reach_factor(CROSS_WINDOW_IOU)
    assert k == pytest.approx(0.957, abs=1e-3)  # 1.01 x 0.9475
    lengths = rng.uniform(2, 500, (2000, 2))
    widths = lengths / rng.uniform(1, 30, (2000, 2))
    d = k * lengths.sum(1) / 2
    phi = rng.uniform(0, 2 * math.pi, 2000)
    a = np.column_stack(
        [np.zeros(2000), np.zeros(2000), lengths[:, 0], widths[:, 0], rng.uniform(0, math.pi, 2000)]
    )
    b = np.column_stack(
        [d * np.cos(phi), d * np.sin(phi), lengths[:, 1], widths[:, 1], rng.uniform(0, math.pi, 2000)]
    )
    iou = np.array([batch_probiou(a[i : i + 1], b[i : i + 1])[0, 0] for i in range(2000)])
    assert iou.max() <= CROSS_WINDOW_IOU


@pytest.mark.parametrize("seed", range(5))
def test_suppress_duplicates_equals_greedy_nms(seed):
    rng = np.random.default_rng(seed)
    n = 400
    centres = rng.uniform(0, 2000, (30, 2))[rng.integers(0, 30, n)] + rng.normal(0, 15, (n, 2))
    lengths = np.exp(rng.uniform(np.log(3), np.log(600), n))
    boxes = np.column_stack(
        [centres, lengths, lengths / rng.uniform(1, 15, n), rng.uniform(-math.pi, math.pi, n)]
    )
    scores = np.round(rng.uniform(0, 1, n), 2)  # ties: both keep the input order
    got = suppress_duplicates(boxes, scores)
    assert np.array_equal(got, greedy_nms(boxes, scores, CROSS_WINDOW_IOU))


def test_duplicates_from_two_windows_collapse_and_chains_keep_the_far_end():
    same = np.array([[0.0, 0.0, 300.0, 10.0, 0.30], [1.0, -0.5, 296.0, 10.5, 0.31]])
    assert suppress_duplicates(same, [0.8, 0.9]).tolist() == [1]
    # docs/postprocessing.md 1.5: A-B and B-C overlap, A-C does not; greedy NMS keeps A and C (Fast-NMS keeps A only)
    chain = np.array(
        [[0.0, 0.0, 100.0, 10.0, 0.0], [40.0, 0.0, 100.0, 10.0, 0.0], [80.0, 0.0, 100.0, 10.0, 0.0]]
    )
    assert suppress_duplicates(chain, [0.9, 0.8, 0.7]).tolist() == [0, 2]


def test_neighbours_are_not_suppressed():
    twins = np.array([[0.0, 0.0, 300.0, 12.0, 0.0], [0.0, 15.0, 300.0, 12.0, 0.0]])
    crossing = np.array([[0.0, 0.0, 300.0, 10.0, 0.0], [0.0, 0.0, 200.0, 10.0, math.pi / 2]])
    footbridge = np.array([[0.0, 0.0, 120.0, 10.0, 0.0], [0.0, 7.5, 120.0, 3.0, 0.0]])
    for pair in (twins, crossing, footbridge):
        assert len(suppress_duplicates(pair, [0.9, 0.8])) == 2


def test_suppress_duplicates_edge_cases():
    assert suppress_duplicates(np.zeros((0, 5)), np.zeros(0)).shape == (0,)
    with pytest.raises(ValueError, match="iou_threshold"):
        suppress_duplicates(np.zeros((1, 5)) + 1, [0.5], iou_threshold=0.0)


# ---------------------------------------------------------------------------------------------- join


def test_cut_bridge_is_joined_with_its_true_length_and_width():
    # 300 x 10 m bridge, cut at 45 % with 30 m seen by both windows; the pieces disagree by 6 degrees
    pieces = _pieces(50, 20, 300, 10, 0.4, [(0.45, -30)], jitter_deg=(3, -3), lateral=(0.8, -0.8))
    result = join_fragments(pieces, [0.7, 0.9], DEFAULT, edge=[True, True])
    assert len(result.boxes) == 1
    cx, cy, length, width, theta = result.boxes[0]
    assert length == pytest.approx(300, abs=3)
    # shapely.oriented_envelope of the union is 19.0 m wide here (measured)
    assert width == pytest.approx(10, abs=0.5)
    assert math.degrees(abs(theta - 0.4)) < 1.0
    assert np.hypot(cx - 50, cy - 20) < 2
    assert result.scores.tolist() == [0.9]
    assert sorted(result.members[0].tolist()) == [0, 1]


def test_bridge_cut_with_a_gap_and_in_four_pieces_is_one_box():
    pieces = _pieces(0, 0, 400, 12, 2.0, [(0.2, 8), (0.5, -20), (0.8, 5)], jitter_deg=(1, -2, 2, -1))
    result = join_fragments(pieces, [0.6, 0.8, 0.7, 0.5], DEFAULT, edge=[True] * 4)
    assert len(result.boxes) == 1
    assert result.boxes[0, 2] == pytest.approx(400, abs=3)


def test_parallel_twins_and_crossings_stay_apart():
    twins = np.vstack(
        [
            _pieces(0, 0, 300, 12, 0.0, [(0.5, -20)], jitter_deg=(1, -1)),
            _pieces(0, 20, 300, 12, 0.0, [(0.5, -20)], jitter_deg=(-1, 1)),
        ]
    )
    result = join_fragments(twins, [0.9, 0.8, 0.85, 0.75], DEFAULT, edge=[True] * 4)
    assert sorted(sorted(m.tolist()) for m in result.members) == [[0, 1], [2, 3]]
    crossing = np.array([[0.0, 0.0, 300.0, 10.0, 0.0], [0.0, 0.0, 200.0, 10.0, math.radians(20)]])
    assert len(join_fragments(crossing, [0.9, 0.8], DEFAULT).boxes) == 2


def test_width_ratio_keeps_a_footbridge_off_the_road_bridge():
    road = np.array([[0.0, 0.0, 120.0, 10.0, 0.0]])
    foot = np.array([[125.0, 0.0, 120.0, 3.0, 0.0]])  # in line, 5 m gap, 3.3 x narrower
    assert len(join_fragments(np.vstack([road, foot]), [0.9, 0.8], DEFAULT).boxes) == 2


def test_near_square_piece_joins_without_an_angle_test():
    long_piece = np.array([[0.0, 0.0, 290.0, 10.0, 0.0]])
    square = np.array([[155.0, 0.5, 11.0, 9.0, math.radians(50)]])  # L / W = 1.2: its angle is noise
    elongated = np.array([[155.0, 0.5, 16.0, 8.0, math.radians(50)]])  # L / W = 2.0: its angle counts
    joined = join_fragments(np.vstack([long_piece, square]), [0.9, 0.5], DEFAULT)
    assert len(joined.boxes) == 1
    # from -145 to the square's far axis end, 155 + 5.5 cos 50° (its end points lie along its own axis)
    assert joined.boxes[0, 2] == pytest.approx(145 + 155 + 5.5 * math.cos(math.radians(50)), abs=0.01)
    assert len(join_fragments(np.vstack([long_piece, elongated]), [0.9, 0.5], DEFAULT).boxes) == 2


def test_edge_rule_keeps_consecutive_bridges_apart():
    a = np.array([[-45.0, 0.0, 80.0, 10.0, 0.0]])
    b = np.array([[40.0, 0.0, 60.0, 10.0, 0.0]])  # in line, 10 m apart, both seen whole
    both = np.vstack([a, b])
    assert len(join_fragments(both, [0.9, 0.8], DEFAULT, edge=[False, False]).boxes) == 2
    assert len(join_fragments(both, [0.9, 0.8], NO_EDGE_RULE, edge=[False, False]).boxes) == 1
    assert len(join_fragments(both, [0.9, 0.8], DEFAULT, edge=[True, False]).boxes) == 1
    assert len(join_fragments(both, [0.9, 0.8], DEFAULT).boxes) == 1  # edge=None: every box touches a cut


def test_join_across_missing_tile_is_flagged():
    pieces = _pieces(0, 0, 200, 10, 1.0, [(0.5, 9)])
    lone = np.array([[500.0, 500.0, 50.0, 8.0, 0.2]])
    boxes = np.vstack([pieces, lone])
    result = join_fragments(boxes, [0.9, 0.8, 0.7], DEFAULT, nodata=[False, True, True])
    flags = {
        tuple(sorted(m.tolist())): bool(f) for m, f in zip(result.members, result.across_missing, strict=True)
    }
    assert flags == {(0, 1): True, (2,): False}  # a lone box on no-data is not a join
    clean = join_fragments(boxes, [0.9, 0.8, 0.7], DEFAULT, nodata=[False, False, True])
    assert not clean.across_missing.any()


def test_curved_viaduct_stays_in_several_straight_boxes():
    boxes, p, theta = [], np.zeros(2), 0.0
    for _ in range(5):  # 5 x 60 m, each turned 8 degrees (docs/postprocessing.md 3.5)
        boxes.append([*(p + _unit(theta) * 30), 60.0, 10.0, theta])
        p = p + _unit(theta) * 60
        theta += math.radians(8)
    result = join_fragments(np.array(boxes), np.linspace(0.9, 0.5, 5), DEFAULT)
    assert 1 < len(result.boxes) < 5


def test_join_does_not_depend_on_input_order():
    rng = np.random.default_rng(4)
    boxes = np.vstack(
        [
            _pieces(0, 0, 300, 10, 0.3, [(0.3, -25), (0.7, 6)], jitter_deg=(2, -1, 1)),
            _pieces(0, 30, 250, 12, 0.3, [(0.5, -15)], jitter_deg=(-2, 2)),
            _pieces(400, -200, 80, 4, 2.5, [(0.5, 3)], jitter_deg=(1, -1)),
        ]
    )
    scores = rng.uniform(0.3, 0.9, len(boxes))
    first = join_fragments(boxes, scores, DEFAULT)
    perm = rng.permutation(len(boxes))
    second = join_fragments(boxes[perm], scores[perm], DEFAULT)
    assert np.allclose(first.boxes, second.boxes)
    assert [sorted(m.tolist()) for m in first.members] == [sorted(perm[m].tolist()) for m in second.members]


def test_fit_axis_is_built_from_members_not_an_envelope():
    pieces = canonical(_pieces(0, 0, 300, 10, 0.0, [(0.5, -10)], jitter_deg=(4, -4)))
    box = fit_axis(pieces, DEFAULT.merge_offset_m, DEFAULT.merge_angle_deg)
    assert box[3] == pytest.approx(10.0)  # length-weighted mean width
    assert box[2] == pytest.approx(300.0, abs=1.0)
    assert min(box[4], math.pi - box[4]) < math.radians(0.5)


def test_join_cap_leaves_the_rest_unjoined(caplog):
    pieces = np.vstack(
        [_pieces(0, 0, 300, 10, 0.0, [(0.5, -20)]), _pieces(0, 100, 300, 10, 0.0, [(0.5, -20)])]
    )
    with caplog.at_level(logging.WARNING, logger="bd_hot.merge"):
        result = join_fragments(pieces, [0.9, 0.8, 0.7, 0.6], DEFAULT, max_boxes=2)
    assert sorted(sorted(m.tolist()) for m in result.members) == [[0, 1], [2], [3]]
    assert "MAX_JOIN_BOXES" in caplog.text
    assert MAX_JOIN_BOXES == 1000


def test_join_edge_cases():
    empty = join_fragments(np.zeros((0, 5)), np.zeros(0))
    assert empty.boxes.shape == (0, 5) and empty.members == ()
    one = join_fragments(np.array([[0.0, 0.0, 5.0, 20.0, 0.1]]), [0.5])  # w < h: returned canonical
    assert one.boxes[0, 2] == pytest.approx(20.0)
    with pytest.raises(ValueError, match="shape"):
        join_fragments(np.zeros((2, 5)) + 1, [0.5])


# ---------------------------------------------------------------------------------------------- synthetic regression


def _cut(rng, truth, k, ang, off, gmax=10.0, ovmax=40.0, stub=None):
    length, theta = truth[2], truth[4]
    cuts = np.sort(rng.uniform(0.15, 0.85, k - 1)) * length if stub is None else np.array([stub])
    edges0, edges1 = [0.0], []
    for c in cuts:
        if stub is not None:
            edges1.append(c)
            edges0.append(c + rng.uniform(0, gmax))
        elif rng.random() < 0.5:
            g = rng.uniform(0, gmax)
            edges1.append(c - g / 2)
            edges0.append(c + g / 2)
        else:
            o = rng.uniform(0, ovmax)
            edges1.append(c + o / 2)
            edges0.append(c - o / 2)
    edges1.append(length)
    pieces = []
    for i, (s0, s1) in enumerate(zip(edges0, edges1, strict=True)):
        if not (stub is not None and i == 0):
            s0, s1 = s0 + rng.uniform(-1, 1), s1 + rng.uniform(-1, 1)
        if s1 - s0 < 2:
            continue
        c = truth[:2] + _unit(theta) * ((s0 + s1) / 2 - length / 2) + _normal(theta) * rng.uniform(-off, off)
        t = (
            rng.uniform(0, math.pi)
            if stub is not None and i == 0
            else theta + math.radians(rng.uniform(-ang, ang))
        )
        pieces.append([*c, s1 - s0, truth[3] * (1 + rng.uniform(-0.15, 0.15)), t])
    return pieces


def _scene(rng, kind, ang, off, **kw):
    t0 = rng.uniform(0, math.pi)
    if kind == "cut":
        truths, k = [np.array([0, 0, kw.get("L", 300), kw.get("W", 10), t0])], kw["k"]
    elif kind == "stub":
        truths, k = [np.array([0, 0, 300, 10, t0])], 2
    elif kind == "twins":
        a = np.array([0, 0, 300, 12, t0])
        truths, k = [a, np.r_[a[:2] + _normal(t0) * kw["d"], a[2:]]], 2
    elif kind == "cross":
        truths, k = (
            [np.array([0, 0, 300, 10, t0]), np.array([0, 0, 200, 10, t0 + math.radians(kw["angle"])])],
            2,
        )
    elif kind == "foot":
        truths, k = [np.array([0, 0, 120, 10, t0]), np.r_[_normal(t0) * (6.5 + kw["clear"]), 120, 3, t0]], 2
    else:  # consecutive: two bridges in line, not cut, seen whole
        g = kw["gap"]
        truths = [np.r_[-_unit(t0) * (g / 2 + 40), 80, 10, t0], np.r_[_unit(t0) * (g / 2 + 30), 60, 10, t0]]
        k = 1
    boxes, owner = [], []
    for i, truth in enumerate(truths):
        if k > 1:
            pieces = _cut(rng, truth, k, ang, off, stub=kw.get("stub"))
        else:
            shift = _normal(truth[4]) * rng.uniform(-off, off)
            pieces = [np.r_[truth[:2] + shift, truth[2:4], truth[4] + math.radians(rng.uniform(-ang, ang))]]
        boxes += list(pieces)
        owner += [i] * len(pieces)
    return np.array(boxes), np.array(owner), len(truths), kind != "consecutive"


CASES = [  # (kind, kwargs, minimum share of correct scenes at +-2 degrees, +-1 m; docs/postprocessing.md 3.5)
    ("cut", {"k": 2}, 1.0),
    # cut in 4: 95 % on 300 scenes (some cuts leave pieces that fail the tests); footbridge in 3: 99 %
    ("cut", {"k": 4}, 0.85),
    ("cut", {"k": 3, "L": 80, "W": 4}, 0.85),
    ("stub", {"stub": 10.0}, 1.0),
    ("twins", {"d": 15}, 1.0),
    ("twins", {"d": 30}, 1.0),
    ("cross", {"angle": 90}, 1.0),
    ("cross", {"angle": 20}, 1.0),
    ("foot", {"clear": 1}, 1.0),
    ("consecutive", {"gap": 10}, 1.0),  # needs the edge rule (default on)
    ("consecutive", {"gap": 20}, 1.0),
]


@pytest.mark.parametrize(("kind", "kw", "minimum"), CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_synthetic_join_cases(kind, kw, minimum):
    rng = np.random.default_rng(7)
    correct = over = 0
    scenes = 25
    for _ in range(scenes):
        boxes, owner, n_truths, cut = _scene(rng, kind, ang=2, off=1, **kw)
        result = join_fragments(
            boxes, np.linspace(0.9, 0.5, len(boxes)), DEFAULT, edge=np.full(len(boxes), cut)
        )
        mixed = any(len(set(owner[m])) > 1 for m in result.members)
        split = any(sum(i in set(owner[m]) for m in result.members) > 1 for i in range(n_truths))
        over += mixed
        correct += not mixed and not split
    assert over == 0  # never one box over two bridges
    assert correct / scenes >= minimum


def test_consecutive_bridges_join_without_the_edge_rule():
    """The known limit of docs/postprocessing.md 3.5: without the edge rule, bridges 10 m apart in line are joined."""
    rng = np.random.default_rng(8)
    joined = 0
    for _ in range(10):
        boxes, *_ = _scene(rng, "consecutive", ang=2, off=1, gap=10)
        joined += len(join_fragments(boxes, [0.9, 0.8], NO_EDGE_RULE, edge=[False, False]).boxes) == 1
    assert joined == 10
