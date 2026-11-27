"""Oriented-box geometry (offline, numpy only).

Reference values marked "Ultralytics" were computed once with Ultralytics 8.4.202 (``utils.ops.xywhr2xyxyxyxy``,
``utils.metrics.batch_probiou`` in float64, ``utils.nms.TorchNMS.fast_nms``) on the fixtures below and frozen here, so
the tests need neither torch nor ultralytics. Script: ``parity_obb.py`` (scratch folder ``build_obb``), Part D.
"""

import math

import numpy as np
import pytest

from bd_hot.obb import (
    batch_probiou,
    canonical,
    corners,
    fast_nms,
    from_corners,
    greedy_nms,
    long_axis,
    probiou_one,
)

# cx, cy, w, h, angle
BOXES = [
    [50.0, 40.0, 30.0, 10.0, 0.3],  # w is the long side
    [52.0, 41.0, 8.0, 28.0, -1.2],  # h > w, negative angle
    [53.0, 42.0, 28.0, 11.0, 0.35],  # close to the first box
    [10.0, -5.0, 20.0, 6.0, 5.0],  # YOLO26-style angle beyond 3π/4
    [-3.5, 7.25, 12.0, 12.0, 2.0],  # square
    [100.0, 100.0, 300.0, 9.0, -7.3],  # long and thin, angle below -2π
]
# Three 100 x 10 boxes 40 apart along their axis: A overlaps B and B overlaps C above 0.5, A and C below.
CHAIN = [[0.0, 0.0, 100.0, 10.0, 0.0], [40.0, 0.0, 100.0, 10.0, 0.0], [80.0, 0.0, 100.0, 10.0, 0.0]]
CHAIN_SCORES = [0.9, 0.8, 0.7]
CLUSTER = [
    [200.0, 200.0, 150.0, 12.0, 0.50],
    [204.0, 198.0, 140.0, 14.0, 0.55],
    [196.0, 203.0, 13.0, 160.0, 2.07],
    [260.0, 230.0, 100.0, 12.0, 0.45],
    [400.0, 100.0, 60.0, 20.0, 2.0],
    [405.0, 103.0, 58.0, 22.0, 2.1],
    [430.0, 120.0, 60.0, 20.0, 2.0],
    [600.0, 600.0, 40.0, 40.0, 0.0],
]
CLUSTER_SCORES = [0.70, 0.90, 0.80, 0.60, 0.85, 0.50, 0.40, 0.30]

# Ultralytics xywhr2xyxyxyxy(BOXES)
CORNERS_UL = [
    [
        [62.852446303577395, 49.20948554554812],
        [65.80764837019079, 39.65612065429207],
        [37.147553696422605, 30.790514454451877],
        [34.19235162980921, 40.34387934570793],
    ],
    [
        [66.49797822144787, 42.344852218804526],
        [40.40088381436553, 32.19883509345767],
        [37.502021778552134, 39.655147781195474],
        [63.59911618563447, 49.80116490654233],
    ],
    [
        [64.26528003885832, 51.9671192250369],
        [68.03715592086829, 41.63401938371573],
        [41.73471996114168, 32.0328807749631],
        [37.96284407913171, 42.36598061628427],
    ],
    [
        [15.713394678621679, -13.738256190241707],
        [9.959849030642847, -15.440229303021063],
        [4.286605321378322, 3.7382561902417057],
        [10.040150969357153, 5.440229303021064],
    ],
    [
        [-11.452665580236944, 10.208903541671235],
        [-0.5410964583287647, 15.202665580236944],
        [4.452665580236944, 4.291096458328765],
        [-6.458903541671235, -0.7026655802369444],
    ],
    [
        [182.73859239999433, -25.19814426606969],
        [175.08466281433726, -29.932841922499634],
        [17.26140760000566, 225.19814426606968],
        [24.915337185662743, 229.93284192249962],
    ],
]
# Ultralytics batch_probiou(BOXES, BOXES), float64
PROBIOU_UL = [
    [
        0.9995527864101446,
        0.8308876825406426,
        0.8046761114398541,
        1.3109380303522045e-07,
        4.797209826046256e-07,
        -4.80783972633958e-08,
    ],
    [
        0.8308876825406426,
        0.9995527864101446,
        0.8172495331662222,
        -6.853333234246861e-09,
        6.538553709578565e-08,
        -4.914167628378152e-08,
    ],
    [
        0.8046761114398541,
        0.8172495331662222,
        0.9995527864101446,
        -2.135362198174562e-08,
        1.797796722602385e-08,
        -4.810816589539968e-08,
    ],
    [
        1.3109380303522045e-07,
        -6.853333234246861e-09,
        -2.135362198174562e-08,
        0.9995527864101446,
        0.02503298861807035,
        -4.999999880794803e-08,
    ],
    [
        4.797209826046256e-07,
        6.538553709578565e-08,
        1.797796722602385e-08,
        0.02503298861807035,
        0.9995527864101446,
        -4.999999880794803e-08,
    ],
    [
        -4.80783972633958e-08,
        -4.914167628378152e-08,
        -4.810816589539968e-08,
        -4.999999880794803e-08,
        -4.999999880794803e-08,
        0.9995527864101446,
    ],
]
# Ultralytics TorchNMS.fast_nms(CLUSTER, CLUSTER_SCORES, threshold, iou_func=batch_probiou)
FAST_NMS_UL = {0.3: [1, 4, 6, 7], 0.5: [1, 4, 2, 3, 6, 7], 0.7: [1, 4, 2, 0, 3, 5, 6, 7]}
# Ultralytics batch_probiou of CHAIN: A-B, B-C, A-C
CHAIN_PROBIOU_UL = [0.538077627449437, 0.538077627449437, 0.21443826902813157]


def _signed_area(points: np.ndarray) -> np.ndarray:
    x, y = points[..., 0], points[..., 1]
    return 0.5 * np.sum(x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y, axis=-1)


def _same_corner_sets(a: np.ndarray, b: np.ndarray) -> bool:
    """Same rectangles: the corners of ``a`` are those of ``b`` walked from another start or the other way round."""
    ca, cb = corners(a), corners(b)
    walks = [np.roll(cb, k, axis=1) for k in range(4)] + [np.roll(cb[:, ::-1], k, axis=1) for k in range(4)]
    return all(min(np.abs(w[i] - ca[i]).max() for w in walks) < 1e-9 for i in range(len(ca)))


def _many_boxes() -> np.ndarray:
    """Deterministic boxes with h > w half the time and angles over [-10, 10] (YOLO26's raw angle is unbounded)."""
    n = 400
    i = np.arange(n, dtype=np.float64)
    w = 5 + (i * 37) % 300
    h = 3 + (i * 11) % 60
    w, h = np.where(i % 2 == 0, h, w), np.where(i % 2 == 0, w, h)
    return np.stack([(i * 13) % 1024, (i * 29) % 1024, w, h, np.linspace(-10, 10, n)], axis=1)


def test_corners_match_ultralytics_point_order():
    np.testing.assert_allclose(corners(BOXES), CORNERS_UL, rtol=0, atol=1e-12)


def test_corners_of_one_box_and_of_a_batch_agree():
    b = np.array(BOXES)
    np.testing.assert_array_equal(corners(b[1]), corners(b)[1])
    assert corners(b[None]).shape == (1, len(BOXES), 4, 2)


def test_corner_walk_is_clockwise_with_y_up():
    """Negative shoelace area: it becomes counterclockwise (GeoJSON exterior ring) once a north-up affine flips y."""
    b = canonical(_many_boxes())
    np.testing.assert_allclose(_signed_area(corners(b)), -b[:, 2] * b[:, 3], rtol=1e-9)


def test_canonical_makes_w_the_long_side_and_the_angle_lie_in_0_pi():
    raw = _many_boxes()
    c = canonical(raw)
    assert (c[:, 2] >= c[:, 3]).all()
    assert ((c[:, 4] >= 0) & (c[:, 4] < math.pi)).all()
    assert _same_corner_sets(c, raw)
    np.testing.assert_array_equal(c[:, :2], raw[:, :2])


def test_canonical_values():
    c = canonical(BOXES)
    np.testing.assert_allclose(c[0], [50.0, 40.0, 30.0, 10.0, 0.3])
    np.testing.assert_allclose(c[1], [52.0, 41.0, 28.0, 8.0, -1.2 + math.pi / 2])  # swapped, + π/2
    np.testing.assert_allclose(c[3], [10.0, -5.0, 20.0, 6.0, 5.0 - math.pi])
    np.testing.assert_allclose(c[5], [100.0, 100.0, 300.0, 9.0, -7.3 + 3 * math.pi])
    np.testing.assert_allclose(c[4], [-3.5, 7.25, 12.0, 12.0, 2.0])  # a square is not swapped


def test_canonical_maps_a_tiny_negative_angle_to_zero_not_pi():
    assert canonical([0.0, 0.0, 10.0, 2.0, -1e-20])[4] == 0.0


def test_canonical_does_not_change_its_input():
    raw = np.array(BOXES)
    canonical(raw)
    np.testing.assert_array_equal(raw, BOXES)


def test_from_corners_inverts_corners_in_either_walking_direction():
    raw = _many_boxes()
    c = canonical(raw)
    pts = corners(raw)
    for walk in (pts, pts[:, ::-1], np.roll(pts, 1, axis=1)):
        back = from_corners(walk)
        np.testing.assert_allclose(back[:, :4], c[:, :4], atol=1e-9)
        assert _same_corner_sets(back, c)


def test_probiou_matches_ultralytics():
    np.testing.assert_allclose(batch_probiou(BOXES, BOXES), PROBIOU_UL, rtol=0, atol=1e-12)


def test_probiou_is_symmetric_and_nearly_one_for_identical_boxes():
    p = batch_probiou(BOXES, BOXES)
    np.testing.assert_allclose(p, p.T, atol=1e-14)
    # 1 - sqrt(2 eps) with Ultralytics' eps = 1e-7, not exactly 1
    np.testing.assert_allclose(p.diagonal(), 1 - math.sqrt(2e-7), atol=1e-9)
    # far-apart boxes give 1 - sqrt(1 + eps), about -5e-8, as in Ultralytics (see PROBIOU_UL)
    assert ((p >= -1e-7) & (p <= 1)).all()


def test_probiou_does_not_depend_on_the_parameterisation_or_the_unit():
    b = np.array(BOXES)
    swapped = b[:, [0, 1, 3, 2, 4]] + [0, 0, 0, 0, math.pi / 2]
    turned = b + [0, 0, 0, 0, 3 * math.pi]
    base = batch_probiou(b, b)
    for other in (swapped, turned, canonical(b)):
        np.testing.assert_allclose(batch_probiou(other, b), base, atol=1e-12)
    half = b * [0.5, 0.5, 0.5, 0.5, 1.0]  # pixels -> metres at 0.5 m/px
    np.testing.assert_allclose(batch_probiou(half, half), base, atol=1e-9)


def test_probiou_one_equals_a_row_of_the_matrix():
    m = batch_probiou(CLUSTER, CLUSTER)
    for i in range(len(CLUSTER)):
        np.testing.assert_allclose(probiou_one(CLUSTER[i], CLUSTER), m[i], atol=1e-15)


def test_fast_nms_matches_ultralytics():
    for threshold, expected in FAST_NMS_UL.items():
        assert fast_nms(CLUSTER, CLUSTER_SCORES, threshold).tolist() == expected


def test_chain_fast_nms_keeps_only_the_first_and_greedy_keeps_both_ends():
    np.testing.assert_allclose(
        batch_probiou(CHAIN, CHAIN)[[0, 1, 0], [1, 2, 2]], CHAIN_PROBIOU_UL, atol=1e-12
    )
    assert fast_nms(CHAIN, CHAIN_SCORES, 0.5).tolist() == [0]
    assert greedy_nms(CHAIN, CHAIN_SCORES, 0.5).tolist() == [0, 2]


@pytest.mark.parametrize("nms", [fast_nms, greedy_nms])
def test_nms_keeps_the_higher_score_first(nms):
    boxes = [[100.0, 100.0, 80.0, 10.0, 0.2], [101.0, 100.0, 78.0, 11.0, 0.22], [400.0, 50.0, 30.0, 8.0, 1.0]]
    assert nms(boxes, [0.3, 0.9, 0.5], 0.5).tolist() == [1, 2]


@pytest.mark.parametrize("nms", [fast_nms, greedy_nms])
def test_nms_keeps_the_first_of_equal_scores(nms):
    boxes = [[0.0, 0.0, 50.0, 5.0, 0.0]] * 3
    assert nms(boxes, [0.5, 0.5, 0.5], 0.5).tolist() == [0]


@pytest.mark.parametrize("nms", [fast_nms, greedy_nms])
def test_nms_of_nothing_is_empty(nms):
    kept = nms(np.zeros((0, 5)), np.zeros(0), 0.5)
    assert kept.shape == (0,) and kept.dtype == np.int64


def test_greedy_and_fast_nms_agree_without_chains():
    """At 0.7 every box CLUSTER drops overlaps a kept box, so the two NMS give the same result."""
    assert (
        greedy_nms(CLUSTER, CLUSTER_SCORES, 0.7).tolist() == fast_nms(CLUSTER, CLUSTER_SCORES, 0.7).tolist()
    )


def test_long_axis_follows_the_long_side():
    axis = long_axis([[10.0, 20.0, 4.0, 40.0, 0.0], [0.0, 0.0, 30.0, 6.0, -math.pi / 4]])
    np.testing.assert_allclose(axis.centre, [[10.0, 20.0], [0.0, 0.0]])
    np.testing.assert_allclose(axis.direction, [[0.0, 1.0], [-math.sqrt(0.5), math.sqrt(0.5)]], atol=1e-15)
    np.testing.assert_allclose(axis.half_length, [20.0, 15.0])
    np.testing.assert_allclose(axis.half_width, [2.0, 3.0])
    np.testing.assert_allclose(np.hypot(*axis.direction.T), 1.0)


def test_long_axis_ends_are_the_midpoints_of_the_short_sides():
    b = canonical(BOXES)
    axis = long_axis(b)
    pts = corners(b)
    ends = axis.centre + axis.direction * axis.half_length[:, None]
    np.testing.assert_allclose(ends, (pts[:, 0] + pts[:, 1]) / 2, atol=1e-12)


@pytest.mark.parametrize(
    "call",
    [
        lambda: canonical([1.0, 2.0, 3.0, 4.0]),
        lambda: corners(np.zeros((3, 4))),
        lambda: from_corners(np.zeros((2, 3, 2))),
        lambda: batch_probiou(np.zeros(5), np.zeros((2, 5))),
        lambda: probiou_one(np.zeros((1, 5)), np.zeros((2, 5))),
        lambda: fast_nms(np.zeros((2, 5)), [0.1], 0.5),
    ],
)
def test_bad_shapes_raise(call):
    with pytest.raises(ValueError, match="expected"):
        call()
