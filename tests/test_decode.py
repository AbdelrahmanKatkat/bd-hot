"""Decoding of one window's raw ONNX output (offline, numpy only).

The expected anchors marked "Ultralytics" were computed once with Ultralytics 8.4.202
``utils.nms.non_max_suppression(rotated=True, max_det=300, return_idxs=True)`` on the bridge channel of the fixtures
below and frozen here, so the tests need neither torch nor ultralytics. Script: ``parity_obb.py`` (scratch folder
``build_obb``), Part D; Parts B-C of the same script compare whole decodes on random head outputs and real exports.
"""

import math

import numpy as np
import pytest

from bd_hot.decode import DOTA_BRIDGE_CLASS, decode_obb
from bd_hot.obb import canonical, corners


def _raw(anchors: list[tuple], nc: int, n_anchors: int) -> np.ndarray:
    """``(4 + nc + 1, n_anchors)`` raw output: the given anchors, then small background anchors scoring 0.01."""
    out = np.full((4 + nc + 1, n_anchors), 0.01, dtype=np.float32)
    for k in range(n_anchors):
        out[:4, k] = (25.0 + 50.0 * k, 1000.0, 10.0, 10.0)
        out[-1, k] = 0.0
    for k, (cx, cy, w, h, angle, bridge, *plane) in enumerate(anchors):
        out[:4, k] = (cx, cy, w, h)
        out[-1, k] = angle
        out[4 + (DOTA_BRIDGE_CLASS if nc == 15 else 0), k] = bridge
        if plane:
            out[4, k] = plane[0]
    return out


# 15-class DOTAv1 layout, YOLO26 raw angles.
# cx, cy, w, h, angle, bridge score (class 8), plane score (class 0); the other 13 classes score 0.01
ANCHORS_Y26 = [
    (100.0, 100.0, 120.0, 14.0, 5.9, 0.91, 0.01),  # 0 long box, angle beyond 3π/4
    (102.0, 101.0, 13.0, 118.0, 7.47, 0.88, 0.01),  # 1 about the same rectangle: w, h swapped, angle + π/2
    (98.0, 99.0, 125.0, 15.0, -0.383, 0.86, 0.01),  # 2 about the same rectangle, angle - 2π
    (100.0, 100.0, -120.0, 14.0, 5.9, 0.95, 0.01),  # 3 negative w (YOLO26 has no DFL): the rectangle of 0
    (300.0, 60.0, 200.0, 10.0, -3.1, 0.80, 0.01),  # 4-6 a chain along the axis, 80 px apart
    (220.07, 56.67, 200.0, 10.0, -3.1, 0.70, 0.01),
    (140.14, 53.35, 200.0, 10.0, -3.1, 0.65, 0.01),
    (500.0, 400.0, 60.0, 20.0, 1.0, 0.75, 0.01),  # 7 isolated
    (520.0, 380.0, 60.0, 20.0, 1.0, 0.25, 0.01),  # 8 score equal to the threshold: dropped (strict >)
    (50.0, 500.0, 40.0, 30.0, 0.2, 0.60, 0.97),  # 9 plane scores higher: kept on its bridge score
    (600.0, 600.0, 30.0, 8.0, -12.0, 0.40, 0.01),  # 10 isolated, angle far below -π
    (650.0, 100.0, 50.0, 9.0, 0.7, 0.10, 0.90),  # 11 a plane, bridge score below the threshold
]
RAW_Y26 = _raw(ANCHORS_Y26, nc=15, n_anchors=24)

# 1-class layout, YOLO11 angles in [-π/4, 3π/4]. cx, cy, w, h, angle, score
ANCHORS_Y11 = [
    (320.0, 320.0, 10.0, 90.0, 2.2, 0.82),  # 0 h > w
    (322.0, 318.0, 88.0, 11.0, 0.63, 0.79),  # 1 about the same rectangle as 0 (2.2 - π/2 = 0.629)
    (100.0, 50.0, 140.0, 16.0, -0.7, 0.66),  # 2
    (400.0, 500.0, 30.0, 70.0, 2.3, 0.30),  # 3
    (405.0, 505.0, 72.0, 28.0, 0.75, 0.31),  # 4 overlaps 3 (2.3 - π/2 = 0.729)
    (20.0, 600.0, 50.0, 12.0, 2.35, 0.20),  # 5 below the threshold
    (600.0, 100.0, 45.0, 15.0, -0.2, 0.55),  # 6
    (610.0, 120.0, 44.0, 16.0, -0.15, 0.58),  # 7 overlaps 6
]
RAW_Y11 = _raw(ANCHORS_Y11, nc=1, n_anchors=12)

# Ultralytics: kept anchors, best first, for (fixture, confidence_threshold, iou_threshold)
KEPT_UL = [
    ("RAW_Y26", 0.25, 0.7, [3, 4, 7, 5, 6, 9, 10]),
    ("RAW_Y26", 0.25, 0.5, [3, 4, 7, 9, 10]),  # Fast-NMS: 5 drops 6 although 5 is itself dropped by 4
    ("RAW_Y11", 0.25, 0.7, [0, 1, 2, 7, 6, 4]),
    ("RAW_Y11", 0.25, 0.5, [0, 2, 7, 6, 4]),
]
# For comparison, Ultralytics' predict(classes=[8]) on the 15-class RAW_Y26 (conf 0.25, iou 0.7) keeps
# [3, 4, 7, 5, 6, 10]: it drops anchor 9, whose best class is plane.


def _expected(raw: np.ndarray, anchors: list[int], channel: int) -> tuple[np.ndarray, np.ndarray]:
    rows = raw[:, anchors].astype(np.float64)
    boxes = np.stack([rows[0], rows[1], np.abs(rows[2]), np.abs(rows[3]), rows[-1]], axis=1)
    return canonical(boxes), rows[channel]


@pytest.mark.parametrize("case", range(len(KEPT_UL)))
def test_matches_ultralytics_nms_on_the_bridge_channel(case):
    name, conf, iou, anchors = KEPT_UL[case]
    raw = {"RAW_Y26": RAW_Y26, "RAW_Y11": RAW_Y11}[name]
    class_index = DOTA_BRIDGE_CLASS if name == "RAW_Y26" else 0
    boxes, scores = decode_obb(
        raw[None], class_index=class_index, confidence_threshold=conf, iou_threshold=iou
    )
    want_boxes, want_scores = _expected(raw, anchors, 4 + class_index)
    np.testing.assert_allclose(boxes, want_boxes, atol=1e-9)
    np.testing.assert_array_equal(scores, want_scores)


def test_class_8_of_a_15_class_output_uses_its_own_score():
    _, scores = decode_obb(RAW_Y26, class_index=DOTA_BRIDGE_CLASS)
    np.testing.assert_allclose(scores, sorted(scores, reverse=True))
    assert np.float32(0.60) in scores.astype(np.float32)  # anchor 9: a plane scores higher, kept as a bridge
    assert not np.isin(np.float32([0.10, 0.25]), scores.astype(np.float32)).any()  # anchors 11 and 8


def test_a_15_class_output_decodes_as_its_bridge_channel_alone():
    sliced = RAW_Y26[[0, 1, 2, 3, 4 + DOTA_BRIDGE_CLASS, -1]]
    for kw in ({}, {"confidence_threshold": 0.0, "iou_threshold": 0.3}):
        a = decode_obb(RAW_Y26, class_index=DOTA_BRIDGE_CLASS, **kw)
        b = decode_obb(sliced, **kw)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_boxes_come_out_canonical_for_unbounded_yolo26_angles():
    boxes, _ = decode_obb(RAW_Y26, class_index=8, confidence_threshold=0.0, iou_threshold=1.0)
    assert len(boxes) == RAW_Y26.shape[1]
    assert (boxes[:, 2] >= boxes[:, 3]).all()
    assert ((boxes[:, 4] >= 0) & (boxes[:, 4] < math.pi)).all()
    assert (boxes[:, 2:4] > 0).all()


def test_the_negative_width_box_is_the_same_rectangle():
    boxes, scores = decode_obb(RAW_Y26, class_index=8)
    best = boxes[np.argmax(scores)]  # anchor 3, w = -120
    np.testing.assert_allclose(best, [100.0, 100.0, 120.0, 14.0, 5.9 - math.pi], atol=1e-5)
    same = np.sort(corners([100.0, 100.0, -120.0, 14.0, 5.9]), axis=0)
    np.testing.assert_allclose(np.sort(corners(best), axis=0), same, atol=1e-4)


def test_a_one_class_output_needs_no_class_index():
    a = decode_obb(RAW_Y11)
    b = decode_obb(RAW_Y11[None], class_index=0)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_a_multi_class_output_needs_a_class_index():
    with pytest.raises(ValueError, match="15 classes.*class_index"):
        decode_obb(RAW_Y26)


@pytest.mark.parametrize("class_index", [-1, 15, 1.0])
def test_a_class_index_outside_the_output_is_refused(class_index):
    with pytest.raises(ValueError, match="class_index"):
        decode_obb(RAW_Y26, class_index=class_index)


def test_scores_equal_to_the_threshold_are_dropped_in_float32():
    raw = _raw(
        [(100.0, 100.0, 50.0, 10.0, 0.0, 0.1), (300.0, 100.0, 50.0, 10.0, 0.0, 0.25)], nc=1, n_anchors=8
    )
    # float32(0.1) is above the float64 0.1, but the comparison is in float32, as in Ultralytics
    assert len(decode_obb(raw, confidence_threshold=0.1)[0]) == 1
    assert len(decode_obb(raw, confidence_threshold=0.25)[0]) == 0


def test_nothing_above_the_threshold_gives_empty_arrays():
    boxes, scores = decode_obb(RAW_Y11, confidence_threshold=0.99)
    assert boxes.shape == (0, 5) and boxes.dtype == np.float64
    assert scores.shape == (0,) and scores.dtype == np.float64


def test_candidates_and_detections_are_capped_by_score():
    # 30 separate boxes on a grid with distinct scores: nothing overlaps, so only the caps remove boxes
    k = np.arange(30)
    anchors = [(50.0 + 100 * (i % 6), 50.0 + 100 * (i // 6), 40.0, 10.0, 0.3, 0.3 + 0.02 * i) for i in k]
    raw = _raw(anchors, nc=1, n_anchors=40)
    top = np.sort(raw[4, :30])[::-1]
    _, scores = decode_obb(raw, max_candidates=10)
    np.testing.assert_array_equal(scores, top[:10])
    _, scores = decode_obb(raw, max_candidates=10, max_detections=4)
    np.testing.assert_array_equal(scores, top[:4])
    _, scores = decode_obb(raw)
    np.testing.assert_array_equal(scores, top)


def test_threshold_zero_on_a_full_1024_window_stays_bounded():
    """The fAIr integration test runs at confidence 0: every one of the 21,504 anchors passes the filter."""
    rng = np.random.default_rng(0)
    n = 21_504
    raw = np.stack(
        [
            rng.uniform(0, 1024, n),
            rng.uniform(0, 1024, n),
            rng.uniform(2, 300, n),
            rng.uniform(2, 30, n),
            rng.uniform(0.001, 1, n),
            rng.uniform(-10, 10, n),
        ]
    ).astype(np.float32)
    boxes, scores = decode_obb(raw[None], confidence_threshold=0.0)
    assert 0 < len(boxes) <= 300
    assert scores.min() >= np.sort(raw[4])[-1000]  # only the 1,000 best reached NMS


def test_rows_with_non_finite_values_or_a_zero_side_are_dropped():
    anchors = [
        (100.0, 100.0, 50.0, 10.0, 0.0, 0.9),
        (300.0, 100.0, 0.0, 10.0, 0.0, 0.9),
        (500.0, 100.0, 50.0, 10.0, float("nan"), 0.9),
        (700.0, 100.0, float("inf"), 10.0, 0.0, 0.9),
        (900.0, 100.0, 50.0, 10.0, 0.0, float("nan")),
    ]
    boxes, scores = decode_obb(_raw(anchors, nc=1, n_anchors=8))
    np.testing.assert_allclose(boxes, [[100.0, 100.0, 50.0, 10.0, 0.0]])
    np.testing.assert_allclose(scores, [0.9], rtol=1e-7)


@pytest.mark.parametrize("shape", [(1, 300, 7), (300, 7), (1, 100, 7)])
def test_nms_free_and_nms_in_graph_exports_are_refused(shape):
    with pytest.raises(ValueError, match="nms=None"):
        decode_obb(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("shape", [(1, 8400, 6), (1, 5, 100), (6,), (1, 1, 6, 100)])
def test_other_layouts_are_refused(shape):
    with pytest.raises(ValueError, match=r"\(1, 4 \+ nc \+ 1, N\)"):
        decode_obb(np.zeros(shape, dtype=np.float32))


def test_a_batch_is_refused():
    with pytest.raises(ValueError, match="one window per call"):
        decode_obb(np.zeros((2, 6, 100), dtype=np.float32))


@pytest.mark.parametrize(
    "kw",
    [
        {"confidence_threshold": -0.1},
        {"confidence_threshold": 1.5},
        {"iou_threshold": 1.1},
        {"max_candidates": 0},
        {"max_detections": 0},
    ],
)
def test_bad_settings_are_refused(kw):
    with pytest.raises(ValueError):
        decode_obb(RAW_Y11, **kw)
