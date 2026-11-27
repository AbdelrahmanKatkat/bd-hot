"""``bd_hot.evaluate``: detector and cartographic metrics, the split evaluation and the confidence sweep (offline).

Pure metric tests use tiny synthetic boxes in EPSG:3857 by the equator, where a 3857 metre is a ground metre. The split
tests run the real serving path on generated chips with a stub session (``CentreStub``) that answers every window with
crafted boxes in window pixels; the labels put one bridge at the centre of every tile, exactly where the stub's first box
lands (one tile is one 128 px window with ``label_fixtures.PARAMS``).
"""

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from chip_fixtures import X0, Y0, write_grid
from label_fixtures import PARAMS, RES, T, line, write_labels

from bd_hot.chips import list_chips
from bd_hot.dataset import BridgeBox, iter_training_windows, plan_training_windows, split_chips
from bd_hot.decode import decode_obb
from bd_hot.evaluate import (
    METRIC_KEYS,
    EvalSettings,
    _assignment,
    _compact,
    _detector_windows,
    _scope,
    average_precision,
    cartographic_metrics,
    detector_metrics,
    evaluate_split,
    polygon_iou,
    sweep_confidence,
)
from bd_hot.georef import rings_lonlat
from bd_hot.obb import batch_probiou
from bd_hot.serve import WindowOutput

S = 128
ANCHORS = sum((S // stride) ** 2 for stride in (8, 16, 32))  # 336
BOX = (64.0, 64.0, 40.0, 10.0, 0.1)  # the stub's bridge, window pixels (y down)
FALSE = (25.0, 100.0, 30.0, 8.0, 1.2)  # a box far from the bridge, at another angle


def bridge(cx, cy, length, width, angle_deg=0.0, feature=0) -> BridgeBox:
    return BridgeBox(cx, cy, length, width, math.radians(angle_deg), "line", "width", feature)


def collection(*boxes, confidence=0.9) -> dict:
    """A FeatureCollection of box polygons from EPSG:3857 ``xywhr`` boxes (angle in radians), as postprocess writes."""
    rings = rings_lonlat(np.array(boxes, dtype=float).reshape(-1, 5))
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring.tolist()]},
            "properties": {"class": 1, "confidence": confidence},
        }
        for ring in rings
    ]
    return {"type": "FeatureCollection", "features": features}


# --- settings and keys -------------------------------------------------------------------------------------------------


def test_metric_keys_are_the_pack_contract():
    assert METRIC_KEYS == ("precision", "recall", "f1", "line_f1", "map50")


def test_settings_are_frozen_and_checked():
    cfg = EvalSettings()
    assert (cfg.map_confidence, cfg.map_nms_threshold) == (0.01, 0.7)  # Ultralytics' OBB validation
    assert (cfg.match_angle_deg, cfg.match_offset_m, cfg.match_overlap) == (20.0, 5.0, 0.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.match_offset_m = 8.0
    for bad in (
        {"match_angle_deg": 90},
        {"match_offset_m": -1},
        {"match_overlap": 0},
        {"length_bins_m": (80, 20)},
    ):
        with pytest.raises(ValueError):
            EvalSettings(**bad)


# --- detector level ----------------------------------------------------------------------------------------------------


def test_polygon_iou_matches_shapely():
    shapely = pytest.importorskip("shapely")
    from bd_hot.obb import corners

    rng = np.random.default_rng(0)
    a = rng.uniform([-5, -5, 1, 1, 0], [5, 5, 10, 4, 3], (12, 5))
    b = rng.uniform([-5, -5, 1, 1, 0], [5, 5, 10, 4, 3], (9, 5))
    pa, pb = [shapely.Polygon(p) for p in corners(a)], [shapely.Polygon(p) for p in corners(b)]
    expected = [[x.intersection(y).area / x.union(y).area for y in pb] for x in pa]
    np.testing.assert_allclose(polygon_iou(a, b), expected, atol=1e-12)
    assert polygon_iou(a[:1], a[:1])[0, 0] == pytest.approx(1.0)
    assert polygon_iou(a, np.zeros((0, 5))).shape == (12, 0)


def test_average_precision_follows_ultralytics():
    # the curve drops to 0 at full recall: 0.995 for a perfect detector, as Ultralytics
    assert average_precision([True, True], [0.9, 0.8], 2) == pytest.approx(0.995)
    # a false positive ranked first: precision 0 then 1/2 at recall 1 -> 0.5 over 99 grid steps, then the drop
    assert average_precision([False, True], [0.9, 0.8], 1) == pytest.approx(0.4975)
    # a false positive after full recall costs nothing
    assert average_precision([True, False], [0.9, 0.8], 1) == pytest.approx(0.995)
    assert average_precision([], [], 3) == 0.0 and average_precision([True], [0.5], 0) == 0.0


def test_detector_metrics_perfect_and_false_positive():
    labels = [np.array([[50, 50, 60, 4, 0.3]]), np.array([[20, 80, 30, 6, 2.0]]), np.zeros((0, 5))]
    perfect = [(g, np.full(len(g), 0.9)) for g in labels]
    out = detector_metrics(perfect, labels, serving=perfect)
    assert out["map50"] == out["ap50_polygon"] == pytest.approx(0.995)
    assert out["map50_95"] == pytest.approx(0.995)  # identical boxes: ProbIoU 0.99955 passes every threshold
    assert (out["precision"], out["recall"], out["f1"]) == (1.0, 1.0, 1.0)
    # a confident box in the empty window, ranked above both bridges
    noisy = [*perfect[:2], (np.array([[60, 60, 30, 5, 1.0]]), np.array([0.95]))]
    out = detector_metrics(noisy, labels, serving=noisy)
    assert out["map50"] < 0.995 and out["fp"] == 1 and out["precision"] == pytest.approx(2 / 3)
    # boxes at or below the AP confidence (0.01, compared in float32 as decode_obb does) are not scored
    low = [(g, np.full(len(g), np.float32(0.01), dtype=np.float64)) for g in labels]
    assert detector_metrics(low, labels)["detections"] == 0


def test_a_rotated_thin_bridge_fails_box_iou_but_not_the_axis():
    """research.md 10.1: a 60 x 3 m deck turned about its centre. The levels disagree."""
    truth = np.array([[0.0, 0.0, 60.0, 3.0, 0.0]])
    for degrees, prob_passes in ((5, True), (10, False)):
        pred = truth.copy()
        pred[0, 4] = math.radians(degrees)
        iou, prob = polygon_iou(truth, pred)[0, 0], batch_probiou(truth, pred)[0, 0]
        detector = detector_metrics([(pred, [0.9])], [truth])
        cartographic = cartographic_metrics(
            collection(pred[0]), [bridge(0, 0, 60, 3)], settings=EvalSettings()
        )
        assert iou < 0.5 and detector["ap50_polygon"] == 0.0
        assert bool(prob >= 0.5) == prob_passes
        assert detector["map50"] == (pytest.approx(0.995) if prob_passes else 0.0)
        assert (cartographic["tp"], cartographic["fp"], cartographic["fn"]) == (1, 0, 0)
        assert cartographic["f1"] == 1.0
        assert cartographic["matched_angle_error_deg"] == pytest.approx(degrees, abs=1e-6)
        # mean distance of the turned axis from the true one: (L / 4) sin(angle)
        assert cartographic["matched_offset_m"] == pytest.approx(
            15 * math.sin(math.radians(degrees)), rel=1e-4
        )
        assert cartographic["completeness"] == pytest.approx(math.cos(math.radians(degrees)), rel=1e-4)
        assert cartographic["excess"] == pytest.approx(0.0, abs=1e-6)
    assert round(iou, 2) == 0.17 and round(prob, 2) == 0.29  # the 10 degree case


# --- cartographic level ------------------------------------------------------------------------------------------------


def test_perfect_predictions_score_one():
    refs = [
        bridge(0, 0, 60, 8),
        bridge(500, 0, 30, 4, 45, feature=1),
        bridge(0, 600, 120, 12, 100, feature=2),
    ]
    out = cartographic_metrics(collection(*(r.xywhr for r in refs)), refs)
    assert (out["tp"], out["fp"], out["fn"], out["ignored"]) == (3, 0, 0, 0)
    for key in ("precision", "recall", "f1", "completeness", "line_f1"):
        assert out[key] == pytest.approx(1.0), key
    assert out["excess"] == pytest.approx(0.0, abs=1e-9)
    assert out["reference_length_m"] == pytest.approx(210.0, rel=1e-6)


def test_both_axes_are_tried_for_a_short_wide_bridge():
    """An 8 m bridge (the way runs east) under a 20 m wide road: its box's long side lies across the way."""
    ref = [bridge(0, 0, 8, 20)]
    box = (0.0, 0.0, 20.0, 8.0, math.pi / 2)  # canonical: long side (20 m) to the north
    out = cartographic_metrics(collection(box), ref)
    assert (out["tp"], out["fp"], out["fn"], out["matched_cross_axes"]) == (1, 0, 0, 1)
    assert out["completeness"] == pytest.approx(1.0) and out["excess"] == pytest.approx(0.0, abs=1e-9)
    # the long axis alone would have been 90 degrees off: a bridge along the long side uses it
    out = cartographic_metrics(collection(box), [bridge(0, 0, 20, 8, 90)])
    assert out["tp"] == 1 and out["matched_cross_axes"] == 0


def test_false_positives_in_an_empty_area_lower_precision():
    ref = [bridge(0, 0, 60, 8)]
    out = cartographic_metrics(collection(ref[0].xywhr, (2000.0, 0.0, 60.0, 8.0, 0.0)), ref)
    assert (out["tp"], out["fp"], out["fn"]) == (1, 1, 0)
    assert out["precision"] == 0.5 and out["recall"] == 1.0 and out["f1"] == pytest.approx(2 / 3)
    assert out["completeness"] == pytest.approx(1.0) and out["excess"] == pytest.approx(0.5)


def test_empty_case_policy():
    nothing = cartographic_metrics(collection(), [])
    assert (nothing["tp"], nothing["fp"], nothing["fn"]) == (0, 0, 0)
    assert all(nothing[k] is None for k in ("precision", "recall", "f1", "completeness", "excess", "line_f1"))
    # predictions where there is no bridge stay visible: precision 0, F1 0
    false = cartographic_metrics(collection((0.0, 0.0, 60.0, 8.0, 0.0)), [])
    assert (false["precision"], false["recall"], false["f1"]) == (0.0, None, 0.0)
    assert (false["completeness"], false["excess"], false["line_f1"]) == (None, 1.0, 0.0)
    # nothing found where there is a bridge: recall 0, F1 0
    missed = cartographic_metrics(collection(), [bridge(0, 0, 60, 8)])
    assert (missed["precision"], missed["recall"], missed["f1"]) == (None, 0.0, 0.0)
    assert (missed["completeness"], missed["excess"], missed["line_f1"]) == (0.0, None, 0.0)


def test_one_to_one_matching_maximises_the_number_of_matches_first():
    """A overlaps R1 more than R2; B overlaps only R1. Largest overlap first would leave B (or R2) unmatched."""
    refs = [
        bridge(20, 0, 40, 6, feature=0),
        bridge(64, 0, 40, 6, feature=1),
    ]  # x 0-40 and 44-84: no shared end
    a, b = (40.0, 0.0, 60.0, 6.0, 0.0), (10.0, 0.0, 20.0, 6.0, 0.0)  # x 10-70 and 0-20
    out = cartographic_metrics(collection(a, b), refs)
    assert (out["tp"], out["fp"], out["fn"]) == (2, 0, 0)


def test_assignment_is_optimal():
    scipy_optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(1)
    for _ in range(200):
        cost = rng.normal(size=tuple(rng.integers(1, 7, 2))).round(1)  # rounded: ties too
        pairs = _assignment(cost)
        rows, cols = scipy_optimize.linear_sum_assignment(cost)
        assert len(pairs) == min(cost.shape)
        assert len({r for r, _ in pairs}) == len({c for _, c in pairs}) == len(pairs)
        assert sum(cost[r, c] for r, c in pairs) == pytest.approx(cost[rows, cols].sum())


def test_ways_that_continue_each_other_are_one_bridge():
    pred = collection((0.0, 0.0, 80.0, 8.0, 0.0))
    straight = [
        bridge(-20, 0, 40, 8, feature=0),
        bridge(20, 0, 40, 8, feature=1),
    ]  # one end shared, same direction
    out = cartographic_metrics(pred, straight)
    assert (out["references"], out["tp"], out["fn"]) == (1, 1, 0)
    turned = [bridge(-20, 0, 40, 8, feature=0), bridge(0, 20, 40, 8, 90, feature=1)]  # an L: two bridges
    assert cartographic_metrics(pred, turned)["references"] == 2


def test_bridges_of_other_splits_are_ignored_not_false():
    refs = [bridge(0, 0, 60, 8, feature=0), bridge(1000, 0, 60, 8, feature=1)]
    preds = collection(refs[0].xywhr, refs[1].xywhr)
    out = cartographic_metrics(preds, refs, scored=[True, False])
    assert (out["tp"], out["fp"], out["fn"], out["ignored"], out["references_ignored"]) == (1, 0, 0, 1, 1)
    assert out["precision"] == 1.0 and out["excess"] == pytest.approx(0.0, abs=1e-9)


def test_references_are_clipped_to_the_scored_tiles():
    ref = [bridge(0, 0, 60, 8)]  # x -30 to 30; only x >= 0 is imaged
    coverage = [(0.0, -50.0, 100.0, 50.0)]
    half = collection((15.0, 0.0, 30.0, 8.0, 0.0))
    out = cartographic_metrics(half, ref, coverage=coverage)
    assert out["reference_length_m"] == pytest.approx(30.0)
    assert (out["tp"], out["fn"]) == (1, 0) and out["completeness"] == pytest.approx(1.0)
    assert cartographic_metrics(half, ref)["completeness"] == pytest.approx(0.5)  # unclipped
    assert cartographic_metrics(half, ref, coverage=[(200.0, -50.0, 300.0, 50.0)])["references"] == 0


def test_recall_by_length_bin():
    refs = [
        bridge(0, 0, 10, 4, feature=0),
        bridge(500, 0, 50, 8, feature=1),
        bridge(0, 900, 500, 12, feature=2),
    ]
    out = cartographic_metrics(collection(refs[1].xywhr), refs)
    bins = out["recall_by_length"]
    assert list(bins) == ["< 5 m", "5-10 m", "10-20 m", "20-50 m", "50-100 m", ">= 100 m"]  # E1's bins
    assert bins["10-20 m"] == {"references": 1, "recall": 0.0}
    assert bins["50-100 m"] == {"references": 1, "recall": 1.0}
    assert bins["20-50 m"] == {"references": 0, "recall": None}
    assert bins[">= 100 m"] == {"references": 1, "recall": 0.0}


def test_compacted_outputs_decode_exactly():
    rng = np.random.default_rng(2)
    raw = np.zeros((1, 6, 8400), np.float32)
    raw[0, :2] = rng.uniform(0, 640, (2, 8400))
    raw[0, 2:4] = rng.uniform(4, 80, (2, 8400))
    raw[0, 4] = rng.uniform(0, 1, 8400) ** 3
    raw[0, 4, :50] = 0.5  # ties
    raw[0, 5] = rng.uniform(-1, 3, 8400)
    window = SimpleNamespace()
    compact = _compact(WindowOutput(raw, window, 0), 0.05)
    assert compact.raw.shape[2] <= 1001 and compact.window is window
    for threshold in (0.05, 0.2, 0.5, 0.9):
        full = decode_obb(raw, class_index=0, confidence_threshold=threshold)
        small = decode_obb(compact.raw, class_index=0, confidence_threshold=threshold)
        np.testing.assert_array_equal(full[0], small[0])
        np.testing.assert_array_equal(full[1], small[1])


# --- the split evaluation with a stub session --------------------------------------------------------------------------


class CentreStub:
    """Stands in for onnxruntime: every window gets ``boxes`` ``(cx, cy, w, h, angle, score)`` at anchors 0, 1, ..."""

    def __init__(self, boxes=((*BOX, 0.9),), **meta):
        self.boxes = boxes
        self.meta = {"task": "obb", "names": "{0: 'bridge'}", "imgsz": "[128, 128]", **meta}
        self.runs = 0

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, S, S], type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="output0", shape=[1, 6, ANCHORS], type="tensor(float)")]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=dict(self.meta))

    def run(self, names, feed):
        self.runs += 1
        out = np.zeros((1, 6, ANCHORS), np.float32)
        for k, (cx, cy, w, h, angle, score) in enumerate(self.boxes):
            out[0, :, k] = (cx, cy, w, h, score, angle)
        return [out]


def tile_bridge(col: int, row: int):
    """A bridge way at the centre of tile (X0 + col, Y0 + row), where the stub's box lands (40 x 10 px, angle 0.1)."""
    cx, cy = (col + 0.5) * T, -(row + 0.5) * T
    dx, dy = 20 * RES * math.cos(-0.1), 20 * RES * math.sin(-0.1)
    return line([(cx - dx, cy - dy), (cx + dx, cy + dy)], bridge="yes", highway="residential", width=10 * RES)


@pytest.fixture
def dataset(tmp_path):
    chips = tmp_path / "chips"
    chips.mkdir()
    write_grid(chips, 4, 3)
    labels = write_labels(tmp_path, *(tile_bridge(c, r) for r in range(3) for c in range(4)))
    return chips, labels


def val_tiles(chips):
    return [
        (c.x - X0, c.y - Y0) for c in split_chips(list_chips(chips), S, PARAMS["model_gsd_m"], PARAMS).val
    ]


def test_perfect_model_scores_one_on_the_val_split(dataset):
    chips, labels = dataset
    result = evaluate_split(CentreStub(), chips, labels, PARAMS)
    assert tuple(result.metrics) == METRIC_KEYS
    assert all(type(v) is float for v in result.metrics.values())
    assert result.metrics["precision"] == result.metrics["recall"] == result.metrics["f1"] == 1.0
    assert result.metrics["line_f1"] == pytest.approx(1.0, abs=1e-3)  # rings are rounded to 1e-7 degrees
    assert result.metrics["map50"] == pytest.approx(0.995)
    n_val = len(val_tiles(chips))
    carto, detector = result.detail["cartographic"], result.detail["detector"]
    assert n_val >= 2 and carto["references"] == carto["tp"] == n_val and carto["references_ignored"] == 0
    assert detector["windows"] == detector["labels"] == n_val
    assert detector["ap50_polygon"] == pytest.approx(0.995)
    assert len(result.predictions["features"]) == n_val and len(result.tiles) == n_val
    assert result.sweep is None
    # the chip names of the pack's split_info give the same split
    names = [f"OAM-{X0 + c}-{Y0 + r}-18.tif" for c, r in val_tiles(chips)]
    assert evaluate_split(CentreStub(), chips, labels, PARAMS, split=names).metrics == result.metrics


def test_the_model_gsd_from_the_onnx_metadata_is_used_throughout(dataset):
    """Without model_gsd_m in the run's keys, the split, the detector windows and the serving path all take the
    model's (bd_hot.export writes it), as predict_session does; otherwise the passes would see different mosaics."""
    chips, labels = dataset
    keys = {k: v for k, v in PARAMS.items() if k != "model_gsd_m"}
    result = evaluate_split(CentreStub(model_gsd_m=str(PARAMS["model_gsd_m"])), chips, labels, keys)
    assert result.detail["model_gsd_m"] == PARAMS["model_gsd_m"]
    assert result.metrics == evaluate_split(CentreStub(), chips, labels, PARAMS).metrics


def test_every_chip_with_split_all(dataset):
    chips, labels = dataset
    result = evaluate_split(CentreStub(), chips, labels, PARAMS, split="all")
    assert result.detail["cartographic"]["tp"] == 12 and result.metrics["f1"] == 1.0
    bounds = result.tile_bounds_lonlat()
    assert len(bounds) == 12 and all(w < e and s < n for w, s, e, n in bounds)


def test_a_false_positive_in_an_empty_val_tile(tmp_path):
    chips = tmp_path / "chips"
    chips.mkdir()
    write_grid(chips, 4, 3)
    empty = val_tiles(chips)[0]
    labels = write_labels(
        tmp_path, *(tile_bridge(c, r) for r in range(3) for c in range(4) if (c, r) != empty)
    )
    result = evaluate_split(CentreStub(), chips, labels, PARAMS)
    n_val = len(val_tiles(chips))
    assert result.detail["cartographic"]["fp"] == 1 and result.detail["detector"]["fp"] == 1
    assert result.metrics["precision"] == pytest.approx((n_val - 1) / n_val)
    assert result.metrics["recall"] == 1.0


def test_an_empty_split_gives_zero_for_every_key(dataset):
    chips, labels = dataset
    result = evaluate_split(CentreStub(), chips, labels, PARAMS, split=[], thresholds=(0.1, 0.5))
    assert result.metrics == dict.fromkeys(METRIC_KEYS, 0.0)
    assert result.detail["empty"] and result.predictions["features"] == []
    assert [row["f1"] for row in result.sweep] == [None, None]


def test_no_bridge_and_no_prediction_gives_zero_keys_and_undefined_detail(tmp_path):
    chips = tmp_path / "chips"
    chips.mkdir()
    write_grid(chips, 4, 3)
    labels = write_labels(tmp_path)
    result = evaluate_split(CentreStub(boxes=((*BOX, 0.0),)), chips, labels, PARAMS)
    assert result.metrics == dict.fromkeys(METRIC_KEYS, 0.0)
    carto = result.detail["cartographic"]
    assert (carto["precision"], carto["recall"], carto["f1"], carto["line_f1"]) == (None, None, None, None)


def test_unknown_split_names_are_refused(dataset):
    chips, labels = dataset
    with pytest.raises(ValueError, match="not chips of"):
        evaluate_split(CentreStub(), chips, labels, PARAMS, split=["OAM-1-1-18.tif"])
    with pytest.raises(ValueError, match="split must be"):
        evaluate_split(CentreStub(), chips, labels, PARAMS, split="test")


def test_detector_windows_are_the_training_validation_windows(dataset):
    chips, labels = dataset
    scope = _scope(chips, labels, PARAMS, "val", S)
    mine = list(_detector_windows(scope, S, PARAMS))
    theirs = list(iter_training_windows(plan_training_windows(chips, labels, S, PARAMS), "val"))
    assert len(mine) == len(theirs) > 0
    for (image, labelled), (their_image, their_labels) in zip(mine, theirs, strict=True):
        assert labelled.window == their_labels.window
        np.testing.assert_array_equal(labelled.boxes, their_labels.boxes)
        np.testing.assert_array_equal(image, their_image)


def test_confidence_sweep(dataset):
    chips, labels = dataset
    stub = CentreStub(boxes=((*BOX, 0.8), (*FALSE, 0.2)))
    rows = sweep_confidence(stub, chips, labels, PARAMS, thresholds=(0.9, 0.1, 0.5))
    assert [row["threshold"] for row in rows] == [0.1, 0.5, 0.9]
    n_val = len(val_tiles(chips))
    assert [row["predictions"] for row in rows] == [2 * n_val, n_val, 0]
    assert [row["precision"] for row in rows] == [0.5, 1.0, None]
    assert [row["recall"] for row in rows] == [1.0, 1.0, 0.0]
    assert [row["f1"] for row in rows] == [pytest.approx(2 / 3), 1.0, 0.0]
    assert stub.runs == n_val  # one model run per window, whatever the number of thresholds
    # the same rows from evaluate_split, whose keys use the serving confidence (0.25: the false boxes are dropped)
    result = evaluate_split(CentreStub(boxes=stub.boxes), chips, labels, PARAMS, thresholds=(0.1, 0.5, 0.9))
    assert result.sweep == rows
    assert result.metrics["precision"] == 1.0
