"""Evaluation of a bridge detector at the detector and cartographic levels (docs/research.md 10).

The network level (crossing connectivity, Bridge-APLS, Bridge-TOPO) is ``bd_hot.evaluate_network`` (``eval`` extra). This
module needs numpy only, so the pack's ``evaluate_model`` step runs it in the training image as it is.

**Detector level**: is the box right, as detectors are scored? The validation windows Ultralytics' validator sees (the
windows of the validation chips with their labels, bridges of the other split greyed, exactly as ``bd_hot.dataset``
writes them) are run through the ONNX and decoded as serving decodes them (``decode_obb``), at the settings of
Ultralytics' OBB validation (confidence 0.01, NMS 0.7, at most 300 boxes a window). Detections are matched to the window
labels greedily by confidence, each to the unclaimed label of highest IoU (Ultralytics' ``match_predictions``), and AP is
the 101-point interpolated area of Ultralytics' ``compute_ap`` (a perfect detector scores 0.995 there, and here).
``map50`` uses ProbIoU (Ultralytics-comparable); ``ap50_polygon`` uses polygon IoU (DOTA- and GLH-Bridge-comparable) and
is reported apart. A 60 x 3 m deck turned 5 degrees about its centre has polygon IoU 0.39 and ProbIoU 0.51; turned 10
degrees, 0.17 and 0.29, while its axis is 1.3 and 2.6 m from the true one on average (research.md 10.1): a correct thin
bridge can fail both IoUs, so these numbers compare with the literature but do not judge the map.

**Cartographic level**: is each bridge in the right place, direction and length on the map? The validation chips go
through the real serving path (``predict_session`` then ``postprocess_outputs``: decoding, georeferencing, the fragment
join and the cross-window NMS), and the merged AOI predictions are scored against the bridge axes in ground metres:

- *Reference axes*: the label boxes of ``bridge_boxes`` (a straight piece of a way, along its direction, or the long axis
  of an outline). The pieces of one feature form one reference bridge, and so do ways that continue each other (an end
  shared, directions within ``match_angle_deg``), since OSM often splits one bridge into several ways. A reference is
  clipped to the scored chips: what the imagery does not show cannot be found.
- *Predicted axes*: each box gives two, along its long side and along its short side; both are tried, because a short
  bridge under a wide road is wider than long and its box's long side lies across the road (apls_topo.md 7.2).
- *Agreement* of an axis with a reference piece: angle difference (mod 180 degrees) at most ``match_angle_deg``, and mean
  perpendicular distance from the piece's line, over the part of the axis that projects onto the visible piece, at most
  ``max(match_offset_m, half the deck width)``.
- *Valid pair*: the overlap along the reference (projected length on the agreeing pieces) is at least ``match_overlap`` of
  the shorter of the axis and the visible reference. The box's axis with the larger overlap is used.
- *One-to-one*: an exact maximum-weight matching whose weights put the number of pairs first and the overlap second (a
  constant larger than any sum of overlap terms, plus the pair's overlap scaled to (0, 1]), so no other one-to-one choice
  has more pairs (research.md 0.4 item 15). Matched pairs are true positives, unmatched references false negatives and
  unmatched predictions false positives, except predictions that form a valid pair with a bridge of another split
  (visible on the scored chips, greyed in training's validation windows), which are ignored.
- *Axis line metrics*, in metres along the axes (each prediction on its matched axis, else on the axis that agrees most):
  ``completeness`` = reference length covered by an agreeing predicted axis / visible reference length; ``excess`` =
  predicted length agreeing with no reference / predicted length (length on other splits' bridges left out);
  ``line_f1`` = harmonic mean of completeness and ``1 - excess``. The two are reported apart, since a length ratio of 1
  can hide a box half off its bridge. Coverage is a union on each side: a duplicate box is not charged here, the object
  metrics charge it.

**Empty cases** (research.md 0.4 item 16, as ``bd_hot.evaluate_network``): precision is undefined (None) without a scored
prediction and recall without a scored reference; F1 is undefined when both sides are empty and 0 when one side is
empty, so a map that finds nothing scores 0 and predictions in an area without bridges give precision 0: false
positives stay visible. The line metrics follow the same rule on lengths. The pack's keys turn None into 0.0, and an
empty split gives 0.0 for every key (docs/fair_compliance.md row 9), with the counts in ``detail``.

**Settings** (``EvalSettings``) are frozen and are never inference parameters (research.md 0.4 item 18). The detector
settings are Ultralytics'; the cartographic tolerances are PROVISIONAL until E2 (OSM-OAM offset at bridges) and E7
(metric validation on shifted and rotated references) settle them.
"""

import itertools
import logging
import math
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from bd_hot.chips import Chip, list_chips
from bd_hot.dataset import (
    BridgeBox,
    ChipSplit,
    WindowLabels,
    axis_aligned_bounds,
    bridge_boxes,
    bridge_owners,
    canvas_boxes,
    paint_grey,
    split_chips,
    window_labels,
)
from bd_hot.decode import MAX_CANDIDATES, decode_obb
from bd_hot.mosaic import iter_window_images, plan_mosaics
from bd_hot.obb import batch_probiou, canonical, corners, from_corners
from bd_hot.params import parse_dataset_params, parse_decode_params, parse_preprocess_params
from bd_hot.postprocess import postprocess_outputs
from bd_hot.preprocess import window_to_tensor
from bd_hot.serve import WindowOutput, inspect_model, predict_session, with_model_gsd
from bd_hot.tiles import EARTH_RADIUS_M, lonlat_to_mercator, mercator_to_lonlat, tile_bounds_3857

log = logging.getLogger(__name__)

# The pack's fair:metrics_spec keys (docs/fair_compliance.md rows 9 and 29): evaluate_model returns exactly these.
METRIC_KEYS = ("precision", "recall", "f1", "line_f1", "map50")
# Confidence grid of sweep_confidence: spd-hot's grid plus 0.01, for under-confident fine-tuned models (finetune-workflow).
SWEEP_THRESHOLDS = (0.01, 0.05, 0.1, 0.2, 0.25, 0.4, 0.5)
MAP_IOU = 0.5  # map50
MAP_IOUS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))  # map50_95, as Ultralytics' iouv
# Two way ends this close (EPSG:3857 metres) are one OSM node: shared nodes reproject to identical coordinates.
_SAME_END_M = 0.01
_EMPTY = {"type": "FeatureCollection", "features": []}


@dataclass(frozen=True)
class EvalSettings:
    """Evaluation settings, frozen before the final test and never inference parameters (research.md 0.4 item 18)."""

    # [V] Ultralytics 8.4.202 OBB validation: conf 0.01 (engine/validator.py:144-145), NMS iou 0.7 (cfg/default.yaml:56).
    map_confidence: float = 0.01
    map_nms_threshold: float = 0.7
    # E2 [M]: OSM angle error at bridges p95 8.6 deg (11 deg for ways >= 10 m, n 48); 20 deg keeps a margin for predicted
    # boxes, whose short boxes have the noisiest angles. E7 checks for a cliff.
    match_angle_deg: float = 20.0
    # E2 [M]: mean perpendicular distance of raw OSM ways from the visible deck, p95 4.6 m (n 79, 8 AOIs); 4 m (SpaceNet's
    # APLS buffer) is enough for hand-corrected references.
    match_offset_m: float = 5.0
    # PROVISIONAL [P] research.md 10.2: the overlap along the reference, as a share of the shorter of the two.
    match_overlap: float = 0.5
    # E1 [M]: pilot bridge ways split 32 / 23 / 21 / 16 / 5 / 3 % over these bins.
    length_bins_m: tuple[float, ...] = (5.0, 10.0, 20.0, 50.0, 100.0)

    def __post_init__(self) -> None:
        for name in ("map_confidence", "map_nms_threshold", "match_overlap"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a number in [0, 1], not {value!r}")
        if self.match_overlap <= 0:
            raise ValueError("match_overlap must be > 0: a pair needs some overlap along the reference")
        angle, offset = self.match_angle_deg, self.match_offset_m
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not 0 < angle < 90:
            raise ValueError(f"match_angle_deg must be in (0, 90) degrees, not {angle!r}")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, (int, float))
            or not math.isfinite(offset)
            or offset < 0
        ):
            raise ValueError(f"match_offset_m must be a finite number >= 0, not {offset!r}")
        bins = tuple(float(b) for b in self.length_bins_m)
        if any(not math.isfinite(b) or b <= 0 for b in bins) or list(bins) != sorted(set(bins)):
            raise ValueError(f"length_bins_m must be increasing positive lengths, not {self.length_bins_m!r}")
        object.__setattr__(self, "length_bins_m", bins)


@dataclass(frozen=True, eq=False)
class SplitEvaluation:
    """What ``evaluate_split`` returns."""

    # exactly METRIC_KEYS, floats, 0.0 where undefined: what the pack's evaluate_model returns
    metrics: dict[str, float]
    detail: dict[str, Any]  # both levels with their counts, None where undefined; settings
    predictions: dict[str, Any]  # the merged FeatureCollection (EPSG:4326) scored at the cartographic level
    tiles: tuple[tuple[int, int, int], ...]  # (x, y, zoom) of the scored chips
    sweep: list[dict[str, Any]] | None = None  # sweep_confidence rows, when thresholds were given

    def tile_bounds_lonlat(self) -> list[tuple[float, float, float, float]]:
        """``(west, south, east, north)`` of each scored tile, EPSG:4326 (the scored area, e.g. for network metrics)."""
        out = []
        for x, y, zoom in self.tiles:
            left, bottom, right, top = tile_bounds_3857(x, y, zoom)
            (west, east), (south, north) = mercator_to_lonlat([left, right], [bottom, top])
            out.append((float(west), float(south), float(east), float(north)))
        return out


# --------------------------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------------------------


def _boxes(boxes: ArrayLike) -> np.ndarray:
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 5)


def _above(scores: np.ndarray, threshold: float) -> np.ndarray:
    """``scores > threshold`` compared as ``decode_obb`` compares (the threshold in float32)."""
    return np.asarray(scores) > np.float32(threshold)


def _f1(precision: float | None, recall: float | None) -> float | None:
    """None when both sides are empty; 0 when one side is empty or wrong; else the harmonic mean."""
    if precision is None and recall is None:
        return None
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return precision, recall, _f1(precision, recall)


def _ground_scale(y: ArrayLike) -> np.ndarray:
    """Ground metres per EPSG:3857 metre at Mercator northing ``y``: ``cos(latitude) = 1 / cosh(y / R)``."""
    return 1.0 / np.cosh(np.asarray(y, dtype=np.float64) / EARTH_RADIUS_M)


def _union(intervals: ArrayLike) -> np.ndarray:
    """Sorted disjoint union ``(k, 2)`` of intervals ``(n, 2)``; empty ones dropped."""
    iv = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
    iv = iv[iv[:, 1] > iv[:, 0]]
    if not len(iv):
        return np.zeros((0, 2))
    iv = iv[np.argsort(iv[:, 0], kind="stable")]
    out = [iv[0].copy()]
    for a, b in iv[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append(np.array([a, b]))
    return np.array(out)


def _length(intervals: np.ndarray) -> float:
    return float((intervals[:, 1] - intervals[:, 0]).sum()) if len(intervals) else 0.0


# --------------------------------------------------------------------------------------------------------------------
# Detector level: polygon IoU, Ultralytics' matching and AP
# --------------------------------------------------------------------------------------------------------------------


def _shoelace(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2


def _clip_convex(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: convex polygon ``subject`` clipped to convex counterclockwise ``clip``."""
    out = subject
    for k in range(len(clip)):
        if len(out) < 3:
            return np.zeros((0, 2))
        a, edge = clip[k], clip[(k + 1) % len(clip)] - clip[k]
        side = edge[0] * (out[:, 1] - a[1]) - edge[1] * (out[:, 0] - a[0])  # >= 0: inside (left of the edge)
        points = []
        for i in range(len(out)):
            j = (i + 1) % len(out)
            if side[i] >= 0:
                points.append(out[i])
            if (side[i] >= 0) != (side[j] >= 0):
                points.append(out[i] + side[i] / (side[i] - side[j]) * (out[j] - out[i]))
        out = np.array(points).reshape(-1, 2)
    return out


def polygon_iou(boxes1: ArrayLike, boxes2: ArrayLike) -> np.ndarray:
    """Polygon (area) IoU of every pair of oriented boxes ``xywhr``: ``(N, M)`` float64, exact for rectangles."""
    b1, b2 = _boxes(boxes1), _boxes(boxes2)
    out = np.zeros((len(b1), len(b2)))
    if not len(b1) or not len(b2):
        return out
    c1, c2 = corners(b1), corners(b2)
    area1, area2 = np.abs(b1[:, 2] * b1[:, 3]), np.abs(b2[:, 2] * b2[:, 3])
    lo1, hi1, lo2, hi2 = c1.min(axis=1), c1.max(axis=1), c2.min(axis=1), c2.max(axis=1)
    near = (
        (lo1[:, None, 0] < hi2[None, :, 0])
        & (lo2[None, :, 0] < hi1[:, None, 0])
        & (lo1[:, None, 1] < hi2[None, :, 1])
        & (lo2[None, :, 1] < hi1[:, None, 1])
    )
    for i, j in zip(*np.nonzero(near), strict=True):
        clip = c2[j] if _shoelace(c2[j]) > 0 else c2[j][::-1]
        inter = abs(_shoelace(piece)) if len(piece := _clip_convex(c1[i], clip)) >= 3 else 0.0
        union = area1[i] + area2[j] - inter
        out[i, j] = inter / union if union > 0 else 0.0
    return out


def _hits(iou: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """``(N, T)`` bool, Ultralytics' ``match_predictions``: detection ``j`` (column of ``iou`` ``(M labels, N)``, best
    score first) claims the unclaimed label of highest IoU, and is a true positive when that IoU reaches the threshold."""
    th = np.asarray(thresholds, dtype=np.float64)
    m, n = iou.shape
    hits = np.zeros((n, len(th)), dtype=bool)
    if not m or not n:
        return hits
    claimed = np.zeros((m, len(th)), dtype=bool)
    cols = np.arange(len(th))
    for j in range(n):
        available = np.where(claimed, -np.inf, iou[:, j, None])
        k = available.argmax(axis=0)
        hits[j] = available[k, cols] >= th
        claimed[k, cols] |= hits[j]
    return hits


def average_precision(correct: ArrayLike, scores: ArrayLike, n_labels: int) -> float:
    """101-point interpolated AP of detections ranked by score, as Ultralytics' ``compute_ap`` (8.4.202).

    The curve ends at the highest recall reached (a sentinel drops precision to 0 there), so a perfect detector scores
    0.995, not 1. 0 without labels or without detections. Ties in score keep the input order.
    """
    hit = np.asarray(correct, dtype=bool).reshape(-1)
    conf = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(hit) != len(conf):
        raise ValueError(f"one score per detection expected: {len(hit)} flags, {len(conf)} scores")
    if n_labels <= 0 or not len(hit):
        return 0.0
    hit = hit[np.argsort(-conf, kind="stable")].astype(np.float64)
    tp, fp = np.cumsum(hit), np.cumsum(1.0 - hit)
    recall, precision = tp / n_labels, tp / (tp + fp)
    mrec = np.concatenate(([0.0], recall, [recall[-1]], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    grid = np.linspace(0.0, 1.0, 101)
    curve = np.interp(grid, mrec, mpre)
    return float(np.sum((curve[1:] + curve[:-1]) / 2 * np.diff(grid)))


def _ranked(boxes: ArrayLike, scores: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    b, s = _boxes(boxes), np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(b) != len(s):
        raise ValueError(f"one score per box expected: {len(b)} boxes, {len(s)} scores")
    order = np.argsort(-s, kind="stable")
    return b[order], s[order]


def detector_metrics(
    predictions: Sequence[tuple[ArrayLike, ArrayLike]],
    labels: Sequence[ArrayLike],
    *,
    serving: Sequence[tuple[ArrayLike, ArrayLike]] | None = None,
    settings: EvalSettings | None = None,
) -> dict[str, Any]:
    """Detector-level metrics over windows: ``map50``, ``map50_95`` (ProbIoU), ``ap50_polygon``, and P / R / F1.

    Args:
        predictions: per window, ``(boxes (K, 5), scores (K,))`` in window pixels as ``decode_obb`` returns them, decoded
            at a confidence no higher than ``settings.map_confidence`` (boxes at or below it are dropped here).
        labels: per window, the label boxes ``(G, 5)`` (``WindowLabels.boxes``).
        serving: optional, per window, the boxes decoded at the serving settings: precision, recall and F1 at ProbIoU
            0.5 are computed on them (None where undefined, as the cartographic level).
    """
    cfg = settings or EvalSettings()
    predictions, labels = list(predictions), list(labels)
    if len(predictions) != len(labels):
        raise ValueError(
            f"one prediction per window expected: {len(predictions)} predictions, {len(labels)} windows"
        )
    prob_hits, poly_hits, confs = [], [], []
    n_labels = 0
    for (boxes, scores), truth in zip(predictions, labels, strict=True):
        b, s = _ranked(boxes, scores)
        keep = _above(s, cfg.map_confidence)
        b, s, g = b[keep], s[keep], _boxes(truth)
        n_labels += len(g)
        prob = batch_probiou(g, b) if len(g) and len(b) else np.zeros((len(g), len(b)))
        prob_hits.append(_hits(prob, MAP_IOUS))
        poly_hits.append(_hits(polygon_iou(g, b), (MAP_IOU,))[:, 0])
        confs.append(s)
    conf = np.concatenate(confs) if confs else np.zeros(0)
    hits = np.concatenate(prob_hits) if prob_hits else np.zeros((0, len(MAP_IOUS)), dtype=bool)
    aps = [average_precision(hits[:, t], conf, n_labels) for t in range(len(MAP_IOUS))]
    poly = np.concatenate(poly_hits) if poly_hits else np.zeros(0, dtype=bool)
    out: dict[str, Any] = {
        "map50": aps[0],
        "map50_95": float(np.mean(aps)),
        "ap50_polygon": average_precision(poly, conf, n_labels),
        "windows": len(labels),
        "labels": n_labels,
        "detections": len(conf),
    }
    if n_labels == 0:
        log.warning("no labelled bridge in the %d scored window(s): the detector APs are 0", len(labels))
    if serving is not None:
        tp = fp = fn = 0
        for (boxes, scores), truth in zip(serving, labels, strict=True):
            b, _ = _ranked(boxes, scores)
            g = _boxes(truth)
            prob = batch_probiou(g, b) if len(g) and len(b) else np.zeros((len(g), len(b)))
            found = int(_hits(prob, (MAP_IOU,))[:, 0].sum())
            tp, fp, fn = tp + found, fp + len(b) - found, fn + len(g) - found
        precision, recall, f1 = _prf(tp, fp, fn)
        out.update(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Cartographic level: reference pieces, axis agreement, one-to-one matching, line metrics
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Pieces:
    """Visible reference pieces (EPSG:3857) and the reference bridge each belongs to."""

    centre: np.ndarray  # (P, 2)
    direction: np.ndarray  # (P, 2) unit vector along the bridge
    half: np.ndarray  # (P,) half-length
    half_width: np.ndarray  # (P,) half the deck width
    scale: np.ndarray  # (P,) ground metres per EPSG:3857 metre
    visible: tuple[
        np.ndarray, ...
    ]  # per piece, (k, 2) visible intervals of the axis coordinate s in [-half, half]
    ref: np.ndarray  # (P,) reference index
    scored: np.ndarray  # (R,) bool: scored, or a bridge of another split (ignored)
    length_m: np.ndarray  # (R,) visible ground length


def _visible(centre: np.ndarray, direction: np.ndarray, half: float, rects: np.ndarray | None) -> np.ndarray:
    """Intervals of ``s`` in ``[-half, half]`` where ``centre + s * direction`` lies in a rectangle (Liang-Barsky)."""
    if rects is None:
        return _union([[-half, half]])
    lo, hi = np.full(len(rects), -half), np.full(len(rects), half)
    for axis, low, high in ((0, rects[:, 0], rects[:, 2]), (1, rects[:, 1], rects[:, 3])):
        d, c = direction[axis], centre[axis]
        if abs(d) < 1e-12:
            hi = np.where((c < low) | (c > high), -np.inf, hi)
        else:
            t1, t2 = (low - c) / d, (high - c) / d
            lo, hi = np.maximum(lo, np.minimum(t1, t2)), np.minimum(hi, np.maximum(t1, t2))
    keep = hi > lo
    return _union(np.stack([lo[keep], hi[keep]], axis=1))


def _references(
    boxes: Sequence[BridgeBox],
    scored: Sequence[bool] | np.ndarray | None,
    coverage: ArrayLike | None,
    cfg: EvalSettings,
) -> _Pieces:
    n = len(boxes)
    b = np.array([box.xywhr for box in boxes], dtype=np.float64).reshape(-1, 5)
    flags = np.ones(n, dtype=bool) if scored is None else np.asarray(scored, dtype=bool).reshape(-1)
    if len(flags) != n:
        raise ValueError(f"one scored flag per reference box expected: {n} boxes, {len(flags)} flags")
    centre = b[:, :2]
    direction = np.stack([np.cos(b[:, 4]), np.sin(b[:, 4])], axis=1)
    half, half_width = np.abs(b[:, 2]) / 2, np.abs(b[:, 3]) / 2
    rects = None if coverage is None else np.asarray(coverage, dtype=np.float64).reshape(-1, 4)
    visible = [_visible(centre[i], direction[i], half[i], rects) for i in range(n)]

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[int, int] = {}
    for i, box in enumerate(boxes):  # the pieces of one feature are one bridge
        parent[find(i)] = find(first.setdefault(box.feature, i))
    ends = np.concatenate([centre - direction * half[:, None], centre + direction * half[:, None]])
    cos_tol = math.cos(math.radians(cfg.match_angle_deg))
    cells: dict[tuple[int, int], list[int]] = {}
    for e, (x, y) in enumerate(ends):
        cells.setdefault((math.floor(x), math.floor(y)), []).append(e)
    for e, (x, y) in enumerate(ends):  # ways that continue each other through a shared end
        gx, gy = math.floor(x), math.floor(y)
        for f in (f for dx in (-1, 0, 1) for dy in (-1, 0, 1) for f in cells.get((gx + dx, gy + dy), ())):
            i, j = e % n, f % n
            if (
                f > e
                and i != j
                and math.hypot(*(ends[e] - ends[f])) <= _SAME_END_M
                and abs(float(direction[i] @ direction[j])) >= cos_tol
            ):
                parent[find(i)] = find(j)

    kept = [i for i in range(n) if _length(visible[i]) > 0]
    index: dict[tuple[int, bool], int] = {}
    ref = np.array([index.setdefault((find(i), bool(flags[i])), len(index)) for i in kept], dtype=np.int64)
    scale = _ground_scale(centre[kept, 1]) if kept else np.zeros(0)
    length_m = np.zeros(len(index))
    for k, i in enumerate(kept):
        length_m[ref[k]] += _length(visible[i]) * scale[k]
    scored_refs = np.zeros(len(index), dtype=bool)
    for (_, flag), r in index.items():
        scored_refs[r] = flag
    return _Pieces(
        centre[kept],
        direction[kept],
        half[kept],
        half_width[kept],
        scale,
        tuple(visible[i] for i in kept),
        ref,
        scored_refs,
        length_m,
    )


@dataclass(frozen=True, eq=False)
class _Agreement:
    """One predicted axis agreeing with one reference piece."""

    piece: int
    overlap_m: float  # ground length of the piece covered by the axis's projection
    offset_m: float  # mean perpendicular distance, ground metres
    angle_deg: float
    s: np.ndarray  # (k, 2) covered intervals of the piece (EPSG:3857, piece coordinate)
    u: np.ndarray  # (k, 2) the same parts on the axis (EPSG:3857 metres from its first end)


def _agreements(
    p0: np.ndarray, p1: np.ndarray, pieces: _Pieces, candidates: np.ndarray, cfg: EvalSettings
) -> list[_Agreement]:
    vector = p1 - p0
    length = float(np.hypot(*vector))
    if length <= 0:
        return []
    d = vector / length
    out = []
    for k in candidates:
        t, c = pieces.direction[k], pieces.centre[k]
        angle = math.degrees(math.acos(min(1.0, abs(float(d @ t)))))
        if angle > cfg.match_angle_deg:
            continue
        normal = np.array([-t[1], t[0]])
        s0, s1 = float((p0 - c) @ t), float((p1 - c) @ t)
        if s0 == s1:
            continue
        q0, q1 = float((p0 - c) @ normal), float((p1 - c) @ normal)
        vis = pieces.visible[k]
        a, b = np.maximum(vis[:, 0], min(s0, s1)), np.minimum(vis[:, 1], max(s0, s1))
        keep = b > a
        if not keep.any():
            continue
        a, b = a[keep], b[keep]
        slope = (q1 - q0) / (s1 - s0)
        qa, qb = q0 + slope * (a - s0), q0 + slope * (b - s0)
        total = np.abs(qa) + np.abs(qb)
        # mean |q| of a linear q over [a, b]: the plain mean when q keeps its sign, else (qa^2 + qb^2) / (2 (|qa| + |qb|))
        mean = np.where(qa * qb >= 0, total / 2, (qa**2 + qb**2) / (2 * np.where(total > 0, total, 1.0)))
        covered = float((b - a).sum())
        offset = float((mean * (b - a)).sum()) / covered
        scale = float(pieces.scale[k])
        if offset * scale > max(cfg.match_offset_m, pieces.half_width[k] * scale):
            continue
        u = np.sort(np.stack([(a - s0) / (s1 - s0), (b - s0) / (s1 - s0)], axis=1), axis=1) * length
        out.append(_Agreement(int(k), covered * scale, offset * scale, angle, np.stack([a, b], axis=1), u))
    return out


def _assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment of ``min(n, m)`` rows to columns of ``cost`` ``(n, m)`` (finite): ``(row, column)`` pairs.

    The Hungarian method with shortest augmenting paths and potentials (Kuhn-Munkres, O(n^2 m)); numpy only, so the
    evaluation needs no scipy in the training image.
    """
    n, m = cost.shape
    if not n or not m:
        return []
    transposed = n > m
    a = cost.T if transposed else cost
    n, m = a.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)  # p[j]: row (1-based) assigned to column j, 0 when free
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            reduced = a[i0 - 1] - u[i0] - v[1:]
            better = free & (reduced < minv[1:])
            minv[1:][better] = reduced[better]
            way[1:][better] = j0
            masked = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(masked)) + 1
            delta = masked[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return sorted((c, r) for r, c in pairs) if transposed else pairs


def _match(weights: Mapping[tuple[int, int], float]) -> list[tuple[int, int]]:
    """One-to-one ``(prediction, reference)`` pairs with the most pairs, then the largest overlap (``weights`` > 0)."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(x: tuple[str, int]) -> tuple[str, int]:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, r in weights:
        parent[find(("p", i))] = find(("r", r))
    groups: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for i, r in sorted(weights):
        groups.setdefault(find(("p", i)), []).append((i, r))
    out = []
    for edges in groups.values():  # connected components are independent
        if len(edges) == 1:
            out.extend(edges)
            continue
        rows, cols = sorted({i for i, _ in edges}), sorted({r for _, r in edges})
        top, big = max(weights[e] for e in edges), min(len(rows), len(cols)) + 1
        cost = np.zeros((len(rows), len(cols)))
        for i, r in edges:
            cost[rows.index(i), cols.index(r)] = -(big + weights[i, r] / top)
        out.extend((rows[a], cols[b]) for a, b in _assignment(cost) if cost[a, b] < 0)
    return sorted(out)


def _predicted_boxes(predictions: Mapping[str, Any]) -> np.ndarray:
    """``(N, 5)`` canonical boxes in EPSG:3857 from a FeatureCollection of box polygons (EPSG:4326, first 4 corners)."""
    if not isinstance(predictions, Mapping) or predictions.get("type") != "FeatureCollection":
        raise ValueError("predictions must be a GeoJSON FeatureCollection")
    out, skipped = [], 0
    for feature in predictions.get("features") or []:
        geometry = (feature or {}).get("geometry") or {}
        coordinates = geometry.get("coordinates") or []
        ring = (
            np.asarray(coordinates[0], dtype=np.float64)
            if geometry.get("type") == "Polygon" and coordinates
            else None
        )
        if ring is None or ring.ndim != 2 or len(ring) < 4:
            skipped += 1
            continue
        x, y = lonlat_to_mercator(ring[:4, 0], ring[:4, 1])
        out.append(from_corners(np.stack([x, y], axis=1)))
    if skipped:
        log.warning("%d prediction feature(s) are not box polygons and are not scored", skipped)
    return np.array(out, dtype=np.float64).reshape(-1, 5)


def _length_bins(bins: tuple[float, ...]) -> list[str]:
    edges = [f"{b:g}" for b in bins]
    inner = [f"{lo}-{hi} m" for lo, hi in itertools.pairwise(edges)]
    return [f"< {edges[0]} m", *inner, f">= {edges[-1]} m"]


def _score_map(boxes_3857: np.ndarray, pieces: _Pieces, cfg: EvalSettings) -> dict[str, Any]:
    b = canonical(_boxes(boxes_3857))
    n = len(b)
    centre = b[:, :2]
    along = np.stack([np.cos(b[:, 4]), np.sin(b[:, 4])], axis=1)
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    halves = np.stack([b[:, 2], b[:, 3]], axis=1) / 2  # (N, 2): long and cross half-lengths, EPSG:3857
    axis_dir = np.stack([along, across], axis=1)  # (N, 2 axes, 2)
    pred_scale = _ground_scale(b[:, 1])
    reach = pieces.half + np.maximum(cfg.match_offset_m / np.maximum(pieces.scale, 1e-12), pieces.half_width)

    # agree[i][x]: agreements of axis x (0 long, 1 cross) of box i
    agree: list[list[list[_Agreement]]] = []
    best: dict[
        tuple[int, int], tuple[float, int]
    ] = {}  # (box, scored reference) -> (overlap, axis) of a valid pair
    ignorable: set[int] = set()  # boxes forming a valid pair with a bridge of another split
    for i in range(n):
        row = []
        for x in (0, 1):
            p0 = centre[i] - axis_dir[i, x] * halves[i, x]
            p1 = centre[i] + axis_dir[i, x] * halves[i, x]
            near = np.flatnonzero(np.hypot(*(pieces.centre - centre[i]).T) <= reach + halves[i, x] + 1e-6)
            found = _agreements(p0, p1, pieces, near, cfg) if len(near) else []
            row.append(found)
            overlap: dict[int, float] = {}
            for g in found:
                r = int(pieces.ref[g.piece])
                overlap[r] = overlap.get(r, 0.0) + g.overlap_m
            axis_m = 2 * halves[i, x] * pred_scale[i]
            for r, o in overlap.items():
                if o <= 0 or o < cfg.match_overlap * min(axis_m, pieces.length_m[r]):
                    continue
                if not pieces.scored[r]:
                    ignorable.add(i)
                elif o > best.get((i, r), (0.0, 0))[0]:
                    best[i, r] = (o, x)
        agree.append(row)

    pairs = _match({key: o for key, (o, _) in best.items()})
    matched = {i: (r, best[i, r][1]) for i, r in pairs}
    found_refs = {r for _, r in pairs}
    scored_refs = np.flatnonzero(pieces.scored)
    tp = len(pairs)
    fn = len(scored_refs) - len(found_refs)
    unmatched = [i for i in range(n) if i not in matched]
    ignored = sum(i in ignorable for i in unmatched)
    fp = len(unmatched) - ignored
    precision, recall, f1 = _prf(tp, fp, fn)

    # axis line metrics
    covered: dict[int, list[np.ndarray]] = {}
    correct_m = predicted_m = 0.0
    cross = 0
    angle_errors, offsets = [], []
    for i in range(n):
        if i in matched:
            x = matched[i][1]
        else:
            totals = [sum(g.overlap_m for g in agree[i][x]) for x in (0, 1)]
            x = 1 if totals[1] > totals[0] else 0
        own = [g for g in agree[i][x] if pieces.scored[pieces.ref[g.piece]]]
        other = [g for g in agree[i][x] if not pieces.scored[pieces.ref[g.piece]]]
        on_scored = _length(_union(np.concatenate([g.u for g in own]))) if own else 0.0
        on_any = _length(_union(np.concatenate([g.u for g in own + other]))) if own or other else 0.0
        correct_m += on_scored * pred_scale[i]
        predicted_m += (2 * halves[i, x] - (on_any - on_scored)) * pred_scale[i]
        for g in own:
            covered.setdefault(g.piece, []).append(g.s)
        if i in matched:
            r = matched[i][0]
            main = max((g for g in own if pieces.ref[g.piece] == r), key=lambda g: g.overlap_m)
            angle_errors.append(main.angle_deg)
            offsets.append(main.offset_m)
            cross += x
    reference_m = float(pieces.length_m[pieces.scored].sum())
    covered_m = sum(
        _length(_union(np.concatenate(parts))) * float(pieces.scale[k]) for k, parts in covered.items()
    )
    # ratios of sums of lengths: clipped to [0, 1] against rounding only
    completeness = min(1.0, max(0.0, covered_m / reference_m)) if reference_m > 0 else None
    correctness = min(1.0, max(0.0, float(correct_m / predicted_m))) if predicted_m > 0 else None

    labels = _length_bins(cfg.length_bins_m)
    bin_of = np.searchsorted(np.asarray(cfg.length_bins_m), pieces.length_m, side="right")
    by_length = {}
    for k, label in enumerate(labels):
        members = [r for r in scored_refs if bin_of[r] == k]
        hit = sum(r in found_refs for r in members)
        by_length[label] = {"references": len(members), "recall": hit / len(members) if members else None}

    return {
        "predictions": n,
        "references": len(scored_refs),
        "references_ignored": int((~pieces.scored).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ignored": ignored,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "completeness": completeness,
        "excess": None if correctness is None else 1.0 - correctness,
        "line_f1": _f1(correctness, completeness),
        "reference_length_m": reference_m,
        "predicted_length_m": float(predicted_m),
        "matched_cross_axes": int(cross),
        "matched_angle_error_deg": float(np.mean(angle_errors)) if angle_errors else None,
        "matched_offset_m": float(np.mean(offsets)) if offsets else None,
        "recall_by_length": by_length,
    }


def cartographic_metrics(
    predictions: Mapping[str, Any],
    boxes: Sequence[BridgeBox],
    *,
    scored: Sequence[bool] | None = None,
    coverage: ArrayLike | None = None,
    settings: EvalSettings | None = None,
) -> dict[str, Any]:
    """Axis-matched object and line metrics of merged predictions against reference bridges (module docstring).

    Args:
        predictions: the merged FeatureCollection of box polygons in EPSG:4326 (``postprocess_outputs``' output).
        boxes: reference boxes in EPSG:3857 (``bd_hot.dataset.bridge_boxes``), ``length`` along the bridge axis.
        scored: per box, False for a bridge of another split (predictions on it are ignored); None scores every box.
        coverage: ``(left, bottom, right, top)`` EPSG:3857 rectangles the imagery covers (the scored tiles); references
            are clipped to them. None: no clipping.

    Returns:
        Counts (``tp``, ``fp``, ``fn``, ``ignored``), ``precision``, ``recall``, ``f1``, ``completeness``, ``excess``,
        ``line_f1`` (None where undefined), the lengths, matched-pair diagnostics and recall per length bin.
    """
    cfg = settings or EvalSettings()
    return _score_map(_predicted_boxes(predictions), _references(boxes, scored, coverage, cfg), cfg)


# --------------------------------------------------------------------------------------------------------------------
# The evaluation of a split: model, dataset, both levels
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Scope:
    name: str  # "val", "all" or "names"
    chips: tuple[Chip, ...]  # the scored chips
    folder: Path  # the dataset's chips folder
    boxes: tuple[BridgeBox, ...]
    scored: np.ndarray  # per box: belongs to the scored chips
    whole: bool  # every chip of the folder is scored


def _scope(
    chips: str | Path,
    labels: str | Path | Mapping[str, Any],
    params: Mapping[str, Any] | None,
    split: str | Sequence[str],
    window_size: int,
) -> _Scope:
    folder = Path(chips)
    cfg = parse_dataset_params(params)
    prep = parse_preprocess_params(params)
    chip_list = list_chips(folder)
    boxes = tuple(bridge_boxes(labels, cfg))
    if isinstance(split, str):
        if split == "all":
            return _Scope("all", tuple(chip_list), folder, boxes, np.ones(len(boxes), dtype=bool), True)
        if split != "val":
            raise ValueError(f"split must be 'val', 'all' or a list of chip names, not {split!r}")
        chip_split = split_chips(chip_list, window_size, prep.model_gsd_m, cfg)
        name = "val"
    else:
        names = {Path(str(item)).name for item in split}
        unknown = sorted(names - {chip.path.name for chip in chip_list})
        if unknown:
            raise ValueError(
                f"{len(unknown)} split chip name(s) are not chips of {folder}: {', '.join(unknown[:3])}"
            )
        val = tuple(chip for chip in chip_list if chip.path.name in names)
        train = tuple(chip for chip in chip_list if chip.path.name not in names)
        chip_split = ChipSplit(train, val, (), max(chip.zoom for chip in chip_list), 0)
        name = "names"
    owners = bridge_owners(boxes, chip_split)
    scored = np.array([owner == "val" for owner in owners], dtype=bool).reshape(-1)
    return _Scope(name, chip_split.val, folder, boxes, scored, False)


def _coverage(chips: Sequence[Chip]) -> np.ndarray:
    return np.array([tile_bounds_3857(c.x, c.y, c.zoom) for c in chips], dtype=np.float64).reshape(-1, 4)


def _compact(output: WindowOutput, threshold: float) -> WindowOutput:
    """The anchors ``decode_obb`` can keep at any confidence >= ``threshold``, in anchor order: same decode, less memory.

    Exactly ``decode_obb``'s first filters (score above the threshold in float32, finite values, no zero side, the
    ``MAX_CANDIDATES`` best by a stable sort), so decoding the result at a higher threshold equals decoding the full
    output there: a higher threshold keeps a prefix of the same ranking.
    """
    raw = np.asarray(output.raw, dtype=np.float32)
    rows = raw[0] if raw.ndim == 3 else raw
    channel = 4 + output.class_index
    picked = rows[[0, 1, 2, 3, channel, -1]]
    keep = (
        _above(picked[4], threshold) & np.isfinite(picked).all(axis=0) & (picked[2] != 0) & (picked[3] != 0)
    )
    index = np.flatnonzero(keep)
    index = np.sort(index[np.argsort(-rows[channel, index], kind="stable")[:MAX_CANDIDATES]])
    compact = np.zeros(
        (1, rows.shape[0], max(len(index), rows.shape[0]) + 1), dtype=np.float32
    )  # anchors > channels
    compact[0, :, : len(index)] = rows[:, index]
    return WindowOutput(compact, output.window, output.class_index)


def _map_outputs(
    session: Any, scope: _Scope, params: Mapping[str, Any] | None, low: float
) -> list[WindowOutput]:
    """Run the serving path's ``predict_session`` on the scored chips; keep each window's output compacted at ``low``."""
    # max_windows is a serving guard on request size, not a model setting: a validation split may exceed it
    run = {**(params or {}), "max_windows": sys.maxsize}
    if scope.whole:
        return [_compact(out, low) for out in predict_session(session, scope.folder, run)]
    with tempfile.TemporaryDirectory(prefix="bd_hot_eval_", ignore_cleanup_errors=True) as tmp:
        for chip in scope.chips:  # serving reads one folder of chips: copy the scored ones (small JPEG files)
            shutil.copyfile(chip.path, Path(tmp) / chip.path.name)
        return [_compact(out, low) for out in predict_session(session, tmp, run)]


def _detector_windows(
    scope: _Scope, window_size: int, params: Mapping[str, Any] | None
) -> Iterator[tuple[np.ndarray, WindowLabels]]:
    """The scored windows as ``bd_hot.dataset.plan_training_windows`` writes validation windows: every window of the
    scored chips' mosaics, labels by ``window_labels``, other splits' bridges and cut stubs painted 114."""
    prep = replace(parse_preprocess_params(params), max_windows=sys.maxsize)
    cfg = parse_dataset_params(params)
    for plan in plan_mosaics(scope.chips, window_size, prep):
        canvas = canvas_boxes(scope.boxes, plan)
        bounds = axis_aligned_bounds(canvas)
        on_canvas = (
            (bounds[:, 0] < plan.meta.width)
            & (bounds[:, 2] > 0)
            & (bounds[:, 1] < plan.meta.height)
            & (bounds[:, 3] > 0)
        )
        canvas, mine = canvas[on_canvas], scope.scored[on_canvas]
        present = set(plan.chips) if plan.meta.missing else None
        labels = {(w.x0, w.y0): window_labels(w, canvas, mine, cfg, present) for w in plan.windows}
        for image, window in iter_window_images(plan, prep.max_mosaic_px):
            labelled = labels[window.x0, window.y0]
            yield paint_grey(image, labelled), labelled


def _thresholds(values: Sequence[float]) -> tuple[float, ...]:
    out = tuple(sorted({float(v) for v in values}))
    if not out or any(not 0.0 <= v <= 1.0 for v in out):
        raise ValueError(
            f"confidence thresholds must be a non-empty list of numbers in [0, 1], not {values!r}"
        )
    return out


def _model_params(params: Mapping[str, Any] | None, model: Any) -> dict[str, Any]:
    """The run's keys with the model's training GSD (ONNX metadata) as the default ``model_gsd_m``, as
    ``predict_session`` resolves it: the split, the detector windows and the serving path then share one GSD."""
    return dict(with_model_gsd(params, model.model_gsd_m) or {})


_SWEEP_KEYS = ("tp", "fp", "fn", "ignored", "precision", "recall", "f1", "completeness", "excess", "line_f1")


def _sweep(
    outputs: Sequence[WindowOutput],
    params: Mapping[str, Any] | None,
    thresholds: tuple[float, ...],
    pieces: _Pieces,
    cfg: EvalSettings,
) -> list[dict[str, Any]]:
    rows = []
    for threshold in thresholds:
        collection = postprocess_outputs(outputs, {**(params or {}), "confidence_threshold": threshold})
        scores = _score_map(_predicted_boxes(collection), pieces, cfg)
        rows.append(
            {
                "threshold": threshold,
                "predictions": scores["predictions"],
                **{k: scores[k] for k in _SWEEP_KEYS},
            }
        )
    best = max(rows, key=lambda row: row["f1"] or 0.0)
    log.info(
        "confidence sweep over %d threshold(s): best axis-matched f1 %s at confidence %g (line f1 %s)",
        len(rows),
        "n/a" if best["f1"] is None else f"{best['f1']:.3f}",
        best["threshold"],
        "n/a" if best["line_f1"] is None else f"{best['line_f1']:.3f}",
    )
    return rows


def _pack_metrics(detector: Mapping[str, Any], cartographic: Mapping[str, Any]) -> dict[str, float]:
    values = {key: cartographic[key] for key in ("precision", "recall", "f1", "line_f1")}
    values["map50"] = detector["map50"]
    return {key: 0.0 if values[key] is None else float(values[key]) for key in METRIC_KEYS}


def evaluate_split(
    session: Any,
    chips: str | Path,
    labels: str | Path | Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
    *,
    split: str | Sequence[str] = "val",
    thresholds: Sequence[float] | None = None,
    settings: EvalSettings | None = None,
) -> SplitEvaluation:
    """Score an ONNX session on a fAIr dataset split at the detector and cartographic levels (module docstring).

    Args:
        session: an ``onnxruntime.InferenceSession`` (or any object ``predict_session`` accepts), used as given.
        chips: the dataset's chips folder (``OAM-x-y-z`` files).
        labels: the labels GeoJSON (a file, a folder holding one, or the parsed collection).
        params: the run's hyperparameters with the prefix stripped: split, window and label keys (``DatasetParams``,
            ``PreprocessParams``) and the ``inference.*`` keys of the serving path (``confidence_threshold``,
            ``nms_threshold``, ``merge_*``, ``min_length_m``); None and ``{}`` give the defaults. Never the settings.
            Without ``model_gsd_m`` the model's own (ONNX metadata, written by ``bd_hot.export``) is used, as
            ``predict_session`` does, for the split, the windows and the serving path alike.
        split: ``"val"`` rebuilds the validation split as training does (``split_chips`` with ``val_ratio``,
            ``split_seed`` and one window of blocks); a list of chip names (the pack's ``split_info``) scores those
            chips; ``"all"`` scores every chip (a held-out test area). An empty list is an empty split.
        thresholds: when given, ``sweep_confidence``'s rows on the same predictions, in ``.sweep``.
        settings: evaluation settings; ``EvalSettings()`` by default.

    Two runs of the model: the serving path on the scored chips (``predict_session`` on a copy of them, so the merging
    sees exactly what serving would), and the scored windows as training writes them (detector level). The pack's
    ``evaluate_model`` returns ``.metrics``: the keys ``precision, recall, f1, line_f1, map50``, floats, 0.0 when
    undefined or when the split is empty.
    """
    start = time.perf_counter()
    cfg = settings or EvalSettings()
    decode_cfg = parse_decode_params(params)
    sweep_values = _thresholds(thresholds) if thresholds is not None else ()
    model = inspect_model(session)
    params = _model_params(params, model)
    scope = _scope(chips, labels, params, split, model.size)
    tiles = tuple((c.x, c.y, c.zoom) for c in scope.chips)
    if not scope.chips:
        log.warning("the %s split has no chip: every metric is 0.0", scope.name)
        detail = {"split": scope.name, "chips": 0, "empty": True, "settings": asdict(cfg)}
        empty_rows = [{"threshold": t, "predictions": 0, **dict.fromkeys(_SWEEP_KEYS)} for t in sweep_values]
        return SplitEvaluation(
            dict.fromkeys(METRIC_KEYS, 0.0),
            detail,
            dict(_EMPTY),
            tiles,
            empty_rows if thresholds is not None else None,
        )

    pieces = _references(scope.boxes, scope.scored, _coverage(scope.chips), cfg)
    outputs = _map_outputs(session, scope, params, min((decode_cfg.confidence_threshold, *sweep_values)))
    collection = postprocess_outputs(outputs, params)
    cartographic = _score_map(_predicted_boxes(collection), pieces, cfg)
    sweep = _sweep(outputs, params, sweep_values, pieces, cfg) if thresholds is not None else None
    del outputs

    ap_predictions, serving, window_boxes = [], [], []
    for image, labelled in _detector_windows(scope, model.size, params):
        raw = session.run([model.output_name], {model.input_name: window_to_tensor(image)})[0]
        ap_predictions.append(
            decode_obb(
                raw,
                class_index=model.class_index,
                confidence_threshold=min(cfg.map_confidence, decode_cfg.confidence_threshold),
                iou_threshold=cfg.map_nms_threshold,
            )
        )
        serving.append(
            decode_obb(
                raw,
                class_index=model.class_index,
                confidence_threshold=decode_cfg.confidence_threshold,
                iou_threshold=decode_cfg.nms_threshold,
            )
        )
        window_boxes.append(labelled.boxes)
    detector = detector_metrics(ap_predictions, window_boxes, serving=serving, settings=cfg)

    metrics = _pack_metrics(detector, cartographic)
    detail = {
        "split": scope.name,
        "chips": len(scope.chips),
        "confidence_threshold": decode_cfg.confidence_threshold,
        "model_gsd_m": parse_preprocess_params(params).model_gsd_m,
        "detector": detector,
        "cartographic": cartographic,
        "settings": asdict(cfg),
    }
    log.info(
        "evaluate %s split: %d chip(s), %d window(s); map: %d prediction(s), %d reference(s), tp %d fp %d fn %d "
        "(%d ignored) -> precision %.3f recall %.3f f1 %.3f line_f1 %.3f; detector map50 %.3f (polygon AP50 %.3f) "
        "in %.1f s",
        scope.name,
        len(scope.chips),
        detector["windows"],
        cartographic["predictions"],
        cartographic["references"],
        cartographic["tp"],
        cartographic["fp"],
        cartographic["fn"],
        cartographic["ignored"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["line_f1"],
        metrics["map50"],
        detector["ap50_polygon"],
        time.perf_counter() - start,
    )
    return SplitEvaluation(metrics, detail, collection, tiles, sweep)


def sweep_confidence(
    session: Any,
    chips: str | Path,
    labels: str | Path | Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
    *,
    split: str | Sequence[str] = "val",
    thresholds: Sequence[float] = SWEEP_THRESHOLDS,
    settings: EvalSettings | None = None,
) -> list[dict[str, Any]]:
    """Cartographic precision, recall, F1, completeness, excess and line F1 at each confidence threshold.

    One run of the serving path on the scored chips (``split`` as in ``evaluate_split``) at the lowest threshold; each
    window's output is kept compacted and ``postprocess_outputs`` (decoding, joining, cross-window NMS) runs again at
    every threshold, which is exact: decoding at a higher threshold keeps a prefix of the same ranking. Use it to choose
    a fine-tuned model's ``confidence_threshold``, whose scores are not on the base model's scale; compare models at
    their own best threshold. Rows are in increasing threshold order; undefined values are None.
    """
    cfg = settings or EvalSettings()
    values = _thresholds(thresholds)
    model = inspect_model(session)
    params = _model_params(params, model)
    scope = _scope(chips, labels, params, split, model.size)
    if not scope.chips:
        log.warning("the %s split has no chip: nothing to sweep", scope.name)
        return [{"threshold": t, "predictions": 0, **dict.fromkeys(_SWEEP_KEYS)} for t in values]
    pieces = _references(scope.boxes, scope.scored, _coverage(scope.chips), cfg)
    return _sweep(_map_outputs(session, scope, params, values[0]), params, values, pieces, cfg)
