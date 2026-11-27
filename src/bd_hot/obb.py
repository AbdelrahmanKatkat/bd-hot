"""Oriented-box geometry in numpy: corners, canonical form, ProbIoU, NMS and the long axis of a box.

A box is ``xywhr``: centre ``cx, cy``, side lengths ``w, h`` and the angle ``r`` in radians of the ``w`` side, measured
from the +x axis towards +y. Arrays of boxes have shape ``(N, 5)``. Everything here is plain geometry in the caller's
units (window pixels with y down, or metres with y up): no CRS, affine transform or ground unit is assumed.

The formulas and point order follow Ultralytics 8.4.202 (``utils/ops.py`` ``xywhr2xyxyxyxy``, ``utils/metrics.py``
``batch_probiou``, ``utils/nms.py`` ``TorchNMS.fast_nms``); ``tests/geometry/test_obb.py`` freezes reference values
computed with those functions.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

_EPS = 1e-7  # Ultralytics' eps in batch_probiou


def _boxes(boxes: ArrayLike) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64)
    if b.shape[-1:] != (5,):
        raise ValueError(f"expected boxes (..., 5) as cx, cy, w, h, angle; got shape {b.shape}")
    return b


def _boxes_2d(boxes: ArrayLike) -> np.ndarray:
    b = _boxes(boxes)
    if b.ndim != 2:
        raise ValueError(f"expected boxes (N, 5) as cx, cy, w, h, angle; got shape {b.shape}")
    return b


def canonical(boxes: ArrayLike) -> np.ndarray:
    """The same rectangles with ``w`` as the long side and the angle in ``[0, π)``, float64.

    ``(w, h, r)``, ``(h, w, r + π/2)`` and ``(w, h, r + kπ)`` are one rectangle. The model does not keep ``w`` as the long
    side, YOLO26's angle is not even bounded, and Ultralytics does not canonicalise in predict or val (its
    ``regularize_rboxes`` maps to ``[0, π/2)`` and is not called there), so the library does it here. A square
    (``w == h``) keeps its angle mod π: it has no long side.
    """
    b = _boxes(boxes).copy()
    w, h = b[..., 2].copy(), b[..., 3].copy()
    swap = h > w
    b[..., 2] = np.where(swap, h, w)
    b[..., 3] = np.where(swap, w, h)
    angle = np.mod(b[..., 4] + np.where(swap, np.pi / 2, 0.0), np.pi)
    b[..., 4] = np.where(angle >= np.pi, 0.0, angle)  # np.mod(-tiny, π) rounds to π
    return b


def corners(boxes: ArrayLike) -> np.ndarray:
    """The four corners ``(..., 4, 2)`` of each box, in the point order of Ultralytics' ``xywhr2xyxyxyxy``.

    With ``u = (w/2)(cos r, sin r)`` and ``v = (h/2)(-sin r, cos r)`` the corners are ``c + u + v``, ``c + u - v``,
    ``c - u - v``, ``c - u + v``: a walk around the rectangle whose signed (shoelace) area is ``-w·h``. For ``w, h > 0``
    it is clockwise with the axes drawn y-up, so it becomes counterclockwise (the GeoJSON exterior-ring order) under a
    north-up affine, which flips the row axis.
    """
    b = _boxes(boxes)
    centre = b[..., :2]
    w, h, r = b[..., 2:3], b[..., 3:4], b[..., 4:5]
    cos, sin = np.cos(r), np.sin(r)
    u = np.concatenate([w / 2 * cos, w / 2 * sin], axis=-1)
    v = np.concatenate([-h / 2 * sin, h / 2 * cos], axis=-1)
    return np.stack([centre + u + v, centre + u - v, centre - u - v, centre - u + v], axis=-2)


def from_corners(points: ArrayLike) -> np.ndarray:
    """Canonical ``xywhr`` of rectangles given by their four corners ``(..., 4, 2)`` in walking order (either way round).

    The inverse of :func:`corners` up to the canonical form. Opposite sides are averaged, which absorbs rounding, but
    the corners must form a rectangle: a general quadrilateral needs a minimum-area rectangle, not computed here.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.shape[-2:] != (4, 2):
        raise ValueError(f"expected corners (..., 4, 2); got shape {p.shape}")
    side_a = (p[..., 1, :] - p[..., 0, :] + p[..., 2, :] - p[..., 3, :]) / 2
    side_b = (p[..., 2, :] - p[..., 1, :] + p[..., 3, :] - p[..., 0, :]) / 2
    len_a, len_b = np.hypot(side_a[..., 0], side_a[..., 1]), np.hypot(side_b[..., 0], side_b[..., 1])
    long_side = np.where((len_a >= len_b)[..., None], side_a, side_b)
    centre = p.mean(axis=-2)
    box = np.stack(
        [
            centre[..., 0],
            centre[..., 1],
            np.maximum(len_a, len_b),
            np.minimum(len_a, len_b),
            np.arctan2(long_side[..., 1], long_side[..., 0]),
        ],
        axis=-1,
    )
    return canonical(box)


def _covariance(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(a, b, c)`` of each box's covariance ``[[a, c], [c, b]]``: a uniform distribution over the rectangle."""
    var_w, var_h = b[..., 2] ** 2 / 12, b[..., 3] ** 2 / 12
    cos, sin = np.cos(b[..., 4]), np.sin(b[..., 4])
    return var_w * cos**2 + var_h * sin**2, var_w * sin**2 + var_h * cos**2, (var_w - var_h) * cos * sin


def _probiou(x1, y1, cov1, x2, y2, cov2, eps: float) -> np.ndarray:
    """ProbIoU between broadcastable boxes: Bhattacharyya distance -> Hellinger distance -> ``1 - Hellinger``."""
    a1, b1, c1 = cov1
    a2, b2, c2 = cov2
    den = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2
    t1 = ((a1 + a2) * (y1 - y2) ** 2 + (b1 + b2) * (x1 - x2) ** 2) / (den + eps) * 0.25
    t2 = ((c1 + c2) * (x2 - x1) * (y1 - y2)) / (den + eps) * 0.5
    det = np.clip(a1 * b1 - c1**2, 0, None) * np.clip(a2 * b2 - c2**2, 0, None)
    t3 = np.log(den / (4 * np.sqrt(det) + eps) + eps) * 0.5
    distance = np.clip(t1 + t2 + t3, eps, 100.0)
    return 1.0 - np.sqrt(1.0 - np.exp(-distance) + eps)


def batch_probiou(boxes1: ArrayLike, boxes2: ArrayLike, eps: float = _EPS) -> np.ndarray:
    """ProbIoU of every pair, ``(N, M)`` float64, as Ultralytics' ``batch_probiou`` (Llerena et al., arXiv 2106.06072).

    Symmetric, invariant to the canonical form and to a uniform scale of the units, except that the ``eps`` terms start
    to matter for boxes a fraction of a unit wide. Because of ``eps``, two identical boxes give ``1 - sqrt(2·eps)``
    (0.99955), not 1, and far-apart boxes about ``-5e-8``, not 0.
    """
    b1, b2 = _boxes_2d(boxes1), _boxes_2d(boxes2)
    cov1 = tuple(v[:, None] for v in _covariance(b1))
    cov2 = tuple(v[None, :] for v in _covariance(b2))
    return _probiou(b1[:, 0, None], b1[:, 1, None], cov1, b2[None, :, 0], b2[None, :, 1], cov2, eps)


def probiou_one(box: ArrayLike, boxes: ArrayLike, eps: float = _EPS) -> np.ndarray:
    """ProbIoU of one box ``(5,)`` against each of ``boxes`` ``(M, 5)``: ``(M,)`` float64, without an ``(N, M)`` matrix."""
    b = _boxes(box)
    if b.shape != (5,):
        raise ValueError(f"expected one box (5,); got shape {b.shape}")
    others = _boxes_2d(boxes)
    return _probiou(b[0], b[1], _covariance(b), others[:, 0], others[:, 1], _covariance(others), eps)


def _order(boxes: ArrayLike, scores: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    b = _boxes_2d(boxes)
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != (len(b),):
        raise ValueError(f"expected one score per box, shape ({len(b)},); got {s.shape}")
    # Stable sort: equal scores keep their input order (torch.argsort, used by Ultralytics, is not stable).
    return b, np.argsort(-s, kind="stable")


def fast_nms(boxes: ArrayLike, scores: ArrayLike, iou_threshold: float) -> np.ndarray:
    """Fast-NMS with ProbIoU, as Ultralytics' ``TorchNMS.fast_nms``: indices of the kept boxes, best score first.

    A box is dropped when any higher-scored box overlaps it above ``iou_threshold``, even one that is itself dropped,
    so it removes more than greedy NMS: in a chain where A overlaps B and B overlaps C, but A does not overlap C, it
    keeps only A. Use it within a window, where it matches the predictor and validator the model was selected with.
    Builds an ``(N, N)`` matrix: cap ``N`` first.
    """
    b, order = _order(boxes, scores)
    if len(b) == 0:
        return np.zeros(0, dtype=np.int64)
    iou = np.triu(batch_probiou(b[order], b[order]), k=1)
    return order[~(iou > iou_threshold).any(axis=0)]


def greedy_nms(boxes: ArrayLike, scores: ArrayLike, iou_threshold: float) -> np.ndarray:
    """Greedy NMS with ProbIoU: indices of the kept boxes, best score first.

    Only kept boxes suppress, so the chain of :func:`fast_nms` keeps A and C. Use it across windows, where the pieces
    of one long bridge form such chains. Cost is ``N x kept`` ProbIoU values, with no ``(N, N)`` matrix.
    """
    b, order = _order(boxes, scores)
    keep: list[int] = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        order = rest[probiou_one(b[best], b[rest]) <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


class LongAxis(NamedTuple):
    """The long axis of each box: the segment ``centre ± direction · half_length``."""

    centre: np.ndarray  # (..., 2)
    direction: np.ndarray  # (..., 2) unit vector along the long side, angle in [0, π)
    half_length: np.ndarray  # (...,) half the long side
    half_width: np.ndarray  # (...,) half the short side


def long_axis(boxes: ArrayLike) -> LongAxis:
    """Centre, unit direction, half-length and half-width of each box's long axis (from its canonical form).

    The direction is axial: it and its opposite describe the same axis; the one with angle in ``[0, π)`` is returned.
    For a near-square box the axis is not meaningful.
    """
    c = canonical(boxes)
    angle = c[..., 4]
    direction = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    return LongAxis(c[..., :2], direction, c[..., 2] / 2, c[..., 3] / 2)
