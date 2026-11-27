"""Raw ONNX output of one window -> oriented bridge boxes in window pixels (model space).

The model (YOLO26-obb or YOLO11-obb) is exported with ``nms=None``: ``output0`` has shape ``(1, 4 + nc + 1, N)``. For
each of the ``N`` anchors (1,344 / 5,376 / 8,400 / 21,504 at 256 / 512 / 640 / 1024 px) it holds ``cx, cy, w, h`` in
input pixels, ``nc`` class scores (sigmoid already applied in the graph) and the angle in radians: ``(sigmoid - 0.25)·π``
in ``[-π/4, 3π/4]`` for YOLO11, the raw unbounded value for YOLO26. ``w`` is not always the long side.

Decoding, in this order: the bridge class score, confidence filter (strict ``>``), top-``max_candidates`` cap, canonical
form, ProbIoU Fast-NMS (Ultralytics' predictor), cap at ``max_detections``. No CRS, affine transform or ground unit is
used: georeferencing works on the boxes returned here.
"""

import numpy as np
from numpy.typing import ArrayLike

from bd_hot.obb import canonical, fast_nms

DOTA_BRIDGE_CLASS = 8  # class index of "bridge" in the 15-class DOTAv1 checkpoints (Ultralytics DOTAv1.yaml)
MAX_CANDIDATES = 1000  # per window, before NMS: bounds the (N, N) ProbIoU matrix when the threshold is 0 [P]
MAX_DETECTIONS = 300  # per window, after NMS: Ultralytics' max_det


def _one_window(output: ArrayLike) -> np.ndarray:
    """``(1, C, N)`` or ``(C, N)`` -> ``(C, N)`` float32, refusing every other layout."""
    raw = np.asarray(output, dtype=np.float32)
    if raw.ndim not in (2, 3) or raw.shape[-2] < 6 or raw.shape[-2] >= raw.shape[-1]:
        hint = ""
        if raw.ndim in (2, 3) and raw.shape[-1] == 7:
            hint = (
                " Rows of 7 values [cx, cy, w, h, score, class, angle] come from an NMS-free (YOLO26 nms=False) or"
                " NMS-in-graph (nms=True) export: export the model with nms=None."
            )
        raise ValueError(
            f"expected the raw output of an OBB model exported with nms=None, (1, 4 + nc + 1, N) with more anchors N"
            f" than channels; got shape {raw.shape}.{hint}"
        )
    if raw.ndim == 3:
        if raw.shape[0] != 1:
            raise ValueError(
                f"decode_obb takes one window per call; got a batch of {raw.shape[0]} {raw.shape}"
            )
        raw = raw[0]
    return raw


def _bridge_channel(n_channels: int, class_index: int | None) -> int:
    nc = n_channels - 5
    if class_index is None:
        if nc != 1:
            raise ValueError(
                f"the output has {nc} classes ({n_channels} channels = 4 + nc + 1): pass class_index"
                f" ({DOTA_BRIDGE_CLASS} for the 15-class DOTAv1 checkpoints)"
            )
        class_index = 0
    if not isinstance(class_index, (int, np.integer)) or not 0 <= class_index < nc:
        raise ValueError(f"class_index {class_index!r} is not a class of this output (nc = {nc})")
    return 4 + int(class_index)


def decode_obb(
    output: ArrayLike,
    *,
    class_index: int | None = None,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.7,
    max_candidates: int = MAX_CANDIDATES,
    max_detections: int = MAX_DETECTIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Bridge boxes of one window: ``(K, 5)`` canonical ``xywhr`` in window pixels and ``(K,)`` scores, best first.

    Args:
        output: ``output0`` of one window, ``(1, 4 + nc + 1, N)`` or ``(4 + nc + 1, N)``. A batch, a transposed
            output and the ``(1, 300, 7)`` rows of ``nms=False`` / ``nms=True`` exports raise ``ValueError``.
        class_index: the bridge class: ``DOTA_BRIDGE_CLASS`` (8) for the 15-class DOTAv1 output, 0 or ``None`` for a
            1-class model (``None`` refuses a multi-class output). Its own score is used, whatever the other classes
            score, so a 15-class output decodes as the same model with only the bridge channel kept. This differs
            from Ultralytics' ``predict(classes=[8])``, which first drops anchors whose best class is not bridge.
        confidence_threshold: keep scores strictly above it. 0.25 is Ultralytics' predict default, provisional until
            the confidence sweep.
        iou_threshold: ProbIoU above which Fast-NMS drops the lower box (Ultralytics' default ``iou`` 0.7).
        max_candidates: the highest-scored boxes passed to NMS (Ultralytics' ``max_nms``, 30,000 there).
        max_detections: boxes returned at most (Ultralytics' ``max_det``).

    Rows with a non-finite value or a zero side are dropped. A negative side (YOLO26 has no DFL to keep distances
    positive) is replaced by its absolute value: the same rectangle, the same ProbIoU. The output is read as float32
    (the ONNX dtype) and the threshold compared in float32, as Ultralytics does; the results are float64, and ties in
    score keep the anchor order.
    """
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(f"confidence_threshold must be in [0, 1]; got {confidence_threshold}")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in [0, 1]; got {iou_threshold}")
    if max_candidates < 1 or max_detections < 1:
        raise ValueError(
            f"max_candidates and max_detections must be >= 1; got {max_candidates}, {max_detections}"
        )

    raw = _one_window(output)
    channel = _bridge_channel(raw.shape[0], class_index)
    rows = raw[[0, 1, 2, 3, channel, -1]]  # cx, cy, w, h, score, angle
    rows = rows[:, rows[4] > np.float32(confidence_threshold)]
    rows = rows[:, np.isfinite(rows).all(axis=0) & (rows[2] != 0) & (rows[3] != 0)]
    rows = rows[:, np.argsort(-rows[4], kind="stable")[:max_candidates]].astype(np.float64)

    boxes = np.stack([rows[0], rows[1], np.abs(rows[2]), np.abs(rows[3]), rows[5]], axis=1)
    boxes = canonical(boxes)
    kept = fast_nms(boxes, rows[4], iou_threshold)[:max_detections]
    return boxes[kept], rows[4][kept]
