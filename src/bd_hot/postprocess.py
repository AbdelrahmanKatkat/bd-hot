"""Raw ONNX outputs of the windows -> GeoJSON FeatureCollection of bridge boxes (docs/postprocessing.md 5-6).

``postprocess_outputs`` is the ready-to-use postprocess the pack's ``postprocess`` calls. Stages, in this order:

1. per window, as it arrives: ``decode_obb`` (model space), drop boxes centred in padding or on a missing tile,
   flag boxes near an inner window side or no-data, georeference to EPSG:3857. Only the decoded boxes are kept;
2. one local metric frame for the whole request (every mosaic and zoom), then the fragment join and greedy ProbIoU
   NMS at 0.3 on the joined boxes (``bd_hot.merge``: join first, or NMS deletes overlapping pieces of long bridges);
3. ``min_length_m`` (off by default), then the ``bbox`` edge rule: keep a box when its centre lies in
   ``west <= lon < east``, ``south <= lat < north``; nothing is cropped;
4. features: a counterclockwise closed ``Polygon`` of the four corners (EPSG:4326, 7 decimals) with ``class`` and
   ``confidence`` only. No ``label`` (removed upstream); no ``length_m``, ``width_m``, ``bearing_deg`` (D4).

Filters come after the join, so short pieces of a long bridge are not dropped before they are joined.
"""

import logging
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from bd_hot.decode import decode_obb
from bd_hot.georef import (
    LocalFrame,
    centres_lonlat,
    cut_flags,
    on_imagery,
    rings_lonlat,
    window_boxes_to_3857,
)
from bd_hot.merge import join_fragments, suppress_duplicates
from bd_hot.mosaic import WindowMeta
from bd_hot.params import DecodeParams, InferenceParams, MergeParams, parse_decode_params, parse_merge_params

log = logging.getLogger(__name__)

# The pack's STAC classification:classes {"name": "bridge", "value": 1}; a pack test checks they are equal.
BRIDGE_CLASS_VALUE = 1
# About 1 cm; 6 decimals changed the area of a 150 x 3 m footbridge box by 1 % [M] docs/postprocessing.md 2.4.
COORD_DECIMALS = 7
CONFIDENCE_DECIMALS = 4  # as spd-hot and td-hot


class WindowOutputLike(Protocol):
    """What ``postprocess_outputs`` reads from each item (``bd_hot.serve.WindowOutput`` has these fields)."""

    raw: np.ndarray  # one window's output0, nms=None layout (1, 4 + nc + 1, N)
    window: WindowMeta
    class_index: int  # bridge channel: 0 for a 1-class model, 8 for the DOTAv1 checkpoint


def _parse(params: Mapping[str, Any] | InferenceParams | None) -> tuple[DecodeParams, MergeParams]:
    if isinstance(params, InferenceParams):
        return params.decode, params.merge
    return parse_decode_params(params), parse_merge_params(params)


def _check_bbox(bbox: Sequence[float] | None) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    values = [float(v) for v in bbox]
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"bbox must be four finite numbers [west, south, east, north], got {bbox!r}")
    west, south, east, north = values
    if not (west < east and south < north):
        raise ValueError(f"bbox must have west < east and south < north (EPSG:4326), got {bbox!r}")
    return west, south, east, north


def _feature(ring: np.ndarray, score: float) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [np.round(ring, COORD_DECIMALS).tolist()]},
        "properties": {"class": BRIDGE_CLASS_VALUE, "confidence": round(float(score), CONFIDENCE_DECIMALS)},
    }


def postprocess_outputs(
    outputs: Iterable[WindowOutputLike],
    params: Mapping[str, Any] | InferenceParams | None = None,
    *,
    bbox: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Window outputs -> GeoJSON ``FeatureCollection`` of bridge ``Polygon`` features in EPSG:4326.

    Args:
        outputs: any iterable (an iterator is consumed once, window by window) of items with ``.raw`` (one window's
            ``output0``), ``.window`` (its ``WindowMeta``) and ``.class_index`` (the bridge channel), as
            ``predict_session`` yields them. Raw outputs are not kept after their window is decoded.
        params: ``inference.*`` keys with the prefix stripped (``confidence_threshold`` / ``score_thresh``,
            ``nms_threshold`` / ``iou_threshold`` / ``nms_thresh``, ``merge_angle_deg``, ``merge_offset_m``,
            ``merge_gap_m``, ``merge_requires_edge``, ``min_length_m``), or parsed ``InferenceParams``. ``None`` and
            ``{}`` give the defaults; unknown keys are ignored.
        bbox: ``[west, south, east, north]`` in EPSG:4326 from fAIr's live serving: boxes whose centre lies outside
            are dropped (half-open), so a bridge on the boundary of two requests is reported once. ``None`` (batch
            inference) keeps everything.

    Returns:
        ``{"type": "FeatureCollection", "features": [...]}``, best confidence first; each feature has
        ``properties`` ``{"class": 1, "confidence": <float in [0, 1]>}``. Empty when nothing is found.
    """
    start = time.perf_counter()
    decode_cfg, merge_cfg = _parse(params)
    limits = _check_bbox(bbox)

    found: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    windows = decoded = off_imagery = 0
    for item in outputs:
        boxes, scores = decode_obb(
            item.raw,
            class_index=item.class_index,
            confidence_threshold=decode_cfg.confidence_threshold,
            iou_threshold=decode_cfg.nms_threshold,
        )
        window = item.window
        windows += 1
        decoded += len(boxes)
        keep = on_imagery(boxes, window)
        off_imagery += int((~keep).sum())
        boxes, scores = boxes[keep], scores[keep]
        edge, nodata = cut_flags(boxes, window)
        found.append((window_boxes_to_3857(boxes, window), scores, edge, nodata))
        log.debug(
            "window mosaic %d at (%d, %d): %d box(es) decoded, %d kept on imagery, %d near a cut",
            window.mosaic.mosaic_id,
            window.x0,
            window.y0,
            len(keep),
            int(keep.sum()),
            int(edge.sum()),
        )

    features: list[dict[str, Any]] = []
    kept = joins = across_missing = too_short = outside = 0
    if found and sum(len(f[1]) for f in found):
        boxes_3857 = np.concatenate([f[0] for f in found])
        scores = np.concatenate([f[1] for f in found])
        edge = np.concatenate([f[2] for f in found])
        nodata = np.concatenate([f[3] for f in found])
        rank = np.lexsort((boxes_3857[:, 1], boxes_3857[:, 0], -scores))  # input-order independent
        boxes_3857, scores, edge, nodata = boxes_3857[rank], scores[rank], edge[rank], nodata[rank]

        frame = LocalFrame.around(boxes_3857)
        result = join_fragments(frame.to_metres(boxes_3857), scores, merge_cfg, edge=edge, nodata=nodata)
        joins = sum(len(m) > 1 for m in result.members)
        survivors = suppress_duplicates(result.boxes, result.scores)
        kept = len(survivors)
        boxes_m, scores = result.boxes[survivors], result.scores[survivors]
        flagged = result.across_missing[survivors]
        across_missing = int(flagged.sum())
        if across_missing:
            log.debug(
                "%d joined box(es) bridge a missing tile (confidence %s)",
                across_missing,
                np.round(scores[flagged], CONFIDENCE_DECIMALS).tolist(),
            )

        long_enough = boxes_m[:, 2] >= merge_cfg.min_length_m
        too_short = int((~long_enough).sum())
        out_3857 = frame.to_3857(boxes_m)
        inside = np.ones(len(out_3857), dtype=bool)
        if limits is not None:
            west, south, east, north = limits
            lon, lat = centres_lonlat(out_3857)
            inside = (lon >= west) & (lon < east) & (lat >= south) & (lat < north)
            outside = int((long_enough & ~inside).sum())
        chosen = long_enough & inside
        features = [
            _feature(ring, score)
            for ring, score in zip(rings_lonlat(out_3857[chosen]), scores[chosen], strict=True)
        ]

    log.info(
        "postprocess: %d window(s), %d box(es) decoded, %d off imagery, %d join(s), %d box(es) after cross-window "
        "NMS (%d joined across missing tiles), %d shorter than min_length_m, %d outside bbox -> %d feature(s) in %.2f s",
        windows,
        decoded,
        off_imagery,
        joins,
        kept,
        across_missing,
        too_short,
        outside,
        len(features),
        time.perf_counter() - start,
    )
    return {"type": "FeatureCollection", "features": features}
