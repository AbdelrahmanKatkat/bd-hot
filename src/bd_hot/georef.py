"""Window pixels -> EPSG:3857 -> local metres and EPSG:4326 rings (docs/postprocessing.md 2, docs/preprocessing.md 7).

Takes canonical ``xywhr`` boxes in window pixels (``bd_hot.decode.decode_obb``) and the ``WindowMeta`` they came from;
knows nothing of the ONNX layout. Explicit affine maths and the closed-form spherical Mercator inverse of
``bd_hot.tiles``: no pyproj or affine package on the inference path.

- window ``(u, v)`` -> canvas ``(u + x0, v + y0)`` -> EPSG:3857 ``X = left + col·res``, ``Y = top - row·res``. Sides
  scale by ``res``; the angle is negated because rows grow southwards. A rectangle stays a rectangle.
- Merging thresholds are in metres: ``LocalFrame`` maps EPSG:3857 to ``(X - X0, Y - Y0)·cos φ0``. Against geodesic
  distances that is within 0.67 % at the equator and 0.2 % at 45° inside a 5 km mosaic (docs/postprocessing.md 2.3
  [M]), plus about ``|Δφ|·tan φ0`` for a box ``Δφ`` (radians) of latitude away from ``φ0``.
- Output rings are counterclockwise (RFC 7946 §3.1.6) and closed.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from bd_hot.mosaic import MosaicMeta, WindowMeta
from bd_hot.obb import canonical, corners
from bd_hot.tiles import mercator_to_lonlat

# A box this close to an inner window side or to no-data may be cut there: 2 x the largest stride (32) [P], E6.
EDGE_MARGIN_PX = 64


def _window_boxes(boxes: ArrayLike) -> np.ndarray:
    b = canonical(boxes)
    if b.ndim != 2:
        raise ValueError(f"expected boxes (K, 5) in window pixels, got shape {b.shape}")
    return b


def window_boxes_to_3857(boxes: ArrayLike, window: WindowMeta) -> np.ndarray:
    """``(K, 5)`` canonical ``xywhr`` in window pixels -> ``(K, 5)`` canonical ``xywhr`` in EPSG:3857 metres (y north)."""
    b = _window_boxes(boxes)
    m = window.mosaic
    out = np.stack(
        [
            m.left + (b[:, 0] + window.x0) * m.res,
            m.top - (b[:, 1] + window.y0) * m.res,
            b[:, 2] * m.res,
            b[:, 3] * m.res,
            -b[:, 4],
        ],
        axis=1,
    )
    return canonical(out)


def _missing_grid(mosaic: MosaicMeta) -> np.ndarray:
    grid = np.zeros((mosaic.tiles_high, mosaic.tiles_wide), dtype=bool)
    for col, row in mosaic.missing:
        grid[row, col] = True
    return grid


def on_imagery(boxes: ArrayLike, window: WindowMeta) -> np.ndarray:
    """``(K,)`` bool: the box centre lies on imagery, not in the window's padding nor on a missing tile.

    docs/preprocessing.md 7: a centre at ``u >= valid_w`` or ``v >= valid_h`` (or outside the window) is in padding;
    a centre on a tile listed in ``mosaic.missing`` lies on the 114 fill. Both are dropped.
    """
    b = _window_boxes(boxes)
    u, v = b[:, 0], b[:, 1]
    keep = (u >= 0) & (v >= 0) & (u < window.valid_w) & (v < window.valid_h)
    if window.mosaic.missing and keep.any():
        n = window.mosaic.tile_px
        col = np.floor((u[keep] + window.x0) / n).astype(np.int64)
        row = np.floor((v[keep] + window.y0) / n).astype(np.int64)
        keep[keep] = ~_missing_grid(window.mosaic)[row, col]
    return keep


def _near_missing(points: np.ndarray, mosaic: MosaicMeta, margin: float) -> np.ndarray:
    """``(K,)`` bool: the rectangle with corners ``points`` ``(K, 4, 2)`` (canvas px) comes within ``margin`` px of a
    missing tile (each tile grown by ``margin``; separating-axis test on the two axes of each)."""
    hit = np.zeros(len(points), dtype=bool)
    if not mosaic.missing or not len(points):
        return hit
    n = mosaic.tile_px
    tiles = np.asarray(mosaic.missing, dtype=np.float64)
    x0, y0 = tiles[:, 0] * n - margin, tiles[:, 1] * n - margin
    x1, y1 = (tiles[:, 0] + 1) * n + margin, (tiles[:, 1] + 1) * n + margin
    lo, hi = points.min(axis=1), points.max(axis=1)
    near = (lo[:, None, 0] <= x1) & (hi[:, None, 0] >= x0) & (lo[:, None, 1] <= y1) & (hi[:, None, 1] >= y0)
    rect = np.stack(
        [np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x1, y1], 1), np.stack([x0, y1], 1)], 1
    )
    for axis in (points[:, 1] - points[:, 0], points[:, 2] - points[:, 1]):  # the box's own two axes
        box_proj = np.einsum("kpi,ki->kp", points, axis)
        rect_proj = np.einsum("mqi,ki->kmq", rect, axis)
        near &= (box_proj.min(1)[:, None] <= rect_proj.max(2)) & (
            box_proj.max(1)[:, None] >= rect_proj.min(2)
        )
    return near.any(axis=1)


def cut_flags(
    boxes: ArrayLike, window: WindowMeta, margin_px: float = EDGE_MARGIN_PX
) -> tuple[np.ndarray, np.ndarray]:
    """``(edge, nodata)``, each ``(K,)`` bool, for boxes in window pixels (docs/postprocessing.md 3.3 step 2).

    ``nodata``: the box comes within ``margin_px`` of a missing tile. ``edge``: ``nodata``, or the box comes within
    ``margin_px`` of a window side that is not the mosaic border (the side of a padded window is the border). A box
    with neither was seen whole; the edge rule of the join (``merge_requires_edge``) needs one of two pieces flagged.
    """
    b = _window_boxes(boxes)
    m = window.mosaic
    points = corners(b)
    lo, hi = points.min(axis=1), points.max(axis=1)
    edge = np.zeros(len(b), dtype=bool)
    if window.x0 > 0:
        edge |= lo[:, 0] <= margin_px
    if window.y0 > 0:
        edge |= lo[:, 1] <= margin_px
    if window.x0 + window.valid_w < m.width:
        edge |= hi[:, 0] >= window.valid_w - margin_px
    if window.y0 + window.valid_h < m.height:
        edge |= hi[:, 1] >= window.valid_h - margin_px
    nodata = _near_missing(points + np.array([window.x0, window.y0]), m, margin_px)
    return edge | nodata, nodata


@dataclass(frozen=True)
class LocalFrame:
    """Local metric frame for merging: ``x = (X - x0)·scale``, ``y = (Y - y0)·scale``, ``scale = cos(latitude at y0)``.

    One uniform scale, so angles and box shapes are kept and ProbIoU is unchanged (it is scale invariant).
    """

    x0: float  # EPSG:3857 metres of the origin
    y0: float
    scale: float  # ground metres per EPSG:3857 metre at the origin's latitude

    @classmethod
    def around(cls, boxes_3857: ArrayLike) -> "LocalFrame":
        """Frame centred on the extent of the box centres (EPSG:3857); any frame works for an empty set."""
        b = np.asarray(boxes_3857, dtype=np.float64).reshape(-1, 5)
        if not len(b):
            return cls(0.0, 0.0, 1.0)
        x0 = float(b[:, 0].min() + b[:, 0].max()) / 2
        y0 = float(b[:, 1].min() + b[:, 1].max()) / 2
        _, lat = mercator_to_lonlat(x0, y0)
        return cls(x0, y0, math.cos(math.radians(float(lat))))

    def to_metres(self, boxes_3857: ArrayLike) -> np.ndarray:
        b = np.array(boxes_3857, dtype=np.float64).reshape(-1, 5)
        b[:, 0] = (b[:, 0] - self.x0) * self.scale
        b[:, 1] = (b[:, 1] - self.y0) * self.scale
        b[:, 2:4] *= self.scale
        return b

    def to_3857(self, boxes_m: ArrayLike) -> np.ndarray:
        b = np.array(boxes_m, dtype=np.float64).reshape(-1, 5)
        b[:, 0] = b[:, 0] / self.scale + self.x0
        b[:, 1] = b[:, 1] / self.scale + self.y0
        b[:, 2:4] /= self.scale
        return b


def centres_lonlat(boxes_3857: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """``(lon, lat)`` in degrees of the box centres."""
    b = np.asarray(boxes_3857, dtype=np.float64).reshape(-1, 5)
    return mercator_to_lonlat(b[:, 0], b[:, 1])


def rings_lonlat(boxes_3857: ArrayLike) -> np.ndarray:
    """``(K, 5, 2)`` closed counterclockwise ``[lon, lat]`` rings (EPSG:4326) of boxes in EPSG:3857.

    ``bd_hot.obb.corners`` walks clockwise with y north, so the walk is reversed; ``lon`` and ``lat`` grow with ``X``
    and ``Y``, so the orientation carries over.
    """
    b = np.asarray(boxes_3857, dtype=np.float64).reshape(-1, 5)
    points = corners(b)[:, ::-1]
    lon, lat = mercator_to_lonlat(points[..., 0], points[..., 1])
    ring = np.stack([lon, lat], axis=-1)
    return np.concatenate([ring, ring[:, :1]], axis=1)
