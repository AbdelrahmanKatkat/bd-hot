"""Training data: a fAIr dataset (chips + labels GeoJSON) -> bridge boxes -> spatial split -> labelled training windows.

numpy and Pillow only (no shapely, pyproj, torch or ultralytics). The windows are cut by the serving code
(``bd_hot.mosaic``: same mosaics, same Pillow resampling, same grid), so training and serving see the same pixels
(docs/preprocessing.md 4.3, 8.1). Steps:

1. **Labels -> boxes** (``bridge_boxes``), in EPSG:3857 metres. fAIr labels are EPSG:4326 (or a legacy ``crs`` member
   naming EPSG:3857); EPSG:4326 -> 3857 is the closed form of ``bd_hot.tiles``. Features from OSM keep their ``tags``
   (fair/datasets.py ``osm_label_features``), so bd-hot selects the bridges itself (docs/datasets.md 4.4 step 1):
   ``highway=*`` / ``railway=*`` ways with ``bridge`` in ``BRIDGE_VALUES``, lifecycle values left out, and
   ``man_made=bridge`` outlines. A feature without ``bridge`` or ``man_made`` tags is an own label (fAIr keeps only its
   ``class``) and is taken as a bridge.

   - Polygon / MultiPolygon (an outline): its minimum-area rectangle (numpy rotating calipers, the rectangle
     ``shapely.oriented_envelope`` gives). Mercator is conformal, so the rectangle is the minimum one on the ground too.
     A degenerate outline (no area) is dropped.
   - LineString / MultiLineString (a bridge way, the usual case): split into straight-enough pieces by Douglas-Peucker
     with a tolerance of half the deck width, so a piece's centre line stays inside the deck along its chord; each piece
     becomes the rectangle along its chord that covers its vertices, widened by half the deck width on each side (flat
     caps). A straight way is one box, a bend or a ramp several (research.md 3.3). Deck width (``deck_width_m``):
     ``width``, then ``est_width`` (metres), then a PROVISIONAL default per class until E1 fits the rule (D5). A way
     whose midpoint lies inside an outline is consumed by it (datasets.md 4.4 step 2). Parallel ways of one structure
     are not clustered: each way gives its own boxes (open: docs/datasets.md 4.4 step 3).

2. **Split** (``split_chips``): blocks of ``K`` tiles at least one window wide (``K = ceil(S * model_gsd_m / tile
   ground size)``, docs/preprocessing.md 8.4), drawn into validation with ``split_seed`` until ``val_ratio`` of the
   chips; training chips within ``split_buffer_m`` of a validation chip are left out of both. The chips are split
   before any mosaic is built, so no window mixes the two splits.

3. **Windows** (``plan_training_windows``): each split is mosaicked and windowed as serving does. Every bridge belongs
   to the split holding its centre; elsewhere it is greyed (painted 114), so a validation window never shows part of a
   training bridge. A bridge cut by a window edge follows ``cut_policy`` (``window_labels``). Training also gets
   bridge-centred windows and keeps ``empty_window_ratio`` empty windows per window with a bridge; validation keeps
   every window (the natural ratio).

4. **Pixels** (``iter_training_windows``): the windows rendered by ``bd_hot.mosaic``, greyed regions painted.
   ``bd_hot.yolo_dataset`` writes them as an Ultralytics OBB folder.

Boxes are ``xywhr`` arrays (``bd_hot.obb``). In this module the ``w`` of a box is its extent **along the bridge axis**
(the way's direction, or the long side of an outline), which can be the short side for a bridge wider than long;
``obb.canonical`` is applied only to the labels that are written.
"""

import itertools
import json
import logging
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from bd_hot.chips import Chip, list_chips
from bd_hot.mosaic import PAD_VALUE, MosaicPlan, WindowMeta, iter_window_images, plan_mosaics
from bd_hot.obb import canonical, corners
from bd_hot.params import DatasetParams, parse_dataset_params, parse_preprocess_params
from bd_hot.tiles import EARTH_RADIUS_M, HALF_WORLD_M, lonlat_to_mercator, row_latitude, tile_size_m

log = logging.getLogger(__name__)

LABEL_SUFFIXES = (".geojson", ".json")
# docs/datasets.md 4.4 step 1 (research.md 3.3): bridge values of a carried way. `low_water_crossing` (marked [?] there),
# `boardwalk` (over marsh, not across an obstacle) and `aqueduct` (D6, later) are left out.
BRIDGE_VALUES = frozenset({"yes", "viaduct", "cantilever", "covered", "movable", "trestle"})
LIFECYCLE_VALUES = frozenset({"abandoned", "construction", "proposed", "disused", "razed"})
# The foot-type `highway` classes of docs/datasets.md 4.2 (the ones scripts/score_bridges.py treats as narrow).
FOOTWAY_CLASSES = frozenset({"footway", "path", "steps", "cycleway", "pedestrian", "bridleway"})
# E1 [M] (research/experiments/E1, 2026-11-27): median out-to-out deck width (ground metres) per OSM class, fitted on
# 1,161 decks carrying one way (US NBI item 52 matched to OSM, n 730; Dutch BGT `dek`, n 431). Held out by state / box:
# median abs error 1.8 m, p90 5.4 m (the former 4 m / 10 m rule: 2.5 m, 6.8 m). Footbridge widths are Dutch only (NBI has
# no pedestrian-only records), and the pilot's carriageway tags suggest narrower roads in the Global South (unvalidated).
DECK_WIDTH_BY_CLASS_M = {
    "footway": 2.4, "steps": 2.4, "path": 2.0, "bridleway": 2.0, "cycleway": 4.8, "pedestrian": 6.8, "track": 3.7,
    "service": 5.3, "residential": 8.2, "living_street": 8.2, "unclassified": 9.1, "tertiary": 10.1,
    "secondary": 11.2, "primary": 14.4, "trunk": 13.9, "motorway": 13.9, "motorway_link": 10.6, "trunk_link": 10.6,
    "primary_link": 10.6, "secondary_link": 10.6, "tertiary_link": 10.6,
}  # fmt: skip
# E1 [M]: OSM `lanes` 3 and >= 4 (US, n 26 / 29) as a minimum width for roads that are not foot-type.
DECK_WIDTH_BY_LANES_M = {3: 17.6, 4: 23.0}
# E1 [M]: a `width` tag measures the carriageway or path; the deck is a median 1.0 m wider (Dutch decks, n 37). Tags above
# 40 m are ignored (NBI deck width p99 41.5 m).
WIDTH_TAG_MARGIN_M = 1.0
WIDTH_TAG_MAX_M = 40.0
GREY_MARGIN_PX = 2  # [P] docs/preprocessing.md 8.2.4: a greyed stub is painted with a 2 px margin
# Ultralytics' candidate filter drops boxes under 2 px on a side after augmentation (data/augment.py:1413-1418,
# wh_thr=2) and leaves their pixels; a cut part smaller than that is greyed instead of labelled.
MIN_LABEL_PX = 2.0
SPLITS = ("train", "val")

_WGS84_CRS = {
    "epsg:4326",
    "crs84",
    "ogc:1.3:crs84",
    "urn:ogc:def:crs:ogc:1.3:crs84",
    "urn:ogc:def:crs:epsg::4326",
}
_MERCATOR_CRS = {"epsg:3857", "epsg:900913", "epsg:102100", "urn:ogc:def:crs:epsg::3857"}
_POLYGONS = ("Polygon", "MultiPolygon")
_LINES = ("LineString", "MultiLineString")
_METRES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)?")
_WHOLE = 1.0 - 1e-6  # visible share at which a box counts as whole


# --------------------------------------------------------------------------------------------------------------------
# 1. Labels -> boxes in EPSG:3857
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BridgeBox:
    """One label box in EPSG:3857 metres (y up); ``length`` runs along the bridge axis at ``angle``."""

    cx: float
    cy: float
    length: float  # extent along the bridge axis
    width: float  # extent across it, EPSG:3857 metres (ground metres / cos(latitude))
    angle: float  # direction of the axis, radians from +x (east) towards +y (north)
    source: str  # "outline" (a polygon) or "line" (a bridge way, or one straight piece of it)
    width_source: str  # "outline", "width", "est_width", "class", "lanes" or "default"
    feature: int  # index of the feature in the labels file

    @property
    def xywhr(self) -> np.ndarray:
        return np.array([self.cx, self.cy, self.length, self.width, self.angle])


def find_labels_file(labels: str | Path) -> Path:
    """The labels file: ``labels`` itself if it is a ``.geojson`` / ``.json`` file, else the one such file under it."""
    root = Path(labels)
    if root.is_file() and root.suffix.lower() in LABEL_SUFFIXES:
        return root
    if not root.is_dir():
        raise FileNotFoundError(f"labels {root} is neither a .geojson/.json file nor a folder")
    matches = sorted(root.rglob("*.geojson")) or sorted(root.rglob("*.json"))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one .geojson (or .json) under {root}, found {len(matches)}")
    return matches[0]


def _is_mercator(collection: Mapping[str, Any]) -> bool:
    """True for EPSG:3857 coordinates (legacy ``crs`` member), False for EPSG:4326 (RFC 7946, the default)."""
    crs = collection.get("crs")
    properties = crs.get("properties") if isinstance(crs, Mapping) else None
    name = properties.get("name") if isinstance(properties, Mapping) else None
    if not isinstance(name, str) or not name:
        return False
    key = name.strip().lower()
    if key in _WGS84_CRS:
        return False
    if key in _MERCATOR_CRS:
        return True
    raise ValueError(
        f"labels CRS {name!r} is not supported: bd-hot reads EPSG:4326 (GeoJSON) or EPSG:3857 labels"
    )


def _xy(coords: Any, mercator: bool) -> np.ndarray:
    """A GeoJSON position list -> ``(N, 2)`` EPSG:3857 metres (extra dimensions ignored)."""
    points = np.array([position[:2] for position in coords], dtype=np.float64).reshape(-1, 2)
    if mercator or not len(points):
        return points
    x, y = lonlat_to_mercator(points[:, 0], points[:, 1])
    return np.stack([x, y], axis=1)


def _parts(geometry: Mapping[str, Any], mercator: bool) -> list[np.ndarray]:
    """Exterior rings of a (Multi)Polygon, or the lines of a (Multi)LineString, in EPSG:3857."""
    kind, coords = geometry.get("type"), geometry.get("coordinates") or []
    if kind == "Polygon":
        return [_xy(coords[0], mercator)] if coords else []
    if kind == "MultiPolygon":
        return [_xy(polygon[0], mercator) for polygon in coords if polygon]
    if kind == "LineString":
        return [_xy(coords, mercator)]
    return [_xy(line, mercator) for line in coords]


def _tags(properties: Mapping[str, Any]) -> Mapping[str, Any]:
    """OSM tags of a fAIr label: the full ``tags`` member when present, else the properties themselves."""
    tags = properties.get("tags")
    return tags if isinstance(tags, Mapping) else properties


def _tag(tags: Mapping[str, Any], key: str) -> str:
    value = tags.get(key)
    return value.strip().lower() if isinstance(value, str) else ""


def _is_bridge_way(tags: Mapping[str, Any]) -> bool:
    """A carried way on a bridge (docs/datasets.md 4.4 step 1)."""
    if _tag(tags, "bridge") not in BRIDGE_VALUES:
        return False
    return any(_tag(tags, key) not in ("", *LIFECYCLE_VALUES) for key in ("highway", "railway"))


def _parse_metres(value: Any) -> float | None:
    """A width tag in metres (``5``, ``5.5``, ``5 m``); anything else (feet, ranges, text) is None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str) and (match := _METRES_RE.fullmatch(value.strip().lower())):
        number = float(match.group(1))
    else:
        return None
    return number if math.isfinite(number) and number > 0 else None


def deck_width_m(tags: Mapping[str, Any], params: DatasetParams | None = None) -> tuple[float, str]:
    """``(ground metres, source)`` of a bridge way's deck (E1, docs/datasets.md 4.4 step 4).

    In order: a ``width`` or ``est_width`` tag up to ``WIDTH_TAG_MAX_M`` plus ``WIDTH_TAG_MARGIN_M`` (tags measure the
    carriageway); the class width of ``DECK_WIDTH_BY_CLASS_M``, raised to ``DECK_WIDTH_BY_LANES_M`` for a road with 3 or
    more ``lanes``; ``default_width_m`` for other ways (railways, unknown classes).
    """
    cfg = params or DatasetParams()
    for key in ("width", "est_width"):
        width = _parse_metres(tags.get(key))
        if width is not None and width <= WIDTH_TAG_MAX_M:
            return width + WIDTH_TAG_MARGIN_M, key
    highway = _tag(tags, "highway")
    width, source = DECK_WIDTH_BY_CLASS_M.get(highway), "class"
    if highway not in FOOTWAY_CLASSES:
        lanes = _parse_lanes(tags.get("lanes"))
        lane_width = DECK_WIDTH_BY_LANES_M.get(min(lanes, 4)) if lanes else None
        if lane_width is not None and lane_width > (width or 0.0):
            width, source = lane_width, "lanes"
    if width is None:
        return cfg.default_width_m, "default"
    return width, source


def _parse_lanes(value: Any) -> int | None:
    """A whole ``lanes`` count (``2``, ``"3"``); anything else (``"2;3"``, text) is None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip()) or None
    return None


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain), counterclockwise, collinear points removed."""
    pts = np.unique(points, axis=0)
    if len(pts) < 3:
        return pts

    def chain(sequence: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for p in sequence:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0:
                    break
                out.pop()
            out.append(p)
        return out

    lower, upper = chain(pts), chain(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def min_area_rect(points: ArrayLike) -> np.ndarray | None:
    """Canonical ``xywhr`` of the minimum-area rectangle around ``points`` ``(N, 2)``; None when they span no area.

    Rotating calipers: one side of the minimum rectangle lies on a hull edge (Freeman and Shapira 1975), so every hull
    edge direction is tried. Computed about the points' mean, so EPSG:3857 magnitudes cost no precision.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return None
    origin = pts.mean(axis=0)
    hull = _hull(pts - origin)
    if len(hull) < 3:
        return None
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    u = hull[None, :, 0] * cos + hull[None, :, 1] * sin
    v = -hull[None, :, 0] * sin + hull[None, :, 1] * cos
    extent_u, extent_v = u.max(axis=1) - u.min(axis=1), v.max(axis=1) - v.min(axis=1)
    best = int(np.argmin(extent_u * extent_v))
    scale = max(extent_u[best], extent_v[best])
    if extent_u[best] * extent_v[best] <= 1e-12 * scale**2:
        return None
    mid_u = (u[best].max() + u[best].min()) / 2
    mid_v = (v[best].max() + v[best].min()) / 2
    c, s = math.cos(angles[best]), math.sin(angles[best])
    box = [origin[0] + mid_u * c - mid_v * s, origin[1] + mid_u * s + mid_v * c]
    return canonical([*box, extent_u[best], extent_v[best], angles[best]])


def _douglas_peucker(points: np.ndarray, tolerance: float) -> list[int]:
    """Indices of the vertices Douglas-Peucker keeps: every vertex lies within ``tolerance`` of its piece's chord."""
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        chord = points[last] - points[first]
        length = math.hypot(*chord)
        rel = points[first + 1 : last] - points[first]
        if length > 0:
            dist = np.abs(chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / length
        else:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        worst = int(np.argmax(dist))
        if dist[worst] > tolerance:
            split = first + 1 + worst
            keep.add(split)
            stack.extend([(first, split), (split, last)])
    return sorted(keep)


def line_boxes(points: ArrayLike, half_width: float) -> np.ndarray:
    """Boxes ``(K, 5)`` along a polyline ``(N, 2)``: one per straight-enough piece, ``w`` along the piece's chord.

    Pieces come from Douglas-Peucker with ``half_width`` as tolerance. Each box is the rectangle along the piece's chord
    that covers its vertices, widened by ``half_width`` on each side, with flat ends at the end vertices. Units are the
    caller's (EPSG:3857 metres here); a line with fewer than two distinct points gives no box.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 5))
    pts = pts[np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]]  # drop repeated vertices
    if len(pts) < 2:
        return np.zeros((0, 5))
    origin = pts[0]
    local = pts - origin
    keep = _douglas_peucker(local, half_width)
    boxes = []
    for first, last in itertools.pairwise(keep):
        piece = local[first : last + 1]
        chord = piece[-1] - piece[0]
        length = math.hypot(*chord)
        if length == 0:  # a closed piece: no chord direction (Douglas-Peucker split it if it is long)
            continue
        axis = chord / length
        normal = np.array([-axis[1], axis[0]])
        along, across = (piece - piece[0]) @ axis, (piece - piece[0]) @ normal
        s0, s1 = along.min(), along.max()
        t0, t1 = across.min() - half_width, across.max() + half_width
        centre = origin + piece[0] + axis * (s0 + s1) / 2 + normal * (t0 + t1) / 2
        boxes.append([centre[0], centre[1], s1 - s0, t1 - t0, math.atan2(axis[1], axis[0])])
    return np.array(boxes, dtype=np.float64).reshape(-1, 5)


def _midpoint(points: np.ndarray) -> np.ndarray:
    """The point halfway along a polyline."""
    steps = np.hypot(*np.diff(points, axis=0).T)
    total = steps.sum()
    if total == 0:
        return points[0]
    reach = np.cumsum(steps)
    i = int(np.searchsorted(reach, total / 2))
    before = reach[i] - steps[i]
    t = (total / 2 - before) / steps[i] if steps[i] > 0 else 0.0
    return points[i] + t * (points[i + 1] - points[i])


def _inside(point: np.ndarray, box: BridgeBox) -> bool:
    d = point - (box.cx, box.cy)
    c, s = math.cos(box.angle), math.sin(box.angle)
    return abs(d[0] * c + d[1] * s) <= box.length / 2 and abs(-d[0] * s + d[1] * c) <= box.width / 2


def bridge_boxes(
    labels: str | Path | Mapping[str, Any], params: DatasetParams | Mapping[str, Any] | None = None
) -> list[BridgeBox]:
    """Bridge label boxes in EPSG:3857 from a labels GeoJSON (a file, a folder holding one, or the parsed collection).

    Outlines first, then the boxes of the bridge ways not consumed by an outline; features that are not bridges, points
    and degenerate geometry are skipped and counted in the log.
    """
    cfg = params if isinstance(params, DatasetParams) else parse_dataset_params(params)
    if isinstance(labels, Mapping):
        collection = labels
    else:
        collection = json.loads(find_labels_file(labels).read_text(encoding="utf-8"))
    if not isinstance(collection, Mapping) or collection.get("type") != "FeatureCollection":
        raise ValueError("labels must be a GeoJSON FeatureCollection")
    features = collection.get("features") or []
    if not isinstance(features, list):
        raise TypeError("the FeatureCollection's 'features' must be a list")
    mercator = _is_mercator(collection)

    outlines: list[BridgeBox] = []
    ways: list[tuple[int, list[np.ndarray], Mapping[str, Any]]] = []
    skipped: Counter[str] = Counter()
    for index, feature in enumerate(features):
        geometry = feature.get("geometry") if isinstance(feature, Mapping) else None
        if not isinstance(geometry, Mapping):
            skipped["no geometry"] += 1
            continue
        properties = feature.get("properties") or {}
        tags = _tags(properties)
        osm = "bridge" in tags or "man_made" in tags
        outline = _tag(tags, "man_made") == "bridge"
        kind = geometry.get("type")
        parts = _parts(geometry, mercator) if kind in (*_POLYGONS, *_LINES) else []
        closed = bool(parts) and all(len(p) >= 4 and np.array_equal(p[0], p[-1]) for p in parts)
        if kind in _POLYGONS or (kind in _LINES and osm and outline and closed):
            if osm and not (outline or _is_bridge_way(tags)):
                skipped["polygon that is not a bridge"] += 1
                continue
            rect = min_area_rect(np.concatenate(parts)) if parts else None
            if rect is None:
                skipped["degenerate outline"] += 1
                continue
            outlines.append(BridgeBox(*map(float, rect), "outline", "outline", index))
        elif kind in _LINES:
            if osm and not _is_bridge_way(tags):
                skipped["line that is not a bridge way"] += 1
                continue
            ways.append((index, parts, tags))
        else:
            skipped[f"{kind} geometry"] += 1

    boxes = list(outlines)
    for index, parts, tags in ways:
        width_m, width_source = deck_width_m(tags, cfg)
        for part in parts:
            if len(part) < 2:
                skipped["line with fewer than 2 points"] += 1
                continue
            middle = _midpoint(part)
            if any(_inside(middle, box) for box in outlines):
                skipped["way inside an outline"] += 1
                continue
            # EPSG:3857 metres per ground metre: 1 / cos(latitude) = cosh(y / R)
            scale = math.cosh(middle[1] / EARTH_RADIUS_M)
            pieces = line_boxes(part, width_m * scale / 2)
            if not len(pieces):
                skipped["line with fewer than 2 points"] += 1
            boxes.extend(BridgeBox(*map(float, b), "line", width_source, index) for b in pieces)
    log.info(
        "%d bridge box(es) from %d feature(s): %d outline(s), %d box(es) from %d way(s); skipped %s",
        len(boxes),
        len(features),
        len(outlines),
        len(boxes) - len(outlines),
        len(ways),
        dict(skipped) or "none",
    )
    return boxes


# --------------------------------------------------------------------------------------------------------------------
# 2. Spatial split
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChipSplit:
    """Chips per split. Blocks and the buffer are measured on the tile grid of ``zoom`` (the finest zoom present)."""

    train: tuple[Chip, ...]
    val: tuple[Chip, ...]
    buffer: tuple[
        Chip, ...
    ]  # training-side chips within split_buffer_m of a validation chip: in neither split
    zoom: int
    block_tiles: int  # block side in tiles of `zoom`

    def of(self, name: str) -> tuple[Chip, ...]:
        return {"train": self.train, "val": self.val, "buffer": self.buffer}[name]


def _tile_ground_m(chips: Sequence[Chip], zoom: int) -> float:
    """Ground size of one tile of ``zoom`` at the latitude of the chips' middle row."""
    rows = [(c.y * 2 ** (zoom - c.zoom), (c.y + 1) * 2 ** (zoom - c.zoom)) for c in chips]
    middle = (min(r[0] for r in rows) + max(r[1] for r in rows)) / 2
    return tile_size_m(zoom) * math.cos(math.radians(row_latitude(middle, zoom)))


def split_chips(
    chips: Iterable[Chip],
    window_size: int,
    model_gsd_m: float,
    params: DatasetParams | Mapping[str, Any] | None = None,
) -> ChipSplit:
    """Spatial block split of the chips (docs/preprocessing.md 8.4); deterministic for one ``split_seed``.

    Blocks are ``K x K`` tiles of the finest zoom, aligned on the tile grid, with ``K`` the smallest number of tiles
    covering one window (``window_size * model_gsd_m`` ground metres). A dataset smaller than two blocks gets smaller
    blocks, with a warning. Blocks are drawn in a seeded order and added to validation while that brings it closer to
    ``val_ratio`` of the chips; both splits keep at least one chip. With ``split_buffer_m > 0`` the training chips within
    that distance of a validation chip are moved to ``buffer`` (left out of both).
    """
    cfg = params if isinstance(params, DatasetParams) else parse_dataset_params(params)
    chips = sorted(chips, key=lambda c: (c.zoom, c.y, c.x, str(c.path)))
    if len(chips) < 2:
        raise ValueError(f"a train/validation split needs at least 2 chips, got {len(chips)}")
    zoom = max(c.zoom for c in chips)
    tile_m = _tile_ground_m(chips, zoom)
    wanted = max(1, math.ceil(window_size * model_gsd_m / tile_m))

    def finest(chip: Chip) -> tuple[int, int, int]:
        factor = 2 ** (zoom - chip.zoom)
        return chip.x * factor, chip.y * factor, factor

    k = wanted
    while True:
        blocks: dict[tuple[int, int], list[Chip]] = {}
        for chip in chips:
            x, y, _ = finest(chip)
            blocks.setdefault((x // k, y // k), []).append(chip)
        if len(blocks) >= 2 or k == 1:
            break
        k = max(1, k // 2)
    if len(blocks) < 2:
        raise ValueError("every chip lies in one tile: a spatial split needs chips on at least two tiles")
    if k < wanted:
        log.warning(
            "the dataset is smaller than two blocks of one window (%d tiles of zoom %d); split with %d-tile blocks, so "
            "training and validation windows can share nearby content",
            wanted,
            zoom,
            k,
        )

    rng = np.random.default_rng(cfg.split_seed)
    keys = sorted(blocks)
    order = [keys[i] for i in rng.permutation(len(keys))]
    target = cfg.val_ratio * len(chips)
    val_keys: list[tuple[int, int]] = []
    n_val = 0
    for key in order:
        size = len(blocks[key])
        if n_val + size < len(chips) and abs(n_val + size - target) < abs(n_val - target):
            val_keys.append(key)
            n_val += size
    if not val_keys:  # every block is far larger than the target: take the smallest
        val_keys.append(min(order, key=lambda key: len(blocks[key])))
    val = [chip for key in val_keys for chip in blocks[key]]
    val_set = set(val)
    train = [chip for chip in chips if chip not in val_set]

    buffer: list[Chip] = []
    if cfg.split_buffer_m > 0:
        reach = math.ceil(cfg.split_buffer_m / tile_m)
        covered = set()
        for chip in val:
            x, y, factor = finest(chip)
            covered.update((i, j) for i in range(x, x + factor) for j in range(y, y + factor))
        kept = []
        for chip in train:
            x, y, factor = finest(chip)
            near = any(
                (i, j) in covered
                for i in range(x - reach, x + factor + reach)
                for j in range(y - reach, y + factor + reach)
            )
            (buffer if near else kept).append(chip)
        train = kept
        if not train:
            raise ValueError(
                f"split_buffer_m = {cfg.split_buffer_m} m leaves no training chip; lower it or add chips"
            )
    log.info(
        "split %d chip(s): %d train, %d val, %d buffer; %d-tile blocks at zoom %d (%d block(s), %d in val)",
        len(chips),
        len(train),
        len(val),
        len(buffer),
        k,
        zoom,
        len(blocks),
        len(val_keys),
    )

    def ordered(items: list[Chip]) -> tuple[Chip, ...]:
        return tuple(sorted(items, key=lambda c: c.path.name))

    return ChipSplit(ordered(train), ordered(val), ordered(buffer), zoom, k)


def bridge_owners(boxes: Sequence[BridgeBox], split: ChipSplit) -> list[str | None]:
    """The split each box belongs to: the one holding its centre, else its quarter points, else its ends; else None."""
    lookup = {(c.zoom, c.x, c.y): name for name in ("train", "val", "buffer") for c in split.of(name)}
    zooms = sorted({zoom for zoom, _, _ in lookup})
    owners: list[str | None] = []
    for box in boxes:
        owner = None
        axis = np.array([math.cos(box.angle), math.sin(box.angle)]) * box.length
        for fraction in (0.0, -0.25, 0.25, -0.5, 0.5):
            x, y = np.array([box.cx, box.cy]) + fraction * axis
            for zoom in zooms:
                size = tile_size_m(zoom)
                key = (zoom, math.floor((x + HALF_WORLD_M) / size), math.floor((HALF_WORLD_M - y) / size))
                if key in lookup:
                    owner = lookup[key]
                    break
            if owner is not None:
                break
        owners.append(owner)
    return owners


# --------------------------------------------------------------------------------------------------------------------
# 3. Labels of one window (cut bridges)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class WindowLabels:
    """What one training window holds, in window pixels (y down)."""

    window: WindowMeta
    # (K, 5) canonical xywhr: the bridge labels to write
    boxes: np.ndarray
    # (G, 5) xywhr: rectangles painted 114 (stubs and other splits' bridges, margin included)
    grey: np.ndarray
    # counts in this window: whole, clipped, stub_greyed, foreign_greyed, stub_left
    events: Mapping[str, int]


def _clip_to_rect(polygon: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Sutherland-Hodgman: a convex polygon ``(k, 2)`` clipped to the rectangle ``[x0, x1] x [y0, y1]``."""
    out = polygon
    for axis, bound, keep_above in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not len(out):
            break
        inside = out[:, axis] >= bound if keep_above else out[:, axis] <= bound
        points = []
        for i in range(len(out)):
            p, q = out[i], out[(i + 1) % len(out)]
            p_in, q_in = inside[i], inside[(i + 1) % len(out)]
            if p_in:
                points.append(p)
            if p_in != q_in:
                t = (bound - p[axis]) / (q[axis] - p[axis])
                points.append(p + t * (q - p))
        out = np.array(points).reshape(-1, 2)
    return out


def _area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def _visible_rects(window: WindowMeta, present: set[tuple[int, int]] | None) -> list[tuple[float, ...]]:
    """The window's canvas rectangle, minus missing tiles, as disjoint rectangles."""
    x0, y0 = window.x0, window.y0
    x1, y1 = x0 + window.valid_w, y0 + window.valid_h
    if present is None:
        return [(x0, y0, x1, y1)]
    n = window.mosaic.tile_px
    cols = range(x0 // n, (x1 - 1) // n + 1)
    rows = range(y0 // n, (y1 - 1) // n + 1)
    if all((c, r) in present for c in cols for r in rows):
        return [(x0, y0, x1, y1)]
    return [
        (max(x0, c * n), max(y0, r * n), min(x1, (c + 1) * n), min(y1, (r + 1) * n))
        for r in rows
        for c in cols
        if (c, r) in present
    ]


def axis_aligned_bounds(boxes: np.ndarray) -> np.ndarray:
    """``(N, 4)`` axis-aligned bounds ``x0, y0, x1, y1`` of ``xywhr`` boxes."""
    c, s = np.abs(np.cos(boxes[:, 4])), np.abs(np.sin(boxes[:, 4]))
    half_x = (boxes[:, 2] * c + boxes[:, 3] * s) / 2
    half_y = (boxes[:, 2] * s + boxes[:, 3] * c) / 2
    return np.stack(
        [boxes[:, 0] - half_x, boxes[:, 1] - half_y, boxes[:, 0] + half_x, boxes[:, 1] + half_y], axis=1
    )


def window_labels(
    window: WindowMeta,
    boxes: ArrayLike,
    owned: ArrayLike,
    params: DatasetParams | Mapping[str, Any] | None = None,
    present: set[tuple[int, int]] | None = None,
) -> WindowLabels:
    """Labels and greyed regions of one window, from boxes ``(N, 5)`` in **canvas** pixels (``w`` along the axis).

    ``owned[i]`` is True when box ``i`` belongs to this window's split; ``present`` holds the ``(column, row)`` canvas
    tiles that have a chip (None: all). The visible part of a box is the box clipped to the window's canvas area minus
    missing tiles; ``iof`` is its area over the box's. A box of another split is greyed wherever visible. An own box:

    - whole (``iof`` = 1): labelled as it is;
    - cut: its visible part becomes the rectangle aligned with the box that bounds it (Ultralytics'
      ``Instances.clip(preserve_obb=True)``), and ``cut_policy`` decides:

      | policy | labelled when | otherwise |
      |---|---|---|
      | ``grey`` | ``iof >= cut_iof_thr`` or visible length >= ``cut_length_ratio`` x deck width | painted 114 |
      | ``clip`` | always | painted 114 |
      | ``iof`` | ``iof >= cut_iof_thr`` | left visible, unlabelled (Ultralytics ``split_dota``) |

      A cut part under 2 px on a side is never labelled (Ultralytics' candidate filter would drop it and leave its
      pixels): ``grey`` and ``clip`` paint it.

    Greyed rectangles are the whole box plus ``GREY_MARGIN_PX`` on each side (pixels outside the visible area are 114
    already); painting never covers a labelled box.
    """
    cfg = params if isinstance(params, DatasetParams) else parse_dataset_params(params)
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    own = np.broadcast_to(np.asarray(owned, dtype=bool), (len(b),))
    rects = _visible_rects(window, present)
    x0, y0 = window.x0, window.y0
    x1, y1 = x0 + window.valid_w, y0 + window.valid_h
    events: Counter[str] = Counter()
    kept: list[np.ndarray] = []
    grey: list[np.ndarray] = []
    if len(b) and rects:
        bounds = axis_aligned_bounds(b)
        touching = (bounds[:, 0] < x1) & (bounds[:, 2] > x0) & (bounds[:, 1] < y1) & (bounds[:, 3] > y0)
        quads = corners(b)
        for i in np.flatnonzero(touching):
            box = b[i]
            pieces = [p for r in rects if len(p := _clip_to_rect(quads[i], *r)) >= 3]
            visible = sum(_area(p) for p in pieces)
            full = box[2] * box[3]
            if full <= 0 or visible <= 1e-9 * full:
                continue
            margin = np.array([0, 0, 2 * GREY_MARGIN_PX, 2 * GREY_MARGIN_PX, 0])
            if not own[i]:
                grey.append(box + margin)
                events["foreign_greyed"] += 1
                continue
            iof = visible / full
            if iof >= _WHOLE:
                kept.append(box)
                events["whole"] += 1
                continue
            axis = np.array([math.cos(box[4]), math.sin(box[4])])
            normal = np.array([-axis[1], axis[0]])
            rel = np.concatenate(pieces) - box[:2]
            s, t = rel @ axis, rel @ normal
            length, width = s.max() - s.min(), t.max() - t.min()
            centre = box[:2] + axis * (s.max() + s.min()) / 2 + normal * (t.max() + t.min()) / 2
            clipped = np.array([*centre, length, width, box[4]])
            large = length >= MIN_LABEL_PX and width >= MIN_LABEL_PX
            if cfg.cut_policy == "iof":
                keep = iof >= cfg.cut_iof_thr
            elif cfg.cut_policy == "clip":
                keep = large
            else:
                keep = large and (iof >= cfg.cut_iof_thr or length >= cfg.cut_length_ratio * box[3])
            if keep:
                kept.append(clipped)
                events["clipped"] += 1
            elif cfg.cut_policy == "iof":
                events["stub_left"] += 1
            else:
                grey.append(box + margin)
                events["stub_greyed"] += 1
    shift = np.array([x0, y0, 0, 0, 0], dtype=np.float64)
    labels = canonical(np.array(kept).reshape(-1, 5) - shift) if kept else np.zeros((0, 5))
    greyed = np.array(grey).reshape(-1, 5) - shift if grey else np.zeros((0, 5))
    return WindowLabels(window, labels, greyed, dict(events))


# --------------------------------------------------------------------------------------------------------------------
# 4. Training windows of a dataset
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SplitWindows:
    """The windows of one split to write: each mosaic plan carries the selected windows, ``labels`` their content."""

    name: str
    plans: tuple[MosaicPlan, ...]
    labels: Mapping[tuple[int, int, int], WindowLabels]  # (mosaic_id, x0, y0) -> labels

    def __len__(self) -> int:
        return sum(len(plan.windows) for plan in self.plans)


@dataclass(frozen=True, eq=False)
class TrainingPlan:
    """Everything needed to write the training folder, before any pixel is read."""

    window_size: int
    split: ChipSplit
    boxes: tuple[BridgeBox, ...]
    owners: tuple[str | None, ...]  # split of each box ("train", "val", "buffer"), None when on no chip
    train: SplitWindows
    val: SplitWindows
    stats: Mapping[str, int]
    max_block_px: int

    def windows(self, name: str) -> SplitWindows:
        return {"train": self.train, "val": self.val}[name]


def canvas_boxes(boxes: Sequence[BridgeBox], plan: MosaicPlan) -> np.ndarray:
    """EPSG:3857 boxes -> canvas pixels of ``plan`` (y down, so the angle changes sign)."""
    meta = plan.meta
    xywhr = np.array([b.xywhr for b in boxes], dtype=np.float64).reshape(-1, 5)
    return np.stack(
        [
            (xywhr[:, 0] - meta.left) / meta.res,
            (meta.top - xywhr[:, 1]) / meta.res,
            xywhr[:, 2] / meta.res,
            xywhr[:, 3] / meta.res,
            -xywhr[:, 4],
        ],
        axis=1,
    )


def _centred_windows(
    plan: MosaicPlan, boxes: np.ndarray, owned: np.ndarray, rng: np.random.Generator
) -> list[WindowMeta]:
    """One window per own box that fits in a window, lies on chips only and is whole in no grid window.

    The window is placed at a random offset that keeps the box's axis-aligned bounds inside it (docs/augmentation.md
    4.7 point 4); boxes are visited in order, so the draw is deterministic for one seed. A box reaching a missing tile
    (another split's, or no chip) can never be seen whole, so it gets no window.
    """
    meta = plan.meta
    size = plan.windows[0].size if plan.windows else None
    if size is None or not len(boxes):
        return []
    bounds = axis_aligned_bounds(boxes)
    grid = np.array(
        [(w.x0, w.y0, w.x0 + w.valid_w, w.y0 + w.valid_h) for w in plan.windows], dtype=np.float64
    )
    taken = {(w.x0, w.y0) for w in plan.windows}
    n = meta.tile_px
    extra = []
    for i in np.flatnonzero(owned):
        bx0, by0, bx1, by1 = bounds[i]
        if (
            bx0 < 0
            or by0 < 0
            or bx1 > meta.width
            or by1 > meta.height
            or bx1 - bx0 > size
            or by1 - by0 > size
        ):
            continue
        cols = range(int(bx0 // n), math.ceil(bx1 / n))
        rows = range(int(by0 // n), math.ceil(by1 / n))
        if any((c, r) not in plan.chips for c in cols for r in rows):
            continue
        whole = (grid[:, 0] <= bx0) & (grid[:, 1] <= by0) & (grid[:, 2] >= bx1) & (grid[:, 3] >= by1)
        if whole.any():
            continue
        start = []
        for low, high, length in ((bx0, bx1, meta.width), (by0, by1, meta.height)):
            if length <= size:  # one window covers this axis, as on the grid
                start.append(0)
                continue
            lo, hi = max(math.ceil(high) - size, 0), min(math.floor(low), length - size)
            if lo > hi:
                break
            slack = size - (high - low)
            centre = (low + high - size) / 2 + rng.uniform(-slack / 2, slack / 2)
            start.append(min(max(round(float(centre)), lo), hi))
        if len(start) < 2 or tuple(start) in taken:
            continue
        taken.add(tuple(start))
        x0, y0 = start
        extra.append(WindowMeta(meta, x0, y0, size, min(size, meta.width - x0), min(size, meta.height - y0)))
    return extra


def plan_training_windows(
    chips: str | Path | Iterable[Chip],
    labels: str | Path | Mapping[str, Any],
    window_size: int,
    params: Mapping[str, Any] | None = None,
) -> TrainingPlan:
    """A fAIr dataset -> the training and validation windows with their labels; reads chip headers, not pixels.

    ``chips`` is the chips folder (``OAM-x-y-z`` files) or the chips; ``labels`` the labels GeoJSON (file, folder or
    parsed); ``window_size`` is ``S``, the training ``imgsz`` and the ONNX input size. ``params`` holds the training
    hyperparameters (prefix ``training.`` stripped): the preprocessing keys shared with serving (``model_gsd_m``,
    ``window_overlap_px``, ``max_upscale``, ``max_mosaic_px``) and the dataset keys (``DatasetParams``). ``max_windows``
    is a serving guard and does not limit training.
    """
    prep = replace(parse_preprocess_params(params), max_windows=sys.maxsize)
    cfg = parse_dataset_params(params)
    chip_list = list_chips(chips) if isinstance(chips, (str, Path)) else list(chips)
    boxes = bridge_boxes(labels, cfg)
    split = split_chips(chip_list, window_size, prep.model_gsd_m, cfg)
    owners = bridge_owners(boxes, split)
    rng = np.random.default_rng([cfg.split_seed, 1])  # window sampling, independent of the split's draw
    stats: Counter[str] = Counter(
        chips_train=len(split.train),
        chips_val=len(split.val),
        chips_buffer=len(split.buffer),
        block_tiles=split.block_tiles,
        boxes=len(boxes),
        boxes_without_chip=sum(owner is None for owner in owners),
    )

    result = {}
    for name in SPLITS:
        owned = np.array([owner == name for owner in owners], dtype=bool)
        entries: list[tuple[MosaicPlan, WindowLabels, bool]] = []  # (plan, labels, centred)
        for plan in plan_mosaics(split.of(name), window_size, prep):
            canvas = canvas_boxes(boxes, plan)
            bounds = axis_aligned_bounds(canvas)
            on_canvas = (
                (bounds[:, 0] < plan.meta.width)
                & (bounds[:, 2] > 0)
                & (bounds[:, 1] < plan.meta.height)
                & (bounds[:, 3] > 0)
            )
            canvas, mine = canvas[on_canvas], owned[on_canvas]
            present = set(plan.chips) if plan.meta.missing else None
            for window in plan.windows:
                entries.append((plan, window_labels(window, canvas, mine, cfg, present), False))
            if name == "train" and cfg.bridge_centred_windows:
                for window in _centred_windows(plan, canvas, mine, rng):
                    entries.append((plan, window_labels(window, canvas, mine, cfg, present), True))
        positive = [e for e in entries if len(e[1].boxes)]
        empty = [e for e in entries if not len(e[1].boxes)]
        chosen = entries
        if name == "train":
            if not positive:
                log.warning("no labelled bridge in the training windows: every training window is kept")
            else:
                n_empty = min(len(empty), round(cfg.empty_window_ratio * len(positive)))
                picks = set(rng.choice(len(empty), n_empty, replace=False).tolist()) if n_empty else set()
                chosen = positive + [e for i, e in enumerate(empty) if i in picks]
                stats["windows_train_empty_dropped"] = len(empty) - n_empty
            stats["windows_train_centred"] = sum(e[2] for e in chosen)
        elif not positive:
            log.warning("no labelled bridge in the validation windows")
        stats[f"windows_{name}"] = len(chosen)
        stats[f"windows_{name}_positive"] = sum(bool(len(e[1].boxes)) for e in chosen)
        windows_of: dict[int, list[WindowMeta]] = {}
        plans_by_id: dict[int, MosaicPlan] = {}
        labels_of: dict[tuple[int, int, int], WindowLabels] = {}
        for plan, wl, _ in chosen:
            mosaic_id = plan.meta.mosaic_id
            plans_by_id[mosaic_id] = plan
            windows_of.setdefault(mosaic_id, []).append(wl.window)
            labels_of[mosaic_id, wl.window.x0, wl.window.y0] = wl
            stats[f"labels_{name}"] += len(wl.boxes)
            for event, count in wl.events.items():
                stats[f"{event}_{name}"] += count
        plans = tuple(replace(plans_by_id[i], windows=tuple(windows_of[i])) for i in sorted(plans_by_id))
        result[name] = SplitWindows(name, plans, labels_of)

    log.info("training windows: %s", dict(stats))
    return TrainingPlan(
        window_size=window_size,
        split=split,
        boxes=tuple(boxes),
        owners=tuple(owners),
        train=result["train"],
        val=result["val"],
        stats=dict(stats),
        max_block_px=prep.max_mosaic_px,
    )


def _rect_mask(shape: tuple[int, int], boxes: np.ndarray) -> np.ndarray:
    """Pixels whose centre lies inside any of the ``xywhr`` boxes (window pixels)."""
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for box in boxes:
        bx0, by0, bx1, by1 = axis_aligned_bounds(box[None])[0]
        c0, c1 = max(math.floor(bx0), 0), min(math.ceil(bx1), width)
        r0, r1 = max(math.floor(by0), 0), min(math.ceil(by1), height)
        if c0 >= c1 or r0 >= r1:
            continue
        u, v = np.meshgrid(np.arange(c0, c1) + 0.5 - box[0], np.arange(r0, r1) + 0.5 - box[1])
        c, s = math.cos(box[4]), math.sin(box[4])
        inside = (np.abs(u * c + v * s) <= box[2] / 2) & (np.abs(-u * s + v * c) <= box[3] / 2)
        mask[r0:r1, c0:c1] |= inside
    return mask


def paint_grey(image: np.ndarray, labels: WindowLabels) -> np.ndarray:
    """Paint ``labels.grey`` with 114 in ``image`` (in place), except where a labelled box lies; returns ``image``."""
    if len(labels.grey):
        mask = _rect_mask(image.shape[:2], labels.grey)
        if len(labels.boxes):
            mask &= ~_rect_mask(image.shape[:2], labels.boxes)
        image[mask] = PAD_VALUE
    return image


def iter_training_windows(plan: TrainingPlan, split: str) -> Iterator[tuple[np.ndarray, WindowLabels]]:
    """Yield ``(image, labels)`` for every window of ``split``: ``uint8 (S, S, 3)`` RGB rendered by ``bd_hot.mosaic``,
    greyed regions painted 114."""
    windows = plan.windows(split)
    for mosaic in windows.plans:
        for image, window in iter_window_images(mosaic, plan.max_block_px):
            labels = windows.labels[mosaic.meta.mosaic_id, window.x0, window.y0]
            yield paint_grey(image, labels), labels
