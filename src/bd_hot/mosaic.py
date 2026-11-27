"""Chips -> mosaics at the model GSD -> windows (docs/preprocessing.md sections 3-5 and 7).

1. **Plan** (``plan_mosaics``, no pixel read except the first chip header of each zoom): group the chips by zoom, then by
   adjacency (8-connected components; components whose bounding boxes are closer than one window, ``S`` model pixels, on
   both axes are joined). Each group is one canvas over its bounding box: every tile of the zoom becomes ``n x n`` model
   pixels, ``n = round(chip_px * f)`` with ``f = native GSD at the centre row / model_gsd_m``, so the canvas is an exact
   grid in EPSG:3857 (``MosaicMeta``). Tiles without a chip are filled with 114 and listed in ``missing``. The window grid
   is Ultralytics' ``get_windows`` (step ``S - O``, last window flush with the edge, padding only where the canvas is
   smaller than ``S``); windows lying only on missing tiles are dropped. Guards: a mosaic more than ``max_upscale`` times
   coarser than the model GSD is refused, and the request is refused when it needs more than ``max_windows`` windows.
2. **Render** (``render_region``, ``build_mosaic``, ``iter_window_images``): any rectangle of a canvas is rendered from its
   chips alone, exactly as if the whole canvas had been built. When shrinking (``n <= chip_px``) every chip is resized to
   ``n x n`` with Pillow ``BOX`` (D12) and pasted at its tile index; with a whole ``n`` this equals resizing the whole
   mosaic in a horizontal then a vertical pass (Pillow's own 2-D call picks its pass order from the shape and can differ
   by 1 grey level; measured). When enlarging (``n > chip_px``) the native chips of the region plus a one-tile margin are pasted and enlarged
   with Pillow ``BICUBIC`` in two explicit 1-D passes (horizontal, then vertical), so regions match the whole canvas to
   the byte (docs/preprocessing.md 4.1). ``iter_window_images`` renders blocks of at most ``max_mosaic_px`` pixels and
   yields their windows one at a time, so a large request is streamed.

Model space and map space stay apart: ``WindowMeta`` (window offset and size in canvas pixels) is all a decoder needs;
``MosaicMeta`` (tile grid, EPSG:3857 origin and pixel size, plain numbers) is all the georeferencing needs.
"""

import logging
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from bd_hot.chips import Chip, read_chip
from bd_hot.params import PreprocessParams
from bd_hot.tiles import HALF_WORLD_M, row_latitude, tile_size_m

log = logging.getLogger(__name__)

PAD_VALUE = (
    114  # Ultralytics' pad and letterbox grey (data/augment.py:1713): missing tiles and window padding
)
MODEL_STRIDE = 32  # the window size must be a multiple of the largest YOLO stride


@dataclass(frozen=True)
class MosaicMeta:
    """One canvas at the model GSD; map space lives here only (docs/preprocessing.md 7)."""

    mosaic_id: int
    zoom: int
    tile_x0: int  # XYZ index of the canvas's top-left tile (native zoom)
    tile_y0: int
    tiles_wide: int  # canvas size in tiles
    tiles_high: int
    chip_px: int  # source chip size, 256 for fAIr
    tile_px: int  # n: one tile's size at the model GSD
    width: int  # canvas pixels at the model GSD = tiles_wide * tile_px
    height: int
    left: float  # EPSG:3857 metres of the canvas's top-left corner
    top: float
    res: float  # EPSG:3857 metres per model pixel (square) = tile size / tile_px
    lat_ref: float  # degrees, latitude of the canvas's centre row
    ground_gsd_m: float  # res * cos(lat_ref): ground metres per model pixel at lat_ref
    missing: tuple[
        tuple[int, int], ...
    ]  # (column, row) of tiles inside the canvas with no chip (filled with 114)
    crs: str = "EPSG:3857"


@dataclass(frozen=True)
class WindowMeta:
    """One window of a canvas; model space. Window pixel ``(u, v)`` is canvas pixel ``(u + x0, v + y0)``."""

    mosaic: MosaicMeta
    x0: int  # window top-left in canvas pixels
    y0: int
    size: int  # S, equal to the ONNX input
    valid_w: int  # canvas pixels inside the window (< S only where the canvas is smaller than S)
    valid_h: int


@dataclass(frozen=True)
class MosaicPlan:
    """A planned mosaic: its metadata, its chips by ``(column, row)`` in the canvas, and its windows (row-major)."""

    meta: MosaicMeta
    chips: dict[tuple[int, int], Path]
    windows: tuple[WindowMeta, ...]


def window_starts(length: int, size: int, overlap: int) -> list[int]:
    """Window starts along one axis, as Ultralytics' ``get_windows`` (``data/split_dota.py``).

    Step ``size - overlap``; the last window is moved back so that it ends at ``length``; a single window at 0 (padded
    later) when ``length <= size``.
    """
    if length <= size:
        return [0]
    step = size - overlap
    starts = [step * i for i in range(math.ceil((length - size) / step) + 1)]
    starts[-1] = length - size
    return starts


def _check_window_size(size: int) -> int:
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise TypeError(f"window size must be an int (the ONNX input size), got {size!r}")
    if size < MODEL_STRIDE or size % MODEL_STRIDE:
        raise ValueError(
            f"window size must be a multiple of {MODEL_STRIDE} and >= {MODEL_STRIDE}, got {size}"
        )
    return int(size)


def _chip_px(path: Path) -> int:
    """Chip size from the first chip's header (every chip is checked against it when it is read)."""
    try:
        with Image.open(path) as image:
            width, height = image.size
    except OSError as exc:
        raise ValueError(f"{path}: cannot read the chip header ({exc})") from exc
    if width != height:
        raise ValueError(f"{path}: chips must be square, got {width}x{height} px")
    return width


def _tile_px(zoom: int, lat_deg: float, chip_px: int, model_gsd_m: float) -> tuple[int, float]:
    """``(n, f)``: chip size at the model GSD and the exact scale factor ``f = native GSD / model GSD``."""
    f = tile_size_m(zoom) / chip_px * math.cos(math.radians(lat_deg)) / model_gsd_m
    return round(chip_px * f), f


def _components(cells: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """8-connected components of a set of ``(x, y)`` tiles."""
    remaining = set(cells)
    components = []
    while remaining:
        stack = [remaining.pop()]
        component = list(stack)
        while stack:
            x, y = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neighbour = (x + dx, y + dy)
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        stack.append(neighbour)
                        component.append(neighbour)
        components.append(component)
    return components


def _close(a: tuple[int, int, int, int], b: tuple[int, int, int, int], tile_px: int, size: int) -> bool:
    """Bounding boxes ``(x0, y0, x1, y1)`` (inclusive tiles) closer than ``size`` model pixels on both axes."""
    gap_x = max(0, b[0] - a[2] - 1, a[0] - b[2] - 1)
    gap_y = max(0, b[1] - a[3] - 1, a[1] - b[3] - 1)
    return gap_x * tile_px < size and gap_y * tile_px < size


def _group_boxes(cells: set[tuple[int, int]], tile_px: int, size: int) -> list[tuple[int, int, int, int]]:
    """Bounding boxes of the mosaics: components joined while two boxes are closer than one window."""
    boxes = []
    for component in _components(cells):
        xs = [x for x, _ in component]
        ys = [y for _, y in component]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    joined = True
    while joined:
        joined = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if _close(boxes[i], boxes[j], tile_px, size):
                    a, b = boxes[i], boxes.pop(j)
                    boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    joined = True
                    break
            if joined:
                break
    return sorted(boxes, key=lambda box: (box[1], box[0]))


def _windows(meta: MosaicMeta, present: np.ndarray, size: int, overlap: int) -> tuple[WindowMeta, ...]:
    n = meta.tile_px
    windows = []
    for y0 in window_starts(meta.height, size, overlap):
        valid_h = min(size, meta.height - y0)
        for x0 in window_starts(meta.width, size, overlap):
            valid_w = min(size, meta.width - x0)
            rows = slice(y0 // n, (y0 + valid_h - 1) // n + 1)
            cols = slice(x0 // n, (x0 + valid_w - 1) // n + 1)
            if present[rows, cols].any():  # windows lying only on missing tiles are never run
                windows.append(WindowMeta(meta, x0, y0, size, valid_w, valid_h))
    return tuple(windows)


def plan_mosaics(
    chips: Iterable[Chip], window_size: int, cfg: PreprocessParams | None = None
) -> list[MosaicPlan]:
    """Group the chips into mosaics at ``cfg.model_gsd_m`` and lay out their windows; reads no pixel.

    ``window_size`` is ``S``, the ONNX input size. Raises ``ValueError`` when the request needs more than
    ``cfg.max_windows`` windows, or when every mosaic is more than ``cfg.max_upscale`` times coarser than the model GSD
    (mosaics refused for that reason next to accepted ones are skipped with a warning).
    """
    cfg = cfg or PreprocessParams()
    size = _check_window_size(window_size)
    overlap = size // 4 if cfg.window_overlap_px is None else cfg.window_overlap_px
    if not 0 <= overlap <= size // 2:
        raise ValueError(
            f"window_overlap_px must be in [0, {size // 2}] for {size} px windows, got {overlap}"
        )
    if cfg.max_mosaic_px < (size + 1) ** 2:
        raise ValueError(
            f"max_mosaic_px must be at least {(size + 1) ** 2} for {size} px windows, got {cfg.max_mosaic_px}"
        )

    by_zoom: dict[int, dict[tuple[int, int], Path]] = {}
    for chip in chips:
        tiles = by_zoom.setdefault(chip.zoom, {})
        if (chip.x, chip.y) in tiles:
            raise ValueError(
                f"two chips for tile ({chip.x}, {chip.y}, {chip.zoom}): {tiles[chip.x, chip.y]}, {chip.path}"
            )
        tiles[chip.x, chip.y] = Path(chip.path)
    if not by_zoom:
        raise ValueError("no chips to build a mosaic from")

    metas: list[tuple[MosaicMeta, dict[tuple[int, int], Path], np.ndarray]] = []
    refused = []
    for zoom in sorted(by_zoom):
        tiles = by_zoom[zoom]
        chip_px = _chip_px(min(tiles.values()))
        rows = [y for _, y in tiles]
        n_mid, _ = _tile_px(
            zoom, row_latitude((min(rows) + max(rows) + 1) / 2, zoom), chip_px, cfg.model_gsd_m
        )
        tile_m = tile_size_m(zoom)
        for x0, y0, x1, y1 in _group_boxes(set(tiles), max(n_mid, 1), size):
            tiles_wide, tiles_high = x1 - x0 + 1, y1 - y0 + 1
            lat_ref = row_latitude(y0 + tiles_high / 2, zoom)
            n, f = _tile_px(zoom, lat_ref, chip_px, cfg.model_gsd_m)
            if f > cfg.max_upscale:
                refused.append((zoom, f))
                continue
            if n < 1:
                raise ValueError(
                    f"zoom-{zoom} chips are {1 / f:.0f}x finer than model_gsd_m = {cfg.model_gsd_m} m: a chip would "
                    "shrink to less than one pixel"
                )
            present = np.zeros((tiles_high, tiles_wide), dtype=bool)
            mosaic_chips = {}
            for (x, y), path in tiles.items():
                if x0 <= x <= x1 and y0 <= y <= y1:
                    present[y - y0, x - x0] = True
                    mosaic_chips[x - x0, y - y0] = path
            res = tile_m / n
            meta = MosaicMeta(
                mosaic_id=-1,  # numbered below, once refused mosaics are left out
                zoom=zoom,
                tile_x0=x0,
                tile_y0=y0,
                tiles_wide=tiles_wide,
                tiles_high=tiles_high,
                chip_px=chip_px,
                tile_px=n,
                width=tiles_wide * n,
                height=tiles_high * n,
                left=-HALF_WORLD_M + x0 * tile_m,
                top=HALF_WORLD_M - y0 * tile_m,
                res=res,
                lat_ref=lat_ref,
                ground_gsd_m=res * math.cos(math.radians(lat_ref)),
                missing=tuple((int(c), int(r)) for r, c in zip(*np.nonzero(~present), strict=True)),
            )
            metas.append((meta, mosaic_chips, present))

    for zoom, f in refused:
        log.warning(
            "zoom-%d mosaic refused: its chips are %.2fx coarser than model_gsd_m = %s m (max_upscale %s)",
            zoom,
            f,
            cfg.model_gsd_m,
            cfg.max_upscale,
        )
    if not metas:
        zooms = ", ".join(sorted({f"z{zoom} ({f:.2f}x)" for zoom, f in refused}))
        raise ValueError(
            f"every mosaic is too coarse for the model: {zooms} coarser than model_gsd_m = {cfg.model_gsd_m} m, "
            f"above max_upscale = {cfg.max_upscale}; request a finer zoom"
        )

    plans = []
    for mosaic_id, (meta, mosaic_chips, present) in enumerate(metas):
        meta = replace(meta, mosaic_id=mosaic_id)
        plans.append(MosaicPlan(meta, mosaic_chips, _windows(meta, present, size, overlap)))

    total = sum(len(plan.windows) for plan in plans)
    if total > cfg.max_windows:
        area_km2 = sum(p.meta.width * p.meta.height * p.meta.ground_gsd_m**2 for p in plans) / 1e6
        zooms = ", ".join(str(z) for z in sorted({p.meta.zoom for p in plans}))
        raise ValueError(
            f"the request needs {total} windows of {size} px at {cfg.model_gsd_m} m/px (about {area_km2:.2f} km2 of "
            f"mosaic at zoom {zooms}), more than max_windows = {cfg.max_windows}; request a smaller area"
        )
    log.info(
        "planned %d mosaic(s), %d window(s) of %d px (overlap %d) from %d chip(s)",
        len(plans),
        total,
        size,
        overlap,
        sum(len(p.chips) for p in plans),
    )
    return plans


def _load_chip(path: Path, chip_px: int) -> np.ndarray:
    rgb, valid = read_chip(path)
    if rgb.shape[:2] != (chip_px, chip_px):
        raise ValueError(
            f"{path}: chip is {rgb.shape[1]}x{rgb.shape[0]} px; every chip of a mosaic must be {chip_px} px"
        )
    if valid is not None:
        rgb[~valid] = PAD_VALUE  # transparent pixels look like the fill of a missing tile
    return rgb


def _enlarge(native: np.ndarray, box: tuple[int, int, int, int], width: int, height: int) -> np.ndarray:
    """Pillow BICUBIC on ``box`` of ``native``, horizontal pass then vertical pass, pixels outside the box as support.

    Two explicit 1-D passes: Pillow's own 2-D resize chooses its pass order from the image shape and keeps an 8-bit
    intermediate, so a region would not match the whole canvas (up to 9 grey levels on real chips; measured).
    """
    left, top, right, bottom = box
    image = Image.fromarray(native)
    image = image.resize((width, image.height), Image.Resampling.BICUBIC, box=(left, 0, right, image.height))
    image = image.resize((width, height), Image.Resampling.BICUBIC, box=(0, top, width, bottom))
    return np.array(image)


def render_region(plan: MosaicPlan, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    """Canvas pixels ``[y0, y0 + height) x [x0, x0 + width)`` as ``uint8 (height, width, 3)``, read from the chips."""
    meta = plan.meta
    if width < 1 or height < 1 or x0 < 0 or y0 < 0 or x0 + width > meta.width or y0 + height > meta.height:
        raise ValueError(
            f"region {width}x{height} at ({x0}, {y0}) is not inside the {meta.width}x{meta.height} px canvas"
        )
    n, chip_px = meta.tile_px, meta.chip_px
    c0, c1 = x0 // n, (x0 + width - 1) // n
    r0, r1 = y0 // n, (y0 + height - 1) // n
    if n <= chip_px:  # shrink (or keep): each chip alone, Pillow BOX (D12)
        block = np.full(((r1 - r0 + 1) * n, (c1 - c0 + 1) * n, 3), PAD_VALUE, dtype=np.uint8)
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                path = plan.chips.get((col, row))
                if path is None:
                    continue
                rgb = _load_chip(path, chip_px)
                if n != chip_px:
                    rgb = np.asarray(Image.fromarray(rgb).resize((n, n), Image.Resampling.BOX))
                block[(row - r0) * n : (row - r0 + 1) * n, (col - c0) * n : (col - c0 + 1) * n] = rgb
    else:  # enlarge: the native region with a one-tile margin (clipped at the canvas edge), Pillow BICUBIC
        mc0, mr0 = max(c0 - 1, 0), max(r0 - 1, 0)
        mc1, mr1 = min(c1 + 1, meta.tiles_wide - 1), min(r1 + 1, meta.tiles_high - 1)
        native = np.full(((mr1 - mr0 + 1) * chip_px, (mc1 - mc0 + 1) * chip_px, 3), PAD_VALUE, dtype=np.uint8)
        for row in range(mr0, mr1 + 1):
            for col in range(mc0, mc1 + 1):
                path = plan.chips.get((col, row))
                if path is not None:
                    native[
                        (row - mr0) * chip_px : (row - mr0 + 1) * chip_px,
                        (col - mc0) * chip_px : (col - mc0 + 1) * chip_px,
                    ] = _load_chip(path, chip_px)
        box = ((c0 - mc0) * chip_px, (r0 - mr0) * chip_px, (c1 - mc0 + 1) * chip_px, (r1 - mr0 + 1) * chip_px)
        block = _enlarge(native, box, (c1 - c0 + 1) * n, (r1 - r0 + 1) * n)
    top, left = y0 - r0 * n, x0 - c0 * n
    return np.ascontiguousarray(block[top : top + height, left : left + width])


def build_mosaic(plan: MosaicPlan) -> np.ndarray:
    """The whole canvas, ``uint8 (height, width, 3)``; missing tiles are 114."""
    return render_region(plan, 0, 0, plan.meta.width, plan.meta.height)


def iter_window_images(
    plan: MosaicPlan, max_block_px: int | None = None
) -> Iterator[tuple[np.ndarray, WindowMeta]]:
    """Yield ``(window, meta)`` for every planned window: ``uint8 (S, S, 3)`` RGB, padded with 114 at the bottom/right.

    The canvas is rendered in blocks of at most ``max_block_px`` pixels (the whole canvas when it fits, or when
    ``max_block_px`` is None), so memory does not grow with the request.
    """
    if not plan.windows:
        return
    size = plan.windows[0].size
    meta = plan.meta
    if max_block_px is None or meta.width * meta.height <= max_block_px:
        groups = {(0, 0): list(plan.windows)}
    else:
        step = (
            math.isqrt(max_block_px) - size
        )  # windows starting within `step` px share a block of <= max_block_px
        if step < 1:
            raise ValueError(f"max_block_px must be at least {(size + 1) ** 2} for {size} px windows")
        groups = {}
        for window in plan.windows:
            groups.setdefault((window.y0 // step, window.x0 // step), []).append(window)
    for key in sorted(groups):
        windows = groups[key]
        bx0 = min(w.x0 for w in windows)
        by0 = min(w.y0 for w in windows)
        bx1 = max(w.x0 + w.valid_w for w in windows)
        by1 = max(w.y0 + w.valid_h for w in windows)
        block = render_region(plan, bx0, by0, bx1 - bx0, by1 - by0)
        for window in windows:
            image = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
            image[: window.valid_h, : window.valid_w] = block[
                window.y0 - by0 : window.y0 - by0 + window.valid_h,
                window.x0 - bx0 : window.x0 - bx0 + window.valid_w,
            ]
            yield image, window
