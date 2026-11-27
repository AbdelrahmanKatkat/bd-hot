"""Chip files: list the OAM chips of a folder, and read one as uint8 RGB with Pillow (no OpenCV, no GDAL).

The platform's chips are JPEG files named ``.tif`` (georeferenced only by an EPSG:4326 sidecar, which bd-hot does not
read: the georeference comes from the name, ``bd_hot.tiles``). Pillow identifies the format from the bytes, not
the extension. Measured (docs/preprocessing.md 2.2): Pillow decodes the fAIr sample chips and real GeoTIFF RGB chips to
the same bytes as rasterio.

Only 8-bit imagery is accepted, never cast silently. Conversions to RGB are explicit:

| Pillow mode | Result |
|---|---|
| ``RGB`` | as read |
| ``RGBA`` | RGB, alpha > 0 is the validity mask |
| ``P`` (palette) | its RGB colours; a palette with a transparent index gives a validity mask |
| ``L`` (greyscale) | the grey value copied to R, G and B |
| ``LA`` | as ``L``, alpha > 0 is the validity mask |
| anything else (16-bit, float, CMYK, ...) | ``ValueError`` |

Pillow opens a 16-bit RGB PNG as mode ``RGB`` and keeps only the high byte of each sample; the decoder's raw mode
(``RGB;16B``) is the only sign of it, so it is checked before decoding.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from bd_hot.tiles import CHIP_SUFFIXES, parse_oam_tile

_TARGET_MODE = {"RGB": "RGB", "L": "RGB", "RGBA": "RGBA", "LA": "RGBA"}  # "P" depends on its transparency


@dataclass(frozen=True)
class Chip:
    """One chip file and its XYZ tile, parsed from ``OAM-<x>-<y>-<z>``."""

    path: Path
    x: int
    y: int
    zoom: int


def list_chips(folder: str | Path) -> list[Chip]:
    """The OAM chips of ``folder`` (not recursive), sorted by name; ``.aux.xml`` sidecars and other files are skipped.

    An image file whose name is not ``OAM-<x>-<y>-<z>`` cannot be placed, so it raises ``ValueError``, as do two files
    for one tile.
    """
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"chip folder {root} does not exist")
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in CHIP_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"no chip images ({', '.join(CHIP_SUFFIXES)}) in {root}")
    chips, bad, seen = [], [], {}
    for path in files:
        try:
            x, y, zoom = parse_oam_tile(path.name)
        except ValueError:
            bad.append(path.name)
            continue
        if (x, y, zoom) in seen:
            raise ValueError(
                f"two chips for tile ({x}, {y}, {zoom}) in {root}: {seen[x, y, zoom]}, {path.name}"
            )
        seen[x, y, zoom] = path.name
        chips.append(Chip(path, x, y, zoom))
    if bad:
        shown = ", ".join(bad[:3]) + (", ..." if len(bad) > 3 else "")
        raise ValueError(f"{len(bad)} image file(s) in {root} are not named OAM-<x>-<y>-<z>: {shown}")
    return chips


def _raw_modes(image: Image.Image) -> list[str]:
    """Raw modes of the decoder tiles (``RGB``, ``RGB;16B``, ...); read before ``load``, which clears them."""
    modes = []
    for tile in image.tile:
        args = tile[3]
        modes.append(args if isinstance(args, str) else str(args[0]) if args else "")
    return modes


def read_chip(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read a chip as ``uint8 (H, W, 3)`` RGB plus its validity mask (``(H, W)`` bool), or ``None`` when all valid."""
    try:
        with Image.open(path) as image:
            mode = image.mode
            if mode not in _TARGET_MODE and mode != "P":
                raise ValueError(
                    f"{path}: unsupported image mode {mode!r}; expected 8-bit RGB, RGBA, palette or grey"
                )
            if any(";16" in raw or ";32" in raw for raw in _raw_modes(image)):
                raise ValueError(
                    f"{path}: {mode} image with more than 8 bits per sample; expected 8-bit imagery"
                )
            target = (
                ("RGBA" if "transparency" in image.info else "RGB") if mode == "P" else _TARGET_MODE[mode]
            )
            pixels = np.array(image if mode == target else image.convert(target), dtype=np.uint8)
    except FileNotFoundError:
        raise
    except (
        OSError
    ) as exc:  # Pillow's UnidentifiedImageError (16-bit or float TIFF, not an image) is an OSError
        raise ValueError(f"{path}: cannot read as an 8-bit RGB image ({exc})") from exc
    if target == "RGB":
        return pixels, None
    valid = pixels[..., 3] > 0
    return np.ascontiguousarray(pixels[..., :3]), (None if valid.all() else valid)
