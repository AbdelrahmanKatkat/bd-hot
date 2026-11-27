"""Tiny generated chips for the preprocessing tests (offline).

Chips are written as fAIr serves them: JPEG bytes in a file named ``OAM-<x>-<y>-<z>.tif``, with the EPSG:4326
``.tif.aux.xml`` sidecar that geomltoolkits makes (``rasterio.transform.from_bounds`` in degrees). The default place is
zoom 18 at longitude 0, just south of the equator, so the canvas origin is EPSG:3857 (0, 0).
"""

import math
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

Z = 18
X0 = 2**17  # left edge at longitude 0
Y0 = 2**17  # top edge on the equator
CHIP = 256


def pattern(x: int, y: int, size: int = CHIP) -> np.ndarray:
    """A deterministic textured RGB chip, different for every tile."""
    rng = np.random.default_rng(x * 7919 + y)
    coarse = rng.integers(0, 256, (size // 8, size // 8, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(coarse).resize((size, size), Image.Resampling.BICUBIC))


def write_chip(
    folder: Path, x: int, y: int, z: int = Z, rgb: np.ndarray | None = None, size: int = CHIP
) -> Path:
    """JPEG bytes named ``OAM-x-y-z.tif`` (the platform's chips are exactly this)."""
    path = Path(folder) / f"OAM-{x}-{y}-{z}.tif"
    Image.fromarray(pattern(x, y, size) if rgb is None else rgb).save(path, format="JPEG", quality=95)
    return path


def write_grid(
    folder: Path, cols: int, rows: int, x0: int = X0, y0: int = Y0, z: int = Z, skip=()
) -> list[Path]:
    """A ``cols x rows`` block of chips from tile ``(x0, y0)``; ``skip`` lists ``(col, row)`` left out."""
    return [
        write_chip(folder, x0 + c, y0 + r, z)
        for r in range(rows)
        for c in range(cols)
        if (c, r) not in set(skip)
    ]


def tile_lonlat_bounds(x: int, y: int, z: int) -> tuple[float, float, float, float]:
    """``(west, south, east, north)`` of an XYZ tile, from the slippy-map formulas (not from bd_hot)."""

    def lat(row: float) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / 2**z))))

    return x / 2**z * 360 - 180, lat(y + 1), (x + 1) / 2**z * 360 - 180, lat(y)


def write_sidecar(chip: Path, x: int, y: int, z: int = Z, size: int = CHIP) -> Path:
    """geomltoolkits' georeference: EPSG:4326 ``from_bounds(west, south, east, north, size, size)``, as a GDAL PAM file."""
    west, south, east, north = tile_lonlat_bounds(x, y, z)
    transform = (west, (east - west) / size, 0.0, north, 0.0, -(north - south) / size)
    text = (
        "<PAMDataset>\n"
        '  <SRS dataAxisToSRSAxisMapping="2,1">GEOGCS["WGS 84",AUTHORITY["EPSG","4326"]]</SRS>\n'
        f"  <GeoTransform>{', '.join(f'{v:.16e}' for v in transform)}</GeoTransform>\n"
        "</PAMDataset>\n"
    )
    path = chip.with_name(chip.name + ".aux.xml")
    path.write_text(text, encoding="utf-8")
    return path


def read_sidecar(path: Path) -> tuple[float, ...]:
    """The six GDAL GeoTransform numbers of a PAM sidecar."""
    return tuple(float(v) for v in ET.parse(path).getroot().findtext("GeoTransform").split(","))


def write_png16_rgb(path: Path, rgb16: np.ndarray) -> Path:
    """A 16-bit RGB PNG written by hand (Pillow cannot write one; it reads it as 8-bit RGB without a warning)."""
    height, width, _ = rgb16.shape
    raw = b"".join(b"\x00" + rgb16[r].astype(">u2").tobytes() for r in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return path


def two_pass(native: np.ndarray, width: int, height: int, resample) -> np.ndarray:
    """Pillow resize of a whole canvas, horizontal pass then vertical pass (the reference the library must match)."""
    image = Image.fromarray(native)
    return np.asarray(image.resize((width, image.height), resample).resize((width, height), resample))
