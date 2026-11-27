"""Web-Mercator XYZ tile maths for OAM chips: name parsing, EPSG:3857 bounds, ground resolution, 3857 <-> 4326.

fAIr names every chip ``OAM-<x>-<y>-<z>.<ext>`` after its XYZ tile (``y = 0`` at the north edge). The platform's chips are
JPEG files named ``.tif`` whose only georeference is an EPSG:4326 ``.tif.aux.xml`` sidecar, so bd-hot computes the
georeference from the name instead of reading it (docs/preprocessing.md 1.4 and 2.1).

Conventions (docs/preprocessing.md 1.1): EPSG:3857 is the sphere of radius ``R = 6,378,137 m``; a zoom-``z`` tile is
``T = 2 pi R / 2**z`` metres wide in EPSG:3857; bounds are ``(left, bottom, right, top)`` as in rasterio and mercantile;
pixel ``(col, row)`` covers ``[col, col + 1] x [row, row + 1]`` (corner convention, GDAL ``AREA_OR_POINT=Area``).
Closed forms only: no CRS library is needed.
"""

import math
import re

import numpy as np
from numpy.typing import ArrayLike

EARTH_RADIUS_M = 6378137.0  # EPSG:3857 sphere (WGS 84 semi-major axis)
HALF_WORLD_M = math.pi * EARTH_RADIUS_M  # EPSG:3857 x and y run over [-HALF_WORLD_M, HALF_WORLD_M]
CHIP_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
OAM_TILE_RE = re.compile(r"OAM-(\d+)-(\d+)-(\d+)\.(?:tif|tiff|png|jpg|jpeg)", re.IGNORECASE)
MAX_ZOOM = 30


def parse_oam_tile(name: str) -> tuple[int, int, int]:
    """``(x, y, z)`` from a chip file name ``OAM-<x>-<y>-<z>.<ext>``; anything else raises ``ValueError``."""
    match = OAM_TILE_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"chip name {name!r} does not match OAM-<x>-<y>-<z>.<tif|tiff|png|jpg|jpeg>")
    x, y, z = (int(match.group(i)) for i in (1, 2, 3))
    if z > MAX_ZOOM or x >= 2**z or y >= 2**z:
        raise ValueError(f"chip name {name!r}: tile ({x}, {y}) is outside the zoom-{z} grid")
    return x, y, z


def tile_size_m(zoom: int) -> float:
    """Width (= height) of a zoom-``zoom`` tile in EPSG:3857 metres."""
    return 2.0 * HALF_WORLD_M / 2**zoom


def tile_bounds_3857(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    """``(left, bottom, right, top)`` of XYZ tile ``(x, y, zoom)`` in EPSG:3857 metres."""
    size = tile_size_m(zoom)
    left = -HALF_WORLD_M + x * size
    top = HALF_WORLD_M - y * size
    return left, top - size, left + size, top


def row_latitude(y: float, zoom: int) -> float:
    """Latitude in degrees of tile row edge ``y`` (fractional allowed; the centre of row ``j`` is ``j + 0.5``)."""
    return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / 2**zoom))))


def ground_resolution_m(zoom: int, lat_deg: float, chip_px: int = 256) -> float:
    """Ground metres per pixel of a ``chip_px`` chip of ``zoom`` at latitude ``lat_deg`` (Mercator scale ``cos(lat)``)."""
    return tile_size_m(zoom) / chip_px * math.cos(math.radians(lat_deg))


def mercator_to_lonlat(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:3857 metres -> EPSG:4326 ``(lon, lat)`` degrees, element-wise.

    ``lat = atan(sinh(y / R))``, the same as ``2 atan(exp(y / R)) - pi / 2`` (docs/preprocessing.md 7).
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    return np.degrees(xs / EARTH_RADIUS_M), np.degrees(np.arctan(np.sinh(ys / EARTH_RADIUS_M)))


def lonlat_to_mercator(lon: ArrayLike, lat: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:4326 ``(lon, lat)`` degrees -> EPSG:3857 metres, element-wise (``|lat| < 90``)."""
    lons = np.asarray(lon, dtype=np.float64)
    lats = np.asarray(lat, dtype=np.float64)
    return EARTH_RADIUS_M * np.radians(lons), EARTH_RADIUS_M * np.arcsinh(np.tan(np.radians(lats)))
