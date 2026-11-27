"""Tiny generated label GeoJSON for the training-data tests (offline).

Coordinates are given in EPSG:3857 metres and written in EPSG:4326 with the spherical Mercator formulas written out
here (not taken from bd_hot). With ``chip_fixtures``' default place (zoom 18, tile (2**17, 2**17)) the canvas's top-left
corner is EPSG:3857 (0, 0), so canvas pixel ``(u, v)`` is ``(u * res, -v * res)``.
"""

import json
import math
from pathlib import Path

from chip_fixtures import X0, Y0, Z

R = 6378137.0
T = 2 * math.pi * R / 2**Z  # one tile of chip_fixtures' zoom, EPSG:3857 metres (152.87 m)
S = 128  # window size of the training-data tests
PARAMS = {"model_gsd_m": 1.19, "window_overlap_px": 0}  # one tile -> 128 model pixels by the equator
RES = T / 128  # EPSG:3857 metres per model pixel with PARAMS
BRIDGE = {"bridge": "yes", "highway": "residential"}


def at(u: float, v: float) -> tuple[float, float]:
    """Pixel ``(u, v)`` of the canvas whose top-left tile is ``(X0, Y0)`` -> EPSG:3857 (that corner is (0, 0))."""
    return u * RES, -v * RES


def neighbours(split, first: str, second: str) -> tuple[int, int]:
    """``(col, row)`` from ``(X0, Y0)`` of a tile of split ``first`` whose right neighbour is in split ``second``."""
    sides = {(c.x - X0, c.y - Y0): name for name in ("train", "val") for c in split.of(name)}
    return next(
        (c, r) for (c, r), name in sorted(sides.items()) if name == first and sides.get((c + 1, r)) == second
    )


def lonlat(x: float, y: float) -> list[float]:
    return [math.degrees(x / R), math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)]


def mercator_y(lat: float) -> float:
    return R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def line(points, **tags) -> dict:
    """A LineString feature through EPSG:3857 ``points``, with fAIr's OSM properties (matched keys + full tags)."""
    return _feature("LineString", [lonlat(x, y) for x, y in points], tags)


def polygon(points, **tags) -> dict:
    ring = [lonlat(x, y) for x, y in points]
    return _feature("Polygon", [ring + [ring[0]]], tags)


def _feature(kind: str, coordinates, tags: dict) -> dict:
    osm = {key: tags[key] for key in ("bridge", "man_made") if key in tags}
    properties = {**osm, "tags": tags} if osm else dict(tags)
    return {
        "type": "Feature",
        "properties": properties,
        "geometry": {"type": kind, "coordinates": coordinates},
    }


def collection(*features, crs: str | None = None) -> dict:
    fc = {"type": "FeatureCollection", "features": list(features)}
    if crs:
        fc["crs"] = {"type": "name", "properties": {"name": crs}}
    return fc


def write_labels(folder: Path, *features) -> Path:
    path = Path(folder) / "labels.geojson"
    path.write_text(json.dumps(collection(*features)), encoding="utf-8")
    return path
