"""Score predicted bridges as parts of the road network (docs/apls_topo.md); JSON on stdout or to --out.

    python scripts/score_bridges.py --reference roads.json --predictions bridges.geojson --aoi aoi.geojson \
        [--roads predicted_roads.geojson] [--confidence 0.25] [--prior] [--ceiling]

Inputs are in EPSG:4326 and are projected to the UTM zone of the AOI's centre (metres).

- --reference: Overpass JSON (`way["highway"](bbox); out geom;`, which carries node ids and geometry) or GeoJSON
  LineStrings with properties `nodes` (one OSM node id per vertex; optional), `highway` and `bridge` (the OSM value).
- --predictions: GeoJSON Polygons (box corners) with `confidence`, merged over the whole AOI (one box per bridge, not the
  raw boxes of overlapping windows: a bridge seen in two windows would count twice).
- --aoi: GeoJSON Polygon(s); each polygon is one area, and bridges are pooled over all of them.
- --roads: predicted roads (GeoJSON LineStrings, their own topology) for the end-to-end mode.
- --prior: also the oracle prior attach (ends join only the reference bridge ends; hides false bridges, a diagnostic).
- --ceiling: also perfect boxes made from the reference bridge ways (what the box representation can reach).

Needs the ``eval`` extra (scipy, shapely, pyproj).
"""

import argparse
import json
import math
import sys

import numpy as np
import shapely
from pyproj import Transformer

from bd_hot.evaluate_network import BridgeScoring, BridgeTally
from bd_hot.road_graph import Way

# OSM `bridge` values that mean the way is carried by a bridge (OSM wiki, Key:bridge); `no` and anything else do not
BRIDGE_VALUES = {
    "yes",
    "viaduct",
    "cantilever",
    "covered",
    "movable",
    "trestle",
    "boardwalk",
    "aqueduct",
    "low_water_crossing",
    "suspension",
}
# `highway` values that are not travelled lines (planned, gone, or points and areas drawn as ways)
SKIP_HIGHWAY = {
    "proposed",
    "construction",
    "abandoned",
    "razed",
    "platform",
    "elevator",
    "bus_stop",
    "corridor",
}
# widths for --ceiling boxes; they matter only to the under-deck filter, which uses the box's middle half
NARROW = {"footway", "path", "steps", "cycleway", "pedestrian", "bridleway"}
NARROW_M, WIDE_M = 4.0, 10.0


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _features(data: dict) -> list[dict]:
    if data.get("type") == "FeatureCollection":
        return data["features"]
    if data.get("type") == "Feature":
        return [data]
    return [{"type": "Feature", "geometry": data, "properties": {}}]


def utm(lon: float, lat: float) -> str:
    zone = min(60, math.floor((lon + 180) / 6) + 1)
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def read_reference(path: str, to_m) -> tuple[list[Way], list[str]]:
    """Reference ways (metres) and their `highway` values."""
    data = _load(path)
    ways, classes = [], []
    if "elements" in data:  # Overpass JSON
        records = [
            (el.get("tags", {}), [(p["lon"], p["lat"]) for p in el["geometry"]], el.get("nodes"))
            for el in data["elements"]
            if el.get("type") == "way" and "geometry" in el
        ]
    else:
        records = [
            (
                f.get("properties") or {},
                f["geometry"]["coordinates"],
                (f.get("properties") or {}).get("nodes"),
            )
            for f in _features(data)
            if f["geometry"] and f["geometry"]["type"] == "LineString"
        ]
    for tags, lonlat, nodes in records:
        if "highway" not in tags or tags["highway"] in SKIP_HIGHWAY or len(lonlat) < 2:
            continue
        lon, lat = np.asarray(lonlat, dtype=float)[:, :2].T
        x, y = to_m(lon, lat)
        ways.append(Way(np.c_[x, y], nodes=nodes, bridge=tags.get("bridge") in BRIDGE_VALUES))
        classes.append(tags["highway"])
    return ways, classes


def read_lines(path: str, to_m) -> list[Way]:
    out = []
    for f in _features(_load(path)):
        g = f["geometry"]
        parts = (
            [g["coordinates"]]
            if g["type"] == "LineString"
            else g["coordinates"]
            if g["type"] == "MultiLineString"
            else []
        )
        for coords in parts:
            lon, lat = np.asarray(coords, dtype=float)[:, :2].T
            x, y = to_m(lon, lat)
            out.append(Way(np.c_[x, y]))
    return out


def read_boxes(path: str, to_m, confidence: float | None) -> list:
    out = []
    for f in _features(_load(path)):
        props = f.get("properties") or {}
        if confidence is not None and float(props.get("confidence", 0.0)) < confidence:
            continue
        lon, lat = np.asarray(f["geometry"]["coordinates"][0], dtype=float)[:, :2].T
        x, y = to_m(lon, lat)
        out.append(shapely.Polygon(np.c_[x, y]))
    return out


def read_areas(path: str, to_m) -> list:
    out = []
    for f in _features(_load(path)):
        g = f["geometry"]
        polys = (
            [g["coordinates"]]
            if g["type"] == "Polygon"
            else g["coordinates"]
            if g["type"] == "MultiPolygon"
            else []
        )
        for rings in polys:
            parts = []
            for ring in rings:
                lon, lat = np.asarray(ring, dtype=float)[:, :2].T
                parts.append(np.c_[to_m(lon, lat)])
            out.append(shapely.Polygon(parts[0], parts[1:]))
    if not out:
        raise ValueError(f"no polygon in {path}")
    return out


def ceiling_boxes(ways: list[Way], classes: list[str]) -> list:
    """One perfect box per reference bridge way: its chord, flat caps."""
    out = []
    for w, c in zip(ways, classes, strict=True):
        if w.bridge:
            chord = shapely.LineString([w.coords[0], w.coords[-1]])
            if chord.length > 0:
                out.append(chord.buffer((NARROW_M if c in NARROW else WIDE_M) / 2, cap_style="flat"))
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--aoi", required=True)
    ap.add_argument("--roads")
    ap.add_argument("--confidence", type=float)
    ap.add_argument("--prior", action="store_true")
    ap.add_argument("--ceiling", action="store_true")
    ap.add_argument("--rows", action="store_true", help="include the per-bridge rows")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.prior and args.roads:
        ap.error("--prior exists only in the oracle mode (without --roads)")

    aoi = _features(_load(args.aoi))
    centre = shapely.geometry.shape(aoi[0]["geometry"]).centroid
    crs = utm(centre.x, centre.y)
    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    areas = read_areas(args.aoi, to_m)
    reference, classes = read_reference(args.reference, to_m)
    boxes = read_boxes(args.predictions, to_m, args.confidence)
    roads = read_lines(args.roads, to_m) if args.roads else None

    runs = {"main": (boxes, False)}
    if args.prior:
        runs["prior"] = (boxes, True)
    if args.ceiling:
        runs["ceiling"] = (ceiling_boxes(reference, classes), False)
    scoring = BridgeScoring()
    out = {"crs": crs}
    for name, (bx, prior) in runs.items():
        tally = BridgeTally(scoring, prior=prior)
        for k, area in enumerate(areas):
            inside = [b for b in bx if b.intersects(area)]
            tally.add(reference, inside, area, roads=roads, name=f"aoi {k}")
        out[name] = tally.summary()
        if args.rows:
            out[name]["rows"] = tally.rows()
    text = json.dumps(out, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text + "\n")
    return out


if __name__ == "__main__":
    main()
