"""Window outputs -> FeatureCollection, end to end (offline: hand-made raw outputs and window metadata, no model).

Raw outputs follow the ``nms=None`` layout ``(1, 4 + nc + 1, N)``: rows ``cx, cy, w, h`` (window px), ``nc`` class
scores, angle. Window items are ``types.SimpleNamespace`` objects with the fields of part D's ``WindowOutput``.
"""

import json
import logging
import math
import subprocess
import sys
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import bd_hot
from bd_hot.mosaic import MosaicMeta, WindowMeta, window_starts
from bd_hot.params import parse_inference_params
from bd_hot.postprocess import BRIDGE_CLASS_VALUE, postprocess_outputs
from bd_hot.tiles import EARTH_RADIUS_M, HALF_WORLD_M, row_latitude, tile_size_m

TX, TY = 193_811, 109_458  # zoom-18 tile at Banepa, Nepal (the fAIr CI smoke-test area)
S = 1024


def _mosaic(tiles_wide, tiles_high, *, zoom=18, tile_x0=TX, tile_y0=TY, tile_px=256, missing=(), mosaic_id=0):
    tile_m = tile_size_m(zoom)
    lat = row_latitude(tile_y0 + tiles_high / 2, zoom)
    res = tile_m / tile_px
    return MosaicMeta(
        mosaic_id=mosaic_id,
        zoom=zoom,
        tile_x0=tile_x0,
        tile_y0=tile_y0,
        tiles_wide=tiles_wide,
        tiles_high=tiles_high,
        chip_px=256,
        tile_px=tile_px,
        width=tiles_wide * tile_px,
        height=tiles_high * tile_px,
        left=-HALF_WORLD_M + tile_x0 * tile_m,
        top=HALF_WORLD_M - tile_y0 * tile_m,
        res=res,
        lat_ref=lat,
        ground_gsd_m=res * math.cos(math.radians(lat)),
        missing=tuple(missing),
    )


MOSAIC = _mosaic(8, 4)  # 2048 x 1024 px; windows at x0 = 0, 768, 1024 (Ultralytics' grid, 256 px overlap)


def _window(mosaic, x0, y0=0):
    return WindowMeta(mosaic, x0, y0, S, min(S, mosaic.width - x0), min(S, mosaic.height - y0))


def _raw(boxes, *, nc=1, class_index=0, n_anchors=64):
    """Rows ``(cx, cy, w, h, angle, score)``; the remaining anchors are tiny boxes scoring 0.001."""
    out = np.zeros((1, 4 + nc + 1, n_anchors), dtype=np.float32)
    out[0, :4] = np.array([[5.0], [5.0], [2.0], [2.0]])
    out[0, 4 : 4 + nc] = 0.001
    for k, (cx, cy, w, h, angle, score) in enumerate(boxes):
        out[0, :4, k] = (cx, cy, w, h)
        out[0, -1, k] = angle
        out[0, 4 + class_index, k] = score
    return out


def _item(window, boxes, **kw):
    return SimpleNamespace(raw=_raw(boxes, **kw), window=window, class_index=kw.get("class_index", 0))


def _tile_centre(tx, ty, zoom=18):
    n = 2**zoom
    lat = math.degrees(2 * math.atan(math.exp(math.pi * (1 - 2 * (ty + 0.5) / n))) - math.pi / 2)
    return (tx + 0.5) / n * 360.0 - 180.0, lat


def _sides_m(ring):
    """Side lengths of a lon/lat ring in metres (local equirectangular approximation, independent of bd_hot)."""
    pts = np.radians(np.asarray(ring[:4]))
    lat0 = pts[:, 1].mean()
    xy = np.column_stack([pts[:, 0] * math.cos(lat0), pts[:, 1]]) * EARTH_RADIUS_M
    return np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)


def _check_schema(fc):
    assert fc["type"] == "FeatureCollection"
    json.dumps(fc)  # plain Python types only
    for feature in fc["features"]:
        assert feature["type"] == "Feature"
        assert set(feature["properties"]) == {"class", "confidence"}
        assert feature["properties"]["class"] == BRIDGE_CLASS_VALUE == 1
        assert 0.0 <= feature["properties"]["confidence"] <= 1.0
        geometry = feature["geometry"]
        assert geometry["type"] == "Polygon"
        (ring,) = geometry["coordinates"]
        assert len(ring) == 5 and ring[0] == ring[-1]
        x, y = np.array(ring[:-1]).T
        assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0  # counterclockwise (RFC 7946)
        assert all(round(v, 7) == v for point in ring for v in point)


def test_empty_inputs_give_an_empty_collection():
    assert postprocess_outputs([]) == {"type": "FeatureCollection", "features": []}
    nothing = [_item(_window(MOSAIC, 0), [(500, 500, 100, 10, 0.2, 0.1)])]  # below the 0.25 default
    assert postprocess_outputs(nothing) == {"type": "FeatureCollection", "features": []}


def test_feature_schema_and_position():
    n = MOSAIC.tile_px
    # window px (2.5 n, 1.5 n) in the window at x0 = 768 = 3 n: canvas centre of tile (col 5, row 1)
    item = _item(_window(MOSAIC, 768), [(2.5 * n, 1.5 * n, 120, 14, 0.3, 0.87654)])
    fc = postprocess_outputs([item])
    _check_schema(fc)
    (feature,) = fc["features"]
    assert feature["properties"] == {"class": 1, "confidence": 0.8765}
    ring = np.array(feature["geometry"]["coordinates"][0])
    want = _tile_centre(TX + 5, TY + 1)
    assert ring[:4].mean(axis=0) == pytest.approx(want, abs=1e-7)
    sides = sorted(_sides_m(ring))
    assert sides[-1] == pytest.approx(120 * MOSAIC.ground_gsd_m, rel=0.01)
    assert sides[0] == pytest.approx(14 * MOSAIC.ground_gsd_m, rel=0.01)


def test_same_bridge_in_two_overlapping_windows_is_reported_once():
    a = _item(_window(MOSAIC, 0), [(900, 500, 120, 14, 0.2, 0.7)])
    b = _item(_window(MOSAIC, 768), [(133, 501, 118, 15, 0.21, 0.9)])
    fc = postprocess_outputs([a, b])
    _check_schema(fc)
    assert [f["properties"]["confidence"] for f in fc["features"]] == [0.9]


def test_bridge_cut_by_window_edges_is_joined_to_its_full_length():
    # an 800 px bridge from canvas x 500 to 1300 at y ~ 500: every window that sees it cuts it
    theta = 0.03

    def piece(x_from, x_to, x0, score):
        cx = (x_from + x_to) / 2
        return _item(
            _window(MOSAIC, x0),
            [(cx - x0, 500 + (cx - 900) * math.tan(theta), x_to - x_from, 16, theta, score)],
        )

    outputs = [piece(500, 1024, 0, 0.8), piece(768, 1300, 768, 0.85), piece(1024, 1300, 1024, 0.6)]
    fc = postprocess_outputs(outputs)
    _check_schema(fc)
    (feature,) = fc["features"]
    sides = _sides_m(feature["geometry"]["coordinates"][0])
    assert max(sides) == pytest.approx(800 / math.cos(theta) * MOSAIC.ground_gsd_m, rel=0.02)
    assert min(sides) == pytest.approx(16 * MOSAIC.ground_gsd_m, rel=0.05)  # not inflated
    assert feature["properties"]["confidence"] == 0.85


def test_join_touching_a_missing_tile_is_logged_not_published(caplog):
    gap = _mosaic(8, 4, missing=[(3, 1)])  # no chip for canvas x 768-1024, y 256-512
    # a bridge from canvas x 600 to 1000 along y = 520, 8 px below the missing tile; window 768 cuts it at 768
    a = _item(_window(gap, 0), [(800, 520, 400, 12, 0.0, 0.8)])
    b = _item(_window(gap, 768), [(116, 521, 232, 12, 0.01, 0.7)])
    with caplog.at_level(logging.DEBUG, logger="bd_hot"):
        fc = postprocess_outputs([a, b])
    (feature,) = fc["features"]
    assert set(feature["properties"]) == {"class", "confidence"}
    assert "1 joined box(es) bridge a missing tile" in caplog.text
    assert "(1 joined across missing tiles)" in caplog.text


def test_boxes_centred_in_padding_or_on_missing_tiles_are_dropped():
    # 768 x 512 px: a 1024 px window is padded; tile (col 1, row 0) is fill
    small = _mosaic(3, 2, missing=[(1, 0)])
    window = _window(small, 0)
    assert (window.valid_w, window.valid_h) == (768, 512)
    boxes = [
        (100, 100, 60, 10, 0.1, 0.9),  # imagery
        (900, 100, 60, 10, 0.1, 0.9),  # padding (u >= 768)
        (100, 600, 60, 10, 0.1, 0.9),  # padding (v >= 512)
        (384, 100, 60, 10, 0.1, 0.9),  # on the missing tile
        (600, 400, 60, 10, 1.4, 0.9),  # imagery
    ]
    fc = postprocess_outputs([_item(window, boxes)])
    assert len(fc["features"]) == 2


def test_bbox_keeps_boxes_by_centre_and_crops_nothing():
    n = MOSAIC.tile_px
    window = _window(MOSAIC, 0)
    boxes = [(1.5 * n, 1.5 * n, 300, 12, 0.0, 0.9), (3.5 * n, 2.5 * n, 60, 12, 0.0, 0.8)]
    lon1, lat1 = _tile_centre(TX + 1, TY + 1)
    lon2, lat2 = _tile_centre(TX + 3, TY + 2)
    bbox = [lon1 - 1e-4, lat1 - 1e-4, lon1 + 1e-4, lat1 + 1e-4]  # around the first centre only
    fc = postprocess_outputs([_item(window, boxes)], bbox=bbox)
    (feature,) = fc["features"]
    lons = [p[0] for p in feature["geometry"]["coordinates"][0]]
    assert min(lons) < bbox[0] and max(lons) > bbox[2]  # the 300 px box reaches past the bbox: not cropped
    assert len(postprocess_outputs([_item(window, boxes)], bbox=None)["features"]) == 2

    # two requests sharing an edge through a centre report that bridge exactly once (half-open bbox)
    for split in (lon1 - 1e-9, lon1, lon1 + 1e-9):
        west = postprocess_outputs(
            [_item(window, boxes[:1])], bbox=[lon1 - 0.01, lat1 - 0.01, split, lat1 + 0.01]
        )
        east = postprocess_outputs(
            [_item(window, boxes[:1])], bbox=[split, lat1 - 0.01, lon1 + 0.01, lat1 + 0.01]
        )
        assert len(west["features"]) + len(east["features"]) == 1
    assert lon2 > bbox[2] and lat2 < bbox[1]


@pytest.mark.parametrize(
    "bbox", [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0, 0, float("nan"), 1]]
)
def test_invalid_bbox_is_refused(bbox):
    with pytest.raises(ValueError, match="bbox"):
        postprocess_outputs([], bbox=bbox)


def test_min_length_m_filters_after_the_join():
    window = _window(MOSAIC, 0)
    short = [(400, 400, 40, 10, 0.5, 0.9)]  # 40 px = about 21 m
    assert len(postprocess_outputs([_item(window, short)])["features"]) == 1  # off by default
    assert len(postprocess_outputs([_item(window, short)], {"min_length_m": 30})["features"]) == 0
    assert len(postprocess_outputs([_item(window, short)], {"min_length_m": 15})["features"]) == 1


def test_params_none_empty_aliases_and_parsed():
    window = _window(MOSAIC, 0)
    boxes = [(300, 300, 80, 10, 0.2, 0.6), (700, 700, 80, 10, 1.2, 0.4)]
    count = lambda params: len(postprocess_outputs([_item(window, boxes)], params)["features"])
    assert count(None) == count({}) == 2
    assert count({"confidence_threshold": 0.5}) == count({"score_thresh": 0.5}) == 1
    assert count({"confidence_threshold": None, "score_thresh": 0.5}) == 1
    assert count({"min_class_value": 1, "iou_threshold": 0.45}) == 2  # the CI smoke test's keys
    assert count(parse_inference_params({"confidence_threshold": 0.5})) == 1
    with pytest.raises(ValueError, match="confidence_threshold"):
        count({"confidence_threshold": 2})


def test_dota_output_uses_the_bridge_channel():
    item = _item(_window(MOSAIC, 0), [(300, 300, 80, 10, 0.2, 0.7)], nc=15, class_index=8)
    assert item.class_index == 8 and item.raw.shape == (1, 20, 64)
    assert len(postprocess_outputs([item])["features"]) == 1


def test_two_zooms_over_the_same_ground_are_merged():
    # the top-left 2 x 2 tiles of MOSAIC at zoom 19
    z19 = _mosaic(4, 4, zoom=19, tile_x0=2 * TX, tile_y0=2 * TY, mosaic_id=1)
    a = _item(_window(MOSAIC, 0), [(256, 256, 100, 12, 0.4, 0.8)])
    b = _item(_window(z19, 0), [(512, 512, 201, 23, 0.41, 0.7)])  # same ground box at twice the resolution
    fc = postprocess_outputs([a, b])
    assert [f["properties"]["confidence"] for f in fc["features"]] == [0.8]


def test_outputs_are_consumed_one_window_at_a_time():
    refs = []

    def stream():
        for k, x0 in enumerate([0, 768, 1024, 0, 768]):
            if k >= 2:
                assert refs[k - 2]() is None, "an earlier raw output is still referenced"
            item = _item(_window(MOSAIC, x0), [(300 + 10 * k, 300, 80, 10, 0.2, 0.6)])
            refs.append(weakref.ref(item.raw))
            yield item

    fc = postprocess_outputs(stream())
    assert len(refs) == 5 and fc["features"]


def test_one_summary_line_at_info(caplog):
    with caplog.at_level(logging.INFO, logger="bd_hot"):
        postprocess_outputs([_item(_window(MOSAIC, 0), [(300, 300, 80, 10, 0.2, 0.6)])])
    lines = [r for r in caplog.records if r.name == "bd_hot.postprocess" and r.levelno >= logging.INFO]
    assert len(lines) == 1 and "1 feature(s)" in lines[0].getMessage()


def test_confidence_zero_on_full_windows_finishes_quickly():
    """The fAIr integration test runs at confidence 0: every anchor passes (21,504 per 1024 px window)."""
    mosaic = _mosaic(10, 10)  # 2560 x 2560 px -> 3 x 3 windows
    starts = window_starts(mosaic.width, S, 256)
    rng = np.random.default_rng(0)

    def stream():
        for y0 in starts:
            for x0 in starts:
                raw = np.empty((1, 6, 21_504), dtype=np.float32)
                raw[0, 0:2] = rng.uniform(0, S, (2, 21_504))
                raw[0, 2:4] = np.exp(rng.uniform(np.log(4), np.log(300), (2, 21_504)))
                raw[0, 4] = rng.uniform(0, 1, 21_504)
                raw[0, 5] = rng.uniform(-math.pi / 4, 3 * math.pi / 4, 21_504)
                yield SimpleNamespace(raw=raw, window=_window(mosaic, x0, y0), class_index=0)

    start = time.perf_counter()
    fc = postprocess_outputs(stream(), {"confidence_threshold": 0.0})
    elapsed = time.perf_counter() - start
    assert len(starts) ** 2 == 9
    assert fc["features"]
    _check_schema(fc)
    assert elapsed < 60  # measured about 1 s on a laptop CPU; the bound only catches a quadratic blow-up


def test_inference_import_stays_light():
    src = str(Path(bd_hot.__file__).resolve().parents[1])
    code = (
        f"import sys; sys.path.insert(0, {src!r}); import bd_hot.postprocess; "
        "print(sorted(m for m in ('scipy', 'shapely', 'pyproj', 'torch', 'ultralytics', 'onnxruntime') "
        "if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
