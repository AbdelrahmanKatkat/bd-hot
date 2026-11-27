"""Window pixels -> EPSG:3857 -> local metres / EPSG:4326 (offline; pyproj only as an optional cross-check)."""

import math

import numpy as np
import pytest

from bd_hot.georef import (
    EDGE_MARGIN_PX,
    LocalFrame,
    centres_lonlat,
    cut_flags,
    on_imagery,
    rings_lonlat,
    window_boxes_to_3857,
)
from bd_hot.mosaic import MosaicMeta, WindowMeta
from bd_hot.obb import corners
from bd_hot.tiles import EARTH_RADIUS_M, HALF_WORLD_M, row_latitude, tile_size_m

ZOOM = 18
TX, TY = 193_811, 109_458  # a zoom-18 tile at Banepa, Nepal (the fAIr CI smoke-test area)


def _mosaic(tiles_wide=3, tiles_high=2, tile_px=448, missing=()):
    tile_m = tile_size_m(ZOOM)
    lat = row_latitude(TY + tiles_high / 2, ZOOM)
    res = tile_m / tile_px
    return MosaicMeta(
        mosaic_id=0,
        zoom=ZOOM,
        tile_x0=TX,
        tile_y0=TY,
        tiles_wide=tiles_wide,
        tiles_high=tiles_high,
        chip_px=256,
        tile_px=tile_px,
        width=tiles_wide * tile_px,
        height=tiles_high * tile_px,
        left=-HALF_WORLD_M + TX * tile_m,
        top=HALF_WORLD_M - TY * tile_m,
        res=res,
        lat_ref=lat,
        ground_gsd_m=res * math.cos(math.radians(lat)),
        missing=tuple(missing),
    )


def _window(mosaic, x0, y0, size=1024):
    return WindowMeta(mosaic, x0, y0, size, min(size, mosaic.width - x0), min(size, mosaic.height - y0))


def _tile_centre_lonlat(tx, ty):
    """Slippy-map formulas, written independently of bd_hot.tiles."""
    n = 2**ZOOM
    lon = (tx + 0.5) / n * 360.0 - 180.0
    lat = math.degrees(2 * math.atan(math.exp(math.pi * (1 - 2 * (ty + 0.5) / n))) - math.pi / 2)
    return lon, lat


def _shoelace(ring):
    x, y = ring[:-1, 0], ring[:-1, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def test_box_centre_lands_on_the_tile_centre():
    mosaic = _mosaic()
    window = _window(mosaic, x0=320, y0=0)  # flush with the right edge of a 1344 x 896 px canvas
    n = mosaic.tile_px
    box = np.array([[2.5 * n - 320, 1.5 * n, 100.0, 10.0, 0.0]])  # centre of tile (col 2, row 1), window px
    out = window_boxes_to_3857(box, window)
    lon, lat = centres_lonlat(out)
    want_lon, want_lat = _tile_centre_lonlat(TX + 2, TY + 1)
    assert lon[0] == pytest.approx(want_lon, abs=1e-10)
    assert lat[0] == pytest.approx(want_lat, abs=1e-10)
    assert out[0, 2] == pytest.approx(100.0 * mosaic.res)
    assert out[0, 3] == pytest.approx(10.0 * mosaic.res)
    assert out[0, 4] == pytest.approx(0.0)


def test_corners_equal_the_affine_image_of_the_pixel_corners():
    mosaic = _mosaic()
    window = _window(mosaic, x0=320, y0=0)
    rng = np.random.default_rng(0)
    boxes = np.column_stack(
        [
            rng.uniform(0, 1024, 50),
            rng.uniform(0, 896, 50),
            rng.uniform(5, 600, 50),
            rng.uniform(2, 80, 50),
            rng.uniform(-10, 10, 50),
        ]
    )
    px = corners(boxes)  # any parameterisation: the corners are what must map
    want = np.stack(
        [
            mosaic.left + (px[..., 0] + window.x0) * mosaic.res,
            mosaic.top - (px[..., 1] + window.y0) * mosaic.res,
        ],
        axis=-1,
    )
    got = corners(window_boxes_to_3857(boxes, window))
    # distance from each corner to the nearest mapped pixel corner
    gap = np.linalg.norm(got[:, :, None, :] - want[:, None, :, :], axis=-1).min(axis=2)
    assert gap.max() < 1e-6
    # the angle is negated (rows grow southwards): a box at +30 degrees in pixels points 30 degrees south of east
    one = window_boxes_to_3857(np.array([[100.0, 100.0, 50.0, 5.0, math.radians(30)]]), window)
    assert one[0, 4] == pytest.approx(math.radians(150))


def test_rings_are_closed_counterclockwise_and_four_cornered():
    mosaic = _mosaic()
    rng = np.random.default_rng(1)
    boxes = np.column_stack(
        [
            rng.uniform(0, 1000, 40),
            rng.uniform(0, 800, 40),
            rng.uniform(5, 400, 40),
            rng.uniform(2, 40, 40),
            rng.uniform(-4, 4, 40),
        ]
    )
    rings = rings_lonlat(window_boxes_to_3857(boxes, _window(mosaic, 0, 0)))
    assert rings.shape == (40, 5, 2)
    assert np.array_equal(rings[:, 0], rings[:, -1])
    assert all(_shoelace(ring) > 0 for ring in rings)


def test_closed_form_matches_pyproj():
    pyproj = pytest.importorskip("pyproj")
    rng = np.random.default_rng(2)
    boxes = np.column_stack(
        [
            rng.uniform(-HALF_WORLD_M, HALF_WORLD_M, 30),
            rng.uniform(-1.5e7, 1.5e7, 30),
            rng.uniform(10, 500, 30),
            rng.uniform(2, 30, 30),
            rng.uniform(0, math.pi, 30),
        ]
    )
    rings = rings_lonlat(boxes)
    pts = corners(boxes)[:, ::-1]
    lon, lat = pyproj.Transformer.from_crs(3857, 4326, always_xy=True).transform(pts[..., 0], pts[..., 1])
    assert np.abs(rings[:, :4, 0] - lon).max() < 1e-9
    assert np.abs(rings[:, :4, 1] - lat).max() < 1e-9


def test_on_imagery_drops_padding_and_missing_tiles():
    mosaic = _mosaic(missing=[(0, 1)])  # tile (col 0, row 1) has no chip: canvas x [0, 448), y [448, 896)
    window = _window(mosaic, x0=0, y0=0)  # 1024 x 1024 window over a 1344 x 896 canvas: valid 1024 x 896
    assert (window.valid_w, window.valid_h) == (1024, 896)
    centres = [
        (500.0, 300.0, True),  # imagery
        (500.0, 895.9, True),  # last valid row
        (500.0, 896.0, False),  # first padding row
        (500.0, 1000.0, False),  # padding
        (200.0, 600.0, False),  # on the missing tile
        (448.0, 600.0, True),  # first column of the next tile
        (-1.0, 300.0, False),  # outside the window
    ]
    boxes = np.array([[u, v, 40.0, 10.0, 0.3] for u, v, _ in centres])
    assert on_imagery(boxes, window).tolist() == [keep for *_, keep in centres]


def test_cut_flags_mark_inner_sides_only():
    mosaic = _mosaic(tiles_wide=3, tiles_high=3)  # 1344 x 1344 px; windows start at 0 and 320
    # left and bottom sides are inner; top and right are the mosaic border
    window = _window(mosaic, x0=320, y0=0)
    m = EDGE_MARGIN_PX
    boxes = np.array(
        [
            [40, 500, 40, 10, 0],  # left end 20 px from the inner left side -> edge
            [500, 20 + m / 2, 40, 10, math.pi / 2],  # near the top border -> not an edge
            [1000, 500, 40, 10, 0],  # near the right border -> not an edge
            [500, 990, 40, 10, math.pi / 2],  # near the inner bottom side -> edge
            [500, 500, 300, 20, 0.5],  # well inside
        ]
    )
    edge, nodata = cut_flags(boxes, window)
    assert edge.tolist() == [True, False, False, True, False]
    assert not nodata.any()


def test_cut_flags_near_missing_tile_uses_the_rotated_box():
    mosaic = _mosaic(tiles_wide=3, tiles_high=3, missing=[(0, 2)])  # canvas x [0, 448), y [896, 1344)
    window = _window(mosaic, x0=320, y0=0)  # the missing tile is window u < 128, v >= 896
    boxes = np.array(
        [
            [150.0, 850.0, 40.0, 8.0, 0.0],  # 2 px right of and 42 px above the missing tile -> no-data
            [300.0, 700.0, 40.0, 8.0, 0.0],  # far from it
            # 400 px at 45 degrees: its axis-aligned bounding box reaches the tile's margin, the box itself does not
            [330.0, 690.0, 400.0, 10.0, math.pi / 4],
        ]
    )
    edge, nodata = cut_flags(boxes, window)
    assert nodata.tolist() == [True, False, False]
    assert edge[0]  # no-data counts as a cut


def test_local_frame_round_trip_and_ground_scale():
    mosaic = _mosaic()
    boxes = window_boxes_to_3857(
        np.array([[100.0, 100.0, 300.0, 20.0, 0.4], [900, 800, 50, 10, 2.0]]), _window(mosaic, 0, 0)
    )
    frame = LocalFrame.around(boxes)
    _, lat = centres_lonlat(np.array([[frame.x0, frame.y0, 1, 1, 0]]))
    assert frame.scale == pytest.approx(math.cos(math.radians(lat[0])))
    assert np.allclose(frame.to_3857(frame.to_metres(boxes)), boxes, rtol=0, atol=1e-6)
    metres = frame.to_metres(boxes)
    assert metres[:, 4] == pytest.approx(boxes[:, 4])
    assert metres[0, 2] == pytest.approx(boxes[0, 2] * frame.scale)


def test_local_frame_distances_match_geodesic_within_web_mercator_error():
    pyproj = pytest.importorskip("pyproj")
    geod = pyproj.Geod(ellps="WGS84")
    frame = LocalFrame.around(np.array([[9.52e6, 3.2e6, 1, 1, 0]]))  # latitude about 27.6 degrees
    rng = np.random.default_rng(3)
    for _ in range(50):
        p = np.array([frame.x0, frame.y0]) + rng.uniform(-2500, 2500, (2, 2)) / frame.scale
        local = float(np.hypot(*((p[0] - p[1]) * frame.scale)))
        lon = np.degrees(p[:, 0] / EARTH_RADIUS_M)
        lat = np.degrees(np.arctan(np.sinh(p[:, 1] / EARTH_RADIUS_M)))
        true = geod.inv(lon[0], lat[0], lon[1], lat[1])[2]
        # docs/postprocessing.md 2.3: <= 0.67 % (the worst case, at the equator)
        assert abs(local - true) / true < 0.0067
