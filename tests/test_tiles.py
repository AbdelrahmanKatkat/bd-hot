"""Tile maths against known values, the slippy-map formulas, pyproj and a real fAIr sidecar (offline)."""

import math

import numpy as np
import pytest
from chip_fixtures import tile_lonlat_bounds

from bd_hot.tiles import (
    EARTH_RADIUS_M,
    HALF_WORLD_M,
    ground_resolution_m,
    lonlat_to_mercator,
    mercator_to_lonlat,
    parse_oam_tile,
    row_latitude,
    tile_bounds_3857,
    tile_size_m,
)

MAX_LAT = 85.0511287798066  # latitude of the top edge of the Web-Mercator square


def test_parse_oam_tile_reads_x_y_z_whatever_the_image_extension():
    assert parse_oam_tile("OAM-193045-109927-18.tif") == (193045, 109927, 18)
    assert parse_oam_tile("OAM-1-2-5.PNG") == (1, 2, 5)
    assert parse_oam_tile("OAM-1-2-5.tiff") == (1, 2, 5)
    assert parse_oam_tile("OAM-1-2-5.jpeg") == (1, 2, 5)


@pytest.mark.parametrize(
    "name",
    ["chip.tif", "OAM-1-2.tif", "OAM-1-2-5.gif", "OAM-32-0-5.tif", "OAM-0-0-31.tif", "OAM-1-2-5.tif.aux.xml"],
)
def test_names_outside_the_oam_grid_are_refused(name):
    with pytest.raises(ValueError):
        parse_oam_tile(name)


def test_zoom_0_tile_is_the_whole_epsg3857_square():
    assert tile_size_m(0) == pytest.approx(2 * math.pi * 6378137.0)
    assert HALF_WORLD_M == pytest.approx(20037508.342789244)
    assert tile_bounds_3857(0, 0, 0) == pytest.approx(
        (-HALF_WORLD_M, -HALF_WORLD_M, HALF_WORLD_M, HALF_WORLD_M)
    )
    assert tile_bounds_3857(1, 1, 1) == pytest.approx((0.0, -HALF_WORLD_M, HALF_WORLD_M, 0.0))


@pytest.mark.parametrize(
    ("zoom", "lat", "expected"),
    [  # docs/preprocessing.md 1.2 (rounded there to 3 decimals)
        (18, 0.0, 0.597),
        (18, 27.6, 0.529),
        (20, 15.0, 0.144),
        (22, 60.0, 0.019),
        (14, 45.0, 6.756),
    ],
)
def test_ground_resolution_matches_the_table(zoom, lat, expected):
    assert ground_resolution_m(zoom, lat) == pytest.approx(expected, abs=6e-4)


def test_ground_resolution_at_the_equator_is_exact():
    assert ground_resolution_m(18, 0.0) == pytest.approx(40075016.68557849 / 2**18 / 256, rel=1e-12)
    assert ground_resolution_m(18, 0.0, chip_px=512) == pytest.approx(ground_resolution_m(18, 0.0) / 2)


def test_row_latitude_edges_and_equator():
    assert row_latitude(0, 5) == pytest.approx(MAX_LAT, abs=1e-12)
    assert row_latitude(2**5, 5) == pytest.approx(-MAX_LAT, abs=1e-12)
    assert row_latitude(2**17, 18) == pytest.approx(0.0, abs=1e-12)


def test_tile_corners_match_the_slippy_map_formulas():
    for x, y, z in [(0, 0, 1), (193045, 109927, 18), (485728, 499508, 20), (3000000, 1000000, 22)]:
        left, bottom, right, top = tile_bounds_3857(x, y, z)
        lon, lat = mercator_to_lonlat([left, right], [top, bottom])
        west, south, east, north = tile_lonlat_bounds(x, y, z)
        np.testing.assert_allclose(lon, [west, east], atol=1e-9)
        np.testing.assert_allclose(lat, [north, south], atol=1e-9)


def test_mercator_lonlat_round_trip_and_known_points():
    lon, lat = mercator_to_lonlat(HALF_WORLD_M, HALF_WORLD_M)
    assert (float(lon), float(lat)) == pytest.approx((180.0, MAX_LAT))
    rng = np.random.default_rng(0)
    lons, lats = rng.uniform(-180, 180, 100), rng.uniform(-85, 85, 100)
    x, y = lonlat_to_mercator(lons, lats)
    back_lon, back_lat = mercator_to_lonlat(x, y)
    np.testing.assert_allclose(back_lon, lons, atol=1e-9)
    np.testing.assert_allclose(back_lat, lats, atol=1e-9)
    # y = R ln(tan(pi/4 + lat/2)), the textbook form
    np.testing.assert_allclose(
        y, EARTH_RADIUS_M * np.log(np.tan(np.pi / 4 + np.radians(lats) / 2)), rtol=1e-12
    )


def test_closed_forms_agree_with_pyproj():
    pyproj = pytest.importorskip("pyproj")
    to_3857 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    rng = np.random.default_rng(1)
    lons, lats = rng.uniform(-180, 180, 200), rng.uniform(-85, 85, 200)
    px, py = to_3857.transform(lons, lats)
    x, y = lonlat_to_mercator(lons, lats)
    np.testing.assert_allclose(x, px, atol=1e-6)
    np.testing.assert_allclose(y, py, atol=1e-6)


def test_tile_bounds_reproduce_a_real_fair_sidecar():
    # models/dinov3_damage/sample/chips-pre/OAM-193045-109927-18.tif.aux.xml (fAIr-models), written by geomltoolkits:
    # EPSG:4326 GeoTransform of a 256 x 256 JPEG chip.
    gt = (
        8.5106964111328125e01,
        5.3644180297851562e-06,
        0.0,
        2.7869430596394754e01,
        0.0,
        -4.7422534401458938e-06,
    )
    left, bottom, right, top = tile_bounds_3857(*parse_oam_tile("OAM-193045-109927-18.tif"))
    x, y = lonlat_to_mercator([gt[0], gt[0] + 256 * gt[1]], [gt[3], gt[3] + 256 * gt[5]])
    res = (right - left) / 256
    np.testing.assert_allclose(x, [left, right], atol=1e-6 * res)
    np.testing.assert_allclose(y, [top, bottom], atol=1e-6 * res)
