"""Chips -> mosaics -> windows: georeference, resampling identities, grouping, window grid, streaming, guards (offline).

Chips are tiny generated JPEGs named ``OAM-x-y-z.tif`` at zoom 18 by the equator (``chip_fixtures``).
"""

import itertools
import logging
import math

import numpy as np
import pytest
from chip_fixtures import CHIP, X0, Y0, Z, read_sidecar, two_pass, write_chip, write_grid, write_sidecar
from PIL import Image

from bd_hot.chips import list_chips, read_chip
from bd_hot.mosaic import (
    PAD_VALUE,
    build_mosaic,
    iter_window_images,
    plan_mosaics,
    render_region,
    window_starts,
)
from bd_hot.params import PreprocessParams
from bd_hot.tiles import ground_resolution_m, lonlat_to_mercator, row_latitude, tile_bounds_3857, tile_size_m

SHRINK = PreprocessParams(model_gsd_m=1.2)  # zoom 18 by the equator: f = 0.498, n = 127
ENLARGE = PreprocessParams(model_gsd_m=0.4)  # f = 1.49, n = 382


def expected_n(model_gsd_m, rows, zoom=Z, y0=Y0):
    lat = row_latitude(y0 + rows / 2, zoom)
    return round(tile_size_m(zoom) * math.cos(math.radians(lat)) / model_gsd_m)


def native_canvas(plan):
    """The mosaic at native resolution, assembled from the decoded chips (114 where a tile is missing)."""
    meta = plan.meta
    canvas = np.full((meta.tiles_high * CHIP, meta.tiles_wide * CHIP, 3), PAD_VALUE, np.uint8)
    for (col, row), path in plan.chips.items():
        canvas[row * CHIP : (row + 1) * CHIP, col * CHIP : (col + 1) * CHIP] = read_chip(path)[0]
    return canvas


def single_plan(folder, size, cfg):
    plans = plan_mosaics(list_chips(folder), size, cfg)
    assert len(plans) == 1
    return plans[0]


def test_window_starts_follow_ultralytics_get_windows():
    assert window_starts(1000, 256, 64) == [0, 192, 384, 576, 744]  # the last window ends at the edge
    assert window_starts(256, 256, 64) == [0]
    assert window_starts(100, 256, 64) == [0]  # smaller than a window: one, padded later
    assert window_starts(257, 256, 0) == [0, 1]
    for length in range(129, 700, 37):
        starts = window_starts(length, 128, 32)
        assert starts[0] == 0 and starts[-1] + 128 == length
        assert all(b - a <= 128 - 32 for a, b in itertools.pairwise(starts))  # overlap >= 32 everywhere


def test_the_canvas_is_the_tile_grid_in_epsg3857(tmp_path):
    write_grid(tmp_path, 3, 2)
    meta = single_plan(tmp_path, 128, SHRINK).meta
    n = expected_n(1.2, 2)
    assert n == 127
    assert (meta.zoom, meta.tile_x0, meta.tile_y0, meta.tiles_wide, meta.tiles_high) == (Z, X0, Y0, 3, 2)
    assert (meta.chip_px, meta.tile_px, meta.width, meta.height) == (CHIP, n, 3 * n, 2 * n)
    left, _, _, top = tile_bounds_3857(X0, Y0, Z)
    assert (meta.left, meta.top) == (left, top) == (0.0, 0.0)
    assert meta.res == pytest.approx(tile_size_m(Z) / n, rel=1e-15)
    assert meta.lat_ref == pytest.approx(row_latitude(Y0 + 1, Z))
    assert meta.ground_gsd_m == pytest.approx(meta.res * math.cos(math.radians(meta.lat_ref)))
    assert meta.ground_gsd_m == pytest.approx(1.2, abs=0.5 / n * 1.2)  # GSD rounding error at most 0.5 / n
    assert (meta.missing, meta.crs, meta.mosaic_id) == ((), "EPSG:3857", 0)


def test_the_canvas_georeference_matches_the_epsg4326_sidecars(tmp_path):
    for path in write_grid(tmp_path, 3, 2, x0=193045, y0=109927):  # Banepa, latitude 27.9
        x, y, z = (int(v) for v in path.stem.split("-")[1:])
        write_sidecar(path, x, y, z)
    plan = single_plan(tmp_path, 128, SHRINK)
    meta = plan.meta
    for (col, row), path in plan.chips.items():
        gt = read_sidecar(path.with_name(path.name + ".aux.xml"))
        xs, ys = lonlat_to_mercator([gt[0], gt[0] + CHIP * gt[1]], [gt[3], gt[3] + CHIP * gt[5]])
        # canvas pixel (col * n, row * n) is the chip's top-left corner, ((col + 1) * n, (row + 1) * n) its bottom-right
        expected_x = [
            meta.left + col * meta.tile_px * meta.res,
            meta.left + (col + 1) * meta.tile_px * meta.res,
        ]
        expected_y = [
            meta.top - row * meta.tile_px * meta.res,
            meta.top - (row + 1) * meta.tile_px * meta.res,
        ]
        np.testing.assert_allclose(xs, expected_x, atol=1e-6 * meta.res)
        np.testing.assert_allclose(ys, expected_y, atol=1e-6 * meta.res)


def test_shrinking_chip_by_chip_equals_resizing_the_whole_mosaic(tmp_path):
    write_grid(tmp_path, 3, 2)
    plan = single_plan(tmp_path, 128, SHRINK)
    n = plan.meta.tile_px
    mosaic = build_mosaic(plan)
    assert mosaic.shape == (2 * n, 3 * n, 3) and mosaic.dtype == np.uint8
    np.testing.assert_array_equal(mosaic, two_pass(native_canvas(plan), 3 * n, 2 * n, Image.Resampling.BOX))


def test_chips_at_the_model_gsd_are_pasted_unchanged(tmp_path):
    write_grid(tmp_path, 2, 2)
    gsd = ground_resolution_m(Z, row_latitude(Y0 + 1, Z))
    plan = single_plan(tmp_path, 128, PreprocessParams(model_gsd_m=gsd))
    assert plan.meta.tile_px == CHIP
    np.testing.assert_array_equal(build_mosaic(plan), native_canvas(plan))


def test_enlarging_equals_one_bicubic_resize_of_the_whole_native_mosaic(tmp_path):
    write_grid(tmp_path, 3, 2)
    plan = single_plan(tmp_path, 256, ENLARGE)
    n = plan.meta.tile_px
    assert n == expected_n(0.4, 2) == 382
    expected = two_pass(native_canvas(plan), 3 * n, 2 * n, Image.Resampling.BICUBIC)
    np.testing.assert_array_equal(build_mosaic(plan), expected)


@pytest.mark.parametrize("cfg", [SHRINK, ENLARGE], ids=["shrink", "enlarge"])
def test_any_region_equals_the_same_crop_of_the_whole_mosaic(tmp_path, cfg):
    write_grid(tmp_path, 3, 3, skip={(2, 0)})
    plan = single_plan(tmp_path, 128, cfg)
    whole = build_mosaic(plan)
    rng = np.random.default_rng(0)
    meta = plan.meta
    regions = [(0, 0, meta.width, meta.height), (meta.width - 1, meta.height - 1, 1, 1), (5, 7, 200, 150)]
    for _ in range(10):
        x0, y0 = int(rng.integers(0, meta.width - 1)), int(rng.integers(0, meta.height - 1))
        regions.append(
            (x0, y0, int(rng.integers(1, meta.width - x0 + 1)), int(rng.integers(1, meta.height - y0 + 1)))
        )
    for x0, y0, w, h in regions:
        np.testing.assert_array_equal(render_region(plan, x0, y0, w, h), whole[y0 : y0 + h, x0 : x0 + w])
    with pytest.raises(ValueError, match="not inside"):
        render_region(plan, meta.width - 10, 0, 11, 1)


def test_missing_tiles_are_filled_with_114_and_recorded(tmp_path):
    write_grid(tmp_path, 3, 3, skip={(1, 1)})
    plan = single_plan(tmp_path, 128, SHRINK)
    n = plan.meta.tile_px
    assert plan.meta.missing == ((1, 1),)
    assert (1, 1) not in plan.chips and len(plan.chips) == 8
    mosaic = build_mosaic(plan)
    assert (mosaic[n : 2 * n, n : 2 * n] == PAD_VALUE).all()
    assert not (mosaic[:n, :n] == PAD_VALUE).all()


def test_transparent_pixels_look_like_missing_tiles(tmp_path):
    rgba = np.dstack([np.full((CHIP, CHIP, 3), 30, np.uint8), np.full((CHIP, CHIP), 255, np.uint8)])
    rgba[:, :100, 3] = 0
    Image.fromarray(rgba).save(tmp_path / f"OAM-{X0}-{Y0}-{Z}.png")
    gsd = ground_resolution_m(Z, row_latitude(Y0 + 0.5, Z))
    mosaic = build_mosaic(single_plan(tmp_path, 256, PreprocessParams(model_gsd_m=gsd)))
    assert (mosaic[:, :100] == PAD_VALUE).all() and (mosaic[:, 100:] == 30).all()


def test_chips_are_grouped_by_zoom_and_by_adjacency(tmp_path):
    # Two 2 x 2 blocks one tile apart: 127 px < S = 128, so one mosaic with the gap filled.
    write_grid(tmp_path, 2, 2)
    write_grid(tmp_path, 2, 2, x0=X0 + 3)
    (plan,) = plan_mosaics(list_chips(tmp_path), 128, SHRINK)
    assert (plan.meta.tiles_wide, plan.meta.tiles_high) == (5, 2)
    assert plan.meta.missing == ((2, 0), (2, 1))
    # Two tiles apart: 254 px >= S, so two mosaics, numbered west to east.
    for path in tmp_path.iterdir():
        path.unlink()
    write_grid(tmp_path, 2, 2)
    write_grid(tmp_path, 2, 2, x0=X0 + 4)
    write_grid(tmp_path, 2, 2, x0=2 * X0, y0=2 * Y0, z=Z + 1)  # the same place at zoom 19
    write_chip(tmp_path, X0 + 6, Y0 + 2)  # touches the second block diagonally: same component
    plans = plan_mosaics(list_chips(tmp_path), 128, SHRINK)
    assert [
        (p.meta.mosaic_id, p.meta.zoom, p.meta.tile_x0, p.meta.tiles_wide, p.meta.tiles_high) for p in plans
    ] == [
        (0, Z, X0, 2, 2),
        (1, Z, X0 + 4, 3, 3),
        (2, Z + 1, 2 * X0, 2, 2),
    ]
    assert plans[2].meta.tile_px == expected_n(1.2, 2, Z + 1, 2 * Y0)


def test_windows_cover_the_canvas_with_the_requested_overlap(tmp_path):
    write_grid(tmp_path, 4, 3)
    plan = single_plan(tmp_path, 128, PreprocessParams(model_gsd_m=1.2, window_overlap_px=40))
    meta = plan.meta
    xs, ys = window_starts(meta.width, 128, 40), window_starts(meta.height, 128, 40)
    assert [(w.x0, w.y0) for w in plan.windows] == [(x, y) for y in ys for x in xs]
    covered = np.zeros((meta.height, meta.width), bool)
    for w in plan.windows:
        assert (w.size, w.valid_w, w.valid_h, w.mosaic) == (128, 128, 128, meta)
        covered[w.y0 : w.y0 + w.valid_h, w.x0 : w.x0 + w.valid_w] = True
    assert covered.all()


def test_the_default_overlap_is_a_quarter_window(tmp_path):
    write_grid(tmp_path, 4, 1)
    plan = single_plan(tmp_path, 128, SHRINK)
    assert [w.x0 for w in plan.windows] == window_starts(plan.meta.width, 128, 32)


def test_a_canvas_smaller_than_a_window_gives_one_padded_window(tmp_path):
    write_chip(tmp_path, X0, Y0)
    plan = single_plan(tmp_path, 256, SHRINK)
    (window,) = plan.windows
    n = plan.meta.tile_px
    assert (window.x0, window.y0, window.valid_w, window.valid_h) == (0, 0, n, n)
    ((image, meta),) = list(iter_window_images(plan))
    assert meta == window and image.shape == (256, 256, 3)
    np.testing.assert_array_equal(image[:n, :n], build_mosaic(plan))
    assert (image[n:] == PAD_VALUE).all() and (image[:, n:] == PAD_VALUE).all()


def test_windows_lying_only_on_missing_tiles_are_skipped(tmp_path):
    write_grid(
        tmp_path, 5, 5, skip={(c, r) for c in range(1, 4) for r in range(1, 4)}
    )  # a ring around a 3 x 3 hole
    plan = single_plan(tmp_path, 128, PreprocessParams(model_gsd_m=1.2, window_overlap_px=0))
    meta = plan.meta
    present = np.zeros((meta.height, meta.width), bool)
    for col, row in plan.chips:
        present[
            row * meta.tile_px : (row + 1) * meta.tile_px, col * meta.tile_px : (col + 1) * meta.tile_px
        ] = True
    starts = window_starts(meta.width, 128, 0)
    expected = [(x, y) for y in starts for x in starts if present[y : y + 128, x : x + 128].any()]
    assert [(w.x0, w.y0) for w in plan.windows] == expected
    assert len(expected) < len(starts) ** 2


@pytest.mark.parametrize(
    ("cfg", "size", "block"),
    [
        (PreprocessParams(model_gsd_m=1.2, window_overlap_px=40), 128, (128 + 40) ** 2),
        (ENLARGE, 256, (256 + 300) ** 2),
    ],
    ids=["shrink", "enlarge"],
)
def test_block_by_block_windows_equal_windows_cut_from_the_whole_mosaic(tmp_path, cfg, size, block):
    write_grid(tmp_path, 4, 3, skip={(3, 0)})
    plan = single_plan(tmp_path, size, cfg)
    whole = build_mosaic(plan)
    assert whole.shape[0] * whole.shape[1] > block  # really rendered in several blocks
    for max_block_px in (block, None):
        seen = []
        for image, w in iter_window_images(plan, max_block_px):
            expected = np.full((size, size, 3), PAD_VALUE, np.uint8)
            expected[: w.valid_h, : w.valid_w] = whole[w.y0 : w.y0 + w.valid_h, w.x0 : w.x0 + w.valid_w]
            np.testing.assert_array_equal(image, expected)
            seen.append(w)
        assert sorted(seen, key=lambda w: (w.y0, w.x0)) == list(plan.windows)


def test_planning_reads_no_pixel(tmp_path):
    write_chip(tmp_path, X0, Y0)  # the first chip: only its header is read, for the chip size
    for col in (1, 2):
        (tmp_path / f"OAM-{X0 + col}-{Y0}-{Z}.tif").write_bytes(b"broken")
    plan = single_plan(tmp_path, 128, SHRINK)
    assert len(plan.chips) == 3
    with pytest.raises(ValueError, match="cannot read"):
        build_mosaic(plan)


def test_too_many_windows_are_refused_before_any_pixel_is_read(tmp_path):
    write_grid(tmp_path, 4, 3)
    with pytest.raises(ValueError, match="max_windows = 3"):
        plan_mosaics(list_chips(tmp_path), 128, PreprocessParams(model_gsd_m=1.2, max_windows=3))


def test_zooms_too_coarse_for_the_model_are_refused(tmp_path, caplog):
    write_grid(tmp_path, 2, 2, x0=X0 >> 4, y0=Y0 >> 4, z=Z - 4)  # zoom 14: 9.6 m per pixel, f = 24 at 0.4 m
    with pytest.raises(ValueError, match="too coarse"):
        plan_mosaics(list_chips(tmp_path), 256, ENLARGE)
    write_grid(tmp_path, 2, 2)  # zoom 18 next to it is kept, with a warning for zoom 14
    with caplog.at_level(logging.WARNING, logger="bd_hot.mosaic"):
        plans = plan_mosaics(list_chips(tmp_path), 256, ENLARGE)
    assert [p.meta.zoom for p in plans] == [Z]
    assert "zoom-14 mosaic refused" in caplog.text


@pytest.mark.parametrize(
    ("size", "cfg", "error"),
    [
        (100, SHRINK, ValueError),  # not a multiple of 32
        (True, SHRINK, TypeError),
        (128, PreprocessParams(model_gsd_m=1.2, window_overlap_px=65), ValueError),  # more than S / 2
        (128, PreprocessParams(model_gsd_m=1.2, max_mosaic_px=128 * 128), ValueError),
        (128, PreprocessParams(model_gsd_m=1000.0), ValueError),  # a chip would shrink below one pixel
    ],
)
def test_bad_window_settings_are_refused(tmp_path, size, cfg, error):
    write_grid(tmp_path, 2, 1)
    with pytest.raises(error):
        plan_mosaics(list_chips(tmp_path), size, cfg)


def test_chips_of_another_size_are_refused_when_read(tmp_path):
    write_chip(tmp_path, X0, Y0)
    write_chip(tmp_path, X0 + 1, Y0, size=128)
    plan = single_plan(tmp_path, 128, SHRINK)
    with pytest.raises(ValueError, match="128x128 px"):
        build_mosaic(plan)


def test_two_chips_for_one_tile_are_refused(tmp_path):
    write_chip(tmp_path, X0, Y0)
    (chip,) = list_chips(tmp_path)
    with pytest.raises(ValueError, match="two chips"):
        plan_mosaics([chip, chip], 128, SHRINK)
    with pytest.raises(ValueError, match="no chips"):
        plan_mosaics([], 128, SHRINK)
