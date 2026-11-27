"""Training data: labels -> boxes, width rule, spatial split, cut bridges, sampling, train/serve parity (offline).

Chips are tiny generated JPEGs named ``OAM-x-y-z.tif`` at zoom 18 by the equator (``chip_fixtures``); labels are tiny
GeoJSON written from EPSG:3857 coordinates (``label_fixtures``). With ``model_gsd_m = 1.19`` one tile becomes 128 model
pixels, so with ``S = 128`` and no overlap every window is one tile.
"""

import logging
import math
from pathlib import Path

import numpy as np
import pytest
from chip_fixtures import X0, Y0, Z, write_grid
from label_fixtures import (
    BRIDGE,
    PARAMS,
    RES,
    S,
    T,
    at,
    collection,
    line,
    mercator_y,
    neighbours,
    polygon,
    write_labels,
)

from bd_hot.chips import Chip, list_chips
from bd_hot.dataset import (
    bridge_boxes,
    deck_width_m,
    find_labels_file,
    iter_training_windows,
    line_boxes,
    min_area_rect,
    plan_training_windows,
    split_chips,
    window_labels,
)
from bd_hot.mosaic import PAD_VALUE, MosaicMeta, WindowMeta, iter_window_images, plan_mosaics
from bd_hot.obb import canonical, corners
from bd_hot.params import DatasetParams, parse_preprocess_params


def in_window(wl, u, v):
    """The same point in the pixels of window ``wl`` (its mosaic can start at another tile)."""
    meta = wl.window.mosaic
    return u - (meta.tile_x0 - X0) * 128 - wl.window.x0, v - (meta.tile_y0 - Y0) * 128 - wl.window.y0


def fake_chips(cols, rows, x0=X0, y0=Y0, z=Z):
    return [
        Chip(Path(f"OAM-{x0 + c}-{y0 + r}-{z}.tif"), x0 + c, y0 + r, z)
        for r in range(rows)
        for c in range(cols)
    ]


def one(items):
    assert len(items) == 1, items
    return items[0]


# ----------------------------------------------------------------------------------------------- labels -> boxes


def test_a_rotated_rectangle_outline_becomes_its_own_box():
    angle = math.radians(30)
    u, v = np.array([math.cos(angle), math.sin(angle)]), np.array([-math.sin(angle), math.cos(angle)])
    c = np.array([1000.0, -2000.0])
    # four corners plus one extra vertex in the middle of a long side
    ring = [c + 20 * u + 5 * v, c + 5 * v, c - 20 * u + 5 * v, c - 20 * u - 5 * v, c + 20 * u - 5 * v]
    box = one(bridge_boxes(collection(polygon(ring, man_made="bridge"))))
    assert (box.source, box.width_source) == ("outline", "outline")
    np.testing.assert_allclose([box.cx, box.cy, box.length, box.width], [*c, 40, 10], atol=1e-6)
    assert box.angle == pytest.approx(angle)


def test_the_minimum_area_rectangle_matches_shapely():
    shapely = pytest.importorskip("shapely")
    rng = np.random.default_rng(0)
    for _ in range(20):
        points = rng.normal(size=(12, 2)) * rng.uniform(1, 50, 2)
        box = min_area_rect(points)
        reference = shapely.oriented_envelope(shapely.MultiPoint(points))
        assert box[2] * box[3] == pytest.approx(reference.area, rel=1e-9)
        assert shapely.Polygon(corners(box)).buffer(1e-9).covers(shapely.MultiPoint(points))
        # far from the origin (EPSG:3857 magnitudes) the same rectangle, shifted: no precision lost
        offset = rng.uniform(-2e7, 2e7, 2)
        np.testing.assert_allclose(
            min_area_rect(points + offset), box + [*offset, 0, 0, 0], rtol=0, atol=1e-6
        )


def test_a_degenerate_outline_is_dropped():
    assert bridge_boxes(collection(polygon([(0, 0), (10, 0), (20, 0)], man_made="bridge"))) == []
    assert min_area_rect([(0, 0), (1, 1)]) is None


def test_a_straight_way_becomes_one_box_of_its_deck_width():
    y = -500.0
    box = one(bridge_boxes(collection(line([(100, y), (160, y + 80)], **BRIDGE, width="6 m"))))
    assert (box.source, box.width_source) == ("line", "width")
    np.testing.assert_allclose([box.cx, box.cy, box.length], [130, y + 40, 100], atol=1e-6)
    assert box.width == pytest.approx(7 * math.cosh((y + 40) / 6378137.0))  # the tag plus the 1 m deck margin
    assert box.angle == pytest.approx(math.atan2(80, 60))


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ({"width": "7"}, (8.0, "width")),
        ({"width": 7.5}, (8.5, "width")),
        ({"width": "12 ft", "est_width": "5.5 m"}, (6.5, "est_width")),
        ({"width": "72", "highway": "primary"}, (14.4, "class")),  # above WIDTH_TAG_MAX_M: ignored
        ({"width": "wide", "highway": "path"}, (2.0, "class")),
        ({"width": "0", "highway": "footway"}, (2.4, "class")),
        ({"highway": "primary"}, (14.4, "class")),
        ({"highway": "residential", "lanes": "3"}, (17.6, "lanes")),
        ({"highway": "residential", "lanes": 6}, (23.0, "lanes")),
        ({"highway": "motorway", "lanes": "2;3"}, (13.9, "class")),
        ({"highway": "footway", "lanes": "4"}, (2.4, "class")),  # lanes never widen a foot-type way
        ({"highway": "busway"}, (10.0, "default")),
        ({"railway": "rail"}, (10.0, "default")),
        ({}, (10.0, "default")),
    ],
)
def test_the_width_rule_reads_tags_then_the_measured_class_table(tags, expected):
    width, source = deck_width_m(tags)
    assert (width, source) == (pytest.approx(expected[0]), expected[1])


def test_the_default_width_is_a_parameter():
    cfg = DatasetParams(default_width_m=8.0)
    assert deck_width_m({"railway": "rail"}, cfg) == (8.0, "default")
    assert deck_width_m({"highway": "steps"}, cfg) == (2.4, "class")
    rail = collection(line([(0, 0), (50, 0)], railway="rail", bridge="yes"))
    box = one(bridge_boxes(rail, {"default_width_m": 8}))
    assert box.width == pytest.approx(8.0)


def test_the_width_is_in_ground_metres_at_any_latitude():
    y = mercator_y(60.0)  # the Mercator scale is 2 at 60 degrees
    box = one(bridge_boxes(collection(line([(0, y), (200, y)], **BRIDGE, width="5"))))
    assert box.width == pytest.approx(12.0, rel=1e-6)  # (5 m tag + 1 m margin) x 2
    assert box.length == pytest.approx(200.0)


def test_a_bent_way_is_split_into_straight_pieces():
    boxes = line_boxes([(0, 0), (100, 0), (100, 100)], half_width=4)
    assert len(boxes) == 2
    np.testing.assert_allclose(boxes[0], [50, 0, 100, 8, 0], atol=1e-9)
    np.testing.assert_allclose(boxes[1], [100, 50, 100, 8, math.pi / 2], atol=1e-9)


def test_a_way_within_half_its_width_of_its_chord_stays_one_box():
    wiggle = [(0, 0), (25, 1.5), (50, -1.5), (75, 1.5), (100, 0)]
    box = one(line_boxes(wiggle, half_width=2))
    np.testing.assert_allclose(box, [50, 0, 100, 4 + 3, 0], atol=1e-9)  # widened by the wiggle only


def test_only_bridges_are_kept_from_osm_labels():
    way = [(0, -100), (40, -100)]
    features = [
        line(way, **BRIDGE),  # kept
        line(way, bridge="viaduct", railway="rail"),  # kept
        line(way, bridge="no", highway="residential"),
        line(way, bridge="boardwalk", highway="footway"),
        line(way, bridge="aqueduct", waterway="canal"),
        line(way, bridge="yes", highway="construction"),
        line(way, bridge="yes"),  # no carried way
        polygon([(500, -500), (540, -500), (540, -510), (500, -510)], man_made="bridge"),  # kept (outline)
        polygon([(0, 0), (10, 0), (10, 10)], bridge="no", building="yes"),
        {
            "type": "Feature",
            "properties": {"bridge": "yes"},
            "geometry": {"type": "Point", "coordinates": [0, 0]},
        },
        line(way, **{"class": "bridge"}),  # an own label (fAIr keeps only `class`): kept, default width
    ]
    boxes = bridge_boxes(collection(*features))
    assert [(b.feature, b.source, b.width_source) for b in boxes] == [
        (7, "outline", "outline"),
        (0, "line", "class"),
        (1, "line", "default"),
        (10, "line", "default"),
    ]


def test_a_way_inside_an_outline_is_consumed():
    deck = [(0, -10), (60, -10), (60, -22), (0, -22)]
    boxes = bridge_boxes(collection(polygon(deck, man_made="bridge"), line([(-5, -16), (65, -16)], **BRIDGE)))
    assert one(boxes).source == "outline"


def test_a_closed_man_made_bridge_line_is_an_outline():
    ring = [(0, -10), (60, -10), (60, -22), (0, -22), (0, -10)]
    box = one(bridge_boxes(collection(line(ring, man_made="bridge"))))
    assert box.source == "outline"
    assert (box.length, box.width) == pytest.approx((60, 12), abs=1e-5)


def test_the_labels_crs_is_read_and_others_are_refused():
    metres = {
        "type": "Feature",
        "properties": BRIDGE,
        "geometry": {"type": "LineString", "coordinates": [[0, 0], [30, 0]]},
    }
    assert one(bridge_boxes(collection(metres, crs="urn:ogc:def:crs:EPSG::3857"))).length == pytest.approx(30)
    with pytest.raises(ValueError, match="not supported"):
        bridge_boxes(collection(metres, crs="EPSG:32633"))
    with pytest.raises(ValueError, match="FeatureCollection"):
        bridge_boxes({"type": "Feature"})


def test_the_labels_file_is_found_in_a_folder(tmp_path):
    path = write_labels(tmp_path, line([(0, 0), (30, 0)], **BRIDGE))
    assert find_labels_file(tmp_path) == path == find_labels_file(path)
    assert len(bridge_boxes(tmp_path)) == 1
    (tmp_path / "other.geojson").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        find_labels_file(tmp_path)


# ------------------------------------------------------------------------------------------------------- split


def test_the_split_is_deterministic_and_keeps_blocks_whole():
    chips = fake_chips(12, 12)
    split = split_chips(chips, 256, 1.19)  # one window = 305 m = 2 tiles of 153 m
    assert split.block_tiles == 2 and split.zoom == Z
    assert split_chips(list(reversed(chips)), 256, 1.19) == split
    side = {chip: name for name in ("train", "val") for chip in split.of(name)}
    assert len(side) == len(chips) and not split.buffer
    blocks = {}
    for chip, name in side.items():
        blocks.setdefault((chip.x // 2, chip.y // 2), set()).add(name)
    assert all(len(names) == 1 for names in blocks.values())
    assert abs(len(split.val) - 0.2 * len(chips)) <= 2  # within half a block of val_ratio
    assert len({split_chips(chips, 256, 1.19, {"split_seed": seed}).val for seed in range(5)}) > 1


def test_the_block_side_is_one_window_wide():
    # docs/preprocessing.md 8.4: 1024 px at 0.45 m at latitude 27.6 is 7 tiles at zoom 19 and 14 at zoom 20.
    lat = math.radians(27.6)
    for zoom, expected in ((19, 7), (20, 14)):
        n = 2**zoom
        row = int((1 - math.log(math.tan(lat) + 1 / math.cos(lat)) / math.pi) / 2 * n)
        split = split_chips(fake_chips(30, 30, x0=n // 2, y0=row - 15, z=zoom), 1024, 0.45)
        assert split.block_tiles == expected


def test_a_dataset_smaller_than_two_blocks_gets_smaller_blocks(caplog):
    with caplog.at_level(logging.WARNING, logger="bd_hot.dataset"):
        split = split_chips(fake_chips(4, 4), 1024, 1.19)  # one window = 8 tiles
    assert split.block_tiles < 8 and split.train and split.val
    assert "smaller than two blocks" in caplog.text


def chebyshev(a, b):
    return max(abs(a.x - b.x), abs(a.y - b.y))


def test_the_buffer_keeps_training_chips_away_from_validation():
    chips = fake_chips(16, 16)
    plain = split_chips(chips, 512, 1.19)  # 4-tile blocks
    buffered = split_chips(chips, 512, 1.19, {"split_buffer_m": 1.0})  # any gap under 1 m: the touching ring
    assert plain.block_tiles == 4 and buffered.val == plain.val and buffered.buffer
    assert set(buffered.train) | set(buffered.buffer) == set(plain.train)
    assert all(chebyshev(chip, v) > 1 for chip in buffered.train for v in buffered.val)
    assert all(any(chebyshev(chip, v) == 1 for v in buffered.val) for chip in buffered.buffer)
    # gaps under a tile and a metre: two rings
    wider = split_chips(chips, 512, 1.19, {"split_buffer_m": T + 1})
    assert wider.train and all(chebyshev(chip, v) > 2 for chip in wider.train for v in wider.val)
    with pytest.raises(ValueError, match="leaves no training chip"):
        split_chips(chips, 512, 1.19, {"split_buffer_m": 20 * T})


def test_a_split_needs_two_chips():
    with pytest.raises(ValueError, match="at least 2 chips"):
        split_chips(fake_chips(1, 1), 128, 1.19)


# ----------------------------------------------------------------------------------------------- cut bridges


def window(width_tiles=2, size=128, x0=0):
    meta = MosaicMeta(
        0, Z, 0, 0, width_tiles, 1, 256, 128, 128 * width_tiles, 128, 0.0, 0.0, 1.0, 0.0, 1.0, ()
    )
    return WindowMeta(meta, x0, 0, size, min(size, meta.width - x0), 128)


CUT = [130, 64, 60, 10, 0]  # x 100..160: 28 px visible in window 0..128, iof 0.47
CLIPPED = [[114, 64, 28, 10, 0]]


def test_a_whole_bridge_is_labelled_as_it_is():
    labels = window_labels(window(), [[50, 64, 20, 40, 0.3]], True)
    np.testing.assert_allclose(labels.boxes, canonical([[50, 64, 20, 40, 0.3]]))
    assert labels.events == {"whole": 1} and not len(labels.grey)


def test_grey_keeps_a_cut_part_longer_than_twice_the_deck_width():
    labels = window_labels(window(), [CUT], True, {"cut_policy": "grey"})
    np.testing.assert_allclose(labels.boxes, CLIPPED, atol=1e-9)
    assert labels.events == {"clipped": 1}


def test_grey_paints_a_short_stub():
    labels = window_labels(window(), [CUT], True, {"cut_policy": "grey", "cut_length_ratio": 4})
    assert not len(labels.boxes) and labels.events == {"stub_greyed": 1}
    np.testing.assert_allclose(labels.grey, [[130, 64, 64, 14, 0]])  # the whole box plus 2 px on each side


def test_grey_keeps_a_mostly_visible_bridge_by_its_iof():
    labels = window_labels(window(), [[120, 64, 30, 20, 0]], True, {"cut_policy": "grey"})  # x 105..135
    assert labels.events == {"clipped": 1}  # 23 px is under 2 x 20 px, but the iof 0.77 is above 0.7


def test_clip_labels_every_cut_part():
    labels = window_labels(window(), [CUT], True, {"cut_policy": "clip", "cut_length_ratio": 4})
    np.testing.assert_allclose(labels.boxes, CLIPPED, atol=1e-9)


def test_clip_greys_a_part_too_small_to_label():
    labels = window_labels(window(), [[157, 64, 60, 10, 0]], True, {"cut_policy": "clip"})  # 1 px visible
    assert not len(labels.boxes) and labels.events == {"stub_greyed": 1}


def test_iof_follows_ultralytics_split_dota():
    dropped = window_labels(window(), [CUT], True, {"cut_policy": "iof"})
    assert not len(dropped.boxes) and not len(dropped.grey) and dropped.events == {"stub_left": 1}
    kept = window_labels(window(), [[119, 64, 38, 10, 0]], True, {"cut_policy": "iof"})  # 28 / 38 = 0.74
    np.testing.assert_allclose(kept.boxes, CLIPPED, atol=1e-9)


@pytest.mark.parametrize("policy", ["grey", "clip", "iof"])
def test_another_splits_bridge_is_greyed_under_every_policy(policy):
    labels = window_labels(window(), [[50, 64, 20, 10, 0], CUT], False, {"cut_policy": policy})
    assert not len(labels.boxes) and len(labels.grey) == 2
    assert labels.events == {"foreign_greyed": 2}


def test_a_cut_label_keeps_the_bridge_angle_and_width():
    angle = math.radians(30)
    labels = window_labels(window(), [[110, 64, 60, 8, angle]], True, {"cut_policy": "clip"})
    box = one(labels.boxes)
    assert box[4] == pytest.approx(angle) and box[3] == pytest.approx(8)
    # the far visible point is where the edge x = 128 meets the box side t = +4: s = (18 + 4 sin 30) / cos 30
    assert box[2] == pytest.approx(30 + 20 / math.cos(angle))


def test_a_missing_tile_cuts_a_bridge_like_a_window_edge():
    wide = window(width_tiles=2, size=256)
    assert window_labels(wide, [CUT], True).events == {"whole": 1}
    np.testing.assert_allclose(window_labels(wide, [CUT], True, present={(0, 0)}).boxes, CLIPPED, atol=1e-9)


def test_boxes_away_from_the_window_are_ignored():
    labels = window_labels(window(x0=128), [[30, 64, 20, 10, 0]], [True])
    assert not len(labels.boxes) and not len(labels.grey) and not labels.events


# ------------------------------------------------------------------------------------------ training windows


def make_chips(tmp_path, cols=4, rows=4):
    folder = tmp_path / "chips"
    folder.mkdir()
    write_grid(folder, cols, rows)
    return folder


def labelled(plan, field):
    """``(split, labels)`` of every window whose ``field`` (``boxes`` or ``grey``) is not empty."""
    return [
        (name, wl)
        for name in ("train", "val")
        for wl in plan.windows(name).labels.values()
        if len(getattr(wl, field))
    ]


def test_a_label_lands_on_the_bridge_in_window_pixels(tmp_path):
    chips = make_chips(tmp_path)
    labels = write_labels(tmp_path, line([at(150, 192), at(230, 192)], **BRIDGE, width="6"))
    plan = plan_training_windows(chips, labels, S, PARAMS)
    assert {p.meta.tile_px for name in ("train", "val") for p in plan.windows(name).plans} == {128}
    name, wl = one(labelled(plan, "boxes"))
    assert in_window(wl, 190, 192) == (62, 64)  # the window is the tile the bridge lies on
    np.testing.assert_allclose(one(wl.boxes), [62, 64, 80, 7 / RES, 0], atol=1e-6)  # 6 m tag + 1 m
    assert plan.owners == (name,) and wl.events == {"whole": 1}


def test_a_bridge_belongs_to_one_split_and_is_greyed_in_the_other(tmp_path):
    chips = make_chips(tmp_path)
    split = split_chips(list_chips(chips), S, 1.19)
    col, row = neighbours(split, "train", "val")
    # from the middle of the training tile to 40 px into the validation tile
    u0, v = col * 128 + 64, row * 128 + 64
    labels = write_labels(tmp_path, line([at(u0, v), at(u0 + 104, v)], **BRIDGE, width="6"))
    plan = plan_training_windows(chips, labels, S, PARAMS)
    assert plan.split == split and plan.owners == ("train",)
    name, kept = one(labelled(plan, "boxes"))
    # the validation tile is missing in the train mosaic, so the bridge is cut there
    assert name == "train" and kept.events == {"clipped": 1}
    assert one(kept.boxes)[2] == pytest.approx(64)
    name, greyed = one(labelled(plan, "grey"))
    assert name == "val" and greyed.events == {"foreign_greyed": 1}
    image = next(image for image, wl in iter_training_windows(plan, "val") if wl is greyed)
    assert (image[64, 0:40] == PAD_VALUE).all()  # the stub is painted
    assert not (image[40] == PAD_VALUE).all()  # the rest of the window is imagery


def test_empty_windows_are_sampled_in_training_only(tmp_path):
    chips = make_chips(tmp_path)
    split = split_chips(list_chips(chips), S, 1.19)
    col, row = neighbours(split, "train", "train")
    u, v = col * 128, row * 128 + 64
    labels = write_labels(tmp_path, line([at(u + 20, v), at(u + 100, v)], **BRIDGE))
    for ratio, empties in ((0, 0), (2, 2), (100, len(split.train) - 1)):
        plan = plan_training_windows(chips, labels, S, {**PARAMS, "empty_window_ratio": ratio})
        assert plan.stats["windows_train_positive"] == 1
        assert len(plan.train) == 1 + empties
        assert len(plan.val) == len(split.val)  # every validation window: one per tile here


def test_a_bridge_cut_by_every_grid_window_gets_a_centred_window(tmp_path):
    chips = make_chips(tmp_path)
    split = split_chips(list_chips(chips), S, 1.19)
    col, row = neighbours(split, "train", "train")
    u, v = (col + 1) * 128, row * 128 + 64  # 80 px across the border of two training tiles
    labels = write_labels(tmp_path, line([at(u - 40, v), at(u + 40, v)], **BRIDGE, width="6"))
    params = {**PARAMS, "empty_window_ratio": 0}
    plan = plan_training_windows(chips, labels, S, params)
    assert plan.stats["windows_train_centred"] == 1 and len(plan.train) == 3  # two cut + one centred
    centred = one([wl for wl in plan.train.labels.values() if wl.events == {"whole": 1}])
    start, _ = in_window(centred, u - 40, v)
    end, _ = in_window(centred, u + 40, v)
    assert 0 <= start and end <= S and centred.window.x0 % 128  # whole, and off the tile grid
    np.testing.assert_allclose(one(centred.boxes)[2:4], [80, 7 / RES], atol=1e-6)
    assert sorted(plan_training_windows(chips, labels, S, params).train.labels) == sorted(plan.train.labels)
    off = plan_training_windows(chips, labels, S, {**params, "bridge_centred_windows": False})
    assert off.stats["windows_train_centred"] == 0 and len(off.train) == 2


def test_training_windows_are_the_serving_windows(tmp_path):
    chips = make_chips(tmp_path, cols=3, rows=3)
    plan = plan_training_windows(chips, write_labels(tmp_path), S, PARAMS)  # no bridge: every window is kept
    cfg = parse_preprocess_params(PARAMS)
    for name in ("train", "val"):
        serving = {
            (meta.mosaic.mosaic_id, meta.x0, meta.y0): image
            for p in plan_mosaics(plan.split.of(name), S, cfg)
            for image, meta in iter_window_images(p)
        }
        written = {
            (wl.window.mosaic.mosaic_id, wl.window.x0, wl.window.y0): image
            for image, wl in iter_training_windows(plan, name)
        }
        assert written.keys() == serving.keys()
        for key, image in written.items():
            np.testing.assert_array_equal(image, serving[key])


def test_the_plan_is_deterministic(tmp_path):
    chips = make_chips(tmp_path)
    labels = write_labels(tmp_path, line([at(150, 192), at(330, 192)], **BRIDGE))
    first = plan_training_windows(chips, labels, S, PARAMS)
    second = plan_training_windows(chips, labels, S, PARAMS)
    assert first.stats == second.stats and first.split == second.split
    assert sorted(first.train.labels) == sorted(second.train.labels)
