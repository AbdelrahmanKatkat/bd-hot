"""Listing and reading chips with Pillow: JPEG named .tif, GeoTIFF, explicit RGB conversions, 8-bit only (offline)."""

import numpy as np
import pytest
from chip_fixtures import pattern, write_chip, write_png16_rgb, write_sidecar
from PIL import Image

from bd_hot.chips import Chip, list_chips, read_chip


def test_list_chips_parses_names_and_skips_sidecars(tmp_path):
    a = write_chip(tmp_path, 10, 20, 18)
    write_sidecar(a, 10, 20, 18)
    Image.fromarray(pattern(11, 20)).save(tmp_path / "OAM-11-20-18.PNG")
    (tmp_path / "labels.geojson").write_text("{}", encoding="utf-8")
    chips = list_chips(tmp_path)
    assert [(c.x, c.y, c.zoom) for c in chips] == [(10, 20, 18), (11, 20, 18)]
    assert chips[0] == Chip(a, 10, 20, 18)


def test_list_chips_refuses_an_empty_folder_bad_names_and_duplicates(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_chips(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        list_chips(tmp_path)
    write_chip(tmp_path, 1, 2, 3)
    Image.fromarray(pattern(0, 0)).save(tmp_path / "photo.jpg")
    with pytest.raises(ValueError, match="photo.jpg"):
        list_chips(tmp_path)
    (tmp_path / "photo.jpg").unlink()
    Image.fromarray(pattern(1, 2)).save(tmp_path / "OAM-1-2-3.png")
    with pytest.raises(ValueError, match="two chips"):
        list_chips(tmp_path)


def test_a_jpeg_named_tif_reads_as_rgb_like_pillow_decodes_it(tmp_path):
    path = write_chip(tmp_path, 1, 2, 3)
    rgb, valid = read_chip(path)
    assert rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3) and valid is None
    with Image.open(path) as image:
        assert image.format == "JPEG"
        np.testing.assert_array_equal(rgb, np.asarray(image))
    assert np.abs(rgb.astype(int) - pattern(1, 2).astype(int)).mean() < 3  # JPEG at quality 95


def test_a_real_rgb_tiff_reads_exactly(tmp_path):
    source = pattern(3, 4)
    Image.fromarray(source).save(tmp_path / "OAM-3-4-5.tif", format="TIFF", compression="tiff_deflate")
    rgb, valid = read_chip(tmp_path / "OAM-3-4-5.tif")
    np.testing.assert_array_equal(rgb, source)
    assert valid is None


def test_rgba_alpha_becomes_the_validity_mask(tmp_path):
    source = pattern(1, 1)
    alpha = np.full(source.shape[:2], 255, np.uint8)
    alpha[:, :100] = 0
    Image.fromarray(np.dstack([source, alpha])).save(tmp_path / "OAM-1-1-5.png")
    rgb, valid = read_chip(tmp_path / "OAM-1-1-5.png")
    np.testing.assert_array_equal(rgb, source)
    assert valid.shape == (256, 256) and not valid[:, :100].any() and valid[:, 100:].all()
    alpha[:] = 255  # an opaque alpha band gives no mask
    Image.fromarray(np.dstack([source, alpha])).save(tmp_path / "OAM-1-1-5.png")
    assert read_chip(tmp_path / "OAM-1-1-5.png")[1] is None


def test_palette_images_give_their_colours_and_a_transparent_index_gives_a_mask(tmp_path):
    palette = Image.fromarray(pattern(2, 2)).convert("P", palette=Image.Palette.ADAPTIVE)
    palette.save(tmp_path / "OAM-2-2-5.png")
    rgb, valid = read_chip(tmp_path / "OAM-2-2-5.png")
    np.testing.assert_array_equal(rgb, np.asarray(palette.convert("RGB")))
    assert valid is None
    index = np.asarray(palette)[0, 0]
    palette.save(tmp_path / "OAM-2-2-5.png", transparency=int(index))
    rgb, valid = read_chip(tmp_path / "OAM-2-2-5.png")
    np.testing.assert_array_equal(valid, np.asarray(palette) != index)


def test_greyscale_is_copied_to_r_g_and_b(tmp_path):
    grey = pattern(5, 5)[..., 0]
    Image.fromarray(grey).save(tmp_path / "OAM-5-5-5.png")
    rgb, valid = read_chip(tmp_path / "OAM-5-5-5.png")
    assert valid is None
    for band in range(3):
        np.testing.assert_array_equal(rgb[..., band], grey)
    alpha = np.where(np.arange(256)[None, :] < 50, 0, 255).astype(np.uint8).repeat(256, 0)
    Image.fromarray(np.dstack([grey, alpha])).save(tmp_path / "OAM-5-5-5.png")
    rgb, valid = read_chip(tmp_path / "OAM-5-5-5.png")
    np.testing.assert_array_equal(rgb[..., 2], grey)
    assert not valid[:, :50].any() and valid[:, 50:].all()


def test_more_than_8_bits_is_refused_never_cast(tmp_path):
    # Pillow opens a 16-bit RGB PNG as 8-bit RGB (high byte only); the reader must refuse it.
    path = write_png16_rgb(tmp_path / "OAM-1-1-5.png", pattern(1, 1).astype(np.uint16) * 257)
    with Image.open(path) as image:
        assert image.mode == "RGB"
    with pytest.raises(ValueError, match="8 bits"):
        read_chip(path)
    Image.fromarray(np.full((8, 8), 40000, np.uint16)).save(tmp_path / "OAM-2-1-5.png")  # 16-bit grey
    with pytest.raises(ValueError, match="mode"):
        read_chip(tmp_path / "OAM-2-1-5.png")
    Image.fromarray(np.zeros((8, 8), np.float32)).save(tmp_path / "OAM-3-1-5.tif")  # float TIFF
    with pytest.raises(ValueError, match="mode"):
        read_chip(tmp_path / "OAM-3-1-5.tif")


def test_other_colour_models_and_non_images_are_refused(tmp_path):
    Image.fromarray(pattern(1, 1)).convert("CMYK").save(tmp_path / "OAM-1-1-5.jpg")
    with pytest.raises(ValueError, match="CMYK"):
        read_chip(tmp_path / "OAM-1-1-5.jpg")
    (tmp_path / "OAM-2-1-5.tif").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="cannot read"):
        read_chip(tmp_path / "OAM-2-1-5.tif")
    with pytest.raises(FileNotFoundError):
        read_chip(tmp_path / "OAM-3-1-5.tif")
