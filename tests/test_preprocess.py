"""Window -> tensor contract and the streamed preprocessing entry point (offline)."""

import types

import numpy as np
import pytest
from chip_fixtures import write_grid

from bd_hot.chips import list_chips
from bd_hot.mosaic import PAD_VALUE, iter_window_images, plan_mosaics
from bd_hot.params import PreprocessParams
from bd_hot.preprocess import preprocess_windows, window_to_tensor


def test_tensor_is_rgb_nchw_float32_divided_by_255():
    window = np.zeros((64, 64, 3), np.uint8)
    window[..., 0] = 255  # pure red
    window[32:, :, :] = PAD_VALUE
    before = window.copy()
    tensor = window_to_tensor(window)
    assert tensor.shape == (1, 3, 64, 64) and tensor.dtype == np.float32 and tensor.flags.c_contiguous
    assert (tensor[0, 0, :32] == 1.0).all() and (tensor[0, 1:, :32] == 0.0).all()
    np.testing.assert_allclose(tensor[0, :, 32:], PAD_VALUE / 255.0, rtol=1e-7)
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    np.testing.assert_array_equal(window, before)  # the window is not modified


@pytest.mark.parametrize(
    "window",
    [np.zeros((64, 64), np.uint8), np.zeros((64, 64, 4), np.uint8), np.zeros((64, 32, 3), np.uint8)],
    ids=["grey", "rgba", "not square"],
)
def test_tensor_refuses_anything_but_a_square_rgb_window(window):
    with pytest.raises(ValueError, match="RGB window"):
        window_to_tensor(window)


def test_tensor_refuses_non_uint8_windows():
    with pytest.raises(ValueError, match="uint8"):
        window_to_tensor(np.zeros((64, 64, 3), np.float32))


def test_preprocess_windows_streams_one_tensor_per_planned_window(tmp_path):
    write_grid(tmp_path, 4, 3, skip={(0, 2)})
    cfg = PreprocessParams(model_gsd_m=1.2, window_overlap_px=40)
    stream = preprocess_windows(tmp_path, 128, {"model_gsd_m": 1.2, "window_overlap_px": 40})
    assert isinstance(stream, types.GeneratorType)
    out = list(stream)
    plans = plan_mosaics(list_chips(tmp_path), 128, cfg)
    expected = [
        (image, meta) for plan in plans for image, meta in iter_window_images(plan, cfg.max_mosaic_px)
    ]
    assert len(out) == len(expected) == sum(len(p.windows) for p in plans) > 1
    for (tensor, meta), (image, expected_meta) in zip(out, expected, strict=True):
        assert meta == expected_meta
        assert tensor.shape == (1, 3, 128, 128) and tensor.dtype == np.float32
        np.testing.assert_array_equal(tensor, window_to_tensor(image))


def test_preprocess_windows_takes_none_or_a_dataclass(tmp_path):
    write_grid(tmp_path, 2, 2)
    # Defaults (0.45 m): zoom-18 chips are enlarged 1.33x; the CI smoke-test keys are ignored here.
    metas = [m for _, m in preprocess_windows(tmp_path, 256, None)]
    assert metas and metas[0].mosaic.tile_px == 340
    smoke = {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1}
    assert [m for _, m in preprocess_windows(tmp_path, 256, smoke)] == metas
    assert [m for _, m in preprocess_windows(tmp_path, 256, PreprocessParams())] == metas


def test_a_refused_request_raises_at_the_call_before_any_window(tmp_path):
    write_grid(tmp_path, 4, 3)
    with pytest.raises(ValueError, match="max_windows"):
        preprocess_windows(tmp_path, 128, {"model_gsd_m": 1.2, "max_windows": 2})
    with pytest.raises(FileNotFoundError):
        preprocess_windows(tmp_path / "empty", 128)
