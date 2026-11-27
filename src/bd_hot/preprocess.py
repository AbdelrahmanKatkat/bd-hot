"""Window -> model input tensor, and the preprocessing entry point: chips folder -> stream of ``(tensor, WindowMeta)``.

The exported graph does not normalise: its first node is a convolution on ``images``. Ultralytics feeds RGB divided by
255, NCHW float32, with no mean or std (``engine/predictor.py:197-202``), so that is all this module does. No resize
happens here: the mosaic is already at the model GSD and the window is already ``S x S`` (docs/preprocessing.md 6).
"""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from bd_hot.chips import list_chips
from bd_hot.mosaic import MosaicPlan, WindowMeta, iter_window_images, plan_mosaics
from bd_hot.params import PreprocessParams, parse_preprocess_params


def window_to_tensor(window: np.ndarray) -> np.ndarray:
    """``uint8 (S, S, 3)`` RGB window -> ``float32 (1, 3, S, S)`` in [0, 1], C-contiguous (batch of one)."""
    if window.ndim != 3 or window.shape[2] != 3 or window.shape[0] != window.shape[1]:
        raise ValueError(f"expected a square S x S x 3 RGB window, got shape {window.shape}")
    if window.dtype != np.uint8:
        raise ValueError(f"expected a uint8 window, got {window.dtype}")
    tensor = np.ascontiguousarray(window.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor


def _stream(plans: list[MosaicPlan], max_block_px: int) -> Iterator[tuple[np.ndarray, WindowMeta]]:
    for plan in plans:
        for window, meta in iter_window_images(plan, max_block_px):
            yield window_to_tensor(window), meta


def preprocess_windows(
    input_images: str | Path,
    window_size: int,
    params: Mapping[str, Any] | PreprocessParams | None = None,
) -> Iterator[tuple[np.ndarray, WindowMeta]]:
    """Folder of ``OAM-x-y-z`` chips -> one ``(batch_tensor (1, 3, S, S), WindowMeta)`` per window, streamed.

    ``window_size`` is ``S``, read by the caller from the ONNX input. The chips are listed and the mosaics planned now,
    so a refused request (``max_windows``, ``max_upscale``, bad names) raises here, before any pixel is read; the windows
    are then rendered and yielded one at a time.
    """
    cfg = params if isinstance(params, PreprocessParams) else parse_preprocess_params(params)
    plans = plan_mosaics(list_chips(input_images), window_size, cfg)
    return _stream(plans, cfg.max_mosaic_px)
