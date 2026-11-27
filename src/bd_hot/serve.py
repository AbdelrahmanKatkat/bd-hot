"""``predict_session``: folder of chips -> windows -> ONNX, one window at a time; raw outputs streamed, not decoded.

Inference only (docs/inference.md 5.1-5.2): nothing is thresholded, suppressed or georeferenced here. The pack's
``predict`` passes the iterator to ``postprocess_outputs``, which decodes each window as it arrives and merges in map
space. The library never creates or configures the session (``fair.serve.base.load_session`` owns threads and graph
optimisation); it only calls ``get_inputs``, ``get_outputs``, ``get_modelmeta`` and ``run``, so a stub works too.

Model checks, made at the call before any chip is read (``ValueError`` otherwise). The metadata is the ONNX
``custom_metadata_map``, where Ultralytics writes every value as a string; a missing key skips its check.

- **Input** (``session.get_inputs()``): one float32 input ``[1, 3, S, S]``; batch, height and width may be dynamic.
- **S**: the static height and width; when they are dynamic, the ``imgsz`` metadata. Non-square is refused.
- **Task**: the ``task`` metadata must be ``obb``.
- **Output** (``session.get_outputs()[0]``): the ``nms=None`` layout ``(1, 4 + nc + 1, N)`` with more anchors than
  channels. ``(1, 300, 7)`` (``nms=False`` or ``nms=True``) and ``end2end == "True"`` are refused.
- **Bridge class**: the class named ``bridge`` in the ``names`` metadata, or the only class of a 1-class output; a
  multi-class output with no ``bridge`` is refused. ``names`` must agree with ``nc``.
- **Model GSD**: ``model_gsd_m`` in the metadata (written by ``bd_hot.export``) must be a positive number. It is the
  default of the request's ``model_gsd_m``: a request that sets the key explicitly wins (with a warning when the two
  differ), and without either the ``PreprocessParams`` default applies.

Then ``preprocess_windows`` lists the chips and plans the mosaics, so its guards (``max_windows``, ``max_upscale``,
chip names) raise at the call too. The returned generator renders, runs and yields the windows one by one: windows
lying only on missing tiles are not planned, and windows whose pixels are all padding (114, e.g. fully transparent
chips) are skipped.
"""

import ast
import logging
import math
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bd_hot.mosaic import PAD_VALUE, WindowMeta
from bd_hot.params import PreprocessParams, parse_preprocess_params
from bd_hot.preprocess import preprocess_windows, window_to_tensor

log = logging.getLogger(__name__)

BRIDGE_CLASS_NAME = "bridge"  # the class name the training writes and the DOTAv1 checkpoints use (class 8)
# The pad grey (114) as the tensors hold it, computed by the same division.
_PAD = window_to_tensor(np.full((1, 1, 3), PAD_VALUE, dtype=np.uint8))[0, 0, 0, 0]
_EXPORT_HINT = "export the model with nms=None (Ultralytics' default), whose output0 is (1, 4 + nc + 1, N)"


@dataclass(frozen=True)
class WindowOutput:
    """One window's raw model output and where the window lies."""

    raw: np.ndarray  # output0 of the window, float32 (1, 4 + nc + 1, N): cx, cy, w, h, nc scores, angle
    window: WindowMeta  # the window in its canvas (model space); window.mosaic is the MosaicMeta (map space)
    class_index: int  # the bridge class among the nc scores: 0 for a 1-class model, 8 for DOTAv1


@dataclass(frozen=True)
class ModelInfo:
    """What ``inspect_model`` reads from an ONNX session: tensor names, window size, layout and the bridge channel."""

    input_name: str
    output_name: str
    size: int  # S
    channels: int  # 4 + nc + 1
    class_index: int
    model_gsd_m: float | None = None  # the training GSD from the metadata, when the export wrote it


def _static(dim: Any) -> int | None:
    """A static ONNX dimension as an int; ``None`` for a dynamic one (a name or ``None``)."""
    if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool) and dim > 0:
        return int(dim)
    return None


def _literal(meta: Mapping[str, str], key: str) -> Any:
    try:
        return ast.literal_eval(meta[key])
    except (ValueError, SyntaxError, TypeError) as exc:
        raise ValueError(f"the ONNX metadata {key!r} cannot be read: {meta[key]!r}") from exc


def _imgsz(meta: Mapping[str, str]) -> tuple[int, int] | None:
    if "imgsz" not in meta:
        return None
    value = _literal(meta, "imgsz")
    sizes = [value] if isinstance(value, int) else list(value) if isinstance(value, (list, tuple)) else []
    if len(sizes) == 1:
        sizes *= 2
    if len(sizes) != 2 or not all(_static(v) for v in sizes):
        raise ValueError(
            f"the ONNX metadata 'imgsz' must be a size or [height, width]; got {meta['imgsz']!r}"
        )
    return sizes[0], sizes[1]


def _names(meta: Mapping[str, str]) -> dict[int, str] | None:
    if "names" not in meta:
        return None
    value = _literal(meta, "names")
    names = dict(enumerate(value)) if isinstance(value, (list, tuple)) else value
    if (
        not isinstance(names, dict)
        or not all(isinstance(k, int) for k in names)
        or sorted(names) != list(range(len(names)))
    ):
        raise ValueError(
            f"the ONNX metadata 'names' must map classes 0..nc-1 to names; got {meta['names']!r}"
        )
    return {int(k): str(v) for k, v in names.items()}


def _model_gsd(meta: Mapping[str, str]) -> float | None:
    if "model_gsd_m" not in meta:
        return None
    try:
        value = float(meta["model_gsd_m"])
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"the ONNX metadata 'model_gsd_m' must be a positive number of metres; got {meta['model_gsd_m']!r}"
        )
    return value


def _window_size(inp: Any, meta: Mapping[str, str]) -> int:
    shape = list(inp.shape)
    if len(shape) != 4:
        raise ValueError(f"the model input {inp.name!r} must be [batch, 3, S, S]; got {shape}")
    batch, channels, height, width = (_static(dim) for dim in shape)
    if batch not in (None, 1):
        raise ValueError(
            f"the model input {inp.name!r} has a fixed batch of {batch}; bd-hot runs one window at a time: export "
            "with batch=1 or dynamic=True"
        )
    if channels not in (None, 3):
        raise ValueError(
            f"the model input {inp.name!r} has {channels} channels; bd-hot feeds RGB (3 channels)"
        )
    if height is None or width is None:
        imgsz = _imgsz(meta)
        if imgsz is None:
            raise ValueError(
                f"the model input {inp.name!r} {shape} has a dynamic size and the ONNX has no 'imgsz' metadata, so "
                "the window size S is unknown; export with Ultralytics (it writes imgsz) or with a static size"
            )
        height, width = height or imgsz[0], width or imgsz[1]
    if height != width:
        raise ValueError(f"the model input must be square (S x S); got {height} x {width} px")
    return height


def inspect_model(session: Any) -> ModelInfo:
    """Check that ``session`` is a bd-hot OBB model (``nms=None`` layout, a ``bridge`` class) and describe it.

    Raises ``ValueError`` with the reason when it is not; nothing is run.
    """
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"the model must have one input (the image batch); got {[i.name for i in inputs]}")
    inp = inputs[0]
    dtype = getattr(inp, "type", None)
    if dtype is not None and dtype != "tensor(float)":
        raise ValueError(f"the model input {inp.name!r} is {dtype}; bd-hot feeds float32 (tensor(float))")
    meta = dict(getattr(session.get_modelmeta(), "custom_metadata_map", None) or {})

    task = meta.get("task")
    if task is not None and task != "obb":
        raise ValueError(f"the model's task is {task!r}; bd-hot needs an oriented-box model (task 'obb')")
    size = _window_size(inp, meta)

    outputs = session.get_outputs()
    if not outputs:
        raise ValueError("the model has no output")
    out = outputs[0]
    shape = list(out.shape)
    if meta.get("end2end") == "True":
        raise ValueError(
            f"the model was exported end-to-end (nms=False; output0 {shape}, rows of 7 values); {_EXPORT_HINT}"
        )
    if len(shape) != 3:
        raise ValueError(f"the model output {out.name!r} has shape {shape}; {_EXPORT_HINT}")
    batch, channels, anchors = (_static(dim) for dim in shape)
    if batch not in (None, 1) or (channels is not None and channels < 6):
        raise ValueError(f"the model output {out.name!r} has shape {shape}; {_EXPORT_HINT}")
    if channels is not None and anchors is not None and anchors <= channels:
        hint = " (rows of 7 values come from an nms=False or nms=True export)" if anchors == 7 else ""
        raise ValueError(f"the model output {out.name!r} has shape {shape}{hint}; {_EXPORT_HINT}")

    names = _names(meta)
    if channels is None:
        if names is None:
            raise ValueError(
                f"the model output {out.name!r} {shape} has a dynamic channel axis and the ONNX has no 'names' "
                "metadata, so the number of classes is unknown"
            )
        channels = len(names) + 5
    nc = channels - 5
    if names is not None and len(names) != nc:
        raise ValueError(
            f"the ONNX metadata 'names' lists {len(names)} classes but the output {shape} has {nc} (4 + nc + 1 = "
            f"{channels} channels)"
        )
    bridge = [i for i, name in (names or {}).items() if name == BRIDGE_CLASS_NAME]
    if bridge:
        class_index = bridge[0]
    elif nc == 1:
        class_index = 0
        if names is not None:
            log.warning(
                "the model's only class is named %r, not %r; it is read as bridge",
                names[0],
                BRIDGE_CLASS_NAME,
            )
    else:
        listed = f"names {names}" if names is not None else "no 'names' metadata"
        raise ValueError(
            f"the output has {nc} classes and none is named {BRIDGE_CLASS_NAME!r} ({listed}); bd-hot needs the "
            "bridge class"
        )
    model = ModelInfo(inp.name, out.name, size, channels, class_index, _model_gsd(meta))
    log.debug(
        "model: input %r, S %d; output %r, %d class(es), bridge class %d; model_gsd_m %s",
        inp.name,
        size,
        out.name,
        nc,
        class_index,
        model.model_gsd_m,
    )
    return model


def with_model_gsd(
    params: Mapping[str, Any] | PreprocessParams | None, model_gsd_m: float | None
) -> Mapping[str, Any] | PreprocessParams | None:
    """The request's preprocessing keys, with the model's ``model_gsd_m`` when the request does not set it."""
    if model_gsd_m is None:
        return params
    if isinstance(params, PreprocessParams):
        requested = params.model_gsd_m
    elif (params or {}).get("model_gsd_m") is not None:
        requested = parse_preprocess_params(params).model_gsd_m  # parsed as preprocess_windows will
    else:
        return {**(params or {}), "model_gsd_m": model_gsd_m}
    if requested != model_gsd_m:
        log.warning(
            "the request sets model_gsd_m %g but the model was trained at %g (ONNX metadata); %g is used",
            requested,
            model_gsd_m,
            requested,
        )
    return params


def _only_padding(tensor: np.ndarray, window: WindowMeta) -> bool:
    """True when every canvas pixel of the window is the pad grey (missing or fully transparent chips)."""
    return bool((tensor[..., : window.valid_h, : window.valid_w] == _PAD).all())


def _run(
    session: Any, model: ModelInfo, windows: Iterator[tuple[np.ndarray, WindowMeta]], started: float
) -> Iterator[WindowOutput]:
    ran = skipped = 0
    model_s = 0.0
    try:
        for tensor, window in windows:
            if _only_padding(tensor, window):
                skipped += 1
                log.debug(
                    "mosaic %d window (%d, %d): only padding, skipped",
                    window.mosaic.mosaic_id,
                    window.x0,
                    window.y0,
                )
                continue
            start = time.perf_counter()
            raw = session.run([model.output_name], {model.input_name: tensor})[0]
            seconds = time.perf_counter() - start
            raw = np.asarray(raw, dtype=np.float32)
            if raw.ndim != 3 or raw.shape[:2] != (1, model.channels) or raw.shape[2] <= model.channels:
                raise ValueError(
                    f"the model returned {raw.shape} for one window, expected (1, {model.channels}, N); {_EXPORT_HINT}"
                )
            ran += 1
            model_s += seconds
            log.debug(
                "mosaic %d window (%d, %d): %.3f s", window.mosaic.mosaic_id, window.x0, window.y0, seconds
            )
            yield WindowOutput(raw, window, model.class_index)
    finally:
        log.info(
            "predict_session: %d window(s) run, %d skipped (only padding), %.2f s in the model, %.2f s since the call",
            ran,
            skipped,
            model_s,
            time.perf_counter() - started,
        )


def predict_session(
    session: Any,
    input_images: str | Path,
    params: Mapping[str, Any] | PreprocessParams | None = None,
) -> Iterator[WindowOutput]:
    """Run the model on every window of a folder of ``OAM-x-y-z`` chips; yield one ``WindowOutput`` per window.

    Args:
        session: an ``onnxruntime.InferenceSession`` as fAIr builds it, or any object with ``get_inputs``,
            ``get_outputs``, ``get_modelmeta`` and ``run``. It is used as given.
        input_images: the chips folder of the ``image`` input (the pack passes ``input_images["image"]`` resolved with
            ``fair.utils.data.resolve_directory``).
        params: ``inference.*`` keys without the prefix; ``None`` and ``{}`` give the defaults. Only the preprocessing
            keys are read here (``model_gsd_m``, ``window_overlap_px``, ``max_upscale``, ``max_windows``,
            ``max_mosaic_px``); the others are for ``postprocess_outputs`` and are ignored. Without ``model_gsd_m``
            (missing or ``None``) the model's ``model_gsd_m`` metadata is used, else the default.

    The model is checked and the request planned now: a wrong model (see the module docstring), a missing or empty
    folder, a badly named chip or a request over ``max_windows`` raises here, before any pixel is read. The windows are
    then rendered and run one at a time as the iterator is consumed, so memory does not grow with the request; a model
    that returns another shape than it declares raises during the iteration.
    """
    if isinstance(input_images, Mapping):
        raise TypeError(
            "input_images is the chips folder; pass input_images['image'] (fAIr's dict maps input names to folders)"
        )
    started = time.perf_counter()
    model = inspect_model(session)
    windows = preprocess_windows(input_images, model.size, with_model_gsd(params, model.model_gsd_m))
    return _run(session, model, windows, started)
