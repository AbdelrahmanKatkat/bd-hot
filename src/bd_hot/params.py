"""Parameters of bd-hot: dataclasses and ``dict -> dataclass`` parsers.

Inference keys (``PreprocessParams``, ``DecodeParams``, ``MergeParams``), the training-data keys (``DatasetParams``:
split, labels -> boxes, cut bridges, window sampling) and the fine-tuning keys (``TrainParams``: optimiser, epochs, batch,
freezing, augmentation, device). Training reads ``model_gsd_m`` and the other preprocessing keys through
``PreprocessParams`` too: one key for training and serving.

Parsers tolerate ``None`` and missing keys and apply the defaults below. For each value the first present, non-``None``
key wins: the canonical name, then its aliases. Unknown keys are ignored: fAIr's CI smoke test sends
``min_class_value``, which bd-hot does not use (docs/inference.md 5.5). Every user-facing inference key here is declared
in the pack's STAC as ``inference.<key>`` and read by the code; the training keys the pack exposes are declared as
``training.<key>`` (fAIr strips the prefix before the parser sees them).

Not parameters (fixed by training or the export): the window size ``S`` (read from the ONNX input), the pad value 114,
the resamplers (Pillow ``BOX`` to shrink, Pillow ``BICUBIC`` to enlarge), RGB ``/255`` without mean or std.

Defaults marked PROVISIONAL are not measured: they hold until the experiment named next to them (docs/research.md 0.5)
or the platform's real limits (D8 for training, D11 for serving) replace them.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PreprocessParams:
    """Chips -> mosaics at the model GSD -> windows (docs/preprocessing.md 9). Training and serving share them."""

    # PROVISIONAL: E3/E4 choose among 0.3, 0.45 and 0.6 (docs/preprocessing.md 9, Q2); 0.45 is the middle candidate,
    # the one the window budget of docs/preprocessing.md 5.3-5.4 is worked out for. Safe range 0.15-1.2 [P].
    model_gsd_m: float = 0.45
    # None means S // 4: the start values of docs/preprocessing.md 9 (256 at S = 1024, 160 at S = 640) [P]; E1/E6 set
    # the real overlap from bridge lengths. Checked against S (0 <= O <= S/2) when the mosaics are planned.
    window_overlap_px: int | None = None
    # [P] docs/preprocessing.md 4.4: refuse zooms more than 2x coarser than the model GSD (z18 still works for
    # model_gsd_m >= 0.3 at every latitude below 60 degrees).
    max_upscale: float = 2.0
    # PROVISIONAL (D11, Q4 of docs/preprocessing.md): the Knative request timeout is 300 s and one 1024 px window of an
    # s model takes about 0.24 s on 2 threads (docs/inference.md 1.2, 4.2), so about 1,250 windows of model time
    # alone; rounded down for chip decoding and a slower pod CPU. A batch pack may raise it.
    max_windows: int = 1000
    # PROVISIONAL (D11): pixels rendered at once (uint8 RGB, 3 bytes each); larger mosaics are rendered block by block.
    # 8192 x 8192 px = 201 MB, against the 2 GiB default batch pod with about 0.5 GB for the 1024 px s model process
    # (docs/inference.md 1.4, 4.2), leaving room for Pillow's temporaries.
    max_mosaic_px: int = 8192 * 8192


@dataclass(frozen=True)
class DecodeParams:
    """Thresholds applied in numpy to each window's raw output (docs/postprocessing.md 6.2)."""

    # PROVISIONAL until the E4 confidence sweep: Ultralytics' predict default (engine/model.py:543) [V].
    confidence_threshold: float = 0.25
    # Ultralytics' NMS IoU for predict, val and export (cfg/default.yaml:56) [V]; E4 sweeps it.
    nms_threshold: float = 0.7


@dataclass(frozen=True)
class MergeParams:
    """Map-space joining of bridge pieces across windows (docs/postprocessing.md 3.4-3.5, 6.2)."""

    # Measured on synthetic scenes (docs/postprocessing.md 3.5) [M]; E6 confirms them on real predictions.
    merge_angle_deg: float = 12.0
    merge_offset_m: float = 4.0
    merge_gap_m: float = 15.0
    merge_requires_edge: bool = True
    # E1 [M]: drop predicted boxes whose long side is under 4 m (13 px at 0.3 m). 23.5 % of the pilot's OSM bridge ways
    # are shorter (planks, drain crossings; E2 found most of them show no deck), so they are not reported by design.
    min_length_m: float = 4.0


@dataclass(frozen=True)
class InferenceParams:
    preprocess: PreprocessParams
    decode: DecodeParams
    merge: MergeParams


CUT_POLICIES = ("grey", "clip", "iof")


@dataclass(frozen=True)
class DatasetParams:
    """Training data (docs/preprocessing.md 8-9): split, bridge labels -> boxes, cut bridges, window sampling.

    The window size ``S`` and the preprocessing keys (``PreprocessParams``) are shared with serving and are not repeated
    here. The split block side is not a parameter: it is derived from one window, ``S * model_gsd_m`` (8.4).
    """

    # [V] the fAIr split keys and their usual values (research.md 2; spd-hot SplitParams).
    val_ratio: float = 0.2
    split_seed: int = 42
    # PROVISIONAL [?] E4: no document gives a size. Training chips within this many ground metres of a validation chip are
    # left out of both splits. Off by default; bridges are always split whole (each belongs to the split under its centre
    # and its part on the other side is greyed), docs/preprocessing.md 8.4.
    split_buffer_m: float = 0.0
    # PROVISIONAL [?] E4 B1 (docs/augmentation.md 6.2 proposes `clip_or_grey`, named `grey` here, docs/preprocessing.md 9):
    # `grey` labels a cut part that is long enough and paints the others 114; `clip` labels every cut part of at least
    # 2 x 2 px; `iof` is Ultralytics' split_dota reference (keep at `cut_iof_thr`, leave the rest visible, unlabelled).
    cut_policy: str = "grey"
    # [V] Ultralytics split_dota iof_thr (data/split_dota.py:156); used by `grey` and `iof`.
    cut_iof_thr: float = 0.7
    # PROVISIONAL [P] E4 B2 (docs/augmentation.md 4.7): `grey` also keeps a cut part whose visible length is at least this
    # many deck widths, so long bridges are not greyed for a small visible share and the label's long side stays on the
    # bridge axis (shorter stubs turn 90 degrees, [M] augmentation.md 3.2).
    cut_length_ratio: float = 2.0
    # PROVISIONAL [P] E4 B3 (docs/augmentation.md 4.7, 6.2 proposes true): one extra training window centred, at a random
    # offset, on each bridge that no grid window shows whole although it fits in one.
    bridge_centred_windows: bool = True
    # PROVISIONAL [?] E4 B4: training windows without a labelled bridge kept per window with one (docs/preprocessing.md
    # 9, datasets.md 6.2). 1/3 makes a quarter of the windows empty, the round-1 setting of docs/augmentation.md 7.3.
    # Validation keeps every window (the natural ratio).
    empty_window_ratio: float = 1 / 3
    # Deck width in ground metres of a bridge way with no usable tag and no class in dataset.DECK_WIDTH_BY_CLASS_M
    # (railways, unknown classes): E1's pooled road median is 10.1 m; rail has too few measured decks (n 3).
    default_width_m: float = 10.0


# The optimisers Ultralytics builds (engine/trainer.py:1180), canonical spelling; `auto` is refused (it ignores lr0).
OPTIMIZERS = ("SGD", "MuSGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSprop")


@dataclass(frozen=True)
class TrainParams:
    """Ultralytics fine-tuning (docs/models.md 4, docs/augmentation.md 6). Every value is passed to ``YOLO.train``.

    The fAIr pack declares ``epochs``, ``batch_size``, ``learning_rate`` (compulsory), ``freeze_encoder``, ``degrees`` and
    ``mosaic`` as ``training.*`` keys (docs/augmentation.md 6.3); the other keys are library defaults for experiments
    (E4), parseable but not declared in the STAC.
    """

    # PROVISIONAL (D8: the real GPU memory and time limits are not known): spd-hot's values (docs/research.md 12). No
    # upper bound is checked here; the pack's STAC caps come from D8.
    epochs: int = 10
    batch_size: int = 16
    # PROVISIONAL until the E4 sweep 1e-4 / 1e-3 / 1e-2 (docs/research.md 0.2): its middle value, Ultralytics' own value
    # for Adam/AdamW (cfg/default.yaml:94). spd-hot's 0.01 is high for fine-tuning.
    learning_rate: float = 1e-3
    # Explicit, so lr0 is used: `auto` picks its own optimiser and learning rate (engine/trainer.py:1182-1190).
    optimizer: str = "AdamW"
    # spd-hot: epochs without a better validation fitness before stopping (0 never stops early).
    patience: int = 3
    cos_lr: bool = True  # spd-hot: cosine learning-rate schedule
    # The whole backbone (BatchNorm statistics included) stays frozen: the forgetting lesson of td-hot (docs/models.md
    # 4.2). Its length is read from the checkpoint's YAML: 11 layers (0-10) for YOLO11 and YOLO26, 10 for YOLOv8.
    freeze_encoder: bool = True
    # E4 partial unfreezing (docs/models.md 4.2: 11 / 10 / 7 / 0): freeze exactly this many leading layers; when set it
    # replaces `freeze_encoder`. Not a STAC key.
    freeze_layers: int | None = None
    # docs/augmentation.md 6.1, arm A3 (the proposed start of E4); `degrees` and `mosaic` are the user-facing keys.
    degrees: float = 180.0  # PROVISIONAL [P] E4 (0 or 180): aerial images have no up
    mosaic: float = 0.0  # PROVISIONAL [P] E4 (0, 0.5, 1): mosaic cuts long bridges
    close_mosaic: int = 0  # last epochs without mosaic; 0 keeps a non-zero mosaic on for the whole run
    flipud: float = 0.5
    fliplr: float = 0.5
    scale: float = 0.1  # PROVISIONAL [P] E4 (0 or 0.1): the GSD is fixed by the mosaic resampling
    translate: float = 0.1
    # Ultralytics' colour jitter (cfg/default.yaml:115-117); E4 round 3 turns it off for arm C1.
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    seed: int = 0  # Ultralytics' default (cfg/default.yaml:29); E4 runs at least two seeds per arm
    # A visible CUDA GPU, else the CPU with a warning; "cpu", "cuda" or a GPU index ("0", "0,1").
    device: str = "auto"


def _get(mapping: Mapping[str, Any], keys: tuple[str, ...], default: Any) -> Any:
    """First present non-None key wins (canonical key first, then aliases)."""
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return default


def _as_int(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name}: a bool is not a valid integer")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{name} must be a whole number, got {value}")
        return int(value)
    return int(value)


def _as_float(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name}: a bool is not a valid number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return number


def _as_bool(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"1", "true", "yes", "y", "on"}:
            return True
        if raw in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


def _unit(name: str, value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


def _non_negative(name: str, value: float) -> float:
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def parse_preprocess_params(params: Mapping[str, Any] | None) -> PreprocessParams:
    given = params or {}
    default = PreprocessParams()
    model_gsd_m = _as_float("model_gsd_m", _get(given, ("model_gsd_m",), default.model_gsd_m))
    if model_gsd_m <= 0:
        raise ValueError(f"model_gsd_m must be > 0 metres, got {model_gsd_m}")
    overlap = _get(given, ("window_overlap_px",), default.window_overlap_px)
    if overlap is not None:
        overlap = _as_int("window_overlap_px", overlap)
        if overlap < 0:
            raise ValueError(f"window_overlap_px must be >= 0, got {overlap}")
    max_upscale = _as_float("max_upscale", _get(given, ("max_upscale",), default.max_upscale))
    if max_upscale < 1:
        raise ValueError(f"max_upscale must be >= 1, got {max_upscale}")
    max_windows = _as_int("max_windows", _get(given, ("max_windows",), default.max_windows))
    if max_windows < 1:
        raise ValueError(f"max_windows must be >= 1, got {max_windows}")
    max_mosaic_px = _as_int("max_mosaic_px", _get(given, ("max_mosaic_px",), default.max_mosaic_px))
    if max_mosaic_px < 1:
        raise ValueError(f"max_mosaic_px must be >= 1, got {max_mosaic_px}")
    return PreprocessParams(
        model_gsd_m=model_gsd_m,
        window_overlap_px=overlap,
        max_upscale=max_upscale,
        max_windows=max_windows,
        max_mosaic_px=max_mosaic_px,
    )


def parse_decode_params(params: Mapping[str, Any] | None) -> DecodeParams:
    """``confidence_threshold`` (alias ``score_thresh``); ``nms_threshold`` (aliases ``iou_threshold``, ``nms_thresh``)."""
    given = params or {}
    default = DecodeParams()
    confidence = _as_float(
        "confidence_threshold",
        _get(given, ("confidence_threshold", "score_thresh"), default.confidence_threshold),
    )
    nms = _as_float(
        "nms_threshold", _get(given, ("nms_threshold", "iou_threshold", "nms_thresh"), default.nms_threshold)
    )
    return DecodeParams(
        confidence_threshold=_unit("confidence_threshold", confidence),
        nms_threshold=_unit("nms_threshold", nms),
    )


def parse_merge_params(params: Mapping[str, Any] | None) -> MergeParams:
    given = params or {}
    default = MergeParams()
    angle = _as_float("merge_angle_deg", _get(given, ("merge_angle_deg",), default.merge_angle_deg))
    if not 0 < angle < 90:
        raise ValueError(f"merge_angle_deg must be in (0, 90) degrees, got {angle}")
    return MergeParams(
        merge_angle_deg=angle,
        merge_offset_m=_non_negative(
            "merge_offset_m",
            _as_float("merge_offset_m", _get(given, ("merge_offset_m",), default.merge_offset_m)),
        ),
        merge_gap_m=_non_negative(
            "merge_gap_m", _as_float("merge_gap_m", _get(given, ("merge_gap_m",), default.merge_gap_m))
        ),
        merge_requires_edge=_as_bool(
            "merge_requires_edge", _get(given, ("merge_requires_edge",), default.merge_requires_edge)
        ),
        min_length_m=_non_negative(
            "min_length_m", _as_float("min_length_m", _get(given, ("min_length_m",), default.min_length_m))
        ),
    )


def parse_inference_params(params: Mapping[str, Any] | None) -> InferenceParams:
    """All ``inference.*`` keys (fAIr strips the prefix); ``None`` and ``{}`` give the defaults."""
    return InferenceParams(
        preprocess=parse_preprocess_params(params),
        decode=parse_decode_params(params),
        merge=parse_merge_params(params),
    )


def _positive(name: str, value: float) -> float:
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def parse_dataset_params(params: Mapping[str, Any] | None) -> DatasetParams:
    """The training-data keys (``training.*`` with the prefix stripped); ``None`` and ``{}`` give the defaults."""
    given = params or {}
    default = DatasetParams()
    val_ratio = _as_float("val_ratio", _get(given, ("val_ratio",), default.val_ratio))
    if not 0 < val_ratio < 1:  # both splits need chips
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    policy = _get(given, ("cut_policy",), default.cut_policy)
    if not isinstance(policy, str) or policy.strip().lower() not in CUT_POLICIES:
        raise ValueError(f"cut_policy must be one of {', '.join(CUT_POLICIES)}, got {policy!r}")
    return DatasetParams(
        val_ratio=val_ratio,
        split_seed=_as_int("split_seed", _get(given, ("split_seed",), default.split_seed)),
        split_buffer_m=_non_negative(
            "split_buffer_m",
            _as_float("split_buffer_m", _get(given, ("split_buffer_m",), default.split_buffer_m)),
        ),
        cut_policy=policy.strip().lower(),
        cut_iof_thr=_unit(
            "cut_iof_thr", _as_float("cut_iof_thr", _get(given, ("cut_iof_thr",), default.cut_iof_thr))
        ),
        cut_length_ratio=_non_negative(
            "cut_length_ratio",
            _as_float("cut_length_ratio", _get(given, ("cut_length_ratio",), default.cut_length_ratio)),
        ),
        bridge_centred_windows=_as_bool(
            "bridge_centred_windows",
            _get(given, ("bridge_centred_windows",), default.bridge_centred_windows),
        ),
        empty_window_ratio=_non_negative(
            "empty_window_ratio",
            _as_float("empty_window_ratio", _get(given, ("empty_window_ratio",), default.empty_window_ratio)),
        ),
        default_width_m=_positive(
            "default_width_m",
            _as_float("default_width_m", _get(given, ("default_width_m",), default.default_width_m)),
        ),
    )


def _at_least(name: str, value: int, low: int) -> int:
    if value < low:
        raise ValueError(f"{name} must be >= {low}, got {value}")
    return value


def parse_train_params(params: Mapping[str, Any] | None) -> TrainParams:
    """The fine-tuning keys (``training.*`` with the prefix stripped); ``None`` and ``{}`` give the defaults.

    Aliases as spd-hot: ``lr`` for ``learning_rate``, ``freeze_backbone`` for ``freeze_encoder``. ``optimizer`` is matched
    without case and written in Ultralytics' spelling; ``auto`` is refused because it ignores ``learning_rate``.
    """
    given = params or {}
    default = TrainParams()
    epochs = _at_least("epochs", _as_int("epochs", _get(given, ("epochs",), default.epochs)), 1)
    learning_rate = _positive(
        "learning_rate",
        _as_float("learning_rate", _get(given, ("learning_rate", "lr"), default.learning_rate)),
    )
    raw_optimizer = _get(given, ("optimizer",), default.optimizer)
    optimizer = {name.lower(): name for name in OPTIMIZERS}.get(str(raw_optimizer).strip().lower())
    if optimizer is None:
        hint = ": 'auto' ignores learning_rate" if str(raw_optimizer).strip().lower() == "auto" else ""
        raise ValueError(f"optimizer must be one of {', '.join(OPTIMIZERS)}, got {raw_optimizer!r}{hint}")
    freeze_layers = _get(given, ("freeze_layers",), default.freeze_layers)
    if freeze_layers is not None:
        freeze_layers = _at_least("freeze_layers", _as_int("freeze_layers", freeze_layers), 0)
    degrees = _as_float("degrees", _get(given, ("degrees",), default.degrees))
    if not 0 <= degrees <= 180:
        raise ValueError(f"degrees must be in [0, 180], got {degrees}")
    mosaic = _unit("mosaic", _as_float("mosaic", _get(given, ("mosaic",), default.mosaic)))
    close_mosaic = _at_least(
        "close_mosaic", _as_int("close_mosaic", _get(given, ("close_mosaic",), default.close_mosaic)), 0
    )
    if mosaic > 0 and close_mosaic >= epochs:  # docs/augmentation.md 2.1: the trap of Ultralytics' default
        raise ValueError(
            f"close_mosaic ({close_mosaic}) >= epochs ({epochs}) turns mosaic off for the whole run; set it below "
            "epochs, or 0 to keep mosaic on"
        )
    device = str(_get(given, ("device",), default.device)).strip()
    if not device:
        raise ValueError("device must be 'auto', 'cpu', 'cuda' or a GPU index, got an empty string")

    def unit(key: str) -> float:
        return _unit(key, _as_float(key, _get(given, (key,), getattr(default, key))))

    return TrainParams(
        epochs=epochs,
        batch_size=_at_least(
            "batch_size", _as_int("batch_size", _get(given, ("batch_size",), default.batch_size)), 1
        ),
        learning_rate=learning_rate,
        optimizer=optimizer,
        patience=_at_least("patience", _as_int("patience", _get(given, ("patience",), default.patience)), 0),
        cos_lr=_as_bool("cos_lr", _get(given, ("cos_lr",), default.cos_lr)),
        freeze_encoder=_as_bool(
            "freeze_encoder", _get(given, ("freeze_encoder", "freeze_backbone"), default.freeze_encoder)
        ),
        freeze_layers=freeze_layers,
        degrees=degrees,
        mosaic=mosaic,
        close_mosaic=close_mosaic,
        flipud=unit("flipud"),
        fliplr=unit("fliplr"),
        scale=unit("scale"),
        translate=unit("translate"),
        hsv_h=unit("hsv_h"),
        hsv_s=unit("hsv_s"),
        hsv_v=unit("hsv_v"),
        seed=_as_int("seed", _get(given, ("seed",), default.seed)),
        device=device,
    )
