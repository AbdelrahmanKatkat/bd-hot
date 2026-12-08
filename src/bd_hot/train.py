"""Fine-tuning of an Ultralytics OBB checkpoint on a fAIr dataset (``train`` extra; import explicitly, not from ``bd_hot``).

One call does the whole training step of a pack, in its own pod (docs/fair_compliance.md row 12):

1. ``plan_training_windows`` (``bd_hot.dataset``): split, bridge boxes, training and validation windows at ``S``;
2. ``yolo_dataset`` (``bd_hot.yolo_dataset``): the windows as PNG files and OBB labels in a temporary folder, class 0
   named exactly ``bridge``, so Ultralytics' ``cls_remap`` starts the class head from the base model's bridge class
   (DOTAv1 class 8; ``nn/tasks.py:383-451``, docs/models.md 1.4);
3. ``YOLO(base).train(data=..., imgsz=S, task="obb", ...)`` with every training key passed explicitly (``TrainParams``
   and ``INTERNAL_TRAIN_ARGS``), the backbone frozen by default (its length read from the checkpoint's YAML: 11 layers for
   YOLO11 and YOLO26, docs/models.md 1.3);
4. the best epoch's checkpoint is read as bytes (``TrainResult.checkpoint``) and every folder this call made (training
   windows, Ultralytics run) is removed, on success and on error.

Never downloads: the base checkpoint must be a local file, and Ultralytics' font download, which ``check_det_dataset``
attempts on every run whatever ``plots`` says (``data/utils.py:827``), is switched off during the call. torch and
ultralytics are imported inside the functions only.

Logging (workspace rule, finetune-workflow skill 4): Ultralytics' own INFO output (one line per frozen tensor, a
progress bar redrawn every 0.1 s that a pod log keeps as one ever-growing line) is held back to warnings during the
call; bd-hot logs a start summary, about ``LOG_LINES_PER_EPOCH`` step lines per epoch, one line per epoch and a final
line, and makes them visible in a bare container. A non-finite loss is handled by Ultralytics (reload ``last.pt``, at
most three times, then ``RuntimeError``); the epoch line warns.
"""

import logging
import math
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bd_hot.chips import Chip
from bd_hot.dataset import plan_training_windows
from bd_hot.params import TrainParams, parse_preprocess_params, parse_train_params
from bd_hot.yolo_dataset import CLASS_NAMES, yolo_dataset

log = logging.getLogger(__name__)

# Called after each epoch with (epoch starting at 1, train loss, validation loss or None), as spd-hot and td-hot.
EpochCallback = Callable[[int, float, "float | None"], None]

LOG_LINES_PER_EPOCH = 50  # step lines per epoch, whatever the number of batches (finetune-workflow skill 4)
RUN_NAME = "bd_hot"

# Internal: not user-tunable and not in the pack's STAC (no key here is a `TrainParams` field; the user's settings are
# `TrainParams`). They keep OBB labels valid and the training pod offline, bounded in memory and clean.
# Passed on every run so that a change of Ultralytics' defaults cannot change bd-hot silently (docs/augmentation.md 6.1,
# recommendation 2). `rect=True` would switch mosaic off (data/dataset.py:337-339); `cls_remap` is what copies the base
# model's bridge class; `plots=False` writes no images (the font download is handled by `_no_font_download`).
# Warm-up: with an explicit optimiser Ultralytics keeps `warmup_bias_lr` 0.1 (`cfg/default.yaml:100`), so every bias and
# BatchNorm shift starts at 100x an AdamW lr0 of 1e-3; only its `optimizer=auto` path resets it to 0
# (`engine/trainer.py:1195`). bd-hot always names the optimiser, so it sets 0 itself, and shortens the warm-up from
# Ultralytics' 3 epochs (30 % of a 10-epoch fine-tune) to 1 (research/surveys/review_all/REVIEW.md, F2).
INTERNAL_TRAIN_ARGS: dict[str, Any] = {
    "warmup_epochs": 1.0,
    "warmup_bias_lr": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "copy_paste": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "multi_scale": 0.0,
    "bgr": 0.0,
    "rect": False,
    "single_cls": False,
    "cls_remap": True,
    "pretrained": True,
    "val": True,
    "save": True,
    "save_period": -1,
    "cache": False,
    "plots": False,
    "exist_ok": True,
}


@dataclass(frozen=True)
class TrainResult:
    """What a pack's ``train_model`` step needs: ``checkpoint`` is its ``trained_model_artifact`` (``.pt`` bytes)."""

    checkpoint: (
        bytes  # the best epoch's checkpoint (Ultralytics' best.pt, else last.pt), as written by Ultralytics
    )
    window_size: int  # S: the imgsz trained at, and the ONNX input size of the export
    model_gsd_m: (
        float  # ground metres per model pixel of the training windows: the export writes it into the ONNX
    )
    epochs_run: int
    best_epoch: int | None  # 1-based, from Ultralytics' early stopping; None when no epoch was validated
    history: tuple[
        Mapping[str, float | None], ...
    ]  # per epoch: epoch, train_loss, val_loss and validation metrics
    final_metrics: Mapping[
        str, float
    ]  # validation of the best checkpoint at the end (Ultralytics' final_eval)
    stats: Mapping[str, int]  # training-window counts (TrainingPlan.stats)


def _ensure_visible_progress() -> None:
    """Make INFO progress lines appear even when the host process never configured logging.

    A bare container step has no root handler and a WARNING root level, so ``log.info`` would be silent while training
    runs. If nothing is configured, attach a stdout handler to this logger only; a host that configured logging itself
    (ZenML, ``basicConfig``) is left alone.
    """
    if not log.isEnabledFor(logging.INFO):
        log.setLevel(logging.INFO)
    if not logging.getLogger().handlers and not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        log.addHandler(handler)
        log.propagate = False


def _resolve_device(requested: str) -> str:
    """``auto``, ``cuda`` or ``gpu`` pick the first GPU when one is visible; a number picks that GPU; otherwise CPU."""
    import torch

    raw = requested.strip().lower()
    if raw == "cpu" or not torch.cuda.is_available():
        return "cpu"
    if raw in {"auto", "cuda", "gpu"}:
        return "0"
    return raw


def backbone_layers(model_yaml: Mapping[str, Any]) -> int:
    """Number of backbone layers of an Ultralytics model YAML: ``freeze`` = this freezes the whole backbone."""
    backbone = model_yaml.get("backbone")
    if not backbone:
        raise ValueError("the checkpoint's model YAML has no 'backbone' list; pass freeze_layers explicitly")
    return len(backbone)


def freeze_count(cfg: TrainParams, backbone: int) -> int:
    """Ultralytics ``freeze``: ``freeze_layers`` when set, else the whole backbone or nothing (``freeze_encoder``)."""
    if cfg.freeze_layers is not None:
        return cfg.freeze_layers
    return backbone if cfg.freeze_encoder else 0


def train_args(
    cfg: TrainParams, *, data_yaml: str | Path, imgsz: int, device: str, freeze: int, project: str | Path
) -> dict[str, Any]:
    """The keyword arguments of ``YOLO.train``: every training key, explicitly."""
    return {
        "data": str(data_yaml),
        "task": "obb",
        "imgsz": imgsz,
        "epochs": cfg.epochs,
        "batch": cfg.batch_size,
        "optimizer": cfg.optimizer,
        "lr0": cfg.learning_rate,
        "patience": cfg.patience,
        "cos_lr": cfg.cos_lr,
        "freeze": freeze,
        "degrees": cfg.degrees,
        "mosaic": cfg.mosaic,
        "close_mosaic": cfg.close_mosaic,
        "flipud": cfg.flipud,
        "fliplr": cfg.fliplr,
        "scale": cfg.scale,
        "translate": cfg.translate,
        "hsv_h": cfg.hsv_h,
        "hsv_s": cfg.hsv_s,
        "hsv_v": cfg.hsv_v,
        "seed": cfg.seed,
        "device": device,
        "project": str(project),
        "name": RUN_NAME,
        **INTERNAL_TRAIN_ARGS,
    }


@contextmanager
def _no_font_download() -> Iterator[None]:
    """Stop Ultralytics fetching Arial.ttf: ``check_det_dataset`` calls ``check_font`` on every run (``data/utils.py:827``)
    and downloads the font when it is not installed; the result is not used there."""
    import ultralytics.data.utils as data_utils

    original = data_utils.check_font
    data_utils.check_font = lambda *args, **kwargs: None
    try:
        yield
    finally:
        data_utils.check_font = original


@contextmanager
def _quiet_ultralytics(verbose: bool) -> Iterator[None]:
    """Hold Ultralytics' logger at WARNING during the call (its progress bars are off at that level, ``utils/tqdm.py``)."""
    logger = logging.getLogger("ultralytics")
    level = logger.level
    if not verbose:
        logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        logger.setLevel(level)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def _loss_parts(tloss: Any, names: Iterable[str]) -> dict[str, float]:
    """The epoch's running mean loss items: a dict in Ultralytics 8.4 (``engine/trainer.py:588-592``), else a tensor."""
    if tloss is None:
        return {}
    if isinstance(tloss, Mapping):
        items = tloss.items()
    else:
        items = zip(names, getattr(tloss, "tolist", lambda: list(tloss))(), strict=False)
    parts = {}
    for key, value in items:
        number = _number(value)
        if number is not None:
            parts[str(key).removesuffix("_loss")] = number
    return parts


def epoch_losses(trainer: Any) -> tuple[float, float | None]:
    """Train loss: the sum of the epoch's mean loss items. Validation loss: the sum of the ``val/*_loss`` metrics."""
    parts = _loss_parts(trainer.tloss, getattr(trainer, "loss_names", ()))
    train_loss = sum(parts.values()) if parts else math.nan
    val = [
        number
        for key, value in (trainer.metrics or {}).items()
        if key.startswith("val/") and key.endswith("_loss") and (number := _number(value)) is not None
    ]
    return train_loss, (sum(val) if val else None)


def validation_metrics(trainer: Any) -> dict[str, float]:
    """Ultralytics' validation numbers without the loss terms, named without ``metrics/`` and ``(B)``."""
    metrics = {}
    for key, value in (trainer.metrics or {}).items():
        number = _number(value)
        if number is not None and not key.startswith("val/"):
            metrics[key.removeprefix("metrics/").removesuffix("(B)")] = number
    return metrics


def _peak_gpu_gb(trainer: Any) -> float | None:
    device = getattr(trainer, "device", None)
    if getattr(device, "type", None) != "cuda":
        return None
    import torch

    return torch.cuda.max_memory_reserved(device) / 1e9


def _format(values: Mapping[str, float | None]) -> str:
    return " ".join(f"{key} {value:.4g}" for key, value in values.items() if value is not None)


class _Progress:
    """Ultralytics callbacks: bounded step lines, one line per epoch, the epoch callback, the start summary."""

    def __init__(self, epochs: int, freeze: int, on_epoch_end: EpochCallback | None):
        self.epochs = epochs
        self.freeze = freeze
        self.on_epoch_end = on_epoch_end
        self.history: list[dict[str, float | None]] = []
        self.final: dict[str, float] = {}
        self.best_epoch: int | None = None
        self.step = 0
        self.batches = 0
        self.every = 1
        self.in_epoch = False

    def hooks(self) -> dict[str, Callable[[Any], None]]:
        return {
            "on_pretrain_routine_end": self.start,
            "on_train_epoch_start": self.epoch_start,
            "on_train_batch_end": self.batch_end,
            "on_fit_epoch_end": self.epoch_end,
        }

    def start(self, trainer: Any) -> None:
        params = list(trainer.model.parameters())
        trainable = sum(p.numel() for p in params if p.requires_grad)
        layers = f"layers 0-{self.freeze - 1}" if self.freeze else "none"
        log.info(
            "model ready: freeze=%d (%s; BatchNorm statistics of frozen layers kept), %s of %s parameters trainable; "
            "classes %s; %d train and %d val windows; device %s",
            self.freeze,
            layers,
            f"{trainable:,}",
            f"{sum(p.numel() for p in params):,}",
            dict(getattr(trainer.model, "names", {}) or {}),
            len(trainer.train_loader.dataset),
            len(trainer.test_loader.dataset),
            trainer.device,
        )

    def epoch_start(self, trainer: Any) -> None:
        self.in_epoch = True
        self.step = 0
        self.batches = len(trainer.train_loader)
        self.every = max(1, self.batches // LOG_LINES_PER_EPOCH)
        if getattr(trainer.device, "type", None) == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats(trainer.device)

    def batch_end(self, trainer: Any) -> None:
        self.step += 1
        if self.step % self.every and self.step != self.batches:
            return
        parts = _loss_parts(trainer.tloss, getattr(trainer, "loss_names", ()))
        gpu = _peak_gpu_gb(trainer)
        log.info(
            "epoch %d/%d step %d/%d loss %.4f (%s) lr %.3g%s",
            int(trainer.epoch) + 1,
            self.epochs,
            self.step,
            self.batches,
            sum(parts.values()) if parts else math.nan,
            _format(parts),
            trainer.optimizer.param_groups[0]["lr"],
            "" if gpu is None else f" gpu {gpu:.2f} GB",
        )

    def epoch_end(self, trainer: Any) -> None:
        metrics = validation_metrics(trainer)
        if not self.in_epoch:
            # Ultralytics' final_eval validates best.pt and calls this hook once more (engine/trainer.py:1014-1031):
            # it is not an epoch.
            self.final = metrics
            log.info("best checkpoint on the validation windows: %s", _format(metrics))
            return
        self.in_epoch = False
        epoch = int(trainer.epoch) + 1
        train_loss, val_loss = epoch_losses(trainer)
        if not math.isfinite(train_loss):
            log.warning("epoch %d ended with an unavailable or non-finite train loss", epoch)
        stopper = getattr(trainer, "stopper", None)
        self.best_epoch = getattr(stopper, "best_epoch", None) or self.best_epoch
        self.history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics})
        gpu = _peak_gpu_gb(trainer)
        log.info(
            "epoch %d/%d done: train_loss %.4f val_loss %s %s; best epoch %s; %.1f s%s",
            epoch,
            self.epochs,
            train_loss,
            "n/a" if val_loss is None else f"{val_loss:.4f}",
            _format(metrics),
            self.best_epoch,
            getattr(trainer, "epoch_time", None) or 0.0,
            "" if gpu is None else f", peak gpu {gpu:.2f} GB",
        )
        if self.on_epoch_end is not None:
            self.on_epoch_end(epoch, train_loss, val_loss)


def _class_head_source(names: Mapping[int, str]) -> None:
    """Say where the class head starts: ``cls_remap`` copies the base class named like the dataset's (``bridge``)."""
    wanted = CLASS_NAMES[0]
    match = [i for i, name in names.items() if str(name).strip().lower() == wanted]
    if match:
        log.info(
            "class head: starts from the base model's class %d %r (cls_remap)", match[0], names[match[0]]
        )
    else:
        log.warning(
            "the base model has no class named %r (names %s): the class head starts from random weights",
            wanted,
            dict(names),
        )


def train(
    chips: str | Path | Iterable[Chip],
    labels: str | Path | Mapping[str, Any],
    base_weights: str | Path,
    *,
    window_size: int,
    hyperparameters: Mapping[str, Any] | None = None,
    on_epoch_end: EpochCallback | None = None,
    run_dir: str | Path | None = None,
    verbose_ultralytics: bool = False,
) -> TrainResult:
    """Fine-tune ``base_weights`` on the dataset; returns the best checkpoint as bytes and what the run measured.

    Args:
        chips: the chips folder (``OAM-x-y-z`` files, the pack's ``dataset_chips["image"]``) or the chips.
        labels: the labels GeoJSON (file, folder holding one, or parsed).
        base_weights: a local Ultralytics OBB checkpoint (``yolo26s-obb.pt``, ``yolo11s-obb.pt``, or a fine-tuned one);
            nothing is downloaded, a missing file raises.
        window_size: ``S``, the training ``imgsz`` and the ONNX input size; a multiple of the model's largest stride.
        hyperparameters: the ``training.*`` keys without the prefix: ``TrainParams``, ``DatasetParams`` and the
            preprocessing keys (``model_gsd_m`` ...); ``None`` and ``{}`` give the defaults.
        on_epoch_end: called after each epoch with ``(epoch, train_loss, val_loss)`` (e.g. to log to MLflow).
        run_dir: where Ultralytics writes its run (``<run_dir>/bd_hot``), kept for the caller; by default a temporary
            folder removed before returning.
        verbose_ultralytics: keep Ultralytics' own INFO output and progress bars (local debugging).
    """
    _ensure_visible_progress()
    started = time.perf_counter()
    cfg = parse_train_params(hyperparameters)
    pre = parse_preprocess_params(hyperparameters)
    base = Path(base_weights)
    if not base.is_file():
        raise FileNotFoundError(
            f"base checkpoint {base} not found; bd-hot never downloads weights: pass a local file"
        )

    from ultralytics import YOLO

    model = YOLO(str(base))
    if model.task != "obb":
        raise ValueError(
            f"{base} is a {model.task!r} model; bd-hot fine-tunes oriented-box (obb) checkpoints"
        )
    stride = max(int(max(model.model.stride)), 32)
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, int)
        or window_size <= 0
        or window_size % stride
    ):
        raise ValueError(
            f"window_size must be a positive multiple of {stride} (the model's largest stride), so Ultralytics trains "
            f"on the windows as written; got {window_size!r}"
        )
    freeze = freeze_count(cfg, backbone_layers(model.model.yaml))
    device = _resolve_device(cfg.device)
    if device == "cpu":
        log.warning("training is running on the CPU; use a visible CUDA GPU for practical fine-tuning speed")
    _class_head_source(model.names)

    plan = plan_training_windows(chips, labels, window_size, hyperparameters)
    if not len(plan.train) or not len(plan.val):
        raise ValueError(
            f"training needs windows in both splits; got {len(plan.train)} train and {len(plan.val)} validation "
            f"window(s) ({dict(plan.stats)})"
        )
    progress = _Progress(cfg.epochs, freeze, on_epoch_end)
    for event, hook in progress.hooks().items():
        model.add_callback(event, hook)
    log.info(
        "training start: base %s, S %d, model_gsd_m %g, epochs %d, batch %d, %s lr %g, patience %d, cos_lr %s, "
        "freeze %d, augmentation degrees %g mosaic %g close_mosaic %d flips %g/%g scale %g translate %g, seed %d, "
        "device %s",
        base.name,
        window_size,
        pre.model_gsd_m,
        cfg.epochs,
        cfg.batch_size,
        cfg.optimizer,
        cfg.learning_rate,
        cfg.patience,
        cfg.cos_lr,
        freeze,
        cfg.degrees,
        cfg.mosaic,
        cfg.close_mosaic,
        cfg.flipud,
        cfg.fliplr,
        cfg.scale,
        cfg.translate,
        cfg.seed,
        device,
    )

    own_run = run_dir is None
    project = Path(tempfile.mkdtemp(prefix="bd_hot_run_")) if own_run else Path(run_dir)
    try:
        with yolo_dataset(plan) as data_yaml, _no_font_download(), _quiet_ultralytics(verbose_ultralytics):
            model.train(
                **train_args(
                    cfg, data_yaml=data_yaml, imgsz=window_size, device=device, freeze=freeze, project=project
                )
            )
        trainer = model.trainer
        best = Path(trainer.best) if Path(trainer.best).is_file() else Path(trainer.last)
        checkpoint = best.read_bytes()
    finally:
        if own_run:
            shutil.rmtree(project, ignore_errors=True)
            if project.exists():
                log.warning(
                    "could not remove the run folder %s (a file is still open?); delete it by hand", project
                )

    log.info(
        "training finished: %d epoch(s) in %.1f min; best epoch %s; checkpoint %s (%.1f MB)",
        len(progress.history),
        (time.perf_counter() - started) / 60,
        progress.best_epoch,
        best.name,
        len(checkpoint) / 1e6,
    )
    return TrainResult(
        checkpoint=checkpoint,
        window_size=window_size,
        model_gsd_m=pre.model_gsd_m,
        epochs_run=len(progress.history),
        best_epoch=progress.best_epoch,
        history=tuple(progress.history),
        final_metrics=dict(progress.final),
        stats=dict(plan.stats),
    )
