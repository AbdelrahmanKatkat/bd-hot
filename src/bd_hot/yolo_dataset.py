"""Training windows -> the folder Ultralytics trains on, in a temporary directory that is removed afterwards.

    <out>/images/{train,val}/<z>_<mosaic>_<x0>_<y0>.png   S x S RGB windows, PNG (lossless: docs/preprocessing.md 4.3)
    <out>/labels/{train,val}/<z>_<mosaic>_<x0>_<y0>.txt   one `0 x1 y1 x2 y2 x3 y3 x4 y4` line per bridge; empty = background
    <out>/data.yaml                                       path, train, val, nc: 1, names: {0: bridge}

The windows are new pixels (mosaicked, resampled, greyed), so they are written, not linked (docs/preprocessing.md 8.3).
Train with ``imgsz = S``: Ultralytics then never resizes them (4.3). numpy and Pillow only: this module imports neither
ultralytics nor torch, so it runs (and is tested) without the ``train`` extra.
"""

import logging
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from PIL import Image

from bd_hot.dataset import SPLITS, TrainingPlan, iter_training_windows
from bd_hot.mosaic import WindowMeta
from bd_hot.obb import corners

log = logging.getLogger(__name__)

# One class named exactly `bridge` (research.md 0.2: Ultralytics then copies the DOTA checkpoint's bridge class).
CLASS_NAMES = ("bridge",)
DATA_YAML = "data.yaml"


def label_lines(boxes: ArrayLike, size: int) -> list[str]:
    """Window-pixel boxes ``(K, 5)`` -> Ultralytics OBB lines ``0 x1 y1 x2 y2 x3 y3 x4 y4``, normalised by ``S``.

    Corners are clipped to [0, 1] (the loader rejects values above 1.01 or below -0.01, ``data/utils.py:473-475``); the
    corner order does not matter, Ultralytics refits each label with ``cv2.minAreaRect`` (docs/preprocessing.md 8.2.7).
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    if not len(b):
        return []
    points = np.clip(corners(b).reshape(-1, 8) / size, 0.0, 1.0)
    return ["0 " + " ".join(f"{value:.6f}" for value in row) for row in points]


def window_name(window: WindowMeta) -> str:
    """``<zoom>_<mosaic>_<x0>_<y0>``: unique within one split (docs/preprocessing.md 8.3)."""
    return f"{window.mosaic.zoom}_{window.mosaic.mosaic_id}_{window.x0}_{window.y0}"


def _data_yaml(out: Path) -> str:
    path = out.resolve().as_posix().replace("'", "''")  # a YAML single-quoted scalar: only ' is escaped
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    return f"path: '{path}'\ntrain: images/train\nval: images/val\nnc: {len(CLASS_NAMES)}\nnames:\n{names}\n"


def write_yolo_dataset(plan: TrainingPlan, out_dir: str | Path) -> Path:
    """Render and write every window of ``plan`` under ``out_dir`` (which must be empty or absent); returns data.yaml.

    ``data.yaml`` is written first, so a folder left by a failed write is still recognised by ``remove_yolo_dataset``.
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to write the training windows into non-empty {out}")
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    data_yaml = out / DATA_YAML
    data_yaml.write_text(_data_yaml(out), encoding="utf-8")
    counts = {}
    for split in SPLITS:
        images = labels = 0
        for image, window_labels in iter_training_windows(plan, split):
            name = window_name(window_labels.window)
            Image.fromarray(image).save(out / "images" / split / f"{name}.png", format="PNG")
            lines = label_lines(window_labels.boxes, plan.window_size)
            text = "\n".join(lines) + "\n" if lines else ""
            (out / "labels" / split / f"{name}.txt").write_text(text, encoding="utf-8")
            images += 1
            labels += len(lines)
        counts[split] = (images, labels)
    log.info(
        "wrote %d train window(s) (%d label(s)) and %d val window(s) (%d label(s)) of %d px to %s",
        *counts["train"],
        *counts["val"],
        plan.window_size,
        out,
    )
    return data_yaml


def remove_yolo_dataset(out_dir: str | Path) -> None:
    """Delete a folder written by ``write_yolo_dataset`` (its windows, labels, data.yaml and Ultralytics' caches).

    A folder without ``data.yaml`` is refused, so a wrong path never deletes anything.
    """
    out = Path(out_dir)
    if not (out / DATA_YAML).is_file():
        raise ValueError(f"{out} is not a folder written by write_yolo_dataset; nothing was removed")
    shutil.rmtree(out)


@contextmanager
def yolo_dataset(plan: TrainingPlan, out_dir: str | Path | None = None) -> Iterator[Path]:
    """Write the training folder, yield its ``data.yaml``, and remove the folder afterwards, also on an error.

    Without ``out_dir`` the folder is a new temporary directory. Each ZenML step is its own pod, so the training step
    calls this itself and leaves nothing behind (workspace rule: training finishes cleanly).
    """
    out = Path(tempfile.mkdtemp(prefix="bd_hot_yolo_")) if out_dir is None else Path(out_dir)
    if out.exists() and any(
        out.iterdir()
    ):  # checked here too, so a folder that is not ours is never removed below
        raise FileExistsError(f"refusing to write the training windows into non-empty {out}")
    try:
        yield write_yolo_dataset(plan, out)
    finally:
        shutil.rmtree(out, ignore_errors=True)
        if out.exists():
            log.warning(
                "could not remove the training folder %s (a file is still open?); delete it by hand", out
            )
