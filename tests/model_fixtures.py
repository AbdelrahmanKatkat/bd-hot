"""Tiny generated training data and random-weight Ultralytics checkpoints for the training and export tests (offline).

The checkpoints are built from the YAML files packaged with Ultralytics (no weights file is read or downloaded) and saved
in Ultralytics' checkpoint layout (``{"model": ..., "train_args": ...}``), so ``YOLO(path)`` loads them as it loads a
released ``.pt``. torch and ultralytics are imported inside the functions: modules importing this one still run without
the ``train`` extra.
"""

from pathlib import Path

from chip_fixtures import write_grid
from label_fixtures import BRIDGE, at, line, write_labels

# Ultralytics cfg/datasets/DOTAv1.yaml: class 8 is `bridge`, as in the DOTAv1 checkpoints.
DOTA_NAMES = (
    "plane",
    "ship",
    "storage tank",
    "baseball diamond",
    "tennis court",
    "basketball court",
    "ground track field",
    "harbor",
    "bridge",
    "large vehicle",
    "small vehicle",
    "helicopter",
    "roundabout",
    "soccer ball field",
    "swimming pool",
)


def write_dataset(root: Path) -> tuple[Path, Path]:
    """4 x 4 zoom-18 chips and four short bridge ways spread over them (``label_fixtures.PARAMS``: 128 px a tile)."""
    chips = Path(root) / "chips"
    chips.mkdir()
    write_grid(chips, 4, 4)
    ways = [(30, 60), (300, 200), (160, 420), (420, 380)]
    labels = write_labels(root, *[line([at(u, v), at(u + 90, v + 10)], **BRIDGE, width="6") for u, v in ways])
    return chips, labels


def save_checkpoint(
    path: Path, yaml: str = "yolo26n-obb.yaml", names=DOTA_NAMES, imgsz: int = 128, task: str = "obb"
) -> Path:
    """A random-weight model built from ``yaml`` with ``len(names)`` classes, saved as an Ultralytics checkpoint."""
    import torch
    from ultralytics.nn.tasks import DetectionModel, OBBModel

    model_class = OBBModel if task == "obb" else DetectionModel
    model = model_class(yaml, nc=len(names), verbose=False)
    model.names = dict(enumerate(names))
    torch.save({"model": model, "train_args": {"imgsz": imgsz, "task": task}}, path)
    return path
