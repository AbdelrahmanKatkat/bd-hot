"""Training windows -> Ultralytics OBB folder: label lines, files, data.yaml, cleanup, no heavy imports (offline)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from chip_fixtures import write_grid
from label_fixtures import BRIDGE, PARAMS, RES, S, at, line, neighbours, write_labels
from PIL import Image

import bd_hot
from bd_hot.chips import list_chips
from bd_hot.dataset import plan_training_windows, split_chips
from bd_hot.mosaic import PAD_VALUE
from bd_hot.yolo_dataset import (
    DATA_YAML,
    label_lines,
    remove_yolo_dataset,
    window_name,
    write_yolo_dataset,
    yolo_dataset,
)


def parse(lines):
    return np.array([[float(v) for v in text.split()] for text in lines])


def test_a_label_line_is_class_0_and_four_corners_normalised_by_s():
    (text,) = label_lines([[64, 32, 40, 10, 0]], 128)
    values = parse([text])[0]
    assert text.startswith("0 ") and len(values) == 9
    corners = values[1:].reshape(4, 2) * 128
    expected = [(44, 27), (44, 37), (84, 27), (84, 37)]
    np.testing.assert_allclose(sorted(map(tuple, corners)), expected, atol=128 * 5e-7)  # 6 decimals


def test_label_corners_are_clipped_into_the_unit_square():
    values = parse(label_lines([[120, 4, 40, 20, 0.4], [10, 10, 30, 6, 2.0]], 128))
    assert values[:, 1:].min() >= 0 and values[:, 1:].max() <= 1
    assert label_lines(np.zeros((0, 5)), 128) == []


def dataset_plan(tmp_path, **extra):
    """4 x 4 chips, one bridge in a training tile and one cut by a validation tile (greyed in the validation window)."""
    chips = tmp_path / "chips"
    chips.mkdir()
    write_grid(chips, 4, 4)
    split = split_chips(list_chips(chips), S, 1.19)
    col, row = neighbours(split, "train", "val")
    u, v = col * 128 + 64, row * 128 + 64
    labels = write_labels(tmp_path, line([at(u, v), at(u + 104, v)], **BRIDGE, width="6"))
    return plan_training_windows(chips, labels, S, {**PARAMS, **extra})


def test_the_folder_holds_png_windows_label_files_and_data_yaml(tmp_path):
    plan = dataset_plan(tmp_path, empty_window_ratio=1)
    data_yaml = write_yolo_dataset(plan, tmp_path / "yolo")
    out = data_yaml.parent
    for split in ("train", "val"):
        images = sorted((out / "images" / split).iterdir())
        labels = sorted((out / "labels" / split).iterdir())
        assert len(images) == len(plan.windows(split)) == len(labels)
        assert [p.stem for p in images] == [p.stem for p in labels]
        for image in images:
            with Image.open(image) as im:
                assert (im.format, im.mode, im.size) == ("PNG", "RGB", (S, S))
    texts = {p.stem: p.read_text(encoding="utf-8") for p in (out / "labels" / "train").iterdir()}
    assert sorted(len(t.splitlines()) for t in texts.values()) == [0, 1]  # one bridge, one background window
    values = parse([t for text in texts.values() for t in text.splitlines()])
    assert values[:, 0].tolist() == [0] and (0 <= values[:, 1:]).all() and (values[:, 1:] <= 1).all()
    # validation holds only the other split's greyed stub: background windows
    assert all(p.read_text(encoding="utf-8") == "" for p in (out / "labels" / "val").iterdir())


def test_the_written_windows_are_the_planned_pixels_with_the_greyed_stub(tmp_path):
    plan = dataset_plan(tmp_path)
    out = write_yolo_dataset(plan, tmp_path / "yolo").parent
    (greyed,) = [wl for wl in plan.val.labels.values() if len(wl.grey)]
    pixels = np.asarray(Image.open(out / "images" / "val" / f"{window_name(greyed.window)}.png"))  # lossless
    assert (pixels[64, 0:40] == PAD_VALUE).all() and not (pixels[40] == PAD_VALUE).all()


def test_data_yaml_names_one_class_bridge(tmp_path):
    data_yaml = write_yolo_dataset(dataset_plan(tmp_path), tmp_path / "yolo")
    text = data_yaml.read_text(encoding="utf-8")
    assert "\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: bridge\n" in text
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(text)
    assert data["names"] == {0: "bridge"} and data["nc"] == 1
    assert data["path"] == (tmp_path / "yolo").resolve().as_posix()


def test_the_temporary_folder_is_removed_after_use_and_on_error(tmp_path):
    plan = dataset_plan(tmp_path)
    with yolo_dataset(plan) as data_yaml:
        folder = data_yaml.parent
        assert data_yaml.name == DATA_YAML and any((folder / "images" / "train").iterdir())
    assert not folder.exists()
    with pytest.raises(RuntimeError), yolo_dataset(plan, tmp_path / "given") as data_yaml:
        assert data_yaml.is_file()
        raise RuntimeError("training failed")
    assert not (tmp_path / "given").exists()


def test_a_folder_that_is_not_ours_is_never_written_or_removed(tmp_path):
    plan = dataset_plan(tmp_path)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_yolo_dataset(plan, busy)
    with pytest.raises(FileExistsError), yolo_dataset(plan, busy):
        pass
    with pytest.raises(ValueError, match="nothing was removed"):
        remove_yolo_dataset(busy)
    assert (busy / "keep.txt").read_text(encoding="utf-8") == "keep"
    data_yaml = write_yolo_dataset(plan, tmp_path / "yolo")
    remove_yolo_dataset(data_yaml.parent)
    assert not data_yaml.parent.exists()


def test_the_training_data_modules_import_no_heavy_library():
    code = (
        "import sys, bd_hot, bd_hot.dataset, bd_hot.yolo_dataset\n"
        "heavy = {'torch', 'ultralytics', 'cv2', 'shapely', 'scipy', 'pyproj', 'rasterio', 'onnxruntime'}\n"
        "print(sorted(heavy & {m.split('.')[0] for m in sys.modules}))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(bd_hot.__file__).parents[1])}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert result.stdout.strip() == "[]"


def test_label_widths_are_the_deck_width_in_model_pixels(tmp_path):
    plan = dataset_plan(tmp_path)
    (kept,) = [wl for wl in plan.train.labels.values() if len(wl.boxes)]
    values = parse(label_lines(kept.boxes, S))[0, 1:].reshape(4, 2) * S
    sides = np.hypot(*np.diff(np.vstack([values, values[:1]]), axis=0).T)
    np.testing.assert_allclose(sorted(sides), [7 / RES, 7 / RES, 64, 64], atol=1e-4)  # 6 m tag + 1 m margin
