"""Fine-tuning: arguments, device, freezing, callbacks, bounded logging, cleanup; then a real 1-epoch run (offline).

The first tests replace ``ultralytics`` and ``torch`` by fakes, so they run without the ``train`` extra; the fake
``YOLO.train`` replays Ultralytics' callback order (``engine/trainer.py``: pretrain end, per epoch start / batches / fit
epoch end, then ``final_eval``'s extra fit epoch end). The last tests need torch and ultralytics: the backbone length of
the YAMLs, the class-name remap of ``OBBTrainer.get_model``, and a smoke run (random yolo26n-obb, 1 epoch on CPU, export,
``predict_session``, ``postprocess_outputs``).
"""

import logging
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from label_fixtures import PARAMS, S
from model_fixtures import DOTA_NAMES, save_checkpoint, write_dataset

from bd_hot import train as train_module
from bd_hot.params import TrainParams, parse_train_params
from bd_hot.train import (
    INTERNAL_TRAIN_ARGS,
    LOG_LINES_PER_EPOCH,
    _Progress,
    _resolve_device,
    backbone_layers,
    epoch_losses,
    freeze_count,
    train,
    train_args,
    validation_metrics,
)

HYPER = {**PARAMS, "epochs": 2, "batch_size": 2, "device": "auto"}


def _fake_torch(*, cuda: bool):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda))


class Loader(list):
    """A train or test loader: ``len`` is the number of batches, ``dataset`` the images."""

    def __init__(self, batches: int, images: int):
        super().__init__(range(batches))
        self.dataset = list(range(images))


def fake_trainer(batches=7, metrics=None):
    param = SimpleNamespace
    return SimpleNamespace(
        model=SimpleNamespace(
            parameters=lambda: [
                param(numel=lambda: 300, requires_grad=False),
                param(numel=lambda: 100, requires_grad=True),
            ],
            names={0: "bridge"},
        ),
        train_loader=Loader(batches, 9),
        test_loader=Loader(2, 4),
        device=SimpleNamespace(type="cpu"),
        epoch=0,
        tloss={"box_loss": 0.5, "cls_loss": 0.25, "angle_loss": 0.25},
        loss_names=("box_loss", "cls_loss", "angle_loss"),
        metrics=metrics
        if metrics is not None
        else {"metrics/precision(B)": 0.5, "metrics/mAP50(B)": 0.4, "val/box_loss": 0.6, "val/cls_loss": 0.3},
        optimizer=SimpleNamespace(param_groups=[{"lr": 1e-3}]),
        stopper=SimpleNamespace(best_epoch=1),
        epoch_time=1.5,
    )


def replay(callbacks, trainer, epochs):
    """Ultralytics' order of callbacks for a run of ``epochs`` epochs, then final_eval."""

    def run(event):
        for hook in callbacks.get(event, []):
            hook(trainer)

    run("on_pretrain_routine_end")
    for epoch in range(epochs):
        trainer.epoch = epoch
        run("on_train_epoch_start")
        for _ in range(len(trainer.train_loader)):
            run("on_train_batch_end")
        run("on_fit_epoch_end")
    trainer.metrics = {"metrics/mAP50(B)": 0.45}
    trainer.epoch += (
        1  # final_eval: best.pt validated, the hook called once more (engine/trainer.py:1028-1030)
    )
    run("on_fit_epoch_end")


@pytest.fixture
def fake_ultralytics(monkeypatch):
    """Fake ``ultralytics`` (YOLO, ``data.utils.check_font``) and ``torch`` (no GPU); records what ``train`` does."""
    calls: dict = {"fonts": []}
    data_utils = types.ModuleType("ultralytics.data.utils")

    def check_font(*args, **kwargs):
        calls["fonts"].append(args)
        return "downloaded"

    data_utils.check_font = check_font
    data = types.ModuleType("ultralytics.data")
    data.utils = data_utils
    root = types.ModuleType("ultralytics")
    root.data = data
    settings = {"task": "obb", "names": {0: "bridge"}, "fail": None, "backbone": 11}

    class FakeYOLO:
        def __init__(self, weights):
            calls["weights"] = weights
            self.task = settings["task"]
            self.names = settings["names"]
            self.model = SimpleNamespace(
                stride=[8.0, 16.0, 32.0], yaml={"backbone": [None] * settings["backbone"]}
            )
            self.callbacks: dict = {}

        def add_callback(self, event, hook):
            self.callbacks.setdefault(event, []).append(hook)

        def train(self, **kwargs):
            calls["train"] = kwargs
            data_yaml = Path(kwargs["data"])
            calls["dataset"] = data_yaml.parent
            calls["data_yaml_text"] = data_yaml.read_text(encoding="utf-8")
            calls["font_during"] = data_utils.check_font("Arial.ttf")
            calls["level_during"] = logging.getLogger("ultralytics").level
            run = Path(kwargs["project"]) / kwargs["name"]
            (run / "weights").mkdir(parents=True)
            (run / "weights" / "best.pt").write_bytes(b"best epoch")
            calls["run"] = run
            if settings["fail"] is not None:
                raise settings["fail"]
            replay(self.callbacks, fake_trainer(), kwargs["epochs"])
            self.trainer = SimpleNamespace(best=run / "weights" / "best.pt", last=run / "weights" / "last.pt")

    root.YOLO = FakeYOLO
    for name, module in (
        ("ultralytics", root),
        ("ultralytics.data", data),
        ("ultralytics.data.utils", data_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False))
    calls["settings"] = settings
    calls["check_font"] = check_font
    calls["data_utils"] = data_utils
    return calls


@pytest.fixture
def dataset(tmp_path):
    chips, labels = write_dataset(tmp_path)
    base = tmp_path / "base.pt"
    base.write_bytes(b"not read by the fake")
    return chips, labels, base


def test_every_key_goes_to_ultralytics_explicitly(fake_ultralytics, dataset):
    chips, labels, base = dataset
    result = train(chips, labels, base, window_size=S, hyperparameters={**HYPER, "learning_rate": 3e-4})
    sent = fake_ultralytics["train"]
    assert fake_ultralytics["weights"] == str(base)
    assert (sent["task"], sent["imgsz"], sent["epochs"], sent["batch"]) == ("obb", S, 2, 2)
    # an explicit optimizer keeps lr0 (Ultralytics' `auto` ignores it)
    assert (sent["optimizer"], sent["lr0"], sent["patience"], sent["cos_lr"]) == ("AdamW", 3e-4, 3, True)
    assert sent["freeze"] == 11  # the whole backbone: the YAML's 11 backbone layers
    assert (sent["degrees"], sent["mosaic"], sent["close_mosaic"], sent["flipud"], sent["fliplr"]) == (
        180,
        0,
        0,
        0.5,
        0.5,
    )
    assert (sent["scale"], sent["translate"], sent["hsv_s"], sent["seed"], sent["device"]) == (
        0.1,
        0.1,
        0.7,
        0,
        "cpu",
    )
    assert {key: sent[key] for key in INTERNAL_TRAIN_ARGS} == INTERNAL_TRAIN_ARGS
    # Ultralytics' default bias warm-up lr (0.1) is 100x AdamW's lr0 and is only reset on `optimizer=auto`.
    assert (sent["warmup_bias_lr"], sent["warmup_epochs"]) == (0.0, 1.0)
    assert (sent["rect"], sent["cls_remap"], sent["plots"], sent["shear"], sent["copy_paste"]) == (
        False,
        True,
        False,
        0,
        0,
    )
    assert (
        "names:\n  0: bridge\n" in fake_ultralytics["data_yaml_text"]
    )  # the class Ultralytics remaps from DOTA
    assert result.checkpoint == b"best epoch"
    assert (result.window_size, result.model_gsd_m) == (S, PARAMS["model_gsd_m"])
    assert result.stats["windows_train"] >= 1 and result.stats["windows_val"] >= 1


def test_the_training_windows_and_the_run_folder_are_removed_after_success(fake_ultralytics, dataset):
    before = set(Path(tempfile.gettempdir()).glob("bd_hot_*"))
    train(*dataset, window_size=S, hyperparameters=HYPER)
    assert not fake_ultralytics["dataset"].exists() and not fake_ultralytics["run"].exists()
    assert set(Path(tempfile.gettempdir()).glob("bd_hot_*")) == before


def test_the_folders_are_removed_after_an_error_too(fake_ultralytics, dataset):
    fake_ultralytics["settings"]["fail"] = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        train(*dataset, window_size=S, hyperparameters=HYPER)
    assert not fake_ultralytics["dataset"].exists() and not fake_ultralytics["run"].exists()


def test_a_given_run_dir_is_kept_for_the_caller(fake_ultralytics, dataset, tmp_path):
    train(*dataset, window_size=S, hyperparameters=HYPER, run_dir=tmp_path / "runs")
    assert (tmp_path / "runs" / "bd_hot" / "weights" / "best.pt").is_file()
    assert not fake_ultralytics["dataset"].exists()  # the training windows are always removed


def test_no_font_download_and_ultralytics_quiet_only_during_the_run(fake_ultralytics, dataset):
    logger = logging.getLogger("ultralytics")
    level = logger.level
    train(*dataset, window_size=S, hyperparameters=HYPER)
    assert fake_ultralytics["font_during"] is None and fake_ultralytics["fonts"] == []
    assert fake_ultralytics["data_utils"].check_font is fake_ultralytics["check_font"]  # restored
    assert fake_ultralytics["level_during"] == logging.WARNING and logger.level == level
    train(*dataset, window_size=S, hyperparameters=HYPER, verbose_ultralytics=True)
    assert fake_ultralytics["level_during"] == level


def test_the_epoch_callback_gets_each_epoch_once_and_not_the_final_evaluation(fake_ultralytics, dataset):
    seen = []
    result = train(
        *dataset,
        window_size=S,
        hyperparameters=HYPER,
        on_epoch_end=lambda epoch, tr, va: seen.append((epoch, tr, va)),
    )
    assert seen == [(1, 1.0, pytest.approx(0.9)), (2, 1.0, pytest.approx(0.9))]
    assert result.epochs_run == 2 and result.best_epoch == 1
    assert [h["epoch"] for h in result.history] == [1, 2]
    assert result.history[0]["precision"] == 0.5 and result.history[0]["mAP50"] == 0.4
    assert result.final_metrics == {"mAP50": 0.45}


@pytest.mark.parametrize(
    ("given", "freeze"),
    [
        ({}, 11),
        ({"freeze_encoder": False}, 0),
        ({"freeze_layers": 7}, 7),
        ({"freeze_encoder": False, "freeze_layers": 10}, 10),
    ],
)
def test_freezing(fake_ultralytics, dataset, given, freeze):
    train(*dataset, window_size=S, hyperparameters={**HYPER, **given})
    assert fake_ultralytics["train"]["freeze"] == freeze


def test_freeze_follows_the_backbone_length_of_the_checkpoint():
    assert backbone_layers({"backbone": [None] * 10}) == 10  # YOLOv8
    assert freeze_count(TrainParams(), 11) == 11
    assert freeze_count(TrainParams(freeze_encoder=False), 11) == 0
    assert freeze_count(TrainParams(freeze_layers=7), 11) == 7
    with pytest.raises(ValueError, match="backbone"):
        backbone_layers({"head": []})


def test_a_visible_gpu_is_used(fake_ultralytics, dataset, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True))
    train(*dataset, window_size=S, hyperparameters=HYPER)
    assert fake_ultralytics["train"]["device"] == "0"


@pytest.mark.parametrize(
    ("requested", "expected"),
    [("auto", "0"), ("cuda", "0"), ("gpu", "0"), ("CUDA", "0"), ("1", "1"), ("0,1", "0,1"), ("cpu", "cpu")],
)
def test_device_choice_with_a_gpu(monkeypatch, requested, expected):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True))
    assert _resolve_device(requested) == expected


@pytest.mark.parametrize("requested", ["auto", "cuda", "0", "cpu"])
def test_without_a_gpu_training_falls_back_to_the_cpu_with_a_warning(
    fake_ultralytics, dataset, requested, caplog
):
    assert _resolve_device(requested) == "cpu"
    with caplog.at_level(logging.WARNING, logger="bd_hot.train"):
        train(*dataset, window_size=S, hyperparameters={**HYPER, "device": requested})
    assert fake_ultralytics["train"]["device"] == "cpu" and "running on the CPU" in caplog.text


def test_a_missing_base_checkpoint_is_refused_and_nothing_is_downloaded(fake_ultralytics, dataset, tmp_path):
    chips, labels, _ = dataset
    with pytest.raises(FileNotFoundError, match="never downloads"):
        train(chips, labels, tmp_path / "yolo26s-obb.pt", window_size=S, hyperparameters=HYPER)
    assert "weights" not in fake_ultralytics  # YOLO() never called with a name it could download


def test_a_model_that_is_not_obb_is_refused(fake_ultralytics, dataset):
    fake_ultralytics["settings"]["task"] = "detect"
    with pytest.raises(ValueError, match="obb"):
        train(*dataset, window_size=S, hyperparameters=HYPER)


@pytest.mark.parametrize("size", [100, 0, -32, True, 128.0])
def test_the_window_size_must_be_a_multiple_of_the_largest_stride(fake_ultralytics, dataset, size):
    with pytest.raises(ValueError, match="multiple of 32"):
        train(*dataset, window_size=size, hyperparameters=HYPER)


def test_the_class_head_source_is_reported(fake_ultralytics, dataset, caplog):
    fake_ultralytics["settings"]["names"] = dict(enumerate(DOTA_NAMES))
    with caplog.at_level(logging.INFO, logger="bd_hot.train"):
        train(*dataset, window_size=S, hyperparameters=HYPER)
    assert "starts from the base model's class 8 'bridge' (cls_remap)" in caplog.text
    fake_ultralytics["settings"]["names"] = {0: "0", 1: "1"}  # a YAML-built model's placeholder names
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="bd_hot.train"):
        train(*dataset, window_size=S, hyperparameters=HYPER)
    assert "starts from random weights" in caplog.text


def test_train_args_are_built_from_the_parsed_keys(tmp_path):
    cfg = parse_train_params({"optimizer": "sgd", "mosaic": 0.5, "close_mosaic": 2, "epochs": 5})
    args = train_args(
        cfg, data_yaml=tmp_path / "data.yaml", imgsz=640, device="0", freeze=7, project=tmp_path
    )
    assert (args["optimizer"], args["mosaic"], args["close_mosaic"], args["freeze"]) == ("SGD", 0.5, 2, 7)
    assert (args["data"], args["project"], args["name"]) == (
        str(tmp_path / "data.yaml"),
        str(tmp_path),
        "bd_hot",
    )


def test_internal_train_args_never_replace_a_user_setting(tmp_path, monkeypatch):
    # INTERNAL_TRAIN_ARGS is spread last in train_args, so a key shared with the user's keys would silently win.
    monkeypatch.setattr(train_module, "INTERNAL_TRAIN_ARGS", {})
    user = train_args(
        parse_train_params(None), data_yaml="data.yaml", imgsz=640, device="0", freeze=0, project=tmp_path
    )
    assert not set(user) & set(INTERNAL_TRAIN_ARGS)


# --- logging ---------------------------------------------------------------------------------------------------------


@pytest.fixture
def clean_logger(monkeypatch):
    """The ``bd_hot.train`` logger and the root logger as a fresh process would have them."""
    logger = logging.getLogger("bd_hot.train")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    monkeypatch.setattr(logger, "propagate", True)
    return logger


def test_progress_reaches_stdout_when_nothing_is_configured(clean_logger, monkeypatch, capsys):
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # a pod with no logging setup
    monkeypatch.setattr(logging.getLogger(), "level", logging.WARNING)
    train_module._ensure_visible_progress()
    train_module.log.info("epoch 1/1 step 1/1")
    assert "epoch 1/1 step 1/1" in capsys.readouterr().out
    assert len(clean_logger.handlers) == 1


def test_a_configured_host_is_left_alone(clean_logger, monkeypatch):
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.StreamHandler(sys.stderr)])  # e.g. ZenML
    train_module._ensure_visible_progress()
    assert clean_logger.handlers == []  # no second handler, so no duplicate lines


@pytest.mark.parametrize(
    ("batches", "lines"), [(7, 7), (1000, LOG_LINES_PER_EPOCH), (17_011, LOG_LINES_PER_EPOCH + 1)]
)
def test_step_lines_are_bounded_per_epoch(batches, lines, caplog):
    progress = _Progress(1, 11, None)
    trainer = fake_trainer(batches)
    with caplog.at_level(logging.INFO, logger="bd_hot.train"):
        progress.epoch_start(trainer)
        for _ in range(batches):
            progress.batch_end(trainer)
        progress.epoch_end(trainer)
    steps = [r.getMessage() for r in caplog.records if " step " in r.getMessage()]
    assert len(steps) == lines  # about LOG_LINES_PER_EPOCH, the last batch always included
    assert steps[-1].startswith(
        f"epoch 1/1 step {batches}/{batches} loss 1.0000 (box 0.5 cls 0.25 angle 0.25)"
    )
    epoch_lines = [r.getMessage() for r in caplog.records if " done: " in r.getMessage()]
    assert len(epoch_lines) == 1 and "precision 0.5 mAP50 0.4" in epoch_lines[0]


def test_the_epoch_losses_and_metrics_come_from_the_trainer():
    trainer = fake_trainer()
    assert epoch_losses(trainer) == (1.0, pytest.approx(0.9))
    assert validation_metrics(trainer) == {"precision": 0.5, "mAP50": 0.4}
    assert epoch_losses(SimpleNamespace(tloss=None, metrics={}))[1] is None


def test_a_non_finite_train_loss_is_reported(caplog):
    trainer = fake_trainer()
    trainer.tloss = {"box_loss": float("nan")}
    progress = _Progress(1, 11, None)
    progress.epoch_start(trainer)
    with caplog.at_level(logging.WARNING, logger="bd_hot.train"):
        progress.epoch_end(trainer)
    assert "non-finite train loss" in caplog.text


def test_importing_train_and_export_loads_no_training_framework():
    code = (
        "import sys, bd_hot, bd_hot.train, bd_hot.export\n"
        "heavy = {'torch', 'ultralytics', 'onnx', 'onnxruntime', 'onnxslim', 'cv2'}\n"
        "print(sorted(heavy & {m.split('.')[0] for m in sys.modules}))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(train_module.__file__).parents[1])}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert result.stdout.strip() == "[]"


# --- with torch and ultralytics --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("yaml", "layers", "last"),
    [("yolo26n-obb.yaml", 11, "C2PSA"), ("yolo11n-obb.yaml", 11, "C2PSA"), ("yolov8n-obb.yaml", 10, "SPPF")],
)
def test_the_backbone_of_the_supported_families(yaml, layers, last):
    pytest.importorskip("torch")
    tasks = pytest.importorskip("ultralytics.nn.tasks")
    model_yaml = tasks.yaml_model_load(yaml)
    assert backbone_layers(model_yaml) == layers and model_yaml["backbone"][-1][2] == last


@pytest.mark.parametrize(("name", "copied"), [("bridge", True), (" Bridge ", True), ("bridges", False)])
def test_the_class_named_bridge_starts_from_dota_class_8(name, copied):
    """What OBBTrainer.get_model does (models/yolo/obb/train.py, nn/tasks.py:383-451), on a random nc=15 source."""
    torch = pytest.importorskip("torch")
    tasks = pytest.importorskip("ultralytics.nn.tasks")
    obb_train = pytest.importorskip("ultralytics.models.yolo.obb.train")
    source = tasks.OBBModel("yolo26n-obb.yaml", nc=15, verbose=False)
    source.names = dict(enumerate(DOTA_NAMES))
    with torch.no_grad():
        for p in source.parameters():
            p.normal_()  # every tensor distinct, so equality proves a copy
    trainer = obb_train.OBBTrainer.__new__(obb_train.OBBTrainer)
    trainer.args = SimpleNamespace(cls_remap=True)
    trainer.data = {"names": {0: name}, "nc": 1, "channels": 3}
    model = trainer.get_model(cfg="yolo26n-obb.yaml", weights=source, verbose=False)
    src, dst = source.state_dict(), model.state_dict()
    heads = [
        k for k in dst if k.endswith((".2.weight", ".2.bias")) and ("cv3." in k) and dst[k].shape[0] == 1
    ]
    assert len(heads) == 12  # weight and bias of the 3 one-to-many and 3 one-to-one class convs (YOLO26)
    for key in heads:
        assert torch.equal(dst[key][0], src[key][8]) is copied


def test_smoke_train_export_and_serve(tmp_path, monkeypatch, caplog):
    """1 epoch of a random DOTA-named yolo26n-obb on CPU, the ONNX export, then predict_session + postprocess."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from ultralytics import YOLO
    from ultralytics.nn.tasks import OBBModel
    from ultralytics.utils import checks

    from bd_hot import postprocess_outputs, predict_session
    from bd_hot.export import export_onnx_bytes

    monkeypatch.setattr(checks, "check_pip_update_available", lambda: False)  # no PyPI query from a test
    started = time.perf_counter()
    chips, labels = write_dataset(tmp_path)
    base = save_checkpoint(tmp_path / "base.pt", names=DOTA_NAMES, imgsz=S)
    before = set(Path(tempfile.gettempdir()).glob("bd_hot_*"))
    seen = []
    hyper = {**PARAMS, "epochs": 1, "batch_size": 2, "device": "cpu"}
    with caplog.at_level(logging.INFO, logger="bd_hot.train"):
        result = train(
            chips, labels, base, window_size=S, hyperparameters=hyper, on_epoch_end=lambda *a: seen.append(a)
        )

    assert [epoch for epoch, *_ in seen] == [1] and result.epochs_run == 1 and result.best_epoch == 1
    assert set(Path(tempfile.gettempdir()).glob("bd_hot_*")) == before  # windows and run folder removed
    nc1 = OBBModel("yolo26n-obb.yaml", nc=1, verbose=False)
    after_backbone = sum(p.numel() for n, p in nc1.named_parameters() if int(n.split(".")[1]) >= 11)
    total = sum(p.numel() for p in nc1.parameters())
    # layers 0-10 frozen, nothing else
    assert f"{after_backbone:,} of {total:,} parameters trainable" in caplog.text
    assert "class 8 'bridge' (cls_remap)" in caplog.text and "classes {0: 'bridge'}" in caplog.text
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(result.checkpoint)
    trained = YOLO(str(checkpoint))
    assert (trained.task, trained.names, trained.model.args["imgsz"]) == ("obb", {0: "bridge"}, S)
    assert torch.is_tensor(next(trained.model.parameters()))

    data = export_onnx_bytes(result.checkpoint, model_gsd_m=result.model_gsd_m)
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1, 3, S, S] and session.get_outputs()[0].shape == [1, 6, 336]
    meta = session.get_modelmeta().custom_metadata_map
    assert (meta["model_gsd_m"], meta["task"], meta["end2end"]) == ("1.19", "obb", "False")
    # predict_session reads model_gsd_m from the metadata (no params), not the 0.45 default
    outputs = list(predict_session(session, chips, None))
    assert outputs and all(o.window.mosaic.tile_px == 128 for o in outputs)
    collection = postprocess_outputs(outputs, {"confidence_threshold": 0.0})
    assert collection["type"] == "FeatureCollection" and collection["features"]
    assert {f["properties"]["class"] for f in collection["features"]} == {1}
    print(f"smoke train + export + serve: {time.perf_counter() - started:.1f} s")
