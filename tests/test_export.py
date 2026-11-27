"""ONNX export: the nms=None contract, static S, Ultralytics' metadata kept, ``model_gsd_m`` added and read back (offline).

Argument checks run without the ``train`` extra; the exports need torch, ultralytics, onnx and onnxruntime and use
random-weight checkpoints built from the packaged YAMLs (``model_fixtures.save_checkpoint``): nothing is downloaded.
"""

import math

import numpy as np
import pytest
from model_fixtures import DOTA_NAMES, save_checkpoint

from bd_hot.export import MODEL_GSD_KEY, _square_size, add_model_gsd, export_onnx_bytes


@pytest.mark.parametrize("value", [0, -0.3, math.nan, math.inf, True])
def test_model_gsd_must_be_a_positive_number(value, tmp_path):
    with pytest.raises(ValueError, match="model_gsd_m"):
        export_onnx_bytes(tmp_path / "missing.pt", model_gsd_m=value)


@pytest.mark.parametrize(("value", "size"), [(640, 640), ([1024, 1024], 1024), ((96,), 96)])
def test_the_export_size_is_one_square_size(value, size):
    assert _square_size(value) == size


@pytest.mark.parametrize("value", [[640, 512], 0, -64, True, 64.0, [64, 64, 64], None])
def test_other_export_sizes_are_refused(value):
    with pytest.raises(ValueError, match="square size"):
        _square_size(value)


def test_model_gsd_metadata_is_written_once_as_a_string():
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph)
    helper.set_model_props(model, {"task": "obb"})
    add_model_gsd(model, 0.3)
    add_model_gsd(model, 0.45)  # a re-export replaces the value, never duplicates the key
    onnx.checker.check_model(model)
    assert [(p.key, p.value) for p in model.metadata_props] == [("task", "obb"), (MODEL_GSD_KEY, "0.45")]


# --- real exports ----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stack():
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxslim")
    return pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def checkpoints(stack, tmp_path_factory):
    root = tmp_path_factory.mktemp("checkpoints")
    return {
        "yolo26": save_checkpoint(root / "yolo26.pt", "yolo26n-obb.yaml", names=("bridge",), imgsz=64),
        "yolo11": save_checkpoint(root / "yolo11.pt", "yolo11n-obb.yaml", names=("bridge",), imgsz=64),
        "dota": save_checkpoint(root / "dota.pt", "yolo26n-obb.yaml", names=DOTA_NAMES, imgsz=64),
        "detect": save_checkpoint(
            root / "detect.pt", "yolo26n.yaml", names=("bridge",), imgsz=64, task="detect"
        ),
    }


def session_of(ort, data):
    return ort.InferenceSession(data, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("family", ["yolo26", "yolo11"])
def test_the_export_has_the_bd_hot_contract_and_the_metadata_round_trips(stack, checkpoints, family):
    onnx = pytest.importorskip("onnx")
    data = export_onnx_bytes(checkpoints[family], model_gsd_m=0.3)  # S from the checkpoint's training imgsz
    assert isinstance(data, bytes)
    onnx.checker.check_model(onnx.load_from_string(data))
    session = session_of(stack, data)
    (inp,) = session.get_inputs()
    (out,) = session.get_outputs()
    assert (inp.name, inp.shape, inp.type) == ("images", [1, 3, 64, 64], "tensor(float)")
    assert (out.name, out.shape) == ("output0", [1, 6, 84])  # nms=None: 4 + nc + 1 rows, 64 + 16 + 4 anchors
    meta = session.get_modelmeta().custom_metadata_map
    assert meta[MODEL_GSD_KEY] == "0.3"
    assert (meta["task"], meta["imgsz"], meta["names"], meta["end2end"]) == (
        "obb",
        "[64, 64]",
        "{0: 'bridge'}",
        "False",
    )
    assert meta["head"] == ("OBB26" if family == "yolo26" else "OBB")
    opsets = {o.domain or "ai.onnx": o.version for o in onnx.load_from_string(data).opset_import}
    assert opsets == {"ai.onnx": 18}  # standard ops only (docs/inference.md 2.3)
    raw = session.run(["output0"], {"images": np.full((1, 3, 64, 64), 0.5, np.float32)})[0]
    assert raw.shape == (1, 6, 84) and np.isfinite(raw).all()


def test_a_dota_checkpoint_exports_at_a_given_size_from_bytes(stack, checkpoints):
    from bd_hot.serve import inspect_model

    data = export_onnx_bytes(checkpoints["dota"].read_bytes(), model_gsd_m=0.45, imgsz=96)
    session = session_of(stack, data)
    assert session.get_inputs()[0].shape == [1, 3, 96, 96] and session.get_outputs()[0].shape == [1, 20, 189]
    model = inspect_model(session)
    assert (model.size, model.class_index, model.model_gsd_m) == (96, 8, 0.45)  # bridge = DOTA class 8


def test_a_model_that_is_not_obb_is_refused(stack, checkpoints):
    with pytest.raises(ValueError, match="obb"):
        export_onnx_bytes(checkpoints["detect"], model_gsd_m=0.45)


def test_a_missing_checkpoint_is_refused_and_nothing_is_downloaded(stack, tmp_path):
    with pytest.raises(FileNotFoundError, match="never downloads"):
        export_onnx_bytes(tmp_path / "yolo26s-obb.pt", model_gsd_m=0.45)
