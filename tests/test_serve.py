"""``predict_session``: model checks, laziness, skipped windows (offline, with a stub session).

The stub declares its input and output like onnxruntime (``get_inputs``, ``get_outputs``, ``get_modelmeta``) and
answers ``run`` with a crafted ``nms=None`` output: one bridge-like box at anchor 0, and the mean of the fed tensor at
anchor 1 so every output can be traced to its window. One test builds a real graph with ``onnx`` and runs it in
onnxruntime; it is skipped when they are not installed (they are not in the ``test`` extra).
"""

import logging
import types
from types import SimpleNamespace

import numpy as np
import pytest
from chip_fixtures import X0, Y0, Z, write_grid
from PIL import Image

from bd_hot.decode import DOTA_BRIDGE_CLASS, decode_obb
from bd_hot.params import PreprocessParams
from bd_hot.preprocess import preprocess_windows
from bd_hot.serve import WindowOutput, predict_session

PARAMS = {"model_gsd_m": 1.2}  # zoom-18 chips shrink to 127 px: small canvases, fast tests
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
)  # Ultralytics cfg/datasets/DOTAv1.yaml


def anchors(size: int) -> int:
    """YOLO anchors at strides 8, 16 and 32: 336 at 128 px, 8,400 at 640 px."""
    return sum((size // stride) ** 2 for stride in (8, 16, 32))


def metadata(names=("bridge",), imgsz=128, **extra) -> dict[str, str]:
    """Ultralytics' ONNX metadata: every value a string (``names`` and ``imgsz`` given as strings are kept as is)."""
    meta = {
        "task": "obb",
        "stride": "32",
        "imgsz": imgsz if isinstance(imgsz, str) else str([imgsz, imgsz]),
        "names": names if isinstance(names, str) else str(dict(enumerate(names))),
        "end2end": "False",
    }
    meta.update(extra)
    return meta


class StubSession:
    """Stands in for ``onnxruntime.InferenceSession``; records every tensor it is given."""

    def __init__(
        self,
        size=128,
        nc=1,
        meta=None,
        input_shape=None,
        output_shape=None,
        returned_shape=None,
        score_channel=0,
        input_type="tensor(float)",
    ):
        self.size, self.nc, self.score_channel = size, nc, score_channel
        self.meta = metadata(imgsz=size) if meta is None else meta
        self.input_shape = [1, 3, size, size] if input_shape is None else input_shape
        self.output_shape = [1, 4 + nc + 1, anchors(size)] if output_shape is None else output_shape
        self.returned_shape = returned_shape
        self.input_type = input_type
        self.fed = []

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=list(self.input_shape), type=self.input_type)]

    def get_outputs(self):
        return [SimpleNamespace(name="output0", shape=list(self.output_shape), type="tensor(float)")]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=dict(self.meta))

    def run(self, output_names, feed):
        assert output_names == ["output0"] and list(feed) == ["images"]
        tensor = feed["images"]
        self.fed.append(tensor)
        if self.returned_shape is not None:
            return [np.zeros(self.returned_shape, np.float32)]
        size = tensor.shape[-1]
        out = np.zeros((1, 4 + self.nc + 1, anchors(size)), np.float32)
        out[0, :4, 0] = (size / 2, size / 2, 40.0, 10.0)
        out[0, 4 + self.score_channel, 0] = 0.9
        out[0, -1, 0] = 0.1
        out[0, 0, 1] = tensor.mean()
        return [out]


@pytest.fixture
def chips(tmp_path):
    write_grid(tmp_path, 4, 3)
    return tmp_path


def test_one_output_per_window_in_order_with_the_preprocessed_tensor(chips):
    session = StubSession()
    outputs = list(predict_session(session, chips, PARAMS))
    expected = list(preprocess_windows(chips, 128, PARAMS))
    assert len(outputs) == len(expected) == len(session.fed) > 1
    for out, (tensor, meta), fed in zip(outputs, expected, session.fed, strict=True):
        assert isinstance(out, WindowOutput)
        assert out.window == meta and out.class_index == 0
        assert out.raw.shape == (1, 6, 336) and out.raw.dtype == np.float32
        np.testing.assert_array_equal(fed, tensor)
        assert out.raw[0, 0, 1] == pytest.approx(float(tensor.mean()))


def test_outputs_decode_with_their_class_index(chips):
    (out, *_) = predict_session(StubSession(), chips, PARAMS)
    boxes, scores = decode_obb(out.raw, class_index=out.class_index)
    assert boxes.shape == (1, 5) and scores[0] == pytest.approx(0.9)


def test_the_result_is_a_lazy_iterator(chips):
    session = StubSession()
    stream = predict_session(session, chips, PARAMS)
    assert isinstance(stream, types.GeneratorType)
    assert session.fed == []  # nothing rendered or run before the first next()
    next(stream)
    assert len(session.fed) == 1
    rest = list(stream)
    assert len(session.fed) == 1 + len(rest)


def test_request_errors_raise_at_the_call_before_any_run(chips, tmp_path):
    session = StubSession()
    with pytest.raises(ValueError, match="max_windows"):
        predict_session(session, chips, {**PARAMS, "max_windows": 2})
    with pytest.raises(FileNotFoundError):
        predict_session(session, tmp_path / "missing", PARAMS)
    assert session.fed == []


def test_the_model_is_checked_before_any_chip_is_read(tmp_path):
    with pytest.raises(ValueError, match="task"):
        predict_session(StubSession(meta=metadata(task="detect")), tmp_path / "missing", PARAMS)


def test_fairs_input_dict_is_refused_with_a_hint(chips):
    with pytest.raises(TypeError, match=r"input_images\['image'\]"):
        predict_session(StubSession(), {"image": str(chips)}, PARAMS)


@pytest.mark.parametrize(
    "params", [None, {}, {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1}]
)
def test_params_none_empty_or_the_ci_smoke_test_dict_give_the_defaults(tmp_path, params):
    write_grid(tmp_path, 2, 2)
    windows = [o.window for o in predict_session(StubSession(size=256), tmp_path, params)]
    assert windows == [meta for _, meta in preprocess_windows(tmp_path, 256, None)]
    assert windows[0].mosaic.tile_px == 340  # model_gsd_m 0.45: zoom-18 chips enlarged 1.33x


# --- window size S ---------------------------------------------------------------------------------------------------


def test_a_static_input_sets_the_window_size_without_metadata(chips):
    session = StubSession(size=64, meta={})
    outputs = list(predict_session(session, chips, PARAMS))
    assert outputs and all(t.shape == (1, 3, 64, 64) for t in session.fed)
    assert all(o.window.size == 64 for o in outputs)


def test_a_dynamic_input_takes_the_window_size_from_imgsz(chips):
    session = StubSession(input_shape=["batch", 3, "height", "width"], output_shape=["batch", 6, "anchors"])
    list(predict_session(session, chips, PARAMS))
    assert session.fed and all(t.shape == (1, 3, 128, 128) for t in session.fed)


def test_a_dynamic_input_without_imgsz_is_refused(chips):
    meta = metadata()
    del meta["imgsz"]
    session = StubSession(meta=meta, input_shape=["batch", 3, "height", "width"])
    with pytest.raises(ValueError, match="imgsz"):
        predict_session(session, chips, PARAMS)


@pytest.mark.parametrize(
    ("input_shape", "imgsz"),
    [([1, 3, 128, 256], "[128, 256]"), (["batch", 3, "height", "width"], "[128, 256]")],
    ids=["static", "dynamic"],
)
def test_a_non_square_input_is_refused(chips, input_shape, imgsz):
    session = StubSession(meta=metadata(imgsz=imgsz), input_shape=input_shape)
    with pytest.raises(ValueError, match="square"):
        predict_session(session, chips, PARAMS)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"input_shape": [1, 4, 128, 128]}, "3 channels"),
        ({"input_shape": [2, 3, 128, 128]}, "batch of 2"),
        ({"input_shape": [3, 128, 128]}, r"\[batch, 3, S, S\]"),
        ({"input_type": "tensor(float16)"}, "float32"),
    ],
    ids=["4 channels", "batch 2", "no batch axis", "float16"],
)
def test_inputs_bd_hot_cannot_feed_are_refused(chips, kwargs, match):
    with pytest.raises(ValueError, match=match):
        predict_session(StubSession(**kwargs), chips, PARAMS)


def test_a_model_with_two_inputs_is_refused(chips):
    session = StubSession()
    session.get_inputs = lambda: [SimpleNamespace(name="images", shape=[1, 3, 128, 128])] * 2
    with pytest.raises(ValueError, match="one input"):
        predict_session(session, chips, PARAMS)


# --- output layout and the bridge class ------------------------------------------------------------------------------


def test_the_15_class_dota_output_uses_the_bridge_class(chips):
    session = StubSession(nc=15, meta=metadata(names=DOTA_NAMES), score_channel=DOTA_BRIDGE_CLASS)
    outputs = list(predict_session(session, chips, PARAMS))
    assert outputs and all(
        o.class_index == DOTA_BRIDGE_CLASS and o.raw.shape == (1, 20, 336) for o in outputs
    )
    _, scores = decode_obb(outputs[0].raw, class_index=outputs[0].class_index)
    assert scores.tolist() == pytest.approx([0.9])


def test_a_one_class_model_without_metadata_is_class_0(chips):
    (out, *_) = predict_session(StubSession(meta={}), chips, PARAMS)
    assert out.class_index == 0


def test_a_one_class_model_named_otherwise_is_read_as_bridge_with_a_warning(chips, caplog):
    with caplog.at_level(logging.WARNING, logger="bd_hot.serve"):
        (out, *_) = predict_session(StubSession(meta=metadata(names=("Bridge",))), chips, PARAMS)
    assert out.class_index == 0
    assert "'Bridge'" in caplog.text


@pytest.mark.parametrize(
    "meta",
    [metadata(names=DOTA_NAMES[:8] + DOTA_NAMES[9:] + ("dam",)), {"task": "obb"}],
    ids=["names without bridge", "no names"],
)
def test_a_multi_class_output_without_a_bridge_class_is_refused(chips, meta):
    with pytest.raises(ValueError, match="15 classes and none is named 'bridge'"):
        predict_session(StubSession(nc=15, meta=meta), chips, PARAMS)


def test_names_must_agree_with_the_output(chips):
    session = StubSession(nc=1, meta=metadata(names=DOTA_NAMES))
    with pytest.raises(ValueError, match="lists 15 classes but the output"):
        predict_session(session, chips, PARAMS)


def test_a_dynamic_channel_axis_takes_the_classes_from_names(chips):
    session = StubSession(
        nc=15, meta=metadata(names=DOTA_NAMES), output_shape=["batch", "channels", "anchors"]
    )
    (out, *_) = predict_session(session, chips, PARAMS)
    assert out.class_index == DOTA_BRIDGE_CLASS
    session = StubSession(meta={"task": "obb"}, output_shape=["batch", "channels", "anchors"])
    with pytest.raises(ValueError, match="number of classes is unknown"):
        predict_session(session, chips, PARAMS)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"output_shape": [1, 300, 7]}, "nms=False or nms=True"),
        ({"output_shape": ["batch", 300, 7]}, "nms=False or nms=True"),
        ({"output_shape": [1, 300, 7], "meta": metadata(end2end="True")}, "end-to-end"),
        ({"meta": metadata(end2end="True")}, "end-to-end"),
        ({"output_shape": [6, 336]}, "nms=None"),
        ({"output_shape": [2, 6, 336]}, "nms=None"),
        ({"output_shape": [1, 5, 336]}, "nms=None"),
        ({"meta": metadata(task="detect")}, "task 'obb'"),
    ],
    ids=[
        "nms 300x7",
        "dynamic 300x7",
        "end2end 300x7",
        "end2end flag",
        "no batch",
        "batch 2",
        "4+nc",
        "detect",
    ],
)
def test_outputs_that_are_not_the_nms_none_obb_layout_are_refused(chips, kwargs, match):
    with pytest.raises(ValueError, match=match):
        predict_session(StubSession(**kwargs), chips, PARAMS)


def test_unreadable_metadata_is_refused(chips):
    with pytest.raises(ValueError, match="'names' cannot be read"):
        predict_session(StubSession(meta=metadata(names="{0: bridge")), chips, PARAMS)


def test_an_output_other_than_declared_raises_during_the_iteration(chips):
    session = StubSession(returned_shape=(1, 300, 7))
    stream = predict_session(session, chips, PARAMS)  # the declared layout is fine
    with pytest.raises(ValueError, match=r"returned \(1, 300, 7\)"):
        next(stream)


# --- skipped windows and logging -------------------------------------------------------------------------------------


def test_windows_that_are_only_padding_are_not_run(tmp_path, caplog):
    write_grid(tmp_path, 4, 1)
    for col in (2, 3):  # fully transparent tiles, as a TMS serves outside its imagery: read as the pad grey
        transparent = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        transparent.save(tmp_path / f"OAM-{X0 + col}-{Y0}-{Z}.tif", format="PNG")
    session = StubSession()
    with caplog.at_level(logging.INFO, logger="bd_hot.serve"):
        outputs = list(predict_session(session, tmp_path, PARAMS))
    planned = [meta.x0 for _, meta in preprocess_windows(tmp_path, 128, PARAMS)]
    assert planned == [0, 96, 192, 288, 380]  # 127 px tiles: 288-416 and 380-508 lie on columns 2-3 only
    assert [o.window.x0 for o in outputs] == [0, 96, 192] and len(session.fed) == 3
    assert "3 window(s) run, 2 skipped" in caplog.text


def test_windows_on_missing_tiles_are_never_run(tmp_path):
    write_grid(tmp_path, 2, 2, skip={(1, 1)})
    session = StubSession(size=64, meta=metadata(imgsz=64))
    outputs = list(predict_session(session, tmp_path, PARAMS))
    assert outputs and outputs[0].window.mosaic.missing == ((1, 1),)
    # 254 px canvas, 64 px windows at 0, 48, 96, 144, 190: the four starting at 144 or 190 on both axes lie on tile
    # (1, 1) alone (127-254 px).
    assert len(outputs) == len(session.fed) == 25 - 4
    assert not any(o.window.x0 >= 127 and o.window.y0 >= 127 for o in outputs)


def test_one_summary_line_per_call_also_when_the_consumer_stops_early(chips, caplog):
    with caplog.at_level(logging.DEBUG, logger="bd_hot.serve"):
        stream = predict_session(StubSession(), chips, PARAMS)
        next(stream)
        stream.close()
    info = [r for r in caplog.records if r.name == "bd_hot.serve" and r.levelno == logging.INFO]
    assert len(info) == 1 and "1 window(s) run, 0 skipped" in info[0].getMessage()
    debug = [r for r in caplog.records if r.name == "bd_hot.serve" and r.levelno == logging.DEBUG]
    assert any("window (0, 0)" in r.getMessage() for r in debug)


# --- a real onnxruntime session (optional) ---------------------------------------------------------------------------


def test_a_real_onnxruntime_session(tmp_path):
    """A 64 px graph built with onnx.helper: output0 = mean(images) * K + B, shaped (1, 6, 84) like a 1-class OBB."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    k = rng.random((1, 6, 84), dtype=np.float32)
    b = rng.random((1, 6, 84), dtype=np.float32)
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=1),
        helper.make_node("Reshape", ["mean", "shape"], ["mean3"]),
        helper.make_node("Mul", ["mean3", "k"], ["scaled"]),
        helper.make_node("Add", ["scaled", "b"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "stub_obb",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 84])],
        initializer=[
            numpy_helper.from_array(np.array([1, 1, 1], np.int64), "shape"),
            numpy_helper.from_array(k, "k"),
            numpy_helper.from_array(b, "b"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    helper.set_model_props(model, metadata(imgsz=64))
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    write_grid(tmp_path, 2, 2)
    outputs = list(predict_session(session, tmp_path, PARAMS))
    expected = list(preprocess_windows(tmp_path, 64, PARAMS))
    assert len(outputs) == len(expected) > 1
    for out, (tensor, meta) in zip(outputs, expected, strict=True):
        assert out.window == meta and out.class_index == 0 and out.raw.shape == (1, 6, 84)
        np.testing.assert_allclose(out.raw, tensor.mean() * k + b, rtol=1e-5)


# --- model_gsd_m from the ONNX metadata (written by bd_hot.export) ---------------------------------------------------


def windows_of(session, chips, params):
    return [o.window for o in predict_session(session, chips, params)]


@pytest.mark.parametrize(
    "params",
    [
        None,
        {},
        {"model_gsd_m": None},
        {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1},
    ],
    ids=["None", "empty", "key None", "CI smoke dict"],
)
def test_without_an_explicit_model_gsd_the_metadata_value_is_used(chips, params):
    session = StubSession(meta=metadata(model_gsd_m="1.2"))
    assert windows_of(session, chips, params) == [m for _, m in preprocess_windows(chips, 128, PARAMS)]


def test_without_the_metadata_key_or_params_the_default_applies(tmp_path):
    write_grid(tmp_path, 2, 2)
    (window, *_) = windows_of(StubSession(size=256), tmp_path, None)
    assert window.mosaic.tile_px == 340  # the PreprocessParams default 0.45 m


@pytest.mark.parametrize(
    "params", [{"model_gsd_m": 0.9}, {"model_gsd_m": "0.9"}, PreprocessParams(model_gsd_m=0.9)], ids=str
)
def test_an_explicit_model_gsd_wins_with_a_warning(chips, params, caplog):
    session = StubSession(meta=metadata(model_gsd_m="1.2"))
    with caplog.at_level(logging.WARNING, logger="bd_hot.serve"):
        windows = windows_of(session, chips, params)
    assert windows == [m for _, m in preprocess_windows(chips, 128, {"model_gsd_m": 0.9})]
    assert windows[0].mosaic.tile_px != next(iter(preprocess_windows(chips, 128, PARAMS)))[1].mosaic.tile_px
    assert "sets model_gsd_m 0.9 but the model was trained at 1.2" in caplog.text


def test_an_explicit_model_gsd_equal_to_the_metadata_gives_no_warning(chips, caplog):
    with caplog.at_level(logging.WARNING, logger="bd_hot.serve"):
        windows_of(StubSession(meta=metadata(model_gsd_m="1.2")), chips, PARAMS)
    assert "trained at" not in caplog.text


@pytest.mark.parametrize("value", ["abc", "0", "-0.3", "nan", "inf", ""])
def test_an_unusable_model_gsd_in_the_metadata_is_refused(chips, value):
    with pytest.raises(ValueError, match="'model_gsd_m' must be a positive number"):
        predict_session(StubSession(meta=metadata(model_gsd_m=value)), chips, None)
