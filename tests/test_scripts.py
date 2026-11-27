"""``scripts/predict.py`` and ``scripts/evaluate.py`` end to end on generated chips with a tiny real ONNX (offline).

The model is built with ``onnx.helper``: ``output0 = mean(images) * 0 + B``, a constant ``(1, 6, 336)`` 1-class OBB
output whose anchor 0 is a 40 x 10 px bridge at the centre of every 128 px window (confidence 0.9). The labels put one
bridge at the centre of every tile, so the model is perfect on them. The tests are skipped when onnx or onnxruntime is
missing (the ``infer`` extra and the ``onnx`` package); the network test also needs the ``eval`` extra.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from chip_fixtures import write_grid
from label_fixtures import PARAMS, RES, T, lonlat, write_labels
from test_evaluate import ANCHORS, BOX, S, tile_bridge

from bd_hot.evaluate import METRIC_KEYS

ROOT = Path(__file__).resolve().parents[1]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model(tmp_path) -> Path:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    constant = np.zeros((1, 6, ANCHORS), np.float32)
    cx, cy, w, h, angle = BOX
    constant[0, :, 0] = (cx, cy, w, h, 0.9, angle)
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=1),
        helper.make_node("Reshape", ["mean", "shape"], ["mean3"]),
        helper.make_node("Mul", ["mean3", "zero"], ["scaled"]),
        helper.make_node("Add", ["scaled", "constant"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "constant_obb",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, S, S])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, ANCHORS])],
        initializer=[
            numpy_helper.from_array(np.array([1, 1, 1], np.int64), "shape"),
            numpy_helper.from_array(np.zeros((1, 6, ANCHORS), np.float32), "zero"),
            numpy_helper.from_array(constant, "constant"),
        ],
    )
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    meta = {
        "task": "obb",
        "stride": "32",
        "imgsz": f"[{S}, {S}]",
        "names": "{0: 'bridge'}",
        "end2end": "False",
    }
    helper.set_model_props(onnx_model, meta)
    onnx.checker.check_model(onnx_model)
    path = tmp_path / "constant.onnx"
    path.write_bytes(onnx_model.SerializeToString())
    return path


@pytest.fixture
def dataset(tmp_path):
    chips = tmp_path / "chips"
    chips.mkdir()
    write_grid(chips, 4, 3)
    labels = write_labels(tmp_path, *(tile_bridge(c, r) for r in range(3) for c in range(4)))
    return chips, labels


def test_predict_writes_one_merged_box_per_window(model, dataset, tmp_path, capsys):
    chips, _ = dataset
    out = tmp_path / "predictions.geojson"
    params = json.dumps(PARAMS)
    collection = script("predict").main(
        ["--onnx", str(model), "--chips", str(chips), "--out", str(out), "--params", params]
    )
    assert json.loads(out.read_text(encoding="utf-8")) == collection
    assert len(collection["features"]) == 12
    feature = collection["features"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"] == {"class": 1, "confidence": 0.9}
    # --bbox keeps the boxes centred inside it: the first tile's centre only
    west, north = lonlat(0.0, 0.0)
    east, south = lonlat(T, -T)
    args = ["--onnx", str(model), "--chips", str(chips), "--out", str(out), "--params", params]
    bbox = [str(v) for v in (west, south, east, north)]
    assert len(script("predict").main([*args, "--bbox", *bbox])["features"]) == 1
    capsys.readouterr()


def test_evaluate_scores_a_perfect_model(model, dataset, tmp_path, capsys):
    chips, labels = dataset
    out, scored = tmp_path / "metrics.json", tmp_path / "scored.geojson"
    args = [
        "--onnx",
        str(model),
        "--chips",
        str(chips),
        "--labels",
        str(labels),
        "--params",
        json.dumps(PARAMS),
    ]
    result = script("evaluate").main([*args, "--out", str(out), "--predictions-out", str(scored), "--sweep"])
    # the file holds the returned dict (tuples written as lists)
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(result))
    assert tuple(result["metrics"]) == METRIC_KEYS
    assert result["metrics"]["precision"] == result["metrics"]["recall"] == result["metrics"]["f1"] == 1.0
    assert result["metrics"]["line_f1"] == pytest.approx(1.0, abs=1e-3)
    assert result["metrics"]["map50"] == pytest.approx(0.995)
    assert [row["threshold"] for row in result["sweep"]] == [0.01, 0.05, 0.1, 0.2, 0.25, 0.4, 0.5]
    assert len(json.loads(scored.read_text(encoding="utf-8"))["features"]) == result["detail"]["chips"]
    whole = script("evaluate").main([*args, "--split", "all"])
    assert whole["detail"]["chips"] == 12 and whole["metrics"]["f1"] == 1.0
    # chips named by the pack's split_info
    split_info = tmp_path / "split_info.json"
    split_info.write_text(json.dumps({"val_chip_names": ["OAM-131072-131072-18.tif"]}), encoding="utf-8")
    one = script("evaluate").main([*args, "--val-names", str(split_info)])
    assert one["detail"]["chips"] == 1 and one["detail"]["cartographic"]["tp"] == 1
    capsys.readouterr()


def test_evaluate_adds_network_metrics_with_reference_roads(model, dataset, tmp_path, capsys):
    for package in ("shapely", "scipy", "pyproj"):
        pytest.importorskip(package)
    chips, labels = dataset
    # one road through tile (1, 1), carried over the bridge the model finds there (shared node ids at the deck ends)
    cx, cy = 1.5 * T, -1.5 * T
    d = np.array([math.cos(-0.1), math.sin(-0.1)])
    half = 20 * RES
    points = [np.array([cx, cy]) + s * d for s in (-100.0, -half, half, 100.0)]
    ways = [((0, 1), {}), ((1, 2), {"bridge": "yes"}), ((2, 3), {})]
    features = [
        {
            "type": "Feature",
            "properties": {"highway": "residential", "nodes": [10 + i, 10 + j], **tags},
            "geometry": {"type": "LineString", "coordinates": [lonlat(*points[i]), lonlat(*points[j])]},
        }
        for (i, j), tags in ways
    ]
    roads = tmp_path / "roads.geojson"
    roads.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    args = [
        "--onnx",
        str(model),
        "--chips",
        str(chips),
        "--labels",
        str(labels),
        "--params",
        json.dumps(PARAMS),
    ]
    result = script("evaluate").main([*args, "--split", "all", "--roads", str(roads)])
    network = result["network"]["main"]
    assert network["reference_bridges"]["scored"] == 1
    assert network["crossing_recall"] == 1.0 and network["crossing_precision"] == 1.0
    assert network["bridge_macro_apls"] == pytest.approx(1.0, abs=0.02)
    capsys.readouterr()
