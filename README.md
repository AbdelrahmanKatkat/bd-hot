# `bd-hot`

Python helper library for an **oriented-box (OBB) bridge detector** on HOT fAIr. It holds the model logic (preprocessing,
decoding, georeferencing, merging, dataset building, training, export and evaluation), so a fAIr model pack
(`fAIr-models/models/<pack>/`) can stay a thin STAC/ZenML/Docker adapter.

**Python:** >= 3.12. One class, named exactly `bridge`; RGB chips in, GeoJSON polygons (four corners) out.
**Model:** YOLO26s-obb from the DOTAv1 checkpoint (bridge = class 8), YOLO11s-obb as the comparison, exported to ONNX with
Ultralytics' default `nms=None` layout. The design, measurements and decisions are in [`docs/`](docs/research.md); start
with `docs/research.md` section 0 and `docs/progress.md`.

## Inference path

```text
chip folder (OAM-<x>-<y>-<z> chips, as fAIr downloads them)
  -> predict_session(session, input_images, params)        serve.py: checks the ONNX, plans mosaics, streams windows
       chips -> mosaics at model_gsd_m (Pillow BOX / BICUBIC, georeference from the tile names, EPSG:3857)
       -> S x S windows with overlap -> (1, 3, S, S) float32 / 255 -> session.run, one window at a time
  -> postprocess_outputs(outputs, params, bbox=bbox)      postprocess.py
       decode_obb (bridge channel, confidence, ProbIoU NMS 0.7) -> window px -> EPSG:3857
       -> drop boxes on padding / missing tiles -> fragment join -> greedy ProbIoU NMS 0.3 across windows
       -> bbox edge rule -> FeatureCollection in EPSG:4326, properties `class` (1) and `confidence`
```

A pack's `predict(session, input_images, params, bbox=None)` calls `predict_session` and then `postprocess_outputs`.
Never wrap the window stream in `list()`: batch requests can hold thousands of windows.

`predict_session` reads `S` from the ONNX input and `model_gsd_m` from the ONNX metadata (written by `export_onnx_bytes`)
unless the request sets it. All parameters are optional (`parse_inference_params`); fAIr's `iou_threshold` and
`min_class_value` are accepted. Several defaults are provisional until the experiments of `docs/research.md` 0.5 settle them
(`model_gsd_m` 0.45, overlap S/4, confidence 0.25, `max_windows` 1000).

## Training and evaluation path

```text
fAIr dataset (chips + bridge labels GeoJSON: OSM lines and outlines)
  -> bridge_boxes            lines -> boxes with a width rule (provisional until E1), outlines -> rotated rectangles
  -> plan_training_windows   spatial block split, the same mosaics and windows as serving, cut-bridge policy
  -> yolo_dataset(plan)      Ultralytics OBB folder in a temporary directory, removed afterwards
  -> train(...)              freeze the backbone (11 layers), AdamW, rotation/flip augmentation, no mosaic -> best.pt bytes
  -> export_onnx_bytes(...)  nms=None, static S, Ultralytics' opset (18 with torch >= 2.4), metadata model_gsd_m -> bytes
  -> evaluate_split(...)     precision, recall, f1, line_f1, map50 (the keys of the pack's fair:metrics_spec)
```

Network metrics for predicted bridges (crossing connectivity, Bridge-APLS, Bridge-TOPO; `docs/apls_topo.md`) live in
`road_graph.py`, `attach.py`, `apls.py`, `topo.py`, `crossing.py` and `evaluate_network.py`. They need the `eval` extra and
are not imported by `bd_hot`.

## Install, extras and who installs what

| Extra | Contents | Who installs it |
|---|---|---|
| *(none)* | numpy, Pillow. **No torch, OpenCV, rasterio or pyproj.** | the CPU inference image (plus `onnxruntime`, which the fAIr serving base provides) |
| `train` | ultralytics (brings torch), onnx, onnxslim, onnxruntime | the fAIr GPU training image (set `YOLO_OFFLINE=1` there) |
| `infer` | onnxruntime | running an exported ONNX locally (`scripts/predict.py`, `scripts/evaluate.py`) |
| `eval` | scipy, shapely, pyproj | the network metrics and `scripts/score_bridges.py` |
| `test` | pytest, scipy, shapely, pyproj | CI |

The CUDA build of torch is chosen by the training image, not by this package.

## Scripts

Thin entry points; run with the package installed (or `PYTHONPATH=src`).

| Script | Does |
|---|---|
| `scripts/predict.py --onnx M.onnx --chips DIR --out out.geojson [--params JSON] [--bbox W S E N]` | ONNX over chips -> GeoJSON |
| `scripts/evaluate.py --onnx M.onnx --chips DIR --labels L.geojson [--split val\|all] [--sweep] [--roads R]` | metrics JSON, optional confidence sweep and network metrics |
| `scripts/finetune.py --chips DIR --labels L.geojson --weights base.pt --window-size S --out DIR` | fine-tune, then write `<name>.pt` and `<name>.onnx` |
| `scripts/export_onnx.py base.pt out.onnx --model-gsd-m 0.45 [--imgsz S]` | checkpoint -> ONNX with the bd-hot contract |
| `scripts/score_bridges.py --reference R --predictions P --aoi A` | network metrics of predicted bridges |

Checkpoints are never downloaded by the library: pass a local `.pt`.

## Development

```bash
ruff check src tests scripts
ruff format src tests scripts
uv run pytest -q
```

Tests are offline (tiny generated chips, labels and ONNX graphs). The training smoke test builds a random `yolo26n-obb`
model from its YAML and runs only when the `train` extra is installed. Dataset-specific code (GLH-Bridge, DOTA, Overpass
extraction) goes in `research/`, which is git-ignored.
