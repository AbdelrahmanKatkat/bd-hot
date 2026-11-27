# Inference: ONNX contract and serving path

Research for `bd-hot` (bridge detection with oriented boxes). Topic: from the model input tensor to the raw model output, and
the runtime that calls it. Preprocessing (mosaics, windows) is in `preprocessing.md`, decoding and merging in
`postprocessing.md`, model choice in `models.md`. Builds on `research.md` sections 2, 6, 7 and 13. Written 2026-11-25/26.

Tags: **[V]** verified in code or a primary source; **[M]** measured here (script named); **[P]** proposal; **[?]** open.

Scratch scripts (not part of the repo): `C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\inference\`
(`export_contract.py`, `parity_reinit.py`, `time_ort.py`, `windows.py`, `e2e_small.py`; outputs in `results\`, ONNX files in
`onnx\`). The scratch folder can be cleared by the system; copy it to `bd-hot/research/` (git-ignored) if it is to be kept.

## Summary

1. **Contract [M].** `images` float32 `[B, 3, S, S]` -> `output0` float32 `[B, 6, N]` (`cx, cy, w, h, score, angle`), opset 18,
   standard ONNX operators only, for YOLO11 and YOLO26 with `nms=None`. Anchors, box and angle decoding and the sigmoid are in
   the graph. ONNX matches PyTorch to 6e-5 px. A numpy decode port matches Ultralytics' NMS exactly.
2. **Level 2 [P].** Export `nms=None` for both families; threshold, ProbIoU NMS (with a candidate cap), canonical form and cap
   in numpy. Reject `nms=True` (fixed thresholds, different results). YOLO26 `nms=False` stays an E3/E4 alternative.
3. **CPU [M].** On 2 threads (the serving setting): s model 91-95 ms per 640 window, 240-250 ms per 1024 window; m about 3x.
   Batching and graph variants gain nothing; dynamic shapes cost nothing.
4. **Live requests are small [V/M].** fAIr 3.0 sends a 5 x 5 tile grid at z18-20: 1-9 windows, 1-4 s of model time against a
   300 s timeout. Batch map requests (up to 5,000 km²) need a streaming `predict_session`.
5. **Platform [V].** `onnxruntime <1.29`; the inference image already has numpy, Pillow, rasterio, shapely, scipy (no
   OpenCV needed); the CI smoke test sends `iou_threshold` and `min_class_value`, so the parser must accept them.

---

## 1. What the platform gives the inference path [V]

### 1.1 Live serving (`fair/serve/base.py`, branch `develop`)

The fAIr-models checkout is on `develop`, not on `models/deepforest_unet_tree` as the brief assumed; `develop` holds the newer
serving code, so it is the reference here. (`research.md` section 2 cites lines 29-30, 193, 207 of the older copy; on
`develop` they are 31-32, 203, 220.)

| Item | Value | Source |
|---|---|---|
| Request | `POST /predict` with `model_uri`, `imagery` (`{input name: tile URL}`) or `image_uri`, `bbox`, `zoom`, `params` | `fair/serve/base.py:1-2, 91-125` |
| Zoom | 14 to 22 | `base.py:31-32, 114` |
| Chips | `geomltoolkits.download_tiles(bbox=..., georeference=True)`: every tile the bbox touches, written as `OAM-{x}-{y}-{z}.tif` in EPSG:4326 | `base.py:142-156`; `geomltoolkits/downloader/tms.py:126, 141-161, 164-183` (local copy 2.1.0) |
| `predict` arguments | `predict(session, {input: chips_dir}, params, bbox=...)`; `bbox` only if the signature has it | `base.py:203-206, 220` |
| Empty area | if no tile downloaded, the server answers 422 itself; `predict` is not called | `base.py:198-202` |
| Errors | any exception in `predict` -> HTTP 500 with `str(exc)` | `base.py:211-213` |
| Threading | `predict` runs in a one-worker thread pool, so `/health` still answers; requests are sequential | `base.py:35-36, 204-207` |
| Session | `load_session(model_uri)`: downloads the ONNX, `ORT_ENABLE_ALL`, `inter_op_num_threads = 1`, `intra_op_num_threads = FAIR_KNATIVE_ONNX_THREADS` if > 0, `CPUExecutionProvider`; `lru_cache(maxsize=8)` | `base.py:54-74` |
| Disconnect | the download is cancelled if the client leaves; the prediction itself is not interrupted | `base.py:159-176, 193-197` |

### 1.2 Pod resources and timeouts

| Item | Value | Source |
|---|---|---|
| Knative template used by the fAIr backend | `FAIR_KNATIVE_ONNX_THREADS: "2"` ("Keep ONNX Runtime within the pod's CPU limit"), CPU request 500m / limit 2, memory 1 Gi / 3 Gi, `containerConcurrency: 1`, scale 0-5 | `fAIr/backend/modelregistry/knative-service.yaml` |
| fAIr-models default template | the same, but `FAIR_KNATIVE_ONNX_THREADS: "0"` (ONNX Runtime default: all physical cores of the node) | `fAIr-models/fair/infra/knative-service.yaml:33-47` |
| Per-model override | STAC `fair:cpu_request`, `fair:cpu_limit` (100m to 4), `fair:memory_request`, `fair:memory_limit` (0.5 to 16 Gi), `fair:node_pool`, `fair:min_scale` | `fair/infra/knative.py:159-181`; `fair/schemas/v1.0.0/base-model/schema.json:435-458` |
| Precedent | `dinov3s_buildings`: 1-2 CPU, 6 Gi; `dinov3_damage`: 1-4 CPU, 8 Gi | their `stac-item.json:45-48` |
| Request timeout, server side | Knative default `revision-timeout-seconds` 300 s (max 600 s); not overridden in `infra/manifests/knative-serving.yaml.gotmpl` | [knative.dev config-defaults](https://knative.dev/docs/serving/configuration/config-defaults/) |
| Request timeout, fAIr 3.0 UI | `runPredict`: axios `timeout: 300_000`; cold start: waits up to 300 s for `/health` | `fAIr/frontend/src/features/try-fair/api/stac.ts:160-192` |
| Request timeout, Python client | `predict_live(..., timeout=120.0)` | `fAIr-models/fair/client.py:660-700` |
| CI smoke test | `--predict-timeout 18000` | `.github/workflows/build-model-images.yml:157-184` |

### 1.3 What a live request looks like

| Source | Area sent | Source |
|---|---|---|
| fAIr 3.0 "try fAIr" | a fixed N x N tile block, `VITE_FAIR_GRID_SIZE`, default **5**, at the zoom of the chosen resolution: 18, 19 or 20 (default from the model's `fair:recommended_zoom`, else 20) | `fAIr/frontend/src/features/try-fair/utils/common.tsx:76-91, 160-180` |
| old start-mapping page | the map viewport, zoom >= 18 | `fAIr/frontend/src/config/index.ts:272-281`; `.../start-mapping/components/header/model-action.tsx:50-67` |
| map request (batch) | an AOI polygon up to 5,000 km², tiles `within=True`, staged on S3, then ZenML `run_inference` | `fAIr/backend/config/env.py:138`; `predictions/serializers.py:107-115`; `predictions/tasks.py:150-205` |
| CI smoke test | bbox `85.5162,27.6312,85.5244,27.6385` (813 x 813 m), zoom 18, `confidence_threshold 0.5`, `iou_threshold 0.45`, `min_class_value 1`; passes if the answer is a FeatureCollection with a `features` list (empty is fine) | `build-model-images.yml:157-184`; `scripts/smoke_test_inference_image.py:43-76, 105-107` |

### 1.4 Batch path

`run_inference` calls `predict(load_session(model_uri), input_images, inference_params)` in the ZenML runtime image
(`deepforest_unet_tree/pipeline.py:236-243` on its branch). The chips are first copied from S3 to `/tmp/fair-data`
(`fair/utils/data.py:140-160`). Default pod memory: request 1 Gi, limit 2 Gi, overridden by the same `fair:memory_*` keys
(`fair/zenml/config.py:63-74`). A map request can hold hundreds of thousands of chips, so `predict_session` must stream: it
must never hold the whole area in memory.

### 1.5 Inference image dependencies

| Item | Value | Source |
|---|---|---|
| Base | `gcr.io/distroless/python3-debian12:nonroot`, Python 3.13 from uv | every pack's `Dockerfile` `inference` stage |
| Always installed | `fair-py-ops[serve]` = `geomltoolkits>=2.1.2`, `mercantile`, `s3fs`, `shapely>=2.0`, `starlette`, `uvicorn` | `fAIr-models/pyproject.toml` |
| Via `geomltoolkits` 2.1.2 | `geopandas`, `numpy`, `pillow`, `rasterio`, `rtree`, `scipy`, `shapely`, `rio-cogeo`, ... | PyPI JSON `geomltoolkits/2.1.2` |
| onnxruntime | `>=1.24.4,<1.29` ("1.29 segfaults at import on distroless serving images"); all packs pin `1.28.0` | `fAIr-models/pyproject.toml`; `models/*/Dockerfile` |
| OpenCV | in no inference image; `opencv-python-headless` 5.1 would add a 58-64 MB wheel | `models/*/Dockerfile`; PyPI JSON |
| torch | absent from all but `dinov3s_buildings` (torchgeo, CPU wheel) | `models/*/Dockerfile` |

Consequence [P]: `bd-hot[infer]` = `onnxruntime>=1.24.4,<1.29`; core numpy and Pillow (the built preprocessing needs no rasterio or pyproj). No OpenCV, no torch.
shapely and scipy are present anyway, but the model-space code (`obb.py`, `decode.py`) should stay numpy-only.

---

## 2. ONNX contract, measured

### 2.1 Method

- **Models.** `OBBModel("<arch><size>-obb.yaml", nc=1)`, randomly initialised from the yaml packaged with Ultralytics; no
  weights file is read or downloaded. `YOLO_OFFLINE=1`, `YOLO_AUTOINSTALL=false`. No export step tried to install anything.
- **Toolchain.** Ultralytics 8.4.202, torch 2.14.1 (CPU export), onnx 1.23.2, onnxslim 0.1.99, onnxruntime 1.31.1.
  The serving image uses onnxruntime 1.28.0 (section 1.5); the graphs use opset 18 and IR 8, which 1.28 supports.
- **Export.** `model.export(format="onnx", imgsz=S, nms=..., dynamic=..., simplify=True)`; `opset` left to Ultralytics.
- **Parity.** The same input through the PyTorch model, fused and in export mode (the state the exporter traces), against
  onnxruntime.
- **Scripts.** `export_contract.py` (22 exports; `results/contract.json`, `results/export_log.txt`) and
  `parity_reinit.py` (non-degenerate random weights, numpy decode; `results/parity_reinit.json`).
- **Caveat.** Random weights are fine for shapes, graph content, parity and time. They say nothing about accuracy. A
  freshly initialised model gives almost constant scores (0.0008-0.012, the bias init), so `parity_reinit.py` re-draws every
  convolution (Kaiming normal) and spreads the class logits to get scores across (0, 1).

### 2.2 Inputs and outputs [M]

| Export | Input | Output | Notes |
|---|---|---|---|
| YOLO11 or YOLO26, `nms=None` (default) | `images` float32 `[1, 3, S, S]` | `output0` float32 `[1, 6, N]` | rows: `cx, cy, w, h` (input pixels), `score` (after sigmoid), `angle` (radians) |
| YOLO26, `nms=False` | same | `output0` float32 `[1, 300, 7]` | rows: `cx, cy, w, h, score, class, angle`, sorted by score, highest first |
| either, `nms=True` | same | `output0` float32 `[1, 300, 7]` | zero-padded rows; `conf` 0.25 and `iou` 0.7 fixed inside the graph |
| `dynamic=True` | `[batch, 3, height, width]` | `[batch, 6, anchors]` or `[batch, 300, 7]` | checked at batch 2 and at 512 px from a 640 export |

- **N** = 5,376 at 512, 8,400 at 640, 21,504 at 1024 (strides 8, 16, 32), as `research.md` 6.2 states.
- **Angle.** YOLO11 stays in [-π/4, 3π/4] (sigmoid transform in the graph); YOLO26 is the raw value, unbounded
  ([V] `nn/modules/head.py:525-530, 558-569`).
- **`w` is not the long side.** On the re-initialised models, `h > w` for 44% (YOLO11) and 84% (YOLO26) of the raw rows.
  The canonical form (swap, add π/2, reduce mod π) is the decoder's job (`research.md` 6.3).
- **YOLO26 `nms=False` class column** holds class indices as floats (0.0 for one class).
- **Metadata** in every file: `task`, `head` (`OBB` or `OBB26`), `end2end`, `imgsz`, `stride`, `names`, `args`. `predict`
  can check `imgsz` and `end2end` instead of trusting STAC values. `bd_hot.export` adds `model_gsd_m`, the ground metres
  per model pixel the model was trained at (5.2; built 2026-11-26).

### 2.3 Graph content [M]

| Item | YOLO11 `nms=None` | YOLO26 `nms=None` | YOLO26 `nms=False` | `nms=True` |
|---|---|---|---|---|
| Opset / IR / domains | 18 / 8 / `ai.onnx` only | same | same | same |
| Nodes (s, 640) | 356 | 401 | 421 | 494 (YOLO11), 539 (YOLO26) |
| Anchors x strides, box decoding | in graph (`Mul`) | in graph | in graph | in graph |
| Rotated decoding (`dist2rbox`) | in graph (`Cos`, `Sin`) | in graph | in graph | in graph |
| Score sigmoid | in graph | in graph | in graph | in graph |
| DFL | in graph (`Softmax`) | none (`reg_max: 1`) | none | as the base model |
| Top-k / selection | none | none | `TopK` x2, `GatherElements` x4, `Mod`, `ReduceMax` | `TopK`, `NonZero`, `ScatterND`, `Trilu` |
| ProbIoU NMS | none | none | none | in graph (`Pow`, `Sqrt`, `Log`, `Exp`) |

No custom operator anywhere: every node is in the default ONNX domain. `Softmax` and `MatMul` also come from the attention
block (C2PSA). Counts of `Sigmoid` are not informative: SiLU is exported as `x * sigmoid(x)`.

### 2.4 Sizes [M]

| Model (nc = 1) | Parameters (export copy) | GFLOPs at 640 / 1024 (Ultralytics, fused) | ONNX file |
|---|---|---|---|
| YOLO11n-obb | 2.66 M | 6.6 / 17.2 | 10.3 MB |
| YOLO11s-obb | 9.71 M | 22.4 / 57.8 | 37.2 MB |
| YOLO11m-obb | 20.9 M | 71.5 / 183.4 | 79.8 MB |
| YOLO26n-obb | 2.65 M | 5.6 / 14.7 | 9.5 MB |
| YOLO26s-obb | 10.52 M | 21.7 / 56.6 | 37.4 MB |
| YOLO26m-obb | 23.47 M | 71.8 / 184.7 | 81.0 MB |

The file size does not depend on `imgsz` (37.1-37.5 MB for YOLO11s at 512, 640 and 1024). YOLO26's parameter count includes
both heads; the export keeps one. Export takes 1-7 s on CPU.

### 2.5 Parity with PyTorch [M]

| Export | Boxes (px) | Scores | Angle (rad) |
|---|---|---|---|
| all 16 `nms=None` exports (n, s, m; 512-1024; static and dynamic), fresh init | <= 4.6e-5 | <= 7.5e-9 | <= 2.4e-7 |
| YOLO11s / YOLO26s, re-initialised (scores spread over 0.002-1.0) | <= 6.1e-5 | <= 6.4e-6 | <= 2.4e-7 |
| YOLO26s `nms=False`, re-initialised | <= 6.1e-5, same row order | | |
| dynamic exports at batch 2 and at 512 px | as static | | |

- **Ties.** With the fresh init, the 300 rows of `nms=False` all have the same score, and onnxruntime returns them in another
  order than PyTorch (up to 32 px apart at the same position). A parity test on the one-to-one output must match rows (nearest
  row), not compare positions, or use a model whose scores do not tie.
- **numpy decode vs Ultralytics' NMS** on the same raw output (`parity_reinit.py`): a numpy port of the confidence filter,
  `batch_probiou` and `TorchNMS.fast_nms` kept the same boxes as `ultralytics.utils.nms.non_max_suppression(rotated=True)`:
  300 of 300 (YOLO11s) and 220 of 220 (YOLO26s), largest difference 6.1e-5 px.
- **`nms=True` graph vs Ultralytics' NMS** on the same raw output: it kept **11 rows instead of 300 (YOLO11s) and 34 instead
  of 220 (YOLO26s)**. The graph's NMS is not the predictor's: it keeps the top 1,500 scores and scales the boxes by
  8 / image size before ProbIoU ([V] `engine/exporter.py:1986-2024`). The random boxes may exaggerate the gap; the cause was
  not isolated [?].
- **FP16.** `quantize=16` on CPU produced a graph that fails `onnx.checker` ("Nodes in a graph must be topologically
  sorted") [M]; not pursued (ONNX Runtime's CPU provider gains little from FP16). INT8 needs calibration data (Ultralytics
  falls back to a dataset download), so it was not tried.

## 3. Level-2 contract decision

The model-type-workflow skill (section 7) defines level 2 as: network plus fixed architecture steps inside the graph; the
tunable steps (confidence filter, NMS, cap) outside.

### 3.1 What goes where [P, built on 2.3]

| Step | YOLO11 (`nms=None`) | YOLO26, option A (`nms=None`) | YOLO26, option B (`nms=False`) |
|---|---|---|---|
| Network, anchors, strides, DFL, `dist2rbox`, sigmoid | graph | graph | graph |
| Top-k | numpy, after the threshold (cap) | numpy | **graph** (300, fixed) |
| Confidence filter | numpy | numpy | numpy |
| Rotated NMS within a window (ProbIoU) | numpy | numpy | **none** |
| Canonical box (`w` long side, angle mod π) | numpy | numpy | numpy |
| Cap `max_detections` | numpy | numpy | numpy (<= 300) |
| Cross-window duplicate removal and fragment joining | map space (`postprocessing.md`) | same | same |

`nms=True` is level 3 and is rejected: the thresholds are fixed in the graph, the output differs from Ultralytics' predictor
(2.5), it adds `NonZero`/`ScatterND`/`Trilu`, and the 1,500 x 1,500 ProbIoU matrix runs on every window.

### 3.2 YOLO26 `nms=False` (one-to-one) vs `nms=None` (one-to-many + numpy NMS)

| | `nms=False` | `nms=None` |
|---|---|---|
| Decode in numpy | confidence filter and canonical form only | plus ProbIoU NMS |
| Tunable `nms_threshold` | no (the head was trained to output one box per object) | yes |
| Cap | 300 per window, inside the graph | free |
| Cost | `TopK` in the graph: +5-9% at 2 threads, within run-to-run noise (4.2) | NMS cost grows with the square of the candidates (below) |
| Identical code for YOLO11 and YOLO26 | no | yes |
| Ultralytics 8.4.202 default | used only when `nms=False` is passed | **the default** for `predict`, `val` (also the validation during training) and `export` |
| Cross-window merge | still needed | still needed |

In the installed 8.4.202, every entry point selects the head with `end2end = (nms is False)`, and `nms` defaults to `None`: the
predictor ([V] `engine/predictor.py:475`), the validator, also inside training ([V] `engine/validator.py:172-173, 198`) and the
exporter ([V] `engine/exporter.py:731-733`). So the mAP that training logs for a YOLO26 fine-tune is the one-to-many + NMS
path, the same path as an `nms=None` export. Which head Ultralytics' published YOLO26 numbers use is not stated in the code [?].

- **Cross-window merging is needed either way.** The one-to-one head removes duplicates inside one window only. A bridge seen by
  two overlapping windows gives two boxes, and a bridge cut by a window edge gives pieces. NMS-free inference does not remove
  the map-space merge of `postprocessing.md`.
- **NMS cost** [M] (`parity_reinit.py`, numpy float64 Fast-NMS on random boxes): 300 candidates 7 ms, 1,000 126 ms, 3,000
  1.26 s, 6,000 5.5 s; 8,400 candidates took 13 s. The ProbIoU matrix is n² x 8 bytes (275 MB at 6,000). A window with a
  low threshold (0.01 for mAP) and 21,504 anchors would need 3.7 GB. **The decoder must cap the candidates** (top-k by score
  after the threshold, Ultralytics uses `max_nms` 30,000 and a 2 s time limit, [V] `utils/nms.py:23, 91`) or use greedy
  NMS, which costs n x kept. This is a `postprocessing.md` decision; it is listed here because it decides the CPU budget.
- **Recommendation [P].** Keep one decode path for both families: export **`nms=None`** for YOLO11 and YOLO26, and decode in
  numpy with a candidate cap. Keep `nms=False` for YOLO26 as a measured alternative in E8: if the one-to-one head scores
  better on bridges (to be checked on real weights, E3/E4), switch the YOLO26 export to it and skip NMS in `decode.py`, with
  the output layout chosen from the ONNX metadata (`end2end`).

### 3.3 What `research.md` says, checked

- Section 6.1-6.2 (input, output layout, angle ranges, `nms=False` layout `(1, 300, 7)`): **confirmed** by measurement.
- Section 6.2 says YOLO26 `nms=None` "returns the one-to-many output above, for NMS outside the graph": **confirmed**
  (`end2end: False` in the metadata, no `TopK`).
- Section 9.1 "Export ... `nms=None`. `onnx.checker`, then bytes": **confirmed**; add a check of the metadata `imgsz`,
  `task == "obb"` and `end2end` (2.2).
- Section 2 line numbers of `fair/serve/base.py` refer to the older branch copy; see 1.1.
- Section 2 says "every chip of the request's bbox is fetched ... into one folder": **true per input**; `predict` receives a
  dict `{input name: folder}` and reads `input_images["image"]`.

## 4. CPU time and memory

### 4.1 Machine and method [M]

- **CPU.** Intel Core i7-14650HX: 16 cores (8 performance + 8 efficiency), 24 logical processors; 32 GB RAM; Windows 11.
- **Runtime.** onnxruntime 1.31.1, `CPUExecutionProvider`, `inter_op_num_threads = 1` as in serving.
- **Script.** `time_ort.py`: one child process per configuration; two warm-up runs, then 3-10 timed runs (12 s budget);
  median reported. Peak working set of the whole process (Python + numpy + onnxruntime + session).
- **Random weights.** Time and memory do not depend on the weights, nor on the image content: there is no data-dependent
  branch in a `nms=None` graph.
- **Hybrid CPU caveat.** Unpinned 1- and 2-thread runs can land on efficiency cores. Some unpinned runs are 3-10x slower than
  the trend (marked * in 4.3). The reference numbers are therefore a second run with the threads pinned to performance
  cores (one thread per physical core, high priority). One single-thread run pinned to an efficiency core: 484-489 ms at 640
  against 170-174 ms on a performance core (2.8x).

### 4.2 Reference: threads pinned to performance cores (`results/timing_pinned.json`)

Median ms per window, batch 1, `ORT_ENABLE_ALL`, static export. **2 threads is the serving setting** (1.2).

| Model | S | 1 thread | **2 threads** | 4 threads | Peak memory (process) |
|---|---|---|---|---|---|
| YOLO11n | 640 / 1024 | | **33 / 92** | | 156 / 269 MB |
| YOLO26n | 640 / 1024 | | **29 / 74** | | 158 / 289 MB |
| YOLO11s | 640 | 174 | **95** | 52 | 257 MB |
| YOLO11s | 1024 | 485 | **250** | 141 | 477 MB |
| YOLO26s | 640 | 170 | **91** | 50 | 262 MB |
| YOLO26s | 1024 | 464 | **240** | 135 | 517 MB |
| YOLO11m | 640 / 1024 | | **281 / 854** | | 440 / 872 MB |
| YOLO26m | 640 / 1024 | | **312 / 825** | | 449 / 913 MB |

- **Threads.** 2 threads are 1.8-1.9x faster than 1, and 4 threads 1.7-1.8x faster than 2: the graph parallelises well, so
  `fair:cpu_limit` 4 with 4 threads would almost halve the time if ever needed. That needs `FAIR_KNATIVE_ONNX_THREADS` to follow
  the limit; the backend template fixes it at 2 for every model [V] (1.2).
- **Size.** 1024 costs 2.6-3.0x 640, close to the pixel ratio (2.56x). YOLO11 and YOLO26 differ by less than 5% at s and
  3-11% at m; at n, YOLO26n is 14-24% faster. The m models cost 3-3.4x the s models; n about 1/3.
- **Memory.** Under 1 GB for every model at 1024, including Python and numpy. The 3 GiB default leaves room for the mosaic
  (59 MB for 4 km² at 0.45 m, 5.4) and the decode. No `fair:memory_*` override is needed.

Variants, 2 threads pinned:

| Variant | ms per window | Against `nms=None` |
|---|---|---|
| YOLO26s `nms=False`, 640 / 1024 | 96 / 262 | +5% / +9% (unpinned run: -2% / +6%): no clear cost |
| `nms=True`, 640, YOLO11s / YOLO26s | 119 / 120 | +25-30%, on every window, whatever it contains |
| dynamic export, batch 4 at 640, per window | 96 (YOLO11s), 93 (YOLO26s) | same as batch 1: **batching gives nothing on CPU** |
| dynamic export, one 384 px window | 34 (YOLO11s), 33 (YOLO26s) | 2.8x cheaper than a 640 window, 7x cheaper than 1024 |
| `ORT_ENABLE_BASIC` instead of `ALL`, 1024 | 348 | +39% (the serving setting `ALL` is right) |
| `session.intra_op.allow_spinning = 0`, 1024 | 280 | +12% |

### 4.3 First run, unpinned (`results/timing_threads.json`, `timing_sizes.json`, `timing_variants.json`)

Median ms per window, batch 1, `ORT_ENABLE_ALL`:

| Model | S | 1 thread | 2 threads (fAIr setting) | 4 threads | default (all cores) | Peak memory |
|---|---|---|---|---|---|---|
| YOLO11s | 512 | 111 | 57 | 32 | 22 | 196 MB |
| YOLO11s | 640 | 170 | 90 | 50 | 35 | 257 MB |
| YOLO11s | 1024 | 1,336 * | 257 | 140 | 88 | 476 MB |
| YOLO26s | 512 | 109 | 58 | 31 | 21 | 201 MB |
| YOLO26s | 640 | 167 | 87 | 49 | 33 | 261 MB |
| YOLO26s | 1024 | 1,227 * | 247 | 135 | 87 | 517 MB |
| YOLO11n | 640 / 1024 | | 33 / 89 | | 15 / 37 | 156 / 269 MB |
| YOLO26n | 640 / 1024 | | 30 / 74 | | 19 / 41 | 157 / 288 MB |
| YOLO11m | 640 / 1024 | | 275 / 3,050 * | | 93 / 617 | 440 / 871 MB |
| YOLO26m | 640 / 1024 | | 279 / 2,078 * | | 98 / 246 | 449 / 912 MB |

The "default" column is onnxruntime's own thread count (all 16 physical cores here), what `FAIR_KNATIVE_ONNX_THREADS=0`
gives in fAIr-models' own template (1.2). A pod limited to 2 CPUs would be throttled with that many threads.

Variants, 2 threads unless stated (unpinned):

| Variant | ms per window | Note |
|---|---|---|
| dynamic export, batch 1 at 640 | 91 (YOLO11s), 92 (YOLO26s) | same as static (90 / 87): dynamic axes cost nothing |
| dynamic export at 1024 | 265 (YOLO11s), 244 (YOLO26s) | same as static |
| dynamic, batch 4 at 640, default threads | 38.7 / 32.4 per window | no gain over batch 1 (36.4 / 32.6) |
| FP16 graph (`quantize=16`), 640 | 113 | slower than FP32 (90); the file fails `onnx.checker` but onnxruntime loads it |
| graph optimisation `disable` / `basic` / `extended` / `all`, 640 | 118 / 117 / 113 / 90 | `ORT_ENABLE_ALL` is 24% faster than `basic` |
| session creation | 0.05-0.23 s | at a cold start, downloading the ONNX (10-81 MB) costs more than building the session |

### 4.4 YOLO26 `nms=False` and small windows [M]

`e2e_small.py`: the `TopK` of the one-to-one head has a constant `k = 300`. A dynamic `nms=False` graph runs at 128 px
(336 anchors) and above, and **fails below** (64 px: 84 anchors, 96 px: 189 anchors; onnxruntime: "k argument [300] should
not be greater than specified axis dim value"). A static graph is safe; a dynamic one needs windows of at least 128 px, or
an export with a smaller `max_det`.

## 5. Serving path design

### 5.1 Who does what [P]

```python
# pack: models/<pack>/pipeline.py
def predict(session, input_images, params, bbox=None):          # `bbox` in the signature: live serving forwards it
    from bd_hot import predict_session
    chips_dir = resolve_directory(input_images[IMAGE_INPUT])
    outputs = predict_session(session, chips_dir, params)       # preprocess + ONNX only, streamed
    return postprocess(outputs, params, bbox=bbox)              # bd_hot.postprocess_outputs (bbox edge rule) + fAIr properties
```

`run_inference` calls `predict` without `bbox` (None): the library must work without it. This is the deepforest_unet_tree
shape ([V] its `pipeline.py:83-90`), with `bbox` added as `yolo_swag_waste_grid_segmentation` does ([V] its
`pipeline.py:104-106`).

### 5.2 `predict_session` (built 2026-11-26: `src/bd_hot/serve.py`, `tests/test_serve.py`)

```python
def predict_session(
    session,                       # onnxruntime.InferenceSession, or a stub with get_inputs / get_outputs / get_modelmeta / run
    input_images: str | Path,      # folder of OAM-x-y-z chips (one input: the pack passes input_images["image"])
    params: Mapping | PreprocessParams | None = None,   # inference.* keys; None and {} give the defaults
) -> Iterator[WindowOutput]: ...

@dataclass(frozen=True)
class WindowOutput:
    raw: np.ndarray                # one window's output0, float32, the nms=None layout (1, 4 + nc + 1, N)
    window: WindowMeta             # x0/y0, size S, valid width/height in canvas pixels; window.mosaic is the MosaicMeta
    class_index: int               # the bridge class: 0 for a 1-class model, 8 for the 15-class DOTAv1 output
```

There is no `bbox` here: the edge rule works in map space, so the pack passes `bbox` to
`postprocess_outputs(outputs, params, bbox=bbox)`. The mosaic (EPSG:3857 origin and pixel size, zoom, centre latitude,
missing tiles) is `window.mosaic`, `S` is `window.size` and `nc` is `raw.shape[1] - 5`, so no separate model record is
needed.

Stages inside, in this order:

1. Model checks (below), before any chip is read.
2. `preprocess_windows`: list the chips and plan the mosaics (`preprocessing.md`). Windows lying only on missing tiles are
   not planned; `max_windows`, `max_upscale` and badly named chips raise here, at the call.
3. The returned generator renders the windows block by block (`max_mosaic_px`) and takes them one at a time.
4. Windows whose canvas pixels are all the pad grey 114 (fully transparent chips) are skipped.
5. `session.run([output name], {input name: (1, 3, S, S)})`, one window at a time: batching gave no CPU gain (4.2). A
   returned shape other than `(1, 4 + nc + 1, N)` raises.
6. Yield one `WindowOutput` per window. One INFO line per call (windows run, skipped, seconds in the model, seconds since the
   call), also when the consumer stops early; per-window lines at DEBUG.

Nothing is thresholded, suppressed or georeferenced. `postprocess_outputs` consumes the iterator, decodes each window as it
arrives (keeping only the few decoded boxes), then merges in map space.

**Time guard.** There is no runtime deadline: `params.py` has no key for one and the platform documents no limit for the
batch step (Q4). The time guard is `max_windows` (PROVISIONAL, derived from the 300 s request timeout), checked before any
window runs.

**Why an iterator, not a list.** A raw window output is 516 KB at 1024 (6 x 21,504 float32) and 202 KB at 640. A live
request has at most a few dozen windows (5.4), so a list would fit. But `run_inference` takes map requests of up to
5,000 km² (1.3, 1.4): at 0.45 m and 1024 px windows that is about 42,000 windows, so 22 GB of raw outputs, against a 2 GiB
default batch pod. An iterator keeps one mosaic block and one batch in memory on both paths, with the same code. The stage
split stays visible in `predict` (`postprocess(predict_session(...))`). Tests call `list(...)` on it.

**Model checks at the call** (built): `ValueError` with the found shape or metadata. Ultralytics writes every metadata value
as a string (`imgsz` `"[640, 640]"`, `names` `"{0: 'bridge'}"`, `end2end` `"False"`); a missing key skips its check.

| Check | Read from | Refused |
|---|---|---|
| One float32 input `[1, 3, S, S]`; batch, height and width may be dynamic | `session.get_inputs()` | two inputs, rank other than 4, channels other than 3, a static batch other than 1, another dtype |
| `S` | static height and width; when dynamic, the `imgsz` metadata | dynamic without `imgsz`; non-square |
| Task | `task` metadata | anything but `obb` |
| Output layout `(1, 4 + nc + 1, N)` with more anchors than channels | `session.get_outputs()[0]`; `end2end` metadata | `(1, 300, 7)` of `nms=False` or `nms=True` (static or dynamic batch), `end2end == "True"`, rank other than 3, a static batch other than 1, fewer than 6 channels (decided 2026-11-26) |
| Bridge class | the class named exactly `bridge` in `names`; the only class of a 1-class output (a warning if it has another name) | a multi-class output without `bridge`, or without `names`; `names` disagreeing with `nc` |
| Model GSD | `model_gsd_m` metadata, written by `bd_hot.export` (built 2026-11-26): the default of the request's `model_gsd_m`. A request that sets the key explicitly wins, with a warning when the two differ; without either, the `PreprocessParams` default | a value that is not a positive finite number |

`model_gsd_m` reaches inference through the ONNX because fAIr's promotion does not carry a fine-tuned
`training.model_gsd_m` to the local model (`fair_compliance.md` row 51). fAIr sends every **declared** `inference.*`
default with each request ([V] `fair/client.py:693` live, `fair/zenml/config.py:288` batch), so the metadata only takes
effect when the pack does not declare `inference.model_gsd_m`.

Both `nc = 1` (fine-tuned) and the 15-class DOTAv1 output (bridge = class 8, for the zero-shot baseline) are accepted, as
`research.md` 0.2 says; `WindowOutput.class_index` is passed to `decode_obb`. The session is never created or reconfigured
by the library on the serving path (`fair.serve.base.load_session` owns threads and optimisation).

**Smoke run with real sessions** [M] (scratch `build_serve/smoke_real_onnx.py`, `smoke_dyn_repeat.py`): the random-weight
exports of 2.1 on the 15 zoom-18 Freetown chips of fAIr-models `data/sample/train/freetown/oam`, default parameters
(0.45 m), sessions built as `load_session` builds them with 2 intra-op threads (this laptop, unpinned). YOLO26s 640: 8
windows, 0.75-0.89 s per call; YOLO26s 1024: 2 windows, 0.54 s; YOLO11s 640: 8 windows, 0.79 s. The `nms=False`, `nms=True`
and dynamic `nms=False` exports are refused at the call. The **dynamic** YOLO26s 640 export took 1.8-2.4 s for the same 8
windows (4 calls), against 0.73-0.89 s static, unlike 4.3: per window (`smoke_dyn_perwindow.py`, a warm session) it ran
86-102 ms for the first two windows, then 245-272 ms, while the static export stayed at 85-91 ms. The cause is not isolated
(the two files carry different random weights, so slow denormal arithmetic on some windows is possible) [?]: re-measure with
real weights before following R3.

### 5.3 Base model asset: one layout everywhere [P]

The DOTAv1 checkpoints have 15 classes, bridge = 8 (`research.md` 1, 9.2). The pack's base `model` asset and every fine-tune
should have the same ONNX layout, `nc = 1`, so `decode.py` handles one shape. YOLO class scores are independent sigmoids, so
keeping only channel 8 of the final class convolution (`cv3[i][-1]`, and `one2one_cv3` for YOLO26) gives exactly the DOTA
bridge score. The difference from Ultralytics' `predict(classes=[8])`: there an anchor whose best class is not bridge is
dropped before NMS; after slicing, it competes on its bridge score. E3 measures the effect [?].

### 5.4 Live request sizes [M]

`windows.py`; overlap set to S/4 for illustration only (`preprocessing.md` sets it). Banepa latitude (27.63°).

| Request | Chips | Ground extent | Windows at 0.3 m (S 640 / 1024) | 0.45 m | 0.6 m |
|---|---|---|---|---|---|
| CI smoke test, z18 | 42 (7 x 6) | 948 x 813 m | 42 / 16 | 20 / 9 | 9 / 4 |
| try-fAIr 5 x 5, z18 | 25 | 677 m | 25 / 9 | 9 / 4 | 9 / 4 |
| try-fAIr 5 x 5, z19 | 25 | 339 m | 9 / 4 | 4 / 1 | 1 / 1 |
| try-fAIr 5 x 5, z20 | 25 | 169 m | 1 / 1 | 1 / 1 | 1 / 1 |
| bbox 0.25 km², z18-z22 | 16 to 3,600 | 0.5 km | 16 / 4-9 | 9 / 4 | 4 / 1 |
| bbox 1 km², z18-z22 | 64 to 14,400 | 1 km | 49-64 / 25 | 25 / 9 | 16 / 4-9 |
| bbox 4 km², z18-z22 | 256 to 56,644 | 2 km | 196-225 / 81-100 | 81-100 / 36 | 49-64 / 25 |

- **The window count depends on the ground area and the model GSD, not on the zoom.** The zoom only changes the number of
  chips to download and resample (x4 per zoom level) and the margin from tile alignment.
- **The native mosaic does not fit in memory at high zoom.** For 1 km² at z22 it is 14,400 chips, 2.7 GB as uint8 RGB; for
  4 km², 10.6 GB. Each chip must be resampled to the model GSD as it is pasted (`research.md` 7.2 already says so); the
  mosaic at 0.45 m for 4 km² is 19.8 M pixels, 59 MB.
- **At z20 the try-fAIr grid (169 m) is smaller than one window** and shorter than many bridges. A static 1024 graph then runs
  mostly on padding (4.2: a 384 px window costs 34 ms against 250 ms for a padded 1024 one, with a dynamic export).

### 5.5 Edge cases [P unless marked]

| Case | Behaviour |
|---|---|
| No chip downloaded (live) | the server answers 422 before `predict` ([V] `base.py:198-202`) |
| Empty folder (batch) | `FileNotFoundError` with the folder name, as `spd-hot` `list_images` |
| Window only padding or missing tiles | not sent to the model; nothing yielded |
| `params` empty or `None` | defaults for every key; no key is required. The swag pack raises without `confidence_threshold` ([V] its `pipeline.py:116-117`); `bd-hot` must not |
| CI smoke-test params | `confidence_threshold` 0.5, `iou_threshold` 0.45, `min_class_value` 1 ([V] `smoke_test_inference_image.py:48-52`): accept `iou_threshold` as an alias of `nms_threshold` (as `spd-hot`, [V] `params.py:165-171`), ignore unknown keys |
| No bridge at the CI site | an empty FeatureCollection passes the smoke test ([V] `smoke_test_inference_image.py:70-76`) |
| Model is not OBB / wrong layout | `ValueError` naming the found shape and metadata; serving turns it into HTTP 500 with that message ([V] `base.py:211-213`) |
| Zoom below the model's useful range (14-17) | the mosaic is upsampled to the model GSD: it runs, but adds no detail [?] the pack's README should state the zoom range |

### 5.6 Time budget of a request [M]

Model time = windows (5.4) x time per window at 2 threads pinned to P-cores (4.2). YOLO11s and YOLO26s differ by < 5%.

| Request | Windows, S 640 / 1024 at 0.45 m | s model, 640 / 1024 | at 0.3 m: windows | s model, 640 / 1024 |
|---|---|---|---|---|
| try-fAIr 5 x 5, z20 | 1 / 1 | 0.1 / 0.25 s (0.03 s with a 384 px dynamic window) | 1 / 1 | 0.1 / 0.25 s |
| try-fAIr 5 x 5, z19 | 4 / 1 | 0.4 / 0.25 s | 9 / 4 | 0.9 / 1.0 s |
| try-fAIr 5 x 5, z18 | 9 / 4 | 0.9 / 1.0 s | 25 / 9 | 2.4 / 2.3 s |
| CI smoke test, z18 | 20 / 9 | 1.9 / 2.3 s | 42 / 16 | 4.0 / 4.0 s |
| bbox 4 km² | 81-100 / 36 | 8-10 / 9 s | 196-225 / 81-100 | 19-21 / 20-25 s |
| map request 5,000 km² (batch) | about 42,000 windows of 1024 at 0.45 m | about 2.9 h | | |

- **Live requests are far inside the 300 s limits** (Knative, try-fAIr): about 1-4 s of model time with an s model. An
  m model is 3-3.4x slower (0.83-0.85 s per 1024 window: 7.6 s for the CI smoke test, 30 s for 4 km² at 0.45 m) and still
  fits.
- **The model is not the bottleneck of a live request.** Downloading 25-42 chips, and for large high-zoom requests thousands
  of them, is. It was not measured here (no network use) [?].
- **This laptop's P-cores are faster than a typical server vCPU** [?]; the times above are a lower bound for the pod (Q3).
- **Batch map requests run for hours** on one 2-CPU pod with an s model. The ZenML step has no known time limit (Q4).

## 6. Parity and verification plan (E8) [P]

### 6.1 Levels

| Level | Compares | Inputs | Pass |
|---|---|---|---|
| 1. Graph | PyTorch model (fused, export mode) vs ONNX, raw output | the same window tensors | boxes <= 1e-3 px, scores <= 1e-4, angle <= 1e-5 rad (measured worst: 6.1e-5, 6.4e-6, 2.4e-7) |
| 2. Decode | `bd_hot` numpy decode vs `ultralytics.utils.nms.non_max_suppression(rotated=True)` | the same raw output | same count; every box matched; corners within 1e-3 px; scores within 1e-6 (measured: identical sets, 6.1e-5 px) |
| 3. Predictor | `YOLO(pt).predict(window, imgsz=S, conf=c, iou=i, max_det=300)` vs preprocess -> ONNX -> decode | >= 50 real windows (with and without bridges) at two GSDs | same count per window; ProbIoU >= 0.99 for matched pairs; score difference <= 1e-4 |
| 4. Serving | the pack's `predict` with a real session | the CI bbox | a FeatureCollection; same features as level 3 after georeferencing |

Rules for level 3, from the installed source:

- **Colour order.** The predictor takes numpy arrays as **BGR** uint8 and flips them to RGB itself ([V]
  `engine/predictor.py:187-202`). Pass `window[..., ::-1]`, or the comparison silently swaps red and blue.
- **No letterbox.** Give windows of exactly `S x S` with `S` a multiple of 32, so `LetterBox` changes nothing ([V]
  `engine/predictor.py:233-241`). Resampling is tested apart (`preprocessing.md`): Ultralytics resizes with
  `cv2.INTER_LINEAR` and pads with 114 ([V] `data/augment.py:1713-1714`), `bd-hot` resizes with Pillow.
- **Head.** With 8.4.202 `nms=None` selects the one-to-many head (3.2). For a YOLO26 `nms=False` export, call
  `predict(..., nms=False)`.
- **Thresholds.** Set `conf`, `iou` and `max_det` explicitly (defaults: predict `conf` 0.25, `iou` 0.7, `max_det` 300, [V]
  `cfg/default.yaml:55-57`).
- **Compare corners, not `xywhr`.** `(w, h, θ)` and `(h, w, θ + π/2)` are the same box; Ultralytics does not canonicalise
  ([V] `research.md` 6.3). Compare sorted corner sets or ProbIoU.
- **Fast-NMS is not greedy NMS.** A box suppressed by a box that is itself suppressed still suppresses others ([V]
  `utils/nms.py:222-228`). If `bd-hot` uses greedy NMS (cheaper, 3.2), level 2 becomes "within tolerance" and E8 reports the
  difference in count.

### 6.2 Offline unit tests in `bd-hot` (no download)

| Test | Fixture | Extra |
|---|---|---|
| Plumbing, window order, skipped empty windows, model checks | a stub session: `get_inputs()` -> name `images`, shape `[1, 3, S, S]`; `get_modelmeta()`; `run()` returns a crafted `(1, 6, N)` array | core |
| A real onnxruntime session | a tiny graph built with `onnx.helper` at test time (`images` `[1, 3, 64, 64]` -> `output0` `[1, 6, 84]`, 84 = 64 + 16 + 4 anchors) | `infer`, `test` |
| Tensor contract | a pure-red window: channel 0 = 1.0; float32; `[0, 1]`; padding = 114/255 | core |
| Export and metadata | **built** (`tests/test_export.py`): random yolo26n-obb and yolo11n-obb checkpoints (nc 1 and the 15 DOTA classes) built from the YAMLs, exported with `export_onnx_bytes` at 64 and 96 px; shapes, opset 18, Ultralytics' metadata and `model_gsd_m` read back through onnxruntime (about 1-1.5 s per export, no weights) | `train`, skipped without Ultralytics |
| Parameters | `None`, `{}`, the CI smoke-test dict, aliases | core |

Fresh random weights tie every score (2.5): a test of the one-to-one output must not depend on row order.

## 7. Test-time augmentation [P / ?]

- **Not available from Ultralytics for OBB.** `augment=True` falls back to single-scale for any head that is not exactly
  `Detect`, and for end-to-end heads ([V] `nn/tasks.py:596-598`). On ONNX it is ignored ([V] `engine/predictor.py:340-345`).
- **What `bd-hot` could do.** On square windows, the 8 rotations and flips by 90° are exact (no resampling). Map each
  output back (centre transform; angle `θ -> θ ± π/2` or `-θ`), then suppress duplicates with the same ProbIoU NMS.
- **Cost.** k passes per window: x4 (rotations) or x8 (all 8). With the times of 4.2, x4 still fits every live request
  (try-fAIr z18: 1 s -> 4 s; CI smoke test: 2.3 s -> 9 s), but a 5,000 km² batch request grows from about 3 h to 12 h.
- **Gain: unknown for bridges [?].** The published gains on DOTA mix multi-scale training and testing (bridge AP +2 to +6 in
  `research.md` 5.2), so they do not isolate test-time augmentation.
- **Proposal.** Not in v1. Measure in E4: AP and axis F1 with and without x4 rotation on the validation windows. Add an
  `inference.tta` key only if the gain exceeds the run-to-run noise.

## Recommendations for bd-hot

| # | Recommendation | Tag | Section |
|---|---|---|---|
| R1 | Export with `nms=None` for YOLO11 and YOLO26 (level 2): one raw layout `(B, 6, N)`, one numpy decode. Reject `nms=True` | [P] | 2, 3 |
| R2 | Keep YOLO26 `nms=False` as the alternative measured in E3/E4 (Q1). The library decodes only `nms=None` (decided 2026-11-26), so that comparison gets its own decoding in `research/` | [P] | 3.2 |
| R3 | Export `dynamic=True` (batch, height, width): same speed at batch 1, and a mosaic smaller than `S` runs one window of its own size (a multiple of 32) instead of a padded `S x S` one (34 ms at 384 px against 250 ms at 1024). Run batch 1 (batching gave no CPU gain). With `nms=False`, keep windows >= 128 px (`TopK` k = 300 needs >= 300 anchors). The STAC `mlm:input` still declares `[-1, 3, S, S]`: fAIr reads `chip_size` from its last value ([V] `model.md:1070-1077`; swag declares its 128 px model input, not the 256 px chip) | [P] / [M] | 4 |
| R4 | `export.py`: `onnx.checker`, then check the metadata (`task == "obb"`, `imgsz`, `end2end`, `names == {0: "bridge"}`), return bytes. **Built 2026-11-26**: `export_onnx_bytes(checkpoint, *, model_gsd_m, imgsz=None)` exports `nms=None`, static `S`, batch 1, CPU, onnxslim; runs `onnx.checker`, adds `model_gsd_m` to the metadata, then loads the bytes in onnxruntime and passes them through `predict_session`'s model checks (a 15-class DOTA checkpoint is accepted too) | built | 2.2, 5.2 |
| R5 | One base layout, `nc = 1`: slice DOTA class 8 out of the class head for the base `model` asset | [P] | 5.3 |
| R6 | `predict_session(session, input_images, params=None)` yields one `WindowOutput(raw, window, class_index)` per window; no threshold, no NMS, no georeferencing; skips windows that are only padding; `bbox` goes to `postprocess_outputs` (built 2026-11-26) | [P] / built | 5.2 |
| R7 | Never build the native-resolution mosaic: resample each chip as it is pasted, block by block (with `preprocessing.md`) | [M] | 5.4 |
| R8 | Cap the NMS candidates in `decode.py` (top-k after the threshold, or greedy NMS): Fast-NMS on 6,000 candidates takes 5.5 s and 275 MB | [M] | 3.2 |
| R9 | Parameters: no key required; `iou_threshold` and `nms_thresh` as aliases of `nms_threshold`; unknown keys ignored (the CI smoke test sends `min_class_value`) | [V] / [P] | 5.5 |
| R10 | `infer` extra: `onnxruntime>=1.24.4,<1.29`, as `fair-py-ops`; no OpenCV, no torch in core or `infer`; core numpy and Pillow (both already in the inference image; the built preprocessing needs no rasterio or pyproj) | [V] / [P] | 1.5 |
| R11 | Do not touch session options in the library; serving sets `ORT_ENABLE_ALL` and 2 threads. The pack needs no `fair:cpu_*` / `fair:memory_*` override for s or m | [M] / [P] | 4 |
| R12 | Tests: stub session (core), tiny `onnx.helper` graph (`infer`), yaml-built 64 px export (`train`, skipped without Ultralytics); E8 levels 1-3 with the rules of 6.1 | [P] | 6 |
| R13 | No test-time augmentation in v1; measure x4 rotations in E4 | [P] | 7 |

## Open questions

| # | Question | What settles it |
|---|---|---|
| Q1 | Is YOLO26's one-to-one head (`nms=False`) better or worse than one-to-many + NMS on bridges? | E3/E4 on real weights: AP and axis F1 for both exports of the same checkpoint |
| Q2 | Why did the `nms=True` graph keep far fewer boxes than Ultralytics' NMS (2.5)? | Repeat `parity_reinit.py` with real weights; only matters if someone proposes `nms=True` |
| Q3 | The real CPU of the serving nodes (model, clock, AVX-512/VNNI) | HOT infrastructure team; or time `/predict` on the staging service |
| Q4 | Is there a time or memory limit for the batch `run_inference` step besides the 2 GiB default and 2 retries? | `fair/zenml/config.py` shows none; ask the platform team (a 5,000 km² map request is hours of CPU) |
| Q5 | Does `download_tiles(bbox=...)` with a bbox exactly on tile edges (try-fAIr grid) fetch 5 x 5 or 6 x 6 chips? `mercantile.tiles` moves the east and south edges in by 1e-11° ([V] `mercantile/__init__.py:60, 543` in `fAIr-utilities/.venv`), so exact edges give 5 x 5; a west or north edge computed a hair outside the tile in the browser would add a row or column | one live request against staging, or `get_tiles` on a bbox built as the frontend builds it |
| Q9 | Will a dynamic ONNX (R3) pass the pack's STAC and integration checks, which read `mlm:input` `[-1, 3, S, S]`? | the onboard-model validation ladder (E9) |
| Q6 | Slicing DOTA class 8 out of the 15-class head vs `predict(classes=[8])` (5.3) | E3 |
| Q7 | Gain of x4 rotation test-time augmentation for bridges | E4 |
| Q8 | `model_gsd_m` and `S` | E3/E4 (`preprocessing.md`); they set the window count and so the time of every request |

## Sources

Local code read (paths from `HOTOSM/`):

- `fAIr_repos/fAIr-models` (branch `develop`): `fair/serve/base.py`, `fair/infra/knative.py`, `fair/infra/knative-service.yaml`,
  `fair/zenml/config.py`, `fair/utils/data.py`, `fair/client.py`, `fair/schemas/v1.0.0/base-model/schema.json`, `pyproject.toml`,
  `docs/contributing/model.md` (Inference flow, Dockerfile), `models/*/Dockerfile`, `models/yolo_swag_waste_grid_segmentation/{pipeline.py,README.md}`,
  `.github/workflows/build-model-images.yml`, `scripts/smoke_test_inference_image.py`, `infra/manifests/{knative-serving.yaml.gotmpl,fair-backend.yaml}`.
  Branch `models/deepforest_unet_tree` (`git show`): `models/deepforest_unet_tree/{pipeline.py,Dockerfile}`.
- `fAIr_repos/fAIr` (branch `develop`): `backend/modelregistry/knative-service.yaml`, `backend/config/env.py`,
  `backend/predictions/{serializers,tasks}.py`, `frontend/src/features/try-fair/{api/stac.ts,utils/common.tsx,utils/tile-math.ts}`,
  `frontend/src/config/index.ts`, `frontend/src/features/start-mapping/components/header/model-action.tsx`.
- `fAIr_repos/geomltoolkits/geomltoolkits-2.1.0`: `downloader/tms.py`, `pyproject.toml`.
- `fair_models/swimming_pool/spd-hot/src/spd_hot/{serve,export,decode,params}.py`.
- Ultralytics 8.4.202 (`HOTOSM/.venv`): `engine/{exporter,predictor,validator,model}.py`, `nn/modules/head.py`, `nn/tasks.py`,
  `utils/{tal,nms,metrics}.py`, `utils/export/engine.py`, `models/yolo/{detect,obb}/predict.py`, `data/augment.py`,
  `cfg/default.yaml`, `cfg/models/26/yolo26-obb.yaml`.

External:

- Knative Serving defaults: <https://knative.dev/docs/serving/configuration/config-defaults/> (`revision-timeout-seconds` 300,
  `max-revision-timeout-seconds` 600).
- PyPI JSON: <https://pypi.org/pypi/geomltoolkits/2.1.2/json>, <https://pypi.org/pypi/onnxruntime/1.28.0/json>,
  <https://pypi.org/pypi/opencv-python-headless/json>.

Measurements (scratch, not in the repo), in the scratch folder named at the top:

| Script | Output |
|---|---|
| `export_contract.py` | `onnx/*.onnx` (22 exports), `results/contract.json`, `results/export_log.txt` |
| `parity_reinit.py` | `onnx/reinit_*.onnx`, `results/parity_reinit.json`, `results/parity_log.txt`, `results/parity_log2.txt` (the second run, with spread logits, is the one reported) |
| `time_ort.py` | `results/timing_{threads,sizes,variants,pinned}.json` and `*_log.txt` |
| `windows.py` | `results/windows.json` |
| `e2e_small.py` | `results/e2e_small.json` |
