# bd-hot: fAIr compliance of the bridge design

Validation of `docs/research.md` (the bridge OBB design) against the real fAIr-models contract: code, validators, schemas,
CI and reference packs. Research only; nothing in fAIr-models or any library was changed. Written 2026-11-25/26.

Tags: **[V]** verified (file:line), **[M]** measured or run (command named), **[P]** proposal, **[?]** open.

---

## Summary

- **The design fits the platform.** Nothing in fAIr forbids mosaic + window inference inside `predict` (`yolo_swag` does it), LineString training labels (`fair:label_geometry_types`), or oriented boxes as `Polygon` features. A draft bridge STAC passes develop's validators [M 3.1].
- **The contract is `develop` (`cef0147`)**, 40 commits newer than every reference branch. Under develop all three reference branches fail (no `sample/`), and `deepforest_unet_tree`'s `fair:`-prefixed metric keys would fail promotion [M H, H2].
- **Design changes:** drop the `label` property; add `fair:label_geometry_types ["polygon","line"]`, `fair:osm_tags {"bridge":["*"],"man_made":["bridge"]}`, `providers`, `raster:bands` on model assets, a hosted base ONNX (`model` asset is required), a `sample/` dataset; use `:latest` tags (`test-model.yml` now rejects `:dev`).
- **Risks:** the integration test needs ≥ 1 feature after one epoch at confidence 0.0 (cap candidates before ProbIoU NMS); zoom-22 raw chips of a 0.8 km box are 1.83 GB (resize per chip, area guard); a fine-tuned `model_gsd_m` never reaches inference (promotion; library fix built 2026-11-26: the ONNX carries it, row 51).
- **`chip_size` is not auto-injected** on develop (the docs say it is). Declare `mlm:input` as the real ONNX window `[-1,3,S,S]`.
- **Blockers:** a hosted one-class base model (E3/E4), a sample scene with mapped bridges, licence D1 (upstream precedent: `other` with two licence links), GPU limits D8, serving limits and timeouts (Q1-Q3).

---

## 1. Compliance matrix

Status: **OK** (the design meets it), **gap** (the design must change or add something; no platform change needed),
**blocker** (cannot pass until an outside input arrives), **unknown** (the repo does not say). "Design" = `research.md`.

### 1.1 Pack files, pipeline and steps

| # | Requirement | Source | Bridge design | Status | Action |
|---|---|---|---|---|---|
| 1 | Folder `models/<name>/`, lowercase, valid package | `model.md:186-187` | `models/yolo11s_obb_bridges/` (or `yolo26s_...`, D2) | OK | |
| 2 | `pipeline.py`, `README.md`, `stac-item.json`, `tests/test_steps.py`; `Dockerfile` for CI | `model_validator.py:11-12`; `detect_models.py:58-69` | planned (`research.md` 13) | OK | add `tests/conftest.py`, `Dockerfile.dockerignore`, `__init__.py` files as the references |
| 3 | `sample/` dataset (chips + labels + STAC, < 5 MiB) for a trainable pack | `validate_stac_items.py:14-40,53-54`; `model.md:131-149` | not in the design | **gap** | build with `fair dataset build --from-preview ... --geometry-type line` at a preview with mapped bridges; exclude `sample/` in `Dockerfile.dockerignore` |
| 4 | `training_pipeline`, `inference_pipeline` (`@pipeline`), `split_dataset` (`@step`), exact argument names | `model_validator.py:9-10`; `model.md:250-285` | reference layout | OK [M G1] | |
| 5 | `preprocess`, `postprocess`, `predict` exported, wired from STAC | `model.md:240-248,1074-1082` | `predict` = `bd_hot.predict_session` → pack `postprocess` | OK | `postprocess(raw_output, params)` as `deepforest_unet_tree/pipeline.py:64-80` |
| 6 | `predict(session, input_images, params)` → FeatureCollection; optional `bbox` | `model.md:510-525`; `serve/base.py:203-206,220` | yes, with `bbox` filter on box centres | OK | |
| 7 | `trained_model_artifact` read by promotion as one `checkpoint.pt` | `promotion.py:40-41,219-222`; `materializers.py:44-64` | `.pt` bytes | OK | `@step(output_materializers={"trained_model_artifact": CheckpointBytesMaterializer})`, return the Ultralytics `.pt` bytes: `bd_hot.train.train(...).checkpoint` (built 2026-11-26; windows and run folder removed inside the call) |
| 8 | `onnx_model` as **bytes**, checked with `onnx.checker` | `model_validator.py:93-97`; `model.md:455-491` | `export(format="onnx", nms=None)`, checker, bytes | OK | `ONNXMaterializer`; external data folded in (as `yolo_swag export_onnx`). Built 2026-11-26: `bd_hot.export.export_onnx_bytes(trained_model, model_gsd_m=...)` returns bytes (ONNX uses external data only above 2 GB; the s graph is 37 MB, `inference.md` 2.4) |
| 9 | `metrics` returned and logged; keys = `fair:metrics_spec` | `promotion.py:213-216`; `validators.py:414-423` | `precision, recall, f1, line_f1, map50` | OK [M F1] | return all five, `0.0` on an empty val split [M F2] |
| 10 | `split_info` with `strategy, val_ratio, seed, train_count, val_count, description`; `fair/split` metadata | `model.md:342-386`; `promotion.py:210` | spatial block split | OK | log without chip lists, as `deepforest_unet_tree/pipeline.py:124-126` |
| 11 | `run_inference` step returning `predictions` | `client.py:860`; `config.py:323-325` | as reference | OK | |
| 12 | Each step is its own pod; nothing shared on disk | workspace `CLAUDE.md`; `model.md:306-314` | training windows in a temp folder of `train_model` | OK | `evaluate_model` rebuilds its val windows from the dataset; `split_info` carries chip names only |
| 13 | Paths through `fair.utils.data` (`resolve_directory`, `resolve_path`) | `data.py:107-160`; `model.md:638-643` | yes | OK | also in `predict` (batch inputs may be `s3://`), labels given as file or folder (`deepforest_unet_tree/pipeline.py:24-28`) |
| 14 | Heavy imports inside functions; inference image torch-free | `model.md:662-671`; workspace `CLAUDE.md` | core torch-free | OK | `pipeline.py` top level imports only `zenml`, `fair.*` |

### 1.2 STAC item

| # | Requirement | Source | Bridge design | Status | Action |
|---|---|---|---|---|---|
| 15 | Extensions: MLM 1.5.1, version, classification, file, raster, **datacube**, fAIr base-model v1.0.0 | `constants.py:3-30`; `model.md:98-106` | not specified | OK | as section 7 |
| 16 | `providers` (required on develop) | `base-model/schema.json:41` | not in design | **gap** [M B8] | Ultralytics (producer, licensor), bd-hot author (processor), HOTOSM (host) |
| 17 | `mlm:framework` in {PyTorch, TensorFlow, scikit-learn} | `schema.json:304-307` | Ultralytics | OK | `PyTorch` [M B14] |
| 18 | `mlm:input`: 3 RGB bands, float32, `pre_processing_function`; shape free to the validators | `model.md:1074-1077`; [M B5] | ONNX window `S` (640 or 1024) | OK | declare `[-1, 3, S, S]` (the real ONNX input, as the pool pack's `[1,3,512,512]`); do not declare `chip_size` (row 34) |
| 19 | `mlm:output` raw entry with `classification:classes`; **first** output gives `num_classes` | `schema.json:338-369`; `config.py:35-39` | one class `bridge` | OK | raw entry lists only `bridge` (nc = 1); shape `[-1, 6, 21504]` at 1024 for YOLO11, `[-1, 300, 7]` for YOLO26 `nms=False` |
| 20 | Prediction output with `variables`, `["batch","variables"]`, classes | `model.md:98-124` | `confidence, class, label` (+ D4) | **gap** | drop `label` (row 21); `post_processing_function` → `pipeline:postprocess` or `pipeline:predict` (both used) |
| 21 | No property repeating the class (no class name) | `model.md:107-109`; develop `deepforest_tree` | `label: "bridge"` | **gap** | remove `label`; the validator would accept it if declared [M B2b, E2], but upstream removed it |
| 22 | `confidence` variable with extent `[0, 1]` | `validators.py:117-126` | yes | OK [M B3] | |
| 23 | Each variable in `cube:variables`; each feature carries each declared variable | `validators.py:129-138,376-392` | D4 optional fields | OK if declared | write `length_m`, `width_m`, `bearing_deg` on **every** feature or do not declare them [M E3] |
| 24 | `cube:dimensions.features` geometry `Polygon` | `model.md:116-124` | Polygon (4 corners) | OK | |
| 25 | Class value and label equal to pack constants (test) | workspace `CLAUDE.md`; pool pack `test_steps.py:255-262` | `{"name": "bridge", "value": 1}` | OK | test both outputs and `cube:variables.class.values` |
| 26 | Keywords: feature, task, exactly one geometry | `model.md:935-943`; `keywords.json` (`*`) | `bridge, object-detection, polygon` | OK | |
| 27 | `fair:label_geometry_types` to train on LineString ways | `validators.py:245-259`; `model.md:945-959` | ways as labels, not declared | **gap** [M C1, C5] | `["polygon", "line"]` |
| 28 | `fair:osm_tags` on the class (sample build and label matching) | `model.md:961-985`; `cli.py:173-175`; `label_classes.py:53-97` | not declared | **gap** [M D2, D3] | `{"bridge": ["*"], "man_made": ["bridge"]}`; drop `bridge=no`, lifecycle values etc. **inside the pipeline** from `tags` |
| 29 | `fair:metrics_spec` (trainable), bare keys | `schema.json:15-18`; lesson `:37` | five bare keys | OK | do **not** copy `deepforest_unet_tree`'s `fair:`-prefixed keys [M H2] |
| 30 | `fair:split_spec` | `schema.json:177-197` | spatial | OK | block side in metres (`block_m`), since a tile count is a different ground size at each zoom [P] |
| 31 | `mlm:hyperparameters` + `fair:hyperparameters_spec` for every key | `validators.py:426-459`; `schema.json:370-379` | section 12 keys | OK [M B7] | ranges for epochs/batch need D8 (row 47) |
| 32 | Compulsory keys | `schema.json:372` (only `inference.confidence_threshold`); `model.md:1014-1022,1056-1065` (four + `val_ratio`, `split_seed`) | all present | OK | declare all six anyway |
| 33 | Live params not validated; smoke test sends `iou_threshold`, `min_class_value` | `serve/base.py:91-125`; `smoke_test_inference_image.py:48-52` | parsers tolerate `None`/missing | OK | ignore unknown keys; decide whether `iou_threshold` is an alias of `nms_threshold` |
| 34 | `chip_size` "auto-injected" | `model.md:506,1070` vs `config.py:152-269` | design reasons about it | OK | not injected on develop; nothing to break; do not declare it |
| 35 | `fair:preview`: centre, zoom (0-24 in schema), imagery | `schema.json:204-282`; `serve/base.py:31-32` | recommended 18-19 | OK | `recommended` 18 or 19, `max` 22, `min` from E3 [?]; centre on mapped bridges (row 3) |
| 36 | Licence: one value of the enum; `other` + `rel: license` links | `schema.json:391-406`; `model.md:159-182` [M B1] | D1 open | **blocker (decision)** | see 2.9 |
| 37 | `checkpoint`: https, `torch.save`, `raster:bands` | `schema.json:56-76`; MLM 1.5.1 [M A0] | commit-pinned HF `.pt` | OK | add `raster:bands`; HF `resolve/<sha>/` |
| 38 | `model` (ONNX) asset, https, required | `model_validator.py:142-146` | not in the design | **gap** | publish the base ONNX next to the checkpoint, same commit |
| 39 | `source-code`, `readme` absolute URLs; `mlm:inference` | `schema.json:51`; `model.md:1225-1232` | | OK | |
| 40 | `mlm:training` = `ghcr.io/hotosm/fair-models/<pack>:latest` | `test-model.yml:88-90` | `:dev` until merged | **gap** | `:latest` and `:latest-inference` like every develop pack (2.8, Q4) |
| 41 | `fair:cpu_*`, `fair:memory_*` within 100m-4 CPU, 0.5-16 Gi | `schema.json:435-458`; `validators.py:54-68` | not set | **unknown** | measure the Banepa and zoom-22 requests first, then set [M B11] |

### 1.3 Runtime, data and CI

| # | Requirement | Source | Bridge design | Status | Action |
|---|---|---|---|---|---|
| 42 | Live request: all chips of the bbox at one zoom 14-22, one folder | `serve/base.py:105-115,142-156,198-206` | mosaic + windows in `predict` | OK | precedent `yolo_swag` mosaics in `predict` (`pipeline.py:104-191,233-258`) |
| 43 | Chip names and CRS | geomltoolkits `tms.py:112,126,141-161` | parse `OAM-x-y-z`, georeference from tile indices | OK | missing tiles leave holes; non-GeoTIFF tile bytes stay un-georeferenced, which tile-index georeferencing avoids |
| 44 | Serving memory and time | `knative-service.yaml:18,41-47`; `client.py:669` | `max_mosaic_px` guard | **unknown** | per-chip resize (zoom 22 raw = 1.83 GB for 0.8 km, [M] 3.2); ask Q1-Q3 |
| 45 | Integration test: ≥ 1 feature after 1 epoch at confidence 0.0 | `test_integration.py:118-141` | `min_length_m`, merge, bbox filter | **gap (risk)** | defaults that keep boxes (`min_length_m` 0); **cap candidates before ProbIoU NMS**: 21,504 anchors pass at confidence 0, and a full pair matrix is 21,504² ≈ 462 M entries (1.85 GB float32) per window [P] |
| 46 | CI smoke test on Banepa, zoom 18 | `build-model-images.yml:156-185` | | OK | an empty result passes (2.8); 16 windows at GSD 0.3 m, S = 1024 [M] |
| 47 | GPU training: `mlm:accelerator cuda` on `mlm:training`; limits undocumented | `model.md:1208-1211`; `config.py:136-151` | D8 | **blocker (numbers)** | ask the real GPU memory and time limits before setting `epochs`/`batch_size` caps |
| 48 | CPU training in CI: default 2/2.5 Gi, Kind 4/5 Gi, `FAIR_FORCE_CPU=1` | `config.py:64-67`; `test-model.yml:110-114` | windows of 1024 px | **unknown** | tests use small chips and a small `S` override inside tests; Kind run trains 2 epochs at batch 2 on the sample |
| 49 | Dataset compatibility with LineString labels | `validators.py:262-306` | ways buffered to boxes | OK [M C1] | one geometry per dataset: line **or** polygon datasets, never mixed (`datasets.py:159-182`) |
| 50 | OSM `tags` reach the pipeline; own labels keep only `class` | `datasets.py:85-99,159-182` | width from `width`, `lanes`, road class | OK for OSM | own-label datasets fall back to the default width per class |
| 51 | `inference.model_gsd_m` of a local model comes from the base | `promotion.py:241-246`; declared `inference.*` defaults are sent with every request: `client.py:693` (live), `zenml/config.py:288` (batch) | GSD may be tuned | **library built, pack rule** | built 2026-11-26: `bd_hot.export` writes `model_gsd_m` into the ONNX metadata and `predict_session` uses it when the request does not set the key (explicit wins, with a warning). Because fAIr sends every declared `inference.*` default, the pack must declare `model_gsd_m` only as `training.model_gsd_m`, **not** as `inference.model_gsd_m`; otherwise the base default overrides the metadata. The alternative stays `min = max` (non-tunable). `S` is read from `session.get_inputs()[0].shape` (built) |
| 52 | Dockerfile: five stages, `uv pip`, distroless inference, entrypoints | `model.md:645-683` | `bd-hot[train]` / `bd-hot[infer]` | OK | as the pool pack: CUDA torch first, `libgl1 libglib2.0-0` in runtime, no OpenCV in inference, `onnxruntime<1.29`, `FAIR_PY_OPS_VERSION` ≥ 0.3.34 |
| 53 | README sections, prose only, licence matches | `model.md:1250-1281` | | OK | include the DOTA/GLH data terms and the zoom limits |
| 54 | Network metrics (APLS/TOPO) outside the pack | design 10.2 | offline only | OK | |

---

## 2. Findings

### 2.0 Which fAIr-models is the contract [V]

| Fact | Evidence |
|---|---|
| The checkout is on `develop` at `cef0147` (2026-11-17), fast-forwarded on 2026-11-25 22:00. It is **not** on `models/deepforest_unet_tree`. | `git reflog`: `checkout: moving from models/deepforest_unet_tree to develop`, then `pull: Fast-forward` |
| `develop` is 40 commits ahead of the base of every feature branch (`b0c05be`). Those 40 commits change the contract: sample datasets per pack, label-class matching, compulsory `confidence`, CPU/memory limits in the schema, schema v1.1.0 removed. | `git log b0c05be..develop`; `git diff --stat b0c05be develop` (30 platform files) |
| Only schema **v1.0.0** exists on `develop`; `v1.1.0` exists only on the old feature branches (removed in `8f5e429`). | `fair/schemas/__init__.py:9-13`; `git ls-tree` per branch |
| `models/deepforest_unet_tree` (888b90f, 2026-11-25) is 3 commits ahead and 40 behind `develop`. | `git rev-list --count` |
| The YOLO pool pack is on branch `models/yolov11-swimming-pools` (74122aa), not on `models/yolo11m_swimming_pools` (that branch has no pack; its worktree `fAIr-models-spd` is gone, `git worktree list` says "prunable"). | `git ls-tree`, `git worktree list` |

**Rule used here:** `develop` (working tree) is the contract. Reference branches are read with `git show` and judged against
`develop`. Line numbers quoted by `research.md` for `fair/serve/base.py` (29-30, 193, 207) are stale: zoom bounds are now
lines 31-32, bbox forwarding 203-206.

### 2.1 Pack files and AST checks [V]

- `fair/utils/model_validator.py:11` requires `pipeline.py`, `README.md`, `stac-item.json`.
- `:9-15`: `training_pipeline`, `inference_pipeline` (`@pipeline`), `split_dataset` (`@step`), and the four tests
  `test_split_dataset`, `test_train_model`, `test_evaluate_model`, `test_export_onnx` in `tests/test_steps.py`.
- `:93-99`: `export_onnx` annotated `str` is an error; `train_model` annotated `str` is an error.
- `:142-146`: **the `model` (ONNX) asset is required, with an https href, for every pack**, although
  `docs/contributing/model.md:1161` calls it optional for base models. The bridge pack must publish its base ONNX
  (commit-pinned Hugging Face URL).
- `.github/scripts/detect_models.py:58-69`: CI builds a pack only if it has a `Dockerfile`; it fails without `README.md`
  or `stac-item.json`.

### 2.2 Sample dataset (new on develop) [V]

- A trainable pack must ship `models/<pack>/sample/` with `stac-item.json`, `.tif` chips and a labels file, under 5 MiB:
  `scripts/validate_stac_items.py:14-40`.
- The sample is checked with `validate_item`, `validate_compatibility(model, sample)` and `adapt_features` (labels must
  map to the model classes): `:22-36`.
- Built with `fair dataset build --from-preview models/<pack>/stac-item.json --out models/<pack>/sample`
  (`docs/contributing/model.md:131-149`), an 8 x 8 tile square at the preview's recommended zoom (`fair/cli.py:109`,
  `fair/datasets.py:113-156`). With more than one accepted label geometry the command needs `--geometry-type`
  (`fair/cli.py:142-143`).
- The Kind E2E (`examples/run.py:32-61`) trains on this sample, then predicts on its chips.
- `Dockerfile.dockerignore` of the develop packs excludes `models/<pack>/sample/` (diff of `deepforest_tree`).

**Consequence:** the preview centre must sit on OAM imagery **with mapped OSM bridges inside the 8 x 8 tile square**
(about 1.2 km at zoom 18, 0.6 km at zoom 19, [M] `tile_math.py`), or `fair dataset build` stops with "no label inside the
dataset area" (`fair/datasets.py:181,270`).

### 2.3 Prediction variables (develop rules) [V]

- The prediction `mlm:output` (the one with `variables`) must list `confidence`, and `cube:variables.confidence.extent`
  must be `[0, 1]`: `fair/stac/validators.py:117-126` (commit `dfb6d90`, 2026-11-13).
- Every listed variable needs a `cube:variables` entry: `:129-138`.
- The integration test fails when a feature misses a declared variable or carries an undeclared class value:
  `validators.py:376-392`, `models/test_integration.py:138-141`.
- `docs/contributing/model.md:107-109`: "Declare every property the features carry, and leave out properties that
  repeat the class, such as a class name." Upstream removed `label` and `source` from `deepforest_tree` on develop
  (its `pipeline.py` now writes only `class` and `confidence`). **The design's `label` property must go.**
- Optional `length_m`, `width_m`, `bearing_deg` are allowed if declared (D4).

### 2.4 Labels, classes and LineString datasets [V]

- `fair:label_geometry_types` lets a model train on more label geometries than it predicts; it must include the geometry
  keyword: `validators.py:245-259`, `model.md:945-959`, schema `base-model/schema.json:198-203`.
- Compatibility: shared keyword, task mapping (`object-detection` → `detection`), geometry overlap between the model's
  accepted label geometries and the dataset's `fair:geometry_type`, chips for each input: `validators.py:262-306`.
- When a fine-tune starts, fAIr copies the labels and sets `label` = the class `value` on each feature
  (`fair/stac/label_classes.py:100-123`, `fair/client.py:518-554`). A class matches through `fair:osm_tags` or its name.
  **Every dataset class must match a model class, or the fine-tune stops** (`label_classes.py:84-97`); `class_map` maps
  the rest.
- OSM labels keep their full `tags` beside the matched keys (`fair/datasets.py:85-99`), so `width`, `lanes`, `highway`,
  `railway` reach the pipeline. Own labels (`--labels`) keep **only** the `class` property (`datasets.py:159-182`).
- `fair:osm_tags` values must be non-empty lists of strings (`validators.py:71-86`).

### 2.5 Hyperparameters [V]

- Schema: `mlm:hyperparameters` requires only `inference.confidence_threshold`; the three training keys are typed when
  present (`base-model/schema.json:370-379`). `model.md:1014-1022` still calls all four compulsory.
- Every `mlm:hyperparameters` key needs a `fair:hyperparameters_spec` entry with `type`, `default`, `description`, keyed
  by the bare name (`validators.py:426-459`). A bare name shared by `training.x` and `inference.x` has one spec entry.
- Fine-tune overrides not in the spec are dropped with a warning (`fair/zenml/config.py:180-189`).
- Batch predictions accept only declared, spec'd `inference.` keys (`validators.py:309-318`); **live serving does not
  validate `params`** (`fair/serve/base.py:91-125`). The CI smoke test sends `iou_threshold` and `min_class_value`
  (`scripts/smoke_test_inference_image.py:48-52`), so the parsers must ignore unknown keys.
- **`chip_size` is not auto-injected on develop**, although `model.md:506,1070` says so: `generate_training_config`
  passes only `base_model_weights`, `dataset_chips`, `dataset_labels`, `hyperparameters`, `num_classes`, and step
  parameters `model_name`, `base_model_id`, `dataset_id`, `class_names` (`fair/zenml/config.py:152-269`; no `chip_size`
  in `fair/`). `chip_size` reaches the pipeline only as a fine-tune override, and only if the spec declares it
  (`fair/cli.py:242-255`, `examples/run.py:20`).
- `num_classes` = number of classes in the **first** `mlm:output` (`config.py:35-39`). The raw-output entry must list
  only `bridge`, so YOLO gets `nc = 1`.
- Promotion copies the base model's `inference.*` defaults to the local model and prefixes the run's training values with
  `training.` (`fair/zenml/promotion.py:241-246`). **A `training.model_gsd_m` changed at fine-tune does not change the
  local model's `inference.model_gsd_m`.**

### 2.6 Artefacts and steps [V]

| Name | Who reads it | Evidence |
|---|---|---|
| `trained_model_artifact` | promotion: one file named `checkpoint.pt` under its URI (`CheckpointBytesMaterializer`) | `promotion.py:40-41,219-222`; `materializers.py:44-64` |
| `onnx_model` | promotion: `model.onnx` (`ONNXMaterializer`), bytes only | `promotion.py:223-226`; `materializers.py:22-41` |
| `predictions` | `FairClient.predict` loads the last step's output `predictions` | `client.py:860` |
| `metrics` | convention; the values reach STAC through `log_evaluation_results` → `fair/` metadata | `instrumentation.py:59-65`; `metrics.py:14-27` |
| `split_info` | convention; promotion reads the `fair/split` metadata | `promotion.py:210`; `yolo_swag` names it `split_info_artifact` and still works |
| `run_inference` step name | batch pod settings are keyed by it | `config.py:323-325` |

Promotion fails when a `fair:metrics_spec` key is missing from the returned metrics (`promotion.py:213-216`,
`validators.py:414-423`).

### 2.7 Serving [V]

- `POST /predict` needs `bbox` and an integer `zoom` in **[14, 22]** (`fair/serve/base.py:31-32,105-115`).
- Every chip of the bbox is downloaded at one zoom into one folder per input (`base.py:142-156`); an empty folder is a
  422 (`:198-202`); `predict` gets `bbox=` when its signature has it (`:203-206,220`).
- Chips are named `OAM-{x}-{y}-{z}.tif` and georeferenced in EPSG:4326; a failed tile is simply missing
  (geomltoolkits 2.1.0 `downloader/tms.py:112,126,132-161,196-212`; fair-py-ops needs `geomltoolkits>=2.1.2`,
  `pyproject.toml` serve extra, so re-check on 2.1.2).
- One worker thread; predictions run one at a time (`base.py:35-36`); `containerConcurrency: 1`
  (`fair/infra/knative-service.yaml:18`).
- Default pod: request 500m CPU / 1 Gi, limit 2 CPU / 3 Gi (`knative-service.yaml:41-47`); a pack can set
  `fair:cpu_request/limit` (100m-4) and `fair:memory_request/limit` (0.5-16 Gi) (`base-model/schema.json:435-458`,
  `knative.py:159-167`). Batch inference pods default to 1 Gi / 2 Gi and use the same keys (`config.py:64-80`).
- The Knative template sets no `timeoutSeconds` (`knative-service.yaml`), so the cluster default applies [?].
  `FairClient.predict_live` waits 120 s by default (`client.py:669`); `test_serve.py` 600 s; the CI smoke test 18000 s.

### 2.8 CI [V]

| Gate | What it runs | What it means for the bridge pack | Evidence |
|---|---|---|---|
| `style.yml` | `ruff check`, `ruff format --diff`, `ty check --ignore unresolved-import`, `pytest` on `fair/` | `pipeline.py` and tests must be ruff-clean and type-clean | `.github/workflows/style.yml:47-84` |
| `validate-stac.yml` | `just validate` = `scripts/validate_stac_items.py` + `scripts/validate_model.py` | schema, prediction variables, spec coverage, sample dataset, AST names; HTTP HEAD on `checkpoint` and `model` | `validate-stac.yml:41-42`, `justfile:77-79` |
| `build-model-images.yml` step tests | `docker build --target test`, then `pytest models/<pack>/tests/` with `FAIR_FORCE_CPU=1` | training tests run on a CPU runner | `:81-98` |
| integration test | `pytest models/test_integration.py -m slow`: register, fine-tune (`epochs 1`, `batch_size 2`), promote, set `confidence_threshold` to **0.0**, batch predict, **assert `predictions["features"]` is not empty**, check every feature against the STAC | a one-epoch model must still return at least one feature | `:100-111`; `models/test_integration.py:118-141` |
| inference smoke test | inference image, `POST /predict` on the Banepa bbox at **zoom 18** with the base ONNX, then the fine-tuned ONNX; params `confidence_threshold 0.5`, `iou_threshold 0.45`, `min_class_value 1`; health within 60 s | passes on an **empty** `features` list: it checks only the type and that `features` is a list | `:156-185`; `scripts/smoke_test_inference_image.py:43-76,103-107` |
| image tags | PR: `:dev`, `:dev-inference`; default branch: `:latest`, `:v<version>`, `-inference` variants; no push from forks | | `:71-79,134-142,125-126,197-198` |
| `test-model.yml` (Kind E2E, on every PR touching `models/**`) | rewrites `"ghcr.io/hotosm/fair-models/$MODEL:latest"` to `:ci` and **fails unless `mlm:training` then equals `...:ci`**; builds the runtime image locally; `just example` (train on `sample/`, `epochs 2`, `batch_size 2`, `samples_per_epoch 6`, 4-5 Gi memory); then `test_serve.py` on Banepa zoom 18, 600 s timeout, only HTTP 200 needed | **`mlm:training` must be `...:latest`** from the first PR (added 2026-11-14, `dc8ff87`) | `test-model.yml:85-127`; `examples/run.py:21-25,52-61`; `scripts/test_serve.py:17-19,59,113-118` |

**Conflict with the workspace lesson.** `HOTOSM_helper_libraries_summary_and_lessons.md:36,98` says a new pack must point
at `:dev` / `:dev-inference` until merged, because `:latest` returned 404 for the pool pack. Since `dc8ff87`
(2026-11-14) `test-model.yml` refuses any `mlm:training` other than `:latest`, and it builds that image locally, so no
pull happens there. The pool pack (on `:dev`) predates that commit. The develop packs all use `:latest` /
`:latest-inference` [M] (STAC dump of the six develop packs). `mlm:inference` is not checked by `test-model.yml`;
`test_serve.py` builds it locally under whatever tag the STAC names (`test_serve.py:74-80`). The old 404 was digest
pinning: `register_base_model` resolves `mlm:training`, `mlm:inference` and `batch-inference` to digests when a STAC
API is used (`client.py:239-243`, `fair/infra/registry.py:18,73-78`; workspace `fix-ci-failure/symptoms.md:96`). On
develop the Kind run sets `FAIR_CI=1` (`test-model.yml:110`), and `examples/run.py:52` then passes
`pin_images=False`, so no tag is pulled in CI. **Action:** use `:latest` / `:latest-inference` like every develop pack;
a real registration before the first merge (pinning on) would still 404 on `:latest`, so register only after the merge
(Q4); update the workspace lesson.

**Inference image dependencies [V].**

- `fair-py-ops[serve]` already brings `shapely>=2.0`, `mercantile`, `geomltoolkits`, `s3fs`, `starlette`, `uvicorn`
  (`pyproject.toml` serve extra). Shapely is also pinned explicitly in three develop inference images
  (`sklearn_rgb_segmentation`, `unet_tree_segmentation`, `yolo_swag_waste_grid_segmentation` Dockerfiles). **Shapely is
  acceptable.**
- No develop inference image installs OpenCV; the pool pack adds `libgl1 libglib2.0-0` to its runtime (training) image
  only, for the OpenCV that Ultralytics imports (pool pack `Dockerfile:25-31`). Keep OpenCV out of `bd-hot[infer]`: resize with Pillow, geometry with numpy/shapely.
- fair-py-ops pins `onnxruntime>=1.24.4,<1.29` with the note "1.29 segfaults at import on distroless serving images"
  (`pyproject.toml` dependencies). `bd-hot[infer]` must allow a version below 1.29 (the workspace `.venv` has 1.31.1, so
  local tests do not cover the serving version).
- Develop packs pin `FAIR_PY_OPS_VERSION=0.3.34` (`deepforest_tree/Dockerfile`); `develop` is 0.3.35. The pool and
  `deepforest_unet_tree` branches still pin 0.3.17, which predates the label, confidence and sample rules.
- The inference stage is distroless (`gcr.io/distroless/python3-debian12:nonroot`), `uvicorn` entrypoint, `pipeline.py`
  copied to `/app/models/<pack>/` (`model.md:662-671`; every develop Dockerfile).

### 2.9 Licence (D1) [V], [M]

What the validators accept [M B1]: `AGPL-3.0-only`, `CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0` and `other` pass; `AGPL-3.0`
(without `-only`) and `CC-BY-NC-ND-4.0` fail. `other` needs a `rel: license` link (`model.md:177-182`). A local model
inherits the base model's licence (`model.md:181-182`; `fair/stac/builders.py:598`), and its `mlm:input`, `mlm:output`
and `cube:variables` (`builders.py:574-608`).

Precedents:

| Pack | Code / weights | Declared | Links |
|---|---|---|---|
| pool pack (branch, Ultralytics YOLO11m) | AGPL-3.0 | `AGPL-3.0-only` | AGPL text |
| `yolo_swag_waste_grid_segmentation` (develop, Ultralytics YOLO26x) | AGPL-3.0 code, MIT source repo | `MIT` | MIT |
| `dinov3_damage` (develop) | DINOv3 licence + CC BY-NC-SA data | **`other`** | **two `rel: license` links**: CC BY-NC-SA 4.0 and the DINOv3 licence |
| `dinov3s_buildings` (develop) | DINOv3 licence | `other` | DINOv3 licence |

The maintainers set `other` with several licence links on 2026-11-13 (`8f5e429`, "fix(license): fix dinov3 license in
all"). That is the upstream pattern for a model whose terms combine a code licence and a non-commercial data licence.

**Proposal [P]** (the user decides, D1; non-commercial use is accepted):

- Option A from `research.md` 9.2 (DOTAv1 checkpoints) or B (GLH-Bridge, DIOR-R): `license: "other"` with two links,
  AGPL-3.0 (Ultralytics' terms for trained models) and the dataset's non-commercial terms (CC BY-NC 4.0 for DIOR-R, the
  DOTA terms page for DOTA). This states both sets of terms; a single SPDX value states only one.
- Option C (COCO backbone, OAM + OSM only): `AGPL-3.0-only`, as the pool pack.
- Decide once for bridges and seagrass (`research.md` D1). The README's licence section must match.

### 2.10 Workspace skills against develop [V]

The skills in `HOTOSM/.claude/skills/` were read. Rules they add that apply to the bridge pack:

- `predict` must work with an empty `params` dict and an empty detection set (`onboard-model/SKILL.md:95`).
- No `from __future__ import annotations` or string annotations on `@step` functions (`:104-105`).
- ZenML metadata keys cannot contain `:`; a `fair:`-prefixed metric key becomes `fair/fair:precision` and fails
  (`fix-ci-failure/symptoms.md:63`). A second reason for bare metric keys.
- Memory must not grow with the zoom: a scale-aware model once turned a 256 px zoom-18 chip into about 2,700 px and was
  OOM-killed (`symptoms.md:81`). The bridge design resamples to a fixed GSD, so the model input is bounded by the
  ground area, not the zoom [M 3.2]; the raw chips are not, so resize per chip and keep an area guard.
- "Filename (`OAM-x-y-z`) must not be the only control plane: prefer raster CRS/metadata" (`onboard-model/SKILL.md:109`).
  The design georeferences from tile indices (it also works for non-GeoTIFF chips, 2.7). Use the GeoTIFF transform when
  present and check that both agree, as `research.md` 7.2 proposes.
- The ONNX input shape and STAC `mlm:input` must agree, and train, export and preprocess share one size
  (`symptoms.md:68`): read `S` from the session.
- A baseline ONNX from another contract (15-class DOTA output) is replaced, not wrapped (`onboard-model/SKILL.md:52-53`;
  `symptoms.md:128`).

Statements in the skills that are **out of date on develop** (do not follow them for this pack):

| Skill text | Develop | Evidence |
|---|---|---|
| Licence must be `AGPL-3.0-only`, `MIT`, `Apache-2.0` or `BSD-3-Clause` (`onboard-model/SKILL.md:40`) | 11 values incl. `CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0`, `other` | `schema.json:391-406` [M B1] |
| Image refs `:dev` / `:dev-inference` (`onboard-model/SKILL.md:143-145`; `pass-ci/SKILL.md:123`) | `test-model.yml` requires `mlm:training` `:latest` | `test-model.yml:88-90` |
| `model` asset only "if the smoke test uses a baseline ONNX" (`onboard-model/SKILL.md:145`) | always required | `model_validator.py:142-146` |
| CI trains on shared `data/sample/*` (`onboard-model/SKILL.md:172-176`; `symptoms.md:81`) | each pack's own `models/<pack>/sample/` | `examples/run.py:32-34`; `validate_stac_items.py:17-20` |

---

## 3. Measured [M]

### 3.1 Validators run on a draft bridge STAC item

Command: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<fAIr-models> fAIr-models/.venv_tmp/Scripts/python.exe -B
validate_draft.py <fAIr-models>` (scratch script; imports `fair` from the develop working tree, confirmed by
`fair.__file__`; pystac 1.14.3; no asset HEAD checks). Output: `validate_draft_output.txt`.
The draft (`draft/yolo11s_obb_bridges/stac-item.json`) is in section 7.

| # | Case | Result |
|---|---|---|
| A0 | First draft, model assets without `raster:bands` | **fails MLM v1.5.1: `'raster:bands' is a required property`** for `mlm:model` assets. pystac stops at the first failing schema, so the fAIr schema is not reached until this is fixed. The references carry `raster:bands` on `checkpoint` and `model`. |
| A | Draft with `raster:bands` | **OK** |
| B1 | licence `CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0`, `other` | OK |
| B1 | licence `AGPL-3.0` (not `-only`), `CC-BY-NC-ND-4.0` | rejected (enum) |
| B2 | `label` in `variables` without `cube:variables` entry / with entry | rejected / OK (the validator allows it; the docs say leave it out) |
| B3 | no `confidence` variable; extent `[0, 100]` | rejected; rejected |
| B4 | `fair:label_geometry_types: ["line"]` with keyword `polygon` | rejected ("must include the geometry keyword") |
| B5 | `mlm:input` shape `[-1,3,1024,1024]`, `[-1,3,256,256]`, `[3,-1,-1]` | all OK: the validators do not tie the shape to anything |
| B6 | `fair:metrics_spec` key `fair:precision` | OK at validation; fails only at promotion (F, H2) |
| B7 | `inference.max_mosaic_px` without spec entry | rejected |
| B8 | no `providers` | rejected (required on develop) |
| B9 | preview zoom max 24 | OK (schema 0-24), but serving refuses > 22 |
| B10 | `fair:osm_tags: {"bridge": "*"}` | rejected (must be a list) |
| B11 | memory 2/6 Gi, CPU 1/4: OK; memory limit 20 Gi: rejected; CPU limit 8: rejected | |
| B12 | no `inference.confidence_threshold` | rejected |
| B13 | no `training.epochs` | OK (schema requires only the confidence key) |
| B14 | `mlm:framework: "Ultralytics"` | rejected (enum `PyTorch`, `TensorFlow`, `scikit-learn`) |
| B15 | checkpoint `mlm:artifact_type: "ultralytics"` | rejected (`torch.save` is right for an Ultralytics `.pt`) |
| B16 | no `fair:metrics_spec` with `mlm:training` | rejected |
| B17 | `:dev` / `:dev-inference` tags | OK for the validators (but `test-model.yml` rejects `:dev` for `mlm:training`, 2.8) |
| C1 | model vs **line** dataset (`fair:geometry_type: line`, keywords `bridge, object-detection, line`) | **OK** |
| C2 | model vs polygon dataset (`man_made=bridge`) | OK |
| C3 | model vs point dataset | rejected: `Geometry type mismatch` |
| C5 | model **without** `fair:label_geometry_types` vs line dataset | rejected: `model=['polygon'], dataset=['line']` |
| D1 | `adapt_features` on OSM bridge ways (`bridge=yes`, `bridge=viaduct`) | OK: `label = 1`, full `tags` kept |
| D2 | `fair:osm_tags: {"bridge": [explicit list]}` vs a dataset holding `bridge=abandoned` | **fine-tune stops**: `dataset classes ['bridge=abandoned'] match no model class` |
| D3 | `fair:osm_tags: {"bridge": ["*"], "man_made": ["bridge"]}` vs the same dataset | OK |
| E1 | prediction with `class, confidence, length_m, width_m, bearing_deg` | OK |
| E2 | the same plus an undeclared `label: "bridge"` | OK (not flagged) |
| E3/E4 | missing `length_m`; `class: 0` | rejected; rejected |
| E5 | `LineString` feature (an axis) with keyword `polygon` | rejected |
| E6 | empty FeatureCollection | OK for the validator, but the integration test asserts non-empty |
| F2 | `evaluate_model` result without `map50` | `Missing declared metric: map50` (promotion fails) |
| G1 | AST validator on a skeleton pack (`pipeline.py`, `README.md`, `tests/test_steps.py`) | OK |
| H | `deepforest_unet_tree` (888b90f), pool pack (74122aa), `deepforest_tree` (464b0e9) under develop rules | STAC OK, but each lacks `sample/` → `validate_stac_items.py` fails |
| H2 | `deepforest_unet_tree`: its `evaluate_model` keys vs its own `fair:metrics_spec` | **4 errors: `Missing declared metric: fair:precision` ...** (spec prefixed, code bare): its promotion would fail |

Baseline on the six develop packs: `scripts/validate_stac_items.py` OK for five; `unet_tree_segmentation` failed only
on a timed-out HEAD of a `resolve/main` URL. `scripts/validate_model.py` OK for all six. `git status` stayed clean.
Outputs: `validate_stac_items_develop.txt`, `validate_model_develop.txt`.

### 3.2 Mosaic and window counts for the CI requests

Command: `python -I tile_math.py` (pure arithmetic, Web-Mercator tiles of 256 px). `S` = window (ONNX input),
`O` = overlap, both in model pixels.

| Request | Tiles | Native mosaic | At model GSD 0.3 m | Windows S=1024, O=256 | Windows S=640, O=200 |
|---|---|---|---|---|---|
| Banepa bbox, zoom 18 (CI smoke test, `test_serve.py`) | 7 x 6 = 42 | 1792 x 1536 px, 0.529 m/px, 948 x 813 m | 3160 x 2709 px (scale 1.76) | 16 | 42 |
| same bbox, zoom 20 | 25 x 24 = 600 | 6400 x 6144 px | 2822 x 2709 px | 16 | 36 |
| same bbox, zoom 22 | 97 x 96 = 9312 | 24832 x 24576 px, **1.83 GB as uint8 RGB** | 2737 x 2709 px | 16 | 36 |

At GSD 0.45 m: 9 windows (S=1024, O=256); at 0.6 m: 4. The window count depends on the ground area, not the zoom; the
download and the raw pixels grow 4x per zoom level. At zoom 22 the raw chips of a 0.8 km box do not fit the default
3 Gi serving pod if held whole, so each chip must be resized and pasted one at a time (as `research.md` 7.2 proposes),
and a `max_mosaic_px` or area guard is needed.

Sample dataset (`fair dataset build --from-preview`, 8 x 8 tiles): 2048 px side; 1223 m at zoom 18, 611 m at zoom 19,
306 m at zoom 20 (equator).

**Not measured:** CPU time of a YOLO11s/26s-OBB ONNX window at 1024 px (no OBB weights in the workspace; downloading
needs approval). `research.md` 5.1 quotes Ultralytics' 117.6 ms (YOLO11n) and 97.7 ms (YOLO26n) per 1024 image on CPU;
an s model is slower. 16 windows at the Banepa request would then be a few seconds plus decoding [?].

### 3.3 Draft STAC item (key parts) [P], validated [M]

Full file: scratch `draft/yolo11s_obb_bridges/stac-item.json` (passes `validate_item`, case A). Placeholders: the
Hugging Face URLs (`OWNER/REPO/COMMIT_SHA`), the preview scene (Banepa, not checked for bridges), all numeric defaults
and ranges (to come from E1-E6 and D8), the licence (D1).

```json
"keywords": ["bridge", "object-detection", "polygon"],
"fair:label_geometry_types": ["polygon", "line"],
"license": "AGPL-3.0-only",
"mlm:framework": "PyTorch",
"mlm:input": [{
  "name": "image",
  "bands": [{"name": "red"}, {"name": "green"}, {"name": "blue"}],
  "input": {"shape": [-1, 3, 1024, 1024], "dim_order": ["batch", "bands", "height", "width"], "data_type": "float32"},
  "pre_processing_function": {"format": "python", "expression": "models.yolo11s_obb_bridges.pipeline:preprocess"}
}],
"mlm:output": [
  {
    "name": "raw oriented detections",
    "tasks": ["object-detection"],
    "result": {"shape": [-1, 6, 21504], "dim_order": ["batch", "values", "anchors"], "data_type": "float32"},
    "classification:classes": [{"name": "bridge", "value": 1,
      "fair:osm_tags": {"bridge": ["*"], "man_made": ["bridge"]}}],
    "post_processing_function": {"format": "python", "expression": "models.yolo11s_obb_bridges.pipeline:postprocess"},
    "bands": []
  },
  {
    "name": "bridges",
    "tasks": ["object-detection"],
    "result": {"shape": [-1, 5], "dim_order": ["batch", "variables"], "data_type": "float32"},
    "variables": ["class", "confidence", "length_m", "width_m", "bearing_deg"],
    "classification:classes": [{"name": "bridge", "value": 1}],
    "post_processing_function": {"format": "python", "expression": "models.yolo11s_obb_bridges.pipeline:postprocess"}
  }
],
"cube:dimensions": {"features": {"type": "geometry", "bbox": [-180, -90, 180, 90],
                                 "geometry_types": ["Polygon"], "reference_system": 4326}},
"cube:variables": {
  "class":       {"dimensions": ["features"], "type": "data", "values": [1], "data_type": "uint8"},
  "confidence":  {"dimensions": ["features"], "type": "data", "extent": [0, 1], "data_type": "float32"},
  "length_m":    {"dimensions": ["features"], "type": "data", "unit": "m", "data_type": "float32"},
  "width_m":     {"dimensions": ["features"], "type": "data", "unit": "m", "data_type": "float32"},
  "bearing_deg": {"dimensions": ["features"], "type": "data", "extent": [0, 180], "unit": "deg", "data_type": "float32"}
},
"fair:metrics_spec": [{"key": "precision"}, {"key": "recall"}, {"key": "f1"}, {"key": "line_f1"}, {"key": "map50"}],
"fair:split_spec": {"strategy": "spatial", "default_ratio": 0.2, "seed": 42, "block_m": 600.0, "description": "..."},
"mlm:hyperparameters": {
  "training.epochs": 10, "training.batch_size": 4, "training.learning_rate": 0.01, "training.patience": 3,
  "training.cos_lr": true, "training.freeze_encoder": true, "training.degrees": 180.0, "training.fliplr": 0.5,
  "training.flipud": 0.5, "training.mosaic": 0.0, "training.val_ratio": 0.2, "training.split_seed": 42,
  "training.block_m": 600.0, "training.model_gsd_m": 0.3,
  "inference.confidence_threshold": 0.25, "inference.nms_threshold": 0.5, "inference.model_gsd_m": 0.3,
  "inference.window_overlap_px": 256, "inference.merge_angle_deg": 10.0, "inference.merge_gap_m": 5.0,
  "inference.min_length_m": 0.0
},
"assets": {
  "checkpoint": {"href": "https://huggingface.co/OWNER/REPO/resolve/COMMIT_SHA/yolo11s_obb_bridges.pt",
                 "mlm:artifact_type": "torch.save", "raster:bands": [{"name": "red"}, {"name": "green"}, {"name": "blue"}]},
  "model":      {"href": "https://huggingface.co/OWNER/REPO/resolve/COMMIT_SHA/yolo11s_obb_bridges.onnx",
                 "mlm:artifact_type": "onnx", "raster:bands": [{"name": "red"}, {"name": "green"}, {"name": "blue"}]},
  "mlm:training":  {"href": "ghcr.io/hotosm/fair-models/yolo11s_obb_bridges:latest",
                    "mlm:accelerator": "cuda", "mlm:accelerator_count": 1},
  "mlm:inference": {"href": "ghcr.io/hotosm/fair-models/yolo11s_obb_bridges:latest-inference", "mlm:accelerator": "amd64"}
}
```

Notes on the draft:

- `metrics_spec` entries are shortened here; the file has `name` and `description` for each (`name` is required,
  `schema.json:164`).
- `model_gsd_m` has `min = max = 0.3` in the spec so a fine-tune cannot change it (row 51). Since 2026-11-26 the ONNX
  carries `model_gsd_m`, so a tunable `training.model_gsd_m` works if `inference.model_gsd_m` is dropped from this draft.
- `fair:split_spec.block_m` replaces the tile-count `block_size` of the tree and pool packs (row 30).
- `length_m`, `width_m`, `bearing_deg` follow D4; drop all three (and shorten `result.shape`) if D4 says no.
- For YOLO26 exported with `nms=False`, the raw output becomes `[-1, 300, 7]` with `dim_order`
  `["batch", "detections", "values"]` (`research.md` 6.2).

---

## 4. Blockers and questions for the platform team

### 4.1 Blockers

No platform rule forbids the design: mosaic inference inside `predict` has a precedent (`yolo_swag`), LineString labels
are accepted through `fair:label_geometry_types` [M C1], and oriented boxes are plain `Polygon` features [M E1]. What
blocks a PR is input that does not exist yet:

| # | Blocker | Why | Unblocked by |
|---|---|---|---|
| BL1 | **No hosted base model.** `checkpoint` and `model` (ONNX) need commit-pinned https URLs that answer a HEAD request (`validators.py:158-195`, `model_validator.py:142-146`). The DOTAv1 checkpoint has 15 classes, so its ONNX output (`1 x 20 x N`) does not match a one-class `mlm:output`. | `register_base_model` and `just validate` fail without them | E3/E4 one-class model, exported and uploaded (user) |
| BL2 | **Sample location.** The 8 x 8 tile sample must contain mapped OSM bridges on OAM imagery and stay under 5 MiB | `fair dataset build` stops with "no label inside the dataset area"; `validate_stac_items.py` fails without `sample/` | choose the preview scene (E3) |
| BL3 | **Licence decision (D1).** | one `license` value; precedent `other` + links (2.9) | user |
| BL4 | **GPU limits (D8).** `batch_size`/`epochs` caps in `fair:hyperparameters_spec` must come from the cluster | workspace `CLAUDE.md` ("Ranges come from the infrastructure") | platform team (Q3) |
| BL5 | **Serving limits for mosaic requests.** Memory, CPU, request timeout and the largest bbox the frontend sends at each zoom are not in the repo | needed for `fair:memory_limit`, `fair:cpu_limit` and the `max_mosaic_px` guard | platform team (Q1-Q2) |

### 4.2 Questions

| # | Question | Why it matters | Evidence |
|---|---|---|---|
| Q1 | Is a mosaic plus windowed inference inside `predict` acceptable for live serving? What is the largest bbox (or tile count) the frontend sends at zoom 18-22? | a 0.8 km box is 42 tiles at zoom 18 but 9,312 at zoom 22 [M 3.2] | `serve/base.py:142-156` |
| Q2 | What is the Knative revision timeout and the frontend's HTTP timeout for `/predict`? | the template sets none; `predict_live` waits 120 s by default | `knative-service.yaml`; `client.py:669` |
| Q3 | Are `fair:cpu_limit` up to 4 and `fair:memory_limit` up to 16 Gi schedulable on the predict and batch nodes? What GPU memory and run time does a training pod get? | sets the pod keys and the training caps | `schema.json:449-458`; `config.py:136-151` |
| Q4 | Since `dc8ff87`, `test-model.yml` forces `mlm:training` to `:latest`, and CI no longer pins digests. Confirm that a new pack declares `:latest` / `:latest-inference` from its first PR and is registered (digest pinning on) only after the merge | the workspace lesson and skills still say `:dev` | `test-model.yml:88-90`; `examples/run.py:52`; lessons `:36,98` |
| Q5 | Can the fAIr backend and frontend create a **LineString** dataset (OSM `bridge=*` ways) for a model with `fair:label_geometry_types: ["polygon","line"]`? Does the backend's OSM fetch use `fair:osm_tags`? | the CLI can (`fair/cli.py:142-146`); the backend is not in this repo | |
| Q6 | `model.md` says `chip_size` is auto-injected from `mlm:input[0].input.shape[-1]`; `generate_training_config` does not inject it. Which is intended, and should `mlm:input` describe the ONNX window (1024) or the 256 px chip? | the doc and code disagree | `model.md:506,1070`; `config.py:152-269` |
| Q7 | `model.md:1161` calls the `model` asset optional for base models; `model_validator.py:142-146` requires it. Which holds? | the pack must ship a base ONNX either way today | |
| Q8 | Confirm that prediction features should carry no class-name property (`label`), as upstream did for `deepforest_tree`; the validator still accepts a declared `label` | the design and the pool/tree branches use `label` | `model.md:107-109`; [M B2b, E2] |
| Q9 | Does the frontend respect `fair:preview.zoom.min` / `max`, or can a user request zoom 14-17 on a bridge model? | below about zoom 18 a 4 m footbridge is under 4 px wide | `serve/base.py:31-32` |
| Q10 | Promotion keeps the base model's `inference.*` defaults and does not carry a fine-tuned `training.model_gsd_m` (or window size) to inference. Intended? | scale-aware packs need training and inference to agree | `promotion.py:241-246` |
| Q11 | Is a multi-licence `other` (AGPL-3.0 + CC BY-NC / DOTA terms) acceptable for an Ultralytics model, as for `dinov3_damage`? | D1 | 2.9 |
| Q12 | One geometry type per dataset: bridge ways (lines) and `man_made=bridge` outlines (polygons) cannot share a dataset. Is a mixed-geometry label set planned? | outlines are the best labels but rare | `datasets.py:159-182,224-269`; `builders.py:271-272` |

---

## 5. Pre-PR checklist (bridge pack)

Run from `fAIr_repos/fAIr-models` on a branch made from current `develop` (the old feature branches are 40 commits
behind). Each item names its check.

**Library (`bd-hot`) first**

- [ ] `bd-hot` tagged; the pack pins the tag in both images (`bd-hot[train]` runtime, `bd-hot[infer]` inference).
- [ ] `bd-hot[infer]` installs with `onnxruntime<1.29`, no torch, no OpenCV (`pyproject.toml` of fair-py-ops).
- [ ] Parsers ignore unknown keys (`iou_threshold`, `min_class_value` from the smoke test) and accept `None`.
- [ ] Decoding caps candidates before ProbIoU NMS (confidence 0.0 in the integration test).
- [x] `predict` reads the window size from the ONNX input, and the GSD from the ONNX metadata when the request does not
      set it (built 2026-11-26); the pack then declares `model_gsd_m` as a `training.*` key only (row 51).

**Pack files**

- [ ] `pipeline.py`, `README.md`, `stac-item.json`, `Dockerfile`, `Dockerfile.dockerignore` (excluding `sample/`),
      `__init__.py`, `tests/__init__.py`, `tests/conftest.py`, `tests/test_steps.py`.
- [ ] `sample/` built with `fair dataset build --from-preview models/<pack>/stac-item.json --out models/<pack>/sample
      --geometry-type line`; under 5 MiB; labels map to `bridge` (`adapt_features`).
- [ ] `tests/conftest.py`: `create_toy_data(root)` and a session `generate_toy_dataset`; the toy dataset STAC is a file
      with `providers`, `label:properties: ["bridge"]`, `label:classes: [{"name": "bridge", "classes": ["yes"]}]`,
      `fair:geometry_type: "line"`, keywords sharing `bridge`, assets `chips-image` and `labels`; toy labels are
      LineStrings with `bridge` and `tags` (develop `deepforest_tree/tests/conftest.py` pattern).
- [ ] `tests/test_steps.py`: the four required tests, plus a class-constant test (STAC both outputs and
      `cube:variables.class.values` equal `CLASS_VALUE`), a `predict` schema test, and a `run_inference` test.

**STAC (section 7 draft)**

- [ ] Extensions include datacube; `providers` present; `mlm:framework: "PyTorch"`.
- [ ] Raw output lists only `bridge` (nc = 1); prediction output `variables` = `class`, `confidence` (+ declared
      `length_m`, `width_m`, `bearing_deg` if D4 says yes); **no `label`**.
- [ ] `fair:label_geometry_types: ["polygon", "line"]`; `fair:osm_tags: {"bridge": ["*"], "man_made": ["bridge"]}`.
- [ ] `fair:metrics_spec` keys `precision, recall, f1, line_f1, map50`, equal to `evaluate_model`'s keys.
- [ ] Every `mlm:hyperparameters` key has a spec entry; caps from the real GPU limits.
- [ ] `checkpoint` and `model` on Hugging Face `resolve/<sha>/`, both with `raster:bands`; `mlm:artifact_type`
      `torch.save` and `onnx`.
- [ ] `mlm:training` = `ghcr.io/hotosm/fair-models/<pack>:latest` (required by `test-model.yml`), `mlm:inference` =
      `...:latest-inference` (Q4).
- [ ] Licence per D1; `rel: license` link(s); README licence section matches.
- [ ] `fair:preview` on a scene with mapped bridges; zoom `recommended` 18-19, `max` 22.

**Validation ladder** (`onboard-model` and `pass-ci` skills; ask before Docker and Kind)

- [ ] `uv run ruff check . && uv run ruff format --diff && uv run ty check --ignore unresolved-import`.
- [ ] `just validate` (`validate_stac_items.py` + `validate_model.py`).
- [ ] `docker build --target test`, then `pytest models/<pack>/tests/` with `FAIR_FORCE_CPU=1`.
- [ ] `pytest models/test_integration.py -m slow --model-dir=models/<pack>`: non-empty predictions at confidence 0.0.
- [ ] `docker build --target inference`; `scripts/smoke_test_inference_image.py` on Banepa zoom 18 with the base ONNX,
      healthy within 60 s.
- [ ] `just example <pack>` and `just test-serve <pack>` (Kind parity), within the 600 s serve timeout.
- [ ] `git log --format=%B` free of attribution lines; `CLAUDE.md` and `.claude/` not staged.

---

## 6. Sources

fAIr-models, `develop` at `cef0147` (working tree), read in place:

- Docs: `docs/contributing/model.md`, `docs/schemas.md`, `AGENTS.md`, `CLAUDE.md`.
- Validators and schemas: `fair/utils/model_validator.py`, `scripts/validate_stac_items.py`, `scripts/validate_model.py`,
  `fair/schemas/v1.0.0/base-model/schema.json`, `fair/schemas/v1.0.0/dataset/schema.json`, `fair/schemas/__init__.py`,
  `fair/schemas/keywords.json`, `fair/params.py`, `fair/stac/{validators,label_classes,inputs,constants,builders}.py`,
  `fair/datasets.py`, `fair/cli.py` (dataset build, model train), `fair/client.py`, `fair/utils/data.py`.
- ZenML and serving: `fair/zenml/{config,materializers,metrics,instrumentation,promotion,steps}.py`,
  `fair/serve/base.py`, `fair/infra/{knative.py,knative-service.yaml}`, `pyproject.toml`.
- Tests and CI: `models/conftest.py`, `models/test_integration.py`, `.github/workflows/{style,validate-stac,
  build-model-images,test-model}.yml`, `.github/scripts/detect_models.py`, `scripts/smoke_test_inference_image.py`,
  `scripts/test_serve.py`, `examples/run.py`, `justfile`.
- Develop packs: `deepforest_tree`, `yolo_swag_waste_grid_segmentation`, `dinov3_damage`, `dinov3s_buildings`,
  `sklearn_rgb_segmentation`, `unet_tree_segmentation` (STAC items, Dockerfiles, pipelines, tests).
- Branches read with `git show`: `models/deepforest_unet_tree` (888b90f), `models/yolov11-swimming-pools` (74122aa,
  the pool pack), `fix/deepforest_tree_simplify` (464b0e9). Upstream diffs: `git diff b0c05be develop`;
  commits `dc8ff87`, `dfb6d90`, `8f5e429`.

Other:

- geomltoolkits 2.1.0 `downloader/tms.py` (installed in `fAIr_repos/dda/.venv`; fair-py-ops requires ≥ 2.1.2).
- Workspace: `HOTOSM/CLAUDE.md`, `HOTOSM_helper_libraries_summary_and_lessons.md`, memory note on seagrass licence and
  zoom; `fair_models/bridges/bd-hot/docs/research.md` (the design, not edited).

Scratch files (all under
`C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\fair_compliance\`):

| File | Content |
|---|---|
| `validate_draft.py` | runs the develop validators on the draft, its variants, dataset drafts, label adaptation, predictions, metrics, AST skeleton and reference packs |
| `validate_draft_output.txt`, `validate_draft_output.first-run.txt` | outputs (second run after adding `raster:bands`) |
| `validate_stac_items_develop.txt`, `validate_model_develop.txt` | repo validators on the six develop packs |
| `tile_math.py` | tile, mosaic and window counts |
| `draft/yolo11s_obb_bridges/{stac-item.json,pipeline.py,README.md,tests/test_steps.py}` | draft STAC and AST skeleton |
| `draft/stac-item.first-run.json` | the draft before `raster:bands` |
| `ref/{dfunet,yolo11m,dftree_simplify}/` | reference packs extracted with `git show` |

Workspace skills read: `HOTOSM/.claude/skills/onboard-model/SKILL.md`, `pass-ci/SKILL.md`, `fix-ci-failure/SKILL.md`,
`fix-ci-failure/symptoms.md`; `pack-readiness-audit/SKILL.md` and `register-dataset/SKILL.md` were searched for the
topics of this file only. Out-of-date statements are listed in 2.10. `onboard/fAIr_Onboard.md` and
`onboard/fAIr_3.0/workflow-actions.md` were not read [?].
