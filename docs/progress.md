# bd-hot progress and handoff

Last updated 2026-11-30 (E1-E6 and the final test finished 2026-11-27; results in `research.md` section 0.7). Start here when
resuming. `research.md` section 0 is the technical entry point; this file says what
is done, what was running when the session ended, and what to do next.

## 1. Where things are

| What | Where |
|---|---|
| Research (overview, corrections, decisions) | `docs/research.md` (section 0 first) |
| Topic documents | `docs/{datasets,preprocessing,augmentation,models,inference,postprocessing,apls_topo,fair_compliance}.md` |
| GLH-Bridge labels (downloaded 2026-11-26) | `research/data/glh_bridge/archives/{train,val}_label.tar.gz`, extracted to `research/data/glh_bridge/labels/{train,val}/labelTxt/` |
| Scratch scripts and measurements of every agent | `C:\Users\iabde\.claude\agent-backups\E--On-Going-Projects-Work-Growth-HOTOSM\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\` (durable copy; the live copy in `%TEMP%\claude\...\scratchpad\` can be cleared) |
| Agent transcripts | same backup folder, `session\subagents\agent-<id>.jsonl` |

`research/` is meant to be git-ignored (the `.gitignore` is part of the network-metrics build below). Nothing in bd-hot is
committed yet (the repository has no commits).

## 2. Decisions (user, 2026-11-26)

| # | Decision | Outcome |
|---|---|---|
| D1 | Licence in the pack's STAC | `other` with two `rel: license` links: Ultralytics AGPL-3.0 (weights) and the data terms (precedent: `dinov3_damage` on fAIr-models `develop`) |
| D2 | Model | YOLO26s-obb; **confirmed by E4** (fine-tuned dev F1 0.476 vs 0.436 for YOLO11s) |
| D3 | Inference on mosaic windows | Yes |
| D4 | Extra output properties | None at first (`class`, `confidence` only); revisit `length_m`, `width_m`, `bearing_deg` after E1/E6 |
| D5 | Labels | OSM bridge lines turned into boxes with a fitted width rule; outlines where present |
| D6 | Classes | One class, `bridge` |
| D7 | Network metrics (APLS/TOPO) | **Built inside bd-hot** as its own code (`bd_hot.evaluate_network` and its modules, `eval` extra), standalone. bd-hot is a new repository: its code and documents never mention or depend on any other road library |
| D8 | GPU memory and time limits | **Open**: the real numbers are needed before setting window size, batch and epoch ranges |
| D9 | Image tags | Done: workspace `CLAUDE.md`, `AGENTS.md`, the lessons file and the skills now say `:latest` / `:latest-inference` from the first PR (fAIr-models `dc8ff87`) |
| D10 | GLH-Bridge label download | Done (section 3) |
| D11 | Serving limits (memory, timeout, largest bbox) | Open: ask the platform team |
| D12 | Resize library | Done: Pillow BOX for shrinking, in training-window writing and serving; no OpenCV in the serving image (section 3) |
| D13 | Backbone freezing default | **Open** (2026-11-27): all layers trainable scored best (E4 r05) and freezing does not prevent DOTA forgetting (E5) |
| D14 | Footbridge scope | **Open** (2026-11-27): Test B footbridges F1 0.03; out of scope and documented, finer GSD, or a class of their own |

Non-commercial licences are acceptable (user, 2026-11-25 and 2026-11-26).

## 3. Results added on 2026-11-26

**D10, GLH-Bridge labels** [M] (Hugging Face `ll-13/GLH-Bridge`, commit `0fbe6f92618664392fddfd4e16355683d39fb13d`):

| | train | val |
|---|---|---|
| archive (sha256) | 775,068 B (`16dba06f…c95f`) | 273,697 B (`743db04e…8113`) |
| images (label files) | 3,613 | 1,194 |
| bridges | 34,609 | 12,453 |
| images without a bridge | 74 | 25 |
| `difficult` = 1 | 66 | 7 |
| long side px, p10 / p50 / p90 / max | 26 / 52 / 154 / 3,692 | 25 / 51 / 169 / 3,783 |
| short side px, p10 / p50 / p90 | 10 / 21 / 45 | 10 / 22 / 44 |
| aspect ratio, p10 / p50 / p90 | 1.2 / 2.5 / 7.4 | 1.2 / 2.3 / 7.8 |
| length bins (0,50] / (50,200] / (200,800] / 800+ px | 16,498 / 15,794 / 2,144 / 173 | 6,089 / 5,436 / 831 / 97 |
| longer than 959 px (YOLO11 reach limit) | 110 | 70 |

Format: DOTA style, one line per bridge, `x1 y1 x2 y2 x3 y3 x4 y4 bridge difficult`, no header lines. Labelled total 47,062
of the paper's 59,737 (the test labels are not public). One bridge in ten is nearly square (aspect ratio ≤ 1.2), which
supports trying both box axes in evaluation. Script: backup `scratchpad\glh_labels\glh_label_stats.py`.

**D12, resize** [M] (15 Freetown sample chips plus a synthetic thin-bar chip; Pillow 13.0, OpenCV 5.0):

- Pillow BOX and `cv2.INTER_AREA` agree only at factors 1/2 and 1/4 (max difference 1). At 0.9 / 0.75 / 0.6 / 0.45 /
  0.375 / 0.3 / 0.2 / 0.15 / 0.1 the mean difference is 6.1 / 4.7 / 4.3 / 3.1 / 2.4 / 2.1 / 1.8 / 1.2 / 0.9 grey levels
  (max up to 122).
- Each library is self-consistent: resizing chip by chip to `n = round(256·f)` equals resizing the whole 4 × 4 mosaic to
  `4n` (max difference 0 at f = 0.5, 0.375, 0.2).
- So the two must never be mixed between training and serving. Decision: Pillow BOX everywhere. Script: backup
  `scratchpad\resize_box_vs_area\box_vs_area.py` and `.out.txt`.

## 4. Running when the session ended

| Agent | Task | Brief and state |
|---|---|---|
| network build — **built 2026-11-26**: `src/bd_hot/{road_graph,attach,apls,topo,crossing,evaluate_network}.py`, `scripts/score_bridges.py`, `tests/` (checked by the main session: `pytest` 43 passed, `ruff check` and `ruff format --check` clean, zero mentions of the other library anywhere in bd-hot; `apls_topo.md` rewritten standalone with section 7 re-run on the new code). Nothing committed | Build the network metrics (layer-aware graph, attachment, Bridge-APLS, Bridge-TOPO, crossing connectivity, evaluation), `pyproject.toml`, `.gitignore`, offline tests, `scripts/score_bridges.py`; re-run the validation; rewrite `docs/apls_topo.md` standalone | It keeps an "Implementation status" block at the top of `docs/apls_topo.md`. If that block is missing, the build had not started: relaunch it from the brief below |
| docs cleanup | Remove every mention of the other road library from `research.md`, `preprocessing.md`, `models.md`, `inference.md`, `postprocessing.md`; record D1-D12 and the section-3 results in `research.md` | **Done 2026-11-26**: zero mentions in those five files; D1-D12 and the section-3 results recorded. Only `apls_topo.md` still names the other library, until the network build rewrites it |

Network build, final report (2026-11-26): the re-run of `apls_topo.md` section 7 on the new code matches the earlier
tables except two TOPO cells in 7.2 (0.45 vs 0.43, 0.91 vs 0.92; cause marked [?]) and one 7.3 row (10 m too long: APLS
0.98, TOPO 0.97 vs 1 and 0.98); Hue is within 0.01. Two bugs found by the re-run were fixed and tested (TOPO reach on
branched decks; ends of a too-long box now go on the deck when a road is equally near). The end-to-end change is now
measured as the change in part 1, TOPO recall and crossing recall with and without predicted bridges; the old corridor
road scores (7.6) were not re-run. A 3 KB synthetic fixture is in `tests/data/`. Scratch: backup
`scratchpad\apls_topo_standalone\`.

Left open by the cleanup: (a) with no OpenCV in serving, the enlarging resampler and the chip reader still have to be chosen
(marked [?] in `preprocessing.md`); (b) the OSM-to-imagery offset has no source any more and is measured in E2; (c)
`research.md` cites `apls_topo.md` sections 7.x, which the rewrite may renumber: check the links after it.

**To resume:** `claude --resume` the session named "Bridges" (id `1bf2dd77-c999-4046-a0ad-2511890a123c`) and ask Claude to
continue the two agents (it can message them by their saved ids), or start a new session and give it this file.

**Network-build brief (if it must be relaunched):** implement the metrics specified in `docs/apls_topo.md` as standalone
code in flat modules `src/bd_hot/{road_graph,attach,apls,topo,crossing,evaluate_network}.py` with numpy (core) and scipy/shapely (`eval` extra); no other library imported, copied or
mentioned; tests offline on tiny synthetic scenes; run
`PYTHONPATH=src "E:/On Going Projects/Work Growth/HOTOSM/.venv/Scripts/python.exe" -m pytest -q` and `-m ruff check` /
`-m ruff format` (the workspace `.venv` has Python 3.12, pytest 9.2, ruff 0.17, numpy, scipy 1.18, shapely 2.2); validate
against the tables in `docs/apls_topo.md` using the prototype and the Hue extract in the backup scratch folder
`scratchpad\apls_topo\`.

## 4b. Library build (step 5 below), started 2026-11-26

Layout: **flat**, like the other helper libraries (every module in `src/bd_hot/`, every test in `tests/`, no subpackages;
user, 2026-11-26). The network metrics are flat modules too: `road_graph.py`, `attach.py`, `apls.py`, `topo.py`,
`crossing.py`, `evaluate_network.py` (`eval` extra, never imported by `bd_hot/__init__.py`). Each part also writes its thin
script in `scripts/`.

| Part | Files | State |
|---|---|---|
| A | `tiles.py`, `chips.py`, `mosaic.py`, `preprocess.py`, `params.py` (inference keys), `pyproject.toml` core deps, `__init__.py`, their tests | **done 2026-11-26**: 85 tests; core deps numpy + Pillow only. Measured: chip reader = Pillow (identical bytes to rasterio on 240 fAIr chips and 300 GeoTIFFs; 16-bit PNG refused); enlarging = Pillow BICUBIC as two explicit 1-D passes (closest to directly shrunk fine imagery in 8 of 8 cases; region rendering equals the whole canvas exactly). Mosaics above `max_mosaic_px` are rendered block by block, not refused. Provisional: `model_gsd_m` 0.45, overlap S/4, `max_windows` 1000, `max_mosaic_px` 8192², confidence 0.25. Status file `scratchpad\build_preprocess\STATUS.md` |
| B | `obb.py`, `decode.py`, `tests/test_obb.py`, `tests/test_decode.py` | **done 2026-11-26**: 60 tests; parity with Ultralytics 8.4.202 exact for both angle conventions (YOLO11s ONNX equal once tied scores are broken); only the `nms=None` layout is decoded; `class_index=None` only for 1-class outputs. Status file `scratchpad\build_obb\STATUS.md` |
| C | `georef.py`, `merge.py`, `postprocess.py` | **done 2026-11-26**: 61 tests; numpy only. Order changed and measured: fragment join **before** greedy NMS 0.3 (NMS first kept a median 0.83 of a 400 m bridge; join first 0.98-1.00 at p5). Join = prototype on 300 scenes per case (91.8 % correct, 99.5 % with the edge rule). One local metric frame for all mosaics (0.15 % scale error near the origin, ~2.4 % at 150 km on long batch strips). Confidence 0: 9 windows 0.89 s, 100 windows 19 s (decode 15.5 s); join capped at 1,000 boxes. `postprocess_outputs`, `BRIDGE_CLASS_VALUE`, `predict_session`, `WindowOutput` now exported from `bd_hot`. Status file `scratchpad\build_postprocess\STATUS.md` |
| D | `serve.py` (`predict_session`, `WindowOutput`, model checks, guards) | **done 2026-11-26**: 40 tests; model checks at the call (input `[1,3,S,S]`, S static or from `imgsz`, task `obb`, `nms=None` layout only, class named `bridge` from `names`); streams one window at a time; `bbox` goes to `postprocess`, not `predict_session`. Smoke on 15 Freetown z18 chips with random-weight exports: YOLO26s 640 8 windows 0.73-0.89 s, 1024 2 windows 0.54 s, YOLO11s 640 0.79 s. Open: a dynamic-shape YOLO26s export ran 2-3× slower per window (cause unknown, [?] in `inference.md`); `model_gsd_m` not read from ONNX metadata (decide with export). Status file `scratchpad\build_serve\STATUS.md` |
| E | `dataset.py`, `yolo_dataset.py`, dataset keys in `params.py` | **done 2026-11-26**: 95 tests; numpy + Pillow only. OSM lines → boxes with a provisional width rule (`width`, then `est_width`, then 4 m foot / 10 m other; E1 replaces it), curved ways split where they leave half a deck width of the chord; split by blocks of one window (7 tiles at z19, 14 at z20), each bridge owned by the split under its centre and greyed in the other; `cut_policy` `grey` (default) / `clip` / `iof`; bridge-centred windows on; `empty_window_ratio` 1/3; PNG windows at S × S, `data.yaml` `names: {0: bridge}`, temporary folder removed. Open: dual-carriageway clustering, `lanes`, minimum length, hard negatives, buffer size (off). Status file `scratchpad\build_dataset\STATUS.md` |
| F | `train.py`, `export.py`, training keys in `params.py`, `scripts/finetune.py`, `scripts/export_onnx.py` (batch/epoch ranges need D8) | **done 2026-11-26**: `train(...) -> TrainResult` (best.pt bytes, history, stats), `export_onnx_bytes(checkpoint, *, model_gsd_m)` (`nms=None`, opset 18, static S, metadata `model_gsd_m`), `serve.py` uses the ONNX `model_gsd_m` when the request does not set it. Verified on Ultralytics 8.4.202: `freeze_encoder` = 11 layers for YOLO26/YOLO11 (real run: only layers ≥ 11 trainable); a class named `bridge` copies DOTA row 8 into every class conv. Provisional (D8 open): epochs 10, batch 16, patience 3, AdamW lr 1e-3 (`auto` refused), augmentation degrees 180 / mosaic 0 / flips 0.5 / scale 0.1 / translate 0.1. Smoke: random yolo26n-obb, S = 128, 1 epoch CPU 4-7 s, export → serve → postprocess gives features, no folder left. Findings: Ultralytics' dataset check tries an Arial.ttf download on every run (switched off by `train`); fAIr sends every declared `inference.*` default, so the ONNX GSD only takes effect if the pack declares `model_gsd_m` under `training.*` only; the training image should set `YOLO_OFFLINE=1`. No real fine-tune run. Status file `scratchpad\build_train\STATUS.md` |
| G | `evaluate.py` (detector + cartographic levels, confidence sweep), `scripts/evaluate.py`, `scripts/predict.py` | **done 2026-11-27**: numpy only. `evaluate_split(session, chips, labels, params, *, split)` runs the real path (`predict_session` -> `postprocess_outputs`) and returns exactly `precision, recall, f1, line_f1, map50` (0.0 on an empty split). Detector level on the training-identical val windows, Ultralytics OBB settings (confidence 0.01, NMS 0.7, 101-point AP; perfect = 0.995). Cartographic level on merged predictions: both box axes, angle <= 20 deg, offset <= max(4 m, half deck), overlap >= 0.5 of the shorter (provisional until E2/E7), one-to-one matching in numpy (checked against scipy). 60 x 3 m deck turned 5 deg: polygon IoU 0.39, ProbIoU 0.51, axis match TP. Open: candidate cap 1,000 vs Ultralytics' 30,000 at confidence 0.01; an outline of a short wide bridge gets its long side as axis |

**Library complete (main session check, 2026-11-27):** 503 tests pass (12 warnings, all from Ultralytics/PyTorch's ONNX
exporter), `ruff check` / `ruff format --check` clean on `src tests scripts`, flat layout (23 modules, 5 scripts),
`import bd_hot` loads numpy and Pillow only, 49 public names in `bd_hot/__init__.py`, no mention of the other road library.
The main session also made the cross-module helpers public (`serve.inspect_model`, `ModelInfo`, `with_model_gsd`;
`dataset.bridge_owners`, `canvas_boxes`, `axis_aligned_bounds`), wrote `README.md` and added the `train` / `infer`
extras. Not verified: building a wheel, installing from a clean venv, a real fine-tune or real-weights inference.

Ownership while C, D and E run in parallel: `pyproject.toml` and `__init__.py` belong to the main session (agents report the
dependencies and exports they need); `params.py` belongs to E (C and D use the existing `DecodeParams`, `MergeParams`,
`PreprocessParams`, `InferenceParams`).

The `scratchpad\` folders are under the session scratchpad and are copied to the backup folder of section 1. If a part is
interrupted, resume its agent (session "Bridges"); if that is impossible, relaunch it with its STATUS.md as the starting point.

## 5. Next steps (research.md section 0.5)

1. Done: the network metrics and the docs cleanup.
2. Data feasibility and permissions: AOI inventory from `datasets.md` (pilot of 9 Global South AOIs), OAM licences.
3. E1 + E2: OSM bridge geometry (lengths, widths from US NBI / Dutch BGT / French LiDAR HD decks, width > length share) and
   the OSM-to-imagery offset at bridges.
4. E3: zero-shot DOTA YOLO26s / YOLO11s (class 8) at 0.2 / 0.3 / 0.45 / 0.6 m (needs the 21.7 MB checkpoint: ask first).
5. **Done 2026-11-27** (section 4b): build the rest of the library, one agent per part, in this order, following `research.md` section 13 and the topic
   documents: `tiles` + `mosaic` + `preprocess` (preprocessing.md), `obb` + `decode` (postprocessing.md, inference.md),
   `georef` + `merge` + `postprocess` (postprocessing.md), `serve` (inference.md), `dataset` + `yolo_dataset` (datasets.md,
   preprocessing.md), `train` + `export` (models.md, augmentation.md), `evaluate` (research.md section 10).
6. E4 fine-tuning, E5 forgetting, E6 merging on real predictions, final test, then the fAIr pack (fair_compliance.md
   checklist).

**E1-E6 run, started 2026-11-27 (user: "do from E1 to E6").** Downloads approved: NBI 2025 (53 MB), BGT decks (PDOK API),
Overpass extracts, OAM tiles (~100 MB for E2, <= 3 GB for the datasets), the DOTA YOLO26s/YOLO11s-obb checkpoints
(21.7 + 19.9 MB) and DOTAv1.zip (2.0 GB, for E5). Every download is logged in `research/data/DOWNLOADS.md`. Phase 1 runs three
agents in parallel, each with a STATUS.md: `research/experiments/E1/` (width model, lengths), `research/experiments/E2/`
(OSM-imagery offset on ~200 bridges), `research/experiments/data_build/` + `E3/` (OAM cluster crawl, fAIr-layout chips and
labels, zero-shot baseline). Phase 2 (after phase 1): E4 fine-tuning on the local RTX 4060 8 GB with the workspace `.venv`
(Python 3.12, torch cu126, Ultralytics 8.4.202), E5 forgetting on DOTA val, E6 merging on real predictions. Agents never edit
`src/`; library changes from the results are made by the main session afterwards.

**Data location (user, 2026-11-27):** `research/data` is a directory junction to `F:\HOTOSM\Bridges\bd-hot-data` (hard links
cannot cross drives; the junction keeps every path unchanged). The E: copy was verified file by file and removed.

**E1 done 2026-11-27** (`research/experiments/E1/`, STATUS.md and `out/proposed_width.json`): width table per OSM class fitted
on 1,161 single-way decks (US NBI 730, Dutch BGT 431); held-out median abs error 1.79 m vs 2.51 m for the current 4/10 m rule
(p90 5.4 vs 6.8 m). `width` tags sit ~1 m below the deck (tag + 1 m). Caveat: Global South carriageway tags are 30-40 % narrower
than the US/NL table, so the table may be too wide there (unvalidated). Wider than long: 7.6 % (NBI), 12 % (NL), 16 % pilot.
Pilot lengths (2,387 ways): median 8.4 m, p90 40 m, 55 % under 10 m; at 0.45 m 45 % of footbridge boxes are < 5 px wide, so
0.3 m is favoured. Proposed: `min_length_m` 4.0, length bins (0,5], (5,10], (10,20], (20,50], (50,100], >100 m, grey boxes
whose long side is < 12 px; 20-51 % of ways share a deck (clustering step needed); 44.6 % of NBI culverts with a deck width are
mapped as OSM bridges.

**E2 done 2026-11-27** (`research/experiments/E2/`, `results.md`, overlays in `sheets/`): 201 ways in 8 AOIs, all reviewed by
eye. Only 39 % show a distinct deck; 46 % show no bridge at all (mostly drain crossings under 10 m), 2 % stale, 9 % blurred.
Lateral offset median 1.0 m, p95 3.3 m (mean distance over the span p95 4.6 m); angle p95 8.6 deg; OSM ways are ~15 % longer
than the deck. No per-image shift. Proposed: `match_offset_m` 4 -> 5 m with raw OSM references, keep 20 deg, `snap_m` 4 -> 5 m,
no offset correction of labels, treat ways under 10 m / drain crossings as ignore (grey) unless a deck is visible.

**Data build + E3 done 2026-11-27** (`research/experiments/data_build/`, `E3/`; data in `research/data/oam/`, 63,218 chips,
1.76 GB): OAM crawl of 22,176 items; splits by cluster: 17 fine-tune (Africa 5, Asia 6, Latin America 6), dev 2 (Dar es
Salaam, Banjarbaru), Test A 5 (SL, UG, UY, PH, NP; 512 references), Test B Cox's Bazar footbridges, Test C Port-au-Prince +
Aquitania (confusers). 12 clusters excluded for broken imagery. E3 zero-shot (CPU; the venv's onnxruntime has no CUDA): best
F1 dev ~0.30, Test A 0.15-0.21, footbridges ~0; best threshold 0.01 (bottom of the grid); no GSD/S/model difference beyond the
intervals; recommended start `model_gsd_m` 0.3, S 640. Limits found: scripts hard-code the CPU provider, no recall by
bridge type in `evaluate`, flat no-data JPEG tiles count as imagery.

**Library updated from E1/E2 (main session, 2026-11-27, after E3):** `dataset.deck_width_m` uses E1's table
(`DECK_WIDTH_BY_CLASS_M`, `DECK_WIDTH_BY_LANES_M`, tag + 1 m up to 40 m); `DatasetParams.footway_width_m` removed;
`MergeParams.min_length_m` 0 -> 4.0; `EvalSettings.match_offset_m` 4 -> 5 m and length bins (5, 10, 20, 50, 100) m; network
`snap_m` / `tolerance_m` 4 -> 5 m. 509 tests pass, ruff 0.17.3 (workspace `.venv`) clean; docs updated.

**E4-E6 + final test done 2026-11-27 13:50** (one agent, GPU runs in sequence; STATUS.md in
`research/experiments/{E4,E5,E6,final}/`; full tables in `research.md` 0.7.5-0.7.9). No process left; no `bd_hot_*` folder
left in the temporary directory; the 9 GB window cache was deleted (rebuildable).

- **E4** (9 runs, S 640, 0.3 m, 17 clusters, dev = Dar + Banjarbaru, 182 refs): fine-tuning lifts dev F1 0.31 → 0.46-0.51;
  seed noise ±0.02. YOLO11s, more epochs, greying ways < 10 m, more empty windows: no gain. **Chosen r05** = YOLO26s-obb,
  all layers trainable, 10 epochs, other defaults, **confidence 0.25** (dev P 0.624, R 0.429, F1 0.508; ≥ 10 m 0.565).
  14 min training, 5.3 GB peak. ONNX parity (r01): 19/19 boxes, max score difference 0.0011.
- **E5** (DOTAv1 val, 785 bridges): DOTA bridge AP50 0.554 (base, 640) → 0.052 (r05); frozen r01 0.112. Strong forgetting
  either way; it grows with epochs. DOTAv1.zip downloaded in full (sha256 logged), only val kept (1.2 GB of tiles on F:).
- **E6** (r05): no merge 0.374 → NMS 0.503 → join + NMS 0.508 (dev); merge grid flat; overlap S/2 +0.01 for 2× windows.
  Defaults kept (S/4, 12°, 4 m, 15 m). Long bridges: 13/31 found, most missed ones get no prediction (a detection problem).
- **Final test** (r05 at 0.25 vs zero-shot at 0.01, same scorer): **Test A F1 0.408** (≥ 10 m 0.511) vs 0.178; Test B
  footbridges **0.030** vs 0.058 (fails); Test C 0.170 vs 0.070, with 0.8-1.3 false alarms per km².
- Model files: `research/data/weights/bridges_e4_r05.pt` and `research/data/weights/onnx/bridges_e4_r05.onnx`
  (`model_gsd_m` 0.3 in the metadata); r01-r09 kept alongside.

**Conclusion:** the design works for road and rail bridges (Test A more than doubled; about half of vehicle bridges and of
bridges over 20 m found, precision about 0.57); it fails on footbridges and drain crossings (no visible deck at 0.3 m); long
bridges are under-detected; the fine-tuned model is an OAM specialist. Details and the not-measured list: `research.md`
0.7.9.

**docs updated 2026-11-30:** `research.md` (header, 0.2, 0.5 state column, 0.6 D2/D4/D5, new 0.7, section 12 measured
values, 14 note, 15 D2/D5/D6/D8, D13, D14) and this file. The topic documents (`models.md`, `preprocessing.md`,
`inference.md`, `postprocessing.md`, `augmentation.md`) still carry their pre-experiment provisional values; section 0.7
overrides them.

**HF dataset `AyaHassan/osm-oam-bridges` evaluated 2026-11-30** (`research/experiments/hf_osm_oam_bridges/STATUS.md`;
41.4 MB of samples downloaded and logged): 2,356 rows, z18 PNG chips (~0.6 m), YOLO-OBB labels from a flat class width
table plus automatic box shifts of up to 11 m, ODbL labels / CC-BY imagery, 75 countries; 1,288 positives (786 bridges,
footbridges 9.7 %), 661 hard negatives. **Not used**: after removing overlap and non-RGB (DEM hillshade) chips only ~304
clean bridges at ≤ 0.3 m source GSD (+9 % on our 3,502); labels graded on 24 random positives: 46 % on a visible deck,
12.5 % wrong; most shifts ≥ 6 m are false snaps; its test split (Puerto Rico, Russia, 130 bridges) is not a Global South
test; its widths are not measured decks. **Leakage**: 89 of its chips sit on our dev / Test A / B / C imagery (Dar,
Montevideo, Bhaktapur, Cox's Bazar, Port-au-Prince, Aquitania), list in `overlap.json`. Kept ideas: "road along river" as a
hard-negative type. Optional fine-tune test (z19 re-fetch ~94 MB, ~35 min) only if the user asks.

## 6. Next steps (from 2026-11-30)

1. **Library update from E3-E6** (main session; small, offline tests):
   - `PreprocessParams.model_gsd_m` 0.45 → 0.3, with README, docs and `scripts/export_onnx.py` examples;
   - backbone freezing default per D13;
   - `confidence_threshold` 0.25 marked measured; footbridge note;
   - scripts: CUDA onnxruntime provider option; `evaluate`: recall by type and length bin; detection of flat no-data
     tiles; stricter fragment join across missing tiles;
   - then `ruff check`, `ruff format`, `pytest`.
2. Bring the topic documents' provisional values in line with `research.md` 0.7 (optional, docs only).
3. Optional experiments if the scope needs them: S 1024 / long-bridge sampling after fine-tuning, learning-rate sweep, clip
   vs grey cut policy, a second seed for r05, ONNX parity on r05, network metrics (APLS/TOPO) on real predictions, the
   deck clustering step.
4. Commit (only when the user asks; about 40 files are staged that no session command staged: review first).
5. E9: the fAIr pack (`fair_compliance.md` checklist), after D8, D11, D13 and D14.
6. 2026-12-02: samples of four non-OAM training sources (Netherlands BGT, French overseas BD TOPO, Puerto Rico OSM + NBI,
   GLH-Bridge) built at 0.3 m ground; results in `datasets.md` section 7, data in `F:\HOTOSM\Bridges\samples\`. Proposed
   next: train on them and test unchanged on OAM Test A/B/C (not started; needs the user's go-ahead), and hand-check the
   OAM test references first.

Open inputs from the user: D8 (GPU limits); D11 (serving limits, from the platform team); D13 (freezing default); D14
(footbridge scope).
