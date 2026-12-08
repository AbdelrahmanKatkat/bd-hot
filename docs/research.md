# Bridge detection with oriented boxes: research

Research for `bd-hot` (the helper library) and its future `fAIr-models` pack. It covers the model, data, preprocessing, decoding,
merging, training, and the evaluation, including bridge versions of APLS and TOPO (bd-hot's own, apls_topo.md). bd-hot is a
standalone repository. Written 2026-11-25; **updated 2026-11-26 with section 0**, which summarises eight detailed documents,
records the user's decisions of 2026-11-26 and corrects sections 1-16. **Updated 2026-11-30 with section 0.7: the measured
results of E1-E6 and the final test (run 2026-11-27)**, which settle most values that sections 0.2, 12 and 14 left to an
experiment. The library itself was built on 2026-11-26/27 (`progress.md` section 4b).
Where section 0 or a detailed document disagrees with sections 1-16, section 0 and the detailed document win; where section
0.7 disagrees with an earlier part of section 0, section 0.7 wins.

Every claim carries a tag:

- **[V]** verified in code or in a primary source (path or link given);
- **[M]** measured in this workspace (the script is named);
- **[P]** a proposal, to be confirmed;
- **[?]** open, with the experiment (section 14) or the decision (section 15) that settles it.

| Section | Content |
|---|---|
| **0** | **Status: detailed documents, current recommendation, corrections, review points, experiment order, decisions; 0.7 = experiment results (E1-E6, final test) and conclusion** |
| 1 | Summary and recommendation |
| 2 | What fAIr imposes |
| 3 | Bridges in OSM, and how labels are made from them |
| 4 | Datasets |
| 5 | Model choice |
| 6 | ONNX contract and decoding (model space) |
| 7 | Scale, mosaics and windows (preprocessing) |
| 8 | Map space: georeferencing and merging across windows |
| 9 | Training |
| 10 | Evaluation: detector, cartographic and network levels |
| 11 | APLS and TOPO for bridges (specification) |
| 12 | Parameters |
| 13 | Library and pack layout |
| 14 | Experiments, in order (one agent task each) |
| 15 | Decisions for the user |
| 16 | Sources |

---

## 0. Status on 2026-11-26: read this first

### 0.1 Detailed documents (the source of truth for each topic)

| Document | Topic | Key result |
|---|---|---|
| [datasets.md](datasets.md) | Public data, OAM + OSM, national open data, data plan | GLH-Bridge is the pretraining set; fAIr datasets carry OSM bridge **lines** |
| [preprocessing.md](preprocessing.md) | Chips → mosaic → model resolution → windows; training windows and labels | Chips are JPEG named `.tif` with an EPSG:4326 sidecar; integer per-chip resize |
| [augmentation.md](augmentation.md) | Ultralytics OBB augmentation, measured on synthetic bridges | Mosaic off; rotation 180°; Ultralytics ≥ 8.4.118 |
| [models.md](models.md) | Architecture, checkpoint, freezing, alternatives | YOLO26s-obb; `freeze=11`; class named exactly `bridge` |
| [inference.md](inference.md) | ONNX contract, CPU time, serving path | `nms=None`, output `(B, 4+nc+1, N)`; s model 91-95 ms per 640 window on 2 threads |
| [postprocessing.md](postprocessing.md) | Decoding, georeferencing, merging across windows | numpy decode = Ultralytics (parity 180/180); greedy NMS + agglomerative join |
| [apls_topo.md](apls_topo.md) | Bridge-APLS, Bridge-TOPO, crossing connectivity; validated prototype | Layer-aware graph on OSM node ids; defaults measured on synthetic scenes and Hue |
| [fair_compliance.md](fair_compliance.md) | The design against fAIr-models `develop` (validators, schemas, CI) | Nothing rules it out; a draft STAC passes after listed changes |

### 0.2 Current recommendation

| Item | Recommendation | Evidence |
|---|---|---|
| Task | `object-detection`, one class named exactly `bridge` (Ultralytics' `cls_remap` then copies DOTA's bridge class weights) | models.md |
| Output | GeoJSON `Polygon` (four corners) with `class` (1) and `confidence`; **no `label`** (removed upstream). No `length_m` / `width_m` / `bearing_deg` at first (D4, decided); revisit after E1/E6, and then only declared and only when the axis is reliable | postprocessing.md, fair_compliance.md |
| Model | **YOLO26s-obb** from the DOTAv1 checkpoint (D2, **confirmed by E4**: fine-tuned YOLO11s dev F1 0.436 vs YOLO26s 0.476 at the same settings): no DFL, so no 240/480/959 px reach limit for long boxes | models.md, 0.7 |
| Freezing | `freeze=11` freezes the whole backbone (layers 0-10) for YOLO11 and YOLO26. **Measured (E4/E5)**: all layers trainable gave the best dev F1 (0.508 vs 0.476/0.495 frozen) and the only clear map50 gain; freezing does not prevent forgetting (DOTA bridge AP50 0.11 frozen vs 0.05 unfrozen, from 0.55). The library default is still frozen: user decision (0.7.9) | models.md, 0.7 |
| Chips | JPEG files named `.tif`, georeferenced only by a `.tif.aux.xml` sidecar in EPSG:4326. Compute the georeference from `OAM-x-y-z` in EPSG:3857 (matches the sidecars to 7e-10 px) | preprocessing.md |
| Mosaic | Resize every chip of a zoom to the same integer `n = round(256·f)` px and paste it at its tile index (not `rasterio.merge`, which leaves seam rows in EPSG:4326). Byte-identical to resizing the whole mosaic; GSD error ≤ 0.5/n, recorded in the affine | preprocessing.md |
| Resize | Pillow `BOX` for shrinking (D12, decided after measuring: not equivalent to `cv2.INTER_AREA`, and no OpenCV in the serving image); enlarging with Pillow `BICUBIC` in two explicit 1-D passes (measured: closer to imagery recorded at the model GSD than bilinear in 8 of 8 real cases; preprocessing.md 4.1); one function for training and serving. Training windows written at S × S and trained with `imgsz=S`, so Ultralytics does not resize again | preprocessing.md |
| Windows | `S` is read from the ONNX input; overlap from measured bridge lengths. **Measured (E3/E4/E6)**: `model_gsd_m` **0.3 m**, `S` **640**, overlap **S/4 = 160 px**; S/2 gave +0.01 F1 for twice the windows. The library default `model_gsd_m` is still 0.45 (to change, 0.7.9) | preprocessing.md, 0.7 |
| ONNX | `nms=None` for both families: `images [B,3,S,S]` → `output0 [B,4+nc+1,N]`, opset 18, standard ops, ONNX = PyTorch within 6e-5 px. `nms=True` rejected (fixed thresholds) | inference.md |
| Decoding | Accept the 15-class DOTA output (bridge = class 8) and the 1-class output. Confidence filter, **top-1,000 candidate cap**, canonical form (`w` long side; Ultralytics never calls `regularize_rboxes`), ProbIoU Fast-NMS within a window, NMS IoU default **0.7** (sweep). **`confidence_threshold` 0.25 measured (E4)** for the fine-tuned model (dev F1 0.504 / 0.508 / 0.502 at 0.2 / 0.25 / 0.3); the zero-shot DOTA model needs 0.01; footbridges score below 0.25 | postprocessing.md, inference.md, 0.7 |
| Merging | An agglomerative fragment join on an axis fitted to piece centres **first**, then **greedy** ProbIoU NMS at 0.3 across windows on the joined boxes (built order, measured: NMS first deleted overlapping pieces of long bridges, a 400 m bridge kept a median 0.83 of its length; join first keeps 0.98-1.00 at the 5th percentile; Fast-NMS drops the far piece of a chain). The join uses a width-ratio test, a near-square waiver and optionally an edge rule (91% → 98% correct on synthetic cases). Never `oriented_envelope` of the union (a 10 m deck became 13-17 m). Flag joins across missing tiles. **E6 on real predictions**: no merge F1 0.374, NMS only 0.503, join + NMS 0.508 (dev); the merge grid is flat, so the defaults (12°, 4 m, 15 m) stay | postprocessing.md, 0.7 |
| Distances | EPSG:3857 metres × cos(latitude) for thresholds (angles within 0.19°, lengths within 0.67%); published lengths from `pyproj.Geod` | postprocessing.md |
| Augmentation | mosaic 0, degrees 180, flipud 0.5, fliplr 0.5, scale 0.1, translate 0.1, `close_mosaic` explicit; offline downsample-upsample and JPEG degradation for coarse zooms. Only `degrees` and `mosaic` exposed to fAIr users. Ultralytics ≥ 8.4.118 (fAIr pins 8.4.124) | augmentation.md |
| Labels | fAIr datasets built from OSM carry bridge **lines**; bd-hot turns lines into boxes. **Width rule fitted (E1, in the library)**: per-class deck widths from 1,161 US NBI / Dutch BGT decks, `lanes` ≥ 3 raises it, a `width` tag + 1 m wins (held-out median error 1.79 m vs 2.51 m for the old 4/10 m rule). Use outlines where they exist. All OSM bridge ways stay positive (greying ways < 10 m did not help, E4 r04) | datasets.md, 0.7 |
| Training | **Measured (E4)**: YOLO26s, all layers trainable, 10 epochs, batch 16, AdamW 1e-3, degrees 180, mosaic 0, empty-window ratio 1/3; more epochs, more empty windows and the "ignore short ways" policy gave nothing. Not run: learning-rate sweep, clip vs grey cut policy, augmentation variants, COCO start | augmentation.md, 0.7 |
| Metrics | Detector: `map50` (ProbIoU, Ultralytics-comparable) and polygon AP50 reported separately. Cartographic, **on merged AOI predictions**: axis-matched P/R/F1 (both box axes tried), completeness and excess, axis line F1. Network: crossing connectivity recall/precision (headline), bridge-macro APLS, Bridge-TOPO (endpoint), end-to-end Δ with a layer-aware reference | apls_topo.md |
| Serving | Live requests are 5 × 5 tiles at zoom 18-20 (1-9 windows, 1-4 s); timeouts 300 s; batch requests need a streaming `predict_session`; guards on mosaic size, windows and time; `onnxruntime < 1.29`; the parser accepts `iou_threshold` and `min_class_value` (sent by the CI smoke test) | inference.md |

### 0.3 Corrections to sections 1-16

| Section | Was | Now | Source |
|---|---|---|---|
| 1, 11, 13, D7 | Where the network metrics live was open | **Decided**: bd-hot implements them itself (`bd_hot.evaluate_network` and its modules, `eval` extra), with no external scoring package; specification in apls_topo.md | D7 (user, 2026-11-26) |
| 2 | Chips are 3-band RGB GeoTIFFs | JPEG named `.tif`, EPSG:4326 sidecar | preprocessing.md 2.1 |
| 2 | `base.py` lines 29-30; reference branch `models/deepforest_unet_tree` | fAIr-models is now on `develop` (`cef0147`), the real contract; zoom limits at lines 31-32 | inference.md, fair_compliance.md |
| 2, 13 | New packs point at `:dev` / `:dev-inference` until merged | Since `dc8ff87`, `test-model.yml:90` fails unless `mlm:training` is `ghcr.io/hotosm/fair-models/<model>:latest` | [V] fair_compliance.md |
| 2 | `chip_size` is auto-injected from `mlm:input` | Not injected; a fine-tuned `model_gsd_m` does not reach inference through promotion | fair_compliance.md |
| 2 | (missing) | Every trainable pack ships a `sample/` dataset (8 × 8 tiles) with mapped OSM bridges; the STAC needs `fair:label_geometry_types ["polygon","line"]`, `fair:osm_tags {"bridge":["*"],"man_made":["bridge"]}` with explicit values, `providers`, `raster:bands`; the integration test runs at confidence 0 | fair_compliance.md |
| 1, 8 step 6 | Properties `confidence`, `class`, `label` | No `label` (`dfb6d90`) | postprocessing.md |
| 3.3, 10.2 | Only near-square boxes (ratio < 1.5) have an ambiguous axis | Try both axes for every box: an 8 × 20 m short, wide bridge (ratio 2.5) needs its cross axis | apls_topo.md 7.2 |
| 4.1 | GLH-Bridge ~103 GB | 55.9 GB of files (103 GB includes history); test labels not public; 4,807 labelled images (45.3 GB); no evidence of georeferencing; US sites chosen from the NBI | datasets.md 2.2 |
| 4.1 | (GLH-Bridge bridges per split unknown) | Labels downloaded (D10, commit `0fbe6f9`): train 3,613 images / 34,609 bridges (74 empty images, 66 difficult); val 1,194 / 12,453 (25 empty, 7 difficult). DOTA-style lines `x1 y1 ... x4 y4 bridge difficult`, no header lines. Long side median 52 px (p90 154-169, max 3,783); short side median 21-22 px; aspect ratio median 2.3-2.5 (p10 1.2, p90 7.4-7.8); 180 boxes longer than 959 px | [M] D10 |
| 4.1 | DOTA 3,760 / 21,433 bridges | Totals including unreleased test labels; GLH-Bridge's table gives 2,541 (v1.0) / 3,043 (v2.0), probably the released splits | datasets.md 2.2 |
| 4.1 | DIOR-R licence uncertain | CC BY-NC 4.0 confirmed on the authors' page | datasets.md |
| 4.2 | (no numbers) | Pilot over 9 Global South AOIs: 2-583 bridge ways under usable OAM; footbridges up to 82% (Cox's Bazar); a third of Dar es Salaam bridge ways < 10 m; culverts per bridge 0.05-10.8 by mapping project; some OAM items have no licence | datasets.md |
| 5.1 | YOLO26 DOTA mAP as listed | Official numbers are multi-scale; single-scale about 1 point lower (s 79.7, m 80.0). Single-scale bridge AP for YOLO26-obb n-x: 52.1 / 55.5 / 56.4 / 56.2 / 57.3 (RiO-DETR, ECCV 2026) | models.md 5.3 |
| 5.1 | PKINet on MMRotate 0.x | MMEngine (1.x) stack | models.md |
| 6.3, 12 | NMS IoU 0.5 in predict/export | 0.7 (`default.yaml:56`) | postprocessing.md |
| 6.4 | The angle of elongated boxes is under-weighted | The angle term is, but ProbIoU charges 128× more than it for a 5° error at aspect ratio 10; the real risk is ProbIoU saturating for very thin boxes | models.md 5.3 |
| 7.2 | Resize each chip by the scale and paste | Only with a whole-number chip size `n` (otherwise seams); check the georeference against the EPSG:4326 sidecar | preprocessing.md 10 |
| 7.3 | `S` is a setting | `S` is the ONNX input size, read from the session | preprocessing.md |
| 8 steps 3-4 | Fast-NMS across windows, then the join; join box = `oriented_envelope` of the union; lateral test from each piece's own axis | The join **before** greedy NMS (measured at build); joint axis fit; lateral offset of centres against the fitted axis; width-ratio test | postprocessing.md 3.3, 3.4 |
| 9.1 | `freeze` as spd-hot | `freeze=11` (whole backbone) | models.md |
| 9.1 | Reduce Ultralytics' mosaic | Off. With 10 epochs and `close_mosaic: 10` it was never on in spd-hot; with it on, only 7-15% of long bridges reach the network whole | augmentation.md |
| 9.1 | DOTA/Ultralytics drop cut bridges below 70% | That is the offline split; Ultralytics' training augmentation keeps stubs down to about 1% of a bridge, so cut bridges must be handled in bd-hot's window writer | preprocessing.md, augmentation.md |
| 9.1 | Blocks at least one window wide | Quantified: 7 tiles at z19, 14 at z20, for 1024 px at 0.45 m and latitude 27.6° | preprocessing.md 8.4 |
| 9.2 | (GLH-Bridge reweights samples) | Its "shape-sensitive sample re-weighting" weights the regression loss; it trained with flips only | augmentation.md |
| 10.2 | Pack metrics on validation windows | Cartographic metrics on merged, georeferenced AOI predictions; window AP only for debugging | section 0.4 |
| 11.2 | Shared OSM nodes → coordinate equality is exact | Key by node id; coordinates only as a fallback; `build_graph` must share only vertices (it joined an overpass at coinciding interpolated points); decks protected from cleaning | apls_topo.md 1.1 |
| 11.3 | Attach to the nearest road within `join_m` | Under-deck filter, both axes, oriented ranking; `join_m` 8 m | apls_topo.md |
| 11.4 | TOPO origins on the deck, fixed radius | Endpoint origins, holes over the deck up to 50 m beyond the far end; deck origins add a cliff at `tolerance_m` | apls_topo.md |
| 11.5 | Restored if route ≤ 1.25 · L | Route ≤ L + 20 m (`slack_m`) between two distinct placed ends | apls_topo.md |
| 11.3 | Area left out without reference bridges | Pooled per bridge over the split, so false bridges in empty areas stay visible | apls_topo.md |
| 11.7 | Planar noding acceptable end-to-end | The reference is layer-aware in every mode (planar noding scored a map with false overpass junctions 1.000 against 0.889 layer-aware); bd-hot's metric functions on 40 m corridors | apls_topo.md 7.6 |
| 12 | `merge_angle_deg`, `merge_gap_m`; `min_length_m` from E1 | Add `merge_offset_m`, `merge_requires_edge`; `min_length_m` off until E1 (the integration test needs features); training keys add `close_mosaic` | postprocessing.md, augmentation.md |

### 0.4 Points adopted from the external review (2026-11-26)

An external review of sections 1-16 was checked against the measurements above. Adopted:

1. Record licence terms separately for data, imagery and weights; DOTA's wording is "academic only". Non-commercial use is
   accepted by the user, so nothing is rejected; the STAC licence is decided (D1).
2. Report two DOTA counts (all annotated, and downloadable).
3. Write absence as "no suitable public drone bridge dataset was found in this search".
4. Fit the width rule with its uncertainty, not one width per road class.
5. Split by bridge and AOI with a buffer, before cutting windows; held-out AOIs with hand-checked labels as test sets.
6. Bridge-aware window sampling as a fourth cut-bridge policy in E4.
7. Choose YOLO11/YOLO26 on bridge numbers; the decoder accepts the 15-class baseline.
8. No loss change before a baseline shows the angle is limiting.
9. AdamW learning-rate sweep; frozen vs partial vs full backbone; COCO start as a control.
10. Add 0.2 m to the model-resolution candidates in E3 (footbridges).
11. Request guards and grouped/streamed processing for large requests.
12. Fragment merging with cluster-level checks and an uncertainty flag across missing tiles.
13. Shapely in serving: implement merging and the minimum rotated rectangle in numpy, or add shapely to the core; decide
    explicitly.
14. Publish bearing and length only when the axis is reliable; in evaluation choose the axis from the roads.
15. Cartographic metrics on merged AOI predictions; completeness and excess reported separately; one-to-one matching
    maximises the number of valid matches first.
16. An explicit empty-case policy that keeps false positives visible.
17. The APLS/TOPO graph points (node identity, protected decks, oriented attachment, distinct ends, layer-aware reference in
    both modes, documented ties, endpoint TOPO, controlled monotonicity tests): all in apls_topo.md.
18. Evaluation settings frozen before the final test and never exposed as inference parameters.

Not adopted: mandatory local UTM (corrected 3857 is within 0.67%), a `label` property (removed upstream), reconstruction-
uncertainty properties and route-weighted APLS (revisit after E6), an endpoint head and a road-aware graph output (out of scope
for fAIr, which has no road input and outputs polygons).

### 0.5 Experiment order (replaces section 14's order)

| Step | Experiments | Output | State (2026-11-27, section 0.7) |
|---|---|---|---|
| 1 | Data feasibility and permissions: AOI inventory, OAM licences, bridge counts per AOI | approved data list | **Done** (data build: 27 clusters used, 12 excluded, 63,218 chips) |
| 2 | E1 + E2: OSM bridge geometry (lengths, widths from real decks, curvature, width > length share) and OSM-OAM offset at bridges | width rule, `min_length_m`, tolerances | **Done**, in the library |
| 3 | E3: zero-shot DOTA YOLO11s/YOLO26s (class 8) at 0.2 / 0.3 / 0.45 / 0.6 m | baseline, model resolution, `S` | **Done**: 0.3 m, 640 |
| 4 | E7 + E8: metric validation on synthetic and real cases (done in prototype, apls_topo.md) and ONNX parity | trusted scorer and decoder | **Done** (E8 parity on r01 only) |
| 5 | E4: fine-tuning (model, freezing, learning rate, cut-bridge policy, augmentation, empty-window ratio) + confidence sweep | model and defaults | **Done** (9 runs; lr, cut policy, augmentation not run) |
| 6 | E5: forgetting check on DOTA bridges | retained skill | **Done**: strong forgetting |
| 7 | E6: merging ablation on real predictions | merge defaults | **Done**: defaults kept |
| 8 | Final test on frozen settings and unseen AOIs | final numbers | **Done**: Test A F1 0.408 |
| 9 | E9: fAIr pack and the validation ladder | PR candidate | Not started |

### 0.6 Decisions (user, 2026-11-26)

| # | Decision | Status |
|---|---|---|
| D1 | Licence the pack's STAC declares | **Decided**: `other`, with two `rel: license` links: Ultralytics AGPL-3.0 for the weights, plus the data terms. Precedent: `dinov3_damage` on fAIr-models `develop` |
| D2 | YOLO26s vs YOLO11s | **Decided and confirmed by E4 (2026-11-27)**: YOLO26s-obb (fine-tuned dev F1 0.476 vs 0.436 for YOLO11s; zero-shot the two were within noise) |
| D3 | Mosaic windows | Settled: yes |
| D4 | Optional properties | **Decided**: start without `length_m`, `width_m`, `bearing_deg`. Recommendation after E1/E6 [P]: keep them out, since long bridges are mostly missed or split (13/31 long bridges found on Test A) and the axis is not reliable enough to publish |
| D5 | Labels | Settled: lines → boxes with the E1 width rule (in the library); outlines where present; every OSM bridge way positive |
| D6 | One class | Settled |
| D7 | Where APLS/TOPO lives | **Decided**: implemented standalone in bd-hot (`bd_hot.evaluate_network` and its modules, `eval` extra), specified in apls_topo.md; no external scoring package |
| D8 | GPU memory and time limits | Open: awaiting the real numbers |
| D9 | Workspace rule "new packs use `:dev` tags" | **Done**: the workspace files now follow the `:latest` / `:latest-inference` rule that `develop` requires (main session, 2026-11-26) |
| D10 | Downloads to settle open counts | **Done** for GLH-Bridge labels (commit `0fbe6f9`): train 3,613 images / 34,609 bridges, val 1,194 / 12,453; box statistics in 0.3 (row 4.1) [M]. FLAIR-HUB footprints: **skipped** |
| D11 | Serving limits (memory, timeout, largest bbox) | Open: to ask the platform team |
| D12 | Resize library in serving | **Done and decided**: Pillow `BOX` and `cv2.INTER_AREA` are **not** equivalent except at factors 1/2 and 1/4 (mean absolute difference 0.9-6.1 grey levels, max up to 122 at other factors; 15 Freetown chips and a synthetic thin-bar chip). Each is self-consistent (per-chip resize = whole-mosaic resize, max difference 0). Use Pillow `BOX` for shrinking in both training-window writing and serving; no OpenCV in the serving image [M] (scratchpad `resize_box_vs_area/box_vs_area.py`) |

### 0.7 Experiment results (run 2026-11-27, recorded 2026-11-30) [M]

Every number here was measured; the full record (scripts, logs, JSON, overlays) is in `research/experiments/<E>/STATUS.md`
(git-ignored; `research/data` is a junction to `F:\HOTOSM\Bridges\bd-hot-data`). Training ran on a local RTX 4060 Laptop
(8 GB) with Ultralytics 8.4.202 and torch cu126; evaluation ran the real serving path (ONNX on CPU, `predict_session` →
`postprocess_outputs`). Scorer: the cartographic level of `bd_hot.evaluate` on merged AOI predictions (axis match on both box
axes, angle ≤ 20°, offset ≤ max(5 m, half the deck), overlap ≥ 0.5 of the shorter), against raw OSM bridge ways clipped to
the imagery, with 95 % Wilson intervals. "F1 ≥ 10 m" scores only ways of at least 10 m.

#### 0.7.1 E1: OSM bridge geometry and the width rule

- Width table per OSM class fitted on **1,161 single-way decks** (US NBI 730, Dutch BGT 431). Held-out median absolute error
  **1.79 m** against 2.51 m for the old 4 m / 10 m rule (p90 5.4 vs 6.8 m).
- A `width` tag sits about 1 m below the deck, so the rule uses tag + 1 m (up to 40 m). `lanes` ≥ 3 on a road raises the width
  (3 lanes 17.6 m, 4 lanes 23.0 m). In the library as `dataset.DECK_WIDTH_BY_CLASS_M` / `DECK_WIDTH_BY_LANES_M`.
- Caveat: Global South carriageway tags are 30-40 % narrower than the US/NL table, so the table may be too wide there
  (unvalidated).
- Bridges wider than long: 7.6 % (NBI), 12 % (NL), 16 % (pilot), so both box axes must be tried in matching.
- Pilot lengths (2,387 ways in 9 Global South AOIs): median 8.4 m, p90 40 m, **55 % under 10 m**. At 0.45 m, 45 % of footbridge
  boxes would be under 5 px wide, which favours 0.3 m.
- 20-51 % of decks carry more than one OSM way (dual carriageways, sidewalks): a clustering step is still missing.
- 44.6 % of NBI culverts with a deck width are mapped as bridges in OSM: culverts are label noise, not only confusers.
- Adopted in the library: `min_length_m` 4.0; length bins (5, 10, 20, 50, 100) m.

#### 0.7.2 E2: OSM-to-imagery offset at bridges

- 201 OSM bridge ways in 8 AOIs, all checked by eye. Only **39 % show a distinct deck**; **46 % show no bridge at all**
  (mostly drain crossings under 10 m); 2 % stale; 9 % blurred.
- Where a deck is visible: lateral offset median 1.0 m, p95 3.3 m (mean distance over the span p95 4.6 m); angle p95 8.6°;
  OSM ways are about 15 % longer than the deck; no per-image shift.
- Adopted in the library: `match_offset_m` 4 → 5 m, angle 20° kept, network `snap_m` / `tolerance_m` 4 → 5 m; no offset
  correction of labels.

#### 0.7.3 Data build

- OAM catalogue crawl of 22,176 items, grouped into aerial clusters (GSD ≤ 0.30 m, eligible licence); bridge counts per
  cluster from Overpass; chips from the OAM raster API at zoom 19 in the fAIr layout (`OAM-x-y-19.tif` + `.aux.xml`), labels
  = OSM bridge ways and `man_made=bridge` outlines, plus negatives (culvert, ford, pier, weir, dam) for the confuser test.
- **63,218 chips, 1.76 GB**, split by cluster (never by window):

  | Split | Clusters | Use |
  |---|---|---|
  | Fine-tune | 17 (Africa 5, Asia 6, Latin America 6) | training and Ultralytics validation (spatial blocks) |
  | Dev | Dar es Salaam (TZ), Banjarbaru (ID); 182 references | every model and threshold choice |
  | Test A | Freetown (SL), Kampala (UG), Montevideo (UY), Quezon (PH), Bhaktapur (NP); 512 references | final number, frozen settings |
  | Test B | Cox's Bazar (BD), footbridges; 581 references | footbridge stress test |
  | Test C | Port-au-Prince (HT), Aquitania (CO); 407 references | confusers and false alarms per km² |

- 12 clusters were excluded by an automatic imagery check (saturated rendering, blurry non-ortho photos). The OAM raster API
  returns flat no-data tiles that the library still reads as imagery (open item).

#### 0.7.4 E3: zero-shot baseline (DOTA checkpoints, class 8, no fine-tuning)

- Dev, 8 configurations (YOLO26s / YOLO11s × 0.2 / 0.3 / 0.45 / 0.6 m, S 640): best F1 **0.27-0.32**, always at confidence
  0.01-0.02, recall 0.19-0.23. GSD, model and S (1024 tried at 0.3 m) differ only inside the intervals.
- Test A: YOLO11s 0.214, YOLO26s 0.178 (≥ 10 m: 0.27). Test B footbridges: 0.06-0.10. Test C: 0.15-0.20 (Aquitania).
- CPU cost per km² (single process): 7.1-7.3 s at 0.2 m, 3.6-3.9 s at 0.3 m, 2.1-2.2 s at 0.45 m, 1.5-1.6 s at 0.6 m.
- A 330 m Freetown road bridge was found by no configuration, even at confidence 0.05.
- Chosen start for fine-tuning: **`model_gsd_m` 0.3 m, S 640** (matches E1's footbridge widths; cheapest of the fine options).

#### 0.7.5 E4: fine-tuning

Setup for every run: S 640, 0.3 m, the 17 fine-tune clusters pooled (3,353 training windows, 3,567 validation windows),
library defaults unless stated (batch 16, AdamW 1e-3, patience 3, degrees 180, mosaic 0, empty-window ratio 1/3, cut policy
grey). Dev = Dar es Salaam + Banjarbaru pooled; P, R, F1 at each run's best confidence; map50 = mean of the two clusters.

| Run | Setup | Epochs (best) | Train min | Peak GPU | P | R [95 %] | F1 (conf) | F1 ≥ 10 m | line F1 | map50 | DOTA bridge AP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zero-shot | DOTA YOLO26s, class 8 | – | – | – | 0.549 | 0.214 [0.16-0.28] | 0.308 (0.01) | 0.360 | 0.224 | 0.045 | 0.554 |
| r01 | YOLO26s, backbone frozen | 10 (10) | 21.1 | 3.1 GB | 0.574 | 0.407 [0.34-0.48] | 0.476 (0.25) | 0.492 | 0.320 | 0.221 | 0.112 |
| r02 | YOLO11s, frozen | 10 (7) | 22.1 | 2.3 GB | 0.486 | 0.396 [0.33-0.47] | 0.436 (0.25) | 0.457 | 0.298 | 0.151 | 0.107 |
| r03 | r01, 25 epochs, patience 6 | 18 (12) | 26.2 | 3.1 GB | 0.596 | 0.374 [0.31-0.45] | 0.459 (0.3) | 0.491 | 0.339 | 0.193 | 0.047 |
| r04 | r03 + ways < 10 m greyed as ignore | 25 (25) | 27.3 | 3.1 GB | 0.586 | 0.374 [0.31-0.45] | 0.456 (0.35) | 0.473 | 0.332 | 0.199 | 0.028 |
| **r05** | **YOLO26s, all layers trainable** | 10 (10) | 14.2 | 5.3 GB | 0.624 | 0.429 [0.36-0.50] | **0.508 (0.25)** | **0.565** | **0.401** | **0.250** | 0.052 |
| r06 | r01 with seed 1 | 10 (10) | 14.8 | 3.2 GB | 0.661 | 0.396 [0.33-0.47] | 0.495 (0.25) | 0.525 | 0.349 | 0.209 | 0.091 |
| r07 | r05, 20 epochs | 20 (16) | 29.1 | 5.3 GB | 0.579 | 0.445 [0.37-0.52] | 0.503 (0.2) | 0.556 | 0.388 | 0.224 | 0.037 |
| r08 | r05 on 9 of 17 clusters | 10 (10) | 22.3 | 5.2 GB | 0.576 | 0.418 [0.35-0.49] | 0.484 (0.2) | 0.517 | 0.360 | 0.223 | 0.036 |
| r09 | r05, empty-window ratio 1 | 10 (10) | 32.6 | 5.3 GB | 0.622 | 0.407 [0.34-0.48] | 0.492 (0.2) | 0.533 | 0.357 | 0.205 | 0.027 |

Train minutes include about 10 minutes of window writing where a run wrote its own windows.

- **Fine-tuning works**: dev F1 0.31 → 0.46-0.51; recall doubles (0.21 → 0.37-0.45).
- **Noise**: r01 and r06 differ only by seed and move F1 by ±0.02; with 182 references, gaps under about 0.03 are noise.
- **Inside the noise, so not adopted**: YOLO11s (D2 stays YOLO26s); more epochs (r03, r07); greying ways < 10 m (r04, also on
  ways ≥ 10 m); more empty windows (r09). Half the data (r08) is 0.024 lower, so more data helps only slightly.
- **Unfreezing (r05) is the best point** and the only change that also lifts Dar map50 (0.207 vs 0.129 for both frozen
  seeds). It trains faster per run (14 min) and still fits 8 GB at batch 16.
- **Chosen: r05** (YOLO26s-obb, `freeze_layers` 0, 10 epochs, other defaults) at **confidence 0.25**; dev F1 is flat around
  it (0.504 / 0.508 / 0.502 at 0.2 / 0.25 / 0.3). The model is under-confident: almost no box scores above 0.5.
- **Training finishes cleanly**: no `bd_hot_*` folder left in the temporary directory after any run. Two trainings at once on
  Windows crashed a DataLoader worker: run one at a time.
- **ONNX parity (E8, r01)**: the bd-hot ONNX path on CPU reproduced 19/19 boxes of Ultralytics' `.pt` predict on 15 Dar
  windows (ProbIoU > 0.9), plus one at the threshold edge; largest score difference 0.0011. Not repeated on r05 (same export).
- **Failure overlays**: false positives are embankments between ponds or paddies, roads over drains that OSM maps as culverts,
  and real canal crossings that OSM does not map (so precision is probably under-estimated); misses are decks that cannot be
  seen, footbridge ways over drains, a wide dual-carriageway river bridge and motorway overpasses.

#### 0.7.6 E5: forgetting on DOTA bridges

DOTAv1 val (458 images → 5,297 tiles of 1024 px with 200 px overlap, 785 bridges), bridge AP50 from
`bd_hot.evaluate.detector_metrics` (ProbIoU, confidence 0.01).

| Model | Size | Bridge AP50 |
|---|---|---|
| YOLO26s-obb DOTA (class 8) | 1024 / 640 | 0.600 / 0.554 |
| YOLO11s-obb DOTA (class 8) | 1024 / 640 | 0.609 / 0.590 |
| r01 frozen, 10 epochs | 640 / 1024 | 0.112 / 0.181 |
| r06 frozen, seed 1 | 640 | 0.091 |
| r02 YOLO11s frozen | 640 | 0.107 |
| r03 / r04 frozen, 18 / 25 epochs | 640 | 0.047 / 0.028 |
| **r05 (chosen) unfrozen, 10 epochs** | 640 / 1024 | **0.052 / 0.104** |
| r07 unfrozen, 20 epochs | 640 | 0.037 |

- The chosen model loses **83-91 %** of its DOTA bridge skill. A frozen backbone keeps only about 20 %; forgetting grows with
  epochs. The fine-tuned model is a specialist for 0.3 m OAM drone and aerial imagery.
- Caveats: DOTA tiles were fed at their own resolution (not resampled to 0.3 m); the fine-tuned model sees only bridge vs
  background and fires 50-90k boxes at confidence 0.01 (the base model 2.5-3k).
- Freezing is therefore not a protection against forgetting here; the frozen-default lesson from td-hot/spd-hot does not
  carry over.

#### 0.7.7 E6: merging on real predictions (r05 at 0.25)

| Set | Overlap | No merge | NMS only | Join + NMS (default) | Long bridges found |
|---|---|---|---|---|---|
| Dev (182 refs, 5 long) | 160 | 0.374 | 0.503 | 0.508 | 2/6 |
| Dev | 320 | 0.258 | 0.506 | 0.515 | |
| Test A long-bridge clusters, Freetown + Montevideo (345 refs, 31 ≥ 100 m) | 160 | 0.338 | 0.478 | 0.479 | 13/31 (0.62 fragments per long bridge) |
| same | 320 | 0.239 | 0.480 | 0.487 | 14/31 |

- Without merging, overlapping windows double-count bridges (dev precision 0.32). NMS fixes that; the join adds precision,
  line F1 and fewer fragments.
- The merge grid (angle 8/12/20°, offset 2/4/8 m, gap 5/15/30 m) is flat (F1 0.478-0.480 on Test A); an 8 m offset gives
  fewer fragments but loses 2 true positives on both sets. **Defaults kept**: overlap S/4 = 160 px, 12°, 4 m, 15 m.
- Overlap S/2 doubles the windows (Montevideo 2,672 → 5,377) for +0.01 F1 and one more long bridge: not worth it.
- **Long bridges are a detection problem, not a merging one**: most missed Montevideo long bridges get no prediction at all.
- Caveat: Test A was used for this check because dev had only 5 long bridges; nothing was tuned on it.

#### 0.7.8 Final test (frozen settings: r05, 0.3 m, S 640, overlap 160, merge defaults, confidence 0.25)

Compared with the zero-shot YOLO26s at its dev-best confidence 0.01, same scorer.

| Set | Refs | r05 P [95 %] | r05 R [95 %] | r05 F1 | r05 F1 ≥ 10 m | Zero-shot F1 (≥ 10 m) |
|---|---|---|---|---|---|---|
| **Test A** (5 countries) | 512 | 0.574 [0.52-0.63] | 0.316 [0.28-0.36] | **0.408** | **0.511** | 0.178 (0.272) |
| Test B, footbridges (Cox's Bazar) | 581 | 0.562 [0.33-0.77] | 0.015 [0.01-0.03] | **0.030** | 0.059 | 0.058 (0.102) |
| Test C, confusers (Port-au-Prince, Aquitania) | 407 | 0.430 [0.34-0.53] | 0.106 [0.08-0.14] | 0.170 | 0.229 | 0.070 (0.085) |

- **Test A per cluster (F1)**: Montevideo 0.541, Freetown 0.314, Quezon 0.278, Bhaktapur 0.267 (16 refs), Kampala 0.204.
- **Test A recall by type**: vehicle bridges 145/311 (47 %), outlines 19/29, footways 22/217 (10 %).
- **Test A recall by length**: < 5 m 1/100, 5-10 m 16/112, 10-20 m 42/114, 20-50 m 70/122, 50-100 m 21/34, ≥ 100 m 12/30.
- **Test B fails**: 1/462 footways found at 0.25; footbridge scores sit below the threshold. Even the best threshold in
  hindsight (0.05) gives only F1 0.128. Most footbridge ways over camp drains show no deck at 0.3 m.
- **Test C false alarms**: 1.26 per km² (Aquitania, 10.3 km²) and 0.84 per km² (Port-au-Prince, 34.5 km²) at 0.25, mostly
  embankments and road crossings; zero-shot fires 0.10-0.17 per km² because it barely fires at all. Confusers hit at 0.25:
  culverts 3/20 and 6/282, piers 0/13 and 2/31, fords 0/19 and 0/198, dams and weirs 0.
- Kampala: false positives are mostly road crossings of drains that OSM maps as culverts (label-policy noise as much as model
  error); misses are rows of tiny footway "bridges" over drains.

#### 0.7.9 Conclusion

1. **The design works for road and rail bridges.** One YOLO26s-obb, fine-tuned on 17 OAM clusters in about 15 minutes of
   training (plus about 10 minutes of window writing) on a laptop GPU, more than doubles the zero-shot F1 on unseen countries
   (Test A 0.178 → 0.408; 0.511 on ways ≥ 10 m) at a precision of about 0.57. It finds about half of vehicle bridges (47 %)
   and of bridges over 20 m (55 %).
2. **It does not work for footbridges and drain crossings** (Test B F1 0.03; recall under 5 m: 1 %). At 0.3 m most of them
   show no deck (E2: 46 % of OSM bridge ways show no bridge at all). This is a limit of the imagery and of the labels, not a
   threshold choice; it needs its own effort (finer GSD, a footbridge class, or excluding them from the target) and must be
   stated in the pack's README.
3. **Long bridges are under-detected** (13/31 at ≥ 100 m on the long-bridge clusters). Merging is not the cause; S 1024
   after fine-tuning and long-bridge training samples were not tried.
4. **The fine-tuned model is a specialist**: it forgets DOTA almost completely, and freezing does not prevent it. For fAIr
   this matters only if users expect the model to work on satellite imagery like DOTA's.
5. **The library is right as built, with these measured settings**: `model_gsd_m` 0.3, S 640, overlap S/4, NMS 0.7,
   confidence 0.25, merge 12° / 4 m / 15 m, `min_length_m` 4, the E1 width rule, all OSM bridge ways positive, 10 epochs,
   batch 16, AdamW 1e-3.
6. **Library changes still to make** (main session, not done yet):
   - `PreprocessParams.model_gsd_m` default 0.45 → **0.3** (README, docs and `scripts/export_onnx.py` examples too);
   - backbone freezing: make all layers trainable the default (`freeze_encoder` false) **or** have the pack pass
     `freeze_layers=0` — **user decision**, given the forgetting trade-off;
   - mark `confidence_threshold` 0.25 as measured and document that footbridges need a lower threshold;
   - scripts: an option for the CUDA onnxruntime provider (now hard-coded CPU);
   - `evaluate`: recall by bridge type and length bin (done in `research/` only);
   - detect flat no-data tiles (they count as imagery now); tighten the fragment join across missing tiles (one Test B box
     spanned a no-data gap); `join_fragments` hits its 1,000-box cap at sweep thresholds 0.01-0.02 (harmless at 0.25);
   - optional: a per-label "ignore" (`DatasetParams.ignore_shorter_than_m`, default 0) — it did not help in E4 (r04).
7. **Not measured**: learning-rate sweep, clip vs grey cut policy, augmentation variants, COCO start, S 1024 and 0.2 m after
   fine-tuning, the deck clustering step (20-51 % of decks carry several ways), the width table in the Global South, ONNX
   parity on r05, more than one seed per setup (except r01/r06), DOTA forgetting at 0.3 m, the network metrics (APLS/TOPO)
   on real predictions.
8. **Open user decisions**: D8 (GPU limits; locally batch 16 needs 3.1 GB frozen and 5.3 GB unfrozen at S 640), D11 (serving
   limits), the freezing default, and the footbridge scope.

Model files (git-ignored): `research/data/weights/bridges_e4_r05.pt` (21.5 MB) and
`research/data/weights/onnx/bridges_e4_r05.onnx` (39.2 MB, `model_gsd_m` 0.3 in its metadata); r01-r09 are kept alongside.

---

## 1. Summary and recommendation

| Item | Recommendation |
|---|---|
| Task | `object-detection`, one class `bridge`, oriented bounding boxes (OBB) |
| Output | GeoJSON `Polygon`: the four corners of each box, with `confidence`, `class` and `label` |
| Model | Ultralytics YOLO11-obb or YOLO26-obb, size s or m. Fine-tune from the DOTAv1 checkpoint (where `bridge` is class 8); non-commercial terms are accepted (user, 2026-11-25) |
| Input | Not one 256 px chip at a time. Stitch the chips of a request into a mosaic, resample it to one ground resolution, and cut it into overlapping windows |
| ONNX | Level 2. Inside the graph: network, anchors and box decoding. Outside, in numpy: confidence filter, rotated NMS (ProbIoU) and the canonical box form |
| Merging | Map every window's boxes to metres, suppress duplicates where windows overlap, and join the pieces of a bridge that a window edge cut |
| Labels | Use `man_made=bridge` outlines where they exist (rare). Otherwise buffer the OSM bridge ways by an estimated width (`width` is tagged on only 2% of bridge ways) |
| Metrics | Three levels (section 10): |
| | 1. Detector: mAP50 with ProbIoU, comparable with Ultralytics |
| | 2. Cartographic: bridge axes matched in metres |
| | 3. Network: Bridge-APLS, Bridge-TOPO and crossing recall/precision, on bd-hot's own layer-aware road graph (apls_topo.md) |

### Main risks

1. **Bridges longer than a chip.** A 60 m bridge spans 400 px at zoom 20, and a zoom-20 chip covers only 38 m. Mosaics and
   merging are needed (sections 7 and 8).
2. **Domain gap.** Public bridge data is mostly Google Earth imagery at 0.3-1 m of large urban bridges. The target is drone and
   aerial imagery of rural crossings and footbridges in the Global South, and no public drone dataset of road or river bridges
   was found (section 4).
3. **Label noise.** Bridge width is unknown, culverts look like bridges, OSM is offset from the imagery, and the split points
   of bridge ways are approximate.
4. **Rotated IoU is brittle for long, thin boxes** ([M], section 10). The cartographic and network metrics must therefore
   compare bridge axes, not box overlap.

**Licences.** Non-commercial terms are accepted (user, 2026-11-25), so DOTA-trained checkpoints, DIOR-R, GLH-Bridge and the
CC BY-NC models are all usable. The pack's STAC declares `other` with two `rel: license` links, one for the Ultralytics
AGPL-3.0 weights and one for the data terms (D1, decided 2026-11-26).

---

## 2. What fAIr imposes (verified)

| Constraint | Value | Source |
|---|---|---|
| Input | 3-band RGB GeoTIFF chips `OAM-{x}-{y}-{z}.tif`, 256 x 256; uint8 normalised inside `preprocess` | [V] `fAIr-models/docs/contributing/model.md` (Input Requirements; "fAIr chips are 256*256") |
| Output | GeoJSON FeatureCollection, exactly one geometry keyword out of `polygon`, `line` and `point` | [V] same, Output Requirements |
| Task values | `object-detection` → label mapping `detection`, "boxes or polygons" | [V] same, Supported Tasks |
| Feature keyword | any keyword validates (`keywords.json` is `*`); `bridge` is named as welcome | [V] same, Supported Feature Categories |
| Licences accepted | include `AGPL-3.0-only` (Ultralytics), `CC-BY-NC-4.0`, `Apache-2.0` | [V] same, License |
| Inference entry | `predict(session, input_images, params)` → FeatureCollection; used by live serving, batch `run_inference` and tests | [V] same, Inference flow |
| Live serving | zoom 14 to 22 (`_MIN_ZOOM`, `_MAX_ZOOM`); every chip of the request's bbox is fetched at one zoom into one folder; `predict` also gets `bbox=` if its signature has that argument | [V] `fair/serve/base.py` lines 29-30, 193, 207 |
| Mosaic precedent | `yolo_swag_waste_grid_segmentation` builds a mosaic of all chips inside `predict` (`rasterio.merge`) | [V] `models/yolo_swag_waste_grid_segmentation/pipeline.py:140,245` |
| Ultralytics precedent | `ultralytics==8.4.124` is already pinned in that pack's Dockerfile | [V] its `Dockerfile:17` |
| CI smoke test | inference over a Banepa bbox at **zoom 18** | [V] `.github/workflows/build-model-images.yml:166-181` |
| Compulsory hyperparameters | `training.epochs`, `training.batch_size`, `training.learning_rate`, `inference.confidence_threshold`; plus `val_ratio`, `split_seed` | [V] model.md, Hyperparameters |
| Metrics | `fair:metrics_spec` keys equal the keys `evaluate_model` returns | [V] model.md; lesson in `HOTOSM_helper_libraries_summary_and_lessons.md` |
| Newest reference pack | `models/deepforest_unet_tree`: `predict` = library `predict_session` then the pack's `postprocess` (library `postprocess_outputs`) | [V] its `pipeline.py:57-90` |

**Consequence for bridges.** The platform hands `predict` every chip of the requested area in one folder, so a pack can rebuild
the whole scene and work on it: stitch the chips, run windows, merge across chips. Nothing in the contract forces per-chip
inference.

---

## 3. Bridges in OSM, and how labels are made from them

### 3.1 How OSM tags bridges [V]

- **Splitting.** A bridge is a separate section of its road or railway, split "at each end of the bridge (which is where it
  joins solid ground)", with `bridge=yes` and usually `layer=1`. A road and a waterway that cross on a bridge share no node; a
  ford is one shared node tagged `ford=yes`. ([Key:bridge](https://wiki.openstreetmap.org/wiki/Key:bridge),
  [HOT TM instructions](https://wiki.openstreetmap.org/wiki/OSM_Tasking_Manager/Default_roads,_buildings,_waterways_instructions))
- **Values of `bridge=*`:** `yes` (97%), `viaduct`, `boardwalk`, `aqueduct`, `low_water_crossing`, `movable`, `cantilever`,
  `covered`, `trestle`.
- **Outlines.** `man_made=bridge` is the outline area of the whole structure; ways on the bridge connect to it.
  ([Tag:man_made=bridge](https://wiki.openstreetmap.org/wiki/Tag:man_made%3Dbridge))
- **Culverts.** `tunnel=culvert` is a stream passing under a road. The wiki admits large culverts "may be hard to distinguish
  from bridges". This is a source of label noise: a road over a small stream looks the same whether it is mapped as a culvert
  or as a bridge. ([Tag:tunnel=culvert](https://wiki.openstreetmap.org/wiki/Tag:tunnel%3Dculvert))

### 3.2 Counts [V]

Taginfo counts, data up to 2026-11-25:

| Tag | World (ways) | Africa | Asia |
|---|---|---|---|
| `bridge=yes` | 7,185,759 | 235,621 | 3,149,275 |
| `man_made=bridge` | 335,564 (+6,504 relations) | 1,842 | 65,822 |
| `tunnel=culvert` | 4,212,293 | 80,360 | — |

How often other tags appear on bridge ways: `layer` 94.0%, `highway` 90.8%, `railway` 8.4%, `lanes` 18.2%, **`width` 2.0%**.

Ways are not bridges: dual carriageways, sidewalks drawn as separate ways and parallel rail tracks give several ways per
structure. Sources: [taginfo key stats](https://taginfo.openstreetmap.org/api/4/key/stats?key=bridge),
[combinations](https://taginfo.openstreetmap.org/api/4/key/combinations?key=bridge&filter=ways),
[Geofabrik Africa](https://taginfo.geofabrik.de/africa/api/4/tag/stats?key=bridge&value=yes).

### 3.3 From OSM to training boxes [P]

| Source | Rule | Quality |
|---|---|---|
| `man_made=bridge` polygon | `shapely.oriented_envelope` (minimum rotated rectangle). A degenerate hull gives a line, not a rectangle: drop it. | Best. Width and length come from the drawing. Rare in the Global South. |
| `bridge=*` way | 1. Keep `highway=*` / `railway=*` ways with `bridge` in {yes, viaduct, cantilever, covered, movable, trestle}; decide on `boardwalk` and `aqueduct`. Drop lifecycle values (`abandoned`, `construction`, ...) and `bridge=no`. | Length is only as good as the split points. Width has to be estimated. |
| | 2. Cluster the ways of one structure: parallel, overlapping or within a few metres. | |
| | 3. Buffer with flat caps by half the width. Width order: `width` tag, else `lanes` × lane width, else a default per road class. | |
| | 4. Take `oriented_envelope` of the union. | |
| Curved way (a ramp, or a viaduct on a bend) | Split where the way bends by more than a set angle, one box per straight piece; or keep one box and mark it. | OBB fits a curve poorly [?] E1 |

**Width defaults must be measured, not guessed** (CLAUDE.md "Don't guess"). Experiment E1 fits deck width against road class
and lanes on bridges that have both a way and a `man_made=bridge` outline, in regions where outlines are common (Asia, Europe).

**Axis is not always the long side.** A short bridge over a stream under a wide road can be wider than it is long (a 20 m wide
deck over an 8 m stream). OBB training (Ultralytics turns labels into `minAreaRect` with `w` as the long side, [V] section 6)
then puts the box's long side across the road. For labels made from ways, the true axis (the way's direction) is known. For
predictions it must be inferred: from the box, or, in network metrics, from the roads the box joins. E1 counts how often
width > length.

### 3.4 Reference for evaluation [P]

The evaluation reference is the bridge way itself (its line is the bridge axis), not the box made from it. The box carries a
guessed width; the way does not. The network metrics (section 11) also need the rest of the road network: the OSM `highway=*`
ways of the area, with their real topology (shared nodes).

---

## 4. Datasets

### 4.1 Public bridge datasets [V]

| Dataset | GSD / image size | Bridges | Annotation | Licence | Use here |
|---|---|---|---|---|---|
| **DOTA v1.0 / v2.0** | Google Earth 0.1-4.5 m, GF-2, JL-1, aerial 0.1 m; 800-20,000 px | 3,760 / 21,433 | OBB (4 points) | **academic only, commercial use prohibited**; Google Earth terms | Pretrained Ultralytics OBB checkpoints are trained on DOTAv1 [V] |
| **GLH-Bridge** (TPAMI 2024) | Google Earth + Mapbox, 0.3-1.0 m; 2,048-16,384 px; 400+ cities, 6 continents | **59,737** | OBB + HBB | HF card says MIT (not gated, ~103 GB); paper and project page state none; imagery is Google Earth / Mapbox | Best pretraining set on size and geography (16x DOTA v1.0's bridges); usable under the non-commercial acceptance |
| DIOR-R | Google Earth 0.5-30 m, 800 px | 4,000 | OBB | CC BY-NC 4.0 (authors' page; other mirrors disagree) | Usable (non-commercial accepted); extra pretraining data |
| FAIR1M | Gaofen + Google Earth 0.3-0.8 m | 1,008 | OBB (bridge under "road") | unclear: no licence found | Usable once its licence is found; small |
| iSAID | the DOTA images | bridge class | instance masks | academic only | Not needed: the same images as DOTA, with masks instead of boxes |
| SpaceNet 3/5 roads | WorldView-3, 0.3 m | Road lines carry a `bridge_type` flag | lines | CC BY-SA 4.0 | Possible OBB source from flagged lines plus a width rule; share-alike |
| CODrone (drone) | 3840 x 2160 | 408, but pedestrian overpasses | OBB | CC BY-NC-SA 4.0 | Not road or river bridges |
| xView, UAVid | | **no bridge class** | | | — |

No public drone (UAV) dataset with oriented labels of road or river bridges was found [V, absence]. Sources:
[DOTA](https://captain-whu.github.io/DOTA/dataset.html),
[GLH-Bridge HF](https://huggingface.co/datasets/ll-13/GLH-Bridge),
[GLH-Bridge paper](https://arxiv.org/abs/2312.02481),
[DIOR](https://gcheng-nwpu.github.io/),
[SpaceNet roads](https://arxiv.org/abs/1807.01232).

### 4.2 OAM + OSM (the platform's own data) [P]

- **Source.** fAIr datasets are OAM chips plus OSM or custom labels. The production model must be fine-tuned on these whatever
  the pretraining.
- **Choosing AOIs.** `spd-hot/scripts/select_global_pool_aois.py` already selects AOIs where OAM footprints and mapped OSM
  features overlap. The same approach, counting bridge ways inside OAM footprints with Overpass, gives candidate AOIs.
  Dataset-specific code goes in `research/` (dataset-onboarding-workflow skill).
- **Hard negatives.** Include rivers without bridges, fords, dams and weirs, piers and jetties, boats, roads along rivers,
  overpass shadows and culverts. Most windows contain no bridge, so the ratio of empty windows to windows with a bridge has
  to be chosen (E4).
- **Test sites.** Fika (formerly Bridges to Prosperity) publishes no bridge geometry. A 2020 community copy of about 339
  bridge points (location, span, type) exists with no data licence. It is usable only to pick test locations, not as labels.
  ([Fika rename](https://fika.org/for-immediate-release-bridges-to-prosperity-announces-new-name-fika/))

### 4.3 FLAIR-HUB (IGN, France)

**Verdict.** The imagery shows bridges, but no file labels them; boxes have to come from BD TOPO or OSM laid over it. That makes
it a secondary source of training scenes, not the main training set and not the test set. Checked again on 2026-11-25 because
the user said FLAIR-HUB has bridges:

- **No bridge file.** The Hugging Face file listing (`api/datasets/IGNF/FLAIR-HUB/tree/main/data`) has 885 files. Their kinds are
  `AERIAL_RGBI`, `AERIAL_LABEL-COSIA`, `ALL_LABEL-LPIS`, `AERIAL-RLT_PAN`, `DEM_ELEV`, `SPOT_RGBI`, `SENTINEL1/2_*` and
  `GLOBAL_ALL_MTD.zip`. None of them is a bridge, object or detection file.
- **No bridge class.** The GitHub configs (`configs/train/config_supervision.yaml`, `configs/config_zonal_detection.yaml`)
  and the dataset card name no bridge class. [V]
- **Bridges are visible in the imagery** (20 cm over 2,528 km² of France), so they can be labelled from BD TOPO or OSM.
- **How many is not measured.** The patch footprints are in `GLOBAL_ALL_MTD.zip` (2.1 GB). Density alone suggests about 1,300
  OSM bridge ways if the patches were spread uniformly over France (289,507 objects / ~544,000 km² × 2,528 km²) [I]. The patches
  were chosen for land cover, so the real number can differ either way [?].
- **IGN's FRACTAL does have a bridge class** [V] ([card](https://huggingface.co/datasets/IGNF/FRACTAL)):
  - It is LiDAR, not imagery: 100,000 aerial point clouds of 50 × 50 m from 5 southern French domains, Etalab 2.0.
  - Its 7 classes include `bridge` (0.1-0.2% of points).
  - [FRACTAL-IRGB](https://huggingface.co/datasets/IGNF/FRACTAL-IRGB) holds the matching 0.2 m NIR-R-G-B orthoimages.
  - Rasterising the bridge points gives deck outlines with **true widths**, aligned to those images.
  - Patches are only 50 m, so long bridges are cut.
- **`IGNF/FLAIR_1_osm_clip`** has a `bridge` field, but it is a name string in the OSM address of the patch centre, not
  geometry [V].

What it is [V] ([page](https://ignf.github.io/FLAIR/FLAIR-HUB/flairhub.html),
[HF card](https://huggingface.co/datasets/IGNF/FLAIR-HUB), [paper](https://arxiv.org/html/2506.07080)):

| Item | Value |
|---|---|
| Aerial imagery | 20 cm, 8-bit, 4 bands **R, G, B, NIR** (drop band 4); radiometry equalised per domain, not reflectance |
| Other modalities | historical panchromatic imagery, DSM/DTM, SPOT 6/7, Sentinel-1/2 time series (all unusable: fAIr is RGB only) |
| Patches | 512 x 512 px = 102.4 m; 241,100 patches in 2,822 ROIs (2,528 km²); ROI sides are multiples of 512 m |
| Coverage | **metropolitan France only** (74 départements, no overseas territories); imagery 2017-2022 |
| Labels | per-pixel masks only: 19 land-cover classes (CoSIA) and crop types (LPIS). **No bridge class**; a deck is probably "impervious surface" |
| Georeferencing | GeoTIFF in Lambert-93 (EPSG:2154); footprints in the `GLOBAL_ALL_MTD` GeoPackage |
| Licence | Licence Ouverte / Etalab 2.0: commercial use and derived products allowed, attribution only |
| Size | about 750 GB in total; the aerial imagery can be downloaded per domain (1.2-14 GB per zip) |

Bridge labels exist in IGN's BD TOPO (same Etalab 2.0 licence and CRS) [V]
([BD TOPO 3.5 spec](https://data.geopf.fr/annexes/ressources/documentation/DC_BDTOPO_3-5.pdf)):

- **`construction_lineaire`, nature "Pont".** The bridge axis, drawn along the road; a bridge is captured only when a parapet,
  railing or low wall marks it.
- **`construction_surfacique`, nature "Pont".** The deck outline between the parapets, used for wide bridges. This is the
  best box source.
- **`troncon_de_route` / `troncon_de_voie_ferree` with `position_par_rapport_au_sol` > 0.** Also true for a road running
  over a building, so use it only to cross-check.
- **Accuracy.** 2.5-3 m per object (`precision_planimetrique`), about 12-15 px at 20 cm.
- **France OSM for comparison:** 289,507 `bridge=yes` and 15,835 `man_made=bridge` outlines.

Problems:

1. **Leaning decks.** IGN's ortho is not a true orthophoto. Its DTM leaves out engineering structures, so decks can be shifted
   or deformed against vector data (BD ORTHO 2.0 spec §5.1.4-5.1.6).
2. **Imagery date.** BD TOPO is the 2026 edition, while the imagery is 2017-2022.
3. **Scene.** The ROIs were chosen for land cover, not bridges, so the bridge count stays unknown until it is measured (see
   above). The bridges are temperate European concrete and masonry ones with parapets, while the target has timber, log and
   suspension footbridges.
4. **Patch size.** 102 m patches cut long bridges. Mosaic each ROI before making windows.

**If French data is wanted.** BD ORTHO itself (Etalab 2.0, 15-20 cm) sampled around BD TOPO bridges is the better source. It
also covers the overseas départements (Guadeloupe, Martinique, Réunion, Mayotte, part of Guyane), which look closer to the
target.

**Still unmeasured:**

- how many BD TOPO bridges fall inside FLAIR-HUB's footprints (intersect `GLOBAL_ALL_MTD` with BD TOPO);
- the real deck offsets on a sample of patches.

---

## 5. Model choice

### 5.1 Candidates [V]

| Detector | Code licence | DOTA-v1.0 mAP50 | ONNX on CPU | Maintained |
|---|---|---|---|---|
| YOLO11-obb n/s/m/l/x | AGPL-3.0 | 78.4 / 79.5 / 80.9 / 81.0 / 81.3 (imgsz 1024) | Native export, standard ops; n is 117.6 ms at 1024 on CPU | Yes (8.4.218 on 2026-11-23) |
| YOLO26-obb n/s/m/l/x | AGPL-3.0 | 78.9 / 80.9 / 81.0 / 81.6 / 81.7 | Native; optional NMS-free head; n is 97.7 ms at 1024 on CPU | Yes |
| Rotated RTMDet (MMRotate 1.x) | Apache-2.0 | l 78.85 (single scale), 81.33 (multi-scale, COCO pretrained) | Via MMDeploy | **No.** Last commit 2024-09; needs mmcv ≤ 2.1, mmdet ≤ 3.1 |
| Oriented R-CNN, RoI Transformer, S2A-Net | Apache-2.0 | 75.7 / 76.1 / 73.9 | Custom ORT ops (`NMSRotated`, `RoIAlignRotated`) or none | No (same stack) |
| LSKNet, Strip R-CNN, RHINO | **CC BY-NC 4.0** | 77.5-82.3 | No documented path | Partly |
| PKINet | Apache-2.0 | 78.4 | No documented path | MMRotate 0.x |

Sources: [YOLO11](https://docs.ultralytics.com/models/yolo11/), [OBB task](https://docs.ultralytics.com/tasks/obb/),
[MMRotate](https://github.com/open-mmlab/mmrotate), [RTMDet-R](https://github.com/open-mmlab/mmrotate/blob/1.x/configs/rotated_rtmdet/README.md),
[Strip R-CNN comparison](https://arxiv.org/html/2501.03775).

### 5.2 Bridges are a hard class [V]

Bridge AP on DOTA-v1.0, against each model's overall mAP:

| Model | Single scale | Multi-scale |
|---|---|---|
| Oriented R-CNN R50 | 54.78 (of 75.87) | 61.09 (of 80.87) |
| RTMDet-R-l | 55.20 (of 78.85) | 57.33 (of 80.54) |
| LSKNet-S | 57.72 (of 77.49) | 63.13 (of 81.64) |
| Strip R-CNN-S | 57.44 (of 80.06) | 62.40 (of 82.28) |

- Bridge is the lowest of the 15 classes for Strip R-CNN-S, and second lowest for Oriented R-CNN. No per-class numbers are
  published for the Ultralytics models.
- On GLH-Bridge, the best OBB AP50 is 71.69 (HBD-Net), against 69.87 for Oriented R-CNN. HBD-Net gets only 20.61 AP on huge
  bridges.
- An Oriented R-CNN trained on GLH-Bridge scores 49.55 on DOTA's bridges, against 45.76 when trained on DOTA itself.

Sources: [Oriented R-CNN](https://arxiv.org/abs/2108.05699), [RTMDet](https://arxiv.org/abs/2212.07784),
[GLH-Bridge](https://arxiv.org/abs/2312.02481).

### 5.3 Recommendation [P]

**Ultralytics OBB, size s or m.** Reasons:

- It is the only maintained OBB toolchain with a clean ONNX graph (no custom ops) and a simple training contract.
- fAIr already accepts AGPL-3.0 and already ships Ultralytics.
- The team knows it (`spd-hot`).
- The DOTAv1 checkpoints contain a `bridge` class, so a zero-shot baseline costs nothing (E3).

**YOLO11-obb or YOLO26-obb** (D2):

- YOLO26 is slightly better on DOTA, has no DFL, and can export an NMS-free head (section 6). But its angle output is
  unbounded and it is newer.
- YOLO11 has the more familiar contract (`spd-hot` decoding plus an angle).
- Decide on E3/E4 numbers, not on the table above.

**Other models.** Since non-commercial terms are accepted, LSKNet and Strip R-CNN (CC BY-NC 4.0) are allowed too. They have the
best published bridge AP on DOTA (63.13 and 62.40, multi-scale; section 5.2). But they run on the unmaintained MMRotate stack and
have no documented ONNX path, so they are not recommended for the pack. RTMDet-R (Apache-2.0) has the same stack problem. Use
them, if at all, as research comparisons in E4.

**Dropped (user decision, 2026-12-08): LSKNet-S, and with it every two-stage MMRotate model** (Oriented R-CNN, Strip R-CNN,
PKINet, LEGNet, FAA). Rule: a model that needs something fAIr does not provide is dropped, not even trained for research.
LSKNet-S is an Oriented R-CNN detector; its RoI head needs `RoIAlignRotated` (and rotated NMS), custom operators that exist
only in mmcv's CUDA build or MMDeploy's onnxruntime op library. fAIr serves a plain `onnxruntime` session with standard
operators and no custom-op library, so the model could never be served; it would also need mmcv's compiled ops to train
(WSL on this machine). Nothing was installed or downloaded for it. RiO-DETRv2 (plain PyTorch, ONNX export, AGPL-3.0) is the
one challenger kept.

**Licence detail** [V]: Ultralytics says "The AGPL-3.0 License covers the training code and the models produced by that
training code" ([licence](https://www.ultralytics.com/license)). Their docs say the DOTA restriction applies to the dataset,
not to the weights. That is the company's reading, not DOTA's licence. With non-commercial use accepted, this does not block
anything; it only decides what the STAC declares (D1).

---

## 6. ONNX contract and decoding (model space)

Verified in the installed source, `HOTOSM/.venv/Lib/site-packages/ultralytics` (8.4.202). A research agent read `main` at
8.4.218 on GitHub and found the same.

### 6.1 Input [V]

- **Tensor.** `images`, `(1, 3, S, S)` float32, RGB, divided by 255, **no mean/std** (as in `spd-hot`).
- **Letterbox.** Ultralytics' own predictor keeps the aspect ratio, pads to the centre with value **114**, and resizes with
  `cv2.INTER_LINEAR`.
- **Our case.** Windows are cut at exactly `S x S` (section 7), so no letterbox is needed, except padding at the mosaic edge,
  which uses 114 like training.
- **Export size.** `imgsz` defaults to the training size stored in the checkpoint.

### 6.2 Output, default export (`nms=None`) [V]

`nn/modules/head.py`: `OBB._inference`, `OBB.forward_head`. `utils/tal.py`: `dist2rbox`. `cfg/default.yaml:61`.

- **Shape** `(1, 4 + nc + 1, N)`. With `nc = 1` that is `(1, 6, N)`. N = 1,344 at 256 px, 5,376 at 512, 8,400 at 640 and 21,504
  at 1024 (strides 8, 16 and 32).
- **Channels 0-3.** `cx, cy, w, h` in input pixels; the graph multiplies by the strides. `w` is **not** guaranteed to be the
  long side.
- **Channels `4 .. 4+nc-1`.** Class scores, already passed through a sigmoid inside the graph.
- **Last channel.** The angle in radians:
  - YOLO11 / YOLOv8 head (`OBB`): `(sigmoid(logit) - 0.25) * pi`, so in **[-π/4, 3π/4]**;
  - YOLO26 head (`OBB26`): the **raw logit, unbounded**. The decoder must not assume a range.
- **YOLO26 config.** `cfg/models/26/yolo26-obb.yaml` sets `end2end: True` and `reg_max: 1` (no DFL).
  - Export with `nms=None` (the default) returns the one-to-many output above, for NMS outside the graph.
  - Export with `nms=False` returns the one-to-one, NMS-free head: `(1, 300, 7)` = `[cx, cy, w, h, score, class, angle]`.

  [V] `engine/exporter.py:731-735`, `head.py:249-264`.

### 6.3 Decoding in numpy (`decode.py`) [P on the design, V on the formulas]

1. **Confidence filter**, `score > confidence_threshold`.
2. **Canonical form.** Make `w` the long side: swap `w` and `h` when `h > w` and add π/2 to the angle; then reduce the angle
   modulo π.
   - Ultralytics' `regularize_rboxes` (`utils/ops.py:671`) maps to [0, π/2) instead, and the research agent found it is not
     called in the current predict or validation path. So the library does this itself and tests it.
3. **Rotated NMS** for the one-to-many output: port Ultralytics' Fast-NMS with ProbIoU ([V] `utils/nms.py`, `TorchNMS.fast_nms`):
   - sort by score;
   - compute ProbIoU between every pair;
   - keep the strict upper triangle;
   - keep a box when no column value exceeds the threshold.

   ProbIoU ([V] `utils/metrics.py:239`, Llerena et al. 2024) is pure arithmetic on each box's covariance:
   `a = w²/12`, `b = h²/12`, rotated by θ, then Bhattacharyya distance → Hellinger distance → `1 - Hellinger`.
   The default NMS IoU is 0.7 in validation and 0.5 in predict/export (`default.yaml`).
4. **Cap** at `max_detections`.
5. **Corners.** `xywhr` → four corners (`xywhr2xyxyxyxy`) for the georeferencing step.

Model space stops here: decoding uses no CRS, affine transform or ground unit. Everything after works in window pixels → mosaic
pixels → metres (section 8).

### 6.4 Ultralytics label and validation conventions [V]

- **Labels.** One line per object, `class x1 y1 x2 y2 x3 y3 x4 y4`, normalised to [0, 1]. Internally converted with
  `cv2.minAreaRect` to `xywhr`.
- **Validation matching** uses `batch_probiou`, **not** polygon IoU (`models/yolo/obb/val.py:95`). mAP50-95 averages 10 IoU
  thresholds with 101-point AP. Validation confidence defaults to 0.01 for OBB (`default.yaml:55`).
- **Loss.** `1 - ProbIoU`, plus an angle term weighted by `exp(-(ln AR)²/9)`. That weight is about 0.55 at aspect ratio 10, so
  the angle of elongated boxes such as bridges is under-weighted.
- **DOTA merge.** Ultralytics' merge of DOTA tiles shifts each tile's boxes by the tile offset, then runs ProbIoU Fast-NMS at
  0.3 (`val.py:280-304`). This is the reference for duplicate suppression in section 8; it does **not** join two pieces of one
  bridge.

---

## 7. Scale, mosaics and windows (preprocessing)

### 7.1 Why not one chip at a time [V on numbers, P on the conclusion]

Ground resolution of a 256 px Web-Mercator tile at the equator (multiply by cos(latitude)):

| Zoom | m / px | Chip covers | A 60 m bridge spans |
|---|---|---|---|
| 17 | 1.19 | 306 m | 50 px |
| 18 | 0.60 | 153 m | 100 px |
| 19 | 0.30 | 76 m | 200 px |
| 20 | 0.15 | 38 m | 400 px |
| 21 | 0.075 | 19 m | 800 px |
| 22 | 0.037 | 9.6 m | 1,600 px |

- **Above zoom 19, a typical bridge does not fit in one chip.** Many OAM drone scenes are served at zoom 20-22.
- **GLH-Bridge's central finding.** Cropping "inevitably results in label fragmentation and discontinuous prediction"
  ([V] arXiv 2312.02481).
- **Consequence.** The model must look at a fixed ground resolution through windows larger than a chip. That means
  downsampling fine zooms per chip to one model resolution, `model_gsd_m`. This is bd-hot's design: the scale comes from the
  zoom in the chip name and the latitude, so a bridge has the same size in pixels whatever zoom the request uses.

### 7.2 Proposed preprocessing [P]

`predict_session(session, input_images, params)`; nothing is decoded here.

1. **List and group.** List the chips and parse `OAM-x-y-z` (`tiles.parse_oam_tile`, as in `spd-hot`). Group them
   by zoom; live serving sends one zoom.
2. **Build mosaics at model resolution.** Make one mosaic per group of adjacent tiles: compute scale = tile GSD at the group's
   centre latitude / `model_gsd_m`, resize each chip by that scale, and paste it at its tile position. Missing tiles are filled
   with 114 and recorded as a mask.
   - The georeference comes from the tile indices (EPSG:3857 tile bounds), so it also works for PNG/JPEG chips. A test checks
     it against the GeoTIFF transform.
   - A guard, `max_mosaic_px`, refuses absurd requests.
3. **Cut windows.** Cut windows of `S x S` (the ONNX input) with overlap `O`, and pad edge windows with 114.
4. **Run the model.** Run ONNX on each window and return `[(window meta, raw output), ...]`. The window meta holds the offset in
   the mosaic, the mosaic's EPSG:3857 transform, the zoom and the scale.

### 7.3 Settings to measure [?]

| Setting | Candidates | Settled by |
|---|---|---|
| `model_gsd_m` | 0.3, 0.45, 0.6 m. DOTA, GLH-Bridge and DIOR are mostly 0.3-1 m; the CI smoke test runs at zoom 18, about 0.53 m/px at Banepa. | E3 (zero-shot) and E4 (fine-tune): AP and axis F1 per GSD |
| `S` (window, ONNX input) | 640, 1024 (the DOTA checkpoints were trained at 1024) | GPU memory for training (D8), CPU time for serving |
| `O` (overlap) | at least the length (in px) of most bridges, so most bridges are whole in at least one window; 200-512 px | E1 bridge length distribution, E6 |
| `fair:preview` zoom | recommended 18 or 19; serving accepts 14-22 | E3/E4 |

Keep the resampling outside the ONNX graph, because it depends on the imagery's resolution (model-type-workflow skill).

---

## 8. Map space: georeferencing and merging across windows [P]

The pack's `postprocess` calls `bd_hot.postprocess_outputs(outputs, params)`:

1. **Decode** each window (section 6.3).
2. **Georeference.** Window pixels → mosaic pixels (add the offset) → EPSG:3857 metres (the mosaic's affine transform). Keep
   metres for every geometric rule below.
3. **Join fragments first** (built order, see 0.3; postprocessing.md 3.3 [M]); then
4. **suppress duplicates** from overlapping windows on the joined boxes: greedy ProbIoU NMS at 0.3, as Ultralytics' DOTA
   merge uses 0.3. Fragment join, as first proposed: A bridge cut by window edges, or by a missing tile, appears as two or more collinear boxes. Join two
   boxes when all of these hold:
   - their angles differ by less than `merge_angle_deg`;
   - their axes are within about half a box width of each other, perpendicular to the axis;
   - the gap along the axis is below `merge_gap_m`.

   The joined box is `oriented_envelope` of the union, with the higher score kept. IoS (intersection over the smaller box) is
   the usual test for "one box contains another" (SAHI's `GREEDYNMM`, [V] `sahi/predict.py`).
5. **Filter geometry in metres:** `min_length_m`, and possibly a width range. The values come from E1, not from guesses.
6. **Write features.** Reproject the corners to EPSG:4326 and build the FeatureCollection. Properties: `confidence`, `class`
   (value 1), `label` (`bridge`), and optionally `length_m`, `width_m`, `bearing_deg` (D4: left out at first, revisited after
   E1/E6; each must be declared in `cube:variables`).

**Projections.** Web-Mercator pixels are square in EPSG:3857, so box angles are preserved there. Lengths in 3857 are scaled by
1 / cos(latitude); convert with the mosaic's centre latitude, or reproject to the local UTM zone for metrics (as
`yolo_swag ... pick_utm_crs` does).

**Edges.** When `predict` gets `bbox`, boxes whose centre lies outside the bbox are dropped, so a bridge that reaches past the
requested area is reported once. Nothing else crops it.

---

## 9. Training [P unless marked]

### 9.1 Steps

| Step | Content |
|---|---|
| `split_dataset` | Spatial block split on OAM tile coordinates (as `spd-hot`), so neighbouring chips stay in the same split. Blocks must be at least one training window wide, because a bridge cut by a block border leaks into both sides. Option: assign whole windows, not chips. |
| Build windows | The same mosaic → resample → window code as serving (section 7), run on the training chips. Labels are mapped to window pixels and written as Ultralytics OBB lines into a temporary folder, removed after training (`spd-hot` `yolo_dataset` pattern). |
| Bridges cut by a window edge | Keep the clipped part as a box when enough of it is visible (DOTA uses 70% of the area; Ultralytics `split_dota` uses `iof_thr=0.7`). Otherwise paint the stub grey (114), because Ultralytics has no "ignore" label and an unlabelled visible bridge teaches the model that it is background. [?] E4 compares the two. |
| Train | `YOLO(<base>-obb.pt).train(...)` with `nc = 1`. Backbone frozen by default (lesson from td-hot/spd-hot: forgetting). The number of frozen layers depends on the architecture: `spd-hot` used 10 for YOLO11; YOLO26's backbone is layers 0-10 in `yolo26-obb.yaml`. Verify per model. |
| Augmentation | Aerial images have no "up": rotation (`degrees`), `flipud` and `fliplr`; small `scale` only (the GSD is fixed). Ultralytics' mosaic augmentation cuts bridges, so test reducing it. [?] E4 |
| Export | `export(format="onnx", imgsz=S)` with `nms=None`. `onnx.checker`, then bytes (`spd-hot` `export_onnx_bytes`). |
| Device | Visible CUDA GPU, else CPU with a warning (`spd-hot` `_resolve_device`); the epoch callback in the library. |

### 9.2 Pretraining path

All three are allowed, since non-commercial terms are accepted (user, 2026-11-25).

| Option | Start | Terms of the result | Expected quality |
|---|---|---|---|
| A | `yolo11s-obb.pt` / `yolo26s-obb.pt` (DOTAv1, bridge is class 8) | AGPL (Ultralytics) + DOTA's non-commercial data terms | Good start; zero-shot baseline possible (E3) |
| B | A, further pretrained on GLH-Bridge (and optionally DIOR-R), then fine-tuned on OAM + OSM | AGPL + GLH (MIT tag) + DIOR-R (CC BY-NC) | Probably best for bridges: 59,737 instances, 16x DOTA v1.0 |
| C | COCO detector backbone (`yolo11s.pt`), OBB head from scratch, OAM + OSM only | AGPL + COCO; OSM ODbL labels; OAM CC-BY imagery | Weakest start; not needed for licence reasons any more |

Recommendation: start with **A**, which gives a baseline at no cost. Move to **B** if E3/E4 show that the DOTA start is weak on
bridges. B needs a GLH-Bridge download of about 103 GB; ask before downloading.

---

## 10. Evaluation: detector, cartographic and network levels

### 10.1 Why box IoU alone fails for bridges [M]

Scripts: scratchpad `obb_iou_sensitivity.py`, `probiou_vs_iou.py` (shapely 2.2, a numpy port of Ultralytics' ProbIoU).

**Polygon IoU of a 60 m long box against the same box with one error**, for three deck widths (aspect ratio 15 / 7.5 / 4):

| Error | 4 m wide | 8 m wide | 15 m wide |
|---|---|---|---|
| angle 2° | 0.77 | 0.88 | 0.93 |
| angle 5° | 0.51 | 0.72 | 0.84 |
| angle 10° | 0.24 | 0.51 | 0.70 |
| angle 15° | 0.15 | 0.35 | 0.59 |

**A 60 x 8 m box**, other errors:

| Error | IoU |
|---|---|
| width guessed 4 m (true 8 m) | 0.50 |
| width guessed 12 m (true 8 m) | 0.67 |
| lateral offset 1 m | 0.78 |
| lateral offset 2 m | 0.60 |
| lateral offset 3 m | 0.45 |
| only half the length seen | 0.50 |

**A 60 x 4 m footbridge, polygon IoU / ProbIoU:**

| Error | Polygon IoU | ProbIoU |
|---|---|---|
| angle 5° | 0.51 | 0.60 |
| angle 10° | 0.24 | 0.38 |
| offset 2 m | 0.33 | 0.44 |
| width 8 m instead of 4 m | 0.50 | 0.68 |

The OSM-OAM offset at bridges is not measured yet [?] E2; the tables show that a lateral offset of 2-3 m alone brings IoU to
0.45-0.60. The width of most training boxes is guessed. So **a correct bridge can score below IoU 0.5**.

Literature agrees: "a slight angle error would cause a serious accuracy drop for large aspect ratios objects"
([KLD](https://arxiv.org/abs/2106.01883)), and AP50 has "large tolerance in angle deviation" for square-like objects
([ARS-DETR](https://arxiv.org/abs/2303.04989)). Detector metrics stay, for comparison with the literature and with
Ultralytics, but they are not the main judgement.

**The levels disagree on a thin deck** [M] (scratchpad `build_evaluate/levels.py`, shapely 2.2 and `bd_hot.obb`, which
reproduces the 60 x 4 m row above; frozen in `tests/test_evaluate.py`). A 60 x 3 m deck turned about its centre:

| Turn | Polygon IoU | ProbIoU | Mean axis offset | Detector (AP50 polygon / ProbIoU) | Axis matching (`bd_hot.evaluate`) |
|---|---|---|---|---|---|
| 5° | 0.39 | 0.50 (0.505) | 1.31 m | miss / hit | TP, completeness 0.996 |
| 10° | 0.17 | 0.29 | 2.60 m | miss / miss | TP, completeness 0.985 |

### 10.2 The three levels [P]

| Level | Question | Metrics | Space | Where computed |
|---|---|---|---|---|
| 1. Detector | Is the box right, as detectors are scored? | `map50` and `map50_95` (ProbIoU, 101-point AP, conf 0.01, NMS 0.7, as Ultralytics), plus AP50 with polygon IoU (comparable with DOTA/GLH); precision, recall and F1 at the serving confidence | window pixels: the validation windows as training writes them (other splits' bridges greyed) | pack `evaluate_model` (through the ONNX and the same decoding as serving, as `spd-hot` `score_map`); built: `bd_hot.evaluate.detector_metrics` |
| 2. Cartographic | Is each bridge in the right place, direction and length on the map? | object precision, recall and F1 by axis matching; completeness and excess; axis line F1 (length-weighted); for matched pairs: angle error and offset; recall per length bin | ground metres (EPSG:3857 × cos latitude, per object) | pack `evaluate_model` (main metrics), on the merged predictions of the validation chips through the serving path; built: `bd_hot.evaluate.cartographic_metrics`, `scripts/evaluate.py` |
| 3. Network | Do the predicted bridges reconnect the road network as the real ones do? | crossing recall, crossing precision, Bridge-APLS, Bridge-TOPO (section 11) | metres, with OSM roads | offline only, `scripts/score_bridges.py` (needs road labels the fAIr dataset does not carry) |

#### Axis matching (level 2)

Built in `bd_hot.evaluate` (numpy only) as below; tested on synthetic cases [M] `tests/test_evaluate.py`. The definitions are
settled by the build; the tolerances stay [P] until E2 / E7.

- **Predicted axes.** Two per box, through its centre: along the long side and along the short side, as long as the box.
  **Both are tried for every box**, not only near-square ones (0.3: a short bridge under a wide road is wider than long); a
  pair uses the axis with the larger overlap, and `matched_cross_axes` counts the pairs on the short side.
- **Reference axis.** The label boxes of `bridge_boxes` (each straight piece of a way, along its direction; the long axis of
  a `man_made=bridge` outline). The pieces of one feature are one reference, and ways that continue each other (an end
  shared, directions within `match_angle_deg`) are merged into one, since OSM often splits one bridge into several ways.
  Parallel ways of one structure (twin carriageways) are **not** merged. A wide, short outline gets its long side as the axis
  (a known limitation; ways carry the true direction).
- **Matchable pair.** A predicted axis agrees with a reference piece when the angle difference (mod 180°) is at most
  `match_angle_deg` and the mean perpendicular distance from the piece's line, **over the part of the axis that projects onto
  the piece**, is at most `max(match_offset_m, half the deck width)`. The pair is valid when the overlap along the reference
  (summed over the agreeing pieces) is at least `match_overlap` of the shorter of the axis and the reference.
- **One-to-one.** An exact maximum-weight matching whose weights put the **number of pairs first** and the overlap second
  (0.4 item 15); a greedy or largest-overlap choice can leave a pair out (frozen in a test). A numpy Hungarian solver, not
  `scipy.optimize.linear_sum_assignment`: Ultralytics 8.4.202 no longer depends on scipy [V] (`METADATA`; it ships its own
  numpy fallback in `utils/ops.py`), so the training image may not have it. Pairs are TP, unpaired references FN, unpaired
  predictions FP.
- **Split edges.** References are clipped to the scored chips (what the imagery does not show cannot be found). A prediction
  that forms a valid pair only with a bridge of another split (visible on the validation chips, greyed in training's
  validation windows) is ignored, neither TP nor FP.
- **Completeness, excess and axis line F1** (replaces the "exact linear program" of 11.1): completeness = reference length
  covered by an agreeing predicted axis / reference length; excess = predicted axis length agreeing with no reference /
  predicted length; `line_f1` = harmonic mean of completeness and 1 - excess. Exact interval arithmetic in ground metres.
  Coverage is a union on each side (as Wiedemann's completeness and correctness), so fragments of one bridge are credited
  and a duplicate box is charged by the object metrics only. Reported apart because a length ratio of 1 can hide a box half
  off its bridge.
- **Length bins.** Recall per length bin: < 20 m, 20-80 m, 80-300 m and >= 300 m [P]; [?] E1 refines them.
- **Empty cases** (0.4 item 16, as `bd_hot.evaluate_network`): precision is undefined without a prediction, recall without a
  reference; F1 is undefined when both are empty and 0 when one side is empty, so predictions in an area without bridges give
  precision 0 and stay visible. The line metrics follow the same rule on lengths.

The values in `EvalSettings` (frozen, never inference parameters, 0.4 item 18): `match_angle_deg` 20° (the upper end of the
proposed 15-20°: the offset test already bounds long axes, a 60 m axis turned 20° is 5.1 m off on average, and short boxes
have the noisiest angles), `match_offset_m` 4 m, `match_overlap` 0.5, all PROVISIONAL. The 4 m is the APLS snap distance
SpaceNet uses ([V] CRESI v2, Van Etten 2020, section 6.1: "APLS buffer and TOPO hole size of 4 meters"; CosmiQ `apls`,
`make_graphs(max_snap_dist=4)`); it is not yet checked against the OSM-OAM offset at bridges [?] E2. E7 tunes the values on
shifted and rotated copies of the reference: no metric may show a cliff inside the range of real offsets.

#### Pack metrics [P on the keys, built]

`fair:metrics_spec` keys, returned exactly (`bd_hot.evaluate.evaluate_split(...).metrics`, floats; extras stay in `.detail`,
since the onboarding skill requires the returned keys to equal the spec):

- `precision`, `recall`, `f1`: axis-matched objects at the serving confidence, on the **merged predictions of the
  validation chips** run through the serving path (`predict_session` then `postprocess_outputs`; 0.3, row 10.2);
- `line_f1`: axis length, on the same predictions;
- `map50`: ProbIoU, Ultralytics-comparable, on the validation windows as training writes them.

Undefined values and an empty split give 0.0 (fair_compliance.md row 9); the counts and the None values are in `.detail`.
`evaluate_model` rebuilds the split from the hyperparameters (or takes `split_info`'s chip names) and takes `model_gsd_m`
from the ONNX metadata when the keys do not set it, as `predict_session` does. Network metrics stay out of the pack: the
dataset's labels are bridges only, with no road network (`scripts/evaluate.py --roads` adds them offline).

---

## 11. APLS and TOPO for bridges (specification) [P]

### 11.1 Building blocks bd-hot implements [P]

bd-hot implements the network metrics itself, in `bd_hot.evaluate_network` and its modules behind the `eval` extra (D7, decided 2026-11-26); the full
specification is apls_topo.md. APLS is defined in Van Etten et al. 2018 ([V] arXiv 1807.01232, cited as the APLS source by
CRESI v2) and TOPO in Biagioni and Eriksson 2012 ([V] Transportation Research Record 2291(1):61-71, cited by CRESI v2).

| Building block | What it does | Bridge-specific point |
|---|---|---|
| Layer-aware network | connect lines only at shared OSM node ids; clip to the area; remove loops < 2 m, spurs < 2 m and pieces < 5 m; merge degree-2 nodes | no planar noding (11.2); bridge decks protected from cleaning |
| Graph and control points | graph nodes at vertices, control points every ≤ `control_m`, samples every ≤ `sample_m`; lines connect only at shared vertices | never at coinciding interpolated points (an overpass) |
| Snapping | place a point on the nearest road within a tolerance, splitting the edge | `snap_m` / `tolerance_m` (11.6) |
| Shortest paths | scipy Dijkstra from origins to destinations, with a length limit | limited to `radius_m` around each bridge |
| APLS credit | `max(0, 1 - abs(L - L')/L)` per pair of control points | only pairs whose route crosses a bridge (11.3) |
| TOPO matching | holes and marbles around origins; exact one-to-one matching within `tolerance_m` | origins only at bridges (11.4) |
| Axis line F1 | harmonic mean of completeness and excess on matched axes (section 10.2, as built in `evaluate.py`; replaces the earlier "exact linear program") | the axis metric of section 10 |
| Limits | graph nodes and control points capped, as arguments | per bridge neighbourhood, not per tile (11.6) |

### 11.2 Change 1: layer-aware graph (no planar noding) [P]

Planar noding unites all lines, so every geometric crossing becomes a junction. For bridges that is wrong by definition: a
bridge crossing a road or a railway is exactly the place where the two do **not** connect.

- **Reference.** Connect lines only where they share a vertex, which is OSM's own topology: ways share a node at real
  junctions, and a bridge shares none with the road under it. Each way is split at vertices it shares with another way; then
  the cleaning passes of 11.1 run, with the decks protected. In a metric CRS, shared OSM nodes reproject to identical
  coordinates, so coordinate equality is exact.
- **Prediction.** A predicted bridge is joined to the road network **only at its two ends** (11.3, attach), never where it
  crosses another line.

Both maps go through the same function, so the reference scored against itself gives 1.

### 11.3 Bridge-APLS: routes that cross a bridge [P]

**Inputs**, in metres:

- the AOI polygon;
- reference roads `R` (all OSM `highway=*` ways, real topology), in which the reference bridges `B_ref` are marked;
- predicted bridge boxes, giving predicted axes `A_pred`;
- context roads `C`, which depend on the mode:

| Mode | Context roads `C` | Measures |
|---|---|---|
| **Oracle** (main) | `R` minus `B_ref`: the reference roads with the bridge sections cut out | The bridge model alone: roads are perfect, only bridges differ |
| **End-to-end** | Roads predicted by a road-extraction model | The whole mapping chain: roads plus bridges |

**Graphs:**

- `G_ref = graph(R)`
- `G_hyp = graph(C ∪ attach(A_pred, C))`

`attach` joins each end of a predicted axis to the nearest point of `C` within `join_m`, with a straight connector. An end with
no road that close stays loose, so the bridge does not reconnect that side.

**Part 1 (recall side).** For each reference bridge `b`, with ends `e1`, `e2` and length `Lb` in `G_ref`:

1. Run Dijkstra from `e1` and from `e2` (limit `radius_m`). The control points within `radius_m` of either end, off the bridge
   deck, are the candidates.
2. A pair `(u, v)` **crosses** `b` when
   `d(u, v) = min(d(u, e1) + Lb + d(e2, v), d(u, e2) + Lb + d(e1, v))` (within EPS), and `d(u, v) ≥ min_path_m`.
3. Credit is the APLS path credit (11.1):
   - `credit = max(0, 1 - abs(L - L')/L)`, where `L = d_ref(u, v)` and `L'` is the route between the snapped points in `G_hyp`;
   - credit is 0 when a point does not snap within `snap_m`, or when the two points are not connected.
4. The score of `b` is the mean credit over its crossing pairs. Part 1 is the mean over the reference bridges, each bridge
   counted once, so a bridge with many crossing pairs does not outweigh the others.

**Part 2 (precision side).** The same, swapping the roles: for each predicted bridge, the routes that cross it in `G_hyp`,
checked in `G_ref`.

**Score.** Bridge-APLS is the harmonic mean of the two parts, 0 if either is 0. It is undefined when no reference bridge has a
crossing pair; then the area is left out.

#### Behaviour, oracle mode

| Case | Effect |
|---|---|
| Bridge found, placed within `join_m` at both ends | `L' ≈ L`, credit about 1 |
| Bridge missed, next crossing 2 km away | `L' ≫ L` or no route: credit 0 |
| Bridge missed, twin bridge 15 m away (dual carriageway) | short detour, small loss: **the metric weights a bridge by how much the network needs it** |
| Bridge found but joined at one end only | not connected: credit 0 |
| False bridge over a river where none exists | part 2: in `G_ref` the route needs a long detour: credit 0 |
| False "bridge" over plain road (the road exists) | no shortcut, credit 1: harmless for the network (charged at levels 1 and 2) |

### 11.4 Bridge-TOPO: local connectivity at bridges [P]

This is TOPO (Biagioni and Eriksson 2012; holes and marbles, `radius_m` along the network, exact one-to-one matching within
`tolerance_m`), with two changes:

- it uses the layer-aware graphs of 11.2;
- **origins are only the control points on a bridge deck and within `origin_reach_m` of its ends**, not every control point.

**Recall.** Origins on the reference bridges, checked against `G_hyp`. What it charges:

- a missing bridge: deck origins over water snap to nothing, so all their holes are missed;
- a bridge stopping short of a bank: the holes on that bank are unreachable;
- a bridge joined to the wrong road: the wrong marbles.

**Precision.** Origins on the predicted bridges, checked against `G_ref`. A false bridge has no reference road to snap to.

**What it adds to Bridge-APLS.** APLS judges whole routes. TOPO judges the bridge's two junctions and the deck locally,
including how the bridge is placed on the deck (`tolerance_m`).

### 11.5 Crossing recall and precision (headline numbers) [P]

- **Crossing recall.** The fraction of reference bridges whose two ends, snapped into `G_hyp`, are joined by a route no longer
  than `(1 + detour_tolerance) · Lb`.
- **Crossing precision.** The same for predicted bridges, checked in `G_ref`.

These are the numbers a mapper understands ("bridges restored", "false bridges"). Bridge-APLS and Bridge-TOPO explain them.

### 11.6 Settings and limits [?]

| Setting | Bridges, starting point | Settled by |
|---|---|---|
| Area | AOI, or one window per bridge cluster (for example 1 km) so detours are visible | E7 |
| `control_m` | 10 m | — |
| `min_path_m` | 10 m | — |
| `snap_m` / `tolerance_m` | 4 m (SpaceNet's APLS buffer and TOPO hole size, [V] CRESI v2 section 6.1), or half the reference deck width if larger | E2 (OSM offset at bridges) [?], E7 |
| `radius_m` (APLS candidates) | 50-100 m from the bridge ends | E7 |
| `radius_m` (TOPO) | 30-50 m | E7 |
| `join_m` | 5-10 m | E7 |
| `detour_tolerance` | 0.25 | E7 |
| `MAX_CONTROL_POINTS` | per bridge neighbourhood, as an argument; the area graph can be large | implementation |

E7 makes synthetic and shifted references: drop k% of the bridges, shift every bridge by d metres, shorten them by s metres,
add false shortcuts. It then checks that every metric moves monotonically and has no cliff inside the range of real OSM
offsets (E2).

### 11.7 End-to-end score with predicted roads [P]

With the output of a road-extraction model, score windows around each reference bridge with bd-hot's own metric functions:
once with the predicted roads alone, and once with the predicted roads plus the attached predicted bridges. The difference
(ΔAPLS, ΔTOPO) is the bridge model's contribution to the road map. Road segmentation usually breaks at bridges (water, shadow,
a narrow deck), and closing gaps in a road graph is worth a lot: in CRESI's ablation, closing larger gaps by edge direction
and length raised APLS from 0.66 to 0.72 (+0.06) on SpaceNet ([V] Van Etten 2020, "City-scale road extraction from satellite
imagery v2: road speeds and travel times", WACV, arXiv 1908.09715, Table 4). Planar noding is acceptable here because both
maps are 2-D model outputs.

### 11.8 Where this code lives (D7): decided

**Decided (user, 2026-11-26): implemented in bd-hot.** The network metrics live in `bd_hot.evaluate_network` and its modules, behind the `eval`
extra, and are specified in apls_topo.md. bd-hot is a standalone repository with no external scoring package; research code
in `bd-hot/research/` uses the same module.

---

## 12. Parameters [P]

Defaults marked "E·" are measured first, not guessed (section 14). Ranges for training follow the real GPU limits (D8).
**Measured values (section 0.7, 2026-11-27)** are in the "Measured" column; "library" is what the code does today.

### Inference (`inference.*`)

| Key | Type | Planned source | Measured | Library now | Stage | Purpose |
|---|---|---|---|---|---|---|
| `confidence_threshold` | float | E4 sweep | **0.25** (E4, fine-tuned r05; footbridges need lower) | 0.25 | decode | keep boxes above this score (compulsory key) |
| `nms_threshold` | float | E4 | not swept; 0.7 used throughout | 0.7 | decode | ProbIoU Fast-NMS within a window |
| `model_gsd_m` | float | E3/E4 | **0.3** (E3, E4) | **0.45 (to change)** | preprocess | ground size of one model pixel |
| `window_overlap_px` | int | E6 | **S/4 = 160** (E6) | S/4 | preprocess | overlap of windows |
| `merge_angle_deg`, `merge_offset_m`, `merge_gap_m` | float | E6 | **12° / 4 m / 15 m** (E6, flat grid) | same | map space | joining pieces of one bridge |
| `min_length_m` | float | E1 | **4.0** (E1) | 4.0 | map space | drop tiny boxes (culverts, noise) |

### Training (`training.*`)

| Key | Type | Planned default | Measured | Purpose |
|---|---|---|---|---|
| `epochs`, `batch_size`, `learning_rate` | int / int / float | 10 / 16 / 0.01 AdamW (`spd-hot`) | **10 / 16 / 1e-3 AdamW** (E4: 18-25 epochs no gain; lr not swept; batch 16 needs 3.1 GB frozen, 5.3 GB unfrozen at S 640) | compulsory |
| `optimizer`, `patience`, `cos_lr` | | as `spd-hot` | AdamW, patience 3 | |
| `freeze_encoder` | bool | true | **all layers trainable scored best** (E4 r05) and freezing did not prevent forgetting (E5); library default still true: user decision | forgetting trade-off |
| `degrees`, `flipud`, `fliplr`, `scale`, `mosaic` | float | E4 | 180 / 0.5 / 0.5 / 0.1 / 0 used, not varied | augmentation (rotation matters for aerial) |
| `default_width_m` | float | E1 | 10 m fallback; the E1 class / lanes / tag rule comes first | width of a line with no class match |
| `val_ratio`, `split_seed` | float / int | 0.2 / 42 | unchanged | compulsory split keys |

The parsers tolerate `None` and missing keys, and support the `confidence_threshold` alias, as in the other libraries. Every
key is declared in the STAC and read by the code.

---

## 13. Library and pack layout [P]

Following the repo-structure-workflow skill and the other HOTOSM helper libraries (`spd-hot`, `td-hot`, `pl-hot`): a **flat**
package, every module directly in `src/bd_hot/` and every test directly in `tests/` (no subpackages; user, 2026-11-26). Core is
torch-free.

```text
bd-hot/
  src/bd_hot/
    __init__.py          public API: params, preprocess, predict_session, decode, postprocess_outputs, dataset helpers
    params.py            dataclasses + parse_* (tolerate None, aliases)
    tiles.py             OAM name -> (x, y, z), GSD, EPSG:3857 tile bounds, 3857 <-> 4326
    chips.py             chip reader (Pillow, content-sniffed; explicit RGB conversion)
    mosaic.py            chips -> mosaics at model GSD -> windows, MosaicMeta / WindowMeta
    preprocess.py        window -> (1, 3, S, S) float32
    serve.py             predict_session: windows -> ONNX -> raw outputs + metadata (no decoding), streamed, guards
    obb.py               xywhr <-> corners, canonical form, ProbIoU, Fast-NMS, greedy NMS, long axis (numpy only)
    decode.py            raw output -> boxes in window pixels (model space)
    georef.py            window px -> mosaic px -> EPSG:3857 -> EPSG:4326
    merge.py             cross-window duplicate suppression and fragment joining (metres)
    postprocess.py       postprocess_outputs -> FeatureCollection
    dataset.py           list chips, spatial split, labels (polygons and lines) -> boxes in mosaic pixels
    evaluate.py          detector + cartographic metrics on merged AOI predictions
    yolo_dataset.py      [train] windows + boxes -> Ultralytics OBB folder
    train.py             [train] fine-tuning, device choice, epoch callback, cleanup
    export.py            [train] ONNX bytes
    road_graph.py        [eval] layer-aware road graph, bridges, placing points (network metrics, D7)
    attach.py            [eval] attaching predicted boxes to the roads
    apls.py              [eval] Bridge-APLS
    topo.py              [eval] Bridge-TOPO
    crossing.py          [eval] crossing connectivity recall / precision
    evaluate_network.py  [eval] settings, modes, per-area scoring, tally over a split
  scripts/               finetune.py, evaluate.py, predict.py, export_onnx.py, score_bridges.py (thin)
  research/              git-ignored: OSM extraction (Overpass), AOI selection, E1-E7 analyses
  tests/                 offline, tiny generated fixtures, flat (test_<module>.py)
```

**Extras:**

- core: numpy, Pillow (the built preprocessing reads chips with Pillow and needs no rasterio, pyproj or OpenCV);
- `train`: ultralytics, onnx, onnxslim, onnxruntime;
- `infer`: onnxruntime;
- `eval`: scipy, shapely; the network metrics are bd-hot's own (D7);
- `test`;
- `dataprep` (this repo only, never in a pack).

**Pack** (later): `fAIr-models/models/<yolo11s|yolo26s>_obb_bridges/`, following `models/deepforest_unet_tree`.

- `predict` = `bd_hot.predict_session` then `postprocess`.
- Keywords `["bridge", "object-detection", "polygon"]`.
- Class `{"name": "bridge", "value": 1}`, kept equal to the pack constants by a test.
- Images on `:latest` / `:latest-inference`, as `develop` requires (0.3, D9).
- `bd-hot[train]` in the runtime image, `bd-hot[infer]` in the inference image, pinned to a tag.

---

## 14. Experiments, in order (one agent task each)

Each is small enough to hand to one agent. Data and dataset-specific code go in `bd-hot/research/` (git-ignored). Ask before
downloads. **E1-E6 and E8 ran on 2026-11-27; their results are in section 0.7** (E7 was done in the prototype, apls_topo.md;
E9 has not started).

| # | Experiment | Output | Skill |
|---|---|---|---|
| E0 | Decide where the network metrics live (D7) | done 2026-11-26: in bd-hot, `bd_hot.evaluate_network` and its modules | — |
| E1 | **OSM bridge statistics** in candidate AOIs (Overpass): bridge ways by class, lengths, curvature, culvert neighbours; deck width against class/lanes where `man_made=bridge` exists; fraction with width > length | width model, `min_length_m`, length bins | dataset-onboarding-workflow |
| E2 | **OSM-OAM offset at bridges**: axis offset and angle error between OSM bridge ways and the visible deck on a sample | `snap_m`, `match_offset_m`, `match_angle_deg` | dataset-onboarding-workflow |
| E3 | **Zero-shot baseline**: the DOTAv1 YOLO11/YOLO26-obb class 8 on OAM windows at GSD 0.3 / 0.45 / 0.6 m, scored at levels 1 and 2 | baseline numbers, first choice of `model_gsd_m` and `S` | finetune-workflow ("baseline first") |
| E4 | **Fine-tune**: YOLO11s vs YOLO26s, frozen vs `layer`-partial, cut-bridge policy (clip vs grey), augmentation, empty-window ratio; confidence sweep | model, `confidence_threshold`, training defaults | finetune-workflow |
| E5 | **Forgetting check** on DOTA validation bridges (local research use only) | retained skill | finetune-workflow |
| E6 | **Merging ablation**: no merge / NMS only / NMS + fragment join, on long bridges; overlap sizes | `window_overlap_px`, `merge_*` | — |
| E7 | **Metric validation**: synthetic and shifted references for axis matching, Bridge-APLS and Bridge-TOPO; no cliffs within real offsets | settings of section 11.6 | — |
| E8 | **ONNX parity**: `.pt` vs ONNX boxes and scores on real windows; numpy decode vs Ultralytics' predictor | parity report | finetune-workflow |
| E9 | **Pack** build and validation ladder | pack | onboard-model, pass-ci, pack-readiness-audit |

---

## 15. Decisions for the user

| # | Decision | Options | Note |
|---|---|---|---|
| D1 | Licence the pack's STAC declares | `AGPL-3.0-only` (Ultralytics' terms for trained models) or `CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0` (the data terms) | **Decided 2026-11-26**: `other` with two `rel: license` links (Ultralytics AGPL-3.0 for the weights, plus the data terms), as `dinov3_damage` on `develop` (section 0.6) |
| D2 | YOLO11-obb or YOLO26-obb | decide on E3/E4 | **Decided 2026-11-26, confirmed by E4 2026-11-27**: YOLO26s-obb (fine-tuned dev F1 0.476 vs 0.436). YOLO26: NMS-free option, unbounded angle |
| D3 | Mosaic windows or per-chip inference | mosaic recommended (section 7) | per-chip fails above zoom 19 |
| D4 | Feature properties | `confidence`, `class`, `label` only; or also `length_m`, `width_m`, `bearing_deg` | **Decided 2026-11-26**: start without the three; revisit after E1/E6. Each must be declared in `cube:variables` |
| D5 | Label source and width rule | outlines only; ways + measured width rule; manual | **Done (E1)**: ways + the measured width rule, outlines where present |
| D6 | One class or sub-types (road, foot, rail) | one class first | One class kept; footbridges fail (Test B F1 0.03), so a footbridge class or scope decision is open (0.7.9) |
| D7 | Where the APLS/TOPO code lives | in bd-hot (`bd_hot.evaluate_network` and its modules, `eval` extra) | **Decided 2026-11-26**: implemented standalone in bd-hot (11.8) |
| D8 | GPU memory and time limits | the real numbers of the training cluster | Open, awaiting the numbers; sets `S`, batch and epoch ranges. Local reference: S 640, batch 16, 10 epochs = 3.1 GB frozen / 5.3 GB unfrozen, about 15 min plus 10 min window writing on an RTX 4060 8 GB |
| D13 | Backbone freezing default | frozen (current library) or all layers trainable | Open (2026-11-27): unfrozen scores best on dev, freezing does not prevent forgetting (0.7.5, 0.7.6) |
| D14 | Footbridge scope | out of scope and documented; finer GSD; separate class | Open (2026-11-27): Test B F1 0.03 (0.7.8) |

---

## 16. Sources

Primary sources are linked in each section. Network metrics: APLS, Van Etten, Lindenbaum and Bacastow 2018, "SpaceNet: a
remote sensing dataset and challenge series", arXiv 1807.01232; TOPO, Biagioni and Eriksson 2012, Transportation Research
Record 2291(1):61-71; CRESI v2, Van Etten 2020, WACV, arXiv 1908.09715 (Table 4 ablation; section 6.1, 4 m buffer); CosmiQ
`apls` (<https://github.com/CosmiQ/apls>, `apls/apls.py`, `make_graphs(max_snap_dist=4)`). Local code read:

- `fair_models/swimming_pool/spd-hot`: `src/spd_hot/{decode,evaluate,export,train,yolo_dataset,dataset,preprocess,params}.py`
- `fAIr_repos/fAIr-models`: `docs/contributing/model.md`, `fair/serve/base.py`, `models/deepforest_unet_tree/pipeline.py`, `models/yolo_swag_waste_grid_segmentation/{pipeline.py,Dockerfile}`, `.github/workflows/build-model-images.yml`
- Ultralytics 8.4.202 (`HOTOSM/.venv`): `nn/modules/head.py`, `utils/{tal,ops,nms,metrics}.py`, `engine/exporter.py`, `models/yolo/obb/val.py`, `cfg/models/26/yolo26-obb.yaml`, `cfg/datasets/DOTAv1.yaml`, `cfg/default.yaml`
- `HOTOSM_helper_libraries_summary_and_lessons.md`
