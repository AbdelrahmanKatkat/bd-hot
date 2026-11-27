# Postprocessing: from raw ONNX windows to the GeoJSON FeatureCollection

Research for `bd-hot` (bridge detection with oriented boxes, Ultralytics YOLO11-obb / YOLO26-obb, ONNX on CPU). Scope: everything
after `predict_session` returns the raw output of every window, up to the FeatureCollection the pack's `predict` returns. Builds on
`docs/research.md` (sections 6.3, 8, 10.1) and corrects it where needed. Research only: no library code. Written 2026-11-26.

Tags: **[V]** verified (file:line or URL), **[M]** measured (script named, in the scratch folder listed in "Sources"), **[P]**
proposal, **[?]** open (what settles it).

## Summary

1. **Decode** (per window, model space): layout check → confidence filter → top-1,000 cap → canonical form (w long, θ mod π) →
   ProbIoU Fast-NMS → 300 cap. The numpy port matches Ultralytics exactly (0/180 NMS sets, 0/90 whole decodes) [M].
2. **A candidate cap is compulsory:** the fAIr integration test runs at confidence 0, which puts 21,504 boxes into one 1024 px
   window's NMS (a 1.85 GB matrix) [V][M].
3. **Map space:** window px → mosaic px → EPSG:3857 → local metres (≤ 0.7 % scale error) for merging, EPSG:4326 corners for output;
   rings come out counterclockwise; 7 decimals; lengths from `pyproj.Geod` [M].
4. **Merging:** an agglomerative fragment join with a joint centre-and-angle axis fit, **then** greedy ProbIoU NMS at 0.3 on the
   joined boxes (built order; NMS first deleted overlapping pieces of long bridges, 3.3 [M]).
   On synthetic scenes it joins cut bridges and keeps twins, crossings and footbridges apart (91 % of 13 cases correct at ±5°, 98 %
   with the edge rule); transitive merging fails on twins (1 %) [M]. Thresholds must be confirmed on real predictions (E6).
5. **Output:** `class` + `confidence` (+ optional `length_m`, `width_m`, `bearing_deg`); **no `label`** since upstream commit
   `dfb6d90` [V]. Seven corrections to `research.md` are listed at the end.

---

## 1. Decoding in model space (per window)

### 1.1 What the ONNX returns [V]

| Export | Shape (nc = 1) | Columns | Source |
|---|---|---|---|
| YOLO11-obb, default (`nms=None`) | `(1, 6, N)`, N = 21,504 at 1024 px | `cx, cy, w, h` (input px), score (sigmoid applied), angle | `nn/modules/head.py:514-530` |
| YOLO26-obb, default (`nms=None`) | `(1, 6, N)` | same; angle is the **raw logit**, unbounded | `head.py:538-568` |
| YOLO26-obb, `nms=False` (one-to-one head) | `(1, 300, 7)` | `cx, cy, w, h, score, class, angle` (top-k, no NMS needed) | `head.py:249-290` (`postprocess`, `get_topk_index`) |
| any, `nms=True` (NMS in graph) | `(1, max_det, 7)`, zero-padded | same 7 columns | `engine/exporter.py:1995-2030` |

bd-hot decodes only the `nms=None` layout (decided 2026-11-26, `src/bd_hot/postprocessing/decode.py`): the `(1, 300, 7)` and
`(1, max_det, 7)` layouts are refused with a message to export with `nms=None`. The NMS-free head stays a comparison for
E3/E4 (inference.md R2) and would get its own decoding there.

- **YOLO11 angle.** `(sigmoid(x) - 0.25) * pi`, so in [-π/4, 3π/4] (`head.py:529`).
- **Training targets** come from `xyxyxyxy2xywhr`: `cv2.minAreaRect`, w = long side, angle in [-π/4, 3π/4) (`utils/ops.py:383-412`).
- **But the output w is not guaranteed to be the long side.** The box loss is `1 - ProbIoU`, and the angle loss is
  `sin²(2Δθ)` weighted by `exp(-(ln AR)²/9)` (`utils/loss.py:1173-1202`). Both are unchanged when `(w, h, θ)` becomes
  `(h, w, θ + π/2)`, so nothing in training ties w to the long side.
- **`regularize_rboxes`** (`utils/ops.py:671`, maps to [0, π/2)) is defined but **called nowhere** in 8.4.202: a search of the
  whole package finds only the definition. The predictor does not canonicalise either (`models/yolo/obb/predict.py:55-58`).
  This confirms `research.md` 6.3.

### 1.2 Layout check [P]

Refuse anything else with a `ValueError`, as `spd-hot` does (`spd_hot/decode.py:43-47`):

| Test | Layout |
|---|---|
| `ndim == 3`, `shape[0] == 1`, `shape[1] == 5 + nc`, `shape[2] > shape[1]` | one-to-many: transpose to `(N, 6)`, needs NMS |
| `ndim == 3`, `shape[0] == 1`, `shape[2] == 7` | one-to-one or NMS-in-graph: rows `[cx, cy, w, h, score, cls, angle]`, NMS already done |

With nc = 1 the two cannot be confused: one-to-many has 6 rows and at least 1,344 columns (256 px input); the other has 7 columns.
Also drop rows with a non-finite value or a zero side. **Correction [M]:** do not drop negative sides; take `|w|`, `|h|`. YOLO26 has
no DFL (`reg_max: 1`), so its distances, and `w = l + r`, can be negative: 7,333 of 8,400 anchors of the re-initialised YOLO26s
export. A negative side gives the same rectangle (`xywhr2xyxyxyxy` corners) and the same ProbIoU (it uses `w²`, `h²`), so
Ultralytics' NMS keeps such rows; dropping them would break parity, `abs` keeps it exact (`bd_hot.postprocessing.decode`,
parity script `C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\build_obb\parity_obb.py`).

### 1.3 Steps, in order [P on order, V on formulas]

1. **Confidence filter**: keep `score > confidence_threshold` (strict, as `utils/nms.py:74,86,124`).
2. **Pre-NMS cap** (`max_candidates`): keep the top-k scores. See 1.5: this is what keeps `confidence_threshold = 0` alive.
3. **Canonical form**: if `h > w`, swap and add π/2; then angle mod π into [0, π) (guard: `np.mod(-tiny, π)` can round to π).
   Works for both heads, including YOLO26's unbounded angle. [M] `m1_parity.py`: 10,000 boxes with angles in [-10, 10] all end
   with w ≥ h and angle in [0, π); the four corners are the same points (cyclic shift) to 3e-13 px.
4. **Rotated NMS** (one-to-many only): numpy port of `TorchNMS.fast_nms` with `batch_probiou` (`utils/nms.py:190-241`,
   `utils/metrics.py:218-320`). ProbIoU is invariant to the canonical swap, so steps 3 and 4 commute.
5. **Per-window cap** `max_det` = 300 (Ultralytics' default, `cfg/default.yaml:57`).
6. **Output** of decode: `(K, 5)` canonical `xywhr` in window pixels + `(K,)` scores, best first. No CRS, no affine, no metres.

### 1.4 Parity of the numpy port [M] `m1_parity.py` → `m1_parity.out`

| Check | Result |
|---|---|
| ProbIoU, numpy vs `batch_probiou`, 20 × (200 × 300) pairs | max abs difference 1.3e-5 (float32), 1.9e-14 (float64) |
| Invariance: `(w,h,θ)→(h,w,θ+π/2)`; `θ→θ+kπ`; after `canonical()` | ≤ 3e-14 |
| Scale: same boxes × 0.5 (metres at 0.5 m/px), × 1.43 (3857 units at 45.6°) | ≤ 2e-11, so NMS in metres or 3857 units gives the same result as in pixels |
| Scale × 0.05 | 1.8e-7: the `eps = 1e-7` terms start to matter only for boxes of a few cm |
| Fast-NMS kept indices, numpy vs `TorchNMS.fast_nms`, 60 sets × 3 thresholds (5-1,000 boxes, YOLO11 and YOLO26 angle ranges) | 0/180 differ |
| Whole decode vs `non_max_suppression(..., rotated=True, max_det=300)`, N = 5,376, (conf, iou) = (0.25, 0.7), (0.1, 0.5), (0.0, 0.3) | 0/90 differ |

Scores were continuous random values, so there were no ties. With ties, `torch.argsort(descending=True)` is not guaranteed
stable; the library should sort with `kind="stable"` and say so. **[M]** `build_obb/parity_obb.py` (same scratch root as the
note in 1.2): the re-initialised YOLO11s export has 233 tied scores above 0.25 (sigmoid saturates at 1.0 in float32); bd-hot's
stable sort and Ultralytics then keep the same scores in the same order but different tied anchors (up to 592 px apart). With
the ties broken (same boxes, order-preserving unique scores), both exports match exactly: 300/300 boxes, corner gap 0 (YOLO11s)
and 3.6e-15 px (YOLO26s).

**Small boxes in metres.** A 2 × 0.5 box shifted by 10% of its length gives ProbIoU 0.815 in pixels, 0.875 at × 0.1 and 0.9996 at
× 0.01 [M]: the eps terms dominate for sub-metre boxes. Bridges are metres long, so this is harmless, but cross-window NMS
should run in metres or 3857 units, never in degrees.

### 1.5 Fast-NMS is not greedy NMS [V][M]

`fast_nms` keeps a box when **no** higher-scored box overlaps it above the threshold, even a box that was itself suppressed
(`utils/nms.py:224-228`, Bolya et al. 2019). It removes more than greedy NMS:

| NMS threshold | Boxes greedy keeps in addition (mean / max), 300 clustered candidates, 50 trials |
|---|---|
| 0.3 | 4.7 / 13 |
| 0.5 | 8.2 / 18 |
| 0.7 | 13.5 / 20 |

A chain of three 100 × 10 boxes shifted 40 px (ProbIoU A-B = B-C = 0.54, A-C = 0.21) keeps only A with Fast-NMS and A and C with
greedy NMS at 0.3 [M]. For a bridge, the chain case is a long deck detected as overlapping pieces: Fast-NMS keeps the best piece
only. **Within a window**, keep Fast-NMS for parity with Ultralytics' own predictor and validator (the model was selected under
it). **Across windows**, use greedy suppression and the fragment join (section 3), not Fast-NMS.

### 1.6 Cost, and why a candidate cap is compulsory [V][M]

- The fAIr integration test sets `inference.confidence_threshold = 0.0` and asserts that the prediction has features
  (`fAIr-models/models/test_integration.py:129-140`). Every sigmoid score is > 0, so every anchor passes the filter.
- At S = 1024 that is N = 21,504 boxes per window: one N × N float32 matrix is 1.85 GB (3.7 GB float64), and the numpy formula
  builds about ten such temporaries [M]. At S = 640: 8,400 boxes, 0.28 GB per matrix.
- Ultralytics has the same exposure: its `max_nms = 30000` (`utils/nms.py:23`) is above 21,504.
- Measured numpy Fast-NMS time (float32, one CPU thread of this machine): 7 ms for 300 boxes, 102 ms for 1,000, 943 ms for 3,000 [M].
- **Proposal:** `max_candidates` = 1,000 per window (top-k by score before NMS) [P]. That bounds memory at ~4 MB per temporary and
  time at ~0.1 s per window. With a normal threshold (0.25), real windows have far fewer candidates, so the cap never acts.

---

## 2. Georeferencing (window px → EPSG:4326)

Georeferencing must not depend on the ONNX layout: it takes canonical `xywhr` boxes in window pixels and the window metadata
that `predict_session` returns (`research.md` 7.2: window offset in the mosaic, the mosaic's EPSG:3857 affine, zoom, scale).

### 2.1 The chain [V on formulas, P on the design]

| Step | Formula | Note |
|---|---|---|
| window px → mosaic px | `cx += off_x`, `cy += off_y` | `w`, `h`, `θ` unchanged (translation) |
| mosaic px → EPSG:3857 | `X = a·col + b·row + c`, `Y = d·col + e·row + f`, north-up: `b = d = 0`, `a = p`, `e = -p` | `p` = 3857 units per mosaic pixel = `model_gsd_m / cos(lat_mosaic)`; corner of pixel (0, 0) at `(c, f)`, the tile bounds of the first tile |
| boxes in 3857 | `cx, cy` mapped; `w·p`, `h·p`; angle **negated** (`θ_map = -θ_px`) because rows grow downwards | a uniform scale plus a reflection: a rectangle stays a rectangle |
| local metres (merging only) | `x_m = (X - X_c)·cos φ_c`, `y_m = (Y - Y_c)·cos φ_c`, `φ_c` = mosaic centre latitude | for thresholds in metres; see 2.3 for its error |
| corners → EPSG:4326 | `xywhr2xyxyxyxy` corners in mosaic px → affine → `Transformer.from_crs(3857, 4326, always_xy=True)` | closed form `lon = X/R`, `lat = 2·atan(e^(Y/R)) - π/2` (R = 6,378,137 m) agrees with pyproj to 3e-14° [M] |

- Use explicit affine maths, as `spd-hot` does (`spd_hot/georef.py:49-56`), so no dependence on the `affine` package
  version.
- Transform the **corners**, not `cx, cy, w, h, θ`: the polygon is what is published; the box parameters in metres are derived
  for merging and measurements.

### 2.2 Angles, bearings and right angles [M] `m2_georef.py` → `m2_georef.out`

- **Bearing of the axis** (clockwise from north, axial, in [0°, 180°)) for a north-up mosaic: `bearing_deg = (90 + θ_px in
  degrees) mod 180`, with θ_px the canonical pixel angle. Check: θ_px = 0 is an east-west axis → 90°. Grid north in EPSG:3857 is
  true north (meridians are vertical), so no grid convergence term.
- **Web Mercator is not exactly conformal.** It applies spherical formulas to WGS84 latitudes. Measured against geodesic
  azimuths (pyproj `Geod`, WGS84):

| Latitude | Max bearing error | Max error of the corner right angle | Max length error, `L_3857 · cos φ` |
|---|---|---|---|
| 0° | 0.19° | 0.39° | 0.67 % |
| 15° | 0.18° | 0.36° | 0.61 % |
| 30° | 0.15° | 0.29° | 0.42 % |
| 45° | 0.10° | 0.20° | 0.17 % |
| 60° | 0.06° | 0.11° | 0.25 % |

  (300 boxes of 10 m-2 km per latitude, random angles.) The angle errors are far below what the model gets right (± a few
  degrees), so "angles are preserved in 3857" (`research.md` section 8) holds for practical purposes, not exactly.
- **Lengths.** `L_3857 · cos φ` is the spherical scale. On the WGS84 ellipsoid the error depends on direction: up to 0.67 % at
  the equator for a north-south bridge (meridian radius of curvature `a(1 - e²)` is 0.67 % below `a`), 2 m on 300 m. For published
  `length_m` / `width_m`, use `pyproj.Geod(ellps="WGS84").inv` between the transformed corner midpoints: exact and cheap
  (4 points per box) [P].

### 2.3 Local metric frame for merging [M]

Distances in `(X - X_c, Y - Y_c) · cos φ_c` against geodesic distances, for points within a 5 km mosaic: worst 0.67 % at the
equator, 0.20 % at 45°, 0.32 % at 60°. That is 0.03 m on a 5 m threshold: good enough for every merge threshold in section 3 [M].
No UTM reprojection is needed in serving.

### 2.4 Ring order, closing, precision [V][M]

- **RFC 7946 §3.1.6:** "A linear ring MUST follow the right-hand rule with respect to the area it bounds, i.e., exterior rings
  are counterclockwise"; parsers "SHOULD NOT reject Polygons that do not follow the right-hand rule". The first and last positions
  are identical ([RFC 7946](https://www.rfc-editor.org/rfc/rfc7946)).
- **Corner order.** `xywhr2xyxyxyxy` corners are clockwise in pixel coordinates (y down) and become **counterclockwise** after the
  north-up affine (the row axis flips): 37/37 angles tested [M]. So the single-box path needs no reordering; append the first
  corner to close the ring.
- **Merged boxes.** `shapely.oriented_envelope` returned a **clockwise** ring in the test [M]. If merged boxes are built with
  shapely, pass them through `shapely.orient_polygons` (shapely ≥ 2.1) before export; the axis-fit construction of section 3 builds
  corners with `xywhr2xyxyxyxy` and needs nothing.
- **Precision.** RFC 7946 §11.2: "6 decimal places … amounts to about 10 centimeters". Measured: rounding to 6 decimals moves a
  corner by ≤ 5.6 cm per axis and changed the area of a 150 × 3 m footbridge box by 0.97 %; 7 decimals: ≤ 0.56 cm, 0.20 % [M].
  Propose **7 decimals** [P]: the GeoJSON stays small and the narrowest decks keep their width.

---

## 3. Cross-window merging

All of section 3 runs in the local metric frame of 2.3 (metres), after georeferencing. It needs no ONNX knowledge.

### 3.1 What the literature does [V]

| Method | What it does across tiles | Joins pieces of one object? |
|---|---|---|
| DOTA devkit `ResultMerge_multi_process.py` | adds the tile offset (and divides by the scale rate), then greedy polygon-IoU NMS (`py_cpu_nms_poly_fast`, HBB pre-filter) at `nms_thresh = 0.1` | No |
| Ultralytics `OBBValidator.eval_json` | adds the tile offset, then ProbIoU Fast-NMS at 0.3 ("0.3 could get results close to the ones from official merging script") (`models/yolo/obb/val.py:279-304`) | No |
| SAHI `sahi/postprocess/combine.py` | NMS, NMM (transitive) and GREEDYNMM (merges lower boxes into the best box they overlap); match metric `IOU` or `IOS` (intersection over the smaller box); default `match_threshold = 0.5`; axis-aligned boxes only, no rotation | Yes, by box union, axis-aligned only |
| GLH-Bridge / HBD-Net (arXiv 2312.02481) | dynamic image pyramid (downsample by σ = 2) with 1024 px sliding windows per level; a separate detector per level for bridges of length [15·2^(n-1), 1448) px; "cropping … inevitably results in label fragmentation and discontinuous prediction" | Avoided by the pyramid (a bridge fits whole in a window at some level); the merge across windows and levels is not described |
| Line-segment merging (LSM, Hamid 2016; ELSM 2024) | groups segments by angular and spatial proximity and merges pairs iteratively until nothing merges; ELSM notes LSM over-merges and adds image evidence | Yes, for lines |

Sources: [DOTA devkit](https://github.com/CAPTAIN-WHU/DOTA_devkit/blob/master/ResultMerge_multi_process.py),
[SAHI combine.py](https://github.com/obss/sahi/blob/main/sahi/postprocess/combine.py),
[GLH-Bridge](https://arxiv.org/html/2312.02481), [LSM, J. Electron. Imaging 25(6) 061620](https://doi.org/10.1117/1.JEI.25.6.061620),
[ELSM](https://nailahamidpucit.github.io/ELSM/).

Consequence: no published method joins **oriented** fragments of one long object. The join below is new; it borrows LSM's
"angle + lateral distance + gap, iterate until stable" and SAHI's greedy merge into the best box.

### 3.2 Why an overlap threshold alone cannot do it [M] `m3_overlap.py` → `m3_overlap.out`

Overlap between two boxes from different windows (min / median / max over 100-300 random draws; jitter = per-box angle,
centre offset, width ±20 %):

| Case | ProbIoU | Polygon IoU | IoS |
|---|---|---|---|
| Same 300 × 10 m bridge in two windows, ±2°, ±1 m | 0.46 / 0.73 / 0.97 | 0.34 / 0.65 / 0.96 | 0.54 / 0.85 / 1.00 |
| Same, ±5°, ±2 m | 0.19 / 0.53 / 0.97 | 0.10 / 0.43 / 0.95 | 0.19 / 0.63 / 1.00 |
| Same 60 × 4 m footbridge, ±5°, ±2 m | 0.14 / 0.52 / 0.93 | 0.03 / 0.42 / 0.87 | 0.06 / 0.63 / 0.99 |
| Whole 300 m bridge vs a third of it (cut at a window edge), ±3°, ±1 m | 0.18 / 0.30 / 0.36 | 0.09 / 0.22 / 0.32 | 0.30 / 0.72 / 1.00 |
| Whole vs two thirds | 0.31 / 0.56 / 0.70 | 0.20 / 0.43 / 0.62 | 0.39 / 0.74 / 1.00 |
| Two pieces 0-60 % and 40-100 % (60 m overlap) | 0.11 / 0.25 / 0.31 | 0.04 / 0.15 / 0.21 | 0.08 / 0.28 / 0.36 |
| **Twin** bridges 300 × 12 m, centres 15 m apart | 0.01 / 0.07 / 0.17 | 0.00 / 0.01 / 0.12 | 0.00 / 0.01 / 0.23 |
| Twins 30 m apart | 0.00 / 0.00 / 0.01 | 0 | 0 |
| **Crossing** at 90° / at 20° | 0.03-0.04 / 0.10 | 0.01-0.02 / 0.05 | 0.03-0.04 / 0.10 |
| Road bridge 120 × 10 + **footbridge** 120 × 3, 1 m clear | 0.02 / 0.09 / 0.17 | 0.00 / 0.01 / 0.08 | 0.00 / 0.04 / 0.32 |
| Sidewalk box 100 × 3 inside a road-bridge box 120 × 12 | 0.32 | 0.21 | 1.00 |

Reading:

- **No negative case reaches ProbIoU 0.17.** So greedy ProbIoU NMS at **0.3** (Ultralytics' DOTA value) is safe across windows:
  it removes most full duplicates and never touches twins, crossings or a neighbouring footbridge.
- **It misses pieces.** A third of a bridge against the whole has ProbIoU 0.18-0.36, and overlapping halves 0.11-0.31: NMS leaves
  them, so the bridge would be reported two or three times.
- **IoS does not separate either.** True duplicates go down to IoS 0.06-0.19 at ±5°, while a footbridge beside a road bridge reaches
  0.32. SAHI-style GREEDYNMM with IoS would merge some neighbours and miss some pieces.
- So the second step must test **geometry along the axis** (parallel, collinear, small gap), not overlap.

### 3.3 Merge pipeline [P]

1. **Collect** every window's decoded boxes, georeferenced to the local metric frame: `(cx, cy, L, W, θ)` in metres, canonical
   (L ≥ W, θ mod π), with score, window id and an `edge` flag.
2. **Edge flag.** True when the box comes within `EDGE_MARGIN_PX` (proposal: 2 × the largest stride, 64 px) of a window side that
   is not the mosaic border, or of the window's no-data area (a missing tile filled with 114). Needs the window metadata from
   preprocessing: which sides are inner, and the no-data mask. A box that touches nothing was seen whole.
3. **Fragment join** (3.4), agglomerative, on every window's boxes. Collinear duplicates from overlapping windows join too (their
   union is the bridge).
4. **Cross-window duplicate suppression** on the joined boxes: **greedy** ProbIoU NMS at 0.3, highest score kept. It removes what
   the join leaves (whole duplicates seen away from any cut, so blocked by the edge rule; a narrow box inside a wide one). Not
   Fast-NMS (1.5).
5. **Then** the geometry filters and the `bbox` crop (section 5). Filtering before the join would drop short pieces that belong to a
   long bridge.

**Correction (build, 2026-11-26) [M]:** this section first put NMS (step 4) before the join. That loses bridge extent: when both of
two overlapping windows cut a long bridge, their pieces share the whole 256 px overlap, about half of each piece, and their
ProbIoU is about 0.45, so NMS deletes one piece and its extent before the join sees it (3.2 measured pieces overlapping 40 %, not
50 %). Simulated window cuts (1024 px windows, 256 px overlap, 0.45 m/px, ±2°, ±1 m, 300 bridges per length):

| Bridge length | NMS then join: one box / length ratio median, p5 | Join then NMS: one box / length ratio median, p5 |
|---|---|---|
| 60 m | 99 % / 1.00, 0.60 | 99 % / 1.00, 0.98 |
| 150 m | 96 % / 1.00, 0.36 | 96 % / 1.00, 0.99 |
| 250 m | 94 % / 0.96, 0.42 | 98 % / 1.00, 1.00 |
| 400 m | 82 % / 0.83, 0.39 | 98 % / 1.00, 1.00 |

Twins, crossings and footbridges never reach ProbIoU 0.17 (3.2), so the order does not change them. Script
`C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\build_postprocess\nms_then_join.py`
(`.out` beside it).

### 3.4 Fragment join: the algorithm [P, measured in 3.5]

**Pair test** ("joint" test). Two boxes (or groups) `i`, `j` may join when all of these hold:

| Test | Rule | Parameter |
|---|---|---|
| Gap along the axis | the intervals of the two boxes on the common axis are at most `merge_gap_m` apart (overlap counts as negative gap) | `merge_gap_m` |
| Fit | fit one axis to both (below); each member's **centre** is within `merge_offset_m` of it, and each member's **angle** within `merge_angle_deg` of it | `merge_offset_m`, `merge_angle_deg` |
| Width | `max(W) / min(W) ≤ 2.0` | `WIDTH_RATIO` constant |
| Near-square piece | a member with `L / W < 1.5` has no reliable angle: its angle is ignored (weight 0 in the fit, no angle test) | `SQUARE_RATIO` constant |
| Edge (option) | at least one of the two touches an inner window edge or no-data (step 2) | `merge_requires_edge` |

**Axis fit** (one closed form, used for the pair test and for the joined box). Minimise, over the axis normal `n`:
`nᵀ M n`, with `M = Σ L_k (c_k - c̄)(c_k - c̄)ᵀ / merge_offset_m² + Σ L_k u_k u_kᵀ / sin²(merge_angle_deg)`, where `c_k` are member
centres, `c̄` their length-weighted mean, `u_k` member directions, `L_k` lengths. `n` is the eigenvector of the smallest
eigenvalue. Far-apart centres dominate (they fix the line to within `2·offset/D` radians); heavily overlapping duplicates fall back
on their angles. Each term is scaled by its own tolerance, so no extra weight parameter.

**Joined box.** Direction from the fit; length = extent of the members' axis end points on that direction; width = length-weighted
mean of member widths; lateral position = length-weighted mean of member centres; score = **max** of the members (as SAHI's
greedy merge keeps the best box's score; alternative in Open questions). The joined box is rebuilt **from the original members**
every time, never from an earlier joined box, so errors do not accumulate.

**Loop.**

```text
groups  = each box alone
pairs   = candidate pairs from an STRtree of the boxes, each grown by merge_gap_m   # spatial index: local pairs only
heap    = [(cost(i, j), i, j) for pairs that pass the pair test]
while heap:
    pop the cheapest (cost, a, b); skip it if a or b no longer exists
    m = fit(members(a) ∪ members(b))
    if every member of a and b fits m (centre within offset, angle within angle_deg):
        replace a and b by m; push (cost(m, g), m, g) for the neighbours g of a or b that pass the pair test
    else:
        ban the pair (a, b)
cost(i, j) = lateral / offset + max(gap, 0) / gap_m + angle / angle_deg     # all from the joint fit
```

- **Deterministic and independent of input order:** the choice depends only on geometry; ties are broken by a stable key
  (sort the boxes once by score, then `cx`, `cy`). It is not independent of merge order in the mathematical sense (greedy
  agglomeration), and that is on purpose: the one-pass, fully order-free alternative (connected components of the pair graph,
  as SAHI's transitive NMM) over-merges twins and straightens curves (3.5).
- **Complexity:** with the STRtree and the heap, `O((n + E) log E)` for `n` boxes and `E` candidate pairs (a few per box in real
  scenes). The naive prototype that re-tests all pairs after every merge took 0.09 s for 20 boxes, 2.1 s for 50, 35 s for 100 and
  104 s for 200 [M] `m6_curve_cost.py`: the naive form is not acceptable.
- **Guard:** the join runs on at most `MAX_JOIN_BOXES` (proposal 1,000) highest-scoring boxes; the rest pass
  unjoined. This matters only for `confidence_threshold = 0` (1.6).
- **Built in numpy (2026-11-26), no shapely** (`research.md` 0.4 point 13): candidate pairs come from a dense necessary
  condition on at most `MAX_JOIN_BOXES` boxes (centres at most `(L_i + L_j)/2 + merge_gap_m + 4·merge_offset_m` apart), the
  joint direction is the closed-form principal axis of the 2 × 2 matrix `M`, and the gap is measured along the jointly fitted axis
  (as specified above; the prototype used the length-weighted mean axis). Against the prototype `obb_np.join_agglomerative` on the
  13 cases of 3.5, 300 scenes each, ±2° and ±5°, with and without the edge rule: identical groups in every scene except the stub case
  at ±5° (97 %), where bd-hot canonicalises each piece first (the prototype used the raw `w` even when `w < h`) and is right more
  often (96 % against 93 %); mean correct 91.8 % / 99.5 % with the edge rule at ±2°, 90.7 % / 98.4 % at ±5° [M]
  `build_postprocess/parity_join.py` (same scratch root as 3.3's correction). The cross-window NMS uses a grid index with an
  exact distance bound (two boxes with centres at least `0.947·(L_1 + L_2)/2` apart have ProbIoU ≤ 0.3), so it equals greedy NMS
  without an `N × N` matrix.

### 3.5 Measured on synthetic scenes [M] `m4_join.py` → `m4_join.out`, `m5_fit.py`, `m6_curve_cost.py`

**Scenes.** Every truth bridge is cut into pieces at random points; at each cut either a gap of 0-10 m (missed or missing-tile
strip) or, half the time, an overlap of 0-40 m (both windows see the cut zone). Each piece gets jitter: angle ±a, lateral offset ±o,
width ±15 %, ends ±1 m. 300 scenes per row (200 in the sweeps). "Correct" = every truth gives exactly one group and no group mixes
two truths; "over" = a group mixes truths; "under" = a truth is left in several groups.

**Main result**, recommended setting (`merge_angle_deg` 12, `merge_offset_m` 4, `merge_gap_m` 15, width ratio 2, square ratio 1.5),
agglomerative with the joint test:

| Case | ±2°, ±1 m: correct | ±5°, ±2 m: correct (over / under) |
|---|---|---|
| 300 × 10 m cut in 2 | 100 % | 100 % |
| 300 × 10 m cut in 4 | 93 % | 96 % (0 / 4 %) |
| 80 × 4 m footbridge cut in 3 | 98 % | 99 % |
| 300 m with a 10 m stub at a random angle | 100 % | 94 % (0 / 6 %) |
| Twins 300 × 12 m, 15 m apart (must not join) | 100 % | 94 % (6 / 0 %) |
| Twins 20 m / 30 m apart | 100 % / 100 % | 100 % / 100 % |
| Crossing at 90° / at 20° (must not join) | 100 % / 100 % | 100 % / 99 % |
| Road bridge + footbridge, 1 m / 3 m clear (must not join) | 100 % / 100 % | 100 % / 100 % |
| Two bridges in line, 10 m apart, not cut (must not join) | 0 % | 0 % |
| Same with `merge_requires_edge = true` | not run | 100 % |
| Two bridges in line, 20 m apart | 100 % | 100 % |

**Alternatives, same scenes (±5°, ±2 m):**

| Variant | Twins 15 m | Twins 20 m | Crossing 20° | Cut pieces | Verdict |
|---|---|---|---|---|---|
| Agglomerative, joint test (above) | 94 % | 100 % | 99 % | 96-100 % | **recommended** |
| Agglomerative, "wedge" test (other centre within `offset + along·tan(angle)` of the mean-angle axis) | 89 % | 94 % | 100 % | 95-100 % | close second |
| Connected components (transitive, one pass, order-free), joint test | **1 %** | 27 % | 57 % | 99-100 % | rejected: chains twins and crossings |
| Agglomerative, wedge test, refit by PCA of the piece end points | 55 % | 58 % | 68 % | 81-87 % | rejected: when pieces tilt the same way, the PCA axis tilts with them and the refit check splits true pieces |

The end-point-PCA row comes from an earlier full run of `m4_join.py` (300 scenes per row) whose `.out` was overwritten by the final
run; `obb_np.fit_axis(..., mode="endpoints")` reproduces it. An earlier smoke test (30 scenes, `merge_angle_deg` 8) measured the lateral offset at the junction by extending each piece's own
axis: it left 60 % of two-piece bridges unjoined at ±5°, because a 150 m piece with a 5° error has its end 6.5 m off the true axis.
Centres are the reliable part of a long box; its angle is not.

**One-at-a-time sweep** around the recommended setting (±5°, ±2 m; mean correct over the 13 cases, then the case that moves):

| Parameter | Values → effect |
|---|---|
| `merge_angle_deg` | 6 → 86 % (stub 48 %, footbridge-in-3 94 %); 8 → 88 %; 10-15 → 90-91 % (stub 84-100 %). Pieces with ±5° errors differ by up to 10°, so the threshold must exceed twice the per-piece error |
| `merge_offset_m` | 3-6 → 90-91 %; 8 → 89 % (twins 15 m fall to 72 %). Keep it below half the spacing of twin decks |
| `merge_gap_m` | 5 → 63 % (most cut bridges stay in pieces); 10 → 92 % (but consecutive bridges 10 m apart: 52 %); 15 → 91 %; 25 → 83 % (consecutive bridges 20 m apart are joined) |
| width ratio | 1.5-3 → 90-91 %; no limit (99) → 88 %, road bridge + footbridge 1 m clear falls to 68 % |
| square ratio | 0 (no waiver) → stub case 7 %; 1.5 → 94 % |
| `merge_requires_edge` | true → **98 %** (consecutive bridges 10 m apart: 0 → 100 %) |

At ±2°, ±1 m every value tested (angle 6-12°, offset 3-6 m) gives 92 % mean, failing only on consecutive bridges 10 m apart without
the edge rule.

**Thresholds that separate correct joins from wrong ones (synthetic):** `merge_angle_deg` from 2 × the per-piece angle error up to
~15° (crossings at 20° stay apart); `merge_offset_m` between the lateral jitter (×2) and half the twin spacing (3-6 m); `merge_gap_m`
above the largest gap a window cut or a missing tile leaves, and below the spacing of consecutive bridges, unless
`merge_requires_edge` is on, which removes the upper limit. **The real jitter of the model's pieces is unknown** [?] E6.

**Joined-box construction** [M] `m5_fit.py` → `m5_fit.out` (400 scenes of a 300 × 10 m bridge, errors median / p95):

| Jitter, pieces | Fit | Angle (°) | Width (m) | Lateral (m) |
|---|---|---|---|---|
| ±2°, 2 | `oriented_envelope` of the union | 0.35 / 1.14 | **2.83 / 5.26** | 0.43 / 1.19 |
| ±2°, 2 | mean angle | 0.67 / 1.66 | 0.57 / 1.26 | 0.35 / 0.80 |
| ±2°, 2 | PCA of end points | 0.55 / 1.29 | 0.57 / 1.26 | 0.35 / 0.81 |
| ±2°, 2 | **joint** | **0.21 / 0.57** | 0.57 / 1.26 | 0.35 / 0.80 |
| ±5°, 2 | `oriented_envelope` of the union | 0.87 / 3.03 | **7.18 / 12.83** | 0.83 / 2.38 |
| ±5°, 2 | mean angle | 1.67 / 4.04 | 0.48 / 1.23 | 0.69 / 1.60 |
| ±5°, 2 | **joint** | **0.42 / 1.21** | 0.48 / 1.23 | 0.71 / 1.59 |
| ±5°, 4 | `oriented_envelope` of the union | 0.44 / 1.39 | 6.82 / 10.87 | 0.73 / 1.94 |
| ±5°, 4 | **joint** | **0.31 / 0.83** | 0.37 / 0.99 | 0.45 / 1.31 |

Length errors are the same for all fits (median 0.6 m, p95 1.6 m). **Correction to `research.md` section 8 step 4:** the
`oriented_envelope` of the union makes a 10 m deck 13-17 m wide (median) when the pieces disagree by a few degrees. Use the
joint axis fit; it also gives the most accurate bearing.

**Curved viaduct** [M] `m6_curve_cost.py` (straight 10 m wide pieces end to end, each turned a few degrees):

| Pieces | Total turn | Agglomerative: boxes out, worst member end off its box axis | Connected components |
|---|---|---|---|
| 5 × 60 m, 4° each | 16° | 2 boxes, 2.8 m | 1 box, 8.4 m |
| 5 × 60 m, 8° each | 32° | 2 boxes, 5.6 m | 1 box, 16.6 m |
| 6 × 50 m, 10° each | 50° | 2 boxes, 5.8 m | 1 box, 24.8 m |
| 8 × 40 m, 6° each | 42° | 2 boxes, 5.2 m | 1 box, 21.6 m |

The refit check stops a bend from being straightened into one wrong box; a curved bridge comes out as a few straight boxes, which an
OBB model cannot avoid.

---

## 4. Measurement scripts

| Script | Measures | Output |
|---|---|---|
| `obb_np.py` | prototype: canonical form, corners, ProbIoU, Fast-NMS, greedy NMS, pair tests, axis fits, both join variants | — |
| `m1_parity.py` | numpy vs Ultralytics: ProbIoU, Fast-NMS, whole decode; invariances; Fast vs greedy; cost | `m1_parity.out` (1.4-1.6) |
| `m2_georef.py` | bearing, right angles, lengths in 3857 vs geodesic; local frame; ring order; rounding | `m2_georef.out` (2.2-2.4) |
| `m3_overlap.py` | ProbIoU / IoU / IoS for duplicates, pieces and neighbours | `m3_overlap.out` (3.2) |
| `m4_join.py` | join variants and parameter sweeps on 13 synthetic cases | `m4_join.out` (3.5) |
| `m5_fit.py` | joined-box accuracy for four fits | `m5_fit.out` (3.5) |
| `m6_curve_cost.py` | curved viaduct; cost of the naive loop | `m6_curve_cost.out` (3.4-3.5) |

All are synthetic: no model output, no imagery. They prove the maths and rank the designs; they do not set the final thresholds.

---

## 5. Geometry cleanup and output

### 5.1 The platform's feature contract [V]

- `predict(session, input_images, params)` returns a FeatureCollection; `fair/serve/base.py` forwards `bbox=[west, south, east,
  north]` (EPSG:4326) only when `predict` has a `bbox` parameter (`base.py:203,220`; bbox validated at `base.py:96-122`). Batch
  `run_inference` does not pass it.
- `inference.*` keys reach the library with the prefix stripped (`fair/params.py:8-20`).
- **Properties (upstream `develop`, commit `dfb6d90`, 2026-11-13).** `model.md` now says: "Every model also declares a
  `confidence` variable with an `extent` of `[0, 1]`. Declare every property the features carry, and leave out properties that
  repeat the class, such as a class name." The validator enforces `confidence` (`fair/stac/validators.py:117-126`). The same commit
  removed `label` and `source` from `deepforest_tree` (`pipeline.py:36` now emits `{"class", "confidence"}`).
- The user's reference branch `models/deepforest_unet_tree` (2026-11-25) predates that commit and still emits `label` and
  `source`. Follow `develop`: **no `label`**. `research.md` section 8 step 6 and section 1 ("`confidence`, `class` and `label`")
  need this correction.
- The integration check (`validators.py:376-393`) fails a feature that misses a declared variable or carries a class value not in
  `values`. It does not reject undeclared extra properties, but `model.md` requires every property to be declared.
- Geometry types allowed by keyword `polygon`: `Polygon` and `MultiPolygon` (`validators.py:395-399`).
- The integration test asserts that the prediction **has features** at `confidence_threshold = 0` after one epoch
  (`test_integration.py:129-140`). Any geometry filter must leave something in that case (5.2).

### 5.2 Cleanup, in this order (after the join) [P]

| Step | Rule | Unit | Note |
|---|---|---|---|
| 1. Invalid boxes | already removed at decode: non-finite values, a zero side (negative sides are made positive, 1.2) | — | a rectangle from four transformed corners is always a valid polygon; no `make_valid` needed |
| 2. `bbox` crop | keep a box when its **centre** is inside the request bbox, half-open: `west ≤ lon < east`, `south ≤ lat < north` | EPSG:4326 | the platform fetches whole tiles around the bbox, so boxes outside it are context; the centre rule reports a bridge on the boundary exactly once across two neighbouring requests. No crop when `bbox` is None (batch inference) |
| 3. Minimum length | drop `length_m < min_length_m` | metres of the local frame (2.3; built: pyproj is not a core dependency and D4 publishes no lengths) | value from data, [?] E1 (culverts, noise). **Default 0 (off) until E1** so the one-epoch integration test still emits features |
| 4. Width range | not exposed yet | metres | E1 decides whether a `max_width_m` is needed (a wide road over a stream can be wider than long, `research.md` 3.3) |
| 5. Mosaic edge | keep boxes cut by the outer edge of the fetched area | — | nothing beyond it is known |

- **Near-square boxes** (`L / W < 1.5`): the polygon is right but the axis is ambiguous. Keep them; report `bearing_deg` of the
  longer side as for any box, and say so in the README. They join others without the angle test (3.4).
- **Empty result:** `{"type": "FeatureCollection", "features": []}`. Valid for the validator (it loops over features); only the
  integration test's own assertion needs features.
- **Contained small box** (a sidewalk or a lane detected inside a road-bridge box, IoS 1.0, ProbIoU 0.32, 3.2): the width ratio
  keeps it from joining, so both are reported. Whether to drop a box with IoS ≥ ~0.8 inside a wider one is open [?] E6.

### 5.3 The bridge axis and optional measurements [P]

- **Axis:** the segment through the box centre along the long side, as long as the box. It is not published as geometry
  (the pack declares one geometry type, `polygon`), but its measurements can be properties.
- `length_m`, `width_m`: geodesic (pyproj `Geod`, WGS84) lengths between the midpoints of the box's opposite short / long sides
  in EPSG:4326 (2.2). Not `L_3857 · cos φ` (up to 0.67 % off).
- `bearing_deg`: `(90 + θ_px) mod 180`, axial, clockwise from true north, in [0, 180) (2.2). Error from Web Mercator ≤ 0.19° [M].
- Each needs a `cube:variables` entry and a place in the output's `variables` list (D4). The datacube Variable Object has an
  optional `unit` field, preferably a UCUM code ([datacube extension](https://github.com/stac-extensions/datacube)) [V].

### 5.4 Feature schema [P on the optional part, V on the rest]

| Property | Type | Value | Required |
|---|---|---|---|
| `class` | uint8 | `1` (bridge); equal to `classification:classes` `{"name": "bridge", "value": 1}`, checked by a pack test | yes |
| `confidence` | float32 in [0, 1] | sigmoid score of the best member box, rounded to 4 decimals (as `spd-hot`, `td-hot`) | yes (`validators.py:117-126`) |
| `length_m`, `width_m` | float32 | metres, 2 decimals | only if declared (D4) |
| `bearing_deg` | float32 | degrees in [0, 180), 1 decimal | only if declared (D4) |
| ~~`label`~~ | — | removed upstream: it repeats the class | **no** |

The library returns `confidence` and all three measurements (cheap); the pack keeps the ones its STAC declares and adds `class`,
as `deepforest_tree`'s `predict` does today (`pipeline.py:29-38`).

**Output example** [M] `m7_example.py` → `m7_example.out`: a synthetic 123 × 16.4 px box at θ = 43° in a window at offset
(768, 0) of a zoom-18 mosaic at Banepa (the CI smoke-test area), model GSD 0.5 m, sent through the proposed chain. D4 = all
measurements; 7 decimals. The confidence is a made-up value; no model was run.

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [[
          [85.5261878, 27.6279503], [85.5262445, 27.6280042], [85.5257885, 27.6283809],
          [85.5257318, 27.6283271], [85.5261878, 27.6279503]
        ]]
      },
      "properties": {"class": 1, "confidence": 0.8731, "length_m": 61.39, "width_m": 8.18, "bearing_deg": 133.0}
    }
  ]
}
```

Checks on it: the ring is counterclockwise and valid (shapely); the geodesic length is 61.39 m for a nominal 61.5 m box (the
spherical-scale error of 2.2); `bearing_deg` from the formula is 133.0°, the geodesic azimuth 132.85°.

**STAC fragment** for the pack (D4 = all measurements):

```json
"cube:variables": {
  "class": {"dimensions": ["features"], "type": "data", "description": "Predicted class value (1 = bridge).", "values": [1], "data_type": "uint8"},
  "confidence": {"dimensions": ["features"], "type": "data", "description": "Sigmoid score of the best box of the bridge.", "extent": [0, 1], "data_type": "float32"},
  "length_m": {"dimensions": ["features"], "type": "data", "description": "Geodesic length of the box along the bridge axis.", "unit": "m", "data_type": "float32"},
  "width_m": {"dimensions": ["features"], "type": "data", "description": "Geodesic width of the box across the axis.", "unit": "m", "data_type": "float32"},
  "bearing_deg": {"dimensions": ["features"], "type": "data", "description": "Axis bearing, clockwise from true north, axial.", "extent": [0, 180], "unit": "deg", "data_type": "float32"}
}
```

with `"variables": ["class", "confidence", "length_m", "width_m", "bearing_deg"]` and `result.shape` `[-1, 5]` in the
post-processed `mlm:output` (as `deepforest_tree`: `[-1, 2]` for two variables).

---

## 6. Parameters and the `postprocess_outputs` contract

### 6.1 Function contract [P]

```python
def postprocess_outputs(
    outputs: list[tuple[np.ndarray, WindowMeta]],   # what predict_session returned, one entry per window
    params: Mapping[str, Any] | None = None,         # inference.* keys, prefix already stripped by fAIr
    *,
    bbox: Sequence[float] | None = None,             # [west, south, east, north], EPSG:4326, from fair.serve; None in batch
) -> dict[str, Any]:                                  # GeoJSON FeatureCollection, EPSG:4326, Polygon features
```

- `WindowMeta` (from preprocessing; agree the fields with that agent): window offset `(col, row)` in its mosaic, window size `S`,
  mosaic id, mosaic 3857 affine `(a, b, c, d, e, f)`, mosaic centre latitude, which window sides are inner, and the window's
  no-data mask (or a flag that it has none).
- Stages, each a public or private function so tests can call them alone: `decode_obb(raw, cfg)` (model space, 1.3) →
  `to_mosaic_metres(boxes, meta)` (2.1) → `suppress_duplicates` (3.3 step 3) → `join_fragments` (3.4) → `crop_and_filter`
  (5.2) → `to_features` (5.3-5.4).
- **Built (2026-11-26):** `postprocess_outputs(outputs, params=None, *, bbox=None)` takes any iterable of items with `.raw`,
  `.window` (`WindowMeta`) and `.class_index` (part D's `WindowOutput`) and decodes each window as it arrives (no raw output is
  kept). Stages: `decode_obb` → `georef.on_imagery` (drop centres in padding or on a missing tile), `georef.cut_flags` (edge and
  no-data flags from `WindowMeta` alone: Q6 needs no extra field), `georef.window_boxes_to_3857` → one `georef.LocalFrame` for the
  whole request → `merge.join_fragments` → `merge.suppress_duplicates` (join first, 3.3) → `min_length_m` → `bbox` centre rule →
  features with `class` and `confidence` only (D4). Joins whose members touch a missing tile are counted in the log
  (`JoinResult.across_missing`), never published.
- `params=None` and `{}` run end-to-end with defaults; parsers tolerate missing keys and `None` values, as `spd_hot.params`.
- `bbox` is keyword-only, so the pack's `postprocess(raw_output, params=None, bbox=None)` and `predict(session, input_images,
  params, bbox=None)` can pass it through; `fair.serve.base` then forwards it (`base.py:220`).
- Multiple mosaics in one request (batch inference with several tile groups or zooms): run steps 3-4 per mosaic, then one greedy
  ProbIoU NMS at 0.3 across mosaics. [?] whether a cross-zoom join is ever needed. **Built:** simpler, one local frame for all
  mosaics and zooms, then one join and one NMS, so pieces of one bridge seen at two zooms join like any duplicate. The frame's
  scale error grows by about `|Δφ|·tan φ` away from its origin, the centre of the boxes' extent: 0.15 % 5.5 km north or south of
  it at 60° (a square request of 1,000 windows), but about 2.4 % at 150 km at 45° (a long north-south batch strip). That scales the
  merge tolerances and `min_length_m` by the same factor; harmless for tolerances of a few metres, worth a per-mosaic frame if
  `min_length_m` is ever set on long batch strips.

### 6.2 Parameters

User-facing keys go in the STAC as `inference.<key>`; constants stay in code (`spd-hot` keeps `MAX_DETECTIONS` as a constant).

| Key | Type | Default | Range | Stage | Evidence |
|---|---|---|---|---|---|
| `confidence_threshold` (alias `score_thresh`) | float | E4 sweep; 0.25 until then (Ultralytics predict default, `engine/model.py:543`) | [0, 1] | decode | compulsory fAIr key [V] |
| `nms_threshold` (aliases `iou_threshold`, `nms_thresh`) | float | 0.7 (Ultralytics `iou`, `cfg/default.yaml:56`); E4 | [0, 1] | decode, one-to-many only | the model was validated with it [V] |
| `merge_angle_deg` | float | 12 | 5-20 | map space, join | 3.5 sweep [M]; E6 |
| `merge_offset_m` | float | 4 | 2-8 | map space, join | 3.5 sweep [M]; E6 |
| `merge_gap_m` | float | 15 | 5-30 | map space, join | 3.5 sweep [M]; must exceed the largest gap made by window cuts and missing tiles; E6 |
| `merge_requires_edge` | bool | true | — | map space, join | 3.5 [M]; E6 counts intra-window splits it would leave |
| `min_length_m` | float | 0 (off) | ≥ 0 | map space, filter | E1 [?] |
| `MAX_CANDIDATES` | const | 1,000 per window | — | decode | 1.6 [M] |
| `MAX_DETECTIONS` | const | 300 per window | — | decode | Ultralytics `max_det` [V] |
| `CROSS_WINDOW_NMS` | const | 0.3, greedy ProbIoU | — | map space | Ultralytics DOTA merge [V]; 3.2 [M] |
| `WIDTH_RATIO`, `SQUARE_RATIO` | const | 2.0, 1.5 | — | map space, join | 3.5 [M] |
| `EDGE_MARGIN_PX` | const | 64 (2 × stride 32) | — | map space | [P], E6 |
| `MAX_JOIN_BOXES` | const | 1,000 | — | map space | 3.4 [P] |
| `COORD_DECIMALS` | const | 7 | — | output | 2.4 [M] |

Validation rules: units in [0, 1]; angles in (0, 90); lengths ≥ 0; a bad value raises `ValueError` naming the key, as
`spd_hot.params._check_unit`. Every key above that is user-facing is declared in the STAC and read by the code (CLAUDE.md).

---

## Corrections to `research.md`

| `research.md` | Correction | Evidence |
|---|---|---|
| 1 and 8 step 6: properties `confidence`, `class`, `label` | no `label`: upstream `develop` now says to leave out properties that repeat the class; `confidence` is compulsory | `dfb6d90`, `model.md`, `validators.py:117-126` [V] |
| 6.3 and 12: NMS IoU "0.5 in predict/export" | 0.7 in predict, val and export (`default.yaml:56`; predict only overrides `conf` to 0.25, `engine/model.py:543`) | [V] |
| 8 step 3: ProbIoU NMS across windows (Fast-NMS, as the DOTA merge) | use **greedy** NMS across windows; Fast-NMS drops the far piece of a chain | 1.5 [M] |
| 8 step 4: joined box = `oriented_envelope` of the union | inflates a 10 m deck to 13-17 m (median); use the joint axis fit | 3.5 [M] |
| 8 step 4: join on angle, "half a box width" lateral, gap | lateral must be measured between **centres** against a fitted axis, not from each piece's own axis; add a width-ratio test, a near-square waiver, an agglomerative order with a refit check, and optionally the edge rule | 3.5 [M] |
| 8 "Projections": angles preserved in 3857; lengths × cos φ | true to ≤ 0.19° and ≤ 0.67 %; publish lengths from `pyproj.Geod` | 2.2 [M] |
| 12: `merge_angle_deg`, `merge_gap_m` | add `merge_offset_m` and `merge_requires_edge`; `min_length_m` off until E1 so the integration test keeps features | 3.5, 5.2 |

---

## Recommendations for bd-hot

1. **`obb.py`** (numpy only): `canonical`, `corners` (Ultralytics point order), `batch_probiou`, `fast_nms`, `greedy_nms`,
   `joint_direction`, `fit_axis`. Test parity against Ultralytics in a test that is skipped when `ultralytics` is not installed
   (the `test` extra must not pull it into the inference image); the numbers of 1.4 are the acceptance bar.
2. **`decode.py`**: layout check (both layouts), confidence filter, `MAX_CANDIDATES` top-k, canonical form, Fast-NMS (one-to-many
   only), `MAX_DETECTIONS`. Stable sort. Pure model space.
3. **`georef.py`**: window px → mosaic px → 3857 → local metres / EPSG:4326, explicit affine maths; geodesic measurements; no ONNX
   knowledge. *Built without geodesic measurements (D4: none published; no pyproj in the core) and with the edge flag.*
4. **`merge.py`**: edge flag, greedy cross-window ProbIoU NMS at 0.3, agglomerative join with the joint test, STRtree + heap
   (never the naive loop), `MAX_JOIN_BOXES`. *Built: join first, then NMS (3.3 correction); numpy grid and dense candidate test
   instead of an STRtree (3.4).*
5. **`postprocess.py`**: `postprocess_outputs(outputs, params=None, *, bbox=None)` as in 6.1; join before filters; crop by centre
   (half-open); 7-decimal coordinates; returns `confidence` + `length_m`, `width_m`, `bearing_deg`; the pack keeps the declared
   ones and adds `class`. *Built per D4: features carry `class` (1) and `confidence` only.*
6. **Tests (offline, synthetic):** both ONNX layouts and a refused third; YOLO26 angles far outside [-π/4, 3π/4]; `w < h` raw
   boxes; `confidence_threshold = 0` on a full 21,504-row output finishes within a memory bound; the 13 join cases of 3.5 at ±2° as
   regression cases (all must pass except "in line 10 m apart" without the edge rule); a curved chain comes out as more than one box;
   ring CCW and closed; bbox centre rule on a shared edge; empty input → empty FeatureCollection; `params=None`.
7. **Pack:** `predict(session, input_images, params, bbox=None)`; STAC `cube:variables` per D4 (5.4); a test that pack constants
   equal `classification:classes`.

## Open questions

| # | Question | Settled by |
|---|---|---|
| Q1 | The real jitter of the model's pieces (angle, lateral, width) on cut bridges. The join thresholds are set on synthetic ±2° / ±5°; at ±5° twins 15 m apart are over-merged 6 % of the time. | E6 on real windows of long bridges (fine-tuned model) |
| Q2 | `merge_requires_edge`: it fixes consecutive bridges, but a bridge the model itself splits inside one window (no edge) stays split. How often does that happen? | E6: count intra-window splits |
| Q3 | `min_length_m` and any width range | E1 (OSM bridge statistics) |
| Q4 | Score of a joined box: max of members (proposed) or length-weighted mean. Changes the confidence sweep and AP of merged output. | E6: AP / axis-F1 of both |
| Q5 | Drop a narrow box contained in a wider one (sidewalk inside a road bridge, IoS 1.0)? | E6 on real false positives |
| Q6 | Window metadata needed by the edge flag (inner sides, no-data mask): must come from `predict_session`. | **Settled (build):** `WindowMeta` (offset, `valid_w`/`valid_h`, mosaic size, `missing` tiles) is enough; `georef.cut_flags` |
| Q7 | Several mosaics or zooms in one batch request: is a cross-zoom join ever needed? | batch-inference use case; likely no |
| Q8 | YOLO26 one-to-one head (`nms=False`): are duplicates within a window really gone on bridges, and is its accuracy equal? | E8 (ONNX parity) and E4 |
| Q9 | D4: which measurements the pack publishes | user decision |
| Q10 | `confidence_threshold = 0` cost end-to-end (windows × 1,000 candidates, then the join) on the CI runner | first pack build (E9). Local CPU [M] `build_postprocess/timing_conf0.py`, 21,504 random anchors per 1024 px window: 9 windows 0.89 s (decode 0.71 s), 25 windows 4.9 s, 100 windows 19 s (decode 15.5 s) |

## Sources

Local code (read 2026-11-25/26):

- Ultralytics 8.4.202, `HOTOSM/.venv/Lib/site-packages/ultralytics/`: `utils/nms.py`, `utils/metrics.py`, `utils/ops.py`,
  `utils/loss.py`, `nn/modules/head.py`, `models/yolo/obb/{predict,val}.py`, `engine/exporter.py`, `engine/model.py`,
  `cfg/default.yaml`.
- `fAIr-models` (`develop` = `origin/develop` = `cef0147`): `docs/contributing/model.md`, `fair/serve/base.py`, `fair/params.py`,
  `fair/stac/validators.py`, `models/test_integration.py`, `models/deepforest_tree/pipeline.py`, commit `dfb6d90`; branch
  `models/deepforest_unet_tree` (`pipeline.py`, `stac-item.json`).
- Libraries: `spd-hot` `src/spd_hot/{decode,georef,postprocess,params}.py`; `td-hot` `src/td_hot/{postprocess,georef}.py`.

Web sources (read 2026-11-25/26):

- RFC 7946, GeoJSON: §3.1.6 (rings), §11.2 (precision): https://www.rfc-editor.org/rfc/rfc7946
- DOTA devkit merge: https://github.com/CAPTAIN-WHU/DOTA_devkit/blob/master/ResultMerge_multi_process.py
- SAHI `combine.py`: https://github.com/obss/sahi/blob/main/sahi/postprocess/combine.py
- GLH-Bridge / HBD-Net, Li et al.: https://arxiv.org/abs/2312.02481 (HTML version for the pyramid and size bins)
- STAC datacube extension (Variable Object, `unit`): https://github.com/stac-extensions/datacube
- Fast-NMS (YOLACT), Bolya et al. 2019: https://arxiv.org/abs/1904.02689 (cited in `utils/nms.py`)
- ProbIoU, Llerena et al.: https://arxiv.org/abs/2106.06072 (cited in `utils/metrics.py`)
- LSM, Hamid 2016, J. Electron. Imaging 25(6) 061620: https://doi.org/10.1117/1.JEI.25.6.061620; ELSM:
  https://nailahamidpucit.github.io/ELSM/ (read through search abstracts only; the PDF did not parse)

Scratch scripts (research only, not part of the library), all in
`C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\postprocessing\`:
`obb_np.py`, `m1_parity.py`, `m2_georef.py`, `m3_overlap.py`, `m4_join.py`, `m5_fit.py`, `m6_curve_cost.py`, `m7_example.py`,
each with its `.out`. Run with the workspace venv, `python -I`; `m1` needs `YOLO_OFFLINE=1`, `YOLO_AUTOINSTALL=false`.
