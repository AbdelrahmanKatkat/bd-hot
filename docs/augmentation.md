# Training augmentation for bridge OBB detection

Research for `bd-hot` (bridges, oriented boxes, Ultralytics YOLO11-obb / YOLO26-obb fine-tuned from DOTAv1, trained on
mosaic windows at a fixed ground resolution). It builds on `docs/research.md` (sections 7, 9, 12, 14) and does not edit it.
Written 2026-11-25/26. Research only: no training was run.

Tags: **[V]** verified (file:line or URL), **[M]** measured here (script named), **[P]** proposal, **[?]** open (with
what settles it). Ultralytics paths are relative to `HOTOSM/.venv/Lib/site-packages/ultralytics/` (version 8.4.202).
Scripts are in the session scratchpad,
`C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\augmentation\`
(section 3); that folder is temporary, so copy the scripts to `bd-hot/research/` if they are to be kept.

## Summary

1. For OBB, Ultralytics 8.4.202 transforms boxes exactly under rotation, scale and flips, and keeps the angle of boxes cut
   by the border (`preserve_obb`, since **8.4.118**; older versions give a median 12° angle error on cut boxes). [V][M]
2. **Mosaic is what fragments long bridges**: with mosaic on, only 7-15% of bridges spanning 0.9 of the window reach the
   network whole and about a fifth of the labels are stubs; without mosaic, 56-74% stay whole and stubs stay at 0-2%. [M]
3. Ultralytics labels stubs down to about 1% of a bridge, turns stubs shorter than the deck width 90°, and its candidate
   filter works on axis-aligned boxes. Cut bridges must be handled in `bd-hot`'s window writer. [M]
4. Defaults are traps: `close_mosaic = 10` turns mosaic off for any run of 10 epochs or fewer (so `spd-hot` never used it);
   `scale = 0.5` breaks the fixed GSD. Pass every key explicitly. [V]
5. Start E4 at mosaic 0, rotation 180°, both flips, scale 0.1, translate 0.1, HSV defaults; no copy-paste; add down-up
   resampling and JPEG offline for coarse zooms; expose only `training.degrees` and `training.mosaic`. [P]

**Corrections to `research.md` and to the brief.** (a) Mosaic does not cut at its seams (they are image edges) but at the
output crop (2.4). (b) Scale jitter is not needed for zoom or latitude rounding: the GSD is exact by construction; what
varies is sharpness (4.3, 4.4). (c) The training keys in `research.md` 12 should add `close_mosaic` and expose only two
augmentation keys (6.3). (d) The cut-bridge rule of 9.1 should use visible length against deck width, not an area share
(4.7). (e) GLH-Bridge's HBD-Net "shape-sensitive sample re-weighting" is a regression-loss weight, not sampling (4.1).

---

## 1. Scope

| Question | Section |
|---|---|
| What Ultralytics does to OBB labels, in which order, with which filters | 2 |
| What happens to a long, thin synthetic bridge under rotation, scale, translation, mosaic and flips (measured) | 3 |
| Aerial- and bridge-specific augmentation, from the literature | 4 |
| Augmentation and forgetting when the backbone is frozen | 5 |
| Proposed parameters and the `training.*` keys to expose | 6 |
| Ablation plan for E4 | 7 |

---

## 2. How Ultralytics augments OBB labels (code reading) [V]

### 2.1 Order of the training transforms, task `obb`

`YOLODataset.build_transforms` (`data/dataset.py:327-357`) calls `v8_transforms` (`data/augment.py:2835-2916`) when
`augment=True` (training), and only `LetterBox` for validation. The order is:

| # | Transform | Key(s) | Default (`cfg/default.yaml`) | Notes |
|---|---|---|---|---|
| 1 | `Mosaic` (2 x 2) | `mosaic` | 1.0 (line 126) | Disabled when `rect=True` (`dataset.py:337`) |
| 2 | `CopyPaste` (mode `flip`, inserted at index 1) | `copy_paste`, `copy_paste_mode` | 0.0, `flip` (129-130) | Returns at once when `p == 0` |
| 3 | `RandomPerspective` | `degrees`, `translate`, `scale`, `shear`, `perspective` | 0.0, 0.1, 0.5, 0.0, 0.0 (118-122) | **Always in the pipeline**, even when every range is 0; built with `preserve_obb=True` for OBB (`augment.py:2882`) |
| 4 | `MixUp`, `CutMix` | `mixup`, `cutmix` | 0.0, 0.0 (127-128) | |
| 5 | `Albumentations` | `augmentations` (custom list) | Blur, MedianBlur, ToGray, CLAHE at p = 0.01 (`augment.py:2169-2178`) | **No-op unless `albumentations` is installed.** It is not an Ultralytics core dependency (only `ultralytics[extra]`, METADATA line 122) and is not in the HOTOSM venv |
| 6 | `RandomHSV` | `hsv_h`, `hsv_s`, `hsv_v` | 0.015, 0.7, 0.4 (115-117) | Look-up tables on H, S, V; image only |
| 7 | `RandomFlip` vertical, then horizontal | `flipud`, `fliplr` | 0.0, 0.5 (123-124) | |
| 8 | `Format` | — | — | Corners → `xywhr` with `cv2.minAreaRect` (`augment.py:2488`, `utils/ops.py:383`): `w` is the long side, angle in [-π/4, 3π/4) |

Two training-loop settings also change what the network sees:

- **`close_mosaic`** (default 10, `default.yaml:34`): mosaic, copy-paste, mix-up and cut-mix are switched off when
  `epoch >= epochs - close_mosaic` (`engine/trainer.py:509`, `data/dataset.py:389-399`). **With 10 epochs and the default
  `close_mosaic = 10`, mosaic is never used.** This is the case for `spd-hot` (10 epochs, `close_mosaic` not set:
  `spd_hot/train.py:114-131`), so its "Ultralytics' own augmentation" ran without mosaic. (Code reading; not checked in a
  `spd-hot` run log, which would print "Closing dataloader mosaic" at the first epoch.)
- **`multi_scale`** (default 0.0, `default.yaml:40`): resizes the whole batch by a random factor in
  `[1 - multi_scale, 1 + multi_scale]` (`models/yolo/detect/train.py:118-135`). For a fixed-GSD model this is a scale
  jitter on top of `scale`.

### 2.2 How a rotated box travels through the pipeline

1. **Loading.** A label row `cls x1 y1 ... x4 y4` becomes a 4-point segment; the axis-aligned box of the corners is kept as
   `bboxes` (`data/utils.py:459-463`). `update_labels_info` resamples every OBB segment to **100 points** along its
   perimeter, keeping the 4 corners exactly (`dataset.py:421`; `resample_segments` inserts the original vertices,
   `utils/ops.py:482-502`).
2. **Affine.** All 100 points are moved by the 3 x 3 matrix `M = T·S·R·P·C` (`augment.py:1132-1175`, applied in
   `apply_segments`). The new axis-aligned box is the clipped extent of the points (`segment2box`).
3. **Border.** `Instances.clip(..., preserve_obb=True)` (`utils/instance.py:382-441`): for a box that crosses the image
   edge, the visible part is the convex intersection of the box and the image; it is replaced by **the rectangle in the
   box's original orientation that bounds the visible part**. Angle and width are kept; the length becomes the visible
   extent. When the cut is oblique, a small triangle of that rectangle lies outside the image.
4. **Filter.** `box_candidates` (2.3).
5. **Output.** `Format` fits `cv2.minAreaRect` to the 100 points and returns `xywhr`.

**Version.** `preserve_obb` exists from Ultralytics **8.4.118** on: it is absent from `utils/instance.py` at tags
v8.4.0, v8.4.100 and v8.4.117, and present at v8.4.118, v8.4.120, v8.4.124 and v8.4.202 (raw files at
`https://raw.githubusercontent.com/ultralytics/ultralytics/<tag>/ultralytics/utils/instance.py`). Earlier versions clamped
every point into the image and refitted `minAreaRect`, which distorts cut boxes badly (measured in 3.2). The fAIr precedent
pins 8.4.124 (`research.md` section 2), which is new enough.

### 2.3 The candidate filter `box_candidates`

`RandomPerspective.box_candidates` (`augment.py:1413-1454`), called at `augment.py:1256-1258`, keeps an instance only if:

| Test | Threshold | Computed on |
|---|---|---|
| width and height after the transform | `> wh_thr = 2` px | the **axis-aligned** box of the transformed OBB |
| aspect ratio after the transform | `< ar_thr = 100` | the **axis-aligned** box |
| area after / area before (before scaled by `s`) | `> area_thr = 0.01` when segments exist (OBB), 0.10 otherwise | the **axis-aligned** boxes |

Nothing in the filter looks at the oriented box itself. Consequences, measured in section 3:

- A long, thin box that is (nearly) axis-aligned is dropped by the aspect-ratio test even with no augmentation at all,
  because `RandomPerspective` always runs.
- The area test compares axis-aligned areas, so the visible fraction at which a cut bridge is dropped depends on its
  angle: about 1% for a horizontal bridge, up to about 11% for a diagonal one.
- Short stubs (a few percent of a bridge) are kept as labels.

### 2.4 What `Mosaic` does to long objects

`Mosaic` (`augment.py:435-782`) builds a canvas of `2S x 2S` filled with 114. The mosaic centre `(xc, yc)` is drawn
uniformly in `[S/2, 3S/2]` (`border = -S/2`, line 480). Each of the 4 images is placed with one corner on the centre and is
cut only by the canvas edge; labels are clipped at the canvas edge with `preserve_obb` (line 776). `RandomPerspective`
then maps the canvas centre to the output centre and crops `S x S` (at scale 1).

So the seams between the 4 images are the images' own edges: mosaic does not cut a bridge at a seam. It cuts bridges at the
**output crop**: each image contributes only a corner region whose sides are uniform in `[0, S]` (a quarter of its area on
average). Long bridges are therefore cut far more often than short ones (3.4).

### 2.5 DOTA recipe behind the Ultralytics OBB checkpoints

- Ultralytics' DOTA page shows the split with `rates=[0.5, 1.0, 1.5]` ("multiscale") and `gap=500`, and training with
  `model.train(data="DOTAv1.yaml", epochs=100, imgsz=1024)` ([DOTA docs](https://docs.ultralytics.com/datasets/obb/dota-v2/)).
  It does not say these were the settings of the released checkpoints. [V]
- Ultralytics' DOTA tiling (`data/split_dota.py`): windows of 1024 px with a 200 px gap; an object is kept in a window when
  its intersection over its own area is `>= iof_thr = 0.7` (line 156); kept objects are clipped with `preserve_obb`
  (line 221); empty windows are written (`allow_background_images=True`, line 186); multi-scale is the `rates` argument
  (default `(1.0,)`, lines 272-307). [V]
- Objects below the 0.7 IoF are dropped from that window's labels while their pixels stay visible: the "visible but
  unlabelled stub" that `research.md` 9.1 wants to avoid. [V]
- The exact training arguments of `yolo11*-obb.pt` / `yolo26*-obb.pt` are not published in the docs found so far. Each
  checkpoint stores them (`ckpt["train_args"]`, written at `engine/trainer.py:818`). [?] Read them when E3 downloads the checkpoint (no download was made here).

---

## 3. Offline measurements [M]

All runs use Ultralytics 8.4.202 classes directly on synthetic images (uniform background, one bridge drawn in a unique
colour), labels built exactly as `YOLODataset` builds them for OBB (`aug_common.py`). No weights, no datasets, no
training. `YOLO_OFFLINE=1`, `YOLO_AUTOINSTALL=false`.

| Script | What it does |
|---|---|
| `aug_common.py` | Label construction (`segments2boxes`, 100-point resampling), drawing, geometry helpers, a minimal dataset object for `Mosaic` |
| `exp1_single_transforms.py` → `exp1_out.tsv` | `RandomPerspective` with fixed rotation / scale / translation (`preserve_obb=True`), `RandomFlip`; one 1024 px window |
| `exp1b_old_clip.py` → `exp1b_out.tsv` | Cut box: `preserve_obb` clip (8.4.118+) against point clamping (before 8.4.118) |
| `exp2_mosaic_montecarlo.py` → `exp2_out.tsv` | The real `v8_transforms` (mosaic + affine) on 120 synthetic 640 px windows; 300 draws per cell; mosaic layout and matrix recorded, so the true visible part of every source bridge is known |

### 3.1 Rotation, scale, flips: exact (`exp1`)

A 600 x 20 px bridge at 10° in the centre of a 1024 px window:

| Transform | Kept | Label length / width | Angle error | Label vs pixels |
|---|---|---|---|---|
| rotation 15°, 30°, 45°, 60°, 90°, 135°, 180° | all | 600 / 20 (exact) | 0.0° | pixel `minAreaRect` within 0.05° |
| scale 0.5, 0.75, 0.9, 1.1, 1.25, 1.5 | all | 600·s / 20·s (exact) | 0.0° | within 0.02° |
| horizontal flip, vertical flip (bridge at 10°, 60°, 120°) | all | 600 / 20 | 0.0° (angle → 180° − angle) | within 0.02° |

**`degrees` is safe for OBB labels** in 8.4.202: geometry and angle are exact. The only cost of rotating a square window is
that its corners leave the frame (filled with 114) and bridges near the corners are cut (3.4).

### 3.2 Bridges cut at the border (`exp1`, `exp1b`)

Horizontal 600 x 20 px bridge pushed out of the right edge (`exp1`, case D):

| Visible fraction | 0.9 | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.012 | 0.008 |
|---|---|---|---|---|---|---|---|---|
| Label kept | yes | yes | yes | yes | yes | yes | yes | **no** |
| Label (long x short side, px) | 540 x 20 | 300 x 20 | 120 x 20 | 60 x 20 | 30 x 20 | 20 x 12 | 20 x 7.2 | — |
| Label axis | along | along | along | along | along | **across (90° off)** | **across** | — |

- Stubs down to about 1% of the bridge keep a label.
- When the visible stub is shorter than the deck is wide, `minAreaRect`'s "w is the long side" rule turns the label 90°:
  the model is taught a "bridge" lying across the road.

The same cut on a 45° bridge (case D2): angle and width exact, length = visible extent; IoU between the label and the
truly visible polygon 0.98 (74% visible), 0.96 (38%), 0.93 (21%), 0.87 (11%). The loss is the overhang triangle of 2.2.

**Before 8.4.118** (`exp1b`, 36 cases: angles 10-70°, widths 8-40 px, 20/50/80% visible):

| Rule | Angle error | Width of label (true 8-40 px) | IoU with visible part |
|---|---|---|---|
| `preserve_obb` (8.4.118+) | 0.0° in all 36 cases | exact | 0.69-1.00 (median 0.97) |
| point clamping (< 8.4.118) | 2-41° (median 12°) | 27-125 px (median 68) | 0.03-0.67 (median 0.16) |

**`bd-hot` must pin Ultralytics >= 8.4.118** for training. [M]

### 3.3 The candidate filter on bridge-like boxes (`exp1`, cases E and F)

No augmentation at all (identity affine), 600 px long boxes:

| Width (px) | Angle 0° | 0.5° | 2° | 10° | 45° |
|---|---|---|---|---|---|
| 1.5, 2.0, 2.5, 4.0, 5.0, 5.9 | **dropped** | kept | kept | kept | kept |
| 6.1, 8.0 | kept | kept | kept | kept | kept |

- Exactly axis-aligned boxes with `length / width >= 100` are dropped (and those under 2 px wide). A 0.5° tilt is
  enough to pass, because the test uses the axis-aligned box.
- Case F: a 600 x 4 px bridge at 45°, rotated by 45° (so it ends horizontal), is dropped whether cut or not.
- **Risk for bd-hot: small.** It needs a deck narrower than 1% of its length and within a fraction of a degree of an image
  axis. At 0.3 m/px a 1.2 m footbridge is 4 px wide and would need to be longer than 120 m. Labels made from OSM ways are
  rarely exactly axis-aligned, and random rotation makes exact alignment improbable. [M] Check the share of such labels in
  E1/E4 data with the same test.

### 3.4 Mosaic, translation and rotation on whole training samples (`exp2`)

120 synthetic windows (S = 640 px), each with one bridge 12 px wide at a random angle and position, fully inside. Bridge
length L as a fraction of S. 300 training samples per cell from the real `v8_transforms`; HSV and flips off (they do not
change geometry, 3.1). "Whole" = at least 98% of the bridge visible; "stub" = less than 25% visible.

| Configuration (mosaic, degrees, translate, scale) | L/S | Bridges per sample | Whole | Stub | Stubs among labels | Visible >= 5% but unlabelled | Samples with no bridge | Label IoU, p10 |
|---|---|---|---|---|---|---|---|---|
| **Ultralytics default** (1.0, 0, 0.1, 0.5) | 0.1 | 1.42 | 81% | 5% | 4% | 0% | 20% | 0.92 |
| | 0.3 | 1.64 | 59% | 11% | 8% | 0% | 14% | 0.90 |
| | 0.6 | 2.05 | 32% | 18% | 13% | 1.2% | 5% | 0.93 |
| | 0.9 | 2.33 | **15%** | 22% | 18% | 1.0% | 2% | 0.92 |
| `spd-hot` as it ran (0, 0, 0, 0) | all | 1.00 | 100% | 0% | 0% | 0% | 0% | 1.00 |
| (1.0, 180, 0.1, 0.1) | 0.1 | 1.14 | 77% | 8% | 8% | 0% | 19% | 0.80 |
| | 0.3 | 1.42 | 49% | 15% | 12% | 0.5% | 8% | 0.89 |
| | 0.6 | 1.82 | 24% | 23% | 17% | 0.9% | 2% | 0.91 |
| | 0.9 | 2.22 | **7%** | 30% | 24% | 1.5% | 1% | 0.92 |
| (0.5, 180, 0.1, 0.1) | 0.1 | 1.07 | 84% | 5% | 4% | 0% | 10% | 0.94 |
| | 0.3 | 1.19 | 65% | 9% | 7% | 0% | 4% | 0.90 |
| | 0.6 | 1.36 | 45% | 15% | 11% | 1.0% | 1% | 0.94 |
| | 0.9 | 1.56 | 26% | 22% | 17% | 0.9% | 0% | 0.93 |
| (0, 180, 0.1, 0.1) | 0.1 | 0.95 | 91% | 1% | 1% | 0% | 5% | 1.00 |
| | 0.3 | 1.00 | 86% | 1% | 1% | 0% | 0.3% | 0.99 |
| | 0.6 | 1.00 | 80% | 0% | 0% | 0% | 0% | 0.99 |
| | 0.9 | 1.00 | 56% | 0% | 0% | 0% | 0% | 0.99 |
| (0, 180, 0, 0.1) | 0.1 | 0.97 | 89% | 2% | 1% | 0% | 3% | 0.99 |
| | 0.3 | 1.00 | 85% | 0% | 0% | 0% | 0% | 0.99 |
| | 0.6 | 1.00 | 81% | 0% | 0% | 0% | 0% | 0.99 |
| | 0.9 | 1.00 | 62% | 0% | 0% | 0% | 0% | 0.99 |
| (0, 0, 0.1, 0.1) | 0.1 | 0.99 | 89% | 2% | 2% | 0% | 1% | 0.98 |
| | 0.3 | 1.00 | 88% | 0% | 0% | 0% | 0% | 0.99 |
| | 0.6 | 1.00 | 84% | 0% | 0% | 0% | 0% | 0.99 |
| | 0.9 | 1.00 | 74% | 0% | 0% | 0% | 0% | 0.99 |

Other columns of `exp2_out.tsv`: kept labels have median IoU 0.99-1.00 with the truly visible part and a median length
ratio of 1.00; the only angle errors are the 90° axis flips of stubs shorter than the deck width (1-10 per cell with
mosaic, at L/S 0.1-0.6; once without mosaic, a short bridge cut at a rotated corner); scales drawn were 0.50-1.49 for
`scale = 0.5` and 0.90-1.10 for `scale = 0.1`; the pixel count of each visible bridge agreed with the computed visible
area (median ratio 0.97-0.98; 1.09 without any warp, from the rasterised edge).

What the table says:

1. **Mosaic is what cuts long bridges.** With mosaic on, only 7-15% of bridges spanning 0.9 S reach the network whole, and
   18-24% of their labels are stubs under 25% of the bridge. Without mosaic, stubs are 0-2% of labels (short bridges only,
   cut by translation or a rotated corner), and 56-74% of 0.9 S bridges stay whole.
2. **Mosaic adds bridges per sample** (1.4-2.3 against 1.0), mostly as fragments. In this synthetic set, where every window
   holds a bridge, it also raised the share of samples with no bridge for short bridges (20% against 1-5%), because each
   sample shows only a corner of each window. With real data, where most windows are empty, it mixes empty and positive
   windows instead. For bridges the price is fragmented labels, the problem GLH-Bridge names (`research.md` 7.1).
3. **Rotation by any angle (`degrees = 180`) cuts long bridges at the rotated window's corners** (whole 0.9 S bridges: 56%
   with `degrees = 180` against 74% without, both without mosaic), but creates no stubs at this length.
4. **Unlabelled visible fragments** (label dropped by the axis-aligned area test of 2.3 while 5% or more of the bridge is
   visible) occur only with mosaic, in about 1% of long bridges. A debug run of `exp2` (`DEBUG_UNL=1`, 150 draws, printed
   only) showed these cases had 5-11% of the bridge visible (23-106 px of axis).
5. **`scale = 0.5` (the default) changes the apparent ground resolution by up to ±50%**, against a GSD that `bd-hot` fixes
   by design (`research.md` 7).

---

## 4. Bridge- and aerial-specific augmentation

### 4.1 What the bridge and oriented-detection literature used [V]

| Source | Augmentation | Result |
|---|---|---|
| **GLH-Bridge** baselines and HBD-Net (TPAMI 2024, section V-A2) | "random flipping was used as the only data augmentation technique"; 1024 x 1024 crops, 200 px overlap | Best OBB AP50 71.69 (HBD-Net; `research.md` 5.2) |
| **MMRotate 1.x "RR"** (`configs/rotated_rtmdet/_base_/dota_rr_ms.py`) | `RandomFlip(prob=0.75, direction=[horizontal, vertical, diagonal])`, `RandomRotate(prob=0.5, angle_range=180, rect_obj_labels=[9, 11])`, resize to 1024, pad 114 | Classes 9 and 11 (storage tank, roundabout) are only rotated by multiples of 90° |
| **MMRotate "MS"** (`tools/data/dota/split/split_configs/ms_trainval.json`) | the DOTA images rescaled by 0.5, 1.0 and 1.5, then cut into 1024 px patches with a 500 px gap, `iof_thr = 0.7` | RTMDet-R mAP50, RR → MS+RR: tiny 75.36 → 79.82, s 76.93 → 79.98, m 78.24 → 80.26, l 78.85 → 80.54 (README) |
| **Ultralytics DOTA docs** | `split_trainval(..., rates=[0.5, 1.0, 1.5], gap=500)` labelled "multiscale"; `train(data="DOTAv1.yaml", epochs=100, imgsz=1024)` | Training arguments of the released checkpoints not stated |
| **DOTA-C** (He et al., arXiv 2308.15378, Table VII) | RandomRotate and Mosaic tested for robustness to 19 corruptions | RandomRotate: RoI Transformer rPC 52.46 → 53.96%, but Rotated RetinaNet mPC 37.34 → 36.48. Mosaic: rPC 52.46 → 52.56%, mPC 39.92 → 39.08. The authors: the effectiveness "is not guaranteed and may vary" |

- **Correction to the brief.** GLH-Bridge's HBD-Net "shape-sensitive sample re-weighting" (SSRW, section IV-C, Eqs. 3-5) is
  **not** data sampling and not an augmentation. It re-weights the **regression loss** of positive samples:
  `Q_w = ln(r_w + 1) + 1`, `Q_h = ln(r_h + 1) + 1`, `w_reg = μ · Q_w · Q_h · r`, with `r` the normalised aspect ratio of the
  ground-truth boxes in the mini-batch and `r_w`, `r_h` the relative centre offsets along width and height; `μ` is not given.
  Gain: +1.37 AP on large and +3.30 AP on huge bridges for the bottom-layer detector (Table IV); OBB task only. [V] Using it
  would mean changing Ultralytics' loss, outside this topic. Ultralytics already weights its angle term by aspect ratio
  (`research.md` 6.4).
- GLH-Bridge size bins, by the longer side: (0, 50], (50, 200], (200, 800], (800, 16384] px. HBD-Net OBB AP 33.38 / 38.93 /
  33.47 / 20.61; Oriented R-CNN 32.83 / 37.74 / 29.30 / 5.68 (Table II). [V] The longest bridges are the weakest bin; they
  are exactly the ones mosaic fragments (3.4).

### 4.2 Orientation: rotation and flips

- Aerial and drone images have no "up", so every orientation and its mirror image are plausible. [P]
- **Flips** are exact and lossless (3.1). Use `flipud = 0.5` and `fliplr = 0.5`. [P]
- **Rotation** (`degrees`) is exact for OBB labels from 8.4.118 on (3.1). Its costs, measured in 3.4: the rotated square
  window loses its corners (filled with 114), so long bridges near a corner are cut (whole 0.9 S bridges: 56% with
  `degrees = 180`, 74% without), and every sample is interpolated once more. Ultralytics draws the angle uniformly in
  `±degrees` (`augment.py:1155`) and has no "multiples of 90° only" option, which would be lossless. [V]
- Bridges in OSM-derived labels already come at all angles, and DOTA, the pretraining set, is aerial too, so rotation adds
  less here than for street imagery. Whether `degrees = 180` beats flips alone is for E4 to measure. [?] E4
- Rotation also turns shadows to directions the sun never produces at that place. Mixed sun angles exist anyway across OAM
  scenes, so this is not considered a problem. [P]

### 4.3 Scale: the ground resolution is fixed by design

- `bd-hot` resamples every window to `model_gsd_m` from each tile's zoom and latitude (`research.md` 7.2). Metres per pixel
  are therefore right by construction, in training and in serving. Inside one mosaic the scale barely changes: the relative
  change of 1/cos(φ) over a north-south extent d is about tan(φ)·d/R, which is 3·10⁻⁴ for 2 km at 45° (arithmetic). [P]
- The brief's reason for scale jitter ("zoom/latitude rounding and GSD errors") is therefore weak: rounding does not occur
  if the resampling factor is computed per tile. What varies in deployment is **sharpness** (4.4), plus the natural spread of
  bridge widths and lengths, which the data already contains. [P]
- Keep `scale` small (0.0-0.1, i.e. s in [0.9, 1.1] at most) as a mild regulariser. Ultralytics' default `scale = 0.5`
  (s in [0.5, 1.5], measured 0.50-1.49 in 3.4) contradicts the fixed-GSD design. `multi_scale` stays 0. [P]
- DOTA "MS" training (4.1) answers DOTA's 0.1-4.5 m GSD range. The bridge AP gains with multi-scale in `research.md` 5.2
  come with DOTA's mixed-GSD test set and do not carry over to a fixed-GSD pipeline. [P]

### 4.4 Resolution degradation (sharpness)

- Detection degrades fast with coarser imagery: mAP 0.53 at 30 cm against 0.11 at 4.8 m on satellite imagery, and
  super-resolving 30 cm to 15 cm gave +13-36% mAP (Shermeyer and Van Etten, arXiv 1812.04098, abstract). [V]
- In fAIr, serving accepts zooms 14-22 (`research.md` 2), and the CI smoke test runs at zoom 18 (about 0.53 m/px at Banepa).
  If `model_gsd_m` is 0.3 m, a zoom-18 request is **upsampled by about 1.8**, and a drone scene served at zoom 20-22 is
  downsampled. Coarse satellite scenes in OAM served at a fine zoom are upsampled too. The model will see blurry,
  upsampled windows at the right scale. [P]
- Proposal: a **down-up resampling** augmentation, factor k drawn in [1, k_max] (k_max = coarsest native GSD to support /
  `model_gsd_m`, for example 0.6 / 0.3 = 2), on a share p of the training windows (`INTER_AREA` down, `INTER_LINEAR` up, as
  serving would upsample). Values come from E4 round 3, judged on a validation set served at zoom 18. [P] [?] E4
- Ultralytics has no such transform. Albumentations' `Downscale` would need the dependency (4.6). It can be done in
  `bd-hot`'s window writer with cv2 only. [V on the absence, P on the design]

### 4.5 Radiometric variety of OAM imagery

- OAM mixes drones and satellites, seasons, haze, exposure, and whatever compression the source tile server applies
  (serving takes any `{z}/{x}/{y}` TMS URL, `fair/serve/tests/test_base.py:17`; the format per scene is not known here). [?]
- **What Ultralytics does by default:** `RandomHSV` only (hue ±0.015·180 = ±2.7 OpenCV units, about ±5°; saturation x[0.3,
  1.7]; value x[0.6, 1.4]; `augment.py:1520-1530`). The Albumentations defaults (blur, median blur, grey, CLAHE at p = 0.01)
  are silently skipped when `albumentations` is not installed (2.1). [V]
- **What hurts oriented detectors most** (DOTA-C, RoI Transformer, rPC by category): noise 28.55%, blur 50.24%, weather
  61.95%, digital (contrast, elastic, pixelate, JPEG, saturate) 64.35%; per corruption AP50: zoom blur 14.7, impulse noise
  17.8, Gaussian noise 19.8, JPEG 51.5, fog 49.2, brightness 63.5 (clean 76.1). [V] Blur and noise are the gaps; brightness
  is already well handled. Drone imagery adds motion and defocus blur. [P]
- Proposal for E4 round 3 (on top of HSV): Gaussian or motion blur, JPEG quality 40-95, gamma/contrast, and a haze blend
  (alpha-blend towards a light grey). Probabilities 0.1-0.3 each; judged on a **cross-scene** test (other OAM scenes and
  sensors), not only on the training scenes' validation blocks. [P] [?] E4
- Hue: keep small. A large hue shift turns rivers and vegetation unnatural colours, and water colour is part of what makes
  a bridge. [P]

### 4.6 How to add augmentations Ultralytics lacks

| Option | How | For | Against |
|---|---|---|---|
| a. Albumentations | add to the `train` extra; pass `augmentations=[...]` to `train()` (`engine/trainer.py:144-152`, `cfg/__init__.py:672-674`) | Online, every epoch different; ready-made blur, JPEG, fog, downscale | **Albumentations 2.0.8 (MIT) requires `opencv-python-headless`** (PyPI metadata) while Ultralytics requires `opencv-python`: two packages for one `cv2` module in the training image. Not tested. [?] Spatial transforms clip OBB segments axis-wise (`augment.py:2306-2309`), so only pixel-level ones are safe |
| b. Offline in `bd-hot`'s window writer | write degraded copies of a share of the windows (cv2, numpy) | No new dependency; deterministic; unit-testable; also serves the cut-bridge and bridge-centred policies (4.7) | Fixed for the run; more disk |
| c. Custom trainer | `model.train(trainer=MyOBBTrainer)` (`engine/model.py:810-891`) whose dataset's `build_transforms` inserts `bd-hot` transforms before `Format`; survives `close_mosaic`, which calls `build_transforms` again (`data/dataset.py:389-399`) | Online, no dependency | Couples `bd-hot` to Ultralytics internals, which change between releases |

Recommendation: **b** for down-up resampling and JPEG (they model the serving pipeline and are easy to test), HSV online as
now. Revisit **a** only if E4 shows that online blur or haze help, and only after an install test in the training image. [P]

### 4.7 Bridges cut at window edges

Facts:

- Ultralytics keeps stubs down to about 1% of a bridge as labels, turns the label 90° when the visible stub is shorter than
  the deck is wide, and drops cut diagonal bridges at up to about 11% visible while their pixels stay (3.2-3.4). [M]
- Ultralytics' own DOTA tiler drops objects below 0.7 IoF and leaves their pixels visible (2.5). [V]
- At inference, windows overlap and `postprocess` merges fragments (`research.md` 8), so the model should also detect a
  bridge that a window edge cuts, as long as enough of it is visible. [P]

Proposal for the window writer (`research.md` 9.1 refined):

1. Clip the box to the window; keep the label if its visible length is at least `max(2 x deck width, min_cut_length_px)`;
   the factor 2 keeps the label's long side on the bridge axis. [P]
2. Otherwise paint the stub's pixels with 114, so no bridge stays visible without a label. [P]
3. E4 compares this with "keep every clipped part" and with Ultralytics' 0.7 IoF rule; `min_cut_length_px` from E4. [?] E4
4. Add **bridge-centred windows**: for each bridge longer than about a third of the window, one extra window centred on it
   at a random offset, so long bridges are seen whole. Tiling alone shows a long bridge whole only when it happens to fit, and
   mosaic almost never does (7-15% whole at 0.9 S, 3.4). [P]
5. During training, keep mosaic low and `translate <= 0.1`: without mosaic, stubs were 0-2% of labels, against 4-24% with
   mosaic (3.4). [M]

### 4.8 Copy-paste

- Ultralytics `CopyPaste` (mode `flip`) pastes a horizontally mirrored copy of each of the image's own objects that does
  not overlap an existing one (IoA < 0.3), using the OBB rectangle as the mask (`augment.py:2022-2054`). The mirror position of
  a bridge is usually not on water, and the pasted rectangle carries its own river banks. [V]
- Literature: randomly pasting objects "hurts the performance, unless the object is placed in the right context"
  (Dvornik et al., arXiv 1809.02492); random pasting is "good enough" on COCO and LVIS, with masks (Ghiasi et al., arXiv
  2012.07177). [V]
- A bridge is defined by its context (water or a valley below, a road continuing on both ends). Random pasting would teach
  "a deck anywhere", the false positive this model must avoid. Keep `copy_paste = 0`, `mixup = 0`, `cutmix = 0`. A
  context-aware paste (a bridge onto another road-over-river crossing, aligned with the road) is research for later. [P]

### 4.9 Empty windows and hard negatives

- Ultralytics has no per-image sampling weights; `cls_pw` re-weights classes in the loss and does nothing for one class
  (`models/yolo/detect/train.py:155-167`). [V] Sampling must therefore be decided when `bd-hot` writes the window folder.
- Ultralytics recommends "about 0-10% background images to help reduce FPs" (COCO: 1%). [V]
  ([tips](https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/))
- Bridges are rare in any served area, so precision matters more than in COCO-like data, and the confusers are specific:
  culverts (`tunnel=culvert`), fords (`ford=yes`), dams and weirs (`waterway=dam|weir`), piers (`man_made=pier`), roads along
  rivers, overpass shadows (`research.md` 4.2). [P]
- Proposal: hard negatives = windows around these OSM features inside the training AOIs, plus random empty windows. E4
  compares an empty share of 10%, 25% and 50% of the windows, half of the empties hard negatives. [P] [?] E4
- Mosaic also changes the effective ratio, because each sample shows corners of four windows: in the synthetic set (every
  window holds a bridge) it raised samples without a bridge from 1-5% to 20% for short bridges (3.4); with mostly empty
  real windows it would lower that share. [M] for the synthetic case, [P] for real data
- **Validate at the natural ratio:** the validation set is every window of the validation blocks, not a curated mix, or
  precision is overstated. [P]

## 5. Fine-tuning, frozen backbone and forgetting

### 5.1 What the sibling libraries learned [V]

| Library | Setting | Result |
|---|---|---|
| `td-hot` (tree detector, NEON source domain) | all weights trainable | kept 32% (Adam, 100 steps) and 66% (SGD) of the source-domain F1 |
| | encoder frozen | kept 96% of the source F1; target F1 0.131 → 0.353 (unfrozen: 0.480) |
| | only the last stage (`layer4`) trainable | matched the full fine-tune on the target, kept about 82% of the source skill |
| `spd-hot` (YOLO11 pools) | first 10 layers frozen, AdamW 0.01, 10 epochs, `flipud = 0.5`, `scale = 0`, `translate = 0` | Mozilla's recipe plus the freeze; mosaic silently off because `close_mosaic = 10 >= epochs` (2.1) |

Sources: `.claude/skills/finetune-workflow/SKILL.md` section 2; `HOTOSM_helper_libraries_summary_and_lessons.md`
sections 1 and 3; `spd_hot/params.py:56-85`, `spd_hot/train.py:114-131`.

### 5.2 How Ultralytics freezes [V]

- `freeze = N` sets `requires_grad = False` on layers `model.0.` to `model.(N-1).` (and always on `.dfl`)
  (`engine/trainer.py:392-401`).
- The BatchNorm layers of frozen modules are put back in `eval()` at every epoch (`engine/trainer.py:767-773`), so their
  running statistics do not move. **Colour and blur augmentation therefore cannot shift the frozen backbone's
  normalisation**; only the trainable neck and head adapt to them.

### 5.3 What this means for augmentation [P]

- With a frozen backbone, augmentation only teaches the neck and head to be invariant to what the frozen features already
  encode. Transforms that keep the input inside the source domain are cheap: rotation and flips (DOTA is aerial, objects at
  every angle), mild HSV. They should not cost source skill.
- Transforms that move the input away from both domains (mosaic seams and 114 borders, heavy blur, strong hue shifts) ask
  the small trainable part to absorb more in few epochs. With about 10 epochs and a frozen backbone, expect under-fitting rather
  than forgetting from them. To be measured, not assumed.
- Rotation-invariant behaviour cannot be "added" to a frozen backbone; if the DOTA backbone was trained without rotation
  (unknown, 2.5), `degrees = 180` may help less than in from-scratch training. E4 measures it with the backbone frozen.
- Linear probing before fine-tuning (LP-FT) limits the distortion of pretrained features: on 10 distribution-shift datasets,
  fine-tuning was about 2% better in distribution but about 7% worse out of distribution than linear probing, and LP-FT
  beat fine-tuning by about 1% and 10% (Kumar et al., arXiv 2202.10054, abstract). [V] This supports the default: frozen
  backbone first; a second stage with the last backbone stage unfrozen at a lower learning rate only if E4 shows the
  target gain is worth the measured forgetting.

### 5.4 Forgetting check for augmentation arms [P]

- Run E5 (DOTA validation bridges, class 8, `research.md` 14) for the base checkpoint and for the best two or three E4
  arms, each at its own best confidence (finetune-workflow skill, section 2). Report AP50 and axis F1 on DOTA bridges
  next to the target scores.
- Arms are compared at the same freeze policy, so a difference in retention comes from the augmentation.
- The acceptable loss of source skill is a user decision, not a number to invent. [?] (new decision, see Open questions)

## 6. Proposed augmentation parameters [P]

All values are proposals. "E4" means the default is set by the ablation (section 7), not chosen here. The library passes
**every** key explicitly to `YOLO.train()`, so a change of Ultralytics' defaults cannot change `bd-hot` silently.

### 6.1 Ultralytics keys

| Key | Type | Proposed default | Safe range | Why |
|---|---|---|---|---|
| `degrees` | float | **E4** (0 or 180; start at 180) | 0-180 | Aerial images have no up; exact for OBB (3.1); cuts long bridges at rotated corners (3.4) |
| `flipud` | float | 0.5 | 0-0.5 | Exact and lossless (3.1) |
| `fliplr` | float | 0.5 | 0-0.5 | Exact and lossless (3.1) |
| `scale` | float | **E4** (0.0 or 0.1) | 0-0.1 | GSD fixed by design (4.3); Ultralytics' 0.5 means ±50% |
| `translate` | float | 0.1 | 0-0.1 | Without mosaic, stubs stayed at 0-2% of labels (3.4) |
| `mosaic` | float | **E4** (0, 0.5, 1.0; start at 0) | 0-1 | Fragments long bridges: 7-15% whole at 0.9 S with mosaic 1 (3.4); more bridges per sample |
| `close_mosaic` | int | 0 when `mosaic` is 0; otherwise set explicitly, below `epochs` | 0 to `epochs - 1` | The default 10 turns mosaic off for the whole run when `epochs <= 10` (2.1) |
| `hsv_h`, `hsv_s`, `hsv_v` | float | 0.015, 0.7, 0.4 (Ultralytics) | h ≤ 0.03; s ≤ 0.7; v ≤ 0.5 | Colour and exposure variety; hue small (4.5) |
| `shear`, `perspective` | float | 0.0 | 0 | Orthophotos; a sheared rectangle is no longer a rectangle and `minAreaRect` refits it larger |
| `copy_paste`, `mixup`, `cutmix` | float | 0.0 | 0 | Context matters for bridges (4.8) |
| `multi_scale` | float | 0.0 | 0 | Fixed GSD (4.3) |
| `bgr` | float | 0.0 | 0 | RGB contract |
| `rect` | bool | False | False | `rect=True` silently disables mosaic, mix-up and cut-mix (`data/dataset.py:337-339`) |

### 6.2 `bd-hot` dataset-writer keys (window folder, before Ultralytics)

| Key | Type | Proposed default | Safe range | Why |
|---|---|---|---|---|
| `cut_policy` | str | **E4** (`clip_or_grey` proposed) | `clip_or_grey`, `clip_all`, `iof` | 4.7 |
| `min_cut_length_px` | int | **E4** | ≥ 2 x deck width, in px at `model_gsd_m` | Keeps the label axis on the bridge (3.2) |
| `bridge_centred_windows` | bool | **E4** (true proposed) | — | Whole examples of long bridges (4.7) |
| `empty_ratio` | float | **E4** (0.10, 0.25, 0.50) | 0-0.5 | False positives against recall (4.9) |
| `hard_negative_share` | float | 0.5 of the empties | 0-1 | Culverts, fords, dams, piers (4.9) |
| `degrade_p`, `degrade_max_factor` | float | **E4 round 3** | p 0-0.5; factor 1-3 | Upsampled coarse imagery (4.4) |
| `jpeg_p`, `jpeg_quality_min` | float, int | **E4 round 3** | p 0-0.3; quality 40-95 | Compression of source tiles (4.5) |

### 6.3 Which keys fAIr users see (`training.*`)

Keep the STAC small: the compulsory keys (`epochs`, `batch_size`, `learning_rate`, `val_ratio`, `split_seed`), plus
`freeze_encoder` (`research.md` 12), plus **two** augmentation keys:

| STAC key | Why a user might change it |
|---|---|
| `training.degrees` | Turn rotation off for a scene with a strong layout (for example a grid city) or on for drone imagery |
| `training.mosaic` | More bridges per sample when a dataset has few, mostly short bridges; off when bridges are long |

Everything else stays a library default in `TrainParams` (parseable, tested, documented in the README), but is not declared
in the pack's STAC, so the rule "every declared key is read, every read key is declared" holds for the pack. `spd-hot`
exposes `flipud`, `scale`, `translate` instead (`spd_hot/params.py:204-206`); for bridges flips are always on and scale is
fixed by design, so they are not worth a user-facing key. [P]

### 6.4 Built in `bd-hot` (2026-11-26)

- `TrainParams` (`src/bd_hot/params.py`) holds arm A3 as its defaults: `degrees` 180, `mosaic` 0, `close_mosaic` 0, flips
  0.5 / 0.5, `scale` 0.1, `translate` 0.1, HSV 0.015 / 0.7 / 0.4, all PROVISIONAL until E4. `bd_hot.train` passes every
  key of 6.1 to `YOLO.train`: the user keys from `TrainParams`, the fixed zeros (`shear`, `perspective`, `copy_paste`,
  `mixup`, `cutmix`, `multi_scale`, `bgr`) and `rect=False` from `INTERNAL_TRAIN_ARGS` (`tests/test_train.py`).
- The parser refuses `close_mosaic >= epochs` when `mosaic > 0` (the trap of 2.1); with `mosaic` 0 it is ignored.
- `plots=False` does not stop the Arial.ttf download: `check_det_dataset` calls `check_font` on every training run
  (`data/utils.py:827`) [V]. `bd_hot.train` switches that call off for the duration of the run.
- Not built: the `RandomPerspective` downgrade test of recommendation 1 (the `train` extra pins `ultralytics>=8.4.118`).

## 7. Ablation plan (augmentation part of E4) [P]

### 7.1 Fixed for every arm

- Model and size (the E4 YOLO11s / YOLO26s decision is made first, with arm A3 below), freeze policy (frozen backbone),
  `model_gsd_m`, window size `S`, optimiser, learning rate, epochs, batch, seed list.
- Data: the E4 training windows; spatial block split (`research.md` 9.1). Three evaluation sets:
  1. **val**: every window of the validation blocks (natural ratio of empty windows);
  2. **cross-scene test**: OAM scenes, sensors or regions never used in training, untouched until the final comparison;
  3. **coarse val**: the val area served at zoom 18 and resampled to `model_gsd_m` (upsampled), for round 3.
- Before any arm: a short pilot (finetune-workflow skill, section 1) to measure step time and GPU memory; the full grid is a
  long job, so its cost is stated and approved first (D8).
- Every run logs the effective augmentation, and the run is rejected if it does not match the arm: Ultralytics prints the
  `albumentations:` line when that package is active and "Closing dataloader mosaic" when mosaic stops.

### 7.2 Metrics (`research.md` 10)

| Metric | Where | Note |
|---|---|---|
| Axis-matched precision, recall, F1 | val, cross-scene test | **Main criterion**, at each arm's best confidence (sweep) |
| Axis line F1 | same | Credits length, so it shows whether long bridges are found whole |
| Recall per length bin (< 20 m, 20-80 m, 80-300 m, > 300 m) | same | Mosaic and cut policy act mostly on the long bins |
| mAP50 (ProbIoU, Ultralytics-comparable) and AP50 (polygon IoU) | val | For comparison with the literature only |
| False positives per km² | negative AOIs (no bridges) | Empty ratio and hard negatives |
| Source skill: DOTA validation bridges AP50 and axis F1 | E5 | Forgetting, for the best arms (5.4) |

At least two seeds per arm in the final comparison; a difference smaller than the spread between seeds counts as none.

### 7.3 Arms

**Round 1, geometry** (Ultralytics keys only; data policy fixed at `clip_or_grey`, no bridge-centred windows, empty ratio
0.25):

| Arm | mosaic | close_mosaic | degrees | flipud / fliplr | scale | translate | Question |
|---|---|---|---|---|---|---|---|
| A0 | 1.0 | 2 | 0 | 0 / 0.5 | 0.5 | 0.1 | Ultralytics defaults (with mosaic really on) |
| A1 | 0 | 0 | 0 | 0.5 / 0.5 | 0 | 0 | `spd-hot` as it ran |
| A2 | 0 | 0 | 180 | 0.5 / 0.5 | 0 | 0 | Does free rotation help? |
| A3 | 0 | 0 | 180 | 0.5 / 0.5 | 0.1 | 0.1 | Proposed start |
| A4 | 0.5 | 2 | 180 | 0.5 / 0.5 | 0.1 | 0.1 | Some mosaic |
| A5 | 1.0 | 2 | 180 | 0.5 / 0.5 | 0.1 | 0.1 | Full mosaic |

`close_mosaic = 2` is a placeholder so that mosaic is on for most of a short run; the epoch count comes from the pilot.

**Round 2, data policy** (on the best round-1 arm):

| Arm | Change | Question |
|---|---|---|
| B1 | `cut_policy`: `clip_or_grey` vs `clip_all` vs `iof` (0.7) | Do greyed stubs beat labelled stubs or unlabelled stubs? |
| B2 | `min_cut_length_px`: 1, 2, 4 x the typical deck width | Where to draw the line |
| B3 | `bridge_centred_windows` off / on | Recall of bridges > 80 m |
| B4 | `empty_ratio` 0.10 / 0.25 / 0.50 (half hard negatives) | Precision against recall; FP per km² |

**Round 3, radiometry and resolution** (on the best round-2 arm; judged on the cross-scene test and on coarse val):

| Arm | Change |
|---|---|
| C1 | HSV off (all gains 0) vs default: does colour jitter matter? |
| C2 | + down-up resampling, `degrade_p` 0.3, `degrade_max_factor` 2 |
| C3 | + JPEG (p 0.2, quality 40-95) |
| C4 | + blur and haze (only if option a or c of 4.6 is accepted) |

### 7.4 Decision

The default is the arm with the best axis F1 on val whose cross-scene F1 is not lower than its round's reference arm and
whose DOTA-bridge retention is within the tolerance the user sets (Open questions). Ties go to the simpler arm (fewer
transforms, no mosaic). The chosen values become the `TrainParams` defaults and the STAC defaults of `training.degrees` and
`training.mosaic`.

## Recommendations for bd-hot

1. **Pin `ultralytics >= 8.4.118`** in the `train` extra (the fAIr precedent, 8.4.124, qualifies). Older versions distort
   every bridge cut by a window edge (median angle error 12°, median IoU 0.16; 3.2). Add an offline test in the `train`
   test group that runs `RandomPerspective` on a cut synthetic box and asserts angle and width are kept (as `exp1`), so a
   downgrade fails CI. [M]
2. **Pass every augmentation key explicitly**, including `close_mosaic`, `rect=False`, `copy_paste`, `mixup`, `cutmix`,
   `multi_scale`, `shear`, `perspective` (6.1). Never rely on Ultralytics' defaults: the default `close_mosaic = 10` with
   10 epochs disables mosaic for the whole run, and the default `scale = 0.5` breaks the fixed GSD. [V]
3. **Start E4 from** `mosaic 0, degrees 180, flipud 0.5, fliplr 0.5, scale 0.1, translate 0.1`, HSV defaults, everything
   else 0 (arm A3), and let E4 decide mosaic, rotation and scale. [P]
4. **Handle cut bridges in the window writer, not in Ultralytics**: clip and keep when the visible length is at least twice
   the deck width (and `min_cut_length_px`), otherwise grey the stub out; add bridge-centred windows for long bridges. [P]
5. **Choose empty and hard-negative windows in the window writer** (Ultralytics cannot weight images) and validate on the
   natural ratio. [P]
6. **Model the serving pipeline, not generic corruptions**: down-up resampling for coarse zooms and JPEG first, written
   offline with cv2 (no new dependency); online Albumentations only after an install test, and only its pixel-level
   transforms. [P]
7. **No copy-paste, mix-up, cut-mix, shear, perspective or multi-scale.** [P]
8. **Expose only `training.degrees` and `training.mosaic`** beyond the compulsory keys and `freeze_encoder`. [P]
9. **Measure forgetting per augmentation arm** (E5 on the best arms), at each model's own best confidence. [P]

## Open questions

| # | Question | Settled by |
|---|---|---|
| Q1 | Training arguments of the DOTAv1 `yolo11*-obb.pt` / `yolo26*-obb.pt` checkpoints (`degrees`, `mosaic`, `scale`, epochs, multi-scale split?) | Read `ckpt["train_args"]` after the E3 download (approved download) |
| Q2 | Can `albumentations` (needs `opencv-python-headless`) live with Ultralytics' `opencv-python` in the training image? | An install and import test in the image, only if 4.6 option a is wanted |
| Q3 | Bridge lengths and deck widths in px at `model_gsd_m` in the real data: which L/S rows of 3.4 apply, and how many labels the axis-aligned aspect-ratio filter would drop | E1 statistics; run the `box_candidates` test of 3.3 on the E4 labels |
| Q4 | Tile format and compression of OAM scenes as fAIr fetches them | Inspect a sample of fetched chips (format, JPEG quality estimate) |
| Q5 | Acceptable loss of source (DOTA bridge) skill for a better target score | User decision (new D-item) |
| Q6 | GPU memory and time per arm; how many arms and seeds fit | Pilot run (finetune-workflow) and D8 |
| Q7 | Does YOLO26 training use any augmentation default different from YOLO11 in 8.4.x? (no OBB-specific override exists in `models/yolo/obb/train.py`) | Read the YOLO26 checkpoint's `train_args` (Q1) |
| Q8 | Are duplicate image paths in a train list file kept as extra samples (oversampling without copies)? Code reading suggests yes (`data/base.py:218`, sorted, not de-duplicated) | A tiny offline dataset test |

## Sources

**Local code and documents read**

- Ultralytics 8.4.202 (`HOTOSM/.venv`): `data/augment.py`, `data/dataset.py`, `data/base.py`, `data/utils.py`,
  `data/split_dota.py`, `data/build.py`, `utils/instance.py`, `utils/ops.py`, `engine/trainer.py`, `engine/model.py`,
  `models/yolo/detect/train.py`, `models/yolo/obb/train.py`, `cfg/default.yaml`, `cfg/datasets/DOTAv1.yaml`,
  `ultralytics-8.4.202.dist-info/METADATA`.
- `fair_models/swimming_pool/spd-hot`: `src/spd_hot/params.py`, `src/spd_hot/train.py`.
- `HOTOSM_helper_libraries_summary_and_lessons.md`; `.claude/skills/finetune-workflow/SKILL.md`; `bd-hot/docs/research.md`.
- `fAIr_repos/fAIr-models`: `fair/serve/tests/test_base.py` (TMS URL form).

**Ultralytics history** (raw files per tag): `https://raw.githubusercontent.com/ultralytics/ultralytics/<tag>/ultralytics/utils/instance.py`
for v8.3.0, v8.3.100, v8.3.200, v8.4.0, v8.4.50, v8.4.100, v8.4.101, v8.4.105, v8.4.110, v8.4.115-v8.4.120,
v8.4.122-v8.4.124, v8.4.150, v8.4.180, v8.4.202;
`.../v8.4.100/ultralytics/data/augment.py`.

**Web**

- Ultralytics DOTA dataset page: https://docs.ultralytics.com/datasets/obb/dota-v2/
- Ultralytics training tips (background images): https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/
- GLH-Bridge / HBD-Net, Li et al., TPAMI 2024: https://arxiv.org/abs/2312.02481 (full text https://arxiv.org/html/2312.02481v1)
- MMRotate 1.x: `configs/rotated_rtmdet/_base_/dota_rr_ms.py`, `configs/rotated_rtmdet/README.md`,
  `tools/data/dota/split/split_configs/ms_trainval.json`, `mmrotate/datasets/transforms/transforms.py`
  (https://github.com/open-mmlab/mmrotate/tree/1.x)
- DOTA-C, He et al., "On the Robustness of Object Detection Models on Aerial Images": https://arxiv.org/abs/2308.15378
- Shermeyer and Van Etten, "The Effects of Super-Resolution on Object Detection Performance in Satellite Imagery",
  CVPRW 2019: https://arxiv.org/abs/1812.04098
- Dvornik, Mairal, Schmid, "On the Importance of Visual Context for Data Augmentation in Scene Understanding":
  https://arxiv.org/abs/1809.02492 (ECCV 2018 version: https://arxiv.org/abs/1807.07428)
- Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation", CVPR 2021:
  https://arxiv.org/abs/2012.07177
- Kumar et al., "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution" (LP-FT), ICLR 2022:
  https://arxiv.org/abs/2202.10054
- PyPI metadata: https://pypi.org/pypi/albumentations/json (2.0.8, MIT, requires `opencv-python-headless>=4.9.0.80`)

**Scratch scripts and outputs** (section 3), in
`C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\augmentation\`:
`aug_common.py`, `exp1_single_transforms.py` / `exp1_out.tsv`, `exp1b_old_clip.py` / `exp1b_out.tsv`,
`exp2_mosaic_montecarlo.py` / `exp2_out.tsv`.
