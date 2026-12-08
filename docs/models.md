# Models for `bd-hot`: which architecture and checkpoint, and why

Research for `bd-hot` (bridges, oriented boxes). It builds on `docs/research.md` section 5 and corrects it where noted.
The ONNX contract, export shapes and CPU latency are in `inference.md`; this file does not repeat them. Written 2026-11-25/26.

Tags: **[V]** verified (file:line or URL); **[M]** measured here (script named; scripts and outputs in
`C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\models\`);
**[P]** proposal; **[?]** open (what settles it). Ultralytics source read: `HOTOSM/.venv/Lib/site-packages/ultralytics`
8.4.202 (paths below are relative to it).

## Summary

- **Choice [P]:** `yolo26s-obb.pt` (DOTAv1), one class named `bridge`, `freeze=11`, AdamW, `S` 1024 if the GPU allows (D8),
  else 640. YOLO11s-obb is the E3/E4 comparison; RiO-DETRv2-s the optional challenger.
- **Long bridges [M]:** DFL heads (YOLOv8/11) cannot regress a box longer than 240 / 480 / 959 px from P3 / P4 / P5 anchors;
  only 78% of 900 × 12 px boxes are representable at all. YOLO26 (no DFL) has no such limit.
- **Transfer [M] [V]:** nc=15 → nc=1 keeps every tensor but the final class convs, and `cls_remap` (already in 8.4.124)
  fills those with DOTA's bridge row when the class is named `bridge`.
- **Freeze [M]:** the YOLO11/YOLO26 backbone is layers 0-10, so a frozen backbone is `freeze=11`, not `spd-hot`'s 10.
- **Angle [M]:** for bridges ProbIoU, not the down-weighted angle term, carries the angle penalty (128x at AR 10).
- **Alternatives [V]:** single-scale bridge AP is 52-62 for every modern detector (YOLO26s 55.5); two-stage MMRotate models
  need custom ONNX ops; data (GLH-Bridge) moves bridge AP as much as architecture. P2/P6 necks lose 38-91% of the weights.

---

## 1. Ultralytics OBB families

### 1.1 Architecture differences [V]

| Item | YOLOv8-obb | YOLO11-obb | YOLO26-obb |
|---|---|---|---|
| YAML | `cfg/models/v8/yolov8-obb.yaml` | `cfg/models/11/yolo11-obb.yaml` | `cfg/models/26/yolo26-obb.yaml` |
| Backbone | Conv + C2f, SPPF (layers 0-9) | Conv + C3k2, SPPF, **C2PSA** attention at P5 (layers 0-10) | as YOLO11; SPPF with extra args `[1024, 5, 3, True]` (layers 0-10) |
| Neck | C2f FPN/PAN | C3k2 FPN/PAN | C3k2 FPN/PAN, `C3k2(..., True)` blocks, last block with attention flag |
| Head class | `OBB` (`nn/modules/head.py:464`) | `OBB` | `OBB26` (`head.py:538`) |
| Box regression | DFL, `reg_max=16`: each side is a softmax expectation over 16 bins, so at most 15 strides | DFL, `reg_max=16` | `reg_max: 1`: no DFL, raw distance, L1 loss (`utils/loss.py:263-274`) |
| Angle output | `(sigmoid(logit) - 0.25) * pi`, range [-π/4, 3π/4] (`head.py:529`) | same | raw logit, unbounded (`head.py:558-569`) |
| Branches | one-to-many only (NMS needed) | one-to-many only | `end2end: True`: one-to-many **and** a one-to-one copy of the three heads (`head.py:141-143, 501-502`); the one-to-one branch gets **detached** features in training (`head.py:196`) |
| Loss | `v8OBBLoss`: BCE cls + `(1 - ProbIoU)` box + DFL + angle term (`loss.py:1031-1203`) | same | `E2ELoss(v8OBBLoss)`: one-to-many (top-k 10) weight decays 0.8 → 0.1 over the epochs, one-to-one (top-k 7, then 1) gets the rest (`loss.py:1319-1352`, `nn/tasks.py:683-685`) |
| Assigner | `RotatedTaskAlignedAssigner` (`utils/tal.py:496`), ProbIoU as the overlap, top-k 10 | same | same, plus the one-to-one assigner |

**Angle loss** (all three families, `loss.py:1173-1203`): `angle_gain * exp(-(ln(w/h))² / 9) * sin²(2Δθ)`, with `angle: 1.0`
in `cfg/default.yaml:110`. `sin²(2Δθ)` has a period of π/2, so it does not penalise a 90° error; ProbIoU handles that case.

YOLO12-obb (`cfg/models/12/yolo12-obb.yaml`, area-attention `A2C2f`) also builds, but no DOTA checkpoint exists for it: the
`ultralytics/assets` release `v8.4.0` holds `-obb.pt` files for YOLOv8, YOLO11 and YOLO26 only (GitHub API) [V]. It is
measured below only for completeness.

### 1.2 Published DOTA-v1 numbers [V]

All trained on DOTAv1 at 1024 px, 15 classes (`cfg/datasets/DOTAv1.yaml`: class 8 is `bridge`). mAP50 on the DOTA-v1
**test** server. For YOLO26 the docs say "mAPtest values are for single-model **multiscale** on DOTAv1"; a maintainer
explains the multi-scale lives in the DOTA tiling step ([OBB task](https://docs.ultralytics.com/tasks/obb/)). The YOLO11 and
YOLOv8 pages do not say whether theirs are multi-scale.

| Model | mAP50 | Params (M) | FLOPs (B) | Checkpoint |
|---|---|---|---|---|
| YOLOv8 n / s / m / l / x | 78.0 / 79.5 / 80.5 / 80.7 / 81.36 | 3.1 / 11.4 / 26.4 / 44.5 / 69.5 | 21.4 / 75.4 / 207.0 / 431.5 / 673.8 | `yolov8{n,s,m,l,x}-obb.pt` |
| YOLO11 n / s / m / l / x | 78.4 / 79.5 / 80.9 / 81.0 / 81.3 | 2.7 / 9.7 / 20.9 / 26.1 / 58.8 | 17.2 / 57.9 / 183.6 / 232.8 / 521.5 | `yolo11{n,s,m,l,x}-obb.pt` |
| YOLO26 n / s / m / l / x | 78.9 / 80.9 / 81.0 / 81.6 / 81.7 (mAP50-95: 52.4 / 54.8 / 55.3 / 56.2 / 56.7) | 2.4 / 9.8 / 21.2 / 25.6 / 57.6 | 14.8 / 56.7 / 184.9 / 232.4 / 520.1 | `yolo26{n,s,m,l,x}-obb.pt` |

Sources: [YOLOv8](https://docs.ultralytics.com/models/yolov8/), [YOLO11](https://docs.ultralytics.com/models/yolo11/),
[OBB task (YOLO26)](https://docs.ultralytics.com/tasks/obb/). The FLOPs are at 1024 px: my measurements at 1024 match them
(next table). YOLO26's published params and FLOPs are for the fused model with the unused branch removed.

**No per-class (bridge) AP is published for any Ultralytics model** [V, absence]. The bridge AP of these checkpoints is
unknown until E3 measures it.

### 1.3 Measured: parameters, FLOPs, backbone indices, `freeze` [M]

Script `build_obb_models.py` (output `build_obb_models.txt`, `.json`): every model built from its YAML with no weights
(`OBBModel(yaml, nc=...)`), offline. GFLOPs by thop, as `model.info()`. Parameters are the training graph (YOLO26 includes
both branches).

| Model | Params nc=1 | Params nc=15 | GFLOPs @640 | GFLOPs @1024 | Backbone layers | `freeze` for the whole backbone | Backbone share of params | Last backbone layer (share) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 3,082,710 | 3,085,440 | 8.4 | 21.6 | 0-9 | **10** | 41.3% | SPPF (5.3%) |
| YOLOv8s | 11,422,166 | 11,427,584 | 29.6 | 75.8 | 0-9 | **10** | 44.5% | SPPF (5.8%) |
| YOLOv8m | 26,417,494 | 26,425,600 | 81.2 | 207.9 | 0-9 | **10** | 44.9% | SPPF (3.1%) |
| YOLO11n | 2,661,702 | 2,664,432 | 6.7 | 17.5 | 0-10 | **11** | 51.3% | C2PSA (9.4%) |
| YOLO11s | 9,714,358 | 9,719,776 | 22.7 | 58.5 | 0-10 | **11** | 56.0% | C2PSA (10.2%) |
| YOLO11m | 20,902,614 | 20,913,408 | 72.0 | 184.8 | 0-10 | **11** | 49.5% | C2PSA (4.7%) |
| YOLO11l | 26,160,086 | 26,170,880 | 91.2 | 234.5 | 0-10 | **11** | 49.1% | C2PSA (5.6%) |
| YOLO12s (no DOTA weights) | 9,539,702 | 9,545,120 | 24.5 | 70.5 | 0-8 | **9** | 57.1% | A2C2f (28.2%) |
| YOLO26n | 2,647,524 | 2,652,984 | 6.4 | 16.8 | 0-10 | **11** | 51.6% | C2PSA (9.4%) |
| YOLO26s | 10,520,996 | 10,531,832 | 24.7 | 64.2 | 0-10 | **11** | 51.7% | C2PSA (9.4%) |
| YOLO26m | 23,472,100 | 23,493,688 | 82.3 | 211.8 | 0-10 | **11** | 44.1% | C2PSA (4.2%) |
| YOLO26l | 27,875,556 | 27,897,144 | 100.9 | 259.7 | 0-10 | **11** | 46.0% | C2PSA (5.2%) |

Other measured facts:

- Head share of parameters: YOLO11s 11.4%, YOLO11m 10.8%, YOLO26s 14.3% (of which the one-to-one copy is 752,498 params,
  7.2%), YOLO26m 19.2% (one-to-one 2,248,914, 9.6%).
- Strides are 8, 16, 32 for every family (P3-P5).
- How `freeze` works [V] `engine/trainer.py:385-399`: an integer N freezes every parameter whose name contains
  `model.0.` … `model.{N-1}.`; `.dfl` is always frozen; BatchNorm layers of frozen modules are kept in `eval()` mode
  (`trainer.py:767-773`), so their running statistics do not move either.

**Correction to `spd-hot` and `research.md`.** `spd-hot` uses `FROZEN_LAYERS = 10` and calls it "the YOLO11 backbone, layers 0
to 9" (`spd_hot/params.py`). The YOLO11 backbone is layers **0-10**: layer 10 is C2PSA, the attention block at P5. `freeze=10`
leaves it trainable: 10.2% of YOLO11s and 4.7% of YOLO11m. For a fully frozen backbone use **`freeze=11` for YOLO11 and
YOLO26**, `10` for YOLOv8. `freeze=10` is a legitimate "backbone minus its last block" setting, but it should be named as
such. `research.md` section 9.1 already says YOLO26's backbone is layers 0-10; this table confirms it for YOLO11 too.

### 1.4 Replacing the DOTA head (nc=15) by nc=1: what transfers [M] [V]

Script `build_obb_models.py`: a nc=15 model with the DOTA class names and every tensor perturbed (so that equality proves a
copy), loaded into a nc=1 model through Ultralytics' own `BaseModel.load` (`nn/tasks.py:325-381`), which is what
`OBBTrainer.get_model` calls after `set_model_names_for_load` (`models/yolo/obb/train.py:68-73`).

| Family | Tensors copied unchanged | Not copied as is | Class "bridge" row |
|---|---|---|---|
| YOLOv8, YOLO11, YOLO12 | all but 6 (e.g. YOLO11s 535/541) | the 3 final 1x1 class convs `model.<head>.cv3.{0,1,2}.2.{weight,bias}` | copied from DOTA row 8 into all 3 (3/3) |
| YOLO26 | all but 12 (780/792) | the 6 final class convs (`cv3` and `one2one_cv3`) | copied into all 6 (6/6) |

- The hidden width of the class branch (`c3 = max(ch[0], min(nc, 100))`, `head.py:123`) is the same for nc=1 and nc=15 at
  every size (64 to 384 channels), so only the last 1x1 conv changes shape. Box, angle and DFL branches are class-free and
  transfer whole.
- **Class-name remap** [V] `nn/tasks.py:383-451`, `cfg/default.yaml:26` (`cls_remap: True`): when the dataset's class name
  matches a source class name (case-insensitive, stripped), the trainer copies that class's row of the logit conv. A
  dataset whose only class is named `bridge` therefore starts from **DOTA's bridge classifier**, not from a random one.
  Measured: names `{0: "bridge"}` and `{0: " Bridge "}` → row 8 copied; `{0: "0"}` (placeholder) or `{0: "bridges"}` →
  random class conv.
- Consequence for `bd-hot` [P]: name the class exactly `bridge` in the training YAML. The fine-tune then starts at the
  zero-shot model of E3 (same features, same bridge logit), so before the first step its bridge scores should equal the DOTA model's class-8 scores (E3 can confirm on a few windows). This
  makes the forgetting check (E5) meaningful on the bridge class itself.
- [V] `cls_remap` is already in 8.4.124, the version the fAIr precedent pins (`research.md` section 2): `default.yaml:26`
  and `nn/tasks.py:340` at tag `v8.4.124`, and the OBB trainer calls `set_model_names_for_load` there
  (`models/yolo/obb/train.py:66` at that tag; read from raw.githubusercontent.com). The newest release is 8.4.219
  (PyPI, 2026-11-25).

---

## 2. Bridge-specific modelling issues

### 2.1 Aspect ratio and the angle loss [V] [M]

Script `obb_loss_and_assignment.py`, part 1. Box loss at the default gain `box: 7.5` (`default.yaml:103`), angle loss at
`angle: 1.0`, for an angle error of 5° (same centre and size):

| Aspect ratio | Angle weight `exp(-(ln AR)²/9)` | 1 − ProbIoU at 2° / 5° / 10° | Box term 7.5·(1 − ProbIoU) at 5° | Angle term at 5° | Box ÷ angle |
|---|---|---|---|---|---|
| 1 | 1.000 | 0.000 / 0.000 / 0.000 | 0.004 | 0.030 | 0.1 |
| 1.5 | 0.982 | 0.010 / 0.026 / 0.051 | 0.19 | 0.030 | 7 |
| 3 | 0.874 | 0.033 / 0.082 / 0.161 | 0.61 | 0.026 | 23 |
| 5 | 0.750 | 0.059 / 0.146 / 0.277 | 1.09 | 0.023 | 48 |
| 10 | 0.555 | 0.121 / 0.286 / 0.492 | 2.15 | 0.017 | 128 |
| 15 | 0.443 | 0.180 / 0.402 / 0.624 | 3.02 | 0.013 | 226 |
| 30 | 0.277 | 0.337 / 0.626 / 0.801 | 4.70 | 0.008 | 563 |
| 50 | 0.183 | 0.496 / 0.763 / 0.881 | 5.73 | 0.006 | 1,040 |

What this means:

- `research.md` 6.4 says the angle of elongated boxes is "under-weighted". That is true of the **angle term** only. The
  total angle penalty is dominated by ProbIoU, which grows steeply with the aspect ratio: at AR 10 a 5° error costs 2.15
  through the box term and 0.017 through the angle term. So bridges are **not** under-penalised for angle errors; the angle
  term exists for near-square boxes, where ProbIoU is blind to rotation (AR 1: 0.0005 at any angle). **Correction** to
  `research.md` 6.4.
- The real risk for long boxes is the opposite: **saturation**. At AR 30-50 a 10° error already gives 1 − ProbIoU of
  0.80-0.88, close to the maximum of 1, so a badly rotated prediction gets little gradient towards the right angle
  (Hellinger distance is bounded). Long, thin bridges at the start of fine-tuning rely on the inherited DOTA angle skill.
- Centre offsets: for a 300 × 20 px box, a 5 px offset across the deck costs 0.299, along the deck 0.020. The loss cares
  about lateral position and hardly about where the ends are, so the **length of predicted bridges is weakly supervised**.
  This matches the axis-based metrics of `research.md` section 10, which must report the length ratio.
- ProbIoU is invariant to `(w, h, θ) → (h, w, θ + π/2)` (measured 0.9995), so the model never has to pick a side order.

### 2.2 Long bridges: regression reach, thin boxes and coarse strides [V] [M]

Script `obb_loss_and_assignment.py`, part 2. Facts from the code:

- **DFL reach** (YOLOv8/11/12): DFL targets are clamped to 14.99 strides per side (`tal.py:629-667`, called with
  `reg_max - 1`, `loss.py:258-261`); at inference DFL is a softmax expectation over bins 0-15 (`nn/modules/block.py:60-81`).
  From an anchor at the box centre the longest box is 2 × 14.99 strides: **240 px at P3, 480 px at P4, 959 px at P5**.
- **YOLO26** regresses raw distances with an L1 loss and no clamp (`loss.py:263-274`): **no reach limit**.
- **Candidate anchors** (`tal.py:503-536`): an anchor is a candidate only if its centre lies inside the rotated box; sides
  shorter than 16 px (`stride_val = stride[1]`) are widened to 16 for this test only.
- **Tiny boxes are dropped**: targets with a side under 2 px are removed before the loss (`loss.py:1089-1090`).

Measured over every angle (1° steps) and 32 random centres, image 1024 (640 gives the same per-level numbers):

| Box L × W (px) | P3: has candidate / DFL can represent | P4 | P5 (mean P5 candidates) | YOLO26: any candidate | DFL: representable at some level |
|---|---|---|---|---|---|
| 40 × 6 | 100 / 100 | 100 / 100 | 59 / 59 (0.6) | 100% | 100% |
| 200 × 12 | 100 / 100 | 100 / 100 | 96 / 96 (3.1) | 100% | 100% |
| 300 × 12 | 100 / **0** | 100 / 100 | 98 / 98 (4.7) | 100% | 100% |
| 480 × 12 | 100 / 0 | 100 / **0** | 99 / 99 (7.5) | 100% | 99% |
| 600 × 12 | 100 / 0 | 100 / 0 | 99 / 98 (9.4) | 100% | 98% |
| 900 × 12 | 100 / 0 | 100 / 0 | 99 / **78** (14.1) | 100% | **78%** |
| 900 × 48 | 100 / 0 | 100 / 0 | 100 / 100 (42.2) | 100% | 100% |

What this means:

- With a DFL head, a bridge longer than 480 px in the window is learnt by **P5 anchors only**, and a thin one has few of them
  (3-14 on average for L 200-900 px). The top-10 assignment can still pick P3/P4 anchors whose targets are clamped: they
  learn a truncated box. Expect long bridges from YOLOv8/11 to be shortened or split [?] E6 measures it.
- At 900 px only 78% of thin bridges can be represented exactly by any anchor with DFL. YOLO26 has no such limit. **This is
  the one architectural argument for YOLO26 that matters for bridges**, more than the 0.1-1.4 points of DOTA mAP.
- In metres: at `model_gsd_m` 0.3, 480 px = 144 m and 960 px = 288 m; at 0.6, 288 m and 576 m. Most bridges in rural
  target areas are expected to be shorter than 144 m [?] E1 (bridge length distribution) settles how often this binds.
- Context: YOLO11 and YOLO26 have a C2PSA self-attention block on the P5 map (`yolo11-obb.yaml:30`), which mixes features
  across the whole window (32 × 32 cells at 1024). YOLOv8 has no attention. The theoretical receptive field is not the
  limit; the reach and the candidate count are.
- **P6** (stride 64) is not needed for reach: P5 already reaches 959 px, and bridges longer than the window are handled by
  windows and merging (`research.md` section 8). P6 also breaks weight transfer (section 2.3).

### 2.3 Small footbridges: P2 head? [M] [V]

- No OBB-P2 or OBB-P6 YAML ships with 8.4.202 (`cfg/models/*/*obb*.yaml`: v8, 11, 12, 26 only, all P3-P5) [V]. The detect
  YAMLs `yolo26-p2.yaml` and `yolo26-p6.yaml` exist.
- Script `obb_p2_p6.py`: the P2 and P6 YAMLs **do build with an OBB head** (last layer `Detect` → `OBB26`, or a YOLO11 P2 OBB
  made by the same recipe). Measured:

| Model (nc=1) | Params | Strides | GFLOPs @1024 | Share of params Ultralytics `load()` transfers from the DOTA P3-P5 checkpoint | With a manual layer remap |
|---|---|---|---|---|---|
| YOLO26s-obb (reference) | 10,520,996 | 8, 16, 32 | 64.2 | 100% | — |
| YOLO26s P2 + OBB26 | 9,959,024 | 4, 8, 16, 32 | 74.5 (+16%) | **60.8%** | 90.7% |
| YOLO26s P6 + OBB26 | 16,607,216 | 8, 16, 32, 64 | 61.4 | **9.0%** | — |
| YOLO26m P2 / P6 | 21,948,784 / 34,599,536 | | 252.7 / 215.5 | 57.1% / 25.9% | 86.6% (P2) |
| YOLO11s-obb (reference) | 9,714,358 | 8, 16, 32 | 58.5 | 100% | — |
| YOLO11s P2 + OBB (built here) | 9,722,552 | 4, 8, 16, 32 | 77.6 (+33%) | **61.9%** | 95.2% |

- Why the transfer drops: the P2 neck inserts layers 17-22, so every later layer index shifts by 6 and Ultralytics matches
  weights by name and shape. The head is also thinner (its widths follow the first level, now P2). P6 changes the backbone
  widths from layer 7.
- Is P2 needed? The candidate test widens thin sides to 16 px, and the table in 2.2 shows P3 has ≥ 10 candidates for a
  40 × 6 px box. A bridge is long in one direction; it is small only if its **length** is a few P3 cells. P2 helps objects
  under about 16 px in both directions. [P] Not needed: choose `model_gsd_m` so that the smallest bridge of interest is at
  least about 40 px long and at least 2 px wide (the training filter in 2.2). A 1.5 m wide, 10 m long footbridge is 5 × 33 px
  at 0.3 m/px and 2.5 × 17 px at 0.6 m/px. [?] E3/E4 measure recall per length bin at each GSD.

### 2.4 The axis is not always the long side [V] [P]

- Ultralytics turns each label into `cv2.minAreaRect` and trains on the long-edge form; the angle wraps modulo π
  ([OBB task](https://docs.ultralytics.com/tasks/obb/): "Training labels are canonicalized to a long-edge form", angle in
  [-π/4, 3π/4)). The model has no notion of "bridge axis"; it learns a rectangle.
- A short bridge under a wide road (deck wider than the span) gives a box whose long side runs **along the river**. The
  detector is unaffected (ProbIoU is symmetric), but the bridge axis taken from the box is wrong by 90°.
- Options: (a) keep one class and infer the axis afterwards from the roads the box joins (network metrics already need the
  road graph); (b) add a second class `bridge_wide` (span shorter than deck width) so the model reports which side is the
  axis; (c) a keypoint head for the two abutments (section 3.2).
- [P] Keep (a) for the first model. Count how often width > length (E1). If it is more than a few percent of bridges in the
  target areas, test (b) in E4. The extra class is cheap, but only the exact name `bridge` is remapped from DOTA, so a
  `bridge_wide` row would start random (or the library copies row 8 into it).

### 2.5 One class or several [P]

- One class `bridge` is the right start: it keeps the DOTA bridge row (1.4), the labels come from OSM ways with little type
  information, and the metric is per bridge.
- Sub-types (road, foot, rail) look alike from above at 0.3-0.6 m and are poorly tagged; the type is better taken from the
  OSM way the detection is joined to. Revisit only if E4 shows footbridges are missed because the road bridges dominate the
  loss (then try class weights `cls_pw`, `default.yaml:105`, or a separate class).

---

## 3. Alternatives

Non-commercial licences are accepted (user, 2026-11-25), so no model below is excluded for its licence. What decides is the
bridge AP, whether the network exports to an ONNX graph that plain `onnxruntime` runs on CPU (no custom ops, no torch), and
whether the code is maintained.

### 3.1 Other oriented detectors [V unless marked]

"SS" single-scale, "MS" multi-scale test. Bridge AP is the per-class AP50 of DOTA-v1.0 test.

| Detector (year) | DOTA-v1.0 AP50 SS / MS | Bridge AP SS / MS | Code licence | Stack, maintenance | ONNX on plain onnxruntime |
|---|---|---|---|---|---|
| **YOLO26s / m-obb** (2026, reference) | 79.7 / 80.0 SS (third-party, RiO-DETR Table 1); 80.9 / 81.0 official, multi-scale tiling | **55.5 / 56.4** SS (same table) | AGPL-3.0 | Ultralytics, released weekly (8.4.219 on 2026-11-25) | yes, native (`inference.md`) |
| YOLO26n / l / x-obb | 77.7 / 80.2 / 80.4 SS | 52.1 / 56.2 / 57.3 SS | AGPL-3.0 | | yes |
| RTMDet-R-l (2022) | 78.8 SS; 81.33 MS (COCO-pretrained) | 55.2 / 57.33 | Apache-2.0 | MMRotate 1.x, last commit 2024-09 (`research.md` 5.1) | network is plain conv; via MMDeploy, NMS outside [?] |
| PPYOLOE-R-l / x (2022) | 78.1 / 78.3 SS | 54.0 / 55.0 SS | Apache-2.0 | PaddlePaddle | not checked |
| Oriented R-CNN R50 (2021) | 75.87 / 80.87 | 54.78 / 61.09 | Apache-2.0 | MMRotate | needs `RoIAlignRotated` (custom op, MMDeploy's ORT op library) |
| LSKNet-S + ORCNN (2023) | 77.49 / 81.64 | 57.72 / **63.13** | CC BY-NC 4.0 | MMRotate (mmcv-full), README news up to 2025-08 | two-stage: custom ops; no ONNX path documented. **Dropped 2026-12-08** (user): needs `RoIAlignRotated`, which fAIr's plain onnxruntime does not provide (`research.md`, "Other models") |
| Strip R-CNN-S (2025) | 80.06 / 82.28 | 57.44 / 62.40 | CC BY-NC 4.0 | MMRotate, checkpoints on Google Drive | two-stage: custom ops; none documented |
| PKINet-S (CVPR 2024) | 78.39 SS | not checked | Apache-2.0 | MMRotate 1.x / MMEngine; PKINet-v2 listed for ECCV 2026 (arXiv 2603.16341, not read) | two-stage: custom ops; none documented |
| LEGNet-S (ICCVW 2025) | 80.03 SS | not checked | CC BY-NC 4.0 in the README (the sidebar says MIT: inconsistent) | MMRotate (mmcv-full 1.7.2) | none documented |
| Fourier Angle Alignment (CVPR 2026) | 78.72 SS (on Oriented R-CNN) | not checked | not checked | plug-in for Oriented R-CNN | as Oriented R-CNN |
| RiO-DETR s / m (ECCV 2026) | 80.3 / 80.9 SS | 57.5 / **61.7** SS | the paper's components are **not released** ("intellectual property restrictions"); the repo ships RT-DETR-OBB (Apache-2.0: SS AP50 S 78.12, M 80.12) | PyTorch | RT-DETR-OBB: TensorRT benchmark only, ONNX not documented |
| **RiO-DETRv2** s / m (released 2026-10-23) | 79.56 / 81.20 SS (mAP50-95 51.82 / 53.20) | not published | **AGPL-3.0** | PyTorch; checkpoints on Hugging Face with SHA256; training needs a DINOv3 ViT-B teacher | **yes, documented**: `tools/deployment/export_onnx.py`; NMS-free (DETR) |
| O2-DEIM-R50 / O2-RTDETR-R50 (arXiv 2603.15497, 2026) | 80.15 / 78.45 | not checked | not stated (code in `ai4rs`) | PyTorch | not checked |

Bridge-specific detectors (GLH-Bridge, 59,737 bridges, images up to 16,384 px):

| Detector | GLH-Bridge OBB result | Code | Note |
|---|---|---|---|
| HBD-Net (TPAMI 2024) | AP50 71.69 against 69.87 for Oriented R-CNN; 20.61 AP on huge bridges (`research.md` 5.2) | `Luo-Z13/GLH-Bridge-Code`, MMRotate, HBD-Net weights on Google Drive, **no licence stated** | Built for whole large images (fusion of a global and a local detector, shape-sensitive re-weighting) |
| PSeq-Net (*Remote Sensing* 18(21):3644, 2026) | AP 37.87, AP50 73.58, AP75 31.38 [?] | not checked | Numbers from a search-result summary only: the MDPI page returned 403 and the PDF is over 10 MB, so the paper was **not read**. Settled by reading the paper. |

What the table says:

1. **Single-scale bridge AP is 52-62 for every modern detector.** YOLO26s (55.5) is level with RTMDet-R-l (55.2), 2 points
   below LSKNet-S (57.72) and RiO-DETR-s (57.5). Only the m-size DETR (61.7) is clearly better. Multi-scale testing adds
   2-6 points to every model.
2. **Data beats architecture for bridges.** An Oriented R-CNN trained on GLH-Bridge scores 49.55 on DOTA's bridges, against
   45.76 when trained on DOTA (`research.md` 5.2): +3.8 points from data alone, as much as the spread between architectures.
   For `bd-hot` the OAM fine-tune and, if needed, GLH-Bridge pretraining (`research.md` 9.2 option B) matter more than the
   detector.
3. **The two-stage models (Oriented R-CNN and every backbone paper on top of it: LSKNet, Strip R-CNN, PKINet, LEGNet, FAA)
   fail the serving constraint.** `RoIAlignRotated` and rotated NMS are not standard ONNX ops; serving would need MMDeploy's
   custom-op library next to `onnxruntime`. None documents an ONNX path, and the MMRotate stack is unmaintained.
4. **RiO-DETRv2 is the one credible non-Ultralytics candidate.** It exports ONNX, is NMS-free, has checkpoints and an
   AGPL-3.0 licence (the same as Ultralytics), and its m model is 0.2 AP50 above YOLO26m-obb's multi-scale number while
   being single-scale. Against it: one month old, a single research group, no published bridge AP, a DINOv3 teacher for
   training, and no fAIr or team precedent. [P] Keep it as the E4 challenger if YOLO26/YOLO11 plateau below the target.

### 3.2 Other formulations [P]

| Formulation | How | For bridges | Against | fAIr CPU / ONNX |
|---|---|---|---|---|
| **OBB detection** (chosen) | one rotated box per bridge | one object = one bridge; DOTA checkpoints with a bridge class (zero-shot baseline); standard metrics | a rectangle cannot follow a curve; axis ambiguous when the deck is wider than the span (2.4) | yes |
| Semantic segmentation → `oriented_envelope` | U-Net mask of the deck (for example a U-Net on an ImageNet ResNet-50 encoder), connected components, minimum rotated rectangle | no angle regression, no reach limit; window stitching is simple (masks add); curved decks keep their shape as polygons | adjacent bridges (dual carriageways) merge into one component; no bridge-pretrained segmenter (iSAID has bridge masks, DOTA images); a deck is less than 0.1% of pixels; confidence per object must be derived | yes (plain conv) |
| Road segmentation + a bridge class | add `bridge` as a class to a road-segmentation model | one model for roads and bridges; the network metrics apply directly | ties bridges to a road model, outside bd-hot's scope; the road label is a buffered line too | yes |
| Instance segmentation (YOLO-seg) → rectangle | masks per bridge | separates adjacent bridges | no aerial bridge-pretrained Ultralytics seg checkpoint | yes |
| Keypoints: the two abutments | Ultralytics pose head with `kpt_shape: [2, 3]` on each bridge | gives the axis and the length directly, solves 2.4 | the two ends are unordered, but a pose loss needs an order (any rule such as "west end first" breaks under rotation augmentation); only COCO-person pose checkpoints; deck width lost | yes |
| Line-segment detection (M-LSD, HAWP, DeepLSD) | bridges as segments | output is the axis | no aerial bridge training data or checkpoints; custom code; width lost | varies |
| Crossing classification | classify each place where a road crosses water (from OSM or a road-extraction model) as bridge, ford, culvert or none | uses the network directly; cheap classifier on a crop | needs a road and a water map first; finds nothing where roads are unmapped; output is a point | yes |

[P] Stay with OBB detection. Two of these are worth an experiment later, not now: segmentation, if E6 shows long or curved
bridges are badly fragmented; and keypoints, if E1 shows many decks wider than their span.

---

## 4. Fine-tuning recipe

### 4.1 Starting point [V] [P]

- **Checkpoint.** `yolo26s-obb.pt` (21.7 MB) or `yolo11s-obb.pt` (19.9 MB); m sizes 48.4 MB / 42.4 MB. Sizes from the
  `ultralytics/assets` release `v8.4.0` (GitHub API, metadata only) [V]. `YOLO("<name>.pt")` downloads them, so ask before
  the first use and log the path (CLAUDE.md). Not downloaded here.
- **Dataset YAML** with `names: {0: bridge}`: `cls_remap` then starts the class head from DOTA's bridge row (1.4) [V] [M].
- **Same code path as `spd-hot`** (model-type-workflow skill: "take the recipe of the consuming pack"): `train.py`
  `model.train(..., optimizer=..., lr0=..., freeze=..., imgsz=...)`, device auto, epoch callback, dataset folder removed after
  training [V] `spd_hot/train.py`.

### 4.2 What to freeze [M] [P]

Script `freeze_shares.py` (output `freeze_shares.txt`): share of parameters left trainable (nc=1).

| Model | `freeze=0` | `freeze=7` (train P5 stage + neck + head) | `freeze=9` | `freeze=10` (`spd-hot`) | `freeze=11` (whole backbone) | P5 stage (layers 7-10) | Neck | Head |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 100% | 87.7% | 61.3% | 55.5% | 55.5% (backbone ends at 9) | 32.2% | 34.5% | 21.0% |
| YOLO11s | 100% | 87.3% | 60.9% | 54.2% | **44.0%** | 43.3% | 32.6% | 11.4% |
| YOLO11m | 100% | 76.3% | 58.4% | 55.2% | **50.5%** | 25.8% | 39.7% | 10.8% |
| YOLO26s | 100% | 88.3% | 63.9% | 57.7% | **48.3%** | 40.0% | 34.0% | 14.3% |
| YOLO26m | 100% | 78.9% | 62.9% | 60.1% | **55.9%** | 23.0% | 36.7% | 19.2% |

- **Default `freeze=11`** for YOLO11 and YOLO26 (the whole backbone, C2PSA included; BatchNorm statistics frozen too,
  `trainer.py:767-773`). It is the td-hot lesson: a frozen encoder kept 96% of the source skill against 32-66% for all
  weights (`HOTOSM_helper_libraries_summary_and_lessons.md` section 3) [V].
- **Partial unfreezing** is the td-hot "`layer4`" analogue: unfreezing only the last stage matched the full fine-tune on the
  new data and kept about 82% of the old skill [V, same file]. For YOLO the last stage is the P5 stage, layers 7-10
  (`freeze=7`); `freeze=10` unfreezes C2PSA only. E4 compares 11 / 10 / 7 / 0 and E5 measures what each forgets.
- The one-to-one branch of YOLO26 sees detached features (`head.py:196`), so the neck and backbone learn only through the
  one-to-many loss; freezing does not change that.

### 4.3 Optimizer, schedule and augmentation [V] [P]

| Setting | `spd-hot` (start here) | Ultralytics facts | Proposal for E4 |
|---|---|---|---|
| Optimizer, lr | AdamW, `lr0=0.01`, explicit (so `lr0` is used) | Default comment: "SGD=1e-2, Adam/AdamW=1e-3" (`default.yaml:94`); `optimizer=auto` with nc=1 picks AdamW at `0.002 * 5 / (4 + nc)` = **0.002** for runs under 10,000 iterations, else MuSGD 0.01 (`trainer.py:1186-1195`) | keep AdamW explicit; compare `lr0` 0.01 (spd-hot) with 0.002 (Ultralytics' own AdamW choice for nc=1). 0.01 is 5x that |
| Epochs, patience, schedule | 10, 3, cosine | `warmup_epochs: 3` (`default.yaml:98`): 30% of a 10-epoch run is warm-up. `warmup_bias_lr: 0.1` (`default.yaml:100`) is reset to 0 only by `optimizer=auto` (`trainer.py:1195`), so with an explicit AdamW every bias starts warm-up at 100x lr0 | from the pilot and D8. **Since 2026-12-08** bd-hot passes `warmup_epochs=1`, `warmup_bias_lr=0` in `INTERNAL_TRAIN_ARGS` (review F2); runs before that (r01-r09, B0) had 3 and 0.1 |
| Mosaic | not set (default 1.0) | `close_mosaic: 10` closes mosaic for the last 10 epochs (`trainer.py:490-512`): **a 10-epoch run never uses mosaic** | nothing to do at 10 epochs; if epochs grow, test `close_mosaic` = epochs (mosaic cuts bridges) |
| Rotation | not set (`degrees: 0.0`) | rotation is applied to the 4 corners and OBBs are kept oriented (`augment.py:1062`, `preserve_obb`) | `degrees` up to 180 (aerial images have no "up"), with `flipud: 0.5`, `fliplr: 0.5` |
| Scale | `scale: 0.0` | default 0.5 | 0.0-0.2: the GSD is fixed by the mosaic resampling |
| Colour | Ultralytics HSV defaults | `hsv_s: 0.7`, `hsv_v: 0.4` | keep: drone and satellite colours differ |

### 4.4 Input size: 640 or 1024 (decision D8) [V] [M] [P]

- The DOTA checkpoints were trained on 1024 px tiles (Ultralytics' `split_dota` default `crop_size=1024, gap=200`,
  `data/split_dota.py:106-107, 273`) [V].
- In `bd-hot` the object scale is fixed by `model_gsd_m` before the window is cut (`research.md` 7.2). So `S` sets the
  **window extent**, not the size of a bridge in pixels. 1024 sees more context and cuts fewer bridges; 640 costs less.
- Compute per window, YOLO26s: 24.7 GFLOPs at 640 and 64.2 at 1024 (2.6x); YOLO11s 22.7 / 58.5 [M] (`build_obb_models.py`).
  Training memory grows roughly with the pixel count too, but the real numbers depend on the cluster's GPU (**D8**, unknown):
  the pilot (finetune-workflow step 1.2) measures memory per batch at both sizes before choosing.
- Reach (2.2) is not a reason to choose: P5 reaches 959 px from the centre, more than a 640 window and almost all of 1024.
- [P] Train at **1024** if D8 allows batch ≥ 8; otherwise 640. Serving size is the inference agent's call (CPU time,
  `inference.md`); train and serve at the same `S`.

### 4.5 What the experiments must measure [P]

**E3, zero-shot baseline** (no training; DOTA checkpoints, keep class 8 only):

- Models: `yolo11s-obb`, `yolo26s-obb`, and the m sizes if time allows.
- Data: OAM windows at `model_gsd_m` 0.3 / 0.45 / 0.6, `S` = 1024 (as trained) and 640.
- Measure: level-1 metrics (mAP50 ProbIoU, P/R/F1 at each model's best confidence from a sweep) and level-2 metrics (axis
  matching, length ratio), per length bin. Also how many predictions of other DOTA classes (harbour, large vehicle, ship)
  land on true bridges: these show what the bridge class is confused with.
- Source-domain reference for E5: bridge AP of the same checkpoints on DOTA-v1 **val** (bridge class only). This needs the
  DOTA download (research use only): ask first.

**E4, fine-tune comparisons** (each model at its own best confidence; report GPU memory and time per epoch):

| Factor | Levels |
|---|---|
| Family | YOLO26s vs YOLO11s (then m for the winner if s plateaus) |
| Freeze | 11 (default) / 10 / 7 / 0 |
| `lr0` (AdamW) | 0.01 / 0.002 |
| `S` | 1024 / 640 (subject to D8) |
| Cut bridges at window edges | clip to box vs paint grey (`research.md` 9.1) |
| Empty windows | ratio of windows without bridges, e.g. 1:1 and 3:1 |
| Augmentation | `degrees` 0 vs 180 |
| Challenger (optional) | RiO-DETRv2-s through its own trainer and ONNX export (3.1) |

Report per length bin and separately for near-square boxes (axis ambiguous, 2.4) and for bridges longer than 480 px in the
window (the DFL limit, 2.2: YOLO11 vs YOLO26 is expected to differ there).

**E5, forgetting check**: bridge AP on DOTA-v1 val (bridges only, same windows and GSD as E3's reference) of the base model
(class 8) and of each fine-tuned model, each at its own best confidence. Report the retention ratio next to the OAM gain, as
td-hot did (96% frozen, 82% last stage, 32-66% all weights). A fine-tune that gains on OAM but halves DOTA bridges is a
specialist and must be reported as one.

### 4.6 Built in `bd-hot` (2026-11-26) [V] [M]

`src/bd_hot/train.py`, `src/bd_hot/export.py`, `TrainParams` in `src/bd_hot/params.py`; tests `tests/test_train.py`,
`tests/test_export.py` (offline, random weights built from the YAMLs).

- **Freeze.** `freeze_encoder` freezes the whole backbone, its length read from the checkpoint's YAML
  (`len(yaml["backbone"])`): 11 for `yolo26n-obb.yaml` and `yolo11n-obb.yaml` (last layer C2PSA), 10 for
  `yolov8n-obb.yaml` (SPPF) [V, test]. In a 1-epoch run through `bd_hot.train` from a DOTA-named (nc=15) yolo26n-obb
  checkpoint, Ultralytics left exactly the parameters of layers 11 and up of the nc=1 model trainable: 1,282,052 of
  2,647,524 [M]. `freeze_layers` (not a STAC key) sets 7 or 10 for the partial-unfreezing arms of 4.2.
- **Class remap.** Through `OBBTrainer.get_model` (the trainer's own path), a dataset class named `bridge` or ` Bridge `
  copies DOTA row 8 into all 12 class-conv tensors of YOLO26 (weight and bias of `cv3` and `one2one_cv3`, 3 levels each);
  `bridges` does not [V, test on 8.4.202]. This confirms 1.4. A 1-epoch run from a DOTA-named checkpoint logs
  "starts from the base model's class 8 'bridge' (cls_remap)".
- **Optimiser.** AdamW explicit (`auto` refused: it ignores `lr0`); default `learning_rate` 1e-3, PROVISIONAL: the middle of
  the E4 sweep 1e-4 / 1e-3 / 1e-2 of `research.md` 0.2, which replaces the 0.01 / 0.002 pair of 4.3. Epochs 10, batch 16,
  patience 3, cosine schedule: spd-hot's values, PROVISIONAL until D8.
- **Export.** `nms=None`, static `S` (default: the checkpoint's training `imgsz`), opset 18 chosen by Ultralytics, and
  `model_gsd_m` added to the ONNX metadata (`inference.md` 5.2).

---

## 5. Recommendations for bd-hot

### 5.1 The choice [P]

| Item | Recommendation | Main reason |
|---|---|---|
| Family | **YOLO26-obb**; YOLO11-obb as the E3/E4 comparison | no DFL reach limit for long bridges (2.2); equal or better DOTA mAP; same backbone indices and transfer |
| Size | **s** | single-scale bridge AP 55.5 (s) vs 56.4 (m) for 2.2x the parameters and 3.3x the FLOPs (64.2 vs 211.8 GFLOPs at 1024, [M]) |
| Checkpoint | `yolo26s-obb.pt` (DOTAv1, 15 classes, `bridge` = 8; `ultralytics/assets` v8.4.0, 21.7 MB) | zero-shot baseline for free (E3) |
| Class | one class, named exactly `bridge` | `cls_remap` copies DOTA's bridge row into the new head (1.4) |
| Freeze | **`freeze=11`** (whole backbone, layers 0-10) | forgetting (td-hot); `freeze=10` leaves C2PSA trainable |
| Partial unfreezing | `freeze=7` (P5 stage) as the E4 alternative | td-hot's `layer4` result: same target gain, 82% retention |
| Optimizer | AdamW explicit, `lr0` 0.01 as `spd-hot`, compared with 0.002 in E4 | one code path with `spd-hot`; Ultralytics' own AdamW choice for nc=1 is 0.002 |
| Input size `S` | **1024** if D8 allows batch ≥ 8, else 640 | DOTA tiles are 1024; more context, fewer cut bridges |
| Ultralytics pin | the `train` extra pins one exact version ≥ 8.4.124 (has `cls_remap`) | the fAIr precedent already pins 8.4.124 |
| Not now | P2/P6 necks, two-stage MMRotate models, segmentation, keypoints | P2/P6 lose 38-91% of the pretrained weights (2.3); two-stage models need custom ONNX ops (3.1) |

### 5.2 What would change it [P]

| If | Then |
|---|---|
| E3/E4: YOLO11s beats YOLO26s on OAM bridges by more than the seed-to-seed noise | YOLO11s, `freeze=11` |
| YOLO26 angle drifts (unbounded output) or training is unstable | YOLO11s |
| E1: bridges longer than 480 px in the window are rare at the chosen `model_gsd_m` | the DFL argument no longer favours YOLO26; decide on E4 numbers alone |
| E4: s plateaus well below m on level-2 metrics and `inference.md` allows the CPU cost | m |
| E3/E4: the DOTA start is weak on OAM | pretrain on GLH-Bridge (`research.md` 9.2 option B) before changing architecture: data gave +3.8 bridge AP (3.1) |
| E4: RiO-DETRv2-s clearly beats YOLO26s and its ONNX runs on CPU within `inference.md`'s budget | RiO-DETRv2 (AGPL-3.0, ONNX documented); a new library contract |
| E6: long or curved bridges stay fragmented after merging | test segmentation → `oriented_envelope` (3.2) |
| E1: many decks are wider than their span | test a second class or keypoints (2.4, 3.2) |

### 5.3 Corrections to `research.md` [V] [M]

1. **6.4, angle loss.** The angle term is down-weighted for elongated boxes, but the total angle penalty is not: ProbIoU
   charges 128x more than the angle term for a 5° error at aspect ratio 10 (2.1). Bridges are not under-penalised for
   angle; the risk is ProbIoU saturating for very thin boxes.
2. **9.1, frozen layers.** `spd-hot`'s `freeze=10` leaves YOLO11's layer 10 (C2PSA) trainable. The whole backbone is
   `freeze=11` for YOLO11 and YOLO26 and `freeze=10` for YOLOv8 (1.3).
3. **5.2, "No per-class numbers are published for the Ultralytics models".** True of Ultralytics, but the RiO-DETR paper
   (ECCV 2026, Table 1) gives single-scale bridge AP for YOLO26-obb n-x: 52.1 / 55.5 / 56.4 / 56.2 / 57.3 (3.1).
4. **5.1, YOLO26 mAP.** The official YOLO26-obb numbers are multi-scale (tiling); single-scale they are about 1 point lower
   (s 79.7, m 80.0).
5. **5.1, PKINet "MMRotate 0.x".** Its README lists MMEngine, i.e. the 1.x stack.
6. **9.1, mosaic.** With 10 epochs and `close_mosaic: 10`, mosaic is already off for the whole run (4.3).
7. **5.3, "YOLO26 ... has no DFL".** Correct, and it matters more than stated: it removes the 240 / 480 / 959 px reach
   limit of P3 / P4 / P5 (2.2).

---

## Open questions

| # | Question | Settled by |
|---|---|---|
| Q1 | GPU memory and time limits of the training cluster | D8 (user / platform) |
| Q2 | Length distribution of target bridges in pixels at the chosen GSD: how often > 480 px (DFL P5-only) and > 900 px | E1 |
| Q3 | How often the deck is wider than the span | E1 |
| Q4 | Bridge AP of `yolo11s-obb` and `yolo26s-obb` on OAM (zero-shot) and on DOTA val | E3 |
| Q5 | Do YOLO11 boxes shorten long bridges (clamped P3/P4 targets) in practice? | E4, E6 (length ratio per bin) |
| Q6 | Retention on DOTA bridges per freeze value | E5 |
| Q7 | PSeq-Net architecture and numbers (paper not read: MDPI 403, PDF > 10 MB) | read the paper |
| Q8 | RiO-DETRv2: bridge AP, ONNX graph on plain onnxruntime CPU, time per window | its export script + `inference.md` method |
| Q9 | RTMDet-R: can the network be exported without custom ops (NMS in numpy)? | MMDeploy check, only if RTMDet-R is wanted |

---

## Sources

Local code (Ultralytics 8.4.202 in `HOTOSM/.venv/Lib/site-packages/ultralytics`):
`cfg/models/{v8,11,12,26}/*obb*.yaml`, `cfg/models/26/yolo26-p2.yaml`, `yolo26-p6.yaml`, `cfg/default.yaml`,
`cfg/datasets/DOTAv1.yaml`, `nn/modules/head.py`, `nn/modules/block.py`, `nn/tasks.py`, `utils/loss.py`, `utils/tal.py`,
`utils/metrics.py`, `engine/trainer.py`, `models/yolo/obb/train.py`, `models/yolo/detect/train.py`, `data/split_dota.py`,
`data/augment.py`. Also `fair_models/swimming_pool/spd-hot/src/spd_hot/{train,params,export}.py`,
`HOTOSM_helper_libraries_summary_and_lessons.md`,
`.claude/skills/{model-type-workflow,finetune-workflow}/SKILL.md`, `bd-hot/docs/research.md`.

Ultralytics at tag `v8.4.124` (raw.githubusercontent.com): `ultralytics/cfg/default.yaml`, `ultralytics/nn/tasks.py`,
`ultralytics/models/yolo/obb/train.py`. PyPI JSON for release dates. GitHub API `ultralytics/assets` release `v8.4.0` for
checkpoint sizes.

Measurement scripts (scratchpad `...\scratchpad\models\`, outputs next to each): `build_obb_models.py`,
`obb_loss_and_assignment.py`, `obb_p2_p6.py`, `freeze_shares.py`.

Web:

- Ultralytics docs: [OBB task (YOLO26)](https://docs.ultralytics.com/tasks/obb/), [YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/); release notes [8.4.175](https://newreleases.io/project/pypi/ultralytics/release/8.4.175)
- RiO-DETR: [arXiv 2603.09411](https://arxiv.org/abs/2603.09411) (Table 1, single-scale, per-class AP incl. YOLO26-obb, RTMDet-R, PPYOLOE-R), [code](https://github.com/RicePasteM/RiO-DETR), [RiO-DETRv2](https://github.com/RicePasteM/RiO-DETRv2)
- O2-RTDETR / O2-DEIM: [arXiv 2603.15497](https://arxiv.org/abs/2603.15497)
- [LSKNet](https://github.com/zcablii/LSKNet), [Strip R-CNN](https://github.com/YXB-NKU/Strip-R-CNN), [PKINet](https://github.com/NUST-Machine-Intelligence-Laboratory/PKINet), [LEGNet](https://github.com/lwCVer/LEGNet)
- Fourier Angle Alignment: [arXiv 2602.23790](https://arxiv.org/html/2602.23790v2), [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Gu_Fourier_Angle_Alignment_for_Oriented_Object_Detection_in_Remote_Sensing_CVPR_2026_paper.html)
- GLH-Bridge / HBD-Net: [arXiv 2312.02481](https://arxiv.org/abs/2312.02481), [code](https://github.com/Luo-Z13/GLH-Bridge-Code); PSeq-Net: [MDPI](https://www.mdpi.com/2072-4292/18/21/3644) (not read, 403)
- Numbers carried over from `research.md` 5.1-5.2 (Oriented R-CNN, RTMDet-R multi-scale, LSKNet, Strip R-CNN, GLH-Bridge results) with their sources there.
