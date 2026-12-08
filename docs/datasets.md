# Datasets for bridge detection with oriented boxes

Research for `bd-hot`, topic **data**. It builds on `docs/research.md` sections 3 and 4, goes deeper, and corrects them where
needed (each correction is marked **Correction**). Research only: nothing was downloaded or installed. Written 2026-11-25/26.

Tags:

- **[V]** verified in a primary source (URL or `file:line` given);
- **[M]** measured by me (script named; scripts are in the session scratchpad, listed under Sources);
- **[I]** inferred by simple arithmetic from verified figures (the arithmetic is shown);
- **[P]** a proposal;
- **[?]** open, with what settles it.

---

## Summary

1. No drone dataset of road or river bridges with oriented labels was found [V absence]. GLH-Bridge stays the pretraining set: its files are **55.9 GB, not 103 GB**, and test labels are private (4,807 labelled images) [V].
2. DOTA's 3,760 / 21,433 bridges include unreleased test labels; GLH-Bridge counts **2,541 / 3,043** (v1.0 / v2.0) [V, I].
3. Production data is OAM + OSM. A nine-AOI pilot found 2-583 bridge ways per AOI under eligible imagery, up to 82% footways
   (Cox's Bazar), and a third under 10 m long, which favours `model_gsd_m` = 0.3 m [M].
4. fAIr datasets built from OSM bridge ways are **lines**: the pack must accept lines and `bd-hot` must box them [V, P].
5. Measured deck widths exist (US NBI item 52 with a culvert flag, Dutch BGT decks, French LiDAR HD code 17 and FRACTAL); fit
   the width rule on them. FLAIR-HUB shows bridges but labels none [V].
6. Fords and culverts are common confusers (Africa: 1.75 and 0.34 per bridge way), and tagging differs by mapping project, so
   tests use whole held-out AOIs with hand-checked labels [V, M, P].

---

## 1. What a dataset must give us

| Need | Why | Consequence |
|---|---|---|
| Oriented boxes, or geometry an oriented box can be made from (deck polygon, axis line + width) | The model is Ultralytics OBB: one line `class x1 y1 x2 y2 x3 y3 x4 y4`, normalised [V] `ultralytics/data/converter.py:537-541` | Points (NBI) and image-level tags are not labels, only sampling aids |
| RGB | fAIr is RGB only [V] `fAIr-models/docs/contributing/model.md:59-62` | Drop NIR (FLAIR, FRACTAL-IRGB, NAIP); grey GF-2/JL-1 images in DOTA are a domain risk |
| Georeferencing | Needed to become a fAIr dataset: `OAM-{x}-{y}-{z}.tif` chips + GeoJSON labels [V] dataset-onboarding-workflow skill §4; register-dataset skill §0 | Non-georeferenced sets (DOTA, DIOR-R, GLH-Bridge as far as known) are **pretraining only** |
| GSD near serving GSD | Serving is zoom 14-22; the model works at one `model_gsd_m` (research.md §7) | Sets coarser than ~1 m (BridgeDetV1 2-6 m, DIOR-R's coarse images up to 30 m) add little [P] |
| Global South scenes, small rural and foot bridges | The target domain (research.md §1, risk 2) | Only OAM + OSM covers it; everything else is pretraining or a sanity benchmark |

**fAIr dataset contract** [V]. The dataset STAC schema in the checked-out `fAIr-models` is
`fair/schemas/v1.0.0/dataset/schema.json` (on `develop`, `cef0147`, and on `origin/main`); it requires `title, description,
label:type, label:tasks, label:classes, keywords, fair:user_id, version, deprecated, providers` (lines 22-33) and the assets
`labels` plus `chips` or `chips-<input>` (lines 40-70). **Correction to the brief:** no `v1.1.0` schema exists in the local
checkout or on `origin/main` / `origin/develop` (`git ls-tree`, 2026-11-25). OSM labels are filtered by the pack's
`fair:osm_tags`; custom labels are passed with `--labels labels.geojson --labels-license <SPDX>`, each feature naming its
class in a `class` property [V] `model.md:143-146`.

---

## 2. Public datasets with a bridge class

### 2.1 Overview

"Bridges" counts objects with released labels where the source says so. "Geo" = georeferenced images released.

| Dataset (year) | Imagery, GSD | Image size | Bridges | Annotation | Geo | Licence (as stated) | Download, size | Use for bd-hot |
|---|---|---|---|---|---|---|---|---|
| **GLH-Bridge** (TPAMI 2024) | Google Earth + Mapbox, 0.3-1.0 m | 2,048²-16,384² px; >1,000 images above 8,000² | **59,737** in 6,000 images (3,613 / 1,194 / 1,193 train/val/test) | OBB (4 points, clockwise) + HBB | No evidence [?] | HF card `mit`; paper and project page state none | HF `ll-13/GLH-Bridge`: 55.9 GB (train 34.2 GB, val 11.1 GB, test 10.6 GB images; labels 0.8 + 0.3 MB); Baidu | **Main pretraining set** |
| **DOTA v1.0 / v1.5 / v2.0** | Google Earth 0.1-4.5 m, GF-2 0.81 m (grey), JL-1 0.72 m (grey), CycloMedia aerial 0.1 m | 800-20,000 px | 3,760 / 3,804 / 21,433 in all splits, test included; GLH-Bridge counts **2,541 (v1.0) and 3,043 (v2.0)**, probably the released splits [I] | OBB (DOTA txt) | No | "academic purposes only, … any commercial use is prohibited"; Google Earth terms | Google Drive / Baidu (v1); v2 extra on Baidu/OneDrive | Already inside the Ultralytics DOTAv1 checkpoints; optional extra pretraining |
| **DIOR-R** (2022) | Google Earth, 0.5-30 m | 800² | **4,000** in 1,576 images | OBB | No | "freely available under the CC BY-NC 4.0 license agreement" | Google Drive / Baidu | Extra pretraining (filter by GSD if known) |
| **FAIR1M** (2021) | Gaofen + Google Earth, 0.3-0.8 m | 1,000²-10,000² | **1,008** in 581 images | OBB ("Bridge" under road group) | Official: [?] | Official terms not found; HF mirror `blanchon/FAIR1M` says `unknown` and holds 1,732 of 15,000 images | gaofen-challenge.com (registration) | Small; optional |
| **STAR** (2024) | Google Earth, 0.15-1.0 m | 512×768 to 27,860×31,096 | `bridge` is one of 48 classes; count not published in the text [?] | OBB (+ relations) | [?] | HF card `apache-2.0`; paper states none | HF `Zhuzi24/STAR` (~131 GB repository storage, split 7z) | Possible extra pretraining; scenes chosen around bridges, dams, ports |
| **BridgeDetV1** (JSTARS 2021) | GF + Google Earth, 2-6 m | 668²-1,000² | 8,371 in 4,972 images (GLH table); "5,000 images" in the paper | OBB + HBB | No | none stated; repo has no licence file | Google Drive folder from `whughw/BridgeDet` | Too coarse; skip |
| **HRRSD** | Google Earth, 0.15-1.2 m | 152²-10,569² | 4,570 | HBB | No | [?] | — | HBB only; skip |
| **NWPU VHR-10** | multi-source, 0.08-2 m | ~500-1,100 px | 124 | HBB | No | CC BY-NC 4.0, "research purposes only" | OneDrive / Baidu | Too small; skip |
| "Bridges Dataset" (UFMG) | Google Earth, 0.5 m | 4,800×2,843 | 322 in 208 images | HBB | No | [?] | patreo.dcc.ufmg.br | Skip |
| **iSAID** | the DOTA v1.0 images (2,806) | as DOTA v1.0 | bridge class; count not tabulated | instance polygons | No | none stated in the paper | — | Same images as DOTA; polygons would give tighter boxes, but no new scenes |
| **SpaceNet 3 / 5** roads | WorldView-3, 0.3 m pan-sharpened | 400 m tiles (≈ 1,333 px at 0.3 m [I]) | road lines with `bridge_type` (1 bridge, 2 not, 3 unknown) in SN3; count [?] | lines | **Yes** (GeoTIFF + GeoJSON) | CC BY-SA 4.0 | AWS `s3://spacenet-dataset/` | Georeferenced lines in Khartoum and Shanghai (SN3), Mumbai if SN5 has the flag; needs a width rule |
| **CODrone** (2025, UAV) | drone, 3840×2160, 30/60/100 m altitude | 3840×2160 | 408 (180 / 77 / 151) but "pedestrian overpasses, not vehicular bridges" | OBB | No | CC BY-NC-SA 4.0 | Google Drive | Not our object; at most a footbridge sanity check |
| **AFID** (Purdue 2022, UAV) | drone 2K/2.7K, "multiple camera perspectives", Wabash River and Wildcat Creek (Indiana) | 2K-2.7K | `Bridge` is one of 8 classes; bridge images in separate folders; count [?] | per-pixel masks | No | "Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)" | PURR DOI 10.4231/B129-XD47, 826 MB | The only drone river-bridge set found; masks → boxes possible on nadir frames; small |
| SODA-A, xView, UAVid | — | — | **no bridge class** | — | — | — | — | — |

**GLH-Bridge licence, re-checked 2026-11-30** [V unless marked]:

- HF card (`ll-13/GLH-Bridge`, commit `0fbe6f9`, not gated): `license: mit`, no other terms.
- Project page (`luo-z13.github.io/GLH-Bridge-page/`): download links (Baidu, HF) and Codabench only; no licence or terms text.
- Paper (arXiv 2312.02481v1): no dataset licence or usage terms; imagery from "Google Earth and MapBox", downloaded with
  Google Earth.
- A secondary source (VesselBench-800K paper, arXiv 2609.37003) says GLH-Bridge is "academic research only"; not found in
  any primary source [?].
- Google Earth End User Additional Terms (modified 2025-06-04): no copying of content unless the permissions page or law
  (fair use) allows it; no mass downloading or bulk feeds; no using Google Earth to create or augment mapping-related
  datasets. Mapbox imagery terms not checked [?].
- Reading [I]: the authors' MIT tag can only cover what they own (the labels, the packaging); the imagery rights stay with
  Google / Mapbox and their providers. This is the same situation as the DOTA checkpoint bd-hot already starts from (Google
  Earth imagery, "academic purposes only"). Local research and pretraining fall under the user's acceptance of
  non-commercial / academic terms; whether weights pretrained on it may ship in a fAIr pack whose output feeds OSM is a policy
  question for HOT (OSM does not accept data derived from Google imagery), to be settled once for DOTA and GLH together.

Sources: GLH-Bridge [arXiv 2312.02481 (HTML)](https://arxiv.org/html/2312.02481) and its Table 1
([ar5iv](https://ar5iv.labs.arxiv.org/html/2312.02481)), [HF card](https://huggingface.co/datasets/ll-13/GLH-Bridge), HF tree API
(sizes), [project page](https://luo-z13.github.io/GLH-Bridge-page/); DOTA [dataset page](https://captain-whu.github.io/DOTA/dataset.html)
and [DOTA v2 paper, Tables 1, 2, 5](https://ar5iv.labs.arxiv.org/html/2102.12219); DIOR/DIOR-R and NWPU
[G. Cheng's page](https://gcheng-nwpu.github.io/); FAIR1M [HF mirror card](https://huggingface.co/datasets/blanchon/FAIR1M);
STAR [paper](https://arxiv.org/html/2406.09410v3), [project page](https://linlin-dev.github.io/project/STAR.html), HF API;
BridgeDet [repo](https://github.com/whughw/BridgeDet); iSAID [paper](https://ar5iv.labs.arxiv.org/html/1905.12886); SpaceNet
[paper, Appendix B](https://ar5iv.labs.arxiv.org/html/1807.01232), [SN5 page](https://spacenet.ai/sn5-challenge/); CODrone
[paper](https://arxiv.org/html/2504.20032v1), [repo](https://github.com/AHideoKuzeA/CODrone-A-Comprehensive-Oriented-Object-Detection-benchmark-for-UAV);
AFID [PURR](https://purr.purdue.edu/publications/4105/about); SODA-A [paper](https://ar5iv.labs.arxiv.org/html/2207.14096). All [V]
unless a cell says [?].

### 2.2 Notes and corrections to research.md §4.1

**GLH-Bridge** [V unless marked]

- **Correction (size).** research.md says "~103 GB". That is the HF repository's `usedStorage` (103,411,556,153 bytes, which
  counts history). The current files total **55.9 GB**: `train_image.tar.gz` 34,167,212,261 B, `val_image.tar.gz`
  11,128,869,268 B, `test_image.tar.gz` 10,574,487,637 B, `train_label.tar.gz` 775,068 B, `val_label.tar.gz` 273,697 B
  (HF tree API, sha `0fbe6f9`, last modified 2024-06-15). Train + val with labels = **45.3 GB**.
- **Test labels are not on HF** (no `test_label` file). The project page links a Codabench competition (3371) for the test
  set. So the usable labelled set is train + val: 4,807 images. Bridges per split are not published [?] (counting the two
  small label tarballs settles it; they are 1 MB, but they are part of the dataset, so ask first).
- **Sampling used the US National Bridge Inventory (NBI)** for US windows, city-based sampling elsewhere, and deliberate
  negatives "from areas with fewer bridges, such as rural areas, islands, and deserts". Collected 2019-2022, "over 400
  cities or regions" on six continents.
- **Annotation.** Manual, RoLabelImg, four clockwise corners; minimum labelled length 12 px; length bins (0,50], (50,200],
  (200,800], (800,16384] px.
- **Georeferencing: no evidence.** Neither the paper, the HF card nor the project page mentions coordinates [?]. Treat it as
  pretraining only. Settled by opening one image file header (ask before downloading a tarball, or check whether a single
  image can be streamed).
- **Licence.** HF card `license: mit` (not gated). The paper and the project page state no licence. The imagery is Google
  Earth and Mapbox, whose own terms apply. Recorded; acceptable under the user's non-commercial acceptance.
- **Format.** Images are in tarballs (HF calls it "webdataset"; the viewer fails on 961 MB row groups). The label format is
  not documented on the card [?]. The paper says the corners were drawn in RoLabelImg and stored as `x1,y1,…,x4,y4`; the
  file layout (XML or DOTA-style text) is settled only by opening the label tarball.

**DOTA**

- **Correction (counts).** research.md gives 3,760 / 21,433 bridges (v1.0 / v2.0). Those are DOTA's Table 5 totals over **all**
  splits, including test sets whose labels are never released (v2.0 test-dev and test-challenge alone hold 1,443,983 of its
  1,793,658 instances). GLH-Bridge's Table 1 gives **2,541 bridges in 288 images (v1.0)** and **3,043 in 382 images (v2.0)**.
  The table does not say which splits it counts; that these are the released train + val bridges is my reading [I], and
  counting `bridge` lines in the released label files settles it [?]. Either way, the usable number is far below 3,760 /
  21,433.
- **Grey images.** GF-2 and JL-1 images are panchromatic. If DOTA is ever used directly, drop or flag them (`imagesource`
  in the label header).
- **Converter.** Ultralytics ships `convert_dota_to_yolo_obb` (`ultralytics/data/converter.py:467`, bridge = class 8 at line
  511; header lines with fewer than 9 fields are skipped, the `difficult` flag is ignored) and DOTA tiling `split_trainval`
  (`ultralytics/data/split_dota.py:272`, crop 1024, gap 200, `iof_thr=0.7` at line 156) [V, Ultralytics 8.4.202 in
  `HOTOSM/.venv`].

**DIOR-R.** 4,000 bridges in 1,576 images (GLH Table 1). GSD spans 0.5-30 m; per-image GSD is not in the labels as far as
found [?], so coarse images cannot be filtered out without measuring object sizes. **Licence confirmed** on the authors'
page: "Both of the two datasets are freely available under the CC BY-NC 4.0 license agreement" (DIOR and DIOR-R).

**FAIR1M.** 1,008 bridges in 581 images. The official licence was not found (searches did not return the gaofen-challenge.com
terms); the HF mirror's card says `unknown` and holds only 1,732 of 15,000 training images. Low value: skip unless GLH-Bridge
turns out insufficient.

**SpaceNet.** The SN3 label schema (paper Appendix B) has `bridge_type` coded (a) Bridge, (b) Not a bridge, (c) Unknown, next
to `road_type`, `paved`, `lane_number`. SN3 cities: Las Vegas, Paris, Shanghai, Khartoum (8,676.6 km of roads). SN5 adds
Moscow, Mumbai, San Juan; whether SN5 labels carry `bridge_type` is not stated on its page [?] (settled by reading one SN5
GeoJSON property list). **Use:** the only georeferenced, non-OSM, bridge-flagged lines in Africa/Asia cities; same width
problem as OSM; share-alike licence. Low priority.

**STAR.** `bridge` is a class (also `boarding_bridge`, `gravity_dam`, `ship_lock`, useful hard-negative classes). Per-class
counts are only in a figure [?].

**No drone (UAV) dataset of road or river bridges with oriented labels** was found in this pass either (searches: "UAV bridge
detection dataset", "drone bridge dataset", "bridge detection dataset 2025", "oriented object detection dataset 2025"). UAV
"bridge" datasets found are inspection sets (cracks, bearings: COCO-Bridge, GYU-DET, Kansas SMART) or CODrone's pedestrian
overpasses. AFID is the only nadir-capable drone set with a bridge class, as masks. Newer OBB work (e.g. OpenRSD, ICCV 2025)
**benchmarks on** GLH-Bridge rather than adding a dataset [V search results, 2026-11-25].

---

## 3. National open data: orthophotos paired with bridge geometry

These are georeferenced, so they can become fAIr-layout datasets (chips + GeoJSON) and serve as **extra training data with
true deck geometry** and as a **width model** source. They are European or North American, so they do not replace OAM + OSM.

### 3.1 Netherlands: PDOK aerial ortho + BGT bridge decks

| Item | Value |
|---|---|
| Imagery | PDOK "Luchtfoto Beeldmateriaal" RGB; 2026 national HR at **8 cm** in the web services (7.5 cm captured; 5 cm in parts); also 25 cm. WMTS `service.pdok.nl/hwh/luchtfotorgb/wmts/v1_0` [V] |
| Imagery licence | **CC-BY 4.0** for the webservices of the 2026 5 cm / 8 cm RGB open data [V] [data.overheid.nl 77581](https://data.overheid.nl/dataset/77581-luchtfoto-beeldmateriaal-2026-5cm---8cm-rgb-open-data); check per year (the 2014 set says "unknown") |
| Bridge geometry | BGT collection **`overbruggingsdeel`** (OBD), polygons: "Onderdeel van een beweegbare of vaste verbinding tussen twee punten, die door water, een weg of anderszins gescheiden zijn, dat essentieel is voor de constructie." Attribute `type_overbruggingsdeel` ∈ {`dek`, `landhoofd`, `pijler`, `sloof`, `pyloon`, …}; `overbrugging_is_beweegbaar`; `relatieve_hoogteligging` [V] PDOK OGC API `api.pdok.nl/lv/bgt/ogc/v1/collections/overbruggingsdeel` |
| Related | `kunstwerkdeel` (vlak / lijn / punt): retaining walls, **`duiker` (culvert)**, locks: a ready-made hard-negative source [V] PDOK collection descriptions |
| Licence | BGT: **CC-BY 4.0** ("de licentie op de BGT is CC-BY") [V] [data.overheid.nl 43122](https://data.overheid.nl/en/dataset/43122-basisregistratie--grootschalige-topografie--bgt---donl-); municipal copies (Utrecht) are CC0 |
| Scale / accuracy | "1:500 tot 1:5.000" [V] same page |
| Access | OGC API Features (paged GeoJSON, bbox filter), download API, vector tiles [V] |

**Measured sample** [M] `bgt_deck_sample.py` (three boxes of 0.03° × 0.02°, about 2.0 × 2.2 km; oriented envelope of each `dek`
polygon in EPSG:28992):

| Box | OBD features | `dek` polygons | Deck long side p10 / p50 / p90 (m) | Deck short side p10 / p50 / p90 (m) |
|---|---|---|---|---|
| Friesland, rural (Grou) | 49 | 13 | 7.0 / 12.5 / 14.8 | 0.8 / 1.8 / 4.0 |
| Utrecht, city centre | 660 | 421 | 2.6 / 10.6 / 35.2 | 1.3 / 5.7 / 19.1 |
| Gelderland, rural (Achterhoek) | 16 | 14 | 5.1 / 8.6 / 14.0 | 1.5 / 3.0 / 6.5 |

Reading: rural Dutch decks are **small (median 9-13 m long, 2-3 m wide)**, the size of a footbridge or farm bridge, which is
close to the target class. In cities a deck is often split into several polygons (421 in 4.5 km²), so polygons must be
**merged per structure** (union of touching `dek` parts) before making a box [P]. Many rural features have no type (27 of 49
in Friesland): keep only `dek` [P].

**Use** [P]: a few hundred rural km² give thousands of small decks with true outlines → the **deck width model** (width
against road class, by joining OSM ways to decks) and a clean small-bridge training set at 8 cm, resampled to `model_gsd_m`.
Caveat: the ortho is not a true ortho for elevated decks [?] (measure lean on a sample, as for France).

### 3.2 Switzerland: SWISSIMAGE + swissTLM3D

| Item | Value |
|---|---|
| Imagery | SWISSIMAGE 10 cm RGB orthomosaic, three-year update cycle [V] [swisstopo](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10) |
| Licence | Free Open Government Data since 1 March 2021; any use, **source must be named** [V] [terms](https://www.swisstopo.admin.ch/en/terms-and-conditions), [opendata.swiss](https://ckan.opendata.swiss/dataset/swissimage-10-cm-digitale-orthophotomosaik-der-schweiz) |
| Bridge geometry | swissTLM3D 2.4 roads and railways (3-D lines, LV95), accuracy 0.2-1.5 m for well-defined features [V] [product page](https://www.swisstopo.admin.ch/en/landscape-model-swisstlm3d). The bridge flag is expected as the `KUNSTBAUTE` attribute of `TLM_STRASSE` / `TLM_EISENBAHN` (values such as Brücke, gedeckte Brücke) [?]: the public `swisstlm3d-strassen` map layer does not expose it (geo.admin.ch API field list), so read the swissTLM3D 2.4 Objektkatalog to confirm |
| Bridge outlines | none found; boxes need a width rule, as for OSM |

**Use** [P]: Switzerland has many timber and **suspension footbridges** (hiking), the one European source of that type. Lines
only, so it does not help the width model. Medium priority, after the Netherlands.

### 3.3 France: BD ORTHO, BD TOPO, FLAIR-HUB, FRACTAL and LiDAR HD

The user notes that FLAIR-HUB "has bridges". Precisely: **bridges are visible in its imagery, but not labelled.**

**FLAIR-HUB** (`IGNF/FLAIR-HUB`) [V, coordinator 2026-11-25: HF API listing of 885 files, raw card, GitHub configs]

- Files per domain: `AERIAL-RLT_PAN`, `AERIAL_LABEL-COSIA`, `AERIAL_RGBI`, `ALL_LABEL-LPIS`, `DEM_ELEV`,
  `SENTINEL1-ASC/DESC_TS`, `SENTINEL2(-3A)_TS`, `SENTINEL2(-3A)_MSK-SC`, `SPOT_RGBI`, plus `data/GLOBAL_ALL_MTD.zip` (2.11 GB,
  the footprints).
- No file name, no config (`configs/train/config_supervision.yaml`, `configs/config_zonal_detection.yaml`) and no card text
  mentions bridge or "pont". COSIA classes 0-18 have no bridge class.
- Imagery: 20 cm RGBI (drop NIR), 512 × 512 px patches (102.4 m), 2,822 ROIs, 2,528 km², metropolitan France, 2017-2022,
  EPSG:2154, Etalab 2.0 (research.md §4.3 [V]).
- **Labels must come from elsewhere:** BD TOPO `construction_surfacique` nature "Pont" (deck outline), `construction_lineaire`
  nature "Pont" (axis), or OSM, overlaid in EPSG:2154 (research.md §4.3).
- **How many bridges fall in FLAIR-HUB: not measured.** Expected order of magnitude, if bridges were spread uniformly
  [I]: France OSM ≈ 289,507 `bridge=yes` over ≈ 544,000 km² ≈ 0.53 per km²; × 2,528 km² ≈ **1,300 bridge ways**. ROIs were
  chosen for land cover, not bridges, so the real count may differ either way. Settle by intersecting BD TOPO or OSM bridges
  with the footprints. [P] A cheap measured sample: one domain's COSIA label zip (e.g. `D004-2021`, 32 MB) holds georeferenced
  masks, so its patch footprints could be read without the 2.1 GB `GLOBAL_ALL_MTD.zip` (ask before downloading).

**FRACTAL / FRACTAL-IRGB** (`IGNF/FRACTAL`, `IGNF/FRACTAL-IRGB`) [V HF card + API]

| Item | Value |
|---|---|
| Content | 100,000 aerial LiDAR (LiDAR HD) patches of 50 × 50 m (80k / 10k / 10k), 250 km² sampled from 17,280 km², five domains in southern France ≥ 100 km apart |
| Classes | other, ground, vegetation, building, water, **bridge**, permanent structures; bridge = 0.1% / 0.1% / 0.2% of points (train / val / test) |
| Imagery | points colourised from ORTHO HR 0.2 m (NIR, R, G, B); `FRACTAL-IRGB` holds the 250 × 250 px orthoimages of each patch |
| Licence | Etalab 2.0 (both) |
| Size | FRACTAL 81.6 GB (HF `usedStorage` 81,579,278,434 B); FRACTAL-IRGB 14.2 GB (`usedStorage` 14,229,239,126 B) |

**Use** [P]: rasterise bridge points per patch → deck footprint → oriented box with a **true width**, aligned to the IRGB
tile. Patches are only 50 m, so long bridges are cut; best used for the width model and for short bridges. Check deck lean
(ORTHO HR is not a true ortho).

**LiDAR HD classified point clouds (national)** [V]: IGN's class list has **code 17 "Tablier de pont" (bridge deck)**, renamed
from "Pont" in the September 2023 spec revision, plus 66 "points virtuels (points sous ponts)"; ASPRS 17 "Bridge Deck" maps to
it ([DC LiDAR HD 1.0, 2024](https://geoservices.ign.fr/sites/default/files/2024-09/DC_LiDAR_HD_1-0.pdf), §4.2.8.5;
[product sheet](https://geoservices.ign.fr/sites/default/files/2024-11/Fiche_produit_Nuages-de-points-LiDAR.pdf)). Open data
([data.gouv.fr](https://www.data.gouv.fr/fr/datasets/lidar-hd/)). So **accurate deck outlines can be derived anywhere the
classified tiles exist** and paired with BD ORTHO 20 cm (Etalab 2.0), including the overseas départements if covered.
Coverage of classified tiles by 2026 [?] (settled by the IGN coverage map).

**IGNF/FLAIR_1_osm_clip** [V coordinator]: FLAIR #1 patches with OSM reverse-geocoding metadata; `metadata.address.bridge`
is a name string at the patch centroid, not geometry. At most a weak image-level hint. Not a label source.

**Ranking within France** [P]: (1) LiDAR HD code 17 + BD ORTHO (true decks, any region, incl. overseas if covered);
(2) BD TOPO `construction_surfacique` "Pont" + BD ORTHO; (3) FRACTAL (ready-made, but 50 m patches); (4) FLAIR-HUB (bridges
visible, labels to be added; useful only if FLAIR-HUB's multi-modal context is wanted, which fAIr cannot use).

### 3.4 Flanders: orthophotos + GRB `Knw1` overbrugging

| Item | Value |
|---|---|
| Bridge geometry | GRB object `Knw` (kunstwerk), polygon; **`Knw1` "overbrugging"**: the edge "follows the outer edge of the deck"; piers separate as `Knw5`; culverts, headwalls and sluices are **not** recorded as kunstwerk [V] [GRB object handbook, Knw](https://www.vlaanderen.be/digitaal-vlaanderen/onze-diensten-en-platformen/basiskaart-vlaanderen-grb/objectenhandboek-basiskaart-vlaanderen-grb/kunstwerk-knw) |
| GRB licence | "Gratis open data licentie Vlaanderen v1.02", attribution "Bron: Grootschalig Referentie Bestand Vlaanderen, Digitaal Vlaanderen"; compatible with CC BY [V] [licence PDF](https://assets.vlaanderen.be/image/upload/v1681976168/GRB_open_data_licentie_fwbc3o.pdf) |
| Imagery | large-scale winter orthomosaics, 10-20 cm; mid-scale 25 cm; offered free as open data; the mid-scale 2025 release names the Flemish Open Data licence v1.2; the large-scale product's licence wording was not confirmed [?] [V] [Digitaal Vlaanderen](https://www.vlaanderen.be/digitaal-vlaanderen/onze-diensten-en-platformen/luchtopnamen) |

**Use** [P]: a second deck-outline source like the BGT. Lower priority than the Netherlands (smaller area, same landscape).

### 3.5 United States: NAIP + National Bridge Inventory (new; not in research.md)

| Item | Value |
|---|---|
| Imagery | NAIP, 4-band (R, G, B, NIR) aerial, mostly **60 cm** since 2018, 30 cm in some states and years; COGs on Planetary Computer and AWS [V] [AWS registry](https://registry.opendata.aws/naip/), [Planetary Computer](https://planetarycomputer.microsoft.com/api/stac/v1/collections/naip) |
| Imagery licence | Public Domain (Planetary Computer); "Public Domain with Attribution" (AWS registry) [V] |
| Bridge data | FHWA **National Bridge Inventory**, annual ASCII files: item 16 latitude, 17 longitude, 43A/43B material and type of design, 48 maximum span length, **49 structure length**, 51 roadway width curb-to-curb, **52 deck width out-to-out**, 32 approach roadway width, 6 features intersected, 7 facility carried, 28A lanes on structure [V] [record format](https://www.fhwa.dot.gov/bridge/nbi/format.cfm). Item 52 is coded XXX.X (tenths of a metre) [V] [Mississippi guide](https://osarc.ms.gov/Docs/other/Guide%20to%20NBI%20Items%20in%20AssetWise%202021-07-01.pdf); **43B = 19 is "culvert"** [V] [SNBI code mapping](https://www.fhwa.dot.gov/bridge/snbi/codemapping.cfm) |
| Licence | US federal data; also on data.gov as CSV/GeoJSON [V] [catalog](https://catalog.data.gov/dataset/national-bridge-inventory-d7f86); exact licence wording [?] |
| Geometry | **points only**; position precision varies [?] |

**Why it matters** [P]: NBI is the largest open table of **measured deck widths and lengths** (with lanes, design type and
the feature crossed), and it marks **culverts** (43B = 19) that look like bridges. Joined to OSM bridge ways (nearest way
within a few tens of metres whose `layer`/`bridge` matches), it fits the **width model** of research.md §3.3 directly, with
lanes and road class as predictors, without drawing anything. NAIP then gives an RGB 60 cm training set with OSM-way axes and
NBI-measured widths, and a culvert hard-negative set. GLH-Bridge used NBI for exactly this sampling. Domain: US rural roads,
not Global South; use for the width model and for pretraining, not for the test.

### 3.6 Other national sources (not checked in depth)

| Country | Imagery | Bridge geometry | Status |
|---|---|---|---|
| Denmark | GeoDanmark orthophotos, 12.5 cm (Dataforsyningen) | GeoDanmark objects | Licence and the bridge object were **not** verified [?] (searches found no specification text) |
| Spain, Poland, Finland, Estonia, Japan | national orthophotos, several open | national topographic bridge layers | Not checked [?]; only worth it if the Netherlands, France and the US prove insufficient |

---

## 4. OAM + OSM: the production data

The production model must be fine-tuned and tested on OAM imagery with OSM labels, because that is what fAIr users train on
and serve. Everything in sections 2 and 3 is pretraining or auxiliary.

### 4.1 What the platform gives a bridge dataset [V]

- **OAM catalogue.** STAC API `https://api.imagery.hotosm.org/stac`, collection `openaerialmap` (the one `spd-hot` uses).
  Item properties seen (one item, 2026-11-25): `gsd`, `license`, `datetime`, `oam:platform_type` (`uav`, `aircraft`,
  `satellite`), `oam:footprint_area` (m²), `oam:footprint_source`, `oam:producer_name`; assets `visual` (display COG),
  `original`, `mbtiles`, `pmtiles`, `thumbnail` [M] API call. The search returns no `numberMatched`, so the catalogue size is
  not known from one call [?].
- **Licences.** Eligible: `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-NC-4.0` (`spd-hot` `select_global_pool_aois.py:44`). Some items
  carry **no licence** (`null`): 15 of 22 in Dar es Salaam, 6 of 13 at Banepa [M] pilot (4.6). Treat them as ineligible
  until the licence is known.
- **OSM labels in fAIr are filtered by tag with OR across keys, for one geometry type per dataset.** `osm_filters` builds
  `{"tags": {geometry_type: {"join_or": ...}}}` [V] `fAIr-models/fair/datasets.py:67-70`; labels keep the matched keys and
  the full `tags` [V] `fair/datasets.py:85-91`. So a filter `bridge=[...]` also returns aqueducts, pipelines and
  boardwalks; the library must filter by `highway`/`railway` itself from `tags`.
- **A dataset built from OSM bridge ways is made of LINES.** A model accepts other label geometries than its output keyword
  only if it lists them in `fair:label_geometry_types` (example `["point", "polygon"]` in `deepforest_tree`) [V]
  `model.md:945-959`, `fair/stac/validators.py:245-251`. **Consequence** [P]: the bridge pack should declare
  `"fair:label_geometry_types": ["polygon", "line"]` and class `fair:osm_tags` `{"bridge": [...], "man_made": ["bridge"]}`,
  and `bd-hot` must turn line labels into boxes at training time (width rule, 4.4). This confirms research.md §13
  (`dataset.py`: "labels (polygons and lines)").

### 4.2 Bridge types in the target regions [V taginfo, 2026-11-25]

Highway class of `bridge=yes` ways (share of all `bridge=yes` ways in the region; Geofabrik regional taginfo, world from
taginfo.openstreetmap.org):

| Region | `bridge=yes` ways | Foot-type (footway, path, steps, pedestrian, cycleway, bridleway) | `track` | `unclassified` + `residential` | railway | `width` tagged | `man_made=bridge` per bridge way [I] |
|---|---|---|---|---|---|---|---|
| World | 7,185,759 | 18.0% | 7.4% | 24.5% | 8.1% | 1.9% | 4.7% (335,564 / 7.19 M) |
| Africa | 235,621 | 12.4% | 5.3% | 34.3% | 4.7% | 1.0% | 0.78% |
| Asia | 3,149,275 | 10.0% | 4.3% | 30.8% | 6.9% | 0.8% | 2.1% |
| South America | 294,919 | 14.1% | 5.3% | 37.1% | 4.3% | 1.5% | 2.8% |
| Central America | 41,319 | 14.9% | 4.3% | 31.4% | 4.1% | 1.0% | 3.2% |

- **Footbridges are 10-15% of bridge ways in the target regions**; rural road classes (`unclassified`, `residential`,
  `track`) another 35-42%. The world foot-type share is higher (18%).
- **Outlines are rare where we need them**: one `man_made=bridge` per 128 bridge ways in Africa [I from the table]. The
  width rule (4.4), not outlines, will make most boxes.
- **Structure types** (`bridge:structure`, world ways): beam 134,643; arch 14,207; truss 6,573; **suspension 5,151;
  simple-suspension 4,166**; humpback 4,757; cable-stayed 1,867; floating 1,088; log 91 [V]. Only 0.8% of bridge ways carry
  the key, so it cannot stratify a dataset, but `simple-suspension` finds trail suspension bridges (Nepal, Rwanda, Bolivia)
  for a targeted test set [P]. `surface=wood` is on 1.9% of bridge ways.

### 4.3 Hard negatives: what OSM marks, and how often [V taginfo; I ratios in `plan_numbers.py`]

| Object | OSM tag | World | Africa | Asia | South America | Per bridge way, Africa / Asia / S America |
|---|---|---|---|---|---|---|
| Culvert | `tunnel=culvert` (ways) | 4,212,293 | 80,360 | 646,774 | 293,699 | 0.34 / 0.21 / 1.00 |
| Ford | `ford=yes` (nodes + ways) | 1,617,640 | 412,184 | 303,503 | 164,722 | 1.75 / 0.10 / 0.56 |
| Dam | `waterway=dam` | 274,443 | — | — | — | — |
| Weir | `waterway=weir` | 156,059 | — | — | — | — |
| Pier / jetty | `man_made=pier` | 759,095 | — | — | — | — |
| Boardwalk | `bridge=boardwalk` (ways) | 60,489 | — | — | — | — |

**Correction to research.md §3.2:** its table leaves Asia's `tunnel=culvert` blank; Geofabrik's Asia taginfo gives
**646,774 ways**.

Reading: in Africa a stream crossing is mapped as a **ford 1.75 times as often as a bridge**, and culverts are a third as
common as bridges; in South America culverts are as common as bridges. These are the confusers the model will meet, and
OSM already locates them. Sampling rule in section 6.

**Rules for negatives** [P]:

- **Culverts are not clean negatives.** The wiki admits large culverts "may be hard to distinguish from bridges"
  (research.md §3.1). Use `tunnel=culvert` windows as negatives only where the waterway is `ditch`, `drain` or `stream`, and
  report the false-positive rate on culverts as its own number (it tells whether the model confuses them, which the box mAP
  hides).
- **Fords, dams, weirs, piers and boardwalks** are clean negatives: centre a window on them.
- **Unexplained crossings are not negatives.** A `highway` way that crosses a `waterway` way geometrically with no shared
  node and no `bridge`, `tunnel=culvert` or `ford` tag is probably an **unmapped bridge or culvert**. Mask it (grey, 114) or
  drop the window; never train on it as background.
- **Roads along rivers** and **rivers with no crossing**: random windows within 50 m of `waterway=river`, away from any
  crossing.

### 4.4 From OSM to boxes (refines research.md §3.3) [P]

1. **Select.** `highway=*` or `railway=*` ways with `bridge` ∈ {`yes`, `viaduct`, `cantilever`, `covered`, `movable`,
   `trestle`, `low_water_crossing`?}; drop lifecycle prefixes and values (`abandoned`, `construction`, `proposed`,
   `disused`, `razed`) and `bridge=no`. Keep `boardwalk` **out** of the positives (boardwalks run over marsh, not across an
   obstacle, and are 60,489 ways). `aqueduct` and pipeline bridges (`man_made=pipeline`, 6,396 bridge ways) are a later
   decision (D6). Railways in, as one class (D6 in research.md).
2. **Outline first.** If a selected way lies inside a `man_made=bridge` polygon, the box is the polygon's
   `oriented_envelope`; all ways inside it are consumed.
3. **Cluster** the remaining ways of one structure: parallel (angle < 10°), overlapping along the axis, centre lines closer
   than the sum of their half widths + 2 m (dual carriageways, separately drawn sidewalks).
4. **Width**, in order: `width` (1.9% of bridge ways), `est_width`, then the **fitted width model** (E1: deck width from road
   class, lanes and surface, fitted on BGT decks (3.1), NBI item 52 (3.5) and, where present, `man_made=bridge` outlines),
   then a per-class default from the same fit. The default is never typed by hand.
5. **Box.** Buffer each way with flat caps by half the width, union per cluster, `oriented_envelope`. Keep the axis (the
   merged ways) and `width_source` (`tag`, `outline`, `model`) as feature properties, so evaluation uses the axis and the
   noise study can split by width source.
6. **Length.** Keep every bridge in the labels; filter tiny ones at window time by pixel length at `model_gsd_m`
   (GLH-Bridge's minimum is 12 px [V]).
7. **Labels file.** One `Polygon` per structure in EPSG:4326, `class: bridge`, full and unclipped (dataset-onboarding-workflow
   §4), licence ODbL-1.0 (OSM) passed as `--labels-license`.

Where this runs [P]: steps 1-5 must exist in `bd-hot` `src/` (dataset helpers), because fAIr datasets built in the UI will
hand the pack raw OSM lines (4.1). AOI selection, the noise audit and anything region-specific stay in `research/`.

**Built (part E, 2026-11-26; `bd_hot.dataset.bridge_boxes`, details in preprocessing.md 8.2):** step 1 with the six
`bridge` values listed (`low_water_crossing`, `boardwalk` and `aqueduct` left out), lifecycle values dropped, and
`man_made=bridge` outlines (polygons, or closed ways); a feature without `bridge` / `man_made` tags is an own label (fAIr
keeps only its `class`) and is taken as a bridge. Step 2 as written (a way whose midpoint lies in an outline's rectangle is
consumed). Step 3 (clustering) is **not built**: each way gives its own boxes. Step 4: `width`, then `est_width` (metres
only; feet and text fall through) plus 1 m, since tags measure the carriageway (E1: median 1.0 m, n 37), up to 40 m;
then E1's measured class table (`dataset.DECK_WIDTH_BY_CLASS_M`, 1,161 single-way NBI/BGT decks, held-out median abs
error 1.8 m), raised to 17.6 / 23.0 m for roads with 3 / 4+ `lanes`; then `default_width_m` 10 m. Footbridge widths are
Dutch only, and Global South carriageway tags suggest narrower roads (unvalidated; `research/experiments/E1`). Step 5 per way, without the union of step 3: the way is split where it leaves half the
deck width of its chord (Douglas-Peucker), and each straight piece becomes its chord-aligned rectangle (research.md 3.3,
curved ways), with `width_source` kept on each box. Step 6: every box is kept; no length filter yet.

### 4.5 Label noise: sources and how to measure it [P]

| Noise | Effect | How to measure | Sample |
|---|---|---|---|
| Offset OSM ↔ imagery | box beside the deck | E2: click both deck ends on the image for a random sample of bridge ways; offset perpendicular to the axis and along it; angle error | 200 bridges over ≥ 5 AOIs (±7 points at 95% on a rate; Wilson, `plan_numbers.py`) |
| Split points | box too long (onto the embankment) or too short | same clicks: length ratio OSM / visible deck | same sample |
| Width guess | box too wide or narrow | width-model residuals on held-out BGT decks and NBI records | all held-out records |
| Bridge vs culvert tagging | positives that look like culverts and the reverse | audit: for each sampled `bridge=yes`, is a deck visible with water or a road below? for each `tunnel=culvert`, is a deck visible? | 200 of each |
| Omissions (unmapped bridges) | visible bridge labelled as background | audit all unexplained road-waterway crossings in 2 AOIs; plus visual scan of 50 random windows | all crossings in 2 AOIs |
| Stale labels | bridge built or destroyed between OSM edit and image date | compare the way's `timestamp` / first version date with the image `datetime`; audit the mismatches | flagged subset |
| Imagery quality | blur, cloud, drone mosaic seams across decks | audit flag | same sample |

Report each rate with a Wilson 95% interval. **Test labels must be clean**: in the test AOIs every OSM label is checked and
corrected by hand, and unexplained crossings are resolved, before any score is quoted (section 6).

### 4.6 Pilot: bridges under OAM imagery in nine Global South AOIs [M]

Script `oam_osm_bridge_pilot.py` (one OAM STAC search and one Overpass `out count` query per AOI, 2 s apart; Freetown and
Kampala re-run after Overpass 502/403 errors, `--only`). Rule: OAM items with an eligible licence and `gsd` ≤ 0.30 m; each
item's **bbox** clipped to the AOI; OSM counted over the union of those boxes. Run 2026-11-26.

| AOI | OAM items (eligible) | Eligible platforms | GSD min / median / max (m) | Image years | Area counted | Highway bridge ways | of which foot-type | Railway bridge ways | `man_made=bridge` | Culvert ways | Fords | Dams / weirs | Piers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dar es Salaam (TZ) | 22 (7) | uav 6, satellite 1 | 0.021 / 0.05 / 0.30 | 2016-2024 | whole AOI, 489 km² ¹ | 332 | 132 (40%) | 20 | 13 | 3,585 | 729 | 6 | 25 |
| Zanzibar Town (TZ) | 29 (29) | uav 29 | 0.013 / 0.07 / 0.075 | 2016-2019 | 23 boxes, 96 km² ² | 199 | 125 (63%) | 0 | 36 | 9 | 7 | 0 | 25 |
| Freetown (SL) | 39 (39) | uav 33, aircraft 3, satellite 3 | 0.038 / 0.05 / 0.30 | 2020-2026 | whole AOI, 219 km² ¹ | 123 | 53 (43%) | 1 | 1 | 32 | 18 | 0 | 30 |
| Banepa (NP) | 13 (5) | uav 4, satellite 1 | 0.015 / 0.042 / 0.127 | 2016-2026 | whole AOI, 26 km² ¹ | 21 | 1 (5%) | 0 | 0 | 13 | 14 | 0 | 0 |
| Kathmandu (NP) | 18 (12) | uav 12 | 0.013 / 0.05 / 0.057 | 2020-2026 | 8 boxes, 1.1 km² | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cox's Bazar camps (BD) | 24 (23) | uav 23 | 0.066 / 0.101 / 0.237 | 2017-2019 | 4 boxes, 154 km² ² | **583** | **477 (82%)** | 0 | 2 | 49 | 76 | 17 | 1 |
| Kampala (UG) | 5 (3) | aircraft 2, uav 1 | 0.05 / 0.077 / 0.10 | 2014-2019 | 2 boxes, 15 km² | 147 | 94 (64%) | 0 | 0 | 790 | 28 | 0 | 0 |
| Port-au-Prince (HT) | 15 (11) | uav 7, aircraft 4 | 0.032 / 0.078 / 0.266 | 2010-2024 | whole AOI, 93 km² ¹ | 242 | 69 (29%) | 0 | 0 | 168 | 25 | 1 | 16 |
| Tacloban (PH) | 8 (3) | uav 3 | 0.024 / 0.031 / 0.057 | 2017-2022 | 3 boxes, 1.9 km² | 2 | 1 | 0 | 1 | 3 | 0 | 0 | 0 |

¹ One eligible item's bbox (a satellite or wide aerial scene) covers the whole AOI, so the count is for the AOI, an upper
bound on what the drone imagery covers. ² Sum of box areas, overlaps counted twice; the OSM count itself has no double
counting (Overpass unions the boxes).

Dar es Salaam bridge-way lengths (`out geom` of the 332 ways; haversine) [M]:

| Ways | n | p10 / p50 / p90 length (m) | < 10 m | > 60 m | `width` tagged |
|---|---|---|---|---|---|
| foot-type | 132 | 2.2 / 11.8 / 72.8 | 47.0% | 15.2% | — |
| roads | 200 | 6.6 / 22.6 / 90.5 | 21.5% | 15.5% | — |
| all | 332 | 3.7 / 19.6 / 77.5 | 31.6% | 15.4% | **76 (23%)**, values 0.5-15 m |

`bridge` values there: `yes` 310, `viaduct` 8, `boardwalk` 6, `movable` 4, `covered` 2, `low_water_crossing` 1, `aqueduct` 1.

**What the pilot shows**

1. **Bridges under drone imagery are few per AOI.** Where only drone items count (Kathmandu 1.1 km², Tacloban 1.9 km²), there
   are 2-3 bridge ways. Rich AOIs (Cox's Bazar 583, Dar es Salaam 332, Port-au-Prince 242, Zanzibar 199) owe it to large
   drone campaigns or wide aerial/satellite scenes. A useful fine-tuning set needs **many AOIs**, found by a systematic crawl
   (4.7), not a hand list.
2. **Footbridges dominate several drone AOIs**: 82% of bridge ways in the Cox's Bazar camps, 63-64% in Zanzibar and Kampala,
   against 12% for Africa overall (4.2). Cox's Bazar alone (23 drone items, 6.6-24 cm, CC-BY-4.0) could seed a footbridge
   set and a footbridge test.
3. **Tagging practice varies by mapping project.** Culvert ways per bridge way: Dar es Salaam 10.8, Kampala 5.4,
   Port-au-Prince 0.69, Freetown 0.26, Cox's Bazar 0.08, Zanzibar 0.05 [I from the table]. Dar es Salaam (Ramani Huria)
   mapped drains and culverts in detail, and 23% of its bridge ways have `width` (against 1.9% worldwide). The noise audit
   (4.5) must be stratified by AOI, and the AOI is the right unit for the train/val/test split.
4. **Many bridge ways are tiny.** 31.6% of Dar es Salaam's bridge ways are shorter than 10 m (47% of footways). At
   `model_gsd_m` 0.3 m a 10 m way spans 33 px; at 0.6 m, 17 px; GLH-Bridge's smallest label is 12 px [V]. **Evidence that
   `model_gsd_m` = 0.6 m would lose many small footbridges**; this favours 0.3 m (input to E3/E4, research.md §7.3). Way
   length is only a proxy for deck length (split points, 4.5).
5. **Some OAM items have no licence** (`null`: 15 of 22 in Dar es Salaam, 6 of 13 at Banepa, 5 of 8 at Tacloban). They are
   excluded here; the OAM team may know their licences [?].

### 4.7 Finding AOIs systematically (proposal) [P]

`spd-hot` goes **OSM-first** (grid cells dense in pools, then OAM) [V] `select_global_pool_aois.py:137-196`. For bridges the
binding constraint is the imagery (bridges are everywhere roads meet water; drone footprints are small), so go **OAM-first**:

1. **List eligible imagery.** Page through the OAM STAC search per continent bbox (`limit` 100-500, follow `links[rel=next]`).
   Keep items with licence in {CC-BY-4.0, CC-BY-SA-4.0, CC-BY-NC-4.0}, `gsd` ≤ 0.30 m, `oam:platform_type` ∈ {`uav`,
   `aircraft`}; keep `satellite` ≤ 0.5 m in a separate list (it covers more ground but looks different).
2. **Group** overlapping items into imagery clusters (union of footprint polygons); one cluster = one AOI candidate.
3. **Count** per cluster with one Overpass query over the **footprint polygon** (simplified to ≤ 60 vertices), not the bbox
   (the pilot's bbox counts are upper bounds):

   ```text
   [out:json][timeout:90];
   way[highway][bridge][bridge!=no](poly:"{lat lon …}")->.hb; .hb out count;
   way.hb[highway~"^(footway|path|steps|pedestrian|cycleway|bridleway)$"]; out count;
   way[railway][bridge][bridge!=no](poly:"{…}"); out count;
   (way[man_made=bridge](poly:"{…}"); relation[man_made=bridge](poly:"{…}");); out count;
   way[tunnel=culvert](poly:"{…}"); out count;
   (node[ford=yes](poly:"{…}"); way[ford=yes](poly:"{…}");); out count;
   (way[waterway~"^(dam|weir)$"](poly:"{…}"); node[waterway~"^(dam|weir)$"](poly:"{…}");); out count;
   ```

   One query per cluster, 2 s apart, results cached to disk so a rerun does not query again.
4. **Rank and select.**
   - Keep clusters with ≥ 20 highway bridge ways [P threshold, to revisit after the crawl's histogram].
   - Sort by bridge ways; break ties by finer median GSD, then newer imagery.
   - Select greedily with **diversity quotas** instead of invented weights: at most 2 clusters per country for fine-tuning;
     at least 3 clusters each in Africa, Asia and Latin America/Caribbean; the selected set's foot-type share at least the
     regional share (4.2).
   - Inspect overlays of every selected cluster before building its dataset (imagery quality, mosaics, cloud).
5. **Write** a JSON report like `spd-hot`'s (`downloads_performed: false`, counts per cluster, licence, GSD, dates,
   platform), in `bd-hot/research/`.

The OAM catalogue size is unknown (no `numberMatched`), so the crawl time cannot be estimated yet [?]; at one Overpass call
per cluster every 2 s, 1,000 clusters take about 35 minutes plus query time.

---

## 5. Conversion paths

All converters are dataset-specific, so they live in `bd-hot/research/` (dataset-onboarding-workflow skill, "Rules"); only
the generic labels-to-boxes code (4.4) goes in `src/`.

### 5.1 Non-georeferenced OBB sets → Ultralytics OBB (pretraining)

| Source | Label format | Steps [P] |
|---|---|---|
| DOTA v1.0/v1.5/v2.0 | DOTA txt: `x1 y1 … x4 y4 class difficult`, header lines `imagesource:`, `gsd:` [V] DOTA page | 1. keep `bridge` lines only, class → 0; 2. drop grey GF-2/JL-1 images (`imagesource`); 3. resample each image to `model_gsd_m` using its `gsd` header (skip `None`); 4. tile; 5. `class x1 … y4` normalised |
| GLH-Bridge | RoLabelImg OBB, exact file format not documented [?] | 1. inspect the 1 MB label tarballs (ask first); 2. convert to DOTA txt; 3. as DOTA, but GSD is only known as a 0.3-1.0 m range, so resample by a per-image estimate or not at all [?] |
| DIOR-R | per-image annotation files with oriented boxes [?] format | filter `bridge`, convert, tile not needed (800 px) |
| STAR | OBB; format [?] | filter `bridge`; also `gravity_dam`, `ship_lock` as negative scenes |

**Tiling.** Ultralytics' `split_trainval` (crop 1024, gap 200, objects kept when ≥ 70% inside a window) [V]
`split_dota.py:156,272`. For bridges the **gap must be at least the length of most bridges** (research.md §7.3), otherwise
long bridges are only ever seen cut. GLH-Bridge's own message is that cropping fragments bridges [V]. Use the same window
code as `bd-hot` serving instead of `split_trainval`, so training and serving cut images the same way [P].

**Ultralytics converter.** `convert_dota_to_yolo_obb` reads `images/{train,val}/*.png` and `labels/{train,val}_original/*.txt`,
maps 18 DOTA class names (bridge = 8) and writes normalised corners [V] `converter.py:467-556`. It does not filter classes or
resample, so `bd-hot` writes its own short converter rather than post-editing its output [P].

### 5.2 Georeferenced sources → fAIr layout

Target (the layout fAIr-models reads) [V dataset-onboarding-workflow §4; `model.md:131-149`]:

```text
<dataset>/
  chips/OAM-<x>-<y>-<z>.tif      # 256 x 256 RGB GeoTIFF, EPSG:3857, bounds = the XYZ tile
  labels/labels.geojson          # one full, unclipped Polygon (or LineString) per bridge, property class = "bridge"
  manifest.json                  # counts, drop reasons, parameters, source revisions (research only)
```

| Source | Imagery to chips | Labels | Notes |
|---|---|---|---|
| OAM + OSM | `fair dataset build --tms <OAM item TMS> --aoi … --zoom z` (register-dataset skill §2) | OSM through `fair:osm_tags` (lines and/or polygons), or `bd-hot` boxes passed as `--labels` | production path |
| Netherlands | PDOK WMTS `luchtfotorgb` | BGT `dek` polygons merged per structure → `oriented_envelope` | CC-BY 4.0 both; whether PDOK serves an EPSG:3857 tile matrix for this layer [?] (GetCapabilities settles it; else reproject) |
| Switzerland | SWISSIMAGE WMTS | swissTLM3D lines + width rule | OGD, name the source |
| France | BD ORTHO 20 cm (WMTS / download) | LiDAR HD code 17 decks, or BD TOPO `construction_surfacique` "Pont" | Etalab 2.0 |
| USA | NAIP COG (Planetary Computer / AWS) | OSM bridge ways near NBI points, width = NBI item 52 | public domain; NIR dropped |
| SpaceNet | WorldView-3 GeoTIFF tiles (RGB from the PS-RGB product) | `bridge_type = 1` lines + width rule | CC BY-SA 4.0 |

**Zoom for chips.** Tile GSD at the latitudes involved [M] `plan_numbers.py`:

| Latitude | z18 | z19 | z20 |
|---|---|---|---|
| 0° | 0.597 m | 0.299 m | 0.149 m |
| 8.5° (Freetown) | 0.591 | 0.295 | 0.148 |
| 27.6° (Banepa) | 0.529 | 0.265 | 0.132 |
| 46.8° (Switzerland) | 0.409 | 0.204 | 0.102 |
| 52° (Netherlands) | 0.368 | 0.184 | 0.092 |

Since the model works at one `model_gsd_m` (0.3-0.6 m candidates, research.md §7.3), chips are fetched at the zoom just finer
than `model_gsd_m` (z19 for 0.3 m near the equator, z18 for 0.45-0.6 m) and downsampled by the library, as serving does [P].
Fetching national 8-10 cm imagery at z20-21 only multiplies chip counts by 4-16 for no gain.

---

## 6. Recommended data plan [P]

### 6.1 Sets and their roles

| Role | Set | Size | Why | Licence of the data |
|---|---|---|---|---|
| Start point | Ultralytics DOTAv1 OBB checkpoint (bridge = class 8) | no data download | zero-shot baseline E3 costs nothing | DOTA academic-only; AGPL weights |
| Pretraining, if E3 is weak on bridges | **GLH-Bridge train + val**, bridge OBBs, resampled to `model_gsd_m`, cut with `bd-hot`'s own windows | 4,807 images, 45.3 GB download (ask) | 16× DOTA v1.0's usable bridges; 400+ cities, six continents | HF `mit`; Google Earth / Mapbox terms |
| Optional extra pretraining | DIOR-R bridges (4,000), DOTA v2 released bridges (3,043), STAR `bridge` | small | variety; only if GLH alone plateaus | CC BY-NC 4.0; academic-only; HF `apache-2.0` |
| Width model (E1), not training images | NBI items 52/49/28A/43B joined to OSM bridge ways; BGT `dek` decks joined to OSM ways; FRACTAL / LiDAR HD decks | thousands of measured widths | the width rule of 4.4 step 4 must be fitted, not guessed | US public data; CC-BY 4.0; Etalab 2.0 |
| Auxiliary training with true decks | Netherlands rural BGT decks + PDOK 8 cm (resampled); France LiDAR HD code 17 + BD ORTHO | a few thousand decks, small and rural | small bridges with true outlines; tests whether exact boxes help | CC-BY 4.0; Etalab 2.0 |
| **Fine-tuning** | OAM + OSM imagery clusters from the crawl (4.7), labels by 4.4 | target ≥ 15 clusters, ≥ 3 regions; size settled by the E4 learning curve | the production domain | OAM CC-BY / BY-SA / BY-NC; OSM ODbL |
| Validation | spatial blocks inside the fine-tuning clusters (`val_ratio` 0.2), blocks at least one window wide (research.md §9.1) | ~20% | model selection, confidence sweep | same |
| **Test A: in-domain** | ≥ 5 clusters in countries not used for fine-tuning; every label checked by hand (4.5) | ≥ 300 bridges: recall known to ±5 points at 95% around 0.7 (Wilson, `plan_numbers.py`) | the headline number | same |
| Test B: footbridges | e.g. Cox's Bazar camps (82% footways) and `bridge:structure=simple-suspension` sites, if not used in fine-tuning | ≥ 100 footbridges (±9 points) | the type research.md calls the target | same |
| Test C: confusers | clusters with fords, culverts, dams and weirs, scored as false positives per km² and per culvert | all such objects in ≥ 3 clusters | culvert confusion is invisible in mAP | same |
| Forgetting check (E5) | DOTA v1.0 val bridges | as released | retained general skill | academic-only (local research use) |

The ±5 and ±9 points are Wilson 95% half-widths for a rate near 0.7 with n = 300 and n = 100 (`plan_numbers.py`: 5.2 and
8.8 points).

### 6.2 Hard-negative sampling

- **Every** ford, dam, weir, pier and small-waterway culvert inside a training cluster gets a window centred on it (4.3).
- Plus random windows along rivers away from crossings, and random empty windows.
- The ratio of empty to positive windows is swept in E4 (for example 0.5, 1, 2), not fixed now.
- Unexplained road-waterway crossings are masked or dropped, never used as background (4.3).

### 6.3 Splits

- **The AOI (imagery cluster) is the unit for test sets.** Tagging practice differs per mapping project (4.6, point 3), so a
  test cluster must come from a project not seen in training. Prefer another country.
- Inside training clusters, validation uses spatial blocks as research.md §9.1 describes.
- National data and pretraining sets never enter validation or test.

### 6.4 Order of work

| Step | Work | Downloads | Output |
|---|---|---|---|
| 1 | OAM-first crawl (4.7) | metadata only | ranked clusters, counts per cluster |
| 2 | E1 width model: NBI + OSM, BGT decks + OSM, optionally LiDAR HD decks | NBI annual file, BGT extracts per province (ask; sizes to be checked) | width model by road class and lanes; share of width > length |
| 3 | Label builder (4.4) on two clusters; independent checker; overlays (dataset-onboarding-workflow §5) | OAM chips of two clusters | verified converter |
| 4 | Noise audit E2 (4.5) on 200 bridges across ≥ 5 clusters | none new | offset, length, culvert-confusion, omission rates |
| 5 | Hand-check the test clusters' labels | chips of test clusters | clean Test A/B/C |
| 6 | Zero-shot baseline E3 on validation clusters at 0.3 / 0.45 / 0.6 m | DOTAv1 weights (ask) | baseline; first `model_gsd_m` |
| 7 | Pretraining on GLH-Bridge only if E3 shows a weak start | 45.3 GB (ask) | pretrained checkpoint |
| 8 | Fine-tune E4 with the learning curve (25 / 50 / 100% of clusters) | — | size answer: more clusters or not |
| 9 | Register the fine-tuning dataset and a small pack sample in a local fAIr stack (register-dataset skill) | — | dataset STAC items |

### 6.5 What must be measured (and where it is used)

| Quantity | Where | Used for |
|---|---|---|
| Bridge structures per cluster (after clustering ways) and ways per structure | step 1, 3 | ranking, sizes |
| Length distribution in metres and in pixels at each candidate `model_gsd_m` | step 3 | `model_gsd_m`, `min_length_m`, window overlap, length bins |
| Share of bridges longer than a window | step 3 | overlap and merge settings (research.md E6) |
| Deck width model and residuals; share of width > length | step 2 | box width, axis rule |
| OSM-imagery offset and angle error at bridges | step 4 | `snap_m`, `match_offset_m`, `match_angle_deg` |
| Label noise rates by type and by cluster | step 4 | noise-aware training choices; honest reporting |
| Culverts, fords, dams per cluster | step 1 | negative sampling, Test C |
| Image date against OSM edit date | step 1, 4 | stale-label filter |
| Deck lean on true-deck sources (NL, FR) | before using them | whether national boxes need shifting |

---

## 7. Source samples, 2026-12-02 [M unless marked]

Small samples of four candidate training sources, to train outside OAM and test on OAM. Chips are 640 × 640 px at **0.3 m
on the ground** (0.3 / cos(lat) EPSG:3857 units per pixel, as `bd_hot.tiles` computes GSD). Write-ups, scripts and contact
sheets: `research/experiments/source_samples/<source>/STATUS.md`; data and download logs: `F:\HOTOSM\Bridges\samples\<source>\`
(each with its own `DOWNLOADS.md`). Label checks are by eye on the overlays.

| Source | Labels (what red shows) | Sample | By eye | Downloaded |
|---|---|---|---|---|
| Netherlands: PDOK 2026 ortho 8 cm + BGT `overbruggingsdeel` | surveyed deck polygons (merged parts) | 3 areas, 60 chips, 113 structures | 35/60 visible and aligned, 16 hidden or ambiguous, 9 not a crossing (jetties, gangway, supports) | 53 MB |
| French overseas: BD ORTHO 20 cm + BD TOPO 'Pont' | Martinique: deck polygons; Mayotte: lines only | Mayotte 36, Martinique 24 chips | Martinique decks ≥ 15 m: 15/18 visible, 3 plausible; Mayotte lines < 15 m: 0/17 visible | 34 MB |
| Puerto Rico: NOAA 2019 mosaic 25 cm + OSM + NBI 2025 | OSM lines boxed with the E1 rule (no deck labels) | 27 chips, 54 labels | 44/54 (81 %) on a visible deck | 75 MB |
| GLH-Bridge (pretraining only) | hand-drawn oriented boxes | 2 label files + 22 val images (first 400 MB of the archive) | tight, abutment to abutment, one box per deck | 400 MB |

**Netherlands** [V licence, M counts]

- Imagery WMS `service.pdok.nl/hwh/luchtfotorgb/wms/v1_0`, layer `2026_orthoHR` (8 cm, 5 cm in places, flown 2026-01 to
  2026-06), CC-BY 4.0, attribution "Beeldmateriaal.nl". Not a true ortho; on one A2 viaduct the deck polygon fits within
  about 0.4 m in both the 2025 and 2026 flights.
- **BGT licence resolved: CC-BY 4.0**, attribution "Kadaster, Basisregistratie Grootschalige Topografie (BGT)" (NGR records
  of the dataset and the API service). Only the API landing page links CC0.
- API moved to `https://api.pdok.nl/kadaster/bgt/ogc/v1`. It returns **historic versions**: keep rows with empty
  `eind_registratie` (188 of 478 were current). `type_overbruggingsdeel` is mostly `waardeOnbekend` in the countryside, so
  keep `dek` + unknown and drop `landhoofd`, `pijler`, `sloof`, `pyloon`, height level ≤ 0 and parts mostly under a higher
  deck; jetties need a water-side test [?].
- Structure length p10/p50/p90 4.8 / 10.1 / 45.5 m, width 1.2 / 2.4 / 11.3 m (160 structures). Only 59 % have an OSM bridge
  within 3 m (22 of 58 under 8 m): BGT adds the small decks OSM lacks.

**French overseas** [V licence and spec, M counts]

- Etalab 2.0 ("Licence Ouverte"), attribution IGN. BD ORTHO vintages (IGN list of 2026-11-25): Mayotte 2023, Martinique
  2025, Guadeloupe 2024, Réunion 2025, Guyane 2021 (**correction** to the 2022 vintages in earlier notes). WMS-R layer
  `ORTHOIMAGERY.ORTHOPHOTOS`; WFS `BDTOPO_V3:*` (v3.5, 2026-09-15).
- BD TOPO 3.5: 'Pont' **lines** follow the carriageway axis and have no width (only the road's `largeur_de_chaussee`);
  'Pont' **deck polygons** exist only for bridges carrying several ways, parapet to parapet.
- Deck polygons / bridge lines: Mayotte 2 / 384, Martinique 77 / 1,760, Guadeloupe 51 / 975, Réunion 223 / 2,570, Guyane
  6 / 511. LiDAR HD tiles: Guadeloupe 2,006, Réunion 2,665, others 0.
- Verdict: **Mayotte is not a deck source** (2 polygons, both invisible; 16 of 17 lines under 15 m show nothing). Martinique
  (and probably Réunion, not sampled) decks are good labels, edges within 1-2 m, but single-road bridges in the same images
  have no deck polygon, so they would be unlabelled positives.

**Puerto Rico** [M unless marked]

- Imagery NOAA 2019 NGS 4-band mosaic (InPort 72657), 0.25 m, COGs over open HTTPS, "Access Constraints: None", NOAA work
  so public domain [I]. It covers **a coastal strip only**: 292 of 3,176 bd_hot-selected OSM bridge ways. The island-wide
  2010 30 cm services were unreachable.
- NBI 2025 `PR25.txt`: 2,434 records, 347 culverts; deck width p10/50/90 6.3 / 12.4 / 28.5 m. Licence: no text on FHWA
  pages; data.gov says CC0 with "otherRestrictions" [?].
- NBI ↔ OSM join: 1,107 of 2,082 non-culverts matched; point to way p50 2.6 m. **E1 width rule vs NBI deck width on 918
  single-way decks: median −0.1 m, median absolute difference 2.15 m** (motorway 0.5, secondary 3.9): the rule holds on an
  unseen tropical region. 38 NBI culverts (11 %) are OSM bridge ways.
- Issues: duplicate boxes (outline plus ways it does not absorb), one curved outline boxed 110 m wide, missing parallel decks.

**GLH-Bridge** [M unless marked]

- Labels `labelTxt/{t,v}-N.txt`, DOTA layout without header: `x1 y1 … x4 y4 bridge difficult`; no GSD, source or geo
  field. Train 3,613 images / 34,609 bridges, val 1,194 / 12,453; long side p50 52 px; 48 % of boxes ≤ 50 px long.
- Images: square RGB 2,048²-16,384²; all named `.png` but 17 of 22 are JPEG; real PNGs padded with a 48 px black border;
  **no georeference** (no EXIF, tags or world files). Pretraining only, in pixel space.

**Reading** [P]: the Netherlands (all decks) and Martinique/Réunion (multi-way decks) give independent deck labels; Puerto Rico
gives OSM labels on clean imagery plus a check of the width rule; GLH-Bridge gives clean pretraining boxes. None reaches
Global South drone scenes; testing stays on OAM.

---

## Recommendations for bd-hot

1. **Production data is OAM + OSM, found by an OAM-first crawl** (4.7), with the imagery cluster as the split unit for tests
   (6.3). Hand lists of cities give too few bridges under drone imagery (4.6).
2. **Accept lines as labels.** Declare `"fair:label_geometry_types": ["polygon", "line"]` in the pack and put the
   lines-to-boxes code (4.4 steps 1-5) in `bd-hot` `src/`, because datasets built in fAIr from OSM bridge ways are lines and
   the raw-data filter ORs tag keys (4.1).
3. **Fit the width rule on measured widths**: NBI item 52 and Dutch BGT decks joined to OSM ways, plus LiDAR HD / FRACTAL
   decks (3.1, 3.3, 3.5). Do this before building any training boxes.
4. **Pretraining: DOTAv1 checkpoint first, GLH-Bridge (train + val, 45.3 GB) only if E3 is weak.** DIOR-R, DOTA v2 and STAR
   are optional extras. Treat all of them as non-georeferenced pretraining sets.
5. **Prefer `model_gsd_m` = 0.3 m unless E3/E4 say otherwise**: a third of the pilot's bridge ways are under 10 m (4.6).
6. **Build clean test sets by hand** (Test A in-domain, B footbridges, C confusers) and report culvert false positives
   separately (6.1).
7. **Use national true-deck data as auxiliary training, not as test data**: the Netherlands first (small rural decks,
   CC-BY 4.0, easy OGC API), then France (LiDAR HD code 17), then Switzerland (suspension footbridges, lines only).
8. **Record licences per source in each dataset STAC item**; the combined fine-tuning set is ODbL labels on CC-BY / BY-SA /
   BY-NC imagery, and the pretrained weights carry DOTA's academic-only and GLH's terms (research.md D1).

## Open questions

| # | Question | Settled by |
|---|---|---|
| Q1 | Are GLH-Bridge images georeferenced, and what is its label file format? | Inspect the 1 MB label tarballs and one image header (ask before downloading) |
| Q2 | GLH-Bridge bridges per split (train / val) | Count the label tarballs |
| Q3 | DIOR-R and STAR label formats, per-image GSD, STAR bridge count | Their downloads or toolkits |
| Q4 | FAIR1M official licence | gaofen-challenge.com terms page or the authors |
| Q5 | Do SpaceNet 5 labels carry `bridge_type`? | One SN5 GeoJSON's property list |
| Q6 | swissTLM3D bridge attribute name and values | swissTLM3D 2.4 Objektkatalog |
| Q7 | Does PDOK `luchtfotorgb` serve an EPSG:3857 tile matrix? Licence per year of imagery | WMTS GetCapabilities; data.overheid.nl per year |
| Q8 | Flanders large-scale ortho licence wording; Denmark ortho licence and bridge object | Metadata Vlaanderen record; GeoDanmark specification |
| Q9 | LiDAR HD classified-tile coverage in 2026, including overseas départements | IGN coverage map |
| Q10 | NBI licence wording, coordinate precision, and the effect of the SNBI transition on the files | FHWA NBI pages |
| Q11 | How many bridges lie inside FLAIR-HUB footprints (estimate ≈ 1,300 [I]) | Intersect footprints (one domain's COSIA zip, 32 MB, for a sample) with BD TOPO / OSM |
| Q12 | OAM catalogue size and the licence of items with `license: null` | Full crawl (4.7); ask the OAM team |
| Q13 | Deck lean against vectors in the Dutch and French orthos | Measure on a sample of tall decks |
| Q14 | Fine-tuning set size needed | E4 learning curve (6.4 step 8) |

---

## Sources

Web sources are linked in each section. Local files read:

- `fair_models/bridges/bd-hot/docs/research.md` (§3, §4)
- `.claude/skills/dataset-onboarding-workflow/SKILL.md`, `.claude/skills/register-dataset/SKILL.md`
- `fair_models/swimming_pool/spd-hot/scripts/select_global_pool_aois.py`
- `fAIr_repos/fAIr-models/fair/schemas/v1.0.0/dataset/schema.json`, `docs/contributing/model.md`
- `HOTOSM/.venv/Lib/site-packages/ultralytics/data/{converter.py,split_dota.py}` (8.4.202)
- `fAIr_repos/fAIr-models/fair/datasets.py` (`osm_filters`, `osm_label_features`), `fair/stac/validators.py`
  (`accepted_label_geometries`, `GEOMETRY_GEOJSON_TYPES`), `docs/contributing/model.md` (`fair:label_geometry_types`,
  `fair:osm_tags`, `fair:preview`, Sample Dataset)

Metadata APIs queried (small calls only): Hugging Face API (`ll-13/GLH-Bridge` file tree, `Zhuzi24/STAR`, `IGNF/FRACTAL`,
`IGNF/FRACTAL-IRGB`), OAM STAC (`api.imagery.hotosm.org/stac`), PDOK OGC API (BGT), geo.admin.ch API (swissTLM3D roads
layer fields), taginfo (world and Geofabrik Africa, Asia, South America, Central America), Overpass (`overpass-api.de`,
`overpass.kumi.systems`; `out count` per AOI, one `out geom` of 332 bridge ways in Dar es Salaam).

Further web sources not linked above: [Key:bridge:structure values via taginfo](https://taginfo.openstreetmap.org/keys/bridge%3Astructure),
[FHWA NBI ASCII downloads](https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm),
[GRB Knw object handbook](https://www.vlaanderen.be/digitaal-vlaanderen/onze-diensten-en-platformen/basiskaart-vlaanderen-grb/objectenhandboek-basiskaart-vlaanderen-grb/kunstwerk-knw),
[PDOK BGT overbruggingsdeel](https://api.pdok.nl/lv/bgt/ogc/v1/collections/overbruggingsdeel),
[IGNF/FRACTAL card](https://huggingface.co/datasets/IGNF/FRACTAL).

Scripts and outputs written (session scratchpad, folder `scratchpad\datasets\`; nothing else was saved):

| File | Size | Content |
|---|---|---|
| `bgt_deck_sample.py` | 2,663 B | BGT `overbruggingsdeel` counts and deck sizes in three Dutch boxes (PDOK OGC API) |
| `oam_osm_bridge_pilot.py` | 9,336 B | OAM + Overpass pilot of 4.6 (`--only`, `--geom-aoi` options) |
| `oam_osm_bridge_pilot.json` | 66,846 B | pilot output, nine AOIs, including the Dar es Salaam bridge-way lengths and tags (the only Overpass extract kept) |
| `oam_osm_bridge_pilot_retry.json` | 2,134 B | re-run for Freetown and Kampala after Overpass errors |
| `plan_numbers.py` | 1,476 B | Wilson intervals, tile GSD per zoom and latitude, regional ratios |
