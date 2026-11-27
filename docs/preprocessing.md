# Preprocessing for bd-hot: from fAIr chips to model windows

Deepens sections 6.1, 7, 9 and 13 of `research.md` (written 2026-11-25). Started 2026-11-26 as research; part A of the library (`tiles`, `chips`, `mosaic`, `preprocess`, `params`) is now built from it, and the measurements of that build are in sections 2.2, 3.3 and 4.1.

Tags: **[V]** verified (file:line or URL), **[M]** measured here (script named; scripts are in the scratch folder listed in
Sources), **[P]** proposal, **[?]** open (with what settles it). Model space (window pixels, no CRS) and map space (EPSG:3857
metres, EPSG:4326 output) are kept apart throughout.

## Summary

1. Served and dataset chips are **JPEG files named `.tif`**, georeferenced only by a `.tif.aux.xml` sidecar in **EPSG:4326**.
   Compute the georeference from `OAM-x-y-z` in EPSG:3857 instead (exact to 1e-9 px). [V][M]
2. Mosaic by **pasting chips at their tile index**; `rasterio.merge` in EPSG:4326 leaves blank seam rows (3 over 4 km). [M]
3. Resize **each chip to a whole `n = round(256·f)` px** with an area filter: byte-identical to resizing the whole mosaic,
   memory bounded by the output, GSD off by at most `0.5/n`. **Decided (D12, 2026-11-26): Pillow `BOX`** for shrinking, in
   training and serving, with no OpenCV in the serving image; it is not equivalent to `cv2.INTER_AREA` (section 4.2). Enlarge
   (f > 1) with **Pillow `BICUBIC`** in two explicit 1-D passes (section 4.1; closer to imagery recorded at the model GSD
   than bilinear in 8 of 8 real cases). Chips are read with **Pillow** (same bytes as rasterio, section 2.2). [M]
4. `INTER_LINEAR` (Ultralytics' resize) aliases thin decks and differs from `INTER_AREA` by 4-9 grey levels on average at
   2-4x shrink: train and serve must share one resize, so write `S x S` PNG windows and train with `imgsz = S`. [V][M]
5. One scale per mosaic suffices (< 0.1 % change over 4 km below 45°). Tensor: RGB `/255`, no mean/std, NCHW, pad 114. [V][M]
6. 1 km² at 0.45 m is 9 windows at 1024/256 (3.7 s, YOLO11s, 4 threads here); 1024/256 keeps bridges up to 100 m whole. [M]
7. Open: the GSD the DOTA checkpoints really learnt, `model_gsd_m`, overlap from E1, and the pod's CPU/memory limits. [?]

---

## 1. Coordinate conventions

### 1.1 Web-Mercator XYZ tiles [V]

| Item | Rule | Source |
|---|---|---|
| Tile size in EPSG:3857 | `T = 2πR / 2^z`, `R = 6,378,137 m`, so `2πR = 40,075,016.686 m` | EPSG:3857 definition (sphere of the WGS 84 semi-major axis); [OSM wiki, Zoom levels](https://wiki.openstreetmap.org/wiki/Zoom_levels) |
| Tile bounds | `left = -πR + x·T`, `top = πR - y·T`, `right = left + T`, `bottom = top - T` | standard; matches `spd-hot/research/analysis/download_pool_aois.py` `tile_mercator_bounds` |
| y axis | XYZ: `y = 0` at the north edge, growing south. TMS: `y_tms = 2^z - 1 - y` | geomltoolkits 2.1.2 `downloader/tms.py:76-78` |
| File name | `OAM-{x}-{y}-{z}` with the **XYZ** `y` (mercantile's tile), even when the source is TMS | geomltoolkits 2.1.2 `tms.py:148` |
| Row latitude | latitude of row edge `y` (fractional allowed): `atan(sinh(π(1 - 2y/2^z)))`; at the tile centre use `y + 0.5` | [OSM wiki, Slippy map tilenames](https://wiki.openstreetmap.org/wiki/Slippy_map_tilenames) (tile numbers to lon./lat.) |
| Pixel size | `res = T / 256` metres of EPSG:3857 per chip pixel, square | — |
| Ground size | `gsd = res · cos(latitude)` | Mercator scale factor; [OSM wiki, Zoom levels](https://wiki.openstreetmap.org/wiki/Zoom_levels) (m/px = C·cos(lat)/2^(z+8)) |
| Pixel convention | the affine maps the pixel **corner**: pixel `(col, row)` covers `[col, col+1] x [row, row+1]`; its centre is `(col+0.5, row+0.5)` | rasterio/GDAL `AREA_OR_POINT=Area` (tag on the spd-hot research chips, [M] `inspect_chips.py`) |

Ultralytics uses the same corner convention in model space: anchor `i` sits at `(i + 0.5)·stride`
(`ultralytics/utils/tal.py:539-561`, `grid_cell_offset=0.5`), and labels are normalised by the image width and height. So a
window coordinate `u` in [0, S] is a continuous corner coordinate, and `X = left + u·res` holds without a half-pixel shift. [V]

### 1.2 Ground resolution of a 256 px chip (m/px) [M] `geo_checks.py` (a)

| Zoom | lat 0 | lat 15 | lat 27.6 (Banepa) | lat 45 | lat 60 |
|---|---|---|---|---|---|
| 14 | 9.555 | 9.229 | 8.467 | 6.756 | 4.777 |
| 15 | 4.777 | 4.615 | 4.234 | 3.378 | 2.389 |
| 16 | 2.389 | 2.307 | 2.117 | 1.689 | 1.194 |
| 17 | 1.194 | 1.154 | 1.058 | 0.845 | 0.597 |
| 18 | 0.597 | 0.577 | 0.529 | 0.422 | 0.299 |
| 19 | 0.299 | 0.288 | 0.265 | 0.211 | 0.149 |
| 20 | 0.149 | 0.144 | 0.132 | 0.106 | 0.075 |
| 21 | 0.075 | 0.072 | 0.066 | 0.053 | 0.037 |
| 22 | 0.037 | 0.036 | 0.033 | 0.026 | 0.019 |

`research.md` 7.1 gives the equator column; correct. Note: the CI smoke test runs at zoom 18 over Banepa, so 0.53 m/px.

### 1.3 Latitude across a mosaic [M] `geo_checks.py` (c)

Scale change between the top and the bottom of a mosaic, `|1 - cos(lat_top)/cos(lat_bottom)|`, and the drift it causes over
1,024 px:

| N-S extent | lat 0 | lat 27.6 | lat 45 | lat 60 |
|---|---|---|---|---|
| 0.5 km | 0 | 0.004 % (0.04 px) | 0.008 % (0.08 px) | 0.014 % (0.14 px) |
| 1 km | 0 | 0.008 % (0.08 px) | 0.016 % (0.16 px) | 0.027 % (0.28 px) |
| 4 km | 0 | 0.033 % (0.34 px) | 0.063 % (0.64 px) | 0.109 % (1.11 px) |
| 10 km | 0 | 0.082 % (0.84 px) | 0.157 % (1.60 px) | 0.271 % (2.78 px) |

**Consequence [P].** One scale per mosaic, taken at the mosaic's centre latitude, is enough. The mosaic stays an exact affine
grid in EPSG:3857 (only its pixel size changes), so nothing is reprojected. The ground size of a model pixel is exact at the
centre row and off by less than 0.2 % elsewhere for any request up to 10 km at latitudes below 45°.

### 1.4 The georeference fAIr writes against tile maths [V][M]

What `download_tiles(..., georeference=True)` writes (geomltoolkits 2.1.2 `tms.py:159-179`; 2.1.0 identical in this part):

- the default `crs="4326"` is used by every caller: live serving (`fair/serve/base.py:150`), dataset building
  (`fair/datasets.py:204-205`), the fAIr backend (`fAIr/backend/datasets/tasks.py:228-229`,
  `fAIr/backend/predictions/tasks.py:192-198`);
- the transform is `from_bounds(west, south, east, north, width, height)` in **degrees**: rows linear in latitude, pixels
  not square in degrees.

Mercator rows are not linear in latitude, so this is an approximation. Its error inside one 256 px tile
([M] `geo_checks.py` (b)): at most **0.011 px** (zoom 14, lat 60), 0.0007 px at zoom 18, 0.00004 px at zoom 22.
Negligible for one chip.

Measured on real chips ([M] `inspect_chips.py`): the transforms of 216 fAIr sample chips (`yolo_swag_waste_grid_segmentation`,
`deepforest_tree`, `dinov3_damage` samples) equal the tile maths within 7e-10 px. The spd-hot and td-hot research chips are
EPSG:3857 GeoTIFFs written by those repos' own scripts; they also match within 4e-10 px.

**Consequence [P].** The library computes the georeference from `(x, y, z)` in EPSG:3857, as `research.md` 7.2 already
proposes. Reading the file's transform is only a test-time cross-check (and a sanity check in debug logs).

---

## 2. Chips as delivered by the platform

### 2.1 File format [V][M]

| Property | Live serving and fAIr datasets (geomltoolkits) | Source |
|---|---|---|
| Bytes | whatever the tile server returns, written as-is to `OAM-x-y-z.tif` | `tms.py:148-151` |
| OAM tile server (`tiles.openaerialmap.org/.../{z}/{x}/{y}`) | **JPEG** (`FF D8 FF E0 ... JFIF`), YCbCr, 3 bands, uint8, 256 x 256, no nodata, no alpha | [M] `inspect_chips.py`, 216 chips |
| Georeference | GDAL cannot update a JPEG in place, so `rasterio.open(path, "r+")` stores CRS and transform in a **`.tif.aux.xml` sidecar** (PAM) | [M] the sidecars next to every sample chip, e.g. `models/yolo_swag_waste_grid_segmentation/sample/chips-image/OAM-261816-254046-19.tif.aux.xml` |
| CRS | EPSG:4326 | same |
| Missing tiles | HTTP 404 is skipped: no file at all; other errors are retried 4 times, then counted as failures | geomltoolkits 2.1.2 `tms.py:118-121, 243-265` (2.1.0, installed locally, had no retries and no 404 rule) |
| Live serving zoom | 14-22, one zoom per request, all chips of the bbox in one folder | `fair/serve/base.py:31-32, 114-115, 150` |
| `predict` input | `input_images` is a dict `{input name: chips dir}`; the image input is `image` | `base.py:206`; `fair/stac/inputs.py` |
| Version | `fAIr-models` locks geomltoolkits **2.1.2** (`uv.lock:1329-1330`); this workspace has 2.1.0 installed; 2.1.2 read from its sdist | — |

**Pitfalls this creates:**

1. **Sidecar loss.** A chip copied without its `.aux.xml` has no CRS. Packs therefore call
   `resolve_directory(..., "*.tif*")` or the default `"*"`, whose patterns also match the sidecars
   (`models/deepforest_tree/pipeline.py:33, 168`, `dinov3_damage/pipeline.py:44`). The docstring's own example pattern,
   `"OAM-*.tif"` (`fair/utils/data.py:146`), would fetch the JPEGs from S3 without their georeference. Building the
   georeference from the name removes the dependency. [V]
2. **Other sources.** A PNG source (or a TiTiler endpoint that answers PNG with alpha for partial tiles) gives 4 bands. Read
   bands 1-3, and use band 4 as a validity mask when it exists. [P] Whether any fAIr imagery source returns RGBA is
   [?] (check the TMS URLs the fAIr backend accepts).
3. **Non-8-bit imagery.** A float32 OAM flight cast to uint8 gives near-black chips; `spd-hot` rejects such items when it
   builds its own chips (`spd-hot/research/analysis/download_pool_aois.py:270, 285-288`). The tile server returns 8-bit
   JPEG, so served chips are always uint8 [M]; the risk is only in research chips made from the COGs. Rule [P]: accept uint8
   only; refuse anything else with a clear error, never cast silently.
4. **Edges of an OAM image.** A tile half outside the image comes back as JPEG with a filled outside (no alpha, so no mask).
   [?] Measure the fill value on real edge tiles (E3 data); the training chips carry the same artefact, so it is learnt as
   background either way.

### 2.2 How chips are read [M]

- **Decoders agree.** rasterio (GDAL 3.x wheel), Pillow 13 and cv2 5.0 decode 120 sample chips (three packs' samples, 40
  each) to identical bytes: mean and max difference 0 ([M] `resample_real.py` part 1). So the reader is not a parity
  risk in this environment; still use one reader on both sides, because the Docker images pin their own builds. [M][P]
- **Reader: Pillow** (`bd_hot.chips.read_chip`; built 2026-11-26) [M]. Pillow identifies the format from the bytes, so a
  JPEG named `.tif` opens as JPEG. Pillow 13.0 against rasterio 1.5.2, bands 1-3, max absolute difference **0** on 240 fAIr
  sample chips (six packs' samples, all JPEG named `.tif`, EPSG:4326 sidecar) and on 300 real GeoTIFF chips (spd-hot
  `pools`, `pools-z18` and td-hot `guru_boxes`, `guru_trees`: 8-bit RGB, deflate, pixel-interleaved, EPSG:3857); also 0 on a
  band-interleaved tiled deflate TIFF and a JPEG-in-TIFF YCbCr file. No GDAL, rasterio or OpenCV is needed.
  (`chip_reader.py`, `chip_reader_ycbcr.py`, outputs `*.out.txt`, in the `build_preprocess` scratch folder.)
- **Explicit RGB conversion** [M][V]: `RGB` as read; `RGBA` → RGB with alpha > 0 as the validity mask; palette `P` → its
  RGB colours, with a mask when the palette has a transparent index; greyscale `L` → the grey copied to R, G and B; `LA` →
  as `L` plus the mask. Invalid (transparent) pixels are set to 114, like a missing tile. Every other mode (16-bit grey,
  float, CMYK, ...) is refused.
- **Pillow casts 16-bit RGB PNG silently** [M]: it opens it as mode `RGB` and keeps the high byte of each sample; only the
  decoder's raw mode (`RGB;16B`) shows it. The reader checks the raw mode and refuses it. 16-bit and float32 GeoTIFFs are
  not identified by Pillow at all and are refused with a clear error.
- Return `uint8 (H, W, 3)` RGB; check `ndim == 3`, channels 3 or 4, `dtype == uint8`, square; all chips of a mosaic share
  one size (256 for fAIr; keep `chip_px` a read value, not a constant).

---

## 3. Mosaic building

### 3.1 Algorithm [P]

1. **List** the chips (`*.tif`, `*.tiff`, `*.png`, `*.jpg`, `*.jpeg`; skip `.aux.xml`), parse `OAM-x-y-z`
   (`spd_hot.tiles.parse_oam_tile`, which uses `fullmatch`).
2. **Group by zoom.** Live serving sends one zoom; a batch or a dataset may mix zooms. Each zoom is its own set of mosaics.
3. **Group by adjacency.** Connected components of the tile grid with 8-neighbourhood. A gap of one or two missing tiles inside
   a component is filled (step 5); components further apart become separate mosaics, so an empty sea of fill is never built.
   Rule (built): join two components when their bounding boxes are closer than `S` model pixels on both axes, else keep
   them apart (`n` estimated at the zoom's centre latitude for this test).
4. **Guard** before reading any pixel: canvas size and window count from the tile grid alone (section 5.5).
5. **Paste** each chip, resized to `n x n` (section 3.3), at `((x - x_min)·n, (y - y_min)·n)` into a uint8 canvas at model
   GSD. No CRS maths; the canvas transform is `Affine(T/n, 0, left(x_min), 0, -T/n, top(y_min))` in EPSG:3857
   (`T` = tile size in metres). When `f > 1`, paste at native size and enlarge with Pillow `BICUBIC` (section 4.1).
   Built as a virtual canvas: any rectangle is rendered from its chips alone and equals the same crop of the whole canvas,
   so a mosaic larger than `max_mosaic_px` is rendered block by block of whole windows (bounded memory) instead of being
   refused.
6. **Missing tiles** inside the canvas: fill with **114** (the Ultralytics pad value, [V] `data/augment.py:1713`) and record
   them per tile (a `(rows, cols)` boolean array, not a full-resolution mask).

### 3.2 Why paste and not `rasterio.merge` [M] `geo_checks.py` (d)

`yolo_swag_waste_grid_segmentation` builds its mosaic with `rasterio.merge` on the chips' own EPSG:4326 transforms
(`pipeline.py:233-258`). Its output grid uses the first chip's pixel height in degrees, but pixel heights in degrees shrink
with `cos(latitude)` from one tile row to the next. Synthetic columns of 4326-georeferenced Mercator tiles, merged with
`rasterio.merge` (rasterio 1.5.2):

| Latitude | Zoom | Tiles in the column | Merged height | Paste height | Blank seam rows |
|---|---|---|---|---|---|
| 27.6 | 19 | 16 (1.1 km) | 4,096 | 4,096 | 0 |
| 27.6 | 19 | 60 (4 km) | 15,363 | 15,360 | 3 |
| 60 | 19 | 60 | 15,365 | 15,360 | 5 |
| 27.6 | 22 | 400 | 102,414 | 102,400 | 14 |
| 60 | 22 | 400 | 102,427 | 102,400 | 27 |

A blank row is a line of fill (0) across the scene: across a thin deck it looks like a break. Pasting by index has none, is
exact, needs no rasterio at all, and works for PNG/JPEG chips without georeference.

### 3.3 Resample each chip, or the mosaic? [M][P]

**Each chip, to a whole number of pixels.** Choose the chip size at model GSD as an integer, `n = round(256·f)`, and resize
every chip to `n x n` before pasting it at `(i·n, j·n)`. Then:

- **It is exactly the whole-canvas result.** `cv2.INTER_AREA` is an exact box integral when shrinking (max difference to a
  float64 box integral 0.0000 for f = 0.99, 0.66, 0.5, 0.3, 0.17, 0.055; 0.14 grey levels at f = 0.90), and with `256/n`
  source pixels per output pixel no output pixel straddles a chip edge. Per-chip and whole-canvas resizes of a 6 x 6
  chip mosaic are byte-identical for n = 128, 126, 75, 50, 38, 14 ([M] `area_checks.py`). Horizontal strips cut on whole
  source rows are also identical ([M] `resample_real.py` part 5).
- **Memory is bounded by the output**, never by the native mosaic (2.8 GB for 1 km² at z22, section 5.5).
- **Missing tiles are whole `n x n` blocks**, so the validity mask is per tile.
- **The cost is a GSD rounding error** of at most `0.5/n`: 0.1-1.1 % for zooms 18-22 at model GSD 0.3-0.6 below latitude
  45, 2.3 % at z21-22 for 0.6 m at lat 45, 3.6 % at z22 for 0.45 m at lat 60 ([M] `window_budget.py`). The effective
  GSD is stored in the metadata, so georeferencing stays exact; only the scale the model sees is off by that much, far
  inside Ultralytics' training `scale` augmentation (±50 %, `cfg/default.yaml:120`).

Resampling chip by chip with a fractional size (150.5 px for a z19 Banepa chip at 0.45 m) would leave half-pixel seams;
the integer `n` is what makes the per-chip route exact. One `n` per mosaic (from `lat_ref`), not per tile row, so every
tile of a canvas has the same size.

**Enlarging (f > 1, coarse zooms) is different:** bilinear interpolation reads neighbours across chip edges, so per-chip
upscaling would leave seams (per chip without margin: up to 26 grey levels at chip edges, [M] `enlarge.py` part D). The
built route enlarges the native region of the requested rectangle plus a one-tile margin (clipped at the canvas edge),
with Pillow's `box=` so the margin serves only as support, in **two explicit 1-D passes** (horizontal, then vertical):
any region then equals the whole canvas enlarged in one go, max difference **0** on noise and on real z18/z19 mosaics, for
every region shape tried ([M] `two_pass.py`). Pillow's own 2-D call is not safe for this: it picks its pass order from
the image shape and keeps an 8-bit intermediate, so regions differed from the whole canvas by up to 9 grey levels on real
chips (25 on noise; 1 with `BILINEAR`) ([M] `box_debug2.py`, `enlarge.py` part D).

**Shrinking chip by chip** equals resizing the whole mosaic with a horizontal then a vertical `BOX` pass (max 0, mosaics
4x4, 3x2, 2x3, 6x1, 1x6, 5x3, n = 15-255). Pillow's own 2-D call on the whole mosaic matches too except on tall mosaics
(1x6: off by 1 grey level, its pass order again) ([M] `box_shape.py`). The library's definition is the per-chip one.

### 3.4 Mixed zooms in batch inference [P]

Each zoom gives its own mosaics. When two zooms cover the same ground (a dataset built twice), predictions are merged in map
space (section 8 of `research.md`); preprocessing never mixes zooms in one canvas. Zooms too coarse for the model are refused
per mosaic (section 4.4), not for the whole request.

---

## 4. Resampling to the model GSD

### 4.1 Scale rule [P]

- `lat_ref` = latitude of the mosaic's centre row; `gsd_native = res · cos(lat_ref)`.
- `f = gsd_native / model_gsd_m` (f < 1 shrinks).
- Chip size at model GSD `n = round(chip_px · f)`; effective factor `s = n / chip_px` (section 3.3). The model-canvas
  transform is `Affine(res/s, 0, left, 0, -res/s, top)`: square pixels, exact in EPSG:3857.
- Interpolation (proposal before D12): `cv2.INTER_AREA` when `f <= 1`, `cv2.INTER_LINEAR` when `f > 1`. **Superseded for
  shrinking by D12: Pillow `BOX`** (section 4.2); **enlarging: Pillow `BICUBIC`** (measured below). `INTER_AREA` **is nearest neighbour when
  enlarging**: a ramp enlarged 3x comes out as `0 0 0 10 10 10 20 ...`, the same as `INTER_NEAREST`
  ([M] `resample_real.py` part 4).
- Geometry: both `INTER_AREA` and `INTER_LINEAR` map pixel corners to pixel corners (an edge at source column 64 lands at
  `64·s` output pixels, within the sampling error of `INTER_LINEAR`: 19.00 against 19.25 at s = 0.3008), so scaling the
  affine by `s` is the whole georeference update. No half-pixel shift. ([M] `resample_real.py` part 3)
- Refuse `f > max_upscale` (section 4.4).

**Enlarging without OpenCV: Pillow `BICUBIC`** [M] (`enlarge.py`, output `enlarge.out.txt`, in the `build_preprocess`
scratch folder; Pillow 13.0, OpenCV 5.0 for the comparison only; every case with 1 < f <= 2):

| Check | `NEAREST` | `BILINEAR` | **`BICUBIC`** | `LANCZOS` | cv2 `INTER_LINEAR` | cv2 `INTER_CUBIC` |
|---|---|---|---|---|---|---|
| A. against cv2 `INTER_LINEAR`, real z18/z19 mosaics (5 sample sets, 6 cases): mean / p99 / max | 0.6-8.1 / 5-55 / 45-172 | **0.16-0.22 / 1 / 1** | 0.3-2.7 / 2-16 / 18-46 | 0.4-4.3 / 2-25 / 27-79 | — | 0.3-3.5 / 2-21 / 26-68 |
| B. reconstruction: coarse zoom simulated by `BOX` /2 or /4 from z19/z20 mosaics, enlarged; reference `BOX` of the fine mosaic at the model GSD; mean RMSE over 8 cases | 17.79 | 15.91 | **14.95** | 14.80 | 15.91 | 14.84 |
| C. synthetic decks 1-4 m, 0.6/0.53/0.3 → 0.45/0.3/0.2 m: peak / ideal peak, RMSE vs ideal | 0.996, 7.69 | 0.979, 5.57 (1 m deck 0.94) | **1.024, 4.96** | 1.048, 4.77 | 0.979, 5.57 | 1.048, 4.85 |
| E. time per output Mpx | | 7.0 ms | **9.1 ms** | 11.7 ms | 0.3 ms | |

- Pillow `BILINEAR` is a drop-in for cv2 `INTER_LINEAR` (the pre-D12 proposal): within 1 grey level.
- `BICUBIC` is closer than `BILINEAR` to imagery recorded at the model GSD in **all 8** real reconstruction cases (B: RMSE
  10.8-21.8 against 11.5-22.5) and on thin decks (C), with a slight overshoot (peak 1.02-1.04 for 2-4 m decks). `LANCZOS`
  gains 1 % more RMSE at 1.05-1.06 overshoot and 28 % more time. Since D12 nothing in training or serving uses OpenCV, so
  parity with `INTER_LINEAR` no longer matters: **decided `BICUBIC`**, the same function in training and serving.
- Region rendering needs the two explicit 1-D passes of section 3.3 (max 0 against the whole canvas).

### 4.2 Thin decks through downsampling [M] `resample_thin.py` (output `resample_thin.out.txt`)

Synthetic scene: a straight deck (grey 200) over water (grey 60), width 0.6, 1, 2 m, at 3° and 30°, sub-pixel offset;
native chips at zoom 20/21/22 (lat 0) are area-integrated; each method downsamples them to 0.3, 0.45 and 0.6 m/px. The
reference ("ideal") is the same scene area-integrated directly at the model GSD, which is what a sensor at that GSD records.

Means over zooms 20-22, the three model GSDs and both angles:

| Method | Deck 0.6 m: peak / ideal | 0.6 m: worst column / ideal worst | 1 m: peak / ideal | 2 m: peak / ideal | RMSE vs ideal (grey levels) |
|---|---|---|---|---|---|
| `cv2.INTER_NEAREST` | 1.13 | 1.24 | 1.01 | 1.00 | 8.5 |
| `cv2.INTER_LINEAR` (Ultralytics' resize) | 1.11 | 1.19 | 1.01 | 1.00 | 3.7 |
| `cv2.INTER_CUBIC` | 1.14 | 1.22 | 1.03 | 1.02 | 4.6 |
| **`cv2.INTER_AREA`** | **0.99** | **0.99** | **1.00** | **1.00** | **0.3** |
| Pillow `BOX` | 1.00 | 0.98 | 1.00 | 1.00 | 0.8 |
| Pillow `BILINEAR` (td-hot, spd-hot) | 0.91 | 0.94 | 0.97 | 1.00 | 1.9 |
| Pillow `LANCZOS` | 1.06 | 1.06 | 1.07 | 1.06 | 1.7 |

One case in full, a 1 m deck from zoom 22 to 0.6 m/px at 3° (mean peak / worst column, RMSE):
ideal 0.75 / 0.50; `INTER_AREA` 0.75 / 0.52, 0.3; Pillow `BILINEAR` 0.67 / 0.52, 2.3; `INTER_LINEAR` 0.97 / 0.62, 6.1.

Reading:

- **`INTER_LINEAR` point-samples** a 2 x 2 neighbourhood whatever the factor (16x from zoom 22 to 0.6 m). A sub-pixel deck
  then keeps more contrast than a real sensor would record (1.11x the ideal peak for a 0.6 m deck), with staircase edges,
  and the error grows with the factor (RMSE 3.5 at z20 → 6.2 at z22, for 0.6 m/px). The model would be trained on a look no
  coarse sensor produces.
- **Area filters** (`INTER_AREA`, Pillow `BOX`) reproduce what a sensor at the model GSD records; the deck's contrast falls
  in proportion to its width (a 1 m deck at 0.6 m/px keeps 75 % of its contrast), as it does in the DOTA/GLH-Bridge imagery
  the checkpoints learnt from.
- **Pillow `BILINEAR`** is antialiased (a triangle filter scaled to the factor), so it is smooth but blurs: a further 9 %
  contrast loss for a 0.6 m element.
- **Width matters more than method** at 2 m and above: every method keeps a 2 m deck at full contrast at 0.6 m/px (3.3 px).
  The method decides what happens to handrails, cables, and single-plank or 1 m footbridges.

**Real chips** ([M] `resample_real.py` part 2, output `resample_real.out.txt`). Mosaics of the fAIr sample chips, each method
against `cv2.INTER_AREA` (mean / 99th percentile / max absolute difference, uint8 grey levels):

| Mosaic | f | `INTER_LINEAR` | `INTER_NEAREST` | Pillow `BOX` | Pillow `BILINEAR` | Pillow `LANCZOS` |
|---|---|---|---|---|---|---|
| `deepforest_tree`, z20, lat 8.5, → 0.3 m | 0.49 | 3.9 / 26 / 92 | 14.9 / 94 / 222 | 3.4 / 24 / 66 | 1.9 / 13 / 49 | 2.6 / 13 / 42 |
| same → 0.45 m | 0.33 | 6.7 / 38 / 101 | 17.7 / 107 / 219 | 2.5 / 17 / 44 | 2.6 / 14 / 34 | 2.9 / 14 / 37 |
| same → 0.6 m | 0.25 | 8.7 / 49 / 109 | 20.1 / 115 / 218 | 2.1 / 13 / 34 | 3.0 / 16 / 38 | 3.3 / 15 / 37 |
| `yolo_swag...`, z19, lat 5.6, → 0.45 m | 0.66 | 3.1 / 23 / 90 | 16.4 / 105 / 239 | 5.1 / 38 / 130 | 1.8 / 12 / 42 | 3.1 / 17 / 50 |
| same → 0.6 m | 0.50 | 5.5 / 36 / 123 | 17.7 / 110 / 243 | 3.8 / 27 / 80 | 2.2 / 15 / 72 | 3.0 / 16 / 44 |
| `dinov3_damage`, z18, lat 27.9, → 0.6 m | 0.88 | 0.4 / 3 / 20 | 6.7 / 36 / 189 | 2.9 / 17 / 104 | 0.4 / 2 / 14 | 1.7 / 9 / 48 |

- The mismatch between `INTER_LINEAR` and `INTER_AREA` grows with the shrink factor: a mean of 4-9 grey levels and a 99th
  percentile of 26-49 at f = 0.25-0.5. That is the size of the train/serve gap if one side used Ultralytics' resize and the
  other an area filter: far larger than the JPEG decoder differences (0). It vanishes near f = 1.
- Pillow `BOX` is not `cv2.INTER_AREA` (mean 2-8 apart), so "area" in one library is not "area" in another; pick one
  function, by name, in one place.

**D12 check (2026-11-26)** [M] (scratchpad `resize_box_vs_area/box_vs_area.py`; 15 Freetown chips and a synthetic thin-bar
chip):

- Pillow `BOX` and `cv2.INTER_AREA` are **not** equivalent except at factors 1/2 and 1/4: mean absolute difference 0.9-6.1
  grey levels, max up to 122 at other factors.
- Each is self-consistent: per-chip resize equals whole-mosaic resize, max difference 0.
- **Decision (D12): Pillow `BOX`** for shrinking, in both training-window writing and serving. No OpenCV in the serving image.

### 4.3 Train/serve parity [V][P]

- Ultralytics resizes a training image in `load_image` only when its long side differs from `imgsz`, with
  `cv2.INTER_LINEAR` (`data/base.py:296-310`: `r = imgsz / max(h0, w0)`, `if r != 1: cv2.resize(...)`). The predictor's
  `LetterBox` resizes only when the shape differs (`data/augment.py:1841-1842`). [V]
- So if `bd-hot` writes training windows of exactly `S x S` and trains with `imgsz=S`, Ultralytics never resamples them;
  only augmentation does (`scale`, `degrees`, `translate` in `RandomPerspective`, with `cv2.warpAffine` and border 114,
  `augment.py:1210-1212`), and that is training-only noise. The `LetterBox` check is at `augment.py:1842`. [V]
- The resampling to `model_gsd_m` then lives in one `bd-hot` function used by both `predict_session` and the training
  dataset builder. [P]
- Write training windows **lossless (PNG)**. Ultralytics' own `split_dota` writes JPEG (`data/split_dota.py`, `cv2.imwrite(...
  .jpg)`), which adds a second compression that serving never sees. [V][P]

### 4.4 Out-of-range zooms [P]

| Case | Rule |
|---|---|
| `f > max_upscale` (zoom too coarse; e.g. z17 at 1.06-1.19 m/px for a 0.3 m model is f = 3.5-4) | refuse that mosaic with a clear message: enlarging adds no detail, so the model would see imagery blurrier than any it was trained on at its GSD. Proposed `max_upscale = 2.0`: z18 still works for `model_gsd_m >= 0.3` at every latitude below 60° (f <= 1.99 at the equator) |
| `f` very small (z22 for 0.6 m, f ≈ 1/16) | allowed: each chip shrinks to `n = 14-16` px, and the native mosaic is never built (3.3); the tile count, not memory, is the cost (5.4) |

---

## 5. Windows

### 5.1 Size S [V][?]

- `S` is the ONNX input size, fixed at export (`imgsz` defaults to the training size stored in the checkpoint,
  `research.md` 6.1). The library reads it from `session.get_inputs()[0].shape`, so it is not a user parameter. [P]
- Candidates 640 and 1024. The DOTA docs split DOTA into 1024 x 1024 crops (`split_trainval`, gap 500, rates 0.5/1.0/1.5 in
  the docs example; code default gap 200, rate 1.0: `data/split_dota.py:272-307`). [V]
- **How the published DOTAv1 checkpoints were trained is not documented.** `DOTAv1.yaml` lists 1,411 train and 458 val
  images, the counts of the unsplit DOTA v1.0 images (`cfg/datasets/DOTAv1.yaml:12-14`). If they were trained on those
  unsplit images at `imgsz=1024`, every large image was shrunk to 1,024 px on its long side, so the effective GSD the model
  learnt is coarser than DOTA's native 0.1-4.5 m. [?] Settled only by E3's GSD sweep (0.3 / 0.45 / 0.6 / coarser), not by
  documentation ([docs](https://docs.ultralytics.com/datasets/obb/dota-v2/) do not say).
- **Trade-off, measured (sections 5.3-5.4):** serving CPU per km² is about the same for 640/160 and 1024/256 (3.5 s against
  3.7 s at 0.45 m), but 1024/256 sees every bridge up to 100 m whole against 90 % for 640/160, and gives fewer pieces to join
  in map space. 640 costs about 2.6x less memory per training image, which matters for the GPU batch (D8). [M][P]

### 5.2 Grid and edges [P]

- Step `S - O`. Ultralytics' `get_windows` shifts the last window back so it ends at the image edge
  (`split_dota.py:123-140`) instead of padding; it pads only when the image is smaller than `S`. [V]
- Proposal: the same scheme (no padding except when the mosaic is smaller than `S`), so fewer windows run on fill. Pad with
  114 at the bottom/right only, so window pixel `(0, 0)` stays the mosaic pixel `(x0, y0)`.
- Windows that fall entirely on missing tiles are skipped (validity mask).

### 5.3 Overlap O [M][?]

A bridge is whole in at least one window when its axis-aligned extent `d` (pixels) is at most `O` on both axes; for
`O < d <= S` the chance is `(S - d)/(S - O)` per axis, the two axes independent; beyond `S` it is never whole. Share of
bridges (8 m deck, uniform angle and position) seen whole in at least one window ([M] `whole_in_window.py`; the formula
agrees with a 200,000-draw Monte Carlo, 0.934 against 0.933):

| Model GSD | S / O | 40 m | 60 m | 100 m | 150 m | 200 m | 300 m |
|---|---|---|---|---|---|---|---|
| 0.3 | 640 / 160 | 1.00 | 0.94 | 0.65 | 0.31 | 0.04 | 0.00 |
| 0.3 | 1024 / 256 | 1.00 | 1.00 | 0.93 | 0.71 | 0.48 | 0.09 |
| 0.3 | 1024 / 512 | 1.00 | 1.00 | 1.00 | 1.00 | 0.81 | 0.19 |
| 0.45 | 640 / 160 | 1.00 | 1.00 | 0.90 | 0.66 | 0.43 | 0.04 |
| 0.45 | 640 / 320 | 1.00 | 1.00 | 1.00 | 0.99 | 0.73 | 0.09 |
| 0.45 | 1024 / 256 | 1.00 | 1.00 | 1.00 | 0.93 | 0.79 | 0.49 |
| 0.6 | 640 / 160 | 1.00 | 1.00 | 0.99 | 0.85 | 0.67 | 0.32 |
| 0.6 | 1024 / 256 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 0.72 |

- A bridge axis-aligned in the grid is always whole up to `O·gsd` metres (77 m for 1024/256 at 0.3 m; 115 m at 0.45 m).
- Bridges not whole in any window must be joined in map space (`research.md` section 8, fragment join). The overlap only
  sets how often that join is needed.
- The bridge length distribution of the target areas is unknown; E1 gives it, and `O` is then chosen so that the 90th or 95th
  percentile is whole in at least one window. [?] E1, E6.

### 5.4 Cost of a request [M]

**CPU time per window** ([M] `onnx_time_only.py`, output `onnx_time_only.out.txt`): models built from the Ultralytics YAML
with `nc = 1` and random weights (same graph and compute as trained ones), exported by Ultralytics 8.4.202 (opset 18,
onnxslim), timed with onnxruntime 1.31.1 on this PC (Intel Core i7-14650HX; median of 6 runs after 2 warm-ups):

| Model | S | Output | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|---|
| YOLO11s-obb | 640 | (1, 6, 8400) | 503 ms | 266 ms | 141 ms | 193 ms |
| YOLO11s-obb | 1024 | (1, 6, 21504) | 1,475 ms | 783 ms | 410 ms | 459 ms |
| YOLO26s-obb | 640 | (1, 6, 8400) | 530 ms | 265 ms | 130 ms | 197 ms |
| YOLO26s-obb | 1024 | (1, 6, 21504) | 1,327 ms | 725 ms | 428 ms | 411 ms |
| YOLO11m-obb | 640 | (1, 6, 8400) | 1,702 ms | 912 ms | 460 ms | 453 ms |
| YOLO11m-obb | 1024 | (1, 6, 21504) | 4,222 ms | 2,153 ms | 1,281 ms | 1,197 ms |

The serving pod's CPU and its `FAIR_KNATIVE_ONNX_THREADS` (`fair/serve/base.py:71-73`) are not documented here, so these are
relative numbers. [?] (measure in the inference image on the real pod.)

**Windows and time per request** (lat 27.6, zoom 20, YOLO11s at 4 threads; [M] `window_budget.py`, `window_time.py`):

| Area | GSD | 640 / 160 | 640 / 320 | 1024 / 256 | 1024 / 512 |
|---|---|---|---|---|---|
| 0.25 km² | 0.3 | 16 win, 2.3 s | 25, 3.5 s | 4, 1.6 s | 9, 3.7 s |
| 0.25 km² | 0.45 | 9, 1.3 s | 9, 1.3 s | 4, 1.6 s | 4, 1.6 s |
| 1 km² | 0.3 | 49, 6.9 s | 100, 14.1 s | 25, 10.2 s | 36, 14.8 s |
| 1 km² | 0.45 | 25, 3.5 s | 49, 6.9 s | 9, 3.7 s | 16, 6.6 s |
| 1 km² | 0.6 | 16, 2.3 s | 25, 3.5 s | 4, 1.6 s | 9, 3.7 s |
| 4 km² | 0.3 | 196, 27.6 s | 441, 62.2 s | 81, 33.2 s | 169, 69.3 s |
| 4 km² | 0.45 | 100, 14.1 s | 196, 27.6 s | 36, 14.8 s | 64, 26.2 s |

The window count hardly depends on the zoom: the model canvas has the same ground size whatever the zoom. The zoom sets the
number of **tiles** instead:

| Area (lat 27.6) | z18 | z19 | z20 | z21 | z22 |
|---|---|---|---|---|---|
| 0.25 km² | 22 | 70 | 248 | 932 | 3,606 |
| 1 km² | 70 | 248 | 932 | 3,606 | 14,185 |
| 4 km² | 248 | 932 | 3,606 | 14,185 | 56,265 |

Decoding and resizing cost 0.3-0.5 ms per chip (`cv2.imdecode` 0.27 ms, `INTER_AREA` 0.09-0.27 ms; rasterio open+read
1.36 ms) ([M] `chip_cost.py`), so 14,000 chips is about 5-7 s of CPU. The download happens in `fair/serve/base.py`
before `predict` is called, so the pack cannot stop a huge fetch; it can only refuse after it. [V]

### 5.5 Memory and guard [M][P]

| Item | Size |
|---|---|
| Model canvas, uint8 RGB | 1 km²: 8-44 MB; 4 km²: 33-155 MB (0.6 to 0.3 m) |
| Native canvas if it were held | 1 km² at z22: 2.2-2.8 GB; 4 km² at z22: 8.7-11 GB. Never built with the per-chip route (3.3) |
| One float32 window tensor | 4.9 MB (640), 12.6 MB (1024) |
| Raw output per window | `(1, 6, 8400)` 0.2 MB; `(1, 6, 21504)` 0.5 MB; 200 windows ≈ 40-100 MB |

Proposal: windows are run one at a time and only their raw outputs are kept (`predict_session` returns them; decoding is in
postprocess, as the workspace contract requires). The guard is a **maximum number of windows** per request
(`max_windows`), checked before any window runs, with a message naming the area and the zoom. Its value follows from the pod's
memory and the request timeout, neither of which is documented in the repo. [?] (ask for the real numbers, as the workspace
rules say for GPU limits.)

---

## 6. Tensor [V]

| Item | Value | Source |
|---|---|---|
| Channel order | RGB (Ultralytics reads BGR with cv2 and flips to RGB before the model) | `engine/predictor.py:200-201` |
| Scale | `/255`, values in [0, 1] | `engine/predictor.py:202` |
| Mean / std | none in Ultralytics; the exported graph starts with a convolution on `images` | `predictor.py:202`; `spd-hot/src/spd_hot/preprocess.py:3-5` |
| Layout | float32 NCHW, `(N, 3, S, S)`, C-contiguous | `predictor.py:197-199` |
| Batch axis | the default export has a fixed batch of 1 (`dynamic=False`); run windows one by one, or export with `dynamic=True` / `batch=N` [?] E8 | `research.md` 6.1; `cfg/default.yaml` |
| Pad value | 114 (grey) | `data/augment.py:1713`, mosaic canvas `augment.py:611` |

`window_to_tensor(window_uint8_hwc) -> np.ndarray (1, 3, S, S) float32` is the whole model-space step: transpose, cast,
divide. No resize happens here (the mosaic is already at model GSD, the window already `S x S`).

---

## 7. Metadata contract (`WindowMeta`) [P]

Two frozen dataclasses: one per mosaic (map space lives here only), one per window (model space). The window part is all the
decoder needs; the mosaic part is all the georeferencing needs. Plain numbers only (no rasterio or affine objects), so the
metadata pickles cheaply and tests build it by hand.

```python
@dataclass(frozen=True)
class MosaicMeta:              # one per mosaic, shared by its windows
    mosaic_id: int
    zoom: int
    tile_x0: int               # XYZ index of the canvas's top-left tile (native zoom)
    tile_y0: int
    tiles_wide: int            # canvas size in tiles
    tiles_high: int
    chip_px: int               # source chip size, 256 for fAIr
    tile_px: int               # n: one tile's size at model GSD (section 3.3)
    width: int                 # canvas pixels at model GSD = tiles_wide * tile_px
    height: int
    left: float                # EPSG:3857 metres of the canvas's top-left corner
    top: float
    res: float                 # EPSG:3857 metres per model pixel (square) = tile size / tile_px
    lat_ref: float             # degrees, latitude of the canvas's centre row
    ground_gsd_m: float        # res * cos(lat_ref): ground metres per model pixel at lat_ref
    missing: tuple[tuple[int, int], ...]   # (column, row) of tiles inside the canvas with no chip (filled with 114)

    crs: str = "EPSG:3857"

@dataclass(frozen=True)
class WindowMeta:
    mosaic: MosaicMeta
    x0: int                    # window top-left in canvas pixels
    y0: int
    size: int                  # S, equal to the ONNX input
    valid_w: int               # canvas pixels inside the window (< S only at the canvas's right edge)
    valid_h: int
```

Mapping, continuous corner coordinates (section 1.1):

| From → to | Formula |
|---|---|
| window `(u, v)` → canvas | `(u + x0, v + y0)` |
| canvas → EPSG:3857 | `X = left + (u + x0)·res`, `Y = top - (v + y0)·res` |
| EPSG:3857 → EPSG:4326 | `lon = X/R·180/π`, `lat = (2·atan(exp(Y/R)) - π/2)·180/π` (closed form; pyproj gives the same) |
| canvas → source chip | `tx = tile_x0 + floor((u + x0)/tile_px)`, `ty = tile_y0 + floor((v + y0)/tile_px)`; name `OAM-tx-ty-zoom` |
| canvas px → ground metres | `· ground_gsd_m` (error under 0.2 % across 10 km, section 1.3); for metrics reproject to UTM |

Rules [P]:

- Postprocessing drops boxes whose centre falls in padding (`u >= valid_w` or `v >= valid_h`) or on a missing tile.
- `left`, `top`, `res` must reproduce the tile maths exactly; a test compares them with the `.aux.xml` georeference of real
  chips (section 1.4) after converting that to EPSG:3857.
- The decoder never reads `mosaic`: model space and map space stay separate, as the workspace rules require.

---

## 8. Training side

### 8.1 Same windows as serving [P]

Each ZenML step is its own pod, so the training step rebuilds everything from the dataset it is given: list the chips, split
(8.4), group and paste per split with the same `n`, cut windows, and write the Ultralytics folder into its own temporary
directory. The functions are the serving ones; only the label transform and the file writer are training-only.
**Built (part E, 2026-11-26):** `bd_hot.dataset` (labels → boxes, split, window labels, rendering) and
`bd_hot.yolo_dataset` (Ultralytics folder in a temporary directory, removed afterwards), numpy and Pillow only; tests
`tests/test_dataset.py`, `tests/test_yolo_dataset.py`. `plan_training_windows` calls `plan_mosaics` per split and
`iter_training_windows` renders with `iter_window_images`; a test checks that every written window equals the serving
window byte for byte (greyed pixels aside). `max_windows` is a serving guard and does not limit training. The notes marked
**Built** below say where the code settles or changes the proposal.

### 8.2 Labels → boxes in window pixels [V][P]

fAIr datasets are chips of one zoom plus one labels GeoJSON (`fair/datasets.py:224-276`, `materialize_dataset(..., zoom,
geometry_type)`); the GeoJSON CRS is read from its legacy `crs` member, else EPSG:4326 (`spd_hot/dataset.py:70-77`). [V]

1. **Geometry.** A `man_made=bridge` outline (or any polygon label) becomes its minimum rotated rectangle. **Correction
   (built):** OSM bridge **ways** are turned into boxes in `src/` (`bd_hot.dataset.bridge_boxes`), not in `research/`:
   datasets built in fAIr from OSM are lines (datasets.md 4.1, 4.4), so the pack must box them; only the fitted width rule
   comes from E1. Built rules: bridges are selected from the OSM `tags` (datasets.md 4.4 step 1); the minimum-area
   rectangle is computed in numpy (rotating calipers; equal to `shapely.oriented_envelope` near the origin, and exact at
   EPSG:3857 magnitudes, where the GEOS rectangle missed points by 1e-5 m in the test); a way is split by Douglas-Peucker
   with a tolerance of half the deck width, and each piece becomes the rectangle along its chord, widened by half the deck
   width on each side (flat ends); deck width = `width` / `est_width` + 1 m (tags up to 40 m), then E1's measured class
   table `DECK_WIDTH_BY_CLASS_M` (raised for 3+ `lanes`), then `default_width_m` = 10 m (railways, unknown classes)
   [M] E1, 2026-11-27. Ways of one structure are not clustered yet (datasets.md 4.4 step 3).
2. **Project to EPSG:3857.** **Built** with the closed form of `bd_hot.tiles` (spherical Mercator, what `pyproj` computes
   for EPSG:4326 → 3857), so no `pyproj`. Widths are ground metres, so they are multiplied by the Mercator scale
   `1/cos(lat) = cosh(y/R)` before boxing. Mercator is conformal: inside a bridge it is a similarity (same scale both
   ways, angles kept), so a minimum rotated rectangle computed in EPSG:3857 is still the minimum rectangle on the ground,
   and the affine to model pixels (a pure scale and shift) keeps it a rectangle. [V reasoning; M]
3. **To canvas pixels:** `u = (X - left)/res`, `v = (top - Y)/res`. Then per window subtract `(x0, y0)`.
4. **Cut by the window edge.** `visible = box ∩ (window ∩ canvas, minus missing tiles)`; `iof = area(visible)/area(box)`
   (for a long thin box this is the visible share of its length).

   | Case | Ultralytics reference | Proposal |
   |---|---|---|
   | `iof >= cut_iof_thr` | `split_dota` keeps objects with `iof >= 0.7` (`data/split_dota.py:156-175`) and clips them with `Instances.clip(..., preserve_obb=True)`: the visible part becomes the rectangle, aligned with the original box, that bounds it (`utils/instance.py:382-422`; called at `split_dota.py:222-224`) | same: keep and clip with the same orientation-preserving rule |
   | `0 < iof < cut_iof_thr` | dropped from the labels, but its pixels stay in the image: a visible, unlabelled bridge stub | **grey**: paint the visible part 114 (plus a 2 px margin) so the model never learns a visible bridge as background; or **clip all**: keep every stub longer than a minimum. E4 compares them [?] |
   | `iof = 0` | — | nothing |

   Ultralytics' own training augmentation already re-cuts boxes (mosaic, `RandomPerspective`) and keeps a stub when its
   axis-aligned box is wider and taller than 2 px, keeps more than 1 % of its area, and has an aspect ratio below 100
   (`data/augment.py:776-777, 1252-1258, 1413-1454`). So "clip all" is what Ultralytics does inside training, and the 0.7
   threshold applies only to its offline DOTA split. [V]

   **Built** (`bd_hot.dataset.window_labels`). The names reconcile this table with augmentation.md 6.2, whose
   `clip_or_grey`, `clip_all` and `iof` are `grey`, `clip` and `iof` here. A cut part is clipped with the
   orientation-preserving rule above, then:

   | `cut_policy` | cut part labelled when | otherwise |
   |---|---|---|
   | `grey` (default, PROVISIONAL until E4) | `iof >= cut_iof_thr` (0.7) **or** visible length along the axis `>= cut_length_ratio` (2) × deck width (augmentation.md 4.7: a long bridge is not greyed for a small visible share, and the label's long side stays on the axis) | painted 114: whole box + 2 px |
   | `clip` | always | — |
   | `iof` | `iof >= cut_iof_thr` | left visible, unlabelled (the Ultralytics reference) |

   A cut part under 2 px on a side is never labelled (Ultralytics' `wh_thr = 2` would drop it and leave its pixels):
   `grey` and `clip` paint it. Painting never covers a labelled box. Missing tiles cut a box as a window edge does. The
   fourth E4 arm, bridge-centred windows (`bridge_centred_windows`, default true as augmentation.md 6.2 proposes,
   PROVISIONAL): in training only, one extra window at a seeded random offset for each bridge that no grid window shows
   whole although it fits in one and lies on chips only.
5. **Aspect-ratio trap.** The `ar < 100` rule above uses the axis-aligned box. A 1.5 m x 150 m footbridge lying along an
   image axis at 0.3 m/px is 5 x 500 px, so every augmented copy of it is dropped. `degrees` rotation reduces the effect.
   [V rule; P mitigation]
6. **Difficult objects.** DOTA marks some objects `difficult`; Ultralytics' DOTA converter ignores that column and trains
   on every object (`data/converter.py:519-535`). There is no ignore label, which is why the grey policy exists. [V]
7. **Write** `0 x1 y1 x2 y2 x3 y3 x4 y4`, normalised by `S`, clipped to [0, 1] (the loader rejects values above 1.01 or below
   -0.01, `data/utils.py:473-475`). Corner order does not matter: Ultralytics recomputes the box with `cv2.minAreaRect`
   (`utils/ops.py:383-411`). [V]

### 8.3 Files [V][M][P]

- `images/{train,val}/<z>_<mosaic>_<x0>_<y0>.png` and `labels/{train,val}/<same>.txt`, plus `data.yaml` with `nc: 1`
  and `names: {0: bridge}` (built; Ultralytics accepts a list or a dict, `data/utils.py:60`), as
  `spd_hot/yolo_dataset.py:59-101` writes it. The windows are new pixels, so they are written, not linked. Built as
  `bd_hot.yolo_dataset.yolo_dataset(plan)`: a context manager that writes into a new temporary directory, yields
  `data.yaml`, and removes the folder on exit, also on an error; a non-empty folder is refused.
- **PNG, not JPEG** (section 4.3). Size per window from a real z19 mosaic ([M] `png_size.py`): 0.96-1.01 MB at 640,
  2.5-2.6 MB at 1024 (JPEG-95 would be 0.26-0.76 MB). A 4 km² training AOI at 0.3 m and 1024/256 is 81 windows, about 210 MB.
- **Empty windows**: a missing or empty label file is a background image (`data/utils.py:494-498`). Keep every window with a
  bridge; sample windows without one to a ratio `empty_window_ratio` (E4). Skip windows that lie wholly on missing tiles. [P]
  **Built:** the ratio is empty windows **per window with a labelled bridge** (the definition of section 9 and
  datasets.md 6.2; augmentation.md 4.9 and 7.3 give a share of all windows instead). PROVISIONAL default 1/3, the 25 %
  share of augmentation.md 7.3 round 1. Drawn with `split_seed`, in training only; validation keeps every window (natural
  ratio). With no labelled bridge in training, every training window is kept and a warning is logged.
- **Train with `imgsz = S`**, so Ultralytics never resizes the windows (section 4.3). [V]
- Remove the folder after training (`spd_hot.yolo_dataset.remove_yolo_dataset` pattern), as the workspace rules require. [V]

### 8.4 Spatial split consistent with windows [V][P]

- `spd-hot` splits by blocks of `block_size = 4` tiles (`spd_hot/dataset.py:31-56`, mapping mixed zooms to the finest one),
  so neighbouring chips, which share content, stay in one split. [V]
- For windows, a block of 4 tiles is too small: at z19 and lat 27.6 it is 271 m, while one 1024 px window at 0.45 m covers
  461 m. Proposal: block side `K = ceil(block_m / tile_ground_m)` tiles with `block_m >= S · model_gsd_m` (one window), so
  `K = 7` at z19 and 14 at z20 for that case. [P]
- Split the **chips** by block first, then build mosaics **per split**: no window can mix train and validation chips.
- A bridge cut by a block border belongs to the split holding its box centre; its part on the other side is greyed (the same
  rule as 8.2.4), so the validation set never contains half of a training bridge. [P]
- **Built** (`bd_hot.dataset.split_chips`): blocks aligned on the tile grid of the finest zoom, `K` as above (a test
  reproduces 7 at z19 and 14 at z20); a dataset smaller than two blocks gets halved blocks, with a warning (the fAIr
  `sample/` of 8 × 8 tiles needs a split too). Blocks are drawn in a `split_seed` order and added to validation while that
  brings it closer to `val_ratio` of the chips (spd-hot takes blocks until it reaches the target, which can overshoot by a
  whole block); both splits keep a chip. A bridge belongs to the split under its centre, else under its quarter points,
  else its ends. **Buffer** (`split_buffer_m`, research.md 0.4.5): training chips within that ground distance of a
  validation chip go to neither split. No document gives a size, so it is off by default [?] E4, and the split relies on
  the greying above.
- Validation windows use the serving `S` and `O`, so the validation score includes the cut-and-merge effects (E6). [P]

---

## 9. Parameters

Keys the preprocessing reads. "E3/E4" means measured first, not guessed. Each key is declared in the STAC and read by the code.

| Key | Stage | Type | Default | Safe range | Why |
|---|---|---|---|---|---|
| `model_gsd_m` | preprocess (serve and train) | float | E3/E4; candidates 0.3, 0.45, 0.6 [?] | 0.15-1.2 [P]: below 0.15 a 1024 window sees only 150 m; above 1.2 a 4 m deck is under 4 px | ground size of a model pixel. A property of the trained model: training and serving must use one value, so declare the same default in `training.*` and `inference.*` and document that changing it at inference is an experiment |
| `window_overlap_px` | preprocess | int | E1/E6; start 256 at S = 1024, 160 at S = 640 [P] | `0 <= O <= S/2` | how often a bridge is whole in one window (section 5.3) |
| `max_upscale` | preprocess | float | 2.0 [P] | 1-4 | refuse zooms too coarse for the model (section 4.4) |
| `max_windows` | preprocess | int | from the pod's memory and timeout [?]; built with a provisional 1,000 (300 s timeout / 0.24 s per 1024 px s-model window, rounded down) | >= 1 | refuse requests too big to finish (section 5.5) |
| `max_mosaic_px` | preprocess | int | from the pod's memory [?]; built with a provisional 8192² (201 MB of uint8 RGB) | >= (S+1)² | pixels rendered at once: a larger mosaic is rendered block by block of whole windows, not refused (section 3.1) |
| `training.cut_iof_thr` | training labels | float | 0.7 ([V] Ultralytics `split_dota`) | 0.3-0.9 | when a cut bridge is kept (section 8.2); expose only if E4 shows it matters |
| `training.cut_policy` | training labels | str | built `grey`, PROVISIONAL until E4 [?] | `grey`, `clip`, `iof` | cut parts that are not kept (8.2.4) |
| `training.cut_length_ratio` | training labels | float | built 2, PROVISIONAL until E4 B2 [P] | 1-4 | `grey` also keeps a cut part this many deck widths long (8.2.4) |
| `training.bridge_centred_windows` | training data | bool | built true, PROVISIONAL until E4 B3 [P] | — | an extra window on each bridge no grid window shows whole (8.2.4) |
| `training.empty_window_ratio` | training data | float | built 1/3 (a 25 % share), PROVISIONAL until E4 [?] | 0-5 | windows without a bridge per window with one (8.3) |
| `training.default_width_m` | training labels | float | built 10 (E1: pooled road median 10.1 m) | > 0 | deck width of a bridge way with no usable tag and no class in E1's table (railways, unknown classes) (8.2.1) |
| `training.split_buffer_m` | split | float | built 0 (off) [?] E4 | >= 0 | training chips this close to validation go to neither split (8.4) |
| `val_ratio`, `split_seed` | split | float, int | 0.2, 42 ([V] compulsory, `research.md` section 2) | (0, 0.5), any | fAIr split keys |

Not parameters (constants fixed by training or the export) [P]:

- `S`: read from `session.get_inputs()[0].shape`;
- pad value 114; resampler Pillow `BOX` for shrinking (D12) and Pillow `BICUBIC` for enlarging (section 4.1) [M];
- RGB `/255`, no mean/std; split block size (derived from `S · model_gsd_m`).

The parsers tolerate `None` and missing keys, as in the other libraries.

---

## 10. Corrections to `research.md`

| `research.md` | Says | Correction |
|---|---|---|
| 2, Input row | "3-band RGB GeoTIFF chips `OAM-{x}-{y}-{z}.tif`" | Served and dataset chips are **JPEG files named `.tif`**, georeferenced by a `.tif.aux.xml` sidecar in **EPSG:4326** (section 2.1). The spd-hot and td-hot research chips are real GeoTIFFs in EPSG:3857, which is why this was not noticed. |
| 2, Live serving row | `_MIN_ZOOM`, `_MAX_ZOOM` at `fair/serve/base.py` lines 29-30 | Lines 31-32 on `develop` (the branch checked out now); the values 14 and 22 are unchanged. |
| 7.2 step 2 | "resize each chip by that scale, and paste it at its tile position" | Correct only when the chip size at model GSD is rounded to a whole number `n`; with a fractional size the chips leave seams. With `n` integer the result is byte-identical to resizing the whole mosaic (section 3.3). |
| 7.2 step 2 | "A test checks it against the GeoTIFF transform" | The transform to check is the EPSG:4326 one in the sidecar; convert it first (section 1.4). |
| 7.3 | `S` as a setting | `S` is not a parameter: it is the ONNX input size, read from the session (section 5.1). |
| 9.1 `split_dataset` | "Blocks must be at least one training window wide" | Agreed; quantified in section 8.4 (7 tiles at z19, 14 at z20, for 1024 px at 0.45 m and lat 27.6). |
| 9.1 cut bridges | "DOTA uses 70 % of the area; Ultralytics `split_dota` uses `iof_thr=0.7`" | Right for the offline split; but Ultralytics' training augmentation keeps any stub above 1 % of the area (section 8.2), so the two disagree inside Ultralytics itself. |

---

## Recommendations for bd-hot

1. **Georeference from the name.** `tiles.py` computes EPSG:3857 bounds from `(x, y, z)`; the chip's own transform is only
   cross-checked in tests. Reuse `spd_hot.tiles.parse_oam_tile` (`fullmatch`) and `tile_gsd_m`. [P]
2. **Read chips with one decoder** that ignores the extension: **Pillow** (built; same bytes as rasterio on 540 real chips,
   section 2.2), accept 8-bit only (16-bit PNG refused by its raw mode), convert palette and grey explicitly, and use alpha
   as validity when present. [M]
3. **Mosaic by pasting** at tile indices, grouped by zoom and adjacency; never `rasterio.merge` in EPSG:4326 (blank seams,
   section 3.2). [M]
4. **Resize per chip to `n = round(256·f)`** with Pillow `BOX` when shrinking (D12, decided: not equivalent to
   `cv2.INTER_AREA`, and no OpenCV in the serving image); enlarge with Pillow `BICUBIC` in two explicit 1-D passes when
   `f > 1` (section 4.1); refuse `f > max_upscale` (2.0). Store the effective `res`. [M][P]
5. **One function for train and serve.** Write training windows of exactly `S x S` as PNG and train with `imgsz = S`, so
   Ultralytics never resizes them; the same Pillow `BOX` resize writes the training windows and serves (D12). Do not let
   Ultralytics resize from chips (its `INTER_LINEAR` differs from `INTER_AREA` by a
   mean of 4-9 grey levels at the shrink factors in question). [V][M]
6. **Windows** on the `get_windows` grid (last window flush with the edge, 114 padding only when the canvas is smaller than
   `S`); one window at a time; keep only raw outputs plus `WindowMeta`. [P]
7. **Start with `S = 1024`, `O = 256`** if the model is trained at 1024: at 0.45 m it sees every bridge up to 100 m whole
   and 93 % of 150 m bridges, for 9 windows per km². Choose `O` from E1's length distribution. [M][P]
8. **Labels**: polygons → `oriented_envelope` in EPSG:3857 → canvas pixels → per-window clip with the
   orientation-preserving rule; grey or clip the stubs under `cut_iof_thr` (E4 decides); split chips by blocks at least one
   window wide, then mosaic per split. [P]
9. **Tests (offline, generated fixtures)**: tile bounds against a JPEG chip with an `.aux.xml`; per-chip resize equals
   whole-canvas resize; a deck drawn at a known place comes back at the right EPSG:3857 and EPSG:4326 coordinates through
   `WindowMeta`; window grid counts; label clipping keeps the angle; missing tiles give 114 and a mask. [P]

## Open questions

| # | Question | What settles it |
|---|---|---|
| Q1 | At which effective GSD were the Ultralytics DOTAv1 OBB checkpoints trained (unsplit images shrunk to 1,024, or 1,024 crops)? | E3: zero-shot AP per `model_gsd_m` (0.3 / 0.45 / 0.6 / 0.9) |
| Q2 | `model_gsd_m` | E3 (zero-shot) then E4 (fine-tune), per GSD |
| Q3 | Bridge length distribution, hence `O` | E1 |
| Q4 | Pod CPU, `FAIR_KNATIVE_ONNX_THREADS`, memory and request timeout | ask the platform team; then set `max_windows` and choose S / model size |
| Q5 | What the OAM tile server returns at the edge of an image (fill value; any PNG with alpha?) and whether other fAIr imagery sources return RGBA | fetch a few edge tiles during E3 data collection (log the download) |
| Q6 | Grey or clip for cut bridges; `cut_iof_thr`; `empty_window_ratio` | E4 |
| Q7 | Fixed batch of 1 or a dynamic batch at export; is batching windows faster on the pod's CPU? | E8 (time both exports on the pod) |
| Q8 | Is a GSD rounding error of up to 3.6 % (z22, high latitudes) harmful? | E3: score at `n` and `n ± 1` on the same windows |

## Sources

Local code read:

- `fAIr_repos/fAIr-models` (branch `develop` checked out): `fair/serve/base.py`, `fair/datasets.py`, `fair/utils/data.py`,
  `uv.lock`, `models/yolo_swag_waste_grid_segmentation/pipeline.py`, `models/deepforest_tree/pipeline.py`,
  `models/dinov3_damage/pipeline.py`, `git show models/deepforest_unet_tree:models/deepforest_unet_tree/pipeline.py`
- `fAIr_repos/fAIr`: `backend/datasets/tasks.py`, `backend/predictions/tasks.py`, `backend/shared/chips.py`
- geomltoolkits 2.1.0 (`fAIr_repos/fAIr-utilities/.venv`) and 2.1.2 (sdist, see below): `downloader/tms.py`,
  `geometry/tiles.py`
- `fair_models/swimming_pool/spd-hot/src/spd_hot/{preprocess,tiles,dataset,yolo_dataset}.py`,
  `research/analysis/download_pool_aois.py`
- `fair_models/tree/td-hot/src/td_hot/{preprocess,tiles}.py`
- Ultralytics 8.4.202 (`HOTOSM/.venv`): `data/base.py`, `data/augment.py`, `data/dataset.py`, `data/utils.py`,
  `data/split_dota.py`, `engine/predictor.py`, `utils/patches.py`, `utils/ops.py`, `utils/instance.py`, `utils/tal.py`,
  `cfg/default.yaml`, `cfg/datasets/DOTAv1.yaml`

Web: [Ultralytics DOTA dataset docs](https://docs.ultralytics.com/datasets/obb/dota-v2/),
[geomltoolkits on PyPI](https://pypi.org/project/geomltoolkits/).

Scratch folder (scripts and outputs): `C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\preprocessing\`

- `inspect_chips.py`: chip format, CRS, transform against tile maths
- `geo_checks.py`: GSD table, 4326 row error, scale drift, `rasterio.merge` seams
- `resample_thin.py`, `resample_thin.out.txt`: thin decks through seven resamplers
- `resample_real.py`, `resample_real.out.txt`: JPEG decoders, resamplers on real mosaics, edge geometry, `INTER_AREA` when
  enlarging, strips
- `area_checks.py`, `area_checks.out.txt`: `INTER_AREA` against an exact box integral; per-chip against whole-canvas resize
- `window_budget.py`, `window_budget.out.txt`; `window_time.py`, `window_time.out.txt`: tiles, chip size `n`, canvas,
  windows, memory, time
- `whole_in_window.py`, `whole_in_window.out.txt`: share of bridges whole in a window
- `onnx_timing.py` (export of random-weight YOLO11s/m-obb and YOLO26s-obb, `nc = 1`, from the Ultralytics YAML; no weights
  downloaded), `onnx_time_only.py`, `onnx_time_only.out.txt`, `onnx_timing.out.txt`; the exported files are in
  `onnx_timing/` (`*_obb_640.onnx`, `*_obb_1024.onnx`, random weights, for timing only)
- `chip_cost.py`, `chip_cost.out.txt`: decode and resize time per chip
- `png_size.py`, `png_size.out.txt`: size of a training window on disk

Scratch folder of the library build (part A, 2026-11-26):
`C:\Users\iabde\AppData\Local\Temp\claude\9da59ae718c12e92\1bf2dd77-c999-4046-a0ad-2511890a123c\scratchpad\build_preprocess\`
(durable copy in the backup folder's `scratchpad\build_preprocess\`)

- `chip_reader.py`, `chip_reader_ycbcr.py` (+ `.out.txt`): Pillow against rasterio on real chips; Pillow modes and raw
  modes of RGBA, palette, grey, 16-bit and float files
- `enlarge.py`, `enlarge.out.txt`: enlarging resamplers (A-E of section 4.1), region rendering with Pillow's 2-D call
- `box_debug.py`, `box_debug2.py` (+ `.out.txt`): where Pillow's 2-D region resize differs from the whole canvas
- `two_pass.py`, `two_pass.out.txt`: explicit 1-D passes, region = whole canvas
- `box_shape.py`, `box_shape.out.txt`: `BOX` per chip against the whole mosaic for square and non-square mosaics
- `real_smoke.py`, `real_smoke.out.txt`: the built library on real sample chips (block streaming = whole canvas; canvas grid
  against the EPSG:4326 sidecars within 7e-9 model px)
- `geomltoolkits_212_src/geomltoolkits-2.1.2.tar.gz` (26 kB sdist from PyPI, downloaded 2026-11-25 to read `tms.py`; not
  installed)

Real chips used (read only): the `sample/chips-*` folders of `fAIr-models/models/{yolo_swag_waste_grid_segmentation,
deepforest_tree,dinov3_damage}`; `spd-hot/data/pools-z18/manila-philippines/chips`;
`tree/data/guru_boxes/val/chips`.
