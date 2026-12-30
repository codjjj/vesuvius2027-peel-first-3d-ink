---
license: cc-by-nc-4.0
tags:
  - vesuvius-challenge
  - herculaneum
  - 3d-ink-detection
  - micro-ct
  - pytorch
pretty_name: Vesuvius 2027 Peel-First v11.0 — 3D Ink Detection Models
---

# Vesuvius Challenge 2027 — Peel-First `v11.0` (`v11_champ`) 3D Ink Detection Weights

Segmentation-free, single-crop (`<= 2.5 mm`) 3D ink detection weights and reproducible inference pipeline for the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize**, upgrading our frozen `v10.0` baseline (`codjjj/vesuvius2027-peel-first-v10`) with **zero additional training data** (trained strictly on the identical immutable `66.85 GB` `v10_master_legal` corpus).

- **License:** **`CC BY-NC 4.0`** (weights & training data — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md)) / **MIT** (inference & training code — [`LICENSE`](../../LICENSE))
- **Canonical Locked Spec:** [`config/v11_champ_roster.json`](../../config/v11_champ_roster.json) (`--preset v11_champ` in [`scripts/infer_volume.py`](../../scripts/infer_volume.py))
- **Runtime:** **Python `>= 3.12`**, **`zarr>=3.0`**, `vc-delta3d>=0.1.0` (native Zarr v3 support for all `20261223*.vcd3d.zarr` scans), PyTorch `>= 2.3`
- **Single-Crop Compliance (`<= 2.5 mm`):** Strictly **`256³` voxels** (`2.397 mm` @ `9.362 µm`; `2.212 mm` @ `8.640 µm`; automatically scaled down to `224³` @ `10.0 µm`, `192³` @ `12.0 µm`, or `128³` @ `16.0 µm`) per forward pass with seam-free `--blend-mode core_gaussian` (`sigma = 48 vx`, `core_margin = 32`, `seam_max_ratio = 1.0118`) simple overlap blending (Exception 2) and optional umbilicus orientation (Exception 1). Zero segmentation/mesh dependency; single fixed model and hyperparameters across all 13 evaluation scrolls.
- **Whole-Competition Runtime Budget (`13` Eligible Reserved Thirds):** With `--preset v11_champ --compile-models` (`torch.compile` strict-static selective Inductor acceleration), `512³ |u1` end-to-end production CLI verification (`125` stride-128 crops, exact `±4` OME-Zarr v0.4 PASS, `n_weights_manifest = 9`) runs at **`4.757 s/crop`** including cold compile warmup (**`~4.33 s/crop`** steady-state), corresponding to **`~977–1,073` A800 GPU-hours** across all `812,326` non-empty stride-128 crops in the 13 reserved thirds (embarrassingly parallel across GPUs via `--worker i --workers N --resume`).
- **Zero External Backbone Dependency:** The official exempt DINOvol backbone (`g256_compassrope_qknorm_step_781000`) is vendored in [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) (MIT/Apache-2.0, `0.000e+00` numerical parity in fp32 & bf16) — **no external `dinovol_2` install required**.
- **Preferred Thin-Slab Declaration (`±4` vx) & Honest Bleed Trade-Off:** Pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr export with preferred rendering slab **`±4` voxels centered on the recto surface** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`, `9` slices ≈ `77.8–84.3 µm`), written directly into output OME-Zarr `.zattrs`. On `v11_champ`'s own `PHerc0358` human-labeled depth profiles (`9.362 µm`), ink signal remains strong at `d=+3` (`AUC 0.9046` / `contrast 0.3002` on `2026 vctomo`; `AUC 0.9013` / `contrast 0.2569` on `2025 nabu`) and `d=+4` (`AUC 0.8104` / `0.8004`) because `v11` writes ink ~1–2 voxels deeper than the mesh on this scroll (contrast peaks at `d=+1`, AUC peaks at `d=+2`, while `d=-3..-5` is near chance `0.46–0.56`). In an earlier `±2 -> ±4` full-slab diagnostic sweep on `v10_champ`, expanding from `±2` to `±4` raised slab AUC on `PHerc0358` human labels (`2026: 0.871 -> 0.906`, `2025: 0.874 -> 0.889`) and on `v10` reader-proxy masks (`PHerc0211: 0.983 -> 0.995`, `PHerc1545: 0.842 -> 0.935`), with disclosed neighbor bleed at `±4` of `1.23%` on `PHerc0358_folds` and `0.67% -> 1.05%` (`+0.38 pp`) on tight `133 µm` `PHerc1545`.
- **Reserved-Region Non-Overlap (`0` Violations, Identical `v10` Dataset Bundle):** **`0` violations** across the exact same **`21,773`** unified verified disclosure rows published in `codjjj/vesuvius2027-peel-first-v10-datasets` (`c6cccf379b8b4c09d976101bdbb81d8f0d08526e`, `66.85 GB`), all `20` upstream base weights (`config/weights_provenance.json`), all `16` trained/souped checkpoints + `13` Stage-1/WiSE-FT parents + `4` audited `SAFE_FOR_KD` Paranke teachers (`config/v7_trained_weights_provenance.json`).

---

## 1. Key Upgrades Over `v10.0` (`Peel-First v11.0` / `--preset v11_champ`)

1. **4-Teacher Full-3D Paranke KD WiSE-FT Reader Upgrade (`w25b` 50/50 Soups + MIT `rectina_m4`):**
   - Upgrades the `Nestor` 2-ch (`w25b_d1_2ch_v10data_wiseft50_v10`), `Nestor` 1-ch (`w25b_d1_1ch_v10data_wiseft50_d1w50`), and `Swin3D` (`w25b_swin_v10data_wiseft50_v10`) slots via `50/50` WiSE-FT souping with 4-teacher matched-temperature distillation from four audited `SAFE_FOR_KD` `CC BY-NC 4.0` `223M` full-3D `ParankeResUNet3D` ink teachers (`studio_multiscroll_cpt_ema`, `studio_softloss_ema`, `paranke_thin15_w96`, `expanded9_model`; `0` GP2027 training pixels), trained strictly on the existing `v10` archives (`0` new training data).
   - Adds MIT **`evilaliv3/rectina` (`rectina_m4`, `w=0.20`, `rot1`, `use_witness=True`)** alongside `ka_v4_w35` (`w=0.12`, `rot1`, `use_witness=True`) with `chiral_agree_mode="soft_3fam"` and calibrated per-backbone depth offsets (`0.0, -1.0, +1.0, +1.0, +1.0`):
     - **vs Frozen `v10_champ`:** lifts `9.362 µm` `PHerc0358 2026 vctomo` human-labeled `u8` Slab AUC by **`+2.78 pp`** (`0.9083 -> 0.9361`), `d=0` Surf AUC by **`+6.09 pp`** (`0.8258 -> 0.8867`), and cuts `FPR@80` by `3.7×` (`8.92% -> 2.42%`); lifts `PHerc0211_cracks` agreement vs 2D `argus-v3` (`auc_slab_vs_argus2d`) by **`+2.17 pp`** (`0.9402 -> 0.9619`); and lifts `Unseen-3` mean by **`+0.58 pp`** (`0.81263 -> 0.81846`, `d=0` Surf `+1.42 pp`).
     - **vs Matched `g1` (`v10` weights on the `v11` peel):** lifts `PHerc0358` 2-vol `9.362 µm` mean by **`+1.50 pp`** (`0.9135 -> 0.9284`, `FPR@80 4.25% -> 2.62%`) and `PHerc0211_cracks` agreement vs 2D `argus-v3` by **`+2.26 pp`** (`0.9393 -> 0.9619`).
2. **High-Recall Anti-Needle Sheet Peeling, AtlasMiniH Dropout Rescue & Voronoi Guard:**
   - Enables `peel_mode="high_recall"`, 3-guard harmonic hole bridging (`bridge_interior_holes=True`), anti-needle tangent clamp (`extrap_clamp_vx=3.5`, eliminating crack-lip height spikes with `0.000` bias on intact tilted planes), trust-weighted `height_smooth_passes=1`, targeted `AtlasMiniH` dropout rescue (`dropout_aux_amp=0.8`, `anchor_pool_k=5`, `anchor_close_scale=0.65`, `aux_peak_radius=5`, `aux_dropout_min_px=150`, `aux_dropout_min_frac=0.08`), cross-sheet Voronoi separation guard (`voronoi_margin_vx=0.5`, `voronoi_ramp_vx=0.75`, `sep 2.5–3.5 vx`), and `grazing_polarity_cos_thr=0.25` (plus automatic `AutoFocus3D` polarity rescue whenever `outward_zyx is None`).
3. **Seam-Free `--blend-mode core_gaussian` & Crisp Flat `XZ` Writeback (`AutoFocus3D v2`):**
   - Replaces `gaussian` with `core_gaussian` (`core_margin=32`, `sigma=48 vx`), achieving **`seam_max_ratio = 1.0118`** across all 30 interior chunk seams on `512³ |u1` while keeping `AutoFocus3D v2` (`fixed_height_shift=0.0`, `zero_vx=2.6`, `read_depth_shift=0.0`, `p2_shares_log60`, linear `u8_gamma=1.0`) flat and single-sheet sharp (**`FWHM = 36.7 µm`** pooled, **`35.2 µm` / `loc = 409.0` / `bleed_far8 = -0.0008`** on `PHerc1447 w060`).

### Known Trade-Offs & Regressions vs Frozen `v10.0` (Full Disclosure)

We promote `v11.0` for its substantial `9.362 µm` cross-scroll and cracked-papyrus gains (`+2.78 pp` `PHerc0358`, `3.7×` lower `FPR@80`, `+1.42 pp` `U3 d=0` surface), while transparently disclosing the main regressions against frozen `v10.0` (full values in §5; `v10_champ` remains preserved immutably at `codjjj/vesuvius2027-peel-first-v10`):

| Metric | Frozen `v10_champ` (`8` w, `gaussian`) | Locked `v11_champ` (`9` w, `core_gaussian`) | Notes / Root Cause |
| :--- | :---: | :---: | :--- |
| `512³ |u1` Pooled Slab AUC (`--preset v11_champ --compile-models`) | **`0.8624`** | `0.8561` (`-0.63 pp`) | `w060 = 0.9176`, `w058 = 0.8002` (`±4` OME-Zarr PASS) |
| `512³ |u1` Pooled `FPR@80` / Speed (`s/crop`) | **`20.46%` / `3.956 s/c`** | `21.82%` / `4.757 s/c` | `5` vs `4` reader backbones (`+0.80 s/c`) |
| `PHerc1545_133um` adjacent-wrap bleed (`adj14_sh`) | **`0.0238`** (`FWHM 42.7 µm`) | `0.0489` (`FWHM 46.2 µm`) | Driven by `v11` peel/writeback (`g1` w/ `v10` weights also gives `0.0491`) |
| `PHerc0358_2026_folds` off-sheet bleed (`b56_sh`) | **`0.0029`** | `0.0047` (`1.6×` vs `v10`) | Still `2.9×` cleaner than `g1`'s `0.0136` on the same `v11` peel |
| `PHerc0826_2025_grazing` `extreme_grazing p99` | **`0.2235`** (`>0.5: 0.00382`) | `0.3255` (`>0.5: 0.00597`) | More high-probability output on an unlabeled FP-check suite; may be false positives |
| `PHerc0800_blank` confirmed-blank `p99` | **`0.01093`** | `0.01530` | Cleaner than `g1` (`0.01687`) |
| `Unseen-3` vs `g1` (`v10` weights on `v11` peel) | `0.81263` | `0.81846` (`FPR@80 38.07%`) | `g1` edges `v11` on `U3` (`0.82179`, `FPR@80 35.18%`) while losing `-1.50 pp` on `0358` & `-2.26 pp` on `0211` |

---

## 2. Exact 9-File `v11_champ` Checkpoint Bundle (`--group v11_required`)

`scripts/download_weights.py --group v11_required --extra-manifest config/v7_trained_weights_provenance.json --dest weights/` fetches and SHA-256 verifies **only** these exact 9 files (`3` upstream base + `6` trained/souped):

| # | Provenance Key | Filename in `weights/` | Role / Weight / `depth_offset` | Source Manifest | License |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `dinovol_781k` | `g256_compass_qknorm_checkpoint_step_781000.pt` | Exempt DINOvol 3D backbone (vendored loader) | `config/weights_provenance.json` | MIT / Apache-2.0 |
| 2 | `atlas_mini_h_3dinkok` | `atlas-mini-h-3DINKOK.safetensors` | Local ridge/normal geometry head (`AtlasMiniH`) | `config/weights_provenance.json` | MIT |
| 3 | `rectina_m4` | `rectina_m4.safetensors` | `Koine` MIT reader (`w=0.20`, `d=+1.0`, `rot1`, witness) | `config/weights_provenance.json` | MIT |
| 4 | `m7_vctomo_wiseft_w50` | `m7_vctomo_wiseft_w50.safetensors` | Multi-sheet 3D surface localizer (`50/50` WiSE-FT M7) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 5 | `autofocus3d_v2` | `autofocus3d_v2.pt` | Sub-voxel axial focus + grazing/no-umbilicus polarity rescue | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 6 | `w25b_d1_2ch_v10data_wiseft50_v10` | `w25b_d1_2ch_v10data_wiseft50_v10.safetensors` | `Nestor` 2-ch `dual_mad_raw200` 4-teacher KD WiSE-FT (`w=0.30`, `d=0.0`, `ls=0.55`) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 7 | `w25b_d1_1ch_v10data_wiseft50_d1w50` | `w25b_d1_1ch_v10data_wiseft50_d1w50.safetensors` | `Nestor` 1-ch `fast_mad` 4-teacher KD WiSE-FT (`w=0.24`, `d=-1.0`) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 8 | `ka_v4_w35` | `ka_v4_w35.safetensors` | `Koine` 6-stage U-Net (`w=0.12`, `d=+1.0`, `rot1`, witness, scout) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 9 | `w25b_swin_v10data_wiseft50_v10` | `w25b_swin_v10data_wiseft50_v10.safetensors` | `Swin3D` `raw_ct200` 4-teacher KD WiSE-FT (`w=0.14`, `d=+1.0`, `rot1`) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |

---

## 3. Quickstart: Verified Download & Whole-Volume / Reserved-ROI Inference

```bash
# 1. Install inference dependencies (Python >= 3.12, zarr>=3.0, vc-delta3d>=0.1.0; zero external dinovol_2!)
pip install -r requirements-infer.txt

# 2. Download & SHA-256 verify the exact 9 v11_champ checkpoints (3 upstream base + 6 trained/souped)
python scripts/download_weights.py \
    --group v11_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Run exact Peel-First v11.0 linear-uint8 inference on any scroll (whole volume or --z-roi reserved)
#    --preset v11_champ + --weights-dir weights/ auto-wires all 9 checkpoints, --blend-mode core_gaussian,
#    and --preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4; add --compile-models for Inductor acceleration
#    (4.757 s/c across 125 crops incl. cold compile warmup, ~4.33 s/c steady-state).
python scripts/infer_volume.py \
    --preset v11_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --compile-models \
    --out outputs/PHerc1447_reserved.zarr
```

For multi-GPU cluster inference, pass `--worker <i> --workers <N> --resume` for bit-identical Z-sharded OME-Zarr output.

---

## 4. Complete Provenance & Out-of-Sample Honesty (`0` Reserved Violations)

- **Identical Immutable `66.85 GB` Dataset Bundle (`codjjj/vesuvius2027-peel-first-v10-datasets @ c6cccf379b8b4c09d976101bdbb81d8f0d08526e`):** All three `w25b` checkpoints trained strictly on the existing 4 published archives (`train_v3p1_master_legal.tar`, `train_v4_vctomo_0139_0814.tar`, `w18_dreamskid_vctomo_subpix_v2_prize3d.tar`, `w18_legal_blank_vctomo.tar`, with `*PHerc0358*` explicitly excluded and `margin_z=256`). Zero new training shards were introduced in `v11.0`; all `21,773` unified disclosure rows remain `0` reserved violations and `0` held-out/lockbox leaks.
- **All 4 Offline KD Teachers Audited `SAFE_FOR_KD` (`CC BY-NC 4.0` weights / MIT code, `0` GP2027 pixels):**
  1. `paranke/vesuvius-studio-multiscroll-cpt-20261023 @ 850062aad84a`: `model.safetensors` (`ec1f239a...`) & `studio-softloss-20261023-ema.safetensors` (`96b32628...`)
  2. `paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011 @ 0c37f75ad609`: `model.safetensors` (`4089ad26...`; trained strictly on non-GP `PHerc0814, PHerc0841, PHerc0009B`)
  3. `paranke/vesuvius-expanded9-resunet @ c5ee0a187a82`: `model.safetensors` (`4865e113...`; trained strictly on 12 non-GP scroll groups, `0` GP2027 scrolls)
- **Strict Out-of-Sample & Model-Selection Honesty:**
  - Non-eligible `PHerc0841` appears in upstream `nestor_d1` and Paranke KD teachers and is **strictly excluded from model selection**.
  - **`PHerc1447` and `PHerc1451`** have **`0` training shards**; the three `w25b` Stage-1 runs selected checkpoints by the non-reserved `PHerc1447` validation metric (with `PHerc1451 T053` also evaluated in `val_dir`).
  - **`PHerc0358` (`9.362 µm` 2-volume `2026 vctomo` + `2025 nabu` + `folds`), `PHerc0211` (`cracks`), `PHerc1545` (`133 µm` tight wraps), `PHerc0826` (`grazing/steep folds`), and `PHerc0800_blank`** have **`0` training shards and `0` checkpoint-selection use**, and were used as **non-reserved development suites for roster and hyperparameter selection**.
  - The 3-scroll Lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`) was spent once on frozen `v10.0-freeze` and is **never tuned on** for `v11.0`.

---

## 5. Verified `v11_champ` Quantitative Benchmarks (`u8_gamma=1.0`, `core_gaussian`)

> **Slab Evaluation Convention:** All Slab AUCs reported in the table below are evaluated with our standard **`±2` mean slab** across models for apples-to-apples comparison; `v11_champ`'s declared organizer rendering slab in `.zattrs` is **`±4`** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`). Note also that `PHerc0211_2026_cracks` scores **`auc_slab_vs_argus2d`** (agreement against the 2D `argus-v3` model, **not** human ground truth).

| Benchmark Suite (Non-Reserved Dev / Held-Out) | Metric (`uint8` `u8_gamma=1.0`, `±2` eval slab) | Locked `v11_champ` (`9` weights, `core_gaussian`) | Matched `g1` (`v10` weights on `v11` `core_gaussian` peel) | Frozen `v10_champ` (`8` weights, `gaussian`) |
| :--- | :--- | :---: | :---: | :---: |
| **`PHerc0358` 2-Vol `9.362 µm`** *(human labels; `0` train / `0` ckpt-sel, dev roster suite)* | 2-vol mean `u8` Slab AUC (`2026 vctomo / 2025 nabu`) · `u8` Surf · AP · `FPR@80` | **`0.9284`** (`0.9361 / 0.9207`) · **`0.8747`** · **`0.9080`** · **`2.62%`** | `0.9135` (`0.9244 / 0.9025`) · `0.8621` · `0.8983` · `4.25%` | `2026`: `0.9083` · `0.8258` · `0.8945` · `8.92%` *(`+2.78 pp` `v11` gain!)* |
| **`PHerc0211_2026_cracks`** *(agreement vs 2D `argus-v3`, NOT human GT; `9.362 µm`)* | `auc_slab_vs_argus2d` · `auc_surf_vs_argus2d` · Pearson `r` | **`0.9619`** · **`0.9045`** · **`0.6994`** | `0.9393` · `0.8891` · `0.6833` | `0.9402` (`gaussian`) |
| **`PHerc0358_2026_folds`** *(dev stress suite)* | `loc_ratio_shared` · `b56_shared` · `peak_contrast_shared` | `397.5` · `0.0047` · **`0.6745`** | `520.4` · `0.0136` · `0.6584` | **`1,074.3`** · **`0.0029`** |
| **`PHerc1545_2025_tight133um`** *(dev stress suite)* | `FWHM_sh` · `adj14_sh` · `b56_sh` · `peak_contrast_shared` | `46.2 µm` · `0.0489` · `0.0342` · **`0.5308`** | `46.5 µm` · `0.0491` · `0.0316` · `0.5053` | **`42.7 µm`** · **`0.0238`** · **`0.0212`** |
| **`PHerc0826_2025_grazing`** *(dev stress suite)* | `steep_fold p99` (`>0.5`) · `extreme_grazing p99` (`>0.5`) · `all p99` (`>0.5`) | `0.1765 (0.00321)` · `0.3255 (0.00597)` · `0.2824 (0.00514)` | `0.1922 (0.00340)` · `0.3059 (0.00544)` · `0.2706 (0.00482)` | **`0.1490 (0.00303)`** · **`0.2235 (0.00382)`** · **`0.2039 (0.00358)`** |
| **Honest Unseen-3 Mean (`U3_u8`, `1447_26 / 1447_25 / 1451`)** | `u8` Slab AUC · `U3_surf` · AP · `FPR@80` · `blk` · `0800_blank p99` | `0.81846` (`0.8727 / 0.8692 / 0.7135`) · `0.77503` · `0.77543` · `38.07%` · **`14.58%`** · `0.01530` | **`0.82179`** (`0.8722 / 0.8771 / 0.7161`) · **`0.77544`** · **`0.78034`** · **`35.18%`** · `15.10%` · `0.01687` | `0.81263` (`0.8683 / 0.8611 / 0.7084`) · `0.76087` · `0.77041` · **`0.01093`** |
| **Whole-Volume `512³ |u1` CLI (`scripts/infer_volume.py --preset v11_champ --compile-models`, `125` crops, exact `±4` OME-Zarr PASS)** | **Pooled** `u8` Slab AUC / `d=0` Surf / AP / `FPR@80` *(mean-of-seg)* · FWHM · `seam_max_ratio` · speed | `0.8561` / `0.8490` / `0.8276` / `21.82%` *(mean-of-seg: `0.8589 / 0.8534 / 0.8330 / 22.35%`; `w060: 0.9176 / surf 0.9167 / AP 0.8884 / FWHM 35.2 µm / loc 409.0`)* · `36.7 µm` · **`1.0118`** · `4.757 s/c` (`~4.33 s/c` steady) | — | **`0.8624`** / — / **`0.8297`** / **`20.46%`** · **`35.2 µm`** · **`3.956 s/c`** (`gaussian`) |
