---
license: cc-by-nc-4.0
tags:
  - vesuvius-challenge
  - herculaneum
  - 3d-ink-detection
  - micro-ct
  - pytorch
pretty_name: Vesuvius 2027 Peel-First v10.0 — 3D Ink Detection Models
---

# Vesuvius Challenge 2027 — Peel-First `v10.0` (`v10_champ`) 3D Ink Detection Weights

Segmentation-free, single-crop (`<= 2.5 mm`) 3D ink detection weights and reproducible inference pipeline for the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize**.

- **License:** **`CC BY-NC 4.0`** (weights & training data — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md)) / **MIT** (inference & training code — [`LICENSE`](../../LICENSE))
- **Canonical Locked Spec:** [`config/v10_champ_roster.json`](../../config/v10_champ_roster.json) (`--preset v10_champ` in [`scripts/infer_volume.py`](../../scripts/infer_volume.py))
- **Runtime:** **Python `>= 3.12`**, **`zarr>=3.0`**, `vc-delta3d>=0.1.0` (native Zarr v3 support for all `20261223*.vcd3d.zarr` scans), PyTorch `>= 2.3`
- **Single-Crop Compliance (`<= 2.5 mm`):** Strictly **`256³` voxels** (`2.397 mm` @ `9.362 µm`; `2.212 mm` @ `8.640 µm`; automatically scaled down to `224³` @ `10.0 µm`, `192³` @ `12.0 µm`, or `128³` @ `16.0 µm`) per forward pass with `--blend-mode gaussian` (`sigma = 48 vx`) simple overlap blending (Exception 2) and optional umbilicus orientation (Exception 1). Zero segmentation/mesh dependency; single fixed model and hyperparameters across all 13 evaluation scrolls.
- **Zero External Backbone Dependency:** The official exempt DINOvol backbone (`g256_compassrope_qknorm_step_781000`) is vendored in `src/vesuvius3d/geometry/dinovol_backbone.py` (MIT/Apache-2.0, `0.000e+00` numerical parity in fp32 & bf16) — **no external `dinovol_2` install required**.
- **Pre-Band Finite-Slope Photometry & Pure Linear `uint8` Export:** Pre-band **`p2_shares_log60`** (`log1p(60*p)/log1p(60)`) acts strictly on the 2D sheet ink map before normal-profile splatting (`FWHM = 35.3 µm` on `512³ |u1`), paired with `geom_prob_floor=0.02`, parity-locked `rev_flip_x=False`, `--no-witness-claims`, `fixed_height_shift=0.0`, pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr quantization, and preferred rendering slab **`±2` voxels centered on the recto surface** (`--preferred-slab-offsets=-2,-1,0,1,2`, `5` slices ≈ `43.2–46.8 µm`), written directly into output OME-Zarr `.zattrs`.
- **Reserved-Region Non-Overlap (`0` Violations):** **`0` violations** across **`21,773`** unified verified disclosure rows (`14,749` `v4_master_legal` ink shards + `912` Wave-18 `v2_prize3d` `vctomo`/blank shards [`639` strictly `prize_3d == True` / `reserved_model == "no"` Dreamskid + `273` legal blank] + `597` multi-sheet `SurfaceM7-vctomo` `192³` cubes + `59` upstream legal lower-2/3 GP sheets from `AndreasHad04/kalamos@54271242` documented in `config/upstream_kalamos_s_a_gp_sheets_59.csv`, plus `5,456` run-level cross-check rows of those exact same `4,544 + 639 + 273` shards), all `20` upstream base weights (`config/weights_provenance.json`), all `13` trained/souped checkpoints + `10` Stage-1/WiSE-FT parents + `2` audited `SAFE_FOR_KD` Paranke teachers (`config/v7_trained_weights_provenance.json`).

---

## 1. Architecture Summary (`Peel-First v10.0` / `--preset v10_champ`)

1. **Multi-Sheet Anchored 3D Sheet Geometry (Strictly Inside `256³`):**
   - **`m7_vctomo_wiseft_w50.safetensors`** (`50/50` WiSE-FT soup of official Apache-2.0 `scrollprize/surface_m7_nnunet` `fold_0` + `best_m7_vctomo`, trained on `597` legal `192³` `20261223` cubes with frozen stock-M7 KL anchor + 6-connected thin-crest erosion + 50/50 balanced sandwiched-gap BCE) sharpens tight-winding multi-sheet separation (`FWHM_sh = 42.7 µm` on `133 µm` `PHerc1545`).
   - MIT **`Qualzz20/atlas-mini-h-3d-ink-prize`** (vendored standalone DINOvol `781k` backbone) + `fast_aux` (`m7_slab="auto"` and `atlas_batch_size="auto"` are strictly VRAM-only chunking/batching controls whose mathematical outputs are invariant across GPUs; `aux_fast=True`) + `aux_dropout_core_only=True` (`min_frac=0.20`) peel local single-sheet height fields inside each `256³` crop using confidence-gated mean-shift (`--gate-meanshift`) and adaptive dual-frame foliation.
2. **Sub-Voxel Depth, Native `Q4_FFT` Weave Alignment & No-Umbilicus Polarity Safety Fallback:**
   - **`AutoFocus3D`** (`autofocus3d_v2.pt`) + zero-training 3-offset **`dual_kn_chiral` Focal-Stack Scout** (`-2.5, 0, +2.5` vx, `Koine × Nestor` chiral evidence `logit(p_f) - 0.5*logit(p_r)`) locks onto undulating/cracked recto surfaces with `fixed_height_shift=0.0`.
   - **No-Umbilicus Polarity Safety Fallback:** `af_polarity_rescue=False` avoids false flips when an umbilicus file is supplied, while automatically enabling `AutoFocus3D` polarity rescue on any crop where `outward_zyx is None`.
   - **Native `Q4_FFT` Weave Alignment** (`q4_weave_align=True`, `>= 8.0°`, bicubic, `conf_thr=0.15`, `pad_px=16`) canonicalizes rotated papyrus fibers in-plane prior to reader scoring.
3. **Balanced 4-Backbone 3-Family Chiral Spine + Optional Selective `--compile-models`:**
   - **Family 1 (`Nestor` ResNet3D-50 FPN — Dual-Channel + MAD):** `w18m_kd_dual_d1.safetensors` (`w=0.34`, `d=-0.5`, `ls=0.55`, 2-channel `dual_mad_raw200`, distilled from audited `SAFE_FOR_KD` Paranke ResUNet3D teachers) + `nestor_d1_w50.safetensors` (`w=0.30`, `d=-1.0`, `fast_mad`)
   - **Family 2 (`Koine` 6-stage 3D-stem 2D U-Net):** `ka_v4_w35.safetensors` (`w=0.18`, `d=0.0`, `fast_mad`, `rot_tta_override=1`, scout backbone)
   - **Family 3 (`Swin3D` 3D-stem 2D U-Net):** `w18i_raw200_swin.safetensors` (`w=0.18`, `d=+0.5`, `raw_ct200`, `rot_tta_override=1`)
   - Combined with geometric mean across 3 architecture families (`geom_prob_floor=0.02`), cliff-free `softplus32_zero` recalibration, symmetric forward/reverse chirality (`p2_shares` face competition), co-inked rival ownership (`--pf-rival-margin 0.65`), finite-slope pre-band compression **`p2_shares_log60 = log1p(60 * p_base) / log1p(60)`** (returning before legacy `pure_kn`), `--blend-mode gaussian` (`sigma=48 vx`), linear `u8_gamma=1.0` OME-Zarr export, and optional `--compile-models` strict-static selective Inductor acceleration (**`3.956 s/c`** across 125 crops incl. cold compile warmup, `0` graph breaks on both 2-ch and 1-ch Nestor, pooled `u8` Slab AUC **`0.8624`** vs eager `0.8609`).

---

## 2. Exact 8-File `v10_champ` Checkpoint Bundle (`--group v10_required`)

`scripts/download_weights.py --group v10_required --extra-manifest config/v7_trained_weights_provenance.json --dest weights/` fetches and SHA-256 verifies **only** these exact 8 files (`2` upstream base + `6` trained/souped):

| # | Provenance Key | Filename in `weights/` | Role / Weight / `depth_offset` | Source Manifest | License |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `dinovol_781k` | `g256_compass_qknorm_checkpoint_step_781000.pt` | Exempt DINOvol 3D backbone (vendored loader) | `config/weights_provenance.json` | MIT / Apache-2.0 |
| 2 | `atlas_mini_h_3dinkok` | `atlas-mini-h-3DINKOK.safetensors` | Local ridge/normal geometry head (`AtlasMiniH`) | `config/weights_provenance.json` | MIT |
| 3 | `m7_vctomo_wiseft_w50` | `m7_vctomo_wiseft_w50.safetensors` | Multi-sheet 3D surface localizer (`50/50` WiSE-FT M7) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 4 | `autofocus3d_v2` | `autofocus3d_v2.pt` | Sub-voxel axial focus + no-umbilicus polarity fallback | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 5 | `w18m_kd_dual_d1` | `w18m_kd_dual_d1.safetensors` | `Nestor` 2-ch `dual_mad_raw200` FPN (`w=0.34`, `d=-0.5`, `ls=0.55`) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 6 | `nestor_d1_w50` | `nestor_d1_w50.safetensors` | `Nestor` 1-ch `fast_mad` FPN (`w=0.30`, `d=-1.0`) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 7 | `ka_v4_w35` | `ka_v4_w35.safetensors` | `Koine` 6-stage U-Net (`w=0.18`, `d=0.0`, `rot1`, scout) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |
| 8 | `w18i_raw200_swin` | `w18i_raw200_swin.safetensors` | `Swin3D` `raw_ct200` U-Net (`w=0.18`, `d=+0.5`, `rot1`) | `config/v7_trained_weights_provenance.json` | `CC BY-NC 4.0` |

---

## 3. Quickstart: Verified Download & Whole-Volume / Reserved-ROI Inference

```bash
# 1. Install inference dependencies (Python >= 3.12, zarr>=3.0, vc-delta3d>=0.1.0; zero external dinovol_2!)
pip install -r requirements-infer.txt

# 2. Download & SHA-256 verify the exact 8 v10_champ checkpoints (2 upstream base + 6 trained/souped)
python scripts/download_weights.py \
    --group v10_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Run exact Peel-First v10.0 linear-uint8 inference on any scroll (whole volume or --z-roi reserved)
#    --preset v10_champ + --weights-dir weights/ auto-wires all 8 checkpoints & --blend-mode gaussian;
#    add --compile-models for selective Inductor acceleration (3.956 s/c across 125 crops incl. warmup, 0 graph breaks)
python scripts/infer_volume.py \
    --preset v10_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --blend-mode gaussian --u8-gamma 1.0 --preferred-slab-offsets=-2,-1,0,1,2 \
    --out outputs/PHerc1447_reserved.zarr
```

For multi-GPU cluster inference, pass `--worker <i> --workers <N> --resume` for bit-identical Z-sharded OME-Zarr output.

---

## 4. Complete Provenance & Non-Reserved Disclosures (`0` Violations)

All upstream weights, offline KD teachers, newly trained checkpoints, and training coordinates carry exact 64-hex SHA-256 hashes and zero overlap with the reserved highest-z third of all 13 eligible Grand Prize scrolls:

- **Unified Training Coordinate Disclosure (`21,773` Verified Rows, `0` Violations, `0` Leaks):**
  - `v4_master_legal` (`training_disclosure_v4_master.csv`, `14,749` shards, `61.06 GB`) + Wave-18 `v2_prize3d` `vctomo`/blank (`training_disclosure_w18_v2_prize3d.csv`, `912` shards: `639` strictly `prize_3d == True` / `reserved_model == "no"` `Dreamskid/herculabels` [`CC BY-NC 4.0`] non-GP sub-pixel `vctomo` + `273` legal lower-2/3 blank on `PHerc0268`/`PHerc0800`, `1.92 GB`) + `m7_multisheet_vctomo_v1` (`training_disclosure_m7_vctomo_597.csv`, `597` `192³` `20261223` cubes, `3.87 GB`, `0` violations @ `margin_z=256`), plus `5,456` `run_disclosure` cross-check rows logging the exact same `4,544 + 639 + 273` training shards seen at runtime (not additional undisclosed shards).
  - **Upstream `kalamos_s_a` Legal Lower-2/3 GP Disclosure (`config/upstream_kalamos_s_a_gp_sheets_59.csv`):** Upstream MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a`, parent of `ka_v4_w35` & `autofocus3d_v2`; `kalamos_l` strictly excluded) includes **`59` verified legal lower-2/3 GP2027 sheets** (`433.01 cm²` across `PHerc0125 [1, +3,920 vx]`, `PHerc0257 [10, +302 vx]`, `PHerc0800 [2, +4,944 vx, 0 moat]`, `PHerc0813 [7, +5,833 vx]`, `PHerc1203 [3, +1,525 vx]`, `PHerc1218 [36, +56 vx]`; **`0/59`** reserved violations, `0` overlap with `PHerc1447/1451/0841/0306B/0846A/0846B`).
- **Offline KD Teachers (`SAFE_FOR_KD`, `CC BY-NC 4.0`):** `w18m_kd_dual_d1` distilled from two audited `paranke/vesuvius-studio-multiscroll-cpt-20261023 @ 850062aad84a` ink checkpoints (`studio_multiscroll_cpt_ema` / `model.safetensors`, `sha256=ec1f239a...`, and `studio_softloss_ema` / `studio-softloss-20261023-ema.safetensors`, `sha256=96b32628...`; `0` GP2027 training pixels, `0` unseen-3/lockbox overlap; non-eligible `PHerc0841` in-dist disclosed).
- **Strict Model-Selection & Out-of-Sample Honesty:**
  - Because non-eligible `PHerc0841` appears in upstream ink training of `nestor_d1` and the Paranke KD teachers, **`PHerc0841` is strictly EXCLUDED from model selection**.
  - **`PHerc1447` has `0` training shards**, while `w18m_kd_dual_d1` and `w18i_raw200_swin` used non-reserved `PHerc1447` validation metrics for **checkpoint selection**.
  - **`PHerc1451`** has **`0` training shards and `0` checkpoint-selection use** (evaluated during final roster comparison; zero ink labels seen upstream).
  - **Virgin 3-Scroll Blind Lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`):** Zero ink labels seen in training or upstream ink models (whitelisted MIT `Qualzz20/ATLAS-15k@fabd0c5`, used strictly for surface-only `AtlasMiniH` with zero ink labels, contains non-reserved surface patches on `0306B/0846A/0846B/1451/0211/0826/1447/1545`). One early unlabeled Wave-3 dev probe on `PHerc0846A` (`z=[6400, 6912], y=[3584, 4096], x=[3584, 4096]`) is **100% spatially disjoint** from lockbox `pherc0846a_chen_113kev` (`z=[11904, 13568], y=[2432, 3968], x=[2432, 5888]`, `4,992 vx / 46.7 mm` separation in Z).

---

## 5. Verified `v10_champ` Benchmarks & One-Shot 3-Scroll Blind Lockbox Results

| Benchmark (Non-Reserved Held-Out & Out-of-Sample) | Metric (Exact `uint8` `u8_gamma=1.0`, `gaussian`) | Locked `v10_champ` (`8` weights) | Previous `v9_champ` (`9` weights, `core_cosine`) |
| :--- | :--- | :---: | :---: |
| **Honest Unseen-3 Mean (`U3_ms`, `PHerc0841` excluded)** | `u8` Slab AUC (`1447_26 / 1447_25 / 1451`) · `U3_surf` · `AP3` | **`0.81263`** (`0.86834 / 0.86114 / 0.70842`) · `0.76087` · `0.77041` | `0.7894` (`0.8731 / 0.8513 / 0.6439`) |
| **`PHerc1451` (`0` train / `0` ckpt-sel; final roster comparison, `116 keV`)** | `u8` Slab AUC | **`0.70842` (`+6.45 pp` vs `v9_champ`)** | `0.6439` |
| **`PHerc0800_blank`** *(confirmed-blank FP control)* | `p99` | **`0.01093` (`-61%` cleaner)** | `0.0279` |
| **Whole-Volume `512³ |u1` CLI (`scripts/infer_volume.py`, `2`-worker, `125` crops) — Eager** | **Pooled** `u8` Slab AUC / AP / FPR@80 *(mean-of-segments)* / FWHM / speed | **`0.8609` (`+1.00 pp`) / `0.8290` (`+1.28 pp`) / `20.58%` (`-4.23 pp`)** *(mean-of-segments: `0.8648 / 0.8312 / 20.87%`)* / **`35.3 µm`** (`-1.7 µm`) / `4.329 s/c` | `0.8509` / `0.8162` / `24.81%` / `37.0 µm` / `4.584 s/c` |
| **Whole-Volume `512³ |u1` CLI — `--compile-models`** | **Pooled** `u8` Slab AUC / AP / FPR@80 / FWHM / 1-worker speed | **`0.8624` / `0.8297` / `20.46%` / `35.2 µm`** / `3.956 s/c` (1-worker, 125 crops incl. cold compile warmup) | — |
| **4-Scroll Hard-Physics Stress (`0211, 0358, 1545_133um, 0826`)** | `0211` `auc_arg`/FWHM · `0358` `loc_sh`/`b56_sh`/FWHM · `1545` `FWHM_sh`/`adj14_sh`/`b56_sh` · `0826` aggregate | **`0211`: `0.9402` (`+2.33 pp`), `35.0 µm`; `0358`: `loc=1,074.3` (`7.06×`), `b56=0.0029`, `36.8 µm`; `1545`: `42.7 µm` (`-2.8 µm`), `adj14=0.0238`, `b56=0.0212`; `0826`: `extreme_grazing p99=0.2235 (>0.5=0.00382)`, `steep_fold p99=0.1490 (>0.5=0.00303)`, `all_voxels p99=0.2039 (>0.5=0.00358)`** | `0211`: `0.9169`, `35.6 µm`; `0358`: `152.1`, `35.4 µm`; `1545`: `45.5 µm`; `0826`: grazing `0.231` |
| **Virgin 3-Scroll Blind Lockbox (`PHerc0306B, PHerc0846A, PHerc0846B`, `v10.0-freeze` one-shot)** | Production linear `uint8` (`u8_gamma=1.0`, `gaussian`, `0` upstream/train ink; `0846A` early unlabeled probe disjoint by `46.7 mm` Z) | **3-Scroll Mean `u8` Slab AUC `0.7748` / AP `0.5310` / FPR@80 `46.8%` / FWHM `39.9 µm` / `6.22 s/c`** (`0306B`: `0.7243 / AP 0.4163 / 31.6 µm`; `0846A`: **`0.6905 / AP 0.3695`** `#1` linear-`uint8`; `0846B`: **`0.9096 / AP 0.8071 / F80 8.37% / 40.0 µm`** `#1` linear-`uint8`; beats `ext_rectoink16` `0.7422 / AP 0.5013 / F80 70.4%` by **`+3.26 pp` `u8` AUC & `+2.97 pp` AP** at `2.4×` faster speed, and beats `ext_gbm_v2p8` `0.7180 / AP 0.3480 / 86.0 µm` by **`+5.68 pp` AUC & `+18.30 pp` AP** at `4.5×` faster speed; `float32` diagnostic mean `0.7732 / AP 0.5336` vs `rectoink16` `0.7903 / AP 0.5506`) | — |
| **Private 13-Scroll Reserved QA** | Private development audit only (zero reserved renders/text published) | All `13/13` eligible scrolls privately audited during development | — |
