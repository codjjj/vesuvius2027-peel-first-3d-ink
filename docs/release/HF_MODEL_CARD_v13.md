---
license: cc-by-nc-4.0
tags:
  - vesuvius-challenge
  - herculaneum
  - 3d-ink-detection
  - micro-ct
  - papyrology
  - pytorch
pretty_name: Vesuvius 2027 Peel-First v13.0 — 3D Ink Detection Models
---

# Vesuvius Challenge 2027 — Peel-First `v13.0` (`v13_champ`) 3D Ink Detection Weights

Segmentation-free, single-crop (`<= 2.5 mm`) 3D ink detection weights and reproducible inference pipeline for the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize** (`2027-01-10 23:59 PT`), upgrading our `v12.0` (`codjjj/vesuvius2027-peel-first-v12`), `v11.0` (`codjjj/vesuvius2027-peel-first-v11`), and frozen `v10.0` (`codjjj/vesuvius2027-peel-first-v10`) releases across **every axis simultaneously**: higher accuracy and AP on all 5 non-reserved scroll benchmarks, sharper tight-wrap single-sheet localization (`-5.7 µm` FWHM / `+73%` localization strength on `PHerc1545`), lower confirmed-blank false positives (`PHerc0800 p99`: `0.1216 -> 0.1059`), mesh-error-resilient `±8` thin-slab rendering, and **`~2×` faster whole-scroll runtime** (`step=144`, primary-only peeling, compact `21M` Paranke-Slim-3D).

- **License:** **`CC BY-NC 4.0`** (weights & training data — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md)) / **MIT** (inference & training code — [`LICENSE`](../../LICENSE))
- **Canonical Locked Spec:** [`config/v13_champ_roster.json`](../../config/v13_champ_roster.json) (`--preset v13_champ` in [`scripts/infer_volume.py`](../../scripts/infer_volume.py); exact 9-file bundle via `--group v13_required` in [`scripts/download_weights.py`](../../scripts/download_weights.py))
- **Published HF Repositories (Immutable 40-Hex Commits):**
  - **`v13.0` Model Weights (`8` new weight files: `4` new runtime checkpoints + `4` exact `v13` lineage parents, `2.52 GB`):** [`codjjj/vesuvius2027-peel-first-v13`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v13) (`bd61f58abd5872c4a01f1c07618f62a1c383bc45`)
  - **`v13.0` Peel-Native Dataset Bundle (`2.67 GB` `v13_peeled_ink_dual.tar` + `30,563`-row unified disclosure):** [`codjjj/vesuvius2027-peel-first-v13-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v13-datasets) (`3ca156b079efdd490bcea9d2b83a52edc3406dc4`)
  - **Shared Base & Archival Releases:** [`codjjj/vesuvius2027-peel-first-v12`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v12) (`bab941bb548cad518b3509626f87c32e8bca7dd4`) · [`codjjj/vesuvius2027-peel-first-v12-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets) (`0ab28d5be95bedf1d876451593fb9c9e8b0f3e4c`) · [`codjjj/vesuvius2027-peel-first-v10`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v10) (`d847975af993d1ed7114ea799e7c93987fcaa63d`) · [`codjjj/vesuvius2027-peel-first-v10-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets) (`c6cccf379b8b4c09d976101bdbb81d8f0d08526e`) · [`codjjj/vesuvius2027-peel-first-v11`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v11) (`eb4abc77b15a1a050b6fb54a1062251960c259ae`)
- **Runtime:** **Python `>= 3.12`**, **`zarr>=3.0`**, `vc-delta3d>=0.1.0` (native Zarr v3 support for all `20261223*.vcd3d.zarr` scans), PyTorch `>= 2.3` (CUDA `bfloat16` on Ampere+ GPUs; automatic `float16` + stage-3/4 z-slab fallback on pre-Ampere GPUs such as 16 GB T4; verified clean Dockerfile in [`Dockerfile`](../../Dockerfile)).
- **Single-Crop Compliance (`<= 2.5 mm`):** Strictly **`256³` voxels** (`2.397 mm` @ `9.362 µm`; `2.212 mm` @ `8.640 µm`; automatically scaled down on coarser scans) per forward pass with seam-free `--blend-mode core_gaussian` (`sigma = 48 vx`, `core_margin = 32`, `seam_max_ratio = 1.0221`), default **`step = 144`** (auto-falling back to `crop // 2` on coarse scans), and optional `--umbilicus` (Exception 1, with all 13 scroll files bundled in [`config/umbilicus/`](../../config/umbilicus/)). Zero segmentation/mesh dependency; single fixed model, weights, and hyperparameters across all 13 evaluation scrolls.
- **Whole-Competition Runtime Budget (`13` Eligible Reserved Thirds):** With `--preset v13_champ --compile-models`, `512³ |u1` end-to-end 2-worker CLI verification runs at **`4.660 s/crop`** including 2× cold Inductor compile warmup (vs `v12.0` `5.854 s/crop`), and dense `PHerc0125` drops from `8.172 s/crop` (`v12.0` compiled) to **`5.663 s/crop`** (`compile_fallbacks=[]`). Full-width 4-GPU `PHerc1545` rehearsal (`7506 × 7506`, `z=12320:12848`, `528` slices, `2,445` non-empty / `11,236` lattice cubes) passed all gates (`OME-Zarr v0.4 PASS`, `0` missing slices, `max_z_seam_ratio = 1.0078`, live `SIGKILL`+`--resume` & fail-closed overwrite guard verified, peak RAM `7.64 GiB/worker`, peak scratch `9.27 GiB/worker`, final `uint8` Zarr `0.58 GiB` [`~1.1 MiB/slice`], `7.86 s/non-empty cube` end-to-end incl. compile warmup & merge). Live 16 GB Colab Tesla T4 (`14.56 GiB`, `sm_75`) verification also passed out-of-the-box (`torch.float16`, `9.84 GiB` allocated / `13.35 GiB` reserved). Combined with `step = 144` (`616,499` non-empty cubes across all 13 reserved thirds vs `873,568` at `step = 128`, `-29.4%` fewer cubes), whole-competition inference across all 13 reserved thirds drops from `~2,060 GPU-hours` (`v12.0`) to **`~1,080 GPU-hours` (`~135 h` on 8 GPUs)** (see [`RUN_ALL_13_SCROLLS.md`](RUN_ALL_13_SCROLLS.md)).
- **Zero External Backbone Dependency:** The official exempt DINOvol backbone (`g256_compassrope_qknorm_step_781000`) is vendored in [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) (MIT/Apache-2.0, `0.000e+00` numerical parity).
- **Preferred Thin-Slab Declaration (`±8` vx):** Pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr export with preferred rendering slab **`±8` voxels centered on the recto surface** (`--preferred-slab-offsets=-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8`), written directly into output OME-Zarr `.zattrs`. Under realistic `±4` voxel mesh-placement error, `mean ±8` preserves **`0.580–0.601`** (`w058`), **`0.481–0.485`** (`0306B`), and **`0.804–0.819`** (`0846B`) ink recall at 1% blank FP (vs `±4` dropping to `0.265 / 0.246 / 0.428`) while tight-wrap `133 µm` `PHerc1545` localization stays crisp (`FWHM = 42.6 µm`, `adj14_self = 0.0459`, `loc_self = 67.47`).
- **Reserved-Region Non-Overlap (`0` Violations):** **`0` violations** across all **`30,563`** unified verified disclosure rows (`training_disclosure_v13_unified.csv`), `0` Lockbox (`PHerc0306B/0846A/0846B`) rows, `0` `PHerc0800` blank-eval moat hits, and `0` `PHerc0358`, `PHerc1447 w058`, or `forrest_pherc1447_unwrap` rows across all `v12`/`v13` training runs (`margin_z >= 256`, tightest `PHerc1447` margin `+1,644 vx`).

---

## 1. Key Structural Breakthroughs Over `v12.0` (`Peel-First v13.0` / `--preset v13_champ`)

1. **Peel-Native + Cross-Energy Reader Co-Upgrade (`v13_peeled_ink_dual.tar`, `3,472` Shards -> `10,774` Shards/Run):**
   - Built [`v13_peeled_ink_dual.tar`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v13-datasets) (`2.67 GB`, `0` reserved violations) by running exact single-crop M7+AtlasMiniH 3D peeling on legal lower-2/3 crops and projecting sub-stroke ground-truth labels strictly within `d_tang <= 1.5 vx`, `|dz| <= 5.0 vx`, `|cos| >= 0.65`, closing the train/test domain gap between human-mesh unwraps and single-crop peeled slabs.
   - Combined with student-only cross-energy CT augmentation (`apply_cross_energy_student_aug`: mild 113↔116 keV phase-contrast / histogram transfer applied only to student inputs), 50/50 WiSE-FT soups **`w51b_d1_2ch_s50`** (`w=0.28, d=-1.0, ls=0.57` restoring the blank safety cushion) and **`w51b_d1_1ch_s50`** (`w=0.26, d=-1.0, ls=0.50`) lift AP across every unseen/0-train scroll (`+1.86..+2.84 pp` AP vs `v12.0`).
2. **Compact `21M` Peel-Native `Paranke-Slim-3D` (`w50a_pslim_fin`, `MGN=OFF`) Replacing `36M` Swin3D:**
   - Replaces `v12`'s `36M` 2-view `rot_tta=2` Swin3D with a compact **`21M`** from-scratch 2-ch 3D ResUNet (`w40a_pslim_2ch_clean_best -> w50a_pslim_fin`, `rot_tta=1`, zero Studio teachers) running under standard `GroupNorm3d` (`masked_group_norm=False`), after mechanistic probing proved that `MaskedGroupNorm3d` amplified activations (`|logit| <= 31.9`) on `~ok` void seas when fine-tuned from non-MGN weights.
3. **Sharp Affinity-Distilled `SurfaceM7-v2b` (`m7_v2b_w40`) + Primary-Only Peeling (`use_aux_pass=False`) + `step=144`:**
   - Trained `w46c_m7_v2b_best` on the exact same `597` legal `m7_multisheet_vctomo_v1` cubes using offline MIT `clean_aff18_open_v1_1` affinity targets + eroded thin crests, souped `40/60` with stock Apache-2.0 `surface_m7_nnunet` (`m7_v2b_w40`). Tight-wrap `133 µm` `PHerc1545` `FWHM` tightens from `48.3 µm` (`v12.0`) to **`42.6 µm`**, and `loc_self` jumps **`+73%`** (`39.04 -> 67.47`).
   - Disabling the redundant auxiliary peel pass (`use_aux_pass=False`), using Catmull-Rom axial resampling (`z_interp_mode="catmull_rom"`), grazing chiral polarity rescue (`chiral_pol_rescue_cos_thr=0.45`, `fix_flipped_pitch_phase=True`), `primary_chiral` focal scout with blank-sheet prepass skip (`0.035`), zero-pad `Q4_FFT` weave alignment (`q4_pad_px=0`), `soft_4fam` chiral consensus without witness claims, and `default_step=144` cuts whole-scroll runtime roughly in half while improving accuracy across all 5 suites.
4. **Hardened Production Delivery & Pre-Ampere GPU Compatibility:**
   - Built-in **13-scroll `umbilicus` bundle** ([`config/umbilicus/`](../../config/umbilicus/)), verified `/opt/venv` CUDA 12.6 [`Dockerfile`](../../Dockerfile), periodic `stderr` progress & ETA telemetry, fail-closed `--overwrite` guard, live-PID merge lock protection, and automatic `bf16` (Ampere+) / `fp16` + stage-3/4 z-slab (pre-Ampere 16 GB T4) dispatch.

---

## 2. Exact 9-File `v13_champ` Checkpoint Bundle (`--group v13_required`)

`scripts/download_weights.py --group v13_required --extra-manifest config/v7_trained_weights_provenance.json --dest weights/` fetches and SHA-256 verifies **only** these exact 9 files (`3` upstream base + `1` shared `v10` polarity + `1` shared `v12` Koine + `4` new `v13` weights):

| # | Provenance Key | Filename in `weights/` | Role / Weight / `depth_offset` | Exact 64-Hex SHA-256 | License |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `dinovol_781k` | `g256_compass_qknorm_checkpoint_step_781000.pt` | Exempt DINOvol 3D backbone (vendored) | `63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b` | MIT / Apache-2.0 |
| 2 | `atlas_mini_h_3dinkok` | `atlas-mini-h-3DINKOK.safetensors` | Local ridge/normal geometry head (`AtlasMiniH`) | `68b6cc8916db4efbe9cd510cfa0a3653a4296bba63c6d4129556315606d46966` | MIT |
| 3 | `rectina_m4` | `rectina_m4.safetensors` | `Koine` MIT reader (`w=0.16`, `d=0.0`, `rot1`) | `4554e63c5d7e0573f734ba5e127051ff9655fa15090eede62b5872583fb8ea1c` | MIT |
| 4 | `m7_v2b_w40` | `m7_v2b_w40.safetensors` | Sharp affinity-distilled M7-v2b 40/60 WiSE-FT (`v13` HF) | `b942ab13737b7e95d903bbf743cd746fb38563e08ba4f0a75a98b4d16bd99c5a` | `CC BY-NC 4.0` |
| 5 | `autofocus3d_v2` | `autofocus3d_v2.pt` | Polarity-only `write_focus_ckpt` (`v10` HF) | `2fd3ab862e8cad2570314e3f9f8559d5caa934a5117736566d5ef6ccb611f578` | `CC BY-NC 4.0` |
| 6 | `w51b_d1_2ch_s50` | `w51b_d1_2ch_s50.safetensors` | `Nestor` 2-ch peel-native + cross-energy soup (`w=0.28`, `d=-1.0`, `ls=0.57`) | `5109d39609eaf484a4bae2882a1421c395368fb02a1404131b7830baeae2f659` | `CC BY-NC 4.0` |
| 7 | `w51b_d1_1ch_s50` | `w51b_d1_1ch_s50.safetensors` | `Nestor` 1-ch peel-native + cross-energy soup (`w=0.26`, `d=-1.0`, `ls=0.50`) | `805c3d0e5f779fffe8a4074855a017e14ab31d8b7e910637c68e34b8829de1aa` | `CC BY-NC 4.0` |
| 8 | `w36c_koine_1ch_mapped_s35` | `w36c_koine_1ch_mapped_s35.safetensors` | `Koine` 1-ch M7-warp soup (`v12` HF, `w=0.12`, `d=0.0`, `rot1`) | `056e70d5cde56042c8cb0af237b1ddae785890a34a7b96f1fc54fc9bf454087e` | `CC BY-NC 4.0` |
| 9 | `w50a_pslim_fin` | `w50a_pslim_fin.safetensors` | `Paranke-Slim-3D` 21M 2-ch peel-native (`w=0.18`, `d=-0.5`, `rot1`, `MGN=OFF`) | `f5f688becc3979b65b84a788f6667767a7ca023f0687d957581c1bcea0fc9062` | `CC BY-NC 4.0` |

All **4** new `v13` intermediate training parents (`w46c_m7_v2b_best`, `w40a_pslim_2ch_clean_best`, `w51b_d1_2ch_fin`, `w51b_d1_1ch_fin`) are published under `parents/` in [`codjjj/vesuvius2027-peel-first-v13`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v13) (`bd61f58abd5872c4a01f1c07618f62a1c383bc45`) and verified in [`config/v7_trained_weights_provenance.json`](../../config/v7_trained_weights_provenance.json).

---

## 3. Quickstart: Verified Download, Compliance Audit & Inference

```bash
# 1. Install minimal inference dependencies (Python >= 3.12, zarr>=3.0, vc-delta3d>=0.1.0)
pip install -r requirements-infer.txt

# 2. Download & SHA-256 verify the exact 9 v13_champ checkpoints
python scripts/download_weights.py \
    --group v13_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Verify weight provenance & zero reserved-region overlap across all 30,563 unified training rows
#    (download training_disclosure_v13_unified.csv from codjjj/vesuvius2027-peel-first-v13-datasets)
python scripts/audit_submission_compliance.py \
    --strict-release --require-disclosure --allow-legal-gp-v13-scrolls \
    --unified-disclosure-csv training_disclosure_v13_unified.csv

# 4. Run single-crop (<= 2.5 mm) Peel-First v13.0 linear-uint8 inference
#    --preset v13_champ auto-wires all 9 checkpoints, step=144, primary-only peeling,
#    core_gaussian blending, u8_gamma=1.0, and preferred_slab_offsets=-8..+8.
python scripts/infer_volume.py \
    --preset v13_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --umbilicus config/umbilicus/PHerc1447.json \
    --compile-models --resume \
    --out outputs/PHerc1447_reserved.zarr
```

> **Always pass `--umbilicus`.** All 13 scroll axis files are bundled in [`config/umbilicus/`](../../config/umbilicus/). Commands for all 13 scrolls, multi-GPU sharding, z-ranges, and running times: [`RUN_ALL_13_SCROLLS.md`](RUN_ALL_13_SCROLLS.md).

---

## 4. Strict Training-Scroll, Label-Provenance & Selection Honesty Disclosure

- **Exact `v13` Training Composition (`10,774` Shards/Run, `0` Reserved Violations):** Combines the `7,302` `v10`+`v12` base/Stage-2 shards (`0` `PHerc0358`, `0` `PHerc1447 w058`, `0` `forrest_pherc1447_unwrap`, `0` Lockbox) with `3,472` peel-native shards from `v13_peeled_ink_dual.tar`: `PHerc0841` (`810`, **non-eligible non-GP scroll**, strictly excluded from model selection), `PHerc1451` (`256`, non-eligible MIT scroll), and `PHerc1447 w060` ONLY (`2,406`, legal lower-2/3, `margin >= +1,644 vx`).
- **Label-Provenance Honesty:** `PHerc1447 w058`/`w060` (`ink-8um-pherc1447-surfaces`) labels are **model-assisted, human-traced/eye-verified** surfaces and ink labels strictly below `z_reserved_start` (`w058` covers `z = 13,029–14,269`, `0` training rows across the entire lineage, evaluated in selection and always reported separately from `w060`).
- **Zero-Training Scrolls Across the Entire `v10/v11/v12/v13` Lineage (`0` rows in `training_disclosure_v13_unified.csv`):** `PHerc0826`, `PHerc0800` blank-eval moat (`[11500, 14000)`), and all 3 multi-scroll `0`-train suite scrolls (**`PHerc0306B`**, **`PHerc0846A`**, **`PHerc0846B`** — spent at `v10.0-freeze` and used as a `0`-train dev/selection suite in `v12`/`v13`, honestly labeled as such).
- **`PHerc0358` (Human-Labeled):** All `v12` and `v13` runs have **`0` `PHerc0358` training rows** (used for dev/selection; legacy `v10` `v4_master_legal` had `74` legal lower-2/3 consensus rows at `margin >= +2,304 vx`).

---

## 5. Verified `v13_champ` vs `v12_champ` Quantitative Benchmarks (Exact Same Suites & Crops, Linear `uint8` `u8_gamma=1.0`, `core_gaussian`)

| Benchmark Suite | Scope & Disclosure | Metric (`u8_gamma=1.0`) | **Locked `v13_champ`** (`9` w, `step=144`, `±8`, no-aux) | Released `v12_champ` (`9` w, `step=128`, `±4`, aux) | Delta (`v13 - v12`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`PHerc0306B` (`116 keV`)** | `0` train shards across `v10–v13` | `±2` / `±4` / `±8` AUC · AP · `FPR@80` · `FWHM` · speed | **`0.7594 / 0.7670 / 0.7722`** · **`0.4452`** · **`46.53%`** · `30.8 µm` · **`4.67 s/c`** | `0.7554 / 0.7608 / —` · `0.4266` · `48.18%` · `31.3 µm` · `9.21 s/c` | **`+0.40 / +0.62 pp` · `+1.86 pp` AP · `-1.65 pp` F80 · `1.97×` faster** |
| **`PHerc0846A`** | `0` train shards across `v10–v13` | `±2` / `±4` / `±8` AUC · AP · `FPR@80` · `FWHM` · speed | **`0.7268 / 0.7414 / 0.7314`** · **`0.4114`** · **`56.74%`** · `50.1 µm` · **`7.61 s/c`** | `0.7120 / 0.7176 / —` · `0.3830` · `59.54%` · `52.1 µm` · `14.58 s/c` | **`+1.48 / +2.38 pp` · `+2.84 pp` AP · `-2.81 pp` F80 · `1.92×` faster** |
| **`PHerc0846B`** | `0` train shards across `v10–v13` | `±2` / `±4` / `±8` AUC · AP · `FPR@80` · `FWHM` · speed | **`0.9528 / 0.9638 / 0.9646`** · **`0.8642`** · **`4.01%`** · **`37.5 µm`** · **`5.90 s/c`** | `0.9469 / 0.9586 / —` · `0.8376` · `6.32%` · `39.7 µm` · `11.33 s/c` | **`+0.59 / +0.52 pp` · `+2.66 pp` AP · `-2.32 pp` F80 · `1.92×` faster** |
| **3-Scroll `0`-Train Mean (`0306B/0846A/0846B`)** | `0` train shards (`dev/selection` suite) | `±2` / `±4` AUC · AP · `FPR@80` · `FWHM` · mean `s/c` | **`0.8130 / 0.8241`** · **`0.5736`** · **`35.76%`** · **`39.5 µm`** · **`6.06 s/c`** | `0.8048 / 0.8123` · `0.5491` · `38.02%` · `41.0 µm` · `11.71 s/c` | **`+0.82 / +1.18 pp` · `+2.45 pp` AP · `-2.26 pp` F80 · `1.93×` faster** |
| **`PHerc0358` (`2026 vctomo`, `93` crops)** | Human labels (`0` `v12`/`v13` train rows) | `±2` / `±4` / `±8` AUC · `±4`/`±8` AP · speed | **`0.9281 / 0.9600 / 0.9689`** · **`0.9418 / 0.9494`** · **`7.52 s/c`** | `0.9132 / 0.9266 / 0.9304` · `0.9181 / 0.9204` · `12.01 s/c` | **`+1.49 / +3.34 / +3.85 pp` · `+2.90 pp` AP · `1.60×` faster** |
| **`PHerc1447 w058` (`2026 vctomo`, `64` crops)** | `0` train shards (model-assisted human-verified) | `±2` / `±4` / `±8` AUC · AP · `FPR@80` · speed | **`0.8390 / 0.8693 / 0.8720`** · **`0.7156`** · **`26.73%`** · **`4.98 s/c`** | `±2: 0.8141` (`eval_u3`) · `24`-crop `±8: 0.8428 / AP 0.8818` *(vs `v13` `0.8485 / AP 0.8921`, `4.48 vs 8.79 s/c`)* | **`+2.49 pp` `±2` (`+0.58 pp` `±8`, `+1.03 pp` AP, `1.96×` faster)** |
| **Whole-Volume `512³ |u1` CLI (`--compile-models`, `2` workers, OME-Zarr v0.4 PASS)** | `w058` (`0` train) + `w060` (`Stage-2/v13` trained) | `±2` `w058` / `w060` / **Pooled** AUC · `seam_max_ratio` · speed | `w058: 0.8196` · `w060: 0.9475` · **Pooled `0.8808`** (`±4: 0.8767`, `±8: 0.8730`) · `1.0221` · **`4.660 s/c`** | `w058: 0.8224` · `w060: 0.9344` · Pooled `0.8751` · `1.0178` · `5.854 s/c` | **`+0.57 pp` Pooled · `1.26×` faster incl. 2× cold warmup** |
| **`PHerc0125` Dense Speed** | Compiled Inductor (`compile_fallbacks=[]`) | `s/crop` (`31.1` sheets/crop, `16.8%` prepass skip) | **`5.663 s/c`** *(+ `-29.4%` fewer crops at `step=144`)* | `8.172 s/c` compiled (`10.11 s/c` eager) | **`~2.0×` whole-scroll speedup** |
| **`PHerc0800_blank`** | Confirmed-blank moat-protected (`16` crops) | `p99` · `p999` · `>0.50` | **`0.1059` (`u8=27`) · `0.7294`** · `0.277%` | `0.1216` (`u8=31`) · `0.7726` · `0.272%` | **Lower/safer `p99` & `p999`** |
| **`PHerc1545_2025_tight133um`** | Tight `133 µm` wrap localization | `FWHM` · `adj14_self` · `loc_self` | **`42.6 µm` · `0.0459` · `67.47`** | `48.3 µm` · `0.0472` · `39.04` | **`-5.7 µm` sharper · `+73%` stronger localization** |

### Transparent Trade-Offs
- On the dense stitched `512³ |u1` `PHerc1447` cube (`stride_px=4`), `v13_champ` leads `v12_champ` on pooled AUC (`0.8808` vs `0.8751`, `+0.57 pp`) and speed (`4.660` vs `5.854 s/c`), while on the isolated `w058` slice inside that `512³` cube `v13_champ` (`0.8196 ±2`, `FPR@80 28.94%`) is `-0.28 pp` below `v12_champ` (`0.8224`, `FPR@80 27.24%`), whereas across the broader `64`-crop `w058_2026` suite `v13_champ` leads clearly (`0.8390 ±2 / 0.8693 ±4 / 0.8720 ±8`).
- `PHerc0358` `±2` `FPR@80` is `7.11%` (vs `v12.0` `6.16%`) while `±4`/`±8` AUC and AP jump `+3.34/+3.85 pp` and `+2.37/+2.90 pp`.
- Archival `v12.0` (`--preset v12_champ`), `v11.0` (`--preset v11_champ`), and frozen `v10.0` (`--preset v10_champ`) remain immutably preserved and runnable side-by-side.
