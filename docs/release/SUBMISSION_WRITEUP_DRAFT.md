# Vesuvius Challenge 2027 — `$150,000` 3D Ink Detection Prize Method Write-Up (`v10.0`)

- **Competition:** Vesuvius Challenge 2027 — 3D Ink Detection Prize (`$150,000`, deadline `2027-01-10 23:59 PT`)
- **System Name:** **Peel-First 3D (`v10.0` / `v10_champ` Locked Release Candidate)** — canonical roster [`config/v10_champ_roster.json`](../../config/v10_champ_roster.json)
- **Licenses:** **MIT** (inference, geometry, evaluation & training code — [`LICENSE`](../../LICENSE)) / **`CC BY-NC 4.0`** (trained weights & curated `v10_master_legal` `66.85 GB` datasets — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md))
- **Preferred Thin-Slab Thickness for Organizer Rendering:** **`±2` voxels centered on the recto surface** (`--preferred-slab-offsets=-2,-1,0,1,2`, `5` slices ≈ `43.2–46.8 µm` at `8.64–9.36 µm`), recorded automatically in the output OME-Zarr `.zattrs`.

---

## 1. Method Overview (`Peel-First 3D v10.0` / `--preset v10_champ`)

Conventional 2D ink detectors require a pre-existing global mesh (`tifxyz`), whereas purely naive 3D voxel classifiers struggle to isolate faint carbon-ink strokes on a single undulating papyrus sheet without bleeding across adjacent windings spaced `130–200 µm` apart. **Peel-First 3D `v10.0`** bridges both paradigms strictly inside each standalone `<= 2.5 mm` 3D CT crop using **8 total weight files** (`2` upstream base + `6` trained/souped):

1. **Single-Crop Multi-Sheet 3D Foliation (`SurfaceM7-vctomo` + `AtlasMiniH`, Zero Global Mesh Dependency):**
   - Inside each `<= 2.5 mm` cubic CT crop (`256³` voxels at `8.640–9.362 µm`, auto-scaled down on coarser scans), two complementary, strictly compliant local geometry networks run in a single shared pass (`m7_slab="auto"` and `atlas_batch_size="auto"` are strictly VRAM-only chunking/batching controls whose mathematical outputs are invariant across GPUs; `aux_fast=True`, `aux_dropout_core_only=True`, `min_frac=0.20`):
     - **`m7_vctomo_wiseft_w50.safetensors`** (`50/50` WiSE-FT soup of official Apache-2.0 `scrollprize/surface_m7_nnunet` `fold_0` + `best_m7_vctomo`, trained on `597` strictly non-reserved `192³` `20261223` multi-sheet cubes with a frozen stock-M7 KL anchor, 6-connected thin-crest erosion, and 50/50 balanced sandwiched-gap BCE) sharpens tight-winding multi-sheet boundaries (`FWHM_sh = 42.7 µm` on `133 µm` `PHerc1545`).
     - MIT **`Qualzz20/atlas-mini-h-3d-ink-prize`** (built on the explicitly exempt official DINOvol `g256_compassrope_qknorm_step_781000` backbone, loaded via our standalone MIT/Apache-2.0 vendored [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) with **zero** external `dinovol_2` install required and `0.000e+00` numerical parity in fp32 & bf16) sharpens sheet ridges and local surface normals.
   - Confidence-gated mean-shift foliation (`--gate-meanshift`) and adaptive dual-frame foliation (`--adaptive-dual-frame` for tight bends/folds) peel local physical single-sheet charts strictly within the crop without consulting any external segmentation.

2. **Sub-Voxel Axial Focusing, Native `Q4_FFT` Weave Alignment & No-Umbilicus Polarity Safety Fallback:**
   - **`AutoFocus3D`** (`autofocus3d_v2.pt`) estimates sub-voxel axial refocus offsets (`dz`, with `fixed_height_shift=0.0`) and recto/verso chirality. When an umbilicus file is provided, `af_polarity_rescue=False` avoids false flips; whenever `outward_zyx is None` (no umbilicus), our **No-Umbilicus Polarity Safety Fallback** automatically activates `AutoFocus3D` polarity rescue per crop.
   - A zero-training 3-offset **`dual_kn_chiral` Focal-Stack Scout** (`-2.5, 0, +2.5` vx) locks onto undulating or cracked recto sheets using cross-family chiral evidence `logit(p_fwd) - 0.5 * logit(p_rev)` while rejecting verso ghosting.
   - **Native `Q4_FFT` Weave Alignment** (`q4_weave_align=True`, `>= 8.0°`, bicubic interpolation, `conf_thr=0.15`, `pad_px=16`) canonicalizes rotated papyrus fiber orientations in-plane before scoring.

3. **Balanced 4-Backbone Heterogeneous 3-Family Chiral Consensus (`Nestor × Koine × Swin3D` + Dual-Channel Raw-CT KD):**
   - Each focused local sheet is scored symmetrically on both forward (verso→recto) and reversed (recto→verso) depth orientations (parity-locked `rev_flip_x=False`, `--no-witness-claims`, `--rot-tta 2` with `rot_tta_override=1` on Koine/Swin3D) across three independent architecture families with cliff-free `softplus32_zero` recalibration and calibrated per-family `depth_offset`:
     - **Family 1 (`Nestor` ResNet3D-50 FPN — Dual-Channel + MAD):** `w18m_kd_dual_d1.safetensors` (`w=0.34`, `d=-0.5`, `ls=0.55`, 2-channel `dual_mad_raw200` combining MAD-normalized CT with raw `[0, 200]/255` intensity, distilled offline from two audited `SAFE_FOR_KD` `CC BY-NC 4.0` Paranke ResUNet3D ink teachers) + `nestor_d1_w50.safetensors` (`w=0.30`, `d=-1.0`, `fast_mad`)
     - **Family 2 (`Koine` 6-stage 3D-stem 2D U-Net):** `ka_v4_w35.safetensors` (`w=0.18`, `d=0.0`, `fast_mad`, `rot_tta_override=1`, scout backbone; `65/35` WiSE-FT with MIT `kalamos_s_a`)
     - **Family 3 (`Swin3D` 3D-stem 2D U-Net):** `w18i_raw200_swin.safetensors` (`w=0.18`, `d=+0.5`, `raw_ct200`, `rot_tta_override=1`, adapted from MIT `ille255/vesuvius-swin3d-ink-9um`, `0` KD teachers)

4. **Finite-Slope Pre-Band Photometry (`p2_shares_log60`), Gaussian Overlap Blending & Optional Selective `--compile-models`:**
   - Geometric mean across all 3 architecture families (`Nestor × Koine × Swin3D`) with floor stabilization (`--geom-prob-floor 0.02`) prevents single-backbone log-vetoes from crushing faint true strokes below `0.5/255` (`uint8 == 0` quantization tie-collapse) while cutting confirmed-blank false positives (`PHerc0800_blank` `p99 = 0.01093`, `-61%` vs `v9_champ` `0.0279`).
   - Symmetric forward/reverse chirality (`p2_shares` face competition, `p_base = pf * owned[0] * f * ok`) feeds finite-slope pre-band compression **`p2_shares_log60 = log1p(60 * p_base) / log1p(60)`** strictly on the 2D sheet ink map **before** 3D normal-profile splatting (returning directly in `peel_first_3d.py` before the legacy `pure_kn` agreement branch), lifting faint strokes without vertical slab widening (**`FWHM = 35.3 µm`** on `512³ |u1`, `35.0 µm` on `PHerc0211`, `36.8 µm` on `PHerc0358`, and **`42.7 µm`** on tight `133 µm` `PHerc1545`).
   - Co-inked rival-sheet ownership competition (`--pf-rival-margin 0.65`, ownership weight `sigmoid(-2.0 * (rival - claims - 0.65))`), sharp thin-slab writeback (`--zero-vx 2.20`, `--fixed-height-shift 0.0`, `--aux-amp 0.49`), `--blend-mode gaussian` (`sigma = 48 vx`, Exception 2), pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr quantization, and optional `--compile-models` strict-static selective Inductor acceleration (`3.956 s/c` across 125 crops incl. cold compile warmup, `0` graph breaks on both 2-ch and 1-ch Nestor, pooled `u8` Slab AUC **`0.8624`**).

---

## 2. Hard Competition Rule Compliance

| Rule Requirement (`docs/open_prizes_20261226.txt`) | Programmatic Enforcement & Verification |
| :--- | :--- |
| **Single 3D Crop `<= 2.5 mm` per side** | `scripts/infer_volume.py` enforces `crop * voxel_um <= 2500.0 µm` fail-closed via `resolve_compliant_crop_step()` & `_assert_compliant_inference_args()`: `256³` at `8.640–9.362 µm` (`2.212–2.397 mm`), auto-shrinking to `224³` at `10.0 µm` (`2.240 mm`) or `192³` at `12.0 µm` (`2.304 mm`). Zero global segmentation or mesh input. |
| **Allowed Exceptions Only** | Exception 1: optional `--umbilicus` file (with automatic No-Umbilicus Polarity Safety Fallback when omitted). Exception 2: `--blend-mode gaussian` (`sigma=48 vx`) simple overlap blending across adjacent crops. |
| **Single Fixed Model & Settings Across All Scrolls** | One fixed model (`--preset v10_champ`, synced bit-for-bit with `config/v10_champ_roster.json`), deterministic `--seed 42`, and identical hyperparameters across all 13 evaluation scrolls (`113 keV` & `116 keV`, `2025* nabu` & `20261223* vctomo`). Zero per-scroll fine-tuning or per-scroll parameter switching. |
| **Pure Linear `uint8` Output & Preferred Slab** | Linear `u8_gamma=1.0` OME-Zarr v0.4 export (no post-blend nonlinear gamma that would widen vertical slab bleed); preferred rendering slab **`±2` voxels** (`--preferred-slab-offsets=-2,-1,0,1,2`) written directly to `.zattrs`. |
| **Zero Reserved-Region Overlap** | Fail-closed [`src/vesuvius3d/reserved_guard.py`](../../src/vesuvius3d/reserved_guard.py) blocks the highest-z third of all 13 eligible Grand Prize scrolls across original `2025*`, `20261223* vctomo` (exact HARMOS v2 physical Z mapping), and every alternate/high-res scan in [`configs/eligible_scrolls.json`](../../configs/eligible_scrolls.json). For `20261223*` `vctomo` scans, `configs/eligible_scrolls.json` enforces a conservative **`-64` voxel (`~0.55–0.60 mm`) safety margin** below `floor(min(z_mapped))` so training stays well below the physical boundary while `--z-roi reserved` inference starts `64` voxels early to guarantee complete coverage across non-rigid warp variations. |

---

## 3. False-Positive Mitigation & Anti-Hallucination Design

1. **Symmetric Forward/Reverse Chirality Veto:** Genuine carbon ink on the papyrus recto produces an asymmetric CT signature along the verso→recto normal, whereas cracks, mineral inclusions, salt crystals, and sheet delamination fire symmetrically in both depth directions. Every sheet is scored in both orientations (`rev_flip_x=False`) so chiral-symmetric artifacts are explicitly vetoed.
2. **3-Family Geometric Consensus & Finite-Slope `p2_shares_log60`:** Geometric fusion across 3 independent architecture families (`Nestor × Koine × Swin3D`) with `geom_prob_floor=0.02`, symmetric forward/reverse face competition (`p2_shares`), and pre-band compression `p2_shares_log60 = log1p(60 * p_base) / log1p(60)` cuts confirmed-blank `PHerc0800` `p99` to **`0.01093`** (`-61%` vs `v9_champ`) while raising `PHerc1451` faint-ink AUC by **`+6.45 pp`**.
3. **Explicit Hard-Negative (`CLASS_AIR_CRACK`) & Legal Lower-2/3 Blank Training:** Training shards include explicit chiral-symmetric crack/void hard negatives alongside **`432` confirmed-blank legal lower-2/3 shards** (`159` `PHerc0800` lower-2/3 blank shards in `train_v3p1_master_legal.tar` + `273` multi-scroll lower-2/3 blank shards [`PHerc0268: 150`, `PHerc0800: 123`] in `w18_legal_blank_vctomo.tar`, `0` moat hits), and every candidate is gated against held-out `PHerc0800_blank` (`p99 = 0.01093`), `PHerc0826` grazing/steep-fold stress (`extreme_grazing p99 = 0.2235 [>0.5 = 0.00382]`, `steep_fold p99 = 0.1490 [>0.5 = 0.00303]`, `all_voxels p99 = 0.2039 [>0.5 = 0.00358]`), and `PHerc1545` tight `133 µm` wraps (`FWHM_sh = 42.7 µm`).
4. **Anchored Multi-Sheet Gap Separation & Strict Single-Sheet Ownership:** `m7_vctomo_wiseft_w50` preserves crisp `y=0` inter-sheet air gaps on `20261223*` scans, while rival-sheet logit competition and linear `u8_gamma=1.0` thin-slab writeback suppress cross-sheet ghosting onto adjacent turns (`FWHM = 35.3 µm` on `512³ |u1`).

---

## 4. Complete Training Data & Weight Provenance Disclosure (`0` Reserved Violations)

All training regions, upstream legal GP coordinates, KD teachers, and checkpoints have been programmatically audited with [`scripts/audit_submission_compliance.py`](../../scripts/audit_submission_compliance.py) (`--strict-release --require-disclosure --unified-disclosure-csv ...` -> **`PASSED=True`**, **`21,773` unified rows**, **`0` reserved violations**, **`0` held-out/lockbox leaks**, **`0` forbidden weight hits**, **`kd_teachers_checked=2`**).

### 4.1 Immutable `66.85 GB` Training Corpus (`v10_master_legal`, `CC BY-NC 4.0`)

Full per-shard and per-cube volume IDs and exact level-0 `[z0, z1, y0, y1, x0, x1]` coordinates are unified in **`training_disclosure_v10_unified.csv`** (`21,773` verified rows = `16,317` corpus + upstream `kalamos_s_a` rows plus `5,456` `run_disclosure` runtime cross-check rows of the exact same `4,544` `v3p1` + `639` `w18_dreamskid_v2_prize3d` + `273` `w18_blank` shards — not undisclosed extra shards; see [`HF_DATASET_CARD_v10_master_legal.md`](HF_DATASET_CARD_v10_master_legal.md)):

| Immutable `.tar` Archive (`CC BY-NC 4.0`) | Size | Items | Eligible GP Lower-2/3 | Non-GP Scrolls | Reserved Violations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train_v3p1_master_legal.tar` | `21.66 GB` | `4,544` shards | `159` (`PHerc0800` blank) | `4,385` | **`0`** |
| `train_v4_vincentl065.tar` | `33.23 GB` | `7,229` shards | `0` | `7,229` | **`0`** |
| `train_v4_gp_lower23_consensus_v2.tar` | `1.96 GB` | `2,161` shards | `671` (`8` GP scrolls, `margin_z=512`) | `1,490` | **`0`** |
| `train_v4_vctomo_0139_0814.tar` | `4.21 GB` | `815` shards | `0` | `815` | **`0`** |
| `w18_dreamskid_vctomo_subpix_v2_prize3d.tar` *(`Dreamskid/herculabels`, `CC BY 4.0`, 100% `prize_3d==True`)* | `1.34 GB` | `639` shards | `0` | `639` | **`0`** |
| `w18_legal_blank_vctomo.tar` | `0.57 GB` | `273` shards | `273` (`PHerc0268 [150]`, `PHerc0800 [123]`) | `0` | **`0`** |
| `m7_multisheet_vctomo_v1.tar` *(`ROSSAAT` + `ATLAS-15k` `192³` cubes)* | `3.87 GB` | `597` cubes | `273` (`7` GP scrolls, `margin_z=256`, raw eff `>= +391 vx`) | `324` | **`0`** |
| **Total Immutable Bundle (`v10_master_legal`)** | **`66.85 GB`** | **`16,258` items** | **`1,376` legal lower-2/3 items** | **`14,882`** | **`0`** |

- **Zero-Ink-Training Eligible GP Scrolls (`0` ink training/upstream ink rows):** `PHerc0211`, `PHerc0826`, `PHerc1447` *(non-reserved `PHerc1447` validation used for Wave-18 checkpoint selection)*, `PHerc1545`.
- **Zero-Ink-Training Held-Out & Blind Lockbox Scrolls (`0` ink training shards):** `PHerc1451`, `PHerc0800` blank-eval moat (`[11500, 14000)`), and all 3 virgin lockbox scrolls (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`). *(Surface-only upstream disclosure: whitelisted MIT `Qualzz20/ATLAS-15k@fabd0c5`, used strictly for surface-geometry head `AtlasMiniH` with **zero ink labels**, contains non-reserved surface patches on `PHerc0306B, PHerc0846A, PHerc0846B, PHerc1451, PHerc0211, PHerc0826, PHerc1447, PHerc1545`.)*

### 4.2 Full Weight Lineage, Upstream Legal GP Sheets & KD Teacher Disclosure (`0` Unaudited Nodes)

Every upstream checkpoint, offline KD teacher, Stage-1 teacher / WiSE-FT parent, and final trained release checkpoint is pinned by exact 64-hex SHA-256 and `grand_prize_reserved_overlap: false`:
- **Upstream Base Weights (`20` audited entries in [`config/weights_provenance.json`](../../config/weights_provenance.json)):** Official Apache-2.0 `scrollprize/surface_m7_nnunet` (`fold_0`), explicitly exempt official DINOvol (`scrollprize/g256_compassrope_qknorm_step_781000`), MIT `Qualzz20/atlas-mini-h-3d-ink-prize` (`ATLAS-15k@fabd0c5`, `3DINK_PRIZE_ALLOWED=true`, surface-only), MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a/b` only; `kalamos_l` strictly excluded), MIT `ille255/vesuvius-swin3d-ink-9um`, and `CC BY-NC 4.0` `nestorvfx/Five-Ink-Detection-Models-plus-Extras` (`nestor_{a,d,d1}`).
- **Upstream `kalamos_s_a` Legal Lower-2/3 GP Coordinate Disclosure ([`config/upstream_kalamos_s_a_gp_sheets_59.csv`](../../config/upstream_kalamos_s_a_gp_sheets_59.csv)):** Upstream MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a`, parent of `ka_v4_w35` & `autofocus3d_v2`) includes **`59` verified legal lower-2/3 GP2027 sheets** (`433.01 cm²` across `PHerc0125 [1, +3,920 vx]`, `PHerc0257 [10, +302 vx]`, `PHerc0800 [2, +4,944 vx, 0 moat]`, `PHerc0813 [7, +5,833 vx]`, `PHerc1203 [3, +1,525 vx]`, `PHerc1218 [36, +56 vx]`; **`0/59`** `ReservedZGuard` violations, `0` overlap with `PHerc1447/1451/0841/0306B/0846A/0846B`), merged directly into `training_disclosure_v10_unified.csv`.
- **Audited `SAFE_FOR_KD` Offline Distillation Teachers (`2` entries in `config/v7_trained_weights_provenance.json["kd_teachers"]`):** `w18m_kd_dual_d1` distilled offline from `paranke/vesuvius-studio-multiscroll-cpt-20261023 @ 850062aad84a` (`studio_multiscroll_cpt_ema` / `model.safetensors`, `sha256=ec1f239a...`, and `studio_softloss_ema` / `studio-softloss-20261023-ema.safetensors`, `sha256=96b32628...`; `CC BY-NC 4.0` weights & training data / MIT code; `0` GP2027 training pixels, `0` unseen-3/lockbox overlap).
- **Trained Release Checkpoints & Stage-1 Parents (`13` release/candidate checkpoints + `10` Stage-1/WiSE-FT parents in [`config/v7_trained_weights_provenance.json`](../../config/v7_trained_weights_provenance.json)):** Covers all `6` trained/souped `v10_champ` checkpoints (`m7_vctomo_wiseft_w50`, `autofocus3d_v2`, `w18m_kd_dual_d1`, `nestor_d1_w50`, `ka_v4_w35`, `w18i_raw200_swin`) plus all archival `v9`/`v8`/`v7` checkpoints and direct parents.
- **Disclosed Upstream In-Distribution Scroll, Surface-Only Upstream Overlap & Out-of-Sample Honesty:**
  - Non-eligible scroll `PHerc0841` appears in upstream ink training of `nestor_d1` and the Paranke KD teachers; accordingly, **`PHerc0841` is strictly EXCLUDED from model selection**.
  - **`PHerc1447` has `0` training shards**, while `w18m_kd_dual_d1` and `w18i_raw200_swin` used non-reserved `PHerc1447` validation metrics for **checkpoint selection**.
  - **`PHerc1451`** has **`0` training shards and `0` checkpoint-selection use** (evaluated during final roster comparison; zero ink labels seen upstream).
  - **Virgin 3-Scroll Blind Lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`):** Zero ink labels seen in training or upstream ink models (only whitelisted `Qualzz20/ATLAS-15k@fabd0c5` surface-geometry-only patches with zero ink labels appear upstream in `AtlasMiniH`). Additionally, `PHerc0846A` had one early unlabeled Wave-3 dev probe (`8` unlabeled `256³` crops at `z=[6400, 6912], y=[3584, 4096], x=[3584, 4096]` on `20250728152254`), which is **100% spatially disjoint** from the blind lockbox `pherc0846a_chen_113kev` (`z=[11904, 13568], y=[2432, 3968], x=[2432, 5888]`, separated by `4,992` voxels = `46.7 mm` in Z, zero overlap).

---

## 5. Single-Command Reproduction Instructions

### 5.1 Environment Setup (Python `>= 3.12` + `zarr>=3.0`, Zero External `dinovol_2` Install)

```bash
# Python >= 3.12 (required by vc-delta3d>=0.1.0 for Zarr v3 20261223*.vcd3d.zarr volumes),
# zarr>=3.0, PyTorch >= 2.3 with CUDA GPU (24+ GB VRAM recommended)
pip install -r requirements-infer.txt

# Verify compliance, KD teachers & zero reserved-region overlap on any clean machine
# (--strict-release automatically audits BOTH config/weights_provenance.json and
#  config/v7_trained_weights_provenance.json; pass --allow-pending-urls only during pre-upload dev CI)
python scripts/audit_submission_compliance.py --strict-release
```

### 5.2 Verified Weight Download (Exact 8 `v10_champ` Files)

```bash
# Download & SHA-256 verify the exact 8 v10_champ checkpoints (2 upstream base + 6 trained/souped)
python scripts/download_weights.py \
    --group v10_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/
```

### 5.3 Whole-Volume or Reserved-ROI Inference (`scripts/infer_volume.py`)

```bash
# Single command runs identically on any scroll (pass --z-roi reserved OR --z-roi full OR --z-range Z0:Z1)
# Uses locked Wave-18 preset (`--preset v10_champ`: 4-backbone balanced 3-family spine + p2_shares_log60 +
# Q4_FFT weave align + fixed_height_shift=0.0 + aux_dropout_core_only + --blend-mode gaussian + u8_gamma=1.0);
# add --compile-models for strict-static selective Inductor acceleration (3.956 s/c across 125 crops incl. warmup, 0 graph breaks).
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

- **Multi-GPU Scaling:** Add `--worker <i> --workers <N> --resume` across `N` GPUs for crash-safe, lock-protected, bit-identical Z-sharded OME-Zarr output.
- **Standalone Provenance Audit:** Output `.zarr` records `preferred_slab_offsets`, `blend_mode`, exact CLI config, crop/step dimensions, and SHA-256 weight manifest directly in `.zattrs`.

---

## 6. Held-Out Validation & Blind Lockbox Results

> **One-Shot Virgin Lockbox Completed (`v10.0-freeze @ 6e780e3`, `lockbox_one_shot=true`, `provenance_verified=true`, `8/8` SHA-256 + `3/3` real umbilici):** All unseen-3, 4-scroll stress, end-to-end `512³ |u1` OME-Zarr CLI, and one-shot blind 3-scroll lockbox results below are finalized for locked `v10_champ`. Per competition rules, all 13/13 eligible scrolls were privately audited during development, and **no reserved-region renders, crops, or transcriptions are included in public artifacts.**

| Benchmark Suite | Scope / Holdout Guarantee | Primary Metrics (Exact `uint8` `u8_gamma=1.0`, `gaussian`) | Locked `v10_champ` (`8` weights) | Previous `v9_champ` (`9` weights, `core_cosine`) |
| :--- | :--- | :--- | :---: | :---: |
| **Honest Unseen-3 Mean (`U3_ms`)** | `PHerc1447_2026`, `PHerc1447_2025`, `PHerc1451` (`PHerc0841` strictly excluded!) | `U3_ms` (`u8` Slab AUC) · `U3_surf (d=0)` · `AP3` · solo speed | **`0.81263`** · `0.76087` · `0.77041` · `3.757 s/c` eager | `0.7894` (`4.3 s/c`) |
| **`PHerc1447` (`20261223 vctomo`)** | Non-reserved GP (`0` train shards; used for `w18` ckpt selection) | `u8` Slab AUC | **`0.86834`** | `0.8731` |
| **`PHerc1447` (`20250521 nabu`)** | Cross-recon control (`0` train shards; `PHerc1447` used for `w18` ckpt selection) | `u8` Slab AUC | **`0.86114` (`+0.98 pp`)** | `0.8513` |
| **`PHerc1451` (faint ink)** | `0` training shards, `0` ckpt-selection use; evaluated during final roster comparison (`0` upstream ink) | `u8` Slab AUC | **`0.70842` (`+6.45 pp`)** | `0.6439` |
| **`PHerc0800_blank`** | Confirmed-blank FP control (`[11500, 14000)`) | `p99` | **`0.01093` (`-61%`)** | `0.0279` |
| **End-to-End `512³ |u1` OME-Zarr CLI (Eager)** | `scripts/infer_volume.py` 2-worker Z-sharded `|u1` (`125` crops, `8/8` weights) | **Pooled** `u8` Slab AUC / AP / FPR@80 *(mean-of-segments)* / FWHM / speed | **`0.8609` (`+1.00 pp`) / `0.8290` (`+1.28 pp`) / `20.58%` (`-4.23 pp`)** *(mean-of-segments: `0.8648 / 0.8312 / 20.87%`)* / **`35.3 µm`** (`-1.7 µm`) / `4.329 s/c` | `0.8509` / `0.8162` / `24.81%` / `37.0 µm` / `4.584 s/c` |
| **End-to-End `512³ |u1` OME-Zarr CLI (`--compile-models`)** | Same `125`-crop CLI with selective Inductor compile (`0` graph breaks) | **Pooled** `u8` Slab AUC / AP / FPR@80 / FWHM / 1-worker speed | **`0.8624` / `0.8297` / `20.46%` / `35.2 µm`** / `3.956 s/c` (1-worker, 125 crops incl. cold compile warmup) | — |
| **4-Scroll Hard-Physics Stress** | `0211_cracks`, `0358_folds`, `1545_133um`, `0826_grazing` (`u8_raw`, `gaussian`) | `0211` `auc_arg`/FWHM · `0358` `loc_sh`/`b56_sh`/FWHM · `1545` `FWHM_sh`/`adj14_sh`/`b56_sh` · `0826` aggregate | **`0211`: `0.9402` (`+2.33 pp`), `35.0 µm`; `0358`: `loc=1,074.3` (`7.06×`), `b56=0.0029`, `36.8 µm`; `1545`: `42.7 µm` (`-2.8 µm`), `adj14=0.0238`, `b56=0.0212`; `0826`: `extreme_grazing p99=0.2235 (>0.5=0.00382)`, `steep_fold p99=0.1490 (>0.5=0.00303)`, `all_voxels p99=0.2039 (>0.5=0.00358)`** | `0211`: `0.9169`, `35.6 µm`; `0358`: `152.1`, `35.4 µm`; `1545`: `45.5 µm`; `0826`: grazing `0.231` |
| **Virgin 3-Scroll Blind Lockbox (One-Shot `v10.0-freeze`)** | `PHerc0306B`, `PHerc0846A`, `PHerc0846B` (`0` upstream/train ink; `0846A` early unlabeled probe disjoint by `46.7 mm` Z; `64` crops/scroll) | Production linear `uint8` (`u8_gamma=1.0`, `gaussian`): 3-Scroll Mean Slab AUC / AP / FPR@80 / FWHM / speed *(+ `float32` diagnostic)* | **`0.7748` / `0.5310` / `46.8%` / `39.9 µm` / `6.22 s/c`** (`0306B`: `0.7243 / AP 0.4163 / 31.6 µm`; `0846A`: **`0.6905 / AP 0.3695`** `#1`; `0846B`: **`0.9096 / AP 0.8071 / F80 8.37%`** `#1`; `f32` mean `0.7732 / AP 0.5336`) | External SOTA: `ext_rectoink16` `u8` `0.7422 / AP 0.5013 / F80 70.4% / 34.3 µm / 15.22 s/c` (`f32` `0.7903`); `ext_gbm_v2p8` `u8` `0.7180 / AP 0.3480 / 86.0 µm / 27.88 s/c`; `lift_argus_v3` `u8` `0.7793 / AP 0.4475 / 134.7 µm` *(thick bleed `b8=+0.2646`)* |
| **Private 13-Scroll Reserved QA** | Private dev visual audit only (never published) | All `13/13` eligible scrolls privately audited during development | Complete (zero reserved renders/text published) | — |
