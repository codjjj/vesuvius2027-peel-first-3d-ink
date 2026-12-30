# Vesuvius Challenge 2027 — `$150,000` 3D Ink Detection Prize Method Write-Up (`v11.0`)

- **Competition:** Vesuvius Challenge 2027 — 3D Ink Detection Prize (`$150,000`, deadline `2027-01-10 23:59 PT`)
- **Submitted System:** **Peel-First 3D (`v11.0` / `v11_champ`)** — canonical roster [`config/v11_champ_roster.json`](../../config/v11_champ_roster.json) (`9` weights: `3` base + `6` trained/souped, `0` new datasets; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v11` @ `eb4abc77b15a1a050b6fb54a1062251960c259ae`; model card [`HF_MODEL_CARD_v11.md`](HF_MODEL_CARD_v11.md))
- **Frozen Fallback Baseline (Appendix A):** **Peel-First 3D (`v10.0` / `v10_champ`)** — canonical roster [`config/v10_champ_roster.json`](../../config/v10_champ_roster.json) (`8` weights; preserved immutably at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v10` @ `d847975af993d1ed7114ea799e7c93987fcaa63d`)
- **Licenses:** **MIT** (inference, geometry, evaluation & training code — [`LICENSE`](../../LICENSE)) / **`CC BY-NC 4.0`** (trained weights & curated `v10_master_legal` `66.85 GB` datasets — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md))
- **Preferred Thin-Slab Thickness for Organizer Rendering:** **`±4` voxels centered on the recto surface** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`, `9` slices ≈ `77.8–84.3 µm` at `8.64–9.36 µm`), recorded automatically in the output OME-Zarr `.zattrs`. *(Frozen `v10_champ` uses `--preferred-slab-offsets=-2,-1,0,1,2`.)* On `v11_champ`'s own `PHerc0358` human-labeled depth profiles (`9.362 µm`), ink signal remains strong at `d=+3` (`AUC 0.9046 / 0.9013`, `contrast 0.3002 / 0.2569`) and `d=+4` (`AUC 0.8104 / 0.8004`) because `v11` writes ink ~1–2 voxels deeper than the mesh on this scroll (contrast peaks at `d=+1`, AUC peaks at `d=+2`, while `d=-3..-5` is near chance `0.46–0.56`). In an earlier `±2 -> ±4` full-slab diagnostic sweep on `v10_champ`, expanding to `±4` raised slab AUC on `PHerc0358` human labels (`2026: 0.871 -> 0.906`, `2025: 0.874 -> 0.889`) and on `v10` reader-proxy masks (`PHerc0211: 0.983 -> 0.995`, `PHerc1545: 0.842 -> 0.935`), with disclosed neighbor bleed at `±4` of `1.23%` on `PHerc0358_folds` and `0.67% -> 1.05%` (`+0.38 pp`) on tight `133 µm` `PHerc1545`.

---

## 1. Method Overview (`Peel-First 3D v11.0` / `--preset v11_champ`)

Conventional 2D ink detectors require a pre-existing global mesh (`tifxyz`), whereas purely naive 3D voxel classifiers struggle to isolate faint carbon-ink strokes on a single undulating papyrus sheet without bleeding across adjacent windings spaced `130–200 µm` apart. **Peel-First 3D `v11.0`** bridges both paradigms strictly inside each standalone `<= 2.5 mm` 3D CT crop using **9 total weight files** (`3` upstream base + `6` trained/souped):

1. **Single-Crop High-Recall Anti-Needle 3D Foliation (`SurfaceM7-vctomo` + `AtlasMiniH`, Zero Global Mesh Dependency):**
   - Inside each `<= 2.5 mm` cubic CT crop (`256³` voxels at `8.640–9.362 µm`, auto-scaled down on coarser scans), two complementary, strictly compliant local geometry networks run in a single shared pass (`m7_slab="auto"` and `atlas_batch_size="auto"` are strictly VRAM-only chunking/batching controls whose mathematical outputs are invariant across GPUs; `aux_fast=True`, `aux_dropout_core_only=True`, `aux_dropout_min_frac=0.08`, `aux_dropout_min_px=150`):
     - **`m7_vctomo_wiseft_w50.safetensors`** (`50/50` WiSE-FT soup of official Apache-2.0 `scrollprize/surface_m7_nnunet` `fold_0` + `best_m7_vctomo`, trained on `597` strictly non-reserved `192³` `20261223` multi-sheet cubes with a frozen stock-M7 KL anchor, 6-connected thin-crest erosion, and 50/50 balanced sandwiched-gap BCE).
     - MIT **`Qualzz20/atlas-mini-h-3d-ink-prize`** (built on the explicitly exempt official DINOvol `g256_compassrope_qknorm_step_781000` backbone, loaded via our standalone MIT/Apache-2.0 vendored [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) with **zero** external `dinovol_2` install required and `0.000e+00` numerical parity in fp32 & bf16) sharpens sheet ridges and local surface normals, with targeted dropout rescue (`dropout_aux_amp=0.8`, `anchor_pool_k=5`, `anchor_close_scale=0.65`, `aux_peak_radius=5`) where `M7` drops out across cracks.
   - High-recall confidence-gated mean-shift foliation (`peel_mode="high_recall"`, `--gate-meanshift`, `--adaptive-dual-frame`), 3-guard harmonic hole bridging (`bridge_interior_holes=True`), anti-needle tangent clamping (`extrap_clamp_vx=3.5`), and trust-weighted height smoothing (`height_smooth_passes=1`) peel local physical single-sheet charts strictly within the crop without consulting any external segmentation.

2. **Sub-Voxel Axial Focusing, Native `Q4_FFT` Weave Alignment & Grazing/No-Umbilicus Polarity Rescue:**
   - **`AutoFocus3D`** (`autofocus3d_v2.pt`) estimates sub-voxel axial refocus offsets (`dz`, `fixed_height_shift=0.0`, `read_depth_shift=0.0`, `apply_pitch_phase=True`) and recto/verso chirality. When an umbilicus file is supplied, `af_polarity_rescue=False` avoids global flips while `grazing_polarity_cos_thr=0.25` triggers targeted per-sheet rescue on grazing sheets; whenever `outward_zyx is None` (no umbilicus), our **No-Umbilicus Polarity Safety Fallback** automatically activates `AutoFocus3D` polarity rescue per crop.
   - A zero-training 3-offset **`dual_kn_chiral` Focal-Stack Scout** (`-2.5, 0, +2.5` vx, `snap_scale=0.35`) locks onto undulating or cracked recto sheets using cross-family chiral evidence while rejecting verso ghosting.
   - **Native `Q4_FFT` Weave Alignment** (`q4_weave_align=True`, `>= 8.0°`, bicubic interpolation, `conf_thr=0.15`, `pad_px=16`) canonicalizes rotated papyrus fiber orientations in-plane before scoring.

3. **5-Backbone Heterogeneous 3-Family Chiral Consensus (`Nestor × Koine × Swin3D`, 4-Teacher Paranke KD WiSE-FT):**
   - Each focused local sheet is scored symmetrically on both forward (verso→recto) and reversed (recto→verso) depth orientations (`rev_flip_x=False`, `--rot-tta 2` with `rot_tta_override=1` on Koine/Swin3D) across three independent architecture families with cliff-free `softplus32_zero` recalibration and calibrated per-backbone `depth_offset`:
     - **Family 1 (`Nestor` ResNet3D-50 FPN — Dual-Channel + MAD):** `w25b_d1_2ch_v10data_wiseft50_v10.safetensors` (`w=0.30`, `d=0.0`, `ls=0.55`, 2-channel `dual_mad_raw200`, `50/50` WiSE-FT with 4-teacher matched-temp Paranke KD) + `w25b_d1_1ch_v10data_wiseft50_d1w50.safetensors` (`w=0.24`, `d=-1.0`, `fast_mad`, `50/50` WiSE-FT with 4-teacher Paranke KD)
     - **Family 2 (`Koine` 6-stage 3D-stem 2D U-Net):** `ka_v4_w35.safetensors` (`w=0.12`, `d=+1.0`, `fast_mad`, `rot_tta_override=1`, `use_witness=True`, scout) + MIT `rectina_m4.safetensors` (`evilaliv3/rectina`, `w=0.20`, `d=+1.0`, `fast_mad`, `rot_tta_override=1`, `use_witness=True`)
     - **Family 3 (`Swin3D` 3D-stem 2D U-Net):** `w25b_swin_v10data_wiseft50_v10.safetensors` (`w=0.14`, `d=+1.0`, `raw_ct200`, `rot_tta_override=1`, `50/50` WiSE-FT with 4-teacher Paranke KD)

4. **Finite-Slope Pre-Band Photometry (`p2_shares_log60`), Voronoi Separation Guard, Seam-Free `core_gaussian` Blending & `--compile-models`:**
   - Geometric mean across all 3 architecture families (`geom_prob_floor=0.02`) + symmetric forward/reverse chirality (`p2_shares` face competition, `chiral_agree_mode="soft_3fam"`, `use_witness_claims=True`) feeds finite-slope pre-band compression **`p2_shares_log60 = log1p(60 * p_base) / log1p(60)`** strictly on the 2D sheet ink map **before** 3D normal-profile splatting.
   - Co-inked rival-sheet ownership competition (`--pf-rival-margin 0.65`), cross-sheet Voronoi separation guard (`voronoi_margin_vx=0.5`, `voronoi_ramp_vx=0.75`, `sep 2.5–3.5 vx`), thin-slab writeback (`--zero-vx 2.6`, `--fixed-height-shift 0.0`, `--aux-amp 0.49`), seam-free `--blend-mode core_gaussian` (`sigma = 48 vx`, `core_margin = 32`, `seam_max_ratio = 1.0118`, Exception 2), pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr quantization (verified end-to-end with `--preset v11_champ` at exact `±4` slab metadata and `n_weights_manifest = 9`), and optional `--compile-models` selective Inductor acceleration (**`4.757 s/c`** across 125 crops incl. cold compile warmup, `~4.33 s/c` steady-state ≈ **`~977–1,073` A800 GPU-hours** across all `812,326` non-empty stride-128 crops in the 13 reserved thirds).

---

## 2. Hard Competition Rule Compliance

| Rule Requirement (`docs/open_prizes_20261226.txt`) | Programmatic Enforcement & Verification |
| :--- | :--- |
| **Single 3D Crop `<= 2.5 mm` per side** | `scripts/infer_volume.py` enforces `crop * voxel_um <= 2500.0 µm` fail-closed via `resolve_compliant_crop_step()` & `_assert_compliant_inference_args()`: `256³` at `8.640–9.362 µm` (`2.212–2.397 mm`), auto-shrinking to `224³` at `10.0 µm` (`2.240 mm`) or `192³` at `12.0 µm` (`2.304 mm`). Zero global segmentation or mesh input. |
| **Allowed Exceptions Only** | Exception 1: optional `--umbilicus` file (with automatic No-Umbilicus Polarity Safety Fallback when omitted). Exception 2: `--blend-mode core_gaussian` (`sigma=48 vx`, `core_margin=32`) simple overlap blending across adjacent crops. |
| **Single Fixed Model & Settings Across All Scrolls** | One fixed model (`--preset v11_champ`, synced bit-for-bit with `config/v11_champ_roster.json`), deterministic `--seed 42`, and identical hyperparameters across all 13 evaluation scrolls (`113 keV` & `116 keV`, `2025* nabu` & `20261223* vctomo`). Zero per-scroll fine-tuning or per-scroll parameter switching. |
| **Pure Linear `uint8` Output & Preferred Slab** | Linear `u8_gamma=1.0` OME-Zarr v0.4 export (no post-blend nonlinear gamma); preferred rendering slab **`±4` voxels** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`) written directly to `.zattrs` *(frozen `v10_champ` uses `--preferred-slab-offsets=-2,-1,0,1,2`)*. |
| **Zero Reserved-Region Overlap** | Fail-closed [`src/vesuvius3d/reserved_guard.py`](../../src/vesuvius3d/reserved_guard.py) blocks the highest-z third of all 13 eligible Grand Prize scrolls across original `2025*`, `20261223* vctomo` (exact HARMOS v2 physical Z mapping), and every alternate/high-res scan in [`configs/eligible_scrolls.json`](../../configs/eligible_scrolls.json). For `20261223*` `vctomo` scans, `configs/eligible_scrolls.json` enforces a conservative **`-64` voxel (`~0.55–0.60 mm`) safety margin** below `floor(min(z_mapped))` so training stays well below the physical boundary while `--z-roi reserved` inference starts `64` voxels early to guarantee complete coverage across non-rigid warp variations. |

---

## 3. False-Positive Mitigation & Anti-Hallucination Design

1. **Symmetric Forward/Reverse Chirality Veto:** Genuine carbon ink on the papyrus recto produces an asymmetric CT signature along the verso→recto normal, whereas cracks, mineral inclusions, salt crystals, and sheet delamination fire symmetrically in both depth directions. Every sheet is scored in both orientations (`rev_flip_x=False`) so chiral-symmetric artifacts are explicitly vetoed.
2. **3-Family Geometric Consensus & Finite-Slope `p2_shares_log60`:** Geometric fusion across 3 independent architecture families (`Nestor × Koine × Swin3D`) with `geom_prob_floor=0.02`, symmetric forward/reverse face competition (`p2_shares`), and pre-band compression `p2_shares_log60 = log1p(60 * p_base) / log1p(60)` keeps confirmed-blank `PHerc0800` `p99` at **`0.01530`** (`v10`: `0.01093`) while raising `PHerc0358 2026` human-labeled AUC by **`+2.78 pp`** (`0.9083 -> 0.9361`) and cutting `PHerc0358` `FPR@80` by `3.7×` (`8.92% -> 2.42%`).
3. **Explicit Hard-Negative (`CLASS_AIR_CRACK`) & Legal Lower-2/3 Blank Training:** Training shards include explicit chiral-symmetric crack/void hard negatives alongside **`432` confirmed-blank legal lower-2/3 shards** (`159` `PHerc0800` lower-2/3 blank shards in `train_v3p1_master_legal.tar` + `273` multi-scroll lower-2/3 blank shards [`PHerc0268: 150`, `PHerc0800: 123`] in `w18_legal_blank_vctomo.tar`, `0` moat hits), and every candidate is gated against held-out `PHerc0800_blank`, `PHerc0826` grazing/steep-fold stress (`v11`: `steep_fold p99=0.1765`, `extreme_grazing p99=0.3255`; `v10`: `steep_fold p99=0.1490`, `extreme_grazing p99=0.2235`), and `PHerc1545` tight `133 µm` wraps.
4. **Anchored Multi-Sheet Gap Separation & Strict Single-Sheet Ownership:** `m7_vctomo_wiseft_w50` preserves crisp `y=0` inter-sheet air gaps on `20261223*` scans, while rival-sheet logit competition, cross-sheet Voronoi separation guarding, and linear `u8_gamma=1.0` thin-slab writeback maintain sharp single-sheet localization (**`FWHM = 36.7 µm`** pooled / **`35.2 µm` / `loc = 409.0` / `bleed_far8 = -0.0008`** on `PHerc1447 w060`).

---

## 4. Complete Training Data & Weight Provenance Disclosure (`0` Reserved Violations)

All training regions, upstream legal GP coordinates, KD teachers, and checkpoints have been programmatically audited with [`scripts/audit_submission_compliance.py`](../../scripts/audit_submission_compliance.py) (`--strict-release` -> **`PASSED=True`**, **`21,773` unified rows**, **`0` reserved violations**, **`0` held-out/lockbox leaks**, **`0` forbidden weight hits**, **`weights_checked=36`**, **`parents_checked=13`**, **`kd_teachers_checked=4`**). **`v11.0` introduces zero additional training data** beyond the published `v10_master_legal` bundle.

### 4.1 Immutable `66.85 GB` Training Corpus (`v10_master_legal`, `CC BY-NC 4.0`)

Full per-shard and per-cube volume IDs and exact level-0 `[z0, z1, y0, y1, x0, x1]` coordinates are unified in **`training_disclosure_v10_unified.csv`** (`21,773` verified rows = `16,317` corpus + upstream `kalamos_s_a` rows plus `5,456` `run_disclosure` runtime cross-check rows of the exact same `4,544` `v3p1` + `639` `w18_dreamskid_v2_prize3d` + `273` `w18_blank` shards — not undisclosed extra shards; see [`HF_DATASET_CARD_v10_master_legal.md`](HF_DATASET_CARD_v10_master_legal.md)):

| Immutable `.tar` Archive (`CC BY-NC 4.0`) | Size | Items | Eligible GP Lower-2/3 | Non-GP Scrolls | Reserved Violations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train_v3p1_master_legal.tar` | `21.66 GB` | `4,544` shards | `159` (`PHerc0800` blank) | `4,385` | **`0`** |
| `train_v4_vincentl065.tar` | `33.23 GB` | `7,229` shards | `0` | `7,229` | **`0`** |
| `train_v4_gp_lower23_consensus_v2.tar` | `1.96 GB` | `2,161` shards | `671` (`8` GP scrolls, `margin_z=512`) | `1,490` | **`0`** |
| `train_v4_vctomo_0139_0814.tar` | `4.21 GB` | `815` shards | `0` | `815` | **`0`** |
| `w18_dreamskid_vctomo_subpix_v2_prize3d.tar` *(`Dreamskid/herculabels`, `CC BY-NC 4.0`, 100% `prize_3d==True`)* | `1.34 GB` | `639` shards | `0` | `639` | **`0`** |
| `w18_legal_blank_vctomo.tar` | `0.57 GB` | `273` shards | `273` (`PHerc0268 [150]`, `PHerc0800 [123]`) | `0` | **`0`** |
| `m7_multisheet_vctomo_v1.tar` *(`ROSSAAT` + `ATLAS-15k` `192³` cubes)* | `3.87 GB` | `597` cubes | `273` (`7` GP scrolls, `margin_z=256`, raw eff `>= +391 vx`) | `324` | **`0`** |
| **Total Immutable Bundle (`v10_master_legal`)** | **`66.85 GB`** | **`16,258` items** | **`1,376` legal lower-2/3 items** | **`14,882`** | **`0`** |

- **Zero-Ink-Training Eligible GP Scrolls (`0` ink training/upstream ink rows):** `PHerc0211`, `PHerc0826`, `PHerc1447` *(non-reserved `PHerc1447` validation used for checkpoint selection)*, `PHerc1545`.
- **Zero-Ink-Training Held-Out & Blind Lockbox Scrolls (`0` ink training shards):** `PHerc1451`, `PHerc0800` blank-eval moat (`[11500, 14000)`), and all 3 virgin lockbox scrolls (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`). *(Surface-only upstream disclosure: whitelisted MIT `Qualzz20/ATLAS-15k@fabd0c5`, used strictly for surface-geometry head `AtlasMiniH` with **zero ink labels**, contains non-reserved surface patches on `PHerc0306B, PHerc0846A, PHerc0846B, PHerc1451, PHerc0211, PHerc0826, PHerc1447, PHerc1545`.)*

### 4.2 Full Weight Lineage, Upstream Legal GP Sheets & KD Teacher Disclosure (`0` Unaudited Nodes)

Every upstream checkpoint, offline KD teacher, Stage-1 teacher / WiSE-FT parent, and final trained release checkpoint is pinned by exact 64-hex SHA-256 and `grand_prize_reserved_overlap: false`:
- **Upstream Base Weights (`20` audited entries in [`config/weights_provenance.json`](../../config/weights_provenance.json)):** Official Apache-2.0 `scrollprize/surface_m7_nnunet` (`fold_0`), explicitly exempt official DINOvol (`scrollprize/g256_compassrope_qknorm_step_781000`), MIT `Qualzz20/atlas-mini-h-3d-ink-prize` (`ATLAS-15k@fabd0c5`, `3DINK_PRIZE_ALLOWED=true`, surface-only), MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a/b` only; `kalamos_l` strictly excluded), MIT `evilaliv3/rectina` (`rectina_m4`, `8` non-GP scrolls), MIT `ille255/vesuvius-swin3d-ink-9um`, and `CC BY-NC 4.0` `nestorvfx/Five-Ink-Detection-Models-plus-Extras` (`nestor_{a,d,d1}`).
- **Upstream `kalamos_s_a` Legal Lower-2/3 GP Coordinate Disclosure ([`config/upstream_kalamos_s_a_gp_sheets_59.csv`](../../config/upstream_kalamos_s_a_gp_sheets_59.csv)):** Upstream MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a`, parent of `ka_v4_w35` & `autofocus3d_v2`) includes **`59` verified legal lower-2/3 GP2027 sheets** (`433.01 cm²` across `PHerc0125 [1, +3,920 vx]`, `PHerc0257 [10, +302 vx]`, `PHerc0800 [2, +4,944 vx, 0 moat]`, `PHerc0813 [7, +5,833 vx]`, `PHerc1203 [3, +1,525 vx]`, `PHerc1218 [36, +56 vx]`; **`0/59`** `ReservedZGuard` violations, `0` overlap with `PHerc1447/1451/0841/0306B/0846A/0846B`), merged directly into `training_disclosure_v10_unified.csv`.
- **Audited `SAFE_FOR_KD` Offline Distillation Teachers (`4` entries in `config/v7_trained_weights_provenance.json["kd_teachers"]`):**
  - `paranke/vesuvius-studio-multiscroll-cpt-20261023 @ 850062aad84a`: `studio_multiscroll_cpt_ema` (`ec1f239a...`) & `studio_softloss_ema` (`96b32628...`)
  - `paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011 @ 0c37f75ad609`: `paranke_thin15_w96` (`4089ad26...`; non-GP `PHerc0814, 0841, 0009B`)
  - `paranke/vesuvius-expanded9-resunet @ c5ee0a187a82`: `expanded9_model` (`4865e113...`; 12 non-GP scroll groups)
  - All 4 teachers are `CC BY-NC 4.0` weights & training data / MIT code, with **`0` GP2027 training pixels** and `0` unseen-3/lockbox overlap.
- **Trained Release Checkpoints & Stage-1 Parents (`16` release/candidate checkpoints + `13` Stage-1/WiSE-FT parents in [`config/v7_trained_weights_provenance.json`](../../config/v7_trained_weights_provenance.json)):** Covers all `6` trained/souped `v11_champ` checkpoints + 3 `w25b` Stage-1 parents (`codjjj/vesuvius2027-peel-first-v11 @ eb4abc77b15a1a050b6fb54a1062251960c259ae`), all `6` trained/souped `v10_champ` checkpoints (`codjjj/vesuvius2027-peel-first-v10 @ d847975af993d1ed7114ea799e7c93987fcaa63d`), and archival `v9`/`v8`/`v7` checkpoints.
- **Disclosed Upstream In-Distribution Scroll & Out-of-Sample Honesty:**
  - Non-eligible `PHerc0841` appears in upstream ink training of `nestor_d1` and the Paranke KD teachers; accordingly, **`PHerc0841` is strictly EXCLUDED from model selection**.
  - **`PHerc1447` and `PHerc1451`** have `0` training shards; the `w25b` runs selected checkpoints by the non-reserved `PHerc1447` validation metric (with `PHerc1451 T053` also evaluated in `val_dir`).
  - **`PHerc0358`, `PHerc0211`, `PHerc1545`, `PHerc0826`, and `PHerc0800_blank`** have `0` training shards and `0` checkpoint-selection use, and were used as **non-reserved development suites for roster and hyperparameter selection**.
  - **Virgin 3-Scroll Blind Lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`):** Spent once on frozen `v10.0-freeze` (Appendix A); never tuned on for `v11.0`. (`PHerc0846A` early unlabeled Wave-3 dev probe at `z=[6400, 6912]` is separated from lockbox `z=[11904, 13568]` by `4,992` voxels = `46.7 mm` in Z.)

---

## 5. Single-Command Reproduction Instructions (`v11.0`)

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

### 5.2 Verified Weight Download (Exact 9 `v11_champ` Files)

```bash
# Download & SHA-256 verify the exact 9 v11_champ checkpoints (3 upstream base + 6 trained/souped)
python scripts/download_weights.py \
    --group v11_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/
```

### 5.3 Whole-Volume or Reserved-ROI Inference (`scripts/infer_volume.py`)

```bash
# Single command runs identically on any scroll (pass --z-roi reserved OR --z-roi full OR --z-range Z0:Z1)
# Uses locked v11.0 preset (`--preset v11_champ`: 5-backbone 3-family spine + high_recall anti-needle peel +
# p2_shares_log60 + Q4_FFT weave align + Voronoi guard + --blend-mode core_gaussian + u8_gamma=1.0 + ±4 slab);
# --compile-models gives 4.757 s/c across 125 crops incl. warmup (~4.33 s/c steady-state).
python scripts/infer_volume.py \
    --preset v11_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --blend-mode core_gaussian --u8-gamma 1.0 --preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4 \
    --compile-models \
    --out outputs/PHerc1447_reserved.zarr
```

- **Multi-GPU Scaling:** Add `--worker <i> --workers <N> --resume` across `N` GPUs for crash-safe, lock-protected, bit-identical Z-sharded OME-Zarr output.
- **Standalone Provenance Audit:** Output `.zarr` records `preferred_slab_offsets`, `blend_mode`, exact CLI config, crop/step dimensions, and SHA-256 weight manifest directly in `.zattrs`.

---

## 6. `v11_champ` Quantitative Validation & Trade-Offs vs Frozen `v10_champ`

> **Slab & Proxy Conventions:** All Slab AUCs below use the standard **`±2` mean evaluation slab** for apples-to-apples comparison across versions; `v11_champ` declares **`±4`** in `.zattrs`. `PHerc0211_2026_cracks` reports **`auc_slab_vs_argus2d`** (agreement with the 2D `argus-v3` model, **not** human ground truth). Per competition rules, **no reserved-region renders, crops, or transcriptions are included in public artifacts.**

| Benchmark Suite (Non-Reserved Dev / Held-Out) | Scope & Selection Disclosure | Primary Metrics (`uint8` `u8_gamma=1.0`, `±2` eval slab) | Submitted `v11_champ` (`9` w, `core_gaussian`) | Matched `g1` (`v10` w on `v11` peel) | Frozen `v10_champ` (`8` w, `gaussian`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`PHerc0358` 2-Vol `9.362 µm`** | Human labels (`0` train / `0` ckpt-sel; dev roster suite) | 2-vol mean `u8` Slab AUC (`2026 / 2025`) · Surf · AP · `FPR@80` | **`0.9284`** (`0.9361 / 0.9207`) · **`0.8747`** · **`0.9080`** · **`2.62%`** | `0.9135` (`0.9244 / 0.9025`) · `0.8621` · `0.8983` · `4.25%` | `2026`: `0.9083` · `0.8258` · `0.8945` · `8.92%` *(`+2.78 pp` `v11` gain)* |
| **`PHerc0211_2026_cracks`** | Agreement vs 2D `argus-v3` (NOT human GT; dev suite) | `auc_slab_vs_argus2d` · `auc_surf_vs_argus2d` · Pearson `r` | **`0.9619`** · **`0.9045`** · **`0.6994`** | `0.9393` · `0.8891` · `0.6833` | `0.9402` |
| **`PHerc0358_2026_folds`** | Dev stress suite | `loc_ratio_shared` · `b56_shared` · `peak_contrast_shared` | `397.5` · `0.0047` · **`0.6745`** | `520.4` · `0.0136` · `0.6584` | **`1,074.3`** · **`0.0029`** |
| **`PHerc1545_2025_tight133um`** | Dev stress suite (`133 µm` tight wrap) | `FWHM_sh` · `adj14_sh` · `b56_sh` | `46.2 µm` · `0.0489` · `0.0342` | `46.5 µm` · `0.0491` · `0.0316` | **`42.7 µm`** · **`0.0238`** · **`0.0212`** |
| **`PHerc0826_2025_grazing`** | Dev stress suite | `steep_fold p99` · `extreme_grazing p99` · `all p99` | `0.1765` · `0.3255` · `0.2824` | `0.1922` · `0.3059` · `0.2706` | **`0.1490`** · **`0.2235`** · **`0.2039`** |
| **Honest Unseen-3 Mean (`U3_ms`)** | `1447_26 / 1447_25 / 1451` (`0` train; `1447` used for ckpt sel) | `U3_ms` · `U3_surf` · `AP3` · `FPR@80` · `0800_blank p99` | `0.81846` · `0.77503` · `0.77543` · `38.07%` · `0.01530` | **`0.82179`** · **`0.77544`** · **`0.78034`** · **`35.18%`** · `0.01687` | `0.81263` · `0.76087` · `0.77041` · **`0.01093`** |
| **End-to-End `512³ |u1` CLI (`--preset v11_champ --compile-models`, `±4` OME-Zarr PASS)** | `125` stride-128 crops (`PHerc1447 w058/w060`) | **Pooled** `u8` Slab AUC / `d=0` Surf / AP / `FPR@80` *(mean-of-seg)* · FWHM · `seam_max_ratio` · speed | `0.8561` / `0.8490` / `0.8276` / `21.82%` *(mean-of-seg: `0.8589 / 0.8534 / 0.8330 / 22.35%`; `w060: 0.9176 / surf 0.9167 / FWHM 35.2 µm / loc 409.0`)* · `36.7 µm` · **`1.0118`** · `4.757 s/c` | — | **`0.8624`** / — / **`0.8297`** / **`20.46%`** · **`35.2 µm`** · **`3.956 s/c`** *(eager: `0.8609 / 0.8290 / 20.58%` [`mean-of-seg 0.8648`] / `35.3 µm` / `4.329 s/c`)* |

**Known Trade-Offs vs Frozen `v10.0`:** While `v11.0` improves `PHerc0358` `2026` human AUC by `+2.78 pp` (`3.7×` lower `FPR@80`), `PHerc0211` `argus-v3` agreement by `+2.17 pp`, and `Unseen-3` `d=0` surface by `+1.42 pp`, it trades off `-0.63 pp` on `512³ |u1` (`0.8561` vs `0.8624`), `+0.80 s/crop` (`4.757` vs `3.956 s/c` compiled), higher `PHerc1545` `adj14_sh` (`0.0489` vs `0.0238`, shared with `g1`'s `0.0491` and therefore driven by the `v11` peel/writeback rather than the `w25b` readers), higher `PHerc0358_folds b56` (`0.0047` vs `0.0029`, though `2.9×` lower than `g1`), higher `PHerc0826` grazing `p99` (`0.3255` vs `0.2235`), and higher `PHerc0800_blank p99` (`0.01530` vs `0.01093`).

---

## Appendix A. Frozen `v10.0` Baseline & Historical One-Shot Virgin 3-Scroll Blind Lockbox Record

Frozen **`v10.0`** (`--preset v10_champ`, `--group v10_required`, `8` weights, `--blend-mode gaussian`, `--preferred-slab-offsets=-2,-1,0,1,2`, preserved immutably at `codjjj/vesuvius2027-peel-first-v10 @ d847975af993d1ed7114ea799e7c93987fcaa63d`) completed our one-shot virgin 3-scroll blind lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`, `64` crops/scroll, `0` upstream/train ink; `0846A` early unlabeled probe disjoint by `46.7 mm` Z):
- **`v10_champ` (`v10.0-freeze @ 6e780e3`, linear `uint8` `u8_gamma=1.0`, `gaussian`):** **3-Scroll Mean `u8` Slab AUC `0.7748` / AP `0.5310` / `FPR@80 46.8%` / FWHM `39.9 µm` / `6.22 s/c`** (`0306B`: `0.7243 / AP 0.4163 / 31.6 µm`; `0846A`: **`0.6905 / AP 0.3695`** `#1`; `0846B`: **`0.9096 / AP 0.8071 / F80 8.37%`** `#1`; `f32` diagnostic mean `0.7732 / AP 0.5336`), beating `ext_rectoink16` (`u8` `0.7422 / AP 0.5013 / F80 70.4% / 34.3 µm / 15.22 s/c`, `f32` `0.7903`), `ext_gbm_v2p8` (`u8` `0.7180 / AP 0.3480 / 86.0 µm / 27.88 s/c`), and `lift_argus_v3` (`u8` `0.7793 / AP 0.4475 / 134.7 µm`, thick bleed `b8=+0.2646`).
- Because the 3-scroll lockbox was spent once on `v10.0-freeze`, it is strictly quarantined from tuning in `v11.0`.
