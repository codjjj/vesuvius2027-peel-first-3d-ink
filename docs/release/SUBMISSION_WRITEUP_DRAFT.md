# Vesuvius Challenge 2027 — `$150,000` 3D Ink Detection Prize Method Write-Up (`v12.0`)

- **Competition:** Vesuvius Challenge 2027 — 3D Ink Detection Prize (`$150,000`, deadline `2027-01-10 23:59 PT`)
- **Primary Submitted System:** **Peel-First 3D (`v12.0` / `v12_champ` = `v12j_elite5_r2s50_b27_r2sw`)** — canonical roster [`config/v12_champ_roster.json`](../../config/v12_champ_roster.json) (`9` weights: `3` upstream base + `2` shared `v10` geometry/polarity + `4` new clean-teacher Round-2 readers, **ZERO `223M` Studio at inference**; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v12` @ `bab941bb548cad518b3509626f87c32e8bca7dd4`; Stage-2 incremental corpus live at `https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets` @ `0ab28d5be95bedf1d876451593fb9c9e8b0f3e4c`; model card [`HF_MODEL_CARD_v12.md`](HF_MODEL_CARD_v12.md); dataset card [`HF_DATASET_CARD_v12_stage2.md`](HF_DATASET_CARD_v12_stage2.md))
- **Archival Baselines Preserved Immutably:**
  - **`v11.0` (`v11_champ`):** [`config/v11_champ_roster.json`](../../config/v11_champ_roster.json) (`9` weights, `0` new datasets; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v11` @ `eb4abc77b15a1a050b6fb54a1062251960c259ae`; [`HF_MODEL_CARD_v11.md`](HF_MODEL_CARD_v11.md))
  - **Frozen `v10.0` (`v10_champ`, Appendix A):** [`config/v10_champ_roster.json`](../../config/v10_champ_roster.json) (`8` weights; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v10` @ `d847975af993d1ed7114ea799e7c93987fcaa63d`; base `66.85 GB` dataset live at `https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets` @ `c6cccf379b8b4c09d976101bdbb81d8f0d08526e`)
- **Licenses:** **MIT** (inference, geometry, evaluation & training code — [`LICENSE`](../../LICENSE)) / **`CC BY-NC 4.0`** (trained weights & curated `v10_master_legal` `66.85 GB` + `v12` Stage-2 `3.69 GB` datasets, with `w33_stage2_1451_mit_full.tar` & `pherc1545_garden_variety` MIT — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md))
- **Preferred Thin-Slab Thickness for Organizer Rendering:** **`±4` voxels centered on the recto surface** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`, `9` slices ≈ `77.8–84.3 µm` at `8.64–9.36 µm`), recorded automatically in the output OME-Zarr `.zattrs`. *(Frozen `v10_champ` uses `--preferred-slab-offsets=-2,-1,0,1,2`.)* Across `v12_champ` (which removes AutoFocus read-warp and stays sharp at `FWHM = 38.1–41.1 µm`), `±4` captures undulating sheet ink cleanly without far-sheet bleed (`PHerc1447` `512³ |u1` `bleed_far8 = -0.0038`).

---

## 1. Method Overview (`Peel-First 3D v12.0` / `--preset v12_champ`)

Conventional 2D ink detectors require a pre-existing global mesh (`tifxyz`), whereas purely naive 3D voxel classifiers struggle to isolate faint carbon-ink strokes on a single undulating papyrus sheet without bleeding across adjacent windings spaced `130–200 µm` apart. **Peel-First 3D `v12.0`** bridges both paradigms strictly inside each standalone `<= 2.5 mm` 3D CT crop using **9 total weight files** (`3` upstream base + `2` shared `v10` geometry/polarity + `4` new clean-teacher Round-2 readers — **zero `223M` Studio bloat at inference**):

1. **Single-Crop 4-View Mixed-Contrast `SurfaceM7-vctomo` + `AtlasMiniH` Wide-Chart Foliation (`chart_width=256`, Zero Global Mesh Dependency):**
   - Inside each `<= 2.5 mm` cubic CT crop (`256³` voxels at `8.640–9.362 µm`, auto-scaled down on coarser scans), two complementary, strictly compliant local geometry networks run in a single shared pass (`m7_slab="auto"` and `atlas_batch_size="auto"` are strictly VRAM-only chunking/batching controls whose mathematical outputs are invariant across GPUs; `aux_fast=True`, `aux_dropout_core_only=True`, `aux_dropout_min_frac=0.08`, `aux_dropout_min_px=150`):
     - **`m7_vctomo_wiseft_w50.safetensors`** (`50/50` WiSE-FT soup of official Apache-2.0 `scrollprize/surface_m7_nnunet` `fold_0` + `best_m7_vctomo`, trained on `597` strictly non-reserved `192³` `20261223` multi-sheet cubes with a frozen stock-M7 KL anchor, 6-connected thin-crest erosion, and 50/50 balanced sandwiched-gap BCE), upgraded in `v12.0` with **4-view mixed-contrast M7 TTA** (`m7_tta_views=4`, `m7_contrast_mode="mix_2r2q_w65_35"`) to recover low-contrast wraps cleanly.
     - MIT **`Qualzz20/atlas-mini-h-3d-ink-prize`** (built on the explicitly exempt official DINOvol `g256_compassrope_qknorm_step_781000` backbone, loaded via our standalone MIT/Apache-2.0 vendored [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) with **zero** external `dinovol_2` install required and `0.000e+00` numerical parity in fp32 & bf16) sharpens sheet ridges and local surface normals, with targeted dropout rescue (`dropout_aux_amp=0.8`, `anchor_pool_k=5`, `anchor_close_scale=0.65`, `aux_peak_radius=5`) where `M7` drops out across cracks.
   - High-recall confidence-gated mean-shift foliation (`peel_mode="high_recall"`, `--gate-meanshift`, `--adaptive-dual-frame`, wide **`chart_width=256`**), 3-guard harmonic hole bridging (`bridge_interior_holes=True`), anti-needle tangent clamping (`extrap_clamp_vx=3.5`), and trust-weighted height smoothing (`height_smooth_passes=1`) peel local physical single-sheet charts strictly within the crop without consulting any external segmentation.

2. **Solved AutoFocus Read-Warp Paradox (`f9` Zero-AF Read-Warp + Polarity-Only `write_focus_ckpt` + Chiral Focal Scout) & Native `Q4_FFT` Weave Alignment:**
   - Diagnostic ablation revealed that applying `AutoFocus3D` read-warping (`focus_ckpt`) introduced systematic depth drift on unseen wraps. **`v12_champ`** sets **`focus_ckpt=null`** (zero AF read-warp) and routes **`autofocus3d_v2.pt`** strictly to **`write_focus_ckpt`** with **`af_write_scale=0.0`** — retaining full grazing-sheet polarity rescue (`grazing_polarity_cos_thr=0.25`) and automatic **No-Umbilicus Polarity Safety Fallback** whenever `outward_zyx is None`, without distorting read-plane focus!
   - A zero-training 3-offset **`dual_kn_chiral` Focal-Stack Scout** (`-2.5, 0, +2.5` vx, `snap_scale=0.35`, `apply_pitch_phase=True`) locks onto undulating or cracked recto sheets using cross-family chiral evidence while rejecting verso ghosting.
   - **Native `Q4_FFT` Weave Alignment** (`q4_weave_align=True`, `>= 8.0°`, bicubic interpolation, `conf_thr=0.15`, `pad_px=16`) canonicalizes rotated papyrus fiber orientations in-plane before scoring.

3. **Zero-Studio 5-Backbone Heterogeneous 3-Family Clean-Teacher Round-2 Consensus (`Nestor × Koine × Swin3D`):**
   - Each focused local sheet is scored symmetrically on both forward (verso→recto) and reversed (recto→verso) depth orientations (`rev_flip_x=False`, `--rot-tta 2` with `rot_tta_override=1` on Koine and `rot_tta_override=2` on Swin3D) across three independent architecture families trained with PU-safe Stage-2 legal multi-scroll supervision (`--pu-safe-loss`, `--kd-on-ignore`) and **clean-teacher untethered Round-2 distillation** (while early Stage-2 parents `w33h/w36c/w37e/w37h` distilled from the 4 audited Paranke teachers, Round-2 runs `w38d/w38g/w38i` and runtime inference exclude `223M` Studio models directly):
     - **Family 1 (`Nestor` ResNet3D-50 FPN — Dual-Channel + 1-Channel MAD):** `d1_2ch_r2_s50.safetensors` (`w=0.28`, `d=0.0`, `ls=0.55`, 2-ch `dual_mad_raw200`, Round-2 clean-teacher self-distilled WiSE-FT soup) + `d1_1ch_w33h50_w38gbest50.safetensors` (`w=0.26`, `d=-1.0`, `fast_mad`, `#1` human-mesh solo reader clean-teacher WiSE-FT soup)
     - **Family 2 (`Koine` 6-stage 3D-stem 2D U-Net Witness Pair):** `w36c_koine_1ch_mapped_s35.safetensors` (`w=0.12`, `d=+1.0`, `fast_mad`, `rot_tta_override=1`, `use_witness=True`, `65/35` WiSE-FT of MIT `kalamos_s_a` + `M7`-warped Koine 1-ch) + untouched MIT `rectina_m4.safetensors` (`evilaliv3/rectina`, `w=0.16`, `d=+1.0`, `fast_mad`, `rot_tta_override=1`, `use_witness=True`)
     - **Family 3 (`Swin3D` 2-ch 3D-stem 2D U-Net):** `swin_r2_s50.safetensors` (`w=0.18`, `d=0.0`, 2-ch `dual_mad_raw200`, `rot_tta_override=2`, Round-2 clean-teacher WiSE-FT soup, **`+5.05 pp`** human-mesh solo jump over `v11_swin`: `0.7617 -> 0.8122`)

4. **Linear-`uint8` Cliff-Free Photometry (`chiral_nopf_b27_log60`), Voronoi Separation Guard, Seam-Free `core_gaussian` Blending & `--compile-models`:**
   - Geometric mean across all 3 architecture families (`geom_prob_floor=0.02`) + symmetric forward/reverse chirality (`chiral_agree_mode="soft_3fam"`, `use_witness_claims=True`) feeds **`chiral_nopf_b27_log60`** pre-band photometry (upgrading `v10`/`v11`'s `p2_shares_log60`) strictly on the 2D sheet ink map **before** 3D normal-profile splatting — eliminating the linear `uint8` quantization cliff on faint scrolls (`PHerc0306B FPR@80: 100% -> 49.4%`) without inflating blank-scroll false positives (`PHerc0800_blank >0.50 = 0.108%`).
   - Co-inked rival-sheet ownership competition (`rival_margin=1.5`; `v11` used `--pf-rival-margin 0.65`), cross-sheet Voronoi separation guard (`voronoi_margin_vx=0.5`, `voronoi_ramp_vx=0.75`, `sep 2.5–3.5 vx`), thin-slab writeback (`--zero-vx 2.6`, `--fixed-height-shift 0.0`, `--aux-amp 0.49`), seam-free `--blend-mode core_gaussian` (`sigma = 48 vx`, `core_margin = 32`, `seam_max_ratio = 1.0178`, Exception 2), pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr quantization (verified end-to-end with `--preset v12_champ` at exact `±4` slab metadata and `n_weights_manifest = 9`), and optional `--compile-models` selective Inductor acceleration (**`5.854 s/crop`** across 125 crops incl. cold compile warmup vs `19.5–31.3 s/c` for `223M` Studio ensembles).

---

## 2. Hard Competition Rule Compliance

| Rule Requirement (`docs/open_prizes_20261226.txt`) | Programmatic Enforcement & Verification |
| :--- | :--- |
| **Single 3D Crop `<= 2.5 mm` per side** | `scripts/infer_volume.py` enforces `crop * voxel_um <= 2500.0 µm` fail-closed via `resolve_compliant_crop_step()` & `_assert_compliant_inference_args()`: `256³` at `8.640–9.362 µm` (`2.212–2.397 mm`), auto-shrinking to `224³` at `10.0 µm` (`2.240 mm`) or `192³` at `12.0 µm` (`2.304 mm`). Zero global segmentation or mesh input. |
| **Allowed Exceptions Only** | Exception 1: optional `--umbilicus` file (with automatic No-Umbilicus Polarity Safety Fallback when omitted). Exception 2: `--blend-mode core_gaussian` (`sigma=48 vx`, `core_margin=32`) simple overlap blending across adjacent crops. |
| **Single Fixed Model & Settings Across All Scrolls** | One fixed model (`--preset v12_champ`, synced bit-for-bit with `config/v12_champ_roster.json`), deterministic `--seed 42`, and identical hyperparameters across all 13 evaluation scrolls (`113 keV` & `116 keV`, `2025* nabu` & `20261223* vctomo`). Zero per-scroll fine-tuning or per-scroll parameter switching. |
| **Pure Linear `uint8` Output & Preferred Slab** | Linear `u8_gamma=1.0` OME-Zarr v0.4 export (no post-blend nonlinear gamma); preferred rendering slab **`±4` voxels** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`) written directly to `.zattrs` *(frozen `v10_champ` uses `--preferred-slab-offsets=-2,-1,0,1,2`)*. |
| **Zero Reserved-Region Overlap** | Fail-closed [`src/vesuvius3d/reserved_guard.py`](../../src/vesuvius3d/reserved_guard.py) blocks the highest-z third of all 13 eligible Grand Prize scrolls across original `2025*`, `20261223* vctomo` (exact HARMOS v2 physical Z mapping), and every alternate/high-res scan in [`configs/eligible_scrolls.json`](../../configs/eligible_scrolls.json). For `20261223*` `vctomo` scans, `configs/eligible_scrolls.json` enforces a conservative **`-64` voxel (`~0.55–0.60 mm`) safety margin** below `floor(min(z_mapped))` so training stays well below the physical boundary while `--z-roi reserved` inference starts `64` voxels early to guarantee complete coverage across non-rigid warp variations. |

---

## 3. False-Positive Mitigation & Anti-Hallucination Design

1. **Symmetric Forward/Reverse Chirality Veto:** Genuine carbon ink on the papyrus recto produces an asymmetric CT signature along the verso→recto normal, whereas cracks, mineral inclusions, salt crystals, and sheet delamination fire symmetrically in both depth directions. Every sheet is scored in both orientations (`rev_flip_x=False`) so chiral-symmetric artifacts are explicitly vetoed.
2. **Clean-Teacher Round-2 Distillation + 3-Family Geometric Consensus + `chiral_nopf_b27_log60`:** Removing `223M` `studio_multiscroll_cpt` directly from Round-2 distillation (`w38d/g/i`) and runtime inference eliminated its `8.64 µm` background haze (`bg95 = 0.64–0.70` on `w058`), while 3-family geometric fusion (`Nestor × Koine × Swin3D`, `geom_prob_floor=0.02`, `chiral_agree_mode="soft_3fam"`) and `chiral_nopf_b27_log60` photometry keep confirmed-blank `PHerc0800_blank` at **`p99 = 0.02345` / `>0.50 = 0.108%`** (`v11`: `0.01530`; `v10`: `0.01093`) while lifting 3-scroll `0`-train dev AUC by **`+3.70 pp`** (`0.7640 -> 0.8010 u8`) and dense stitched `512³ |u1` **`0`-train `w058`** by **`+2.22 pp`** (`0.8002 -> 0.8224`, `FPR@80 32.78% -> 27.24%`).
3. **Explicit Hard-Negative (`CLASS_AIR_CRACK`), PU-Safe Loss & Legal Lower-2/3 Blank Training:** Training shards include explicit chiral-symmetric crack/void hard negatives, **`--pu-safe-loss`** on Stage-2 ink-only PU shards (preventing positive-only prior inflation), and **`432` legal lower-2/3 blank shards** (`282` confirmed-blank `PHerc0800` lower-2/3 shards [`159` in `train_v3p1_master_legal.tar` + `123` in `w18_legal_blank_vctomo.tar`, `0` moat hits] plus `150` `PHerc0268` traced lower-2/3 tiles without visible labeled ink, independently screened with 4 teachers + `nestor_d1`, not a universal guarantee that the scroll has zero ink elsewhere).
4. **Anchored Multi-Sheet Gap Separation & Strict Single-Sheet Ownership:** `m7_vctomo_wiseft_w50` with 4-view mixed-contrast TTA preserves crisp `y=0` inter-sheet air gaps on `20261223*` scans, while rival-sheet logit competition, cross-sheet Voronoi separation guarding, and linear `u8_gamma=1.0` thin-slab writeback maintain sharp localization (**`FWHM = 41.1 µm`** pooled / **`bleed_far8 = -0.0038`** on `512³ |u1`, **`38.1 µm`** on `PHerc0358`, standalone `FWHM = 47.9 µm / adj14 = 0.0484` on tight-wrap `133 µm` `PHerc1545`).

---

## 4. Complete Training Data & Weight Provenance Disclosure (`0` Reserved Violations)

All training regions, upstream legal GP coordinates, KD teachers, and checkpoints have been programmatically audited with [`scripts/audit_submission_compliance.py`](../../scripts/audit_submission_compliance.py) (`--strict-release --require-disclosure --allow-legal-gp-stage2-scrolls --unified-disclosure-csv training_disclosure_v12_unified.csv` -> **`PASSED=True`**, **`23,619` unified rows** [superseding `v10`/`v11`'s `21,773`-row disclosure], **`0` reserved violations**, **`0` Lockbox / `PHerc0800` moat / `v12` run-exclusion leaks**, **`0` forbidden weight hits**, **`weights_checked=40`** [`20` base + `20` trained/souped], **`parents_checked=27`**, **`kd_teachers_checked=4`**).

### 4.1 Immutable `v10_master_legal` (`66.85 GB`) + `v12` Stage-2 (`3.69 GB`) Training Corpus (`CC BY-NC 4.0` / MIT)

Full per-shard and per-cube volume IDs and exact level-0 `[z0, z1, y0, y1, x0, x1]` coordinates are unified in **`training_disclosure_v12_unified.csv`** (`23,619` verified rows = `15,661` `v10` ink/blank + `7,302` `v12` `run_disclosure` runtime cross-check rows + `597` `surface_m7` cubes + `59` upstream `kalamos_s_a` legal lower-2/3 GP sheets; exact Stage-2 archive counts verified against `build_report.json`; see [`HF_DATASET_CARD_v12_stage2.md`](HF_DATASET_CARD_v12_stage2.md) & [`HF_DATASET_CARD_v10_master_legal.md`](HF_DATASET_CARD_v10_master_legal.md)):

| Immutable `.tar` Archive | Bundle | Size | Items | Eligible GP Lower-2/3 | Non-GP Scrolls | Reserved Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train_v3p1_master_legal.tar` | `v10` (`CC BY-NC 4.0`) | `21.66 GB` | `4,544` shards | `159` (`PHerc0800` blank) | `4,385` | **`0`** |
| `train_v4_vincentl065.tar` | `v10` (`CC BY-NC 4.0`) | `33.23 GB` | `7,229` shards | `0` | `7,229` | **`0`** |
| `train_v4_gp_lower23_consensus_v2.tar` | `v10` (`CC BY-NC 4.0`) | `1.96 GB` | `2,161` shards | `671` (`8` GP scrolls, `margin_z=512`) | `1,490` | **`0`** |
| `train_v4_vctomo_0139_0814.tar` | `v10` (`CC BY-NC 4.0`) | `4.21 GB` | `815` shards | `0` | `815` | **`0`** |
| `w18_dreamskid_vctomo_subpix_v2_prize3d.tar` *(`Dreamskid/herculabels`, `CC BY-NC 4.0`, 100% `prize_3d==True`)* | `v10` (`CC BY-NC 4.0`) | `1.34 GB` | `639` shards | `0` | `639` | **`0`** |
| `w18_legal_blank_vctomo.tar` | `v10` (`CC BY-NC 4.0`) | `0.57 GB` | `273` shards | `273` (`PHerc0268 [150]`, `PHerc0800 [123]`) | `0` | **`0`** |
| `m7_multisheet_vctomo_v1.tar` *(`ROSSAAT` + `ATLAS-15k` `192³` cubes)* | `v10` (`CC BY-NC 4.0`) | `3.87 GB` | `597` cubes | `273` (`7` GP scrolls, `margin_z=256`, raw eff `>= +391 vx`) | `324` | **`0`** |
| `w33_stage2_1451_mit_full.tar` | `v12` (**MIT**) | `0.62 GB` | `296` shards | `0` | `296` (`PHerc1451`) | **`0`** |
| `w33_stage2_gp_dense_1447_0358.tar` | `v12` (`CC BY-NC 4.0`) | `1.28 GB` | `610` shards | `610`: `PHerc1447 w060` (`204`, trained, `+1,760 vx`) + `w058` (`220`, excluded, `+1,371 vx`) + `PHerc0358 H87/H91` (`186`, excluded, `+5 vx`) | `0` | **`0`** |
| `w33_stage2_gp_inkonly_5scrolls.tar` | `v12` (`CC BY-NC 4.0` `802` / **MIT** `47`) | `1.79 GB` | `849` shards | `849` PU: trained `0211` (`382`, `+3,358 vx`), `1218` (`102`, `+3,131 vx`), `1545` (`47` MIT, `+5,997 vx`); excluded `1447 forrest_unwrap` (`286`, `+1,532 vx`) & `0358 siteB_X5c` (`32`, `+13 vx`) | `0` | **`0`** |
| **Total (`v10` `66.85 GB` + `v12` Stage-2 `3.69 GB`)** | — | **`70.55 GB`** | **`18,013` items** | **`2,835` legal lower-2/3 items** *(incl. `724` excluded in `v12` runs)* | **`15,178`** | **`0`** |

- **Exact `v12` Run Exclusions (`7,302` Training Shards per Run):** All 10 `v12` runs trained on `6,271` `v10` base shards + `1,031` Stage-2 shards (`296` `PHerc1451` + `204` `PHerc1447 w060` + `382` `PHerc0211` + `102` `PHerc1218` + `47` `PHerc1545`), applying `exclude_shard_patterns = ['*PHerc0358*', '*w33_0358_*', '*w33_1447_w058_*', '*w33_1447_unw_*']` to exclude all `724` `PHerc0358`, `PHerc1447 w058`, and `forrest_pherc1447_unwrap` shards.
- **Zero-Training Scrolls Across the Entire `v10/v11/v12` Lineage (`0` rows in `training_disclosure_v12_unified.csv`):** `PHerc0826`, `PHerc0800` blank-eval moat (`[11500, 14000)`), and all 3 multi-scroll suite scrolls (**`PHerc0306B`**, **`PHerc0846A`**, **`PHerc0846B`**). *(Surface-only upstream disclosure: whitelisted MIT `Qualzz20/ATLAS-15k@fabd0c5`, used strictly for surface-geometry head `AtlasMiniH` with **zero ink labels**, contains non-reserved surface patches on these scrolls.)*
- **Zero-Training Splits Across All `10` `v12` Stage-2 Training Runs (`0` `v12` `run_disclosure` rows):** **`PHerc1447 w058`**, **`forrest_pherc1447_unwrap`**, and **`PHerc0358`** (legacy `v10` `v4_master_legal` had `74` legal lower-2/3 `PHerc0358` consensus rows at `margin >= +2,304 vx`).

### 4.2 Full Weight Lineage, Upstream Legal GP Sheets & KD Teacher Disclosure (`0` Unaudited Nodes)

Every upstream checkpoint, offline KD teacher, Stage-1/Stage-2 parent, and final trained release checkpoint is pinned by exact 64-hex SHA-256 and `grand_prize_reserved_overlap: false`:
- **Upstream Base Weights (`20` audited entries in [`config/weights_provenance.json`](../../config/weights_provenance.json)):** Official Apache-2.0 `scrollprize/surface_m7_nnunet` (`fold_0`), explicitly exempt official DINOvol (`scrollprize/g256_compassrope_qknorm_step_781000`), MIT `Qualzz20/atlas-mini-h-3d-ink-prize` (`ATLAS-15k@fabd0c5`, `3DINK_PRIZE_ALLOWED=true`, surface-only), MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a/b` only; `kalamos_l` strictly excluded), MIT `evilaliv3/rectina` (`rectina_m4`, `8` non-GP scrolls), MIT `ille255/vesuvius-swin3d-ink-9um`, and `CC BY-NC 4.0` `nestorvfx/Five-Ink-Detection-Models-plus-Extras` (`nestor_{a,d,d1}`).
- **Upstream `kalamos_s_a` Legal Lower-2/3 GP Coordinate Disclosure ([`config/upstream_kalamos_s_a_gp_sheets_59.csv`](../../config/upstream_kalamos_s_a_gp_sheets_59.csv)):** Upstream MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a`, parent of `w36c_koine_1ch_mapped_s35`, `ka_v4_w35`, & `autofocus3d_v2`) includes **`59` verified legal lower-2/3 GP2027 sheets** (`433.01 cm²` across `PHerc0125 [1, +3,920 vx]`, `PHerc0257 [10, +302 vx]`, `PHerc0800 [2, +4,944 vx, 0 moat]`, `PHerc0813 [7, +5,833 vx]`, `PHerc1203 [3, +1,525 vx]`, `PHerc1218 [36, +56 vx]`; **`0/59`** `ReservedZGuard` violations, `0` overlap with `PHerc1447/1451/0841/0306B/0846A/0846B`), merged directly into `training_disclosure_v12_unified.csv`.
- **Audited `SAFE_FOR_KD` Offline Distillation Teachers (`4` entries in `config/v7_trained_weights_provenance.json["kd_teachers"]`):**
  - `paranke/vesuvius-studio-multiscroll-cpt-20261023 @ 850062aad84a`: `studio_multiscroll_cpt_ema` (`ec1f239a...`) & `studio_softloss_ema` (`96b32628...`)
  - `paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011 @ 0c37f75ad609`: `paranke_thin15_w96` (`4089ad26...`; non-GP `PHerc0814, 0841, 0009B`)
  - `paranke/vesuvius-expanded9-resunet @ c5ee0a187a82`: `expanded9_model` (`4865e113...`; 12 non-GP scroll groups)
  - All 4 teachers are `CC BY-NC 4.0` weights & training data / MIT code, with **`0` GP2027 training pixels** and `0` Lockbox overlap. They were used in `v10`/`v11` AND in early `v12` Stage-2 parents (`w33h_d1_{1,2}ch_pusafe_final`, `w36c_koine_1ch_m7warp_final` [35% of runtime `w36c_koine_1ch_mapped_s35`], `w37e_swin_2ch_pusafe_final`, and `studio_*` in `w37h_swin_2ch_untethered_final`); Round-2 runs (`w38d`, `w38g`, `w38i`) and runtime inference exclude `223M` Studio models directly.
- **Trained Release Checkpoints & Lineage Parents (`20` release checkpoints + `27` Stage-1/Stage-2 parents in [`config/v7_trained_weights_provenance.json`](../../config/v7_trained_weights_provenance.json)):** Covers all `4` new `v12_champ` runtime backbones + `14` exact Stage-2 lineage parents (`codjjj/vesuvius2027-peel-first-v12 @ bab941bb548cad518b3509626f87c32e8bca7dd4`), all `v11_champ` checkpoints + 3 `w25b` Stage-1 parents (`codjjj/vesuvius2027-peel-first-v11 @ eb4abc77b15a1a050b6fb54a1062251960c259ae`), and all `v10_champ` checkpoints (`codjjj/vesuvius2027-peel-first-v10 @ d847975af993d1ed7114ea799e7c93987fcaa63d`).
- **Strict Out-of-Sample & Model-Selection Honesty:**
  - Non-eligible `PHerc0841` appears in upstream ink training of `nestor_d1` and the Paranke KD teachers; accordingly, **`PHerc0841` is strictly EXCLUDED from model selection**.
  - **3-Scroll `0`-Train Multi-Scroll Suite (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`):** Has **`0` training shards** across `v10/v11/v12`. Because it was spent once on frozen `v10.0-freeze` (Appendix A) and subsequently evaluated during `v12` roster development, we explicitly label it a **`0`-train development/selection suite** for `v12.0` (not a fresh blind lockbox). (`PHerc0846A` early unlabeled Wave-3 dev probe at `z=[6400, 6912]` is separated from `z=[11904, 13568]` by `4,992` voxels = `46.7 mm` in Z.)
  - **`PHerc1447` (`0`-Train `w058` vs Stage-2 Trained `w060`):** `v12` Stage-2 training includes legal lower-2/3 `PHerc1447 w060` (`204` rows, `+1,760 vx` below reserved third), while **`PHerc1447 w058` (`2026` & `2025`) has `0` training shards** (evaluated during teacher/roster selection, always reported separately from `w060`).
  - **`PHerc0358`:** All `10` `v12` Stage-2 runs had `0` `PHerc0358` training shards (used for Stage-2 validation/selection).

---

## 5. Single-Command Reproduction Instructions (`v12.0`)

### 5.1 Environment Setup & Full Disclosure Audit (Python `>= 3.12` + `zarr>=3.0`, Zero External `dinovol_2` Install)

```bash
# Python >= 3.12 (required by vc-delta3d>=0.1.0 for Zarr v3 20261223*.vcd3d.zarr volumes),
# zarr>=3.0, PyTorch >= 2.3 with CUDA GPU (24+ GB VRAM recommended)
pip install -r requirements-infer.txt

# Verify weight provenance, KD teachers & zero reserved-region overlap across all 23,619 unified rows
# (download training_disclosure_v12_unified.csv from codjjj/vesuvius2027-peel-first-v12-datasets)
python scripts/audit_submission_compliance.py \
    --strict-release --require-disclosure --allow-legal-gp-stage2-scrolls \
    --unified-disclosure-csv training_disclosure_v12_unified.csv
```

### 5.2 Verified Weight Download (Exact 9 `v12_champ` Files)

```bash
# Download & SHA-256 verify the exact 9 v12_champ checkpoints (3 upstream base + 2 shared v10 + 4 v12 readers)
python scripts/download_weights.py \
    --group v12_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/
```

### 5.3 Whole-Volume or Reserved-ROI Inference (`scripts/infer_volume.py`)

```bash
# Single command runs identically on any scroll (pass --z-roi reserved OR --z-roi full OR --z-range Z0:Z1)
# Uses locked v12.0 preset (`--preset v12_champ`: zero-Studio 5-backbone 3-family Round-2 spine +
# 4-view mixed-contrast M7 TTA + chart_width=256 high_recall anti-needle peel + zero-AF read-warp
# polarity-only write_focus_ckpt + chiral_nopf_b27_log60 + Q4_FFT weave align + Voronoi guard +
# --blend-mode core_gaussian + u8_gamma=1.0 + ±4 slab);
# --compile-models gives 5.854 s/crop across 125 crops incl. cold compile warmup.
python scripts/infer_volume.py \
    --preset v12_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --compile-models \
    --out outputs/PHerc1447_reserved.zarr
```

- **Multi-GPU Scaling:** Add `--worker <i> --workers <N> --resume` across `N` GPUs for crash-safe, lock-protected, bit-identical Z-sharded OME-Zarr output.
- **Standalone Provenance Audit:** Output `.zarr` records `preferred_slab_offsets`, `blend_mode`, exact CLI config, crop/step dimensions, and SHA-256 weight manifest directly in `.zattrs`.

---

## 6. `v12_champ` Quantitative Validation & Trade-Offs vs Archival `v11_champ` & Frozen `v10_champ`

> **Slab & Scope Conventions:** All Slab AUCs below use the standard **`±2` mean evaluation slab** for apples-to-apples comparison across versions; `v12_champ` & `v11_champ` declare **`±4`** in `.zattrs` (`v10_champ` declares `±2`). Because `PHerc1451` (`296` shards) and `PHerc0211` (`382` shards) entered Stage-2 training in `v12`, they are omitted from held-out `v12` tables; `PHerc0826` (`0` train) was not re-benchmarked in `v12` (`v11`/`v10` grazing stress results remain archived). Per competition rules, **no reserved-region renders, crops, or transcriptions are included in public artifacts.**

| Benchmark Suite | Scope & Selection Disclosure | Primary Metrics (`uint8` `u8_gamma=1.0`, `±2` eval slab) | **Submitted `v12_champ`** (`9` w, zero-Studio) | Archival `v11_champ` (`9` w, `core_gaussian`) | Frozen `v10_champ` (`8` w, `gaussian`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **3-Scroll `0`-Train Multi-Scroll Suite (`0306B / 0846A / 0846B`)** | `0` train shards across `v10/v11/v12` (dev/selection suite for `v12`; blind one-shot at `v10`) | 3-scroll mean `u8` (`0306B / 0846A / 0846B`) · `f32` · AP · FWHM | **`0.8010`** (`0.7469 / 0.7094 / 0.9467`) · **`0.8003`** · **`0.5524`** · `40.9 µm` | `0.7640` *(`+3.70 pp` `v12` gain!)* | `0.7748` (`0.7243 / 0.6905 / 0.9096`) · `0.7732` · `0.5310` · `39.9 µm` |
| **Whole-Volume `512³ |u1` CLI (`--compile-models`, `125` crops, `±4` OME-Zarr PASS)** | **`0`-train `w058`** (`19,069` pts) + `w060` (`16,434` pts; Stage-2 trained in `v12`) | **`0`-Train `w058`** Slab / `d=0` Surf / `FPR@80` · `w060` · **Pooled** (`w058+w060`) Slab / `d=0` Surf / AP / `FPR@80` *(ms)* · `seam_max_ratio` · speed | **`w058: 0.8224 / 0.8147 / 27.24%`** *(`+2.22 pp` vs `v11`!)* · `w060: 0.9344` · Pooled `0.8751 / 0.8685 / 0.8422 / 16.75%` *(ms `0.8784`)* · `1.0178` · **`5.854 s/c`** | `w058: 0.8002 / 0.7901 / 32.78%` · `w060: 0.9176` · Pooled `0.8561 / 0.8490 / 0.8276 / 21.82%` *(ms `0.8589`)* · `1.0118` · `4.757 s/c` | `w058: 0.8190 / 0.8046 / 27.66%` *(eager)* · `w060: 0.9106` · Pooled `0.8609` eager *(ms `0.8648`)* / `0.8624` compiled · `3.956 s/c` |
| **64-Crop `eval_u3` `PHerc1447` (`2026 / 2025`)** | `w058`: **`0` train** (evaluated in selection); `w060`: Stage-2 trained in `v12` | **`0`-Train `w058` (`2026 / 2025`)** · `w060` · `mean-of-seg` *(apples-to-apples)* | `w058`: `0.8141 / 0.8285` · `w060`: `0.9326 / 0.9273` · `ms`: `0.8734 / 0.8779` *(pool `0.8779 / 0.8818`)* | **`w058`: `0.8322 / 0.8528`** · `w060`: `0.9132 / 0.8856` · `ms`: `0.8727 / 0.8692` *(Unseen-3 `U3_ms = 0.81846`)* | **`w058`: `0.8327 / 0.8491`** · `w060`: `0.9040 / 0.8732` · `ms`: `0.8683 / 0.8611` *(Unseen-3 `U3_ms = 0.81263`)* |
| **`PHerc0358` 2-Vol `9.362 µm`** | Human labels (`0` `v12` train shards; Stage-2 val/dev suite) | 2-vol mean `u8_ms` · `f32` · AP · `FPR@80` · FWHM | `0.9159` (`2025: 0.9108`) · `0.9168` · `0.8858` · `10.15%` · **`38.1 µm`** | **`0.9284`** (`2026: 0.9361`, `2025: 0.9207`) · **`0.9080`** · **`2.62%`** · `41.0 µm` | `2026: 0.9083` · `0.8945` · `8.92%` |
| **`PHerc1545_2025_tight133um`** | Tight `133 µm` wrap (`v12` trained on `47` MIT PU shards) | Standalone `FWHM` · `adj14` · `>0.50` *(cross-run `b56_sh` omitted)* | `47.9 µm` · `0.0484` · `2.31%` | `46.2 µm` *(shared)* · `0.0489` | **`42.7 µm`** *(shared)* · **`0.0238`** |
| **`PHerc0800_blank`** | Confirmed-blank moat-protected eval (`0` moat train) | `p99` · `>0.50` | `0.02345` · **`0.108%`** | `0.01530` | **`0.01093`** |

**Known Trade-Offs vs Archival `v11.0` & Frozen `v10.0`:**
- **`v12_champ` Gains:** `+3.70 pp` on the 3-scroll `0`-train suite vs `v11_champ` (`0.7640 -> 0.8010 u8`, **`+5.88 pp`** above external `rectoink16 0.7422`), **`+2.22 pp`** on dense stitched `512³ |u1` **`0`-train `w058`** (`0.8002 -> 0.8224`, `d=0` surface `+2.46 pp`, `FPR@80 -5.54 pp`; pooled `+1.90 pp` incl. Stage-2 trained `w060`), and sharper `PHerc0358` FWHM (`41.0 -> 38.1 µm`).
- **Transparent Regressions & Trade-Offs:**
  1. On the 64-crop `eval_u3` `PHerc1447 w058` subset, `v12_champ` (`0.8141 / 0.8285`) trails `v11_champ` (`0.8322 / 0.8528`) by `-1.80 / -2.42 pp` and `v10_champ` (`0.8327 / 0.8491`) by `-1.85 / -2.06 pp`, even though `v12_champ` beats `v11_champ` by `+2.22 pp` on the dense stitched `512³ |u1` `w058` cube.
  2. On `PHerc0358` (`±2` eval slab), `v12_champ` trails `v11_champ` in both `u8_ms` (`0.9159` vs `0.9284`) and `FPR@80` (`10.15%` vs `2.62%`).
  3. `PHerc0800_blank p99` is `0.02345` (vs `v11` `0.01530` and `v10` `0.01093`, while high-confidence `>0.50` stays at `0.108%`), and compiled latency is `5.854 s/crop` vs `4.757 s/c` (`v11`) and `3.956 s/c` (`v10`) due to 4-view mixed-contrast M7 TTA + `chart_width=256` + `rot_tta=2` on Swin3D (still `3.3–5.3×` faster than `223M` Studio ensembles). Earlier `v11`/`v10` grazing stress benchmarks (`PHerc0826`: `v11` `steep_fold p99=0.1765`, `extreme_grazing p99=0.3255`; `v10` `steep_fold p99=0.1490`, `extreme_grazing p99=0.2235`) remain documented in the immutable archival cards.

---

## Appendix A. Frozen `v10.0` Baseline & Historical One-Shot Virgin 3-Scroll Blind Lockbox Record

Frozen **`v10.0`** (`--preset v10_champ`, `--group v10_required`, `8` weights, `--blend-mode gaussian`, `--preferred-slab-offsets=-2,-1,0,1,2`, preserved immutably at `codjjj/vesuvius2027-peel-first-v10 @ d847975af993d1ed7114ea799e7c93987fcaa63d`) completed our one-shot virgin 3-scroll blind lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`, `64` crops/scroll, `0` upstream/train ink; `0846A` early unlabeled probe disjoint by `46.7 mm` Z):
- **`v10_champ` (`v10.0-freeze @ 6e780e3`, linear `uint8` `u8_gamma=1.0`, `gaussian`):** **3-Scroll Mean `u8` Slab AUC `0.7748` / AP `0.5310` / `FPR@80 46.8%` / FWHM `39.9 µm` / `6.22 s/c`** (`0306B`: `0.7243 / AP 0.4163 / 31.6 µm`; `0846A`: **`0.6905 / AP 0.3695`** `#1`; `0846B`: **`0.9096 / AP 0.8071 / F80 8.37%`** `#1`; `f32` diagnostic mean `0.7732 / AP 0.5336`), beating `ext_rectoink16` (`u8` `0.7422 / AP 0.5013 / F80 70.4% / 34.3 µm / 15.22 s/c`, `f32` `0.7903`), `ext_gbm_v2p8` (`u8` `0.7180 / AP 0.3480 / 86.0 µm / 27.88 s/c`), and `lift_argus_v3` (`u8` `0.7793 / AP 0.4475 / 134.7 µm`, thick bleed `b8=+0.2646`).
- On `v10_champ` & `v11_champ`, `w18m`/`w25b` runs used non-reserved `PHerc1447` for checkpoint selection (`0` training shards). Both `v10.0` (`--preset v10_champ`, `--group v10_required`) and `v11.0` (`--preset v11_champ`, `--group v11_required`) remain immutably preserved and reproducible alongside `v12.0`.
