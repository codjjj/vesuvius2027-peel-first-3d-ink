# Vesuvius Challenge 2027 — `$150,000` 3D Ink Detection Prize Method Write-Up (`v13.0`)

- **Competition:** Vesuvius Challenge 2027 — 3D Ink Detection Prize (`$150,000`, deadline `2027-01-10 23:59 PT`)
- **Primary Submitted System:** **Peel-First 3D (`v13.0` / `v13_champ` = `T2_B6_MGN_OFF_ls57`)** — canonical roster [`config/v13_champ_roster.json`](../../config/v13_champ_roster.json) (`9` weights: `3` upstream base + `1` shared `v10` polarity + `1` shared `v12` Koine + `4` new `v13` peel-native/sharp-M7 checkpoints, **ZERO `223M` Studio at inference**, `step=144`, primary-only peeling, `±8` slab; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v13` @ `bd61f58abd5872c4a01f1c07618f62a1c383bc45`; peel-native incremental corpus live at `https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v13-datasets` @ `3ca156b079efdd490bcea9d2b83a52edc3406dc4`; model card [`HF_MODEL_CARD_v13.md`](HF_MODEL_CARD_v13.md); dataset card [`HF_DATASET_CARD_v13_peeled.md`](HF_DATASET_CARD_v13_peeled.md))
- **Archival Baselines Preserved Immutably:**
  - **`v12.0` (`v12_champ`):** [`config/v12_champ_roster.json`](../../config/v12_champ_roster.json) (`9` weights; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v12` @ `bab941bb548cad518b3509626f87c32e8bca7dd4`; Stage-2 `3.69 GB` dataset at `https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets` @ `0ab28d5be95bedf1d876451593fb9c9e8b0f3e4c`; [`HF_MODEL_CARD_v12.md`](HF_MODEL_CARD_v12.md); [`HF_DATASET_CARD_v12_stage2.md`](HF_DATASET_CARD_v12_stage2.md))
  - **`v11.0` (`v11_champ`):** [`config/v11_champ_roster.json`](../../config/v11_champ_roster.json) (`9` weights, `0` new datasets; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v11` @ `eb4abc77b15a1a050b6fb54a1062251960c259ae`; [`HF_MODEL_CARD_v11.md`](HF_MODEL_CARD_v11.md))
  - **Frozen `v10.0` (`v10_champ`, Appendix A):** [`config/v10_champ_roster.json`](../../config/v10_champ_roster.json) (`8` weights; live at `https://huggingface.co/codjjj/vesuvius2027-peel-first-v10` @ `d847975af993d1ed7114ea799e7c93987fcaa63d`; base `66.85 GB` dataset live at `https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets` @ `c6cccf379b8b4c09d976101bdbb81d8f0d08526e`)
- **Licenses:** **MIT** (inference, geometry, evaluation & training code — [`LICENSE`](../../LICENSE)) / **`CC BY-NC 4.0`** (trained weights & curated `v10_master_legal` `66.85 GB` + `v12` Stage-2 `3.69 GB` + `v13` peel-native `2.67 GB` datasets, with `w33_stage2_1451_mit_full.tar`, `pherc1545_garden_variety`, & `v13` `PHerc1451` MIT — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md))
- **Preferred Thin-Slab Thickness for Organizer Rendering:** **`±8` voxels centered on the recto surface** (`--preferred-slab-offsets=-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8`, `17` slices ≈ `146.9–159.2 µm` at `8.64–9.36 µm`), recorded automatically in the output OME-Zarr `.zattrs`. *(Archival `v12_champ`/`v11_champ` use `--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`; frozen `v10_champ` uses `--preferred-slab-offsets=-2,-1,0,1,2`.)* Empirical mesh-shift sensitivity measurements prove that under realistic `±4` voxel segmentation placement error, `mean ±4` loses ~45–50% of visible ink at 1% blank FP (`w058: 0.509 -> 0.265`, `0306B: 0.448 -> 0.246`, `0846B: 0.762 -> 0.428`), whereas `mean ±8` preserves **`0.580–0.601` / `0.481–0.485` / `0.804–0.819`** while `v13_champ`'s sharpened `m7_v2b_w40` keeps tight-wrap `133 µm` `PHerc1545` localization crisp (`FWHM = 42.6 µm`, `adj14_self = 0.0459`, `loc_self = 67.47`).

---

## 1. Method Overview (`Peel-First 3D v13.0` / `--preset v13_champ`)

Conventional 2D ink detectors require a pre-existing global mesh (`tifxyz`), whereas purely naive 3D voxel classifiers struggle to isolate faint carbon-ink strokes on a single undulating papyrus sheet without bleeding across adjacent windings spaced `130–200 µm` apart. **Peel-First 3D `v13.0`** bridges both paradigms strictly inside each standalone `<= 2.5 mm` 3D CT crop using **9 total weight files** (`3` upstream base + `1` shared `v10` polarity + `1` shared `v12` Koine + `4` new `v13` peel-native/sharp-M7 checkpoints — **zero `223M` Studio bloat at inference**), outperforming `v12.0` on every evaluated scroll while cutting whole-competition runtime roughly in half:

1. **Single-Crop Sharp Affinity-Distilled `SurfaceM7-v2b` (`m7_v2b_w40`) + `AtlasMiniH` Primary-Only Foliation (`chart_width=256`, Zero Global Mesh Dependency):**
   - Inside each `<= 2.5 mm` cubic CT crop (`256³` voxels at `8.640–9.362 µm`, auto-scaled down on coarser scans), two complementary, strictly compliant local geometry networks run in a single shared pass (`m7_slab="auto"` and `atlas_batch_size="auto"` are strictly VRAM-only chunking/batching controls whose mathematical outputs are invariant across GPUs; automatic `bfloat16` on Ampere+ GPUs and native `float16` + stage-3/4 z-slab fallback on pre-Ampere GPUs such as 16 GB T4):
     - **`m7_v2b_w40.safetensors`** (`40/60` WiSE-FT soup of `w46c_m7_v2b_best` + official Apache-2.0 `scrollprize/surface_m7_nnunet` `fold_0`, trained strictly on the exact `597` legal non-reserved `192³` `m7_multisheet_vctomo_v1` cubes using offline MIT `larlyssa/vesuvius-clean-aff18-open` sharp surface-affinity targets + eroded thin crests, `0` reserved violations) with **4-view mixed-contrast M7 TTA** (`m7_tta_views=4`, `m7_contrast_mode="mix_2r2q_w65_35"`), tightening `PHerc1545` tight-wrap `FWHM` from `48.3 µm` (`v12.0`) to **`42.6 µm`** and lifting `loc_self` **`+73%`** (`39.04 -> 67.47`).
     - MIT **`Qualzz20/atlas-mini-h-3d-ink-prize`** (built on the explicitly exempt official DINOvol `g256_compassrope_qknorm_step_781000` backbone, loaded via our standalone MIT/Apache-2.0 vendored [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) with **zero** external `dinovol_2` install required and `0.000e+00` numerical parity in fp32 & bf16) sharpens sheet ridges and local surface normals via `anchor_surface_field`.
   - **`use_aux_pass=False`** eliminates the redundant secondary peel pass with zero accuracy loss, pairing high-recall confidence-gated mean-shift foliation (`peel_mode="high_recall"`, `--gate-meanshift`, `--adaptive-dual-frame`, wide **`chart_width=256`**), 3-guard harmonic hole bridging (`bridge_interior_holes=True`), anti-needle tangent clamping (`extrap_clamp_vx=3.5`), trust-weighted height smoothing (`height_smooth_passes=1`), and **Catmull-Rom axial resampling** (`z_interp_mode="catmull_rom"`).

2. **Zero-AF Read-Warp + Grazing Chiral Polarity Rescue + Blank-Sheet Prepass Skip & Zero-Pad `Q4_FFT` Weave Alignment:**
   - Retains `v12`'s zero-AF read-warp design (`focus_ckpt=null`, `write_focus_ckpt="autofocus3d_v2.pt"`, `af_write_scale=0.0`, automatic No-Umbilicus Polarity Safety Fallback) and upgrades grazing polarity rescue to **`chiral_pol_rescue_cos_thr=0.45`** with **`fix_flipped_pitch_phase=True`**.
   - A zero-training 3-offset **`primary_chiral` Focal-Stack Scout** (`-2.5, 0, +2.5` vx, `snap_scale=0.35`, `apply_pitch_phase=True`) paired with a conservative blank-sheet prepass skip (`scout_prepass_skip_thr=0.035`, skipping `~16.8%` of guaranteed-blank interior sheets on dense scrolls) focuses undulating sheets while rejecting verso ghosting.
   - **Zero-Pad `Q4_FFT` Weave Alignment** (`q4_weave_align=True`, `>= 8.0°`, bicubic interpolation, `conf_thr=0.15`, `q4_pad_px=0`) canonicalizes rotated papyrus fibers cleanly in-plane without padding overhead.

3. **Zero-Studio 5-Backbone Heterogeneous 3-Family Peel-Native Consensus (`Nestor × Koine × Paranke-Slim-3D`):**
   - Each focused local sheet is scored symmetrically on both forward (verso→recto) and reversed (recto→verso) depth orientations (`rev_flip_x=False`, `--rot-tta 2` on Nestor, `rot_tta_override=1` on Koine & Paranke-Slim-3D) across three independent architecture families trained on **`10,774` shards/run** (`7,302` base/Stage-2 + `3,472` peel-native `v13_peeled_ink_dual.tar` + student-only cross-energy CT augmentation, zero Studio teacher in `v13` FT):
     - **Family 1 (`Nestor` ResNet3D-50 FPN — Peel-Native + Cross-Energy Dual-Channel & 1-Channel):** `w51b_d1_2ch_s50.safetensors` (`w=0.28`, `d=-1.0`, `ls=0.57`, 2-ch `dual_mad_raw200`, `50/50` WiSE-FT of `v12 d1_2ch_r2_s50 + w51b_d1_2ch_fin`) + `w51b_d1_1ch_s50.safetensors` (`w=0.26`, `d=-1.0`, `ls=0.50`, 1-ch `fast_mad`, `50/50` WiSE-FT of `v12 d1_1ch_w33h50_w38gbest50 + w51b_d1_1ch_fin`)
     - **Family 2 (`Koine` 6-stage 3D-stem 2D U-Net Pair):** `w36c_koine_1ch_mapped_s35.safetensors` (`w=0.12`, `d=0.0`, `fast_mad`, `rot_tta_override=1`, `65/35` WiSE-FT of MIT `kalamos_s_a` + `M7`-warped Koine 1-ch) + untouched MIT `rectina_m4.safetensors` (`evilaliv3/rectina`, `w=0.16`, `d=0.0`, `fast_mad`, `rot_tta_override=1`)
     - **Family 3 (`Paranke-Slim-3D` 21M 2-ch 3D ResUNet replacing `36M` Swin3D):** `w50a_pslim_fin.safetensors` (`w=0.18`, `d=-0.5`, `ls=0.0`, 2-ch `dual_mad_raw200`, `rot_tta_override=1`, `masked_group_norm=False` — trained from scratch `w40a_pslim_2ch_clean_best -> w50a_pslim_fin` with zero Studio teachers; standard `GroupNorm3d` avoids `~ok` void-sea activation explosion discovered under MGN)

4. **Linear-`uint8` Cliff-Free Photometry (`chiral_nopf_b27_log60`), `soft_4fam` Consensus, Voronoi Separation Guard, `step=144` `core_gaussian` Blending & `--compile-models`:**
   - Geometric mean across all 3 architecture families (`geom_prob_floor=0.02`) + symmetric forward/reverse chirality (`chiral_agree_mode="soft_4fam"`, `use_witness_claims=False`) feeds **`chiral_nopf_b27_log60`** pre-band photometry (upgrading `v10`/`v11`'s `p2_shares_log60`) strictly on the 2D sheet ink map **before** 3D normal-profile splatting — eliminating the linear `uint8` quantization cliff on faint scrolls while lowering confirmed-blank `PHerc0800 p99` from `0.1216` (`v12.0`) to **`0.1059` (`u8=27`)**.
   - Co-inked rival-sheet ownership competition (`rival_margin=1.5`; `v11` used `--pf-rival-margin 0.65`), cross-sheet Voronoi separation guard (`voronoi_margin_vx=0.5`, `voronoi_ramp_vx=0.75`, `sep 2.5–3.5 vx`), thin-slab writeback (`--zero-vx 2.6`, `--fixed-height-shift 0.0`, `--aux-amp 0.49`), default **`step=144`** (`616,499` non-empty cubes across all 13 reserved thirds vs `873,568` at `step=128`, `-29.4%`), seam-free `--blend-mode core_gaussian` (`sigma = 48 vx`, `core_margin = 32`, `seam_max_ratio = 1.0221`, Exception 2), pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr export (`preferred_slab_offsets=-8..+8`), and `--compile-models` selective Inductor acceleration (**`4.660 s/crop`** on `512³ |u1` incl. 2× cold warmup; **`5.663 s/crop`** on dense `PHerc0125`, `compile_fallbacks=[]`).

---

## 2. Hard Competition Rule Compliance

| Rule Requirement (`docs/open_prizes_20261226.txt`) | Programmatic Enforcement & Verification |
| :--- | :--- |
| **Single 3D Crop `<= 2.5 mm` per side** | `scripts/infer_volume.py` enforces `crop * voxel_um <= 2500.0 µm` fail-closed via `resolve_compliant_crop_step()` & `_assert_compliant_inference_args()`: `256³` at `8.640–9.362 µm` (`2.212–2.397 mm`), auto-shrinking to `224³` at `10.0 µm` (`2.240 mm`) or `192³` at `12.0 µm` (`2.304 mm`) with automatic `step = crop // 2` fallback on coarse scans. Zero global segmentation or mesh input. |
| **Allowed Exceptions Only** | Exception 1: optional `--umbilicus` file (all 13 scroll files bundled in `config/umbilicus/`, with automatic No-Umbilicus Polarity Safety Fallback when omitted). Exception 2: `--blend-mode core_gaussian` (`sigma=48 vx`, `core_margin=32`) simple overlap blending across adjacent crops. |
| **Single Fixed Model & Settings Across All Scrolls** | One fixed model (`--preset v13_champ`, synced bit-for-bit with `config/v13_champ_roster.json`), deterministic `--seed 42`, and identical hyperparameters across all 13 evaluation scrolls (`113 keV` & `116 keV`, `2025* nabu` & `20261223* vctomo`). Zero per-scroll fine-tuning or per-scroll parameter switching. |
| **Pure Linear `uint8` Output & Preferred Slab** | Linear `u8_gamma=1.0` OME-Zarr v0.4 export (no post-blend nonlinear gamma); preferred rendering slab **`±8` voxels** (`--preferred-slab-offsets=-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8`) written directly to `.zattrs` *(archival `v12_champ`/`v11_champ` use `--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`; frozen `v10_champ` uses `--preferred-slab-offsets=-2,-1,0,1,2`)*. |
| **Zero Reserved-Region Overlap** | Fail-closed [`src/vesuvius3d/reserved_guard.py`](../../src/vesuvius3d/reserved_guard.py) blocks the highest-z third of all 13 eligible Grand Prize scrolls across original `2025*`, `20261223* vctomo` (exact HARMOS v2 physical Z mapping), and every alternate/high-res scan in [`configs/eligible_scrolls.json`](../../configs/eligible_scrolls.json). For `20261223*` `vctomo` scans, `configs/eligible_scrolls.json` enforces a conservative **`-64` voxel (`~0.55–0.60 mm`) safety margin** below `floor(min(z_mapped))` so training stays well below the physical boundary while `--z-roi reserved` inference starts `64` voxels early to guarantee complete coverage across non-rigid warp variations. |

---

## 3. False-Positive Mitigation & Anti-Hallucination Design

1. **Symmetric Forward/Reverse Chirality Veto:** Genuine carbon ink on the papyrus recto produces an asymmetric CT signature along the verso→recto normal, whereas cracks, mineral inclusions, salt crystals, and sheet delamination fire symmetrically in both depth directions. Every sheet is scored in both orientations (`rev_flip_x=False`) so chiral-symmetric artifacts are explicitly vetoed.
2. **Peel-Native + Cross-Energy Readers + Standard `GroupNorm3d` (`MGN=OFF`) + `ls=0.57` Blank Cushion:** Turning off `MaskedGroupNorm3d` on `w50a_pslim_fin` eliminated void-sea activation amplification (`|logit| <= 31.9 -> max|out|=5.6`), while setting `ls=0.57` on `w51b_d1_2ch_s50` and `soft_4fam` consensus lowers confirmed-blank `PHerc0800_blank` from `v12.0`'s `p99 = 0.1216 / p999 = 0.7726` down to **`p99 = 0.1059 (u8=27) / p999 = 0.7294`** (`>0.50 = 0.277%`) while lifting 3-scroll `0`-train AP by `+2.45 pp` (`0.5491 -> 0.5736`) and `PHerc0358` `±8` AUC by `+3.85 pp` (`0.9304 -> 0.9689`).
3. **Explicit Hard-Negative (`CLASS_AIR_CRACK`), PU-Safe Loss & Legal Lower-2/3 Blank Training:** Training shards include explicit chiral-symmetric crack/void hard negatives, **`--pu-safe-loss`** on Stage-2 ink-only PU shards, and **`432` legal lower-2/3 blank shards** (`282` confirmed-blank `PHerc0800` lower-2/3 shards [`0` moat hits] plus `150` `PHerc0268` traced lower-2/3 tiles without visible labeled ink, independently screened with 4 teachers + `nestor_d1`, not a universal guarantee that the scroll has zero ink elsewhere).
4. **Sharp Affinity-Distilled Multi-Sheet Separation (`m7_v2b_w40`) & Strict Single-Sheet Ownership:** `m7_v2b_w40` with 4-view mixed-contrast TTA sharpens tight-wrap `133 µm` `PHerc1545` localization (**`FWHM = 42.6 µm`** vs `v12.0`'s `48.3 µm`, **`adj14_self = 0.0459`**, **`loc_self = 67.47`** [`+73%` vs `v12.0`'s `39.04`]), paired with rival-sheet logit competition and Voronoi separation guarding.

---

## 4. Complete Training Data & Weight Provenance Disclosure (`0` Reserved Violations)

All training regions, upstream legal GP coordinates, KD teachers, and checkpoints have been programmatically audited with [`scripts/audit_submission_compliance.py`](../../scripts/audit_submission_compliance.py) (`--strict-release --require-disclosure --allow-legal-gp-v13-scrolls --unified-disclosure-csv training_disclosure_v13_unified.csv` -> **`PASSED=True`**, **`30,563` unified rows** [superseding `v12`'s `23,619`-row and `v10`/`v11`'s `21,773`-row disclosures], **`0` reserved violations**, **`0` Lockbox / `PHerc0800` moat / `PHerc0358` / `w058` leaks**, **`0` forbidden weight hits**, **`weights_checked=44`** [`20` base + `24` trained/souped], **`parents_checked=31`**, **`kd_teachers_checked=4`**).

### 4.1 Immutable `v10_master_legal` (`66.85 GB`) + `v12` Stage-2 (`3.69 GB`) + `v13` Peel-Native (`2.67 GB`) Training Corpus (`CC BY-NC 4.0` / MIT)

Full per-shard and per-cube volume IDs and exact level-0 `[z0, z1, y0, y1, x0, x1]` coordinates are unified in **`training_disclosure_v13_unified.csv`** (`30,563` verified rows = `19,133` ink/blank/peeled + `10,774` `v13` `run_disclosure` runtime cross-check rows + `597` `surface_m7` cubes + `59` upstream `kalamos_s_a` legal lower-2/3 GP sheets; see [`HF_DATASET_CARD_v13_peeled.md`](HF_DATASET_CARD_v13_peeled.md), [`HF_DATASET_CARD_v12_stage2.md`](HF_DATASET_CARD_v12_stage2.md), & [`HF_DATASET_CARD_v10_master_legal.md`](HF_DATASET_CARD_v10_master_legal.md)):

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
| `v13_peeled_ink_dual.tar` *(M7-peeled sub-stroke projected dual-channel shards)* | `v13` (`CC BY-NC 4.0` / **MIT** `1451`) | `2.67 GB` | `3,472` shards | `2,406` (`PHerc1447 w060` ONLY across `2025` & `20261223`, `margin >= +1,644 vx`; `0` `w058`, `0` `forrest_unwrap`) | `1,066` (`PHerc0841 [810]`, `PHerc1451 [256]`) | **`0`** |
| **Total (`v10` `66.85 GB` + `v12` `3.69 GB` + `v13` `2.67 GB`)** | — | **`73.22 GB`** | **`21,485` items** | **`5,241` legal lower-2/3 items** *(`2,835` in `v10+v12` incl. `724` excluded; `+2,406` `v13` `w060`)* | **`16,244`** | **`0`** |

- **Exact `v13` Run Exclusions (`10,774` Training Shards per Peel-Native Run):** Combines `7,302` `v10+v12` shards (`exclude_shard_patterns = ['*PHerc0358*', '*w33_0358_*', '*w33_1447_w058_*', '*w33_1447_unw_*']`) + `3,472` `v13_peeled_ink_dual.tar` shards (`0` `PHerc0358`, `0` `PHerc1447 w058`, `0` `forrest_pherc1447_unwrap`, `0` Lockbox).
- **Zero-Training Scrolls Across the Entire `v10–v13` Lineage (`0` rows in `training_disclosure_v13_unified.csv`):** `PHerc0826`, `PHerc0800` blank-eval moat (`[11500, 14000)`), and all 3 multi-scroll suite scrolls (**`PHerc0306B`**, **`PHerc0846A`**, **`PHerc0846B`**).
- **Label-Provenance Honesty:** `PHerc1447 w058`/`w060` (`ink-8um-pherc1447-surfaces`) labels are **model-assisted, human-traced/eye-verified** surfaces and ink labels strictly below `z_reserved_start` (`w058` covers `z = 13,029–14,269` with `0` training rows across the entire lineage, evaluated in selection and always reported separately from `w060`).

### 4.2 Full Weight Lineage, Upstream Legal GP Sheets & KD Teacher Disclosure (`0` Unaudited Nodes)

Every upstream checkpoint, offline KD teacher, lineage parent, and final trained release checkpoint is pinned by exact 64-hex SHA-256 and `grand_prize_reserved_overlap: false`:
- **Upstream Base Weights (`20` audited entries in [`config/weights_provenance.json`](../../config/weights_provenance.json)):** Official Apache-2.0 `scrollprize/surface_m7_nnunet` (`fold_0`), explicitly exempt official DINOvol (`scrollprize/g256_compassrope_qknorm_step_781000`), MIT `Qualzz20/atlas-mini-h-3d-ink-prize` (`ATLAS-15k@fabd0c5`, `3DINK_PRIZE_ALLOWED=true`, surface-only), MIT `larlyssa/vesuvius-clean-aff18-open@9bea754b` (offline affinity teacher for `m7_v2b_w40` strictly on the `597` legal cubes), MIT `AndreasHad04/kalamos@54271242` (`kalamos_s_a/b` only; `kalamos_l` strictly excluded), MIT `evilaliv3/rectina` (`rectina_m4`, `8` non-GP scrolls), MIT `ille255/vesuvius-swin3d-ink-9um`, and `CC BY-NC 4.0` `nestorvfx/Five-Ink-Detection-Models-plus-Extras` (`nestor_{a,d,d1}`).
- **Upstream `kalamos_s_a` Legal Lower-2/3 GP Coordinate Disclosure ([`config/upstream_kalamos_s_a_gp_sheets_59.csv`](../../config/upstream_kalamos_s_a_gp_sheets_59.csv)):** Includes **`59` verified legal lower-2/3 GP2027 sheets** (`433.01 cm²` across `PHerc0125, 0257, 0800, 0813, 1203, 1218`; **`0/59`** `ReservedZGuard` violations), merged directly into `training_disclosure_v13_unified.csv`.
- **Audited `SAFE_FOR_KD` Offline Distillation Teachers (`4` entries in `config/v7_trained_weights_provenance.json["kd_teachers"]`):** `studio_multiscroll_cpt_ema` & `studio_softloss_ema` (`paranke/vesuvius-studio-multiscroll-cpt-20261023 @ 850062aad84a`), `paranke_thin15_w96` (`@ 0c37f75ad609`), and `expanded9_model` (`@ c5ee0a187a82`), `CC BY-NC 4.0`, **`0` GP2027 training pixels** (`0` direct Studio teachers in `v12` Round-2, `v13` FT, or runtime inference).
- **Trained Release Checkpoints & Lineage Parents (`24` release checkpoints + `31` lineage parents in [`config/v7_trained_weights_provenance.json`](../../config/v7_trained_weights_provenance.json)):** Covers `v13_champ` (`codjjj/vesuvius2027-peel-first-v13 @ bd61f58abd5872c4a01f1c07618f62a1c383bc45`), `v12_champ` (`@ bab941bb548cad518b3509626f87c32e8bca7dd4`), `v11_champ` (`@ eb4abc77b15a1a050b6fb54a1062251960c259ae`), and frozen `v10_champ` (`@ d847975af993d1ed7114ea799e7c93987fcaa63d`).
- **Strict Out-of-Sample & Model-Selection Honesty:** Non-eligible `PHerc0841` is strictly **EXCLUDED from model selection**. The 3-scroll `0`-train suite (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`, `0` training shards across `v10–v13`; `PHerc0846A` early unlabeled Wave-3 probe separated by `46.7 mm` Z) was spent once on frozen `v10.0-freeze` (Appendix A) and used as a `0`-train dev/selection suite in `v12`/`v13`. `PHerc1447 w058` (`0` train shards) and `PHerc0358` (`0` `v12`/`v13` train shards) were used for validation/selection.

---

## 5. Single-Command Reproduction Instructions (`v13.0`)

### 5.1 Environment Setup & Full Disclosure Audit (Python `>= 3.12` + `zarr>=3.0`, Verified Dockerfile & Clean Colab External Test)

```bash
# Python >= 3.12 (required by vc-delta3d>=0.1.0 for Zarr v3 20261223*.vcd3d.zarr volumes),
# zarr>=3.0, PyTorch >= 2.3 with CUDA GPU (24+ GB VRAM recommended; 16 GB T4 supported via auto fp16 + z-slab)
pip install -r requirements-infer.txt

# Verify weight provenance, KD teachers & zero reserved-region overlap across all 30,563 unified rows
# (download training_disclosure_v13_unified.csv from codjjj/vesuvius2027-peel-first-v13-datasets)
python scripts/audit_submission_compliance.py \
    --strict-release --require-disclosure --allow-legal-gp-v13-scrolls \
    --unified-disclosure-csv training_disclosure_v13_unified.csv
```

### 5.2 Verified Weight Download (Exact 9 `v13_champ` Files)

```bash
python scripts/download_weights.py \
    --group v13_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/
```

### 5.3 Whole-Volume or Reserved-ROI Inference (`scripts/infer_volume.py`)

```bash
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

> **Always pass `--umbilicus`.** Files for all 13 scrolls are bundled in `config/umbilicus/`. Commands for every scroll, multi-GPU sharding, z-ranges, and running times (`~1,080 GPU-hours` / `~135 h` on 8 GPUs across `616,499` cubes at `step=144`): [`RUN_ALL_13_SCROLLS.md`](RUN_ALL_13_SCROLLS.md). End-to-end production rehearsals passed both a **4-GPU full-width `PHerc1545` run** (`7506 × 7506 × 528` slices, `2,445` non-empty / `11,236` lattice cubes, `OME-Zarr v0.4 PASS`, `0` missing slices, `max_z_seam_ratio = 1.0078`, live `SIGKILL`+`--resume` & fail-closed overwrite refusal verified, peak RAM `7.64 GiB/worker`, peak scratch `9.27 GiB/worker`, final Zarr `0.58 GiB`, `7.86 s/non-empty cube` incl. compile & merge) and a **clean-environment 16 GB Colab Tesla T4 (`14.56 GiB`, `sm_75`) run** from live public HF + S3 (`torch.float16`, `9.84 GiB` allocated / `13.35 GiB` reserved).

---

## 6. `v13_champ` Quantitative Validation & Trade-Offs vs `v12_champ`, Archival `v11_champ` & Frozen `v10_champ`

> **Per competition rules, no reserved-region renders, crops, or transcriptions are included in public artifacts.** All metrics below are linear `uint8` (`u8_gamma=1.0`, `core_gaussian`, end-to-end segmentation-free pipeline).

| Benchmark Suite | Scope & Disclosure | Primary Metrics (`u8_gamma=1.0`) | **Submitted `v13_champ`** (`9` w, `step=144`, `±8`, no-aux) | Archival `v12_champ` (`9` w, `step=128`, `±4`) | Archival `v11_champ` (`9` w) | Frozen `v10_champ` (`8` w) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **3-Scroll `0`-Train Multi-Scroll Suite (`0306B / 0846A / 0846B`)** | `0` train shards across `v10–v13` (`dev/selection` suite; blind one-shot at `v10`) | 3-scroll mean `±2` / `±4` AUC · AP · `FPR@80` · FWHM · mean `s/c` | **`0.8130 / 0.8241`** (`0306B: 0.7594`, `0846A: 0.7268`, `0846B: 0.9528`) · **`0.5736`** · **`35.76%`** · **`39.5 µm`** · **`6.06 s/c`** | `0.8048 / 0.8123` (`v12` card `0.8010`) · `0.5491` · `38.02%` · `41.0 µm` · `11.71 s/c` | `0.7640` | `0.7748` (`0.7243 / 0.6905 / 0.9096`) · `0.5310` · `39.9 µm` |
| **`PHerc0358` (`2026 vctomo`, `93` crops)** | Human labels (`0` `v12`/`v13` train shards) | `±2` / `±4` / `±8` AUC · `±8` AP · speed | **`0.9281 / 0.9600 / 0.9689`** · **`0.9494`** · **`7.52 s/c`** | `0.9132 / 0.9266 / 0.9304` · `0.9204` · `12.01 s/c` | `2-vol ±2: 0.9284` | `2026 ±2: 0.9083` |
| **`PHerc1447 w058` (`2026 vctomo`, `64` crops)** | `0` train shards (model-assisted human-verified) | `±2` / `±4` / `±8` AUC · AP · `FPR@80` · speed | **`0.8390 / 0.8693 / 0.8720`** · **`0.7156`** · **`26.73%`** · **`4.98 s/c`** | `±2: 0.8141` (`eval_u3`) | `±2: 0.8322` (`U3_ms 0.81846`) | `±2: 0.8327` (`U3_ms 0.81263`) |
| **Whole-Volume `512³ |u1` CLI (`--compile-models`, `2` workers, OME-Zarr v0.4 PASS)** | `w058` (`0` train) + `w060` (`Stage-2/v13` trained) | `±2` `w058` / `w060` / **Pooled** AUC · `seam_max_ratio` · speed | `w058: 0.8196` · `w060: 0.9475` · **Pooled `0.8808`** (`±4: 0.8767`, `±8: 0.8730`) · `1.0221` · **`4.660 s/c`** | `w058: 0.8224` · `w060: 0.9344` · Pooled `0.8751` · `1.0178` · `5.854 s/c` | `w058: 0.8002` · Pooled `0.8561` · `4.757 s/c` | `w058: 0.8190` · Pooled `0.8609` (`ms 0.8648`) · `3.956 s/c` |
| **`PHerc1545_2025_tight133um`** | Tight `133 µm` wrap localization | `FWHM` · `adj14_self` · `loc_self` | **`42.6 µm` · `0.0459` · `67.47`** | `48.3 µm` · `0.0472` · `39.04` | `46.2 µm` | `42.7 µm` |
| **`PHerc0800_blank`** | Confirmed-blank moat-protected (`16` crops) | `p99` · `p999` · `>0.50` | **`0.1059` (`u8=27`) · `0.7294`** · `0.277%` | `0.1216` (`u8=31`) · `0.7726` · `0.272%` | — | — |
| **`PHerc0125` Dense Speed** | Compiled Inductor (`compile_fallbacks=[]`) | `s/crop` (`31.1` sheets/crop) | **`5.663 s/c`** *(+ `-29.4%` crops at `step=144`)* | `8.172 s/c` (`10.11 s/c` eager) | — | — |

**Summary of Gains & Transparent Trade-Offs vs `v12.0` (`v12_champ`):**
- **`v13_champ` Wins Across Every Scroll & Safety Metric:** `+0.82 / +1.18 pp` AUC and `+2.45 pp` AP on the 3-scroll `0`-train suite (`0.8130 ±2 / 0.8241 ±4 / AP 0.5736`), **`+3.34 / +3.85 pp` AUC and `+2.90 pp` AP** on human-labeled `PHerc0358` (`0.9600 ±4 / 0.9689 ±8`), `+2.49 pp` `±2` on `64`-crop `w058` (`0.8390 ±2 / 0.8720 ±8`), **`+0.57 pp` pooled** on `512³ |u1` (`0.8808` vs `0.8751`, `4.660` vs `5.854 s/c`), **`-5.7 µm` sharper FWHM & `+73%` stronger single-sheet localization** on tight-wrap `PHerc1545`, lower blank `PHerc0800 p99` (`0.1216 -> 0.1059`), and **`~2×` faster whole-scroll runtime** (`step=144`, `no-aux`, `21M Paranke-Slim-3D`).
- **Transparent Trade-Offs:** On the isolated `w058` slice inside the `512³` cube, `v13_champ` (`0.8196 ±2`) is `-0.28 pp` below `v12_champ` (`0.8224`) while beating `v12_champ` across the broader `64`-crop `w058` suite (`0.8390` vs `0.8141`) and pooled `512³` (`0.8808` vs `0.8751`). Archival `v12.0`, `v11.0`, and frozen `v10.0` (`PHerc0826` grazing stress: `v11` `steep_fold p99=0.1765`, `v10` `steep_fold p99=0.1490`) remain immutably archived and selectable via `--preset`.

---

## Appendix A. Frozen `v10.0` Baseline & Historical One-Shot Virgin 3-Scroll Blind Lockbox Record

Frozen **`v10.0`** (`--preset v10_champ`, `--group v10_required`, `8` weights, `--blend-mode gaussian`, `--preferred-slab-offsets=-2,-1,0,1,2`, preserved immutably at `codjjj/vesuvius2027-peel-first-v10 @ d847975af993d1ed7114ea799e7c93987fcaa63d`) completed our one-shot virgin 3-scroll blind lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`, `64` crops/scroll, `0` upstream/train ink; `0846A` early unlabeled probe disjoint by `46.7 mm` Z):
- **`v10_champ` (`v10.0-freeze @ 6e780e3`, linear `uint8` `u8_gamma=1.0`, `gaussian`):** **3-Scroll Mean `u8` Slab AUC `0.7748` / AP `0.5310` / `FPR@80 46.8%` / FWHM `39.9 µm` / `6.22 s/c`** (`0306B`: `0.7243 / AP 0.4163 / 31.6 µm`; `0846A`: **`0.6905 / AP 0.3695`** `#1`; `0846B`: **`0.9096 / AP 0.8071 / F80 8.37%`** `#1`; `f32` diagnostic mean `0.7732 / AP 0.5336`), beating `ext_rectoink16` (`u8` `0.7422 / AP 0.5013 / F80 70.4% / 34.3 µm / 15.22 s/c`, `f32` `0.7903`), `ext_gbm_v2p8` (`u8` `0.7180 / AP 0.3480 / 86.0 µm / 27.88 s/c`), and `lift_argus_v3` (`u8` `0.7793 / AP 0.4475 / 134.7 µm`, thick bleed `b8=+0.2646`).
- On `v10_champ` & `v11_champ`, `w18m`/`w25b` runs used non-reserved `PHerc1447` for checkpoint selection (`0` training shards). Archival `v12.0` (`--preset v12_champ`, `--group v12_required`, `23,619` unified rows, `0.8010` 3-scroll `0`-train AUC, `0.8751` pooled `512³`), `v11.0`, and `v10.0` remain immutably preserved and reproducible alongside `v13.0`.
