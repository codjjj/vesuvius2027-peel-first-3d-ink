# Vesuvius Challenge — December 2026 Monthly Progress Prize Submission (Entry B)

> **Contribution Title:** **`SurfaceM7-vctomo` Drop-In Multi-Sheet Surface Localizer (`m7_vctomo_wiseft_w50`) + `70.54 GB` Polarity-Verified Legal `20261223 vctomo` Training Corpus (`v10 + v12`, `23,619` Audited Coordinate Rows, `0` Reserved Violations)**  
> **Deadline:** `2026-12-31 23:59 PT` (`2027-01-01 15:59 CST`)  
> **Official Form:** [`https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform`](https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform)  
> **Splitting Rationale (Per Official Rule):** Per the Progress Prize guidelines (*"More substantial contributions (new methods, models or datasets) should each be submitted separately"*), we submit **Entry B** (this document: the drop-in `SurfaceM7-vctomo` multi-sheet 3D surface localizer + `70.54 GB` legal `20261223 vctomo` training corpus and `HarmosAlignV2`/`ReservedZGuard` training pipeline) separately from **Entry A** ([`PROGRESS_PRIZE_DEC2026_ENTRY_A_PEELFIRST.md`](PROGRESS_PRIZE_DEC2026_ENTRY_A_PEELFIRST.md): the Peel-First 3D `v12.0` ink detection system, zero-install `dinovol_backbone.py`, `Q4_FFT` weave canonicalizer, chiral focal-stack scout, and $C^1$ OME-Zarr engine).  
> **Strict Non-Reserved Compliance:** Zero reserved highest-z-third renders, crops, text, or coordinates appear anywhere in this document, its linked figures, or the released `70.54 GB` training corpus (`0` violations across all `23,619` audited rows).

---

## Part 1: Copy-Paste Answers Mapped 1-to-1 to the Official Google Form

### Field 1 — `Your full name` *(Required)*
```text
[FILL IN: Your full name]
```

### Field 2 — `Team description — are you submitting as an individual or as a team, and who is on your team? (If on a team, the team leader should be the one filling out this form)` *(Required)*
```text
[FILL IN: e.g., Submitting as an individual contributor (<Your Name>). / Submitting as a team led by <Team Leader Name>, with team members: <Names>.]
```

### Field 3 — `If you are a member of our Discord server, what is your display name there?` *(Optional)*
```text
[FILL IN: Your Vesuvius Challenge Discord display name, or leave blank]
```

### Field 4 — `URL of your open source / publicly available contribution, e.g. GitHub repo or PR (you can add multiple)` *(Required)*
```text
Public MIT GitHub Repository (SurfaceM7-vctomo loader/trainer, cube & shard builders, HarmosAlignV2 & ReservedZGuard — release tag v12.0 @ 4c64d93):
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink

Drop-In SurfaceM7-vctomo Weights (m7_vctomo_wiseft_w50.safetensors, 256-key ResEncUNet-L, CC BY-NC 4.0):
https://huggingface.co/codjjj/vesuvius2027-peel-first-v10

Public Open Training Corpus — v10_master_legal Base Bundle (66.85 GB, 7 SHA-256-verified .tar archives incl. 597 multi-sheet 192^3 M7 cubes, CC BY-NC 4.0):
https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets

Public Open Training Corpus — v12 Stage-2 Incremental Bundle (3.69 GB, 3 SHA-256-verified .tar archives + 23,619-row unified disclosure CSV, CC BY-NC 4.0 / MIT):
https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets

Side-by-Side Non-Reserved 20261223 vctomo XY & XZ Visual Proof + Dataset Cards:
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink/blob/main/docs/release/progress_dec2026_assets/surfacem7_vctomo_xy_xz_comparison.png
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink/blob/main/docs/release/HF_DATASET_CARD_v10_master_legal.md
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink/blob/main/docs/release/HF_DATASET_CARD_v12_stage2.md
```

### Field 5 — `What is your contribution? Please mention (1) Which scroll data did you work on for this submission? (2) How does it substantially increase the probability of yourself or someone else reading those scrolls or others? (3) What does it enable that was not possible before? (4) What evidence have you provided for this?` *(Required — copy-paste ready)*

```text
We are submitting two tightly coupled open-source assets that directly improve BOTH virtual unwrapping (3D multi-sheet surface prediction) and 2D/3D ink model training on the flagship 20261223* vc_tomography reconstructions:

  1. SurfaceM7-vctomo (m7_vctomo_wiseft_w50.safetensors + 4-view mixed-contrast TTA in src/vesuvius3d/geometry/surface_m7.py): A drop-in 256-key ResEncUNet-L weight swap for official Apache-2.0 scrollprize/surface_m7_nnunet (fold_0), built by 50/50 WiSE-FT souping stock M7 with a model fine-tuned on 597 strictly non-reserved multi-sheet 192^3 20261223 vctomo cubes (397 dense multi-sheet ROSSAAT cubes with explicit sandwiched inter-sheet air-gap supervision + 200 HARMOS-mapped ATLAS-15k cubes to recover missed sheets, trained with 5-head nnU-Net deep supervision, frozen stock-M7 KL anchoring, 6-connected thin-crest erosion, and a hard max_gap4_drift air-gap guard).
  2. 70.54 GB (70,545,131,520 B) Polarity-Verified Legal 20261223 vctomo Training Corpus (v10_master_legal 66.85 GB + v12 Stage-2 3.69 GB across 10 SHA-256-verified .tar archives = 17,416 ink/blank shards + 597 multi-sheet 192^3 M7 cubes) + Reusable MIT Safe-Training Pipeline (src/vesuvius3d/data/harmos_align.py + src/vesuvius3d/reserved_guard.py + scripts/train_m7_vctomo_lpai.py + scripts/train_nestor_af_lpai.py supporting dual-channel dual_mad_raw200, PU-safe loss, and matched-temperature KD).

(1) Scroll Data Worked On (100% Non-Reserved Lower-2/3 & Non-GP Scrolls Only):
  • Multi-sheet surface training (m7_multisheet_vctomo_v1.tar, 3.87 GB, 597 cubes): 324 non-GP scroll cubes + 273 legal lower-2/3 GP cubes across 7 scrolls (PHerc0125, 0191, 0257, 0268, 0813, 1203, 1218; margin_z=256, tightest raw margin >= +391 vx). Strictly ZERO M7 training cubes from PHerc1447, PHerc0211, PHerc0358, PHerc0826, PHerc1545, PHerc0841, PHerc0306B, PHerc0846A, or PHerc0846B.
  • Ink & blank training corpus (70.54 GB total incl. M7 cubes): 15,178 non-GP items (PHerc0009B, 0139, 0172, 0332, 0814, 1451, 1667, etc. — including 815 native 20261223 PHerc0139/0814 shards, 639 strictly prize_3d==True Dreamskid/herculabels sub-pixel vctomo shards, and 296 MIT PHerc1451 shards) + legal lower-2/3 GP shards (including 432 legal lower-2/3 blank shards on PHerc0800 [0 moat hits] & PHerc0268, and v12 Stage-2 legal lower-2/3 PU/dense shards on PHerc1447 w060, PHerc0211, PHerc1218, and MIT PHerc1545).
  • All 23,619 unified coordinate rows in training_disclosure_v12_unified.csv (including 59 audited legal lower-2/3 GP sheets in upstream MIT kalamos_s_a) pass ReservedZGuard with ZERO reserved-third violations and ZERO overlap with PHerc0306B, PHerc0846A, PHerc0846B, PHerc0826, or the PHerc0800 blank-eval moat.
  • Visual & quantitative surface evaluation was performed strictly on unseen non-reserved 20261223 vctomo regions of PHerc1447 (8.640 um, 116 keV, z in [13184, 13440], +2,668 vx below reserved) and PHerc0211 (9.362 um, 113 keV, z in [7936, 8192], +4,721 vx below reserved), plus controlled downstream tight-wrap testing on non-reserved PHerc1545 (133 um wraps, z<=7552).

(2) How It Substantially Increases the Probability of Reading These Scrolls & Others:
  • Stronger 3D surface input for both unwrapping (VC3D / spiral fitter / tracers) and 3D ink detection: Stock scrollprize/surface_m7_nnunet was trained on 2025* nabu reconstructions and frequently drops out on low-contrast wraps and cracks in the sharper 20261223* vctomo-pag1000 scans. Dropping in m7_vctomo_wiseft_w50 (exact same 256-key ResEncUNet-L architecture, zero pipeline rewrite) recovers missing low-contrast sheets across both 116 keV (8.64 um) and 113 keV (9.36 um) vctomo volumes while keeping inter-sheet air gaps dark and separated (zero sheet bridging).
  • Immediate high-ROI training dataset for every ink & segmentation team: Eliminates weeks of error-prone dataset wrangling (Villa #2243 (-2,-2) offset bugs, verso/recto polarity flips, 10-41 vx affine misalignment on 20261223 scans, and accidental reserved-third leakage) by delivering one ready-to-stream 70.54 GB Hugging Face corpus with verified polarity, sub-voxel HARMOS v2 alignment (~0.11 vx median error), explicit hard-blank shards, and PU-safe / dual-channel (dual_mad_raw200) recipes that measurably lift cross-scroll generalization across 3 independent backbone families (Nestor, Koine, Swin3D).

(3) What It Enables That Was Not Possible Before:
  • Zero-friction drop-in 20261223 vctomo surface upgrade: Any team running stock surface_m7_nnunet can swap in m7_vctomo_wiseft_w50.safetensors immediately (and optionally enable our 4-view mixed-contrast mix_2r2q_w65_35 TTA in surface_m7.py) to recover dropped low-contrast wraps without retraining downstream tracers or widening inter-sheet gaps.
  • 10-line streaming PyTorch training on 70.54 GB of audited 20261223-aligned data: Any competitor can stream polarity-verified ink shards and 192^3 multi-sheet surface cubes directly from Hugging Face .tar archives while reusing HarmosAlignV2 and fail-closed ReservedZGuard (which automatically applies the exact HARMOS v2 physical Z mapping + -64 vx safety buffer across all 13 eligible scrolls) to guarantee compliant training out of the box.

(4) Evidence Provided (All Verified, Public & Non-Reserved):
  • Side-by-Side XY & XZ Cross-Section Proof (docs/release/progress_dec2026_assets/surfacem7_vctomo_xy_xz_comparison.png): Direct raw CT vs stock surface_m7_nnunet (2v) vs drop-in m7_vctomo_wiseft_w50 (2v pure weight swap) vs w50 + 4v mix_2r2q_w65_35 TTA + signed difference maps (Delta = w50 - stock) in BOTH XY and XZ planes on two strictly unseen 20261223 vctomo scrolls (PHerc1447 8.64 um 116 keV & PHerc0211 9.36 um 113 keV), visually proving crest recovery on dropped sheets with crisp white Delta~0 in every inter-sheet air gap (zero bridging).
  • Direct Quantitative Surface Metrics on Unseen Non-Reserved 20261223 vctomo Scans (0 M7 train cubes on either scroll):
      - PHerc1447 20261223 (16 crops, 12,509 GT pts, 2-view TTA): Recall@0.30 rises 48.73% -> 51.13% (+2.41 pp pure weight swap) -> 54.81% (+6.08 pp w/ 4v mix); Crest p25 (dropout resilience) rises 0.0735 -> 0.0951 (+29%) -> 0.1189 (+62%); Sheet-vs-Gap Dice@0.30 rises 0.5746 -> 0.5903 (+1.57 pp) -> 0.6116 (+3.70 pp); Crest-Gap4 contrast rises 0.2353 -> 0.2397 -> 0.2442. (1-view no-TTA check matches wiseft_soup_eval.json: Recall@0.30 43.15% -> 45.35%, Crest p25 0.0137 -> 0.0306 [2.23x].)
      - PHerc0211 20261223 Cracks (16 crops, 2,313 GT pts, 2-view TTA): Recall@0.30 rises 53.48% -> 57.16% (+3.68 pp) -> 59.10% (+5.62 pp w/ 4v mix); Recall@0.50 rises 42.28% -> 44.83% (+2.55 pp) -> 46.13% (+3.85 pp); Crest p25 rises 0.0422 -> 0.0766 (+82%) -> 0.1057 (2.51x); Sheet-vs-Gap Dice@0.30 rises 0.6229 -> 0.6471 (+2.42 pp) -> 0.6544 (+3.15 pp); Crest-vs-Gap4 AUC rises 0.7592 -> 0.7718 (+1.26 pp).
      - Honest Trade-Off Disclosed: Raw Gap@+-4 mean rises slightly (+0.010 on PHerc1447, +0.014 on PHerc0211 for 2v w50) as faint missing sheets are recovered, while net Crest-Gap4 contrast, Sheet-vs-Gap Dice, and AUC all improve.
      - Controlled Downstream Tight-Wrap Gate (PHerc1545 133 um wraps, w16_m7_end2end_gate, identical ink backbones, swapping ONLY stock_m7 -> m7_vctomo_wiseft_w50): single-sheet axial localization jumps 3.46x (loc_ratio_self 46.3 -> 160.2; shared 86.0 -> 143.6) and adjacent-sheet bleed at +-133 um drops 40% (0.0515 -> 0.0309).
  • Downstream Impact of the 70.54 GB Corpus on Ink Models: Training across our v10 + v12 corpora lifted Swin3D solo human-mesh 3-scroll dev mean by +5.05 pp (0.7617 -> 0.8122), lifted our 3-scroll 0-train multi-scroll suite (0306B/0846A/0846B, v12 dev/selection suite) to 0.8010 u8 (+5.88 pp above rectoink16), and kept moat-protected blank PHerc0800 at >0.50 = 0.108% (v10 p99 = 0.01093, -61% vs v9).
  • Complete Programmatic Verification: All 10 Hugging Face .tar archives are SHA-256-pinned, with 23,619 audited coordinate rows passing audit_submission_compliance.py --strict-release --require-disclosure --allow-legal-gp-stage2-scrolls (PASSED=True, 0 violations).
```

### Field 6 — `Terms and Conditions` *(Required)*
- Check: **`[x] Yes, I agree`**
- *(License note: 100% of our training, cube-building, inference, HARMOS v2 alignment, and Reserved-Z guard code is publicly released under the permissive **MIT License** on GitHub; `w33_stage2_1451_mit_full.tar` and `pherc1545_garden_variety` shards are **MIT**; remaining curated weights and datasets derived from Vesuvius Challenge Open Data carry `CC BY-NC 4.0` with complete upstream attribution in [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md).)*

---

## Part 2: Non-Reserved `20261223 vctomo` XY & XZ Visual & Quantitative Proof

![SurfaceM7-vctomo vs Stock surface_m7_nnunet XY and XZ Comparison](progress_dec2026_assets/surfacem7_vctomo_xy_xz_comparison.png)

*Figure B1 — Direct side-by-side comparison on two strictly unseen, strictly non-reserved `20261223 vctomo` scans (`PHerc1447` `8.64 µm` `116 keV`, `z ∈ [13184, 13440]`, `+2,668 vx` safe; and `PHerc0211` `9.36 µm` `113 keV`, `z ∈ [7936, 8192]`, `+4,721 vx` safe; **zero** M7 training cubes on either scroll). Both XY and XZ cross-sections show continuous crest recovery on low-contrast wraps and cracks, while the signed difference maps (`Δ = w50 − stock`, Column 5) remain crisp white (`Δ ≈ 0`) across every inter-sheet air gap, confirming zero sheet bridging.*

### Verified Quantitative Summary (Unseen Non-Reserved `20261223 vctomo` & Tight-Wrap Downstream Gate)

| Unseen Non-Reserved Suite (`0` M7 Train Cubes) | Metric | Stock `surface_m7_nnunet` (`fold_0`, 2v) | Drop-In `m7_vctomo_wiseft_w50` (2v Pure Swap) | `m7_vctomo_wiseft_w50` + 4v `mix_2r2q_w65_35` (`v12.0`) |
| :--- | :--- | :---: | :---: | :---: |
| **`PHerc1447` `20261223155235`** (`8.64 µm`, `16` crops, `12,509` GT pts) | Recall@0.30 / Recall@0.50 | `48.73%` / `36.41%` | **`51.13%` (`+2.41 pp`)** / `37.17%` | **`54.81%` (`+6.08 pp`)** / **`38.02%`** |
| **`PHerc1447` `20261223155235`** | Crest Mean / **Crest p25** | `0.4002` / `0.0735` | `0.4145` / **`0.0951` (`+29.4%`)** | **`0.4320`** / **`0.1189` (`+61.8%`)** |
| **`PHerc1447` `20261223155235`** | Sheet-vs-Gap Dice@0.30 / Dice@0.50 / Soft Dice | `0.5746` / `0.4937` / `0.5114` | **`0.5903` (`+1.57 pp`)** / `0.5010` / `0.5216` | **`0.6116` (`+3.70 pp`)** / **`0.5078`** / **`0.5334`** |
| **`PHerc1447` `20261223155235`** | Crest − Gap4 Contrast / Gap4 Mean / AUC | `0.2353` / `0.1649` / `0.7351` | **`0.2397`** / `0.1748` *(+0.010)* / **`0.7385`** | **`0.2442`** / `0.1878` *(+0.023)* / **`0.7389`** |
| **`PHerc0211` `20261223201402`** (`9.36 µm`, `16` crack crops, `2,313` GT pts) | Recall@0.30 / Recall@0.50 | `53.48%` / `42.28%` | **`57.16%` (`+3.68 pp`)** / **`44.83%` (`+2.55 pp`)** | **`59.10%` (`+5.62 pp`)** / **`46.13%` (`+3.85 pp`)** |
| **`PHerc0211` `20261223201402`** | Crest Mean / **Crest p25** | `0.4126` / `0.0422` | `0.4444` / **`0.0766` (`+81.8%`)** | **`0.4587`** / **`0.1057` (`2.51×`)** |
| **`PHerc0211` `20261223201402`** | Sheet-vs-Gap Dice@0.30 / Dice@0.50 / AUC | `0.6229` / `0.5462` / `0.7592` | **`0.6471` (`+2.42 pp`)** / `0.5671` / **`0.7718`** | **`0.6544` (`+3.15 pp`)** / **`0.5766`** / `0.7710` |
| **`PHerc0211` `20261223201402`** | Crest − Gap4 Contrast / Gap4 Mean | `0.2714` / `0.1412` | **`0.2891` (`+0.0177`)** / `0.1553` *(+0.014)* | **`0.2904` (`+0.0190`)** / `0.1683` *(+0.027)* |
| **`PHerc1545` `2025` Tight `133 µm` Wraps** *(Controlled Wave-16 Downstream Gate, Identical Ink Backbones)* | Single-Sheet `loc_ratio_self` (`shared`) · Adjacent-Sheet `±133 µm` Bleed | `46.27` (`85.99`) · `0.0515` (`0.0326`) | **`160.24` (`3.46×`)** (`143.65`, `1.67×`) · **`0.0309` (`-40%`)** (`0.0252`, `-23%`) | — |

---

## Part 3: Complete `70.54 GB` Public Hugging Face Corpus Inventory (`0` Reserved Violations)

- **Drop-In `SurfaceM7-vctomo` Checkpoint:** [`codjjj/vesuvius2027-peel-first-v10`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v10) (`d847975af993d1ed7114ea799e7c93987fcaa63d`) -> `m7_vctomo_wiseft_w50.safetensors` (`409,421,552 B`, SHA-256 `1046c2e2651fb0435a745c2cbb5a9d243a6f02c3d1164831581ef71d3f7a0278`, exact `256` keys).
- **Base `v10_master_legal` Corpus (`66.85 GB` / `66,850,170,880 B`):** [`codjjj/vesuvius2027-peel-first-v10-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets) (`c6cccf379b8b4c09d976101bdbb81d8f0d08526e`).
- **Stage-2 `v12` Incremental Corpus (`3.69 GB` / `3,694,960,640 B`):** [`codjjj/vesuvius2027-peel-first-v12-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets) (`0ab28d5be95bedf1d876451593fb9c9e8b0f3e4c`).
- **Combined Footprint:** **`70.54 GB`** (`70,545,131,520 B` / `65.70 GiB`), **`10`** SHA-256-verified `.tar` archives, **`18,013`** items (`17,416` ink/blank shards + `597` `192³` multi-sheet M7 cubes), **`23,619`** audited rows in `training_disclosure_v12_unified.csv` (including `59` audited upstream legal GP sheets from MIT `AndreasHad04/kalamos@54271242` in [`config/upstream_kalamos_s_a_gp_sheets_59.csv`](../../config/upstream_kalamos_s_a_gp_sheets_59.csv)), and **`0` reserved-third violations**.

| HF Dataset Repo | Archive Filename | Size (GB) | Items | License | Highlights & Non-Reserved Audit |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `v10-datasets` | `train_v3p1_master_legal.tar` | `21.66` | `4,544` shards | `CC BY-NC 4.0` | `4,385` non-GP + `159` `PHerc0800` lower-2/3 blank (`+5,807 vx` margin); `0` violations |
| `v10-datasets` | `train_v4_vincentl065.tar` | `33.23` | `7,229` shards | `CC BY-NC 4.0` | Human/retraced `role == "reference"` shards (`0` GP scrolls); `0` violations |
| `v10-datasets` | `train_v4_gp_lower23_consensus_v2.tar` | `1.96` | `2,161` shards | `CC BY-NC 4.0` | `671` GP lower-2/3 (`8` scrolls @ `margin_z=512`) + `1,490` non-GP; `0` violations |
| `v10-datasets` | `train_v4_vctomo_0139_0814.tar` | `4.21` | `815` shards | `CC BY-NC 4.0` | Native `20261223*` `113 keV vctomo` human labels (`PHerc0139/0814`, `0` GP); `0` violations |
| `v10-datasets` | `w18_dreamskid_vctomo_subpix_v2_prize3d.tar` | `1.34` | `639` shards | `CC BY-NC 4.0` | Strictly `prize_3d == True` / `reserved_model == "no"` `Dreamskid/herculabels` sub-pixel `vctomo` (`0` GP); `0` violations |
| `v10-datasets` | `w18_legal_blank_vctomo.tar` | `0.57` | `273` shards | `CC BY-NC 4.0` | Legal lower-2/3 blank `vctomo` (`PHerc0268 [150]`, `PHerc0800 [123]`, `0` moat hits); `0` violations |
| `v10-datasets` | `m7_multisheet_vctomo_v1.tar` | `3.87` | `597` cubes | `CC BY-NC 4.0` | `192³` `20261223` multi-sheet cubes (`397` ROSSAAT sandwiched-gap + `200` ATLAS-15k; `273` GP lower-2/3 `>= +391 vx`); `0` violations |
| `v12-datasets` | `w33_stage2_1451_mit_full.tar` | `0.62` | `296` shards | **MIT** | `296` non-GP `PHerc1451` shards; `0` violations |
| `v12-datasets` | `w33_stage2_gp_dense_1447_0358.tar` | `1.28` | `610` shards | `CC BY-NC 4.0` | Legal lower-2/3 `PHerc1447 w060` (`204`, `+1,760 vx`) + excluded `w058` (`220`) & `PHerc0358` (`186`); `0` violations |
| `v12-datasets` | `w33_stage2_gp_inkonly_5scrolls.tar` | `1.79` | `849` shards | `CC BY-NC 4.0` / **MIT** (`47`) | Legal lower-2/3 PU ink-only (`0211 [382]`, `1218 [102]`, MIT `1545 [47]`, plus excluded `1447` unwrap & `0358`); `0` violations |
| **Combined Total** | **`10` Immutable `.tar` Archives** | **`70.54`** | **`18,013` items** | **`CC BY-NC 4.0` / MIT** | **`23,619` unified rows audited (`training_disclosure_v12_unified.csv`); `0` reserved violations** |

---

## Part 4: 10-Line PyTorch Streaming `DataLoader` + Drop-In `SurfaceM7-vctomo` & `ReservedZGuard`/`HarmosAlignV2` Guide

### 4.1 10-Line Streaming PyTorch `DataLoader` Directly from Hugging Face `.tar` Archives

```python
import io, tarfile, torch, numpy as np
from huggingface_hub import hf_hub_download
from torch.utils.data import IterableDataset, DataLoader

class VesuviusTarStream(IterableDataset):
    def __init__(self, repo_id, tar_name, is_m7_cube=False):
        self.path = hf_hub_download(repo_id=repo_id, filename=tar_name, repo_type="dataset")
        self.is_m7 = is_m7_cube
    def __iter__(self):
        with tarfile.open(self.path, "r") as tf:
            for m in tf:
                if not m.name.endswith(".npz"): continue
                d = np.load(io.BytesIO(tf.extractfile(m).read()), allow_pickle=False)
                x = torch.from_numpy(d["ct" if self.is_m7 else "ct_nat"]).float()       # (192,192,192) or (25,256,256)
                y = torch.from_numpy(d["label" if self.is_m7 else "ink_mask"]).long()   # {0,1,2} or {0,1}
                yield x, y, str(d["scroll"]), d["bbox_zyx"].tolist() if "bbox_zyx" in d else []

# Stream polarity-verified vctomo ink shards OR 192^3 multi-sheet M7 cubes in 1 line:
ink_loader = DataLoader(VesuviusTarStream("codjjj/vesuvius2027-peel-first-v10-datasets", "w18_dreamskid_vctomo_subpix_v2_prize3d.tar"), batch_size=4)
m7_loader  = DataLoader(VesuviusTarStream("codjjj/vesuvius2027-peel-first-v10-datasets", "m7_multisheet_vctomo_v1.tar", is_m7_cube=True), batch_size=1)
```

### 4.2 Drop-In `SurfaceM7-vctomo` Usage (2-View Weight Swap or 4-View Mixed-Contrast TTA)

```python
import torch
from vesuvius3d.geometry.surface_m7 import SurfaceM7Inference

# Drop-in replacement for scrollprize/surface_m7_nnunet (exact same 256-key ResEncUNet-L schema):
m7 = SurfaceM7Inference.from_checkpoint(
    "weights/m7_vctomo_wiseft_w50.safetensors",
    device="cuda", dtype=torch.bfloat16, slab="auto",
    tta=True, tta_views=4, contrast_mode="mix_2r2q_w65_35",  # or tta_views=2, contrast_mode="raw" for pure 2v swap
)
surf_prob_zyx = m7.predict_crop(ct_crop_256_uint8)  # (256, 256, 256) float32 in [0, 1] -> write directly to OME-Zarr / VC3D
```

### 4.3 Integrating `HarmosAlignV2` + `ReservedZGuard` into Any Training Pipeline

```python
import numpy as np
from vesuvius3d.data.harmos_align import HarmosAlignV2
from vesuvius3d.reserved_guard import ReservedZGuard

# 1. Sub-voxel non-rigid alignment (~0.11 vx median error) from 2025* nabu -> 20261223* vctomo:
harmos = HarmosAlignV2.from_json_file("PHerc1447_transform.json")
pts_vctomo_xyz = harmos.old_xyz_to_new_xyz(pts_2025_xyz, normal_old_xyz=normals_2025_xyz)

# 2. Fail-closed Reserved-Z Firewall (automatically checks exact HARMOS physical Z + -64 vx buffer across all 13 GP scrolls):
guard = ReservedZGuard()
audit = guard.check(
    scroll="PHerc1447", volume_id="20261223155235",
    z0=13184, z1=13440, y0=2432, y1=2688, x0=3328, x1=3584, margin_z=256,
)
# Raises ReservedRegionViolationError on ANY overlap with [z_reserved_start_level0 - margin_z, Z),
# any unregistered alternate scan of an eligible scroll, or any unrecognized scroll alias!
```

### 4.4 Full Training & Audit Reproduction Commands

```bash
# Re-verify all 23,619 unified training rows & all 40 base/trained weights (PASSED=True, 0 violations)
python scripts/audit_submission_compliance.py \
    --strict-release --require-disclosure --allow-legal-gp-stage2-scrolls \
    --unified-disclosure-csv training_disclosure_v12_unified.csv

# Reproduce multi-sheet 192^3 M7 cube generation & KL-anchored WiSE-FT fine-tuning
python scripts/build_m7_multisheet_vctomo_cubes.py --help
python scripts/train_m7_vctomo_lpai.py --help
```
