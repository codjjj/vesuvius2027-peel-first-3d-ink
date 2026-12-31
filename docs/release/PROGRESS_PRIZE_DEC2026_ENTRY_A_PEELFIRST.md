# Vesuvius Challenge — December 2026 Monthly Progress Prize Submission (Entry A)

> **Contribution Title:** **Peel-First 3D `v12.0`: Segmentation-Free 3D Ink Detection, Zero-Install MIT `dinovol_backbone.py`, $C^1$ `core_gaussian` OME-Zarr Streaming Engine, `Q4_FFT` Weave Canonicalization & Chiral Focal-Stack Scout**  
> **Deadline:** `2026-12-31 23:59 PT` (`2027-01-01 15:59 CST`)  
> **Official Form:** [`https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform`](https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform)  
> **Splitting Rationale (Per Official Rule):** Per the Progress Prize guidelines (*"More substantial contributions (new methods, models or datasets) should each be submitted separately"*), we submit **Entry A** (this document: the Peel-First 3D `v12.0` ink detection architecture, zero-install `dinovol_backbone.py`, `Q4_FFT` weave canonicalizer, chiral focal-stack scout, and $C^1$ OME-Zarr streaming engine) separately from **Entry B** ([`PROGRESS_PRIZE_DEC2026_ENTRY_B_SURFACEM7_CORPUS.md`](PROGRESS_PRIZE_DEC2026_ENTRY_B_SURFACEM7_CORPUS.md): the drop-in `SurfaceM7-vctomo` multi-sheet localizer and the `70.54 GB` polarity-verified legal `20261223 vctomo` training corpus).  
> **Strict Non-Reserved Compliance:** Zero reserved highest-z-third renders, crops, text, or coordinates appear anywhere in this document, its linked figures, or the public repository.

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
Public MIT GitHub Repository (release tag v12.0 @ 4c64d93):
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink

Public Model Weights — Peel-First 3D v12.0 (4 new Round-2 runtime readers + 14 Stage-2 lineage parents, CC BY-NC 4.0):
https://huggingface.co/codjjj/vesuvius2027-peel-first-v12

Archival Immutable Baselines (v11.0 & frozen v10.0, CC BY-NC 4.0):
https://huggingface.co/codjjj/vesuvius2027-peel-first-v11
https://huggingface.co/codjjj/vesuvius2027-peel-first-v10

Visual Evidence Gallery (100% Non-Reserved Multi-Scroll Plates) & Technical Write-Up:
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink/blob/main/docs/release/progress_dec2026_assets/peelfirst_v12_multiscroll_gallery.png
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink/blob/main/docs/release/SUBMISSION_WRITEUP_DRAFT.md
https://github.com/codjjj/vesuvius2027-peel-first-3d-ink/blob/main/docs/release/HF_MODEL_CARD_v12.md
```

### Field 5 — `What is your contribution? Please mention (1) Which scroll data did you work on for this submission? (2) How does it substantially increase the probability of yourself or someone else reading those scrolls or others? (3) What does it enable that was not possible before? (4) What evidence have you provided for this?` *(Required — copy-paste ready)*

```text
We are submitting Peel-First 3D v12.0 (--preset v12_champ), a fully open-source, modular, segmentation-free 3D ink detection system and OME-Zarr inference engine released under MIT (code) and CC BY-NC 4.0 (weights). Alongside the full 3D pipeline, this release ships four reusable open-source building blocks that drop cleanly into any Vesuvius Challenge workflow:
  • Standalone zero-install MIT/Apache-2.0 DINOvol loader (src/vesuvius3d/geometry/dinovol_backbone.py, 969 LOC) matching upstream scrollprize/g256_compassrope_qknorm_step_781000 & AtlasMiniH with 0.000e+00 numerical parity in fp32/bf16 and ZERO external dinovol_2 or einops install (runs natively on Python 3.12+ / PyTorch 2.3+ / zarr>=3.0 / vc-delta3d).
  • Vectorized Q4_FFT Papyrus Weave Canonicalizer (src/vesuvius3d/geometry/weave_canonical.py, 527 LOC): uses an isotropic 4-fold 2D FFT moment across central slices to align rotated papyrus fibers (>=8 deg) in-plane before scoring, with zero retraining.
  • Solved AutoFocus Read-Warp Paradox + Zero-Training Chiral Focal-Stack Scout + Pre-Band Photometry (chiral_nopf_b27_log60): removes AutoFocus depth drift on unseen wraps (focus_ckpt=null), routes autofocus3d_v2 strictly to polarity-only rescue (including automatic no-umbilicus fallback), snaps focus across [-2.5, 0, +2.5] vx via cross-family chiral agreement, and eliminates the linear uint8 quantization cliff on faint strokes without inflating blank false positives.
  • Production SinglePassVolumeRunner (src/vesuvius3d/pipeline/single_pass_volume.py & scripts/infer_volume.py): crash-safe multi-GPU Z-sharded .vcd3d.zarr (Zarr v3) -> OME-Zarr v0.4 streaming with C1-continuous core_gaussian overlap blending (eliminating k*128 tile seams: seam_max_ratio 2.787 -> 1.0178) and selective torch.compile (--compile-models, 0 graph breaks; 5.854 s/crop on the moderate-density 512^3 PHerc1447 verification cube incl. cold warmup, and ~11-15 s/crop on densely packed scrolls with higher sheet counts per crop such as PHerc0125).

(1) Scroll Data Worked On (100% Non-Reserved Lower-2/3 & Non-GP Scrolls Only):
We developed and validated across both 113 keV (9.362 um) and 116 keV (8.640 um) scans spanning original 2025* nabu and new 20261223* vc_tomography (.vcd3d.zarr) reconstructions, strictly obeying the Reserved-Z Firewall (zero pixels from the highest-z third of any of the 13 eligible Grand Prize scrolls; 0 violations across all 23,619 audited training rows):
  • Non-GP & 0-train multi-scroll evaluation: PHerc0306B (8.64 um, 116 keV), PHerc0846A & PHerc0846B (9.36 um, 113 keV) — 0 training shards across v10/v11/v12 (one-shot blind Lockbox at v10.0-freeze; transparently disclosed as v12's 0-train dev/selection suite) — plus PHerc1451 (296 MIT shards added in v12 Stage-2).
  • Non-reserved lower-2/3 GP scroll evaluation: PHerc1447 (20261223155235 & 20250521151220, z<=13824, +2,284 vx below reserved; w058 strictly 0-train vs w060 Stage-2 trained), PHerc0358 (20261223203033 & 20250821151737, z<=9472, 0 v12 training shards), PHerc0211 (20261223201402 vertical cracks, z<=9088, Stage-2 PU trained), PHerc1545 (20250821151648 tight 133 um wraps, z<=7552, 47 MIT PU shards), PHerc0826 (20250821151701 3:1 flattened grazing + steep folds, z<=9728, 0 training shards lineage-wide), and PHerc0800 (moat-protected confirmed-blank false-positive control, z in [11500, 14000), 0 moat training rows).
  • All public visuals and reported numbers are 100% strictly non-reserved.

(2) How It Substantially Increases the Probability of Reading These Scrolls & Others:
  • Single-sheet 3D ink recovery without waiting for a global segmentation: Peel-First 3D locally peels physical single-sheet charts inside each <=2.5 mm (256^3) crop (4-view mixed-contrast SurfaceM7-vctomo + AtlasMiniH dropout rescue + wide 256-px anti-needle foliation), canonicalizes weave orientation (Q4_FFT), scores both forward and reverse depth orientations across 5 backbones spanning 3 independent architecture families (Nestor ResNet3D-50 FPN 2-ch & 1-ch, Koine 3D-stem U-Net witness pair incl. MIT rectina_m4, and 2-ch Swin3D — zero 223M Studio bloat at inference), and writes razor-thin single-sheet ink (FWHM 38.1-41.1 um, far-sheet bleed_far8 = -0.0038) directly into VC3D-compatible linear uint8 OME-Zarr v0.4 volumes.
  • Strong false-positive suppression & cross-scroll generalization: Forward/reverse chirality veto + 3-family geometric consensus + clean-teacher Round-2 distillation keep confirmed-blank PHerc0800 at p99 = 0.02345 (>0.50 = 0.108%) while recovering legible Greek strokes across vertical cracks (PHerc0211), crumpled folds (PHerc0358), tight 133 um wraps (PHerc1545), and 3:1 grazing folds (PHerc0826).
  • Immediate reuse by other teams: Any team can import dinovol_backbone.py (fixing Python 3.12 / zarr>=3.0 DINOvol breakage), wrap their own 2D/3D ink reader with Q4_FFT weave canonicalization + chiral focal-stack scouting, or run SinglePassVolumeRunner with C1 core_gaussian tiling to stream whole-scroll Zarr v3 volumes into VC3D without tile seams.

(3) What It Enables That Was Not Possible Before:
  • Zero-Studio 3D ink accuracy that beats much heavier 2D/3D baselines in production linear uint8 while eliminating 223M Studio bloat: 9 total weight files (no 223M Studio model at inference), running compiled at 5.854 s/crop on the moderate-sheet-density 512^3 PHerc1447 verification cube (and ~11-15 s/crop on densely packed scrolls with more peeled sheets per crop such as PHerc0125, vs 15.22 s/c for rectoink16, 27.88 s/c for gbm_v2p8, and 19.5-31.3 s/c for 223M Studio ensembles; prepass blank-sheet skipping and further compiled streamlining are planned for v13).
  • Solving the linear uint8 faint-stroke quantization cliff without thick-slab bleed: chiral_nopf_b27_log60 pre-band photometry reduces PHerc0306B FPR@80 from 100% -> 49.4% under strict u8_gamma=1.0 linear quantization while keeping single-sheet FWHM <= 41.1 um.
  • Drop-in Python 3.12+ / Zarr v3 (.vcd3d.zarr) DINOvol + AtlasMiniH + OME-Zarr v0.4 execution with zero external dinovol_2 install and seam-free multi-GPU crash-resumable Z-sharding (--worker i --workers N --resume).

(4) Evidence Provided (All Verified, Public & Non-Reserved):
  • Multi-Scroll Non-Reserved Visual Gallery (docs/release/progress_dec2026_assets/peelfirst_v12_multiscroll_gallery.png): 5-scroll side-by-side raw CT, GT/2D reference, mesh-free Peel-First v12.0 linear uint8 output, and XZ cross-sheet localization across PHerc1447 (512^3 |u1 0-train w058), PHerc0211 (cracks), PHerc0358 (crumpled folds), PHerc1545 (133 um tight wraps), and PHerc0826 (3:1 grazing + steep folds).
  • Quantitative Multi-Scroll Benchmarks (all linear uint8 u8_gamma=1.0, standard +-2 eval slab; declared organizer slab +-4 in .zattrs):
      - 3-Scroll 0-Train Multi-Scroll Suite (PHerc0306B / PHerc0846A / PHerc0846B; 0 train shards across v10/v11/v12; transparently disclosed as v12 dev/selection suite): v12_champ = 0.8010 u8 / 0.8003 f32 (0306B: 0.7469, 0846A: 0.7094, 0846B: 0.9467; AP 0.5524; FWHM 40.9 um) — +3.70 pp vs v11_champ (0.7640), +2.62 pp vs v10_champ (0.7748), and +5.88 pp vs external rectoink16 (0.7422 u8 at 15.22 s/c).
      - Historical One-Shot Virgin Blind Lockbox (frozen v10.0-freeze @ 6e780e3, 0306B/0846A/0846B): v10_champ = 0.7748 u8 / AP 0.5310 / FWHM 39.9 um / 6.22 s/c, beating rectoink16 (+3.26 pp u8 AUC, 2.4x faster) and gbm_v2p8 (+5.68 pp u8 AUC, 4.5x faster).
      - Whole-Volume 512^3 |u1 End-to-End CLI Verification (PHerc1447 20261223, 125 crops, moderate sheet density, --preset v12_champ --compile-models, OME-Zarr v0.4 PASS): 0-train w058 = 0.8224 (+2.22 pp vs v11_champ 0.8002, d=0 surf 0.8147, FPR@80 27.24%), Stage-2 trained w060 = 0.9344, pooled = 0.8751 (AP 0.8422, FPR@80 16.75%, FWHM 41.1 um, bleed_far8 = -0.0038, seam_max_ratio = 1.0178, 5.854 s/crop on this moderate-density cube; densely packed scrolls such as PHerc0125 with more peeled sheets per crop run at ~11-15 s/crop in v12.0).
      - 4-Scroll Hard-Physics Stress (w42c_stress_v12j, all non-reserved): PHerc0211 cracks AUC vs 2D argus-v3 = 0.9714 (FWHM 34.3 um self / 43.2 um ref, loc 257.5); PHerc0358 folds FWHM 38.5 um (loc 288.1, b56 0.0026; 2-vol human u8_ms = 0.9159); PHerc1545 133 um wraps FWHM 47.9 um (adj14 0.0483); PHerc0826 grazing all_voxels >0.50 = 0.53%, GT surface >0.50 = 0.172%; PHerc0800_blank p99 = 0.02345 (>0.50 = 0.108%).
  • Transparently Disclosed Trade-Offs (Honesty Check): On the 64-crop eval_u3 PHerc1447 w058 subset, v12_champ (0.8141/0.8285) trails archived v11_champ (0.8322/0.8528) despite winning +2.22 pp on the dense stitched 512^3 w058 cube; on PHerc0358 2-vol, v12_champ (0.9159, FPR@80 10.15%) trails v11_champ (0.9284, FPR@80 2.62%) while sharpening FWHM (41.0 -> 38.1 um); and per-crop throughput scales with sheet density (~5.85 s/crop compiled on the moderate-density 512^3 PHerc1447 cube vs ~11-15 s/crop on densely packed scrolls like PHerc0125, with prepass blank-sheet skipping + compiled streamlining planned for v13). Both v11.0 and frozen v10.0 remain immutably published and reproducible via --preset v11_champ / --preset v10_champ.
  • Single-command verification: Full SHA-256 weight manifest, programmatic compliance audit (audit_submission_compliance.py --strict-release -> PASSED=True, 0 violations across 23,619 rows), and unit test suite are included in the MIT repo.
```

### Field 6 — `Terms and Conditions` *(Required)*
- Check: **`[x] Yes, I agree`**
- *(License note: 100% of our repository code, including `dinovol_backbone.py`, `weave_canonical.py`, `peel_first_3d.py`, `single_pass_volume.py`, and `infer_volume.py`, is already publicly released under the permissive **MIT License** on GitHub; trained weights derived from Vesuvius Challenge Open Data carry `CC BY-NC 4.0` with full upstream attribution in [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md).)*

---

## Part 2: Non-Reserved Multi-Scroll Visual Gallery

![Peel-First 3D v12.0 Non-Reserved Multi-Scroll Gallery](progress_dec2026_assets/peelfirst_v12_multiscroll_gallery.png)

*Figure A1 — Strictly non-reserved lower-2/3 multi-scroll verification of Peel-First 3D `v12.0` (`--preset v12_champ`, `9` weights, zero `223M` Studio, linear `uint8` `u8_gamma=1.0`, $C^1$ `core_gaussian` blend). Every rendered crop passes `ReservedZGuard(margin_z >= 256)` with zero reserved-third pixels: `PHerc1447` (`+2,284 vx` safe), `PHerc0211` (`+3,825 vx` safe), `PHerc0358` (`+281 vx` safe), `PHerc1545` (`+6,422 vx` safe), and `PHerc0826` (`+1,552 vx` safe).*

---

## Part 3: Reusable Modular Open-Source Components & Reproducible Quickstart

| Reusable Module (MIT) | File Path | What Community Teams Can Drop In Immediately |
| :--- | :--- | :--- |
| **Zero-Install DINOvol Backbone** | [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) (`969` LOC) | Loads official exempt `g256_compassrope_qknorm_step_781000` & `AtlasMiniH` with `0.000e+00` parity in `fp32`/`bf16` and **zero** external `dinovol_2` or `einops` dependency on Python `3.12+` / `zarr>=3.0`. |
| **`Q4_FFT` Weave Canonicalizer** | [`src/vesuvius3d/geometry/weave_canonical.py`](../../src/vesuvius3d/geometry/weave_canonical.py) (`527` LOC) | Estimates 4-fold papyrus weave angle (`theta4`) & 2-fold recto fiber orientation (`theta2`) via isotropic Tukey-windowed 2D FFT; rotates diagonal sheets (`>= 8°`, bicubic) before *any* 2D/3D ink reader. |
| **Chiral Peel-First 3D Pipeline** | [`src/vesuvius3d/pipeline/peel_first_3d.py`](../../src/vesuvius3d/pipeline/peel_first_3d.py) | Local wide-chart (`256`-px) anti-needle sheet peeling (`extrap_clamp_vx=3.5`), polarity-only `AutoFocus3D` + no-umbilicus fallback, zero-training 3-offset chiral focal scout, 3-family geometric fusion, and `chiral_nopf_b27_log60` pre-band photometry. |
| **$C^1$ `core_gaussian` OME-Zarr Engine** | [`src/vesuvius3d/pipeline/single_pass_volume.py`](../../src/vesuvius3d/pipeline/single_pass_volume.py) & [`scripts/infer_volume.py`](../../scripts/infer_volume.py) | Streams Zarr v3 `.vcd3d.zarr` volumes into VC3D-ready linear `uint8` OME-Zarr v0.4 with crash-safe multi-GPU Z-sharding (`--worker i --workers N --resume`), seam-free $C^1$ `core_gaussian` tiling (`seam_max_ratio = 1.0178`), and selective `torch.compile` (`0` graph breaks). |

### Exact 4-Command Reproducible Quickstart (Python `>= 3.12`, `zarr>=3.0`, CUDA GPU)

```bash
# 1. Clone MIT repository (release v12.0 @ 4c64d93) and install inference dependencies
git clone https://github.com/codjjj/vesuvius2027-peel-first-3d-ink.git
cd vesuvius2027-peel-first-3d-ink
pip install -r requirements-infer.txt

# 2. Download & SHA-256 verify the exact 9 v12_champ checkpoints (zero 223M Studio)
python scripts/download_weights.py \
    --group v12_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Verify weight provenance & zero reserved-region overlap
python scripts/audit_submission_compliance.py --strict-release

# 4. Run segmentation-free <=2.5 mm 3D ink detection on any non-reserved Z-range
#    (Outputs VC3D-compatible linear uint8 OME-Zarr v0.4 with +-4 preferred slab metadata)
python scripts/infer_volume.py \
    --preset v12_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --scroll PHerc1447 --voxel-um 8.640 --z-range 13312:13824 \
    --compile-models \
    --out outputs/PHerc1447_nonreserved_sample.zarr
```

---

## Part 4: Verified Quantitative Summary & Honest Scope Table

| Benchmark Suite | Scope / Training Disclosure | `Peel-First v12.0` (`9` w, zero-Studio) | Archival `v11.0` (`9` w) | Frozen `v10.0` (`8` w) | External `rectoink16` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **3-Scroll `0`-Train Suite (`0306B / 0846A / 0846B`)** | `0` train shards across `v10/v11/v12` (`v12` dev/selection suite; blind one-shot at `v10.0-freeze`) | **`0.8010 u8`** (`0.7469 / 0.7094 / 0.9467`) · `f32 0.8003` · `AP 0.5524` · `FWHM 40.9 µm` | `0.7640 u8` | `0.7748 u8` (`AP 0.5310`, `39.9 µm`, `6.22 s/c`) | `0.7422 u8` (`f32 0.7903`, `AP 0.5013`, `15.22 s/c`) |
| **Whole-Volume `512³ \|u1` CLI (`PHerc1447 2026`, `125` crops)** | **`0`-train `w058`** (`19,069` pts) + Stage-2 trained `w060` (`16,434` pts); `z ∈ [13312, 13824]` (`+2,284 vx` safe); moderate sheet density | **`w058: 0.8224`** (`d=0 0.8147`, `FPR@80 27.24%`) · `w060: 0.9344` · Pooled `0.8751` (`FWHM 41.1 µm`, `seam 1.0178`, **`5.854 s/c`** on this cube; `~11–15 s/c` on dense scrolls like `PHerc0125`) | `w058: 0.8002` · `w060: 0.9176` · Pooled `0.8561` (`seam 1.0118`, `4.757 s/c` on `1447`) | `w058: 0.8190` *(eager)* · Pooled `0.8624` *(compiled, `3.956 s/c` on `1447`)* | — |
| **64-Crop `eval_u3` `PHerc1447` (`2026 / 2025`)** | `w058`: `0` train (evaluated in selection); `w060`: Stage-2 trained in `v12` | `w058: 0.8141 / 0.8285` *(trade-off disclosed)* · `w060: 0.9326 / 0.9273` | **`w058: 0.8322 / 0.8528`** · `w060: 0.9132 / 0.8856` | **`w058: 0.8327 / 0.8491`** · `w060: 0.9040 / 0.8732` | — |
| **`PHerc0358` 2-Vol `9.362 µm` (Human GT)** | `0` `v12` train shards (Stage-2 val/dev suite) | `0.9159 u8_ms` · `FPR@80 10.15%` · **`FWHM 38.1 µm`** | **`0.9284 u8_ms`** · **`FPR@80 2.62%`** · `FWHM 41.0 µm` | `2026: 0.9083` · `FPR@80 8.92%` | — |
| **`PHerc0211_2026_cracks`** | Non-reserved `z ∈ [7680, 9088]` (`+3,825 vx` safe); `382` Stage-2 PU shards | **`AUC vs 2D argus-v3 = 0.9714`** (`d=0 0.9187`, `r=0.735`, `FWHM 34.3 µm` self / `43.2 µm` ref, `loc 257.5`) | `0.9619` (`d=0 0.9045`) | `0.9402` (`FWHM 35.0 µm`) | — |
| **`PHerc1545_2025_tight133um`** | Non-reserved `z ∈ [5504, 7552]` (`+6,422 vx` safe); `47` MIT Stage-2 PU shards | `FWHM 47.9 µm` · `adj_133µm 0.0483` · `>0.50 2.31%` | `FWHM 46.2 µm` · `adj_133µm 0.0489` | **`FWHM 42.7 µm`** · **`adj_133µm 0.0238`** | — |
| **`PHerc0826_2025_grazing`** | Non-reserved `z ∈ [3328, 9728]` (`+1,552 vx` safe); **`0` train lineage-wide** | `all_vx p99 0.290` (`>0.50 0.53%`), `GT surf >0.50 0.172%`, `steep_fold p99 0.192` | `steep_fold p99 0.177`, `grazing p99 0.326` | `all_vx p99 0.204` (`>0.50 0.36%`) | — |
| **`PHerc0800_blank`** | Confirmed-blank moat `[11500, 14000)` (`0` moat train) | `p99 = 0.02345` · **`>0.50 = 0.108%`** | `p99 = 0.01530` | **`p99 = 0.01093`** | — |

### Exact 9-File `v12_champ` Runtime Manifest (SHA-256 Verified)
See [`docs/release/HF_MODEL_CARD_v12.md`](HF_MODEL_CARD_v12.md) and [`config/v12_champ_roster.json`](../../config/v12_champ_roster.json) for full SHA-256 hashes and the 14 Stage-2 parent lineage files hosted at [`codjjj/vesuvius2027-peel-first-v12`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v12).
