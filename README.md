# Vesuvius Challenge 2027 — Autonomous 3D Ink Detection & Monthly Progress Engine

- **Project Created:** `2026-12-26` (UTC+8)
- **Primary Sprint #1 (`15 Days`):** **`$150,000` 3D Ink Detection Prize** — Deadline **`2027-01-10 23:59 Pacific`** (`2027-01-11 15:59 CST`).
  - Detect ancient ink **directly inside 3D CT scroll volumes** (no segmentation/unwrapping dependency at inference!).
  - Input at inference: single 3D crop `<= 2.5 mm` per side (e.g., `256×256×256` voxels @ `9 µm`). Optional umbilicus file + simple overlapping crop blending allowed. Single fixed model/weights/settings across all evaluation scrolls (no per-scroll fine-tuning).
  - **STRICT NON-NEGOTIABLE ANTI-LEAK RULE:** For every eligible scroll (`13` scrolls listed in `docs/open_prizes_20261226.txt`), the **highest-z third** of the original `8–9 µm` volume (and the corresponding physical region in ALL other scans/reconstructions at any resolution) is **STRICTLY RESERVED FOR EVALUATION**. **ZERO** supervised training, fine-tuning, self-supervised pretraining, distillation, pseudo-labeling, or manual labels on reserved regions!
  - **Explicitly Permitted Pretrained Checkpoints & Data:** `DINOVOL` (HF), `ATLAS-15k` (`rev fabd0c5`, outside reserved regions), `reader-v3`, `reader-v4`, `ink_9um`, `m7` surface prediction model, third-party non-scroll backbones (ImageNet, etc.), and all scroll regions outside the reserved highest-z third.
  - **Release Condition:** Code, weights, training data coordinates, inference script, and writeup must be publicly released under an open license (MIT / Apache / CC BY-NC 4.0) by deadline.
- **Ongoing Open-Source Contributions (Monthly Progress Prizes):** Publish modular open-source advances in 3D ink detection, surface geometry, and inference speed for the Vesuvius Challenge community (deadlines: Jan 31, Feb 28, Mar 31... 2027).
- **Long-Term Moonshot (`2027-06-25 23:59 PT`):** **`$1,000,000` 2027 Grand Prize** (`$800k/$100k/$50k/$50k`) + **`$50,000` PHerc. Paris. 4 Title Prize**.
- **Authoritative Captured Rules:** [`docs/open_prizes_20261226.txt`](docs/open_prizes_20261226.txt) & [`docs/grand_prize_20261226.txt`](docs/grand_prize_20261226.txt).

---

## Reproducible 3D Ink Inference Quickstart

All inference dependencies are self-contained and require **Python `>= 3.12`**, **`zarr>=3.0`**, and `vc-delta3d>=0.1.0` for Zarr v3 `20261223*.vcd3d.zarr` CT volumes. The official exempt DINOvol backbone `g256_compassrope_qknorm_step_781000` is vendored in [`src/vesuvius3d/geometry/dinovol_backbone.py`](src/vesuvius3d/geometry/dinovol_backbone.py) under MIT/Apache-2.0 with **zero** external `dinovol_2` install required and `0.000e+00` numerical parity.

```bash
# 1. Install minimal inference dependencies (Python >= 3.12, zarr>=3.0, vc-delta3d>=0.1.0)
pip install -r requirements-infer.txt

# 2. Download & SHA-256 verify the exact 9 v12_champ checkpoints (3 upstream base + 6 trained/souped)
#    (Pass --group v11_required for v11.0 or --group v10_required for the frozen 8-file v10.0 baseline.)
python scripts/download_weights.py \
    --group v12_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Verify weight provenance & zero reserved-region overlap across all 23,619 unified training rows
#    (download training_disclosure_v12_unified.csv from codjjj/vesuvius2027-peel-first-v12-datasets;
#     omit --require-disclosure / --unified-disclosure-csv for a quick weights-only provenance check)
python scripts/audit_submission_compliance.py \
    --strict-release --require-disclosure --allow-legal-gp-stage2-scrolls \
    --unified-disclosure-csv training_disclosure_v12_unified.csv

# 4. Run single-crop (<= 2.5 mm) linear uint8 (u8_gamma=1.0) inference on a scroll or --z-roi reserved
#    --preset v12_champ + --weights-dir weights/ auto-wires all 9 checkpoints, chart_width=256,
#    m7_tta_views=4 (mix_2r2q_w65_35), zero-AF read-warp polarity-only write_focus_ckpt,
#    seam-free --blend-mode core_gaussian, and --preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4;
#    add --compile-models for selective Inductor acceleration (5.854 s/c on the moderate-density
#    512³ PHerc1447 verification cube incl. cold compile warmup; ~11–15 s/c on densely packed scrolls).
python scripts/infer_volume.py \
    --preset v12_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume <OME_ZARR_OR_S3_URL> \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --compile-models \
    --out outputs/PHerc1447_reserved.zarr
```

## December 2026 Highlights & Non-Reserved Visual Gallery

> **100% Strictly Non-Reserved:** Every figure below is rendered strictly from non-reserved lower-2/3 regions verified by [`ReservedZGuard`](src/vesuvius3d/reserved_guard.py) (`margin_z >= 256`; zero reserved highest-z-third pixels, crops, text, or coordinates).

### 1. Peel-First 3D `v12.0` — Non-Reserved Multi-Scroll Mesh-Free 3D Ink Gallery
- **December 2026 Progress Prize Entry A:** [`docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_A_PEELFIRST.md`](docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_A_PEELFIRST.md)
- Single `<= 2.5 mm` (`256³`) crop, zero global mesh/segmentation, 9 weights (zero `223M` Studio bloat), zero-install MIT [`dinovol_backbone.py`](src/vesuvius3d/geometry/dinovol_backbone.py), `Q4_FFT` weave canonicalization, chiral focal-stack scout, and $C^1$ `core_gaussian` OME-Zarr streaming (`seam_max_ratio = 1.0178`; `5.854 s/crop` compiled on the moderate-density `512³ PHerc1447` verification cube, `~11–15 s/crop` on densely packed scrolls like `PHerc0125`).

![Peel-First 3D v12.0 Non-Reserved Multi-Scroll Gallery](docs/release/progress_dec2026_assets/peelfirst_v12_multiscroll_gallery.png)

### 2. `SurfaceM7-vctomo` (`m7_vctomo_wiseft_w50`) XY + XZ Cross-Sections & `70.54 GB` Legal Corpus
- **December 2026 Progress Prize Entry B:** [`docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_B_SURFACEM7_CORPUS.md`](docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_B_SURFACEM7_CORPUS.md)
- Drop-in `256`-key replacement for stock `scrollprize/surface_m7_nnunet` trained on `597` legal multi-sheet `20261223 vctomo` cubes (`0` reserved violations), paired with our `70.54 GB` (`66.85 GB` `v10` + `3.69 GB` `v12` Stage-2; `23,619` audited rows, `0` violations) polarity-verified training corpus and fail-closed `ReservedZGuard` + `HarmosAlignV2` pipeline.

![SurfaceM7-vctomo vs Stock M7 XY and XZ Comparison](docs/release/progress_dec2026_assets/surfacem7_vctomo_xy_xz_comparison.png)

---

## Key Release Artifacts & Provenance
- **Locked Champion Roster (`v12_champ`, `9` weights, zero `223M` Studio; 3-scroll `0`-train dev suite **`0.8010 u8 / 0.8003 f32`** [`+3.70 pp` vs `v11_champ`, `+5.88 pp` vs `rectoink16`], `512³ |u1` `--compile-models` `0`-train **`w058 0.8224`** [`+2.22 pp` vs `v11_champ`, `d=0 0.8147`, `FPR@80 27.24%`], Stage-2 trained `w060 0.9344`, pooled `0.8751` [`seam_max_ratio 1.0178`, `5.854 s/c` on `512³ PHerc1447` / `~11–15 s/c` on dense scrolls like `PHerc0125`, `±4` OME-Zarr PASS], `PHerc0800_blank >0.50 = 0.108%`; see `HF_MODEL_CARD_v12.md` for full trade-offs incl. 64-crop `w058` & `PHerc0358`):** [`config/v12_champ_roster.json`](config/v12_champ_roster.json) *(archival releases: [`config/v11_champ_roster.json`](config/v11_champ_roster.json), [`config/v10_champ_roster.json`](config/v10_champ_roster.json), [`config/v9_champ_roster.json`](config/v9_champ_roster.json))*
- **Method Write-Up Draft:** [`docs/release/SUBMISSION_WRITEUP_DRAFT.md`](docs/release/SUBMISSION_WRITEUP_DRAFT.md)
- **Model & Dataset Cards:** [`docs/release/HF_MODEL_CARD_v12.md`](docs/release/HF_MODEL_CARD_v12.md) (`codjjj/vesuvius2027-peel-first-v12`) · [`docs/release/HF_DATASET_CARD_v12_stage2.md`](docs/release/HF_DATASET_CARD_v12_stage2.md) (`codjjj/vesuvius2027-peel-first-v12-datasets`) · [`docs/release/HF_MODEL_CARD_v11.md`](docs/release/HF_MODEL_CARD_v11.md) (`codjjj/vesuvius2027-peel-first-v11`) · [`docs/release/HF_MODEL_CARD_v10.md`](docs/release/HF_MODEL_CARD_v10.md) (`codjjj/vesuvius2027-peel-first-v10`) · [`docs/release/HF_DATASET_CARD_v10_master_legal.md`](docs/release/HF_DATASET_CARD_v10_master_legal.md) (`codjjj/vesuvius2027-peel-first-v10-datasets`)
- **Weight & Coordinate Provenance (SHA-256 Verified, `0` Reserved Overlap):** [`config/weights_provenance.json`](config/weights_provenance.json) (`20` upstream base weights) · [`config/v7_trained_weights_provenance.json`](config/v7_trained_weights_provenance.json) (`20` trained/souped checkpoints + `27` Stage-1/Stage-2 WiSE-FT parents + `4` audited `SAFE_FOR_KD` Paranke teachers + `v12_stage2`/`v4_master`/`w18`/`m7_597`/`upstream_kalamos_s_a` disclosures; **`23,619`** unified verified rows) · [`config/upstream_kalamos_s_a_gp_sheets_59.csv`](config/upstream_kalamos_s_a_gp_sheets_59.csv) (`59` legal lower-2/3 GP sheets in upstream MIT `kalamos_s_a`, `0` violations)
- **Programmatic Reserved-Z Guard:** [`src/vesuvius3d/reserved_guard.py`](src/vesuvius3d/reserved_guard.py) · [`configs/eligible_scrolls.json`](configs/eligible_scrolls.json)
- **Licenses:** Code [`LICENSE`](LICENSE) (MIT) · Weights & Training Data [`DATA_AND_WEIGHTS_LICENSE.md`](DATA_AND_WEIGHTS_LICENSE.md) (`CC BY-NC 4.0`, incl. `Dreamskid/herculabels` `CC BY-NC 4.0` & Paranke KD teachers `CC BY-NC 4.0`)
