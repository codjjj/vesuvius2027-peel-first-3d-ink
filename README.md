# Vesuvius Challenge 2027 — Peel-First 3D (`v13.0`) Ink Detection

Official submission repository for the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize** (deadline **`2027-01-10 23:59 Pacific`**): segmentation-free, single-crop (`<= 2.5 mm` / `256³`) 3D ink detection directly on CT scroll volumes, using one fixed model, one fixed set of 9 weights, and one fixed set of settings across all 13 evaluation scrolls.

### Submission Links & Organizer Quick-Access

| Artifact | Direct Link / Exact Location | Notes |
| :--- | :--- | :--- |
| **Inference Script & All-13-Scrolls Runbook** | [`scripts/infer_volume.py`](scripts/infer_volume.py) · [`docs/release/RUN_ALL_13_SCROLLS.md`](docs/release/RUN_ALL_13_SCROLLS.md) · [`Dockerfile`](Dockerfile) | `--preset v13_champ --compile-models`; all 13 `--umbilicus` files bundled in [`config/umbilicus/`](config/umbilicus/) |
| **Preferred Rendering Slab** | **`±8` voxels centered on the recto** (`--preferred-slab-offsets=-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8`) | Linear `uint8` (`u8_gamma=1.0`) OME-Zarr v0.4; offsets written automatically into `.zattrs` |
| **Method Write-Up & Model Card** | [`docs/release/SUBMISSION_WRITEUP_DRAFT.md`](docs/release/SUBMISSION_WRITEUP_DRAFT.md) · [`docs/release/HF_MODEL_CARD_v13.md`](docs/release/HF_MODEL_CARD_v13.md) | Locked spec [`config/v13_champ_roster.json`](config/v13_champ_roster.json) |
| **Model Weights (`v13.0` + Shared Bases, `CC BY-NC 4.0`)** | [`codjjj/vesuvius2027-peel-first-v13`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v13) · [`v12`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v12) · [`v10`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v10) *(archival [`v11`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v11))* | 1-command SHA-256 verified fetch: `scripts/download_weights.py --group v13_required` (`9` files) |
| **All Training Data & Coordinate Disclosure (`73.22 GB`, `30,563` rows, `0` violations)** | [`codjjj/vesuvius2027-peel-first-v13-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v13-datasets) (`2.67 GB` + **`training_disclosure_v13_unified.csv`**) · [`v12-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets) (`3.69 GB`) · [`v10-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets) (`66.85 GB`) | Programmatic guard [`src/vesuvius3d/reserved_guard.py`](src/vesuvius3d/reserved_guard.py) + [`scripts/audit_submission_compliance.py`](scripts/audit_submission_compliance.py) |
| **Training & Dataset-Build Scripts** | [`scripts/build_v13_peeled_ink_dual.py`](scripts/build_v13_peeled_ink_dual.py) · [`scripts/train_m7_vctomo_lpai.py`](scripts/train_m7_vctomo_lpai.py) · [`scripts/train_nestor_af_lpai.py`](scripts/train_nestor_af_lpai.py) · [`scripts/build_submission_disclosure.py`](scripts/build_submission_disclosure.py) | Code MIT ([`LICENSE`](LICENSE)); weights & datasets `CC BY-NC 4.0` ([`DATA_AND_WEIGHTS_LICENSE.md`](DATA_AND_WEIGHTS_LICENSE.md)) |

### Rule Compliance Summary
- **Single 3D Crop `<= 2.5 mm`:** `256×256×256` voxels at `8.640–9.362 µm` (`2.212–2.397 mm`, auto-shrinking on coarser scans), zero segmentation/mesh dependency, optional `--umbilicus` (Exception 1) and seam-free `--blend-mode core_gaussian` overlap blending (Exception 2) only.
- **Zero Reserved-Region Overlap:** Programmatically verified across all **`30,563`** unified disclosure rows (`margin_z >= 256`, `0` violations across original `2025*`, `20261223* vctomo` via HARMOS v2 physical Z mapping, and every alternate scan in [`configs/eligible_scrolls.json`](configs/eligible_scrolls.json)).
- **Explicitly Permitted Upstream Assets Only:** `DINOVOL` (HF), `ATLAS-15k@fabd0c5` (non-reserved surface-only), `surface_m7_nnunet`, `ink_9um`, MIT `rectina_m4` / `kalamos_s_a` (`59` verified legal lower-2/3 GP sheets disclosed) / `clean_aff18_open_v1_1`, and legal lower-2/3 scroll data. Authoritative rules snapshot: [`docs/open_prizes_20261226.txt`](docs/open_prizes_20261226.txt).

---

## Reproducible 3D Ink Inference Quickstart (`v13.0` / `--preset v13_champ`)

All inference dependencies are self-contained and require **Python `>= 3.12`**, **`zarr>=3.0`**, and `vc-delta3d>=0.1.0` for Zarr v3 `20261223*.vcd3d.zarr` CT volumes (see also the verified CUDA 12.6 [`Dockerfile`](Dockerfile)). The official exempt DINOvol backbone `g256_compassrope_qknorm_step_781000` is vendored in [`src/vesuvius3d/geometry/dinovol_backbone.py`](src/vesuvius3d/geometry/dinovol_backbone.py) under MIT/Apache-2.0 with **zero** external `dinovol_2` install required and `0.000e+00` numerical parity.

```bash
# 1. Install minimal inference dependencies (Python >= 3.12, zarr>=3.0, vc-delta3d>=0.1.0)
pip install -r requirements-infer.txt

# 2. Download & SHA-256 verify the exact 9 v13_champ checkpoints (3 upstream base + 6 trained/souped)
#    (Archival releases remain selectable via --group v12_required, --group v11_required, or --group v10_required.)
python scripts/download_weights.py \
    --group v13_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Verify weight provenance & zero reserved-region overlap across all 30,563 unified training rows
#    (download training_disclosure_v13_unified.csv from codjjj/vesuvius2027-peel-first-v13-datasets;
#     omit --require-disclosure / --unified-disclosure-csv for a quick weights-only provenance check)
python scripts/audit_submission_compliance.py \
    --strict-release --require-disclosure --allow-legal-gp-v13-scrolls \
    --unified-disclosure-csv training_disclosure_v13_unified.csv

# 4. Run single-crop (<= 2.5 mm) linear uint8 (u8_gamma=1.0) inference on a scroll or --z-roi reserved
#    --preset v13_champ + --weights-dir weights/ auto-wires all 9 locked checkpoints, step=144,
#    primary-only peeling (no-aux), m7_v2b_w40 4-view mixed-contrast TTA, 21M Paranke-Slim-3D,
#    seam-free --blend-mode core_gaussian, and --preferred-slab-offsets=-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8
#    (archival v12_champ / v11_champ use --preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4);
#    add --compile-models for selective Inductor acceleration (4.660 s/c on 512³ PHerc1447 incl. 2x cold warmup;
#    5.663 s/c on dense PHerc0125 — ~2x faster whole-scroll runtime than v12.0!).
python scripts/infer_volume.py \
    --preset v13_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume <OME_ZARR_OR_S3_URL> \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --umbilicus config/umbilicus/PHerc1447.json \
    --compile-models --resume \
    --out outputs/PHerc1447_reserved.zarr
```

> **Always pass `--umbilicus`.** It tells the model which side of each sheet is written; without it the side is guessed from the CT, which lost 1.1 points of AUC on PHerc0358 and 4.3 on PHerc0846A in our tests. Files for all 13 scrolls are in `config/umbilicus/`. Commands for every scroll, multi-GPU use, z-ranges and running times: [`RUN_ALL_13_SCROLLS.md`](docs/release/RUN_ALL_13_SCROLLS.md).

## Highlights & Non-Reserved Visual Gallery

> **100% Strictly Non-Reserved:** Every figure below is rendered strictly from non-reserved lower-2/3 regions verified by [`ReservedZGuard`](src/vesuvius3d/reserved_guard.py) (`margin_z >= 256`; zero reserved highest-z-third pixels, crops, text, or coordinates).

### 1. Peel-First 3D (`v13.0` / `v12.0`) — Non-Reserved Multi-Scroll Mesh-Free 3D Ink Gallery
- **December 2026 Progress Prize Entry A:** [`docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_A_PEELFIRST.md`](docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_A_PEELFIRST.md)
- Single `<= 2.5 mm` (`256³`) crop, zero global mesh/segmentation, 9 weights (zero `223M` Studio bloat), zero-install MIT [`dinovol_backbone.py`](src/vesuvius3d/geometry/dinovol_backbone.py), `Q4_FFT` weave canonicalization, chiral focal-stack scout, and $C^1$ `core_gaussian` OME-Zarr streaming (`v13_champ`: 3-scroll `0`-train mean **`0.8130 ±2 / 0.8241 ±4 / AP 0.5736`**, `PHerc0358` **`0.9600 ±4 / 0.9689 ±8`**, `PHerc1545` `FWHM = 42.6 µm`, `512³ |u1` `seam_max_ratio = 1.0221`, **`4.660 s/crop`** compiled, `5.663 s/crop` on dense `PHerc0125`).

![Peel-First 3D Non-Reserved Multi-Scroll Gallery](docs/release/progress_dec2026_assets/peelfirst_v12_multiscroll_gallery.png)

### 2. `SurfaceM7-vctomo` / `SurfaceM7-v2b` (`m7_v2b_w40`) & `73.22 GB` Legal Corpus
- **December 2026 Progress Prize Entry B:** [`docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_B_SURFACEM7_CORPUS.md`](docs/release/PROGRESS_PRIZE_DEC2026_ENTRY_B_SURFACEM7_CORPUS.md)
- Drop-in `256`-key replacements for stock `scrollprize/surface_m7_nnunet` trained on `597` legal multi-sheet `20261223 vctomo` cubes (`0` reserved violations; `v13` adds MIT `clean_aff18_open_v1_1` affinity distillation -> `m7_v2b_w40`, sharpening tight-wrap `PHerc1545` `FWHM` from `48.3 -> 42.6 µm`), paired with our `73.22 GB` (`66.85 GB` `v10` + `3.69 GB` `v12` Stage-2 + `2.67 GB` `v13` peel-native; **`30,563`** audited rows, `0` violations) polarity-verified training corpus and fail-closed `ReservedZGuard` + `HarmosAlignV2` pipeline.

![SurfaceM7-vctomo vs Stock M7 XY and XZ Comparison](docs/release/progress_dec2026_assets/surfacem7_vctomo_xy_xz_comparison.png)

---

## Key Release Artifacts & Provenance
- **Locked `v13.0` Champion Roster (`v13_champ`, `9` weights, `step=144`, `±8` slab, zero `223M` Studio; 3-scroll `0`-train mean **`0.8130 ±2 / 0.8241 ±4 / AP 0.5736`**, `PHerc0358` **`0.9600 ±4 / 0.9689 ±8 / AP 0.9494`**, `PHerc1447 w058` `64`-crop **`0.8390 ±2 / 0.8693 ±4 / 0.8720 ±8`**, `512³ |u1` `--compile-models` pooled `±2` **`0.8808`** [`seam_max_ratio 1.0221`, **`4.660 s/c`**], dense `PHerc0125` **`5.663 s/c`**, `PHerc0800_blank p99 = 0.1059`, `PHerc1545 FWHM = 42.6 µm`):** [`config/v13_champ_roster.json`](config/v13_champ_roster.json) *(archival releases: [`config/v12_champ_roster.json`](config/v12_champ_roster.json) [`v12_champ`], [`config/v11_champ_roster.json`](config/v11_champ_roster.json) [`v11_champ`], [`config/v10_champ_roster.json`](config/v10_champ_roster.json) [`v10_champ`], [`config/v9_champ_roster.json`](config/v9_champ_roster.json))*
- **Method Write-Up:** [`docs/release/SUBMISSION_WRITEUP_DRAFT.md`](docs/release/SUBMISSION_WRITEUP_DRAFT.md)
- **Model & Dataset Cards:** [`docs/release/HF_MODEL_CARD_v13.md`](docs/release/HF_MODEL_CARD_v13.md) (`codjjj/vesuvius2027-peel-first-v13`) · [`docs/release/HF_DATASET_CARD_v13_peeled.md`](docs/release/HF_DATASET_CARD_v13_peeled.md) (`codjjj/vesuvius2027-peel-first-v13-datasets`) · [`docs/release/HF_MODEL_CARD_v12.md`](docs/release/HF_MODEL_CARD_v12.md) (`codjjj/vesuvius2027-peel-first-v12`) · [`docs/release/HF_DATASET_CARD_v12_stage2.md`](docs/release/HF_DATASET_CARD_v12_stage2.md) (`codjjj/vesuvius2027-peel-first-v12-datasets`) · [`docs/release/HF_MODEL_CARD_v11.md`](docs/release/HF_MODEL_CARD_v11.md) (`codjjj/vesuvius2027-peel-first-v11`) · [`docs/release/HF_MODEL_CARD_v10.md`](docs/release/HF_MODEL_CARD_v10.md) (`codjjj/vesuvius2027-peel-first-v10`) · [`docs/release/HF_DATASET_CARD_v10_master_legal.md`](docs/release/HF_DATASET_CARD_v10_master_legal.md) (`codjjj/vesuvius2027-peel-first-v10-datasets`)
- **Weight & Coordinate Provenance (SHA-256 Verified, `0` Reserved Overlap):** [`config/weights_provenance.json`](config/weights_provenance.json) (`20` upstream base weights) · [`config/v7_trained_weights_provenance.json`](config/v7_trained_weights_provenance.json) (`24` trained/souped checkpoints + `31` WiSE-FT lineage parents + `4` audited `SAFE_FOR_KD` Paranke teachers + `v13_peeled`/`v12_stage2`/`v4_master`/`w18`/`m7_597`/`upstream_kalamos_s_a` disclosures; **`30,563`** unified verified rows) · [`config/upstream_kalamos_s_a_gp_sheets_59.csv`](config/upstream_kalamos_s_a_gp_sheets_59.csv) (`59` legal lower-2/3 GP sheets in upstream MIT `kalamos_s_a`, `0` violations)
- **Programmatic Reserved-Z Guard:** [`src/vesuvius3d/reserved_guard.py`](src/vesuvius3d/reserved_guard.py) · [`configs/eligible_scrolls.json`](configs/eligible_scrolls.json)
- **Licenses:** Code [`LICENSE`](LICENSE) (MIT) · Weights & Training Data [`DATA_AND_WEIGHTS_LICENSE.md`](DATA_AND_WEIGHTS_LICENSE.md) (`CC BY-NC 4.0`, incl. `Dreamskid/herculabels` `CC BY-NC 4.0` & Paranke KD teachers `CC BY-NC 4.0`)
