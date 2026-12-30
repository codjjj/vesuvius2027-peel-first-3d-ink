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

# 2. Download & SHA-256 verify the exact 9 v11_champ checkpoints (3 upstream base + 6 trained/souped)
#    (Pass --group v10_required for the frozen 8-file v10.0 baseline.)
python scripts/download_weights.py \
    --group v11_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Verify compliance & zero reserved-region overlap
#    (--strict-release automatically audits BOTH config/weights_provenance.json and
#     config/v7_trained_weights_provenance.json; pass --allow-pending-urls only during pre-upload dev CI)
python scripts/audit_submission_compliance.py --strict-release

# 4. Run single-crop (<= 2.5 mm) linear uint8 (u8_gamma=1.0) inference on a scroll or --z-roi reserved
#    --preset v11_champ + --weights-dir weights/ auto-wires all 9 checkpoints, seam-free --blend-mode core_gaussian,
#    and --preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4; add --compile-models for selective Inductor acceleration
#    (4.757 s/c across 125 crops incl. cold compile warmup, ~4.33 s/c steady-state; ~977-1,073 A800 GPU-h across all 13 reserved thirds).
#    For the frozen 8-file v10.0 baseline, use --preset v10_champ --blend-mode gaussian --preferred-slab-offsets=-2,-1,0,1,2.
python scripts/infer_volume.py \
    --preset v11_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume <OME_ZARR_OR_S3_URL> \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --blend-mode core_gaussian --u8-gamma 1.0 --preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4 \
    --compile-models \
    --out outputs/PHerc1447_reserved.zarr
```

## Key Release Artifacts & Provenance
- **Locked Champion Roster (`v11_champ`, `9` weights, `0` new datasets; `PHerc0358` `2026` human `0.9361` [`+2.78 pp` vs frozen `v10`, `2`-vol mean `0.9284`], `PHerc0211_cracks` agreement vs 2D `argus-v3` `0.9619` [`+2.17 pp` vs `v10`], `U3_ms = 0.81846`, `512³ |u1` `--preset v11_champ --compile-models` pooled Slab AUC `0.8561` / `4.757 s/c` / `seam_max_ratio 1.0118` / `FWHM 36.7 µm` / `±4` OME-Zarr PASS; see `HF_MODEL_CARD_v11.md` for full trade-offs vs `v10`):** [`config/v11_champ_roster.json`](config/v11_champ_roster.json) *(frozen `v10_champ` baseline: [`config/v10_champ_roster.json`](config/v10_champ_roster.json), `U3_ms = 0.81263`, `512³ |u1` Slab AUC `0.8609` eager / `0.8624` compiled, `8` weights; archival `v9_champ`: [`config/v9_champ_roster.json`](config/v9_champ_roster.json))*
- **Method Write-Up Draft:** [`docs/release/SUBMISSION_WRITEUP_DRAFT.md`](docs/release/SUBMISSION_WRITEUP_DRAFT.md)
- **Model & Dataset Cards:** [`docs/release/HF_MODEL_CARD_v11.md`](docs/release/HF_MODEL_CARD_v11.md) (`codjjj/vesuvius2027-peel-first-v11`) · [`docs/release/HF_MODEL_CARD_v10.md`](docs/release/HF_MODEL_CARD_v10.md) (`codjjj/vesuvius2027-peel-first-v10`) · [`docs/release/HF_DATASET_CARD_v10_master_legal.md`](docs/release/HF_DATASET_CARD_v10_master_legal.md) (`codjjj/vesuvius2027-peel-first-v10-datasets`)
- **Weight & Coordinate Provenance (SHA-256 Verified, `0` Reserved Overlap):** [`config/weights_provenance.json`](config/weights_provenance.json) (`20` upstream base weights) · [`config/v7_trained_weights_provenance.json`](config/v7_trained_weights_provenance.json) (`16` trained/souped checkpoints + `13` Stage-1/WiSE-FT parents + `4` audited `SAFE_FOR_KD` Paranke teachers + `v4_master`/`w18`/`m7_597`/`upstream_kalamos_s_a` disclosures) · [`config/upstream_kalamos_s_a_gp_sheets_59.csv`](config/upstream_kalamos_s_a_gp_sheets_59.csv) (`59` legal lower-2/3 GP sheets in upstream MIT `kalamos_s_a`, `0` violations)
- **Programmatic Reserved-Z Guard:** [`src/vesuvius3d/reserved_guard.py`](src/vesuvius3d/reserved_guard.py) · [`configs/eligible_scrolls.json`](configs/eligible_scrolls.json)
- **Licenses:** Code [`LICENSE`](LICENSE) (MIT) · Weights & Training Data [`DATA_AND_WEIGHTS_LICENSE.md`](DATA_AND_WEIGHTS_LICENSE.md) (`CC BY-NC 4.0`, incl. `Dreamskid/herculabels` `CC BY-NC 4.0` & Paranke KD teachers `CC BY-NC 4.0`)
