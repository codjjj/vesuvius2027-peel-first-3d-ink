---
license: cc-by-nc-4.0
tags:
  - vesuvius-challenge
  - herculaneum
  - 3d-ink-detection
  - micro-ct
  - pytorch
pretty_name: Vesuvius 2027 Peel-First v12.0 — 3D Ink Detection Models
---

# Vesuvius Challenge 2027 — Peel-First `v12.0` (`v12_champ`) 3D Ink Detection Weights

Segmentation-free, single-crop (`<= 2.5 mm`) 3D ink detection weights and reproducible inference pipeline for the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize** (`2027-01-10 23:59 PT`), upgrading our `v11.0` (`codjjj/vesuvius2027-peel-first-v11`) and frozen `v10.0` (`codjjj/vesuvius2027-peel-first-v10`) releases with a **zero-Studio 5-backbone, 3-family, clean-teacher Round-2 co-upgrade**, **`f9` zero-AF read-warp + polarity-only + chiral focal scout**, **4-view mixed-contrast M7 TTA**, and **wide `256`-px chart peeling**.

- **License:** **`CC BY-NC 4.0`** (weights & training data — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md)) / **MIT** (inference & training code — [`LICENSE`](../../LICENSE))
- **Canonical Locked Spec:** [`config/v12_champ_roster.json`](../../config/v12_champ_roster.json) (`--preset v12_champ` in [`scripts/infer_volume.py`](../../scripts/infer_volume.py); exact 9-file bundle via `--group v12_required` in [`scripts/download_weights.py`](../../scripts/download_weights.py))
- **Published HF Repositories (Immutable 40-Hex Commits):**
  - **`v12.0` Model Weights (`18` weight files: `4` new runtime backbones + `14` exact Stage-2 lineage parents, `4.63 GB`):** [`codjjj/vesuvius2027-peel-first-v12`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v12) (`bab941bb548cad518b3509626f87c32e8bca7dd4`)
  - **`v12.0` Stage-2 Dataset Bundle (`3` archives, `3.69 GB` + `23,619`-row unified disclosure):** [`codjjj/vesuvius2027-peel-first-v12-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets) (`0ab28d5be95bedf1d876451593fb9c9e8b0f3e4c`)
  - **Base `v10`/`v11` Datasets & Shared Geometry Weights:** [`codjjj/vesuvius2027-peel-first-v10-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets) (`c6cccf379b8b4c09d976101bdbb81d8f0d08526e`) · [`codjjj/vesuvius2027-peel-first-v10`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v10) (`d847975af993d1ed7114ea799e7c93987fcaa63d`) · [`codjjj/vesuvius2027-peel-first-v11`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v11) (`eb4abc77b15a1a050b6fb54a1062251960c259ae`)
- **Runtime:** **Python `>= 3.12`**, **`zarr>=3.0`**, `vc-delta3d>=0.1.0` (native Zarr v3 support for all `20261223*.vcd3d.zarr` scans), PyTorch `>= 2.3`
- **Single-Crop Compliance (`<= 2.5 mm`):** Strictly **`256³` voxels** (`2.397 mm` @ `9.362 µm`; `2.212 mm` @ `8.640 µm`; automatically scaled down to `224³` @ `10.0 µm`, `192³` @ `12.0 µm`, or `128³` @ `16.0 µm`) per forward pass with seam-free `--blend-mode core_gaussian` (`sigma = 48 vx`, `core_margin = 32`, `seam_max_ratio = 1.0178`) simple overlap blending (Exception 2) and optional umbilicus orientation (Exception 1). Zero segmentation/mesh dependency; single fixed model and hyperparameters across all 13 evaluation scrolls.
- **Whole-Competition Runtime Budget (`13` Eligible Reserved Thirds):** With `--preset v12_champ --compile-models` (`torch.compile` strict-static selective Inductor acceleration), `512³ |u1` end-to-end production CLI verification (`125` stride-128 crops, exact `±4` OME-Zarr v0.4 PASS, `n_weights_manifest = 9`) runs at **`5.854 s/crop`** including cold compile warmup (vs `6.87 s/crop` eager and `19.5–31.3 s/crop` for uncompiled `223M` Studio ensembles) — embarrassingly parallel across GPUs via `--worker i --workers N --resume`.
- **Zero External Backbone Dependency:** The official exempt DINOvol backbone (`g256_compassrope_qknorm_step_781000`) is vendored in [`src/vesuvius3d/geometry/dinovol_backbone.py`](../../src/vesuvius3d/geometry/dinovol_backbone.py) (MIT/Apache-2.0, `0.000e+00` numerical parity) — **no external `dinovol_2` install required**.
- **Preferred Thin-Slab Declaration (`±4` vx):** Pure linear **`u8_gamma=1.0`** `uint8` OME-Zarr export with preferred rendering slab **`±4` voxels centered on the recto surface** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`), written directly into output OME-Zarr `.zattrs`.
- **Reserved-Region Non-Overlap (`0` Violations):** **`0` violations** across all **`23,619`** unified verified disclosure rows (`training_disclosure_v12_unified.csv`), `0` Lockbox (`PHerc0306B/0846A/0846B`) rows, `0` `PHerc0800` blank-eval moat hits, and `0` `PHerc0358`, `PHerc1447 w058`, or `forrest_pherc1447_unwrap` training rows across all 10 `v12` Stage-2 training runs (`margin_z >= 256`, tightest trained Stage-2 GP margin `+1,760 vx` on `PHerc1447 w060`).

---

## 1. Key Structural Breakthroughs Over `v11.0` (`Peel-First v12.0` / `--preset v12_champ`)

1. **Stage-2 Legal Multi-Scroll PU-Safe Training + Clean-Teacher Round-2 Co-Upgrade (Zero `223M` Studio at Inference!):**
   - Curated `1,755` legal lower-2/3 Stage-2 shards (`3.69 GB`, `0` reserved violations; `1,031` trained + `724` excluded via `exclude_shard_patterns = ['*PHerc0358*', '*w33_0358_*', '*w33_1447_w058_*', '*w33_1447_unw_*']`) with **`--pu-safe-loss`** (eliminating positive-only prior inflation on ink-only PU shards) and **`--kd-on-ignore`**.
   - **Clean-Teacher Untethered Round-2 Distillation (`w38d -> w38g -> w38i`):** While early Stage-2 parents (`w33h`, `w36c`, `w37e`, `w37h`) still distilled from the 4 audited `SAFE_FOR_KD` Paranke teachers, dropping `223M` `studio_multiscroll_cpt` directly from Round-2 distillation (`w38d/g/i`) AND from runtime inference eliminated its `8.64 µm` background haze (`bg95 = 0.64–0.70` on `w058`) and `3–5×` runtime bloat while pushing our fast 5-backbone ensemble **above** the 6-backbone `223M` Studio `SUPER6` on **human-mesh (oracle-surface)** clean-mesh benchmarks (`0.8762` vs `0.8740`):
     - **`d1_1ch_w33h50_w38gbest50`** (`112M` 1-ch Nestor-D1): `#1` all-time solo reader (**`0.8728`** human-mesh 3-scroll dev mean, `0.8820 / 0.8830` human-mesh `w058`).
     - **`d1_2ch_r2_s50`** (`112M` 2-ch `dual_mad_raw200` Nestor-D1): Round-2 gentle clean-teacher self-distilled WiSE-FT soup (`0.8696` human-mesh solo 3-scroll dev mean).
     - **`swin_r2_s50`** (`36M` 2-ch `dual_mad_raw200` Swin3D, `rot_tta=2`): **`+5.05 pp`** human-mesh 3-scroll dev mean jump over `v11_swin` (`0.7617 -> 0.8122` solo, `0.8878` human-mesh `w058_2026`).
     - **`w36c_koine_1ch_mapped_s35`** (`65/35` WiSE-FT of MIT `kalamos_s_a` + `M7` height-warped Koine 1-ch; saved in fp32 [`276.4 MB`] vs bf16 [`138.2 MB`] parent) paired with untouched MIT **`rectina_m4`** as chiral witness pair (`use_witness=True`).
2. **Solved the AutoFocus Read-Warp Paradox (`f9` Zero-AF Read-Warp + Polarity-Only + Chiral Focal Scout):**
   - Setting `focus_ckpt = null`, `write_focus_ckpt = "autofocus3d_v2.pt"`, `af_write_scale = 0.0`, `grazing_polarity_cos_thr = 0.25`, `focal_scout_offsets = [-2.5, 0.0, 2.5]`, `focal_scout_snap_scale = 0.35`, `apply_pitch_phase = true` eliminates AutoFocus read-warp degradation (`+1.4–2.2 pp` on 3-scroll dev) while retaining full grazing/no-umbilicus polarity rescue and chiral height snapping.
3. **4-View Mixed-Contrast M7 TTA (`mix_2r2q_w65_35`) + Wide `chart_width = 256` + `chiral_nopf_b27_log60` Quantization Fix:**
   - 4-view mixed-contrast M7 TTA (`mix_2r2q_w65_35`) + wide `256`-px peel charts recover faint low-contrast wraps while keeping `PHerc0800_blank >0.50 = 0.108%`.
   - `chiral_nopf_b27_log60` eliminates the `uint8` linear quantization cliff (`PHerc0306B u8`: `0.7311 -> 0.7469`, `FPR@80`: `100% -> 49.4%`), lifts `PHerc0846A u8` to `0.7094`, and improves dense whole-volume `512³ |u1` **`0`-train `w058`** by **`+2.22 pp`** (`0.8002 -> 0.8224`, `d=0` surface `+2.46 pp`, `FPR@80 -5.54 pp`) vs `v11_champ`.

---

## 2. Exact 9-File `v12_champ` Checkpoint Bundle (`--group v12_required`)

`scripts/download_weights.py --group v12_required --extra-manifest config/v7_trained_weights_provenance.json --dest weights/` fetches and SHA-256 verifies **only** these exact 9 files (`3` upstream base + `2` shared `v10` geometry/polarity + `4` new `v12` readers):

| # | Provenance Key | Filename in `weights/` | Role / Weight / `depth_offset` | Exact 64-Hex SHA-256 | License |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `dinovol_781k` | `g256_compass_qknorm_checkpoint_step_781000.pt` | Exempt DINOvol 3D backbone (vendored) | `63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b` | MIT / Apache-2.0 |
| 2 | `atlas_mini_h_3dinkok` | `atlas-mini-h-3DINKOK.safetensors` | Local ridge/normal geometry head (`AtlasMiniH`) | `68b6cc8916db4efbe9cd510cfa0a3653a4296bba63c6d4129556315606d46966` | MIT |
| 3 | `rectina_m4` | `rectina_m4.safetensors` | `Koine` MIT witness (`w=0.16`, `d=+1.0`, `rot1`) | `4554e63c5d7e0573f734ba5e127051ff9655fa15090eede62b5872583fb8ea1c` | MIT |
| 4 | `m7_vctomo_wiseft_w50` | `m7_vctomo_wiseft_w50.safetensors` | Multi-sheet 3D surface localizer (`v10` HF) | `1046c2e2651fb0435a745c2cbb5a9d243a6f02c3d1164831581ef71d3f7a0278` | `CC BY-NC 4.0` |
| 5 | `autofocus3d_v2` | `autofocus3d_v2.pt` | Polarity-only `write_focus_ckpt` (`v10` HF) | `2fd3ab862e8cad2570314e3f9f8559d5caa934a5117736566d5ef6ccb611f578` | `CC BY-NC 4.0` |
| 6 | `d1_2ch_r2_s50` | `d1_2ch_r2_s50.safetensors` | `Nestor` 2-ch `dual_mad_raw200` R2 soup (`w=0.28`, `d=0.0`, `ls=0.55`) | `519e949e559166417b469618844ec0f6377cd2986eb239297565e83b3ef0f981` | `CC BY-NC 4.0` |
| 7 | `d1_1ch_w33h50_w38gbest50` | `d1_1ch_w33h50_w38gbest50.safetensors` | `Nestor` 1-ch `fast_mad` clean soup (`w=0.26`, `d=-1.0`) | `222ab9278ac6d1717db7b103fc00b52dc1313f3ffa9b00dee448969b0e9358af` | `CC BY-NC 4.0` |
| 8 | `w36c_koine_1ch_mapped_s35` | `w36c_koine_1ch_mapped_s35.safetensors` | `Koine` 1-ch M7-warp witness (`w=0.12`, `d=+1.0`, `rot1`) | `056e70d5cde56042c8cb0af237b1ddae785890a34a7b96f1fc54fc9bf454087e` | `CC BY-NC 4.0` |
| 9 | `swin_r2_s50` | `swin_r2_s50.safetensors` | `Swin3D` 2-ch `dual_mad_raw200` R2 soup (`w=0.18`, `d=0.0`, `rot2`) | `604f0ec7aa2312cbafd3e650052a91b22623923a882213d812784b106c9bdf29` | `CC BY-NC 4.0` |

All **14** intermediate Stage-2 parent/teacher checkpoints in the complete lineage DAG are published under `parents/` in [`codjjj/vesuvius2027-peel-first-v12`](https://huggingface.co/codjjj/vesuvius2027-peel-first-v12) (`bab941bb548cad518b3509626f87c32e8bca7dd4`) and verified in [`config/v7_trained_weights_provenance.json`](../../config/v7_trained_weights_provenance.json).

---

## 3. Quickstart: Verified Download & Whole-Volume / Reserved-ROI Inference

```bash
# 1. Install minimal inference dependencies (Python >= 3.12, zarr>=3.0, vc-delta3d>=0.1.0)
pip install -r requirements-infer.txt

# 2. Download & SHA-256 verify the exact 9 v12_champ checkpoints
python scripts/download_weights.py \
    --group v12_required \
    --extra-manifest config/v7_trained_weights_provenance.json \
    --dest weights/

# 3. Run single-crop (<= 2.5 mm) Peel-First v12.0 linear-uint8 inference
#    --preset v12_champ + --weights-dir weights/ auto-wires all 9 checkpoints, chart_width=256,
#    m7_tta_views=4 (mix_2r2q_w65_35), zero-AF read-warp polarity-only write_focus_ckpt,
#    --blend-mode core_gaussian, and --preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4.
#    Add --compile-models for selective Inductor acceleration (5.854 s/crop across 125 crops incl. cold compile).
python scripts/infer_volume.py \
    --preset v12_champ \
    --weights-dir weights/ \
    --provenance-json config/weights_provenance.json \
    --provenance-json config/v7_trained_weights_provenance.json \
    --volume s3://vesuvius-challenge-open-data/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --scroll PHerc1447 --voxel-um 8.640 --z-roi reserved \
    --umbilicus config/umbilicus/PHerc1447.json \
    --compile-models \
    --out outputs/PHerc1447_reserved.zarr
```

> **Always pass `--umbilicus`.** It tells the model which side of each sheet is written; without it the side is guessed from the CT, which lost 1.1 points of AUC on PHerc0358 and 4.3 on PHerc0846A in our tests. Files for all 13 scrolls are in `config/umbilicus/`. Commands for every scroll, multi-GPU use, z-ranges and running times: [`RUN_ALL_13_SCROLLS.md`](RUN_ALL_13_SCROLLS.md).

---

## 4. Strict Training-Scroll, Teacher-Lineage & Out-of-Sample Honesty Disclosure

- **Stage-2 Legal Lower-2/3 Scrolls Trained in `v12.0` (`1,031` Stage-2 training shards per run, `0` reserved violations):** `PHerc1451` (`296` MIT shards, non-eligible), `PHerc1447 w060` (`204` dense shards, `margin >= +1,760 vx`), `PHerc0211` (`382` PU ink-only shards, `+3,358 vx`), `PHerc1218` (`102` PU ink-only shards, `+3,131 vx`), and `PHerc1545` (`47` MIT PU ink-only shards, `+5,997 vx`). All `10` `v12` training runs applied `exclude_shard_patterns = ['*PHerc0358*', '*w33_0358_*', '*w33_1447_w058_*', '*w33_1447_unw_*']` (`724` shards excluded).
- **Teacher & Upstream Lineage Disclosure:** The 4 audited `SAFE_FOR_KD` Paranke teachers (`studio_multiscroll_cpt_ema`, `studio_softloss_ema`, `paranke_thin15_w96`, `expanded9_model`; `0` GP2027 pixels; `PHerc0841` in-dist disclosed and excluded from selection) were used in `v10`/`v11` AND in early Stage-2 parents (`w33h`, `w36c`, `w37e`, `w37h` — including `w36c_koine_1ch_m7warp_final`, which forms 35% of runtime `w36c_koine_1ch_mapped_s35`). Round-2 distillation runs (`w38d`, `w38g`, `w38i`) and runtime inference use **zero** `223M` Studio models directly.
- **3-Scroll `0`-Train Multi-Scroll Suite (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`):** Has **`0` training shards** across the entire `v10/v11/v12` lineage (`0` rows in `training_disclosure_v12_unified.csv`). Because this suite was spent at `v10.0-freeze` and subsequently evaluated during `v12` roster development, we explicitly label it a **0-train multi-scroll development/selection suite** for `v12.0` rather than a fresh blind lockbox.
- **`PHerc1447` (`0`-Train `w058` vs Stage-2 Trained `w060`):** `PHerc1447 w058` (`2026 vctomo` & `2025 nabu`) and `forrest_pherc1447_unwrap` have **`0` training shards** across the entire lineage, while `w058` was evaluated during teacher and roster selection (so we label `w058` **`0`-train**, not "truly unseen"). `w060` (`204` Stage-2 training shards) is always reported separately from `w058`.
- **`PHerc0358`:** All `10` `v12` Stage-2 training runs have **`0` `PHerc0358` training rows** (used for Stage-2 validation/selection). Legacy `v4_master_legal` (`v10` base lineage) contained `74` legal lower-2/3 consensus rows (`margin >= +2,304 vx`), already disclosed in `v10`/`v11`.
- **`PHerc0800_blank` & `PHerc0268`:** `PHerc0800` blank-eval moat (`[11500, 14000)`) has **`0` training rows** (`margin >= +4,944 vx`). Legal lower-2/3 `PHerc0268` blank-labeled tiles in `w18_legal_blank_vctomo.tar` reflect regions without visible labeled ink rather than a universal guarantee that the scroll has zero ink elsewhere.

---

## 5. Verified `v12_champ` Quantitative Benchmarks (`u8_gamma=1.0`, `core_gaussian`, End-to-End Segmentation-Free Pipeline)

> **Slab & Scope Conventions:** All Slab AUCs below are evaluated on the standard **`±2` mean slab** for strict apples-to-apples comparison across versions; `v12_champ`'s declared organizer rendering slab in `.zattrs` is **`±4`** (`--preferred-slab-offsets=-4,-3,-2,-1,0,1,2,3,4`). Because `PHerc1451` (`296` shards) and `PHerc0211` (`382` shards) entered Stage-2 training in `v12`, they are omitted from held-out `v12` benchmarking; `PHerc0826` (`0` train shards) was not re-benchmarked for `v12` (archival `v11`/`v10` grazing stress numbers remain on their respective cards).

| Benchmark Suite | Metric (`uint8` linear `u8_gamma=1.0`, `±2` eval slab) | Locked **`v12_champ`** (`9` w, zero-Studio) | Locked `v11_champ` (`9` w) | Frozen `v10_champ` (`8` w) | External `rectoink16` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **3-Scroll `0`-Train Multi-Scroll Suite (`0306B / 0846A / 0846B`)** *(dev/selection suite for `v12`; blind one-shot at `v10`)* | 3-scroll mean `u8` Slab AUC (`0306B / 0846A / 0846B`) · `f32` · `AP` · `FWHM` | **`0.8010`** (`0.7469 / 0.7094 / 0.9467`) · **`0.8003`** · **`0.5524`** · `40.9 µm` | `0.7640` *(`+3.70 pp` `v12` gain!)* | `0.7748` (`0.7243 / 0.6905 / 0.9096`) · `0.7732` · `0.5310` · `39.9 µm` | `0.7422` (`f32 0.7903`) · `0.5013` · `15.22 s/c` |
| **Whole-Volume `512³ |u1` Organizer CLI (`--compile-models`, `125` crops, `±4` OME-Zarr PASS)** | **`0`-Train `w058`** Slab / `d=0` Surf / `FPR@80` · `w060` *(Stage-2 trained in `v12`)* · **Pooled** (`w058+w060`) Slab / `d=0` Surf / AP / `FPR@80` · `seam_max_ratio` · speed | **`w058: 0.8224` / `0.8147` / `27.24%`** *(`+2.22 pp` vs `v11`!)* · `w060: 0.9344` · Pooled `0.8751 / 0.8685 / 0.8422 / 16.75%` *(ms `0.8784`)* · `1.0178` · **`5.854 s/c`** | `w058: 0.8002 / 0.7901 / 32.78%` · `w060: 0.9176` · Pooled `0.8561 / 0.8490 / 0.8276 / 21.82%` *(ms `0.8589`)* · `1.0118` · `4.757 s/c` | `w058: 0.8190 / 0.8046 / 27.66%` *(eager)* · `w060: 0.9106` · Pooled `0.8609` eager / `0.8624` compiled · `3.956 s/c` | — |
| **64-Crop `eval_u3` `PHerc1447` (`2026 / 2025`)** *(`w058`: `0` train, evaluated in selection; `w060`: Stage-2 trained in `v12`)* | **`0`-Train `w058` (`2026 / 2025`)** · `w060` · `mean-of-seg` *(exact apples-to-apples)* | `w058`: `0.8141 / 0.8285` · `w060`: `0.9326 / 0.9273` · `ms`: `0.8734 / 0.8779` *(pool `0.8779 / 0.8818`)* | **`w058`: `0.8322 / 0.8528`** · `w060`: `0.9132 / 0.8856` · `ms`: `0.8727 / 0.8692` | **`w058`: `0.8327 / 0.8491`** · `w060`: `0.9040 / 0.8732` · `ms`: `0.8683 / 0.8611` | — |
| **`PHerc0358` 2-Vol `9.362 µm`** *(human labels; `0` `v12` train shards, Stage-2 val/dev suite)* | 2-vol mean `u8_ms` · `f32` · `AP` · `FPR@80` · `FWHM` | `0.9159` (`2025: 0.9108`) · `0.9168` · `0.8858` · `10.15%` · **`38.1 µm`** | **`0.9284`** (`2026: 0.9361`, `2025: 0.9207`) · **`0.9080`** · **`2.62%`** · `41.0 µm` | `2026: 0.9083` · `8.92%` | — |
| **`PHerc1545_2025_tight133um`** *(tight `133 µm` wrap; `v12` trained on `47` MIT PU shards)* | Standalone `FWHM` · `adj14` · `>0.50` *(non-shared; cross-run `b56_sh` omitted)* | `47.9 µm` · `0.0484` · `2.31%` | `46.2 µm` *(shared)* · `0.0489` | **`42.7 µm`** *(shared)* · **`0.0238`** | — |
| **`PHerc0800_blank`** *(moat-protected blank FP)* | `p99` · `>0.50` | `0.02345` · **`0.108%`** | `0.01530` | **`0.01093`** | — |

### Known Trade-Offs vs `v11_champ` & `v10_champ` (Transparent Disclosure)
- **Where `v12_champ` Wins Clearly:** **`+3.70 pp`** on the 3-scroll `0`-train suite vs `v11_champ` (`0.7640 -> 0.8010 u8`, **`+5.88 pp`** above external `rectoink16`), **`+2.22 pp`** on dense stitched `512³ |u1` **`0`-train `w058`** (`0.8002 -> 0.8224`, `d=0` surface `+2.46 pp`, `FPR@80 -5.54 pp`), and sharper `PHerc0358` FWHM (`41.0 -> 38.1 µm`).
- **Transparent Regressions / Trade-Offs:**
  1. On the 64-crop `eval_u3` `PHerc1447 w058` subset, `v12_champ` scores **`0.8141` (`2026`) / `0.8285` (`2025`)** — **`-1.80 / -2.42 pp`** below `v11_champ` (`0.8322 / 0.8528`) and `-1.85 / -2.06 pp` below `v10_champ` (`0.8327 / 0.8491`), even though `v12_champ` leads `v11_champ` by `+2.22 pp` on the dense stitched `512³ |u1` `w058` cube.
  2. On `PHerc0358` (`±2` eval slab), `v12_champ` trails `v11_champ` in both `u8_ms` (`0.9159` vs `0.9284`, `-1.25 pp`) and `FPR@80` (`10.15%` vs `2.62%`, `+7.53 pp`); `v11_champ` remains immutably archived at `codjjj/vesuvius2027-peel-first-v11`.
  3. `PHerc0800_blank p99` is higher (`0.02345` vs `v11` `0.01530` / `v10` `0.01093`, while high-confidence `>0.50` remains low at `0.108%`), and compiled latency is `5.854 s/crop` vs `4.757 s/c` (`v11`) and `3.956 s/c` (`v10`).
