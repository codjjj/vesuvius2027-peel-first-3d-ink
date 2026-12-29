# Vesuvius Challenge 2027 — Eligible Scrolls, Reserved-Z & Data/Model Compliance Audit

**Audit Date:** 2026-12-26
**Target Sprint:** `$150,000` 3D Ink Detection Prize (Deadline: `2027-01-10 23:59 PT`), followed by Monthly Progress Prizes and optional `$1,000,000` 2027 Grand Prize (`2027-06-25 23:59 PT`).
**Primary Sources Verified:**
- Official rules & eligibility: [34_prizes.md](villa_ref/34_prizes.md), [prizeEligibility.json](villa_ref/prizeEligibility.json) (updated by `ScrollPrize/villa` PR `#3133`, `54e1f07ad8`, merged `2026-12-25`).
- Clean S3 open-data catalog: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json` (`Last-Modified: 2026-12-23T22:58:36Z`, ETag `"84c54c665ff388e12cbbedc6260bda63"`), plus per-volume `metadata.json`, `0/.zarray`, and `0/zarr.json`. *(Note: local `docs/villa_ref/metadata.min.json` failed JSON parse because it starts with bytes `0x1f 0xef` — an originally gzipped `0x1f 0x8b` stream corrupted by saving as UTF-8 text.)*
- Cross-checked Reserved-Z convention: `Qualzz20/ATLAS-15k` (`rev fabd0c5`), `yupengtang/vesuvius-3d-ink/scrolls.tsv`, and `ScrollPrize/villa` `atlas_surface/certify_wrap_ids.py`.
- Non-rigid `vctomo` physical alignment: `AndreasHad04/vctomo-align` (HARMOS fine v2, MIT, commit `a257f104`).
- Programmatic specification & guard: [configs/eligible_scrolls.json](../configs/eligible_scrolls.json), [src/vesuvius3d/reserved_guard.py](../src/vesuvius3d/reserved_guard.py), [tests/test_reserved_guard.py](../tests/test_reserved_guard.py).

---

## 0. Hard Competition Invariants & Rule Summary

1. **Reserved Region Firewall (3D Ink Detection Prize):**
   - For each of the 13 eligible Grand Prize scrolls (`prizeEligibility.json["grand-prize-2027"]`), the reserved evaluation region is the **highest-z third** of the **original 8–9 µm volume** (listed first for each scroll), and the **equivalent physical region in every other scan, reconstruction, or resolution** of that scroll.
   - **Authoritative Cutoff Formula:**
     $$z_{\text{reserved\_start}} = \left\lfloor \frac{2 \cdot Z_{\text{orig}}}{3} \right\rfloor = (2 \cdot Z_{\text{orig}}) \mathbin{//} 3, \quad \text{reserved interval } [z_{\text{reserved\_start}},\; Z_{\text{orig}}).$$
     Verified to match 100% identically across `Qualzz20/ATLAS-15k` (`fabd0c5` README: `[floor(2 * Z / 3), Z)`), `yupengtang/vesuvius-3d-ink/scrolls.tsv` (all 13 scrolls exact integer match), and `ScrollPrize/villa` `atlas_surface/certify_wrap_ids.py:compute_z_cut(z_max) = (2 * int(z_max)) // 3`. Because `floor(2*Z/3) <= ceil(2*Z/3)` (1 slice lower on the 8/13 scrolls where `Z % 3 != 0`), enforcing `z < floor(2*Z/3)` is strictly conservative under both rounding conventions.
   - **Forbidden Uses of Reserved Regions:** Supervised training, fine-tuning, self-supervised pretraining, distillation, pseudo-labeling, manual labeling, or using ANY model trained on them as a teacher, initialization, or component.
   - **Allowed Uses of Reserved Regions:** Running inference during development to inspect predictions or choose hyperparameters — **never commit or publish CT/ink renders of reserved regions or newly read text** before official announcement.
   - **Explicit Official Exceptions (`34_prizes.md`):**
     1. `scrollprize/dinovol*` checkpoints released by the Vesuvius Challenge team on Hugging Face (SSL pretraining only; zero ink info).
     2. `Qualzz20/ATLAS-15k` pinned at revision `fabd0c5`, **restricted strictly to patches outside the reserved regions (`3DINK_PRIZE_ALLOWED == True`)** (surface geometry only; CT crop halos around allowed patches must STILL be checked against `z_reserved_start`!).
2. **Inference Crop Constraint (3D Ink Detection Prize):**
   - Single 3D crop `<= 2.5 mm` per side (`256³` @ `9 µm` is valid; `256 * 9.362 µm = 2.397 mm <= 2.5 mm`). Larger patches are allowed during training only.
   - Zero segmentation/mesh dependency and zero external context outside the crop, with exactly two exceptions: (1) an umbilicus file (scroll center per z-slice), and (2) simple overlap blending (e.g., averaging / weighted tiling) of adjacent crop predictions.
   - Identical weights and hyperparameters across all evaluation scrolls (no per-scroll fine-tuning or per-scroll parameter tuning).
3. **Mandatory Disclosure & Licensing:**
   - Must list every training volume and region with exact bounding-box coordinates (`TrainingRegionLogger` in `reserved_guard.py`).
   - Code, weights, and training data must be openly released by the deadline; non-commercial licenses (e.g., CC BY-NC 4.0) are explicitly permitted for the 3D Ink Detection Prize.

---

## 1. All 13 Eligible Scrolls, `20261223*` (`vctomo`) Reconstructions & Higher-Res Scans

### 1.1 What Are the `20261223*` Alternate Volumes?

All 10 `20261223*` eligible alternate volumes (`PHerc0125`, `0191`, `0211`, `0257`, `0268`, `0358`, `0813`, `1203`, `1218`, `1447`) are **new `vc_tomography` (`mode=corrected`) reconstructions of the EXACT SAME ESRF BM18 raw helical X-ray projections (`scan_id`)** as their corresponding `2025*` nabu volumes (`ScrollPrize/villa/foundation/vc_tomography`):
- **Reconstruction recipe:** FBP + beam-divergence correction + joint geometric calibration (detector distortion, rolling shutter, half-acquisition / tilt-axis `HA-TA`) + Paganin phase retrieval (`delta_beta = 1000`) + unsharp mask (`sigma = 1.2`, `coeff = 4`), directly windowed in `f32` to `uint8`.
- **Storage format (CRITICAL engineering detail):** Published **exclusively** as Zarr v3 `vc-delta3d` compressed stores (`*-fast-q1-c64-v0.3.2.vcd3d.zarr/`), with NO uncompressed OME-Zarr v2 twin. Reading them in Python requires the `vc-delta3d` codec (see `ScrollPrize/villa` PR `#3128` & `#3150`).
- **Why physical Z coordinates shift non-rigidly (`-73` to `+54` slices):**
  1. The `2025*` nabu reconstructions had a `~0.32%` helical-pitch calibration error (`~3.4 slices/turn`), stretching Z by `~1.0033x` between old and new reconstructions.
  2. Three `2025*` nabu volumes had **dropped slices** that `vc_tomography` restores: `PHerc0125` (1 missing slice at `z=10486`), `PHerc0211` (3 missing slices at `z=4994, 9988, 14982`), and `PHerc0257` (1 missing slice at `z=9492`).
  3. **DANGER OF NAIVE CUTOFFS:**
     - Using naive `floor(2/3 * Z_new)` on `PHerc0211/20261223201402` gives `13,321`, whereas the true physical cutoff (`z_orig = 12,944`) maps to `z_new in [12977.65, 12979.50]` — naive `2/3 * Z_new` would **LEAK 342 RESERVED SLICES**!
     - Using unshifted `z_reserved_start(orig)` on the four `8.64 µm` / negative-shift volumes (`PHerc0268`, `PHerc0358`, `PHerc1218`, `PHerc1447`) would **LEAK 12 to 25 RESERVED SLICES** because `z_new` shifts *downward* relative to `z_orig`!
- **Verified Z-mapping used in `configs/eligible_scrolls.json`:** We evaluated the full `(X, Y)` plane at `z_orig = z_reserved_start` through the HARMOS fine v2 non-rigid transforms (`AndreasHad04/vctomo-align`, MIT, commit `a257f104`, median error `0.05–0.25 vx`, worst error `<= 1.46 vx`), took `floor(min_{x,y} z_new)`, and subtracted a conservative **`64`-voxel safety buffer** (`safe_cut = floor(z_new_min) - 64`) so zero voxels can ever bleed across the tilted physical boundary.

### 1.2 Master Table of All 13 Eligible Scrolls (23 Eligible Volumes + 3 Tracked Non-Eligible Scans)

Full machine-readable metadata (including S3/HTTPS URLs, exact 3×4 affines, and stage motor coordinates) is stored in [configs/eligible_scrolls.json](../configs/eligible_scrolls.json).

| Scroll | Original Eligible Vol (`2025*`) | µm / keV | Orig Shape `(Z, Y, X)` | `z_res` Orig (`floor(2Z/3)`) | Alternate Eligible `vctomo` (`20261223*`) | Alt Shape `(Z, Y, X)` | HARMOS `z_new` @ `z_res` `[min, max]` | Enforced Safe Cut (`-64` vx) | Other / Higher-Res Scans |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **PHerc0125** | `20250821151825` | 9.362 / 113 | `(20840, 8387, 8387)` | **13,893** | `20261223220532` | `(20976, 8388, 8388)` | `[13929.16, 13930.21]` | **13,865** | `20261202110721` (Dec 2 vctomo, official S3 affine, safe cut **13,865**) |
| **PHerc0191** | `20250821151635` | 9.362 / 113 | `(18977, 8387, 8387)` | **12,651** | `20261223220531` | `(18989, 8388, 8388)` | `[12684.33, 12685.67]` | **12,620** | None |
| **PHerc0211** | `20250821151803` | 9.362 / 113 | `(19416, 7948, 7948)` | **12,944** | `20261223201402` | `(19982, 7949, 7949)` | `[12977.65, 12979.50]` | **12,913** | None *(3 missing slices in orig; naive `2/3*Z_new=13321` leaks 342 slices!)* |
| **PHerc0257** | `20250821151750` | 9.362 / 113 | `(18872, 8388, 8388)` | **12,581** | `20261223202814` | `(18988, 8388, 8388)` | `[12614.21, 12614.80]` | **12,550** | None |
| **PHerc0268** | `20251110183117` | 8.640 / 116 | `(14833, 12145, 12145)` | **9,888** | `20261223214137` | `(14848, 12145, 12145)` | `[9874.66, 9878.12]` | **9,810** | None *(negative shift `-40..+2` vx!)* |
| **PHerc0358** | `20250821151737` | 9.362 / 113 | `(14744, 7783, 7783)` | **9,829** | `20261223203033` | `(15013, 7783, 7783)` | `[9817.04, 9821.75]` | **9,753** | None *(negative shift `-34..+1` vx!)* |
| **PHerc0800** | `20250521135224` | 8.640 / 116 | `(24298, 9867, 9867)` | **16,198** | *None* | — | — | — | None |
| **PHerc0813** | `20250821151723` | 9.362 / 113 | `(16993, 7947, 7947)` | **11,328** | `20261223203449` | `(17000, 7949, 7949)` | `[11355.24, 11356.31]` | **11,291** | None |
| **PHerc0826** | `20250821151701` | 9.362 / 113 | `(16920, 8169, 8169)` | **11,280** | *None* | — | — | — | None |
| **PHerc1203** | `20250820131727` | 9.362 / 113 | `(18977, 6844, 6844)` | **12,651** | `20261223201356` | `(18987, 6845, 6845)` | `[12681.93, 12684.82]` | **12,617** | **`20260319130212`** (`2.403 µm / 77 keV`, `[15137, 26493, 26493]`; see §1.3!) |
| **PHerc1218** | `20250521120456` | 8.640 / 116 | `(23247, 7593, 7593)` | **15,498** | `20261223210333` | `(23249, 7593, 7593)` | `[15473.96, 15478.26]` | **15,409** | None *(negative shift `-70..-1` vx!)* |
| **PHerc1447** | `20250521151220` | 8.640 / 116 | `(24297, 8343, 8343)` | **16,198** | `20261223155235` | `(24298, 8343, 8343)` | `[16172.90, 16178.11]` | **16,108** | **`20261223111419`** (`8.139 µm / 99 keV`, `[23878, 8732, 8732]`, Dec 5 remount; **FAIL-CLOSED**, see §1.3!) |
| **PHerc1545** | `20250821151648` | 9.362 / 113 | `(20961, 7506, 7506)` | **13,974** | *None* | — | — | — | None |

### 1.3 Higher-Resolution & Remount Scans of Eligible Scrolls

1. **`PHerc1203` — `20260319130212` (`2.403 µm / 0.22 m / 77 keV`, shape `[15137, 26493, 26493]`, scan `20250721080303`):**
   - **Exact Physical Z-Alignment Verified:** Although S3 `metadata.json` has `transforms: null`, `JasonW25/Scroll-Super-Resolution` (`data/meta/transforms.json`, MIT) publishes a landmark-fitted fine→coarse 3×4 affine matrix (verified to `0.01 vx` on `patch_manifest.json["1203"]` anchors):
     $$z_{\text{orig}}(x_f, y_f, z_f) = -8.136 \times 10^{-6} x_f + 2.571 \times 10^{-4} y_f + 0.2569074\, z_f + 7933.418.$$
     Evaluating all 8 corners of the **entire** `[15137, 26493, 26493]` volume maps it to:
     - `coarse X`: `[-22.10, 6781.25]`
     - `coarse Y`: `[16.25, 6822.49]`
     - **`coarse Z`: `[7933.20, 11828.78]`**
   - **Independent Motor-Z Corroboration:** ESRF BM18 stage motor metadata gives `20250820131727` (`z_start = -358.3 mm`, `z_end = -190.8626 mm`) and `20260319130212` (`z_start = -286.0552 mm`, `z_end = -255.3276 mm`, scanned the next day on the same mount), independently confirming `z_orig` lies in the middle ~7.7k–11.8k region.
   - **Compliance Verdict:**
     - **3D Ink Detection Prize (`$150k`):** **ENTIRE SCAN LIES `>= 822` COARSE VOXELS (`~7.7 mm`) STRICTLY BELOW `z_reserved_start = 12,651`.** Under `34_prizes.md` (*"The training restriction applies to that same region in all scans and reconstructions at any resolution... All other data, at any resolution, is yours to use however you like"*), `PHerc1203/20260319130212` is **100% outside the reserved region and legal** for the 3D Ink Prize!
     - **2027 Grand Prize (`$1M`):** **FORBIDDEN IF SUBMITTING `PHerc1203`** (*"Higher resolution scans of the submitted scroll volume, and data derived from them, cannot be used"*). Legal if submitting any of the other 12 scrolls.
     - **Guard Behavior:** `configs/eligible_scrolls.json` records `community_verified_affine` in full while keeping `block_entire_volume: true` (`z_reserved_start: 0`, fail-closed) by default until an official S3 transform exists (do not override unless intentionally building a 3D-Ink-Prize-only dataset with documented coordinate disclosure).
2. **`PHerc1447` — `20261223111419` (`8.139 µm / 1.65 m / 99 keV`, shape `[23878, 8732, 8732]`, scan `20261205165557`):**
   - Separate ESRF BM18 campaign remount on `2026-12-05` (`z_start = -385.4456 mm`, `z_end = -183.8342 mm`, `nb_scans = 24`, `.vcd3d.zarr` only) vs May 2025 scan (`z_start = -33.0 mm`, `z_end = -232.584 mm`).
   - No official S3 landmark transform exists, and **top-vs-bottom orientation is unverified** (could be inverted relative to `20250521151220`).
   - **Guard Behavior:** **STRICT FAIL-CLOSED (`z_reserved_start = 0`, entire volume blocked for training).**

---

## 2. Pretrained Models Compliance & Inventory Audit

### 2.1 Master Model Verdict Table

| Model / Family | Exact URL & Pinned SHA | License | Training Scrolls / Provenance | 3D Ink Prize Verdict | Notes / Action |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`ruiconte/argus-v3`** | `hf.co/ruiconte/argus-v3` (`dc8eaad65a`, `2026-11-18`) | MIT | 4 fine-tunes of `reader-v3` on `reader-v2-labels` (6 non-GP scrolls) + 24 pooled 2.4µm segs (4 non-GP) + `PHerc0814` transfer kernel | **`SAFE`** | **100% clean; ZERO GP scrolls.** Strongest clean 9µm teacher (`AUC 0.924` on `0841 w00`). |
| **`domenicor046/reader-v3`** | `hf.co/domenicor046/reader-v3` (`aee1d64bce`, `2026-10-20`) | MIT | 8 non-GP scrolls (`0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667, Paris4`) | **`SAFE`** | Explicitly whitelisted in `34_prizes.md`. |
| **`domenicor046/reader-v4`** | `hf.co/domenicor046/reader-v4` (`56c942feb4`, `2026-11-28`) | MIT | Same 8 non-GP scrolls as `reader-v3` | **`SAFE`** | Explicitly whitelisted in `34_prizes.md`. |
| **`domenicor046/reader-v5`** | `hf.co/domenicor046/reader-v5` (`187f7bd61d`, `2026-12-22`) | Weights CC BY-NC 4.0 / Code MIT | `reader-v3` + Jeff Chen `HercuLabels` (tainted by `HercUeNet` MAE on GP reserved regions) + `vincentl065` + `paranke/expanded9` | **`DISQUALIFIED`** | **NEVER use weights or ink maps.** MIT code/architecture ONLY may be retrained from scratch on clean data. |
| **`scrollprize/ink_9um`** | `hf.co/scrollprize/ink_9um` (`7109667e26`, `2026-08-14`) | MIT | 4 non-GP scrolls (`0139, 1667, Paris4, 0814`) | **`SAFE`** | Explicitly whitelisted in `34_prizes.md`. |
| **`scrollprize/surface_m7_nnunet`** | `hf.co/scrollprize/surface_m7_nnunet` (`cd83ccf7e1`, `2026-07-01`) | Apache-2.0 | `Dataset100_VesuviusSurface` (786 Kaggle surface-detection volumes) | **`SAFE`** | Explicitly whitelisted in `34_prizes.md`. |
| **`scrollprize/dinovol*`** (all 9 HF checkpoints) | `hf.co/scrollprize` (see §2.4 table) | MIT / Apache-2.0 / Open* | SSL pretraining (`pretrain_8_9um.json` incl. 39 volumes, zero ink info) | **`SAFE` (EXPLICIT EXCEPTION)** | Explicitly whitelisted in `34_prizes.md`. Best 8–9µm: `g256_compassrope_qknorm_step_781000`, `dinovol_8um_ps192_102126`, `dinovol_ps8_9.6um_101626`. |
| **`scrollprize/winding_surface_model`** *(v1)* | `hf.co/scrollprize/winding_surface_model` (`dcd02fe36a`, `2026-12-09`) | Unset (villa MIT) | Warm-start `Qualzz20/atlas-mini-h` + `build_esrf_unlabeled_pool.py` `z=[0.12Z, 0.88Z]` across ALL 13 GP scrolls! | **`DISQUALIFIED`** | **DO NOT USE.** Trained directly on high-Z reserved regions without `z_cut`. |
| **`scrollprize/winding_surface_model_v2`** | `hf.co/scrollprize/winding_surface_model_v2` (`00375ee93f`, `2026-12-15`) | Unset (villa MIT) | `dinovol` (`g256_compassrope`) + `window_index_192_v9_highz_cert` (`z < floor(2Z/3)` hard guard). Indirect: `certify_wrap_ids.py` ran frozen `atlas-mini-h` on bottom-2/3 windows. | **`SAFE_WITH_CAVEAT`** | Direct training 100% `< z_cut`; zero ink info; not yet listed in `34_prizes.md` static text (see §2.3). |
| **`scrollprize/winding_surface_model_v3`** | `hf.co/scrollprize/winding_surface_model_v3` (`c465422ef7`, `2026-12-18`) | Unset (villa MIT) | Warm-start `WSM-v2` + bottom-2/3 `hfiber_cache` (`praveen_pureh` + `s3_sd2_traced` via `fiber_tracer_large`, which used geometry-only `1447_5mm_v1`/`PHerc0125_3mm_v2` `.afv`). | **`SAFE_WITH_CAVEAT`** | **`phasesnap` README reports team cleared WSM-v3 for 3D Ink Prize**; confirm written clearance before using as model component (see §2.3). |
| **`scrollprize/stos`** | `hf.co/scrollprize/stos` (`38deedbfae`, `2026-12-05`) | MIT | 6 non-GP scrolls (`1667, 0139, Paris4, 0814, 0009B, 0500P2`) @ 2.2–2.4 µm | **`SAFE`** | Zero GP scrolls; clean surface-to-surface model. |
| **`scrollprize/ink_3d_dino_guided`** | `hf.co/scrollprize/ink_3d_dino_guided` (`73a7952546`, `2026-08-05`) | MIT | 8 non-GP scrolls (`Paris4, 0139, 0500P2, 0814, 0841, 1667, MAN5, 0009B`) + `dinovol_v2_ps8_with_paris4_352500` | **`SAFE`** | Zero GP scrolls; whitelisted backbone. |
| **`evilaliv3/rectina`** (`m1`–`m6`) | `hf.co/evilaliv3/rectina` (`237afe255f`, `2026-12-21`) | MIT | 87 segments across 8 non-GP scrolls (`0139, 0500P2, 0009B, Paris4, 0814, 1667, 0343P, 0172`) | **`SAFE`** | Verified in `m6/ckpt_020000_embedded_config.json`; ZERO GP scrolls. |
| **`JasonW25/Scroll-Super-Resolution`** (`r7_clean`, `r7_lite32`, `r7_lite16`) | `github.com/JasonW25/Scroll-Super-Resolution` (`weights/r7_*.pt`) | MIT | 4 non-GP scrolls (`0139, 0814, 0841, 0009B`; 507 train / 89 val) | **`SAFE`** | 100% clean, zero GP scrolls, fully reproducible via `train.py`. |
| **`JasonW25/Scroll-Super-Resolution`** (`v2e_lite16.pt`) | Same repo (`weights/v2e_lite16.pt`) | MIT | 4 non-GP scrolls (`0139, 0814, 0841, 0009B`), distilled from `r7_clean` | **`SAFE_WITH_CAVEAT`** | Data 100% clean, but README notes distillation training script is not yet in `train.py` (reproducibility risk unless published or re-implemented). |
| **`JasonW25/Scroll-Super-Resolution`** (`r10_v3_surfanom`, `v2e_lite16_vctomo`, `v2e_lite16_hybrid`) | Same repo (`weights/r10_v3_surfanom.pt`, `v2e_lite16_*.pt`) | MIT | Includes 160 patches of `PHerc1203` (`coarse_z in [8003, 10614]`, `> 2,000` vx below `z_res=12,651`) | **`SAFE_WITH_CAVEAT`** | Legal for 3D Ink Prize (non-reserved `PHerc1203` only), **FORBIDDEN on `PHerc1203` for Grand Prize** (uses `2.403 µm` scan); `v2e_*` also lacks published distillation code in `train.py`. |

### 2.2 Deep Dive: `domenicor046/reader-v5` (DISQUALIFIED) vs `ruiconte/argus-v3` (SAFE)

- **`domenicor046/reader-v5` (`sha 187f7bd61d`, `reader-v5.pt` sha256 `f0b95b10be...`) — STRICTLY `DISQUALIFIED`:**
  - **Author's Own Primary-Source Disclosure** (`domenicor046/reader-v5` README):
    > *"The Reader V3 corpus, hand labels from HercuLabels by Jeff Chen (PHerc0009B, 0139, 0500P2, 0814, 0846A) and vincentl065's ink labels. An earlier training stage also used part of Expanded9 by paranke. ... **Some of these labels are not allowed for the 3D Ink Detection Prize, so V5 and its maps can't be used as is to train a model for it.** The network itself is free to use there: retrain it from scratch on labels that are allowed."*
  - **Root-Cause Chain Verified in `Dreamskid/herculabels/herculabel/catalogue.json`:**
    1. Jeff Chen's hand-label zones (`chen_pherc0009b_hand`, `chen_pherc0500p2_hand`, `chen_pherc0814_hand`, `pherc0846a_chen`) are marked `prize_3d = False` / `reserved_model = "not recorded"` because Jeff Chen's label-discovery pipeline used `HercUeNet` (a 3D MAE pretrained on Grand Prize reserved regions without an official exception).
    2. `vincentl065/herculaneum-ink-labels` (`f27362f14f`) includes zones on eligible scrolls and mixed community teacher maps, and `paranke/vesuvius-expanded9-training-data` (`fabf840229`) was used in an earlier training stage.
  - **Hard Rule Enforcement:** NEVER download `reader-v5.pt` into training pipelines, NEVER distill from `reader-v5` ink maps, and NEVER initialize weights from `reader-v5`. Only the MIT-licensed 3D auto-focus architecture idea/code may be retrained from scratch on strictly clean data.

- **`ruiconte/argus-v3` (`sha dc8eaad65a`, `argus-v3.pth` sha256 `2d887d2b...`) — 100% `SAFE`:**
  - Verified across HF model card + GitHub `ruiconte/ink-swarm` (`v3` README, `native_v2_prep.py`, `transfer_prep.py`):
    1. **Initialization:** `domenicor046/reader-v3` (explicitly whitelisted in `34_prizes.md`).
    2. **Native 9 µm training data:** `domenicor046/reader-v2-labels` (`manifest.csv` verified row-by-row: 70 native segments across **6 non-eligible scrolls ONLY** — `PHerc0139`, `0500P2`, `0009B`, `0814`, `0343P`, `0172`).
    3. **Pooled 2.4 µm training data:** 24 aligned segments across **4 non-eligible scrolls ONLY** (`PHerc0139`, `1667`, `Paris4`, `0814`), degraded with a scan-transfer kernel fitted strictly on non-eligible `PHerc0814` segment `46527` (`transfer_prep.py`).
    4. **Final checkpoint:** Uniform weight average of 4 fine-tunes from that exact clean corpus. (`PHerc1447 w058/w060` were held-out evaluation-only benchmarks, never trained on.)
    5. **Conclusion:** Zero eligible Grand Prize scrolls were ever touched in any stage. **100% compliant** as teacher, ensemble peer, or initialization.

### 2.3 Deep Dive: `winding_surface_model` v1 vs v2 vs v3 & `domenicor046/phasesnap`

Because neither `WSM-v2` nor `WSM-v3` is yet listed verbatim in `docs/villa_ref/34_prizes.md`, we audited the full PR history (`ScrollPrize/villa` PR `#2922`, `#3017`, `#3050`), training configs, dataset loaders, and upstream dependencies line-by-line:

1. **`scrollprize/winding_surface_model` (v1, `dcd02fe36a`, PR `#2922`, `2026-12-09`) — `DISQUALIFIED`:**
   - Warm-started from `Qualzz20/atlas-mini-h` (`1a240d78b7`, `2026-12-06`, trained on **unfiltered** `ATLAS-15k` including its 1,810 reserved high-Z patches).
   - Used `atlas_winding/build_esrf_unlabeled_pool.py` (deleted in PR `#3017`), which sampled `z in [0.12*Z, 0.88*Z]` across **all 27 native ESRF scrolls including all 13 GP scrolls' reserved thirds** with ZERO `z_cut` guard!
2. **`scrollprize/winding_surface_model_v2` (v2, `00375ee93f`, `wsm_v2_ckpt_025000.pt`, PR `#3017`, `2026-12-15`) — `SAFE_WITH_CAVEAT`:**
   - **Clean direct training & runtime guard:** Re-partitioned all windows via `certify_wrap_ids.py:repartition_highz_index` with `compute_z_cut(z_max) = (2 * z_max) // 3` (`window_index_192_v9_highz_cert.json`), requiring `low_xyz[2] + side(192) + jitter(20) + margin(8) <= z_cut`. Both `dataset.py:1511` (`_read_ct` raises `RuntimeError` if `z0 + side > z_cut`) and `dataset.py:1359` (`pseudo_manifests` drops any cube with `bz + block_sz > z_cut`) enforce hard high-Z blocking at runtime.
   - **Backbone:** `init_backbone="dinovol"` loads explicitly whitelisted `scrollprize/g256_compassrope_qknorm_step_781000`.
   - **Residual upstream caveat (geometry-only, zero ink):** `certify_wrap_ids.py:12` used frozen `Qualzz20/atlas-mini-h` (`band_p` normal streamlines) ONLY inside bottom-2/3 `train_windows` to certify integer wrap-ID deltas between pairs of `ATLAS-15k` patches; `atlas-mini-h` itself was trained on unfiltered `ATLAS-15k` (`2026-12-06`).
3. **`scrollprize/winding_surface_model_v3` (v3, `c465422ef7`, `winding_surface_model_v3.pt`, PR `#3050`, `2026-12-18`) — `SAFE_WITH_CAVEAT`:**
   - Warm-starts from `wsm_v2_ckpt_025000.pt` (`atlas_joint_192_v14_hfiber.json`) on the exact same high-Z-certified `window_index_192_v9_highz_cert.json` + `pseudo_manifests` (`z < z_cut`), adding `hfiber_cache_dirs` (`praveen_pureh` + `s3_sd2_traced`) computed ONLY on those bottom-2/3 cubes.
   - **Residual upstream caveat #2 (geometry-only, zero ink):** `build_hfiber_cache_gpu.py` generates `s3_sd2_traced` using `scrollprize/fiber_tracer_large` (`sha e1d05c5e53`, `2026-10-16`), whose `config.json` trained on 5 fiber-only `.afv` databases including `1447_5mm_v1.afv` (`PHerc1447/20250521151220`) and `PHerc0125_3mm_v2.afv` (`PHerc0125/20250821151825`) without a published z-range cap.
   - **Organizer clearance & risk guidance:** `domenicor046/phasesnap` README L20 states explicitly: *"the team has cleared WSM v3 for the 3D Ink Prize"* (consistent with `34_prizes.md` exempting geometry/SSL models with zero ink info). **Recommendation:** Safe to use `domenicor046/phasesnap` (which only applies `WSM-v3` geometry snapping to 27 non-GP human ink segments), and confirm written organizer clearance (Discord / `34_prizes.md` update) before baking `WSM-v2/v3` weights directly inside our final inference or auxiliary-supervision model (otherwise use explicitly whitelisted `scrollprize/surface_m7_nnunet` or a surface head trained cleanly on `ATLAS-15k fabd0c5` `3DINK_PRIZE_ALLOWED == True`).

### 2.4 Full `scrollprize/dinovol*` Checkpoint Inventory & Best 8–9 µm Selection

All checkpoints below are covered by `34_prizes.md`'s explicit exception for *"the DINOVOL checkpoints released by the Vesuvius Challenge team on Hugging Face"*:

| Checkpoint ID (`scrollprize/...`) | Pinned SHA | Modified | Weight File(s) | Resolution / Role | Recommendation for 8–9 µm 3D Ink |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`g256_compassrope_qknorm_step_781000`** | `b84d07080a` | `2026-10-29` | `g256_compass_qknorm_checkpoint_step_781000.pt` | Native 8–9 µm, `256³` global crops, Compass-RoPE + QK-Norm (781k steps) | **#1 TOP PICK** — proven strongest backbone (used by `WSM-v2/v3` and `atlas-mini-h`). |
| **`dinovol_8um_ps192_102126`** | `1dcc3f533e` | `2026-10-21` | `teacher_step_640000.pt` | Native 8–9 µm, `192³` crop SSL (640k steps) | **#2 PICK** — strong native 8–9 µm alternative for `192³` crops. |
| **`dinovol_ps8_9.6um_101626`** | `02164a5b60` | `2026-10-16` | `teacher_305k.pt` | 9.6 µm, patch size `ps=8` (305k steps) | **#3 PICK** — higher spatial token density (`ps=8` vs `ps=16`) at ~9 µm. |
| `dinovol_v2_ps8_with_paris4_352500` | `6a8cccbafe` | `2026-06-04` | `dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt` | 2.4 µm, 215.9M ViT-24, `ps=8`, MIT, 11 non-GP vols | Best for 2.4 µm / 2× SR (`4.5 µm`) experiments; used by `ink_3d_dino_guided`. |
| `dinovol_v2_ps6_step032350` | `2ad412b7bc` | `2026-06-30` | `dinovol_v2_ps6_step032350_teacher_backbone.pt` | 2.4 µm, `ps=6`, MIT | Experimental ultra-fine token grid (32k steps only). |
| `dinovol_v2_ps8_supcon3class_step362500` | `983bf00da2` | `2026-07-02` | `frozen_dino_backbone__3class_supcon__step_362500.pt` | 2.4 µm fiber supcon fine-tune (`Paris4 + 0332`), MIT | Fiber-specialized 2.4 µm backbone. |
| `dinov2_ps8` / `dinov2_ps16_crop256` | `b0b2e9de3e` / `fccc4eaaa5` | `2026-03` | `dinov2_ps8.pt` / `dinov2_ps16_crop256.pt` | Older v1 checkpoints, Apache-2.0 | Superseded by Oct 2026 checkpoints above. |
| `dinovol_eval_surfaces` | `0b2dfb888d` | `2026-10-22` | `last.pt` | Surface linear/decoder eval probe | Evaluation artifact only. |

---

## 3. Datasets Compliance & Inventory Audit

### 3.1 Master Dataset Verdict Table

| Dataset | Exact URL & Pinned Rev/SHA | License | Scrolls / Scope | 3D Ink Prize Verdict | Mandatory Filtering / Caveats |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`Qualzz20/ATLAS-15k`** | `hf.co/datasets/Qualzz20/ATLAS-15k` (`rev fabd0c5` / `fabd0c5496`) | MIT | 28 scrolls (15 non-GP + 13 GP), 14,678 patches (`2,305.7 cm²`) | **`SAFE_AFTER_FILTER` (EXPLICIT EXCEPTION)** | MUST filter `3DINK_PRIZE_ALLOWED == True` (**12,868** allowed / **1,810** blocked) **AND** check CT crop `margin_z` via `ReservedZGuard`! |
| **`scrollprize/datasets` — `ink/`** | HF bucket `scrollprize/datasets/ink/` | CC BY-NC 4.0 | 8 non-GP folders (`0009b, 0139, 0500p2, 1667, 814, 841, man5, phercparis4`) + `unused/` (non-GP) | **`SAFE`** | Zero GP scrolls. |
| **`scrollprize/datasets` — `ink_9um/`** | HF bucket `scrollprize/datasets/ink_9um/` | CC BY-NC 4.0 | 24 aligned 2.4→9.6µm segs (`0139, 1667, Paris4, 0814`) + 5 native 9.362µm (`0139`) | **`SAFE`** | Zero GP scrolls. Core clean 9 µm benchmark set. |
| **`scrollprize/datasets` — `stos/`** | HF bucket `scrollprize/datasets/stos/` | MIT | 19,094 rows across 6 non-GP scrolls (`1667, 0139, Paris4, 0814, 0009B, 0500P2`) | **`SAFE`** | Zero GP scrolls; organizer `err` explicitly confirmed usable (`2026-12-11`). |
| **`scrollprize/datasets` — `surfaces/`** | HF bucket `scrollprize/datasets/surfaces/` | CC BY-NC 4.0 / Kaggle | `2um_032726/` (6 non-GP scrolls) + `kaggle/` (892 surface volumes) | **`SAFE`** | Zero GP scrolls. |
| **`domenicor046/reader-v2-labels`** | `hf.co/datasets/domenicor046/reader-v2-labels` (`112fe71eb7`) | MIT | 70 native segments across 6 non-GP scrolls (`0139, 0500P2, 0009B, 0814, 0343P, 0172`) | **`SAFE`** | Verified row-by-row in `manifest.csv`; zero GP scrolls. |
| **`domenicor046/phasesnap`** | `hf.co/datasets/domenicor046/phasesnap` (`7ec15a7e14`) | CC BY-NC 4.0 (data) / MIT (code) | 27 segments across 6 non-GP scrolls (`0139, 0841, 0814, 0500P2, 1667, Paris4`, `123.6 cm²`, ~540M vx) | **`SAFE`** *(WSM-v3 team-cleared)* | High-value 3D-snapped labels (`38.6% -> 15.4%` fewer air-gap labels). Zero GP scrolls; snapped with team-cleared `WSM-v3`. |
| **`GreenTomato5/herculaneum-strips`** *(Dec 23 labels)* | `hf.co/datasets/GreenTomato5/herculaneum-strips` (`b0321ee0df`, `2026-12-24T02:14Z`) | MIT (labels) / CC BY-NC (scans) | 4 non-GP scrolls ONLY (`PHerc0814` z=896–5504, `PHerc0841` z=8500–15000, `PHerc0139`, `PHerc1451` z=1154–16859) | **`SAFE`** | 485 complete + 589 partial letters + hand-painted `PHerc1451`. Underlying maps verified clean (`HercuLabels`: `reserved_model="no"`). |
| **`GreenTomato5/herculaneum-winding-meshes`** | `hf.co/datasets/GreenTomato5/herculaneum-winding-meshes` (`04b7eab94d`, `2026-12-21`) | CC BY-NC 4.0 | Same 4 non-GP scrolls (`0814, 0841, 0139, 1451`) | **`SAFE`** | Zero GP scrolls. |
| **`nestorvfx/vesuvius-ink-training`** | `hf.co/datasets/nestorvfx/vesuvius-ink-training` (`c021914b0f`) | CC BY-NC 4.0 | `stacks/`: 7–12 non-GP objects (`166.46 cm²`); **`pretraining/`: 62 `.npz` chunk lists incl. ALL 13 GP scrolls UNFILTERED!** | **`SAFE_AFTER_FILTER`** | **CRITICAL TRAP:** Use `stacks/` ONLY; **STRICTLY FORBID `pretraining/`** unless every chunk is gated through `ReservedZGuard`! |
| **`paranke/vesuvius-814-841-9b-studio-training-data`** | `hf.co/datasets/paranke/vesuvius-814-841-9b-studio-training-data` (`a63c3796eb`, `gated=auto`) | CC BY-NC 4.0 | 199 datasets across 3 non-GP scrolls (`PHerc0814, PHerc0841, PHerc0009B`) | **`SAFE`** | Verified across all 1,870 sibling files (`0268` substring was only a crop coord `c0035-0268` on `9b`). Note `gated=auto` & `HercuLabels` `inferred` note on Studio teacher `PS48`. |
| **`pscamillo/vesuvius-eligible-meshes-ink9`** | `hf.co/datasets/pscamillo/vesuvius-eligible-meshes-ink9` (`dd968475bc`) | MIT | 336 raw `ink_9um` prediction pairs across **8 GP scrolls** (`0125, 0211, 0257, 0268, 0358, 0800, 0813, 0826`) | **`SAFE_AFTER_FILTER` (SKIP RECOMMENDED)** | **CRITICAL TRAP:** 6 of 8 scrolls reach straight into the reserved third (`0125, 0211, 0268, 0358, 0800, 0813`)! Plus swapped `_reverse` labels & unscreened raw predictions. |
| **`Dreamskid/herculabels`** *(bonus provenance catalog)* | `github.com/Dreamskid/herculabels` | Mixed (per zone) | Unified catalog of community ink zones with `prize_3d` & `reserved_model` audit flags | **`SAFE_AFTER_FILTER`** | MUST filter strictly `prize_3d == True` (excludes Jeff Chen `HercUeNet` zones & GP-reserved zones). |
| **Public AWS S3 segments & ink labels** | `s3://vesuvius-challenge-open-data/` | CC BY-NC 4.0 | Non-GP scrolls (7 with `ink-labels`, 14 with segments) + 3 GP scrolls (`0211, 0800, 1447`: 25 segments total) | **`SAFE_AFTER_FILTER`** | All non-GP scrolls = `SAFE`. On `PHerc1447`, **10 of 18 segments (`20250502180708..20250502185519`) ARE INSIDE THE RESERVED THIRD AND STRICTLY FORBIDDEN!** |

### 3.2 `Qualzz20/ATLAS-15k` (`rev fabd0c5`) Per-Scroll Breakdown & Halo Warning

Directly verified across all 18 parquet shards (`train-00000-of-00018.parquet` .. `train-00017-of-00018.parquet` at `rev fabd0c5`): **14,678** rows across 28 scrolls (`2,305.7 cm²`), of which **12,868 (`87.67%`)** have `3DINK_PRIZE_ALLOWED == True` and **1,810 (`12.33%`)** have `3DINK_PRIZE_ALLOWED == False`. Every single `True` row satisfies `box_max_xyz[2] < z_reserved_start`, and every single `False` row satisfies `box_max_xyz[2] >= z_reserved_start`:

| Scroll | Eligible GP? | Total Patches | Allowed (`True`) | Reserved (`False`) | `z_reserved_start` | Max `box_max_z` (`True`) | Min `box_max_z` (`False`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PHerc0125** | Yes | 1,038 | 739 | 299 | 13,893 | 13,870 *(23 vx gap)* | 13,899 |
| **PHerc0191** | Yes | 68 | 34 | 34 | 12,651 | 10,958 | 12,965 |
| **PHerc0211** | Yes | 103 | 101 | 2 | 12,944 | 9,373 | 15,609 |
| **PHerc0257** | Yes | 44 | 27 | 17 | 12,581 | 12,520 *(61 vx gap)* | 13,308 |
| **PHerc0268** | Yes | 22 | 3 | 19 | 9,888 | 4,345 | 10,040 |
| **PHerc0358** | Yes | 86 | 73 | 13 | 9,829 | 9,783 *(46 vx gap)* | 9,941 |
| **PHerc0800** | Yes | 2,022 | 1,823 | 199 | 16,198 | **16,195 *(3 vx gap!)*** | 16,285 |
| **PHerc0813** | Yes | 580 | 368 | 212 | 11,328 | **11,324 *(4 vx gap!)*** | 11,332 |
| **PHerc0826** | Yes | 618 | 391 | 227 | 11,280 | **11,269 *(11 vx gap!)*** | 11,289 |
| **PHerc1203** | Yes | 812 | 533 | 279 | 12,651 | 12,622 *(29 vx gap)* | 12,656 |
| **PHerc1218** | Yes | 739 | 618 | 121 | 15,498 | **15,488 *(10 vx gap!)*** | 15,577 |
| **PHerc1447** | Yes | 1,477 | 1,282 | 195 | 16,198 | 16,038 *(160 vx gap)* | 16,206 |
| **PHerc1545** | Yes | 685 | 492 | 193 | 13,974 | **13,966 *(8 vx gap!)*** | 13,987 |
| **15 Non-GP Scrolls** (`0009B, 0139, 0175A/B, 0306B, 0343, 0483A/B, 0490A/B, 0814, 0841, 0846A/B, 1451`) | No | 6,384 | 6,384 | 0 | — | — | — |
| **TOTAL** | **13 GP / 15 Non-GP** | **14,678** | **12,868** | **1,810** | — | — | — |

> **MANDATORY HALO GUARD:** Directly verified above, `PHerc0800` has an allowed patch reaching `z = 16,195` (just **3 voxels** below `z_reserved_start = 16,198`), `PHerc0813` reaches `11,324` (**4 vx** below `11,328`), and `PHerc1545` reaches `13,966` (**8 vx** below `13,974`). Because `3DINK_PRIZE_ALLOWED` checks only the surface patch geometry, extracting a `192³` or `256³` CT crop around those patches without checking crop padding WOULD IMMEDIATELY VIOLATE THE RESERVED REGION! Always gate `(scroll, volume_id, z0, z1, margin_z=...)` through `assert_crop_allowed()`.

### 3.3 Public AWS S3 Segments & Ink Labels Audit

- **Non-eligible scrolls (`SAFE` — zero reserved restriction):**
  - Scrolls with official human **`ink-labels`** in `s3://vesuvius-challenge-open-data/`: `PHerc0009B` (19 segs, 1 `ink-labels`), `PHerc0139` (39 segs, 8 `ink-labels`), `PHerc0500P2` (46 segs, 1 `ink-labels`), `PHerc0814` (19 segs, 1 `ink-labels`), `PHerc0841` (3 segs, 3 `ink-labels`), `PHerc1667` (20 segs, 6 `ink-labels`), `PHercParis4` (82 segs, 8 `ink-labels`).
  - Additional non-eligible scrolls with public segments / `ink-detection` maps: `PHerc0172` (53), `PHerc0306B` (1), `PHerc0332` (2), `PHerc0343` (1), `PHerc0343P` (8), `PHercMAN5` (1), `PHercMANBp` (11).
- **Eligible scrolls with public S3 segments (`SAFE_AFTER_FILTER` — ZERO human `ink-labels`, model `ink-detection` only):**
  - `PHerc0211` (`z_res = 12,944`): 1 segment (`20261028201525`, `z = [7524.4, 9312.4]`) — below reserved (`3,631.6` vx margin).
  - `PHerc0800` (`z_res = 16,198`): 6 segments (`20251028213516`..`20251029010146`, `z = [10852.6, 13262.7]`) — all below reserved (`>= 2,935` vx margin).
  - `PHerc1447` (`z_res = 16,198`): 18 segments total:
    - **10 STRICTLY FORBIDDEN (INSIDE RESERVED THIRD):** `20250502180708`, `20250502180748`, `20250502182142`, `20250502182456`, `20250502183138`, `20250502183421`, `20250502184201`, `20250502184658`, `20250502184845`, `20250502185519` (`z = [20363.4, 24977.7]`).
    - **8 BELOW RESERVED:** `20250502205333` (`z = [12608.1, 16015.6]` — **only `182.4` vx margin**, check `margin_z`!), `20250702235910` (`z <= 14115.8`), `20250703025628` (`z <= 6978.5`), `20250703034159` (`z <= 7203.1`), `20251105093211` (`z <= 15278.2`), and `20260928183143/44/45` (`w058/w060/w062`, `z <= 14499.8`).

### 3.4 `pscamillo/vesuvius-eligible-meshes-ink9` Reserved-Third Overlap Details

Of the 8 eligible GP scrolls in `pscamillo/vesuvius-eligible-meshes-ink9` (336 pairs of unscreened `ink_9um` inference maps), **6 scrolls directly violate `z_reserved_start`**:
- `PHerc0125`: meshes reach `z = 17,136` (`> 13,893`)
- `PHerc0211`: meshes reach `z = 14,512` (`> 12,944`)
- `PHerc0268`: meshes reach `z = 12,272` (`> 9,888`)
- `PHerc0358`: meshes reach `z = 11,280` (`> 9,829`)
- `PHerc0800`: meshes reach `z = 17,072` (`> 16,198`)
- `PHerc0813`: meshes reach `z = 14,896` (`> 11,328`)

Combined with the repo's own caveat that `_reverse` / forward labels are swapped and outputs are unscreened raw predictions, **we recommend skipping this dataset entirely** (or strictly filtering every mesh's full Z-extent + `margin_z` through `ReservedZGuard` if ever used for bottom-2/3 pseudo-labeling).

---

## 4. Programmatic Reserved-Z Guard & Disclosure Protocol

Every data loader, dataset builder, SSL sampler, and pseudo-labeler MUST gate every crop through [src/vesuvius3d/reserved_guard.py](../src/vesuvius3d/reserved_guard.py):

```python
from vesuvius3d.reserved_guard import (
    assert_crop_allowed,
    TrainingRegionLogger,
    ReservedRegionViolationError,
)

# 1. Gate every training crop BEFORE reading voxels (supports level>0 downsampling & margin_z padding):
assert_crop_allowed(
    scroll="PHerc0211",
    volume_id="20261223201402",  # HARMOS safe_cut = 12913 (blocks naive 2/3*Z_new=13321 leak!)
    z0=12000, z1=12256,
    y0=1000, y1=1256,
    x0=1000, x1=1256,
    margin_z=32,
)

# 2. Record all training regions for mandatory submission disclosure:
logger = TrainingRegionLogger(
    csv_path="logs/training_regions.csv",
    jsonl_path="logs/training_regions.jsonl",
)
logger.log_region(
    scroll="PHerc0211", volume_id="20261223201402",
    z0=12000, z1=12256, y0=1000, y1=1256, x0=1000, x1=1256,
    margin_z=32, split="train", source_dataset="ATLAS-15k@fabd0c5",
)
```

Key safety guarantees verified by `pytest tests/test_reserved_guard.py`:
- **Half-open exact boundary:** `z1 == z_reserved_start` allowed; `z1 == z_reserved_start + 1` (or `z1 + margin_z > z_reserved_start`) raises `ReservedRegionViolationError`.
- **Fail-closed on unknown & unregistered volumes:** Any unregistered volume ID on an eligible scroll (including `PHerc1203/20260319130212` and `PHerc1447/20261223111419`) raises `ReservedRegionViolationError`.
- **Anti-bypass canonicalization:** Normalizes aliases (`"PHerc. 125"`, `"0125"`, `"125"`, S3/HTTPS full volume URLs, long volume IDs) so no alternate spelling can evade the guard.
- **Downsampled pyramid levels:** Scales `[z0, z1)` and `margin_z` by `2**level` back to level-0 coordinates before checking.
- **Post-hoc auditability:** `TrainingRegionLogger.verify_log_file(path)` re-validates every logged training region in CSV or JSONL disclosure logs against `configs/eligible_scrolls.json`.
