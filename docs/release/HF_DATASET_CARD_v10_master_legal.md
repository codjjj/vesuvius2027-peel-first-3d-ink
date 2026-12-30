---
license: cc-by-nc-4.0
task_categories:
  - image-segmentation
tags:
  - vesuvius-challenge
  - herculaneum
  - 3d-ink-detection
  - micro-ct
  - papyrology
pretty_name: Vesuvius 2027 3D Ink Detection — v10_master_legal Corpus (66.85 GB, 0 Reserved Violations)
size_categories:
  - 10K<n<100K
---

# Vesuvius Challenge 2027 — `v10_master_legal` Training Corpus (`66.85 GB`, `0` Reserved Violations)

A polarity-verified, strictly non-reserved multi-corpus release curated for the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize** (`2027-01-10` deadline). Every single shard, cube, and disclosed upstream coordinate is programmatically checked against the **Reserved-Z Firewall** (`src/vesuvius3d/reserved_guard.py`) using exact non-rigid HARMOS v2 physical Z mappings (`configs/eligible_scrolls.json`) so that **ZERO voxels overlap the highest-z third of any of the 13 eligible Grand Prize scrolls** (across original `2025*` nabu volumes, `20261223*` vctomo reconstructions, and all higher-resolution scans).

- **License:** Creative Commons Attribution-NonCommercial 4.0 International (**`CC BY-NC 4.0`** — [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md))
- **Total Immutable Archive Size:** **`66.85 GB`** (`66,850,170,880 B` / `62.26 GiB` across **7** `.tar` archives)
- **Unified Verified Disclosure (`training_disclosure_v10_unified.csv`):** **`21,773` verified rows** (`14,749` `v4_master_legal` ink shards + `912` Wave-18 `vctomo`/blank shards [`639` strictly `prize_3d == True` / `reserved_model == "no"` `Dreamskid/herculabels` + `273` legal lower-2/3 blank] + `597` `m7_multisheet_vctomo_v1` `192³` cubes + `59` upstream legal lower-2/3 GP sheets from `AndreasHad04/kalamos@54271242` in `config/upstream_kalamos_s_a_gp_sheets_59.csv`, plus `5,456` `run_disclosure` cross-check rows logging the exact same `4,544 + 639 + 273` shards consumed during Wave-18 training runs — **not** undisclosed extra shards; **`0` reserved violations**, **`0` held-out/lockbox leaks**, **`0` `PHerc0800` blank-eval moat hits**, **`0` `reserved_model != "no"` / `author_caution` rows**)
- **Zero-Ink-Training Held-Out & Blind Lockbox Guarantee (`0` training rows):** `PHerc0211`, `PHerc0826`, `PHerc1447`, `PHerc1545`, `PHerc1451`, `PHerc0306B`, `PHerc0846A`, `PHerc0846B`, and the `PHerc0800` blank-eval moat (`[11500, 14000)`) have **`0`** training shards/cubes *(whitelisted MIT `Qualzz20/ATLAS-15k@fabd0c5`, used upstream strictly for surface-only `AtlasMiniH` with zero ink labels, includes non-reserved surface patches on these scrolls)*.

---

## 1. Immutable 7-Archive Release Inventory (`66.85 GB`, Verified 64-Hex SHA-256)

| Archive | Exact Bytes | Size (GB) | Exact 64-Hex SHA-256 | Contents & Compliance Summary | Reserved Violations |
| :--- | ---: | ---: | :--- | :--- | :---: |
| `train_v3p1_master_legal.tar` | `21,663,354,880` | `21.66` | `113696e080d2441f5f42ee52f198f5b35cc9ba168fc766d30ac38848a89163d3` | `4,544` ink shards (`4,385` non-GP + `159` `PHerc0800` lower-2/3 blank; `+5,807 vx` raw margin) | **`0`** |
| `train_v4_vincentl065.tar` | `33,225,707,520` | `33.23` | `4ac06f5d97a3b86895df87e0ed33d98204861a062dcd96db92c77473b1ee331f` | `7,229` human/retraced `role == "reference"` ink shards (`0` GP scrolls) | **`0`** |
| `train_v4_gp_lower23_consensus_v2.tar` | `1,964,349,440` | `1.96` | `e1bcd2e4bcf7c5817ee10ad60d20a102f8895a66ab55110e9a6710ea796a1c44` | `2,161` shards (`671` GP lower-2/3 across 8 scrolls @ `margin_z=512`, raw `>= +561 vx` + `1,490` non-GP) | **`0`** |
| `train_v4_vctomo_0139_0814.tar` | `4,209,940,480` | `4.21` | `b62e302b1c0442eebe839196da68114471a6005114f020b29752f181a17ed730` | `815` native `20261223*` `113 keV vctomo` human-labeled shards (`PHerc0139`: `602`, `PHerc0814`: `213`; `0` GP) | **`0`** |
| `w18_dreamskid_vctomo_subpix_v2_prize3d.tar` | `1,344,716,800` | `1.34` | `9a9b9a437ecf042291405c51f13f81f9d0c12fa0533380a30b57bc3826e99107` | `639` strictly `prize_3d == True` / `reserved_model == "no"` sub-pixel `vctomo` ink shards from `Dreamskid/herculabels` (`CC BY-NC 4.0`, `0` GP scrolls, `0` `author_caution`) | **`0`** |
| `w18_legal_blank_vctomo.tar` | `574,760,960` | `0.57` | `3267d5f89fadbccda6bb20ceec8d721e5f92bc72479a814b890057494b36e04d` | `273` legal lower-2/3 blank `vctomo` shards (`PHerc0268`: `150`, `PHerc0800`: `123`; `0` moat hits) | **`0`** |
| `m7_multisheet_vctomo_v1.tar` | `3,867,340,800` | `3.87` | `9b29454b71781742ff144f9749705fd5da461f0d6029fc011838202aed612a29` | `597` `192³` `20261223` multi-sheet cubes (`397` ROSSAAT + `200` ATLAS-15k; `273` GP lower-2/3 @ `margin_z=256`, tightest raw eff `+391 vx`) | **`0`** |
| **Total Immutable Bundle** | **`66,850,170,880`** | **`66.85`** | — | **`15,661` ink/blank shards + `597` M7 cubes** (+ disclosure CSVs/JSONs) | **`0`** |

### Included Authoritative Disclosure Files
- `training_disclosure_v10_unified.csv` + `training_disclosure_v10_unified_summary.json` (`21,773` deduplicated, sanitized, fail-closed verified rows: `16,317` unique corpus + upstream `kalamos_s_a` coordinates plus `5,456` `run_disclosure` runtime cross-check rows of the exact same `4,544` `v3p1` + `639` `w18_dreamskid_v2_prize3d` + `273` `w18_blank` shards — `0` undisclosed shards!)
- Modular source disclosures: `training_disclosure_v4_master.csv` (`14,749` rows), `training_disclosure_w18_v2_prize3d.csv` (`912` rows), `training_disclosure_m7_vctomo_597.csv` (`597` rows), and `config/upstream_kalamos_s_a_gp_sheets_59.csv` (`59` rows)

---

## 2. Exact 13-Scroll Eligible GP2027 Level-0 Z Margin Summary (`0` Violations)

All eligible-scroll rows in `training_disclosure_v10_unified.csv` (covering `ink`, `surface_m7`, `run_disclosure`, and `upstream_ink_kalamos_s_a`) pass `ReservedZGuard` fail-closed (`audit_submission_compliance.py --strict-release --require-disclosure --unified-disclosure-csv ... -> PASSED=True`):

| Eligible GP2027 Scroll | Corpus Roles Present | Total Unified Rows | Tightest Margin Below `z_reserved_start` (level-0 vx) | Reserved Violations |
| :--- | :--- | ---: | ---: | :---: |
| `PHerc0125` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `228` | `+924 vx` | **`0`** |
| `PHerc0191` | `ink`, `surface_m7` | `107` | `+1,249 vx` | **`0`** |
| **`PHerc0211`** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |
| `PHerc0257` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `83` | `+135 vx` | **`0`** |
| `PHerc0268` | `ink`, `run_disclosure`, `surface_m7` | `317` | `+1,581 vx` | **`0`** |
| `PHerc0358` | `ink` | `74` | `+2,304 vx` | **`0`** |
| `PHerc0800` | `ink`, `run_disclosure`, `upstream_ink_kalamos_s_a` | `566` | `+4,944 vx` *(0 moat hits)* | **`0`** |
| `PHerc0813` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `214` | `+576 vx` | **`0`** |
| **`PHerc0826`** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |
| `PHerc1203` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `152` | `+49 vx` *(padded @ `margin_z=512`)* | **`0`** |
| `PHerc1218` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `126` | `+56 vx` *(`upstream_ink_kalamos_s_a`)* | **`0`** |
| **`PHerc1447`** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |
| **`PHerc1545`** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |

---

## 3. Upstream Data, Label & Teacher Attribution

- **Vesuvius Challenge Open Data** (`s3://vesuvius-challenge-open-data`, `CC BY-NC 4.0`): ESRF BM18 micro-CT scans, `20261223*` `vc_tomography` reconstructions, and public non-reserved segments.
- **`Dreamskid/herculabels` (`CC BY-NC 4.0`):** Non-GP strictly `prize_3d == True` / `reserved_model == "no"` sub-pixel human and `team_2um_map` `vctomo` labels curated into `w18_dreamskid_vctomo_subpix_v2_prize3d.tar` (`639` shards, `0` GP2027 scrolls, `0` `author_caution`).
- **`vincentl065/herculaneum-ink-labels@f27362f` (MIT):** Human/retraced `role == "reference"` ink labels (`style_A` + `style_C` centerlines) across non-GP scrolls and fragments.
- **`domenicor046/reader-v2-labels`** & **`domenicor046/phasesnap`:** Non-GP high-resolution ink annotations (with Villa #2243 `(-2,-2)` alignment fix) and PhaseSnap stacks.
- **`GreenTomato5/herculaneum-strips`** & **`nestorvfx/vesuvius-ink-training`:** Non-GP ink annotations and `2.40 µm` segments (`PHerc0009B, 0139, 0814, 1667`).
- **`ROSSAAT/herculaneum-traced-sheets@f6c3647` (`CC BY-NC 4.0`)** & **`Qualzz20/ATLAS-15k@fabd0c5` (MIT, `3DINK_PRIZE_ALLOWED == True`):** Multi-sheet `20261223` surface training cubes (`m7_multisheet_vctomo_v1.tar`).
- **`AndreasHad04/vctomo-align` (HARMOS v2, MIT):** Sub-voxel non-rigid transforms between `2025*` nabu and `20261223*` vctomo reconstructions.
- **`AndreasHad04/kalamos@54271242` (`kalamos_s_a`, MIT):** Upstream parent of `ka_v4_w35` & `autofocus3d_v2`; includes `59` verified legal lower-2/3 GP2027 sheets (`433.01 cm²`, `0` reserved violations) fully disclosed in `config/upstream_kalamos_s_a_gp_sheets_59.csv`.
- **`paranke/vesuvius-studio-multiscroll-cpt-20261023@850062aad84a` (`CC BY-NC 4.0`):** Audited `SAFE_FOR_KD` offline distillation teachers (`studio_multiscroll_cpt_ema` & `studio_softloss_ema`; `0` GP2027 training pixels; non-eligible `PHerc0841` in-dist disclosed and strictly excluded from model selection).
