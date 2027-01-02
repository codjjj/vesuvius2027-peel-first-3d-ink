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
pretty_name: Vesuvius 2027 3D Ink Detection — v13 Peel-Native Legal Lower-2/3 Corpus (2.67 GB, 0 Reserved Violations)
size_categories:
  - 1K<n<10K
---

# Vesuvius Challenge 2027 — `v13` Peel-Native Legal Lower-2/3 Corpus (`2.67 GB`, `0` Reserved Violations)

Incremental peel-native training dataset bundle curated for **Peel-First 3D `v13.0` (`v13_champ`)** on the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize** (`2027-01-10 23:59 PT`), complementing our immutable `66.85 GB` `v10_master_legal` base release ([`codjjj/vesuvius2027-peel-first-v10-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets) @ `c6cccf379b8b4c09d976101bdbb81d8f0d08526e`) and `3.69 GB` `v12` Stage-2 release ([`codjjj/vesuvius2027-peel-first-v12-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v12-datasets) @ `0ab28d5be95bedf1d876451593fb9c9e8b0f3e4c`).

Every shard coordinate is programmatically verified against the **Reserved-Z Firewall** ([`src/vesuvius3d/reserved_guard.py`](../../src/vesuvius3d/reserved_guard.py)) with non-rigid HARMOS v2 physical Z mappings ([`configs/eligible_scrolls.json`](../../configs/eligible_scrolls.json)): **`0` voxels overlap the reserved highest-z third of any of the 13 eligible Grand Prize scrolls** (`0` violations across all `3,472` `v13` peeled shards and all **`30,563`** rows in `training_disclosure_v13_unified.csv`).

- **License:** Creative Commons Attribution-NonCommercial 4.0 International (**`CC BY-NC 4.0`**) overall; `PHerc1451` shards (`256` shards) derive from MIT labels (see [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md)).
- **Total Incremental Archive Size:** **`2.67 GB`** (`2,862,888,960 B` in `v13_peeled_ink_dual.tar`; `3,472` total peel-native shards; built by [`scripts/build_v13_peeled_ink_dual.py`](../../scripts/build_v13_peeled_ink_dual.py)).
- **Why Peel-Native Shards (`v13_peeled_ink_dual.tar`):** Prior `v10`/`v12` readers trained strictly on human-mesh (`tifxyz`) unwrapped slabs, leaving a distribution shift against inference-time single-crop M7-peeled slabs (which include local peeling tilt, harmonic hole bridges, and partial valid-support masks `ok`). `v13_peeled_ink_dual.tar` runs our exact single-crop 3D sheet peeler (`SurfaceM7-vctomo` + `AtlasMiniH`) across legal lower-2/3 crops and transfers sub-stroke ground-truth ink labels strictly within `d_tang <= 1.5 vx`, `|dz_gt| <= 5.0 vx`, and `|cos| >= 0.65` (with guaranteed true `verso -> recto` orientation and `CLASS_IGNORE=0` outside strict matches).
- **Exact `v13` Training Composition (`10,774` Training Shards per Peel-Native Run):**
  - `7,302` base + Stage-2 shards (`6,271` `v10` base + `1,031` `v12` Stage-2; identical to `v12` and `w40a_pslim_2ch_clean_best`, with `exclude_shard_patterns = ['*PHerc0358*', '*w33_0358_*', '*w33_1447_w058_*', '*w33_1447_unw_*']`)
  - `+ 3,472` peel-native shards from `v13_peeled_ink_dual.tar` (`810` non-GP `PHerc0841` + `256` non-GP `PHerc1451` + `2,406` legal lower-2/3 `PHerc1447 w060` with `min_margin = +1,644 vx` below `z_reserved_start`; **`0` `PHerc1447 w058`**, **`0` `forrest_pherc1447_unwrap`**, **`0` `PHerc0358`**, **`0` Lockbox `0306B/0846A/0846B`**) -> **`10,774`** training shards per `v13` peel-native run (`w50a_pslim_fin`, `w51b_d1_2ch_fin`, `w51b_d1_1ch_fin`).
- **Unified Verified Disclosure (`training_disclosure_v13_unified.csv`):** **`30,563` verified rows** (`19,133` `ink` + `10,774` `run_disclosure` + `597` `surface_m7` + `59` `upstream_ink_kalamos_s_a`), **`0` reserved violations**, **`0` Lockbox (`PHerc0306B/0846A/0846B`) leaks**, **`0` `PHerc0800` blank-eval moat hits**, and **`0` `PHerc0358`, `PHerc1447 w058`, or `forrest_pherc1447_unwrap` rows across all `v12`/`v13` `run_disclosure` files**.

---

## 1. Immutable `v13` Incremental Archive & Disclosure Inventory (Verified 64-Hex SHA-256)

| File | Exact Bytes | Size | Items / Rows | Exact 64-Hex SHA-256 | License | Contents & Compliance | Reserved Violations |
| :--- | ---: | ---: | ---: | :--- | :---: | :--- | :---: |
| `v13_peeled_ink_dual.tar` | `2,862,888,960` | `2.67 GB` | `3,472` shards | `945dd2dc60a90c931067ff86fab62f94f2d9948dfdc2ee6f1b96760bf7495ebe` | `CC BY-NC 4.0` | `PHerc0841` (`810`, non-GP, `20250821151531`), `PHerc1451` (`256`, non-GP MIT, `20250521151225`), `PHerc1447 w060` ONLY (`2,406`, legal lower-2/3 across `20250521151220` & `20261223155235`, `min_margin = +1,644 vx`; `w058` & `forrest_unwrap` 100% excluded) | **`0`** |
| `training_disclosure_v13_peeled_ink.csv` | `1,015,342` | `1.02 MB` | `3,472` rows | `793395e5c72b2ad1c94c7dfed39991ebbd966b04d5643f9027652fba36288439` | `CC BY-NC 4.0` | Per-shard verified coordinates for `v13_peeled_ink_dual.tar` (`margin_z=256`, `0` violations) | **`0`** |
| `training_disclosure_v13_unified.csv` | `6,421,707` | `6.42 MB` | `30,563` rows | `de62bfe742b2ab4bdbc7efcc381dc546ec805d58bfa72b5f7c0499d237ed9648` | `CC BY-NC 4.0` | Master deduplicated disclosure spanning `v10` + `v12` + `v13` + `surface_m7` (`597`) + upstream `kalamos_s_a` (`59`) | **`0`** |
| `training_disclosure_v13_summary.json` | `61,869` | `61.9 KB` | `13` GP scrolls | `eb70f817ba56439f166157764c72131d10c37a7bc2ff6df380301da31820dff7` | `CC BY-NC 4.0` | Machine-readable per-volume GP2027 margin report (`PASSED: true`, `0` violations) | **`0`** |

> **Label-Provenance Honesty:** `PHerc1447 w060` labels come from the community/organizer `ink-8um-pherc1447-surfaces` dataset (**model-assisted, human-traced/eye-verified** surfaces and ink labels strictly below `z_reserved_start`; `w058` is 100% excluded from training via hard path/name guards and exact `w060` coordinate matching `|dz| <= 5 vx, d_tang <= 1.5 vx`). `PHerc0841` (`810` shards) is a **non-eligible, non-Grand-Prize** scroll (`is_eligible_scroll=False`) and is strictly excluded from model selection.

---

## 2. Exact 13-Scroll Eligible GP2027 Level-0 Z Margin Summary (`training_disclosure_v13_unified.csv`)

Per-volume breakdown (every volume verified independently against its own `z_reserved_start_level0`) is recorded in `training_disclosure_v13_summary.json`:

| Eligible GP2027 Scroll | Corpus Roles Present | Unified Rows | Tightest Margin Below `z_reserved_start` (level-0 vx) | Reserved Violations |
| :--- | :--- | ---: | ---: | :---: |
| `PHerc0125` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `228` | `+924 vx` | **`0`** |
| `PHerc0191` | `ink`, `surface_m7` | `107` | `+1,249 vx` | **`0`** |
| `PHerc0211` | `run_disclosure` (Stage-2 PU ink-only) | `382` | `+3,358 vx` | **`0`** |
| `PHerc0257` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `83` | `+135 vx` | **`0`** |
| `PHerc0268` | `ink`, `run_disclosure`, `surface_m7` | `317` | `+1,581 vx` | **`0`** |
| `PHerc0358` | `ink` (`v10` `v4_master_legal` only; `0` `v12`/`v13` `run_disclosure`!) | `74` | `+2,304 vx` | **`0`** |
| `PHerc0800` | `ink`, `run_disclosure`, `upstream_ink_kalamos_s_a` | `566` | `+4,944 vx` *(0 moat hits)* | **`0`** |
| `PHerc0813` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `214` | `+576 vx` | **`0`** |
| **`PHerc0826`** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |
| `PHerc1203` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `152` | `+49 vx` | **`0`** |
| `PHerc1218` | `ink`, `run_disclosure`, `surface_m7`, `upstream_ink_kalamos_s_a` | `228` | `+56 vx` | **`0`** |
| `PHerc1447` | `ink`, `run_disclosure` (`w060` ONLY; `w058` & `forrest_pherc1447_unwrap` 100% excluded!) | `5,016` | `+1,644 vx` | **`0`** |
| `PHerc1545` | `run_disclosure` (Stage-2 MIT PU ink-only) | `47` | `+5,997 vx` | **`0`** |
| **Lockbox (`0306B / 0846A / 0846B`)** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |

## 3. Reproducible Compliance Audit Command

```bash
python scripts/audit_submission_compliance.py \
    --strict-release --require-disclosure --allow-legal-gp-v13-scrolls \
    --unified-disclosure-csv training_disclosure_v13_unified.csv
```
