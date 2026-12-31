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
pretty_name: Vesuvius 2027 3D Ink Detection — v12 Stage-2 Legal Lower-2/3 Corpus (3.69 GB, 0 Reserved Violations)
size_categories:
  - 1K<n<10K
---

# Vesuvius Challenge 2027 — `v12` Stage-2 Legal Lower-2/3 Corpus (`3.69 GB`, `0` Reserved Violations)

Incremental Stage-2 training dataset bundle curated for **Peel-First 3D `v12.0` (`v12_champ`)** on the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize** (`2027-01-10` deadline), complementing the immutable `66.85 GB` `v10_master_legal` base release ([`codjjj/vesuvius2027-peel-first-v10-datasets`](https://huggingface.co/datasets/codjjj/vesuvius2027-peel-first-v10-datasets) @ `c6cccf379b8b4c09d976101bdbb81d8f0d08526e`).

Every shard coordinate is programmatically verified against the **Reserved-Z Firewall** ([`src/vesuvius3d/reserved_guard.py`](../../src/vesuvius3d/reserved_guard.py)) with non-rigid HARMOS v2 physical Z mappings ([`configs/eligible_scrolls.json`](../../configs/eligible_scrolls.json)): **`0` voxels overlap the reserved highest-z third of any of the 13 eligible Grand Prize scrolls** (`0` violations across all `1,755` Stage-2 shards and all **`23,619`** rows in `training_disclosure_v12_unified.csv`).

- **License:** Creative Commons Attribution-NonCommercial 4.0 International (**`CC BY-NC 4.0`**) overall; `w33_stage2_1451_mit_full.tar` (`296` shards) and `pherc1545_garden_variety` (`47` shards in `w33_stage2_gp_inkonly_5scrolls.tar`) are **MIT** (see [`DATA_AND_WEIGHTS_LICENSE.md`](../../DATA_AND_WEIGHTS_LICENSE.md)).
- **Total Incremental Archive Size:** **`3.69 GB`** (`3,694,960,640 B` across **3** `.tar` archives; `1,755` total shards).
- **Exact `v12` Training Exclusion Recipe (`7,302` Training Shards per Run):** All 10 `v12` Stage-2 training runs consumed the `v10` base archives (`4,544` `v3p1` + `815` `v4_vctomo_0139_0814` + `639` `w18_dreamskid_v2_prize3d` + `273` `w18_legal_blank` = `6,271` shards) plus these 3 Stage-2 archives (`1,755` shards) with `exclude_shard_patterns = ['*PHerc0358*', '*w33_0358_*', '*w33_1447_w058_*', '*w33_1447_unw_*']`, excluding **`724`** shards (`218` `PHerc0358`, `220` `PHerc1447 w058`, and `286` `forrest_pherc1447_unwrap`) and training on exactly **`1,031`** Stage-2 shards (`296` `PHerc1451` + `204` `PHerc1447 w060` + `382` `PHerc0211` + `102` `PHerc1218` + `47` `PHerc1545`) -> **`6,271 + 1,031 = 7,302`** training shards per run!
- **Unified Verified Disclosure (`training_disclosure_v12_unified.csv`):** **`23,619` verified rows** (`15,661` `v10` ink/blank + `7,302` `v12` `run_disclosure` + `597` `surface_m7` + `59` `upstream_ink_kalamos_s_a`), **`0` reserved violations**, **`0` Lockbox (`PHerc0306B/0846A/0846B`) leaks**, **`0` `PHerc0800` blank-eval moat hits**, and **`0` `PHerc0358`, `PHerc1447 w058`, or `forrest_pherc1447_unwrap` training rows across all 10 `v12` Stage-2 runs**.

---

## 1. Immutable 3-Archive Stage-2 Inventory (`3.69 GB`, Verified 64-Hex SHA-256, Exact `build_report.json` Counts)

| Archive | Exact Bytes | Size (GB) | Shards | Exact 64-Hex SHA-256 | License | Contents & Exact Training/Exclusion Breakdown | Reserved Violations |
| :--- | ---: | ---: | ---: | :--- | :---: | :--- | :---: |
| `w33_stage2_1451_mit_full.tar` | `623,175,680` | `0.62` | `296` | `4859227a80d3516abffb079474e97531cf1fe870e700344825c8bedf9a3bd044` | `MIT` | `296` `PHerc1451` (non-eligible scroll; all `296` trained) | **`0`** |
| `w33_stage2_gp_dense_1447_0358.tar` | `1,284,362,240` | `1.28` | `610` | `8f6ec03647bf52a742fb023c41ced5260b629af0743e8641fb68bb7c458d9ec5` | `CC BY-NC 4.0` | `424` `PHerc1447`: **`w060` (`204`, trained, `min_margin = +1,760 vx`)** + **`w058` (`220`, 100% excluded via `*w33_1447_w058_*`, `min_margin = +1,371 vx`)**; `186` `PHerc0358` (`H87`: `70`, `H91`: `116`; 100% excluded from training via `*PHerc0358*`/`*w33_0358_*`, `min_margin = +5 vx`) | **`0`** |
| `w33_stage2_gp_inkonly_5scrolls.tar` | `1,787,422,720` | `1.79` | `849` | `a5e344d96665c2b1cc499fb4b065ac605dfe08d6102ecce1fbc62c2cf025a2d3` | `CC BY-NC 4.0` (`802`) / `MIT` (`47`) | PU ink-only legal lower-2/3 shards (all `reserved_model=no`): **trained** on `PHerc0211` (`382`, `+3,358 vx`), `PHerc1218` (`102`, `+3,131 vx`), `PHerc1545` (`47`, MIT, `+5,997 vx`); **100% excluded from training**: `PHerc1447 forrest_pherc1447_unwrap` (`286`, `+1,532 vx`, via `*w33_1447_unw_*`) & `PHerc0358 siteB_X5c` (`32`, `+13 vx`, via `*w33_0358_*`) | **`0`** |
| **Total Stage-2 Bundle** | **`3,694,960,640`** | **`3.69`** | **`1,755`** | — | `CC BY-NC 4.0` / `MIT` | **`1,031` trained + `724` excluded = `1,755` shards** (`7,302` shards consumed per `v12` run combined with `6,271` `v10` base shards) | **`0`** |

### Included Authoritative Disclosure & Audit Files
- `training_disclosure_v12_unified.csv` & `training_disclosure_v12_summary.json` (`23,619` verified rows across `v10` + `v12`, per-volume GP2027 margin tables, `PASSED: true`, `0` violations)
- `v12_stage2_disclosure.csv` (`1,755` rows, SHA-256 `6a7956e885e5aa603737293e3f2591824b12d91310d9174ffd1245db27f9b17d`)
- `v12_stage2_meta.json` (SHA-256 `7516ff2d9cf6207da24286f0c200318abbec08906f4e9a71d617f807cd75fe62`)
- `build_report.json` (`ALL_PASSED: true`, `disclosure_violations: 0`)

---

## 2. Exact 13-Scroll Eligible GP2027 Level-0 Z Margin Summary (`training_disclosure_v12_unified.csv`)

Per-volume breakdown (every volume verified independently against its own `z_reserved_start_level0`) is recorded in `training_disclosure_v12_summary.json`:

| Eligible GP2027 Scroll | Corpus Roles Present | Unified Rows | Tightest Margin Below `z_reserved_start` (level-0 vx) | Reserved Violations |
| :--- | :--- | ---: | ---: | :---: |
| `PHerc0125` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `228` | `+924 vx` | **`0`** |
| `PHerc0191` | `ink`, `surface_m7` | `107` | `+1,249 vx` | **`0`** |
| `PHerc0211` | `run_disclosure` (Stage-2 PU ink-only) | `382` | `+3,358 vx` | **`0`** |
| `PHerc0257` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `83` | `+135 vx` | **`0`** |
| `PHerc0268` | `ink`, `run_disclosure`, `surface_m7` | `317` | `+1,581 vx` | **`0`** |
| `PHerc0358` | `ink` (`v10` `v4_master_legal` only; `0` `v12` `run_disclosure`!) | `74` | `+2,304 vx` | **`0`** |
| `PHerc0800` | `ink`, `run_disclosure`, `upstream_ink_kalamos_s_a` | `566` | `+4,944 vx` *(0 moat hits)* | **`0`** |
| `PHerc0813` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `214` | `+576 vx` | **`0`** |
| **`PHerc0826`** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |
| `PHerc1203` | `ink`, `surface_m7`, `upstream_ink_kalamos_s_a` | `152` | `+49 vx` | **`0`** |
| `PHerc1218` | `ink`, `run_disclosure`, `surface_m7`, `upstream_ink_kalamos_s_a` | `228` | `+56 vx` | **`0`** |
| `PHerc1447` | `run_disclosure` (`w060` only; `w058` & `forrest_pherc1447_unwrap` 100% excluded!) | `204` | `+1,760 vx` | **`0`** |
| `PHerc1545` | `run_disclosure` (Stage-2 MIT PU ink-only) | `47` | `+5,997 vx` | **`0`** |
| **Lockbox (`0306B / 0846A / 0846B`)** | **UNTOUCHED** | **`0`** | `∞` | **`0`** |
