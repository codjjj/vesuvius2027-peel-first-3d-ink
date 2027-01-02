# Data & Model Weights License (`CC BY-NC 4.0`)

All code in this repository is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

All newly trained model weights (including `v13_champ` peel-native checkpoints
`m7_v2b_w40`, `w51b_d1_2ch_s50`, `w51b_d1_1ch_s50`, `w50a_pslim_fin`, and their `4` exact `v13`
lineage parents `w46c_m7_v2b_best`, `w40a_pslim_2ch_clean_best`, `w51b_d1_2ch_fin`, `w51b_d1_1ch_fin`;
`v12_champ` clean-teacher Round-2 checkpoints
`d1_2ch_r2_s50`, `d1_1ch_w33h50_w38gbest50`, `w36c_koine_1ch_mapped_s35`, `swin_r2_s50`, and
their `14` exact Stage-2 lineage parents; `SurfaceM7-vctomo` WiSE-FT `m7_vctomo_wiseft_w50`,
`AutoFocus3D`, `v11_champ` reader checkpoints `w25b_d1_2ch_v10data_wiseft50_v10`,
`w25b_d1_1ch_v10data_wiseft50_d1w50`, `ka_v4_w35`, and `w25b_swin_v10data_wiseft50_v10`,
`v10_champ` checkpoints `w18m_kd_dual_d1`, `nestor_d1_w50`, and `w18i_raw200_swin`, plus archival
`v7`/`v8`/`v9` checkpoints) and curated training datasets
(`v4_master_legal` — `14,749` polarity-verified ink shards; Wave-18 `w18_dreamskid_vctomo_subpix_v2_prize3d.tar`
`639` strictly `prize_3d == True` / `reserved_model == "no"` sub-pixel `vctomo` shards & `w18_legal_blank_vctomo.tar` `273` legal lower-2/3 blank shards;
`m7_multisheet_vctomo_v1` — `597` legal `192³` `20261223` multi-sheet cubes; `v12` Stage-2 legal
lower-2/3 corpus `3.69 GB` / `1,755` shards across `w33_stage2_gp_dense_1447_0358.tar` (`610`),
`w33_stage2_gp_inkonly_5scrolls.tar` (`849`, incl. `47` MIT `PHerc1545`), and MIT `w33_stage2_1451_mit_full.tar` (`296`);
`v13` peel-native legal lower-2/3 corpus `v13_peeled_ink_dual.tar` `2.67 GB` / `3,472` shards (`810` non-GP `PHerc0841`, `256` non-GP MIT `PHerc1451`, `2,406` legal lower-2/3 `PHerc1447 w060`); and region disclosure
tables `training_disclosure_v13_unified.csv`, `training_disclosure_v13_peeled_ink.csv`,
`training_disclosure_v12_unified.csv`, `training_disclosure_v10_unified.csv`,
`training_disclosure_v4_master.csv`, `training_disclosure_w18_v2_prize3d.csv`,
`training_disclosure_m7_vctomo_597.csv`, `v12_stage2_disclosure.csv`, and
`config/upstream_kalamos_s_a_gp_sheets_59.csv`) released for the **Vesuvius Challenge 2027 3D Ink
Detection Prize** are licensed under the **Creative Commons Attribution-NonCommercial 4.0
International License (`CC BY-NC 4.0`)**:

https://creativecommons.org/licenses/by-nc/4.0/

## Per-Artifact License & Upstream Terms

Upstream license terms continue to govern each upstream checkpoint, dataset, and label component.
Downstream users and redistributions must preserve all upstream attribution notices and comply with
the applicable terms of each component (including `CC BY-NC 4.0` NonCommercial restrictions on newly
trained weights and bundled training corpora derived from Vesuvius Challenge Open Data or `CC BY-NC 4.0`
upstream weights).

| Artifact / Upstream Component | Role in Release | Governing License |
| :--- | :--- | :--- |
| Repository code (`src/`, `scripts/`, `config/`, `configs/`, `tests/`) | Inference CLI, geometry, compliance guard, training & dataset builders | **MIT** ([`LICENSE`](LICENSE)) |
| Vendored `src/vesuvius3d/geometry/dinovol_backbone.py` + `scrollprize/g256_compassrope_qknorm_step_781000` | Standalone exempt DINOvol 3D backbone (zero external `dinovol_2` dependency) | **MIT / Apache-2.0** |
| `scrollprize/surface_m7_nnunet` (`fold_0/checkpoint_best.pth`) | Explicitly whitelisted base 3D multi-sheet surface model (`SurfaceM7` parent) | **Apache-2.0** |
| `timm/convnext_base.fb_in22k_ft_in1k_384` | ImageNet-22k/1k non-scroll pretrained vision backbone | **Apache-2.0** |
| `Qualzz20/atlas-mini-h-3d-ink-prize` & `Qualzz20/ATLAS-15k@fabd0c5` (`3DINK_PRIZE_ALLOWED == True`) | Local ridge/normal geometry head (`AtlasMiniH`) & non-reserved surface patches | **MIT** |
| `larlyssa/vesuvius-clean-aff18-open@9bea754b` (`clean_aff18_open_v1_1.safetensors`) | Compliant MIT offline surface-affinity teacher used strictly on the `597` legal `m7_multisheet_vctomo_v1` cubes to train `w46c_m7_v2b_best` (`m7_v2b_w40`) | **MIT** |
| `AndreasHad04/kalamos@54271242` (`kalamos_s_{a,b}` only; `kalamos_l` excluded) | Upstream Koine parent (`59` legal lower-2/3 GP sheets disclosed in `config/upstream_kalamos_s_a_gp_sheets_59.csv`) | **MIT** |
| `ille255/vesuvius-swin3d-ink-9um`, `vincentl065/herculaneum-ink-labels@f27362f`, `evilaliv3/rectina`, `domenicor046/reader-v4`, `domenicor046/scribble-pu`, `AndreasHad04/vctomo-align`, `AlexeyDrobkovStrikesBack/herculaneum-umbilici@de7642ac` | Upstream 3D Swin backbone, reference ink labels, compliant readers, HARMOS v2 transforms, and 6 hand-placed scroll-axis umbilicus files (`config/umbilicus/`) | **MIT** |
| `Dreamskid/herculabels` (`prize_3d == True` / `reserved_model == "no"` non-GP subset) | Upstream sub-pixel `vctomo` ink labels bundled into `w18_dreamskid_vctomo_subpix_v2_prize3d.tar` (`639` shards) | **`CC BY-NC 4.0`** |
| Newly trained/souped release weights (`v13_champ`: `m7_v2b_w40`, `w51b_d1_2ch_s50`, `w51b_d1_1ch_s50`, `w50a_pslim_fin` + `4` `v13` parents; `v12_champ`: `d1_2ch_r2_s50`, `d1_1ch_w33h50_w38gbest50`, `w36c_koine_1ch_mapped_s35`, `swin_r2_s50` + `14` Stage-2 parents; `v11_champ`: `m7_vctomo_wiseft_w50`, `autofocus3d_v2`, `w25b_d1_2ch_v10data_wiseft50_v10`, `w25b_d1_1ch_v10data_wiseft50_d1w50`, `ka_v4_w35`, `w25b_swin_v10data_wiseft50_v10`; `v10_champ`: `w18m_kd_dual_d1`, `nestor_d1_w50`, `w18i_raw200_swin`; plus archival `v7`/`v8`/`v9`) | Final 3D Ink Prize trained & WiSE-FT souped checkpoints | **`CC BY-NC 4.0`** |
| Curated release datasets (`v10_master_legal` `66.85 GB` 7-archive bundle + `v12` Stage-2 `3.69 GB` 3-archive bundle + `v13` peel-native `2.67 GB` `v13_peeled_ink_dual.tar` + unified disclosure CSVs) | Polarity-verified, non-reserved training shards & `192³` multi-sheet cubes | **`CC BY-NC 4.0`** *(MIT for `w33_stage2_1451_mit_full.tar`, `PHerc1545`, & `v13` `PHerc1451`)* |
| Vesuvius Challenge Open Data, `ROSSAAT/herculaneum-traced-sheets@f6c3647`, `nestorvfx/Five-Ink-Detection-Models-plus-Extras` (weights), `paranke/vesuvius-studio-multiscroll-cpt-20261023@850062aad84a`, `paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011@0c37f75ad609`, `paranke/vesuvius-expanded9-resunet@c5ee0a187a82` (offline KD teachers) | Upstream CT scans, traced sheets, Nestor weights, and audited `SAFE_FOR_KD` offline distillation teachers | **`CC BY-NC 4.0`** *(upstream code MIT where specified)* |

## Upstream Attribution & Licenses

Every upstream pretrained checkpoint, distillation teacher, and dataset is explicitly whitelisted or
strictly verified to have zero overlap with the reserved highest-z third of all 13 eligible Grand
Prize scrolls (see [`config/weights_provenance.json`](config/weights_provenance.json),
[`config/v7_trained_weights_provenance.json`](config/v7_trained_weights_provenance.json), and
[`config/upstream_kalamos_s_a_gp_sheets_59.csv`](config/upstream_kalamos_s_a_gp_sheets_59.csv)):

- `scrollprize/surface_m7_nnunet` (`fold_0/checkpoint_best.pth`): Apache-2.0 (explicitly whitelisted)
- `scrollprize/g256_compassrope_qknorm_step_781000` (DINOvol): MIT / Apache-2.0 (explicitly exempt)
- `Qualzz20/atlas-mini-h-3d-ink-prize` (`ATLAS-15k@fabd0c5` non-reserved): MIT
- `larlyssa/vesuvius-clean-aff18-open@9bea754b` (`clean_aff18_open_v1_1.safetensors`, offline surface-affinity teacher for `m7_v2b_w40` strictly on `m7_multisheet_vctomo_v1`): MIT
- `AndreasHad04/kalamos@54271242` (`kalamos_s_{a,b}` only; `kalamos_l` strictly excluded): MIT *(upstream `kalamos_s_a` includes `59` verified legal lower-2/3 GP2027 sheets across `PHerc0125, 0257, 0800, 0813, 1203, 1218` with `0` reserved-third overlap, fully disclosed in [`config/upstream_kalamos_s_a_gp_sheets_59.csv`](config/upstream_kalamos_s_a_gp_sheets_59.csv))*
- `evilaliv3/rectina` (`rectina_m4`, `rectina_m6`): MIT
- `ille255/vesuvius-swin3d-ink-9um` (`swin3d_4scroll_384_final.pth`): MIT
- `domenicor046/reader-v4`, `domenicor046/scribble-pu` (`deconly_soup50`, `bhand`): MIT
- `nestorvfx/Five-Ink-Detection-Models-plus-Extras` (`nestor_{a,d,d1}`): CC BY-NC 4.0 weights / MIT code
- `paranke/vesuvius-studio-multiscroll-cpt-20261023@850062aad84a` (`studio_multiscroll_cpt_ema` / `model.safetensors` & `studio_softloss_ema` / `studio-softloss-20261023-ema.safetensors`), `paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011@0c37f75ad609` (`paranke_thin15_w96` / `model.safetensors`), and `paranke/vesuvius-expanded9-resunet@c5ee0a187a82` (`expanded9_model` / `model.safetensors`) — audited `SAFE_FOR_KD` offline distillation teachers only (`0` GP2027 training pixels; non-eligible `PHerc0841` in-dist disclosed): CC BY-NC 4.0 weights & training data / MIT code
- `timm/convnext_base.fb_in22k_ft_in1k_384`: Apache-2.0 (ImageNet-22k/1k only; zero scroll data)
- Training label & surface sources: Vesuvius Challenge Open Data (`CC BY-NC 4.0`),
  `Dreamskid/herculabels` (`CC BY-NC 4.0`, strictly `prize_3d == True` / `reserved_model == "no"` non-GP `vctomo` sub-pixel labels),
  `vincentl065/herculaneum-ink-labels@f27362f` (MIT), `domenicor046/reader-v2-labels`,
  `domenicor046/phasesnap`, `GreenTomato5/herculaneum-strips`, `nestorvfx/vesuvius-ink-training`,
  `ROSSAAT/herculaneum-traced-sheets@f6c3647` (`CC BY-NC 4.0`, strictly non-reserved lower-2/3),
  `Qualzz20/ATLAS-15k@fabd0c5` (MIT, `3DINK_PRIZE_ALLOWED == True`), `AndreasHad04/vctomo-align` (MIT), and `AlexeyDrobkovStrikesBack/herculaneum-umbilici@de7642ac9b38266e95192489e22fb13b7e2d13b6` (MIT, 6 hand-placed scroll axes bundled with `config/umbilicus/LICENSE-Drobkov-MIT.txt`).
