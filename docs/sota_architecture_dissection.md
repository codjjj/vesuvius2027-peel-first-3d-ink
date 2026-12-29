# Code-Level Dissection of External 3D / 2.5D SOTA Methods (Dec 2026)

**Scope:** Primary-source, code-level engineering dissection of all live December 2026 3D/2.5D ink detection references for the **Vesuvius Challenge 2027 `$150,000` 3D Ink Detection Prize (`2027-01-10 23:59 PT`)**. Every architectural spec, formula, parameter count, and benchmark number below was verified directly against upstream source code, configs, and result JSONs.

> **Legend — Evidence Discipline:** Throughout Section 2 and beyond, **[VERIFIED]** denotes measurements or mechanisms directly confirmed in upstream source code/logs; **[HYPOTHESIS]** denotes untested engineering bets to validate on our multi-scroll harness.

---

## 1. Comprehensive Comparison Tables

### 1A. Mesh-Free 3D Crop-to-Volume Pipelines (PR #2912 `<= 2.5 mm` Crop Contract)

| Pipeline (Repo) | Geometry / Sheet Extractor | Reader Backbone(s) | Recto/Verso Orientation | Writeback & Depth Localization | Depth FWHM / Bleed | PHerc0841 PR #2877 (`point` / `±4 max`) | PHerc1447 (`w058` / `w060` or pooled) | PHerc0846A (compressed, 7 sheets) | Throughput (`s/crop` @ `256³`) |
|---|---|---|---|---|---|---|---|---|---|
| **`yupengtang/vesuvius-3d-ink`** *(Current public 3D leader)* | Pure 3D CT structure tensor (`4³` cell grid, `sig_grad=1`, `sig_int=4`) → **1 global crop frame `(u,v,w)`** → stack of ~49 non-crossing WLS height fields `h_s(u,v)` (`step=4`, `|s|<=96`, `grid=8`, 8×30 CG iters, `anch=0.03`, `lam=0.05`) | `argus-v3` (default) or `reader-v3`; `256²` tiles, `rot180=True` (2-view TTA), `fast_mad` 2048-bin histogram MAD | Single per-crop binary sign from `umb_from_ct.py` (`w` flipped if `w·outward < 0`) | Dense linear interpolation between adjacent height fields (`step=4`) + validity-weighted 3D Gaussian blend (`stride=128`, `σ=48` vx) | **~150 µm** on 0841 (`-7..+10` vx), **~130 µm** on 1447 (`-7..+8` vx); `loc = 1.47` (0841) / `1.62` (1447) | **`0.876` / `0.878`** (half-res released); **`0.875` / `0.878`** (full-res `argus-v3`); `0.854` / `0.858` (`reader-v3`) | **`0.8183`** pooled surf / `0.8194` slab (`argus-v3`); `0.8110` (`reader-v3`); `w058_2` drops to `0.6976` | **`0.638` / `0.619`** (`argus-v3`, FPR@80%=`65%`); `0.612` / `0.602` (`reader-v3`) | **`0.48–0.53 s`** (MIG 48GB RTX PRO 6000 Blackwell; ~32 GPU-h full 0841, ~10 GPU-h 1447 reserved) |
| **`ToukoUrsin/ink3d`** *(on `Grudgeboy/incrop-3d-ink`)* | Learned `atlas-mini-h-allowed` (`DINOvol` compass-RoPE + 2M 3D U-Net decoder; 27× `128³` windows) → Numba greedy priority-queue `link()` sheets (`LINK=1.2`, `MIN_AREA=3000`); optional `sheets_multi.py` spherical k-means `multi_up` (`k<=4`, `spread=28°`) | `reader-v3` (`--mode entry`) or `argus-v3` (`alt_argus`); `384²` patches, **8× dihedral TTA**, extrapolated sheet context (`ctx=-1`) | Official umbilicus (7 scrolls) / Drobkov hand-made (6 scrolls) / CT fallback `umbilicus.py` (median 2.57 mm err) | Trilinear splat onto **`-4..+3` vx** slab (step 0.5) + **bit-exact single-pass** lexicographic overlap blend (`stride=128`) | High bleed (`far/near = 0.85` on #2877, `0.62–0.77` on 1447, `>1.0` on 0846A); FPR@80% blank = `35.3%` (#2877) | `0.791` / `0.850` (`reader-v3` entry); `0.795` / `0.855` (`argus-v3`); `incrop-3d-ink` base: `0.687` / `0.808` | `0.786` / `0.815` (4 windows); tiles: `w058 0.785`, `w060 0.524` (chance) | `0.565` / `0.630` (`reader-v3`); `0.559` / `0.607` (`argus-v3`) | `6.19 s` (NVIDIA L40S; ~1,346 L40S-h for 13 reserved thirds, 782,646 crops) |
| **`yuichi916/vesuvius-ink3d`** *(Zero-umbilicus)* | Smoothed CT 30th-pct iso-face + `13³` box structure tensor → Poisson-disc seeds (`spacing=12` in central `0.5³` cube) → ring-by-ring local-plane tracker (`TANREAD_TMAX=16`, `loclin_t`) + Cauchy robust quadratic fit + `σ=96` residual blur | `reader-v3` (submitted) or `reader-v4`; `256²` patches in `map` frame (`+z` up), GPU `robust_norm_t` | **No umbilicus!** `fibre_side_dir`: `log(E_v/E_u)` 1 vx under faces (`5³` tensor); falls back to both faces when `|t6| < 1.0` | Trilinear splat at depths `(-2, -1, 0)` weighted by `Hann * found_share²` + 3D Hann crop blend (`stride=128`) | Severe neighbor bleed on close wraps (`0.826` AUC on blank neighbor in `0139 w027→w026`) | N/A / `0.826` (`max ±4`), **`0.834`** (`valid_mean ±3`) [V3 256]; `0.828` / `0.838` [V4 224] | 4 preview windows (seeded near mesh): V3 `0.704–0.899`, V4 `0.677–0.867` | Not reported | **`19.5 s`** (RTX 4070; ~180 GPU-days for 790k crops; strongly sheet-density dependent) |
| **`ericnyt/vesuvius-3d-recto-stos`** | `4³` CT structure tensor → **exact 3D DCT-II Neumann Poisson foliation `phi`** (`min \|\|∇φ - n\|\|²`) → adaptive 1/2/3 azimuth frames (`select_adaptive_foliation_axes`, `0.60`/`1.85 rad`) → level sets every `step=4` | `argus-v3` (default), `reader-v3`, `reader-v4`; bucketed GPU leaf batching (`bf16`), optional `--depth-offsets=-2,0,2`, h-flip TTA | Precomputed `UmbilicusCurve` JSON (`inward_radial_zyx`, locks `dot(n, r_hat) > 0` per coarse voxel) | Trilinear scatter + **1.5-vx directional normal-peak NMS** (`sigmoid((near_max - ring_max)*8) * papyrus_gate`) + optional `StosNet` logit fusion | **Very low far bleed**: `0.98–2.6%` (`45–140 µm` band, `p>=0.5`) at offset 0; rises to `3.15–4.4%` with `-2,0,2` | `0.750` / `0.812` (`argus-v3`, `stride=192`, `offset=0`, 163 crops) | `0.745` (`offset=0`) / `0.765` (`-2,0,2`) band-max (`w058+w060`); showcase `0.775 / 0.817` | Not reported | `13.52 s` (L4, `offset=0`); `9.61 s` (A100, `bs=32`, `-2,0,2`, `1.75M vox/s`) |
| **`scrollprize/stos`** (`stos-25.57m-linear-fs4.pt`) | Pure direct 3D (no explicit sheets) | 6-stage 3D ResUNet (`widths=(16,32,64,128,160,160)`, `strided` stem, `field_stride=4`, `view_side=128`, FiLM `log2(spacing)` norms, `25.57 M`, linear head) | None (3D isotropic CNN) | Direct 3D field at stride 4 (`trilinear` upsample to `125³` or `+3/8` shifted stride-4 grid), Gaussian window (`σ=side/8`) | Trained at **2.399 µm** (stride 4 = `37.5 µm` at 9.37 µm → wider than gap!) | `0.550` / `0.546` at `9.366 µm`; `0.571` / `0.610` at `2.403 µm` (1.000 on train `1667`) | Failed (domain mismatch) | Failed (domain mismatch) | Very fast: `~0.097 s` per `128³` on M4 MPS (`~9.8 s` for `256³` tiled on MPS; `<0.15 s` on CUDA) |
| **`scrollprize/ink_3d_dino_guided`** (`ckpt_78k_fullsup.pth`) | Pure direct 3D (no explicit sheets) | `vesuvius` `NetworkFromConfig` 3D ResEnc U-Net (**~142 M** params), `256³` patch, `percentile_minmax` norm, trained via DINOv2 (`dinovol_v2_ps8_with_paris4`) guidance + self-distillation | None | Direct `256³` sigmoid volume (`projection_half_thickness=3.0` vx at 2.4 µm) | Trained at **2.400 µm** on PHerc. Paris 4 only | `0.603` / `0.598` at `9.366 µm` | Not reported (2.4 µm model) | Not reported | ~`0.3–0.6 s` per `256³` crop (`bf16` CUDA) |
| **`forrest/ink96`** (`ink96-im1-last`) | Pure direct 3D (no overlap seams visible) | 3D network trained for 9.6 µm whole-scan pass | None | Direct 3D non-overlapping windows (`volcomp-zarr`) | Correlation vs 2D `argus-v3` only `0.316–0.321` across all offsets `-6..+6` | `0.667` / `0.677` (`im1-last`); `0.642` / `0.649` (`im1-14000`) | Not reported | Not reported | Fast (~50 whole scans precomputed) |

---

### 1B. 2.5D / 3D Surface Ink Readers (Evaluated on Ground-Truth Meshes & Plugged Into Lifts)

| Reader Model | Architecture & Params | Input Shape & Normalization | Layer-Order Convention | Loss & Training Recipe | Prize Legality (Weights vs Code) | PHerc0841 (PR #2877 3-seg / DomRusso 3-page / `yupengtang` pooled) | PHerc1447 (`w058` / `w060` / pooled) | Blank FPR@80% Recall & Unseen Scroll Notes | Speed |
|---|---|---|---|---|---|---|---|---|---|
| **`scrollprize/ink_9um`** (`koine_machines`, `aligned21_hybrid_3d2d`) | `Local3DStem2DUNet` (`vesuvius_unet_3d_stem_2d`): 2× 3D Conv (`ch=16`, IN3d, LReLU) → 1-head depth softmax + depth max (`32` ch) → 6-stage ResEnc 2D U-Net `[32,64,128,256,320,320]`, blocks `(1,3,4,6,6,6)`, **34.55 M** params (508 keys) | `(B, 1, 17, 128, 128)`; `robust_mad` (`p1..p99` clip, `(x-med)/(1.4826*MAD)`) | 17-of-21 jittered (`±2` vx), verso → recto | SGD (`lr=0.01`, cosine, 75k iters, `bs=64`), BCE (`label_smoothing=0.5`, blank floor `~0.25`) + Dice; 4 scrolls (2.4 µm pooled + 5 native 0139) | **MIT** — explicitly allowed on prize page | `0.754` (PR #2877, tile 128) | N/A | Weak context (128 px); noisy on native 113/116 keV scans | Fast (`~0.5 Mpx/s`) |
| **`DomRusso2/reader-v3`** (`reader-v3.pth`) | **Identical** `Local3DStem2DUNet` (**34.55 M**, 508 keys) | `(B, 1, 17, 384, 384)` (also runs at `256²`); `robust_mad` (`p1..p99`) | Verso → recto (reversing tanks AUC to `0.48–0.54`) | Reader v2 continued 30k @ `256²` + 20k @ `384²` (`bs=10`, SGD `lr=3e-3`, `fp16`), BCE(ls=0.5)+Dice; 8 scrolls (`reader-v2-labels`, 99 segments) | **MIT** — explicitly allowed on prize page | `0.874–0.875` (#2877 tile 384) / `0.836` (DomRusso 3-pg) / `0.8688` (pooled tile 256) | `0.852 / 0.766` (DomRusso); `0.856 / 0.776` (Argus eval); `0.8219` pooled | **`5.5–5.6%`** blank (`0139 w053/w047`), `16.7%` (#2877 pooled), `30.4%` (0841+1447); clean gaps | `0.429 Mpx/s` (RTX 5070 Ti; `13.96 s` for 5.98 Mpx) |
| **`DomRusso2/reader-v4`** (`reader-v4.pth`) | **Identical** `Local3DStem2DUNet` (**34.55 M**, 508 keys; NOTE: `config["loss"]["terms"]` needs stripping for stock `koine_machines` loader) | `(B, 1, 17, 384, 384)`; `robust_mad` | Verso → recto | From scratch on **3-px medial centerlines** using **No-Ascent `BrierNNPULoss`** (`y_lo=0.25, y_hi=0.82, α=7.0, ρ=0.96`), 70k @ `256²` + 20k @ `384²` (`bf16`) + 2 polish passes (light full-mask BCE) | **MIT** — explicitly allowed on prize page | `0.848` (#2877 tile 384); `0.8482` in `yupengtang` lift S6 @ `256²` (drops to `0.7835` @ `384²`) | `0.7859` in lift S6 (`256²`) | **Sharpest pen-width strokes & open letter counters** (`O,Δ,Θ,C,Ξ`), zero bridged halos; slightly lower thick-mask pixel AUC | Same `1×` speed as V3 (`0.429 Mpx/s`) |
| **`ruiconte/argus-v3`** (`argus-v3.pth`) | **Identical** `Local3DStem2DUNet` (**34.55 M**, 508 keys) | `(B, 1, 17, 256, 256)` (also `384²`); `robust_mad` | Strictly verso → recto (**`zflip=0`** in training → reversed AUC `0.512`) | **Uniform weight soup of 4 fine-tunes** of `reader-v3` (12k iters, `256²`, `bs=8`, SGD `lr=2.5e-4`/`5e-4`, BCE(ls=0.5)+Dice, 30% block subsets of 70 native segments in `reader-v2-labels`; Run 4 adds **2.4→113 keV `5×5×21` ridge scan-transfer kernel**, held-out `R²=0.75`) | **MIT** weights & code *(audit `reader-v2-labels` teacher provenance in Track 1; used by `yupengtang` & `ericnyt`)* | **`0.885`** (#2877 tile 384); **`0.8830`** pooled (`256²`, stride 64); `0.924 / 0.837 / 0.855` (native 8-TTA) | **`0.860 / 0.791`** (native 8-TTA); **`0.8254`** pooled (`256²`) | **`11.5–13.0%`** FPR@80% on 0841 w00/#2877; **1.8–2.0× higher ink-bg contrast** than V3 (`0.38` vs `0.21`) | Same `1×` speed as V3 (`0.48 s/crop` in `yupengtang` lift) |
| **`DomRusso2/reader-v5`** (`reader-v5.pt`, `129 MB` fp16) | **2-branch logit ensemble (`64.45 M` total)**: `0.80 × VolumetricReader (28.13 M)` (full 3D encoder `16→48→96→256→384`, 4-scale 4-head `DepthPool` w/ 16-ch depth-geometry stats + ConvNeXt `7×7` `_Wide2D` bottleneck) behind **`AutoFocus(16)` (`0.88 M`)** (55% plain + 45% focused) **+** `0.20 × PlanarReader (34.55 M)` behind **`AutoFocus(17)` (`0.88 M`)** | `(B, 1, 21, 384, 384)` (H,W % 32 == 0); `robust_mad` on `s>0` subsampled `[::23]`, empty stays 0; `--view` multi-depth sampling & `--scale` (`BASE_UM=8.64`) | **Auto-detected** via `AutoFocus.pol_head` (`side()`, margin `0.12`): **13/13 = 100%** right on decided pages (incl. blank papyrus!), saves both on 3 uncertain Paris 3 sheets | Standard supervised BCE + Dice on whole letter strokes (`V3` corpus + `HercuLabels` + `vincentl065` + earlier `Expanded9` stage) | **Weights DISALLOWED** for 3D Ink Prize (CC BY-NC 4.0 + disallowed labels); **Code/Architecture is MIT & 100% FREE to retrain from scratch!** | `0.874` (#2877 run by Yupeng, 1-pass); **`0.890 / 0.844 / 0.849`** (`0.861` vs V3 `0.836` on DomRusso 3-pg); **`0.884 / 0.840 / 0.842`** on volcomp q8 (`+0.054` vs V3!) | **`0.883 / 0.823`** (+0.031 / +0.057 over V3!) | **`0.953–0.976` AUC across `±3–4` vx mesh shift!** `PHerc0846B` letters-apart `0.785` vs V3 `0.735`; whole rows on `0332`, `Paris 3`, `1756p`, `0306B`; blank FPR@80% `8.8%` vs V3 `5.6%` (`0139 w047`) | ~`2.2–2.5×` slower than V3 per pass (`VolumetricReader` runs 2× + `PlanarReader` 1× + 2× `AutoFocus`) |

---

## 2. Deep Architectural Notes by Codebase

### 2.1 `yupengtang/vesuvius-3d-ink` — Exact Mechanics & Measured Failure Modes
- **Normal & frame estimation (`ink3d_lift.py:48-76, 121-129`)**:
  - `tensor_field()` blurs CT (`sig_grad=1.0`), `avg_pool3d(2)`, masks gradients 2 voxels inward from `ct==0` border (preventing mask-edge false sheets), computes outer products, `avg_pool3d(2)` (total `4×` downsample → `64³` grid), and blurs by `sig_int/4 = 1.0`.
  - Trace-normalized `eigh` gives unit normal `n` and planarity confidence `conf = (λ₃ - λ₂) * (tr > 0.02 * median(tr))`.
  - `frame()` computes ONE crop-wide tensor `T = ∑ conf · n nᵀ`, takes its principal eigenvector `w`, and flips `w` once per crop so `w · outward >= 0` (`outward = normalize([0, y_c - umb_y, x_c - umb_x])`). `v = -z_proj`, `u = -(w × (-v))` (physical reading handedness seen from umbilicus; verified 99–100% match to label images in `hand_check.py`).
- **Height-field stack solver (`ink3d_lift.py:131-177`)**:
  - Solves `S` height fields `h_s(u,v)` (`s ∈ [-96, +96]`, `step=4`, ~49 sheets) on a coarse `G = tile/grid = 32×32` grid (`grid=8`).
  - At each of 8 outer iterations, samples blurred confidence-weighted slopes `(-n·u / |n·w|, -n·v / |n·w|)` with `|n·w|` clamped at **`0.25`** (max slope `4.0` = `76°`), solves weighted Poisson + thin-plate (`lam=0.05`) + Gaussian center anchor (`anch=0.03`, `σ = 2*grid = 16 px`) via 30 Conjugate Gradient iterations (`0.3*h + 0.7*x` damping), then enforces `torch.cummax(h, 0)` so sheets never cross.
- **Reading, fast histogram MAD, and 3D writeback (`ink3d_lift.py:89-101, 180-239`)**:
  - Bilinearly upsamples `h` to `(S, 256, 256)`, derives local unit normals `N = (w - g_u u - g_v v)/√(1+g_u²+g_v²)`, samples 17 CT layers (`ks = -8..+8`, negated by `flip_w=True` → **verso to recto**).
  - `fast_mad()` computes `p1, p99, median, 1.4826*MAD` across the entire batch in one 2048-bin (`1/8` gray-level) GPU `bincount` histogram (`2×` speedup with `cg=30`: `0.51 → 0.25 s/crop` in S6, `0.48 s/crop` in Final!).
  - Runs `argus-v3` with 180°-rotation averaging (`rot180=True`, `+0.0074` AUC on 0841), linearly interpolates `P(s)` along `w` between neighboring height fields onto an integer `wi` grid, and `grid_sample`s back to `(256, 256, 256)` alongside a validity field `G` (`ok.mean(1) > 0.5`).
  - `ink3d_volume.py` sweeps columns of `12×12` chunks (`1536×1536` XY) along Z with 1-layer read-ahead prefetch, blending overlapping crops on the global `stride=128` lattice with `exp(-0.5*(x/48)²)` (`σ=48` vs `32` adds `+0.003–0.005` AUC free).
- **Exact ablations & failure diagnostics (`ABLATIONS.md` Sec 1–13, `benchmark/README.md`)**:
  - **Layer order** (Sec 1): Reversing verso→recto destroys AUC (`0.8605 → 0.5444` on 0841; `0.7992 → 0.4819` on 1447).
  - **Depth sharpening** (Sec 3 & 12): Soft NMS `P * (P/M)^p` (`window=8` vx) increases `loc` (`1.27 → 1.47 → 1.58`) **at a fatal AUC cost (`0.8608 → 0.7868 → 0.7563`, `-0.105`!)**, because the 2.5D reader's peak along the stack does not sit strictly at `Δw=0` (mean peak at `+1` vx, high per-pixel variance).
  - **Learned `M7` surface normals** (Sec 8): Mixing `surface_m7_nnunet` structure tensor (`mix=0.9`) adds only `+0.0026` AUC (`0.8433 → 0.8459`) while increasing runtime `1.44 → 2.49 s/crop` (8× `192³` windows); pulling height fields to `M7` ridges *hurt* (`0.8412`).
  - **Lift vs Mesh Oracle** (Sec 13): Pooled AUC gap is tiny on clean open scrolls (`0841: 0.8818 vs 0.8830`, `1447: 0.8183 vs 0.8254`; AP gap `-0.016` / `-0.036`), **EXCEPT** at sheet breaks (`1447 w058_2`: `0.6976` vs `0.8566`, **`-0.159` AUC!**) and compressed scrolls (`PHerc0846A`: `0.638` vs `0.738–0.755`, **`-0.100 to -0.117` AUC!** where ~50% of tiles have `|cos(n, radial)| < 0.25`).
  - **Tile size paradox** (Sec 5 & 13): On true meshes, `384²` beats `256²` (`0.8725 vs 0.8688`), but inside the lift `384²` **loses** `-0.016` (V3) and `-0.065 to -0.091` (V4) because single-frame height fields accumulate drift over 384 px and extend outside the `256³` crop corners.

### 2.2 `DomRusso2/reader-v5`, `reader-v4`, `scribble-pu`, `ruiconte/argus-v3` & `koine_machines`
- **Shared 2.5D backbone (`Local3DStem2DUNet`, 34.55 M, 508 keys)**: Used identically by `ink_9um`, `reader-v3`, `reader-v4`, `argus-v1/v2/v3`, and `ReaderV5.planar`. Two `3×3×3` convs (`ch=16`, `InstanceNorm3d`, `LeakyReLU(0.01)`) collapse the 17-layer stack immediately via `concat(softmax_attn_sum_Z(f), amax_Z(f))` (`32` ch) into a 6-stage Residual 2D U-Net (`[32,64,128,256,320,320]`, `BasicBlockD` counts `(1,3,4,6,6,6)`, `ConvTranspose2d` decoder).
  - **Why `argus-v3` beats `reader-v3` on native 9 µm scans (`+0.004 to +0.017` AUC, `1.8–2×` higher ink-bg contrast)**: (1) Trained with **`zflip=0`** (eliminating depth-reversal ambiguity; reversed AUC drops `0.79 → 0.512`); (2) 4-way uniform **weight soup** of 12k-iter native-scan fine-tunes (`256²`, `bs=8`, SGD `lr=2.5e-4/5e-4`); (3) Run 4 transforms 2.4 µm pooled renders to native 113 keV appearance via a **`5×5×21` ridge-regressed scan-transfer kernel** (`fit_transfer.py`, fitted on registered `PHerc0814 46527`, held-out `R² = 0.75`).
- **`DomRusso2/reader-v5` (`network.py`, `64.45 M` total)**:
  - **`AutoFocus(d_out, max_shift=5.5, reach=6)` (`0.88 M` params!)**:
    1. 4-stage anisotropic 3D stem (`stride=(1,2,2)` preserves all `D=21` depth slices, downsamples XY by `16×`, `ch: 1→16→32→48→64`, `GroupNorm+SiLU`).
    2. Appends normalized `[z, z²]` depth coordinates, runs two 3D residual blocks (`k=(5,3,3)`, second spatially dilated `(1,2,2)`).
    3. **Depth offset head `dz`**: Scores central 13 slices (`mid ± 6`), applies learned Gaussian prior `p = softmax(score - 0.5*(z/σ)²)` (`σ ∈ [1.5, 14.0]`), computes `soft = ∑ p·z`, refines via 2D conv `low = soft + 2.5*tanh(dz_refine([attn_feat, soft]))`, bounds with `5.5*tanh(low/5.5)`, bicubically upsamples `16×` to `(H,W)`, and differentiably Z-resamples the 21-layer input to `d_out` (`16` or `17`) layers via `F.grid_sample`.
    4. **Polarity head `pol_head` (`side`)**: `Conv3d(64→32, s=2)` → `AdaptiveAvgPool3d((5,1,1))` → `Linear(160, 1)`. Compares forward vs reversed stack (`find_direction()`, margin `0.12`): **13/13 = 100%** accurate on decided pages, including **blank papyrus** (`0.848 vs 0.151`, `0.748 vs 0.311`), proving local 3D CT papyrus asymmetry encodes recto vs verso without ink or umbilicus!
  - **`VolumetricReader` (`28.13 M` — *smaller* than V3's 34.55 M!)**:
    - True 3D ResNet encoder over 16 layers (`widths=(16,48,96,256,384,512)`, `D: 16→8→4→2→1`, `_Res3D` pre-act GroupNorm+SiLU blocks `(3,4,4)`).
    - **`DepthPool` at every 3D skip (`f1..f4`)**: 4-head depth attention over `[x, z, z²]` concatenated with `x.max(2)`, **plus** a 16-ch **depth-geometry stats residual** computing per-head `(mean_z m, var_z v, roughness |m - avg5(m)|, |∇m|)`!
    - ConvNeXt-style `7×7` depthwise `_Wide2D` bottleneck (`enc5_2d`, `dec5`) with `LayerScale (1e-2)` and bilinear `_Up2D` decoder.
    - Forward mixes plain (`0.55`) and auto-focused (`0.45`) volumetric passes, then blends `0.80` volumetric + `0.20` auto-focused `PlanarReader` in logit space.
  - **Why V5 visually recovers whole rows on unseen scrolls yet scored `0.874` on Yupeng's PR #2877 table**:
    1. On full unseen pages (`BENCHMARKS.md`), V5 beats V3 on **5/5** pages (`0.858 vs 0.825`, `+0.057` on `1447 w060`!), holds **`0.953–0.976` AUC under `±3–4` vx mesh drift** (vs V3 `0.909–0.939`), and gains `+0.054` AUC on compressed `volcomp q8` scans — because 3D encoder + `AutoFocus` tracks ink across wavy/imperfect surfaces where V3's early Z-collapse drops strokes.
    2. On PR #2877's 60,213 strict points (high-quality registered 0841 meshes where mesh drift is tiny), `AutoFocus` has less misalignment to rescue, Yupeng ran default 1-pass `scale=1.0`, V5 has slightly higher blank sensitivity (`8.8%` vs V3 `5.6%` on `0139 w047`), and V5 lacks `argus-v3`'s native-scan fine-tuning + scan-transfer soup.
- **`DomRusso2/scribble-pu` (`BrierNNPULoss`) & `Reader V4`**:
  - Vanilla Kiryo nnPU triggers gradient ascent (`-R_neg`) on 16–60% of 2D segmentation tiles when `R_neg = R_u_neg - π_u R_p_neg < 0` (due to bright centerlines or clustered strokes), actively pushing confirmed ink down.
  - **No-Ascent Brier-nnPU** clamps negative risk: `L = π_tot · R_p_pos + frac_U · clamp(R_u_neg - π_u R_p_neg, 0)` with Brier targets `y_lo=0.25, y_hi=0.82`, `eff_alpha = max(1.05, α·ρ)`, plus optional certain-blank Brier anchor (`w_blank = 1/6`). Unlocks crisp pen-width strokes and open letter counters without bridging.

### 2.3 `ericnyt/vesuvius-3d-recto-stos` — Poisson Foliation, Multi-Axis & Normal NMS
- **3D DCT-II Poisson foliation (`solve_poisson_foliation_3d`)**: Integrates oriented `4³`-stride normals `n` by solving `min_φ ||∇φ - n||²` with Neumann BCs via exact spectral 3D `dctn`/`idctn` division by eigenvalues `∑ (2 - 2 cos(π k_i / N_i))`. Smooth, parameter-free, globally consistent foliation in `<5 ms`.
- **Adaptive multi-axis curved-wrap handling (`select_adaptive_foliation_axes`)**: Measures 5th–95th percentile normal azimuth span in the `(d0, u0)` plane around the circular mean. Uses **1 frame** if `<= 0.60 rad` (`34°`), **2 frames** `(p25, p75)` if `<= 1.85 rad` (`106°`), **3 frames** `(p15, p50, p85)` above `1.85 rad`, blending voxel logits across axes by `cov * max(cos(n, d_ax), 0)^4` with same-branch check (`|w - w_expected| <= max(4, 2.25*step)`).
- **`--depth-offsets=-2,0,2`**: Averages reader logits over 3 normal offsets (`-2, 0, +2`) per leaf. **Verified trade-off**: helps flatter/buckled wraps (`PHerc1447` `0.7447 → 0.7649`), **hurts** tightly curved inner wraps (`PHerc0841` `0.7115 → 0.6828`) and increases bleed (`0.026 → 0.044`).
- **Directional normal-peak NMS (`crop_recto_bridge.py:3009-3070`)**: Computes `near_max = max(L(0), L(-rad), L(+rad))` (`rad=1.5` vx) vs `ring_max = max_{τ ∈ ±[2.0, 2.8, 4.0, 5.5]*rad} L(τ)` and gates probabilities by `sigmoid((near_max - ring_max)*8) * papyrus_gate`.
  - **Does it preserve AUC while killing bleed? NO (verified!)**: While it kills far bleed (`0.98–2.6%` at `45–140 µm`), it **cripples at-point AUC (`0.7503` vs `0.8117` band-max, and `-0.125` below `yupengtang`'s `0.875`)** and fails where sheets touch (NMS locks onto the wrong sheet). Together with `yupengtang` Sec 3, this **conclusively refutes** blind post-hoc peak NMS on depth-invariant 2.5D readers.

### 2.4 `ToukoUrsin/ink3d` & `yuichi916/vesuvius-ink3d`
- **`ToukoUrsin/ink3d` reusable infrastructure**:
  - `single_pass.py`: Exact single-pass seamless blending (**1.95× fewer crops** than block schedule, bit-identical float32 sum order across arbitrary workers via contiguous Z-row partitioning + 4-slot deferred merge on each worker's first overlap row, bounded-RAM LRU spill to Blosc-lz4, `SIGKILL`-safe periodic checkpointing).
  - `sheets_multi.py`: Spherical k-means normal clustering (`max_k=4, spread_deg=28°`) + dilated ownership masks + residual pass on uncovered band voxels.
  - `docs/negative_control.json` & `docs/second_benchmark.md`: Standardizes blank-papyrus FPR@80%/90% recall, off-sheet `|offset| ∈ [8,12]` FP rate, `PHerc1447`, and compressed `PHerc0846A` (7 sheets, 280k points).
- **`yuichi916/vesuvius-ink3d` fibre-direction recto heuristic (`fibre_side_dir`)**:
  - **Physics**: Recto fibres run horizontally (around the scroll, along `u`), so intensity gradients are larger vertically (`E_v > E_u`); verso fibres run vertically (`E_u > E_v`). Computes `an = log(E_v / E_u)` 1 voxel inside every face using a `5³` gradient structure tensor, splits faces into antipodal normal groups along the crop's dominant normal axis `m`, and computes size-normalized `t6`. If `|t6| >= 1.0`, keeps only the higher-`an` (recto) faces; else falls back to reading both sides.
  - **Reliability verdict [VERIFIED]**: Impressive zero-umbilicus signal (`0.826`/`0.834` on PR #2877 with no umbilicus!), **but NOT reliable enough to replace umbilicus or learned polarity alone** — compressed/noisy crops yield weak `|t6|`, triggering dual-side fallback (`19.5 s/crop` on RTX 4070) and severe cross-wrap bleed (`0.826` AUC on blank neighbor in `w027→w026`). Best used as an **auxiliary zero-cost tie-breaker** alongside `pol_head` + umbilicus.
  - **Readout insight [VERIFIED]**: On PR #2877, `max ±4` hits an extreme endpoint (`±4`) on **52.1% of blank points** vs **34.1% of ink points** → `valid_mean ±3` beats `max ±4` on every run (`0.8257 → 0.8343`), confirming `yupengtang`'s slab-mean finding.

### 2.5 `ScrollPrize/villa` Ecosystem (`stos`, `dinovol`, `atlas_surface`/`winding_surface_model_v3`, `surface_m7_nnunet`, PR #2877)
- **Why `stos` (`0.550/0.546`) & `ink_3d_dino_guided` (`0.603/0.598`) failed at 9 µm [VERIFIED]**:
  1. Both were trained at **`2.4 µm`** (`PHerc1667` / `PHerc. Paris 4`, where ink is 4–8 vx thick and sheet spacing is ~38 vx). At `9.366 µm` (`3.9×` coarser), ink is 1–2 vx thick and spacing is ~10 vx.
  2. `stos-25.57m-linear-fs4.pt` uses `strided` stem with **`field_stride=4`** → 1 feature vector per `37.5 µm` cube at `9.37 µm` (coarser than inter-sheet spacing!), AND `infer.py` passes `spacing_V = ones` (`log2(1)=0`), disabling its FiLM spacing conditioning at inference. Moreover, `stos` only reaches `0.610` band-max even on unseen PHerc0841 at `2.403 µm` (vs `1.000` on training block `PHerc1667`), showing strong sparse-scribble overfitting.
- **Pretrained 3D foundations & surface models**:
  - `dinovol_v2_ps8_with_paris4_352500` (`215.9 M`, 24-block ViT, 864-d, `8³` patch, `128³` global crop, 3D RoPE, MIT, trained on 11 scrolls at scale 0) and `dinovol_ps8_9.6um_101626` (native 9.6 µm). Frozen DINOvol + small linear/conv heads overfit to #2877 (`0.92` on 0841 vs `0.57–0.61` on 1447/0846A, per ToukoUrsin).
  - `g256_compassrope_qknorm_step_781000` (`10`-block ViT, 480-d, `deeper_embed` 3D CNN skips `[32,64,128,256]`, `256³` crop): backbone for `atlas-mini-h` (2M 3D decoder → `band` + `normal`) and `atlas_surface` v14 (`winding_surface_model` family → `band`, 5-ch traceless orientation tensor `Q = nnᵀ - I/3`, continuous phase `phi`). *Compliance caveat*: ToukoUrsin warns `g256_compassrope`'s config may enable an ink loss touching PHerc0841; verify in Track 1 before any use.
  - `surface_m7_nnunet` (Apache-2.0, `ResidualEncoderUNet` L, `[32,64,128,256,320,320]`, `192³` patch, CT clip `[0, 212]`, `mean=87.54, std=47.74`): strong recto probability map, ~`1.05 s/crop` overhead on `256³` (8 windows); unnecessary on clean sheets (`yupengtang` Sec 8), useful strictly as a low-coherence fallback or offline training geometry oracle.
  - **PR #2877 `surface_benchmark.py`**: Exact evaluation standard — 60,213 strict points across 6 non-overlapping 5 mm (`104×104` mesh-cell) tiles on 3 PHerc0841 segments (`30,905 + 18,750 + 10,558`), mapped from 2.403 µm to 9.366 µm via half-cell centered grid resampling (`g9 = (i+0.5)*(H9/H) - 0.5`), evaluated at `offset=0` and `max(-4..+4)` via tie-aware Mann-Whitney ROC AUC, macro-averaged over the 3 segments.

---

## 3. Root-Cause Breakdown: The 4 Biggest Untapped Gains Above `yupengtang` (`0.876` AUC / `150 µm` FWHM)

### Gain 1: Breaking the `150 µm` Depth-FWHM Wall & 2.5D Reader Ceiling via Prize-Compliant `VolumetricReader + AutoFocus(dz)` Splatting
- **Verified Root Cause:** `yupengtang` is already within `0.001–0.007` AUC of `argus-v3`'s 2D mesh oracle (`0.8818 vs 0.8830` on 0841, `0.8183 vs 0.8254` on 1447), proving the lift's accuracy is now **reader-limited**, while its **~150 µm depth FWHM (`16.5` vx)** is caused by `argus-v3`'s depth-invariant 17-slice collapse (`LocalDepthFusionStem`) written densely across every `step=4` height field. Both `yupengtang` Sec 3 and `ericnyt` prove that post-hoc peak NMS on a depth-invariant 2.5D reader destroys `-0.074` to `-0.125` surface AUC. Meanwhile, `Reader V5`'s 3D `VolumetricReader` (`28.13 M`) + `AutoFocus` (`0.88 M`) beats V3 by **`+0.033` mean AUC** on 5 unseen pages (`+0.057` on `1447 w060`), maintains `0.953–0.976` AUC across `±3–4` vx mesh shifts, and explicitly predicts per-pixel ink depth offset `dz(u,v) ∈ [-5.5, +5.5]`.
- **Untapped Gain [HYPOTHESIS]:**
  1. Retrain a **100% Prize-compliant `VolumetricReader + AutoFocus(dz, side)`** from scratch strictly on allowed non-reserved labels (`ATLAS-15k` allowed subset, `reader-v2-labels`, `PhaseSnap` 3D-snapped labels where air-gap label error drops `38.6% → 15.4%`, plus allowed public segments).
  2. Replace `yupengtang`'s blind dense interpolation between height fields with **`AutoFocus`-guided depth splatting/gating**: when height field `s` at `w = h_s(u,v)` predicts ink `p_s(u,v)` and depth offset `dz_s(u,v)`, accumulate `p_s` **centered at `w_true = h_s(u,v) + dz_s(u,v)`** with Gaussian depth weight `exp(-dz_s² / (2 σ_dz²))` (or direct scatter onto `w_true ± 1` vx)! Because `dz_s` directly locates the ink plane rather than taking a noisy argmax of a flat response curve, this should collapse FWHM from **`~150 µm` → `~25–40 µm`** (`loc > 3.0`) **while simultaneously raising surface AUC above `0.90` (0841) / `0.85+` (1447)**.
  3. Add an optional **No-Ascent `BrierNNPULoss` (`ScribblePU`) auxiliary polishing pass** (or low-weight centerline term) to keep letters cleanly separated with open counters for human visual inspection without sacrificing faint-stroke recall.

### Gain 2: Eliminating Compressed-Scroll & Umbilicus Sign-Flip Collapse (`PHerc0846A`: `-0.117` AUC Gap) via Hybrid Local Polarity
- **Verified Root Cause:** Reversing layer order collapses AUC to chance (`0.54` / `0.48`). `yupengtang` flips `w` **once per `256³` crop** using `sign(w · outward)` from `umb_from_ct.py` (which has 1.8–3.1 mm median error and flips up to 13% of sheet area on worst slices). On compressed `PHerc0846A`, ~50% of tiles have `|cos(n, radial)| < 0.25`, causing a **`-0.100 to -0.117` AUC collapse** (`0.638` vs `0.755` mesh). Moreover, reserved-third scrolls (`PHerc0268`, `PHerc0800`, `PHerc1447`) contain multi-core / folded wraps where NO single umbilicus point per slice can orient both limbs correctly. Meanwhile, `Reader V5`'s `0.88 M` `AutoFocus.pol_head` identifies recto vs verso purely from 3D CT asymmetry (`13/13 = 100%`, including blank papyrus!), and `yuichi916`'s `fibre_side_dir` gives a zero-cost `log(E_v/E_u)` physical cue.
- **Untapped Gain [HYPOTHESIS]:**
  - Fuse three strictly crop-local + Exception-1 signals into a **per-sheet-cluster recto probability**:
    `logit_recto = α · cos(n_cluster, radial_umb) + β · (side(x_fwd) - side(x_rev)) + γ · tanh(t6_fibre / 3.0)`
  - When `|cos(n, radial)| > 0.5` (normal outer wraps), the umbilicus anchors orientation with zero extra compute; when `|cos(n, radial)| < 0.4` (compressed/flattened/near-core/folded wraps), `pol_head` + `fibre_side_dir` overrides the ambiguous radial sign — recovering compressed-scroll AUC (`PHerc0846A`) and multi-core wraps without violating the single-crop rule.

### Gain 3: Adaptive Multi-Frame + Coherence-Gated Geometry for Sheet Breaks, Tight Curvature & Folds (`w058_2`: `-0.159` AUC Gap)
- **Verified Root Cause:** `yupengtang` fits ONE global `(u,v,w)` frame per crop and clamps `|n·w| >= 0.25` (`76°` max slope), so single-valued height fields break at vertical cracks (`1447 w058_2`: `0.6976` vs `0.8566` mesh, `-0.159` AUC; `PHerc0211` correlation `0.76` between breaks vs `0.91` elsewhere), hairpin folds, and tight inner wraps (`0841 ag2`). Both `ToukoUrsin/sheets_multi.py` (spherical k-means `multi_up`, `spread_deg=28°`) and `ericnyt/select_adaptive_foliation_axes` (adaptive 1/2/3 azimuth frames when normal spread `> 0.60 rad`, blended by `cos⁴`) handle curved wraps adaptively with zero overhead on flat crops. Also, `yupengtang` is forced to use `256²` tiles because height-field drift degrades `384²` tiles (`-0.016` to `-0.091`), sacrificing letter context that helps on true meshes.
- **Untapped Gain [HYPOTHESIS]:**
  1. Keep `yupengtang`'s ultra-fast `0.5 s/crop` single-frame solver on flat/high-coherence crops (~75–85% of a scroll), and **adaptively trigger 2–3 local frames** (`select_adaptive_foliation_axes` / spherical k-means `spread > 30°`) ONLY when in-crop normal angular spread exceeds `30°`, blending voxel predictions by `valid * max(cos(n_local, w_k), 0)^4`.
  2. Modulate the height-field thin-plate smoothness `lam` inversely with local normal discontinuity so height fields don't smear across vertical sheet cracks (`w058_2`).
  3. Trigger `surface_m7_nnunet` (or a fast distilled lightweight 3D normal/band head) **conditionally ONLY on crops where median structure-tensor planarity `conf < τ_low`** (compressed/touching sheets), keeping average runtime `< 0.7 s/crop` while rescuing compressed papyrus normals!

### Gain 4: Native Multi-Energy Domain Adaptation, Lift-Chart Fine-Tuning & `fs=1` 3D Student Distillation
- **Verified Root Cause:** (a) `argus-v3` gained `+0.011–0.017` AUC on all 5 unseen native segments purely from native 113/116 keV fine-tuning + a linear `5×5×21` scan-transfer kernel (`fit_transfer.py`, `R²=0.75`) + 4-run weight soup; (b) `20261223*` alternate reconstructions (`vc-tomo`?) and `99/113/116 keV` scans exhibit distinct PSF/noise/contrast profiles (`V5` beats V3 by `+0.054` on compressed `volcomp q8`!); (c) ToukoUrsin observed `+0.011` AUC on 1447 windows even from a quick fine-tune of `argus-v3` directly on lifted in-crop charts (closing the synthetic height-field vs ground-truth mesh distribution shift); (d) Pure 3D networks (`stos` `fs=1`) have zero height-field topology limits on folds/cracks, and only failed so far because nobody trained an `fs=1` native 9 µm 3D model on dense, sharp, depth-localized 3D supervision.
- **Untapped Gain [HYPOTHESIS]:**
  1. Train our `VolumetricReader + AutoFocus` family with **multi-energy scan-transfer augmentation** (fitting transfer kernels for `113 keV`, `116 keV`, `99 keV`, and `20261223*` volumes) + **lifted-crop chart fine-tuning** (exact same `fast_mad` + structure-tensor height-field sampling used at inference!) + **weight soup** (`zflip=0`, cylindrical symmetry augs).
  2. Harvest dense, depth-localized (`AutoFocus`-gated, FWHM `~30 µm`) 3D probability cubes from our best lifted teacher strictly on **non-reserved** regions across diverse scrolls (enforced by Track 1's `ReservedGuard`), and distill into a **native `fs=1` 3D residual U-Net / ConvNeXt** (using `ericnyt`'s cylindrical `D4 × C2` augmentation that preserves Z-vs-XY fibre orientation). At inference, fuse lifted `VolumetricReader` (`0.75–0.85`) + distilled `fs=1` 3D student (`0.15–0.25`) — or use the 3D student directly where height-field confidence is low — to handle folds, touching wraps, and cracks seamlessly.

---

## 4. Reusable Components & Unified `256³` Crop Predictor Interface Spec

### 4.1 Directly Reusable Open-Source Components (All MIT / Apache-2.0)

| Component | Source Repo & Exact File | License | What to Reuse / Adapt |
|---|---|---|---|
| **Fast GPU Lift Core** | `yupengtang/vesuvius-3d-ink`: `ink3d_lift.py` (`tensor_field`, `sheet_normals`, `heights`, `fast_mad`) | MIT | Core `0.48 s/crop` GPU structure-tensor + batched CG height-field solver + 2048-bin histogram MAD. Extend `heights()` for multi-frame & `AutoFocus dz` writeback. |
| **CT-Only Umbilicus Fallback** | `yupengtang/vesuvius-3d-ink`: `umb_from_ct.py` | MIT | Dynamic-programming multi-scale alignment + opposite-sector sheet-balance umbilicus solver (1.8–3.1 mm median error) when no official umbilicus exists. |
| **Bit-Exact Single-Pass Blending** | `ToukoUrsin/ink3d`: `ink3d/single_pass.py` (`SinglePass`, `ChunkState`) | MIT | **1.95× crop savings** over block schedules, bit-identical multi-GPU Z-row sharding + 4-slot boundary merge, bounded-RAM Blosc-lz4 LRU spill, `SIGKILL`-safe resume. |
| **Adaptive Multi-Axis Frames** | `ericnyt/vesuvius-3d-recto-stos`: `bridge_distill_3d.py` (`select_adaptive_foliation_axes`) & `crop_recto_bridge.py` (`solve_poisson_foliation_3d`) | MIT | Trigger 2–3 local frames when normal azimuth span `> 0.60 / 1.85 rad`, `cos⁴` blending; plus exact 3D DCT-II Neumann Poisson foliation solver. |
| **3D Volumetric + AutoFocus Arch** | `DomRusso2/reader-v5`: `src/reader_v5/network.py` (`AutoFocus`, `DepthPool`, `VolumetricReader`, `PlanarReader`) | MIT *(code only; retrain weights from scratch!)* | Full 3D encoder + 4-scale depth-geometry-stat `DepthPool` + `0.88 M` `AutoFocus` (`dz` depth shift + `pol_head` recto polarity). |
| **No-Ascent Brier-nnPU Loss** | `DomRusso2/scribble-pu`: `scribble_pu/losses.py` (`BrierNNPULoss`, `certain_blank_brier_loss`) | MIT | Thin-stroke / partial-label PU supervision without Kiryo ascent collapse, plus certain-blank anchor. |
| **Scan-Transfer Kernel & Z-Flip=0** | `ruiconte/ink-swarm`: `fit_transfer.py` & `train.py` | MIT | `5×5×21` ridge regression transferring 2.4 µm pooled renders to native 113/116 keV texture (`R²=0.75`), plus uniform weight-soup recipe. |
| **Zero-Umbilicus Fibre Cue** | `yuichi916/vesuvius-ink3d`: `ink3d/volume.py` (`fibre_side_dir`) | MIT | Fast GPU `log(E_v/E_u)` sub-face anisotropy (`t6`) as an auxiliary recto-vs-verso signal when `|cos(n, radial)| < 0.35`. |
| **PR #2877 Exact Benchmark** | `ScrollPrize/villa` PR #2877 (`surface_benchmark.py`) + `ToukoUrsin` `negative_control.json` / `0846A` | MIT | Canonical 60,213-point PHerc0841 benchmark + PHerc1447 + PHerc0846A + blank-papyrus FPR@80% + depth FWHM / `loc` profile. |

### 4.2 Unified `256³` Crop Predictor & Pluggable Surface-Reader Contracts

To guarantee strict **PR #2912 rule compliance** (single `<= 2.5 mm` crop + optional umbilicus only, zero cross-crop leakage, plug-and-play swapping of `argus-v3`, `reader-v3`, `reader-v4`, our retrained `v5-clean`, and native `fs=1` 3D models), our `src/vesuvius3d/` pipeline should enforce two clean protocols:

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Literal
import numpy as np
import torch


@dataclass(frozen=True)
class CropInput:
    """Strict PR #2912 single-crop input contract (max physical extent <= 2500 um)."""
    ct_u8: np.ndarray                         # (D, H, W) uint8, D=H=W<=256 (<=2.5 mm)
    voxel_um: float                           # e.g. 9.362, 9.366, 8.640; assert max(shape)*voxel_um <= 2500.0
    outward_zyx: np.ndarray | None = None     # Optional Exception-1 unit vector (z=0, dy, dx) from umbilicus -> crop center
    umbilicus_local_yx: tuple[float, float] | None = None  # Optional crop-local (y, x) umbilicus for radial field inside crop


@dataclass(frozen=True)
class CropPrediction:
    """Output of any 256^3 3D ink predictor, consumed identically by SinglePass blender & eval harness."""
    prob_dhw: torch.Tensor                    # (D, H, W) float32 in [0, 1], masked to 0 where ct_u8 == 0
    valid_dhw: torch.Tensor                   # (D, H, W) float32 in [0, 1] coverage/validity weight for overlap blending
    aux: dict[str, torch.Tensor] | None = None  # Optional diagnostics: {"dz_dhw", "conf_dhw", "pol_logit", "num_frames"}


class CropPredictor3D(Protocol):
    """Top-level inference & benchmark contract (LiftPredictor, Direct3DPredictor, HybridPredictor)."""
    name: str
    preferred_slab_offsets: tuple[int, ...]   # e.g. (-2, -1, 0, 1, 2) or (-1, 0, 1)

    def predict_crop(self, inp: CropInput) -> CropPrediction: ...


@dataclass(frozen=True)
class ReaderSpec:
    """Unified metadata describing any pluggable 2.5D / 3D-slab ink reader."""
    arch: Literal["koine_3d_stem_2d", "reader_v5", "custom_3d_slab"]
    input_layers: int                         # 17 for argus-v3/reader-v3/v4; 21 for reader-v5 & our v5-clean
    layer_order: Literal["verso_to_recto", "recto_to_verso"]  # All Dec-2026 SOTA models use "verso_to_recto"
    norm_mode: Literal["robust_mad_valid", "robust_mad_all", "zscore_nonzero"]
    default_tile: int                         # 256 for argus-v3/v3/v4 in lift; 384 for v5 (or 256 if retrained at 256)
    tile_divisibility: int                    # 32 for both Local3DStem2DUNet (5 downsamples) and ReaderV5 (5 downsamples)
    outputs_dz: bool                          # True for ReaderV5 / AutoFocus models -> enables dz-guided depth splatting
    outputs_polarity: bool                    # True for ReaderV5 / AutoFocus models -> enables local recto-verso check
    label_smoothing: float                    # 0.5 for argus-v3/reader-v3 (blank floor ~0.25); 0.0 for V5 / calibrated


@dataclass(frozen=True)
class SlabOutput:
    """Unified output of SurfaceSlabReader.predict_slab()."""
    ink_prob: torch.Tensor                    # (B, H, W) float32 in [0, 1]
    ink_logit: torch.Tensor                   # (B, H, W) float32 raw logits (for clean multi-model / TTA logit averaging)
    dz_layers: torch.Tensor | None = None     # (B, H, W) float32 predicted depth shift in layers (AutoFocus), else None
    recto_logit: torch.Tensor | None = None   # (B,) float32 logit for "layer order is verso->recto", else None


class SurfaceSlabReader(Protocol):
    """Unified adapter contract wrapping argus-v3, reader-v3, reader-v4, reader-v5, and our next-gen models."""
    spec: ReaderSpec

    @torch.inference_mode()
    def predict_slab(
        self,
        raw_layers: torch.Tensor,             # (B, K, H, W) float32 raw CT [0..255], K == spec.input_layers, verso->recto
        valid_mask: torch.Tensor,             # (B, K, H, W) bool (in-crop & ct > 0)
    ) -> SlabOutput: ...

    @torch.inference_mode()
    def predict_polarity(
        self,
        raw_layers: torch.Tensor,             # (B, K, H, W) float32
        valid_mask: torch.Tensor,             # (B, K, H, W) bool
    ) -> torch.Tensor | None: ...             # (B,) float32 logit or None if unsupported
```

### 4.3 Adapter Compatibility Quirks (Verified From Source — Do Not Miss!)

1. **Checkpoint Loading Across `argus-v3` / `reader-v3` / `reader-v4` (`Local3DStem2DUNet`, 508 keys)**:
   - State-dict key priority: `("ema_model", "state_dict", "model_state_dict", "model")` (strip `"module."` and `"_orig_mod."` prefixes).
   - **`reader-v4.pth` parser bug**: Its embedded `config["loss"]` contains a `"terms"` list (`BrierNNPULoss`) that crashes `vesuvius`'s stock `InkConfig.from_mapping()`. Follow `ink3d_lift.py:113-114` (replace `cfg["loss"]` with dummy `{"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0}` before config parsing, OR instantiate standalone `Local3DStem2DUNet` directly as in `ericnyt/crop_recto_bridge.py:1117` — zero dependency on `villa`!).
   - **`argus-v3.pth` / `reader-v3.pth` output floor**: Trained with `bce_label_smoothing=0.5`, so sigmoid outputs live in `[~0.25, ~0.75]`! Keep raw probabilities/logits for quantitative AUC and multi-model ensembling; when fusing a label-smoothed model (`ls=0.5`) with an unsmoothed model (`ls=0.0`, e.g., our V5-clean), either rescale `p_cal = clip((p - 0.25) / 0.5, 1e-4, 1 - 1e-4)` before logit-averaging or calibrate via temperature + bias on held-out val!
2. **`ReaderV5` Adapter (`reader-v5.pt`, `format == "reader-v5"`)**:
   - Strictly requires **`K = 21` layers** (`H, W` multiples of `32`, trained at `384×384` and `BASE_UM = 8.64 µm`), whereas `koine` models require **`K = 17` layers**. Our lift extractor should therefore sample `K = reader.spec.input_layers` (`ks = arange(K) - K // 2`, negated for `verso_to_recto`).
   - Normalization subtlety: `ReaderV5` `normalise()` excludes `ct <= 0` voxels from `p1/p99/med/MAD` and sets `ct <= 0` to `0.0` (matching `yupengtang`'s `fast_mad(lay, ok)`!), whereas `ToukoUrsin`'s `normalize_flat_patch` includes zero-padded regions if not careful. **Always use `fast_mad(raw_layers, valid_mask)` consistently across both training and lifted inference.**
   - **Polarity convention alignment**: Double-check sign of `dz` and `side` on `PHerc0841 w00`! In `yupengtang` (`flip_w=True`), index `0` is verso (outward from umbilicus) and index `K-1` is recto (toward umbilicus). In `ReaderV5`, `side(x)` outputs positive logit for "the orientation `x` was trained on" (`forward` on `PHerc0841_w00` has `side=0.639` vs `reverse=0.309`, whereas `PHerc1447_w058` has `reverse=0.689` because its mesh normal points opposite!). Always verify layer-order parity on `PHerc0841 w00` (AUC must be `> 0.85` forward and `~0.50` reversed) in unit tests before launching any run!
   - **Strict Prize Firewall**: `reader-v5.pt` weights are **diagnostic/reference-only** (never for prize submission or distillation!). All prize-eligible V5-architecture checkpoints MUST be trained from random initialization strictly under Track 1's `ReservedGuard`.
3. **Splatting & Blending Contract**:
   - Every `CropPredictor3D` returns `(prob_dhw, valid_dhw)` on `(256, 256, 256)`.
   - Global inference wraps any `CropPredictor3D` in `ToukoUrsin`-style `SinglePass` (`stride=128`, 3D Gaussian `σ=48` vx weighted by `valid_dhw`, global lattice aligned to volume origin, bit-exact multi-GPU Z-row sharding + Blosc-lz4 spill + `SIGKILL` resume) so every crop is computed **exactly once** and z-ROI slices match whole-volume runs identically.
