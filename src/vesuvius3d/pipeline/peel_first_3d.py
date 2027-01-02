"""Peel-First v4 (`PeelFirstAutoFocus3DPredictor`): Discrete `M7 + AtlasMiniH` Sheets + `AutoFocus3D` + Cross-Arch `lean8` Consensus.

Combines ALL empirical winners from Vesuvius 2027 Sprint #1 without ANY of the legacy failure modes:
  1. **Zero `step=4` Flanking Broadening:** Uses explicitly whitelisted `SurfaceM7Inference` (full-res
     ResEnc-L nnU-Net, ~0.8 s/crop) + 8-tile Hann-blended `AtlasMiniH` (`starts=(16, 112)`, ~0.7 s/crop)
     to extract ~12–22 discrete physical sheets (+ optional `aux` Atlas-ridge pass for faint wraps),
     eliminating the ~25–30 um morphological outer-union halo of blind foliation!
  2. **Per-Sheet `AutoFocus3D` Re-Registration (Our Unseen-Scroll Breakthrough!):**
     Scores a 21-layer (`-10..+10`) slab around every physical sheet with our trained `AutoFocus3D`,
     clamped softly to `+-max_af_dz` (`+-2.0 vx`) and laterally smoothed (`sigma=1.5 px`).
     Simultaneously:
       (a) Refocuses the 21->17 stack for ALL 8 heterogeneous readers (`Koine + Nestor`), recovering
           `+1.5..+3.0` AUC on unseen `116 keV vctomo` scrolls where fixed-phase peeling drifts!
       (b) Optionally snaps the physical sheet height `h_af = h + sign * dz_af / cos` BEFORE direct
           integer-voxel projection, tightening `FWHM` on unseen scrolls from `43 um -> ~26-32 um`!
  3. **100%-Symmetric Cross-Arch `lean8_dec_crossarch` `geom` Consensus + Cross-Family Chiral Agreement:**
     Runs GPU-resident `Koine` (`s2p_ka, m6, m4, v4, scribble_pu_deconly_soup50`) AND `Nestor`
     (`nestor_a, nestor_d, nestor_d1`) symmetrically on BOTH `fwd` & `rev` orientations with
     strictly monotonic `ls=0.5` recalibration (ZERO `1e-4` clamp-collapse!), multi-expert central-7
     witness, symmetric 3-way `(fwd vs rev vs rival)` logit ownership, symmetric per-sheet chirality
     `shares`, and cross-family chiral response damping (`p^2` on agreed chiral ink, `p^4` on blank
     noise -> `0800_blank < 0.015%` while keeping 100% of unseen-scroll ROC/AP!).
  4. **Direct Integer-Voxel `[32:224]^3` Core Projection:** ZERO 3D rotation-grid blur (`FWHM ~ 24-30 um`),
     returning exact `valid_dhw = (ct > 0)` inside `[32:224]^3` so 128-stride volume blending is seamless.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
import math
from typing import Any, Callable, Literal, Sequence
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius3d.contracts import CropInput, CropPrediction
from vesuvius3d.geometry.clean_aff18_open import predict_clean_aff18_tensors
from vesuvius3d.geometry.sheet_peel import (
    DEFAULT_CHART_WIDTH,
    DEFAULT_CORE_SIZE,
    PEEL_MODES,
    PeelMode,
    SheetChartPass,
    _HAS_NUMBA,
    crop_chart_pass,
    dominant_frame_pair_xyz,
    extract_sheet_pass,
    merge_and_dedup_sheet_passes,
    njit,
    pitch_phase_offset,
    project_charts_to_core_192,
    sheet_positions_and_normals,
)
from vesuvius3d.geometry.surface_m7 import (
    M7_CLIP_HI,
    M7_CLIP_LO,
    M7_MEAN,
    M7_STD,
    SurfaceM7Inference,
    aff18_ridge_field,
    anchor_surface_field,
    default_cuda_amp_dtype,
    predict_atlas_hann_grid,
    predict_m7_tta_field,
    ridge_enhance_band,
)
from vesuvius3d.geometry.weave_canonical import (
    estimate_weave_moments_fft,
    rotate_mask_inplane,
    rotate_stack_inplane,
    unrotate_map_inplane,
)
from vesuvius3d.pipeline.factorized_3d import _gaussian_blur_2d_separable
from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu
from vesuvius3d.readers.koine_planar import fast_mad, recalibrate_label_smoothed_prob
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D


PhotometryMode = Literal[
    "chiral_pure",
    "chiral_pure_r50",
    "chiral_pure_r40",
    "chiral_pure_log60",
    "chiral_b26_log60",
    "chiral_b30_log60",
    "chiral_nopf_log60",
    "chiral_nopf_b30_log60",
    "chiral_nopf_b27_log60",
    "chiral_nopf_p1_b20",
    "chiral_nopf_p1_b25",
    "chiral_agreed_p70",
    "chiral_agreed_p80",
    "chiral_agreed_p90",
    "chiral_agreed_p100",
    "chiral_dual_b16_a80",
    "chiral_dual_b20_a80",
    "chiral_dual_b20_a100",
    "chiral_dual_b24_a80",
    "chiral_dual_b24_a100",
    "chiral_agreed_p100_r45",
    "chiral_agreed_p100_r50",
    "chiral_agreed_p100_r55",
    "chiral_agreed_p100_r60",
    "chiral_agreed_p100_t04",
    "chiral_linear",
    "chiral_p12",
    "chiral_resp",
    "p2_shares",
    "p2_shares_r40",
    "p2_shares_r50",
    "p2_shares_r55",
    "p2_shares_r60",
    "p2_shares_log60",
    "p15_shares",
    "p1_shares",
]
PHOTOMETRY_MODES: tuple[PhotometryMode, ...] = (
    "chiral_pure",
    "chiral_pure_r50",
    "chiral_pure_r40",
    "chiral_pure_log60",
    "chiral_b26_log60",
    "chiral_b30_log60",
    "chiral_nopf_log60",
    "chiral_nopf_b30_log60",
    "chiral_nopf_b27_log60",
    "chiral_nopf_p1_b20",
    "chiral_nopf_p1_b25",
    "chiral_agreed_p70",
    "chiral_agreed_p80",
    "chiral_agreed_p90",
    "chiral_agreed_p100",
    "chiral_dual_b16_a80",
    "chiral_dual_b20_a80",
    "chiral_dual_b20_a100",
    "chiral_dual_b24_a80",
    "chiral_dual_b24_a100",
    "chiral_agreed_p100_r45",
    "chiral_agreed_p100_r50",
    "chiral_agreed_p100_r55",
    "chiral_agreed_p100_r60",
    "chiral_agreed_p100_t04",
    "chiral_linear",
    "chiral_p12",
    "chiral_resp",
    "p2_shares",
    "p2_shares_r40",
    "p2_shares_r50",
    "p2_shares_r55",
    "p2_shares_r60",
    "p2_shares_log60",
    "p15_shares",
    "p1_shares",
)
# (beta_unagreed, alpha_agreed) keeping owned[0]^1.0 & pf^1.0 intact while preventing u8 0/255 tie collapse!
CHIRAL_DUAL_EXPONENTS: dict[str, tuple[float, float]] = {
    "chiral_agreed_p70": (4.0, 0.70),
    "chiral_agreed_p80": (4.0, 0.80),
    "chiral_agreed_p90": (4.0, 0.90),
    "chiral_agreed_p100": (4.0, 1.00),
    "chiral_dual_b16_a80": (1.6, 0.80),
    "chiral_dual_b20_a80": (2.0, 0.80),
    "chiral_dual_b20_a100": (2.0, 1.00),
    "chiral_dual_b24_a80": (2.4, 0.80),
    "chiral_dual_b24_a100": (2.4, 1.00),
}
# Pre-band transfer curves applied strictly to 2D sheet ink `p_base` of `chiral_agreed_p100`
# BEFORE multiplying by razor-sharp `band(d_perp)^1.0` (preserves FWHM=39.6 um & exact float32 ranking!).
CHIRAL_P100_PREBAND_SPECS: dict[str, tuple[str, float]] = {
    "chiral_agreed_p100_r45": ("pow", 0.45),
    "chiral_agreed_p100_r50": ("pow", 0.50),
    "chiral_agreed_p100_r55": ("pow", 0.55),
    "chiral_agreed_p100_r60": ("pow", 0.60),
    "chiral_agreed_p100_t04": ("tone", 0.04),
}
CHIRAL_AGREED_EXPONENTS: dict[str, float] = {
    "chiral_agreed_p70": 0.70,
    "chiral_agreed_p80": 0.80,
    "chiral_agreed_p90": 0.90,
    "chiral_agreed_p100": 1.00,
}
RecalMode = Literal["piecewise", "softplus32", "softplus32_zero", "softplus20_f23", "raw_chiral_pw"]
RECAL_MODES: tuple[RecalMode, ...] = (
    "piecewise",
    "softplus32",
    "softplus32_zero",
    "softplus20_f23",
    "raw_chiral_pw",
)
ChiralAgreeMode = Literal["legacy", "strong3", "pure_kn", "soft_kn", "soft_3fam", "soft_4fam", "quorum_2of3_knr", "strict_knr"]
CHIRAL_AGREE_MODES: tuple[ChiralAgreeMode, ...] = (
    "legacy",
    "strong3",
    "pure_kn",
    "soft_kn",
    "soft_3fam",
    "soft_4fam",
    "quorum_2of3_knr",
    "strict_knr",
)
ZInterpMode = Literal["bilinear", "catmull_rom"]
Z_INTERP_MODES: tuple[ZInterpMode, ...] = ("bilinear", "catmull_rom")
FocalScoutMode = Literal["primary", "primary_chiral", "dual_kn", "dual_kn_chiral"]
FOCAL_SCOUT_MODES: tuple[FocalScoutMode, ...] = ("primary", "primary_chiral", "dual_kn", "dual_kn_chiral")
BorderPadMode = Literal["inpaint6", "reflect_edt"]
BORDER_PAD_MODES: tuple[BorderPadMode, ...] = ("inpaint6", "reflect_edt")
Direct3DMode = Literal["off", "direct3d", "profile_mod"]
DIRECT3D_MODES: tuple[Direct3DMode, ...] = ("off", "direct3d", "profile_mod")
Aff18Mode = Literal["off", "union_dedup", "anchor_dedup"]
AFF18_MODES: tuple[Aff18Mode, ...] = ("off", "union_dedup", "anchor_dedup")


@njit(cache=False)
def _exact_edt_mirror_grid_numba(ok_khw: np.ndarray) -> np.ndarray:
    """Exact O(K*H*W) 2D Felzenszwalb-Huttenlocher EDT + mirror-reflection normalized `grid_sample` grid.

    For every invalid pixel `(y, x)` with nearest valid pixel `(a, b)`, mirrors across `(a, b)` to
    `(u, v) = (2*a - y, 2*b - x)` when `(u, v)` is inside bounds and valid, else falls back to `(a, b)`.
    Valid pixels map identically to `(y, x)`; all-invalid sheets map identically to `(y, x)`.
    Returns `(K, H, W, 2)` float32 normalized `(gx, gy)` in `[-1, 1]` for bit-exact `F.grid_sample(..., mode="nearest", align_corners=True)`.
    """
    k_n, h_n, w_n = ok_khw.shape
    grid = np.empty((k_n, h_n, w_n, 2), np.float32)
    scale_x = 2.0 / float(w_n - 1) if w_n > 1 else 0.0
    scale_y = 2.0 / float(h_n - 1) if h_n > 1 else 0.0
    inf = 1.0e20
    g = np.empty((h_n, w_n), np.float64)
    gy = np.empty((h_n, w_n), np.int32)
    v = np.empty(max(h_n, w_n), np.int32)
    z = np.empty(max(h_n, w_n) + 1, np.float64)
    f = np.empty(max(h_n, w_n), np.float64)

    for s in range(k_n):
        n_ok = 0
        for y in range(h_n):
            for x in range(w_n):
                if ok_khw[s, y, x]:
                    n_ok += 1
        if n_ok == 0 or n_ok == h_n * w_n:
            for y in range(h_n):
                ny = np.float32(y * scale_y - 1.0)
                for x in range(w_n):
                    grid[s, y, x, 0] = np.float32(x * scale_x - 1.0)
                    grid[s, y, x, 1] = ny
            continue

        for x in range(w_n):
            k = -1
            for y in range(h_n):
                if ok_khw[s, y, x]:
                    if k < 0:
                        k = 0
                        v[0] = y
                        z[0] = -inf
                        z[1] = inf
                    else:
                        s_int = 0.5 * (y + v[k])
                        while k > 0 and s_int <= z[k]:
                            k -= 1
                            s_int = 0.5 * (y + v[k])
                        k += 1
                        v[k] = y
                        z[k] = s_int
                        z[k + 1] = inf
            if k < 0:
                for y in range(h_n):
                    g[y, x] = inf
                    gy[y, x] = 0
            else:
                ptr = 0
                for y in range(h_n):
                    while z[ptr + 1] < y:
                        ptr += 1
                    dy = y - v[ptr]
                    g[y, x] = dy * dy
                    gy[y, x] = v[ptr]

        for y in range(h_n):
            k = -1
            for x in range(w_n):
                fx = g[y, x]
                if fx >= 1.0e19:
                    continue
                if k < 0:
                    k = 0
                    v[0] = x
                    f[0] = fx
                    z[0] = -inf
                    z[1] = inf
                else:
                    while True:
                        vx = v[k]
                        s_int = ((fx + x * x) - (f[k] + vx * vx)) / (2.0 * (x - vx))
                        if s_int <= z[k]:
                            k -= 1
                            if k < 0:
                                k = 0
                                v[0] = x
                                f[0] = fx
                                z[0] = -inf
                                z[1] = inf
                                break
                        else:
                            k += 1
                            v[k] = x
                            f[k] = fx
                            z[k] = s_int
                            z[k + 1] = inf
                            break
            ptr = 0
            for x in range(w_n):
                if ok_khw[s, y, x]:
                    grid[s, y, x, 0] = np.float32(x * scale_x - 1.0)
                    grid[s, y, x, 1] = np.float32(y * scale_y - 1.0)
                    continue
                while z[ptr + 1] < x:
                    ptr += 1
                bx = v[ptr]
                ay = gy[y, bx]
                uy = 2 * ay - y
                ux = 2 * bx - x
                if 0 <= uy < h_n and 0 <= ux < w_n and ok_khw[s, uy, ux]:
                    grid[s, y, x, 0] = np.float32(ux * scale_x - 1.0)
                    grid[s, y, x, 1] = np.float32(uy * scale_y - 1.0)
                else:
                    grid[s, y, x, 0] = np.float32(bx * scale_x - 1.0)
                    grid[s, y, x, 1] = np.float32(ay * scale_y - 1.0)
    return grid


def _compute_reflect_edt_grid(ok_khw: torch.Tensor) -> torch.Tensor:
    """Compute `(K, H, W, 2)` normalized mirror-reflection gather grid from `(K, H, W)` bool mask."""
    ok_np = np.ascontiguousarray(ok_khw.detach().cpu().numpy().astype(np.bool_, copy=False))
    k_n, h_n, w_n = ok_np.shape
    if _HAS_NUMBA:
        grid_np = _exact_edt_mirror_grid_numba(ok_np)
    else:
        from scipy.ndimage import distance_transform_edt

        scale_x = 2.0 / float(w_n - 1) if w_n > 1 else 0.0
        scale_y = 2.0 / float(h_n - 1) if h_n > 1 else 0.0
        yy, xx = np.indices((h_n, w_n), dtype=np.int32)
        grid_np = np.empty((k_n, h_n, w_n, 2), dtype=np.float32)
        for s in range(k_n):
            m = ok_np[s]
            if m.all() or not m.any():
                grid_np[s, :, :, 0] = xx.astype(np.float32) * scale_x - 1.0
                grid_np[s, :, :, 1] = yy.astype(np.float32) * scale_y - 1.0
                continue
            a, b = distance_transform_edt(~m, return_distances=False, return_indices=True)
            u = 2 * a - yy
            v = 2 * b - xx
            inb = (u >= 0) & (u < h_n) & (v >= 0) & (v < w_n)
            uc = np.clip(u, 0, h_n - 1)
            vc = np.clip(v, 0, w_n - 1)
            use_m = (~m) & inb & m[uc, vc]
            sy = np.where(m, yy, np.where(use_m, uc, a))
            sx = np.where(m, xx, np.where(use_m, vc, b))
            grid_np[s, :, :, 0] = sx.astype(np.float32) * scale_x - 1.0
            grid_np[s, :, :, 1] = sy.astype(np.float32) * scale_y - 1.0
    return torch.from_numpy(grid_np).to(device=ok_khw.device, dtype=torch.float32)


def reflect_pad_slab_edt(slab_kdhw: torch.Tensor, ok_khw: torch.Tensor, *, grid: torch.Tensor | None = None) -> torch.Tensor:
    """Mirror-fill invalid `(K, D, H, W)` pixels using exact 2D EDT reflection (zero blur, preserves fiber texture).

    All-valid and all-invalid sheets are exact no-ops (`slab_kdhw` unchanged).
    """
    if slab_kdhw.ndim != 4 or ok_khw.ndim != 3:
        raise ValueError(f"Expected slab (K, D, H, W) and ok (K, H, W), got {tuple(slab_kdhw.shape)} & {tuple(ok_khw.shape)}")
    if slab_kdhw.shape[0] == 0 or bool(ok_khw.all().item()) or not bool(ok_khw.any().item()):
        return slab_kdhw
    g = _compute_reflect_edt_grid(ok_khw) if grid is None else grid
    orig_dtype = slab_kdhw.dtype
    out = F.grid_sample(
        slab_kdhw.float(),
        g,
        mode="nearest",
        padding_mode="border",
        align_corners=True,
    )
    return out.to(orig_dtype)


def recalibrate_prob_with_mode(
    prob: torch.Tensor,
    label_smoothing: float = 0.5,
    *,
    mode: RecalMode = "piecewise",
    eps: float = 1e-4,
) -> torch.Tensor:
    """Recalibrate label-smoothed probabilities without destroying ranking or hitting the `p=0.25` cliff.

    Modes:
      - `"piecewise"` / `"raw_chiral_pw"`: legacy strictly-monotonic piecewise linear (`recalibrate_label_smoothed_prob`).
      - `"softplus32"`: C^inf smooth softplus at `floor = 0.5*ls` with `beta=32.0`, eliminating the 1,000x cliff at `p=0.25`.
      - `"softplus32_zero"`: zero-anchored smooth softplus `max(0, (sp32(p) - sp32(floor - 0.07)) / (1 - sp32(floor - 0.07)))`
        (zero at `p <= 0.18` for `ls=0.5`, smooth across `p=0.25`, no blank floor elevation).
      - `"softplus20_f23"`: gentler smooth softplus at `floor = 0.5*ls - 0.02`, `span = (1-ls) + 0.02`, `beta=20.0`,
        preserving dim `0.21-0.25` ink gradients while keeping `p^4` blank crush intact.
    """
    if mode in ("piecewise", "raw_chiral_pw"):
        return recalibrate_label_smoothed_prob(prob, label_smoothing=label_smoothing, eps=eps)
    ls = float(label_smoothing)
    if ls <= 0.0:
        return prob.float().clamp(eps, 1.0 - eps)
    if ls >= 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {ls}")
    p = prob.float().clamp(0.0, 1.0)
    floor = 0.5 * ls
    span = 1.0 - ls
    if mode == "softplus32":
        return (F.softplus((p - floor) * 32.0) / (32.0 * span)).clamp(eps, 1.0 - eps)
    if mode == "softplus32_zero":
        sp = F.softplus((p - floor) * 32.0) / (32.0 * span)
        p0 = max(0.0, floor - 0.07)
        sp0 = math.log1p(math.exp((p0 - floor) * 32.0)) / (32.0 * span)
        return ((sp - sp0) / max(1.0 - sp0, 1.0e-6)).clamp(eps, 1.0 - eps)
    if mode == "softplus20_f23":
        f_lo = max(0.0, floor - 0.02)
        sp = span + (floor - f_lo)
        return (F.softplus((p - f_lo) * 20.0) / (20.0 * sp)).clamp(eps, 1.0 - eps)
    raise ValueError(f"Unsupported recal_mode: {mode!r}; expected one of {RECAL_MODES}")

LEGIBILITY_ARM_SPECS: tuple[tuple[str, PhotometryMode, float], ...] = (
    ("chiral_pure", "chiral_pure", 0.0),
    ("chiral_pure_tone15", "chiral_pure", 0.15),
    ("chiral_p12", "chiral_p12", 0.0),
    ("chiral_p12_tone15", "chiral_p12", 0.15),
    ("chiral_linear_tone15", "chiral_linear", 0.15),
    ("p2_shares", "p2_shares", 0.0),
    ("p15_shares", "p15_shares", 0.0),
    ("p1_shares", "p1_shares", 0.0),
    ("p2_tone15", "p2_shares", 0.15),
    ("p15_tone25", "p15_shares", 0.25),
)

WAVE9_ARM_SPECS: tuple[tuple[str, PhotometryMode, float], ...] = (
    ("chiral_pure", "chiral_pure", 0.0),
    ("chiral_pure_r50", "chiral_pure_r50", 0.0),
    ("chiral_pure_log60", "chiral_pure_log60", 0.0),
    ("chiral_pure_tone15", "chiral_pure", 0.15),
    ("chiral_p12", "chiral_p12", 0.0),
    ("chiral_linear", "chiral_linear", 0.0),
)

CHIRAL_AGREED_ARM_SPECS: tuple[tuple[str, PhotometryMode, float], ...] = (
    ("chiral_pure_r40", "chiral_pure_r40", 0.0),
    ("chiral_agreed_p70", "chiral_agreed_p70", 0.0),
    ("chiral_agreed_p80", "chiral_agreed_p80", 0.0),
    ("chiral_agreed_p90", "chiral_agreed_p90", 0.0),
    ("chiral_agreed_p100", "chiral_agreed_p100", 0.0),
)

CHIRAL_DUAL_ARM_SPECS: tuple[tuple[str, PhotometryMode, float], ...] = (
    ("chiral_pure_r40", "chiral_pure_r40", 0.0),
    ("chiral_dual_b16_a80", "chiral_dual_b16_a80", 0.0),
    ("chiral_dual_b20_a80", "chiral_dual_b20_a80", 0.0),
    ("chiral_dual_b20_a100", "chiral_dual_b20_a100", 0.0),
    ("chiral_dual_b24_a80", "chiral_dual_b24_a80", 0.0),
    ("chiral_dual_b24_a100", "chiral_dual_b24_a100", 0.0),
)

CHIRAL_PREBAND_ARM_SPECS: tuple[tuple[str, PhotometryMode, float], ...] = (
    ("chiral_pure_r40", "chiral_pure_r40", 0.0),
    ("chiral_agreed_p100_r45", "chiral_agreed_p100_r45", 0.0),
    ("chiral_agreed_p100_r50", "chiral_agreed_p100_r50", 0.0),
    ("chiral_agreed_p100_r55", "chiral_agreed_p100_r55", 0.0),
    ("chiral_agreed_p100_r60", "chiral_agreed_p100_r60", 0.0),
    ("chiral_agreed_p100_t04", "chiral_agreed_p100_t04", 0.0),
)


def parse_focal_scout_offsets(spec: str | Sequence[float] | None) -> tuple[float, ...]:
    """Parse focal-scout depth offsets (e.g. `'-2.5,0,2.5'` or `(-2.5, 0.0, 2.5)`) fail-closed."""
    if spec is None:
        return ()
    if isinstance(spec, str):
        raw_parts = [s.strip() for s in spec.split(",") if s.strip()]
        vals = tuple(float(s) for s in raw_parts)
    else:
        vals = tuple(float(v) for v in spec)
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"focal_scout_offsets must contain only finite floats, got {spec!r}")
    return vals


def _gaussian_blur_3d_separable(ct_3d: torch.Tensor, sigma: float) -> torch.Tensor:
    """Air-mask-safe separable 3D Gaussian low-pass `(D, H, W) -> float32 (D, H, W)` for M7 pre-filtering.

    Performs normalized convolution strictly over valid (`ct_3d > 0`) voxels so masked exterior
    void (`ct == 0`) never leaks a dark rim into papyrus, while preserving exact `out == 0.0`
    where `ct_3d <= 0` for `SurfaceM7Inference._single_field`.
    """
    sig = float(sigma)
    if sig <= 0.0:
        return ct_3d
    rad = max(1, int(math.ceil(3.0 * sig)))
    coords = torch.arange(-rad, rad + 1, device=ct_3d.device, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / sig).square())
    k1d = k1d / k1d.sum()

    valid = ct_3d > 0
    ct_f = ct_3d.float()
    val_f = valid.float()
    x = torch.stack((ct_f * val_f, val_f), dim=0).unsqueeze(1)  # (2, 1, D, H, W)
    kw = k1d.view(1, 1, 1, 1, -1)
    kh = k1d.view(1, 1, 1, -1, 1)
    kd = k1d.view(1, 1, -1, 1, 1)
    x = F.conv3d(F.pad(x, (rad, rad, 0, 0, 0, 0), mode="replicate"), kw)
    x = F.conv3d(F.pad(x, (0, 0, rad, rad, 0, 0), mode="replicate"), kh)
    x = F.conv3d(F.pad(x, (0, 0, 0, 0, rad, rad), mode="replicate"), kd)
    out = x[0, 0] / x[1, 0].clamp_min(1.0e-6)
    return out.masked_fill(~valid, 0.0)


@dataclass(frozen=True)
class BackboneEntry:
    """One GPU-resident compliant ink reader inside `PeelFirstAutoFocus3DPredictor`."""

    name: str
    family: Literal["koine", "nestor", "swin3d", "resunet3d", "convnext", "vit"]
    model: nn.Module
    weight: float
    label_smoothing: float = 0.5
    use_witness: bool = False
    input_norm: Literal["fast_mad", "raw_ct200", "dual_mad_raw200"] = "fast_mad"
    depth_offset: float = 0.0
    rot_tta_override: int | None = None


# Backbone families & module classes skipped by `torch.compile` inside `PeelFirstAutoFocus3DPredictor`:
#   - `"swin3d"` / `Swin3DStem2DUNet`: 96s static cold compile (424s auto-dynamic) & PyTorch 2.5 CUDA IMA.
#   - `"vit"` / `DINOvolSlabInkModel`: ViT FlashAttention + per-block `drop_path` resume-frame recompiles.
#   - `Local3DStem2DUNet` / `PaddedLocal3DStem2DUNet`: 52-64 InstanceNorm2d layers cost ~42-48s cold compile
#     each for modest (~108-131 ms/crop) speedup and introduce larger BF16 variance drift than BatchNorm models.
_COMPILE_SKIP_BACKBONE_FAMILIES: tuple[str, ...] = ("swin3d", "vit")
_COMPILE_SKIP_MODULE_CLASS_NAMES: tuple[str, ...] = (
    "Local3DStem2DUNet",
    "PaddedLocal3DStem2DUNet",
    "Swin3DStem2DUNet",
    "DINOvolSlabInkModel",
)


def _torch_version_at_least(major: int, minor: int) -> bool:
    """Return True if `torch.__version__` is at least `(major, minor)`."""
    ver = str(getattr(torch, "__version__", "0.0")).split("+", 1)[0]
    parts = ver.split(".")
    try:
        return (int(parts[0]), int(parts[1])) >= (int(major), int(minor))
    except (IndexError, ValueError):
        return False


def _compile_strict_static(compile_fn: Callable[..., Any], mod: nn.Module) -> nn.Module:
    """Call `torch.compile(mod, mode='default', dynamic=False)` while remaining compatible with 2-arg mocks."""
    try:
        sig = inspect.signature(compile_fn)
        if "dynamic" in sig.parameters:
            return compile_fn(mod, mode="default", dynamic=False)
    except (TypeError, ValueError):
        pass
    return compile_fn(mod, mode="default")


class _SafeCompiledModule(nn.Module):
    """Wraps a strict-static `torch.compile`-d module with batch-bucketed execution and eager fallback.

    Under `q4_weave_align=True` + `scout_prepass_skip_thr`, input batch size `B` varies freely across
    `{2, 4, ..., 32}` and spatial size varies across `{224x224 (no-op), 256x256 (rotated)}`.
    Rather than triggering PyTorch's automatic-dynamic fallback (which explodes compile time 4-9x and
    degrades throughput 30-50%), when `static_batch_bucket` is set (e.g. `16`):
      - Any batch/tail chunk with `B <= eager_max_batch` (default `8`) runs directly on `_eager_mod`
        (zero padding waste; already faster than a padded `B=16` call on A800).
      - Larger inputs are chunked into static `static_batch_bucket` slices (repeat-padding the final
        chunk if `eager_max_batch < rem < static_batch_bucket` and slicing `[:rem]`), bounding total
        compilations to AT MOST 1 static graph per unique `(C, D, H, W)` (`<= 2` graphs under Q4_FFT!).

    Preserves `hasattr(mod, ...)` semantics by delegating unknown attributes (such as
    `forward_with_witness` or `offset_and_side`) strictly to the underlying eager module.
    If Dynamo/Inductor raises on forward, emits a warning, notifies `on_fallback(tag)`, falls back
    permanently to eager, and never retries the broken wrapper.
    """

    def __init__(
        self,
        eager_mod: nn.Module,
        compiled_mod: nn.Module,
        tag: str = "",
        on_fallback: Callable[[str], None] | None = None,
        *,
        static_batch_bucket: int | None = None,
        eager_max_batch: int = 8,
    ) -> None:
        super().__init__()
        self._eager_mod = eager_mod
        self._compiled_mod: nn.Module | None = compiled_mod
        self._tag = str(tag)
        self._on_fallback = on_fallback
        self._static_batch_bucket: int | None = (
            max(1, int(static_batch_bucket)) if static_batch_bucket is not None else None
        )
        self._eager_max_batch: int = max(0, int(eager_max_batch))
        self.fell_back_to_eager: bool = False
        self.eager_bypass_calls: int = 0
        self.compiled_chunk_calls: int = 0

    def _run_compiled_bucketed(self, x0: torch.Tensor, rest_args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        assert self._compiled_mod is not None and self._static_batch_bucket is not None
        bucket = self._static_batch_bucket
        b_tot = int(x0.shape[0])
        if b_tot <= self._eager_max_batch:
            self.eager_bypass_calls += 1
            return self._eager_mod(x0, *rest_args, **kwargs)

        if b_tot == bucket:
            self.compiled_chunk_calls += 1
            return self._compiled_mod(x0, *rest_args, **kwargs)

        outs: list[Any] = []
        for lo in range(0, b_tot, bucket):
            hi = min(b_tot, lo + bucket)
            chunk = x0[lo:hi]
            rem = int(chunk.shape[0])
            sub_rest = tuple(
                a[lo:hi] if (isinstance(a, torch.Tensor) and a.ndim >= 1 and int(a.shape[0]) == b_tot) else a
                for a in rest_args
            )
            sub_kw = {
                k: (v[lo:hi] if (isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == b_tot) else v)
                for k, v in kwargs.items()
            }
            if rem == bucket:
                self.compiled_chunk_calls += 1
                outs.append(self._compiled_mod(chunk, *sub_rest, **sub_kw))
            elif rem <= self._eager_max_batch:
                self.eager_bypass_calls += 1
                outs.append(self._eager_mod(chunk, *sub_rest, **sub_kw))
            else:
                pad_n = bucket - rem
                pad_tail = chunk[-1:].expand((pad_n, *chunk.shape[1:]))
                padded = torch.cat((chunk, pad_tail), dim=0)
                pad_rest = tuple(
                    torch.cat((a, a[-1:].expand((pad_n, *a.shape[1:]))), dim=0)
                    if (isinstance(a, torch.Tensor) and a.ndim >= 1 and int(a.shape[0]) == rem)
                    else a
                    for a in sub_rest
                )
                pad_kw = {
                    k: (
                        torch.cat((v, v[-1:].expand((pad_n, *v.shape[1:]))), dim=0)
                        if (isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == rem)
                        else v
                    )
                    for k, v in sub_kw.items()
                }
                self.compiled_chunk_calls += 1
                out_p = self._compiled_mod(padded, *pad_rest, **pad_kw)
                if isinstance(out_p, torch.Tensor):
                    outs.append(out_p[:rem])
                elif isinstance(out_p, tuple):
                    outs.append(tuple(t[:rem] if isinstance(t, torch.Tensor) else t for t in out_p))
                else:
                    raise TypeError(f"Unsupported output type {type(out_p).__name__} for batch-bucketed compile")

        if len(outs) == 1:
            return outs[0]
        if isinstance(outs[0], torch.Tensor):
            return torch.cat(outs, dim=0)
        if isinstance(outs[0], tuple):
            return tuple(
                torch.cat([o[i] for o in outs], dim=0) if isinstance(outs[0][i], torch.Tensor) else outs[0][i]
                for i in range(len(outs[0]))
            )
        raise TypeError(f"Unsupported chunk output type {type(outs[0]).__name__}")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self._compiled_mod is not None:
            try:
                if (
                    self._static_batch_bucket is not None
                    and args
                    and isinstance(args[0], torch.Tensor)
                    and args[0].ndim >= 2
                ):
                    return self._run_compiled_bucketed(args[0], args[1:], kwargs)
                self.compiled_chunk_calls += 1
                return self._compiled_mod(*args, **kwargs)
            except Exception as exc:
                self._compiled_mod = None
                self.fell_back_to_eager = True
                warnings.warn(
                    f"torch.compile forward failed for {self._tag!r} ({type(exc).__name__}: {exc}); "
                    "falling back permanently to eager execution.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                if self._on_fallback is not None:
                    self._on_fallback(self._tag)
        return self._eager_mod(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._eager_mod, name)


class _M7ForwardLogitsModule(nn.Module):
    """Thin `nn.Module` shim over `SurfaceM7Inference.forward_logits` for static `torch.compile`."""

    def __init__(self, m7: SurfaceM7Inference) -> None:
        super().__init__()
        self._m7 = m7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._m7.forward_logits(x)


class _SafeCompiledM7:
    """Non-mutating compiled proxy around `SurfaceM7Inference` (`SharedEagerWeightCache`-safe)."""

    def __init__(self, eager_m7: SurfaceM7Inference, logits_mod: _SafeCompiledModule) -> None:
        self._eager_m7 = eager_m7
        self._logits_mod = logits_mod

    @torch.inference_mode()
    def _single_field(self, ct_3d: torch.Tensor) -> torch.Tensor:
        m7 = self._eager_m7
        x = (ct_3d.float().clamp(M7_CLIP_LO, M7_CLIP_HI) - M7_MEAN) / M7_STD
        use_amp = m7.device.type == "cuda" and m7.dtype in (torch.bfloat16, torch.float16)
        with torch.amp.autocast(device_type=m7.device.type, dtype=m7.dtype, enabled=use_amp):
            y = self._logits_mod(x[None, None].to(m7.dtype))
        return (y[0, 1] - y[0, 0]).float().sigmoid().masked_fill_(ct_3d <= 0, 0.0)

    @torch.inference_mode()
    def predict_crop(self, ct_3d: torch.Tensor) -> torch.Tensor:
        m7 = self._eager_m7
        ct_dev = ct_3d.to(device=m7.device)
        return predict_m7_tta_field(
            ct_dev,
            self._single_field,
            tta=m7.tta,
            tta_views=m7.tta_views,
            contrast_mode=str(getattr(m7, "contrast_mode", "raw")),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._eager_m7, name)


def _box_blur_49(x: torch.Tensor) -> torch.Tensor:
    y = F.avg_pool2d(x, (1, 49), 1, (0, 24), count_include_pad=False)
    return F.avg_pool2d(y, (49, 1), 1, (24, 0), count_include_pad=False)


def _local_exposure(f: torch.Tensor, r: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    ok_f = ok.float()
    amount = _box_blur_49(ok_f)
    power = _box_blur_49(torch.maximum(f, r).square() * ok_f) / amount.clamp_min(1.0e-6)
    return (2.0 * amount).clamp_max(1.0) / (1.0 + (16.0 * power).square())


def _sheet_chirality_shares(
    f_mass: torch.Tensor,
    r_mass: torch.Tensor,
    ok: torch.Tensor,
    *,
    prior_per_px: float = (1.0 / 8.0) ** 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    ok_f = ok.float()
    a = ((f_mass + float(prior_per_px)) * ok_f).sum(dim=(-1, -2), keepdim=True)
    b = ((r_mass + float(prior_per_px)) * ok_f).sum(dim=(-1, -2), keepdim=True)
    tot = (a + b).clamp_min(1.0e-8)
    return a / tot, b / tot


def _compute_rival_sheet_claims(
    heights: torch.Tensor,
    ok: torch.Tensor,
    cos_w: torch.Tensor,
    evidence: torch.Tensor,
    *,
    d_min: float = 3.0,
    d_max: float = 10.0,
) -> torch.Tensor:
    """Perpendicular rival sheet claim max (`d_perp in [d_min, d_max]`) with 3x3 spatial dilation."""
    if len(heights) <= 1:
        return torch.full_like(evidence, -1.0e4)
    rival_pool = F.max_pool2d(evidence.masked_fill(~ok, -1.0e4).unsqueeze(1), 3, 1, 1).squeeze(1)
    out: list[torch.Tensor] = []
    for lo in range(0, len(heights), 8):
        sl = slice(lo, lo + 8)
        d_perp = (heights[sl, None] - heights[None]).abs() * 0.5 * (cos_w[sl, None] + cos_w[None])
        allowed = (d_perp >= float(d_min)) & (d_perp <= float(d_max)) & ok[None]
        out.append(torch.where(allowed, rival_pool[None], torch.full_like(d_perp, -1.0e4)).amax(dim=1))
    return torch.cat(out, dim=0)


class PeelFirstAutoFocus3DPredictor:
    """Peel-First v4: Discrete `M7 + AtlasMiniH` Sheets + `AutoFocus3D` + Symmetric Cross-Arch `lean8`."""

    core_margin: int = 32
    preferred_slab_offsets: tuple[int, ...] = (-2, -1, 0, 1, 2)

    def __init__(
        self,
        *,
        m7: SurfaceM7Inference,
        atlas_model: nn.Module | None,
        backbones: Sequence[BackboneEntry],
        aff18_model: nn.Module | None = None,
        aff18_mode: Aff18Mode = "off",
        primary_peak_radius: int | None = None,
        aff18_peak_radius: int = 2,
        aff18_ridge_bias: float = 0.10,
        aff18_smooth_ridge: bool = False,
        sheet_dedup_dist_vx: float = 2.6,
        sheet_merge_dist_vx: float = 1.8,
        sheet_min_keep_px: int = 1200,
        atlas_ridge_bias: float = 0.22,
        focus: AutoFocus3D | None = None,
        write_focus: AutoFocus3D | None = None,
        name: str = "peel_first_v4",
        voxel_um: float = 9.0,
        use_aux_pass: bool = True,
        use_autofocus: bool = True,
        use_depth_field_writeback: bool = False,
        direct3d_mode: Direct3DMode = "off",
        snap_heights_with_af: bool = True,
        read_depth_shift: float = 0.0,
        af_write_scale: float = 1.0,
        fixed_height_shift: float = 0.0,
        max_write_dz_perp: float = 0.0,
        max_write_delta_h: float = 0.0,
        apply_pitch_phase: bool = True,
        soft_crack_support: bool = False,
        bridge_crack_px: int = 0,
        gate_meanshift: bool = False,
        extrap_clamp_vx: float = 0.0,
        height_smooth_passes: int = 0,
        adaptive_aux_amp: bool = False,
        dropout_aux_amp: float | None = None,
        aux_peak_radius: int = 7,
        anchor_pool_k: int = 9,
        anchor_close_scale: float = 1.0,
        m7_blur_sigma: float = 0.0,
        tone_curve_tau: float = 0.0,
        max_af_dz: float = 1.6,
        af_dz_smooth_sigma: float = 4.0,
        af_polarity_rescue: bool = False,
        auto_no_umbilicus_pol_rescue: bool = True,
        af_polarity_thresh: float = 2.0,
        grazing_polarity_cos_thr: float = 0.0,
        rev_flip_x: bool = False,
        adaptive_dual_frame: bool = False,
        dual_frame_ratio: float = 0.25,
        crest_lock: bool = False,
        crest_lock_max_shift: float = 2.5,
        focal_scout_offsets: Sequence[float] = (),
        focal_scout_mode: FocalScoutMode = "primary",
        focal_scout_smooth_sigma: float = 7.0,
        focal_scout_temp: float = 0.25,
        focal_scout_snap_heights: bool = False,
        focal_scout_snap_scale: float | None = None,
        focal_scout_max_dz: float = 3.0,
        focal_scout_sheet_mode: Literal["off", "sheet_only", "sheet_plus_local"] = "off",
        focal_scout_sheet_prior: float = 12.0,
        focal_scout_neighbor_clamp: float = 0.0,
        scout_blank_skip_thr: float = 0.0,
        scout_prepass_skip_thr: float = 0.0,
        aux_fast: bool = False,
        aux_dropout_only: bool = False,
        aux_dropout_min_dist: float = 1.50,
        aux_dropout_min_px: int = 64,
        aux_dropout_core_only: bool = False,
        aux_dropout_min_frac: float = 0.0,
        bridge_interior_holes: bool = False,
        bridge_max_radius_px: int = 10,
        bridge_min_clearance_vx: float = 5.0,
        bridge_min_ct: float = 35.0,
        q4_weave_align: bool = False,
        q4_min_angle_deg: float = 8.0,
        q4_interp_mode: str = "bicubic",
        q4_conf_thr: float = 0.15,
        q4_pad_px: int = 16,
        q4_align_recto_90: bool = False,
        compile_models: bool = False,
        compile_eager_max_batch: int = 8,
        masked_group_norm: bool = False,
        mgn_min_ok_frac: float = 0.0,
        mgn_encoder_only: bool = False,
        z_interp_mode: ZInterpMode = "bilinear",
        chiral_pol_rescue_cos_thr: float = 0.0,
        chiral_pol_high_cos_mode: Literal["off", "strict", "med"] = "off",
        fix_flipped_pitch_phase: bool = False,
        chart_width: int = DEFAULT_CHART_WIDTH,
        atlas_batch_size: int | Literal["auto"] = 4,
        rot180: bool = False,
        rot_tta: int | None = None,
        fusion: Literal["geom", "hybrid", "logit", "arith"] = "geom",
        geom_prob_floor: float = 1.0e-4,
        recal_mode: RecalMode = "piecewise",
        photometry_mode: PhotometryMode = "p2_shares",
        chiral_agree_mode: ChiralAgreeMode = "legacy",
        rival_margin: float = 0.65,
        aux_amp: float = 0.85,
        aux_radius: float = 1.50,
        flat_vx: float = 0.50,
        zero_vx: float = 2.10,
        voronoi_margin_vx: float = 0.0,
        voronoi_ramp_vx: float = 0.0,
        voronoi_sep_lo_vx: float = 2.5,
        voronoi_sep_hi_vx: float = 3.5,
        use_witness_claims: bool = True,
        use_rival_claims: bool = True,
        raw_rescue_alpha: float = 0.0,
        raw_rescue_chiral_tau: float = 1.5,
        raw_rescue_prob_thr: float = 0.35,
        border_pad_mode: BorderPadMode = "inpaint6",
        peel_mode: PeelMode = "standard",
        ct_cue_alpha: float = 0.0,
        sheet_batch_size: int = 8,
        resunet3d_batch_size: int = 8,
        atlas_starts: Sequence[int] = (16, 112),
        device: str | torch.device = "cuda",
    ) -> None:
        if not backbones:
            raise ValueError("PeelFirstAutoFocus3DPredictor requires at least one BackboneEntry")
        if fusion not in ("geom", "hybrid", "logit", "arith"):
            raise ValueError(f"Unsupported fusion mode: {fusion!r}")
        gpf_f = float(geom_prob_floor)
        if not math.isfinite(gpf_f) or gpf_f <= 0.0 or gpf_f >= 0.5:
            raise ValueError(f"geom_prob_floor must be finite in (0.0, 0.5), got {geom_prob_floor!r}")
        for _eb in backbones:
            if _eb.rot_tta_override is not None and int(_eb.rot_tta_override) not in (1, 2, 4):
                raise ValueError(
                    f"BackboneEntry {_eb.name!r} rot_tta_override must be None, 1, 2, or 4 (got {_eb.rot_tta_override!r})"
                )
        if recal_mode not in RECAL_MODES:
            raise ValueError(f"Unsupported recal_mode: {recal_mode!r}; expected one of {RECAL_MODES}")
        if photometry_mode not in PHOTOMETRY_MODES:
            raise ValueError(f"Unsupported photometry_mode: {photometry_mode!r}; expected one of {PHOTOMETRY_MODES}")
        if chiral_agree_mode not in CHIRAL_AGREE_MODES:
            raise ValueError(f"Unsupported chiral_agree_mode: {chiral_agree_mode!r}; expected one of {CHIRAL_AGREE_MODES}")
        if z_interp_mode not in Z_INTERP_MODES:
            raise ValueError(f"Unsupported z_interp_mode: {z_interp_mode!r}; expected one of {Z_INTERP_MODES}")
        if not math.isfinite(float(chiral_pol_rescue_cos_thr)) or float(chiral_pol_rescue_cos_thr) < 0.0 or float(chiral_pol_rescue_cos_thr) > 1.01:
            raise ValueError(
                f"chiral_pol_rescue_cos_thr must be finite in [0.0, 1.01], got {chiral_pol_rescue_cos_thr!r}"
            )
        if int(bridge_crack_px) < 0:
            raise ValueError(f"bridge_crack_px must be >= 0 (got {bridge_crack_px!r})")
        if isinstance(height_smooth_passes, bool) or not isinstance(height_smooth_passes, int) or height_smooth_passes < 0 or height_smooth_passes > 4:
            raise ValueError(f"height_smooth_passes must be an int in [0, 4] (got {height_smooth_passes!r})")
        if dropout_aux_amp is not None:
            da_f = float(dropout_aux_amp)
            if not math.isfinite(da_f) or da_f < 0.0 or da_f > 1.0:
                raise ValueError(f"dropout_aux_amp must be finite in [0.0, 1.0] (got {dropout_aux_amp!r})")
        if int(aux_peak_radius) < 4 or int(aux_peak_radius) > 32:
            raise ValueError(f"aux_peak_radius must be in [4, 32] (got {aux_peak_radius!r})")
        if int(anchor_pool_k) < 1 or (int(anchor_pool_k) % 2) == 0:
            raise ValueError(f"anchor_pool_k must be a positive odd int (got {anchor_pool_k!r})")
        if not math.isfinite(float(anchor_close_scale)) or float(anchor_close_scale) < 0.0 or float(anchor_close_scale) > 1.0:
            raise ValueError(f"anchor_close_scale must be finite in [0.0, 1.0] (got {anchor_close_scale!r})")
        if not math.isfinite(float(scout_blank_skip_thr)) or float(scout_blank_skip_thr) < 0.0 or float(scout_blank_skip_thr) >= 1.0:
            raise ValueError(f"scout_blank_skip_thr must be finite in [0.0, 1.0) (got {scout_blank_skip_thr!r})")
        if not math.isfinite(float(scout_prepass_skip_thr)) or float(scout_prepass_skip_thr) < 0.0 or float(scout_prepass_skip_thr) >= 1.0:
            raise ValueError(f"scout_prepass_skip_thr must be finite in [0.0, 1.0) (got {scout_prepass_skip_thr!r})")
        if not math.isfinite(float(raw_rescue_alpha)) or float(raw_rescue_alpha) < 0.0:
            raise ValueError(f"raw_rescue_alpha must be finite and >= 0.0 (got {raw_rescue_alpha!r})")
        if not math.isfinite(float(raw_rescue_chiral_tau)):
            raise ValueError(f"raw_rescue_chiral_tau must be finite (got {raw_rescue_chiral_tau!r})")
        if not math.isfinite(float(raw_rescue_prob_thr)) or float(raw_rescue_prob_thr) < 0.0 or float(raw_rescue_prob_thr) > 1.0:
            raise ValueError(f"raw_rescue_prob_thr must be finite in [0.0, 1.0] (got {raw_rescue_prob_thr!r})")
        if border_pad_mode not in BORDER_PAD_MODES:
            raise ValueError(f"Unsupported border_pad_mode: {border_pad_mode!r}; expected one of {BORDER_PAD_MODES}")
        if peel_mode not in PEEL_MODES:
            raise ValueError(f"Unsupported peel_mode: {peel_mode!r}; expected one of {PEEL_MODES}")
        if not math.isfinite(float(ct_cue_alpha)) or float(ct_cue_alpha) < 0.0:
            raise ValueError(f"ct_cue_alpha must be finite and >= 0.0 (got {ct_cue_alpha!r})")
        if not math.isfinite(float(max_write_dz_perp)) or float(max_write_dz_perp) < 0.0:
            raise ValueError(f"max_write_dz_perp must be finite and >= 0.0 (got {max_write_dz_perp!r})")
        if not math.isfinite(float(max_write_delta_h)) or float(max_write_delta_h) < 0.0:
            raise ValueError(f"max_write_delta_h must be finite and >= 0.0 (got {max_write_delta_h!r})")
        if (
            not math.isfinite(float(grazing_polarity_cos_thr))
            or float(grazing_polarity_cos_thr) < 0.0
            or float(grazing_polarity_cos_thr) > 1.0
        ):
            raise ValueError(
                f"grazing_polarity_cos_thr must be finite in [0.0, 1.0] (got {grazing_polarity_cos_thr!r})"
            )
        if not math.isfinite(float(aux_dropout_min_dist)) or float(aux_dropout_min_dist) < 0.0:
            raise ValueError(f"aux_dropout_min_dist must be finite and >= 0.0 (got {aux_dropout_min_dist!r})")
        if int(aux_dropout_min_px) < 1:
            raise ValueError(f"aux_dropout_min_px must be >= 1 (got {aux_dropout_min_px!r})")
        if (
            not math.isfinite(float(aux_dropout_min_frac))
            or float(aux_dropout_min_frac) < 0.0
            or float(aux_dropout_min_frac) > 1.0
        ):
            raise ValueError(
                f"aux_dropout_min_frac must be finite in [0.0, 1.0] (got {aux_dropout_min_frac!r})"
            )
        if int(bridge_max_radius_px) < 1:
            raise ValueError(f"bridge_max_radius_px must be >= 1 (got {bridge_max_radius_px!r})")
        if not math.isfinite(float(bridge_min_clearance_vx)) or float(bridge_min_clearance_vx) < 0.0:
            raise ValueError(
                f"bridge_min_clearance_vx must be finite and >= 0.0 (got {bridge_min_clearance_vx!r})"
            )
        if not math.isfinite(float(bridge_min_ct)) or float(bridge_min_ct) < 0.0:
            raise ValueError(f"bridge_min_ct must be finite and >= 0.0 (got {bridge_min_ct!r})")
        if not math.isfinite(float(q4_min_angle_deg)) or float(q4_min_angle_deg) < 0.0:
            raise ValueError(f"q4_min_angle_deg must be finite and >= 0.0 (got {q4_min_angle_deg!r})")
        if str(q4_interp_mode).lower() not in ("bilinear", "bicubic", "nearest"):
            raise ValueError(
                f"q4_interp_mode must be 'bilinear', 'bicubic', or 'nearest' (got {q4_interp_mode!r})"
            )
        if not math.isfinite(float(q4_conf_thr)) or float(q4_conf_thr) < 0.0 or float(q4_conf_thr) > 1.0:
            raise ValueError(f"q4_conf_thr must be finite in [0.0, 1.0] (got {q4_conf_thr!r})")
        if int(q4_pad_px) < 0:
            raise ValueError(f"q4_pad_px must be >= 0 (got {q4_pad_px!r})")
        cw_i = int(chart_width)
        if cw_i < 192 or cw_i > 256 or (cw_i % 32) != 0:
            raise ValueError(f"chart_width must be in [192, 256] multiple of 32 (got {chart_width!r})")
        if rot_tta is None:
            rot_tta_eff = 2 if rot180 else 1
        else:
            rot_tta_eff = int(rot_tta)
            if rot_tta_eff not in (1, 2, 4):
                raise ValueError(f"Unsupported rot_tta={rot_tta!r}; expected 1, 2, or 4")
        if not math.isfinite(float(m7_blur_sigma)) or float(m7_blur_sigma) < 0.0:
            raise ValueError(f"m7_blur_sigma must be finite and >= 0.0 (got {m7_blur_sigma!r})")
        scout_offs = parse_focal_scout_offsets(focal_scout_offsets)
        if focal_scout_mode not in FOCAL_SCOUT_MODES:
            raise ValueError(f"Unsupported focal_scout_mode: {focal_scout_mode!r}; expected one of {FOCAL_SCOUT_MODES}")
        if not math.isfinite(float(focal_scout_smooth_sigma)) or float(focal_scout_smooth_sigma) < 0.0:
            raise ValueError(
                f"focal_scout_smooth_sigma must be finite and >= 0.0 (got {focal_scout_smooth_sigma!r})"
            )
        if not math.isfinite(float(focal_scout_temp)) or float(focal_scout_temp) <= 0.0:
            raise ValueError(f"focal_scout_temp must be finite and > 0.0 (got {focal_scout_temp!r})")
        if not math.isfinite(float(focal_scout_max_dz)) or float(focal_scout_max_dz) < 0.0:
            raise ValueError(f"focal_scout_max_dz must be finite and >= 0.0 (got {focal_scout_max_dz!r})")
        if focal_scout_snap_scale is None:
            snap_scale_eff = 1.0 if (focal_scout_snap_heights and scout_offs) else 0.0
        else:
            if not math.isfinite(float(focal_scout_snap_scale)) or float(focal_scout_snap_scale) < 0.0:
                raise ValueError(
                    f"focal_scout_snap_scale must be finite and >= 0.0 (got {focal_scout_snap_scale!r})"
                )
            snap_scale_eff = float(focal_scout_snap_scale) if scout_offs else 0.0
        self.name = str(name)
        self.m7 = m7
        self.atlas_model = atlas_model
        if aff18_mode not in AFF18_MODES:
            raise ValueError(f"Unsupported aff18_mode: {aff18_mode!r}; expected one of {AFF18_MODES}")
        if aff18_mode != "off" and aff18_model is None:
            raise ValueError(f"aff18_mode={aff18_mode!r} requires aff18_model to be provided")
        if primary_peak_radius is not None and (int(primary_peak_radius) < 2 or int(primary_peak_radius) > 16):
            raise ValueError(f"primary_peak_radius must be None or in [2, 16], got {primary_peak_radius!r}")
        if int(aff18_peak_radius) < 2 or int(aff18_peak_radius) > 16:
            raise ValueError(f"aff18_peak_radius must be in [2, 16], got {aff18_peak_radius!r}")
        if not math.isfinite(float(sheet_dedup_dist_vx)) or float(sheet_dedup_dist_vx) < 0.0:
            raise ValueError(f"sheet_dedup_dist_vx must be finite >= 0.0, got {sheet_dedup_dist_vx!r}")
        if not math.isfinite(float(sheet_merge_dist_vx)) or float(sheet_merge_dist_vx) < 0.0:
            raise ValueError(f"sheet_merge_dist_vx must be finite >= 0.0, got {sheet_merge_dist_vx!r}")
        if int(sheet_min_keep_px) < 1:
            raise ValueError(f"sheet_min_keep_px must be >= 1, got {sheet_min_keep_px!r}")
        if not math.isfinite(float(aff18_ridge_bias)) or not math.isfinite(float(atlas_ridge_bias)):
            raise ValueError("aff18_ridge_bias and atlas_ridge_bias must be finite")
        self.aff18_model = aff18_model
        self.aff18_mode: Aff18Mode = aff18_mode
        self.primary_peak_radius: int | None = None if primary_peak_radius is None else int(primary_peak_radius)
        self.aff18_peak_radius: int = int(aff18_peak_radius)
        self.aff18_ridge_bias: float = float(aff18_ridge_bias)
        self.aff18_smooth_ridge: bool = bool(aff18_smooth_ridge)
        self.sheet_dedup_dist_vx: float = float(sheet_dedup_dist_vx)
        self.sheet_merge_dist_vx: float = float(sheet_merge_dist_vx)
        self.sheet_min_keep_px: int = int(sheet_min_keep_px)
        self.atlas_ridge_bias: float = float(atlas_ridge_bias)
        self.focus = focus
        self.write_focus = write_focus
        self.backbones = list(backbones)
        self._has_depth_field_backbone: bool = any(
            bool(getattr(e.model, "depth_field", False)) for e in self.backbones
        )
        if direct3d_mode not in DIRECT3D_MODES:
            raise ValueError(f"Unsupported direct3d_mode: {direct3d_mode!r}; expected one of {DIRECT3D_MODES}")
        if direct3d_mode != "off" and not self._has_depth_field_backbone:
            raise ValueError(
                f"direct3d_mode={direct3d_mode!r} requires at least one backbone with depth_field=True"
            )
        if bool(use_depth_field_writeback) and not self._has_depth_field_backbone:
            raise ValueError(
                "use_depth_field_writeback=True requires at least one backbone with depth_field=True"
            )
        if bool(use_depth_field_writeback) and any(
            bool(getattr(e.model, "depth_field", False)) and float(getattr(e.model, "mil_pool_tau", 0.0)) > 0.0
            for e in self.backbones
        ):
            raise ValueError(
                "use_depth_field_writeback=True is incompatible with Direct-3D MIL backbones (mil_pool_tau > 0) "
                "whose auxiliary depth_attn_head/pol_head are untrained; use direct3d_mode='profile_mod'|'direct3d'"
            )
        df_slice_modes = {
            str(getattr(e.model, "slice_mode", "first16"))
            for e in self.backbones
            if bool(getattr(e.model, "depth_field", False))
        }
        if direct3d_mode != "off" and len(df_slice_modes) > 1:
            raise ValueError(
                f"direct3d_mode={direct3d_mode!r} requires all depth_field backbones to share one slice_mode, "
                f"got {sorted(df_slice_modes)}"
            )
        if direct3d_mode != "off":
            bad_doff = [
                (e.name, e.depth_offset)
                for e in self.backbones
                if bool(getattr(e.model, "depth_field", False)) and abs(float(e.depth_offset)) > 1.0e-6
            ]
            if bad_doff:
                raise ValueError(
                    f"direct3d_mode={direct3d_mode!r} requires depth_offset == 0.0 on all depth_field backbones "
                    f"(got {bad_doff})"
                )
        self.direct3d_mode: Direct3DMode = direct3d_mode
        self._direct3d_z_bounds: tuple[float, float] = (
            (-8.0, 7.0) if (df_slice_modes == {"first16"}) else (-7.5, 7.5)
        )
        self.use_depth_field_writeback: bool = bool(use_depth_field_writeback)
        self._has_raw_ct200: bool = (
            any(e.input_norm in ("raw_ct200", "dual_mad_raw200") for e in self.backbones)
            or (self.focus is not None and int(getattr(self.focus, "in_ch", 1)) == 2)
            or (self.write_focus is not None and int(getattr(self.write_focus, "in_ch", 1)) == 2)
        )
        rb_sz = int(resunet3d_batch_size)
        if rb_sz < 1:
            raise ValueError(f"resunet3d_batch_size must be >= 1, got {resunet3d_batch_size!r}")
        self.resunet3d_batch_size: int = rb_sz
        self.voxel_um = float(voxel_um)
        self.use_aux_pass = bool(use_aux_pass)
        self.use_autofocus = bool(use_autofocus) and (self.focus is not None or self.write_focus is not None)
        self.snap_heights_with_af = bool(snap_heights_with_af) and (
            self.use_autofocus or self.use_depth_field_writeback
        )
        self.read_depth_shift = float(read_depth_shift)
        self.af_write_scale = float(af_write_scale)
        self.fixed_height_shift = float(fixed_height_shift)
        self.max_write_dz_perp = float(max_write_dz_perp)
        self.max_write_delta_h = float(max_write_delta_h)
        self.apply_pitch_phase = bool(apply_pitch_phase)
        self.soft_crack_support = bool(soft_crack_support)
        self.bridge_crack_px = int(bridge_crack_px)
        self.gate_meanshift = bool(gate_meanshift)
        self.extrap_clamp_vx = float(extrap_clamp_vx)
        if not math.isfinite(self.extrap_clamp_vx) or self.extrap_clamp_vx < 0.0:
            raise ValueError(f"extrap_clamp_vx must be finite and >= 0.0, got {extrap_clamp_vx!r}")
        self.height_smooth_passes = int(height_smooth_passes)
        self.adaptive_aux_amp = bool(adaptive_aux_amp)
        self.dropout_aux_amp = float(dropout_aux_amp) if dropout_aux_amp is not None else None
        self.aux_peak_radius = int(aux_peak_radius)
        self.anchor_pool_k = int(anchor_pool_k)
        self.anchor_close_scale = float(anchor_close_scale)
        self.m7_blur_sigma = float(m7_blur_sigma)
        self.tone_curve_tau = float(tone_curve_tau)
        self.max_af_dz = float(max_af_dz)
        if not math.isfinite(self.max_af_dz) or self.max_af_dz < 0.0:
            raise ValueError(f"max_af_dz must be finite and >= 0.0, got {max_af_dz!r}")
        self.af_dz_smooth_sigma = float(af_dz_smooth_sigma)
        self.af_polarity_rescue = bool(af_polarity_rescue) and (
            self.focus is not None or self.write_focus is not None or self.use_depth_field_writeback
        )
        self.auto_no_umbilicus_pol_rescue = bool(auto_no_umbilicus_pol_rescue)
        self.af_polarity_thresh = float(af_polarity_thresh)
        self.grazing_polarity_cos_thr = float(grazing_polarity_cos_thr)
        self.rev_flip_x = bool(rev_flip_x)
        self.adaptive_dual_frame = bool(adaptive_dual_frame)
        self.peel_mode: PeelMode = peel_mode
        self.dual_frame_ratio = (
            min(float(dual_frame_ratio), 0.22) if peel_mode == "high_recall" else float(dual_frame_ratio)
        )
        self.border_pad_mode: BorderPadMode = border_pad_mode
        self.ct_cue_alpha = float(ct_cue_alpha)
        self.crest_lock = bool(crest_lock)
        self.crest_lock_max_shift = float(crest_lock_max_shift)
        self.focal_scout_offsets = scout_offs
        self.focal_scout_mode: FocalScoutMode = focal_scout_mode
        self.focal_scout_smooth_sigma = float(focal_scout_smooth_sigma)
        self.focal_scout_temp = float(focal_scout_temp)
        self.focal_scout_snap_scale = float(snap_scale_eff)
        self.focal_scout_snap_heights = bool(self.focal_scout_snap_scale > 0.0)
        self.focal_scout_max_dz = float(focal_scout_max_dz)
        if focal_scout_sheet_mode not in ("off", "sheet_only", "sheet_plus_local"):
            raise ValueError(
                f"focal_scout_sheet_mode must be 'off', 'sheet_only', or 'sheet_plus_local', got {focal_scout_sheet_mode!r}"
            )
        self.focal_scout_sheet_mode: Literal["off", "sheet_only", "sheet_plus_local"] = focal_scout_sheet_mode
        self.focal_scout_sheet_prior = max(0.5, float(focal_scout_sheet_prior))
        self.focal_scout_neighbor_clamp = max(0.0, min(0.48, float(focal_scout_neighbor_clamp)))
        self.scout_blank_skip_thr = float(scout_blank_skip_thr)
        self.scout_prepass_skip_thr = float(scout_prepass_skip_thr)
        self.aux_fast = bool(aux_fast)
        self.aux_dropout_only = bool(aux_dropout_only)
        self.aux_dropout_min_dist = float(aux_dropout_min_dist)
        self.aux_dropout_min_px = int(aux_dropout_min_px)
        self.aux_dropout_core_only = bool(aux_dropout_core_only)
        self.aux_dropout_min_frac = float(aux_dropout_min_frac)
        self.bridge_interior_holes = bool(bridge_interior_holes)
        self.bridge_max_radius_px = int(bridge_max_radius_px)
        self.bridge_min_clearance_vx = float(bridge_min_clearance_vx)
        self.bridge_min_ct = float(bridge_min_ct)
        self.q4_weave_align = bool(q4_weave_align)
        self.q4_min_angle_deg = float(q4_min_angle_deg)
        self.q4_interp_mode = str(q4_interp_mode).lower()
        self.q4_conf_thr = float(q4_conf_thr)
        self.q4_pad_px = int(q4_pad_px)
        self.q4_align_recto_90 = bool(q4_align_recto_90)
        self.compile_models = bool(compile_models)
        self.compile_eager_max_batch = max(0, int(compile_eager_max_batch))
        self.masked_group_norm = bool(masked_group_norm)
        mgn_min_f = float(mgn_min_ok_frac)
        if not math.isfinite(mgn_min_f) or mgn_min_f < 0.0 or mgn_min_f > 1.0:
            raise ValueError(f"mgn_min_ok_frac must be finite in [0.0, 1.0], got {mgn_min_ok_frac!r}")
        self.mgn_min_ok_frac = mgn_min_f
        self.mgn_encoder_only = bool(mgn_encoder_only)
        self.z_interp_mode: ZInterpMode = z_interp_mode
        self.chiral_pol_rescue_cos_thr = float(chiral_pol_rescue_cos_thr)
        if chiral_pol_high_cos_mode not in ("off", "strict", "med"):
            raise ValueError(
                f"chiral_pol_high_cos_mode must be 'off', 'strict', or 'med', got {chiral_pol_high_cos_mode!r}"
            )
        self.chiral_pol_high_cos_mode: Literal["off", "strict", "med"] = chiral_pol_high_cos_mode
        self.fix_flipped_pitch_phase = bool(fix_flipped_pitch_phase)
        self.chart_width = cw_i
        self.rot_tta = int(rot_tta_eff)
        self.rot180 = bool(self.rot_tta >= 2)
        self.fusion = fusion
        self.geom_prob_floor = gpf_f
        self.recal_mode: RecalMode = recal_mode
        self.photometry_mode = photometry_mode
        self.chiral_agree_mode = chiral_agree_mode
        self.rival_margin = float(rival_margin)
        self.aux_amp = float(aux_amp)
        self.aux_radius = float(aux_radius)
        self.flat_vx = float(flat_vx)
        self.zero_vx = float(zero_vx)
        self.voronoi_margin_vx = float(voronoi_margin_vx)
        self.voronoi_ramp_vx = float(voronoi_ramp_vx)
        self.voronoi_sep_lo_vx = float(voronoi_sep_lo_vx)
        self.voronoi_sep_hi_vx = float(voronoi_sep_hi_vx)
        if not math.isfinite(self.voronoi_margin_vx) or self.voronoi_margin_vx < 0.0:
            raise ValueError(f"voronoi_margin_vx must be finite and >= 0.0, got {voronoi_margin_vx!r}")
        if not math.isfinite(self.voronoi_ramp_vx) or self.voronoi_ramp_vx < 0.0:
            raise ValueError(f"voronoi_ramp_vx must be finite and >= 0.0, got {voronoi_ramp_vx!r}")
        if not math.isfinite(self.voronoi_sep_lo_vx) or self.voronoi_sep_lo_vx <= 0.0:
            raise ValueError(f"voronoi_sep_lo_vx must be finite and > 0.0, got {voronoi_sep_lo_vx!r}")
        if not math.isfinite(self.voronoi_sep_hi_vx) or self.voronoi_sep_hi_vx < self.voronoi_sep_lo_vx:
            raise ValueError(
                f"voronoi_sep_hi_vx must be finite and >= voronoi_sep_lo_vx ({self.voronoi_sep_lo_vx}), got {voronoi_sep_hi_vx!r}"
            )
        voronoi_active = (self.voronoi_margin_vx > 0.0) or (self.voronoi_ramp_vx > 0.0)
        if voronoi_active and self.voronoi_margin_vx >= 0.5 * self.voronoi_sep_lo_vx:
            raise ValueError(
                f"voronoi_margin_vx ({self.voronoi_margin_vx}) must be < 0.5 * voronoi_sep_lo_vx "
                f"({0.5 * self.voronoi_sep_lo_vx:.3f})"
            )
        if voronoi_active and self.direct3d_mode != "off":
            raise ValueError(
                f"voronoi_margin_vx/voronoi_ramp_vx cannot be combined with direct3d_mode={self.direct3d_mode!r}"
            )
        self.use_witness_claims = bool(use_witness_claims)
        self.use_rival_claims = bool(use_rival_claims)
        self.raw_rescue_alpha = float(raw_rescue_alpha)
        self.raw_rescue_chiral_tau = float(raw_rescue_chiral_tau)
        self.raw_rescue_prob_thr = float(raw_rescue_prob_thr)
        self.sheet_batch_size = max(1, int(sheet_batch_size))
        self.atlas_starts = tuple(int(s) for s in atlas_starts)
        self.device = torch.device(device)
        vram_b = 0
        if self.device.type == "cuda" and torch.cuda.is_available():
            idx_d = self.device.index if self.device.index is not None else torch.cuda.current_device()
            vram_b = int(torch.cuda.get_device_properties(idx_d).total_memory)
        self._low_vram_cuda: bool = bool(vram_b > 0 and vram_b < 20 * (1024 ** 3))
        self._cap_swin_mb: int = 8 if (vram_b > 0 and vram_b < 26 * (1024 ** 3)) else 0
        if self._low_vram_cuda:
            # VRAM-only batching cap for <=16 GB GPUs (e.g. T4/V100); mathematical outputs are bit-identical.
            self.sheet_batch_size = min(self.sheet_batch_size, 8)
            self.resunet3d_batch_size = min(self.resunet3d_batch_size, 4)
        if atlas_batch_size == "auto":
            if vram_b >= 24 * (1024 ** 3):
                self.atlas_batch_size = 8
            elif self._low_vram_cuda:
                self.atlas_batch_size = 2
            else:
                self.atlas_batch_size = 4
        else:
            self.atlas_batch_size = max(1, int(atlas_batch_size))
        self.speed_stats: dict[str, int] = {
            "crops": 0,
            "aux_sheets_raw": 0,
            "aux_sheets_kept": 0,
            "sheets_scored_total": 0,
            "sheets_prepass_skipped": 0,
            "interior_hole_px_bridged": 0,
            "q4_sheets_total": 0,
            "q4_sheets_rotated": 0,
        }

        if self.focus is not None:
            # Ensure z_out matches exact central 17 slices [-8..+8] of 21-layer stack
            self.focus.register_buffer("z_out", torch.arange(-8, 9, device=self.device, dtype=torch.float32), persistent=False)

        for entry in self.backbones:
            if entry.family == "resunet3d":
                raw_m = getattr(entry.model, "_eager_module", entry.model)
                if hasattr(raw_m, "mgn_min_ok_frac"):
                    raw_m.mgn_min_ok_frac = self.mgn_min_ok_frac
                if hasattr(raw_m, "mgn_encoder_only"):
                    raw_m.mgn_encoder_only = self.mgn_encoder_only

        self._compiled_model_names: list[str] = []
        self._compile_fallback_names: list[str] = []
        if self.compile_models:
            self._maybe_compile_models(eager_max_batch=self.compile_eager_max_batch)

    def _on_compile_fallback(self, tag: str) -> None:
        if tag in self._compiled_model_names:
            self._compiled_model_names.remove(tag)
        if tag not in self._compile_fallback_names:
            self._compile_fallback_names.append(tag)

    def _maybe_compile_models(
        self,
        *,
        compile_m7: bool = False,
        compile_atlas: bool = False,
        static_batch_bucket: int = 16,
        eager_max_batch: int = 8,
    ) -> None:
        """Pareto-optimal strict-static (`dynamic=False`) `torch.compile` with batch bucketing & eager fallback.

        Wave-45C surgical bisection on A800 (`torch 2.13+cu129`, `PHerc0358` top-32 ink crops) proved:
          - Compiling `m7` (`52` 3D `InstanceNorm` layers over `256^3`) regresses `PHerc0358` by `-1.17 pp`
            (`d0 -1.63 pp`) and drops `44` sheets on `0846A` (`AP -0.99 pp`) due to BF16 reduction drift.
          - Compiling `atlas_model` flips unit normals (`max_abs=1.995`) and regresses `PHerc0358` by `-0.63 pp`
            (`d0 -1.34 pp`).
          - Compiling ONLY the BatchNorm/GroupNorm readers (`NestorResNet3DFPN`, `ParankeResUNet3D`, etc.)
            achieves **exact `0.00` sheet drift** (`+0.05 pp` vs all-eager, `prob_mean <= 7e-4`) while cutting
            crop latency by `-21%` (`-2.73 s/c`) with `<= 2` static shapes per reader under `Q4_FFT`!
        Therefore `compile_m7` and `compile_atlas` default to `False` (opt-in only for ablations), while
        `focus`, `swin3d`/`vit`, and InstanceNorm-heavy `Local3DStem2DUNet`/`PaddedLocal3DStem2DUNet` stay eager.
        """
        if self.device.type != "cuda":
            return
        compile_fn = getattr(torch, "compile", None)
        if not callable(compile_fn):
            return

        dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        if dynamo_cfg is not None:
            if hasattr(dynamo_cfg, "automatic_dynamic_shapes"):
                dynamo_cfg.automatic_dynamic_shapes = False
            if hasattr(dynamo_cfg, "cache_size_limit"):
                dynamo_cfg.cache_size_limit = max(32, int(dynamo_cfg.cache_size_limit))
            if hasattr(dynamo_cfg, "accumulated_cache_size_limit"):
                dynamo_cfg.accumulated_cache_size_limit = max(128, int(dynamo_cfg.accumulated_cache_size_limit))

        def _try_compile(
            mod: nn.Module | None,
            tag: str,
            *,
            bucket: int | None = None,
            eager_max: int = 0,
        ) -> nn.Module | None:
            if mod is None or not isinstance(mod, nn.Module):
                return mod
            if isinstance(mod, _SafeCompiledModule):
                return mod
            try:
                compiled = _compile_strict_static(compile_fn, mod)
                self._compiled_model_names.append(tag)
                return _SafeCompiledModule(
                    mod,
                    compiled,
                    tag=tag,
                    on_fallback=self._on_compile_fallback,
                    static_batch_bucket=bucket,
                    eager_max_batch=eager_max,
                )
            except Exception as exc:
                warnings.warn(
                    f"torch.compile setup failed for {tag!r} ({type(exc).__name__}: {exc}); keeping eager module.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return mod

        # 1. Full-256^3 M7 (static (1, 1, 256, 256, 256)) without mutating shared SurfaceM7Inference.
        if compile_m7 and isinstance(self.m7, SurfaceM7Inference) and int(self.m7.slab) == 0:
            m7_shim = _M7ForwardLogitsModule(self.m7)
            m7_wrapped = _try_compile(m7_shim, "m7", bucket=None, eager_max=0)
            if isinstance(m7_wrapped, _SafeCompiledModule):
                self.m7 = _SafeCompiledM7(self.m7, m7_wrapped)  # type: ignore[assignment]

        # 2. Fixed-shape AtlasMiniH (8, 128, 128, 128) on modern PyTorch >= 2.6 (2.16x speedup, ~34s cold).
        if compile_atlas and self.atlas_model is not None and _torch_version_at_least(2, 6):
            self.atlas_model = _try_compile(self.atlas_model, "atlas_model", bucket=None, eager_max=0)

        # 3. High-ROI Conv/ResNet backbones with strict-static batch bucketing (<= 2 shapes under Q4_FFT!).
        compiled_backbones: list[BackboneEntry] = []
        for entry in self.backbones:
            cls_name = type(entry.model).__name__
            if (
                entry.family in _COMPILE_SKIP_BACKBONE_FAMILIES
                or cls_name in _COMPILE_SKIP_MODULE_CLASS_NAMES
            ):
                compiled_backbones.append(entry)
            else:
                e_bucket = (
                    min(int(static_batch_bucket), int(self.resunet3d_batch_size))
                    if entry.family == "resunet3d"
                    else int(static_batch_bucket)
                )
                compiled_backbones.append(
                    replace(
                        entry,
                        model=_try_compile(
                            entry.model,
                            f"backbone:{entry.name}",
                            bucket=e_bucket,
                            eager_max=min(int(eager_max_batch), max(0, e_bucket - 1)),
                        ),  # type: ignore[arg-type]
                    )
                )
        self.backbones = compiled_backbones

    def config_signature(self) -> dict[str, Any]:
        """Complete deterministic config signature for `SinglePassVolumeEngine.run_key` cache hygiene."""
        m7_raw = getattr(self.m7, "_eager_m7", self.m7)
        m7_tta_views = int(getattr(m7_raw, "tta_views", 2 if getattr(m7_raw, "tta", True) else 1))
        m7_contrast_mode = str(getattr(m7_raw, "contrast_mode", "raw"))
        m7_slab_raw = getattr(m7_raw, "slab", None)
        if isinstance(m7_slab_raw, (int, np.integer)) and not isinstance(m7_slab_raw, bool):
            m7_slab_sig: int | str | None = int(m7_slab_raw)
        elif m7_slab_raw is not None:
            m7_slab_sig = str(m7_slab_raw)
        else:
            m7_slab_sig = None
        return {
            "name": self.name,
            "voxel_um": round(self.voxel_um, 6),
            "use_aux_pass": self.use_aux_pass,
            "use_autofocus": self.use_autofocus,
            **({"use_depth_field_writeback": True} if self.use_depth_field_writeback else {}),
            **({"direct3d_mode": self.direct3d_mode} if self.direct3d_mode != "off" else {}),
            "snap_heights_with_af": self.snap_heights_with_af,
            "read_depth_shift": self.read_depth_shift,
            "af_write_scale": self.af_write_scale,
            "fixed_height_shift": self.fixed_height_shift,
            "apply_pitch_phase": self.apply_pitch_phase,
            "soft_crack_support": self.soft_crack_support,
            "bridge_crack_px": self.bridge_crack_px,
            "gate_meanshift": self.gate_meanshift,
            **({"extrap_clamp_vx": self.extrap_clamp_vx} if self.extrap_clamp_vx > 0.0 else {}),
            **({"height_smooth_passes": self.height_smooth_passes} if self.height_smooth_passes > 0 else {}),
            "adaptive_aux_amp": self.adaptive_aux_amp,
            "dropout_aux_amp": self.dropout_aux_amp,
            "m7_blur_sigma": self.m7_blur_sigma,
            "tone_curve_tau": self.tone_curve_tau,
            "max_af_dz": self.max_af_dz,
            "af_dz_smooth_sigma": self.af_dz_smooth_sigma,
            "af_polarity_rescue": self.af_polarity_rescue,
            **({"auto_no_umbilicus_pol_rescue": False} if not self.auto_no_umbilicus_pol_rescue else {}),
            "af_polarity_thresh": self.af_polarity_thresh,
            "rev_flip_x": self.rev_flip_x,
            "adaptive_dual_frame": self.adaptive_dual_frame,
            "dual_frame_ratio": self.dual_frame_ratio,
            "crest_lock": self.crest_lock,
            "crest_lock_max_shift": self.crest_lock_max_shift,
            "focal_scout_offsets": list(self.focal_scout_offsets),
            "focal_scout_mode": self.focal_scout_mode,
            "focal_scout_smooth_sigma": self.focal_scout_smooth_sigma,
            "focal_scout_temp": self.focal_scout_temp,
            "focal_scout_snap_heights": self.focal_scout_snap_heights,
            "focal_scout_snap_scale": self.focal_scout_snap_scale,
            "focal_scout_max_dz": self.focal_scout_max_dz,
            "scout_blank_skip_thr": self.scout_blank_skip_thr,
            "scout_prepass_skip_thr": self.scout_prepass_skip_thr,
            "aux_fast": self.aux_fast,
            "aux_dropout_only": self.aux_dropout_only,
            "aux_dropout_min_dist": self.aux_dropout_min_dist,
            "aux_dropout_min_px": self.aux_dropout_min_px,
            **({"aux_dropout_core_only": True} if self.aux_dropout_core_only else {}),
            **({"aux_dropout_min_frac": self.aux_dropout_min_frac} if self.aux_dropout_min_frac > 0.0 else {}),
            **(
                {
                    "bridge_interior_holes": True,
                    "bridge_max_radius_px": self.bridge_max_radius_px,
                    "bridge_min_clearance_vx": self.bridge_min_clearance_vx,
                    "bridge_min_ct": self.bridge_min_ct,
                }
                if self.bridge_interior_holes
                else {}
            ),
            **(
                {
                    "q4_weave_align": True,
                    "q4_min_angle_deg": self.q4_min_angle_deg,
                    "q4_interp_mode": self.q4_interp_mode,
                    "q4_conf_thr": self.q4_conf_thr,
                    "q4_pad_px": self.q4_pad_px,
                    "q4_align_recto_90": self.q4_align_recto_90,
                }
                if self.q4_weave_align
                else {}
            ),
            "chart_width": self.chart_width,
            "rot180": self.rot180,
            "rot_tta": self.rot_tta,
            "fusion": self.fusion,
            **({"geom_prob_floor": self.geom_prob_floor} if abs(self.geom_prob_floor - 1.0e-4) > 1.0e-9 else {}),
            "recal_mode": self.recal_mode,
            "photometry_mode": self.photometry_mode,
            "chiral_agree_mode": self.chiral_agree_mode,
            "rival_margin": self.rival_margin,
            "aux_amp": self.aux_amp,
            **({"aux_peak_radius": self.aux_peak_radius} if self.aux_peak_radius != 7 else {}),
            **({"anchor_pool_k": self.anchor_pool_k} if self.anchor_pool_k != 9 else {}),
            **({"anchor_close_scale": self.anchor_close_scale} if abs(self.anchor_close_scale - 1.0) > 1.0e-9 else {}),
            "aux_radius": self.aux_radius,
            "flat_vx": self.flat_vx,
            "zero_vx": self.zero_vx,
            **(
                {
                    "voronoi_margin_vx": self.voronoi_margin_vx,
                    "voronoi_ramp_vx": self.voronoi_ramp_vx,
                    "voronoi_sep_lo_vx": self.voronoi_sep_lo_vx,
                    "voronoi_sep_hi_vx": self.voronoi_sep_hi_vx,
                }
                if (self.voronoi_margin_vx > 0.0 or self.voronoi_ramp_vx > 0.0)
                else {}
            ),
            "use_witness_claims": self.use_witness_claims,
            **({"use_rival_claims": False} if not self.use_rival_claims else {}),
            **({"z_interp_mode": self.z_interp_mode} if self.z_interp_mode != "bilinear" else {}),
            **(
                {"chiral_pol_rescue_cos_thr": self.chiral_pol_rescue_cos_thr}
                if self.chiral_pol_rescue_cos_thr > 0.0
                else {}
            ),
            **({"fix_flipped_pitch_phase": True} if self.fix_flipped_pitch_phase else {}),
            "raw_rescue_alpha": self.raw_rescue_alpha,
            "raw_rescue_chiral_tau": self.raw_rescue_chiral_tau,
            "raw_rescue_prob_thr": self.raw_rescue_prob_thr,
            **({"border_pad_mode": self.border_pad_mode} if self.border_pad_mode != "inpaint6" else {}),
            **({"peel_mode": self.peel_mode} if self.peel_mode != "standard" else {}),
            **({"ct_cue_alpha": self.ct_cue_alpha} if self.ct_cue_alpha > 0.0 else {}),
            **({"max_write_dz_perp": self.max_write_dz_perp} if self.max_write_dz_perp > 0.0 else {}),
            **({"max_write_delta_h": self.max_write_delta_h} if self.max_write_delta_h > 0.0 else {}),
            **(
                {"grazing_polarity_cos_thr": self.grazing_polarity_cos_thr}
                if self.grazing_polarity_cos_thr > 0.0
                else {}
            ),
            **(
                {
                    "write_focus": {
                        "in_ch": int(getattr(self.write_focus, "in_ch", 1)),
                        "spatial_stride": int(getattr(self.write_focus, "spatial_stride", 16)),
                        "max_shift": float(getattr(self.write_focus, "max_shift", 5.5)),
                    }
                }
                if self.write_focus is not None
                else {}
            ),
            "atlas_starts": list(self.atlas_starts),
            **({"aff18_mode": self.aff18_mode} if self.aff18_mode != "off" else {}),
            **({"aff18_peak_radius": self.aff18_peak_radius} if self.aff18_mode != "off" else {}),
            **({"aff18_ridge_bias": round(self.aff18_ridge_bias, 6)} if self.aff18_mode != "off" else {}),
            **({"aff18_smooth_ridge": bool(self.aff18_smooth_ridge)} if self.aff18_mode != "off" else {}),
            **({"primary_peak_radius": int(self.primary_peak_radius)} if self.primary_peak_radius is not None else {}),
            **(
                {"sheet_dedup_dist_vx": round(self.sheet_dedup_dist_vx, 6)}
                if abs(self.sheet_dedup_dist_vx - 2.6) > 1e-6
                else {}
            ),
            **(
                {"sheet_merge_dist_vx": round(self.sheet_merge_dist_vx, 6)}
                if abs(self.sheet_merge_dist_vx - 1.8) > 1e-6
                else {}
            ),
            **({"sheet_min_keep_px": int(self.sheet_min_keep_px)} if int(self.sheet_min_keep_px) != 1200 else {}),
            **(
                {"atlas_ridge_bias": round(self.atlas_ridge_bias, 6)}
                if abs(self.atlas_ridge_bias - 0.22) > 1e-6
                else {}
            ),
            "m7_tta_views": m7_tta_views,
            **({"m7_contrast_mode": m7_contrast_mode} if m7_contrast_mode != "raw" else {}),
            "m7_slab": m7_slab_sig,
            **({"masked_group_norm": True} if bool(self.masked_group_norm) else {}),
            **(
                {"mgn_min_ok_frac": round(float(self.mgn_min_ok_frac), 6)}
                if bool(self.masked_group_norm) and float(self.mgn_min_ok_frac) > 0.0
                else {}
            ),
            **(
                {"mgn_encoder_only": True}
                if bool(self.masked_group_norm) and bool(self.mgn_encoder_only)
                else {}
            ),
            **(
                {"focal_scout_sheet_mode": str(self.focal_scout_sheet_mode)}
                if str(self.focal_scout_sheet_mode) != "off"
                else {}
            ),
            **(
                {"focal_scout_sheet_prior": round(float(self.focal_scout_sheet_prior), 6)}
                if str(self.focal_scout_sheet_mode) != "off"
                else {}
            ),
            **(
                {"focal_scout_neighbor_clamp": round(float(self.focal_scout_neighbor_clamp), 6)}
                if float(self.focal_scout_neighbor_clamp) > 0.0
                else {}
            ),
            **(
                {"chiral_pol_high_cos_mode": str(self.chiral_pol_high_cos_mode)}
                if str(self.chiral_pol_high_cos_mode) != "off"
                else {}
            ),
            "compile_models": bool(self.compile_models),
            "backbones": [
                (
                    (e.name, e.family, e.weight, e.label_smoothing, e.use_witness)
                    if (e.input_norm == "fast_mad" and abs(e.depth_offset) < 1e-6 and e.rot_tta_override is None)
                    else (
                        e.name, e.family, e.weight, e.label_smoothing, e.use_witness,
                        e.input_norm, e.depth_offset, e.rot_tta_override,
                    )
                )
                + (
                    (
                        bool(getattr(e.model, "depth_field", False)),
                        str(getattr(e.model, "slice_mode", "first16")),
                    )
                    + (
                        (round(float(getattr(e.model, "mil_pool_tau", 0.0)), 4),)
                        if float(getattr(e.model, "mil_pool_tau", 0.0)) > 0.0
                        else ()
                    )
                    + (
                        (
                            bool(getattr(e.model, "mil_anchor_2d", False)),
                            bool(getattr(e.model, "ink3d_dilated", False)),
                        )
                        if (
                            bool(getattr(e.model, "mil_anchor_2d", False))
                            or bool(getattr(e.model, "ink3d_dilated", False))
                        )
                        else ()
                    )
                    if (
                        bool(getattr(e.model, "depth_field", False))
                        or (e.family == "resunet3d" and str(getattr(e.model, "slice_mode", "first16")) != "first16")
                    )
                    else ()
                )
                for e in self.backbones
            ],
        }

    def _prepare_oriented_stacks(
        self,
        ch: SheetChartPass,
        *,
        depth: int = 21,
        return_raw: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Prepare symmetric normalized `depth`-layer (`21` or `25`, centered at tap 12) `[2, K, 1, D, W, W]` stacks.

        Handles right-handedness mirror flip (`flip(-1)` when `sign < 0`) + GPU boundary inpainting
        + observed-only `fast_mad(..., zero_invalid=False)`. Returns `(x_fwd, x_rev, ok_oriented)`
        (or 5-tuple appending `(raw_fwd, raw_rev)` inpainted `[0, 255]` CT when `return_raw=True`).
        """
        raw_25 = ch.raw_25  # (K, 25, W, W)
        sign = ch.sign      # (K,)
        ok = ch.ok          # (K, W, W)
        neg = (sign < 0.0)[:, None, None, None]
        # Orient physical verso -> recto along increasing depth index
        phys_25 = torch.where(neg, raw_25.flip(1), raw_25)
        if depth == 21:
            fwd_d = phys_25[:, 2:23]             # exact [-10..+10] around tap 12
            rev_d = phys_25.flip(1)[:, 2:23]     # exact symmetric reversed around tap 12
        elif depth == 25:
            fwd_d = phys_25                      # exact [-12..+12] around tap 12
            rev_d = phys_25.flip(1)              # exact symmetric reversed around tap 12
        else:
            raise ValueError(f"Unsupported stack depth={depth}; expected 21 or 25")

        # Preserve Greek script handedness.  The legacy path mirrors both views for negative
        # signs.  Wave-17's explicit path mirrors the stack traversing -w, which is fwd for
        # negative signs and rev for non-negative signs.
        if self.rev_flip_x:
            fwd_neg = neg.expand_as(fwd_d)
            rev_neg = (~neg).expand_as(rev_d)
            fwd_d = torch.where(fwd_neg, fwd_d.flip(-1), fwd_d)
            rev_d = torch.where(rev_neg, rev_d.flip(-1), rev_d)
            ok_fwd = torch.where(sign[:, None, None] < 0.0, ok.flip(-1), ok)
            ok_rev = torch.where(sign[:, None, None] >= 0.0, ok.flip(-1), ok)
        else:
            fwd_d = torch.where(neg, fwd_d.flip(-1), fwd_d)
            rev_d = torch.where(neg, rev_d.flip(-1), rev_d)
            ok_fwd = torch.where(sign[:, None, None] < 0.0, ok.flip(-1), ok)
            ok_rev = ok_fwd
        ok_d_fwd = ok_fwd[:, None].expand_as(fwd_d)
        ok_d_rev = ok_rev[:, None].expand_as(rev_d)

        both_raw = torch.cat((fwd_d, rev_d), dim=0)  # (2K, D, W, W)
        both_ok = torch.cat((ok_d_fwd, ok_d_rev), dim=0)
        if self.border_pad_mode == "reflect_edt":
            # Compute observed-only MAD strictly before mirror-filling the normalized tensor (RectoInk16
            # `readers.py:windows` exact contract), and mirror-fill raw CT cleanly for dual_mad_raw200 / raw_ct200.
            normed_obs = fast_mad(both_raw, both_ok, nb=2048, min_valid=500, zero_invalid=True)
            k_sh = len(sign)
            if self.rev_flip_x:
                both_ok_2d = torch.cat((ok_fwd, ok_rev), dim=0)
                grid_both = _compute_reflect_edt_grid(both_ok_2d)
                normed = reflect_pad_slab_edt(normed_obs, both_ok_2d, grid=grid_both)
                if return_raw:
                    filled_raw = reflect_pad_slab_edt(both_raw, both_ok_2d, grid=grid_both)
            else:
                # fwd & rev share identical 2D mask `ok_fwd`: compute EDT strictly ONCE per K sheets!
                grid_fwd = _compute_reflect_edt_grid(ok_fwd)
                grid_both = torch.cat((grid_fwd, grid_fwd), dim=0)
                both_ok_2d = torch.cat((ok_fwd, ok_fwd), dim=0)
                normed = reflect_pad_slab_edt(normed_obs, both_ok_2d, grid=grid_both)
                if return_raw:
                    filled_raw = reflect_pad_slab_edt(both_raw, both_ok_2d, grid=grid_both)
            if return_raw:
                return (
                    normed[:k_sh].unsqueeze(1),
                    normed[k_sh:].unsqueeze(1),
                    ok_fwd,
                    filled_raw[:k_sh].unsqueeze(1),
                    filled_raw[k_sh:].unsqueeze(1),
                )
            return normed[:k_sh].unsqueeze(1), normed[k_sh:].unsqueeze(1), ok_fwd

        inpainted = inpaint_invalid_slab_gpu(both_raw, both_ok, iters=6)
        normed = fast_mad(inpainted, both_ok, nb=2048, min_valid=500, zero_invalid=False)
        k_sh = len(sign)
        if return_raw:
            return (
                normed[:k_sh].unsqueeze(1),
                normed[k_sh:].unsqueeze(1),
                ok_fwd,
                inpainted[:k_sh].unsqueeze(1),
                inpainted[k_sh:].unsqueeze(1),
            )
        # Keep the historical three-item API.  The fwd mask is sufficient for downstream
        # chart-frame gating, while the exact rev mask was used above for inpainting/MAD.
        return normed[:k_sh].unsqueeze(1), normed[k_sh:].unsqueeze(1), ok_fwd

    def _prepare_21_stacks(
        self,
        ch: SheetChartPass,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Legacy 21-layer oriented stack wrapper (exact bit-compatible)."""
        fwd_21, rev_21, _ = self._prepare_oriented_stacks(ch, depth=21)
        return fwd_21, rev_21

    def _select_scout_backbone(self, family: str = "koine") -> BackboneEntry:
        """Pick the fastest backbone matching `family` (fallback to `self.backbones[0]`)."""
        for entry in self.backbones:
            if entry.family == family:
                return entry
        return self.backbones[0]

    def _select_optional_scout_backbone(self, family: str) -> BackboneEntry | None:
        """Return first backbone matching `family`, or `None` if absent."""
        for entry in self.backbones:
            if entry.family == family:
                return entry
        return None

    @torch.inference_mode()
    def _predict_af_offset(
        self,
        x_stack: torch.Tensor,
        *,
        raw_stack: torch.Tensor | None = None,
        focus_mod: AutoFocus3D | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run `AutoFocus3D` (`focus` or `write_focus`) on central 21 slices of `x_stack`.

        Automatically feeds 2-channel `[fast_mad, raw_ct.clamp(0, 200)/255]` when `mdl.in_ch == 2`
        and 1-channel `fast_mad` when `mdl.in_ch == 1`.
        """
        mdl = self.focus if focus_mod is None else focus_mod
        assert mdl is not None
        d = int(x_stack.shape[2])
        if d == 21:
            x_21 = x_stack
            r_21 = raw_stack
        elif d > 21:
            lo = (d - 21) // 2
            x_21 = x_stack[:, :, lo : lo + 21]
            r_21 = raw_stack[:, :, lo : lo + 21] if raw_stack is not None else None
        else:
            raise ValueError(f"AutoFocus3D requires D >= 21 slices, got D={d}")
        in_ch = int(getattr(mdl, "in_ch", 1))
        if in_ch == 2:
            if r_21 is None:
                raise RuntimeError(
                    "AutoFocus3D with in_ch=2 requires raw_stack (`raw_ct200`), "
                    "but raw inpainted stacks were not supplied to _predict_af_offset."
                )
            x_in = torch.cat((x_21.float(), r_21.float().clamp(0.0, 200.0).div(255.0)), dim=1).contiguous()
        else:
            x_in = x_21
        use_bf16 = x_in.device.type == "cuda"
        amp_dt = default_cuda_amp_dtype(x_in.device) if use_bf16 else torch.float32
        with torch.amp.autocast(device_type=x_in.device.type, dtype=amp_dt, enabled=use_bf16):
            dz, recto_logit, _ = mdl.offset_and_side(x_in)
        dz_f = dz.float().clamp(-self.max_af_dz, self.max_af_dz)
        if self.af_dz_smooth_sigma > 0.1:
            dz_f = _gaussian_blur_2d_separable(dz_f, self.af_dz_smooth_sigma)
        return dz_f, recto_logit.float().reshape(-1)

    @torch.inference_mode()
    def _compute_focal_scout_dz(
        self,
        x_fwd_stack: torch.Tensor,
        *,
        x_rev_stack: torch.Tensor | None = None,
        raw_fwd_stack: torch.Tensor | None = None,
        raw_rev_stack: torch.Tensor | None = None,
        dz_base_fwd: torch.Tensor | None = None,
        dz_base_rev: torch.Tensor | None = None,
        ok_oriented: torch.Tensor | None = None,
        gate_lo: float = 0.30,
        gate_span: float = 0.25,
        prior_wt: float = 0.02,
        return_sheet_peak: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Zero-training multi-offset focal-stack scout -> `(B, 1, H, W)` `dz_scout`.

        Modes (`self.focal_scout_mode`):
          - `"primary"`: primary `koine` backbone on `fwd` (`ev = logit(p_fwd)`).
          - `"primary_chiral"`: primary `koine` backbone on BOTH `fwd` (`+off`) and `rev` (`-off`)
            using chiral evidence `ev = logit(p_fwd) - 0.5 * logit(p_rev)` and chiral confidence gating
            so verso / adjacent-sheet ghosts are rejected cleanly.
          - `"dual_kn"`: cross-family geometric mean `p_scout = sqrt(p_koine * p_nestor)` on `fwd`
            across `focal_scout_offsets` (falls back cleanly to `"primary"` if no `nestor` backbone loaded).
          - `"dual_kn_chiral"`: combines `"dual_kn"` and `"primary_chiral"` — computes
            `p_f = sqrt(p_kf * p_nf)` on `fwd` (`+off`) and `p_r = sqrt(p_kr * p_nr)` on `rev` (`-off`),
            with chiral evidence `ev = logit(p_f) - 0.5 * logit(p_r)` and chiral confidence gate
            `p_eff = p_f * sigmoid(2 * (logit(p_f) - logit(p_r)))` (falls back to `"primary_chiral"` if no `nestor`).
        """
        b, _, d, h, w = x_fwd_stack.shape
        dev = x_fwd_stack.device
        n_off = len(self.focal_scout_offsets)
        if n_off == 0 or self.focal_scout_max_dz <= 0.0:
            z_dz = torch.zeros((b, 1, h, w), device=dev, dtype=torch.float32)
            if return_sheet_peak:
                return z_dz, torch.ones((b,), device=dev, dtype=torch.float32)
            return z_dz

        half_d = 0.5 * float(d - 1)
        gx = torch.linspace(-1.0, 1.0, w, device=dev).view(1, 1, 1, w).expand(b, 17, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=dev).view(1, 1, h, 1).expand(b, 17, h, w)
        z_out = torch.arange(-8, 9, device=dev, dtype=torch.float32).view(1, 17, 1, 1)

        def _sample_offsets(
            stack: torch.Tensor,
            dz_base: torch.Tensor | None,
            off_sign: float,
            depth_offset: float = 0.0,
            *,
            ignore_dz_and_rds: bool = False,
        ) -> torch.Tensor:
            # Model slice-index offset (read_depth_shift + depth_offset) keeps the same sign in
            # each stack's own verso->recto depth axis, matching _resample_stack_17; only the
            # physical focal offset `off` reverses sign on the reversed stack.
            # DepthField models ignore external AF `dz_base` & `read_depth_shift` (strict unwarped contract).
            depth_shift = float(depth_offset)
            if ignore_dz_and_rds:
                base_shift: torch.Tensor | float = depth_shift
            else:
                base_shift = (
                    dz_base.float() + self.read_depth_shift + depth_shift
                    if dz_base is not None
                    else float(self.read_depth_shift) + depth_shift
                )
            slabs: list[torch.Tensor] = []
            for off in self.focal_scout_offsets:
                gz = ((z_out + base_shift + off_sign * float(off)) / half_d).clamp(-1.0, 1.0).expand(b, 17, h, w)
                slabs.append(
                    F.grid_sample(
                        stack.float(),
                        torch.stack((gx, gy, gz), dim=-1),
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=True,
                    ).to(stack.dtype)
                )
            return torch.cat(slabs, dim=0)  # (M * B, 1, 17, H, W)

        use_bf16 = dev.type == "cuda"
        eps = 1.0e-4
        if getattr(self, "_low_vram_cuda", False):
            chunk_sz = min(8, self.sheet_batch_size)
            chunk_sz_pair = min(8, self.sheet_batch_size)
        else:
            chunk_sz = max(24, self.sheet_batch_size)
            chunk_sz_pair = max(32, min(48, 2 * self.sheet_batch_size))

        def _score_entry(
            entry: BackboneEntry,
            all_slabs: torch.Tensor,
            *,
            also_pw: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            probs_chunks: list[torch.Tensor] = []
            pw_chunks: list[torch.Tensor] = []
            e_chunk = min(chunk_sz, int(self.resunet3d_batch_size)) if entry.family == "resunet3d" else chunk_sz
            amp_dt = default_cuda_amp_dtype(dev) if use_bf16 else torch.float32
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=use_bf16):
                for i0 in range(0, len(all_slabs), e_chunk):
                    raw_sig = torch.sigmoid(entry.model(all_slabs[i0 : i0 + e_chunk]).squeeze(1).float())
                    cal_p = recalibrate_prob_with_mode(
                        raw_sig, label_smoothing=entry.label_smoothing, mode=self.recal_mode, eps=eps
                    )
                    probs_chunks.append(cal_p)
                    if also_pw:
                        pw_chunks.append(
                            recalibrate_label_smoothed_prob(raw_sig, label_smoothing=entry.label_smoothing, eps=eps)
                        )
            p_out = torch.cat(probs_chunks, dim=0).view(n_off, b, h, w)
            pw_out = torch.cat(pw_chunks, dim=0).view(n_off, b, h, w) if also_pw else None
            return p_out, pw_out

        def _score_entry_pair(
            entry: BackboneEntry,
            slabs_fwd: torch.Tensor,
            slabs_rev: torch.Tensor,
            *,
            also_pw: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            """Fused `2*M*B` GPU forward for chiral `(fwd, rev)` scout slabs (halves kernel launches!)."""
            n_half = len(slabs_fwd)
            both = torch.cat((slabs_fwd, slabs_rev), dim=0)
            probs_chunks: list[torch.Tensor] = []
            pw_chunks: list[torch.Tensor] = []
            e_chunk_pair = (
                min(chunk_sz_pair, int(self.resunet3d_batch_size)) if entry.family == "resunet3d" else chunk_sz_pair
            )
            amp_dt_pair = default_cuda_amp_dtype(dev) if use_bf16 else torch.float32
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dt_pair, enabled=use_bf16):
                for i0 in range(0, len(both), e_chunk_pair):
                    raw_sig = torch.sigmoid(entry.model(both[i0 : i0 + e_chunk_pair]).squeeze(1).float())
                    cal_p = recalibrate_prob_with_mode(
                        raw_sig, label_smoothing=entry.label_smoothing, mode=self.recal_mode, eps=eps
                    )
                    probs_chunks.append(cal_p)
                    if also_pw:
                        pw_chunks.append(
                            recalibrate_label_smoothed_prob(raw_sig, label_smoothing=entry.label_smoothing, eps=eps)
                        )
            all_p = torch.cat(probs_chunks, dim=0)
            pf, pr = all_p[:n_half].view(n_off, b, h, w), all_p[n_half:].view(n_off, b, h, w)
            if also_pw:
                all_pw = torch.cat(pw_chunks, dim=0)
                return pf, pr, all_pw[:n_half].view(n_off, b, h, w), all_pw[n_half:].view(n_off, b, h, w)
            return pf, pr, None, None

        scout_primary = self._select_scout_backbone("koine")
        sample_cache: dict[tuple[str, str, float], torch.Tensor] = {}

        def _slice_17_to_16(x17: torch.Tensor, slice_mode: str) -> torch.Tensor:
            if slice_mode == "interp_minus05":
                return (0.5 * (x17[:, :, :16] + x17[:, :, 1:17])).contiguous()
            return x17[:, :, :16].contiguous()

        def _scout_slabs(
            entry: BackboneEntry,
            stack: torch.Tensor,
            dz_base: torch.Tensor | None,
            off_sign: float,
            raw_stack: torch.Tensor | None = None,
        ) -> torch.Tensor:
            side_tag = "fwd" if off_sign > 0 else "rev"
            d_key = round(float(entry.depth_offset), 6)
            is_df_s = bool(getattr(entry.model, "depth_field", False))
            df_tag = "df" if is_df_s else "std"
            e_slice_mode = str(getattr(entry.model, "slice_mode", "first16")) if entry.family == "resunet3d" else "full17"
            if entry.input_norm == "raw_ct200":
                raw_depth = 16 if entry.family == "resunet3d" else 17
                raw_key = (side_tag, f"raw_ct200_{raw_depth}_{e_slice_mode}_{df_tag}", d_key)
                if raw_key not in sample_cache:
                    if raw_stack is None:
                        raise RuntimeError(
                            f"Scout backbone {entry.name!r} requires input_norm='raw_ct200', "
                            "but raw inpainted stacks were not supplied to _compute_focal_scout_dz."
                        )
                    ch1_src = raw_stack.float().clamp(0.0, 200.0).div(255.0)
                    ch1_slabs = _sample_offsets(
                        ch1_src, dz_base, off_sign, entry.depth_offset, ignore_dz_and_rds=is_df_s
                    )
                    sample_cache[raw_key] = (
                        _slice_17_to_16(ch1_slabs, e_slice_mode) if raw_depth == 16 else ch1_slabs.contiguous()
                    )
                return sample_cache[raw_key]
            mad_key = (side_tag, f"fast_mad_{df_tag}", d_key)
            if mad_key not in sample_cache:
                sample_cache[mad_key] = _sample_offsets(
                    stack, dz_base, off_sign, entry.depth_offset, ignore_dz_and_rds=is_df_s
                )
            if entry.input_norm == "dual_mad_raw200":
                dual_depth = 16 if entry.family == "resunet3d" else 17
                dual_key = (side_tag, f"dual_mad_raw200_{dual_depth}_{e_slice_mode}_{df_tag}", d_key)
                if dual_key not in sample_cache:
                    if raw_stack is None:
                        raise RuntimeError(
                            f"Scout backbone {entry.name!r} requires input_norm='dual_mad_raw200', "
                            "but raw inpainted stacks were not supplied to _compute_focal_scout_dz."
                        )
                    ch1_src = raw_stack.float().clamp(0.0, 200.0).div(255.0)
                    ch1_slabs = _sample_offsets(
                        ch1_src, dz_base, off_sign, entry.depth_offset, ignore_dz_and_rds=is_df_s
                    )
                    dual_17 = torch.cat((sample_cache[mad_key].float(), ch1_slabs.float()), dim=1)
                    sample_cache[dual_key] = (
                        _slice_17_to_16(dual_17, e_slice_mode) if dual_depth == 16 else dual_17.contiguous()
                    )
                return sample_cache[dual_key]
            return sample_cache[mad_key]

        def _align_rev(p: torch.Tensor | None) -> torch.Tensor | None:
            if p is not None and self.rev_flip_x:
                return p.flip(-1)
            return p

        fwd_slabs = _scout_slabs(scout_primary, x_fwd_stack, dz_base_fwd, +1.0, raw_fwd_stack)
        want_pw = bool(return_sheet_peak)

        if self.focal_scout_mode == "dual_kn_chiral" and x_rev_stack is not None:
            rev_slabs = _scout_slabs(scout_primary, x_rev_stack, dz_base_rev, -1.0, raw_rev_stack)
            p_fwd, p_rev, p_fwd_pw, p_rev_pw = _score_entry_pair(scout_primary, fwd_slabs, rev_slabs, also_pw=want_pw)
            p_rev, p_rev_pw = _align_rev(p_rev), _align_rev(p_rev_pw)
            scout_nestor = self._select_optional_scout_backbone("nestor")
            if scout_nestor is not None and scout_nestor is not scout_primary:
                nf_slabs = _scout_slabs(scout_nestor, x_fwd_stack, dz_base_fwd, +1.0, raw_fwd_stack)
                nr_slabs = _scout_slabs(scout_nestor, x_rev_stack, dz_base_rev, -1.0, raw_rev_stack)
                p_nf, p_nr, p_nf_pw, p_nr_pw = _score_entry_pair(scout_nestor, nf_slabs, nr_slabs, also_pw=want_pw)
                p_nr, p_nr_pw = _align_rev(p_nr), _align_rev(p_nr_pw)
                p_f = torch.sqrt((p_fwd * p_nf).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
                p_r = torch.sqrt((p_rev * p_nr).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
                if want_pw and p_fwd_pw is not None and p_nf_pw is not None and p_rev_pw is not None and p_nr_pw is not None:
                    pf_g = torch.sqrt((p_fwd_pw * p_nf_pw).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
                    pr_g = torch.sqrt((p_rev_pw * p_nr_pw).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
                else:
                    pf_g, pr_g = p_f, p_r
            else:
                p_f, p_r = p_fwd, p_rev
                pf_g = p_fwd_pw if (want_pw and p_fwd_pw is not None) else p_f
                pr_g = p_rev_pw if (want_pw and p_rev_pw is not None) else p_r
            ev_f = torch.logit(p_f.clamp(eps, 1.0 - eps))
            ev_r = torch.logit(p_r.clamp(eps, 1.0 - eps))
            ev = ev_f - 0.5 * ev_r
            p_eff = p_f * torch.sigmoid(2.0 * (ev_f - ev_r))
            p_max = p_eff.amax(dim=0)
            if want_pw:
                ev_fg = torch.logit(pf_g.clamp(eps, 1.0 - eps))
                ev_rg = torch.logit(pr_g.clamp(eps, 1.0 - eps))
                p_gate_map = (pf_g * torch.sigmoid(2.0 * (ev_fg - ev_rg))).amax(dim=0)
            else:
                p_gate_map = p_max
        elif self.focal_scout_mode == "primary_chiral" and x_rev_stack is not None:
            rev_slabs = _scout_slabs(scout_primary, x_rev_stack, dz_base_rev, -1.0, raw_rev_stack)
            p_fwd, p_rev, p_fwd_pw, p_rev_pw = _score_entry_pair(scout_primary, fwd_slabs, rev_slabs, also_pw=want_pw)
            p_rev, p_rev_pw = _align_rev(p_rev), _align_rev(p_rev_pw)
            ev_fwd = torch.logit(p_fwd.clamp(eps, 1.0 - eps))
            ev_rev = torch.logit(p_rev.clamp(eps, 1.0 - eps))
            ev = ev_fwd - 0.5 * ev_rev
            # Smooth chiral confidence gate: rejects pure verso ghosts & symmetric nodules while keeping true recto ink!
            p_eff = p_fwd * torch.sigmoid(2.0 * (ev_fwd - ev_rev))
            p_max = p_eff.amax(dim=0)
            if want_pw and p_fwd_pw is not None and p_rev_pw is not None:
                ev_fg = torch.logit(p_fwd_pw.clamp(eps, 1.0 - eps))
                ev_rg = torch.logit(p_rev_pw.clamp(eps, 1.0 - eps))
                p_gate_map = (p_fwd_pw * torch.sigmoid(2.0 * (ev_fg - ev_rg))).amax(dim=0)
            else:
                p_gate_map = p_max
        elif self.focal_scout_mode in ("dual_kn", "dual_kn_chiral"):
            p_fwd, p_fwd_pw = _score_entry(scout_primary, fwd_slabs, also_pw=want_pw)
            scout_nestor = self._select_optional_scout_backbone("nestor")
            if scout_nestor is not None and scout_nestor is not scout_primary:
                n_fwd_slabs = _scout_slabs(scout_nestor, x_fwd_stack, dz_base_fwd, +1.0, raw_fwd_stack)
                p_nestor, p_n_pw = _score_entry(scout_nestor, n_fwd_slabs, also_pw=want_pw)
                p_scout = torch.sqrt((p_fwd * p_nestor).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
                p_g = (
                    torch.sqrt((p_fwd_pw * p_n_pw).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
                    if (want_pw and p_fwd_pw is not None and p_n_pw is not None)
                    else p_scout
                )
            else:
                p_scout = p_fwd
                p_g = p_fwd_pw if (want_pw and p_fwd_pw is not None) else p_scout
            p_max = p_scout.amax(dim=0)
            p_gate_map = p_g.amax(dim=0)
            ev = torch.logit(p_scout.clamp(eps, 1.0 - eps))
        else:
            p_fwd, p_fwd_pw = _score_entry(scout_primary, fwd_slabs, also_pw=want_pw)
            p_max = p_fwd.amax(dim=0)
            p_gate_map = (p_fwd_pw if (want_pw and p_fwd_pw is not None) else p_fwd).amax(dim=0)
            ev = torch.logit(p_fwd.clamp(eps, 1.0 - eps))

        # Ink-signal confidence gate: blank papyrus (p_max <= gate_lo) stays strictly at conf=0 -> dz_scout=0!
        conf = ((p_max - float(gate_lo)) / max(float(gate_span), 1.0e-4)).clamp(0.0, 1.0)
        if ok_oriented is not None:
            ok_f = ok_oriented.to(device=dev, dtype=torch.float32)
            conf = conf * ok_f
            gate_valid = p_gate_map * ok_f
        else:
            gate_valid = p_gate_map
        # 3x3 box-smoothed cliff-anchored chiral peak rejects isolated single-pixel noise while keeping every stroke!
        sheet_peak = (
            F.avg_pool2d(gate_valid.unsqueeze(1), 3, 1, 1).squeeze(1).amax(dim=(-2, -1))
            if want_pw
            else gate_valid.amax(dim=(-2, -1))
        )

        w_off = torch.softmax(ev / float(self.focal_scout_temp), dim=0)
        offs_t = torch.tensor(self.focal_scout_offsets, device=dev, dtype=torch.float32).view(n_off, 1, 1, 1)
        dz_raw = (w_off * offs_t).sum(dim=0)  # (B, H, W)

        if self.focal_scout_sheet_mode != "off":
            # Sheet-level aggregated evidence softargmax: sums chiral evidence across all confident
            # pixels on the sheet (blank sheets stay at conf_sum ~ 0 -> d_sheet ~ 0).
            conf_sum = conf.sum(dim=(-2, -1))  # (B,)
            q_sheet = (ev * conf.unsqueeze(0)).sum(dim=(-2, -1)) / conf_sum.clamp_min(1.0e-5).unsqueeze(0)  # (M, B)
            w_sheet = torch.softmax(q_sheet / float(self.focal_scout_temp), dim=0)
            d_sheet_raw = (w_sheet * offs_t[:, :, 0, 0]).sum(dim=0)  # (B,)
            sheet_gate = conf_sum / (conf_sum + float(self.focal_scout_sheet_prior))
            d_sheet = (sheet_gate * d_sheet_raw).view(b, 1, 1, 1)
            if self.focal_scout_sheet_mode == "sheet_only":
                dz_smooth = d_sheet.expand(b, 1, h, w)
            else:
                resid = dz_raw - d_sheet.squeeze(1)
                if self.focal_scout_smooth_sigma > 0.1:
                    pair_2c = torch.stack((conf * resid, conf), dim=1)
                    blurred = _gaussian_blur_2d_separable(pair_2c, self.focal_scout_smooth_sigma)
                    dz_loc = blurred[:, 0:1] / (blurred[:, 1:2] + float(prior_wt))
                else:
                    dz_loc = ((conf * resid) / (conf + float(prior_wt))).unsqueeze(1)
                dz_smooth = d_sheet + dz_loc
        elif self.focal_scout_smooth_sigma > 0.1:
            pair_2c = torch.stack((conf * dz_raw, conf), dim=1)  # (B, 2, H, W)
            blurred = _gaussian_blur_2d_separable(pair_2c, self.focal_scout_smooth_sigma)
            dz_smooth = blurred[:, 0:1] / (blurred[:, 1:2] + float(prior_wt))
        else:
            dz_smooth = ((conf * dz_raw) / (conf + float(prior_wt))).unsqueeze(1)
        dz_out = dz_smooth.clamp(-self.focal_scout_max_dz, self.focal_scout_max_dz)
        if return_sheet_peak:
            return dz_out, sheet_peak
        return dz_out

    @torch.inference_mode()
    def _refocus_21_to_17(
        self,
        x_stack: torch.Tensor,
        *,
        run_af: bool,
        dz_extra: torch.Tensor | None = None,
        precomputed_af: tuple[torch.Tensor, torch.Tensor] | None = None,
        raw_stack: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Refocus `(B, 1, D in {21, 25}, W, W)` -> `(B, 1, 17, W, W)` using `dz_af + dz_extra + read_depth_shift`."""
        b, _, d, h, w = x_stack.shape
        half_d = 0.5 * float(d - 1)
        if not run_af or self.focus is None:
            if dz_extra is None and abs(self.read_depth_shift) < 1e-4:
                lo = (d - 17) // 2
                return x_stack[:, :, lo : lo + 17].contiguous(), None, None
            gx = torch.linspace(-1.0, 1.0, w, device=x_stack.device).view(1, 1, 1, w).expand(b, 17, h, w)
            gy = torch.linspace(-1.0, 1.0, h, device=x_stack.device).view(1, 1, h, 1).expand(b, 17, h, w)
            z_out = torch.arange(-8, 9, device=x_stack.device, dtype=torch.float32).view(1, -1, 1, 1)
            shift: torch.Tensor | float = (
                dz_extra.float() + self.read_depth_shift if dz_extra is not None else float(self.read_depth_shift)
            )
            if self.z_interp_mode == "catmull_rom":
                return self._sample_depth_catmull_rom_17(x_stack, shift), None, None
            gz = ((z_out + shift) / half_d).clamp(-1.0, 1.0).expand(b, 17, h, w)
            focused = F.grid_sample(
                x_stack.float(),
                torch.stack((gx, gy, gz), dim=-1),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).to(x_stack.dtype)
            return focused, None, None
        if precomputed_af is not None:
            dz_f, recto_logit = precomputed_af
        else:
            dz_f, recto_logit = self._predict_af_offset(x_stack, raw_stack=raw_stack, focus_mod=self.focus)
        total_dz = dz_f + dz_extra.float() if dz_extra is not None else dz_f
        if self.z_interp_mode == "catmull_rom":
            focused = self._sample_depth_catmull_rom_17(x_stack, total_dz + float(self.read_depth_shift))
            return focused, dz_f.squeeze(1), recto_logit
        gx = torch.linspace(-1.0, 1.0, w, device=x_stack.device).view(1, 1, 1, w).expand(b, 17, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=x_stack.device).view(1, 1, h, 1).expand(b, 17, h, w)
        gz = ((self.focus.z_out.view(1, -1, 1, 1) + total_dz + self.read_depth_shift) / half_d).clamp(-1.0, 1.0)
        focused = F.grid_sample(
            x_stack.float(),
            torch.stack((gx, gy, gz), dim=-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(x_stack.dtype)
        return focused, dz_f.squeeze(1), recto_logit

    @staticmethod
    def _sample_depth_catmull_rom_17(x_stack: torch.Tensor, shift: torch.Tensor | float) -> torch.Tensor:
        """Exact 4-tap Catmull-Rom cubic depth resampling `(B, 1, D, H, W) -> (B, 1, 17, H, W)` (zero .5-vx Nyquist blur)."""
        b, _, d, h, w = x_stack.shape
        center = 0.5 * float(d - 1)
        z_out = torch.arange(-8, 9, device=x_stack.device, dtype=torch.float32).view(1, 17, 1, 1)
        if isinstance(shift, torch.Tensor):
            z_pos = (center + z_out + shift.float()).clamp(0.0, float(d - 1)).expand(b, 17, h, w)
        else:
            z_pos = (center + z_out + float(shift)).clamp(0.0, float(d - 1)).expand(b, 17, h, w)
        z1 = z_pos.floor().long()
        t = z_pos - z1.float()
        t2 = t * t
        t3 = t2 * t
        w0 = -0.5 * t + t2 - 0.5 * t3
        w1 = 1.0 - 2.5 * t2 + 1.5 * t3
        w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
        w3 = -0.5 * t2 + 0.5 * t3
        i0 = (z1 - 1).clamp(0, d - 1)
        i1 = z1.clamp(0, d - 1)
        i2 = (z1 + 1).clamp(0, d - 1)
        i3 = (z1 + 2).clamp(0, d - 1)
        xs = x_stack[:, 0].float()
        out = (
            w0 * torch.gather(xs, 1, i0)
            + w1 * torch.gather(xs, 1, i1)
            + w2 * torch.gather(xs, 1, i2)
            + w3 * torch.gather(xs, 1, i3)
        )
        return out.unsqueeze(1).to(x_stack.dtype)

    @torch.inference_mode()
    def _resample_stack_17(
        self,
        x_stack: torch.Tensor,
        *,
        total_dz: torch.Tensor | None,
        depth_offset: float = 0.0,
        include_read_depth_shift: bool = True,
    ) -> torch.Tensor:
        """Resample `(B, 1, D, H, W)` -> `(B, 1, 17, H, W)` at `total_dz + read_depth_shift + depth_offset`."""
        b, _, d, h, w = x_stack.shape
        eff_shift = (float(self.read_depth_shift) if include_read_depth_shift else 0.0) + float(depth_offset)
        if total_dz is None and abs(eff_shift) < 1.0e-4:
            lo = (d - 17) // 2
            return x_stack[:, :, lo : lo + 17].contiguous()
        shift: torch.Tensor | float = (total_dz.float() + eff_shift) if total_dz is not None else eff_shift
        if self.z_interp_mode == "catmull_rom":
            return self._sample_depth_catmull_rom_17(x_stack, shift)
        half_d = 0.5 * float(d - 1)
        gx = torch.linspace(-1.0, 1.0, w, device=x_stack.device).view(1, 1, 1, w).expand(b, 17, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=x_stack.device).view(1, 1, h, 1).expand(b, 17, h, w)
        z_out = torch.arange(-8, 9, device=x_stack.device, dtype=torch.float32).view(1, 17, 1, 1)
        gz = ((z_out + shift) / half_d).clamp(-1.0, 1.0).expand(b, 17, h, w)
        return F.grid_sample(
            x_stack.float(),
            torch.stack((gx, gy, gz), dim=-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(x_stack.dtype)

    @torch.inference_mode()
    def _score_oriented_stacks(
        self,
        x_fwd_21: torch.Tensor,
        x_rev_21: torch.Tensor,
        sign: torch.Tensor,
        *,
        run_af: bool,
        ok_oriented: torch.Tensor | None = None,
        raw_fwd_21: torch.Tensor | None = None,
        raw_rev_21: torch.Tensor | None = None,
        run_scout_override: bool | None = None,
        rot_tta_override: int | None = None,
        polarity_rescue_override: bool | None = None,
        polarity_rescue_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Score ALL backbones symmetrically on `fwd` & `rev` stacks, optionally with native `Q4_FFT v2` weave alignment."""
        k_sh, _, _, h0, w0 = x_fwd_21.shape
        if polarity_rescue_mask is not None:
            polarity_rescue_mask = polarity_rescue_mask.to(device=x_fwd_21.device, dtype=torch.bool).reshape(-1)
            if len(polarity_rescue_mask) != k_sh:
                raise ValueError(
                    f"polarity_rescue_mask length ({len(polarity_rescue_mask)}) != num sheets ({k_sh})"
                )
        if not self.q4_weave_align or k_sh == 0:
            return self._score_oriented_stacks_native(
                x_fwd_21,
                x_rev_21,
                sign,
                run_af=run_af,
                ok_oriented=ok_oriented,
                raw_fwd_21=raw_fwd_21,
                raw_rev_21=raw_rev_21,
                run_scout_override=run_scout_override,
                rot_tta_override=rot_tta_override,
                polarity_rescue_override=polarity_rescue_override,
                polarity_rescue_mask=polarity_rescue_mask,
            )

        if self.rev_flip_x:
            raise NotImplementedError("q4_weave_align=True requires canonical rev_flip_x=False")

        est = estimate_weave_moments_fft(
            x_fwd_21,
            ok=ok_oriented,
            voxel_um=self.voxel_um,
            conf_thr=self.q4_conf_thr,
            align_recto_90=self.q4_align_recto_90,
            min_angle_deg=self.q4_min_angle_deg,
        )
        theta = est.theta_rad
        rot_active = theta.abs() > 1.0e-5
        n_rot = int(rot_active.sum().item())
        self.speed_stats["q4_sheets_total"] += int(k_sh)
        self.speed_stats["q4_sheets_rotated"] += n_rot

        if n_rot == 0:
            return self._score_oriented_stacks_native(
                x_fwd_21,
                x_rev_21,
                sign,
                run_af=run_af,
                ok_oriented=ok_oriented,
                raw_fwd_21=raw_fwd_21,
                raw_rev_21=raw_rev_21,
                run_scout_override=run_scout_override,
                rot_tta_override=rot_tta_override,
                polarity_rescue_override=polarity_rescue_override,
                polarity_rescue_mask=polarity_rescue_mask,
            )

        idx_rot = torch.nonzero(rot_active, as_tuple=False).reshape(-1)
        idx_noop = torch.nonzero(~rot_active, as_tuple=False).reshape(-1)
        p = int(self.q4_pad_px)
        imode = self.q4_interp_mode
        th_r = theta[idx_rot]

        xf_r = rotate_stack_inplane(
            x_fwd_21[idx_rot], th_r, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border",
            interp_mode=imode, zero_outside_ok=False,
        )
        xr_r = rotate_stack_inplane(
            x_rev_21[idx_rot], th_r, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border",
            interp_mode=imode, zero_outside_ok=False,
        )
        rf_r = (
            rotate_stack_inplane(
                raw_fwd_21[idx_rot], th_r, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border",
                interp_mode=imode, zero_outside_ok=False,
            )
            if raw_fwd_21 is not None
            else None
        )
        rr_r = (
            rotate_stack_inplane(
                raw_rev_21[idx_rot], th_r, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border",
                interp_mode=imode, zero_outside_ok=False,
            )
            if raw_rev_21 is not None
            else None
        )
        ok_r = rotate_mask_inplane(ok_oriented[idx_rot], th_r, pad_px=p) if ok_oriented is not None else None
        pos_sign = torch.ones_like(sign[idx_rot])
        inner = self._score_oriented_stacks_native(
            xf_r,
            xr_r,
            pos_sign,
            run_af=run_af,
            ok_oriented=ok_r,
            raw_fwd_21=rf_r,
            raw_rev_21=rr_r,
            run_scout_override=run_scout_override,
            rot_tta_override=rot_tta_override,
            polarity_rescue_override=polarity_rescue_override,
            polarity_rescue_mask=(polarity_rescue_mask[idx_rot] if polarity_rescue_mask is not None else None),
        )

        eps = 1.0e-4
        sign_r = sign[idx_rot]
        # `_score_oriented_stacks_native` ran with `pos_sign = +1`; if polarity rescue flipped a sheet,
        # it applied `F_x` on swap and `F_x` again on un-flip (`F_x^2 = I`), so `inner` stays in the
        # exact `R(th_r)` frame of `x_fwd_21` (which is mirrored iff original `sign_r < 0`, NOT `eff_r < 0`).
        neg_r = sign_r < 0.0
        eff_inner = inner.get("eff_sign")
        eff_r = (sign_r * eff_inner) if eff_inner is not None else sign_r

        def _unrot_prob(t2: torch.Tensor | None) -> torch.Tensor | None:
            if t2 is None:
                return None
            u = unrotate_map_inplane(
                t2.permute(1, 0, 2, 3), th_r, out_hw=(h0, w0), padding_mode="border", interp_mode=imode
            ).permute(1, 0, 2, 3)
            u = u.clamp(eps, 1.0 - eps)
            return torch.where(neg_r[None, :, None, None], u.flip(-1), u)

        def _unrot_dz(dz_t: torch.Tensor | None) -> torch.Tensor | None:
            if dz_t is None:
                return None
            u = unrotate_map_inplane(
                dz_t, th_r, out_hw=(h0, w0), padding_mode="border", interp_mode=imode
            )
            return torch.where(neg_r[:, None, None], u.flip(-1), u)

        def _unrot_3d(v3: torch.Tensor | None) -> torch.Tensor | None:
            if v3 is None:
                return None
            u = unrotate_map_inplane(
                v3, th_r, out_hw=(h0, w0), padding_mode="border", interp_mode=imode
            ).clamp(0.0, 1.0)
            return torch.where(neg_r[:, None, None, None], u.flip(-1), u)

        rot_unrot: dict[str, torch.Tensor | None] = {
            k: _unrot_prob(inner.get(k)) for k in ("p_all", "p_koine", "p_nestor", "p_resunet", "p_swin", "p_wit")
        }
        for k in ("dz_fwd", "dz_scout"):
            rot_unrot[k] = _unrot_dz(inner.get(k))
        rot_unrot["p_ink_3d"] = _unrot_3d(inner.get("p_ink_3d"))
        rot_unrot["eff_sign"] = eff_r
        rot_unrot["pol_flipped"] = inner.get("pol_flipped")

        if len(idx_noop) == 0:
            return rot_unrot

        noop_out = self._score_oriented_stacks_native(
            x_fwd_21[idx_noop],
            x_rev_21[idx_noop],
            sign[idx_noop],
            run_af=run_af,
            ok_oriented=(ok_oriented[idx_noop] if ok_oriented is not None else None),
            raw_fwd_21=(raw_fwd_21[idx_noop] if raw_fwd_21 is not None else None),
            raw_rev_21=(raw_rev_21[idx_noop] if raw_rev_21 is not None else None),
            run_scout_override=run_scout_override,
            rot_tta_override=rot_tta_override,
            polarity_rescue_override=polarity_rescue_override,
            polarity_rescue_mask=(polarity_rescue_mask[idx_noop] if polarity_rescue_mask is not None else None),
        )

        merged: dict[str, torch.Tensor | None] = {}
        dev = x_fwd_21.device
        for k in ("p_all", "p_koine", "p_nestor", "p_resunet", "p_swin", "p_wit"):
            rn, rr = noop_out.get(k), rot_unrot.get(k)
            if rn is None or rr is None:
                merged[k] = None
            else:
                buf = torch.empty((2, k_sh, h0, w0), device=dev, dtype=rn.dtype)
                buf[:, idx_noop] = rn
                buf[:, idx_rot] = rr
                merged[k] = buf
        for k in ("dz_fwd", "dz_scout"):
            rn, rr = noop_out.get(k), rot_unrot.get(k)
            if rn is None or rr is None:
                merged[k] = None
            else:
                buf = torch.empty((k_sh, h0, w0), device=dev, dtype=rn.dtype)
                buf[idx_noop] = rn
                buf[idx_rot] = rr
                merged[k] = buf
        p3n, p3r = noop_out.get("p_ink_3d"), rot_unrot.get("p_ink_3d")
        if p3n is None or p3r is None:
            merged["p_ink_3d"] = None
        else:
            p3buf = torch.empty((k_sh, p3n.shape[1], h0, w0), device=dev, dtype=p3n.dtype)
            p3buf[idx_noop] = p3n
            p3buf[idx_rot] = p3r
            merged["p_ink_3d"] = p3buf
        es_n, es_r = noop_out.get("eff_sign"), rot_unrot.get("eff_sign")
        if es_n is None or es_r is None:
            merged["eff_sign"] = None
        else:
            ebuf = torch.empty((k_sh,), device=dev, dtype=es_n.dtype)
            ebuf[idx_noop] = es_n
            ebuf[idx_rot] = es_r
            merged["eff_sign"] = ebuf
        fn, fr = noop_out.get("pol_flipped"), rot_unrot.get("pol_flipped")
        if fn is None and fr is None:
            merged["pol_flipped"] = None
        else:
            fbuf = torch.zeros((k_sh,), device=dev, dtype=torch.bool)
            if fn is not None:
                fbuf[idx_noop] = fn
            if fr is not None:
                fbuf[idx_rot] = fr
            merged["pol_flipped"] = fbuf if bool(fbuf.any().item()) else None
        return merged

    @torch.inference_mode()
    def _score_oriented_stacks_native(
        self,
        x_fwd_21: torch.Tensor,
        x_rev_21: torch.Tensor,
        sign: torch.Tensor,
        *,
        run_af: bool,
        ok_oriented: torch.Tensor | None = None,
        raw_fwd_21: torch.Tensor | None = None,
        raw_rev_21: torch.Tensor | None = None,
        run_scout_override: bool | None = None,
        rot_tta_override: int | None = None,
        polarity_rescue_override: bool | None = None,
        polarity_rescue_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Score ALL backbones symmetrically on `fwd` & `rev` stacks, un-flipping `eff_sign < 0` back to chart frame."""
        k_sh, _, _, h_sz, w_sz = x_fwd_21.shape
        dev = x_fwd_21.device
        use_bf16 = dev.type == "cuda"
        eps = 1.0e-4
        use_scout = bool(self.focal_scout_offsets) if run_scout_override is None else bool(run_scout_override and self.focal_scout_offsets)
        if polarity_rescue_mask is not None:
            polarity_rescue_mask = polarity_rescue_mask.to(device=dev, dtype=torch.bool).reshape(-1)
            if len(polarity_rescue_mask) != k_sh:
                raise ValueError(
                    f"polarity_rescue_mask length ({len(polarity_rescue_mask)}) != num sheets ({k_sh})"
                )
        has_read_af = run_af and (self.focus is not None)
        has_write_af = run_af and (self.write_focus is not None)
        has_any_af = has_read_af or has_write_af
        df_indices = [i for i, e in enumerate(self.backbones) if bool(getattr(e.model, "depth_field", False))]
        w_df_tot = sum(self.backbones[i].weight for i in df_indices)
        use_df_wb = self.use_depth_field_writeback and len(df_indices) > 0 and w_df_tot > 0.0
        want_d3d = (self.direct3d_mode != "off") and len(df_indices) > 0 and w_df_tot > 0.0
        has_pol_provider = has_any_af or use_df_wb
        global_pol_rescue = (
            bool(polarity_rescue_override) if polarity_rescue_override is not None else self.af_polarity_rescue
        ) and has_pol_provider
        mask_pol_active = (
            polarity_rescue_mask is not None
            and has_pol_provider
            and bool(polarity_rescue_mask.any().item())
        )
        any_pol_rescue = global_pol_rescue or mask_pol_active
        eff_sign = sign.clone()
        flipped_mask = torch.zeros((k_sh,), device=dev, dtype=torch.bool) if any_pol_rescue else None

        p_all = torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32)
        p_koine = torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32)
        p_nestor = torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32)
        p_wit = torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32)
        dz_fwd_all = (
            torch.zeros((k_sh, h_sz, w_sz), device=dev, dtype=torch.float32) if (has_any_af or use_df_wb) else None
        )
        dz_rev_all = (
            torch.zeros((k_sh, h_sz, w_sz), device=dev, dtype=torch.float32) if (has_any_af or use_df_wb) else None
        )
        dz_scout_all = torch.zeros((k_sh, h_sz, w_sz), device=dev, dtype=torch.float32) if use_scout else None
        p_ink_3d_all = torch.zeros((k_sh, 16, h_sz, w_sz), device=dev, dtype=torch.float32) if want_d3d else None
        pol_all = torch.zeros((2, k_sh), device=dev, dtype=torch.float32) if (has_any_af or use_df_wb) else None

        w_tot = sum(e.weight for e in self.backbones)
        w_koine = sum(e.weight for e in self.backbones if e.family == "koine")
        w_resunet = sum(e.weight for e in self.backbones if e.family == "resunet3d")
        raw_rescue_enabled = self.raw_rescue_alpha > 0.0 and w_resunet > 0.0
        w_main = w_tot - w_resunet if raw_rescue_enabled else w_tot
        if w_main <= 0.0:
            w_main = w_tot
        third_fams: tuple[str, ...] = ("swin3d", "convnext", "vit")
        if self.chiral_agree_mode in ("pure_kn", "soft_kn", "soft_3fam", "soft_4fam", "quorum_2of3_knr", "strict_knr"):
            nonkoine_fams: tuple[str, ...] = ("nestor",)
        elif self.chiral_agree_mode == "strong3":
            nonkoine_fams = ("nestor", "swin3d")
        else:
            nonkoine_fams = ("nestor", "swin3d", "resunet3d", "convnext", "vit")
        if raw_rescue_enabled:
            nonkoine_fams = tuple(f for f in nonkoine_fams if f != "resunet3d")
        w_nestor = sum(e.weight for e in self.backbones if e.family in nonkoine_fams)
        p_resunet = (
            torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32)
            if w_resunet > 0.0
            else None
        )
        _want_swin = self.chiral_agree_mode in ("soft_3fam", "soft_4fam")
        w_swin = sum(e.weight for e in self.backbones if e.family in third_fams) if _want_swin else 0.0
        p_swin = (
            torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32)
            if (_want_swin and w_swin > 0.0)
            else None
        )
        if self.chiral_agree_mode in ("pure_kn", "soft_kn") and (w_koine <= 0.0 or w_nestor <= 0.0):
            raise ValueError(
                f"chiral_agree_mode={self.chiral_agree_mode!r} requires at least one 'koine' and one 'nestor' backbone "
                f"(got w_koine={w_koine:.3f}, w_nestor={w_nestor:.3f})"
            )
        if self.use_witness_claims:
            wit_entries = [
                i for i, e in enumerate(self.backbones) if e.use_witness and hasattr(e.model, "forward_with_witness")
            ]
            if not wit_entries:
                wit_entries = [
                    i for i, e in enumerate(self.backbones) if hasattr(e.model, "forward_with_witness")
                ][:2]
            wit_set = set(wit_entries)
            wit_cnt = len(wit_set)
        else:
            wit_set = set()
            wit_cnt = 0

        def _combine_term(
            p_cal: torch.Tensor, wt: float, denom: float, *, prob_floor: float = eps
        ) -> torch.Tensor:
            rel_w = wt / max(denom, 1.0e-8)
            pc = p_cal.clamp(max(eps, float(prob_floor)), 1.0 - eps)
            if self.fusion in ("geom", "hybrid"):
                return torch.log(pc) * rel_w
            if self.fusion == "logit":
                return torch.logit(pc) * rel_w
            return pc * rel_w

        def _finalize(acc: torch.Tensor, acc_ar: torch.Tensor | None = None) -> torch.Tensor:
            if self.fusion == "geom":
                return torch.exp(acc).clamp(eps, 1.0 - eps)
            if self.fusion == "hybrid":
                g = torch.exp(acc).clamp(eps, 1.0 - eps)
                assert acc_ar is not None
                return (0.55 * g + 0.45 * acc_ar).clamp(eps, 1.0 - eps)
            if self.fusion == "logit":
                return torch.sigmoid(acc).clamp(eps, 1.0 - eps)
            return acc.clamp(eps, 1.0 - eps)

        base_rot_tta = self.rot_tta if rot_tta_override is None else int(rot_tta_override)
        max_entry_rot = max(
            (int(e.rot_tta_override) for e in self.backbones if e.rot_tta_override is not None),
            default=base_rot_tta,
        )
        eff_rot_tta = max(base_rot_tta, max_entry_rot) if rot_tta_override is None else base_rot_tta
        rot_ks: tuple[int, ...] = (0,) if eff_rot_tta == 1 else ((0, 2) if eff_rot_tta == 2 else (0, 1, 2, 3))
        n_views = len(rot_ks)
        use_blank_skip = (self.scout_blank_skip_thr > 0.0) and (n_views > 1)
        if use_blank_skip and any(
            (base_rot_tta if e.rot_tta_override is None else min(eff_rot_tta, int(e.rot_tta_override))) < eff_rot_tta
            for e in self.backbones
        ):
            raise ValueError("Per-backbone rot_tta_override != effective rot_tta cannot be combined with scout_blank_skip_thr > 0")
        use_raw_chiral = self.recal_mode == "raw_chiral_pw"
        decouple_pw_chiral = self.recal_mode == "softplus32_zero"
        main_prob_floor = max(eps, float(self.geom_prob_floor))

        for st in range(0, k_sh, self.sheet_batch_size):
            ed = min(st + self.sheet_batch_size, k_sh)
            b_sz = ed - st
            fwd_b = x_fwd_21[st:ed]
            rev_b = x_rev_21[st:ed]
            raw_fwd_b = raw_fwd_21[st:ed] if raw_fwd_21 is not None else None
            raw_rev_b = raw_rev_21[st:ed] if raw_rev_21 is not None else None
            ok_b = ok_oriented[st:ed] if ok_oriented is not None else None
            pair_21 = torch.cat((fwd_b, rev_b), dim=0)  # (2B, 1, D, W, W)
            raw_pair_21 = (
                torch.cat((raw_fwd_b, raw_rev_b), dim=0)
                if (raw_fwd_b is not None and raw_rev_b is not None)
                else None
            )

            batch_pol_mask = (
                polarity_rescue_mask[st:ed]
                if (mask_pol_active and polarity_rescue_mask is not None)
                else None
            )
            batch_pol_active = global_pol_rescue or (
                batch_pol_mask is not None and bool(batch_pol_mask.any().item())
            )

            # Single k_rot=0 AutoFocus3D pass reused across polarity rescue, focal_scout, AND k_rot=0 refocusing.
            # When decoupled `self.write_focus` is present:
            #   - `self.write_focus` drives polarity rescue AND writeback `dz_fwd` (reused at k_rot=0!).
            #   - `self.focus` drives reader `refocus_17` stacks & `focal_scout` base offset (zero reader drift!).
            pre_af0: tuple[torch.Tensor, torch.Tensor] | None = None
            pre_wf0: tuple[torch.Tensor, torch.Tensor] | None = None
            pre_df0: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None

            def _slice_17_to_16(x17: torch.Tensor, slice_mode: str) -> torch.Tensor:
                if slice_mode == "interp_minus05":
                    return (0.5 * (x17[:, :, :16] + x17[:, :, 1:17])).contiguous()
                return x17[:, :, :16].contiguous()

            def _build_entry_input(
                entry: BackboneEntry,
                s_inp_21: torch.Tensor,
                s_raw_21: torch.Tensor | None,
                s_total_dz: torch.Tensor | None,
                s_cache: dict[tuple[str, int, float, str, bool], torch.Tensor],
            ) -> torch.Tensor:
                is_df_e = bool(getattr(entry.model, "depth_field", False))
                e_slice_mode = (
                    str(getattr(entry.model, "slice_mode", "first16")) if entry.family == "resunet3d" else "full17"
                )
                d_off_key = round(float(entry.depth_offset), 4)
                raw_depth = (
                    16
                    if (entry.family == "resunet3d" and entry.input_norm in ("raw_ct200", "dual_mad_raw200"))
                    else 17
                )
                # DepthField models take strictly UNWARPED zero-centered slabs (no external AF blur / read_depth_shift)
                use_dz = None if is_df_e else s_total_dz
                inc_rds = not is_df_e
                cache_key = (entry.input_norm, raw_depth, d_off_key, e_slice_mode, is_df_e)
                x_cached = s_cache.get(cache_key)
                if x_cached is not None:
                    return x_cached
                if entry.input_norm == "raw_ct200":
                    if s_raw_21 is None:
                        raise RuntimeError(
                            f"Backbone {entry.name!r} requires input_norm='raw_ct200', "
                            "but raw inpainted stacks were not supplied to _score_oriented_stacks."
                        )
                    if raw_depth == 16:
                        r17 = self._resample_stack_17(
                            s_raw_21,
                            total_dz=use_dz,
                            depth_offset=entry.depth_offset,
                            include_read_depth_shift=inc_rds,
                        )
                        x_res = _slice_17_to_16(r17.float().clamp(0.0, 200.0).div(255.0), e_slice_mode)
                    else:
                        raw_ch_21 = s_raw_21.float().clamp(0.0, 200.0).div(255.0)
                        x_res = self._resample_stack_17(
                            raw_ch_21,
                            total_dz=use_dz,
                            depth_offset=entry.depth_offset,
                            include_read_depth_shift=inc_rds,
                        )
                        if self.z_interp_mode == "catmull_rom":
                            x_res = x_res.clamp(0.0, 200.0 / 255.0)
                        x_res = x_res.contiguous()
                elif entry.input_norm == "dual_mad_raw200":
                    if s_raw_21 is None:
                        raise RuntimeError(
                            f"Backbone {entry.name!r} requires input_norm='dual_mad_raw200', "
                            "but raw inpainted stacks were not supplied to _score_oriented_stacks."
                        )
                    mad_key = ("fast_mad", 17, d_off_key, "full17", is_df_e)
                    x_mad = s_cache.get(mad_key)
                    if x_mad is None:
                        x_mad = self._resample_stack_17(
                            s_inp_21,
                            total_dz=use_dz,
                            depth_offset=entry.depth_offset,
                            include_read_depth_shift=inc_rds,
                        )
                        s_cache[mad_key] = x_mad
                    raw_ch1_21 = s_raw_21.float().clamp(0.0, 200.0).div(255.0)
                    x_raw_ch1 = self._resample_stack_17(
                        raw_ch1_21,
                        total_dz=use_dz,
                        depth_offset=entry.depth_offset,
                        include_read_depth_shift=inc_rds,
                    )
                    if self.z_interp_mode == "catmull_rom":
                        x_raw_ch1 = x_raw_ch1.clamp(0.0, 200.0 / 255.0)
                    x_dual_17 = torch.cat((x_mad.float(), x_raw_ch1.float()), dim=1)
                    x_res = _slice_17_to_16(x_dual_17, e_slice_mode) if raw_depth == 16 else x_dual_17.contiguous()
                else:
                    x_res = self._resample_stack_17(
                        s_inp_21,
                        total_dz=use_dz,
                        depth_offset=entry.depth_offset,
                        include_read_depth_shift=inc_rds,
                    )
                s_cache[cache_key] = x_res
                return x_res

            def _run_depth_field_mb(
                mdl_df: nn.Module,
                x_in: torch.Tensor,
                ok_in: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
                mb = int(self.resunet3d_batch_size)
                if len(x_in) <= mb:
                    od = (
                        mdl_df.forward_depth_field(x_in, ok_mask=ok_in)
                        if ok_in is not None
                        else mdl_df.forward_depth_field(x_in)
                    )
                    i3d = od["ink_logits_3d"].squeeze(1).float() if want_d3d else None
                    return (
                        od["ink_logit_2d"].squeeze(1).float(),
                        od["dz_recto"].squeeze(1).float(),
                        od["pol_logit"].squeeze(1).float(),
                        i3d,
                    )
                l_ink, l_dz, l_pol, l_i3d = [], [], [], []
                for j0 in range(0, len(x_in), mb):
                    od = (
                        mdl_df.forward_depth_field(x_in[j0 : j0 + mb], ok_mask=ok_in[j0 : j0 + mb])
                        if ok_in is not None
                        else mdl_df.forward_depth_field(x_in[j0 : j0 + mb])
                    )
                    l_ink.append(od["ink_logit_2d"].squeeze(1).float())
                    l_dz.append(od["dz_recto"].squeeze(1).float())
                    l_pol.append(od["pol_logit"].squeeze(1).float())
                    if want_d3d:
                        l_i3d.append(od["ink_logits_3d"].squeeze(1).float())
                return (
                    torch.cat(l_ink, dim=0),
                    torch.cat(l_dz, dim=0),
                    torch.cat(l_pol, dim=0),
                    torch.cat(l_i3d, dim=0) if want_d3d else None,
                )

            def _apply_pol_swap(
                pol_pair: torch.Tensor,
                dz_pair: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                nonlocal fwd_b, rev_b, pair_21, raw_fwd_b, raw_rev_b, raw_pair_21, ok_b
                thr = float(self.af_polarity_thresh)
                pol_0 = pol_pair.view(2, b_sz)
                inv_b = (pol_0[0] < -thr) & (pol_0[1] > thr)
                if not global_pol_rescue:
                    assert batch_pol_mask is not None
                    inv_b = inv_b & batch_pol_mask
                if inv_b.any():
                    assert flipped_mask is not None
                    flipped_mask[st:ed] = inv_b
                    eff_sign[st:ed] = torch.where(inv_b, -eff_sign[st:ed], eff_sign[st:ed])
                    # Swap fwd <-> rev before focal_scout/readers.  In the explicit
                    # rev_flip_x frame, rev is already right-handed in the negated frame,
                    # so swapping must not apply a second horizontal mirror.
                    m5 = inv_b[:, None, None, None, None]
                    if self.rev_flip_x:
                        fwd_sw = torch.where(m5, rev_b, fwd_b)
                        rev_sw = torch.where(m5, fwd_b, rev_b)
                    else:
                        fwd_sw = torch.where(m5, rev_b.flip(-1), fwd_b)
                        rev_sw = torch.where(m5, fwd_b.flip(-1), rev_b)
                    fwd_b, rev_b = fwd_sw, rev_sw
                    pair_21 = torch.cat((fwd_b, rev_b), dim=0)
                    if raw_fwd_b is not None and raw_rev_b is not None:
                        if self.rev_flip_x:
                            rf_sw = torch.where(m5, raw_rev_b, raw_fwd_b)
                            rr_sw = torch.where(m5, raw_fwd_b, raw_rev_b)
                        else:
                            rf_sw = torch.where(m5, raw_rev_b.flip(-1), raw_fwd_b)
                            rr_sw = torch.where(m5, raw_fwd_b.flip(-1), raw_rev_b)
                        raw_fwd_b, raw_rev_b = rf_sw, rr_sw
                        raw_pair_21 = torch.cat((raw_fwd_b, raw_rev_b), dim=0)
                    m4_dz = inv_b[:, None, None, None]
                    dz_f0, dz_r0 = dz_pair[:b_sz], dz_pair[b_sz:]
                    if self.rev_flip_x:
                        dz_pair = torch.cat(
                            (torch.where(m4_dz, dz_r0, dz_f0), torch.where(m4_dz, dz_f0, dz_r0)), dim=0
                        )
                    else:
                        dz_pair = torch.cat(
                            (torch.where(m4_dz, dz_r0.flip(-1), dz_f0), torch.where(m4_dz, dz_f0.flip(-1), dz_r0)),
                            dim=0,
                        )
                    pol_pair = torch.cat(
                        (torch.where(inv_b, pol_0[1], pol_0[0]), torch.where(inv_b, pol_0[0], pol_0[1])),
                        dim=0,
                    )
                    if ok_b is not None:
                        # Under both sign>=0 and sign<0, ok_rev == ok_fwd.flip(-1), so swapping
                        # fwd <-> rev always flips ok_b horizontally for inverted sheets.
                        ok_b = torch.where(inv_b[:, None, None], ok_b.flip(-1), ok_b)
                return dz_pair, pol_pair

            need_write_af_val = abs(self.af_write_scale) >= 1.0e-6
            if has_write_af and (need_write_af_val or batch_pol_active):
                wf_dz0_pair, wf_pol0_pair = self._predict_af_offset(
                    pair_21, raw_stack=raw_pair_21, focus_mod=self.write_focus
                )
                if batch_pol_active:
                    wf_dz0_pair, wf_pol0_pair = _apply_pol_swap(wf_pol0_pair, wf_dz0_pair)
                pre_wf0 = (wf_dz0_pair, wf_pol0_pair)
                if has_read_af and use_scout:
                    pre_af0 = self._predict_af_offset(pair_21, raw_stack=raw_pair_21, focus_mod=self.focus)
            elif use_df_wb and batch_pol_active:
                df_idx0 = df_indices[0]
                df_entry0 = self.backbones[df_idx0]
                df_x0 = _build_entry_input(df_entry0, pair_21, raw_pair_21, None, {})
                df_ok0: torch.Tensor | None = None
                if self.masked_group_norm and ok_b is not None:
                    ok_rev_0 = ok_b.flip(-1) if self.rev_flip_x else ok_b
                    df_ok0 = torch.cat((ok_b, ok_rev_0), dim=0)
                amp_dt_df = default_cuda_amp_dtype(dev) if use_bf16 else torch.float32
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dt_df, enabled=use_bf16):
                    df_ink0, df_dz0, df_pol0, df_i3d0 = _run_depth_field_mb(df_entry0.model, df_x0, ok_in=df_ok0)
                if ok_b is not None:
                    ok_rev_b = ok_b.flip(-1) if self.rev_flip_x else ok_b
                    ok_pair_f = torch.cat((ok_b, ok_rev_b), dim=0).float()
                    pol_scalar0 = (df_pol0 * ok_pair_f).sum(dim=(-2, -1)) / ok_pair_f.sum(dim=(-2, -1)).clamp_min(1.0)
                else:
                    pol_scalar0 = df_pol0.mean(dim=(-2, -1))
                n_flipped_before = int(flipped_mask[st:ed].sum().item()) if flipped_mask is not None else 0
                _apply_pol_swap(pol_scalar0, df_dz0.unsqueeze(1))
                n_flipped_after = int(flipped_mask[st:ed].sum().item()) if flipped_mask is not None else 0
                if n_flipped_after == n_flipped_before:
                    pre_df0 = (df_idx0, df_ink0, df_dz0, df_pol0, df_i3d0)
                if has_read_af and use_scout:
                    pre_af0 = self._predict_af_offset(pair_21, raw_stack=raw_pair_21, focus_mod=self.focus)
            elif has_read_af and (use_scout or batch_pol_active):
                dz_af0_pair, pol_af0_pair = self._predict_af_offset(
                    pair_21, raw_stack=raw_pair_21, focus_mod=self.focus
                )
                if batch_pol_active:
                    dz_af0_pair, pol_af0_pair = _apply_pol_swap(pol_af0_pair, dz_af0_pair)
                pre_af0 = (dz_af0_pair, pol_af0_pair)

            dz_scout_b: torch.Tensor | None = None
            scout_peak_b: torch.Tensor | None = None
            if use_scout:
                need_rev_scout = self.focal_scout_mode in ("primary_chiral", "dual_kn_chiral")
                dz_base_fwd = pre_af0[0][:b_sz] if pre_af0 is not None else None
                dz_base_rev = pre_af0[0][b_sz:] if (pre_af0 is not None and need_rev_scout) else None
                scout_out = self._compute_focal_scout_dz(
                    fwd_b,
                    x_rev_stack=(rev_b if need_rev_scout else None),
                    raw_fwd_stack=raw_fwd_b,
                    raw_rev_stack=(raw_rev_b if need_rev_scout else None),
                    dz_base_fwd=dz_base_fwd,
                    dz_base_rev=dz_base_rev,
                    ok_oriented=ok_b,
                    return_sheet_peak=(self.scout_prepass_skip_thr > 0.0),
                )
                if isinstance(scout_out, tuple):
                    dz_scout_b, scout_peak_b = scout_out
                else:
                    dz_scout_b = scout_out
                assert dz_scout_all is not None
                dz_scout_all[st:ed] = dz_scout_b.squeeze(1)

            # Pre-pass scout blank-sheet gating: skip BOTH k_rot=0 and k_rot>0 (all 20 backbone forwards!)
            # for sheets whose fwd & rev scout peak across all focus depths is strictly below threshold.
            self.speed_stats["sheets_scored_total"] += int(b_sz)
            dst_idx: torch.Tensor | None = None
            if self.scout_prepass_skip_thr > 0.0 and scout_peak_b is not None:
                p_all[:, st:ed].fill_(eps)
                p_koine[:, st:ed].fill_(eps)
                p_nestor[:, st:ed].fill_(eps)
                if p_resunet is not None:
                    p_resunet[:, st:ed].fill_(eps)
                if p_swin is not None:
                    p_swin[:, st:ed].fill_(eps)
                p_wit[:, st:ed].fill_(eps)
                keep_pre = torch.nonzero(scout_peak_b >= self.scout_prepass_skip_thr, as_tuple=False).reshape(-1)
                self.speed_stats["sheets_prepass_skipped"] += int(b_sz - len(keep_pre))
                if len(keep_pre) == 0:
                    continue
                if len(keep_pre) < b_sz:
                    dst_idx = st + keep_pre
                    pair_keep = torch.cat((keep_pre, keep_pre + b_sz), dim=0)
                    fwd_b = fwd_b[keep_pre]
                    rev_b = rev_b[keep_pre]
                    pair_21 = torch.cat((fwd_b, rev_b), dim=0)
                    if raw_fwd_b is not None and raw_rev_b is not None:
                        raw_fwd_b = raw_fwd_b[keep_pre]
                        raw_rev_b = raw_rev_b[keep_pre]
                        raw_pair_21 = torch.cat((raw_fwd_b, raw_rev_b), dim=0)
                    if pre_af0 is not None:
                        pre_af0 = (pre_af0[0][pair_keep], pre_af0[1][pair_keep])
                    if pre_wf0 is not None:
                        pre_wf0 = (pre_wf0[0][pair_keep], pre_wf0[1][pair_keep])
                    if pre_df0 is not None:
                        pre_df0 = (
                            pre_df0[0],
                            pre_df0[1][pair_keep],
                            pre_df0[2][pair_keep],
                            pre_df0[3][pair_keep],
                            pre_df0[4][pair_keep] if pre_df0[4] is not None else None,
                        )
                    if dz_scout_b is not None:
                        dz_scout_b = dz_scout_b[keep_pre]
                    if ok_b is not None:
                        ok_b = ok_b[keep_pre]
                    b_sz = len(keep_pre)

            acc_all = torch.zeros((2 * b_sz, h_sz, w_sz), device=dev, dtype=torch.float32)
            acc_all_ar = torch.zeros_like(acc_all) if self.fusion == "hybrid" else None
            acc_k = torch.zeros_like(acc_all)
            acc_k_ar = torch.zeros_like(acc_all) if (self.fusion == "hybrid" and not use_raw_chiral) else None
            acc_n = torch.zeros_like(acc_all)
            acc_n_ar = torch.zeros_like(acc_all) if (self.fusion == "hybrid" and not use_raw_chiral) else None
            acc_r = torch.zeros_like(acc_all) if p_resunet is not None else None
            acc_r_ar = torch.zeros_like(acc_all) if (p_resunet is not None and self.fusion == "hybrid" and not use_raw_chiral) else None
            acc_s = torch.zeros_like(acc_all) if p_swin is not None else None
            acc_s_ar = torch.zeros_like(acc_all) if (p_swin is not None and self.fusion == "hybrid" and not use_raw_chiral) else None
            acc_w = torch.zeros_like(acc_all) if wit_cnt > 0 else None
            dz_acc = torch.zeros((b_sz, h_sz, w_sz), device=dev, dtype=torch.float32) if dz_fwd_all is not None else None
            dz_rev_acc = torch.zeros((b_sz, h_sz, w_sz), device=dev, dtype=torch.float32) if dz_rev_all is not None else None
            df_dz_acc = torch.zeros((b_sz, h_sz, w_sz), device=dev, dtype=torch.float32) if use_df_wb else None
            df_dz_rev_acc = torch.zeros((b_sz, h_sz, w_sz), device=dev, dtype=torch.float32) if use_df_wb else None
            df_ink3d_acc = torch.zeros((b_sz, 16, h_sz, w_sz), device=dev, dtype=torch.float32) if want_d3d else None
            pol_acc = torch.zeros((2, b_sz), device=dev, dtype=torch.float32) if pol_all is not None else None

            view_counts = torch.zeros((b_sz,), device=dev, dtype=torch.float32)
            act_idx: torch.Tensor | None = None

            for k_rot in rot_ks:
                if k_rot != 0 and use_blank_skip:
                    assert act_idx is not None
                    if len(act_idx) == 0:
                        break
                    pair_idx = torch.cat((act_idx, act_idx + b_sz), dim=0)
                    sub_pair = pair_21[pair_idx]
                    sub_raw_pair = raw_pair_21[pair_idx] if raw_pair_21 is not None else None
                    sub_b = len(act_idx)
                    sub_scout = dz_scout_b[act_idx] if dz_scout_b is not None else None
                else:
                    pair_idx = None
                    sub_pair = pair_21
                    sub_raw_pair = raw_pair_21
                    sub_b = b_sz
                    sub_scout = dz_scout_b

                if k_rot == 0:
                    inp_21 = sub_pair
                    raw_inp_21 = sub_raw_pair
                elif k_rot == 2:
                    # Exact 180-deg rotation in-plane (dims -2, -1); preserves Z chirality (dim -3)!
                    inp_21 = torch.flip(sub_pair, (-2, -1))
                    raw_inp_21 = torch.flip(sub_raw_pair, (-2, -1)) if sub_raw_pair is not None else None
                else:
                    inp_21 = torch.rot90(sub_pair, k_rot, dims=(-2, -1)).contiguous()
                    raw_inp_21 = (
                        torch.rot90(sub_raw_pair, k_rot, dims=(-2, -1)).contiguous()
                        if sub_raw_pair is not None
                        else None
                    )
                ok_in: torch.Tensor | None = None
                if self.masked_group_norm and ok_b is not None:
                    ok_f_sub = ok_b if pair_idx is None else ok_b[act_idx]
                    ok_r_sub = ok_f_sub.flip(-1) if self.rev_flip_x else ok_f_sub
                    ok_pair = torch.cat((ok_f_sub, ok_r_sub), dim=0)
                    if ok_pair.shape[0] != inp_21.shape[0]:
                        raise RuntimeError(
                            f"MaskedGroupNorm ok_mask batch mismatch: ok_pair={tuple(ok_pair.shape)} vs inp_21={tuple(inp_21.shape)}"
                        )
                    if k_rot == 0:
                        ok_in = ok_pair
                    elif k_rot == 2:
                        ok_in = torch.flip(ok_pair, (-2, -1))
                    else:
                        ok_in = torch.rot90(ok_pair, k_rot, dims=(-2, -1)).contiguous()
                dz_extra_k: torch.Tensor | None = None
                if sub_scout is not None:
                    if k_rot == 0:
                        dz_s_rot = sub_scout
                    elif k_rot == 2:
                        dz_s_rot = torch.flip(sub_scout, (-2, -1))
                    else:
                        dz_s_rot = torch.rot90(sub_scout, k_rot, dims=(-2, -1)).contiguous()
                    # Scout is stored in fwd's X frame.  Under rev_flip_x the rev stack
                    # is mirrored, so its physical offset must be mirrored before rotation.
                    if self.rev_flip_x:
                        sub_scout_rev = -sub_scout.flip(-1)
                        if k_rot == 0:
                            dz_s_rev = sub_scout_rev
                        elif k_rot == 2:
                            dz_s_rev = torch.flip(sub_scout_rev, (-2, -1))
                        else:
                            dz_s_rev = torch.rot90(sub_scout_rev, k_rot, dims=(-2, -1)).contiguous()
                    else:
                        dz_s_rev = -dz_s_rot
                    dz_extra_k = torch.cat((dz_s_rot, dz_s_rev), dim=0)
                foc_17, dz_read_b, pol_read_b = self._refocus_21_to_17(
                    inp_21,
                    run_af=has_read_af,
                    dz_extra=dz_extra_k,
                    precomputed_af=(pre_af0 if (k_rot == 0 and pair_idx is None) else None),
                    raw_stack=raw_inp_21,
                )
                total_dz_k: torch.Tensor | None = None
                if dz_read_b is not None:
                    total_dz_k = dz_read_b.unsqueeze(1) + dz_extra_k.float() if dz_extra_k is not None else dz_read_b.unsqueeze(1)
                elif dz_extra_k is not None:
                    total_dz_k = dz_extra_k.float()
                stack_cache: dict[tuple[str, int, float, str, bool], torch.Tensor] = {
                    ("fast_mad", 17, 0.0, "full17", False): foc_17
                }

                if has_write_af and need_write_af_val:
                    if k_rot == 0 and pair_idx is None and pre_wf0 is not None:
                        dz_b, pol_b = pre_wf0[0].squeeze(1), pre_wf0[1]
                    else:
                        wf_dz_k, pol_b = self._predict_af_offset(
                            inp_21, raw_stack=raw_inp_21, focus_mod=self.write_focus
                        )
                        dz_b = wf_dz_k.squeeze(1)
                else:
                    dz_b, pol_b = dz_read_b, pol_read_b

                v_scale = 1.0 if use_blank_skip else (1.0 / float(n_views))
                if pair_idx is None:
                    view_counts += 1.0
                else:
                    assert act_idx is not None
                    view_counts[act_idx] += 1.0

                if dz_acc is not None and dz_b is not None:
                    dz_f = dz_b[:sub_b]
                    dz_r = dz_b[sub_b:]
                    if k_rot == 2:
                        dz_f = torch.flip(dz_f, (-2, -1))
                        dz_r = torch.flip(dz_r, (-2, -1))
                    elif k_rot != 0:
                        dz_f = torch.rot90(dz_f, -k_rot, dims=(-2, -1))
                        dz_r = torch.rot90(dz_r, -k_rot, dims=(-2, -1))
                    assert dz_rev_acc is not None
                    if pair_idx is None:
                        dz_acc += dz_f * v_scale
                        dz_rev_acc += dz_r * v_scale
                    else:
                        assert act_idx is not None
                        dz_acc[act_idx] += dz_f * v_scale
                        dz_rev_acc[act_idx] += dz_r * v_scale
                if pol_acc is not None and pol_b is not None:
                    pb2 = pol_b.view(2, sub_b)
                    if pair_idx is None:
                        pol_acc += pb2 * v_scale
                    else:
                        assert act_idx is not None
                        pol_acc[:, act_idx] += pb2 * v_scale

                amp_dt_bb = default_cuda_amp_dtype(dev) if use_bf16 else torch.float32
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dt_bb, enabled=use_bf16):
                    for idx_b, entry in enumerate(self.backbones):
                        e_rot = base_rot_tta if entry.rot_tta_override is None else min(eff_rot_tta, int(entry.rot_tta_override))
                        e_ks: tuple[int, ...] = (0,) if e_rot == 1 else ((0, 2) if e_rot == 2 else (0, 1, 2, 3))
                        if k_rot not in e_ks:
                            continue
                        e_scale = 1.0 if use_blank_skip else (1.0 / float(len(e_ks)))

                        x_in = _build_entry_input(entry, inp_21, raw_inp_21, total_dz_k, stack_cache)
                        is_df_e = bool(getattr(entry.model, "depth_field", False))

                        if is_df_e:
                            if k_rot == 0 and pair_idx is None and pre_df0 is not None and pre_df0[0] == idx_b:
                                raw_l, df_dz_k, df_pol_k, df_i3d_k = pre_df0[1], pre_df0[2], pre_df0[3], pre_df0[4]
                            else:
                                raw_l, df_dz_k, df_pol_k, df_i3d_k = _run_depth_field_mb(entry.model, x_in, ok_in=ok_in)
                            df_wt = (entry.weight / max(w_df_tot, 1.0e-8)) * e_scale
                            if want_d3d and df_ink3d_acc is not None and df_i3d_k is not None:
                                cal_3d_f = recalibrate_prob_with_mode(
                                    torch.sigmoid(df_i3d_k[:sub_b]),
                                    label_smoothing=entry.label_smoothing,
                                    mode=self.recal_mode,
                                    eps=eps,
                                )
                                if k_rot == 2:
                                    cal_3d_f = torch.flip(cal_3d_f, (-2, -1))
                                elif k_rot != 0:
                                    cal_3d_f = torch.rot90(cal_3d_f, -k_rot, dims=(-2, -1))
                                if pair_idx is None:
                                    df_ink3d_acc += cal_3d_f * df_wt
                                else:
                                    assert act_idx is not None
                                    df_ink3d_acc[act_idx] += cal_3d_f * df_wt
                            if use_df_wb and df_dz_acc is not None and df_dz_rev_acc is not None:
                                df_dz_c = df_dz_k.clamp(-self.max_af_dz, self.max_af_dz)
                                if self.af_dz_smooth_sigma > 0.1:
                                    df_dz_c = _gaussian_blur_2d_separable(
                                        df_dz_c.unsqueeze(1), self.af_dz_smooth_sigma
                                    ).squeeze(1)
                                df_f = df_dz_c[:sub_b]
                                df_r = df_dz_c[sub_b:]
                                if k_rot == 2:
                                    df_f = torch.flip(df_f, (-2, -1))
                                    df_r = torch.flip(df_r, (-2, -1))
                                elif k_rot != 0:
                                    df_f = torch.rot90(df_f, -k_rot, dims=(-2, -1))
                                    df_r = torch.rot90(df_r, -k_rot, dims=(-2, -1))
                                if pair_idx is None:
                                    df_dz_acc += df_f * df_wt
                                    df_dz_rev_acc += df_r * df_wt
                                else:
                                    assert act_idx is not None
                                    df_dz_acc[act_idx] += df_f * df_wt
                                    df_dz_rev_acc[act_idx] += df_r * df_wt
                                if pol_acc is not None and not has_any_af:
                                    pol_mean_2 = df_pol_k.mean(dim=(-2, -1)).view(2, sub_b)
                                    if pair_idx is None:
                                        pol_acc += pol_mean_2 * df_wt
                                    else:
                                        assert act_idx is not None
                                        pol_acc[:, act_idx] += pol_mean_2 * df_wt
                        elif idx_b in wit_set:
                            raw_l, cen_l = entry.model.forward_with_witness(x_in)
                            raw_l = raw_l.squeeze(1).float()
                            cen_p = recalibrate_prob_with_mode(
                                torch.sigmoid(cen_l.squeeze(1).float()),
                                label_smoothing=entry.label_smoothing,
                                mode=self.recal_mode,
                                eps=eps,
                            )
                            if k_rot == 2:
                                cen_p = torch.flip(cen_p, (-2, -1))
                            elif k_rot != 0:
                                cen_p = torch.rot90(cen_p, -k_rot, dims=(-2, -1))
                            assert acc_w is not None
                            dw = (torch.log(cen_p.clamp(eps, 1.0 - eps)) / wit_cnt) * e_scale
                            if pair_idx is None:
                                acc_w += dw
                            else:
                                acc_w[pair_idx] += dw
                        elif entry.family == "resunet3d" and len(x_in) > self.resunet3d_batch_size:
                            # GroupNorm is batch-size independent; micro-batch 3D ResUNet to cap VRAM <= ~10 GB!
                            mb = int(self.resunet3d_batch_size)
                            if ok_in is not None:
                                raw_l = torch.cat(
                                    [
                                        entry.model(x_in[j0 : j0 + mb], ok_mask=ok_in[j0 : j0 + mb]).squeeze(1).float()
                                        for j0 in range(0, len(x_in), mb)
                                    ],
                                    dim=0,
                                )
                            else:
                                raw_l = torch.cat(
                                    [entry.model(x_in[j0 : j0 + mb]).squeeze(1).float() for j0 in range(0, len(x_in), mb)],
                                    dim=0,
                                )
                        elif entry.family == "resunet3d" and ok_in is not None:
                            raw_l = entry.model(x_in, ok_mask=ok_in).squeeze(1).float()
                        elif entry.family == "swin3d" and getattr(self, "_cap_swin_mb", 0) > 0 and len(x_in) > int(self._cap_swin_mb):
                            # LayerNorm + windowed attention is batch-independent; micro-batch Swin3D on <=24 GB GPUs (e.g. L4).
                            mb_sw = int(self._cap_swin_mb)
                            raw_l = torch.cat(
                                [entry.model(x_in[j0 : j0 + mb_sw]).squeeze(1).float() for j0 in range(0, len(x_in), mb_sw)],
                                dim=0,
                            )
                        else:
                            raw_l = entry.model(x_in).squeeze(1).float()
                        raw_sig = torch.sigmoid(raw_l)
                        cal_p = recalibrate_prob_with_mode(
                            raw_sig,
                            label_smoothing=entry.label_smoothing,
                            mode=self.recal_mode,
                            eps=eps,
                        )
                        if k_rot == 2:
                            cal_p = torch.flip(cal_p, (-2, -1))
                        elif k_rot != 0:
                            cal_p = torch.rot90(cal_p, -k_rot, dims=(-2, -1))
                        # Raw-CT Paranke is a gated rescue expert.  Exclude it from the main
                        # consensus only when explicitly enabled, preserving legacy behavior at alpha=0.
                        d_all = _combine_term(cal_p, entry.weight, w_main, prob_floor=main_prob_floor) * e_scale
                        if raw_rescue_enabled and entry.family == "resunet3d":
                            d_all = torch.zeros_like(d_all)
                        if pair_idx is None:
                            acc_all += d_all
                            if acc_all_ar is not None and not (raw_rescue_enabled and entry.family == "resunet3d"):
                                acc_all_ar += (cal_p * (entry.weight / max(w_main, 1.0e-8))) * e_scale
                        else:
                            acc_all[pair_idx] += d_all
                            if acc_all_ar is not None and not (raw_rescue_enabled and entry.family == "resunet3d"):
                                acc_all_ar[pair_idx] += (cal_p * (entry.weight / max(w_main, 1.0e-8))) * e_scale

                        if use_raw_chiral:
                            raw_rot = (
                                torch.flip(raw_l, (-2, -1))
                                if k_rot == 2
                                else (torch.rot90(raw_l, -k_rot, dims=(-2, -1)) if k_rot != 0 else raw_l)
                            )
                            if entry.family == "koine" and w_koine > 0:
                                dk = (raw_rot * (entry.weight / max(w_koine, 1.0e-8))) * e_scale
                                if pair_idx is None:
                                    acc_k += dk
                                else:
                                    acc_k[pair_idx] += dk
                            elif entry.family in nonkoine_fams and w_nestor > 0:
                                dn = (raw_rot * (entry.weight / max(w_nestor, 1.0e-8))) * e_scale
                                if pair_idx is None:
                                    acc_n += dn
                                else:
                                    acc_n[pair_idx] += dn
                            elif acc_s is not None and entry.family in third_fams and w_swin > 0:
                                ds = (raw_rot * (entry.weight / max(w_swin, 1.0e-8))) * e_scale
                                if pair_idx is None:
                                    acc_s += ds
                                else:
                                    acc_s[pair_idx] += ds
                            if acc_r is not None and entry.family == "resunet3d" and w_resunet > 0:
                                dr = (raw_rot * (entry.weight / max(w_resunet, 1.0e-8))) * e_scale
                                if pair_idx is None:
                                    acc_r += dr
                                else:
                                    acc_r[pair_idx] += dr
                        else:
                            if decouple_pw_chiral:
                                # Decouple chiral agreement probabilities to cliff-anchored piecewise recalibration
                                # so benign blank jitter below p=0.25 never saturates agree=1.0!
                                cal_ch = recalibrate_label_smoothed_prob(
                                    raw_sig, label_smoothing=entry.label_smoothing, eps=eps
                                )
                                if k_rot == 2:
                                    cal_ch = torch.flip(cal_ch, (-2, -1))
                                elif k_rot != 0:
                                    cal_ch = torch.rot90(cal_ch, -k_rot, dims=(-2, -1))
                            else:
                                cal_ch = cal_p
                            if entry.family == "koine" and w_koine > 0:
                                dk = _combine_term(cal_ch, entry.weight, w_koine) * e_scale
                                if pair_idx is None:
                                    acc_k += dk
                                    if acc_k_ar is not None:
                                        acc_k_ar += (cal_ch * (entry.weight / max(w_koine, 1.0e-8))) * e_scale
                                else:
                                    acc_k[pair_idx] += dk
                                    if acc_k_ar is not None:
                                        acc_k_ar[pair_idx] += (cal_ch * (entry.weight / max(w_koine, 1.0e-8))) * e_scale
                            elif entry.family in nonkoine_fams and w_nestor > 0:
                                dn = _combine_term(cal_ch, entry.weight, w_nestor) * e_scale
                                if pair_idx is None:
                                    acc_n += dn
                                    if acc_n_ar is not None:
                                        acc_n_ar += (cal_ch * (entry.weight / max(w_nestor, 1.0e-8))) * e_scale
                                else:
                                    acc_n[pair_idx] += dn
                                    if acc_n_ar is not None:
                                        acc_n_ar[pair_idx] += (cal_ch * (entry.weight / max(w_nestor, 1.0e-8))) * e_scale
                            elif acc_s is not None and entry.family in third_fams and w_swin > 0:
                                ds = _combine_term(cal_ch, entry.weight, w_swin) * e_scale
                                if pair_idx is None:
                                    acc_s += ds
                                    if acc_s_ar is not None:
                                        acc_s_ar += (cal_ch * (entry.weight / max(w_swin, 1.0e-8))) * e_scale
                                else:
                                    acc_s[pair_idx] += ds
                                    if acc_s_ar is not None:
                                        acc_s_ar[pair_idx] += (cal_ch * (entry.weight / max(w_swin, 1.0e-8))) * e_scale
                            if acc_r is not None and entry.family == "resunet3d" and w_resunet > 0:
                                dr = _combine_term(cal_ch, entry.weight, w_resunet) * e_scale
                                if pair_idx is None:
                                    acc_r += dr
                                    if acc_r_ar is not None:
                                        acc_r_ar += (cal_ch * (entry.weight / max(w_resunet, 1.0e-8))) * e_scale
                                else:
                                    acc_r[pair_idx] += dr
                                    if acc_r_ar is not None:
                                        acc_r_ar[pair_idx] += (cal_ch * (entry.weight / max(w_resunet, 1.0e-8))) * e_scale

                if k_rot == 0 and use_blank_skip:
                    k0_pf = _finalize(acc_all, acc_all_ar).view(2, b_sz, h_sz, w_sz)
                    sheet_peak = k0_pf.amax(dim=(0, 2, 3))
                    act_idx = torch.nonzero(sheet_peak >= self.scout_blank_skip_thr, as_tuple=False).reshape(-1)

            if use_blank_skip:
                inv_vc = view_counts.clamp_min(1.0).reciprocal()
                inv_vc_pair = torch.cat((inv_vc, inv_vc), dim=0)[:, None, None]
                acc_all = acc_all * inv_vc_pair
                if acc_all_ar is not None:
                    acc_all_ar = acc_all_ar * inv_vc_pair
                acc_k = acc_k * inv_vc_pair
                if acc_k_ar is not None:
                    acc_k_ar = acc_k_ar * inv_vc_pair
                acc_n = acc_n * inv_vc_pair
                if acc_n_ar is not None:
                    acc_n_ar = acc_n_ar * inv_vc_pair
                if acc_r is not None:
                    acc_r = acc_r * inv_vc_pair
                if acc_r_ar is not None:
                    acc_r_ar = acc_r_ar * inv_vc_pair
                if acc_s is not None:
                    acc_s = acc_s * inv_vc_pair
                if acc_s_ar is not None:
                    acc_s_ar = acc_s_ar * inv_vc_pair
                if acc_w is not None:
                    acc_w = acc_w * inv_vc_pair
                if dz_acc is not None:
                    dz_acc = dz_acc * inv_vc[:, None, None]
                if dz_rev_acc is not None:
                    dz_rev_acc = dz_rev_acc * inv_vc[:, None, None]
                if df_dz_acc is not None:
                    df_dz_acc = df_dz_acc * inv_vc[:, None, None]
                if df_dz_rev_acc is not None:
                    df_dz_rev_acc = df_dz_rev_acc * inv_vc[:, None, None]
                if df_ink3d_acc is not None:
                    df_ink3d_acc = df_ink3d_acc * inv_vc[:, None, None, None]
                if pol_acc is not None:
                    pol_acc = pol_acc * inv_vc[None, :]

            pf_all = _finalize(acc_all, acc_all_ar).view(2, b_sz, h_sz, w_sz)
            sl_dst: Any = slice(st, ed) if dst_idx is None else dst_idx
            p_all[:, sl_dst] = pf_all
            if use_raw_chiral:
                p_koine[:, sl_dst] = (
                    torch.sigmoid(acc_k).clamp(eps, 1.0 - eps).view(2, b_sz, h_sz, w_sz) if w_koine > 0 else pf_all
                )
                p_nestor[:, sl_dst] = (
                    torch.sigmoid(acc_n).clamp(eps, 1.0 - eps).view(2, b_sz, h_sz, w_sz) if w_nestor > 0 else pf_all
                )
                if p_resunet is not None and acc_r is not None:
                    p_resunet[:, sl_dst] = torch.sigmoid(acc_r).clamp(eps, 1.0 - eps).view(2, b_sz, h_sz, w_sz)
                if p_swin is not None and acc_s is not None:
                    p_swin[:, sl_dst] = torch.sigmoid(acc_s).clamp(eps, 1.0 - eps).view(2, b_sz, h_sz, w_sz)
            else:
                p_koine[:, sl_dst] = _finalize(acc_k, acc_k_ar).view(2, b_sz, h_sz, w_sz) if w_koine > 0 else pf_all
                p_nestor[:, sl_dst] = _finalize(acc_n, acc_n_ar).view(2, b_sz, h_sz, w_sz) if w_nestor > 0 else pf_all
                if p_resunet is not None and acc_r is not None:
                    p_resunet[:, sl_dst] = _finalize(acc_r, acc_r_ar).view(2, b_sz, h_sz, w_sz)
                if p_swin is not None and acc_s is not None:
                    p_swin[:, sl_dst] = _finalize(acc_s, acc_s_ar).view(2, b_sz, h_sz, w_sz)
            if acc_w is not None:
                p_wit[:, sl_dst] = torch.exp(acc_w).clamp(eps, 1.0 - eps).view(2, b_sz, h_sz, w_sz)
            else:
                p_wit[:, sl_dst] = pf_all
            if use_df_wb and df_dz_acc is not None and df_dz_rev_acc is not None:
                assert dz_fwd_all is not None and dz_rev_all is not None
                dz_fwd_all[sl_dst] = df_dz_acc
                dz_rev_all[sl_dst] = df_dz_rev_acc
            else:
                if dz_fwd_all is not None and dz_acc is not None:
                    dz_fwd_all[sl_dst] = dz_acc
                if dz_rev_all is not None and dz_rev_acc is not None:
                    dz_rev_all[sl_dst] = dz_rev_acc
            if p_ink_3d_all is not None and df_ink3d_acc is not None:
                p_ink_3d_all[sl_dst] = df_ink3d_acc.clamp(0.0, 1.0)
            if pol_all is not None and pol_acc is not None:
                pol_all[:, sl_dst] = pol_acc

        # Un-flip each oriented output back into original chart `(u, v)` frame.
        # Legacy mirrors both views for negative signs.  Explicit rev_flip_x mirrors fwd
        # for negative signs and rev for non-negative signs.
        neg = (eff_sign < 0.0)[None, :, None, None]
        if self.rev_flip_x:
            neg_k = (eff_sign < 0.0)[:, None, None]
            rev_mask_k = (eff_sign >= 0.0)[:, None, None]
            p_all = torch.stack((torch.where(neg_k, p_all[0].flip(-1), p_all[0]), torch.where(rev_mask_k, p_all[1].flip(-1), p_all[1])), dim=0)
            p_koine = torch.stack((torch.where(neg_k, p_koine[0].flip(-1), p_koine[0]), torch.where(rev_mask_k, p_koine[1].flip(-1), p_koine[1])), dim=0)
            p_nestor = torch.stack((torch.where(neg_k, p_nestor[0].flip(-1), p_nestor[0]), torch.where(rev_mask_k, p_nestor[1].flip(-1), p_nestor[1])), dim=0)
            if p_resunet is not None:
                p_resunet = torch.stack((torch.where(neg_k, p_resunet[0].flip(-1), p_resunet[0]), torch.where(rev_mask_k, p_resunet[1].flip(-1), p_resunet[1])), dim=0)
            if p_swin is not None:
                p_swin = torch.stack((torch.where(neg_k, p_swin[0].flip(-1), p_swin[0]), torch.where(rev_mask_k, p_swin[1].flip(-1), p_swin[1])), dim=0)
            p_wit = torch.stack((torch.where(neg_k, p_wit[0].flip(-1), p_wit[0]), torch.where(rev_mask_k, p_wit[1].flip(-1), p_wit[1])), dim=0)
            if dz_fwd_all is not None:
                dz_fwd_all = torch.where((eff_sign < 0.0)[:, None, None], dz_fwd_all.flip(-1), dz_fwd_all)
            if dz_rev_all is not None:
                dz_rev_all = torch.where((eff_sign >= 0.0)[:, None, None], dz_rev_all.flip(-1), dz_rev_all)
            if dz_scout_all is not None:
                dz_scout_all = torch.where((eff_sign < 0.0)[:, None, None], dz_scout_all.flip(-1), dz_scout_all)
            if p_ink_3d_all is not None:
                p_ink_3d_all = torch.where((eff_sign < 0.0)[:, None, None, None], p_ink_3d_all.flip(-1), p_ink_3d_all)
        else:
            p_all = torch.where(neg, p_all.flip(-1), p_all)
            p_koine = torch.where(neg, p_koine.flip(-1), p_koine)
            p_nestor = torch.where(neg, p_nestor.flip(-1), p_nestor)
            if p_resunet is not None:
                p_resunet = torch.where(neg, p_resunet.flip(-1), p_resunet)
            if p_swin is not None:
                p_swin = torch.where(neg, p_swin.flip(-1), p_swin)
            p_wit = torch.where(neg, p_wit.flip(-1), p_wit)
            if dz_fwd_all is not None:
                dz_fwd_all = torch.where((eff_sign < 0.0)[:, None, None], dz_fwd_all.flip(-1), dz_fwd_all)
            if dz_rev_all is not None:
                dz_rev_all = torch.where((eff_sign < 0.0)[:, None, None], dz_rev_all.flip(-1), dz_rev_all)
            if dz_scout_all is not None:
                dz_scout_all = torch.where((eff_sign < 0.0)[:, None, None], dz_scout_all.flip(-1), dz_scout_all)
            if p_ink_3d_all is not None:
                p_ink_3d_all = torch.where((eff_sign < 0.0)[:, None, None, None], p_ink_3d_all.flip(-1), p_ink_3d_all)

        return {
            "p_all": p_all,
            "p_koine": p_koine,
            "p_nestor": p_nestor,
            "p_resunet": p_resunet,
            "p_swin": p_swin,
            "p_wit": p_wit,
            "p_ink_3d": p_ink_3d_all,
            "dz_fwd": dz_fwd_all,
            "dz_scout": dz_scout_all,
            "eff_sign": eff_sign,
            "pol_flipped": (flipped_mask if (flipped_mask is not None and bool(flipped_mask.any().item())) else None),
        }

    def _fuse_sheet_photometry(
        self,
        ch: SheetChartPass,
        scores: dict[str, torch.Tensor | None],
        *,
        heights_use: torch.Tensor,
        mode: PhotometryMode,
        tone_curve_tau: float | None = None,
        chiral_agree_mode_override: ChiralAgreeMode | None = None,
    ) -> torch.Tensor:
        """Compute symmetric 3-way `(fwd vs rev vs rival)` ownership + photometry -> `(K, W, W)` recto ink."""
        ok = ch.ok
        cos_w = ch.cos_w
        p_all = scores["p_all"]
        p_koine = scores["p_koine"]
        p_nestor = scores["p_nestor"]
        p_resunet = scores.get("p_resunet")
        p_swin = scores.get("p_swin")
        p_wit = scores["p_wit"]
        assert p_all is not None and p_koine is not None and p_nestor is not None and p_wit is not None
        if len(heights_use) == 0:
            return heights_use

        def _apply_tone(p_out: torch.Tensor) -> torch.Tensor:
            tau = self.tone_curve_tau if tone_curve_tau is None else float(tone_curve_tau)
            if tau <= 0.0:
                return p_out
            # Strictly monotonic per-voxel tone mapping: 0 -> 0, 1 -> 1, zero rank change,
            # lifts dim/medium Greek strokes (0.04 -> 0.24 at tau=0.15) without raising blank!
            return (p_out * (1.0 + tau) / (p_out + tau)).clamp(0.0, 1.0)

        eps = 1.0e-5
        if self.use_witness_claims:
            claims = 0.5 * (torch.logit(p_all, eps=eps) + torch.logit(p_wit, eps=eps))
        else:
            claims = torch.logit(p_all, eps=eps)
        if self.ct_cue_alpha > 0.0:
            # Physical CT axial normal-gradient asymmetry (sheet-averaged on observed valid pixels):
            # `profile > 0` supports `fwd` (+sign); `profile < 0` contradicts `fwd` and penalizes ONLY
            # the contradicting face (`claims[0]` when `profile < 0`, `claims[1]` when `profile > 0`).
            eff_sign_c = scores.get("eff_sign")
            sign_c = ch.sign if eff_sign_c is None else eff_sign_c
            ok_f = ok.float()
            den = ok_f.sum(dim=(1, 2)).clamp_min(1.0)
            hi_mean = ch.raw_25[:, 13:22].mean(dim=1)
            lo_mean = ch.raw_25[:, 3:12].flip(1).mean(dim=1)
            raw_step = ((hi_mean - lo_mean) * ok_f).sum(dim=(1, 2)) / den
            profile = sign_c.to(raw_step.dtype) * raw_step
            cue_norm = (profile / 10.0).clamp(-3.0, 3.0)[:, None, None]
            pen_fwd = (-cue_norm).clamp_min(0.0) * float(self.ct_cue_alpha)
            pen_rev = cue_norm.clamp_min(0.0) * float(self.ct_cue_alpha)
            claims = torch.stack((claims[0] - pen_fwd, claims[1] - pen_rev), dim=0)
        if self.use_rival_claims:
            rival = _compute_rival_sheet_claims(heights_use, ok, cos_w, claims.amax(dim=0), d_min=3.0, d_max=10.0)
            owned = torch.sigmoid(
                -torch.logaddexp(
                    2.0 * (claims.flip(0) - claims),
                    2.0 * (rival[None] - claims - float(self.rival_margin)),
                )
            )
        else:
            owned = torch.sigmoid(-2.0 * (claims.flip(0) - claims))

        if mode == "p1_shares":
            f, r = p_all.unbind(0)
            pf, _ = _sheet_chirality_shares(owned[0] * f.square(), owned[1] * r.square(), ok)
            return _apply_tone((pf * owned[0] * f * ok.float()).clamp(0.0, 1.0))

        if mode == "p15_shares":
            f, r = p_all.pow(1.5).unbind(0)
            pf, _ = _sheet_chirality_shares(owned[0] * f.square(), owned[1] * r.square(), ok)
            return _apply_tone((pf * owned[0] * f * ok.float()).clamp(0.0, 1.0))

        f, r = p_all.square().unbind(0)
        pf, _ = _sheet_chirality_shares(owned[0] * f.square(), owned[1] * r.square(), ok)

        raw_rescue_term: torch.Tensor | None = None
        if self.raw_rescue_alpha > 0.0 and p_resunet is not None:
            raw_claims = torch.logit(p_resunet, eps=eps)
            if self.use_rival_claims:
                rival_raw = _compute_rival_sheet_claims(
                    heights_use, ok, cos_w, raw_claims.amax(dim=0), d_min=3.0, d_max=10.0
                )
                owned_raw = torch.sigmoid(
                    -torch.logaddexp(
                        2.0 * (raw_claims.flip(0) - raw_claims),
                        2.0 * (rival_raw[None] - raw_claims - float(self.rival_margin)),
                    )
                )
            else:
                owned_raw = torch.sigmoid(-2.0 * (raw_claims.flip(0) - raw_claims))
            dr = raw_claims[0] - raw_claims[1]
            gate_raw = torch.sigmoid(2.0 * (dr - float(self.raw_rescue_chiral_tau)))
            gate_raw = gate_raw * torch.sigmoid(
                8.0 * (p_resunet[0] - float(self.raw_rescue_prob_thr))
            )
            raw_pf = 1.0 if mode.startswith("chiral_nopf_") else pf
            raw_rescue_term = (
                float(self.raw_rescue_alpha)
                * raw_pf
                * owned_raw[0]
                * gate_raw
                * p_resunet[0].square()
                * ok.float()
            ).clamp(0.0, 1.0)

        def _lift_raw(p_base: torch.Tensor) -> torch.Tensor:
            if raw_rescue_term is None:
                return p_base
            return torch.maximum(p_base, raw_rescue_term).clamp(0.0, 1.0)

        if mode in ("p2_shares", "p2_shares_r40", "p2_shares_r50", "p2_shares_r55", "p2_shares_r60", "p2_shares_log60"):
            p_base = _lift_raw((pf * owned[0] * f * ok.float()).clamp(0.0, 1.0))
            if mode == "p2_shares_r40":
                p_base = p_base.clamp_min(0.0).pow(0.40).clamp(0.0, 1.0)
            elif mode == "p2_shares_r50":
                p_base = p_base.clamp_min(0.0).sqrt().clamp(0.0, 1.0)
            elif mode == "p2_shares_r55":
                p_base = p_base.clamp_min(0.0).pow(0.55).clamp(0.0, 1.0)
            elif mode == "p2_shares_r60":
                p_base = p_base.clamp_min(0.0).pow(0.60).clamp(0.0, 1.0)
            elif mode == "p2_shares_log60":
                p_base = (torch.log1p(60.0 * p_base.clamp_min(0.0)) / math.log1p(60.0)).clamp(0.0, 1.0)
            return _apply_tone(p_base)

        # Cross-family chiral agreement (`Koine` x `Nestor` [x `ResUNet3D` or `Swin3D`]):
        eff_agree_mode = self.chiral_agree_mode if chiral_agree_mode_override is None else chiral_agree_mode_override
        dc = torch.logit(p_koine[0], eps=eps) - torch.logit(p_koine[1], eps=eps)
        dn = torch.logit(p_nestor[0], eps=eps) - torch.logit(p_nestor[1], eps=eps)
        if eff_agree_mode in ("quorum_2of3_knr", "strict_knr") and p_resunet is not None:
            dr = torch.logit(p_resunet[0], eps=eps) - torch.logit(p_resunet[1], eps=eps)
            if eff_agree_mode == "strict_knr":
                agree = (torch.minimum(torch.minimum(dc, dn), dr) / math.log(2.0)).clamp(0.0, 1.0)
            else:
                # 2-of-3 distinct-family quorum (`Koine`, `Nestor`, `ResUNet3D`): median (2nd-largest)
                # chiral margin -> 0.0 whenever <=1 family fires (crushes single-family blank FPs!) while
                # rescuing true ink agreed by Nestor x ResUNet3D even when Koine misses!
                v_sorted, _ = torch.sort(torch.stack((dc, dn, dr), dim=0), dim=0)
                agree = (v_sorted[1] / math.log(2.0)).clamp(0.0, 1.0)
        elif eff_agree_mode == "soft_4fam":
            margins = [dc, dn]
            if p_swin is not None:
                margins.append(torch.logit(p_swin[0], eps=eps) - torch.logit(p_swin[1], eps=eps))
            if p_resunet is not None:
                margins.append(torch.logit(p_resunet[0], eps=eps) - torch.logit(p_resunet[1], eps=eps))
            if len(margins) >= 3:
                stacked = torch.stack(margins, dim=0)
                v_sorted, _ = torch.sort(stacked, dim=0)
                v_top2 = v_sorted[-2]
                # Gated soft top-2-of-K quorum (K=3 or 4): requires >=2 distinct architecture families
                # with positive chiral margin (v_top2 > 0 -> 0 single-family blank FPs!), while letting
                # any 2 agreeing families (e.g. Nestor x ResUNet3D or Swin3D x ResUNet3D) rescue ink.
                a_top2 = (v_top2 / math.log(2.0)).clamp(0.0, 1.0)
                a_mean = (stacked.mean(dim=0) / math.log(2.0)).clamp(0.0, 1.0)
                agree = torch.where(v_top2 > 0.0, 0.5 * a_top2 + 0.5 * a_mean, torch.zeros_like(v_top2))
            else:
                d_min = torch.minimum(dc, dn)
                d_mean = 0.5 * (dc + dn)
                agree = ((0.5 * d_min + 0.5 * d_mean) / math.log(2.0)).clamp(0.0, 1.0)
        elif eff_agree_mode == "soft_kn":
            d_min = torch.minimum(dc, dn)
            d_mean = 0.5 * (dc + dn)
            agree = torch.where(
                d_mean > 0.0,
                ((0.5 * d_min + 0.5 * d_mean) / math.log(2.0)).clamp(0.0, 1.0),
                torch.zeros_like(d_min),
            )
        elif eff_agree_mode == "soft_3fam":
            if p_swin is not None:
                ds = torch.logit(p_swin[0], eps=eps) - torch.logit(p_swin[1], eps=eps)
                v_sorted, _ = torch.sort(torch.stack((dc, dn, ds), dim=0), dim=0)
                v0, v1, v2 = v_sorted[0], v_sorted[1], v_sorted[2]
                # Gated soft top-2-of-3 quorum: requires >=2 distinct architectures (v1 > 0 -> 0 single-family FP!),
                # while rescuing strokes where 2 of 3 families strongly agree!
                a_top2 = (v1 / math.log(2.0)).clamp(0.0, 1.0)
                a_mean = (((v0 + v1 + v2) / 3.0) / math.log(2.0)).clamp(0.0, 1.0)
                agree = torch.where(v1 > 0.0, 0.5 * a_top2 + 0.5 * a_mean, torch.zeros_like(v1))
            else:
                d_min = torch.minimum(dc, dn)
                d_mean = 0.5 * (dc + dn)
                agree = ((0.5 * d_min + 0.5 * d_mean) / math.log(2.0)).clamp(0.0, 1.0)
        else:
            agree = (torch.minimum(dc, dn) / math.log(2.0)).clamp(0.0, 1.0)

        if mode in CHIRAL_P100_PREBAND_SPECS:
            kind, param = CHIRAL_P100_PREBAND_SPECS[mode]
            resp = torch.lerp(f.square(), p_all[0], agree)
            p_base = _lift_raw((pf * owned[0] * resp * ok.float()).clamp(0.0, 1.0))
            if kind == "pow":
                p_base = p_base.clamp_min(0.0).pow(param).clamp(0.0, 1.0)
            else:
                p_base = (p_base * (1.0 + param) / (p_base + param)).clamp(0.0, 1.0)
            return _apply_tone(p_base)
        if mode in CHIRAL_DUAL_EXPONENTS:
            # Keep rival veto `owned[0]^1.0` & sheet chirality `pf^1.0` strictly intact, while using
            # decoupled (beta_unagreed, alpha_agreed) exponents so faint unseen strokes survive uint8 0/255!
            beta_u, alpha_a = CHIRAL_DUAL_EXPONENTS[mode]
            p0 = p_all[0].clamp_min(0.0)
            f_lo = f.square() if beta_u == 4.0 else (f if beta_u == 2.0 else p0.pow(beta_u))
            f_hi = p0 if alpha_a == 1.0 else p0.pow(alpha_a)
            resp = torch.lerp(f_lo, f_hi, agree)
            return _apply_tone(_lift_raw((pf * owned[0] * resp * ok.float()).clamp(0.0, 1.0)))
        if mode == "chiral_linear":
            resp = torch.lerp(f.square(), p_all[0], agree)
            return _apply_tone(_lift_raw((pf * owned[0] * resp * ok.float()).clamp(0.0, 1.0)))
        if mode == "chiral_p12":
            f_hi = p_all[0].pow(1.25)
            resp = torch.lerp(f.square(), f_hi, agree)
            return _apply_tone(_lift_raw((pf * owned[0] * resp * ok.float()).clamp(0.0, 1.0)))
        if mode in ("chiral_nopf_p1_b20", "chiral_nopf_p1_b25"):
            p0 = p_all[0].clamp_min(0.0)
            f_lo = p0.square() if mode == "chiral_nopf_p1_b20" else p0.pow(2.5)
            resp = torch.lerp(f_lo, p0, agree)
            return _apply_tone(_lift_raw((owned[0] * resp * ok.float()).clamp(0.0, 1.0)))
        if mode in (
            "chiral_pure",
            "chiral_pure_r50",
            "chiral_pure_r40",
            "chiral_pure_log60",
            "chiral_b26_log60",
            "chiral_b30_log60",
            "chiral_nopf_log60",
            "chiral_nopf_b30_log60",
            "chiral_nopf_b27_log60",
        ):
            if mode == "chiral_b26_log60":
                f_lo = p_all[0].clamp_min(0.0).pow(2.6)
            elif mode == "chiral_nopf_b27_log60":
                f_lo = p_all[0].clamp_min(0.0).pow(2.7)
            elif mode in ("chiral_b30_log60", "chiral_nopf_b30_log60"):
                f_lo = p_all[0].clamp_min(0.0).pow(3.0)
            else:
                f_lo = f.square()
            resp = torch.lerp(f_lo, f, agree)
            raw_sig = (owned[0] * resp) if mode.startswith("chiral_nopf_") else (pf * owned[0] * resp)
            p_base = _lift_raw((raw_sig * ok.float()).clamp(0.0, 1.0))
            if mode == "chiral_pure_r50":
                # Pre-band contrast curve strictly on 2D ink BEFORE multiplying by razor-sharp band(d_perp)^1.0!
                p_base = p_base.clamp_min(0.0).sqrt().clamp(0.0, 1.0)
            elif mode == "chiral_pure_r40":
                # Champion Wave-10C pre-band exponent: bright linear uint8 strokes with zero band(d) widening!
                p_base = p_base.clamp_min(0.0).pow(0.40).clamp(0.0, 1.0)
            elif mode in (
                "chiral_pure_log60",
                "chiral_b26_log60",
                "chiral_b30_log60",
                "chiral_nopf_log60",
                "chiral_nopf_b30_log60",
                "chiral_nopf_b27_log60",
            ):
                # Pre-band finite-slope log compression: 6x darker blank than sqrt + bright uint8 strokes!
                p_base = (torch.log1p(60.0 * p_base) / math.log1p(60.0)).clamp(0.0, 1.0)
            return _apply_tone(p_base)
        exposure = _local_exposure(f, r, ok)
        resp = torch.lerp(f.square(), f, exposure * agree)
        return _apply_tone(_lift_raw((pf * owned[0] * resp * ok.float()).clamp(0.0, 1.0)))

    def _filter_aux_dropout_only(
        self,
        primary: SheetChartPass,
        aux: SheetChartPass,
        *,
        side: int = 256,
    ) -> SheetChartPass | None:
        """Keep ONLY `aux` sheets with uncovered pixels outside `primary` M7 coverage.

        When `self.aux_dropout_core_only` is True, uncovered pixels are checked strictly inside
        the `[core_margin : side - core_margin]^3` crop core (default `[32:224]^3`) so outer
        32-voxel border margins discarded by `_embed_core_192` never keep redundant aux sheets.
        """
        k_a = len(aux.heights)
        if k_a == 0:
            return None
        if len(primary.heights) == 0:
            return aux
        p_h = primary.heights
        p_ok = primary.ok
        p_cos = primary.cos_w
        min_d = float(self.aux_dropout_min_dist)
        min_px = int(self.aux_dropout_min_px)
        min_frac = float(self.aux_dropout_min_frac)
        core_only = bool(self.aux_dropout_core_only)
        lo_c = float(self.core_margin)
        hi_c = float(int(side) - self.core_margin)
        keep_chunks: list[torch.Tensor] = []
        for lo in range(0, k_a, 8):
            sl = slice(lo, lo + 8)
            ah = aux.heights[sl]
            aok = aux.ok[sl]
            acos = aux.cos_w[sl]
            if core_only:
                pts_a, _ = sheet_positions_and_normals(aux.R, ah, int(side))
                in_core = (pts_a >= lo_c).all(dim=-1) & (pts_a < hi_c).all(dim=-1)
                aok_eval = aok & in_core
            else:
                aok_eval = aok
            d_perp = (ah[:, None] - p_h[None]).abs() * (0.5 * (acos[:, None] + p_cos[None]))
            d_perp = d_perp.masked_fill(~p_ok[None], 1.0e4)
            nearest_p = d_perp.amin(dim=1)
            uncovered = aok_eval & (nearest_p > min_d)
            uncov_cnt = uncovered.sum(dim=(1, 2))
            keep_b = uncov_cnt >= min_px
            if min_frac > 0.0:
                eval_cnt = aok_eval.sum(dim=(1, 2)).clamp_min(1)
                keep_b = keep_b & ((uncov_cnt.float() / eval_cnt.float()) >= min_frac)
            keep_chunks.append(keep_b)
        keep = torch.cat(keep_chunks, dim=0)
        if not bool(keep.any().item()):
            return None
        if bool(keep.all().item()):
            return aux
        diag_new = dict(aux.diag)
        iac = diag_new.get("inward_abs_cos")
        if isinstance(iac, torch.Tensor) and len(iac) == len(keep):
            diag_new["inward_abs_cos"] = iac[keep.to(iac.device)].contiguous()
        return SheetChartPass(
            R=aux.R,
            heights=aux.heights[keep].contiguous(),
            ok=aux.ok[keep].contiguous(),
            cos_w=aux.cos_w[keep].contiguous(),
            sign=aux.sign[keep].contiguous(),
            raw_25=aux.raw_25[keep].contiguous(),
            diag=diag_new,
        )

    @torch.inference_mode()
    def _detect_chiral_polarity_flips(
        self,
        ch: SheetChartPass,
        *,
        eligible_mask: torch.Tensor,
        min_rev_px: int = 40,
        max_fwd_px: int = 10,
        min_rev_energy: float = 60.0,
        energy_ratio: float = 4.0,
        p_hi_g: float = 0.35,
        p_hi_each: float = 0.25,
        p_lo_g: float = 0.15,
        scout_offsets_override: Sequence[float] | None = None,
    ) -> tuple[SheetChartPass, torch.Tensor]:
        """Air-gap-immune 2-family chiral ink polarity rescue (`Koine x Nestor` across scout offsets)."""
        k_sh = len(ch.heights)
        dev = ch.heights.device
        inv_full = torch.zeros((k_sh,), device=dev, dtype=torch.bool)
        if k_sh == 0 or not bool(eligible_mask.any().item()):
            return ch, inv_full

        idx_el = torch.nonzero(eligible_mask.to(device=dev, dtype=torch.bool), as_tuple=False).reshape(-1)
        ch_el = SheetChartPass(
            R=ch.R,
            heights=ch.heights[idx_el],
            ok=ch.ok[idx_el],
            cos_w=ch.cos_w[idx_el],
            sign=ch.sign[idx_el],
            raw_25=ch.raw_25[idx_el],
            diag={},
        )
        need_raw = self._has_raw_ct200
        st = self._prepare_oriented_stacks(ch_el, depth=25, return_raw=need_raw)
        xf, xr, ok_f = st[0], st[1], st[2]
        rf, rr = (st[3], st[4]) if need_raw else (None, None)

        if scout_offsets_override is not None:
            offs = tuple(float(o) for o in scout_offsets_override)
        elif self.focal_scout_offsets and len(self.focal_scout_offsets) <= 3:
            offs = self.focal_scout_offsets
        elif self.focal_scout_offsets:
            hi_o = max(abs(float(o)) for o in self.focal_scout_offsets)
            offs = (-min(3.5, hi_o), 0.0, min(3.5, hi_o))
        else:
            offs = (-2.5, 0.0, 2.5)
        n_off = len(offs)
        eps = 1.0e-4
        use_bf16 = dev.type == "cuda"
        e_k = self._select_scout_backbone("koine")
        e_n = self._select_optional_scout_backbone("nestor")

        def _eval_subset(
            s_xf: torch.Tensor,
            s_xr: torch.Tensor,
            s_rf: torch.Tensor | None,
            s_rr: torch.Tensor | None,
            s_ok: torch.Tensor,
        ) -> torch.Tensor:
            sb, _, _, sh, sw = s_xf.shape
            if sb == 0:
                return torch.zeros((0,), device=dev, dtype=torch.bool)
            s_xr_rh = s_xr if self.rev_flip_x else s_xr.flip(-1)
            s_rr_rh = (s_rr if self.rev_flip_x else s_rr.flip(-1)) if s_rr is not None else None

            def _sample_slabs(stack: torch.Tensor, raw_stack: torch.Tensor | None, entry: BackboneEntry, off_sign: float) -> torch.Tensor:
                sl_mad, sl_raw = [], []
                for off in offs:
                    doff = float(entry.depth_offset) + off_sign * float(off)
                    sl_mad.append(self._resample_stack_17(stack, total_dz=None, depth_offset=doff, include_read_depth_shift=True))
                    if entry.input_norm in ("dual_mad_raw200", "raw_ct200"):
                        assert raw_stack is not None
                        ch1 = raw_stack.float().clamp(0.0, 200.0).div(255.0)
                        r_sl = self._resample_stack_17(ch1, total_dz=None, depth_offset=doff, include_read_depth_shift=True)
                        if self.z_interp_mode == "catmull_rom":
                            r_sl = r_sl.clamp(0.0, 200.0 / 255.0)
                        sl_raw.append(r_sl)
                xm = torch.cat(sl_mad, dim=0)
                if entry.input_norm == "dual_mad_raw200":
                    return torch.cat((xm.float(), torch.cat(sl_raw, dim=0).float()), dim=1).contiguous()
                if entry.input_norm == "raw_ct200":
                    return torch.cat(sl_raw, dim=0).contiguous()
                return xm

            def _score_pair(entry: BackboneEntry) -> tuple[torch.Tensor, torch.Tensor]:
                sf = _sample_slabs(s_xf, s_rf, entry, +1.0)
                sr = _sample_slabs(s_xr_rh, s_rr_rh, entry, -1.0)
                both = torch.cat((sf, sr), dim=0)
                chunks = []
                csz = min(8, self.sheet_batch_size) if getattr(self, "_low_vram_cuda", False) else 32
                amp_dt_aux = default_cuda_amp_dtype(dev) if use_bf16 else torch.float32
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dt_aux, enabled=use_bf16):
                    for i0 in range(0, len(both), csz):
                        rs = torch.sigmoid(entry.model(both[i0 : i0 + csz]).squeeze(1).float())
                        chunks.append(recalibrate_prob_with_mode(rs, label_smoothing=entry.label_smoothing, mode=self.recal_mode, eps=eps))
                ap = torch.cat(chunks, dim=0)
                nh = len(sf)
                pf = ap[:nh].view(n_off, sb, sh, sw).amax(dim=0)
                pr = ap[nh:].view(n_off, sb, sh, sw).amax(dim=0).flip(-1)
                return pf, pr

            pf_k, pr_k = _score_pair(e_k)
            pf_n, pr_n = _score_pair(e_n) if (e_n is not None and e_n is not e_k) else (pf_k, pr_k)
            pf_g = torch.sqrt((pf_k * pf_n).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
            pr_g = torch.sqrt((pr_k * pr_n).clamp_min(eps * eps)).clamp(eps, 1.0 - eps)
            ok_b = s_ok.bool()
            rev_pix = ok_b & (pr_g > p_hi_g) & (pr_k > p_hi_each) & (pr_n > p_hi_each) & (pf_g < p_lo_g)
            fwd_pix = ok_b & (pf_g > p_hi_g) & (pf_k > p_hi_each) & (pf_n > p_hi_each) & (pr_g < p_lo_g)
            ldiff_r = torch.logit(pr_g) - torch.logit(pf_g)
            rev_energy = (F.relu(ldiff_r - 1.0) * rev_pix.float()).sum(dim=(-2, -1))
            fwd_energy = (F.relu(-ldiff_r - 1.0) * fwd_pix.float()).sum(dim=(-2, -1))
            n_rev = rev_pix.sum(dim=(-2, -1))
            n_fwd = fwd_pix.sum(dim=(-2, -1))
            return (n_rev >= int(min_rev_px)) & (rev_energy > float(min_rev_energy)) & (n_fwd < int(max_fwd_px)) & (rev_energy > float(energy_ratio) * fwd_energy)

        inv_el = torch.zeros((len(idx_el),), device=dev, dtype=torch.bool)
        if self.q4_weave_align:
            est = estimate_weave_moments_fft(
                xf, ok=ok_f, voxel_um=self.voxel_um,
                conf_thr=self.q4_conf_thr, align_recto_90=self.q4_align_recto_90,
                min_angle_deg=self.q4_min_angle_deg,
            )
            th = est.theta_rad
            rot_act = th.abs() > 1.0e-5
            ir = torch.nonzero(rot_act, as_tuple=False).reshape(-1)
            ino = torch.nonzero(~rot_act, as_tuple=False).reshape(-1)
            if len(ir) > 0:
                thr = th[ir]
                p = int(self.q4_pad_px)
                im = self.q4_interp_mode
                xf_r = rotate_stack_inplane(xf[ir], thr, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border", interp_mode=im, zero_outside_ok=False)
                xr_r = rotate_stack_inplane(xr[ir], thr, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border", interp_mode=im, zero_outside_ok=False)
                rf_r = rotate_stack_inplane(rf[ir], thr, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border", interp_mode=im, zero_outside_ok=False) if rf is not None else None
                rr_r = rotate_stack_inplane(rr[ir], thr, ok=None, pad_px=p, pad_mode="reflect", padding_mode="border", interp_mode=im, zero_outside_ok=False) if rr is not None else None
                ok_r = rotate_mask_inplane(ok_f[ir], thr, pad_px=p)
                inv_el[ir] = _eval_subset(xf_r, xr_r, rf_r, rr_r, ok_r)
            if len(ino) > 0:
                inv_el[ino] = _eval_subset(xf[ino], xr[ino], (rf[ino] if rf is not None else None), (rr[ino] if rr is not None else None), ok_f[ino])
        else:
            inv_el = _eval_subset(xf, xr, rf, rr, ok_f)

        inv_full[idx_el] = inv_el
        if not bool(inv_full.any().item()):
            return ch, inv_full
        new_sign = torch.where(inv_full, -ch.sign, ch.sign)
        new_heights = ch.heights
        if self.fix_flipped_pitch_phase and self.apply_pitch_phase:
            p_shift = float(pitch_phase_offset(self.voxel_um))
            if abs(p_shift) >= 1.0e-6:
                # Reverse the pre-rescue `-p_shift * old_sign / cos_w` offset onto `-p_shift * new_sign / cos_w`.
                corr = (-2.0 * p_shift * new_sign[:, None, None] / ch.cos_w.clamp_min(0.45)) * ch.ok.float()
                new_heights = torch.where(inv_full[:, None, None], ch.heights + corr, ch.heights)
        return (
            SheetChartPass(
                R=ch.R, heights=new_heights, ok=ch.ok, cos_w=ch.cos_w,
                sign=new_sign, raw_25=ch.raw_25, diag=ch.diag,
            ),
            inv_full,
        )

    def _snap_heights(
        self,
        ch: SheetChartPass,
        dz_fwd: torch.Tensor | None,
        dz_scout: torch.Tensor | None = None,
        *,
        sign_override: torch.Tensor | None = None,
        pol_flipped: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if len(ch.heights) == 0:
            return ch.heights
        h_base = ch.heights
        if self.fix_flipped_pitch_phase and self.apply_pitch_phase and pol_flipped is not None and bool(pol_flipped.any().item()):
            p_shift = float(pitch_phase_offset(self.voxel_um))
            if abs(p_shift) >= 1.0e-6:
                sign_use_p = ch.sign if sign_override is None else sign_override
                corr = (-2.0 * p_shift * sign_use_p[:, None, None] / ch.cos_w.clamp_min(0.45)) * ch.ok.float()
                h_base = torch.where(pol_flipped.to(device=h_base.device)[:, None, None], h_base + corr, h_base)
        dz_eff: torch.Tensor | float = 0.0
        if dz_fwd is not None and abs(self.af_write_scale) >= 1e-6:
            dz_eff = self.af_write_scale * dz_fwd
        if dz_scout is not None and self.focal_scout_snap_scale > 1e-6:
            dz_eff = dz_eff + self.focal_scout_snap_scale * dz_scout
        if abs(self.fixed_height_shift) >= 1e-6:
            dz_eff = dz_eff + self.fixed_height_shift
        if isinstance(dz_eff, float) and abs(dz_eff) < 1e-6:
            return h_base
        if self.max_write_dz_perp > 0.0:
            lim_dz = float(self.max_write_dz_perp)
            if isinstance(dz_eff, torch.Tensor):
                dz_eff = dz_eff.clamp(-lim_dz, lim_dz)
            else:
                dz_eff = max(-lim_dz, min(lim_dz, float(dz_eff)))
        sign_use = ch.sign if sign_override is None else sign_override
        # Along physical verso->recto (`sign_use * n`), shifting by +dz_write moves height along R[2] by +(sign_use * dz_write)/cos
        # Match sheet_peel.py high_recall grazing floor (0.45) and pitch-phase lines above (avoid 16.4% compression at cos~0.46).
        delta_h = (sign_use[:, None, None] * dz_eff) / ch.cos_w.clamp_min(0.45)
        if self.max_write_delta_h > 0.0:
            lim_dh = float(self.max_write_delta_h)
            delta_h = delta_h.clamp(-lim_dh, lim_dh)
        if self.focal_scout_neighbor_clamp > 0.0 and len(h_base) >= 2:
            # Physical non-crossing guard: never snap a sheet across >frac of the gap to its adjacent sheet in R[2].
            k_sh = len(h_base)
            h_inf = torch.where(ch.ok, h_base, torch.full_like(h_base, float("nan")))
            dh_diff = h_inf.unsqueeze(0) - h_inf.unsqueeze(1)  # (K_src, K_dst, H, W): h[dst] - h[src]
            eye = torch.eye(k_sh, device=h_base.device, dtype=torch.bool).view(k_sh, k_sh, 1, 1)
            gap_pos = torch.where((~eye) & (dh_diff > 1.5), dh_diff, torch.full_like(dh_diff, 1.0e4)).amin(dim=1)
            gap_neg = torch.where((~eye) & (dh_diff < -1.5), -dh_diff, torch.full_like(dh_diff, 1.0e4)).amin(dim=1)
            lim_pos = float(self.focal_scout_neighbor_clamp) * gap_pos
            lim_neg = float(self.focal_scout_neighbor_clamp) * gap_neg
            delta_h = torch.minimum(delta_h, lim_pos)
            delta_h = torch.maximum(delta_h, -lim_neg)
        return h_base + delta_h * ch.ok.float()

    def _embed_core_192(
        self,
        core_192: torch.Tensor,
        ct_3d: torch.Tensor,
        *,
        orig_side: int = 256,
        pad_lo: int = 0,
    ) -> CropPrediction:
        if not bool(torch.isfinite(core_192).all().item()):
            raise FloatingPointError("Non-finite prediction encountered in PeelFirstAutoFocus3DPredictor")
        d, h, w = ct_3d.shape
        prob = torch.zeros((d, h, w), device=self.device, dtype=torch.float32)
        valid = torch.zeros((d, h, w), device=self.device, dtype=torch.float32)
        prob[32:224, 32:224, 32:224] = core_192
        valid[32:224, 32:224, 32:224] = (ct_3d[32:224, 32:224, 32:224] > 0).float()
        if orig_side != d:
            s0, s1 = int(pad_lo), int(pad_lo) + int(orig_side)
            prob = prob[s0:s1, s0:s1, s0:s1].contiguous()
            valid = valid[s0:s1, s0:s1, s0:s1].contiguous()
            eff_margin = min(self.core_margin, 16) if orig_side <= 128 else self.core_margin
            m = eff_margin if 2 * eff_margin < orig_side else 0
            if m > 0:
                mask = torch.zeros_like(valid, dtype=torch.bool)
                mask[m : orig_side - m, m : orig_side - m, m : orig_side - m] = True
                prob = prob.masked_fill(~mask, 0.0)
                valid = valid.masked_fill(~mask, 0.0)
        return CropPrediction(prob_dhw=prob, valid_dhw=valid)

    @torch.inference_mode()
    def predict_crop_multi(
        self,
        inp: CropInput,
        *,
        return_ablation_arms: bool = False,
        return_chiral_pair: bool = False,
        return_legibility_arms: bool = False,
        return_wave9_arms: bool = False,
        return_chiral_agreed_arms: bool = False,
        return_chiral_dual_arms: bool = False,
        return_chiral_preband_arms: bool = False,
    ) -> dict[str, CropPrediction]:
        """Run Peel-First v4 3D inference; supports compliant dynamic crops `C in [128, 256]` (e.g. `224^3` for >9.76um)."""
        d_in, h_in, w_in = inp.shape
        if not (d_in == h_in == w_in and 128 <= d_in <= 256):
            raise ValueError(f"PeelFirstAutoFocus3DPredictor expects cubic crop in [128, 256]^3, got {inp.shape}")
        def _pack_empty(cp: CropPrediction) -> dict[str, CropPrediction]:
            if return_ablation_arms:
                return {
                    f"{self.name}_{s}": cp
                    for s in ("no_af_p2", "no_af_chiral", "af_read_p2", "af_both_p2", "af_both_chiral", "af_both_p15", "af_both_p1")
                }
            if return_chiral_preband_arms:
                return {f"{self.name}_{suffix}": cp for suffix, _, _ in CHIRAL_PREBAND_ARM_SPECS}
            if return_chiral_dual_arms:
                return {f"{self.name}_{suffix}": cp for suffix, _, _ in CHIRAL_DUAL_ARM_SPECS}
            if return_chiral_agreed_arms:
                return {f"{self.name}_{suffix}": cp for suffix, _, _ in CHIRAL_AGREED_ARM_SPECS}
            if return_wave9_arms:
                return {f"{self.name}_{suffix}": cp for suffix, _, _ in WAVE9_ARM_SPECS}
            if return_legibility_arms:
                return {f"{self.name}_{suffix}": cp for suffix, _, _ in LEGIBILITY_ARM_SPECS}
            if return_chiral_pair:
                return {f"{self.name}_chiral_pure": cp, f"{self.name}_chiral_p12": cp}
            return {self.name: cp}

        # Relaxed empty-crop + empty-core guard BEFORE H2D copy:
        #   - `_embed_core_192` strictly sets `valid = (ct > 0)` inside `[32:224]^3` (for `d_in==256`) or
        #     `[m : d_in - m]^3` (for `d_in < 256`), and `0` outside, so when that valid core has zero
        #     non-zero voxels, `valid_dhw` is identically 0 everywhere (100% bit-exact valid-weighted output!).
        #   - `< 0.0005` (`0.05%`) keeps detached outer papyrus flakes while avoiding GPU work on empty air.
        if d_in == 256:
            core_m = 32
        else:
            eff_margin = min(self.core_margin, 16) if d_in <= 128 else self.core_margin
            core_m = eff_margin if (eff_margin > 0 and 2 * eff_margin < d_in) else 0
        core_ct = inp.ct_u8[core_m : d_in - core_m, core_m : d_in - core_m, core_m : d_in - core_m] if core_m > 0 else inp.ct_u8
        if (not core_ct.any()) or float((inp.ct_u8 > 0).mean()) < 0.0005:
            z = torch.zeros(inp.shape, device=self.device, dtype=torch.float32)
            return _pack_empty(CropPrediction(prob_dhw=z, valid_dhw=z))

        pad_lo = 0
        if d_in < 256:
            pad_lo = (256 - d_in) // 2
            buf = np.zeros((256, 256, 256), dtype=np.uint8)
            buf[pad_lo : pad_lo + d_in, pad_lo : pad_lo + d_in, pad_lo : pad_lo + d_in] = inp.ct_u8
            ct_t = torch.from_numpy(buf).to(self.device)
        else:
            ct_t = torch.from_numpy(np.ascontiguousarray(inp.ct_u8)).to(self.device)
        self.speed_stats["crops"] += 1

        inward_xyz: np.ndarray | None = None
        if inp.outward_zyx is not None:
            v_zyx = -np.asarray(inp.outward_zyx, dtype=np.float64)
            nrm = float(np.linalg.norm(v_zyx))
            if nrm > 1.0e-6:
                inward_xyz = (v_zyx / nrm)[::-1].copy()

        # 1. Surface fields: whitelisted M7 (+ optional M7-only 3D Gaussian low-pass) + 8-tile Hann AtlasMiniH
        ct_m7 = _gaussian_blur_3d_separable(ct_t, self.m7_blur_sigma) if self.m7_blur_sigma > 0.0 else ct_t
        m7_field = self.m7.predict_crop(ct_m7)
        atlas_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.atlas_model is not None:
            atlas_band, atlas_axes_xyz = predict_atlas_hann_grid(
                self.atlas_model, ct_t, starts=self.atlas_starts, tile_size=128, batch_size=self.atlas_batch_size
            )
            atlas_pair = (atlas_band, atlas_axes_xyz)
            peaks = ridge_enhance_band(atlas_band, bias=self.atlas_ridge_bias)
            surf_field = anchor_surface_field(
                m7_field, peaks, pool_k=self.anchor_pool_k, close_scale=self.anchor_close_scale
            )
        else:
            peaks = None
            surf_field = m7_field
        if getattr(self, "_low_vram_cuda", False):
            torch.cuda.empty_cache()

        aff_ridge: torch.Tensor | None = None
        aff_nrm_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        frame_field = surf_field
        if self.aff18_model is not None and self.aff18_mode != "off":
            aff_band, aff_gap, aff_nrm = predict_clean_aff18_tensors(self.aff18_model, ct_t)
            aff_nrm_pair = (aff_band, aff_nrm)
            aff_ridge = aff18_ridge_field(
                aff_band,
                aff_gap,
                k=7,
                bias=self.aff18_ridge_bias,
                smooth=self.aff18_smooth_ridge,
            )
            close_m7 = m7_field
            for ks, pd in (((1, 1, 5), (0, 0, 2)), ((1, 5, 1), (0, 2, 0)), ((5, 1, 1), (2, 0, 0))):
                close_m7 = F.max_pool3d(close_m7[None, None], ks, 1, pd)[0, 0]
            if self.aff18_mode == "union_dedup":
                frame_field = (
                    surf_field + 0.65 * aff_ridge * (1.0 - 0.85 * close_m7).clamp(0.0, 1.0)
                ).clamp(0.0, 1.5)
            elif self.aff18_mode == "anchor_dedup":
                supp_m7 = (1.0 - 0.90 * close_m7).clamp(0.0, 1.0)
                surf_field = (m7_field * (0.88 + 0.25 * aff_ridge) + 0.75 * aff_ridge * supp_m7).clamp(0.0, 1.5)
                frame_field = surf_field

        # 2. Discrete physical sheet extraction (primary + optional Clean-Aff18 union/dedup + aux + 90° fold frame!)
        R, R_fold, fold_ratio = dominant_frame_pair_xyz(frame_field, inward_xyz)
        cw = int(self.chart_width)
        scale_sq = (float(DEFAULT_CHART_WIDTH) / float(cw)) ** 2
        prim_kw: dict[str, Any] = {}
        if cw != DEFAULT_CHART_WIDTH:
            # Preserve exact primary M7 peak separation (radius=4 unless overridden) & physical sheet area thresholds!
            base_area = 0.012 if self.peel_mode == "high_recall" else 0.018
            base_cov = 0.025 if self.peel_mode == "high_recall" else 0.04
            prim_kw = {
                "peak_radius": (4 if self.primary_peak_radius is None else int(self.primary_peak_radius)),
                "min_area_frac": base_area * scale_sq,
                "min_cov_frac": base_cov * scale_sq,
            }
        elif self.primary_peak_radius is not None:
            prim_kw["peak_radius"] = int(self.primary_peak_radius)

        def _extract_frame_pass(frame_R: torch.Tensor, *, excl_axis: torch.Tensor | None = None) -> SheetChartPass:
            ex_kw: dict[str, Any] = {}
            if excl_axis is not None:
                ex_kw["exclude_axis_xyz"] = excl_axis
                ex_kw["exclude_abs_cos"] = 0.55
            p_main = extract_sheet_pass(
                ct_t,
                surf_field,
                frame_R,
                inward_xyz=inward_xyz,
                pitch_um=self.voxel_um,
                atlas=atlas_pair,
                width=cw,
                core=DEFAULT_CORE_SIZE,
                apply_pitch_phase=self.apply_pitch_phase,
                crest_lock=self.crest_lock,
                crest_lock_max_shift=self.crest_lock_max_shift,
                soft_crack_support=self.soft_crack_support,
                bridge_crack_px=self.bridge_crack_px,
                bridge_interior_holes=self.bridge_interior_holes,
                bridge_max_radius_px=self.bridge_max_radius_px,
                bridge_min_clearance_vx=self.bridge_min_clearance_vx,
                bridge_min_ct=self.bridge_min_ct,
                gate_meanshift=self.gate_meanshift,
                extrap_clamp_vx=self.extrap_clamp_vx,
                height_smooth_passes=self.height_smooth_passes,
                peel_mode=self.peel_mode,
                **ex_kw,
                **prim_kw,
            )
            if self.aff18_mode == "union_dedup" and aff_ridge is not None:
                p_aff = extract_sheet_pass(
                    ct_t,
                    aff_ridge,
                    frame_R,
                    inward_xyz=inward_xyz,
                    pitch_um=self.voxel_um,
                    atlas=aff_nrm_pair,
                    width=cw,
                    core=DEFAULT_CORE_SIZE,
                    apply_pitch_phase=self.apply_pitch_phase,
                    crest_lock=self.crest_lock,
                    crest_lock_max_shift=self.crest_lock_max_shift,
                    soft_crack_support=self.soft_crack_support,
                    bridge_crack_px=self.bridge_crack_px,
                    bridge_interior_holes=self.bridge_interior_holes,
                    bridge_max_radius_px=self.bridge_max_radius_px,
                    bridge_min_clearance_vx=self.bridge_min_clearance_vx,
                    bridge_min_ct=self.bridge_min_ct,
                    gate_meanshift=self.gate_meanshift,
                    extrap_clamp_vx=self.extrap_clamp_vx,
                    height_smooth_passes=self.height_smooth_passes,
                    peel_mode="standard",
                    peak_radius=self.aff18_peak_radius,
                    min_area_frac=0.018 * scale_sq,
                    min_cov_frac=0.030 * scale_sq,
                    **ex_kw,
                )
                return merge_and_dedup_sheet_passes(
                    p_main,
                    p_aff,
                    merge_dist_vx=self.sheet_merge_dist_vx,
                    dedup_dist_vx=self.sheet_dedup_dist_vx,
                    min_keep_px=self.sheet_min_keep_px,
                )
            if self.aff18_mode == "anchor_dedup":
                return merge_and_dedup_sheet_passes(
                    p_main,
                    None,
                    merge_dist_vx=self.sheet_merge_dist_vx,
                    dedup_dist_vx=self.sheet_dedup_dist_vx,
                    min_keep_px=self.sheet_min_keep_px,
                )
            return p_main

        primary = _extract_frame_pass(R)
        self.speed_stats["interior_hole_px_bridged"] += int(primary.diag.get("interior_hole_px_bridged", 0))
        aux: SheetChartPass | None = None
        if self.use_aux_pass and peaks is not None:
            aux_w = max(256, cw)
            aux_area = 0.009 if self.peel_mode == "high_recall" else 0.013
            aux_cov = 0.018 if self.peel_mode == "high_recall" else 0.027
            aux_raw = extract_sheet_pass(
                ct_t,
                peaks,
                R,
                inward_xyz=inward_xyz,
                pitch_um=self.voxel_um,
                atlas=atlas_pair,
                width=aux_w,
                core=DEFAULT_CORE_SIZE,
                apply_pitch_phase=self.apply_pitch_phase,
                crest_lock=self.crest_lock,
                crest_lock_max_shift=self.crest_lock_max_shift,
                soft_crack_support=self.soft_crack_support,
                bridge_crack_px=self.bridge_crack_px,
                gate_meanshift=self.gate_meanshift,
                extrap_clamp_vx=self.extrap_clamp_vx,
                height_smooth_passes=self.height_smooth_passes,
                peak_radius=self.aux_peak_radius,
                min_area_frac=aux_area,
                min_cov_frac=aux_cov,
                peel_mode=self.peel_mode,
            )
            aux_margin = max(0, (aux_w - cw) // 2)
            aux = crop_chart_pass(aux_raw, margin=aux_margin) if aux_margin > 0 else aux_raw
            self.speed_stats["aux_sheets_raw"] += int(len(aux.heights))
            if len(aux.heights) == 0:
                aux = None
            elif self.aux_dropout_only and len(primary.heights) > 0:
                # Filter out aux sheets that are completely shadowed by existing primary M7 sheets
                # (where `fade = clamp((dp - aux_radius)/0.9, 0, 1) == 0` in projection!).
                aux = self._filter_aux_dropout_only(primary, aux, side=len(ct_t))
            if aux is not None:
                self.speed_stats["aux_sheets_kept"] += int(len(aux.heights))

        fold_pass: SheetChartPass | None = None
        if self.adaptive_dual_frame and fold_ratio >= self.dual_frame_ratio:
            cand_fold = _extract_frame_pass(R_fold, excl_axis=R[2])
            self.speed_stats["interior_hole_px_bridged"] += int(cand_fold.diag.get("interior_hole_px_bridged", 0))
            if len(cand_fold.heights) > 0:
                fold_pass = cand_fold

        if len(primary.heights) == 0 and aux is None and fold_pass is None:
            z_core = torch.zeros((192, 192, 192), device=self.device, dtype=torch.float32)
            return _pack_empty(self._embed_core_192(z_core, ct_t, orig_side=d_in, pad_lo=pad_lo))

        # 2b. Optional air-gap-immune grazing chiral polarity rescue (Z7_c45) + optional high-cos blank-vetoed tier
        chiral_fl_p: torch.Tensor | None = None
        chiral_fl_a: torch.Tensor | None = None
        chiral_fl_f: torch.Tensor | None = None
        if self.chiral_pol_rescue_cos_thr > 0.0 or self.chiral_pol_high_cos_mode != "off":
            def _maybe_chiral_pol(ch_p: SheetChartPass | None) -> tuple[SheetChartPass | None, torch.Tensor | None]:
                if ch_p is None or len(ch_p.heights) == 0:
                    return ch_p, None
                k_sh_c = len(ch_p.heights)
                iac_c = ch_p.diag.get("inward_abs_cos")
                has_iac = isinstance(iac_c, torch.Tensor) and len(iac_c) == k_sh_c
                if inward_xyz is None or self.chiral_pol_rescue_cos_thr >= 1.0 or not has_iac:
                    elig_graz = (
                        torch.ones((k_sh_c,), device=self.device, dtype=torch.bool)
                        if self.chiral_pol_rescue_cos_thr > 0.0
                        else torch.zeros((k_sh_c,), device=self.device, dtype=torch.bool)
                    )
                else:
                    elig_graz = (
                        iac_c.to(self.device) < float(self.chiral_pol_rescue_cos_thr)
                        if self.chiral_pol_rescue_cos_thr > 0.0
                        else torch.zeros((k_sh_c,), device=self.device, dtype=torch.bool)
                    )
                ch_cur, fl_graz = self._detect_chiral_polarity_flips(ch_p, eligible_mask=elig_graz)
                self.speed_stats["chiral_pol_flips_graz"] = int(self.speed_stats.get("chiral_pol_flips_graz", 0)) + int(fl_graz.sum().item())
                fl_tot = fl_graz
                if self.chiral_pol_high_cos_mode != "off":
                    elig_hi = ~elig_graz
                    if bool(elig_hi.any().item()):
                        if self.chiral_pol_high_cos_mode == "strict":
                            hi_kw = dict(min_rev_px=60, max_fwd_px=8, min_rev_energy=80.0, energy_ratio=5.0, p_hi_g=0.45, p_hi_each=0.35, p_lo_g=0.14)
                        else:
                            hi_kw = dict(min_rev_px=45, max_fwd_px=10, min_rev_energy=55.0, energy_ratio=4.0, p_hi_g=0.40, p_hi_each=0.30, p_lo_g=0.15)
                        ch_cur, fl_hi = self._detect_chiral_polarity_flips(ch_cur, eligible_mask=elig_hi, **hi_kw)
                        self.speed_stats["chiral_pol_flips_high_cos"] = int(self.speed_stats.get("chiral_pol_flips_high_cos", 0)) + int(fl_hi.sum().item())
                        fl_tot = fl_tot | fl_hi
                return ch_cur, fl_tot

            p_resc, chiral_fl_p = _maybe_chiral_pol(primary)
            assert p_resc is not None
            primary = p_resc
            aux, chiral_fl_a = _maybe_chiral_pol(aux)
            fold_pass, chiral_fl_f = _maybe_chiral_pol(fold_pass)

        # 3. Prepare oriented stacks once per pass (21-layer legacy bit-exact, or 25-layer when focal scout active!)
        stack_depth = 25 if self.focal_scout_offsets else 21
        need_raw = self._has_raw_ct200
        prim_st = (
            self._prepare_oriented_stacks(primary, depth=stack_depth, return_raw=need_raw)
            if len(primary.heights) > 0
            else None
        )
        aux_st = (
            self._prepare_oriented_stacks(aux, depth=stack_depth, return_raw=need_raw)
            if (aux is not None and len(aux.heights) > 0)
            else None
        )
        fold_st = (
            self._prepare_oriented_stacks(fold_pass, depth=stack_depth, return_raw=need_raw)
            if (fold_pass is not None and len(fold_pass.heights) > 0)
            else None
        )

        def _project_arm(
            p_sc: dict[str, torch.Tensor | None] | None,
            a_sc: dict[str, torch.Tensor | None] | None,
            f_sc: dict[str, torch.Tensor | None] | None,
            *,
            snap_h: bool,
            mode: PhotometryMode,
            zero_vx: float | None = None,
            tone_curve_tau: float | None = None,
        ) -> CropPrediction:
            zv = self.zero_vx if zero_vx is None else float(zero_vx)
            use_d3d = (
                self.direct3d_mode != "off"
                and p_sc is not None
                and p_sc.get("p_ink_3d") is not None
                and len(primary.heights) > 0
            )
            do_shift = (
                snap_h
                or (abs(self.fixed_height_shift) >= 1e-6)
                or self.focal_scout_snap_heights
                or (self.fix_flipped_pitch_phase and self.apply_pitch_phase)
            )
            main_ink_3d_arg: torch.Tensor | None = None
            main_sign_arg: torch.Tensor | None = None
            if p_sc is not None and len(primary.heights) > 0:
                if use_d3d:
                    # DepthField 3D ink volume is indexed strictly relative to UNSNAPPED `primary.heights`
                    # (never double-shift with `_snap_heights`!).
                    hp = primary.heights
                    main_ink_3d_arg = p_sc["p_ink_3d"]
                    es_p = p_sc.get("eff_sign")
                    main_sign_arg = primary.sign if es_p is None else es_p
                else:
                    hp = (
                        self._snap_heights(
                            primary,
                            p_sc["dz_fwd"] if snap_h else None,
                            dz_scout=p_sc["dz_scout"] if self.focal_scout_snap_heights else None,
                            sign_override=p_sc.get("eff_sign"),
                            pol_flipped=p_sc.get("pol_flipped"),
                        )
                        if do_shift
                        else primary.heights
                    )
                ink_p = self._fuse_sheet_photometry(
                    primary, p_sc, heights_use=hp, mode=mode, tone_curve_tau=tone_curve_tau
                )
            else:
                hp = primary.heights
                ink_p = primary.heights
            aux_arg = None
            if aux is not None and a_sc is not None and len(aux.heights) > 0:
                ha = (
                    self._snap_heights(
                        aux,
                        a_sc["dz_fwd"] if snap_h else None,
                        dz_scout=a_sc["dz_scout"] if self.focal_scout_snap_heights else None,
                        sign_override=a_sc.get("eff_sign"),
                        pol_flipped=a_sc.get("pol_flipped"),
                    )
                    if do_shift
                    else aux.heights
                )
                ink_a = self._fuse_sheet_photometry(
                    aux, a_sc, heights_use=ha, mode=mode, tone_curve_tau=tone_curve_tau
                )
                aux_arg = (aux.R, ha, aux.ok, aux.cos_w, ink_a)
            fold_arg = None
            if fold_pass is not None and f_sc is not None and len(fold_pass.heights) > 0:
                hf = (
                    self._snap_heights(
                        fold_pass,
                        f_sc["dz_fwd"] if snap_h else None,
                        dz_scout=f_sc["dz_scout"] if self.focal_scout_snap_heights else None,
                        sign_override=f_sc.get("eff_sign"),
                        pol_flipped=f_sc.get("pol_flipped"),
                    )
                    if do_shift
                    else fold_pass.heights
                )
                ink_f = self._fuse_sheet_photometry(
                    fold_pass, f_sc, heights_use=hf, mode=mode, tone_curve_tau=tone_curve_tau
                )
                fold_arg = (fold_pass.R, hf, fold_pass.ok, fold_pass.cos_w, ink_f)
            core_192 = project_charts_to_core_192(
                primary.R,
                hp,
                primary.ok,
                primary.cos_w,
                ink_p,
                main_ink_3d=main_ink_3d_arg,
                main_sign=main_sign_arg,
                direct3d_mode=(self.direct3d_mode if main_ink_3d_arg is not None else "direct3d"),
                direct3d_z_bounds=self._direct3d_z_bounds,
                aux_tuple=aux_arg,
                fold_tuple=fold_arg,
                flat_vx=self.flat_vx,
                zero_vx=zv,
                voronoi_margin_vx=self.voronoi_margin_vx,
                voronoi_ramp_vx=self.voronoi_ramp_vx,
                voronoi_sep_lo_vx=self.voronoi_sep_lo_vx,
                voronoi_sep_hi_vx=self.voronoi_sep_hi_vx,
                aux_amp=self.aux_amp,
                aux_radius=self.aux_radius,
                adaptive_aux_amp=self.adaptive_aux_amp,
                dropout_aux_amp=self.dropout_aux_amp,
            )
            return self._embed_core_192(core_192, ct_t, orig_side=d_in, pad_lo=pad_lo)

        # No-umbilicus polarity safety fallback: when `inward_xyz is None` and AutoFocus3D/DepthField is active,
        # automatically enable polarity rescue for this crop even if `self.af_polarity_rescue=False`.
        has_any_focus = (
            (self.focus is not None) or (self.write_focus is not None) or self.use_depth_field_writeback
        )
        has_focus_runner = self.use_autofocus or self.use_depth_field_writeback
        pol_rescue_ovr: bool | None = (
            True
            if (self.auto_no_umbilicus_pol_rescue and inward_xyz is None and has_focus_runner and has_any_focus)
            else None
        )

        def _pol_kwargs(ch: SheetChartPass | None, chiral_fl: torch.Tensor | None) -> dict[str, Any]:
            if ch is None or len(ch.heights) == 0 or not (has_focus_runner and has_any_focus):
                return {"polarity_rescue_override": pol_rescue_ovr}
            has_cf = chiral_fl is not None and len(chiral_fl) == len(ch.heights) and bool(chiral_fl.any().item())
            if pol_rescue_ovr:
                if has_cf:
                    # Exclude sheets already flipped in Step 2b so AF cannot undo chiral rescue!
                    rem = ~chiral_fl.to(device=self.device, dtype=torch.bool)
                    if bool(rem.any().item()):
                        return {"polarity_rescue_override": False, "polarity_rescue_mask": rem}
                    return {"polarity_rescue_override": False}
                return {"polarity_rescue_override": True}
            if self.grazing_polarity_cos_thr <= 0.0 or inward_xyz is None:
                return {"polarity_rescue_override": None}
            iac = ch.diag.get("inward_abs_cos")
            if not isinstance(iac, torch.Tensor) or len(iac) != len(ch.heights):
                return {"polarity_rescue_override": None}
            g_mask = iac.to(device=self.device) < float(self.grazing_polarity_cos_thr)
            if has_cf:
                g_mask = g_mask & (~chiral_fl.to(device=self.device, dtype=torch.bool))
            if not bool(g_mask.any().item()):
                return {"polarity_rescue_override": None}
            return {"polarity_rescue_override": None, "polarity_rescue_mask": g_mask}

        if not return_ablation_arms:
            p_sc = (
                self._score_oriented_stacks(
                    prim_st[0],
                    prim_st[1],
                    primary.sign,
                    run_af=self.use_autofocus,
                    ok_oriented=prim_st[2],
                    raw_fwd_21=(prim_st[3] if need_raw else None),
                    raw_rev_21=(prim_st[4] if need_raw else None),
                    **_pol_kwargs(primary, chiral_fl_p),
                )
                if prim_st
                else None
            )
            a_sc = (
                self._score_oriented_stacks(
                    aux_st[0],
                    aux_st[1],
                    aux.sign,
                    run_af=self.use_autofocus,
                    ok_oriented=aux_st[2],
                    raw_fwd_21=(aux_st[3] if need_raw else None),
                    raw_rev_21=(aux_st[4] if need_raw else None),
                    run_scout_override=(False if self.aux_fast else None),
                    rot_tta_override=(1 if self.aux_fast else None),
                    **_pol_kwargs(aux, chiral_fl_a),
                )
                if (aux is not None and aux_st)
                else None
            )
            f_sc = (
                self._score_oriented_stacks(
                    fold_st[0],
                    fold_st[1],
                    fold_pass.sign,
                    run_af=self.use_autofocus,
                    ok_oriented=fold_st[2],
                    raw_fwd_21=(fold_st[3] if need_raw else None),
                    raw_rev_21=(fold_st[4] if need_raw else None),
                    **_pol_kwargs(fold_pass, chiral_fl_f),
                )
                if (fold_pass is not None and fold_st)
                else None
            )
            if return_chiral_preband_arms:
                return {
                    f"{self.name}_{suffix}": _project_arm(
                        p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode=mode, tone_curve_tau=tau
                    )
                    for suffix, mode, tau in CHIRAL_PREBAND_ARM_SPECS
                }
            if return_chiral_dual_arms:
                return {
                    f"{self.name}_{suffix}": _project_arm(
                        p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode=mode, tone_curve_tau=tau
                    )
                    for suffix, mode, tau in CHIRAL_DUAL_ARM_SPECS
                }
            if return_chiral_agreed_arms:
                return {
                    f"{self.name}_{suffix}": _project_arm(
                        p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode=mode, tone_curve_tau=tau
                    )
                    for suffix, mode, tau in CHIRAL_AGREED_ARM_SPECS
                }
            if return_wave9_arms:
                return {
                    f"{self.name}_{suffix}": _project_arm(
                        p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode=mode, tone_curve_tau=tau
                    )
                    for suffix, mode, tau in WAVE9_ARM_SPECS
                }
            if return_legibility_arms:
                return {
                    f"{self.name}_{suffix}": _project_arm(
                        p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode=mode, tone_curve_tau=tau
                    )
                    for suffix, mode, tau in LEGIBILITY_ARM_SPECS
                }
            if return_chiral_pair:
                return {
                    f"{self.name}_chiral_pure": _project_arm(
                        p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode="chiral_pure"
                    ),
                    f"{self.name}_chiral_p12": _project_arm(
                        p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode="chiral_p12"
                    ),
                }
            return {
                self.name: _project_arm(
                    p_sc, a_sc, f_sc, snap_h=self.snap_heights_with_af, mode=self.photometry_mode
                )
            }

        # Single-pass 7-arm scientific ablation sharing M7 + AtlasMiniH + discrete peel!
        p_noaf = self._score_oriented_stacks(prim_st[0], prim_st[1], primary.sign, run_af=False, ok_oriented=prim_st[2], raw_fwd_21=(prim_st[3] if need_raw else None), raw_rev_21=(prim_st[4] if need_raw else None)) if prim_st else None
        a_noaf = self._score_oriented_stacks(aux_st[0], aux_st[1], aux.sign, run_af=False, ok_oriented=aux_st[2], raw_fwd_21=(aux_st[3] if need_raw else None), raw_rev_21=(aux_st[4] if need_raw else None)) if (aux is not None and aux_st) else None
        f_noaf = self._score_oriented_stacks(fold_st[0], fold_st[1], fold_pass.sign, run_af=False, ok_oriented=fold_st[2], raw_fwd_21=(fold_st[3] if need_raw else None), raw_rev_21=(fold_st[4] if need_raw else None)) if (fold_pass is not None and fold_st) else None
        p_af = self._score_oriented_stacks(prim_st[0], prim_st[1], primary.sign, run_af=True, ok_oriented=prim_st[2], raw_fwd_21=(prim_st[3] if need_raw else None), raw_rev_21=(prim_st[4] if need_raw else None), **_pol_kwargs(primary, chiral_fl_p)) if (prim_st and has_any_focus) else p_noaf
        a_af = self._score_oriented_stacks(aux_st[0], aux_st[1], aux.sign, run_af=True, ok_oriented=aux_st[2], raw_fwd_21=(aux_st[3] if need_raw else None), raw_rev_21=(aux_st[4] if need_raw else None), **_pol_kwargs(aux, chiral_fl_a)) if (aux is not None and aux_st and has_any_focus) else a_noaf
        f_af = self._score_oriented_stacks(fold_st[0], fold_st[1], fold_pass.sign, run_af=True, ok_oriented=fold_st[2], raw_fwd_21=(fold_st[3] if need_raw else None), raw_rev_21=(fold_st[4] if need_raw else None), **_pol_kwargs(fold_pass, chiral_fl_f)) if (fold_pass is not None and fold_st and has_any_focus) else f_noaf

        return {
            f"{self.name}_no_af_p2": _project_arm(p_noaf, a_noaf, f_noaf, snap_h=False, mode="p2_shares"),
            f"{self.name}_no_af_chiral": _project_arm(p_noaf, a_noaf, f_noaf, snap_h=False, mode="chiral_pure"),
            f"{self.name}_af_read_p2": _project_arm(p_af, a_af, f_af, snap_h=False, mode="p2_shares"),
            f"{self.name}_af_both_p2": _project_arm(p_af, a_af, f_af, snap_h=True, mode="p2_shares"),
            f"{self.name}_af_both_chiral": _project_arm(p_af, a_af, f_af, snap_h=True, mode="chiral_pure"),
            f"{self.name}_af_both_p15": _project_arm(p_af, a_af, f_af, snap_h=True, mode="p15_shares"),
            f"{self.name}_af_both_p1": _project_arm(p_af, a_af, f_af, snap_h=True, mode="p1_shares"),
        }

    @torch.inference_mode()
    def predict_crop(self, inp: CropInput) -> CropPrediction:
        return self.predict_crop_multi(inp, return_ablation_arms=False)[self.name]


__all__ = [
    "BORDER_PAD_MODES",
    "BackboneEntry",
    "BorderPadMode",
    "CHIRAL_AGREE_MODES",
    "CHIRAL_AGREED_ARM_SPECS",
    "CHIRAL_AGREED_EXPONENTS",
    "CHIRAL_DUAL_ARM_SPECS",
    "CHIRAL_DUAL_EXPONENTS",
    "CHIRAL_P100_PREBAND_SPECS",
    "CHIRAL_PREBAND_ARM_SPECS",
    "DIRECT3D_MODES",
    "Direct3DMode",
    "FOCAL_SCOUT_MODES",
    "LEGIBILITY_ARM_SPECS",
    "PEEL_MODES",
    "PHOTOMETRY_MODES",
    "PeelFirstAutoFocus3DPredictor",
    "PeelMode",
    "RECAL_MODES",
    "WAVE9_ARM_SPECS",
    "parse_focal_scout_offsets",
    "recalibrate_prob_with_mode",
    "reflect_pad_slab_edt",
]
