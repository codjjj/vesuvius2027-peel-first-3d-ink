#!/usr/bin/env python3
"""Wave-21 Direct-3D On-Sheet Ink Field Trainer (`ParankeResUNet3D` + Boltzmann MIL + ±10% 3D Scale Jitter).

Breaks the "blind scalar AutoFocus3D + 2D ink collapse + `_snap_heights` 1/cos_w blow-up" ceiling by
training a true 3D depth-resolved on-sheet ink volume `ink_logits_3d (B, 1, 16, H, W)` (`z in [-7.5..+7.5]`)
across ALL 15.5k legal shards (ZERO contradictory `fo=0` labels!) with 4 mutually reinforcing objectives:

  1. `L_dk_3d` (Measured `Dreamskid`, `has_face_offset == True`):
     Exact sharp raised-cosine 3D single-sheet target (`flat=0.5, zero=2.0 vx` -> `~25 um` FWHM!) centered
     at scale-corrected `z_true = (face_offset - d_jitter) * scale_s`, plus confirmed background = `t_lo`
     across all 16 slices.
  2. `L_mil_2d` (ALL 15.5k Legal Shards, ZERO `fo=0` lie!):
     Self-attentive Boltzmann MIL 2D readout `sum_d softmax(ink_logits_3d / tau) * ink_logits_3d` (`tau=0.5`):
       - Exact zero bias on uniform background (`f(c,...,c) == c`),
       - Zero dilution when 14/16 off-recto planes are suppressed to `t_lo`!
     Supervised with label-smoothed BCE + soft Dice + online hard-negative mining.
  3. `L_sharp_3d` (Unmeasured Forward Ink Pixels across ALL 14.7k Extra Shards):
     Locates detached peak `d* = z_coords[argmax_d(ink_logits_3d)]` and suppresses off-peak planes
     `|z - d*| >= 3.0 vx` toward `t_lo` (forbids multi-sheet cross-bleed without assuming `fo=0`!).
  4. `L_ink3d_equiv` (Direct 3D Ink Volume Shift Equivariance across ALL Non-Blank Shards):
     Samples a reflection-free shifted view `x_eq` at `d_jitter + delta_eq` (same `scale_s` & polarity),
     shifts `p_3d(x_a)` along depth by `(-delta_eq if fwd else +delta_eq) * scale_s`, and minimizes L1
     between `p_3d(x_eq)` and `shift(p_3d(x_a))` strictly on valid interior overlapping slices (`valid_2d & valid_2d_eq`).
  5. `L_neg_3d` (Blank, Reversed, and Confirmed Background):
     Suppresses ALL 16 depth slices to `t_lo` (recto-only, zero verso bleed, ultra-clean `PHerc0800_blank`).
  6. **3D Isotropic Physical-Scale Jitter (`scale_s in [0.88, 1.12]`):**
     Resamples `(D, H, W)` jointly in 3D so one fixed model natively spans `7.91 um`, `8.640 um`, and `9.362 um`!
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence


def _early_py_overlay(argv: list[str]) -> str:
    for i, tok in enumerate(argv):
        if tok == "--py-overlay" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--py-overlay="):
            return tok.split("=", 1)[1]
    return os.environ.get("VESUVIUS_PY_OVERLAY", "")


OVERLAY = _early_py_overlay(sys.argv[1:])
if OVERLAY and os.path.isdir(OVERLAY) and OVERLAY not in sys.path:
    sys.path.insert(0, OVERLAY)

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from train_autofocus3d_v3_lpai import (
    HELDOUT_AND_LOCKBOX_SCROLLS,
    _atomic_write_json,
)
from train_nestor_af_lpai import (
    apply_crack_void_aug,
    assert_train_ckpt_compliant,
    filter_shard_sources,
    resolve_shard_sources,
)
from train_paranke_depth_field_lpai import (
    DistributedPoolBalancedSampler,
    _online_hard_neg_bce,
    _write_disclosure_csv,
    deterministic_holdout_split,
    guard_and_disclose_shard_with_margin,
)
from vesuvius3d.eval.metrics import fpr_at_recall, tie_aware_auc
from vesuvius3d.geometry.sheet_peel import slab_profile_kernel
from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu
from vesuvius3d.readers.koine_planar import fast_mad
from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D, load_paranke_resunet3d
from vesuvius3d.reserved_guard import assert_shard_npz_allowed, load_eligible_scrolls
from vesuvius3d.train.dataset import CLASS_IGNORE, CLASS_INK, CLASS_SHEET_BG, TarShardRef


# --------------------------------------------------------------------------- Pure Geometry & 3D Helpers


def resample_depth_scaled_safe(
    vol_khw: torch.Tensor,
    shift_layers: float,
    out_layers: int,
    *,
    scale_s: float = 1.0,
    z_lo_valid: int = 0,
    z_hi_valid: int | None = None,
) -> torch.Tensor:
    """Resample `(K, H, W)` at `center + shift_layers + z_out / scale_s` (reflection-safe at bounds).

    Physical scale sign proof:
      - If true ink sits at `z_in = center + fo`, it appears at output coordinate `z_out` where
        `shift_layers + z_out / scale_s = fo`  ==>  `z_out = (fo - shift_layers) * scale_s`.
      - When `scale_s = 0.92` (`8.64 / 9.362`), spacing `1 / 0.92 = 1.087` simulates coarser `9.362 um`!
    """
    k_in = int(vol_khw.shape[0])
    lo = max(0, int(z_lo_valid))
    hi = (k_in - 1) if z_hi_valid is None else min(k_in - 1, int(z_hi_valid))
    if hi <= lo:
        lo, hi = 0, k_in - 1
    center_in = 0.5 * float(k_in - 1)
    half_out = 0.5 * float(out_layers - 1)
    inv_s = 1.0 / max(float(scale_s), 0.25)
    coords = torch.linspace(-half_out, half_out, out_layers, dtype=torch.float32) * inv_s + center_in + float(shift_layers)

    span = float(hi - lo)
    if span > 0.0:
        rel = coords - float(lo)
        period = 2.0 * span
        mod = torch.remainder(rel, period)
        coords = torch.where(mod > span, period - mod, mod) + float(lo)
        coords = coords.clamp(float(lo), float(hi))
    else:
        coords = coords.clamp(0.0, float(k_in - 1))

    i0 = coords.floor().long().clamp(0, k_in - 1)
    i1 = (i0 + 1).clamp(0, k_in - 1)
    frac = (coords - i0.float()).view(out_layers, 1, 1)
    return (1.0 - frac) * vol_khw[i0] + frac * vol_khw[i1]


def shift_volume_depth_1d(
    vol_b1dhw: torch.Tensor,
    delta_out_vox: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift a `(B, 1, D, H, W)` 3D volume along depth by `+delta_out_vox (B,)` via linear interpolation.

    If a feature in `vol` sits at `z_a`, it moves to `z_b = z_a + delta_out_vox` in the shifted output,
    i.e., `out[..., z_b] = vol[..., z_b - delta_out_vox]`.
    Returns `(shifted (B, 1, D, H, W), interior_valid (B, 1, D, 1, 1))` where `z_b - delta` stays inside `[0, D-1]`.
    """
    b, _, d, h, w = vol_b1dhw.shape
    dev = vol_b1dhw.device
    base_idx = torch.arange(d, device=dev, dtype=torch.float32).view(1, d)  # (1, D)
    src_idx = base_idx - delta_out_vox.float().view(b, 1)  # (B, D)
    in_bounds = (src_idx >= 0.0) & (src_idx <= float(d - 1))
    src_c = src_idx.clamp(0.0, float(d - 1) - 1.0e-5)
    i0 = src_c.floor().long().clamp(0, d - 2)
    i1 = i0 + 1
    frac = (src_c - i0.float()).view(b, 1, d, 1, 1)

    idx0 = i0.view(b, 1, d, 1, 1).expand(b, 1, d, h, w)
    idx1 = i1.view(b, 1, d, 1, 1).expand(b, 1, d, h, w)
    v0 = vol_b1dhw.float().gather(2, idx0)
    v1 = vol_b1dhw.float().gather(2, idx1)
    shifted = (1.0 - frac) * v0 + frac * v1
    return shifted, in_bounds.view(b, 1, d, 1, 1)


def boltzmann_mil_pool_3d(ink_logits_3d: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """Self-attentive Boltzmann MIL depth pooling (`(B,1,D,H,W) -> (B,1,H,W)`): exact 0 bias on uniform bg!"""
    w = (ink_logits_3d.float() / float(tau)).softmax(dim=2)
    return (ink_logits_3d.float() * w).sum(dim=2)


def compute_direct3d_losses(
    out: Mapping[str, torch.Tensor],
    *,
    y_ink: torch.Tensor,
    valid_2d: torch.Tensor,
    valid_depth_2d: torch.Tensor,
    has_face_offset: torch.Tensor,
    dz_target: torch.Tensor,
    dz_valid: torch.Tensor,
    is_packed: torch.Tensor,
    is_blank: torch.Tensor,
    is_reversed: torch.Tensor,
    scale_s: torch.Tensor,
    d_jitter: torch.Tensor | None = None,
    is_crack: torch.Tensor | None = None,
    target_lo: float = 0.225,
    target_hi: float = 0.775,
    flat_vx: float = 0.50,
    zero_vx: float = 2.00,
    sharp_off_dist: float = 3.0,
    packed_weight: float = 2.0,
    w_mil_2d: float = 1.0,
    w_hard_neg: float = 0.80,
    w_dk_3d: float = 1.25,
    w_sharp_3d: float = 0.35,
    w_equiv_3d: float = 0.60,
    w_bg_3d: float = 0.50,
    blank_neg_weight: float = 1.25,
    rev_neg_weight: float = 0.45,
    out_eq: Mapping[str, torch.Tensor] | None = None,
    eq_indices: torch.Tensor | None = None,
    delta_eq: torch.Tensor | None = None,
    valid_depth_2d_eq: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Non-contradictory 5-term Direct-3D on-sheet ink field loss (100% DDP reducer-safe)."""
    ink_2d = out["ink_logit_2d"].float()  # (B, 1, H, W) — Boltzmann MIL readout of ink_logits_3d
    ink_3d = out["ink_logits_3d"].float()  # (B, 1, 16, H, W)
    # Detach shared 2D anchor `base_anchor` on off-sheet suppression planes so 14 off-sheet negative targets
    # NEVER drag down the pretrained 2D ink anchor `A` (gradient flows purely into `ink3d_delta`!).
    if ("base_anchor" in out) and ("ink3d_delta" in out):
        ink_3d_off = out["base_anchor"].float().detach() + out["ink3d_delta"].float()
    else:
        ink_3d_off = ink_3d
    # Touch active 3D & MIL heads only (unused depth_attn_head & pol_head are frozen with requires_grad=False!)
    zero = 0.0 * (ink_2d.sum() + ink_3d.sum() + ink_3d_off.sum())
    if out_eq is not None:
        zero = zero + 0.0 * (out_eq["ink_logit_2d"].float().sum() + out_eq["ink_logits_3d"].float().sum())

    b, _, d, h, w = ink_3d.shape
    dev = ink_3d.device
    z_coords = torch.linspace(-7.5, 7.5, d, device=dev, dtype=torch.float32).view(1, 1, d, 1, 1)

    v2 = valid_2d.bool().view(b, 1, h, w)
    vd2 = valid_depth_2d.bool().view(b, 1, h, w)
    y2 = y_ink.float().view(b, 1, h, w)
    is_blk_4 = is_blank.bool().view(b, 1, 1, 1)
    is_rev_4 = is_reversed.bool().view(b, 1, 1, 1)
    has_fo_4 = has_face_offset.bool().view(b, 1, 1, 1)
    dz_v_4 = dz_valid.bool().view(b, 1, h, w)

    is_fwd_ink = v2 & (~is_blk_4) & (~is_rev_4)
    is_blk_m = v2 & is_blk_4
    is_rev_m = v2 & (~is_blk_4) & is_rev_4

    # 1. L_mil_2d across ALL forward ink tiles (ZERO fo=0 lie!)
    l_mil2d = zero
    l_hn = zero
    if bool(is_fwd_ink.any().item()):
        y_sm = float(target_lo) + (float(target_hi) - float(target_lo)) * y2
        bce_m = F.binary_cross_entropy_with_logits(ink_2d, y_sm, reduction="none")
        pos_w = torch.where(y2 > 0.5, torch.full_like(y2, 1.25), torch.ones_like(y2))
        l_bce = (bce_m * pos_w * is_fwd_ink.float()).sum() / (pos_w * is_fwd_ink.float()).sum().clamp_min(1.0)

        p_cal = ((torch.sigmoid(ink_2d) - float(target_lo)) / max(float(target_hi) - float(target_lo), 1e-4)).clamp(0.0, 1.0)
        mf = is_fwd_ink.float()
        inter = (p_cal * y2 * mf).sum(dim=(1, 2, 3))
        denom = (p_cal * mf).sum(dim=(1, 2, 3)) + (y2 * mf).sum(dim=(1, 2, 3)) + 1.0
        has_pos = (y2 * mf).sum(dim=(1, 2, 3)) > 1.0
        l_dice = (1.0 - (2.0 * inter + 1.0) / denom)[has_pos].mean() if bool(has_pos.any().item()) else zero
        l_mil2d = 0.65 * l_bce + 0.35 * l_dice
        if float(w_hard_neg) > 0.0:
            l_hn = _online_hard_neg_bce(ink_2d, y2, is_fwd_ink.float(), top_frac=0.10, target_lo=float(target_lo))

    # 2. L_dk_3d: exact raised-cosine 3D single-sheet target on measured Dreamskid tiles!
    l_dk3d = zero
    dk_fwd = is_fwd_ink & has_fo_4 & dz_v_4
    if bool(dk_fwd.any().item()):
        z_t = dz_target.float().view(b, 1, 1, h, w).clamp(-6.5, 6.5)
        dist_z = (z_coords - z_t).abs()
        band_t = slab_profile_kernel(dist_z, flat_vx=float(flat_vx), zero_vx=float(zero_vx))
        y_dk_5 = (y2 > 0.5).float().unsqueeze(2)
        t3d = float(target_lo) + (float(target_hi) - float(target_lo)) * y_dk_5 * band_t

        # High weight on on-recto peak & off-recto veto of ink pixels, moderate weight on confirmed bg.
        # Use anchor-detached `ink_3d_off` on off-sheet planes of ink pixels (`dist_z > 1.25`) so off-sheet
        # suppression carves `ink3d_delta` without ever eroding the pretrained 2D anchor `A`!
        pk_mult = torch.where(is_packed.bool().view(b, 1, 1, h, w), float(packed_weight), 1.0)
        w_ink_peak = torch.where(dist_z <= 1.25, 3.0, torch.where(dist_z >= float(zero_vx), 2.0, 1.0))
        w3d = torch.where(y_dk_5 > 0.5, w_ink_peak * pk_mult, torch.full_like(dist_z, 0.45)) * dk_fwd.unsqueeze(2).float()
        use_off_anchor = (y_dk_5 > 0.5) & (dist_z > 1.25)
        logits_dk = torch.where(use_off_anchor, ink_3d_off, ink_3d)
        bce_3d = F.binary_cross_entropy_with_logits(logits_dk, t3d, reduction="none")
        l_dk3d = (bce_3d * w3d).sum() / w3d.sum().clamp_min(1.0)

    # 3. L_bg_3d & L_sharp_3d across ALL unmeasured forward shards (14.7k extra shards!)
    l_bg3d = zero
    l_sharp3d = zero
    unmeas_fwd = is_fwd_ink & (~has_fo_4)
    if bool(unmeas_fwd.any().item()):
        bg_unm = (unmeas_fwd & (y2 < 0.5)).unsqueeze(2).expand(b, 1, d, h, w)
        if bool(bg_unm.any().item()):
            l_bg3d = F.binary_cross_entropy_with_logits(
                ink_3d[bg_unm], torch.full_like(ink_3d[bg_unm], float(target_lo))
            )
        pos_unm = unmeas_fwd & (y2 > 0.5)
        if bool(pos_unm.any().item()):
            # Restrict detached peak search to the central-sheet corridor `|z - z_center| <= 4.5` AND require BOTH:
            #   (a) confident ink peak (`pk_val > 0.0`) AND
            #   (b) genuine depth prominence (`pk_val - corridor_mean >= 0.50` logit) so a flat anchored profile
            #       (`A = +1.2, delta = 0`) NEVER locks onto tie-breaking noise!
            ink_det = ink_3d.detach()
            if d_jitter is not None:
                z_ctr = (-d_jitter.float() * scale_s.float()).view(b, 1, 1, 1, 1)
                in_corr = (z_coords - z_ctr).abs() <= 4.5
                ink_search = ink_det.masked_fill(~in_corr, -1.0e4)
                in_corr_f = in_corr.float()
            else:
                ink_search = ink_det
                in_corr_f = torch.ones_like(ink_det)
            pk_val, pk_idx = ink_search.max(dim=2, keepdim=True)  # (B, 1, 1, H, W)
            corr_mean = (ink_det * in_corr_f).sum(dim=2, keepdim=True) / in_corr_f.sum(dim=2, keepdim=True).clamp_min(1.0)
            prom_pk = pk_val - corr_mean
            has_conf_pk = ((pk_val > 0.0) & (prom_pk >= 0.50)).squeeze(2)  # (B, 1, H, W)
            z_pk = z_coords.expand(b, 1, d, h, w).gather(2, pk_idx)
            off_pk = (pos_unm & has_conf_pk).unsqueeze(2) & ((z_coords - z_pk).abs() >= float(sharp_off_dist))
            if bool(off_pk.any().item()):
                l_sharp3d = F.binary_cross_entropy_with_logits(
                    ink_3d_off[off_pk], torch.full_like(ink_3d_off[off_pk], float(target_lo))
                )

    # 4. L_ink3d_equiv: symmetric direct 3D ink volume shift equivariance in LOGIT space on strictly interior non-crack slices!
    #    Logit-space SmoothL1 avoids label-smoothing probability compression (which made prob-MSE ~300x smaller than BCE!).
    l_eq3d = zero
    if out_eq is not None and eq_indices is not None and delta_eq is not None and eq_indices.numel() > 0:
        idx = eq_indices.long()
        z3_a = ink_3d[idx]  # (K, 1, 16, H, W)
        z3_b = out_eq["ink_logits_3d"].float()  # (K, 1, 16, H, W)
        sign_eq = torch.where(is_reversed[idx].bool(), torch.ones_like(delta_eq[idx]), -torch.ones_like(delta_eq[idx]))
        delta_out = sign_eq * delta_eq[idx].float() * scale_s[idx].float()
        z3_a_shifted, in_z_b = shift_volume_depth_1d(z3_a, delta_out)
        z3_b_unshifted, in_z_a = shift_volume_depth_1d(z3_b, -delta_out)
        non_blk_eq = (~is_blank[idx].bool()).view(-1, 1, 1, 1, 1)
        if is_crack is not None:
            non_blk_eq = non_blk_eq & (~is_crack[idx].bool()).view(-1, 1, 1, 1, 1)
        vd_eq = vd2[idx]
        if valid_depth_2d_eq is not None:
            vd_eq = vd_eq & valid_depth_2d_eq.bool().view(b, 1, h, w)[idx]
        m_eq_b = (vd_eq.unsqueeze(2) & non_blk_eq & in_z_b).float()
        m_eq_a = (vd_eq.unsqueeze(2) & non_blk_eq & in_z_a).float()
        if bool((m_eq_b > 0.0).any().item()) and bool((m_eq_a > 0.0).any().item()):
            denom_cal = max(float(target_hi) - float(target_lo), 1e-4)
            err_b = F.smooth_l1_loss(z3_b, z3_a_shifted.detach(), beta=0.25, reduction="none")
            p_a_sh = torch.sigmoid(z3_a_shifted.detach())
            act_b = 1.0 + 4.0 * ((p_a_sh - float(target_lo)).clamp_min(0.0) / denom_cal)
            l_b = (err_b * m_eq_b * act_b).sum() / (m_eq_b * act_b).sum().clamp_min(1.0)
            err_a = F.smooth_l1_loss(z3_a, z3_b_unshifted.detach(), beta=0.25, reduction="none")
            p_b_un = torch.sigmoid(z3_b_unshifted.detach())
            act_a = 1.0 + 4.0 * ((p_b_un - float(target_lo)).clamp_min(0.0) / denom_cal)
            l_a = (err_a * m_eq_a * act_a).sum() / (m_eq_a * act_a).sum().clamp_min(1.0)
            l_eq3d = 0.5 * (l_a + l_b)

    # 5. L_blk & L_rev: all-16-slice negative suppression on blank and reversed tiles!
    l_blk = zero
    if bool(is_blk_m.any().item()):
        blk_5 = is_blk_m.unsqueeze(2).expand(b, 1, d, h, w)
        l_blk = 0.5 * F.binary_cross_entropy_with_logits(
            ink_2d[is_blk_m], torch.full_like(ink_2d[is_blk_m], float(target_lo))
        ) + 0.5 * F.binary_cross_entropy_with_logits(
            ink_3d[blk_5], torch.full_like(ink_3d[blk_5], float(target_lo))
        )

    l_rev = zero
    if bool(is_rev_m.any().item()):
        rev_5 = is_rev_m.unsqueeze(2).expand(b, 1, d, h, w)
        l_rev = 0.5 * F.binary_cross_entropy_with_logits(
            ink_2d[is_rev_m], torch.full_like(ink_2d[is_rev_m], float(target_lo))
        ) + 0.5 * F.binary_cross_entropy_with_logits(
            ink_3d[rev_5], torch.full_like(ink_3d[rev_5], float(target_lo))
        )

    total = (
        zero
        + float(w_mil_2d) * l_mil2d
        + float(w_hard_neg) * l_hn
        + float(w_dk_3d) * l_dk3d
        + float(w_bg_3d) * l_bg3d
        + float(w_sharp_3d) * l_sharp3d
        + float(w_equiv_3d) * l_eq3d
        + float(blank_neg_weight) * l_blk
        + float(rev_neg_weight) * l_rev
    )
    return {
        "total": total,
        "mil2d": l_mil2d,
        "hn": l_hn,
        "dk3d": l_dk3d,
        "bg3d": l_bg3d,
        "sharp3d": l_sharp3d,
        "eq3d": l_eq3d,
        "blk": l_blk,
        "rev": l_rev,
    }


# --------------------------------------------------------------------------- Dataset (3D Scale Jitter + Reflection-Free)


class Direct3DSlabDataset(Dataset):
    """Unblurred symmetric 16-slice dataset with isotropic 3D physical-scale jitter (`[0.88, 1.12]`)."""

    def __init__(
        self,
        shards: Sequence[Path | TarShardRef],
        *,
        tile_size: int = 224,
        train: bool = True,
        max_d_jitter: float = 3.0,
        scale_range: tuple[float, float] = (0.88, 1.12),
        p_scale_aug: float = 0.70,
        p_zero_jitter: float = 0.20,
        p_reverse_polarity: float = 0.25,
        p_vctomo_aug: float = 0.25,
        p_fresnel_psf_aug: float = 0.15,
        p_crack_aug: float = 0.20,
        p_intensity_aug: float = 0.15,
        fixed_jitter: float | None = None,
        force_reverse: bool | None = None,
        include_equiv_view: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.shards = list(shards)
        if not self.shards:
            raise ValueError("Direct3DSlabDataset requires at least one shard")
        self.tile_size = int(tile_size)
        self.train = bool(train)
        self.max_d_jitter = float(max_d_jitter)
        self.scale_lo, self.scale_hi = float(scale_range[0]), float(scale_range[1])
        self.p_scale_aug = float(p_scale_aug)
        self.p_zero_jitter = float(p_zero_jitter)
        self.p_reverse_polarity = float(p_reverse_polarity)
        self.p_vctomo_aug = float(p_vctomo_aug)
        self.p_fresnel_psf_aug = float(p_fresnel_psf_aug)
        self.p_crack_aug = float(p_crack_aug)
        self.p_intensity_aug = float(p_intensity_aug)
        self.fixed_jitter = fixed_jitter
        self.force_reverse = force_reverse
        self.include_equiv_view = bool(include_equiv_view)
        self._base_seed = int(seed)
        self._epoch = 0
        self._call_counter = 0

        self._entries: list[tuple[Path | TarShardRef, int | None]] = []
        self.scrolls: list[str] = []
        self.pool_tags: list[str] = []

        def _scan_one(sh: Path | TarShardRef) -> list[tuple[Path | TarShardRef, int | None, str, str]]:
            src: Any = io.BytesIO(sh.read_bytes()) if isinstance(sh, TarShardRef) else sh
            with np.load(src, allow_pickle=False) as d:
                is_dk_fo = ("face_offset" in d.files) and bool(np.isfinite(np.asarray(d["face_offset"])).any())
                is_blk_sh = bool(np.asarray(d["is_blank"]).any()) if "is_blank" in d.files else False
                if (not is_blk_sh) and ("label_source" in d.files):
                    is_blk_sh = "blank" in str(np.asarray(d["label_source"]).reshape(-1)[0]).lower()
                ptag = "blank" if is_blk_sh else ("dreamskid" if is_dk_fo else "extra")
                if "scroll" in d.files:
                    sc_a = np.asarray(d["scroll"])
                    if sc_a.ndim >= 1 and sc_a.size > 1:
                        return [(sh, idx, str(sc_a[idx]), ptag) for idx in range(int(sc_a.shape[0]))]
                    sc_s = str(sc_a.reshape(-1)[0])
                else:
                    sc_s = "unknown"
                return [(sh, None, sc_s, ptag)]

        if len(self.shards) >= 32:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=16) as ex:
                scanned = list(ex.map(_scan_one, self.shards))
        else:
            scanned = [_scan_one(sh) for sh in self.shards]
        for grp in scanned:
            for sh, idx_v, sc_s, ptag in grp:
                self._entries.append((sh, idx_v))
                self.scrolls.append(sc_s)
                self.pool_tags.append(ptag)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _pick(arr: np.ndarray, idx: int | None) -> np.ndarray:
        return arr[idx] if idx is not None else arr

    @staticmethod
    def _pick_scalar(arr: Any, idx: int | None, default: Any) -> Any:
        if arr is None:
            return default
        a = np.asarray(arr)
        if idx is not None and a.ndim >= 1:
            return a[idx].item() if hasattr(a[idx], "item") else a[idx]
        if a.ndim == 0:
            return a.item()
        return a.reshape(-1)[0].item() if a.size else default

    def _build_dual_16_scaled(
        self,
        ct_khw: torch.Tensor,
        d_shift: float,
        *,
        scale_s: float,
        z_lo: int,
        z_hi: int,
        is_reversed: bool,
        phys_aug_kind: str,
        aug_seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ct16 = resample_depth_scaled_safe(
            ct_khw, d_shift, 16, scale_s=scale_s, z_lo_valid=z_lo, z_hi_valid=z_hi
        )
        valid_ct = ct16 > 0.0
        if is_reversed:
            ct16 = ct16.flip(0)
            valid_ct = valid_ct.flip(0)

        if phys_aug_kind != "none":
            rng_a = np.random.default_rng(aug_seed)
            if phys_aug_kind == "vctomo":
                sigma = float(rng_a.uniform(1.5, 4.5))
                noise = torch.from_numpy(rng_a.normal(0.0, sigma, size=ct16.shape).astype(np.float32))
                ct16 = torch.where(valid_ct, (ct16 + noise).clamp(1.0, 255.0), ct16)
            elif phys_aug_kind == "fresnel":
                blur = F.avg_pool3d(ct16[None, None], kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))[0, 0]
                alpha = float(rng_a.uniform(0.25, 0.55))
                ct16 = torch.where(valid_ct, ((1.0 - alpha) * ct16 + alpha * blur).clamp(1.0, 255.0), ct16)
            elif phys_aug_kind == "intensity":
                gain = float(rng_a.uniform(0.85, 1.15))
                bias = float(rng_a.uniform(-12.0, 12.0))
                ct16 = torch.where(valid_ct, (ct16 * gain + bias).clamp(1.0, 255.0), ct16)

        inp = inpaint_invalid_slab_gpu(ct16.unsqueeze(0), valid_ct.unsqueeze(0), iters=6)[0]
        x_mad = fast_mad(inp.unsqueeze(0), valid_ct.unsqueeze(0), nb=2048, min_valid=500, zero_invalid=False)
        x_raw = inp.float().clamp(0.0, 200.0).div(255.0).unsqueeze(0)
        x_dual = torch.cat((x_mad, x_raw), dim=0)
        if phys_aug_kind == "crack":
            x_dual = apply_crack_void_aug(x_dual.unsqueeze(0), p_crack=1.0)[0]
        ct_valid_2d = valid_ct.float().mean(dim=0) > 0.5
        return x_dual, ct_valid_2d

    def __getitem__(self, index: int) -> dict[str, Any]:
        sh, idx = self._entries[index]
        self._call_counter += 1
        wi = torch.utils.data.get_worker_info()
        wid = int(wi.id) if wi is not None else 0
        rng = np.random.default_rng(
            np.random.SeedSequence([self._base_seed, wid, self._epoch, int(index), self._call_counter])
        )

        src: Any = io.BytesIO(sh.read_bytes()) if isinstance(sh, TarShardRef) else sh
        with np.load(src, allow_pickle=False) as d:
            ct_key = "ct_nat" if "ct_nat" in d.files else "ct"
            ct_np = np.asarray(self._pick(d[ct_key], idx), dtype=np.float32)
            _, h, w = ct_np.shape
            if "ink_mask" in d.files:
                ink_raw_np = np.asarray(self._pick(d["ink_mask"], idx), dtype=np.uint8)
                ink_np = (ink_raw_np == CLASS_INK).astype(np.float32)
                ink_valid_np = ink_raw_np != CLASS_IGNORE
            else:
                ink_raw_np = np.full((h, w), CLASS_SHEET_BG, dtype=np.uint8)
                ink_np = np.zeros((h, w), dtype=np.float32)
                ink_valid_np = np.ones((h, w), dtype=bool)

            if "face_offset" in d.files:
                fo_np = np.asarray(self._pick(d["face_offset"], idx), dtype=np.float32)
                has_fo = bool(np.isfinite(fo_np).any())
            else:
                fo_np = np.full((h, w), np.nan, dtype=np.float32)
                has_fo = False

            pk_np = (
                np.nan_to_num(np.asarray(self._pick(d["packing"], idx), dtype=np.float32), nan=0.0)
                if "packing" in d.files
                else np.zeros((h, w), dtype=np.float32)
            )
            if "mask" in d.files:
                sup_np = np.asarray(self._pick(d["mask"], idx)) > 0
            elif "valid_mask" in d.files:
                sup_np = np.asarray(self._pick(d["valid_mask"], idx)) > 0
            else:
                sup_np = np.ones((h, w), dtype=bool)

            scroll = str(self._pick_scalar(d["scroll"] if "scroll" in d.files else None, idx, "unknown"))
            label_src = str(
                self._pick_scalar(
                    d["label_source"] if "label_source" in d.files else (d["source"] if "source" in d.files else None),
                    idx,
                    "standard",
                )
            )
            is_blank_flag = bool(self._pick_scalar(d["is_blank"] if "is_blank" in d.files else None, idx, False))
            if (not is_blank_flag) and (
                "blank" in label_src.lower()
                or (scroll in ("PHerc0268", "PHerc0800") and not bool((ink_raw_np == CLASS_INK).any()))
            ):
                is_blank_flag = True

        ct = torch.from_numpy(ct_np)
        ink = torch.from_numpy(ink_np)
        ink_valid = torch.from_numpy(ink_valid_np.astype(bool))
        fo = torch.from_numpy(fo_np)
        pk = torch.from_numpy(pk_np)
        sup = torch.from_numpy(sup_np.astype(bool))

        # Isotropic 3D physical-scale jitter: crop window `win = round(tile_size / scale_s)` and resize to `tile_size`!
        t = self.tile_size
        if self.train and self.p_scale_aug > 0.0 and rng.random() < self.p_scale_aug:
            scale_s = float(rng.uniform(self.scale_lo, self.scale_hi))
        else:
            scale_s = 1.0
        win = int(round(float(t) / scale_s))
        win = max(64, min(win, min(h, w))) if min(h, w) >= 64 else min(h, w)
        eff_scale_s = float(t) / float(max(win, 1)) if (h >= win and w >= win and abs(scale_s - 1.0) > 1e-4) else 1.0

        if h >= win and w >= win:
            y0 = int(rng.integers(0, h - win + 1)) if self.train else (h - win) // 2
            x0 = int(rng.integers(0, w - win + 1)) if self.train else (w - win) // 2
            ct = ct[:, y0 : y0 + win, x0 : x0 + win]
            ink = ink[y0 : y0 + win, x0 : x0 + win]
            ink_valid = ink_valid[y0 : y0 + win, x0 : x0 + win]
            fo = fo[y0 : y0 + win, x0 : x0 + win]
            pk = pk[y0 : y0 + win, x0 : x0 + win]
            sup = sup[y0 : y0 + win, x0 : x0 + win]
            if win != t:
                ct = F.interpolate(ct.unsqueeze(0), size=(t, t), mode="bilinear", align_corners=False)[0]
                ink = F.interpolate(ink[None, None], size=(t, t), mode="nearest")[0, 0]
                ink_valid = F.interpolate(ink_valid[None, None].float(), size=(t, t), mode="nearest")[0, 0] > 0.5
                fo_fin = torch.isfinite(fo)
                fo_z = torch.nan_to_num(fo, nan=0.0)
                fo_rs = F.interpolate(fo_z[None, None], size=(t, t), mode="nearest")[0, 0]
                fo_fin_rs = F.interpolate(fo_fin[None, None].float(), size=(t, t), mode="nearest")[0, 0] > 0.5
                fo = torch.where(fo_fin_rs, fo_rs, torch.full_like(fo_rs, float("nan")))
                pk = F.interpolate(pk[None, None], size=(t, t), mode="nearest")[0, 0]
                sup = F.interpolate(sup[None, None].float(), size=(t, t), mode="nearest")[0, 0] > 0.5
        else:
            eff_scale_s = 1.0
            ph, pw = max(0, t - h), max(0, t - w)
            ct = F.pad(ct, (0, pw, 0, ph))[:, :t, :t]
            ink = F.pad(ink, (0, pw, 0, ph))[:t, :t]
            ink_valid = F.pad(ink_valid, (0, pw, 0, ph), value=False)[:t, :t]
            fo = F.pad(fo, (0, pw, 0, ph), value=float("nan"))[:t, :t]
            pk = F.pad(pk, (0, pw, 0, ph), value=0.0)[:t, :t]
            sup = F.pad(sup, (0, pw, 0, ph), value=False)[:t, :t]

        # Chirality-preserving rot180 ONLY (NEVER H/V mirror!)
        if self.train and rng.random() < 0.5:
            ct = torch.rot90(ct, 2, dims=(1, 2))
            ink = torch.rot90(ink, 2, dims=(0, 1))
            ink_valid = torch.rot90(ink_valid, 2, dims=(0, 1))
            fo = torch.rot90(fo, 2, dims=(0, 1))
            pk = torch.rot90(pk, 2, dims=(0, 1))
            sup = torch.rot90(sup, 2, dims=(0, 1))

        # Exact reflection-free axial shift ceiling accounting for eff_scale_s!
        k_in = int(ct.shape[0])
        nz = torch.nonzero((ct > 0.0).any(dim=(1, 2)), as_tuple=False).flatten()
        z_lo = int(nz[0].item()) if nz.numel() > 0 else 0
        z_hi = int(nz[-1].item()) if nz.numel() > 0 else (k_in - 1)
        half_span_in = 7.5 / max(eff_scale_s, 0.5)
        center_in = 0.5 * float(k_in - 1)
        safe_hi = max(0.0, float(z_hi) - center_in - half_span_in)
        safe_lo = max(0.0, center_in - float(z_lo) - half_span_in)
        safe_lim = min(safe_hi, safe_lo)
        # Strictly reflection-free jitter ceiling (never fall back to reflection folding on narrow-span shards!)
        eff_max_jit = min(self.max_d_jitter, safe_lim)

        if self.fixed_jitter is not None:
            d_jitter = float(self.fixed_jitter)
        elif self.train and eff_max_jit > 0.0:
            d_jitter = 0.0 if rng.random() < self.p_zero_jitter else float(rng.uniform(-eff_max_jit, eff_max_jit))
        else:
            d_jitter = 0.0

        if self.force_reverse is not None:
            is_rev = bool(self.force_reverse)
        elif self.train:
            is_rev = bool(rng.random() < self.p_reverse_polarity)
        else:
            is_rev = False

        phys_kind = "none"
        if self.train:
            u = float(rng.random())
            c1 = self.p_vctomo_aug
            c2 = c1 + self.p_fresnel_psf_aug
            c3 = c2 + self.p_crack_aug
            c4 = c3 + self.p_intensity_aug
            if u < c1:
                phys_kind = "vctomo"
            elif u < c2:
                phys_kind = "fresnel"
            elif u < c3:
                phys_kind = "crack"
            elif u < c4:
                phys_kind = "intensity"

        aug_seed = int(rng.integers(0, 2**31 - 1))
        x_dual, ct_v2 = self._build_dual_16_scaled(
            ct, d_jitter, scale_s=eff_scale_s, z_lo=z_lo, z_hi=z_hi, is_reversed=is_rev, phys_aug_kind=phys_kind, aug_seed=aug_seed
        )
        valid_depth_2d = sup & ct_v2
        valid_2d = valid_depth_2d & ink_valid
        face_valid = valid_depth_2d & torch.isfinite(fo) if has_fo else torch.zeros_like(valid_depth_2d)
        dz_signed = (torch.nan_to_num(fo, nan=0.0) - float(d_jitter)) * float(eff_scale_s)
        if is_rev:
            dz_signed = -dz_signed
        dz_target = torch.where(face_valid, dz_signed.clamp(-6.5, 6.5), torch.zeros_like(dz_signed))
        is_packed = (pk >= 1.5) & valid_depth_2d

        # Reflection-free shift-equivariance view with SAME eff_scale_s & polarity!
        delta_eq = 0.0
        x_eq = x_dual
        valid_depth_2d_eq = valid_depth_2d
        if self.train and self.include_equiv_view and safe_lim >= 1.25:
            eq_lim = min(4.0, safe_lim)
            min_m = min(1.25, max(0.75, 0.5 * eq_lim))
            hi_d = eq_lim - d_jitter
            lo_d = -eq_lim - d_jitter
            cands: list[float] = []
            if hi_d >= min_m:
                cands.append(float(rng.uniform(min_m, min(3.0, hi_d))))
            if -lo_d >= min_m:
                cands.append(-float(rng.uniform(min_m, min(3.0, -lo_d))))
            delta_eq = cands[int(rng.integers(0, len(cands)))] if cands else 0.0
            if abs(delta_eq) > 1e-4:
                x_eq, ct_v2_eq = self._build_dual_16_scaled(
                    ct,
                    d_jitter + delta_eq,
                    scale_s=eff_scale_s,
                    z_lo=z_lo,
                    z_hi=z_hi,
                    is_reversed=is_rev,
                    phys_aug_kind="none",
                    aug_seed=aug_seed + 1,
                )
                valid_depth_2d_eq = sup & ct_v2_eq

        return {
            "x": x_dual,
            "x_eq": x_eq,
            "d_jitter": torch.tensor(d_jitter, dtype=torch.float32),
            "delta_eq": torch.tensor(delta_eq, dtype=torch.float32),
            "scale_s": torch.tensor(eff_scale_s, dtype=torch.float32),
            "is_crack": torch.tensor(phys_kind == "crack", dtype=torch.bool),
            "y_ink": ink,
            "valid_2d": valid_2d,
            "valid_depth_2d": valid_depth_2d,
            "valid_depth_2d_eq": valid_depth_2d_eq,
            "has_face_offset": torch.tensor(bool(has_fo), dtype=torch.bool),
            "dz_target": dz_target,
            "dz_valid": face_valid,
            "is_packed": is_packed,
            "is_blank": torch.tensor(is_blank_flag, dtype=torch.bool),
            "is_reversed": torch.tensor(is_rev, dtype=torch.bool),
            "scroll": scroll,
        }


# --------------------------------------------------------------------------- Honest Direct-3D Validation


@torch.inference_mode()
def evaluate_direct3d_suite(
    model: ParankeResUNet3D,
    dk_val: Sequence[Path | TarShardRef],
    val_1447: Sequence[Path | TarShardRef],
    blank_val: Sequence[Path | TarShardRef],
    device: torch.device,
    *,
    tile_size: int = 224,
    batch_size: int = 4,
    num_workers: int = 2,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Measure true 3D ink localization on held-out Dreamskid + unseen PHerc1447 + held-out blank!"""
    model.eval()
    z_coords = torch.linspace(-7.5, 7.5, 16, device=device, dtype=torch.float32).view(1, 1, 16, 1, 1)

    # 1. Held-out Dreamskid: 3D ink centroid MAE vs ground-truth face_offset + 3D selectivity + 3D FWHM!
    dk_ds = Direct3DSlabDataset(
        dk_val, tile_size=tile_size, train=False, fixed_jitter=0.0, force_reverse=False, include_equiv_view=False, seed=101
    )
    dk_dl = DataLoader(dk_ds, batch_size=batch_size, shuffle=False, num_workers=int(num_workers))
    z_errs, z_errs_pk, sel_pos, sel_off, prof_accum = [], [], [], [], []
    for batch in dk_dl:
        x = batch["x"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_depth_field(x)
        p3 = torch.sigmoid(out["ink_logits_3d"].float())  # (B, 1, 16, H, W)
        y = batch["y_ink"].to(device).float() > 0.5
        dz_t = batch["dz_target"].to(device).float()
        dz_v = batch["dz_valid"].to(device).bool()
        pk_m = batch["is_packed"].to(device).bool()
        ink_m = y & dz_v
        if bool(ink_m.any().item()):
            # Excess probability above background floor (0.225) defines the 3D ink peak centroid!
            exc = (p3 - 0.225).clamp_min(1.0e-5)
            w_z = exc / exc.sum(dim=2, keepdim=True).clamp_min(1.0e-5)
            z_pred = (w_z * z_coords).sum(dim=2).squeeze(1)  # (B, H, W)
            err = (z_pred[ink_m] - dz_t[ink_m]).abs()
            z_errs.append(float(err.mean().item()))
            if bool((ink_m & pk_m).any().item()):
                z_errs_pk.append(float((z_pred[ink_m & pk_m] - dz_t[ink_m & pk_m]).abs().mean().item()))
            dist_z = (z_coords - dz_t.unsqueeze(1).unsqueeze(2).clamp(-6.5, 6.5)).abs()
            m_pos = ink_m.unsqueeze(1).unsqueeze(2) & (dist_z <= 1.0)
            m_off = ink_m.unsqueeze(1).unsqueeze(2) & (dist_z >= 3.5)
            if bool(m_pos.any().item()) and bool(m_off.any().item()):
                sel_pos.append(float(p3[m_pos].mean().item()))
                sel_off.append(float(p3[m_off].mean().item()))
            # Accumulate per-pixel dz_target-centered 1D contrast profile on bins [-6..+6] for honest 3D FWHM!
            bg_m = (~y) & dz_v
            if bool(bg_m.any().item()):
                bg_prof = p3.squeeze(1).permute(0, 2, 3, 1)[bg_m].mean(dim=0)  # (16,)
                ink_prof = p3.squeeze(1).permute(0, 2, 3, 1)[ink_m] - bg_prof[None]  # (N_ink, 16)
                dz_ink = dz_t[ink_m].clamp(-6.5, 6.5)  # (N_ink,)
                z_rel = z_coords.view(1, 16) - dz_ink.view(-1, 1)  # (N_ink, 16)
                bin_idx = torch.round(z_rel).long() + 6  # [-6..+6] -> [0..12]
                in_bin = (bin_idx >= 0) & (bin_idx <= 12)
                if bool(in_bin.any().item()):
                    b_sum = torch.zeros(13, device=device, dtype=torch.float64)
                    b_cnt = torch.zeros(13, device=device, dtype=torch.float64)
                    b_sum.scatter_add_(0, bin_idx[in_bin], ink_prof[in_bin].double())
                    b_cnt.scatter_add_(0, bin_idx[in_bin], torch.ones_like(ink_prof[in_bin], dtype=torch.float64))
                    prof_accum.append((b_sum.cpu().numpy(), b_cnt.cpu().numpy()))

    # 2. Unseen PHerc1447 unwarped at {-3, 0, +3}: f32 AUC + FPR@80 + TRUE 3D PEAK-TRACKING SLOPE!
    aucs_1447: dict[float, float] = {}
    z_peak_1447: dict[float, float] = {}
    fpr80_d0 = 1.0
    for sh_v in (0.0, -3.0, 3.0):
        ds14 = Direct3DSlabDataset(
            val_1447, tile_size=tile_size, train=False, fixed_jitter=sh_v, force_reverse=False, include_equiv_view=False, seed=202
        )
        dl14 = DataLoader(ds14, batch_size=batch_size, shuffle=False, num_workers=int(num_workers))
        pos_l, neg_l, zp_l = [], [], []
        for batch in dl14:
            sc_m = [str(s) == "PHerc1447" for s in batch["scroll"]]
            if not any(sc_m):
                continue
            ii = [i for i, ok in enumerate(sc_m) if ok]
            x = batch["x"][ii].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_depth_field(x)
            p2 = torch.sigmoid(out["ink_logit_2d"].float()).squeeze(1).cpu().numpy()
            y = batch["y_ink"][ii].numpy() > 0.5
            v = batch["valid_2d"][ii].numpy().astype(bool)
            pos_l.append(p2[v & y])
            neg_l.append(p2[v & (~y)])
            if bool((v & y).any()):
                p3 = torch.sigmoid(out["ink_logits_3d"].float())
                exc = (p3 - 0.225).clamp_min(1.0e-5)
                zp = ((exc / exc.sum(dim=2, keepdim=True).clamp_min(1.0e-5)) * z_coords).sum(dim=2).squeeze(1).cpu().numpy()
                zp_l.append(zp[v & y])
        if pos_l and neg_l:
            pos = np.concatenate(pos_l)
            neg = np.concatenate(neg_l)
            if pos.size > 0 and neg.size > 0:
                aucs_1447[sh_v] = float(tie_aware_auc(pos, neg))
                if sh_v == 0.0:
                    fpr80_d0 = float(
                        fpr_at_recall(
                            np.concatenate([pos, neg]),
                            np.concatenate([np.ones(pos.size, dtype=bool), np.zeros(neg.size, dtype=bool)]),
                            0.80,
                        )
                    )
        if zp_l:
            z_peak_1447[sh_v] = float(np.concatenate(zp_l).mean())

    d0 = aucs_1447.get(0.0, 0.0)
    m3 = aucs_1447.get(-3.0, d0)
    p3_a = aucs_1447.get(3.0, d0)
    slope_1447 = (
        float((z_peak_1447[-3.0] - z_peak_1447[3.0]) / 6.0)
        if (-3.0 in z_peak_1447 and 3.0 in z_peak_1447)
        else 0.0
    )

    # 3. Held-out blank (check BOTH 2D MIL AND max across all 16 3D slices!)
    sub_blk = list(blank_val[: max(1, min(len(blank_val), 48))])
    blk_ds = Direct3DSlabDataset(
        sub_blk, tile_size=tile_size, train=False, fixed_jitter=0.0, force_reverse=False, include_equiv_view=False, seed=303
    )
    blk_dl = DataLoader(blk_ds, batch_size=batch_size, shuffle=False, num_workers=int(num_workers))
    blk_vals, blk_3d_vals = [], []
    for batch in blk_dl:
        x = batch["x"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_depth_field(x)
        p2 = torch.sigmoid(out["ink_logit_2d"].float()).squeeze(1).cpu().numpy()
        p3_max = torch.sigmoid(out["ink_logits_3d"].float()).amax(dim=2).squeeze(1).cpu().numpy()
        v = batch["valid_2d"].numpy().astype(bool)
        if v.any():
            blk_vals.append(p2[v])
            blk_3d_vals.append(p3_max[v])
    arr_blk = np.concatenate(blk_vals) if blk_vals else np.array([0.0])
    arr_blk_3d = np.concatenate(blk_3d_vals) if blk_3d_vals else np.array([0.0])

    # Interpolated centered 3D FWHM in vx from dz_target-aligned bins [-6..+6]
    fwhm_vx = float("nan")
    if prof_accum:
        tot_s = np.sum([a[0] for a in prof_accum], axis=0)
        tot_c = np.sum([a[1] for a in prof_accum], axis=0)
        valid_b = tot_c > 0
        if bool(valid_b.any()):
            mp = np.where(valid_b, tot_s / np.maximum(tot_c, 1.0), 0.0)
            pk_i = int(np.argmax(mp))
            pk_v = float(mp[pk_i])
            if pk_v > 1e-3:
                half = 0.5 * pk_v
                lo_x = float(pk_i)
                for i in range(pk_i - 1, -1, -1):
                    if mp[i] < half:
                        lo_x = float(i) + (half - float(mp[i])) / max(float(mp[i + 1] - mp[i]), 1e-6)
                        break
                    lo_x = float(i)
                hi_x = float(pk_i)
                for i in range(pk_i + 1, len(mp)):
                    if mp[i] < half:
                        hi_x = float(i - 1) + (float(mp[i - 1]) - half) / max(float(mp[i - 1] - mp[i]), 1e-6)
                        break
                    hi_x = float(i)
                fwhm_vx = float(max(0.0, hi_x - lo_x))

    return {
        "val_1447_d0": round(d0, 5),
        "val_1447_m3": round(m3, 5),
        "val_1447_p3": round(p3_a, 5),
        "val_1447_shift_mean": round((d0 + m3 + p3_a) / 3.0, 5),
        "val_1447_fpr80": round(fpr80_d0, 5),
        "val_1447_3d_z_slope": round(slope_1447, 4),
        "val_dk_ink_z_mae_vx": round(float(np.mean(z_errs)), 4) if z_errs else float("nan"),
        "val_dk_ink_z_mae_packed_vx": round(float(np.mean(z_errs_pk)), 4) if z_errs_pk else float("nan"),
        "val_dk_3d_selectivity": round(float(np.mean(sel_pos) - np.mean(sel_off)), 4) if (sel_pos and sel_off) else 0.0,
        "val_dk_3d_fwhm_vx": round(fwhm_vx, 2) if math.isfinite(fwhm_vx) else float("nan"),
        "blank_raw_p50": round(float(np.quantile(arr_blk, 0.50)), 4),
        "blank_raw_p99": round(float(np.quantile(arr_blk, 0.99)), 4),
        "blank_3d_max_p99": round(float(np.quantile(arr_blk_3d, 0.99)), 4),
    }


def export_direct3d_safetensors(
    model: ParankeResUNet3D,
    dst_path: Path,
    *,
    label_smoothing: float = 0.45,
) -> int:
    from safetensors.torch import save_file

    clean = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if (not k.endswith(".num_batches_tracked")) and (".all_modules." not in k)
    }
    st_meta = {
        "arch": "paranke_resunet3d_depthfield",
        "in_ch": str(int(model.in_ch)),
        "input_norm": "dual_mad_raw200" if int(model.in_ch) == 2 else "raw_ct200",
        "input_depth": "16",
        "depth_field": "true",
        "slice_mode": str(model.slice_mode),
        "mil_pool_tau": str(float(model.mil_pool_tau)),
        "mil_anchor_2d": "true" if bool(model.mil_anchor_2d) else "false",
        "ink3d_dilated": "true" if bool(model.ink3d_dilated) else "false",
        "label_smoothing": str(float(label_smoothing)),
        "preserve_base_ink2d": "false",
        "depth_pyramid": "false",
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.tmp")
    save_file(clean, str(tmp), metadata=st_meta)
    os.replace(tmp, dst_path)
    return len(clean)


class _DDPDirect3DWrapper(nn.Module):
    def __init__(self, inner: ParankeResUNet3D) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.inner.forward_depth_field(x)


@dataclass
class TrainDirect3DConfig:
    init_ckpt: str
    dreamskid_tar: str
    extra_shard_tars: list[str]
    exclude_shard_patterns: list[str]
    blank_tar: str
    val_1447_tar: str
    out_dir: str
    margin_z: int = 256
    mil_pool_tau: float = 0.50
    dreamskid_val_frac: float = 0.15
    blank_val_frac: float = 0.15
    dreamskid_sample_frac: float = 0.25
    blank_sample_frac: float = 0.10
    tile_size: int = 224
    batch_size: int = 4
    equiv_k: int = 1
    max_steps: int = 2600
    warmup_steps: int = 150
    val_every: int = 200
    log_every: int = 20
    lr: float = 3.0e-5
    min_lr: float = 3.0e-6
    head_lr_mult: float = 10.0
    weight_decay: float = 0.01
    l2_sp_weight: float = 15.0
    ema_decay: float = 0.995
    label_smoothing: float = 0.45
    max_d_jitter: float = 3.0
    scale_lo: float = 0.88
    scale_hi: float = 1.12
    p_scale_aug: float = 0.70
    p_reverse_polarity: float = 0.25
    w_mil_2d: float = 1.0
    w_hard_neg: float = 0.80
    w_dk_3d: float = 1.25
    w_sharp_3d: float = 0.35
    w_equiv_3d: float = 0.60
    w_bg_3d: float = 0.50
    blank_neg_weight: float = 1.25
    rev_neg_weight: float = 0.45
    max_blank_p99: float = 0.52
    max_collapse_drop: float = 0.045
    grad_checkpoint: bool = True
    balance_alpha: float = 0.5
    num_workers: int = 4
    amp_dtype: str = "bf16"
    seed: int = 2027


def train_paranke_direct3d(cfg: TrainDirect3DConfig) -> dict[str, Any]:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    if is_ddp and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    is_main = rank == 0

    random.seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)
    torch.manual_seed(cfg.seed + rank)

    out_dir = Path(cfg.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_dir / "config.json", asdict(cfg))

    if int(cfg.margin_z) < 256:
        raise ValueError(f"cfg.margin_z must be >= 256, got {cfg.margin_z!r}")
    if float(cfg.mil_pool_tau) <= 0.0:
        raise ValueError(f"train_paranke_direct3d requires cfg.mil_pool_tau > 0.0, got {cfg.mil_pool_tau!r}")
    assert_train_ckpt_compliant(cfg.init_ckpt, role="init_ckpt")

    stage_root = Path(os.path.join(os.environ.get("TMPDIR", "/tmp"), "vesuvius_w21_d3d_stage"))

    def _res(spec: str) -> list[Path | TarShardRef]:
        return resolve_shard_sources(spec, stage_root, is_ddp=is_ddp, local_rank=local_rank)

    def _key(sh: Path | TarShardRef) -> str:
        return f"{sh.tar_path.resolve()}::{sh.member_name}" if isinstance(sh, TarShardRef) else str(sh.resolve())

    dk_all, n_excl_dk = filter_shard_sources(_res(cfg.dreamskid_tar), cfg.exclude_shard_patterns)
    dk_train, dk_val = deterministic_holdout_split(dk_all, val_frac=cfg.dreamskid_val_frac, salt="w21_d3d_dk_v1")
    extra_raw: list[Path | TarShardRef] = []
    for s in cfg.extra_shard_tars:
        extra_raw.extend(_res(s))
    extra_shards, n_excl_extra = filter_shard_sources(extra_raw, cfg.exclude_shard_patterns)
    blk_all, n_excl_blk = filter_shard_sources(_res(cfg.blank_tar), cfg.exclude_shard_patterns)
    blk_train, blk_val = deterministic_holdout_split(blk_all, val_frac=cfg.blank_val_frac, salt="w21_d3d_blk_v1")
    val_1447_shards = _res(cfg.val_1447_tar)

    train_shards_all = list(dk_train) + list(extra_shards) + list(blk_train)
    seen_tr = {_key(s) for s in train_shards_all}
    val_keys = {_key(s) for s in (list(dk_val) + list(blk_val) + list(val_1447_shards))}
    if seen_tr & val_keys:
        raise ValueError("Train/Val shard overlap detected in train_paranke_direct3d!")

    # Fail-closed Reserved-Z (margin_z >= 256) + heldout/lockbox + PHerc0800 moat check on ALL train AND non-heldout val!
    elig_cfg = load_eligible_scrolls()
    if is_main:
        from concurrent.futures import ThreadPoolExecutor

        def _guard_tr(sh: Path | TarShardRef) -> list[dict[str, Any]]:
            return guard_and_disclose_shard_with_margin(sh, elig_cfg, margin_z=cfg.margin_z, split="train")

        def _guard_v(sh: Path | TarShardRef) -> list[dict[str, Any]]:
            return guard_and_disclose_shard_with_margin(sh, elig_cfg, margin_z=cfg.margin_z, split="val")

        def _guard_v1447(sh: Path | TarShardRef) -> None:
            src: Any = io.BytesIO(sh.read_bytes()) if isinstance(sh, TarShardRef) else sh
            with np.load(src, allow_pickle=False) as d:
                has_coords = ("volume_id" in d.files) and ("bbox_zyx" in d.files)
            if has_coords:
                assert_shard_npz_allowed(sh, margin_z=cfg.margin_z, heldout_scrolls=frozenset())

        with ThreadPoolExecutor(max_workers=16) as ex:
            nested_tr = list(ex.map(_guard_tr, train_shards_all))
            list(ex.map(_guard_v, list(dk_val) + list(blk_val)))
            list(ex.map(_guard_v1447, val_1447_shards))
        disc_rows = [r for grp in nested_tr for r in grp]
        _write_disclosure_csv(disc_rows, out_dir / "training_disclosure_run.csv")
    if is_ddp:
        dist.barrier()

    train_ds = Direct3DSlabDataset(
        train_shards_all,
        tile_size=cfg.tile_size,
        train=True,
        max_d_jitter=cfg.max_d_jitter,
        scale_range=(cfg.scale_lo, cfg.scale_hi),
        p_scale_aug=cfg.p_scale_aug,
        p_reverse_polarity=cfg.p_reverse_polarity,
        include_equiv_view=(cfg.equiv_k > 0 and cfg.w_equiv_3d > 0.0),
        seed=cfg.seed + rank,
    )
    if is_main:
        _atomic_write_json(
            out_dir / "train_shards_disclosure.json",
            {
                "margin_z": int(cfg.margin_z),
                "n_dreamskid_train": len(dk_train),
                "n_dreamskid_val": len(dk_val),
                "n_extra_shards": len(extra_shards),
                "n_blank_train": len(blk_train),
                "n_blank_val": len(blk_val),
                "n_excluded_total": int(n_excl_dk + n_excl_extra + n_excl_blk),
                "scroll_counts": dict(sorted(Counter(train_ds.scrolls).items())),
                "heldout_blocked_scrolls": sorted(HELDOUT_AND_LOCKBOX_SCROLLS),
                "reserved_guard_verified": True,
            },
        )

    sampler = DistributedPoolBalancedSampler(
        train_ds.pool_tags,
        train_ds.scrolls,
        num_samples=max(len(train_ds), cfg.batch_size * world_size * 4),
        dreamskid_frac=cfg.dreamskid_sample_frac,
        blank_frac=cfg.blank_sample_frac,
        balance_alpha=cfg.balance_alpha,
        rank=rank,
        world_size=world_size,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model, init_meta = load_paranke_resunet3d(
        cfg.init_ckpt,
        device=device,
        in_ch=2,
        use_checkpoint=cfg.grad_checkpoint,
        depth_field=True,
        depth_pyramid=False,
        slice_mode="interp_minus05",
        mil_pool_tau=cfg.mil_pool_tau,
        mil_anchor_2d=True,
        ink3d_dilated=True,
        strict=True,
    )
    if bool(model.depth_pyramid):
        raise ValueError("train_paranke_direct3d does not accept depth_pyramid=True checkpoints")
    # Freeze ALL unused depth_field_head submodules (strictly train trunk + ink3d_delta -> 100% DDP clean!)
    model.depth_logits.requires_grad_(False)
    assert model.depth_field_head is not None
    for nm, p in model.depth_field_head.named_parameters():
        if not nm.startswith("ink3d_delta."):
            p.requires_grad_(False)
    model.train()

    if is_main:
        print(
            f"[w21-d3d] Loaded {cfg.init_ckpt} -> mil_tau={cfg.mil_pool_tau} scale=[{cfg.scale_lo},{cfg.scale_hi}] "
            f"dk_tr={len(dk_train)} dk_val={len(dk_val)} extra={len(extra_shards)} blk_tr={len(blk_train)} world={world_size}",
            flush=True,
        )

    l2_sp_ref: dict[str, torch.Tensor] = {}
    if cfg.l2_sp_weight > 0.0:
        for nm, p in model.named_parameters():
            if (not nm.startswith("depth_field_head.")) and p.requires_grad:
                l2_sp_ref[nm] = p.detach().clone()

    head_params = [p for nm, p in model.named_parameters() if nm.startswith("depth_field_head.") and p.requires_grad]
    trunk_params = [p for nm, p in model.named_parameters() if (not nm.startswith("depth_field_head.")) and p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay, "name": "trunk"},
            {"params": head_params, "lr": cfg.lr * cfg.head_lr_mult, "weight_decay": cfg.weight_decay, "name": "head"},
        ]
    )

    ema_sd = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    wrapper = _DDPDirect3DWrapper(model)
    ddp_model: nn.Module = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else wrapper

    use_amp = (device.type == "cuda") and (cfg.amp_dtype in ("bf16", "fp16"))
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and cfg.amp_dtype == "fp16"))
    target_lo = 0.5 * float(cfg.label_smoothing)
    target_hi = 1.0 - target_lo

    def _set_lr(step_i: int) -> float:
        if step_i < cfg.warmup_steps:
            sc = float(step_i + 1) / float(max(cfg.warmup_steps, 1))
        else:
            prog = float(step_i - cfg.warmup_steps) / float(max(cfg.max_steps - cfg.warmup_steps, 1))
            sc = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        lr_now = cfg.min_lr + (cfg.lr - cfg.min_lr) * sc
        opt.param_groups[0]["lr"] = lr_now
        opt.param_groups[1]["lr"] = lr_now * cfg.head_lr_mult
        return lr_now

    def _load_ema() -> ParankeResUNet3D:
        ev = ParankeResUNet3D(
            deeper=model.deeper,
            widths=model.widths,
            in_ch=model.in_ch,
            use_checkpoint=False,
            depth_field=True,
            depth_field_mid_ch=model.depth_field_mid_ch,
            slice_mode=model.slice_mode,
            mil_pool_tau=model.mil_pool_tau,
            mil_anchor_2d=model.mil_anchor_2d,
            ink3d_dilated=model.ink3d_dilated,
        ).to(device)
        ev.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ema_sd.items()}, strict=True)
        ev.eval()
        return ev

    best_score = -1e9
    best_metrics: dict[str, Any] = {}
    step0_1447_sm = 0.0
    ev_workers = min(2, int(cfg.num_workers))
    if is_main:
        ev0 = _load_ema()
        m0 = evaluate_direct3d_suite(ev0, dk_val, val_1447_shards, blk_val, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
        del ev0
        step0_1447_sm = float(m0["val_1447_shift_mean"])
        _atomic_write_json(out_dir / "step0_baseline.json", {"step": 0, **m0})
        print(
            f"[val step=0] 1447 d0={m0['val_1447_d0']:.4f} sm={m0['val_1447_shift_mean']:.4f} f80={m0['val_1447_fpr80']:.3f} "
            f"z_slope={m0['val_1447_3d_z_slope']:.3f} | DK z_mae={m0['val_dk_ink_z_mae_vx']:.3f} pk={m0['val_dk_ink_z_mae_packed_vx']:.3f} "
            f"sel3d={m0['val_dk_3d_selectivity']:.3f} fw={m0['val_dk_3d_fwhm_vx']}vx | blk p50={m0['blank_raw_p50']:.3f} p99={m0['blank_raw_p99']:.3f}",
            flush=True,
        )
    if is_ddp:
        dist.barrier()

    t_start = time.perf_counter()
    step = 0
    epoch = 0
    log_fp = (out_dir / "train.log").open("a", encoding="utf-8") if is_main else None
    try:
        while step < cfg.max_steps:
            epoch += 1
            sampler.set_epoch(epoch)
            train_ds.set_epoch(epoch)
            for batch in train_loader:
                if step >= cfg.max_steps:
                    break
                step += 1
                lr_now = _set_lr(step - 1)
                opt.zero_grad(set_to_none=True)

                x = batch["x"].to(device, non_blocking=True)
                y_ink = batch["y_ink"].to(device, non_blocking=True)
                v2 = batch["valid_2d"].to(device, non_blocking=True)
                vd2 = batch["valid_depth_2d"].to(device, non_blocking=True)
                vd2_eq = batch["valid_depth_2d_eq"].to(device, non_blocking=True)
                has_fo = batch["has_face_offset"].to(device, non_blocking=True)
                dz_t = batch["dz_target"].to(device, non_blocking=True)
                dz_v = batch["dz_valid"].to(device, non_blocking=True)
                is_pk = batch["is_packed"].to(device, non_blocking=True)
                is_blk = batch["is_blank"].to(device, non_blocking=True)
                is_rev = batch["is_reversed"].to(device, non_blocking=True)
                d_jit = batch["d_jitter"].to(device, non_blocking=True)
                delta_eq = batch["delta_eq"].to(device, non_blocking=True)
                scale_s = batch["scale_s"].to(device, non_blocking=True)
                is_crk = batch["is_crack"].to(device, non_blocking=True)

                ramp = 0.0 if step <= cfg.warmup_steps else min(1.0, float(step - cfg.warmup_steps) / float(max(cfg.warmup_steps, 1)))
                w_eq_now = float(cfg.w_equiv_3d) * ramp if (cfg.w_equiv_3d > 0.0 and cfg.equiv_k > 0) else 0.0
                w_sharp_now = float(cfg.w_sharp_3d) * ramp
                use_eq = (w_eq_now > 0.0) and (cfg.equiv_k > 0)
                eq_idx = torch.arange(min(cfg.equiv_k, int(x.shape[0])), device=device, dtype=torch.long) if use_eq else None
                if use_eq and eq_idx is not None and eq_idx.numel() > 0:
                    x_cat = torch.cat((x, batch["x_eq"][eq_idx.cpu()].to(device, non_blocking=True)), dim=0)
                else:
                    x_cat = x

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out_cat = ddp_model(x_cat)
                    bm = int(x.shape[0])
                    if use_eq and eq_idx is not None and eq_idx.numel() > 0:
                        out_main = {k: v[:bm] for k, v in out_cat.items()}
                        out_eq = {k: v[bm:] for k, v in out_cat.items()}
                    else:
                        out_main = out_cat
                        out_eq = None

                    losses = compute_direct3d_losses(
                        out_main,
                        y_ink=y_ink,
                        valid_2d=v2,
                        valid_depth_2d=vd2,
                        has_face_offset=has_fo,
                        dz_target=dz_t,
                        dz_valid=dz_v,
                        is_packed=is_pk,
                        is_blank=is_blk,
                        is_reversed=is_rev,
                        scale_s=scale_s,
                        d_jitter=d_jit,
                        is_crack=is_crk,
                        target_lo=target_lo,
                        target_hi=target_hi,
                        w_mil_2d=cfg.w_mil_2d,
                        w_hard_neg=cfg.w_hard_neg,
                        w_dk_3d=cfg.w_dk_3d,
                        w_sharp_3d=w_sharp_now,
                        w_equiv_3d=w_eq_now,
                        w_bg_3d=cfg.w_bg_3d,
                        blank_neg_weight=cfg.blank_neg_weight,
                        rev_neg_weight=cfg.rev_neg_weight,
                        out_eq=out_eq,
                        eq_indices=eq_idx,
                        delta_eq=delta_eq,
                        valid_depth_2d_eq=vd2_eq,
                    )
                    loss_tot = losses["total"]
                    if l2_sp_ref:
                        l2sp = torch.zeros((), device=device, dtype=torch.float32)
                        n_el = 0
                        for nm, p in model.named_parameters():
                            ref = l2_sp_ref.get(nm)
                            if ref is not None:
                                l2sp = l2sp + (p.float() - ref.float()).square().sum()
                                n_el += int(p.numel())
                        loss_tot = loss_tot + float(cfg.l2_sp_weight) * (l2sp / max(n_el, 1))

                if scaler.is_enabled():
                    scaler.scale(loss_tot).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss_tot.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    opt.step()

                with torch.no_grad():
                    d_ema = min(float(cfg.ema_decay), (1.0 + step) / (10.0 + step))
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_sd[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                        else:
                            ema_sd[k].copy_(v.detach())

                if is_main and (step % cfg.log_every == 0 or step == 1):
                    rec = {
                        "step": step,
                        "lr": round(lr_now, 8),
                        "tot": round(float(loss_tot.item()), 5),
                        "mil2d": round(float(losses["mil2d"].item()), 5),
                        "dk3d": round(float(losses["dk3d"].item()), 5),
                        "sh3d": round(float(losses["sharp3d"].item()), 5),
                        "eq3d": round(float(losses["eq3d"].item()), 5),
                        "blk": round(float(losses["blk"].item()), 5),
                        "elapsed_s": round(time.perf_counter() - t_start, 1),
                    }
                    assert log_fp is not None
                    log_fp.write(json.dumps(rec) + "\n")
                    log_fp.flush()
                    print(
                        f"[w21-d3d] step={step:4d}/{cfg.max_steps} lr={lr_now:.2e} tot={rec['tot']:.4f} "
                        f"mil2d={rec['mil2d']:.4f} dk3d={rec['dk3d']:.4f} sh3d={rec['sh3d']:.4f} "
                        f"eq3d={rec['eq3d']:.4f} blk={rec['blk']:.4f} ({rec['elapsed_s']:.0f}s)",
                        flush=True,
                    )

                if step % cfg.val_every == 0 or step == cfg.max_steps:
                    if is_ddp:
                        dist.barrier()
                    abort_flag = torch.zeros(1, device=device, dtype=torch.int32)
                    if is_main:
                        ev_m = _load_ema()
                        mv = evaluate_direct3d_suite(ev_m, dk_val, val_1447_shards, blk_val, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
                        dk_mae = mv["val_dk_ink_z_mae_vx"] if math.isfinite(mv["val_dk_ink_z_mae_vx"]) else 2.5
                        comp = (
                            mv["val_1447_shift_mean"]
                            + 0.04 * mv["val_1447_3d_z_slope"]
                            + 0.04 * mv["val_dk_3d_selectivity"]
                            - 0.02 * dk_mae
                        )
                        blk_ok = max(mv["blank_raw_p99"], mv["blank_3d_max_p99"]) <= float(cfg.max_blank_p99)
                        loc_ok = float(mv["val_dk_3d_selectivity"]) >= 0.05
                        val_rec = {"event": "val", "step": step, "composite_score": round(float(comp), 5), "blank_gate_ok": bool(blk_ok), "loc_gate_ok": bool(loc_ok), **mv}
                        assert log_fp is not None
                        log_fp.write(json.dumps(val_rec) + "\n")
                        log_fp.flush()
                        os.fsync(log_fp.fileno())
                        print(
                            f"[val step={step}] comp={comp:.5f} (blk_ok={blk_ok} loc_ok={loc_ok}) | "
                            f"1447 d0={mv['val_1447_d0']:.4f} sm={mv['val_1447_shift_mean']:.4f} f80={mv['val_1447_fpr80']:.3f} "
                            f"z_slope={mv['val_1447_3d_z_slope']:.3f} | DK z_mae={mv['val_dk_ink_z_mae_vx']:.3f} "
                            f"pk={mv['val_dk_ink_z_mae_packed_vx']:.3f} sel3d={mv['val_dk_3d_selectivity']:.3f} "
                            f"fw={mv['val_dk_3d_fwhm_vx']}vx | blk p50={mv['blank_raw_p50']:.3f} p99={mv['blank_raw_p99']:.3f} "
                            f"3d_p99={mv['blank_3d_max_p99']:.3f}",
                            flush=True,
                        )
                        if blk_ok and loc_ok and comp > best_score:
                            best_score = comp
                            best_metrics = dict(val_rec)
                            export_direct3d_safetensors(
                                ev_m, out_dir / "best_direct3d.safetensors", label_smoothing=cfg.label_smoothing
                            )
                            os.chmod(out_dir / "best_direct3d.safetensors", 0o644)
                        export_direct3d_safetensors(
                            ev_m, out_dir / "latest_direct3d.safetensors", label_smoothing=cfg.label_smoothing
                        )
                        os.chmod(out_dir / "latest_direct3d.safetensors", 0o644)
                        del ev_m
                        _atomic_write_json(
                            out_dir / "status.json",
                            {
                                "arch": "paranke_resunet3d_direct3d",
                                "status": "completed" if step >= cfg.max_steps else "running",
                                "step": step,
                                "planned": cfg.max_steps,
                                "best_composite_score": round(float(best_score), 5),
                                "best_val": best_metrics,
                                "last_val": val_rec,
                                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            },
                        )
                        if cfg.max_collapse_drop > 0.0 and step >= max(400, 2 * cfg.val_every) and mv["val_1447_shift_mean"] < (step0_1447_sm - float(cfg.max_collapse_drop)):
                            abort_flag.fill_(1)
                            print(f"[w21-d3d] EARLY ABORT at step={step}: 1447 sm collapsed {step0_1447_sm:.4f} -> {mv['val_1447_shift_mean']:.4f}", flush=True)
                    if is_ddp:
                        dist.broadcast(abort_flag, src=0)
                        dist.barrier()
                    if int(abort_flag.item()) != 0:
                        raise RuntimeError(f"Early collapse abort at step={step}")
    finally:
        if log_fp is not None:
            log_fp.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()
    return {"best_composite_score": best_score, "best_val": best_metrics}


def parse_args(argv: list[str] | None = None) -> TrainDirect3DConfig:
    ap = argparse.ArgumentParser(description="Wave-21 Direct-3D On-Sheet Ink Field Trainer (ParankeResUNet3D + Boltzmann MIL + 3D Scale Jitter)")
    ap.add_argument("--py-overlay", default="")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--dreamskid-tar", required=True)
    ap.add_argument("--extra-shard-tars", nargs="*", default=[])
    ap.add_argument("--exclude-shard-patterns", nargs="*", default=[])
    ap.add_argument("--blank-tar", required=True)
    ap.add_argument("--val-1447-tar", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--margin-z", type=int, default=256)
    ap.add_argument("--mil-pool-tau", type=float, default=0.50)
    ap.add_argument("--dreamskid-val-frac", type=float, default=0.15)
    ap.add_argument("--blank-val-frac", type=float, default=0.15)
    ap.add_argument("--dreamskid-sample-frac", type=float, default=0.25)
    ap.add_argument("--blank-sample-frac", type=float, default=0.10)
    ap.add_argument("--tile-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--equiv-k", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=2600)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--min-lr", type=float, default=3.0e-6)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--l2-sp-weight", type=float, default=15.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--label-smoothing", type=float, default=0.45)
    ap.add_argument("--max-d-jitter", type=float, default=3.0)
    ap.add_argument("--scale-lo", type=float, default=0.88)
    ap.add_argument("--scale-hi", type=float, default=1.12)
    ap.add_argument("--p-scale-aug", type=float, default=0.70)
    ap.add_argument("--p-reverse-polarity", type=float, default=0.25)
    ap.add_argument("--w-mil-2d", type=float, default=1.0)
    ap.add_argument("--w-hard-neg", type=float, default=0.80)
    ap.add_argument("--w-dk-3d", type=float, default=1.25)
    ap.add_argument("--w-sharp-3d", type=float, default=0.35)
    ap.add_argument("--w-equiv-3d", type=float, default=0.60)
    ap.add_argument("--w-bg-3d", type=float, default=0.50)
    ap.add_argument("--blank-neg-weight", type=float, default=1.25)
    ap.add_argument("--rev-neg-weight", type=float, default=0.45)
    ap.add_argument("--max-blank-p99", type=float, default=0.52)
    ap.add_argument("--max-collapse-drop", type=float, default=0.045)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--balance-alpha", type=float, default=0.5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp-dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--no-auto-ddp", action="store_true")
    a = ap.parse_args(argv)
    return TrainDirect3DConfig(
        init_ckpt=a.init_ckpt,
        dreamskid_tar=a.dreamskid_tar,
        extra_shard_tars=list(a.extra_shard_tars),
        exclude_shard_patterns=list(a.exclude_shard_patterns),
        blank_tar=a.blank_tar,
        val_1447_tar=a.val_1447_tar,
        out_dir=a.out_dir,
        margin_z=a.margin_z,
        mil_pool_tau=a.mil_pool_tau,
        dreamskid_val_frac=a.dreamskid_val_frac,
        blank_val_frac=a.blank_val_frac,
        dreamskid_sample_frac=a.dreamskid_sample_frac,
        blank_sample_frac=a.blank_sample_frac,
        tile_size=a.tile_size,
        batch_size=a.batch_size,
        equiv_k=a.equiv_k,
        max_steps=a.max_steps,
        warmup_steps=a.warmup_steps,
        val_every=a.val_every,
        log_every=a.log_every,
        lr=a.lr,
        min_lr=a.min_lr,
        head_lr_mult=a.head_lr_mult,
        weight_decay=a.weight_decay,
        l2_sp_weight=a.l2_sp_weight,
        ema_decay=a.ema_decay,
        label_smoothing=a.label_smoothing,
        max_d_jitter=a.max_d_jitter,
        scale_lo=a.scale_lo,
        scale_hi=a.scale_hi,
        p_scale_aug=a.p_scale_aug,
        p_reverse_polarity=a.p_reverse_polarity,
        w_mil_2d=a.w_mil_2d,
        w_hard_neg=a.w_hard_neg,
        w_dk_3d=a.w_dk_3d,
        w_sharp_3d=a.w_sharp_3d,
        w_equiv_3d=a.w_equiv_3d,
        w_bg_3d=a.w_bg_3d,
        blank_neg_weight=a.blank_neg_weight,
        rev_neg_weight=a.rev_neg_weight,
        max_blank_p99=a.max_blank_p99,
        max_collapse_drop=a.max_collapse_drop,
        grad_checkpoint=(not a.no_grad_checkpoint),
        balance_alpha=a.balance_alpha,
        num_workers=a.num_workers,
        amp_dtype=a.amp_dtype,
        seed=a.seed,
    )


if __name__ == "__main__":
    if "RANK" not in os.environ and "--no-auto-ddp" not in sys.argv:
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpu > 1:
            import socket

            env = os.environ.copy()
            if OVERLAY and os.path.isdir(OVERLAY):
                env["VESUVIUS_PY_OVERLAY"] = OVERLAY
            env.setdefault("OMP_NUM_THREADS", "4")
            env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _sock:
                _sock.bind(("127.0.0.1", 0))
                _port = _sock.getsockname()[1]
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                f"--nproc_per_node={n_gpu}",
                f"--master_port={_port}",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ]
            raise SystemExit(subprocess.call(cmd, env=env))
    train_paranke_direct3d(parse_args())
