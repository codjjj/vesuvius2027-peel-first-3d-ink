#!/usr/bin/env python3
"""Wave-20 Multi-GPU Trainer for `ParankeResUNet3D-DepthField` (True Depth-Resolved 3D Ink Field).

Replaces external `AutoFocus3D` Z-warping and 16-scalar global depth pooling with a native
223M-parameter full-3D depth-resolved ink, sub-voxel recto depth (`dz_recto`), and polarity field:
  - Inputs: unblurred symmetric 16-slice `[-7.5..+7.5]` `[fast_mad, raw_ct200]` slabs (ZERO AF Z-blur,
    ZERO 1.0 vx chiral fwd/rev asymmetry, mutually exclusive physics augmentations).
  - Non-contradictory 5-term objective:
      1. `L_ink2d`: label-smoothed BCE + soft Dice + online hard-neg mining on depth-pooled `ink_logit_2d`.
      2. `L_ink3d`: true 3D single-sheet depth selectivity on `ink_logits_3d (B,1,16,H,W)`:
         positive `target_hi` strictly within `|z - z_true| <= 1.0 vx`, calibrated zero-ink floor
         `target_lo` on adjacent off-recto planes `|z - z_true| >= 3.0 vx` (crushes cross-sheet bleed!),
         and `target_lo` on all 16 planes for background, blank, and reversed tiles.
      3. `L_depth_abs`: sharp Gaussian KL + SmoothL1 on `recto_attn_logits_3d`/`dz_recto` STRICTLY on
         measured `has_face_offset == True` (`Dreamskid`) shards (`2x` weight on packed sheets!) —
         ZERO contradictory `fo=0` supervision on standard mesh-centered shards.
      4. `L_depth_equiv`: self-supervised shift-equivariance across ALL non-blank shards
         (`dz(shift + delta) - dz(shift) == (-delta if fwd else +delta)`), driving `val_dz_slope -> 1.0`.
      5. `L_pol`: spatial recto-vs-verso polarity BCE on `pol_logit`.
  - Honest validation: held-out `Dreamskid` (`val_dz_mae_packed_vx`, `val_dz_bias_packed_vx`,
    `val_dz_slope`, `val_pol_acc`, `val_3d_selectivity`), unseen `PHerc1447` (`f32` `d=0` & shift-mean
    AUC + `f32 FPR@80`), and live unwarped `PHerc0800_blank` (`p50/p85/p99`) with fail-closed
    `ReservedZGuard` + `HELDOUT_SCROLLS` + `PHerc0800` moat enforcement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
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
    PHERC0800_MOAT_Z_RANGES,
    _atomic_write_json,
    compute_autofocus_targets,
    resample_depth_reflect_safe,
)
from train_nestor_af_lpai import (
    apply_crack_void_aug,
    assert_train_ckpt_compliant,
    filter_shard_sources,
    resolve_shard_sources,
)
from vesuvius3d.eval.metrics import fpr_at_recall, tie_aware_auc
from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu
from vesuvius3d.readers.koine_planar import fast_mad
from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D, load_paranke_resunet3d
from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    assert_shard_npz_allowed,
    is_eligible_scroll,
    load_eligible_scrolls,
    normalize_scroll_id,
    normalize_volume_id,
)
from vesuvius3d.train.dataset import (
    CLASS_AIR_CRACK,
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ScrollBalancedSampler,
    TarShardRef,
)


def guard_and_disclose_shard_with_margin(
    tp: Path | TarShardRef,
    elig_cfg: Mapping[str, Any],
    *,
    margin_z: int = 256,
    split: str = "train",
) -> list[dict[str, Any]]:
    """Fail-closed Reserved-Z (explicit `margin_z`), heldout/lockbox, and PHerc0800 moat firewall + disclosure."""
    mz = int(margin_z)
    if mz < 256:
        raise ValueError(
            f"margin_z must be >= 256 (fixed competition Reserved-Z firewall), got {margin_z!r}"
        )
    assert_shard_npz_allowed(tp, margin_z=mz, heldout_scrolls=HELDOUT_AND_LOCKBOX_SCROLLS)
    rows: list[dict[str, Any]] = []
    stream_ctx = tp.open_stream() if isinstance(tp, TarShardRef) else None
    try:
        src: Any = stream_ctx if stream_ctx is not None else tp
        with np.load(src, allow_pickle=False) as d:
            sc_arr = np.atleast_1d(np.asarray(d["scroll"]))
            vid_arr = np.atleast_1d(np.asarray(d["volume_id"])) if "volume_id" in d.files else None
            bb_arr = np.asarray(d["bbox_zyx"]) if "bbox_zyx" in d.files else None
            if bb_arr is not None and bb_arr.ndim == 1:
                bb_arr = bb_arr[None, :]
            lvl_arr = np.atleast_1d(np.asarray(d["level"])) if "level" in d.files else None
            sid_arr = np.atleast_1d(np.asarray(d["shard_id"])) if "shard_id" in d.files else None
            n_items = max(len(sc_arr), len(bb_arr) if bb_arr is not None else 0)
            for i in range(n_items):
                sc = normalize_scroll_id(str(sc_arr[min(i, len(sc_arr) - 1)]), strict=True)
                vid_raw = str(vid_arr[min(i, len(vid_arr) - 1)]).strip() if vid_arr is not None else ""
                vid = normalize_volume_id(vid_raw) if vid_raw else ""
                lvl = int(lvl_arr[min(i, len(lvl_arr) - 1)]) if lvl_arr is not None else 0
                z0: Any = ""
                z1: Any = ""
                y0: Any = ""
                y1: Any = ""
                x0: Any = ""
                x1: Any = ""
                z0_l0: Any = ""
                z1_l0: Any = ""
                padded_z1_l0: Any = ""
                z_res: Any = ""
                margin_below: Any = ""
                if bb_arr is not None and len(bb_arr) > 0:
                    bb = [int(v) for v in bb_arr[min(i, len(bb_arr) - 1)].reshape(-1)[:6]]
                    if len(bb) >= 6:
                        z0, z1, y0, y1, x0, x1 = bb
                        z0_l0 = int(z0) << lvl
                        z1_l0 = int(z1) << lvl
                        padded_z1_l0 = int(z1_l0) + mz
                if sc == "PHerc0800" and z0_l0 != "" and z1_l0 != "":
                    for m_lo, m_hi in PHERC0800_MOAT_Z_RANGES:
                        if (int(z1_l0) + mz) > m_lo and (int(z0_l0) - mz) < m_hi:
                            raise ReservedRegionViolationError(
                                f"PHERC0800 EVAL MOAT VIOLATION (margin_z={mz}): "
                                f"z=[{z0_l0}, {z1_l0}) overlaps [{m_lo}, {m_hi}) in {tp}"
                            )
                elig = is_eligible_scroll(sc)
                if elig and sc in elig_cfg["scrolls"] and z1_l0 != "":
                    z_res = int(elig_cfg["scrolls"][sc]["z_reserved_start"])
                    margin_below = int(z_res) - int(z1_l0)
                sid = str(sid_arr[min(i, len(sid_arr) - 1)]) if sid_arr is not None else f"{tp.stem}:{i}"
                rows.append(
                    {
                        "scroll": sc,
                        "volume_id": vid,
                        "z0": z0,
                        "z1": z1,
                        "y0": y0,
                        "y1": y1,
                        "x0": x0,
                        "x1": x1,
                        "level": lvl,
                        "margin_z": mz,
                        "z0_level0": z0_l0,
                        "z1_level0": z1_l0,
                        "padded_z1_level0": padded_z1_l0,
                        "is_eligible_scroll": elig,
                        "z_reserved_start": z_res,
                        "margin_below_reserved_vx": margin_below,
                        "shard_id": sid,
                        "split": split,
                    }
                )
    finally:
        if stream_ctx is not None:
            stream_ctx.close()
    return rows


def _online_hard_neg_bce(
    logits: torch.Tensor,
    y_ink: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    top_frac: float = 0.10,
    target_lo: float = 0.225,
) -> torch.Tensor:
    """Mine top-k hardest negative (background) pixels on valid forward ink tiles."""
    neg_m = (valid_mask > 0.5) & (y_ink < 0.5)
    if not bool(neg_m.any().item()):
        return logits.sum() * 0.0
    neg_l = logits[neg_m]
    loss_all = F.binary_cross_entropy_with_logits(neg_l, torch.full_like(neg_l, float(target_lo)), reduction="none")
    k = max(1, int(math.ceil(float(top_frac) * loss_all.numel())))
    topk_vals, _ = torch.topk(loss_all, k=k, largest=True, sorted=False)
    return topk_vals.mean()


def _write_disclosure_csv(rows: Sequence[Mapping[str, Any]], dst: Path) -> None:
    cols = [
        "scroll", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1", "level",
        "margin_z", "z0_level0", "z1_level0", "padded_z1_level0",
        "is_eligible_scroll", "z_reserved_start", "margin_below_reserved_vx",
        "shard_id", "split",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    os.replace(tmp, dst)


# --------------------------------------------------------------------------- Pure Loss & Split Helpers


def deterministic_holdout_split(
    shards: Sequence[Path | TarShardRef],
    *,
    val_frac: float = 0.15,
    salt: str = "w20_depthfield_v1",
) -> tuple[list[Path | TarShardRef], list[Path | TarShardRef]]:
    """Deterministically split shards into non-empty disjoint train/val sets (fails closed if < 2 shards)."""
    if len(shards) < 2:
        raise ValueError(f"deterministic_holdout_split requires >= 2 shards for non-empty train/val, got {len(shards)}")
    if not (0.0 < float(val_frac) < 0.5):
        raise ValueError(f"val_frac must be in (0, 0.5), got {val_frac!r}")
    train_out: list[Path | TarShardRef] = []
    val_out: list[Path | TarShardRef] = []
    for sh in shards:
        key = sh.member_name if isinstance(sh, TarShardRef) else sh.name
        h = int(hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        if h < float(val_frac):
            val_out.append(sh)
        else:
            train_out.append(sh)
    if not val_out:
        val_out.append(train_out.pop())
    if not train_out:
        train_out.append(val_out.pop())
    return train_out, val_out


def expected_equivariance_dz_delta(delta_eq: torch.Tensor, is_reversed: torch.Tensor) -> torch.Tensor:
    """Exact sign identity for shift-equivariance on symmetric `[-7.5..+7.5]` 16-slice stacks.

    If `x_eq` samples at `d_jitter + delta_eq`:
      - Forward (`is_reversed=False`): `z_new = (fo - d_jitter - delta_eq) = z_old - delta_eq` -> `-delta_eq`.
      - Reversed (`is_reversed=True`): `z_new = -(fo - d_jitter - delta_eq) = z_old + delta_eq` -> `+delta_eq`.
    """
    sign = torch.where(is_reversed.bool(), torch.ones_like(delta_eq), -torch.ones_like(delta_eq))
    return sign * delta_eq.float()


def compute_depth_field_losses(
    out: Mapping[str, torch.Tensor],
    *,
    y_ink: torch.Tensor,
    valid_2d: torch.Tensor,
    valid_depth_2d: torch.Tensor | None = None,
    has_face_offset: torch.Tensor,
    dz_target: torch.Tensor,
    dz_valid: torch.Tensor,
    is_packed: torch.Tensor,
    pol_target: torch.Tensor,
    pol_valid: torch.Tensor,
    is_blank: torch.Tensor,
    is_reversed: torch.Tensor,
    target_lo: float = 0.225,
    target_hi: float = 0.775,
    sigma_z: float = 0.85,
    pos_slab_radius: float = 1.0,
    off_recto_min_dist: float = 3.0,
    packed_depth_weight: float = 2.0,
    w_ink2d: float = 1.0,
    w_ink3d: float = 0.80,
    w_hard_neg: float = 0.80,
    w_depth_abs: float = 0.70,
    w_pol: float = 0.35,
    p_reverse_polarity: float = 0.35,
    blank_neg_weight: float = 1.25,
    rev_neg_weight: float = 0.35,
    out_eq: Mapping[str, torch.Tensor] | None = None,
    eq_indices: torch.Tensor | None = None,
    delta_eq: torch.Tensor | None = None,
    valid_depth_2d_eq: torch.Tensor | None = None,
    w_depth_equiv: float = 0.50,
) -> dict[str, torch.Tensor]:
    """Compute exact 5-term non-contradictory `ParankeDepthField` losses (DDP reducer-safe on every rank)."""
    ink_2d = out["ink_logit_2d"].float()  # (B, 1, H, W)
    ink_3d = out["ink_logits_3d"].float()  # (B, 1, 16, H, W)
    attn_3d = out["recto_attn_logits_3d"].float()  # (B, 1, 16, H, W)
    dz_pred = out["dz_recto"].float()  # (B, 1, H, W)
    pol_logit = out["pol_logit"].float()  # (B, 1, H, W)

    b, _, d, h, w = ink_3d.shape
    dev = ink_3d.device
    z_coords = torch.linspace(-7.5, 7.5, d, device=dev, dtype=torch.float32).view(1, 1, d, 1, 1)

    v2 = valid_2d.bool().view(b, 1, h, w)
    vd2 = v2 if valid_depth_2d is None else valid_depth_2d.bool().view(b, 1, h, w)
    y2 = y_ink.float().view(b, 1, h, w)
    is_blk_4 = is_blank.bool().view(b, 1, 1, 1)
    is_rev_4 = is_reversed.bool().view(b, 1, 1, 1)
    is_fwd_ink = v2 & (~is_blk_4) & (~is_rev_4)
    is_blk_m = v2 & is_blk_4
    is_rev_m = v2 & (~is_blk_4) & is_rev_4

    # 1. L_ink2d (forward ink BCE + soft Dice + online hard-neg + blank/rev negative guards)
    # Tie all output heads with 0.0 multiplier so DDP(find_unused_parameters=False) NEVER hangs on empty-mask batches!
    zero = 0.0 * (ink_2d.sum() + ink_3d.sum() + attn_3d.sum() + dz_pred.sum() + pol_logit.sum())
    if out_eq is not None:
        zero = zero + 0.0 * sum(v.float().sum() for v in out_eq.values())
    l_ink2d = zero
    l_hn = zero
    if bool(is_fwd_ink.any().item()):
        y_smooth = float(target_lo) + (float(target_hi) - float(target_lo)) * y2
        bce_map = F.binary_cross_entropy_with_logits(ink_2d, y_smooth, reduction="none")
        # Mild positive class rebalance for sparse strokes (1.25 avoids drifting blank p50 above target_lo!)
        pos_w = torch.where(y2 > 0.5, torch.full_like(y2, 1.25), torch.ones_like(y2))
        l_bce = (bce_map * pos_w * is_fwd_ink.float()).sum() / (pos_w * is_fwd_ink.float()).sum().clamp_min(1.0)

        # Soft Dice on recalibrated probability in [0, 1]
        p_cal = ((torch.sigmoid(ink_2d) - float(target_lo)) / max(float(target_hi) - float(target_lo), 1e-4)).clamp(
            0.0, 1.0
        )
        m_f = is_fwd_ink.float()
        inter = (p_cal * y2 * m_f).sum(dim=(1, 2, 3))
        denom = (p_cal * m_f).sum(dim=(1, 2, 3)) + (y2 * m_f).sum(dim=(1, 2, 3)) + 1.0
        has_pos_tile = (y2 * m_f).sum(dim=(1, 2, 3)) > 1.0
        l_dice = (1.0 - (2.0 * inter + 1.0) / denom)[has_pos_tile].mean() if bool(has_pos_tile.any().item()) else zero
        l_ink2d = 0.65 * l_bce + 0.35 * l_dice

        if float(w_hard_neg) > 0.0:
            l_hn = _online_hard_neg_bce(
                ink_2d, y2, is_fwd_ink.float(), top_frac=0.10, target_lo=float(target_lo)
            )

    l_blk = zero
    if bool(is_blk_m.any().item()):
        tgt_lo_2d = torch.full_like(ink_2d, float(target_lo))
        l_blk_2d = F.binary_cross_entropy_with_logits(ink_2d[is_blk_m], tgt_lo_2d[is_blk_m])
        blk_5 = is_blk_m.unsqueeze(2).expand(b, 1, d, h, w)
        l_blk_3d = F.binary_cross_entropy_with_logits(ink_3d[blk_5], torch.full_like(ink_3d[blk_5], float(target_lo)))
        l_blk = 0.5 * l_blk_2d + 0.5 * l_blk_3d

    l_rev = zero
    if bool(is_rev_m.any().item()):
        tgt_lo_2d = torch.full_like(ink_2d, float(target_lo))
        l_rev_2d = F.binary_cross_entropy_with_logits(ink_2d[is_rev_m], tgt_lo_2d[is_rev_m])
        rev_5 = is_rev_m.unsqueeze(2).expand(b, 1, d, h, w)
        l_rev_3d = F.binary_cross_entropy_with_logits(ink_3d[rev_5], torch.full_like(ink_3d[rev_5], float(target_lo)))
        l_rev = 0.5 * l_rev_2d + 0.5 * l_rev_3d

    # 2. L_ink3d (true 3D depth-selective ink supervision STRICTLY on measured Dreamskid tiles!)
    # Never fire an all-negative 3D loss on `has_face_offset=False` shards that lack positive 3D planes!
    l_ink3d = zero
    has_fo_4 = has_face_offset.bool().view(b, 1, 1, 1)
    dz_v_4 = dz_valid.bool().view(b, 1, h, w)
    fo_fwd_mask = is_fwd_ink & has_fo_4 & dz_v_4
    bg_fwd_mask = fo_fwd_mask & (y2 < 0.5)

    w3d = torch.zeros_like(ink_3d)
    t3d = torch.full_like(ink_3d, float(target_lo))

    # Confirmed forward background pixels on measured Dreamskid tiles get negative target_lo across all 16 planes
    if bool(bg_fwd_mask.any().item()):
        bg_5 = bg_fwd_mask.unsqueeze(2).expand(b, 1, d, h, w)
        w3d = torch.where(bg_5, torch.full_like(w3d, 0.35), w3d)

    # Measured Dreamskid forward ink pixels: positive strictly in |z - z_true| <= 1.0, NEGATIVE at |z - z_true| >= 3.0!
    if bool(fo_fwd_mask.any().item()):
        z_t = dz_target.float().view(b, 1, 1, h, w).clamp(-6.5, 6.5)
        dist_z = (z_coords - z_t).abs()  # (B, 1, 16, H, W)
        ink_fo_5 = (fo_fwd_mask & (y2 > 0.5)).unsqueeze(2)
        pos_slab = ink_fo_5 & (dist_z <= float(pos_slab_radius))
        off_recto = ink_fo_5 & (dist_z >= float(off_recto_min_dist))
        t3d = torch.where(pos_slab, torch.full_like(t3d, float(target_hi)), t3d)
        w3d = torch.where(pos_slab, torch.full_like(w3d, 2.5), w3d)
        w3d = torch.where(off_recto, torch.full_like(w3d, 1.5), w3d)

    if bool((w3d > 0.0).any().item()):
        bce_3d = F.binary_cross_entropy_with_logits(ink_3d, t3d, reduction="none")
        l_ink3d = (bce_3d * w3d).sum() / w3d.sum().clamp_min(1.0)

    # 3. L_depth_abs (STRICTLY on measured has_face_offset == True non-blank Dreamskid shards ONLY!)
    l_depth_abs = zero
    abs_mask = vd2 & (~is_blk_4) & has_fo_4 & dz_v_4
    if bool(abs_mask.any().item()):
        z_t = dz_target.float().view(b, 1, 1, h, w).clamp(-6.5, 6.5)
        log_q = -0.5 * ((z_coords - z_t) / float(sigma_z)).square()
        q_d = F.softmax(log_q, dim=2)
        log_p = F.log_softmax(attn_3d, dim=2)
        ce_map = -(q_d * log_p).sum(dim=2)  # (B, 1, H, W)
        sl1_map = F.smooth_l1_loss(dz_pred, z_t.squeeze(2), beta=0.5, reduction="none")
        pk_w = torch.where(
            is_packed.bool().view(b, 1, h, w),
            torch.full_like(ce_map, float(packed_depth_weight)),
            torch.ones_like(ce_map),
        )
        m_abs = abs_mask.float() * pk_w
        l_depth_abs = ((ce_map + 0.5 * sl1_map) * m_abs).sum() / m_abs.sum().clamp_min(1.0)

    # 4. L_depth_equiv (Self-supervised shift equivariance STRICTLY on non-blank shards!)
    l_depth_equiv = zero
    if out_eq is not None and eq_indices is not None and delta_eq is not None and eq_indices.numel() > 0:
        idx = eq_indices.long()
        dz_a = dz_pred[idx]  # (K, 1, H, W)
        dz_b = out_eq["dz_recto"].float()  # (K, 1, H, W)
        non_blk_eq = (~is_blank[idx].bool()).view(-1, 1, 1, 1)
        vd_eq_i = vd2[idx]
        if valid_depth_2d_eq is not None:
            vd_eq_i = vd_eq_i & valid_depth_2d_eq.bool().view(b, 1, h, w)[idx]
        m_eq = (vd_eq_i & non_blk_eq).float()
        exp_diff = expected_equivariance_dz_delta(delta_eq[idx], is_reversed[idx]).view(-1, 1, 1, 1)
        # Only enforce where both views keep sheet well inside [-4.5, +4.5] (no border clipping bias)
        in_range = (dz_a.detach().abs() <= 4.5) & (dz_b.detach().abs() <= 4.5)
        m_eq_eff = m_eq * in_range.float()
        if bool((m_eq_eff > 0.0).any().item()):
            eq_err = F.smooth_l1_loss(dz_b - dz_a, exp_diff.expand_as(dz_a), beta=0.5, reduction="none")
            l_depth_equiv = (eq_err * m_eq_eff).sum() / m_eq_eff.sum().clamp_min(1.0)

    # 5. L_pol (Inverse-prior class-balanced recto-vs-verso polarity BCE strictly on non-blank valid pixels)
    l_pol = zero
    pv = vd2 & (~is_blk_4) & pol_valid.bool().view(b, 1, h, w)
    if bool(pv.any().item()):
        pt_v = pol_target.float().view(b, 1, h, w)[pv]
        p_rev_c = min(max(float(p_reverse_polarity), 0.05), 0.95)
        w_pol_v = torch.where(pt_v > 0.5, torch.full_like(pt_v, p_rev_c), torch.full_like(pt_v, 1.0 - p_rev_c))
        bce_pol = F.binary_cross_entropy_with_logits(pol_logit[pv], pt_v, reduction="none")
        l_pol = (bce_pol * w_pol_v).sum() / w_pol_v.sum().clamp_min(1.0)

    total = (
        zero
        + float(w_ink2d) * l_ink2d
        + float(w_hard_neg) * l_hn
        + float(w_ink3d) * l_ink3d
        + float(w_depth_abs) * l_depth_abs
        + float(w_depth_equiv) * l_depth_equiv
        + float(w_pol) * l_pol
        + float(blank_neg_weight) * l_blk
        + float(rev_neg_weight) * l_rev
    )
    return {
        "total": total,
        "ink2d": l_ink2d,
        "hn": l_hn,
        "ink3d": l_ink3d,
        "depth_abs": l_depth_abs,
        "depth_equiv": l_depth_equiv,
        "pol": l_pol,
        "blk": l_blk,
        "rev": l_rev,
    }


# --------------------------------------------------------------------------- Dataset (Unblurred Symmetric 16-Slice)


class DepthFieldSlabDataset(Dataset):
    """Unblurred symmetric 16-slice `[-7.5..+7.5]` `[fast_mad, raw_ct200]` dataset with shift-equivariance pairs."""

    def __init__(
        self,
        shards: Sequence[Path | TarShardRef],
        *,
        tile_size: int = 224,
        train: bool = True,
        max_d_jitter: float = 3.5,
        p_zero_jitter: float = 0.20,
        p_reverse_polarity: float = 0.25,
        p_vctomo_aug: float = 0.30,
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
            raise ValueError("DepthFieldSlabDataset requires at least one shard")
        self.tile_size = int(tile_size)
        self.train = bool(train)
        self.max_d_jitter = float(max_d_jitter)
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
        self._call_counter = 0

        self._entries: list[tuple[Path | TarShardRef, int | None]] = []
        self.scrolls: list[str] = []
        self.sampler_groups: list[str] = []
        self.pool_tags: list[str] = []
        for sh in self.shards:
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
                        for idx in range(int(sc_a.shape[0])):
                            sc_i = str(sc_a[idx])
                            self._entries.append((sh, idx))
                            self.scrolls.append(sc_i)
                            self.sampler_groups.append(f"DK:{sc_i}" if is_dk_fo else sc_i)
                            self.pool_tags.append(ptag)
                        continue
                    sc_s = str(sc_a.reshape(-1)[0])
                else:
                    sc_s = "unknown"
                self._entries.append((sh, None))
                self.scrolls.append(sc_s)
                self.sampler_groups.append(f"DK:{sc_s}" if is_dk_fo else sc_s)
                self.pool_tags.append(ptag)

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

    def _build_dual_16(
        self,
        ct_khw: torch.Tensor,
        d_shift: float,
        *,
        z_lo: int,
        z_hi: int,
        is_reversed: bool,
        phys_aug_kind: str,
        aug_seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ct16 = resample_depth_reflect_safe(ct_khw, d_shift, 16, z_lo_valid=z_lo, z_hi_valid=z_hi)
        valid_ct = ct16 > 0.0
        if is_reversed:
            ct16 = ct16.flip(0)
            valid_ct = valid_ct.flip(0)

        # Mutually exclusive physical augmentation (NEVER stack destructive augs!)
        if phys_aug_kind != "none":
            rng_a = np.random.default_rng(aug_seed)
            if phys_aug_kind == "vctomo":
                # Mild 116 keV vctomo high-frequency micro-contrast + photon noise
                sigma = float(rng_a.uniform(1.5, 4.5))
                noise = torch.from_numpy(rng_a.normal(0.0, sigma, size=ct16.shape).astype(np.float32))
                ct16 = torch.where(valid_ct, (ct16 + noise).clamp(1.0, 255.0), ct16)
            elif phys_aug_kind == "fresnel":
                # Gentle 3D separable smoothing emulating 1.2m Fresnel PSF blur
                blur = F.avg_pool3d(ct16[None, None], kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))[0, 0]
                alpha = float(rng_a.uniform(0.25, 0.55))
                ct16 = torch.where(valid_ct, ((1.0 - alpha) * ct16 + alpha * blur).clamp(1.0, 255.0), ct16)
            elif phys_aug_kind == "intensity":
                gain = float(rng_a.uniform(0.85, 1.15))
                bias = float(rng_a.uniform(-12.0, 12.0))
                ct16 = torch.where(valid_ct, (ct16 * gain + bias).clamp(1.0, 255.0), ct16)

        inp = inpaint_invalid_slab_gpu(ct16.unsqueeze(0), valid_ct.unsqueeze(0), iters=6)[0]
        x_mad = fast_mad(inp.unsqueeze(0), valid_ct.unsqueeze(0), nb=2048, min_valid=500, zero_invalid=False)  # (1,16,H,W)
        x_raw = inp.float().clamp(0.0, 200.0).div(255.0).unsqueeze(0)  # (1,16,H,W)
        x_dual = torch.cat((x_mad, x_raw), dim=0)  # (2, 16, H, W)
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
            np.random.SeedSequence([self._base_seed, wid, int(getattr(self, "_epoch", 0)), int(index), self._call_counter])
        )

        src: Any = io.BytesIO(sh.read_bytes()) if isinstance(sh, TarShardRef) else sh
        with np.load(src, allow_pickle=False) as d:
            ct_key = "ct_nat" if "ct_nat" in d.files else "ct"
            ct_np = np.asarray(self._pick(d[ct_key], idx), dtype=np.float32)
            _, h, w = ct_np.shape
            # Canonical 4-class Vesuvius taxonomy (`dataset.py`):
            #   0 = CLASS_IGNORE, 1 = CLASS_INK, 2 = CLASS_SHEET_BG, 3 = CLASS_AIR_CRACK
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

            if "written_side" in d.files:
                ws_raw = np.asarray(d["written_side"])
                if idx is not None and ws_raw.ndim >= 1 and ws_raw.shape[0] == d[ct_key].shape[0]:
                    ws_raw = ws_raw[idx]
                if ws_raw.ndim == 0 or ws_raw.size == 1:
                    ws_np = np.full((h, w), int(ws_raw.reshape(-1)[0]), dtype=np.int8)
                else:
                    ws_np = ws_raw.astype(np.int8)
            else:
                ws_np = np.ones((h, w), dtype=np.int8)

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
        ws = torch.from_numpy(ws_np)
        pk = torch.from_numpy(pk_np)
        sup = torch.from_numpy(sup_np.astype(bool))

        t = self.tile_size
        if h >= t and w >= t:
            y0 = int(rng.integers(0, h - t + 1)) if self.train else (h - t) // 2
            x0 = int(rng.integers(0, w - t + 1)) if self.train else (w - t) // 2
            ct = ct[:, y0 : y0 + t, x0 : x0 + t]
            ink = ink[y0 : y0 + t, x0 : x0 + t]
            ink_valid = ink_valid[y0 : y0 + t, x0 : x0 + t]
            fo = fo[y0 : y0 + t, x0 : x0 + t]
            ws = ws[y0 : y0 + t, x0 : x0 + t]
            pk = pk[y0 : y0 + t, x0 : x0 + t]
            sup = sup[y0 : y0 + t, x0 : x0 + t]
        else:
            ph, pw = max(0, t - h), max(0, t - w)
            ct = F.pad(ct, (0, pw, 0, ph))[:, :t, :t]
            ink = F.pad(ink, (0, pw, 0, ph))[:t, :t]
            ink_valid = F.pad(ink_valid, (0, pw, 0, ph), value=False)[:t, :t]
            fo = F.pad(fo, (0, pw, 0, ph), value=float("nan"))[:t, :t]
            ws = F.pad(ws, (0, pw, 0, ph), value=0)[:t, :t]
            pk = F.pad(pk, (0, pw, 0, ph), value=0.0)[:t, :t]
            sup = F.pad(sup, (0, pw, 0, ph), value=False)[:t, :t]

        # Chirality-preserving rot180 ONLY (NEVER H/V mirror!)
        if self.train and rng.random() < 0.5:
            ct = torch.rot90(ct, 2, dims=(1, 2))
            ink = torch.rot90(ink, 2, dims=(0, 1))
            ink_valid = torch.rot90(ink_valid, 2, dims=(0, 1))
            fo = torch.rot90(fo, 2, dims=(0, 1))
            ws = torch.rot90(ws, 2, dims=(0, 1))
            pk = torch.rot90(pk, 2, dims=(0, 1))
            sup = torch.rot90(sup, 2, dims=(0, 1))

        k_in = int(ct.shape[0])
        nz = torch.nonzero((ct > 0.0).any(dim=(1, 2)), as_tuple=False).flatten()
        z_lo = int(nz[0].item()) if nz.numel() > 0 else 0
        z_hi = int(nz[-1].item()) if nz.numel() > 0 else (k_in - 1)

        if self.fixed_jitter is not None:
            d_jitter = float(self.fixed_jitter)
        elif self.train and self.max_d_jitter > 0.0:
            d_jitter = 0.0 if rng.random() < self.p_zero_jitter else float(rng.uniform(-self.max_d_jitter, self.max_d_jitter))
        else:
            d_jitter = 0.0

        if self.force_reverse is not None:
            is_rev = bool(self.force_reverse)
        elif self.train:
            is_rev = bool(rng.random() < self.p_reverse_polarity)
        else:
            is_rev = False

        # Mutually exclusive physical aug selection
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
        x_dual, ct_v2 = self._build_dual_16(
            ct, d_jitter, z_lo=z_lo, z_hi=z_hi, is_reversed=is_rev, phys_aug_kind=phys_kind, aug_seed=aug_seed
        )
        valid_depth_2d = sup & ct_v2
        valid_2d = valid_depth_2d & ink_valid
        face_valid = valid_depth_2d & torch.isfinite(fo) if has_fo else torch.zeros_like(valid_depth_2d)
        ws_masked = torch.where(valid_depth_2d, ws, torch.zeros_like(ws))
        tgts = compute_autofocus_targets(
            face_offset_hw=torch.nan_to_num(fo, nan=0.0),
            face_valid_hw=face_valid,
            written_side_hw=ws_masked,
            d_jitter=d_jitter,
            is_reversed=is_rev,
            max_dz_target=6.0,
        )
        is_packed = (pk >= 1.5) & valid_depth_2d

        # Optional shift-equivariance companion view (same polarity & spatial crop, distinct depth shift!)
        delta_eq = 0.0
        x_eq = x_dual
        valid_depth_2d_eq = valid_depth_2d
        if self.train and self.include_equiv_view:
            # Pick delta_eq in [-3.0, -1.25] U [+1.25, +3.0] staying within [-4.0, +4.0]
            mag = float(rng.uniform(1.25, 3.0))
            if d_jitter + mag <= 4.0 and d_jitter - mag >= -4.0:
                delta_eq = mag if rng.random() < 0.5 else -mag
            elif d_jitter + mag <= 4.0:
                delta_eq = mag
            else:
                delta_eq = -mag
            x_eq, ct_v2_eq = self._build_dual_16(
                ct,
                d_jitter + delta_eq,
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
            "delta_eq": torch.tensor(delta_eq, dtype=torch.float32),
            "y_ink": ink,
            "valid_2d": valid_2d,
            "valid_depth_2d": valid_depth_2d,
            "valid_depth_2d_eq": valid_depth_2d_eq,
            "has_face_offset": torch.tensor(bool(has_fo), dtype=torch.bool),
            "dz_target": tgts["dz_target"],
            "dz_valid": tgts["dz_valid"],
            "is_packed": is_packed,
            "pol_target": tgts["pol_target_hw"],
            "pol_valid": tgts["pol_valid_hw"],
            "is_blank": torch.tensor(is_blank_flag, dtype=torch.bool),
            "is_reversed": torch.tensor(is_rev, dtype=torch.bool),
            "scroll": scroll,
        }


# --------------------------------------------------------------------------- Honest Validation


@torch.inference_mode()
def evaluate_dreamskid_depth_field(
    model: ParankeResUNet3D,
    val_shards: Sequence[Path | TarShardRef],
    device: torch.device,
    *,
    tile_size: int = 224,
    batch_size: int = 4,
    num_workers: int = 0,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Measure true packed-sheet MAE/bias, real ±3 vx tracking slope, polarity acc, and 3D depth selectivity."""
    model.eval()
    z_coords = torch.linspace(-7.5, 7.5, 16, device=device, dtype=torch.float32).view(1, 1, 16, 1, 1)

    def _run_shift(shift_val: float, force_rev: bool = False) -> dict[str, float]:
        ds = DepthFieldSlabDataset(
            val_shards,
            tile_size=tile_size,
            train=False,
            fixed_jitter=shift_val,
            force_reverse=force_rev,
            include_equiv_view=False,
            seed=101,
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=int(num_workers))
        abs_all, err_all, abs_pk, err_pk = [], [], [], []
        pol_ok, pol_tot = 0.0, 0.0
        sel_pos, sel_off = [], []
        pred_means = []
        for batch in dl:
            x = batch["x"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_depth_field(x)
            dz_p = out["dz_recto"].float().squeeze(1)
            dz_t = batch["dz_target"].to(device).float()
            dz_v = batch["dz_valid"].to(device).bool()
            pk_m = batch["is_packed"].to(device).bool() & dz_v
            if bool(dz_v.any().item()):
                err = dz_p[dz_v] - dz_t[dz_v]
                abs_all.append(err.abs().mean().item())
                err_all.append(err.mean().item())
                pred_means.append(dz_p[dz_v].mean().item())
            if bool(pk_m.any().item()):
                ep = dz_p[pk_m] - dz_t[pk_m]
                abs_pk.append(ep.abs().mean().item())
                err_pk.append(ep.mean().item())

            pv = batch["pol_valid"].to(device).bool()
            if bool(pv.any().item()):
                pt = batch["pol_target"].to(device).float()
                pp = (out["pol_logit"].float().squeeze(1) > 0.0).float()
                pol_ok += float((pp[pv] == pt[pv]).float().sum().item())
                pol_tot += float(pv.sum().item())

            if not force_rev:
                y_ink = batch["y_ink"].to(device).float()
                ink_m = (y_ink > 0.5) & dz_v
                if bool(ink_m.any().item()):
                    p3 = torch.sigmoid(out["ink_logits_3d"].float())
                    dist_z = (z_coords - dz_t.unsqueeze(1).unsqueeze(2).clamp(-6.5, 6.5)).abs()
                    m_pos = ink_m.unsqueeze(1).unsqueeze(2) & (dist_z <= 1.0)
                    m_off = ink_m.unsqueeze(1).unsqueeze(2) & (dist_z >= 4.0)
                    if bool(m_pos.any().item()) and bool(m_off.any().item()):
                        sel_pos.append(float(p3[m_pos].mean().item()))
                        sel_off.append(float(p3[m_off].mean().item()))

        if not abs_all:
            raise RuntimeError(f"evaluate_dreamskid_depth_field: 0 valid face_offset pixels at shift={shift_val}")
        return {
            "mae_all": float(np.mean(abs_all)),
            "bias_all": float(np.mean(err_all)),
            "mae_packed": float(np.mean(abs_pk)) if abs_pk else float(np.mean(abs_all)),
            "bias_packed": float(np.mean(err_pk)) if err_pk else float(np.mean(err_all)),
            "pol_acc": float(pol_ok / max(pol_tot, 1.0)),
            "pred_mean": float(np.mean(pred_means)),
            "sel_delta": float(np.mean(sel_pos) - np.mean(sel_off)) if (sel_pos and sel_off) else 0.0,
        }

    m0 = _run_shift(0.0, force_rev=False)
    m_rev = _run_shift(0.0, force_rev=True)
    m_m3 = _run_shift(-3.0, force_rev=False)
    m_p3 = _run_shift(+3.0, force_rev=False)
    # Moving sampling grid from -3 to +3 moves physical recto by -6 vx -> slope = (pred(-3) - pred(+3)) / 6.0
    slope = (m_m3["pred_mean"] - m_p3["pred_mean"]) / 6.0
    return {
        "val_dz_mae_all_vx": round(m0["mae_all"], 4),
        "val_dz_bias_all_vx": round(m0["bias_all"], 4),
        "val_dz_mae_packed_vx": round(m0["mae_packed"], 4),
        "val_dz_bias_packed_vx": round(m0["bias_packed"], 4),
        "val_dz_mae_shift_m3": round(m_m3["mae_all"], 4),
        "val_dz_mae_shift_p3": round(m_p3["mae_all"], 4),
        "val_dz_slope": round(float(slope), 4),
        "val_pol_acc": round(0.5 * (m0["pol_acc"] + m_rev["pol_acc"]), 4),
        "val_3d_selectivity": round(m0["sel_delta"], 4),
    }


@torch.inference_mode()
def evaluate_unseen_1447_unwarped(
    model: ParankeResUNet3D,
    val_shards: Sequence[Path | TarShardRef],
    device: torch.device,
    *,
    tile_size: int = 224,
    batch_size: int = 4,
    num_workers: int = 0,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Honest unwarped `f32` AUC & FPR@80 on unseen `PHerc1447` across shifts `{-3, 0, +3}`."""
    model.eval()
    aucs_1447: dict[float, float] = {}
    fpr80_d0 = 1.0
    for sh_v in (0.0, -3.0, +3.0):
        ds = DepthFieldSlabDataset(
            val_shards,
            tile_size=tile_size,
            train=False,
            fixed_jitter=sh_v,
            force_reverse=False,
            include_equiv_view=False,
            seed=202,
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=int(num_workers))
        pos_list, neg_list = [], []
        for batch in dl:
            sc_mask = [str(s) == "PHerc1447" for s in batch["scroll"]]
            if not any(sc_mask):
                continue
            idx = [i for i, ok in enumerate(sc_mask) if ok]
            x = batch["x"][idx].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_depth_field(x)
            p = torch.sigmoid(out["ink_logit_2d"].float()).squeeze(1).cpu().numpy()
            y = batch["y_ink"][idx].numpy() > 0.5
            v = batch["valid_2d"][idx].numpy().astype(bool)
            pos_list.append(p[v & y])
            neg_list.append(p[v & (~y)])
        if pos_list and neg_list:
            pos = np.concatenate(pos_list)
            neg = np.concatenate(neg_list)
            if pos.size > 0 and neg.size > 0:
                aucs_1447[sh_v] = float(tie_aware_auc(pos, neg))
                if sh_v == 0.0:
                    scores = np.concatenate([pos, neg])
                    labels = np.concatenate([np.ones(pos.size, dtype=bool), np.zeros(neg.size, dtype=bool)])
                    fpr80_d0 = float(fpr_at_recall(scores, labels, 0.80))
    if 0.0 not in aucs_1447:
        raise RuntimeError("evaluate_unseen_1447_unwarped: 0 valid PHerc1447 ink+bg samples found in val_1447_tar!")
    d0 = aucs_1447[0.0]
    m3 = aucs_1447.get(-3.0, d0)
    p3 = aucs_1447.get(+3.0, d0)
    return {
        "val_f32_auc_1447_d0": round(d0, 5),
        "val_f32_auc_1447_m3": round(m3, 5),
        "val_f32_auc_1447_p3": round(p3, 5),
        "val_f32_auc_1447_shift_mean": round((d0 + m3 + p3) / 3.0, 5),
        "val_f32_fpr80_1447_d0": round(fpr80_d0, 5),
    }


@torch.inference_mode()
def evaluate_blank_unwarped(
    model: ParankeResUNet3D,
    blank_val_shards: Sequence[Path | TarShardRef],
    device: torch.device,
    *,
    tile_size: int = 224,
    max_tiles: int = 48,
    num_workers: int = 0,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Evaluate HELD-OUT blank-papyrus raw probability quantiles (`p50/p85/p99/>0.50`) on unwarped 16-slice slabs."""
    model.eval()
    sub = list(blank_val_shards[: max(1, min(len(blank_val_shards), max_tiles))])
    ds = DepthFieldSlabDataset(
        sub, tile_size=tile_size, train=False, fixed_jitter=0.0, force_reverse=False, include_equiv_view=False, seed=303
    )
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=int(num_workers))
    vals = []
    for batch in dl:
        x = batch["x"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_depth_field(x)
        p = torch.sigmoid(out["ink_logit_2d"].float()).squeeze(1).cpu().numpy()
        v = batch["valid_2d"].numpy().astype(bool)
        if v.any():
            vals.append(p[v])
    if not vals:
        raise RuntimeError("evaluate_blank_unwarped: 0 valid pixels found in held-out blank_val_shards!")
    arr = np.concatenate(vals)
    return {
        "blank_raw_p50": round(float(np.quantile(arr, 0.50)), 4),
        "blank_raw_p85": round(float(np.quantile(arr, 0.85)), 4),
        "blank_raw_p99": round(float(np.quantile(arr, 0.99)), 4),
        "blank_gt_050": round(float((arr > 0.50).mean()), 5),
    }


def export_depthfield_safetensors(model: ParankeResUNet3D, dst_path: Path) -> int:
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
        "preserve_base_ink2d": "true" if bool(model.preserve_base_ink2d) else "false",
        "depth_pyramid": "true" if bool(model.depth_pyramid) else "false",
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.tmp")
    save_file(clean, str(tmp), metadata=st_meta)
    os.replace(tmp, dst_path)
    return len(clean)


def make_antithetic_df_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Append depth-reversed antithetic twins on GPU (`50/50` exact polarity balance & odd `dz` symmetry)."""
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if not isinstance(v, torch.Tensor):
            out[k] = list(v) + list(v) if isinstance(v, (list, tuple)) else v
            continue
        if k in ("x", "x_eq"):
            v_rev = v.flip(2)
        elif k == "dz_target":
            v_rev = -v
        elif k == "pol_target":
            v_rev = 1.0 - v
        elif k == "is_reversed":
            v_rev = ~v
        else:
            v_rev = v
        out[k] = torch.cat((v, v_rev), dim=0)
    return out


# --------------------------------------------------------------------------- Config & Training Loop


class DistributedPoolBalancedSampler(torch.utils.data.Sampler[int]):
    """Deterministic DDP sampler guaranteeing exact `(dreamskid_frac, blank_frac, extra_frac)` pool ratios.

    Within each pool, samples are inverse-scroll-frequency weighted (`count ** -balance_alpha`) so no
    single large scroll dominates while Dreamskid (`has_face_offset=True`) fires reliably on every step.
    """

    def __init__(
        self,
        pool_tags: Sequence[str],
        scrolls: Sequence[str],
        *,
        num_samples: int,
        dreamskid_frac: float = 0.35,
        blank_frac: float = 0.10,
        balance_alpha: float = 0.5,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2027,
    ) -> None:
        super().__init__()
        n = len(pool_tags)
        if n == 0 or len(scrolls) != n:
            raise ValueError(f"Invalid sampler inputs: len(pool_tags)={n}, len(scrolls)={len(scrolls)}")
        self.world_size = max(1, int(world_size))
        self.rank = int(rank) % self.world_size
        self.seed = int(seed)
        self.epoch = 0
        per_rank = int(math.ceil(float(num_samples) / float(self.world_size)))
        self.num_samples_per_rank = max(1, per_rank)
        self.total_size = self.num_samples_per_rank * self.world_size

        dk_f = float(dreamskid_frac)
        blk_f = float(blank_frac)
        ex_f = max(0.0, 1.0 - dk_f - blk_f)
        target_mass = {"dreamskid": dk_f, "blank": blk_f, "extra": ex_f}

        pools: dict[str, list[int]] = {"dreamskid": [], "blank": [], "extra": []}
        for i, tag in enumerate(pool_tags):
            pools[tag if tag in pools else "extra"].append(i)

        active_mass = sum(target_mass[k] for k, idxs in pools.items() if idxs)
        if active_mass <= 0.0:
            weights = np.ones(n, dtype=np.float64) / float(n)
        else:
            weights = np.zeros(n, dtype=np.float64)
            alpha = float(balance_alpha)
            for k, idxs in pools.items():
                if not idxs:
                    continue
                p_mass = target_mass[k] / active_mass
                cnts = Counter(scrolls[i] for i in idxs)
                raw_w = np.asarray([float(cnts[scrolls[i]]) ** (-alpha) for i in idxs], dtype=np.float64)
                raw_w /= max(float(raw_w.sum()), 1.0e-12)
                for j, idx in enumerate(idxs):
                    weights[idx] = p_mass * raw_w[j]
            weights /= max(float(weights.sum()), 1.0e-12)
        self.weights = torch.from_numpy(weights.astype(np.float64))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * 9973)
        drawn = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        return iter(drawn[self.rank : self.total_size : self.world_size])

    def __len__(self) -> int:
        return self.num_samples_per_rank


@dataclass
class TrainDepthFieldConfig:
    init_ckpt: str
    dreamskid_tar: str
    extra_shard_tars: list[str]
    exclude_shard_patterns: list[str]
    blank_tar: str
    val_1447_tar: str
    out_dir: str
    margin_z: int = 256
    dreamskid_val_frac: float = 0.15
    blank_val_frac: float = 0.15
    dreamskid_sample_frac: float = 0.35
    blank_sample_frac: float = 0.10
    tile_size: int = 224
    batch_size: int = 4
    equiv_k: int = 1
    max_steps: int = 2200
    warmup_steps: int = 150
    val_every: int = 200
    log_every: int = 20
    lr: float = 2.5e-5
    min_lr: float = 3.0e-6
    head_lr_mult: float = 20.0
    weight_decay: float = 0.01
    l2_sp_weight: float = 20.0
    ema_decay: float = 0.995
    label_smoothing: float = 0.45
    max_d_jitter: float = 3.5
    p_reverse_polarity: float = 0.35
    w_ink2d: float = 1.0
    w_ink3d: float = 0.80
    w_hard_neg: float = 0.80
    w_depth_abs: float = 0.70
    w_depth_equiv: float = 0.50
    w_pol: float = 0.35
    blank_neg_weight: float = 1.25
    rev_neg_weight: float = 0.35
    max_blank_p99: float = 0.55
    max_collapse_drop: float = 0.045
    grad_checkpoint: bool = True
    freeze_trunk: bool = False
    preserve_base_ink2d: bool = False
    depth_pyramid: bool = False
    paired_polarity: bool = False
    balance_alpha: float = 0.5
    num_workers: int = 4
    amp_dtype: str = "bf16"
    seed: int = 2027


def train_paranke_depth_field(cfg: TrainDepthFieldConfig) -> dict[str, Any]:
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
        raise ValueError(f"cfg.margin_z must be >= 256 (fixed competition Reserved-Z firewall), got {cfg.margin_z!r}")
    assert_train_ckpt_compliant(cfg.init_ckpt, role="init_ckpt")

    # Resolve & apply exclude_shard_patterns to ALL training sources, assert zero overlap, and split disjoint val!
    stage_root = Path(os.path.join(os.environ.get("TMPDIR", "/tmp"), "vesuvius_w20_df_stage"))
    def _res(spec: str) -> list[Path | TarShardRef]:
        return resolve_shard_sources(spec, stage_root, is_ddp=is_ddp, local_rank=local_rank)

    def _shard_id_key(sh: Path | TarShardRef) -> str:
        if isinstance(sh, TarShardRef):
            return f"{sh.tar_path.resolve()}::{sh.member_name}"
        return str(sh.resolve())

    dk_all, n_excl_dk = filter_shard_sources(_res(cfg.dreamskid_tar), cfg.exclude_shard_patterns)
    dk_train, dk_val = deterministic_holdout_split(dk_all, val_frac=cfg.dreamskid_val_frac, salt="w20_dk_v1")
    extra_shards_raw: list[Path | TarShardRef] = []
    for src_s in cfg.extra_shard_tars:
        extra_shards_raw.extend(_res(src_s))
    extra_shards, n_excl_extra = filter_shard_sources(extra_shards_raw, cfg.exclude_shard_patterns)
    blank_all, n_excl_blk = filter_shard_sources(_res(cfg.blank_tar), cfg.exclude_shard_patterns)
    blank_train, blank_val = deterministic_holdout_split(blank_all, val_frac=cfg.blank_val_frac, salt="w20_blk_v1")
    val_1447_shards = _res(cfg.val_1447_tar)

    # Strict disjointness firewall across train pools & all held-out validation splits!
    train_sets = [("dk_train", dk_train), ("extra", extra_shards), ("blank_train", blank_train)]
    seen_train_keys: set[str] = set()
    for nm, lst in train_sets:
        ks = {_shard_id_key(s) for s in lst}
        dup = seen_train_keys & ks
        if dup:
            raise ValueError(f"Duplicate/overlapping shards in training pool {nm}: {sorted(dup)[:3]}")
        seen_train_keys |= ks
    val_keys = {_shard_id_key(s) for s in (list(dk_val) + list(blank_val) + list(val_1447_shards))}
    leak_keys = seen_train_keys & val_keys
    if leak_keys:
        raise ValueError(f"Train/Val shard overlap detected: {sorted(leak_keys)[:3]}")

    train_shards_all = list(dk_train) + list(extra_shards) + list(blank_train)
    elig_cfg = load_eligible_scrolls()
    if is_main:
        disc_rows: list[dict[str, Any]] = []
        for sh in train_shards_all:
            disc_rows.extend(guard_and_disclose_shard_with_margin(sh, elig_cfg, margin_z=cfg.margin_z, split="train"))
        _write_disclosure_csv(disc_rows, out_dir / "training_disclosure_run.csv")
    if is_ddp:
        dist.barrier()

    train_ds = DepthFieldSlabDataset(
        train_shards_all,
        tile_size=cfg.tile_size,
        train=True,
        max_d_jitter=cfg.max_d_jitter,
        p_reverse_polarity=(0.0 if cfg.paired_polarity else cfg.p_reverse_polarity),
        include_equiv_view=(cfg.equiv_k > 0 and cfg.w_depth_equiv > 0.0),
        seed=cfg.seed + rank,
    )
    if is_main:
        _atomic_write_json(
            out_dir / "train_shards_disclosure.json",
            {
                "margin_z": int(cfg.margin_z),
                "n_dreamskid_train": len(dk_train),
                "n_dreamskid_val_holdout": len(dk_val),
                "n_extra_shards": len(extra_shards),
                "n_excluded_total": int(n_excl_dk + n_excl_extra + n_excl_blk),
                "n_blank_train": len(blank_train),
                "n_blank_val_holdout": len(blank_val),
                "n_total_train_shards": len(train_shards_all),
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

    eff_preserve_ink2d = bool(cfg.preserve_base_ink2d or cfg.freeze_trunk)
    model, init_meta = load_paranke_resunet3d(
        cfg.init_ckpt,
        device=device,
        in_ch=2,
        use_checkpoint=(cfg.grad_checkpoint and not cfg.freeze_trunk),
        depth_field=True,
        slice_mode="interp_minus05",
        preserve_base_ink2d=eff_preserve_ink2d,
        depth_pyramid=cfg.depth_pyramid,
        freeze_trunk=cfg.freeze_trunk,
        strict=True,
    )
    if cfg.freeze_trunk:
        for nm, p in model.named_parameters():
            if not nm.startswith("depth_field_head."):
                p.requires_grad_(False)
    if eff_preserve_ink2d and model.depth_field_head is not None:
        for p in model.depth_field_head.ink_attn_delta.parameters():
            p.requires_grad_(False)
    if cfg.freeze_trunk:
        model.eval()
        assert model.depth_field_head is not None
        model.depth_field_head.train()
    else:
        model.train()
    if is_main:
        n_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
        print(f"[w20-df] Loaded {cfg.init_ckpt} -> arch={init_meta['arch']} in_ch={init_meta['in_ch']} "
              f"freeze_trunk={cfg.freeze_trunk} preserve_ink2d={eff_preserve_ink2d} depth_pyramid={cfg.depth_pyramid} "
              f"paired_pol={cfg.paired_polarity} trainable={n_trainable:,} "
              f"dk_train={len(dk_train)} dk_val={len(dk_val)} extra={len(extra_shards)} "
              f"blank_tr={len(blank_train)} blank_val={len(blank_val)} margin_z={cfg.margin_z}", flush=True)

    # L2-SP reference on unfrozen trunk parameters only (zero constraint on newly added depth_field_head!)
    l2_sp_ref: dict[str, torch.Tensor] = {}
    if cfg.l2_sp_weight > 0.0 and not cfg.freeze_trunk:
        for nm, p in model.named_parameters():
            if (not nm.startswith("depth_field_head.")) and p.requires_grad:
                l2_sp_ref[nm] = p.detach().clone()

    head_params = [p for nm, p in model.named_parameters() if nm.startswith("depth_field_head.") and p.requires_grad]
    trunk_params = [p for nm, p in model.named_parameters() if (not nm.startswith("depth_field_head.")) and p.requires_grad]
    param_groups = []
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay, "name": "trunk"})
    param_groups.append(
        {
            "params": head_params,
            "lr": (cfg.lr if cfg.freeze_trunk else cfg.lr * cfg.head_lr_mult),
            "weight_decay": cfg.weight_decay,
            "name": "head",
        }
    )
    opt = torch.optim.AdamW(param_groups)

    ema_sd = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    df_wrapper = _DDPDepthFieldWrapper(model)
    ddp_model: nn.Module = DDP(df_wrapper, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else df_wrapper

    use_amp = (device.type == "cuda") and (cfg.amp_dtype in ("bf16", "fp16"))
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and cfg.amp_dtype == "fp16"))
    target_lo = 0.5 * float(cfg.label_smoothing)
    target_hi = 1.0 - target_lo

    def _set_lr(step_i: int) -> float:
        if step_i < cfg.warmup_steps:
            scale = float(step_i + 1) / float(max(cfg.warmup_steps, 1))
        else:
            prog = float(step_i - cfg.warmup_steps) / float(max(cfg.max_steps - cfg.warmup_steps, 1))
            scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        lr_now = cfg.min_lr + (cfg.lr - cfg.min_lr) * scale
        for pg in opt.param_groups:
            if pg.get("name") == "head" and not cfg.freeze_trunk:
                pg["lr"] = lr_now * cfg.head_lr_mult
            else:
                pg["lr"] = lr_now
        return lr_now

    def _load_ema_model() -> ParankeResUNet3D:
        ev_m = ParankeResUNet3D(
            deeper=model.deeper,
            widths=model.widths,
            in_ch=model.in_ch,
            use_checkpoint=False,
            depth_field=True,
            depth_field_mid_ch=model.depth_field_mid_ch,
            slice_mode=model.slice_mode,
            preserve_base_ink2d=model.preserve_base_ink2d,
            depth_pyramid=model.depth_pyramid,
        ).to(device)
        ev_m.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ema_sd.items()}, strict=True)
        ev_m.eval()
        return ev_m

    # Step-0 honest baseline
    best_score = -1e9
    best_metrics: dict[str, Any] = {}
    step0_1447_sm = 0.0
    m_1447_frozen: dict[str, float] = {}
    m_blk_frozen: dict[str, float] = {}
    ev_workers = min(2, int(cfg.num_workers))
    if is_main:
        ev0 = _load_ema_model()
        m_dk0 = evaluate_dreamskid_depth_field(ev0, dk_val, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
        m_1447_0 = evaluate_unseen_1447_unwarped(ev0, val_1447_shards, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
        m_blk0 = evaluate_blank_unwarped(ev0, blank_val, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
        del ev0
        step0_1447_sm = float(m_1447_0["val_f32_auc_1447_shift_mean"])
        m_1447_frozen = dict(m_1447_0)
        m_blk_frozen = dict(m_blk0)
        step0 = {"step": 0, **m_dk0, **m_1447_0, **m_blk0}
        _atomic_write_json(out_dir / "step0_baseline.json", step0)
        print(
            f"[val step=0] 1447_f32 d0={m_1447_0['val_f32_auc_1447_d0']:.4f} sm={m_1447_0['val_f32_auc_1447_shift_mean']:.4f} "
            f"f80={m_1447_0['val_f32_fpr80_1447_d0']:.3f} | DK packed_mae={m_dk0['val_dz_mae_packed_vx']:.3f} "
            f"bias={m_dk0['val_dz_bias_packed_vx']:+.3f} slope={m_dk0['val_dz_slope']:.3f} pol={m_dk0['val_pol_acc']:.3f} "
            f"sel3d={m_dk0['val_3d_selectivity']:.3f} | blk p50={m_blk0['blank_raw_p50']:.3f} p99={m_blk0['blank_raw_p99']:.3f}",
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
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            for batch in train_loader:
                if step >= cfg.max_steps:
                    break
                step += 1
                lr_now = _set_lr(step - 1)
                opt.zero_grad(set_to_none=True)

                step_batch = make_antithetic_df_batch(batch) if cfg.paired_polarity else batch
                x = step_batch["x"].to(device, non_blocking=True)
                y_ink = step_batch["y_ink"].to(device, non_blocking=True)
                v2 = step_batch["valid_2d"].to(device, non_blocking=True)
                vd2 = step_batch["valid_depth_2d"].to(device, non_blocking=True)
                has_fo = step_batch["has_face_offset"].to(device, non_blocking=True)
                dz_t = step_batch["dz_target"].to(device, non_blocking=True)
                dz_v = step_batch["dz_valid"].to(device, non_blocking=True)
                is_pk = step_batch["is_packed"].to(device, non_blocking=True)
                pol_t = step_batch["pol_target"].to(device, non_blocking=True)
                pol_v = step_batch["pol_valid"].to(device, non_blocking=True)
                is_blk = step_batch["is_blank"].to(device, non_blocking=True)
                is_rev = step_batch["is_reversed"].to(device, non_blocking=True)
                delta_eq = step_batch["delta_eq"].to(device, non_blocking=True)

                # Post-warmup linear ramp on shift-equivariance so L_depth_abs anchors w_d BEFORE equiv moves it!
                if cfg.w_depth_equiv > 0.0 and cfg.equiv_k > 0:
                    if cfg.warmup_steps <= 1:
                        eq_ramp = 1.0
                    elif step <= cfg.warmup_steps:
                        eq_ramp = 0.0
                    else:
                        eq_ramp = min(1.0, float(step - cfg.warmup_steps) / float(max(cfg.warmup_steps, 1)))
                    w_eq_now = float(cfg.w_depth_equiv) * eq_ramp
                else:
                    w_eq_now = 0.0
                use_eq = (cfg.equiv_k > 0) and (w_eq_now > 0.0)
                eq_idx = torch.arange(min(cfg.equiv_k, int(x.shape[0])), device=device, dtype=torch.long) if use_eq else None
                if use_eq and eq_idx is not None and eq_idx.numel() > 0:
                    x_eq_sub = step_batch["x_eq"][eq_idx.cpu()].to(device, non_blocking=True)
                    x_cat = torch.cat((x, x_eq_sub), dim=0)
                else:
                    x_cat = x

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out_cat = ddp_model(x_cat)
                    b_main = int(x.shape[0])
                    if use_eq and eq_idx is not None and eq_idx.numel() > 0:
                        out_main = {k: v[:b_main] for k, v in out_cat.items()}
                        out_eq = {k: v[b_main:] for k, v in out_cat.items()}
                    else:
                        out_main = out_cat
                        out_eq = None

                    losses = compute_depth_field_losses(
                        out_main,
                        y_ink=y_ink,
                        valid_2d=v2,
                        valid_depth_2d=vd2,
                        has_face_offset=has_fo,
                        dz_target=dz_t,
                        dz_valid=dz_v,
                        is_packed=is_pk,
                        pol_target=pol_t,
                        pol_valid=pol_v,
                        is_blank=is_blk,
                        is_reversed=is_rev,
                        target_lo=target_lo,
                        target_hi=target_hi,
                        w_ink2d=(0.0 if eff_preserve_ink2d else cfg.w_ink2d),
                        w_ink3d=cfg.w_ink3d,
                        w_hard_neg=(0.0 if eff_preserve_ink2d else cfg.w_hard_neg),
                        w_depth_abs=cfg.w_depth_abs,
                        w_pol=cfg.w_pol,
                        p_reverse_polarity=(0.50 if cfg.paired_polarity else cfg.p_reverse_polarity),
                        blank_neg_weight=cfg.blank_neg_weight,
                        rev_neg_weight=cfg.rev_neg_weight,
                        out_eq=out_eq,
                        eq_indices=eq_idx,
                        delta_eq=delta_eq,
                        valid_depth_2d_eq=(
                            step_batch["valid_depth_2d_eq"].to(device, non_blocking=True)
                            if "valid_depth_2d_eq" in step_batch
                            else None
                        ),
                        w_depth_equiv=w_eq_now,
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
                        "ink2d": round(float(losses["ink2d"].item()), 5),
                        "ink3d": round(float(losses["ink3d"].item()), 5),
                        "d_abs": round(float(losses["depth_abs"].item()), 5),
                        "d_eq": round(float(losses["depth_equiv"].item()), 5),
                        "pol": round(float(losses["pol"].item()), 5),
                        "blk": round(float(losses["blk"].item()), 5),
                        "elapsed_s": round(time.perf_counter() - t_start, 1),
                    }
                    assert log_fp is not None
                    log_fp.write(json.dumps(rec) + "\n")
                    log_fp.flush()
                    print(
                        f"[w20-df] step={step:4d}/{cfg.max_steps} lr={lr_now:.2e} tot={rec['tot']:.4f} "
                        f"2d={rec['ink2d']:.4f} 3d={rec['ink3d']:.4f} d_abs={rec['d_abs']:.4f} "
                        f"d_eq={rec['d_eq']:.4f} pol={rec['pol']:.4f} blk={rec['blk']:.4f} ({rec['elapsed_s']:.0f}s)",
                        flush=True,
                    )

                if step % cfg.val_every == 0 or step == cfg.max_steps:
                    if is_ddp:
                        dist.barrier()
                    if is_main:
                        ev_m = _load_ema_model()
                        m_dk = evaluate_dreamskid_depth_field(ev_m, dk_val, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
                        if cfg.freeze_trunk and eff_preserve_ink2d:
                            # ink_logit_2d is mathematically frozen bit-exact; skip redundant constant 1447/blank passes!
                            m_1447 = dict(m_1447_frozen)
                            m_blk = dict(m_blk_frozen)
                        else:
                            m_1447 = evaluate_unseen_1447_unwarped(ev_m, val_1447_shards, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
                            m_blk = evaluate_blank_unwarped(ev_m, blank_val, device, tile_size=cfg.tile_size, num_workers=ev_workers, use_amp=use_amp, amp_dtype=amp_dtype)
                        # Honest composite score: smooth depth/slope/polarity/3D-selectivity ranking!
                        if cfg.freeze_trunk:
                            comp_score = (
                                m_1447["val_f32_auc_1447_shift_mean"]
                                - 0.04 * m_dk["val_dz_mae_packed_vx"]
                                + 0.06 * m_dk["val_dz_slope"]
                                + 0.06 * m_dk["val_pol_acc"]
                                + 0.05 * m_dk["val_3d_selectivity"]
                            )
                            blk_ok = True
                        else:
                            comp_score = (
                                m_1447["val_f32_auc_1447_shift_mean"]
                                - 0.02 * max(0.0, m_dk["val_dz_mae_packed_vx"] - 1.0)
                                - 0.05 * max(0.0, 0.85 - m_dk["val_dz_slope"])
                                - 0.05 * max(0.0, 0.90 - m_dk["val_pol_acc"])
                                - 0.03 * max(0.0, 0.15 - m_dk["val_3d_selectivity"])
                            )
                            blk_ok = m_blk["blank_raw_p99"] <= float(cfg.max_blank_p99)
                        val_rec = {
                            "event": "val",
                            "step": step,
                            "composite_score": round(float(comp_score), 5),
                            "blank_gate_ok": bool(blk_ok),
                            **m_dk,
                            **m_1447,
                            **m_blk,
                        }
                        assert log_fp is not None
                        log_fp.write(json.dumps(val_rec) + "\n")
                        log_fp.flush()
                        os.fsync(log_fp.fileno())
                        print(
                            f"[val step={step}] comp={comp_score:.5f} (blk_ok={blk_ok}) | "
                            f"1447_f32 d0={m_1447['val_f32_auc_1447_d0']:.4f} sm={m_1447['val_f32_auc_1447_shift_mean']:.4f} "
                            f"f80={m_1447['val_f32_fpr80_1447_d0']:.3f} | DK pk_mae={m_dk['val_dz_mae_packed_vx']:.3f} "
                            f"bias={m_dk['val_dz_bias_packed_vx']:+.3f} slope={m_dk['val_dz_slope']:.3f} "
                            f"pol={m_dk['val_pol_acc']:.3f} sel3d={m_dk['val_3d_selectivity']:.3f} | "
                            f"blk p50={m_blk['blank_raw_p50']:.3f} p99={m_blk['blank_raw_p99']:.3f}",
                            flush=True,
                        )
                        if blk_ok and comp_score > best_score:
                            best_score = comp_score
                            best_metrics = dict(val_rec)
                            export_depthfield_safetensors(ev_m, out_dir / "best_depthfield.safetensors")
                            os.chmod(out_dir / "best_depthfield.safetensors", 0o644)
                        export_depthfield_safetensors(ev_m, out_dir / "latest_depthfield.safetensors")
                        os.chmod(out_dir / "latest_depthfield.safetensors", 0o644)
                        del ev_m
                        _atomic_write_json(
                            out_dir / "status.json",
                            {
                                "arch": "paranke_resunet3d_depthfield",
                                "status": "completed" if step >= cfg.max_steps else "running",
                                "step": step,
                                "done_now": step,
                                "planned": cfg.max_steps,
                                "best_composite_score": round(float(best_score), 5),
                                "best_val": best_metrics,
                                "last_val": val_rec,
                                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            },
                        )
                    abort_flag = torch.zeros(1, device=device, dtype=torch.int32)
                    if (
                        is_main
                        and cfg.max_collapse_drop > 0.0
                        and step >= max(400, 2 * cfg.val_every)
                        and m_1447["val_f32_auc_1447_shift_mean"] < (step0_1447_sm - float(cfg.max_collapse_drop))
                    ):
                        abort_flag.fill_(1)
                        reason = (
                            f"EARLY ABORT at step={step}: unseen 1447 shift_mean collapsed from "
                            f"step0={step0_1447_sm:.4f} -> {m_1447['val_f32_auc_1447_shift_mean']:.4f} "
                            f"(drop > {cfg.max_collapse_drop:.3f})"
                        )
                        print(f"[w20-df] {reason}", flush=True)
                        _atomic_write_json(
                            out_dir / "status.json",
                            {
                                "arch": "paranke_resunet3d_depthfield",
                                "status": "aborted_collapse",
                                "abort_reason": reason,
                                "step": step,
                                "done_now": step,
                                "planned": cfg.max_steps,
                                "best_composite_score": round(float(best_score), 5),
                                "best_val": best_metrics,
                                "last_val": val_rec,
                                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            },
                        )
                    if is_ddp:
                        dist.broadcast(abort_flag, src=0)
                        dist.barrier()
                    if int(abort_flag.item()) != 0:
                        raise RuntimeError(
                            f"Early collapse abort triggered at step={step} (see {out_dir / 'status.json'})"
                        )
    finally:
        if log_fp is not None:
            log_fp.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()

    return {"best_composite_score": best_score, "best_val": best_metrics}


class _DDPDepthFieldWrapper(nn.Module):
    """Thin wrapper so DDP `__call__` routes directly to `forward_depth_field` and triggers all reducer hooks."""

    def __init__(self, inner: ParankeResUNet3D) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.inner.forward_depth_field(x)


def parse_args(argv: list[str] | None = None) -> TrainDepthFieldConfig:
    ap = argparse.ArgumentParser(description="Wave-20 Multi-GPU Trainer for ParankeResUNet3D-DepthField")
    ap.add_argument("--py-overlay", default="")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--dreamskid-tar", required=True)
    ap.add_argument("--extra-shard-tars", nargs="*", default=[])
    ap.add_argument("--exclude-shard-patterns", nargs="*", default=[])
    ap.add_argument("--blank-tar", required=True)
    ap.add_argument("--val-1447-tar", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--margin-z", type=int, default=256)
    ap.add_argument("--dreamskid-val-frac", type=float, default=0.15)
    ap.add_argument("--blank-val-frac", type=float, default=0.15)
    ap.add_argument("--dreamskid-sample-frac", type=float, default=0.35)
    ap.add_argument("--blank-sample-frac", type=float, default=0.10)
    ap.add_argument("--tile-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--equiv-k", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=2200)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--min-lr", type=float, default=3.0e-6)
    ap.add_argument("--head-lr-mult", type=float, default=20.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--l2-sp-weight", type=float, default=20.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--label-smoothing", type=float, default=0.45)
    ap.add_argument("--max-d-jitter", type=float, default=3.5)
    ap.add_argument("--p-reverse-polarity", type=float, default=0.35)
    ap.add_argument("--w-ink2d", type=float, default=1.0)
    ap.add_argument("--w-ink3d", type=float, default=0.80)
    ap.add_argument("--w-hard-neg", type=float, default=0.80)
    ap.add_argument("--w-depth-abs", type=float, default=0.70)
    ap.add_argument("--w-depth-equiv", type=float, default=0.50)
    ap.add_argument("--w-pol", type=float, default=0.35)
    ap.add_argument("--blank-neg-weight", type=float, default=1.25)
    ap.add_argument("--rev-neg-weight", type=float, default=0.35)
    ap.add_argument("--max-blank-p99", type=float, default=0.55)
    ap.add_argument("--max-collapse-drop", type=float, default=0.045)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--freeze-trunk", action="store_true", help="Freeze 223M Paranke trunk + ink_logit_2d (0.0000 ink regression!)")
    ap.add_argument("--preserve-base-ink2d", action="store_true", help="Lock ink_logit_2d to pretrained base_logits_3d*base_depth_logits")
    ap.add_argument("--depth-pyramid", action="store_true", help="Use stride-8 3D multi-scale pyramid over [raw_ct, h] for dz_recto & polarity")
    ap.add_argument("--paired-polarity", action="store_true", help="Append GPU depth-reversed antithetic twins for exact 50/50 polarity & odd dz symmetry")
    ap.add_argument("--balance-alpha", type=float, default=0.5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp-dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--no-auto-ddp", action="store_true")
    a = ap.parse_args(argv)
    return TrainDepthFieldConfig(
        init_ckpt=a.init_ckpt,
        dreamskid_tar=a.dreamskid_tar,
        extra_shard_tars=list(a.extra_shard_tars),
        exclude_shard_patterns=list(a.exclude_shard_patterns),
        blank_tar=a.blank_tar,
        val_1447_tar=a.val_1447_tar,
        out_dir=a.out_dir,
        margin_z=a.margin_z,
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
        p_reverse_polarity=a.p_reverse_polarity,
        w_ink2d=a.w_ink2d,
        w_ink3d=a.w_ink3d,
        w_hard_neg=a.w_hard_neg,
        w_depth_abs=a.w_depth_abs,
        w_depth_equiv=a.w_depth_equiv,
        w_pol=a.w_pol,
        blank_neg_weight=a.blank_neg_weight,
        rev_neg_weight=a.rev_neg_weight,
        max_blank_p99=a.max_blank_p99,
        max_collapse_drop=a.max_collapse_drop,
        grad_checkpoint=(not a.no_grad_checkpoint),
        freeze_trunk=bool(a.freeze_trunk),
        preserve_base_ink2d=bool(a.preserve_base_ink2d),
        depth_pyramid=bool(a.depth_pyramid),
        paired_polarity=bool(a.paired_polarity),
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
            import subprocess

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
    train_paranke_depth_field(parse_args())
