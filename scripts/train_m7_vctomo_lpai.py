#!/usr/bin/env python3
"""DDP (1..8xA800) bf16 Gentle L2-SP Multi-Sheet `SurfaceM7-vctomo` Trainer (`ResEncUNet-L`, 102.35M).

Trains official Apache-2.0 `scrollprize/surface_m7_nnunet` (`surface_m7_nnunet_fold0_best.pth`,
`192^3`, `CTNormalization(clip [0, 212], mean=87.5442, std=47.7438)`) directly on legal
multi-sheet `ROSSAAT` + HARMOS `ATLAS-15k` `192^3` `20261223 vctomo` cubes from
`scripts/build_m7_multisheet_vctomo_cubes.py`:

  1. **Strictly Masked `BCE + Dice` on `y in {0, 1}` (Ignore `y == 2` Outside Traced Hull):**
     - Supervises `y = 1` (3-vx sheet crest) and `y = 0` (exact sandwiched inter-sheet air gaps
       & verified ATLAS local flanks) while strictly ignoring `y = 2` everywhere outside the
       traced multi-sheet hull so untraced sheets are NEVER erased.
  2. **5-Head nnU-Net Deep Supervision (`decoder.seg_layers.0..4`):**
     - Matches stock M7's exact 5 decoder heads with nnU-Net dyadic scale weights
       `[1.0, 0.5, 0.25, 0.125, 0.0625]` (normalized), downsampling `y in {0, 1}` with strict
       validity masking (any coarse voxel touching only `ignore=2` is masked out!).
     - Exports clean 256-key drop-in `.safetensors` (`best_m7_vctomo.safetensors`) directly
       loadable by `SurfaceM7Inference.from_checkpoint(..., strict=True)`.
  3. **Hard `max_gap4_drift` & `max_gap4_abs` Guard on Unseen `PHerc1447_2026`:**
     - Live validation on unseen `PHerc1447_2026` (`w058 + w060`) measures `recall_gt03`,
       `crest_p25`, `contrast`, AND `gap4_mean` (stock step-0 `~0.1405`).
     - Refuses to promote any checkpoint whose `gap4_mean > min(max_gap4_abs, step0_gap4 + max_gap4_drift)`
       and early-stops on repeated drift violations!
  4. **Fail-Closed `ReservedZGuard(margin_z=256)` + 8-Scroll Held-Out Firewall:**
     - Audits EVERY `.npz` cube at startup via `assert_shard_npz_allowed(..., heldout_scrolls=STRICT_HELD_OUT_SCROLLS, margin_z=256, require_bbox_for_all=True)`
       and writes `training_cubes_disclosure.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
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
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from vesuvius3d.data.harvest_shards import canonicalize_any_scroll
from vesuvius3d.eval.datasets import load_pherc1447_windings
from vesuvius3d.geometry.surface_m7 import (
    M7_BLOCKS,
    M7_CLIP_HI,
    M7_CLIP_LO,
    M7_MEAN,
    M7_STD,
    SurfaceM7Inference,
    normalize_m7_state_dict,
)
from vesuvius3d.reserved_guard import ReservedRegionViolationError, assert_shard_npz_allowed, normalize_scroll_id
from vesuvius3d.train.train_localized_v5 import (
    _atomic_write_json,
    _cosine_lr,
    _fsync_log,
    _init_distributed,
    _utc_now,
)

STRICT_HELD_OUT_SCROLLS = frozenset({
    "PHerc1447",
    "PHerc0211",
    "PHerc0358",
    "PHerc0826",
    "PHerc1545",
    "PHerc0841",
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
})

M7_BG: int = 0
M7_SURF: int = 1
M7_IGNORE: int = 2

# nnU-Net dyadic deep-supervision weights (full-res seg_layers.4 -> coarsest seg_layers.0)
DS_RAW_WEIGHTS: tuple[float, ...] = (0.0625, 0.125, 0.25, 0.5, 1.0)


# ---------------------------------------------------------------------------
# 1. Bit-Exact 5-Head Deep-Supervision SurfaceM7 Module (264 -> 256 Export)
# ---------------------------------------------------------------------------


class DeepSupervisionSurfaceM7(nn.Module):
    """Differentiable `ResEncUNet-L` mirror of stock M7 with all 5 `decoder.seg_layers.0..4` heads."""

    def __init__(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        deep_supervision: bool = True,
        grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.grad_checkpoint = bool(grad_checkpoint)
        normed = normalize_m7_state_dict(weights)
        if "encoder.stem.convs.0.conv.weight" not in normed or "decoder.seg_layers.4.weight" not in normed:
            raise ValueError(f"Incomplete M7 weights ({len(normed)} keys); missing stem or seg_layers.4.")

        has_all_ds = all(f"decoder.seg_layers.{i}.weight" in normed for i in range(5))
        self.deep_supervision = bool(deep_supervision) and has_all_ds

        self._key_map: dict[str, str] = {}
        self._rev_map: dict[str, str] = {}
        params = nn.ParameterDict()
        for k, v in sorted(normed.items()):
            if (not self.deep_supervision) and k.startswith("decoder.seg_layers.") and not k.startswith("decoder.seg_layers.4."):
                continue
            safe = k.replace(".", "__")
            self._key_map[k] = safe
            self._rev_map[safe] = k
            params[safe] = nn.Parameter(v.detach().float().contiguous().clone())
        self.params = params

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        deep_supervision: bool = True,
        grad_checkpoint: bool = True,
    ) -> "DeepSupervisionSurfaceM7":
        p = Path(path)
        if p.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            raw = load_file(str(p), device="cpu")
        else:
            ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
            raw = ckpt.get("network_weights") or ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
        return cls(raw, deep_supervision=deep_supervision, grad_checkpoint=grad_checkpoint)

    def export_m7_state_dict(self) -> dict[str, torch.Tensor]:
        """Export exact 256 active inference tensors loadable by `SurfaceM7Inference.from_checkpoint()`."""
        out: dict[str, torch.Tensor] = {}
        for sk, p in self.params.items():
            orig = self._rev_map[sk]
            if orig.startswith("decoder.seg_layers.") and not orig.startswith("decoder.seg_layers.4."):
                continue
            out[orig] = p.detach().cpu().contiguous()
        return out

    def _p(self, key: str) -> torch.Tensor:
        return self.params[self._key_map[key]]

    def _has(self, key: str) -> bool:
        return key in self._key_map

    def _conv(self, x: torch.Tensor, name: str, stride: int = 1) -> torch.Tensor:
        w = self._p(name + ".conv.weight")
        b = self._p(name + ".conv.bias") if self._has(name + ".conv.bias") else None
        return F.conv3d(x, w, b, stride, w.shape[-1] // 2)

    def _norm(self, x: torch.Tensor, name: str, act: bool = True) -> torch.Tensor:
        y = F.instance_norm(x, weight=self._p(name + ".norm.weight"), bias=self._p(name + ".norm.bias"), eps=1.0e-5)
        return F.leaky_relu(y, 0.01) if act else y

    def _up(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        name = f"decoder.transpconvs.{idx}"
        return F.conv_transpose3d(x, self._p(name + ".weight"), self._p(name + ".bias"), stride=2)

    def _run_enc_block(self, x: torch.Tensor, stage_i: int, blk_j: int) -> torch.Tensor:
        base = f"encoder.stages.{stage_i}.blocks.{blk_j}"
        stride = 2 if (stage_i > 0 and blk_j == 0) else 1
        res = F.avg_pool3d(x, 2) if stride == 2 else x
        ks = base + ".skip.1"
        if self._has(ks + ".conv.weight"):
            res = self._norm(self._conv(res, ks), ks, act=False)
        x = self._norm(self._conv(x, base + ".conv1", stride=stride), base + ".conv1")
        x = self._norm(self._conv(x, base + ".conv2"), base + ".conv2", act=False)
        return F.leaky_relu(x + res, 0.01)

    def _run_dec_stage(self, x: torch.Tensor, skip: torch.Tensor, dec_i: int) -> torch.Tensor:
        kd = f"decoder.stages.{dec_i}.convs.0"
        return self._norm(self._conv(torch.cat((self._up(x, dec_i), skip), dim=1), kd), kd)

    def forward_multiscale_logits(self, ct_raw_b1dhw: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass on raw `[0, 255]` CT `(B, 1, D, H, W)` -> list of `(B, 1, d_s, h_s, w_s)` binary logits.

        Returns 5 tensors `[seg0 (1/16), seg1 (1/8), seg2 (1/4), seg3 (1/2), seg4 (full)]` when
        `deep_supervision=True`, or `[seg4 (full)]` otherwise. Each binary logit is `y[:, 1:2] - y[:, 0:1]`.
        """
        x = (ct_raw_b1dhw.float().clamp(M7_CLIP_LO, M7_CLIP_HI) - M7_MEAN) / M7_STD
        if self.training and self.grad_checkpoint and not x.requires_grad:
            x = x.requires_grad_(True)
        use_ckpt = self.grad_checkpoint and self.training and x.requires_grad

        x = self._norm(self._conv(x, "encoder.stem.convs.0"), "encoder.stem.convs.0")
        skips: list[torch.Tensor] = []
        for stage_i, count in enumerate(M7_BLOCKS):
            for blk_j in range(count):
                if use_ckpt and stage_i <= 3:
                    x = _grad_ckpt(self._run_enc_block, x, stage_i, blk_j, use_reentrant=False)
                else:
                    x = self._run_enc_block(x, stage_i, blk_j)
            skips.append(x)

        x = skips.pop()
        outputs: list[torch.Tensor] = []
        for dec_i in range(5):
            sk = skips.pop()
            if use_ckpt and dec_i >= 2:
                x = _grad_ckpt(self._run_dec_stage, x, sk, dec_i, use_reentrant=False)
            else:
                x = self._run_dec_stage(x, sk, dec_i)
            if self.deep_supervision or dec_i == 4:
                y2 = F.conv3d(
                    x,
                    self._p(f"decoder.seg_layers.{dec_i}.weight"),
                    self._p(f"decoder.seg_layers.{dec_i}.bias"),
                )
                outputs.append(y2[:, 1:2] - y2[:, 0:1])
        return outputs

    def forward(self, ct_raw_b1dhw: torch.Tensor) -> list[torch.Tensor]:
        return self.forward_multiscale_logits(ct_raw_b1dhw)


# ---------------------------------------------------------------------------
# 2. Strictly-Masked Multi-Scale BCE + Dice Loss (Ignores y == 2 Everywhere!)
# ---------------------------------------------------------------------------


def compute_masked_m7_loss(
    multiscale_logits: Sequence[torch.Tensor],
    label_3class: torch.Tensor,
    *,
    w_bce: float = 0.5,
    w_dice: float = 0.5,
    pos_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute strictly masked `BCE + SoftDice` over `y in {0, 1}` across all deep-supervision scales.

    Any voxel with `label == 2 (M7_IGNORE)` contributes ZERO gradient at EVERY scale.
    """
    lbl_full = label_3class.long()
    if lbl_full.ndim == 4:
        lbl_full = lbl_full.unsqueeze(1)  # (B, 1, D, H, W)
    valid_full = (lbl_full != M7_IGNORE).float()
    pos_full = (lbl_full == M7_SURF).float()

    n_heads = len(multiscale_logits)
    raw_ws = DS_RAW_WEIGHTS[-n_heads:]
    w_sum = sum(raw_ws)
    scale_ws = [w / w_sum for w in raw_ws]

    tot_loss = multiscale_logits[-1].sum() * 0.0
    full_bce_val = 0.0
    full_dice_val = 0.0

    for idx_h, (logit_s, sw) in enumerate(zip(multiscale_logits, scale_ws)):
        z = logit_s.float()
        if z.shape[-3:] == valid_full.shape[-3:]:
            val_s = valid_full > 0.5
            y_s = pos_full
        else:
            # Strict validity-weighted area pooling: coarse voxel is valid iff it contains >= 1 non-ignore voxel
            v_pool = F.interpolate(valid_full, size=z.shape[-3:], mode="area")
            p_pool = F.interpolate(pos_full, size=z.shape[-3:], mode="area")
            val_s = v_pool > 1e-4
            y_s = (p_pool / v_pool.clamp_min(1e-4)).clamp(0.0, 1.0)

        if not bool(val_s.any()):
            continue

        zv = z[val_s]
        yv = y_s[val_s]
        pw = torch.tensor(float(pos_weight), device=z.device, dtype=torch.float32)
        l_bce = F.binary_cross_entropy_with_logits(zv, yv, pos_weight=pw)

        pv = torch.sigmoid(zv)
        inter = (pv * yv).sum()
        denom = pv.sum() + yv.sum()
        l_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

        l_scale = float(w_bce) * l_bce + float(w_dice) * l_dice
        tot_loss = tot_loss + float(sw) * l_scale
        if idx_h == n_heads - 1:
            full_bce_val = float(l_bce.detach().item())
            full_dice_val = float(l_dice.detach().item())

    return tot_loss, {
        "tot": float(tot_loss.detach().item()),
        "bce_full": full_bce_val,
        "dice_full": full_dice_val,
    }


def compute_anchored_m7_loss(
    multiscale_logits: Sequence[torch.Tensor],
    ref_multiscale_logits: Sequence[torch.Tensor],
    label_3class: torch.Tensor,
    *,
    w_pos: float = 0.5,
    w_neg: float = 0.5,
    w_neg_hinge: float = 2.0,
    neg_hinge_margin: float = 0.05,
    w_anchor: float = 2.0,
    w_dice: float = 0.0,
    pos_target_floor: float = 0.85,
    anchor_pref_max: float = 0.35,
    erode_pos: bool = True,
    aff_ridge: torch.Tensor | None = None,
    aff_gap: torch.Tensor | None = None,
    aff_valid: torch.Tensor | None = None,
    w_aff_kd: float = 0.0,
    aff_rescue_boost: float = 3.0,
    aff_gap_weight: float = 1.5,
    aff_crest_kernel: int = 5,
    aff_crest_sigma: float = 0.06,
    aff_rescue_thr: float = 0.45,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Gap-preserving anchored M7 loss: eroded thin-crest rescue + 50/50 balanced sandwiched-gap BCE + frozen-M7 KL anchor.

    Cures `gap4` upward drift caused by 9:1 positive-heavy masks & unweighted Dice:
      1. `L_pos`: Erodes 3-vx `y==1` band (`3x3x3`) -> ~1-vx medial crest matching stock M7 FWHM;
         supervises `w_pos * mean(BCE(z, max(p_ref, pos_target_floor)))` on fine scales (`full`, `1/2`).
      2. `L_neg`: Equal 50/50 class balance on verified sandwiched inter-sheet air gaps (`y==0`):
         `w_neg * mean(BCE(z, 0)) + w_neg_hinge * mean(relu(sigmoid(z) - neg_hinge_margin)^2)`.
      3. `L_anchor`: Exact non-negative `KL(p_ref || sigmoid(z))` across ALL untraced `y==2` voxels
         plus `y==0` where `p_ref < anchor_pref_max` (and full coarse scales `1/4..1/16`), preventing
         background inflation anywhere outside verified positive crests!
    """
    lbl_full = label_3class.long()
    if lbl_full.ndim == 4:
        lbl_full = lbl_full.unsqueeze(1)  # (B, 1, D, H, W)

    pos_raw = (lbl_full == M7_SURF).float()
    neg_raw = (lbl_full == M7_BG).float()
    ign_raw = (lbl_full == M7_IGNORE).float()

    if erode_pos:
        # 6-connected face erosion: shrinks 3-vx band (|d|<=1.5) -> watertight ~1-vx medial crest at ALL 3D angles!
        # (26-connected box erosion would break diagonal sheets since |n_x|+|n_y|+|n_z| can exceed 1.5.)
        p_pad = F.pad(pos_raw, (1, 1, 1, 1, 1, 1), mode="replicate")
        eroded = (
            (pos_raw > 0.5)
            & (p_pad[:, :, :-2, 1:-1, 1:-1] > 0.5)
            & (p_pad[:, :, 2:, 1:-1, 1:-1] > 0.5)
            & (p_pad[:, :, 1:-1, :-2, 1:-1] > 0.5)
            & (p_pad[:, :, 1:-1, 2:, 1:-1] > 0.5)
            & (p_pad[:, :, 1:-1, 1:-1, :-2] > 0.5)
            & (p_pad[:, :, 1:-1, 1:-1, 2:] > 0.5)
        )
        has_eroded = eroded.flatten(1).any(dim=1).view(-1, 1, 1, 1, 1)
        pos_thin = torch.where(has_eroded, eroded.float(), pos_raw)
    else:
        pos_thin = pos_raw

    n_heads = len(multiscale_logits)
    raw_ws = DS_RAW_WEIGHTS[-n_heads:]
    w_sum = sum(raw_ws)
    scale_ws = [w / w_sum for w in raw_ws]

    tot_loss = multiscale_logits[-1].sum() * 0.0
    full_pos_val = 0.0
    full_neg_val = 0.0
    full_anc_val = 0.0
    full_dice_val = 0.0
    full_aff_val = 0.0

    use_aff_kd = bool(float(w_aff_kd) > 0.0 and aff_ridge is not None and aff_gap is not None)
    aff_r_full = aff_ridge.float() if use_aff_kd else None
    aff_g_full = aff_gap.float() if use_aff_kd else None
    aff_v_full = (
        aff_valid.float()
        if (use_aff_kd and aff_valid is not None)
        else (torch.ones_like(pos_raw) if use_aff_kd else None)
    )
    if aff_r_full is not None and aff_r_full.ndim == 4:
        aff_r_full = aff_r_full.unsqueeze(1)
    if aff_g_full is not None and aff_g_full.ndim == 4:
        aff_g_full = aff_g_full.unsqueeze(1)
    if aff_v_full is not None and aff_v_full.ndim == 4:
        aff_v_full = aff_v_full.unsqueeze(1)

    for idx_h, (logit_s, ref_s, sw) in enumerate(zip(multiscale_logits, ref_multiscale_logits, scale_ws)):
        z = logit_s.float()
        p_ref = torch.sigmoid(ref_s.detach().float()).clamp(1.0e-5, 1.0 - 1.0e-5)
        is_full = z.shape[-3:] == lbl_full.shape[-3:]
        is_half = (not is_full) and (idx_h == n_heads - 2)

        l_pos = z.sum() * 0.0
        l_neg = z.sum() * 0.0
        l_anc = z.sum() * 0.0
        l_dice = z.sum() * 0.0
        l_aff = z.sum() * 0.0

        if is_full:
            m_pos = pos_thin > 0.5
            m_neg = neg_raw > 0.5
            m_ign_s = ign_raw > 0.5
            m_anc = m_ign_s | (m_neg & (p_ref < float(anchor_pref_max)))
            ar_s = aff_r_full
            ag_s = aff_g_full
            av_s = (aff_v_full > 0.5) if aff_v_full is not None else None
        elif is_half:
            p_pool = F.interpolate(pos_thin, size=z.shape[-3:], mode="area")
            n_pool = F.interpolate(neg_raw, size=z.shape[-3:], mode="area")
            i_pool = F.interpolate(ign_raw, size=z.shape[-3:], mode="area")
            m_pos = p_pool >= 0.25
            m_neg = (n_pool >= 0.25) & (~m_pos)
            m_ign_s = (~m_pos) & (~m_neg) & (i_pool > 0.5)
            m_anc = (~m_pos) & ((i_pool > 0.5) | (m_neg & (p_ref < float(anchor_pref_max))))
            ar_s = F.interpolate(aff_r_full, size=z.shape[-3:], mode="area") if aff_r_full is not None else None
            ag_s = F.interpolate(aff_g_full, size=z.shape[-3:], mode="area") if aff_g_full is not None else None
            av_s = (F.interpolate(aff_v_full, size=z.shape[-3:], mode="area") >= 0.75) if aff_v_full is not None else None
        else:
            # Coarse 1/4..1/16 scales are coarser than a 4-vx inter-sheet gap -> pure stock-M7 anchor!
            m_pos = torch.zeros_like(z, dtype=torch.bool)
            m_neg = torch.zeros_like(z, dtype=torch.bool)
            m_ign_s = torch.zeros_like(z, dtype=torch.bool)
            m_anc = torch.ones_like(z, dtype=torch.bool)
            ar_s = None
            ag_s = None
            av_s = None

        rescue_mask = torch.zeros_like(z, dtype=torch.bool)
        if use_aff_kd and ar_s is not None and ag_s is not None and av_s is not None and bool((m_ign_s & av_s).any()):
            m_kd = m_ign_s & av_s
            # Soft medial-crest sharpening (default 5x5x5, sigma=0.06) carves 2-4 vx shoulders
            # into clean dark air gaps so gap4 NEVER inflates while preserving true missed crests.
            ck = max(3, int(aff_crest_kernel) | 1)
            mx_k = F.max_pool3d(ar_s, kernel_size=ck, stride=1, padding=ck // 2)
            crest_gate = torch.exp(-((mx_k - ar_s) / max(float(aff_crest_sigma), 1.0e-3)).square())
            ar_sharp = (((ar_s - 0.20) / 0.65).clamp(0.0, 1.0) * crest_gate).clamp(0.0, 0.95)
            rescue_mask = m_kd & (p_ref < 0.30) & (ar_sharp > float(aff_rescue_thr))
            gap_mask = m_kd & ((ar_s < 0.08) | (ag_s > 0.22) | ((ar_s < 0.45) & (ar_sharp < 0.04))) & (ar_sharp < 0.05)
            p_blend = (0.5 * p_ref + 0.5 * ar_sharp).clamp(1.0e-5, 1.0 - 1.0e-5)
            p_tgt = torch.where(
                rescue_mask,
                ar_sharp.clamp(1.0e-5, 0.95),
                torch.where(gap_mask, torch.zeros_like(ar_sharp), p_blend),
            )
            w_vox = torch.where(
                rescue_mask,
                torch.full_like(ar_sharp, float(aff_rescue_boost)),
                torch.where(gap_mask, torch.full_like(ar_sharp, float(aff_gap_weight)), torch.ones_like(ar_sharp)),
            )
            bce_kd = F.binary_cross_entropy_with_logits(z[m_kd], p_tgt[m_kd], reduction="none")
            wk = w_vox[m_kd]
            l_aff = float(w_aff_kd) * ((bce_kd * wk).sum() / wk.sum().clamp_min(1.0))
            # Never let frozen stock-M7 KL fight clean_aff18 rescue or gap carving!
            m_anc = m_anc & (~rescue_mask) & (~gap_mask)

        if bool(m_pos.any()) and float(w_pos) > 0.0:
            zp = z[m_pos]
            tp = torch.maximum(p_ref[m_pos], torch.full_like(p_ref[m_pos], float(pos_target_floor)))
            l_pos = float(w_pos) * F.binary_cross_entropy_with_logits(zp, tp)

        if bool(m_neg.any()) and (float(w_neg) > 0.0 or float(w_neg_hinge) > 0.0):
            zn = z[m_neg]
            l_neg_bce = F.binary_cross_entropy_with_logits(zn, torch.zeros_like(zn))
            l_neg_h = (F.relu(torch.sigmoid(zn) - float(neg_hinge_margin)) ** 2).mean()
            l_neg = float(w_neg) * l_neg_bce + float(w_neg_hinge) * l_neg_h

        if bool(m_anc.any()) and float(w_anchor) > 0.0:
            za = z[m_anc]
            pa = p_ref[m_anc]
            ent_a = -(pa * torch.log(pa) + (1.0 - pa) * torch.log(1.0 - pa))
            kl_a = (F.binary_cross_entropy_with_logits(za, pa, reduction="none") - ent_a).clamp_min(0.0).mean()
            l_anc = float(w_anchor) * kl_a

        if float(w_dice) > 0.0 and (bool(m_pos.any()) and bool(m_neg.any())):
            m_val = m_pos | m_neg
            pv = torch.sigmoid(z[m_val])
            yv = m_pos[m_val].float()
            l_dice = float(w_dice) * (1.0 - (2.0 * (pv * yv).sum() + 1.0) / (pv.sum() + yv.sum() + 1.0))

        l_scale = l_pos + l_neg + l_anc + l_dice + l_aff
        tot_loss = tot_loss + float(sw) * l_scale
        if idx_h == n_heads - 1:
            full_pos_val = float(l_pos.detach().item())
            full_neg_val = float(l_neg.detach().item())
            full_anc_val = float(l_anc.detach().item())
            full_dice_val = float(l_dice.detach().item())
            full_aff_val = float(l_aff.detach().item())

    return tot_loss, {
        "tot": float(tot_loss.detach().item()),
        "l_pos": full_pos_val,
        "l_neg": full_neg_val,
        "l_anc": full_anc_val,
        "l_aff": full_aff_val,
        "bce_full": full_pos_val + full_neg_val,
        "dice_full": full_dice_val,
    }


# ---------------------------------------------------------------------------
# 3. Multi-Sheet 192^3 Cube Dataset & Validation
# ---------------------------------------------------------------------------


class MultiSheetM7CubeDataset(Dataset):
    """Loads audited multi-sheet `ROSSAAT` + HARMOS `ATLAS-15k` `192^3` `.npz` cubes with 3D dihedral + optional scale & `aff18` KD."""

    def __init__(
        self,
        cube_paths: Sequence[Path],
        *,
        patch_size: int = 192,
        p_intensity_jitter: float = 0.35,
        p_crack_drop: float = 0.15,
        aff18_targets_dir: str | Path | None = None,
        scale_jitter_lo: float = 1.0,
        scale_jitter_hi: float = 1.0,
        p_scale_jitter: float = 0.0,
    ) -> None:
        self.cube_paths = list(cube_paths)
        self.patch_size = int(patch_size)
        self.p_intensity_jitter = float(p_intensity_jitter)
        self.p_crack_drop = float(p_crack_drop)
        self.aff18_targets_dir = Path(aff18_targets_dir) if aff18_targets_dir else None
        self.scale_jitter_lo = float(scale_jitter_lo)
        self.scale_jitter_hi = float(scale_jitter_hi)
        self.p_scale_jitter = float(p_scale_jitter)
        if not (0.5 <= self.scale_jitter_lo <= self.scale_jitter_hi <= 2.0):
            raise ValueError(f"Invalid scale jitter range [{scale_jitter_lo}, {scale_jitter_hi}]")

    def __len__(self) -> int:
        return len(self.cube_paths)

    def _pad_if_small(self, arr: np.ndarray, fill: int) -> np.ndarray:
        p = self.patch_size
        d, h, w = arr.shape
        if d >= p and h >= p and w >= p:
            return arr
        return np.pad(arr, ((0, max(0, p - d)), (0, max(0, p - h)), (0, max(0, p - w))), mode="constant", constant_values=fill)

    @staticmethod
    def _apply_isotropic_scale_3d(
        ct_c: np.ndarray,
        lbl_c: np.ndarray,
        aff_r: np.ndarray | None,
        aff_g: np.ndarray | None,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
        p = ct_c.shape[0]
        valid_out = np.ones((p, p, p), dtype=np.bool_)
        if abs(scale - 1.0) < 0.02:
            return ct_c, lbl_c, aff_r, aff_g, valid_out

        def _interp(arr: np.ndarray, out_sz: int, mode: str) -> np.ndarray:
            t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None, None]
            if mode == "nearest":
                y = F.interpolate(t, size=(out_sz, out_sz, out_sz), mode="nearest")
            else:
                y = F.interpolate(t, size=(out_sz, out_sz, out_sz), mode="trilinear", align_corners=False)
            return y[0, 0].numpy()

        if scale > 1.0:
            sub = max(8, min(p - 1, int(round(p / scale))))
            oz = random.randint(0, p - sub)
            oy = random.randint(0, p - sub)
            ox = random.randint(0, p - sub)
            sl = (slice(oz, oz + sub), slice(oy, oy + sub), slice(ox, ox + sub))
            ct_o = _interp(ct_c[sl], p, "trilinear")
            lbl_o = np.rint(_interp(lbl_c[sl], p, "nearest")).astype(np.uint8)
            ar_o = np.clip(_interp(aff_r[sl], p, "trilinear"), 0.0, 1.0) if aff_r is not None else None
            ag_o = np.clip(_interp(aff_g[sl], p, "trilinear"), 0.0, 1.0) if aff_g is not None else None
            return ct_o, lbl_o, ar_o, ag_o, valid_out

        # scale < 1.0: tighter sheets (e.g. 9.36um -> 13.3um); reflect-pad CT & mask padded border from supervision!
        sub = max(8, min(p - 1, int(round(p * scale))))
        ct_s = _interp(ct_c, sub, "trilinear")
        lbl_s = np.rint(_interp(lbl_c, sub, "nearest")).astype(np.uint8)
        ar_s = np.clip(_interp(aff_r, sub, "trilinear"), 0.0, 1.0) if aff_r is not None else None
        ag_s = np.clip(_interp(aff_g, sub, "trilinear"), 0.0, 1.0) if aff_g is not None else None
        pad_tot = p - sub
        p0 = pad_tot // 2
        p1 = pad_tot - p0
        ct_o = np.pad(ct_s, ((p0, p1), (p0, p1), (p0, p1)), mode="reflect")
        lbl_o = np.pad(lbl_s, ((p0, p1), (p0, p1), (p0, p1)), mode="constant", constant_values=M7_IGNORE)
        ar_o = np.pad(ar_s, ((p0, p1), (p0, p1), (p0, p1)), mode="constant", constant_values=0.0) if ar_s is not None else None
        ag_o = np.pad(ag_s, ((p0, p1), (p0, p1), (p0, p1)), mode="constant", constant_values=0.0) if ag_s is not None else None
        valid_out[:] = False
        valid_out[p0 : p0 + sub, p0 : p0 + sub, p0 : p0 + sub] = True
        return ct_o, lbl_o, ar_o, ag_o, valid_out

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cp = self.cube_paths[idx]
        with np.load(cp, allow_pickle=False) as d:
            ct = self._pad_if_small(np.asarray(d["ct"], dtype=np.uint8), 0)
            lbl = self._pad_if_small(np.asarray(d["label"], dtype=np.uint8), M7_IGNORE)
        aff_r_raw: np.ndarray | None = None
        aff_g_raw: np.ndarray | None = None
        if self.aff18_targets_dir is not None:
            tp = self.aff18_targets_dir / cp.name
            if not tp.is_file():
                raise FileNotFoundError(f"Missing precomputed clean_aff18 target: {tp}")
            with np.load(tp, allow_pickle=False) as td:
                aff_r_raw = self._pad_if_small(np.asarray(td["aff_ridge"], dtype=np.uint8), 0)
                aff_g_raw = self._pad_if_small(np.asarray(td["aff_gap"], dtype=np.uint8), 0)

        p = self.patch_size
        D, H, W = ct.shape
        if D == p and H == p and W == p:
            z0 = y0 = x0 = 0
        else:
            z0 = random.randint(0, D - p)
            y0 = random.randint(0, H - p)
            x0 = random.randint(0, W - p)

        ct_c = ct[z0 : z0 + p, y0 : y0 + p, x0 : x0 + p].astype(np.float32)
        lbl_c = lbl[z0 : z0 + p, y0 : y0 + p, x0 : x0 + p].copy()
        aff_r = (
            aff_r_raw[z0 : z0 + p, y0 : y0 + p, x0 : x0 + p].astype(np.float32) / 255.0
            if aff_r_raw is not None
            else None
        )
        aff_g = (
            aff_g_raw[z0 : z0 + p, y0 : y0 + p, x0 : x0 + p].astype(np.float32) / 255.0
            if aff_g_raw is not None
            else None
        )

        # Full 3D dihedral symmetries (surface segmentation is isotropic & non-chiral!)
        for ax in (0, 1, 2):
            if random.random() < 0.5:
                ct_c = np.flip(ct_c, axis=ax)
                lbl_c = np.flip(lbl_c, axis=ax)
                if aff_r is not None:
                    aff_r = np.flip(aff_r, axis=ax)
                if aff_g is not None:
                    aff_g = np.flip(aff_g, axis=ax)
        k_rot = random.randrange(4)
        if k_rot > 0:
            ct_c = np.rot90(ct_c, k_rot, axes=(1, 2))
            lbl_c = np.rot90(lbl_c, k_rot, axes=(1, 2))
            if aff_r is not None:
                aff_r = np.rot90(aff_r, k_rot, axes=(1, 2))
            if aff_g is not None:
                aff_g = np.rot90(aff_g, k_rot, axes=(1, 2))

        aff_valid_geom = np.ones((p, p, p), dtype=np.bool_)
        if self.p_scale_jitter > 0.0 and self.scale_jitter_hi > self.scale_jitter_lo and random.random() < self.p_scale_jitter:
            s_val = math.exp(random.uniform(math.log(self.scale_jitter_lo), math.log(self.scale_jitter_hi)))
            ct_c, lbl_c, aff_r, aff_g, aff_valid_geom = self._apply_isotropic_scale_3d(ct_c, lbl_c, aff_r, aff_g, s_val)

        if random.random() < self.p_intensity_jitter:
            nz = ct_c > 0.0
            gain = random.uniform(0.90, 1.12)
            bias = random.uniform(-6.0, 6.0)
            ct_c = np.where(nz, np.clip(ct_c * gain + bias, 1.0, 255.0), 0.0)

        if random.random() < self.p_crack_drop:
            # Localized 3D dimple/crack attenuation (label stays intact so M7 learns to bridge cracks!)
            cz = random.randint(16, max(16, p - 32))
            cy = random.randint(16, max(16, p - 32))
            cx = random.randint(16, max(16, p - 32))
            rz, ry, rx = random.randint(3, 10), random.randint(4, 16), random.randint(4, 16)
            ct_c[cz : cz + rz, cy : cy + ry, cx : cx + rx] *= random.uniform(0.35, 0.70)

        out: dict[str, torch.Tensor] = {
            "ct": torch.from_numpy(np.ascontiguousarray(ct_c, dtype=np.float32)).unsqueeze(0),
            "label": torch.from_numpy(np.ascontiguousarray(lbl_c, dtype=np.uint8)).long(),
        }
        if aff_r is not None and aff_g is not None:
            aff_v = aff_valid_geom & (ct_c > 0.0)
            out["aff_ridge"] = torch.from_numpy(np.ascontiguousarray(aff_r, dtype=np.float32)).unsqueeze(0)
            out["aff_gap"] = torch.from_numpy(np.ascontiguousarray(aff_g, dtype=np.float32)).unsqueeze(0)
            out["aff_valid"] = torch.from_numpy(np.ascontiguousarray(aff_v, dtype=np.bool_)).unsqueeze(0)
        return out


def _prepare_1447_surface_val_cache(eval_cache: Path, hf_1447_dir: Path, max_crops: int) -> list[dict[str, Any]]:
    crop_dir = eval_cache / "pherc1447_2026"
    bdir = crop_dir / "blocks"
    if not bdir.is_dir():
        return []
    segs = load_pherc1447_windings(
        eval_cache,
        windings=("w058", "w060"),
        volume_tag="20261223",
        stride_px=4,
        use_harmos=True,
        local_hf_dir=hf_1447_dir if hf_1447_dir.exists() else None,
    )
    items: list[dict[str, Any]] = []
    seen_starts: set[tuple[int, int, int]] = set()
    per_seg_cap = max(1, (int(max_crops) + max(1, len(segs)) - 1) // max(1, len(segs)))
    for seg in segs:
        seg_added = 0
        ink = seg.labels == 1
        if not ink.any():
            continue
        p_ink = seg.points_zyx[ink]
        n_ink = seg.normals_zyx[ink]
        st_lo = np.floor((p_ink - 223.0) / 128.0).astype(np.int64) * 128
        st_hi = np.floor((p_ink - 32.0) / 128.0).astype(np.int64) * 128
        starts = np.unique(np.concatenate((st_lo, st_hi), axis=0), axis=0)
        for st in starts:
            if seg_added >= per_seg_cap or len(items) >= max_crops:
                break
            cz, cy, cx = int(st[0]), int(st[1]), int(st[2])
            if (cz, cy, cx) in seen_starts:
                continue
            bps = [bdir / f"b_{cz + dz}_{cy + dy}_{cx + dx}.npz" for dz in (0, 128) for dy in (0, 128) for dx in (0, 128)]
            if not all(bp.is_file() for bp in bps):
                continue
            lo = np.array([cz + 32, cy + 32, cx + 32], dtype=np.float32)
            hi = np.array([cz + 224, cy + 224, cx + 224], dtype=np.float32)
            inside = np.all((p_ink >= lo) & (p_ink < hi), axis=1)
            if int(inside.sum()) < 250:
                continue
            seen_starts.add((cz, cy, cx))
            ct = np.zeros((256, 256, 256), dtype=np.uint8)
            bi = 0
            for dz in (0, 128):
                for dy in (0, 128):
                    for dx in (0, 128):
                        with np.load(bps[bi]) as bd:
                            ct[dz : dz + 128, dy : dy + 128, dx : dx + 128] = bd["block" if "block" in bd else bd.files[0]]
                        bi += 1
            loc_p = p_ink[inside] - np.array([cz, cy, cx], dtype=np.float32)
            loc_n = n_ink[inside].astype(np.float32)
            if len(loc_p) > 4096:
                idx = np.linspace(0, len(loc_p) - 1, 4096, dtype=np.int64)
                loc_p, loc_n = loc_p[idx], loc_n[idx]
            items.append({"seg": seg.name, "start": (cz, cy, cx), "ct": ct, "pts": loc_p, "nrm": loc_n})
            seg_added += 1
    return items


@torch.inference_mode()
def validate_m7_unseen_1447(model: DeepSupervisionSurfaceM7, val_items: list[dict[str, Any]], device: torch.device) -> dict[str, float]:
    """Measure GT-ink crest recall, crest_p25, contrast, and off-sheet `gap4_mean` on unseen `PHerc1447_2026`."""
    if not val_items:
        return {}
    inf = SurfaceM7Inference(
        model.export_m7_state_dict(),
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        slab="auto",
        tta=False,
    )
    crest_vals: list[np.ndarray] = []
    gap_vals: list[np.ndarray] = []
    by_seg: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for it in val_items:
        prob = inf.predict_crop(torch.from_numpy(it["ct"]).to(device))
        pts = torch.from_numpy(it["pts"]).to(device)
        nrm = torch.from_numpy(it["nrm"]).to(device)

        def _samp(p_zyx: torch.Tensor) -> np.ndarray:
            g = torch.stack((p_zyx[:, 2], p_zyx[:, 1], p_zyx[:, 0]), dim=-1) * (2.0 / 255.0) - 1.0
            return F.grid_sample(prob[None, None], g.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True).reshape(-1).cpu().numpy()

        c0 = _samp(pts)
        g4 = 0.5 * (_samp((pts - 4.0 * nrm).clamp(0.0, 255.0)) + _samp((pts + 4.0 * nrm).clamp(0.0, 255.0)))
        crest_vals.append(c0)
        gap_vals.append(g4)
        by_seg.setdefault(str(it["seg"]), []).append((c0, g4))

    all_c = np.concatenate(crest_vals)
    all_g = np.concatenate(gap_vals)
    out = {
        "val_1447_crest_mean": round(float(all_c.mean()), 5),
        "val_1447_crest_p25": round(float(np.percentile(all_c, 25)), 5),
        "val_1447_gap4_mean": round(float(all_g.mean()), 5),
        "val_1447_contrast": round(float(all_c.mean() - all_g.mean()), 5),
        "val_1447_recall_gt03": round(float((all_c > 0.30).mean()), 5),
        "val_1447_recall_gt05": round(float((all_c > 0.50).mean()), 5),
    }
    for sname, pairs in sorted(by_seg.items()):
        sc = np.concatenate([a for a, _ in pairs])
        sg = np.concatenate([b for _, b in pairs])
        tag = "w058" if "w058" in sname else ("w060" if "w060" in sname else sname)
        out[f"val_{tag}_contrast"] = round(float(sc.mean() - sg.mean()), 5)
        out[f"val_{tag}_recall_gt03"] = round(float((sc > 0.30).mean()), 5)
    return out


def _save_state_dict_safetensors(sd: Mapping[str, torch.Tensor], dst: Path) -> int:
    from safetensors.torch import save_file

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in sd.items()}, str(tmp))
    os.replace(tmp, dst)
    return len(sd)


def _save_m7_safetensors(model: DeepSupervisionSurfaceM7, dst: Path) -> int:
    return _save_state_dict_safetensors(model.export_m7_state_dict(), dst)


def _load_m7_256_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    p = Path(path)
    if p.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(p), device="cpu")
    else:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        raw = ckpt.get("network_weights") or ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
    normed = normalize_m7_state_dict(raw)
    return {
        k: v.detach().float().cpu().contiguous()
        for k, v in normed.items()
        if not (k.startswith("decoder.seg_layers.") and not k.startswith("decoder.seg_layers.4."))
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def validate_m7_state_dict_1447(
    sd_256: Mapping[str, torch.Tensor], val_items: list[dict[str, Any]], device: torch.device
) -> dict[str, float]:
    """Evaluate a 256-key M7 state dict directly on unseen `PHerc1447_2026` crops."""
    if not val_items:
        return {}
    inf = SurfaceM7Inference(
        sd_256,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        slab="auto",
        tta=False,
    )
    crest_vals: list[np.ndarray] = []
    gap_vals: list[np.ndarray] = []
    by_seg: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for it in val_items:
        prob = inf.predict_crop(torch.from_numpy(it["ct"]).to(device))
        pts = torch.from_numpy(it["pts"]).to(device)
        nrm = torch.from_numpy(it["nrm"]).to(device)

        def _samp(p_zyx: torch.Tensor) -> np.ndarray:
            g = torch.stack((p_zyx[:, 2], p_zyx[:, 1], p_zyx[:, 0]), dim=-1) * (2.0 / 255.0) - 1.0
            return (
                F.grid_sample(prob[None, None], g.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True)
                .reshape(-1)
                .cpu()
                .numpy()
            )

        c0 = _samp(pts)
        g4 = 0.5 * (_samp((pts - 4.0 * nrm).clamp(0.0, 255.0)) + _samp((pts + 4.0 * nrm).clamp(0.0, 255.0)))
        crest_vals.append(c0)
        gap_vals.append(g4)
        by_seg.setdefault(str(it["seg"]), []).append((c0, g4))

    all_c = np.concatenate(crest_vals)
    all_g = np.concatenate(gap_vals)
    out = {
        "val_1447_crest_mean": round(float(all_c.mean()), 5),
        "val_1447_crest_p25": round(float(np.percentile(all_c, 25)), 5),
        "val_1447_gap4_mean": round(float(all_g.mean()), 5),
        "val_1447_contrast": round(float(all_c.mean() - all_g.mean()), 5),
        "val_1447_recall_gt03": round(float((all_c > 0.30).mean()), 5),
        "val_1447_recall_gt05": round(float((all_c > 0.50).mean()), 5),
    }
    for sname, pairs in sorted(by_seg.items()):
        sc = np.concatenate([a for a, _ in pairs])
        sg = np.concatenate([b for _, b in pairs])
        tag = "w058" if "w058" in sname else ("w060" if "w060" in sname else sname)
        out[f"val_{tag}_contrast"] = round(float(sc.mean() - sg.mean()), 5)
        out[f"val_{tag}_recall_gt03"] = round(float((sc > 0.30).mean()), 5)
    return out


def build_and_eval_m7_wiseft_soups(
    *,
    stock_ckpt_path: str | Path,
    best_ckpt_path: str | Path,
    out_dir: str | Path,
    alphas: Sequence[float] = (0.50, 0.70),
    val_items: list[dict[str, Any]] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Build exact 256-key WiSE-FT soups `(1-a)*stock_m7 + a*best_m7_vctomo`, verify load + SHA-256, & eval on unseen 1447."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    stock_sd = _load_m7_256_state_dict(stock_ckpt_path)
    best_sd = _load_m7_256_state_dict(best_ckpt_path)
    if set(stock_sd.keys()) != set(best_sd.keys()):
        raise ValueError(f"M7 key mismatch between stock ({len(stock_sd)}) and best ({len(best_sd)})")

    models: dict[str, tuple[dict[str, torch.Tensor], Path | None]] = {
        "stock_m7": (stock_sd, Path(stock_ckpt_path)),
        "best_m7_vctomo": (best_sd, Path(best_ckpt_path)),
    }
    artifacts: dict[str, dict[str, Any]] = {
        "best_m7_vctomo": {
            "path": str(Path(best_ckpt_path)),
            "n_keys": len(best_sd),
            "sha256": _sha256_file(Path(best_ckpt_path)),
        }
    }

    for alpha in alphas:
        a = float(alpha)
        tag = f"w{int(round(a * 100)):02d}"
        name = f"m7_vctomo_wiseft_{tag}"
        soup_sd = {k: ((1.0 - a) * stock_sd[k] + a * best_sd[k]).contiguous() for k in sorted(stock_sd)}
        dst = out_p / f"{name}.safetensors"
        n_saved = _save_state_dict_safetensors(soup_sd, dst)
        # Verify clean round-trip load through SurfaceM7Inference
        ver = SurfaceM7Inference.from_checkpoint(dst, device="cpu", dtype=torch.float32, slab=32, tta=False)
        if len(ver.w) != len(stock_sd):
            raise RuntimeError(f"Soup {dst} loaded {len(ver.w)} keys != {len(stock_sd)}")
        artifacts[name] = {
            "path": str(dst),
            "alpha_best": a,
            "alpha_stock": round(1.0 - a, 4),
            "n_keys": n_saved,
            "sha256": _sha256_file(dst),
        }
        models[name] = (soup_sd, dst)

    metrics: dict[str, dict[str, float]] = {}
    if val_items:
        for mname, (sd, _) in models.items():
            metrics[mname] = validate_m7_state_dict_1447(sd, val_items, dev)
        base = metrics["stock_m7"]
        for mname, mm in metrics.items():
            if mname == "stock_m7":
                continue
            mm["delta_recall_gt03"] = round(mm["val_1447_recall_gt03"] - base["val_1447_recall_gt03"], 5)
            mm["delta_crest_p25"] = round(mm["val_1447_crest_p25"] - base["val_1447_crest_p25"], 5)
            mm["delta_contrast"] = round(mm["val_1447_contrast"] - base["val_1447_contrast"], 5)
            mm["delta_gap4_mean"] = round(mm["val_1447_gap4_mean"] - base["val_1447_gap4_mean"], 5)
            print(
                f"[m7-wiseft-eval] {mname:22s} | recall03={mm['val_1447_recall_gt03']:.4f} ({mm['delta_recall_gt03']:+.4f}) "
                f"crest_p25={mm['val_1447_crest_p25']:.4f} ({mm['delta_crest_p25']:+.4f}) "
                f"contrast={mm['val_1447_contrast']:.4f} ({mm['delta_contrast']:+.4f}) "
                f"gap4={mm['val_1447_gap4_mean']:.5f} ({mm['delta_gap4_mean']:+.5f})",
                flush=True,
            )

    report = {
        "schema": "vesuvius3d.m7_vctomo_wiseft_eval.v1",
        "updated_utc": _utc_now(),
        "stock_ckpt": str(stock_ckpt_path),
        "best_ckpt": str(best_ckpt_path),
        "val_crops_1447": len(val_items or []),
        "artifacts": artifacts,
        "metrics_unseen_1447": metrics,
    }
    _atomic_write_json(out_p / "wiseft_soup_eval.json", report)
    return report


# ---------------------------------------------------------------------------
# 4. Main DDP Training Loop with Hard `max_gap4_drift` / `max_gap4_abs` Guard
# ---------------------------------------------------------------------------


@dataclass
class TrainM7VctomoConfig:
    init_m7_ckpt: str
    train_dir: str
    out_dir: str
    pfs_root: str = os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")
    patch_size: int = 192
    batch_size: int = 2
    grad_accum: int = 1
    num_workers: int = 4
    max_steps: int = 1000
    warmup_steps: int = 80
    lr: float = 2.0e-5
    min_lr: float = 2.0e-6
    weight_decay: float = 1.0e-4
    l2sp_weight: float = 50.0
    grad_clip: float = 1.0
    ema_decay: float = 0.992
    w_bce: float = 0.5
    w_dice: float = 0.0
    pos_weight: float = 1.0
    anchor_weight: float = 2.0
    neg_hinge_weight: float = 2.0
    pos_target_floor: float = 0.85
    anchor_pref_max: float = 0.35
    erode_pos: bool = True
    deep_supervision: bool = True
    grad_checkpoint: bool = True
    max_gap4_abs: float = 0.145
    max_gap4_drift: float = 0.008
    early_stop_gap4_strikes: int = 2
    min_stop_step: int = 0
    val_crops_1447: int = 16
    val_every: int = 100
    log_every: int = 20
    wiseft_alphas: tuple[float, ...] = (0.50, 0.70)
    aff18_targets_dir: str | None = None
    w_aff_kd: float = 0.0
    aff_rescue_boost: float = 3.0
    aff_gap_weight: float = 1.5
    aff_crest_kernel: int = 5
    aff_crest_sigma: float = 0.06
    aff_rescue_thr: float = 0.45
    scale_jitter_lo: float = 1.0
    scale_jitter_hi: float = 1.0
    p_scale_jitter: float = 0.0
    margin_z: int = 256
    seed: int = 42


def _free_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def audit_m7_cube_with_moat_check(
    cp: Path,
    *,
    heldout_scrolls: frozenset[str] = STRICT_HELD_OUT_SCROLLS,
    margin_z: int = 256,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed per-cube audit: margin_z>=256, ReservedZGuard, 8-scroll held-out, & unconditional normalized 0800 moat."""
    if int(margin_z) < 256:
        raise ValueError(f"FAIL-CLOSED: margin_z must be >= 256, got {margin_z}")
    assert_shard_npz_allowed(
        cp,
        heldout_scrolls=heldout_scrolls,
        margin_z=int(margin_z),
        require_bbox_for_all=True,
        config_path=config_path,
    )
    with np.load(cp, allow_pickle=False) as d:
        raw_sc = str(np.asarray(d["scroll"]).reshape(-1)[0]).strip()
        sc_norm = normalize_scroll_id(raw_sc, config_path=config_path, strict=False)
        sc_canon = canonicalize_any_scroll(sc_norm)
        vid_s = str(np.asarray(d["volume_id"]).reshape(-1)[0]).strip()
        bb = [int(v) for v in np.asarray(d["bbox_zyx"]).reshape(-1)[:6]]

    # Unconditional normalized PHerc0800 blank-eval moat guard (never raw-string or filename gated!)
    if sc_norm == "PHerc0800" or sc_canon == "PHerc0800":
        lo_m, hi_m = 11500 - int(margin_z), 14000 + int(margin_z)
        if not (bb[1] <= lo_m or bb[0] >= hi_m):
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: PHerc0800 blank moat violation in {cp}: z=[{bb[0]},{bb[1]}) overlaps [{lo_m},{hi_m})"
            )

    return {
        "file": cp.name,
        "scroll": sc_norm,
        "volume_id": vid_s,
        "z0": bb[0], "z1": bb[1], "y0": bb[2], "y1": bb[3], "x0": bb[4], "x1": bb[5],
    }


def _ddp_broadcast_error(err: Exception | None, *, is_ddp: bool, is_main: bool) -> None:
    if not is_ddp:
        if err is not None:
            raise err
        return
    payload: list[str | None] = [f"{type(err).__name__}: {err}" if (is_main and err is not None) else None]
    dist.broadcast_object_list(payload, src=0)
    if payload[0] is not None:
        raise RuntimeError(f"DDP fail-closed M7 compliance audit failed: {payload[0]}")


def _sync_stop_flag(flag: bool, *, is_ddp: bool, device: torch.device) -> bool:
    if not is_ddp:
        return bool(flag)
    t = torch.tensor([1 if flag else 0], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item()) > 0


def train_m7_vctomo(cfg: TrainM7VctomoConfig) -> dict[str, Any]:
    if int(cfg.margin_z) < 256:
        raise ValueError(f"FAIL-CLOSED: margin_z must be >= 256, got {cfg.margin_z}")
    rank, world_size, local_rank, is_ddp = _init_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)
    random.seed(cfg.seed + rank)

    out_dir = Path(cfg.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_dir / "config.json", asdict(cfg))
    if is_ddp:
        dist.barrier()

    train_root = Path(cfg.train_dir)
    cube_paths = sorted(p for p in train_root.rglob("*.npz") if not p.name.startswith("."))
    if not cube_paths:
        raise RuntimeError(f"No .npz training cubes found under {train_root}")

    # HARD FAIL-CLOSED ReservedZGuard(margin_z>=256) + 8-scroll held-out + unconditional normalized 0800 moat audit!
    # Broadcast error across all DDP ranks so violations never hang at barrier()!
    disclosure_rows: list[dict[str, Any]] = []
    audit_err: Exception | None = None
    if is_main:
        try:
            for cp in cube_paths:
                disclosure_rows.append(
                    audit_m7_cube_with_moat_check(
                        cp, heldout_scrolls=STRICT_HELD_OUT_SCROLLS, margin_z=int(cfg.margin_z)
                    )
                )
            _atomic_write_json(
                out_dir / "training_cubes_disclosure.json",
                {
                    "train_dir": str(train_root),
                    "n_cubes": len(cube_paths),
                    "margin_z": int(cfg.margin_z),
                    "heldout_blocked_scrolls": sorted(STRICT_HELD_OUT_SCROLLS),
                    "by_scroll": dict(sorted(Counter(r["scroll"] for r in disclosure_rows).items())),
                    "verified_violations": 0,
                    "cubes": disclosure_rows,
                    "updated_utc": _utc_now(),
                },
            )
        except Exception as exc:
            audit_err = exc
    _ddp_broadcast_error(audit_err, is_ddp=is_ddp, is_main=is_main)

    ds = MultiSheetM7CubeDataset(
        cube_paths,
        patch_size=cfg.patch_size,
        aff18_targets_dir=cfg.aff18_targets_dir,
        scale_jitter_lo=cfg.scale_jitter_lo,
        scale_jitter_hi=cfg.scale_jitter_hi,
        p_scale_jitter=cfg.p_scale_jitter,
    )
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed) if is_ddp else None
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True if is_ddp else False,
    )

    raw_model = DeepSupervisionSurfaceM7.from_checkpoint(
        cfg.init_m7_ckpt,
        deep_supervision=cfg.deep_supervision,
        grad_checkpoint=cfg.grad_checkpoint,
    ).to(device)
    teacher_model: DeepSupervisionSurfaceM7 | None = None
    if float(cfg.anchor_weight) > 0.0 or float(cfg.w_aff_kd) > 0.0:
        teacher_model = DeepSupervisionSurfaceM7.from_checkpoint(
            cfg.init_m7_ckpt,
            deep_supervision=cfg.deep_supervision,
            grad_checkpoint=False,
        ).to(device)
        teacher_model.eval()
        for tp in teacher_model.parameters():
            tp.requires_grad_(False)
    params = [p for p in raw_model.parameters() if p.requires_grad]
    init_anchor_bf16 = [p.detach().to(torch.bfloat16).clone() for p in params]
    ema_params = [p.detach().float().clone() for p in params]
    ema_updates = 0

    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)
        if is_ddp
        else raw_model
    )
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))
    use_amp = device.type == "cuda"

    pfs = Path(cfg.pfs_root)
    val_items = (
        _prepare_1447_surface_val_cache(pfs / "eval_crops", pfs / "hf_data/ink-8um-pherc1447-surfaces", cfg.val_crops_1447)
        if is_main
        else []
    )

    def _swap_ema() -> None:
        with torch.no_grad():
            for p, e in zip(params, ema_params):
                tmp = p.data.clone()
                p.data.copy_(e.to(p.dtype))
                e.copy_(tmp.float())

    stop_requested = {"flag": False}
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop_requested.__setitem__("flag", True))

    log_fp = open(out_dir / "train.log", "a", encoding="utf-8") if is_main else None
    step = 0
    epoch = 0
    step0_gap4 = float("nan")
    gap4_limit = float(cfg.max_gap4_abs)
    gap4_strikes = 0
    prev_val_gap4 = float("inf")
    best_score = -1.0e9
    best_step = 0
    best_val: dict[str, Any] = {}
    best_promoted = False
    best_gap4_ok_score = -1.0e9
    t_start = time.time()

    try:
        if is_main and val_items:
            step0_val = validate_m7_unseen_1447(raw_model, val_items, device)
            step0_gap4 = float(step0_val.get("val_1447_gap4_mean", float("nan")))
            if math.isfinite(step0_gap4):
                gap4_limit = min(float(cfg.max_gap4_abs), step0_gap4 + float(cfg.max_gap4_drift))
            best_score = float(step0_val.get("val_1447_contrast", -1.0e9))
            best_val = dict(step0_val)
            _atomic_write_json(out_dir / "step0_baseline.json", {**step0_val, "gap4_hard_limit": round(gap4_limit, 5)})
            _fsync_log(log_fp, json.dumps({"event": "val", "step": 0, **step0_val, "gap4_limit": round(gap4_limit, 5)}))
            print(
                f"[m7-step0] UNSEEN-1447 recall03={step0_val.get('val_1447_recall_gt03', float('nan')):.4f} "
                f"crest_p25={step0_val.get('val_1447_crest_p25', float('nan')):.4f} "
                f"gap4={step0_gap4:.5f} (hard_limit<={gap4_limit:.5f}) "
                f"contrast={step0_val.get('val_1447_contrast', float('nan')):.4f}",
                flush=True,
            )
        if is_ddp:
            dist.barrier()

        accum_steps = max(1, int(cfg.grad_accum))
        # Preserve accumulated micro-batch gradients across epoch boundaries so tail batches are NEVER dropped!
        optimizer.zero_grad(set_to_none=True)
        micro_i = 0

        def _commit_m7_step(last_ldict: dict[str, float]) -> None:
            nonlocal step, ema_updates, gap4_strikes, prev_val_gap4, best_score, best_step, best_val, best_promoted, best_gap4_ok_score, micro_i
            if micro_i <= 0:
                return
            if micro_i < accum_steps:
                scale_fix = float(accum_steps) / float(micro_i)
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(scale_fix)
            micro_i = 0

            base_lr = _cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if cfg.l2sp_weight > 0.0:
                alpha = min(0.05, base_lr * float(cfg.l2sp_weight))
                with torch.no_grad():
                    for p, p0 in zip(params, init_anchor_bf16):
                        p.add_(p0.to(p.dtype) - p, alpha=alpha)

            ema_updates += 1
            d_eff = min(cfg.ema_decay, float(1 + ema_updates) / float(10 + ema_updates))
            with torch.no_grad():
                for e, p in zip(ema_params, params):
                    e.lerp_(p.detach().float(), 1.0 - d_eff)

            step += 1

            if is_main and (step % cfg.log_every == 0 or step == cfg.max_steps):
                rec = {"step": step, "lr": round(base_lr, 7), **last_ldict, "elapsed_s": round(time.time() - t_start, 1)}
                _fsync_log(log_fp, json.dumps(rec))
                print(
                    f"[m7-vctomo] step={step}/{cfg.max_steps} lr={base_lr:.2e} "
                    f"tot={last_ldict['tot']:.4f} pos={last_ldict.get('l_pos', last_ldict['bce_full']):.4f} "
                    f"neg={last_ldict.get('l_neg', 0.0):.4f} anc={last_ldict.get('l_anc', 0.0):.4f} "
                    f"aff={last_ldict.get('l_aff', 0.0):.4f} dice={last_ldict['dice_full']:.4f} ({rec['elapsed_s']}s)",
                    flush=True,
                )

            if step % cfg.val_every == 0 or step == cfg.max_steps:
                if is_main:
                    _swap_ema()
                    val_m = validate_m7_unseen_1447(raw_model, val_items, device) if val_items else {}
                    _save_m7_safetensors(raw_model, out_dir / "latest_m7_vctomo.safetensors")
                    g4 = float(val_m.get("val_1447_gap4_mean", 0.0))
                    contrast = float(val_m.get("val_1447_contrast", float("nan")))
                    gap4_ok = (not val_items) or (g4 <= gap4_limit)
                    if val_items:
                        print(
                            f"[m7-val step={step}] gap4_ok={gap4_ok} recall03={val_m.get('val_1447_recall_gt03', float('nan')):.4f} "
                            f"crest_p25={val_m.get('val_1447_crest_p25', float('nan')):.4f} "
                            f"contrast={contrast:.4f} gap4={g4:.5f} (limit<={gap4_limit:.5f}) "
                            f"w058_r03={val_m.get('val_w058_recall_gt03', float('nan')):.4f} w060_r03={val_m.get('val_w060_recall_gt03', float('nan')):.4f}",
                            flush=True,
                        )
                    if not gap4_ok:
                        declining = math.isfinite(prev_val_gap4) and (g4 < prev_val_gap4 - 1.0e-4)
                        if step >= int(cfg.min_stop_step) and not declining:
                            gap4_strikes += 1
                        elif step >= int(cfg.min_stop_step) and declining:
                            # Actively declining gap4: keep running without tripping early-stop strike
                            print(
                                f"[m7-GUARD DECLINING] step={step} gap4={g4:.5f} < prev={prev_val_gap4:.5f} "
                                f"(limit={gap4_limit:.5f}, strikes={gap4_strikes}/{cfg.early_stop_gap4_strikes})",
                                flush=True,
                            )
                        print(
                            f"[m7-GUARD TRIPPED {gap4_strikes}/{cfg.early_stop_gap4_strikes}] "
                            f"step={step} gap4={g4:.5f} > hard_limit={gap4_limit:.5f} (ckpt NOT promoted)",
                            flush=True,
                        )
                        if gap4_strikes >= int(cfg.early_stop_gap4_strikes):
                            stop_requested["flag"] = True
                    else:
                        gap4_strikes = 0
                        if (not val_items) or (math.isfinite(contrast) and contrast > best_score):
                            best_score = contrast if math.isfinite(contrast) else best_score
                            best_step = step
                            best_val = dict(val_m)
                            best_promoted = True
                            _save_m7_safetensors(raw_model, out_dir / "best_m7_vctomo.safetensors")
                        elif (not best_promoted) and math.isfinite(contrast) and contrast > best_gap4_ok_score:
                            best_gap4_ok_score = contrast
                            best_step = step
                            best_val = dict(val_m)
                            _save_m7_safetensors(raw_model, out_dir / "best_m7_vctomo.safetensors")
                    prev_val_gap4 = g4
                    _swap_ema()
                    _fsync_log(log_fp, json.dumps({"event": "val", "step": step, "gap4_ok": gap4_ok, **val_m}))
                    _atomic_write_json(out_dir / "status.json", {
                        "status": "running", "step": step, "planned": cfg.max_steps,
                        "gap4_hard_limit": round(gap4_limit, 5), "gap4_strikes": gap4_strikes,
                        "best_step": best_step, "best_contrast": best_score, "last_val": val_m, "updated_utc": _utc_now(),
                    })
                # Synchronize rank-0 early-stop / any-rank signal across ALL ranks immediately after validation!
                stop_requested["flag"] = _sync_stop_flag(stop_requested["flag"], is_ddp=is_ddp, device=device)

        last_ldict: dict[str, float] = {"tot": 0.0, "bce_full": 0.0, "dice_full": 0.0}
        while step < cfg.max_steps and not _sync_stop_flag(stop_requested["flag"], is_ddp=is_ddp, device=device):
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()
            for batch in loader:
                # Synchronize signal/early-stop flag across all DDP ranks BEFORE exiting loop (no desync/hang!)
                stop_now = _sync_stop_flag(stop_requested["flag"], is_ddp=is_ddp, device=device)
                stop_requested["flag"] = stop_now
                if step >= cfg.max_steps or stop_now:
                    break
                ct = batch["ct"].to(device, non_blocking=True)
                lbl = batch["label"].to(device, non_blocking=True)
                aff_r_b = batch["aff_ridge"].to(device, non_blocking=True) if "aff_ridge" in batch else None
                aff_g_b = batch["aff_gap"].to(device, non_blocking=True) if "aff_gap" in batch else None
                aff_v_b = batch["aff_valid"].to(device, non_blocking=True) if "aff_valid" in batch else None

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    ms_logits = model(ct)
                    if teacher_model is not None:
                        with torch.no_grad():
                            ref_logits = teacher_model(ct)
                        loss, last_ldict = compute_anchored_m7_loss(
                            ms_logits,
                            ref_logits,
                            lbl,
                            w_pos=cfg.w_bce,
                            w_neg=cfg.w_bce,
                            w_neg_hinge=cfg.neg_hinge_weight,
                            w_anchor=cfg.anchor_weight,
                            w_dice=cfg.w_dice,
                            pos_target_floor=cfg.pos_target_floor,
                            anchor_pref_max=cfg.anchor_pref_max,
                            erode_pos=cfg.erode_pos,
                            aff_ridge=aff_r_b,
                            aff_gap=aff_g_b,
                            aff_valid=aff_v_b,
                            w_aff_kd=cfg.w_aff_kd,
                            aff_rescue_boost=cfg.aff_rescue_boost,
                            aff_gap_weight=cfg.aff_gap_weight,
                            aff_crest_kernel=cfg.aff_crest_kernel,
                            aff_crest_sigma=cfg.aff_crest_sigma,
                            aff_rescue_thr=cfg.aff_rescue_thr,
                        )
                    else:
                        loss, last_ldict = compute_masked_m7_loss(
                            ms_logits, lbl, w_bce=cfg.w_bce, w_dice=cfg.w_dice, pos_weight=cfg.pos_weight
                        )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite M7 loss ({loss.item()}) at step {step}")
                (loss / float(accum_steps)).backward()
                micro_i += 1
                if micro_i >= accum_steps:
                    _commit_m7_step(last_ldict)
            epoch += 1

        # Flush any leftover accumulated tail gradients cleanly before final save
        if micro_i > 0 and step < cfg.max_steps:
            _commit_m7_step(last_ldict)

        if is_main:
            _swap_ema()
            _save_m7_safetensors(raw_model, out_dir / "latest_m7_vctomo.safetensors")
            best_guard_passed = bool(best_step > 0 and (out_dir / "best_m7_vctomo.safetensors").is_file())
            if not best_guard_passed and not val_items:
                # Synthetic/no-val unit runs only: promote final EMA explicitly.
                _save_m7_safetensors(raw_model, out_dir / "best_m7_vctomo.safetensors")
                best_guard_passed = True
            elif not best_guard_passed:
                print(
                    f"[m7-GUARD FAIL-CLOSED] Zero checkpoints passed gap4 <= {gap4_limit:.5f} "
                    f"(best_step={best_step}); refusing to promote unguarded latest_m7_vctomo.safetensors to best_m7_vctomo.safetensors.",
                    flush=True,
                )
            _swap_ema()
            wiseft_report: dict[str, Any] | None = None
            if best_guard_passed and cfg.wiseft_alphas and Path(cfg.init_m7_ckpt).is_file():
                try:
                    wiseft_report = build_and_eval_m7_wiseft_soups(
                        stock_ckpt_path=cfg.init_m7_ckpt,
                        best_ckpt_path=out_dir / "best_m7_vctomo.safetensors",
                        out_dir=out_dir,
                        alphas=cfg.wiseft_alphas,
                        val_items=val_items,
                        device=device,
                    )
                except Exception as exc:
                    print(f"[m7-wiseft WARNING] Post-train WiSE-FT soup step failed: {exc}", flush=True)
            summary = {
                "status": "early_stopped_gap4" if gap4_strikes >= int(cfg.early_stop_gap4_strikes) else "complete",
                "steps": step,
                "best_step": best_step,
                "best_guard_passed": best_guard_passed,
                "gap4_hard_limit": round(gap4_limit, 5),
                "best_contrast": best_score,
                "best_val": best_val,
                "wiseft_soup_eval": wiseft_report,
                "updated_utc": _utc_now(),
            }
            _atomic_write_json(out_dir / "status.json", summary)
            return summary
        return {"status": "complete", "steps": step}
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if log_fp is not None:
            log_fp.close()
        if is_ddp and dist.is_initialized():
            try:
                dist.barrier()
            finally:
                dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    default_pfs = Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data"))
    ap = argparse.ArgumentParser(description="DDP Gentle L2-SP Multi-Sheet SurfaceM7-vctomo Trainer")
    ap.add_argument("--py-overlay", default="")
    ap.add_argument("--pfs-root", default=str(default_pfs))
    ap.add_argument("--init-m7-ckpt", default=None)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--patch-size", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--warmup-steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--l2sp-weight", type=float, default=50.0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--w-bce", type=float, default=0.5)
    ap.add_argument("--w-dice", "--dice-weight", dest="w_dice", type=float, default=0.0)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--anchor-weight", type=float, default=2.0)
    ap.add_argument("--neg-hinge-weight", type=float, default=2.0)
    ap.add_argument("--pos-target-floor", type=float, default=0.85)
    ap.add_argument("--anchor-pref-max", type=float, default=0.35)
    ap.add_argument("--no-erode-pos", action="store_true")
    ap.add_argument("--max-gap4-abs", type=float, default=0.145)
    ap.add_argument("--max-gap4-drift", type=float, default=0.008)
    ap.add_argument("--early-stop-gap4-strikes", type=int, default=2)
    ap.add_argument("--min-stop-step", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-crops-1447", type=int, default=16)
    ap.add_argument("--wiseft-alphas", default="0.50,0.70", help="Comma-separated WiSE-FT best-weight alphas (empty to skip)")
    ap.add_argument("--aff18-targets-dir", default=None, help="Optional dir of precomputed clean_aff18 uint8 ridge/gap targets")
    ap.add_argument("--w-aff-kd", type=float, default=0.0, help="Weight for clean_aff18 3D surface KD on untraced ignore voxels")
    ap.add_argument("--aff-rescue-boost", type=float, default=3.0, help="Upweight factor on stock-M7-missed & aff18-hit rescue voxels")
    ap.add_argument("--aff-gap-weight", type=float, default=1.5, help="Upweight factor on aff18 inter-sheet gap carving")
    ap.add_argument("--aff-crest-kernel", type=int, default=5, help="Odd 3D max-pool kernel for medial-crest sharpening (default 5)")
    ap.add_argument("--aff-crest-sigma", type=float, default=0.06, help="Gaussian sigma for medial-crest sharpening (default 0.06)")
    ap.add_argument("--aff-rescue-thr", type=float, default=0.45, help="Min sharpened aff18 ridge prob for missed-sheet rescue")
    ap.add_argument("--scale-jitter-lo", type=float, default=1.0, help="Min 3D isotropic scale jitter (e.g. 0.65 for 13.3um tight wraps)")
    ap.add_argument("--scale-jitter-hi", type=float, default=1.0, help="Max 3D isotropic scale jitter (e.g. 1.35 for 7.9um wraps)")
    ap.add_argument("--p-scale-jitter", type=float, default=0.0, help="Probability of 3D isotropic scale jitter")
    ap.add_argument("--eval-soups-only", action="store_true", help="Skip training; build & evaluate WiSE-FT soups only")
    ap.add_argument("--best-ckpt", default=None, help="Optional best_m7_vctomo.safetensors path for --eval-soups-only")
    ap.add_argument("--no-deep-supervision", action="store_true")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--margin-z", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-auto-ddp", action="store_true")
    a = ap.parse_args(argv)
    if int(a.margin_z) < 256:
        raise ValueError(f"FAIL-CLOSED: --margin-z must be >= 256, got {a.margin_z}")

    alphas = tuple(float(tok.strip()) for tok in str(a.wiseft_alphas).split(",") if tok.strip())
    pfs = Path(a.pfs_root)
    init_ckpt = a.init_m7_ckpt or str(pfs / "weights/surface_m7_nnunet_fold0_best.pth")

    if a.eval_soups_only:
        best_p = Path(a.best_ckpt) if a.best_ckpt else (Path(a.out_dir) / "best_m7_vctomo.safetensors")
        val_items = _prepare_1447_surface_val_cache(
            pfs / "eval_crops", pfs / "hf_data/ink-8um-pherc1447-surfaces", a.val_crops_1447
        )
        rep = build_and_eval_m7_wiseft_soups(
            stock_ckpt_path=init_ckpt,
            best_ckpt_path=best_p,
            out_dir=a.out_dir,
            alphas=alphas or (0.50, 0.70),
            val_items=val_items,
            device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        )
        print(json.dumps(rep, indent=2), flush=True)
        return 0

    if (not a.no_auto_ddp) and ("RANK" not in os.environ) and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        n_gpu = torch.cuda.device_count()
        port = _free_ephemeral_port()
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            f"--nproc_per_node={n_gpu}", f"--master_port={port}",
            str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:]), "--no-auto-ddp",
        ]
        return subprocess.call(cmd)

    cfg = TrainM7VctomoConfig(
        init_m7_ckpt=init_ckpt,
        train_dir=a.train_dir,
        out_dir=a.out_dir,
        pfs_root=a.pfs_root,
        patch_size=a.patch_size,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        num_workers=a.num_workers,
        max_steps=a.max_steps,
        warmup_steps=a.warmup_steps,
        lr=a.lr,
        min_lr=a.min_lr,
        l2sp_weight=a.l2sp_weight,
        ema_decay=a.ema_decay,
        w_bce=a.w_bce,
        w_dice=a.w_dice,
        pos_weight=a.pos_weight,
        anchor_weight=a.anchor_weight,
        neg_hinge_weight=a.neg_hinge_weight,
        pos_target_floor=a.pos_target_floor,
        anchor_pref_max=a.anchor_pref_max,
        erode_pos=not a.no_erode_pos,
        deep_supervision=not a.no_deep_supervision,
        grad_checkpoint=not a.no_grad_checkpoint,
        max_gap4_abs=a.max_gap4_abs,
        max_gap4_drift=a.max_gap4_drift,
        early_stop_gap4_strikes=a.early_stop_gap4_strikes,
        min_stop_step=a.min_stop_step,
        val_every=a.val_every,
        val_crops_1447=a.val_crops_1447,
        wiseft_alphas=alphas,
        aff18_targets_dir=a.aff18_targets_dir,
        w_aff_kd=a.w_aff_kd,
        aff_rescue_boost=a.aff_rescue_boost,
        aff_gap_weight=a.aff_gap_weight,
        aff_crest_kernel=a.aff_crest_kernel,
        aff_crest_sigma=a.aff_crest_sigma,
        aff_rescue_thr=a.aff_rescue_thr,
        scale_jitter_lo=a.scale_jitter_lo,
        scale_jitter_hi=a.scale_jitter_hi,
        p_scale_jitter=a.p_scale_jitter,
        margin_z=a.margin_z,
        seed=a.seed,
    )
    train_m7_vctomo(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
