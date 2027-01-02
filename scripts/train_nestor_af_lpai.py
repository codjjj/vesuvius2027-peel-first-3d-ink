#!/usr/bin/env python3
"""DDP (1..8xA800) bf16 Trainer for Cross-Architecture `NestorResNet3DFPN` / `NestorHybrid7UNet` inside `AutoFocus3D`.

Designed specifically for multi-architecture domain adaptation (`20261223 116 keV vctomo` + `v3_master_legal`
+ confirmed blank/crack hard negatives) while preserving Nestor's orthogonal 3D-ResNet50 inductive bias:

  1. **Exact drop-in compatibility:** Trains `NestorResNet3DFPN` (`nestor_d` / `nestor_d1`, 282 keys) or
     `NestorHybrid7UNet` (`nestor_a`, 318 keys) via `load_any_compliant_backbone(..., strict=True)`, and
     exports clean `.safetensors` weights (`best_nestor.safetensors`) that drop straight into
     `nestor_crossarch.py` and `Peel-First v4` with ZERO code edits!
  2. **BatchNorm3d hygiene (`--freeze-bn-stats`, default True):** Keeps all 56 Kinetics/Vesuvius BatchNorm
     running mean/var stats frozen while training affine params + conv weights (prevents small-batch /
     blank-heavy drift; optional `--unfreeze-bn-stats` enables `SyncBatchNorm` under DDP).
  3. **Native smooth-label objective + blank FP crush + decoupled L2-SP:**
     - Native `[target_lo, target_hi]` (`0.25..0.75`) BCE + 0.25*SoftDice on `~is_rev` forward slabs
       (zero piecewise recalibration kink or step-0 loss shock!).
     - Top-20% hard-negative blank/crack Brier excess above `target_lo` (cuts `PHerc0800_blank` FPs).
     - Optional reversed-face blank excess (`--w-rev-blank`) to sharpen recto-vs-verso chirality.
     - Optional soft-calibrated cross-architecture MIT teacher KD (`--teacher-ckpts`, `--w-kd`).
     - Decoupled `L2-SP` elastic tether (`--l2-sp-weight 50.0`) anchoring toward pretrained weights `theta_0`.
  4. **Strict Unseen Evaluation Firewall:**
     - `PHerc0841` IS in-distribution for `Nestor` (`~0.995` at step 0!).
     - Selects `best.pt` and `best_nestor.safetensors` **STRICTLY on unseen `PHerc1447`** (`d=-3, 0, +3`
       shift mean), while logging `PHerc0841` separately as in-dist AND live `PHerc0800_blank` (`p85/p99/>0.5`)!
     - Startup fail-closed `ReservedZGuard` check on EVERY training shard (`PHerc0841/1447/0846A/0846B/0211/0306B`
       and all 13 upper-Z reserved thirds strictly forbidden!).

Example `8xA800` launch via `rc job run`:
    rc job run nestor-d-v3master-8g --pool any --gpus 8 --hours 4 \\
      --code . -- \\
      -m torch.distributed.run --nproc_per_node=8 --master_port=29611 \\
      scripts/train_nestor_af_lpai.py \\
      --init-ckpt ./vesuvius_data/ext_baselines/rectoink16/weights/nestor_d.safetensors \\
      --focus-ckpt ./vesuvius_data/runs/koine_af_s1_v2_full/latest.pt \\
      --train-dir ./vesuvius_data/shards/v2_all/train_v2_all_plus_vctomo.tar \\
      --val-dir ./vesuvius_data/shards/v1_hf/val_v1.tar \\
      --out-dir ./vesuvius_data/runs/nestor_d_af_vctomo
  - **Wave-18 note:** Always pass `--read-depth-shift 0.5` on Wave-18 launches to match production `PeelFirst`
    (`v9_champ`), eliminating the historical `+1.0 vx` depth drag!
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from dataclasses import asdict, dataclass
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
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
from torch.utils.data import DataLoader

from vesuvius3d.eval.datasets import load_umbilicus
from vesuvius3d.pipeline.roster_builder import (
    assert_compliant_checkpoint_path,
    load_autofocus3d_checkpoint,
)
from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu
from vesuvius3d.readers.koine_planar import (
    build_dual_mad_raw200_tensor,
    fast_mad,
    recalibrate_label_smoothed_prob,
)
from vesuvius3d.readers.convnext_slab_ink import (
    DEFAULT_CONVNEXT_MODEL_NAME,
    ConvNeXtSlabInkModel,
)
from vesuvius3d.readers.nestor_crossarch import (
    NestorResNet3DFPN,
    PaddedLocal3DStem2DUNet,
    load_any_compliant_backbone,
)
from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D
from vesuvius3d.reserved_guard import (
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
    SlabShardDataset,
    TarShardRef,
    _resample_depth_linear,
    discover_shards,
    index_tar_shards,
    load_shard,
)
from vesuvius3d.train.train_localized_v5 import (
    ModelEMA,
    _atomic_write_json,
    _compute_fpr_at_recall,
    _cosine_lr,
    _fsync_log,
    _init_distributed,
    _roc_auc_and_ap_np,
    _utc_now,
)

# Benchmarked five-level full-3D slim ParankeResUNet3D (`compact_w32_decoder2`:
# 31.47M params, 0.631 s / 64 sheets compiled bf16 on A800 — 3.7x faster than 223M teacher).
PARANKE_SLIM_WIDTHS: tuple[int, ...] = (32, 64, 128, 256, 384)
PARANKE_SLIM_COUNTS: tuple[int, ...] = (1, 1, 2, 2, 3)
PARANKE_SLIM_DECODER_COUNTS: tuple[int, ...] = (2, 2, 1, 1)

HELDOUT_SCROLLS = frozenset({"PHerc0841", "PHerc1447", "PHerc0846A", "PHerc0846B", "PHerc0211", "PHerc0306B"})

# Additional banned checkpoints (permanently banned reserved-overlap surface models) blocked fail-closed
# on top of `roster_builder.assert_compliant_checkpoint_path`.
EXTRA_BANNED_CKPT_MARKERS: tuple[str, ...] = (
    "vesuvius-surface-model-v2",
    "vesuvius_surface_model_v2",
    "surface-model-v2",
    "surface_model_v2",
    "dinovol_v3_9.6um",
    "dinovol-v3-9.6um",
    "dinovol_v3",
    "dinovol-v3",
    "vesuvius-hard-negatives",
    "vesuvius_hard_negatives",
)


def assert_train_ckpt_compliant(path: str | Path, *, role: str = "checkpoint") -> Path:
    """Fail-closed provenance check allowing clean Paranke ink teachers while blocking banned checkpoints."""
    p = assert_compliant_checkpoint_path(path, role=role)
    low = str(p).lower()
    for bad in EXTRA_BANNED_CKPT_MARKERS:
        if bad in low:
            raise ValueError(
                f"Forbidden/non-compliant weight marker {bad!r} detected in {role} path: {p}"
            )
    return p


@dataclass(frozen=True)
class KDTeacherSpec:
    """Loaded frozen teacher with explicit modality (`fast_mad` / `raw_ct200` / `dual_mad_raw200`), depth, and `ls`."""

    model: nn.Module
    weight: float
    input_norm: str
    input_depth: int
    label_smoothing: float
    arch: str
    name: str
    floor: float | None = None


def infer_default_teacher_ls(ckpt_path: str | Path, meta: Mapping[str, Any]) -> float:
    """Infer default teacher label smoothing: `0.45` for softloss (`targets=[0.25,0.75]`+Dice), `0.0` other paranke/vit, `0.5` others."""
    arch = str(meta.get("arch", "")).lower()
    fname = Path(ckpt_path).name.lower()
    if "softloss" in fname:
        return 0.45
    if arch.startswith("paranke_") or arch.startswith("dinovol"):
        return 0.0
    if arch.startswith("convnext") and "target_lo" in meta:
        return 2.0 * float(meta["target_lo"])
    return 0.5


def select_teacher_input(foc17: torch.Tensor, teacher: KDTeacherSpec) -> torch.Tensor:
    """Slice AutoFocus3D-refocused `(B, C, 17, H, W)` tensor to match teacher's `input_norm` and `input_depth`."""
    if teacher.input_norm == "raw_ct200":
        if foc17.shape[1] < 2:
            raise ValueError(
                f"Teacher {teacher.name!r} requires input_norm='raw_ct200', but focused_17 has C={foc17.shape[1]} < 2"
            )
        t_in = foc17[:, 1:2]
        if int(teacher.input_depth) == 16:
            t_in = t_in[:, :, :16]
        return t_in.contiguous()
    if teacher.input_norm == "dual_mad_raw200":
        if foc17.shape[1] < 2:
            raise ValueError(
                f"Teacher {teacher.name!r} requires input_norm='dual_mad_raw200', but focused_17 has C={foc17.shape[1]} < 2"
            )
        t_in = foc17[:, 0:2]
        if int(teacher.input_depth) == 16:
            t_in = t_in[:, :, :16]
        return t_in.contiguous()
    return foc17[:, 0:1].contiguous()


def load_kd_teachers(
    teacher_ckpts_csv: str | None,
    *,
    teacher_weights_csv: str = "0.40,0.30,0.30",
    teacher_ls_csv: str | None = None,
    teacher_floors_csv: str | None = None,
    device: str | torch.device = "cpu",
) -> list[KDTeacherSpec]:
    """Load compliance-verified frozen KD teachers (`fast_mad`, `raw_ct200` 16/17-sl, or `dual_mad_raw200`)."""
    if not teacher_ckpts_csv:
        return []
    t_paths = [Path(s.strip()) for s in str(teacher_ckpts_csv).split(",") if s.strip()]
    if not t_paths:
        return []
    t_wts = [float(s.strip()) for s in str(teacher_weights_csv).split(",") if s.strip()]
    if len(t_wts) != len(t_paths):
        t_wts = [1.0 / len(t_paths)] * len(t_paths)
    for w in t_wts:
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"teacher_weights entries must be finite and >= 0.0, got {w!r} in {teacher_weights_csv!r}")
    ws = sum(t_wts)
    if not math.isfinite(ws) or ws <= 0.0:
        raise ValueError(f"teacher_weights must sum to finite > 0, got {teacher_weights_csv!r}")
    t_wts = [w / ws for w in t_wts]

    t_ls_list: list[float | None]
    if teacher_ls_csv is not None and str(teacher_ls_csv).strip():
        parsed_ls = [float(s.strip()) for s in str(teacher_ls_csv).split(",") if s.strip()]
        if len(parsed_ls) == 1 and len(t_paths) > 1:
            parsed_ls = parsed_ls * len(t_paths)
        if len(parsed_ls) != len(t_paths):
            raise ValueError(
                f"--teacher-ls count ({len(parsed_ls)}) must match --teacher-ckpts count ({len(t_paths)})"
            )
        for v in parsed_ls:
            if not math.isfinite(v) or v < 0.0 or v >= 1.0:
                raise ValueError(f"--teacher-ls values must be finite in [0.0, 1.0), got {v!r}")
        t_ls_list = list(parsed_ls)
    else:
        t_ls_list = [None] * len(t_paths)

    t_flrs: list[float | None]
    if teacher_floors_csv is not None and str(teacher_floors_csv).strip():
        parsed_flrs = [float(s.strip()) for s in str(teacher_floors_csv).split(",") if s.strip()]
        if len(parsed_flrs) == 1 and len(t_paths) > 1:
            parsed_flrs = parsed_flrs * len(t_paths)
        if len(parsed_flrs) != len(t_paths):
            raise ValueError(
                f"--teacher-floors count ({len(parsed_flrs)}) must match --teacher-ckpts count ({len(t_paths)})"
            )
        for v in parsed_flrs:
            if not math.isfinite(v):
                raise ValueError(f"--teacher-floors values must be finite, got {v!r}")
        t_flrs = list(parsed_flrs)
    else:
        t_flrs = [None] * len(t_paths)

    teachers: list[KDTeacherSpec] = []
    for idx_t, (tp_ck, wt, ls_ov, flr) in enumerate(zip(t_paths, t_wts, t_ls_list, t_flrs)):
        assert_train_ckpt_compliant(tp_ck, role=f"teacher_ckpt[{idx_t}]")
        tm, tmeta = load_any_compliant_backbone(tp_ck, device=device, strict=True)
        tm.eval()
        for p in tm.parameters():
            p.requires_grad_(False)
        t_arch = str(tmeta.get("arch", "koine_6stage_unet"))
        t_norm = str(tmeta.get("input_norm", "raw_ct200" if t_arch.startswith("paranke_") else "fast_mad"))
        t_depth = int(tmeta.get("input_depth", 16 if t_arch.startswith("paranke_") else 17))
        t_ls = float(ls_ov) if ls_ov is not None else infer_default_teacher_ls(tp_ck, tmeta)
        teachers.append(
            KDTeacherSpec(
                model=tm,
                weight=float(wt),
                input_norm=t_norm,
                input_depth=t_depth,
                label_smoothing=t_ls,
                arch=t_arch,
                name=tp_ck.stem,
                floor=flr,
            )
        )
    return teachers


def calibrate_student_logit_c1(
    raw_l: torch.Tensor,
    target_lo: float,
    target_hi: float,
    *,
    eps: float = 1.0e-4,
    tail_slope: float = 20.0,
) -> torch.Tensor:
    """Invert student `[target_lo, target_hi]` label smoothing to unsmoothed logit space with smooth tails.

    - Exact inverse `logit((sigmoid(raw_l) - target_lo) / span)` everywhere inside `u in [eps, 1 - eps]`
      (covering `z in [-9.21, +9.21]` at `eps=1e-4`), guaranteeing ZERO stationary-point bias!
    - Continuous, strictly increasing linear tails outside `[eps, 1 - eps]` so student outputs at or
      beyond `target_lo` / `target_hi` never suffer dead gradients or `exp` overflow.
    """
    span = max(float(target_hi) - float(target_lo), 1.0e-4)
    if float(target_lo) <= 1.0e-7 and float(target_hi) >= 1.0 - 1.0e-7:
        return raw_l.float()
    p_s = torch.sigmoid(raw_l.float())
    u = (p_s - float(target_lo)) / span
    u_c = u.clamp(float(eps), 1.0 - float(eps))
    z_c = torch.logit(u_c)
    z_lo = math.log(float(eps) / (1.0 - float(eps)))
    z_hi = -z_lo
    slope = float(tail_slope)
    return torch.where(
        u < float(eps),
        z_lo + slope * (u - float(eps)),
        torch.where(u > 1.0 - float(eps), z_hi + slope * (u - (1.0 - float(eps))), z_c),
    )


class _MatchedTempStudentKL(torch.autograd.Function):
    """Exact matched-temperature Hinton KL for label-smoothed student logits with bounded Jacobian.

    Forward returns nonnegative `span * T^2 * KL(p_t_T || sigmoid(z_s / T))`, where `z_s` is the
    unsmoothed calibrated student logit `calibrate_student_logit_c1(raw_l, target_lo, target_hi)`.
    Backward returns `span * T * (sigmoid(z_s / T) - p_t_T)` w.r.t. `raw_l`, dividing out the
    singular positive Jacobian `dz_s / d(raw_l) ~ 1/u` near `target_lo`/`target_hi` so:
      1. Stationary point is EXACTLY `sigmoid(raw_l) == target_lo + span * sigmoid(z_t)` (zero bg lift!).
      2. At `T = 1.0` inside `(target_lo, target_hi)`, gradient is bit-identical to `prob_bce` (`p_s - y_t`).
      3. At `T > 1.0` (e.g. `2.5`), faint-ink gradient is boosted ~`5-7x` while staying bounded in `[-span*T, +span*T]`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        raw_l: torch.Tensor,
        p_t_T: torch.Tensor,
        target_lo: float,
        target_hi: float,
        temp: float,
    ) -> torch.Tensor:
        span = max(float(target_hi) - float(target_lo), 1.0e-4)
        t_val = float(temp)
        z_s = calibrate_student_logit_c1(raw_l, target_lo, target_hi, eps=1.0e-4)
        logits_T = z_s / t_val
        p_t_c = p_t_T.float().clamp(1.0e-6, 1.0 - 1.0e-6)
        bce = F.binary_cross_entropy_with_logits(logits_T, p_t_c, reduction="none")
        ent = -(p_t_c * torch.log(p_t_c) + (1.0 - p_t_c) * torch.log(1.0 - p_t_c))
        kl = (bce - ent).clamp_min(0.0)
        p_s_T = torch.sigmoid(logits_T)
        ctx.save_for_backward(p_s_T, p_t_c)
        ctx.scale = span * t_val
        ctx.raw_dtype = raw_l.dtype
        return (span * t_val * t_val) * kl

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        p_s_T, p_t_c = ctx.saved_tensors
        grad_raw = (grad_out.float() * (ctx.scale * (p_s_T - p_t_c))).to(dtype=ctx.raw_dtype)
        return grad_raw, None, None, None, None


def compute_multi_norm_kd_loss(
    raw_l: torch.Tensor,
    focused_17: torch.Tensor,
    teachers: Sequence[KDTeacherSpec],
    *,
    valid_fwd_mask: torch.Tensor,
    is_blank_tile: torch.Tensor,
    target_lo: float,
    target_hi: float,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    teacher_temp: float = 1.0,
    teacher_fusion: str = "arith",
    kd_mode: str = "prob_bce",
    return_teacher_prob: bool = False,
    ct_valid_mask: torch.Tensor | None = None,
    min_gn_teacher_cov: float = 0.80,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Compute multi-norm teacher KD strictly on forward non-blank ink tiles (`~is_blank_tile & ~is_rev & valid`).

    Explicitly skips blank tiles and reversed-verso tiles (strictly `0.0` KD loss) so teachers can
    NEVER override blank-papyrus negatives (`w18_legal_blank_vctomo.tar`) or chirality suppression!
    Modes (`--kd-mode`):
      - `"prob_bce"` (default, 100% v10 backward-compatible): maps calibrated teacher prob into
        `[target_lo, target_hi]` and computes `BCE(raw_l, y_kd)` (safe at `teacher_temp=1.0`).
      - `"matched_temp"` (recommended for T > 1.0): proper Hinton matched-temperature KD (`T = teacher_temp`)
        comparing calibrated unsmoothed student logit `z_s / T` against teacher logit `z_t / T`, eliminating
        one-sided background probability lift on negative pixels while boosting faint-ink gradients!
    `teacher_fusion="arith"` (default) prevents a `softloss` floor pixel (`1e-4`) from vetoing
    `cpt_ema`'s faint-ink signal; `"geom"` preserves legacy geometric-mean fusion.
    """
    if not teachers:
        z0 = raw_l.sum() * 0.0
        return (z0, None) if return_teacher_prob else z0
    t_temp = float(teacher_temp)
    if not math.isfinite(t_temp) or t_temp <= 0.0:
        raise ValueError(f"teacher_temp must be finite and > 0.0, got {teacher_temp!r}")
    if teacher_fusion not in ("arith", "geom"):
        raise ValueError(f"teacher_fusion must be 'arith' or 'geom', got {teacher_fusion!r}")
    if kd_mode not in ("prob_bce", "matched_temp"):
        raise ValueError(f"kd_mode must be 'prob_bce' or 'matched_temp', got {kd_mode!r}")
    kd_mask = valid_fwd_mask.bool() & (~is_blank_tile.bool().view(-1, 1, 1, 1))
    if not bool(kd_mask.any().item()):
        z0 = raw_l.sum() * 0.0
        return (z0, None) if return_teacher_prob else z0

    active_rows = kd_mask.flatten(1).any(dim=1)
    foc17_act = focused_17[active_rows].detach()
    m_act = kd_mask[active_rows]
    span_t = max(float(target_hi) - float(target_lo), 1.0e-4)
    row_cov_act = (
        ct_valid_mask[active_rows].float().flatten(1).mean(dim=1)
        if ct_valid_mask is not None
        else None
    )

    if kd_mode == "matched_temp":
        with torch.inference_mode():
            n_act = int(foc17_act.shape[0])
            h_act, w_act = int(foc17_act.shape[-2]), int(foc17_act.shape[-1])
            acc_t = torch.zeros((n_act, 1, h_act, w_act), device=device, dtype=torch.float32)
            w_sum_t = torch.zeros((n_act, 1, 1, 1), device=device, dtype=torch.float32)
            acc_p1 = torch.zeros((n_act, 1, h_act, w_act), device=device, dtype=torch.float32) if return_teacher_prob else None
            for t in teachers:
                if row_cov_act is not None and int(t.input_depth) == 16 and float(min_gn_teacher_cov) > 0.0:
                    use_t = row_cov_act >= float(min_gn_teacher_cov)
                else:
                    use_t = torch.ones((n_act,), device=device, dtype=torch.bool)
                if not bool(use_t.any().item()):
                    continue
                t_in = select_teacher_input(foc17_act[use_t], t)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    t_logits = t.model(t_in).float()
                if t.floor is not None:
                    tp = torch.sigmoid(t_logits)
                    p_cal = (F.softplus(tp - float(t.floor), beta=32.0) / max(0.80 - float(t.floor), 1.0e-4)).clamp(
                        1.0e-4, 1.0 - 1.0e-4
                    )
                    t_z = torch.logit(p_cal)
                elif float(t.label_smoothing) <= 0.0:
                    t_z = t_logits.clamp(-12.0, 12.0)
                else:
                    tp = torch.sigmoid(t_logits)
                    p_cal = recalibrate_label_smoothed_prob(tp, label_smoothing=t.label_smoothing, eps=1.0e-4)
                    t_z = torch.logit(p_cal)
                p_t_T_k = torch.sigmoid(t_z / t_temp).clamp(1.0e-5, 1.0 - 1.0e-5)
                wt = float(t.weight)
                if teacher_fusion == "geom":
                    acc_t[use_t] += wt * torch.log(p_t_T_k)
                else:
                    acc_t[use_t] += wt * p_t_T_k
                w_sum_t[use_t] += wt
                if acc_p1 is not None:
                    acc_p1[use_t] += wt * torch.sigmoid(t_z).clamp(0.0, 1.0)
            has_t = (w_sum_t > 1.0e-6).expand_as(m_act)
            m_act_eff_inf = m_act & has_t
            if not bool(m_act_eff_inf.any().item()):
                z0 = raw_l.sum() * 0.0
                return (z0, None) if return_teacher_prob else z0
            w_den = w_sum_t.clamp_min(1.0e-6)
            p_t_T_inf = (torch.exp(acc_t / w_den) if teacher_fusion == "geom" else (acc_t / w_den)).clamp(1.0e-5, 1.0 - 1.0e-5)
            p_full_inf: torch.Tensor | None = None
            if return_teacher_prob and acc_p1 is not None:
                p_full_inf = torch.ones_like(raw_l, dtype=torch.float32)
                p_full_inf[active_rows] = torch.where(has_t, (acc_p1 / w_den).clamp(0.0, 1.0), torch.ones_like(acc_p1))

        m_act_eff = m_act_eff_inf.clone()
        p_t_T = p_t_T_inf.clone().float()
        kl_vals = _MatchedTempStudentKL.apply(
            raw_l[active_rows][m_act_eff].float(),
            p_t_T[m_act_eff],
            float(target_lo),
            float(target_hi),
            t_temp,
        )
        loss_val = kl_vals.mean()
        if return_teacher_prob:
            return loss_val, (p_full_inf.clone().float() if p_full_inf is not None else None)
        return loss_val

    with torch.inference_mode():
        acc: torch.Tensor | None = None
        for t in teachers:
            t_in = select_teacher_input(foc17_act, t)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_logits = t.model(t_in).float()
            if t.floor is not None:
                tp = torch.sigmoid(t_logits)
                p_cal = (F.softplus(tp - float(t.floor), beta=32.0) / max(0.80 - float(t.floor), 1.0e-4)).clamp(
                    1.0e-4, 1.0 - 1.0e-4
                )
            elif float(t.label_smoothing) <= 0.0:
                p_cal = torch.sigmoid(t_logits / t_temp).clamp(1.0e-4, 1.0 - 1.0e-4)
            else:
                tp = torch.sigmoid(t_logits)
                p_cal = recalibrate_label_smoothed_prob(tp, label_smoothing=t.label_smoothing, eps=1.0e-4)
            if teacher_fusion == "geom":
                term = float(t.weight) * torch.log(p_cal.clamp(1.0e-4, 1.0 - 1.0e-4))
            else:
                term = float(t.weight) * p_cal
            acc = term if acc is None else (acc + term)
        assert acc is not None
        p_t_cal = (torch.exp(acc) if teacher_fusion == "geom" else acc).clamp(0.0, 1.0)
        y_kd_inf = float(target_lo) + span_t * p_t_cal
        p_full_inf2: torch.Tensor | None = None
        if return_teacher_prob:
            p_full_inf2 = torch.ones_like(raw_l, dtype=torch.float32)
            p_full_inf2[active_rows] = p_t_cal

    # Clone outside inference_mode directly in float32 so autograd never sees an inference tensor!
    y_kd = y_kd_inf.clone().float()
    loss_val2 = F.binary_cross_entropy_with_logits(raw_l[active_rows][m_act].float(), y_kd[m_act])
    if return_teacher_prob:
        return loss_val2, (p_full_inf2.clone().float() if p_full_inf2 is not None else None)
    return loss_val2


def build_pu_safe_supervision_masks(
    *,
    m_v: torch.Tensor,
    y_f: torch.Tensor,
    ct_valid: torch.Tensor,
    fwd_mask: torch.Tensor,
    is_blank_tile: torch.Tensor,
    p_teacher_cal: torch.Tensor | None,
    pu_bg_thresh: float = 0.05,
    min_pu_bg_px: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build balanced BCE and dense-only SoftDice supervision masks when mixing dense and PU ink-only tiles.

    On standard dense/blank tiles (which already contain labeled `CLASS_BG` pixels), behavior is
    identical to vanilla supervision (`m_bce == m_v`, `m_dice == m_v`).
    On positive-unlabeled ink-only tiles (`bg_px == 0` -> 100% of `m_v` is `CLASS_INK`):
      1. SoftDice is strictly disabled (`m_dice = False`) because SoftDice with zero background pixels
         is degenerate (`y == 1` everywhere -> rewards predicting 1.0 everywhere).
      2. Positive `CLASS_INK` BCE is ONLY enabled when balanced on the exact same tile by >= `min_pu_bg_px`
         confident non-ink papyrus pixels (`ct_valid & fwd_mask & ~m_v & (p_teacher_cal < pu_bg_thresh)`),
         leaving ambiguous stroke-boundary pixels (`p_teacher_cal >= pu_bg_thresh`) excluded from BCE so
         faint missed strokes are never falsely pushed to zero while eliminating positive-only prior drift.
    """
    m_v_b = m_v.bool()
    has_bg_b = (m_v_b & (y_f < 0.5)).flatten(1).any(dim=1).view(-1, 1, 1, 1)
    has_any_v_b = m_v_b.flatten(1).any(dim=1).view(-1, 1, 1, 1)
    blank_b = is_blank_tile.bool().view(-1, 1, 1, 1)
    is_pu_b = (~blank_b) & (~has_bg_b) & has_any_v_b

    # Dense + blank tiles keep exact original masks; SoftDice runs strictly on dense tiles with real bg labels!
    m_bce_dense = m_v_b & (~is_pu_b)
    m_dice = m_v_b & has_bg_b

    if p_teacher_cal is None or (not bool(is_pu_b.any().item())):
        return m_bce_dense, y_f, m_dice

    pu_conf_bg = (
        is_pu_b
        & ct_valid.bool().view_as(m_v_b)
        & fwd_mask.bool()
        & (~m_v_b)
        & (p_teacher_cal.view_as(m_v_b) < float(pu_bg_thresh))
    )
    pu_has_neg_b = (pu_conf_bg.flatten(1).sum(dim=1) >= int(min_pu_bg_px)).view(-1, 1, 1, 1)
    m_pu_pos = m_v_b & is_pu_b & pu_has_neg_b
    m_pu_neg = pu_conf_bg & pu_has_neg_b
    m_bce = m_bce_dense | m_pu_pos | m_pu_neg
    y_bce = torch.where(m_pu_neg, torch.zeros_like(y_f), y_f)
    return m_bce, y_bce, m_dice


@dataclass
class TrainNestorAFConfig:
    init_ckpt: str | None
    focus_ckpt: str
    train_dir: str  # comma-separated directories and/or .tar archives
    val_dir: str    # directory or .tar archive
    out_dir: str
    rc_out_dir: str | None = None
    blank_crop_dir: str | None = str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "eval_crops/pherc0800_blank")
    eval_cache_dir: str | None = str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "eval_crops")
    max_blank_slabs: int = 32
    tile_size: int = 256
    balance_alpha: float = 0.0
    collapse_fragments: bool = False
    batch_size: int = 4
    grad_accum: int = 1
    num_workers: int = 4
    max_steps: int = 600
    fail_fast_step: int = 0
    fail_fast_min_auc: float = 0.0
    warmup_steps: int = 60
    lr: float = 1.5e-4
    min_lr: float = 1e-5
    focus_lr_mult: float = 0.0  # 0.0 = freeze AutoFocus3D (default, preserves champion s3000 dz/pol!)
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.992
    l2_sp_weight: float = 50.0
    freeze_bn_stats: bool = True
    read_depth_shift: float = 1.0
    max_read_dz: float = 2.5
    target_lo: float = 0.25
    target_hi: float = 0.75
    max_d_off_jitter: float = 3.5
    scale_lo: float = 1.0
    scale_hi: float = 1.0
    p_scale_aug: float = 0.0
    p_m7_warp: float = 0.0
    m7_warp_amp: float = 0.0
    p_edge_dropout: float = 0.0
    peel_void_mode: bool = False
    p_af_bypass: float = 0.0
    bypass_af_all: bool = False
    w_crack_rim_neg: float = 0.0
    p_reverse_polarity: float = 0.25
    p_vctomo_aug: float = 0.45
    p_fresnel_psf_aug: float = 0.30
    p_crack_aug: float = 0.0
    p_intensity_aug: float = 0.50
    p_energy_aug: float = 0.0
    energy_contrast_lo: float = 0.78
    energy_contrast_hi: float = 1.15
    energy_shift_max: float = 12.0
    energy_mad_noise_max: float = 0.08
    min_gn_teacher_cov: float = 0.80
    w_bce_dice: float = 1.0
    w_dice: float = 0.25
    w_hard_neg: float = 1.5
    w_rev_blank: float = 0.40
    blank_neg_weight: float = 0.0
    dual_blank_neg_weight: float = 0.0
    require_dual_channel_update: bool = True
    max_blank_p99: float = 0.0
    w_chiral_margin: float = 0.0
    chiral_margin_m: float = 1.5
    hard_neg_air_only: bool = False
    smooth_dice: bool = False
    dual_channel_raw200: bool = False
    pure_raw200: bool = False
    inpaint_1ch_invalid: bool = False
    ch0_dropout: float = 0.0
    ch1_dropout: float = 0.0
    l2_sp_exempt_new_ch: bool = True
    ch1_lr_mult: float = 1.0
    ch1_warmup_steps: int = 0
    ch1_warmup_backbone_mult: float = 0.0
    ch1_scale: float = 1.0
    grad_checkpoint: bool = False
    mutually_exclusive_phys_aug: bool = False
    exclude_shard_patterns: tuple[str, ...] = ()
    val_exclude_patterns: tuple[str, ...] = ()
    kfold_allow_scrolls: tuple[str, ...] = ()
    reserved_margin_z: int = 0
    teacher_ckpts: str | None = None
    teacher_weights: str = "0.40,0.30,0.30"
    teacher_ls: str | None = None  # optional comma-separated per-teacher label smoothing (auto: 0.45 softloss, 0.0 other paranke, 0.5 others)
    teacher_temp: float = 1.0      # logit temperature applied to ls=0.0 teachers (or both sides in kd_mode='matched_temp')
    teacher_fusion: str = "arith"  # "arith" (default: no floor veto!) or "geom" (legacy geometric mean)
    kd_mode: str = "prob_bce"          # "prob_bce" (v10 default) or "matched_temp" (Hinton matched-T KL, zero bg lift!)
    kd_on_ignore: bool = False         # Opt-in: allow forward non-blank teacher KD on valid CT CLASS_IGNORE pixels (Stage-2 ink-only PU shards)
    pu_safe_loss: bool = False         # Opt-in: prevent positive-only BCE/Dice prior collapse on bg_px==0 PU shards using confident teacher-bg negatives & dense-only Dice
    pu_bg_thresh: float = 0.05         # Calibrated T=1.0 multi-teacher threshold for confident non-ink background pixels on PU shards
    teacher_floors: str | None = None  # optional legacy comma-separated softplus floors
    w_kd: float = 0.35
    log_every: int = 20
    val_every: int = 100
    save_every: int = 100
    save_step0_best: bool = True       # Set False (--no-save-step0-best) so noisy-blank step0 never shadows trained checkpoints
    export_final_safetensors: bool = False  # Set True (--export-final-safetensors) to also export final_nestor.safetensors at max_steps
    amp_dtype: str = "bf16"
    seed: int = 42
    resume: str | None = None
    min_valid_px: int = 256
    nvme_stage_root: str = os.path.join(os.environ.get("TMPDIR", "/tmp"), "vesuvius_nestor_stage")
    paranke_slim: bool = False
    paranke_widths: tuple[int, ...] | None = None
    paranke_counts: tuple[int, ...] | None = None
    paranke_decoder_counts: tuple[int, ...] | None = None
    paranke_norm_type: str = "group"
    paranke_masked_gn: bool = False
    convnext_pretrained: str | None = None
    convnext_model_name: str = DEFAULT_CONVNEXT_MODEL_NAME
    convnext_drop_path: float = 0.15
    convnext_encoder_lr_mult: float = 0.30
    convnext_fallback_tiny: bool = False


def resolve_shard_sources(
    spec: str,
    stage_root: Path,
    *,
    is_ddp: bool,
    local_rank: int,
) -> list[Path | TarShardRef]:
    """Resolve comma-separated shard dirs and/or `.tar` archives with ZERO local-disk extraction for `.tar`!"""
    items = [s.strip() for s in spec.split(",") if s.strip()]
    if not items:
        raise ValueError("Empty shard source specification")
    resolved_dirs: list[Path] = []
    tar_refs: list[TarShardRef] = []
    for raw in items:
        p = Path(raw)
        if p.is_dir():
            resolved_dirs.append(p)
        elif p.is_file() and p.suffix.lower() == ".tar":
            # Direct random-access pread from uncompressed .tar (0.0 GB local NVMe used!)
            tar_refs.extend(index_tar_shards(p))
        elif p.is_file() and (p.suffix in (".tgz",) or p.name.endswith(".tar.gz")):
            tag = hashlib.sha1(f"{p.resolve()}::{p.stat().st_size}::{int(p.stat().st_mtime)}".encode()).hexdigest()[:12]
            dst = stage_root / f"{p.stem}_{tag}"
            done_flag = dst / ".extracted_ok"
            if local_rank == 0 and not done_flag.is_file():
                dst.mkdir(parents=True, exist_ok=True)
                with tarfile.open(str(p), "r:*") as tf:
                    try:
                        tf.extractall(dst, filter="data")
                    except TypeError:
                        tf.extractall(dst)
                done_flag.write_text("ok\n", encoding="utf-8")
            resolved_dirs.append(dst)
        else:
            raise FileNotFoundError(f"Shard source does not exist: {p}")
    if is_ddp:
        dist.barrier()
    all_shards: list[Path | TarShardRef] = list(tar_refs)
    for d in resolved_dirs:
        all_shards.extend(discover_shards(d))
    # Deduplicate preserving deterministic order
    seen: set[str] = set()
    uniq: list[Path | TarShardRef] = []
    for s in sorted(all_shards, key=lambda x: str(x)):
        ks = str(s)
        if ks not in seen:
            seen.add(ks)
            uniq.append(s)
    if not uniq:
        raise RuntimeError(f"No .npz shards discovered in {spec!r}")
    return uniq


def filter_shard_sources(
    shards: Sequence[Path | TarShardRef],
    exclude_patterns: Sequence[str] = (),
) -> tuple[list[Path | TarShardRef], int]:
    """Deterministically exclude shards matching any substring or fnmatch glob in `exclude_patterns`."""
    pats = [p.strip() for p in exclude_patterns if p and p.strip()]
    if not pats:
        return list(shards), 0
    kept: list[Path | TarShardRef] = []
    n_excl = 0
    for s in shards:
        s_full = str(s)
        s_name = s.name
        matched = False
        for pat in pats:
            if any(ch in pat for ch in "*?["):
                if fnmatch.fnmatch(s_full, pat) or fnmatch.fnmatch(s_name, pat):
                    matched = True
                    break
            else:
                if pat in s_full or pat in s_name:
                    matched = True
                    break
        if matched:
            n_excl += 1
        else:
            kept.append(s)
    if not kept:
        raise RuntimeError(
            f"All {len(shards)} shards were excluded by exclude_shard_patterns={pats!r}"
        )
    return kept, n_excl


class DualChannelSlabShardDataset(SlabShardDataset):
    """Extends `SlabShardDataset` with `[fast_mad, raw_ct200]` dual-channel CT, air/blank flags & non-stacking augs.

    Computes Channel 0 (`fast_mad`) and Channel 1 (`ct_nat.clamp(0, 200) / 255.0`) from the EXACT same
    spatially/axially/physically augmented `ct_nat` slab BEFORE `fast_mad` destroys absolute attenuation.
    """

    def __init__(
        self,
        shard_paths: Sequence[str | Path | TarShardRef],
        *,
        dual_channel_raw200: bool = False,
        pure_raw200: bool = False,
        include_raw_ct200: bool = False,
        inpaint_1ch_invalid: bool = False,
        mutually_exclusive_phys_aug: bool = False,
        scale_range: tuple[float, float] = (1.0, 1.0),
        p_scale_aug: float = 0.0,
        p_m7_warp: float = 0.0,
        m7_warp_amp: float = 0.0,
        p_edge_dropout: float = 0.0,
        peel_void_mode: bool = False,
        **kwargs: Any,
    ) -> None:
        if dual_channel_raw200 and pure_raw200:
            raise ValueError("dual_channel_raw200 and pure_raw200 are mutually exclusive")
        kwargs["in_ch"] = 1
        super().__init__(shard_paths, **kwargs)
        self.dual_channel_raw200 = bool(dual_channel_raw200)
        self.pure_raw200 = bool(pure_raw200)
        self.include_raw_ct200 = bool(include_raw_ct200)
        self.inpaint_1ch_invalid = bool(inpaint_1ch_invalid)
        self.mutually_exclusive_phys_aug = bool(mutually_exclusive_phys_aug)
        self.scale_lo = float(scale_range[0])
        self.scale_hi = float(scale_range[1])
        self.p_scale_aug = float(p_scale_aug)
        self.p_m7_warp = float(p_m7_warp)
        self.m7_warp_amp = float(m7_warp_amp)
        self.p_edge_dropout = float(p_edge_dropout)
        self.peel_void_mode = bool(peel_void_mode)
        if not (0.5 <= self.scale_lo <= self.scale_hi <= 2.0):
            raise ValueError(f"scale_range must satisfy 0.5 <= lo <= hi <= 2.0, got {scale_range!r}")
        if not (0.0 <= self.p_scale_aug <= 1.0):
            raise ValueError(f"p_scale_aug must be in [0, 1], got {p_scale_aug!r}")
        if not (0.0 <= self.p_m7_warp <= 1.0):
            raise ValueError(f"p_m7_warp must be in [0, 1], got {p_m7_warp!r}")
        if self.m7_warp_amp < 0.0 or not math.isfinite(self.m7_warp_amp):
            raise ValueError(f"m7_warp_amp must be finite and >= 0, got {m7_warp_amp!r}")
        if (self.p_m7_warp > 0.0) != (self.m7_warp_amp > 0.0):
            raise ValueError(
                f"p_m7_warp and m7_warp_amp must either both be 0.0 or both be > 0.0, "
                f"got p_m7_warp={self.p_m7_warp!r}, m7_warp_amp={self.m7_warp_amp!r}"
            )
        if not (0.0 <= self.p_edge_dropout <= 1.0):
            raise ValueError(f"p_edge_dropout must be in [0, 1], got {p_edge_dropout!r}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        shard_path, sample_idx = self._entries[index]
        shard = load_shard(shard_path, sample_idx=sample_idx)
        if self.train:
            w_info = torch.utils.data.get_worker_info()
            worker_id = int(w_info.id) if w_info is not None else 0
            self._call_counter += 1
            rng = np.random.default_rng(
                np.random.SeedSequence([self._base_seed, worker_id, self._epoch, int(index), self._call_counter])
            )
        else:
            rng = np.random.default_rng(self._base_seed + int(index))

        ct_nat = torch.from_numpy(shard.ct_nat.astype(np.float32))
        ink_mask = torch.from_numpy(shard.ink_mask.astype(np.int64))

        k_in, h, w = ct_nat.shape

        # Optional isotropic 3D physical-scale jitter (e.g. [0.88, 1.12] bridging 8.640um <-> 9.362um!)
        # Strictly bypassed at p_scale_aug == 0.0 -> bit-exact legacy invariance!
        t = self.tile_size
        eff_scale_s = 1.0
        did_scale_crop = False
        if self.train and self.p_scale_aug > 0.0 and self.scale_hi > self.scale_lo and rng.random() < self.p_scale_aug:
            nz_pre = torch.nonzero((ct_nat > 0.0).any(dim=(1, 2)), as_tuple=False).flatten()
            z_lo_pre = int(nz_pre[0].item()) if nz_pre.numel() > 0 else 0
            z_hi_pre = int(nz_pre[-1].item()) if nz_pre.numel() > 0 else (k_in - 1)
            valid_span_pre = float(max(z_hi_pre - z_lo_pre, 1))
            min_safe_scale = float(self.layers - 1) / valid_span_pre
            lo_s = max(self.scale_lo, min_safe_scale)
            if lo_s < self.scale_hi - 1e-4:
                s_draw = float(rng.uniform(lo_s, self.scale_hi))
                win = max(16, int(math.floor(float(t) / s_draw)))
                eff_scale_s = float(t) / float(win)
                # Reflect-pad CT & CLASS_IGNORE-pad mask cleanly if win > h or win > w (never fabricates labels!)
                if win > h or win > w:
                    ph_tot = max(0, win - h)
                    pw_tot = max(0, win - w)
                    pl, pr = pw_tot // 2, pw_tot - (pw_tot // 2)
                    pt, pb = ph_tot // 2, ph_tot - (ph_tot // 2)
                    pad_m = "reflect" if (min(h, w) > max(pl, pr, pt, pb)) else "replicate"
                    ct_nat = F.pad(ct_nat.unsqueeze(0), (pl, pr, pt, pb), mode=pad_m)[0]
                    ink_mask = F.pad(ink_mask[None, None].float(), (pl, pr, pt, pb), mode="constant", value=float(CLASS_IGNORE))[0, 0].long()
                    _, h, w = ct_nat.shape
                y0 = int(rng.integers(0, h - win + 1))
                x0 = int(rng.integers(0, w - win + 1))
                ct_nat = ct_nat[:, y0 : y0 + win, x0 : x0 + win]
                ink_mask = ink_mask[y0 : y0 + win, x0 : x0 + win]
                if win != t:
                    ct_nat = F.interpolate(ct_nat.unsqueeze(0), size=(t, t), mode="bilinear", align_corners=False)[0]
                    ink_mask = F.interpolate(ink_mask[None, None].float(), size=(t, t), mode="nearest")[0, 0].long()
                did_scale_crop = True

        if not did_scale_crop:
            if h >= t and w >= t:
                if self.train:
                    y0 = int(rng.integers(0, h - t + 1))
                    x0 = int(rng.integers(0, w - t + 1))
                else:
                    y0 = (h - t) // 2
                    x0 = (w - t) // 2
                ct_nat = ct_nat[:, y0 : y0 + t, x0 : x0 + t]
                ink_mask = ink_mask[y0 : y0 + t, x0 : x0 + t]
            else:
                pad_h = max(0, t - h)
                pad_w = max(0, t - w)
                ct_nat = F.pad(ct_nat, (0, pad_w, 0, pad_h))[:, :t, :t]
                ink_mask = F.pad(ink_mask, (0, pad_w, 0, pad_h), value=CLASS_IGNORE)[:t, :t]

        if self.train and rng.random() < self.p_rot180:
            ct_nat = torch.rot90(ct_nat, 2, dims=(1, 2))
            ink_mask = torch.rot90(ink_mask, 2, dims=(0, 1))

        # Compute post-crop valid Z bounds (bit-exact legacy when p_scale_aug == 0.0!)
        k_in = int(ct_nat.shape[0])
        layer_nonzero = (ct_nat > 0.0).any(dim=(1, 2))
        nz_idx = torch.nonzero(layer_nonzero, as_tuple=False).flatten()
        if nz_idx.numel() > 0:
            z_lo_valid = int(nz_idx[0].item())
            z_hi_valid = int(nz_idx[-1].item())
        else:
            z_lo_valid, z_hi_valid = 0, k_in - 1
        depth_scale_s = eff_scale_s
        if abs(depth_scale_s - 1.0) > 1e-6:
            post_span = float(max(z_hi_valid - z_lo_valid, 1))
            min_post_scale = float(self.layers - 1) / post_span
            if depth_scale_s < min_post_scale:
                depth_scale_s = min(1.0, min_post_scale) if depth_scale_s < 1.0 else depth_scale_s
        center_in = 0.5 * float(k_in - 1)
        half_out = 0.5 * float(self.layers - 1) / float(depth_scale_s)
        min_safe_delta = float(z_lo_valid) + half_out - center_in
        max_safe_delta = float(z_hi_valid) - half_out - center_in

        if self.train and self.max_d_off_jitter > 0.0:
            if k_in < self.layers:
                raise ValueError(f"Shard {shard_path} has K={k_in} layers < required layers={self.layers}.")
            k_valid = z_hi_valid - z_lo_valid + 1
            if k_valid < self.layers or min_safe_delta > max_safe_delta:
                eff_lo = eff_hi = 0.0
            else:
                eff_lo = max(-self.max_d_off_jitter, min_safe_delta)
                eff_hi = min(self.max_d_off_jitter, max_safe_delta)
                if eff_lo > eff_hi:
                    eff_lo = eff_hi = 0.5 * (min_safe_delta + max_safe_delta)
            # Fail-closed short-stack guard matching base SlabShardDataset (allows K>=25 vincentl065, blocks K<25 unpadded)
            if k_in == k_valid and (0.5 * float(k_in - 1) - 0.5 * float(self.layers - 1)) + 1e-6 < self.max_d_off_jitter and k_in < 25:
                min_k = int(math.ceil(self.layers + 2.0 * self.max_d_off_jitter))
                raise ValueError(
                    f"Shard {shard_path} has K={k_in} layers < required K={min_k} for layers={self.layers} "
                    f"and max_d_off_jitter={self.max_d_off_jitter}."
                )
            delta_z = float(rng.uniform(eff_lo, eff_hi))
        elif abs(self.fixed_shift) > 1e-6 and min_safe_delta <= max_safe_delta:
            delta_z = float(max(min_safe_delta, min(max_safe_delta, self.fixed_shift)))
        else:
            delta_z = 0.0
        d_off_eff = (float(shard.d_off) + delta_z) * float(depth_scale_s)

        do_m7_warp = bool(
            self.train and self.p_m7_warp > 0.0 and self.m7_warp_amp > 0.0 and rng.random() < self.p_m7_warp
        )
        if do_m7_warp:
            g = int(rng.integers(4, 7))
            coarse = torch.from_numpy(rng.standard_normal((1, 1, g, g)).astype(np.float32))
            dh_2d = F.interpolate(coarse, size=(t, t), mode="bicubic", align_corners=False)[0, 0]
            dh_2d = dh_2d - dh_2d.mean()
            max_abs = float(dh_2d.abs().max().item())
            amp_lo = min(0.4, float(self.m7_warp_amp))
            amp = float(rng.uniform(amp_lo, float(self.m7_warp_amp)))
            if max_abs > 1.0e-5:
                dh_2d = dh_2d * (amp / max_abs)
            # Keep delta_z + dh(y, x) strictly inside [min_safe_delta, max_safe_delta] whenever depth headroom permits
            dh_min = float(dh_2d.min().item())
            dh_max = float(dh_2d.max().item())
            dz_warp = float(delta_z)
            safe_lo_w = float(min_safe_delta) - dh_min
            safe_hi_w = float(max_safe_delta) - dh_max
            if safe_lo_w <= safe_hi_w:
                dz_warp = float(max(safe_lo_w, min(safe_hi_w, dz_warp)))
            else:
                dz_warp = 0.5 * float(min_safe_delta + max_safe_delta)
                avail_half = max(0.0, 0.5 * float(max_safe_delta - min_safe_delta))
                peak_dh = max(abs(dh_min), abs(dh_max))
                if peak_dh > avail_half and peak_dh > 1.0e-5:
                    dh_2d = dh_2d * (avail_half / peak_dh)
            d_off_eff = (float(shard.d_off) + dz_warp) * float(depth_scale_s)
            half_l = 0.5 * float(self.layers - 1)
            z_lin = torch.linspace(-half_l, half_l, self.layers, dtype=torch.float32) / float(depth_scale_s)
            coords_z = (z_lin.view(self.layers, 1, 1) + center_in + dz_warp + dh_2d.unsqueeze(0)).clamp(
                float(z_lo_valid), float(z_hi_valid)
            )
            iz0 = coords_z.floor().long().clamp(0, k_in - 1)
            iz1 = (iz0 + 1).clamp(0, k_in - 1)
            f_z = coords_z - iz0.float()
            ct_nat = (1.0 - f_z) * torch.gather(ct_nat, 0, iz0) + f_z * torch.gather(ct_nat, 0, iz1)
        elif abs(depth_scale_s - 1.0) <= 1e-6:
            ct_nat = _resample_depth_linear(ct_nat, delta_z, self.layers)
        else:
            half_l = 0.5 * float(self.layers - 1)
            coords_z = (
                torch.linspace(-half_l, half_l, self.layers, dtype=torch.float32) / float(depth_scale_s)
                + center_in
                + float(delta_z)
            ).clamp(float(z_lo_valid), float(z_hi_valid))
            iz0 = coords_z.floor().long().clamp(0, k_in - 1)
            iz1 = (iz0 + 1).clamp(0, k_in - 1)
            f_z = (coords_z - iz0.float()).view(self.layers, 1, 1)
            ct_nat = (1.0 - f_z) * ct_nat[iz0] + f_z * ct_nat[iz1]
        valid_ct = ct_nat > 0.0

        if self.train:
            if self.mutually_exclusive_phys_aug:
                # Apply AT MOST ONE physics perturbation (prevents destructive Fresnel+vctomo+crack stacking!)
                p_f = max(0.0, self.p_fresnel_psf_aug)
                p_v = max(0.0, self.p_vctomo_aug)
                p_c = max(0.0, self.p_crack_aug)
                p_sum = p_f + p_v + p_c
                if p_sum > 0.0:
                    cap = min(p_sum, 0.75)
                    u = float(rng.random())
                    if u < cap * (p_f / p_sum):
                        ct_nat = self._apply_fresnel_psf_aug(ct_nat, valid_ct, rng)
                    elif u < cap * ((p_f + p_v) / p_sum):
                        ct_nat = self._apply_vctomo_spectral_aug(ct_nat, valid_ct, rng)
                    elif u < cap:
                        ct_nat, ink_mask = self._apply_crack_delam_and_freq_aug(ct_nat, valid_ct, ink_mask, rng)
            else:
                if self.p_fresnel_psf_aug > 0.0 and rng.random() < self.p_fresnel_psf_aug:
                    ct_nat = self._apply_fresnel_psf_aug(ct_nat, valid_ct, rng)
                if self.p_vctomo_aug > 0.0 and rng.random() < self.p_vctomo_aug:
                    ct_nat = self._apply_vctomo_spectral_aug(ct_nat, valid_ct, rng)
                if self.p_crack_aug > 0.0 and rng.random() < self.p_crack_aug:
                    ct_nat, ink_mask = self._apply_crack_delam_and_freq_aug(ct_nat, valid_ct, ink_mask, rng)
            if rng.random() < self.p_intensity_aug:
                ct_nat = self._apply_chirality_preserving_intensity_aug(ct_nat, valid_ct, rng)

        had_ink_pre_edge = bool((ink_mask == CLASS_INK).any().item())
        had_labeled_pre_edge = bool((ink_mask != CLASS_IGNORE).any().item())
        keep_edge_2d: torch.Tensor | None = None
        edge_reflect_coords: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.train and self.p_edge_dropout > 0.0 and rng.random() < self.p_edge_dropout:
            yy = np.linspace(-1.0, 1.0, t, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, t, dtype=np.float32)[None, :]
            if self.peel_void_mode:
                # Match real PeelFirst ok_frac (p50 ~ 0.42-0.46, p10 ~ 0.14): 1-2 curved boundary cuts + optional hole,
                # filled with 100% production inpaint6 (never reflect_edt)!
                n_cuts = 2 if rng.random() < 0.45 else 1
                keep_np = np.ones((t, t), dtype=np.bool_)
                for _ in range(n_cuts):
                    theta = float(rng.uniform(0.0, 2.0 * math.pi))
                    u_rot = math.cos(theta) * xx + math.sin(theta) * yy
                    v_rot = -math.sin(theta) * xx + math.cos(theta) * yy
                    curv = float(rng.uniform(-0.30, 0.30))
                    thresh = float(rng.uniform(-0.15, 0.65))
                    keep_np &= (u_rot + curv * (v_rot * v_rot)) <= thresh
                if rng.random() < 0.35:
                    cy_h = float(rng.uniform(-0.65, 0.65))
                    cx_h = float(rng.uniform(-0.65, 0.65))
                    ry_h = float(rng.uniform(0.10, 0.30))
                    rx_h = float(rng.uniform(0.10, 0.30))
                    keep_np &= (((yy - cy_h) / ry_h) ** 2 + ((xx - cx_h) / rx_h) ** 2) > 1.0
                keep_lo, keep_hi = 0.22, 0.92
            else:
                theta = float(rng.uniform(0.0, 2.0 * math.pi))
                u_rot = math.cos(theta) * xx + math.sin(theta) * yy
                v_rot = -math.sin(theta) * xx + math.cos(theta) * yy
                curv = float(rng.uniform(-0.25, 0.25))
                thresh = float(rng.uniform(0.35, 0.72))
                keep_np = (u_rot + curv * (v_rot * v_rot)) <= thresh
                keep_lo, keep_hi = 0.55, 0.97
            keep_frac = float(keep_np.mean())
            if keep_lo <= keep_frac <= keep_hi:
                keep_t = torch.from_numpy(keep_np)
                ink_ok = (not had_ink_pre_edge) or bool(((ink_mask == CLASS_INK) & keep_t).any().item())
                lbl_ok = (not had_labeled_pre_edge) or bool(((ink_mask != CLASS_IGNORE) & keep_t).any().item())
                if ink_ok and lbl_ok:
                    # Mask valid_ct BEFORE normalization so fast_mad computes observed-only stats matching PeelFirst!
                    valid_ct = valid_ct & keep_t.unsqueeze(0)
                    ct_nat = torch.where(keep_t.unsqueeze(0), ct_nat, torch.zeros_like(ct_nat))
                    ink_mask = ink_mask.clone()
                    ink_mask[~keep_t] = CLASS_IGNORE
                    keep_edge_2d = keep_t
                    # Peel-void mode uses 100% production inpaint6; legacy uses 50% inpaint6 / 50% reflect_edt mirror.
                    if (not self.peel_void_mode) and rng.random() < 0.5:
                        from scipy.ndimage import distance_transform_edt

                        a, b = distance_transform_edt(~keep_np, return_distances=False, return_indices=True)
                        yy_i, xx_i = np.indices((t, t), dtype=np.int32)
                        u_m = 2 * a - yy_i
                        v_m = 2 * b - xx_i
                        inb = (u_m >= 0) & (u_m < t) & (v_m >= 0) & (v_m < t)
                        uc = np.clip(u_m, 0, t - 1)
                        vc = np.clip(v_m, 0, t - 1)
                        use_m = (~keep_np) & inb & keep_np[uc, vc]
                        sy = torch.from_numpy(np.where(keep_np, yy_i, np.where(use_m, uc, a)).astype(np.int64))
                        sx = torch.from_numpy(np.where(keep_np, xx_i, np.where(use_m, vc, b)).astype(np.int64))
                        edge_reflect_coords = (sy, sx)

        is_reversed = bool(self.train and rng.random() < self.p_reverse_polarity)
        if is_reversed:
            ct_nat = ct_nat.flip(0)
            valid_ct = valid_ct.flip(0)
            d_off_eff = -d_off_eff

        if self.dual_channel_raw200 or self.pure_raw200 or self.include_raw_ct200:
            # Canonical single-source-of-truth `[fast_mad, raw_ct200]` helper matching PeelFirst & oracle bit-for-bit!
            # Under `--pure-raw200` or 1-ch student + raw_ct200 teacher KD, ch0 (`fast_mad`) keeps AutoFocus3D
            # calibrated while ch1 (`raw_ct200`) feeds raw-CT students/teachers without distortion!
            x_out = build_dual_mad_raw200_tensor(
                ct_nat,
                valid_ct,
                nb=self.mad_bins,
                min_valid=500,
                inpaint_iters=6,
            )  # (2, K, H, W) float32
        elif self.inpaint_1ch_invalid:
            inpainted = inpaint_invalid_slab_gpu(ct_nat.unsqueeze(0), valid_ct.unsqueeze(0), iters=6)[0].float()
            x_out = fast_mad(
                inpainted[None, None], valid_ct[None, None], nb=self.mad_bins, min_valid=500, zero_invalid=False
            )[0]  # (1, K, H, W)
        else:
            x_out = fast_mad(ct_nat[None, None], valid_ct[None, None], nb=self.mad_bins, min_valid=self.min_valid)[0]  # (1, K, H, W)
        if edge_reflect_coords is not None:
            sy_e, sx_e = edge_reflect_coords
            x_out = x_out[:, :, sy_e, sx_e].contiguous()

        ct_mid = self.layers // 2
        ct_min5 = ct_nat[max(0, ct_mid - 2) : min(self.layers, ct_mid + 3)].amin(dim=0)
        ct_valid_2d = valid_ct[ct_mid]
        if keep_edge_2d is not None:
            ct_valid_2d = ct_valid_2d & keep_edge_2d
        valid_2d = (ink_mask != CLASS_IGNORE) & ct_valid_2d
        if is_reversed:
            y_ink = torch.zeros((1, t, t), dtype=torch.float32)
            hard_neg = valid_2d.unsqueeze(0)
            air_crack = torch.zeros((1, t, t), dtype=torch.bool)
            crack_rim = torch.zeros((1, t, t), dtype=torch.bool)
            is_blank_tile = False
        else:
            y_ink = (ink_mask == CLASS_INK).float().unsqueeze(0)
            air_crack = (ink_mask == CLASS_AIR_CRACK).unsqueeze(0) & valid_2d.unsqueeze(0)
            crack_rim = ((ct_min5 < 50.0) & (ink_mask != CLASS_INK) & valid_2d).unsqueeze(0)
            hard_neg = ((ink_mask == CLASS_AIR_CRACK) | (ink_mask == CLASS_SHEET_BG)).unsqueeze(0) & valid_2d.unsqueeze(0)
            is_blank_tile = bool(
                (not had_ink_pre_edge) and (not bool((y_ink > 0.5).any().item())) and bool(valid_2d.any().item())
            )

        return {
            "x": x_out,
            "y_ink": y_ink,
            "valid_mask": valid_2d.unsqueeze(0),
            "ct_valid_mask": ct_valid_2d.unsqueeze(0),
            "hard_neg_mask": hard_neg,
            "air_crack_mask": air_crack,
            "crack_rim_mask": crack_rim,
            "is_blank_tile": torch.tensor(is_blank_tile, dtype=torch.bool),
            "d_off": torch.tensor(d_off_eff, dtype=torch.float32),
            "is_reversed": torch.tensor(is_reversed, dtype=torch.bool),
            "scroll": shard.scroll,
            "shard_id": shard.shard_id,
        }


class SplitDualInConv3d(nn.Module):
    """Training-time split wrapper for an `in_ch=2` input `Conv3d` (`[ch0=fast_mad, ch1=raw_ct200]`).

    Splits `Conv3d(2, C, ...)` into `conv_ch0 = Conv3d(1, C, ..., bias=orig_bias)` and
    `conv_ch1 = Conv3d(1, C, ..., bias=None)` so AdamW keeps an independent parameter group,
    independent second-moment estimate, independent `--ch1-lr-mult`, and `l2_sp=0.0` on the newly
    added channel (`new_ch_idx`: `1` for Koine/Nestor/Swin3D, `0` for `ParankeResUNet3D`).
    On export / checkpoint save, `fuse_weight()` folds `ch1_scale` cleanly back into the standard
    `Conv3d(2, C, ...)` tensor (`[w0 * scale, w1]` for `new_ch_idx=0` or `[w0, w1 * scale]` for
    `new_ch_idx=1`) with zero inference cost!
    """

    def __init__(
        self,
        conv_ch0: nn.Conv3d,
        conv_ch1: nn.Conv3d,
        *,
        ch1_scale: float = 1.0,
        new_ch_idx: int = 1,
    ) -> None:
        super().__init__()
        if conv_ch0.in_channels != 1 or conv_ch1.in_channels != 1:
            raise ValueError(
                f"SplitDualInConv3d requires 1-ch conv_ch0 & conv_ch1, got {conv_ch0.in_channels}, {conv_ch1.in_channels}"
            )
        if conv_ch1.bias is not None:
            raise ValueError("SplitDualInConv3d requires conv_ch1.bias to be None")
        if float(ch1_scale) <= 0.0 or not math.isfinite(float(ch1_scale)):
            raise ValueError(f"ch1_scale must be finite and > 0, got {ch1_scale!r}")
        new_idx = int(new_ch_idx)
        if new_idx not in (0, 1):
            raise ValueError(f"new_ch_idx must be 0 or 1, got {new_ch_idx!r}")
        self.conv_ch0 = conv_ch0
        self.conv_ch1 = conv_ch1
        self.ch1_scale = float(ch1_scale)
        self.new_ch_idx = new_idx
        self.in_channels = 2
        self.out_channels = int(conv_ch0.out_channels)

    @property
    def new_conv(self) -> nn.Conv3d:
        return self.conv_ch0 if self.new_ch_idx == 0 else self.conv_ch1

    @property
    def base_conv(self) -> nn.Conv3d:
        return self.conv_ch1 if self.new_ch_idx == 0 else self.conv_ch0

    @classmethod
    def from_conv3d(
        cls,
        conv: nn.Conv3d,
        *,
        ch1_scale: float = 1.0,
        new_ch_idx: int = 1,
    ) -> "SplitDualInConv3d":
        if conv.in_channels != 2 or conv.groups != 1:
            raise ValueError(
                f"SplitDualInConv3d expects Conv3d(in_channels=2, groups=1), got in={conv.in_channels}, groups={conv.groups}"
            )
        if float(ch1_scale) <= 0.0 or not math.isfinite(float(ch1_scale)):
            raise ValueError(f"ch1_scale must be finite and > 0, got {ch1_scale!r}")
        new_idx = int(new_ch_idx)
        if new_idx not in (0, 1):
            raise ValueError(f"new_ch_idx must be 0 or 1, got {new_ch_idx!r}")
        kwargs = dict(
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=1,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        c0 = nn.Conv3d(1, bias=(conv.bias is not None), **kwargs)
        c1 = nn.Conv3d(1, bias=False, **kwargs)
        with torch.no_grad():
            if new_idx == 0:
                c0.weight.copy_(conv.weight[:, :1] / float(ch1_scale))
                c1.weight.copy_(conv.weight[:, 1:2])
            else:
                c0.weight.copy_(conv.weight[:, :1])
                c1.weight.copy_(conv.weight[:, 1:2] / float(ch1_scale))
            if conv.bias is not None and c0.bias is not None:
                c0.bias.copy_(conv.bias)
        return cls(c0, c1, ch1_scale=ch1_scale, new_ch_idx=new_idx)

    def fuse_weight(self) -> torch.Tensor:
        w0 = (
            self.conv_ch0.weight * self.ch1_scale
            if (self.new_ch_idx == 0 and self.ch1_scale != 1.0)
            else self.conv_ch0.weight
        )
        w1 = (
            self.conv_ch1.weight * self.ch1_scale
            if (self.new_ch_idx == 1 and self.ch1_scale != 1.0)
            else self.conv_ch1.weight
        )
        return torch.cat((w0, w1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != 2:
            raise ValueError(f"SplitDualInConv3d expects (B, 2, D, H, W), got {tuple(x.shape)}")
        if self.conv_ch0.padding_mode != "zeros":
            x0 = x[:, 0:1] * self.ch1_scale if (self.new_ch_idx == 0 and self.ch1_scale != 1.0) else x[:, 0:1]
            x1 = x[:, 1:2] * self.ch1_scale if (self.new_ch_idx == 1 and self.ch1_scale != 1.0) else x[:, 1:2]
            return self.conv_ch0(x0) + self.conv_ch1(x1)
        w_fused = self.fuse_weight()
        return F.conv3d(
            x,
            w_fused,
            bias=self.conv_ch0.bias,
            stride=self.conv_ch0.stride,
            padding=self.conv_ch0.padding,
            dilation=self.conv_ch0.dilation,
            groups=self.conv_ch0.groups,
        )


def set_grad_checkpoint(backbone: nn.Module, enabled: bool) -> int:
    """Enable/disable gradient checkpointing on supported residual blocks (e.g. `ParankeResUNet3D`)."""
    src = backbone.inner if isinstance(backbone, PaddedLocal3DStem2DUNet) else backbone
    if hasattr(src, "set_grad_checkpoint") and callable(src.set_grad_checkpoint):
        return int(src.set_grad_checkpoint(bool(enabled)))
    n = 0
    for m in src.modules():
        if hasattr(m, "use_checkpoint"):
            setattr(m, "use_checkpoint", bool(enabled))
            n += 1
    return n


def wrap_backbone_split_dual_conv3d(
    backbone: nn.Module,
    *,
    ch1_scale: float = 1.0,
    new_ch_idx: int = 1,
) -> tuple[SplitDualInConv3d, str]:
    """Replace the first `in_ch=2` `Conv3d` of any compliant Koine / Nestor / Swin3D / Paranke backbone with `SplitDualInConv3d`."""
    src = backbone.inner if isinstance(backbone, PaddedLocal3DStem2DUNet) else backbone
    if hasattr(src, "backbone") and hasattr(src.backbone, "conv1"):
        cur = src.backbone.conv1
        if isinstance(cur, SplitDualInConv3d):
            return cur, "backbone.conv1"
        if isinstance(cur, nn.Conv3d):
            wrapped = SplitDualInConv3d.from_conv3d(cur, ch1_scale=ch1_scale, new_ch_idx=new_ch_idx)
            src.backbone.conv1 = wrapped
            return wrapped, "backbone.conv1"
    if hasattr(src, "depth_fusion") and hasattr(src.depth_fusion, "features"):
        cur = src.depth_fusion.features[0]
        if isinstance(cur, SplitDualInConv3d):
            return cur, "depth_fusion.features.0"
        if isinstance(cur, nn.Conv3d):
            wrapped = SplitDualInConv3d.from_conv3d(cur, ch1_scale=ch1_scale, new_ch_idx=new_ch_idx)
            src.depth_fusion.features[0] = wrapped
            return wrapped, "depth_fusion.features.0"
    if hasattr(src, "stem"):
        cur = src.stem
        if isinstance(cur, SplitDualInConv3d):
            return cur, "stem"
        if isinstance(cur, nn.Conv3d):
            wrapped = SplitDualInConv3d.from_conv3d(cur, ch1_scale=ch1_scale, new_ch_idx=new_ch_idx)
            src.stem = wrapped
            return wrapped, "stem"
    raise RuntimeError(f"Could not locate 2-ch stem Conv3d on backbone {type(src).__name__}")


def fuse_split_dual_conv_in_state_dict(
    sd: dict[str, torch.Tensor],
    module: nn.Module,
) -> dict[str, torch.Tensor]:
    """Fuse every `SplitDualInConv3d` entry in `sd` back to standard `Conv3d(2, ...)` keys."""
    out = dict(sd)
    for pfx, mod in module.named_modules():
        if not isinstance(mod, SplitDualInConv3d):
            continue
        w0_k = f"{pfx}.conv_ch0.weight" if pfx else "conv_ch0.weight"
        w1_k = f"{pfx}.conv_ch1.weight" if pfx else "conv_ch1.weight"
        b0_k = f"{pfx}.conv_ch0.bias" if pfx else "conv_ch0.bias"
        dst_w = f"{pfx}.weight" if pfx else "weight"
        dst_b = f"{pfx}.bias" if pfx else "bias"
        if w0_k in out and w1_k in out:
            w0 = out.pop(w0_k)
            w1 = out.pop(w1_k)
            if mod.new_ch_idx == 0:
                w0 = w0 * float(mod.ch1_scale)
            else:
                w1 = w1 * float(mod.ch1_scale)
            out[dst_w] = torch.cat((w0, w1), dim=1).contiguous()
            if b0_k in out:
                out[dst_b] = out.pop(b0_k)
    return out


def unfuse_split_dual_conv_in_state_dict(
    sd: dict[str, torch.Tensor],
    module: nn.Module,
) -> dict[str, torch.Tensor]:
    """Split standard fused `Conv3d(2, ...)` weights in `sd` back into `SplitDualInConv3d` keys for `--resume`."""
    out = dict(sd)
    for pfx, mod in module.named_modules():
        if not isinstance(mod, SplitDualInConv3d):
            continue
        dst_w = f"{pfx}.weight" if pfx else "weight"
        dst_b = f"{pfx}.bias" if pfx else "bias"
        w0_k = f"{pfx}.conv_ch0.weight" if pfx else "conv_ch0.weight"
        w1_k = f"{pfx}.conv_ch1.weight" if pfx else "conv_ch1.weight"
        b0_k = f"{pfx}.conv_ch0.bias" if pfx else "conv_ch0.bias"
        if dst_w in out and w0_k not in out and w1_k not in out:
            w = out.pop(dst_w)
            if w.ndim != 5 or w.shape[1] != 2:
                raise ValueError(f"Expected 2-ch Conv3d weight at {dst_w}, got shape {tuple(w.shape)}")
            if mod.new_ch_idx == 0:
                out[w0_k] = (w[:, :1] / float(mod.ch1_scale)).contiguous()
                out[w1_k] = w[:, 1:2].contiguous()
            else:
                out[w0_k] = w[:, :1].contiguous()
                out[w1_k] = (w[:, 1:2] / float(mod.ch1_scale)).contiguous()
            if dst_b in out:
                out[b0_k] = out.pop(dst_b)
    return out


def compute_dual_stem_rms(backbone: nn.Module, *, new_ch_idx: int | None = None) -> dict[str, float]:
    """Compute effective `ch0_rms`, `ch1_rms`, `ch1_to_ch0_ratio`, and `new_ch_ratio` on wrapped OR fused 2-ch stems."""
    src = backbone.inner if isinstance(backbone, PaddedLocal3DStem2DUNet) else backbone
    for mod in src.modules():
        if isinstance(mod, SplitDualInConv3d):
            w0 = mod.conv_ch0.weight.detach().float() * (float(mod.ch1_scale) if mod.new_ch_idx == 0 else 1.0)
            w1 = mod.conv_ch1.weight.detach().float() * (float(mod.ch1_scale) if mod.new_ch_idx == 1 else 1.0)
            r0 = float(w0.pow(2).mean().sqrt().item())
            r1 = float(w1.pow(2).mean().sqrt().item())
            n_idx = int(mod.new_ch_idx)
            new_r, base_r = (r0, r1) if n_idx == 0 else (r1, r0)
            return {
                "ch0_rms": round(r0, 6),
                "ch1_rms": round(r1, 6),
                "ch1_to_ch0_ratio": round(r1 / max(r0, 1e-12), 6),
                "new_ch_idx": n_idx,
                "new_ch_ratio": round(new_r / max(base_r, 1e-12), 6),
            }
    stem_p = _find_stem_conv_param(backbone)
    if stem_p is not None and stem_p.shape[1] >= 2:
        w = stem_p.detach().float()
        r0 = float(w[:, 0:1].pow(2).mean().sqrt().item())
        r1 = float(w[:, 1:2].pow(2).mean().sqrt().item())
        n_idx = int(new_ch_idx) if new_ch_idx is not None else (0 if type(src).__name__ == "ParankeResUNet3D" else 1)
        new_r, base_r = (r0, r1) if n_idx == 0 else (r1, r0)
        return {
            "ch0_rms": round(r0, 6),
            "ch1_rms": round(r1, 6),
            "ch1_to_ch0_ratio": round(r1 / max(r0, 1e-12), 6),
            "new_ch_idx": n_idx,
            "new_ch_ratio": round(new_r / max(base_r, 1e-12), 6),
        }
    return {}


def dual_channel_input_stats(x: torch.Tensor) -> dict[str, float]:
    """Return finite/nonzero diagnostics for a `[fast_mad, raw_ct200]` batch."""
    if x.ndim != 5 or int(x.shape[1]) != 2:
        raise ValueError(f"dual-channel input must have shape (B, 2, D, H, W), got {tuple(x.shape)}")
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("dual-channel input contains non-finite values")
    c0 = x[:, 0].float()
    c1 = x[:, 1].float()
    r0 = float(c0.pow(2).mean().sqrt().item())
    r1 = float(c1.pow(2).mean().sqrt().item())
    diff = float((c1 - c0).abs().mean().item())
    return {
        "input_ch0_rms": r0,
        "input_ch1_rms": r1,
        "input_ch1_to_ch0_ratio": r1 / max(r0, 1.0e-12),
        "input_ch1_ch0_absdiff": diff,
    }


def assert_dual_channel_input_active(x: torch.Tensor, *, min_ch1_rms: float = 1.0e-8) -> dict[str, float]:
    """Fail closed when a requested dual run silently receives a 1-channel/zero raw path."""
    stats = dual_channel_input_stats(x)
    if stats["input_ch1_rms"] <= float(min_ch1_rms):
        raise RuntimeError(
            "Dual-channel training requested, but raw_ct200 channel is zero. "
            "Check --dual-channel-raw200 and the canonical build_dual_mad_raw200_tensor path."
        )
    if stats["input_ch1_ch0_absdiff"] <= float(min_ch1_rms):
        raise RuntimeError(
            "Dual-channel training requested, but raw_ct200 is indistinguishable from fast_mad. "
            "The dataset likely emitted the wrong normalization or dropped channel 1."
        )
    return stats


def effective_blank_neg_weight(cfg: TrainNestorAFConfig) -> float:
    """Resolve effective blank-FP penalty (`--blank-neg-weight` or optional `--dual-blank-neg-weight`)."""
    if float(cfg.blank_neg_weight) > 0.0:
        return float(cfg.blank_neg_weight)
    if bool(cfg.dual_channel_raw200) and float(cfg.dual_blank_neg_weight) > 0.0:
        return float(cfg.dual_blank_neg_weight)
    return 0.0


def blank_fp_gate(metrics: Mapping[str, Any], *, threshold: float = 0.45) -> bool:
    """Allow checkpoint selection only when blank_raw_p99 is below `threshold` (<=0 disables gate)."""
    if float(threshold) <= 0.0:
        return True
    raw = metrics.get("blank_raw_p99", float("nan"))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return True
    return (not math.isfinite(value)) or (value < float(threshold))


def _find_stem_conv_param(backbone: nn.Module) -> nn.Parameter | None:
    """Return the first Conv3d weight parameter of any compliant Koine / Nestor / Swin3D / Paranke / ConvNeXt backbone."""
    src = backbone.inner if isinstance(backbone, PaddedLocal3DStem2DUNet) else backbone
    for name, param in src.named_parameters():
        if name in ("backbone.conv1.weight", "depth_fusion.features.0.weight", "stem.weight", "stem3d_0.0.weight") and param.ndim == 5:
            return param
    return None


def apply_crack_void_aug(x21: torch.Tensor, p_crack: float, *, pure_raw200: bool = False) -> torch.Tensor:
    """Simulate localized papyrus cracks / missing-slice voids on GPU (channel-physically exact!).

    - `ch0` (`fast_mad` when not `pure_raw200`): dark air void = `-1.8`.
    - `raw_ct200` (`ch1` in 2-ch `[fast_mad, raw_ct200]`, or `ch0` when `pure_raw200=True`):
      physical air void = `0.0` (NEVER negative out-of-distribution `-1.8`!).
    """
    if p_crack <= 0.0:
        return x21
    b, c, d, h, w = x21.shape
    out = x21.clone()
    for i in range(b):
        if float(torch.rand((), device=x21.device).item()) >= p_crack:
            continue
        n_strips = int(torch.randint(1, 3, (1,), device=x21.device).item())
        for _ in range(n_strips):
            if float(torch.rand((), device=x21.device).item()) < 0.5:
                cw = int(torch.randint(3, 14, (1,), device=x21.device).item())
                ch = int(torch.randint(24, min(112, h), (1,), device=x21.device).item())
            else:
                cw = int(torch.randint(24, min(112, w), (1,), device=x21.device).item())
                ch = int(torch.randint(3, 14, (1,), device=x21.device).item())
            y0 = int(torch.randint(0, max(1, h - ch), (1,), device=x21.device).item())
            x0 = int(torch.randint(0, max(1, w - cw), (1,), device=x21.device).item())
            if float(torch.rand((), device=x21.device).item()) < 0.65:
                d_lo = int(torch.randint(0, max(1, d // 2), (1,), device=x21.device).item())
                d_hi = int(torch.randint(max(d_lo + 1, d // 2 + 1), d + 1, (1,), device=x21.device).item())
                out[i, :, d_lo:d_hi, y0 : y0 + ch, x0 : x0 + cw] *= 0.25
            else:
                if pure_raw200:
                    out[i, :, :, y0 : y0 + ch, x0 : x0 + cw] = 0.0
                elif c >= 2:
                    out[i, 0, :, y0 : y0 + ch, x0 : x0 + cw] = -1.8
                    out[i, 1:, :, y0 : y0 + ch, x0 : x0 + cw] = 0.0
                else:
                    out[i, 0, :, y0 : y0 + ch, x0 : x0 + cw] = -1.8
    return out


def apply_cross_energy_student_aug(
    bb_in: torch.Tensor,
    *,
    pure_raw200: bool = False,
    p_energy_aug: float = 0.0,
    contrast_lo: float = 0.78,
    contrast_hi: float = 1.15,
    shift_max: float = 12.0,
    mad_noise_max: float = 0.08,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Student-only chirality-preserving cross-energy low-contrast & attenuation-shift CT augmentation.

    Applied strictly AFTER `AutoFocus3D` refocus (`refocus_17`) so `AutoFocus3D` and ALL frozen KD teachers
    keep reading clean, high-SNR slabs while the student learns invariance to `88 keV <-> 113/116 keV` shifts:
      - `raw_ct200` channel (`ch1` in 2-ch `[fast_mad, raw_ct200]`, or `ch0` when `pure_raw200=True`):
        mean-centered contrast scale `U(contrast_lo, contrast_hi)` + additive shift `U(-shift_max, +shift_max)/255`,
        clamped strictly to `[0.0, 200.0/255.0]` while preserving exact `0.0` void voxels.
      - `fast_mad` channel (`ch0` when `not pure_raw200`): mild scale jitter `U(0.88, 1.12)` + mild additive
        Gaussian shot noise `sigma ~ U(0.0, mad_noise_max)` (simulating lower SNR at `113 keV`), clamped to `[-20, 20]`.
    Bit-exact identity when `p_energy_aug <= 0.0`.
    """
    p_e = float(p_energy_aug)
    c_lo = float(contrast_lo)
    c_hi = float(contrast_hi)
    s_max = float(shift_max)
    n_max = float(mad_noise_max)
    if not (0.0 <= p_e <= 1.0):
        raise ValueError(f"p_energy_aug must be in [0, 1], got {p_energy_aug!r}")
    if not (0.5 <= c_lo <= c_hi <= 1.5):
        raise ValueError(f"energy contrast range must satisfy 0.5 <= lo <= hi <= 1.5, got [{c_lo}, {c_hi}]")
    if not (0.0 <= s_max <= 40.0):
        raise ValueError(f"energy_shift_max must be in [0, 40], got {shift_max!r}")
    if not (0.0 <= n_max <= 0.5):
        raise ValueError(f"energy_mad_noise_max must be in [0, 0.5], got {mad_noise_max!r}")
    if p_e <= 0.0:
        return bb_in
    if bb_in.ndim != 5:
        raise ValueError(f"apply_cross_energy_student_aug expects 5D (B, C, D, H, W), got {tuple(bb_in.shape)}")

    b, c = int(bb_in.shape[0]), int(bb_in.shape[1])
    dev = bb_in.device
    orig_dtype = bb_in.dtype
    apply_m = torch.rand((b,), device=dev, dtype=torch.float32, generator=generator) < p_e
    if not bool(apply_m.any().item()):
        return bb_in

    out = bb_in.float().clone()
    apply_5d = apply_m.view(b, 1, 1, 1, 1)

    raw_idx: int | None = 0 if pure_raw200 else (1 if c >= 2 else None)
    if raw_idx is not None:
        x_raw = out[:, raw_idx : raw_idx + 1]
        u_c = torch.rand((b, 1, 1, 1, 1), device=dev, dtype=torch.float32, generator=generator)
        u_s = torch.rand((b, 1, 1, 1, 1), device=dev, dtype=torch.float32, generator=generator)
        c_scale = torch.where(apply_5d, c_lo + (c_hi - c_lo) * u_c, torch.ones_like(u_c))
        c_shift = torch.where(apply_5d, ((2.0 * u_s - 1.0) * s_max) / 255.0, torch.zeros_like(u_s))
        pos_m = x_raw > 0.0
        pos_cnt = pos_m.float().sum(dim=(2, 3, 4), keepdim=True)
        mu = (x_raw * pos_m.float()).sum(dim=(2, 3, 4), keepdim=True) / pos_cnt.clamp_min(1.0)
        x_jit = (mu + c_scale * (x_raw - mu) + c_shift).clamp(0.0, 200.0 / 255.0)
        out[:, raw_idx : raw_idx + 1] = torch.where(pos_m & apply_5d, x_jit, x_raw)

    if not pure_raw200:
        x_mad = out[:, 0:1]
        u_ms = torch.rand((b, 1, 1, 1, 1), device=dev, dtype=torch.float32, generator=generator)
        mad_scale = torch.where(apply_5d, 0.88 + 0.24 * u_ms, torch.ones_like(u_ms))
        x_m_jit = x_mad * mad_scale
        if n_max > 0.0:
            u_ns = torch.rand((b, 1, 1, 1, 1), device=dev, dtype=torch.float32, generator=generator)
            sig = torch.where(apply_5d, u_ns * n_max, torch.zeros_like(u_ns))
            eps = torch.randn(x_mad.shape, device=dev, dtype=torch.float32, generator=generator)
            x_m_jit = x_m_jit + eps * sig
        out[:, 0:1] = torch.where(apply_5d, x_m_jit.clamp(-20.0, 20.0), x_mad)

    return out.to(dtype=orig_dtype)


class NestorAutoFocusModel(nn.Module):
    """Wraps `AutoFocus3D(d_out=17)` + trainable `NestorResNet3DFPN` or `NestorHybrid7UNet`."""

    def __init__(
        self,
        focus: AutoFocus3D,
        backbone: nn.Module,
        arch: str,
        *,
        freeze_focus: bool = True,
        freeze_bn_stats: bool = True,
        read_depth_shift: float = 1.0,
        max_read_dz: float = 2.5,
        pure_raw200: bool = False,
        ch0_dropout: float = 0.0,
        ch1_dropout: float = 0.0,
        p_af_bypass: float = 0.0,
        bypass_af_all: bool = False,
        use_masked_gn: bool = False,
        p_energy_aug: float = 0.0,
        energy_contrast_lo: float = 0.78,
        energy_contrast_hi: float = 1.15,
        energy_shift_max: float = 12.0,
        energy_mad_noise_max: float = 0.08,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(ch0_dropout) <= 1.0) or not (0.0 <= float(ch1_dropout) <= 1.0):
            raise ValueError(f"ch0_dropout/ch1_dropout must be in [0, 1], got {ch0_dropout}, {ch1_dropout}")
        if float(ch0_dropout) + float(ch1_dropout) > 1.0 + 1e-9:
            raise ValueError(
                f"ch0_dropout + ch1_dropout must be <= 1.0 (mutually exclusive modality dropout), "
                f"got {ch0_dropout} + {ch1_dropout}"
            )
        if not (0.0 <= float(p_af_bypass) <= 1.0):
            raise ValueError(f"p_af_bypass must be in [0, 1], got {p_af_bypass}")
        if not (0.0 <= float(p_energy_aug) <= 1.0):
            raise ValueError(f"p_energy_aug must be in [0, 1], got {p_energy_aug}")
        if not (0.5 <= float(energy_contrast_lo) <= float(energy_contrast_hi) <= 1.5):
            raise ValueError(
                f"energy contrast range must satisfy 0.5 <= lo <= hi <= 1.5, got [{energy_contrast_lo}, {energy_contrast_hi}]"
            )
        if not (0.0 <= float(energy_shift_max) <= 40.0):
            raise ValueError(f"energy_shift_max must be in [0, 40], got {energy_shift_max}")
        if not (0.0 <= float(energy_mad_noise_max) <= 0.5):
            raise ValueError(f"energy_mad_noise_max must be in [0, 0.5], got {energy_mad_noise_max}")
        self.focus = focus
        self.backbone = backbone
        self.arch = str(arch)
        self.freeze_focus = bool(freeze_focus)
        self.freeze_bn_stats = bool(freeze_bn_stats)
        self.read_depth_shift = float(read_depth_shift)
        self.max_read_dz = float(max_read_dz)
        self.pure_raw200 = bool(pure_raw200)
        self.ch0_dropout = float(ch0_dropout)
        self.ch1_dropout = float(ch1_dropout)
        self.p_af_bypass = float(p_af_bypass)
        self.bypass_af_all = bool(bypass_af_all)
        self.use_masked_gn = bool(use_masked_gn)
        self.p_energy_aug = float(p_energy_aug)
        self.energy_contrast_lo = float(energy_contrast_lo)
        self.energy_contrast_hi = float(energy_contrast_hi)
        self.energy_shift_max = float(energy_shift_max)
        self.energy_mad_noise_max = float(energy_mad_noise_max)
        self.student_in_ch = self._infer_backbone_in_ch(backbone)
        self.register_buffer("z_out_17", torch.arange(-8, 9, dtype=torch.float32), persistent=False)

        if self.freeze_focus:
            for p in self.focus.parameters():
                p.requires_grad_(False)
            self.focus.eval()

    def train(self, mode: bool = True) -> "NestorAutoFocusModel":
        super().train(mode)
        if self.freeze_focus:
            self.focus.eval()
        if mode and self.freeze_bn_stats:
            for m in self.backbone.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                    m.eval()
        return self

    def _resample_17_with_dz(self, x21: torch.Tensor, dz_clamped: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = x21.shape
        gx = torch.linspace(-1.0, 1.0, w, device=x21.device).view(1, 1, 1, w).expand(b, 17, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=x21.device).view(1, 1, h, 1).expand(b, 17, h, w)
        gz = ((self.z_out_17.view(1, 17, 1, 1) + dz_clamped + self.read_depth_shift) / (0.5 * (d - 1))).clamp(-1.0, 1.0)
        return F.grid_sample(
            x21.float(),
            torch.stack([gx, gy, gz], dim=-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).to(x21.dtype)

    def refocus_17(self, x21: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x21.ndim == 4:
            x21 = x21.unsqueeze(1)
        b, c_in, d, h, w = x21.shape
        af_in_ch = int(getattr(self.focus, "in_ch", 1))
        if af_in_ch == 2:
            if c_in < 2:
                raise ValueError(
                    f"AutoFocus3D requires in_ch=2 ([fast_mad, raw_ct200]), but refocus_17 received C={c_in}. "
                    "Supply 2-channel [fast_mad, raw_ct200] stacks (or use a 1-ch AutoFocus3D checkpoint)."
                )
            x21_af = x21[:, :2]
        elif af_in_ch == 1:
            x21_af = x21[:, 0:1]
        else:
            raise ValueError(f"Unsupported AutoFocus3D in_ch={af_in_ch}; expected 1 or 2")
        if self.freeze_focus:
            with torch.no_grad():
                dz, _, _ = self.focus.offset_and_side(x21_af)
        else:
            dz, _, _ = self.focus.offset_and_side(x21_af)
        dz_clamped = dz.float().clamp(-self.max_read_dz, self.max_read_dz)
        foc17 = self._resample_17_with_dz(x21, dz_clamped)
        return foc17, dz

    @staticmethod
    def _infer_backbone_in_ch(backbone: nn.Module) -> int:
        if hasattr(backbone, "in_ch"):
            return int(getattr(backbone, "in_ch"))
        for m in backbone.modules():
            if isinstance(m, SplitDualInConv3d):
                return 2
            if isinstance(m, nn.Conv3d):
                return int(m.in_channels)
        return 1

    def _select_backbone_input(self, foc17: torch.Tensor) -> torch.Tensor:
        if self.pure_raw200:
            if foc17.shape[1] < 2:
                raise ValueError(
                    f"pure_raw200 expects 2-ch [fast_mad, raw_ct200] input to refocus_17, got C={foc17.shape[1]}"
                )
            bb_in = foc17[:, 1:2]
        elif self.student_in_ch == 1 and foc17.shape[1] > 1:
            # 1-ch fast_mad student receiving 2-ch [fast_mad, raw_ct200] batch solely for raw_ct200 teacher KD!
            bb_in = foc17[:, 0:1]
        else:
            bb_in = foc17
        if self.training and self.p_energy_aug > 0.0:
            bb_in = apply_cross_energy_student_aug(
                bb_in,
                pure_raw200=self.pure_raw200,
                p_energy_aug=self.p_energy_aug,
                contrast_lo=self.energy_contrast_lo,
                contrast_hi=self.energy_contrast_hi,
                shift_max=self.energy_shift_max,
                mad_noise_max=self.energy_mad_noise_max,
            )
        if self.training and bb_in.shape[1] == 2 and (self.ch0_dropout > 0.0 or self.ch1_dropout > 0.0):
            # Mutually exclusive per-sample modality dropout AFTER AutoFocus3D refocus (never drops both channels!)
            b = int(bb_in.shape[0])
            u = torch.rand((b,), device=bb_in.device, dtype=torch.float32)
            keep0 = (u >= self.ch0_dropout).to(bb_in.dtype)
            keep1 = (~((u >= self.ch0_dropout) & (u < (self.ch0_dropout + self.ch1_dropout)))).to(bb_in.dtype)
            mask = torch.stack((keep0, keep1), dim=1).view(b, 2, 1, 1, 1)
            return bb_in * mask
        return bb_in

    def forward(
        self,
        x21: torch.Tensor,
        *,
        return_chiral_rev: bool = False,
        ok_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if x21.ndim == 4:
            x21 = x21.unsqueeze(1)
        if self.bypass_af_all:
            b, _, _, h, w = x21.shape
            dz = torch.zeros((b, 1, h, w), device=x21.device, dtype=torch.float32)
            foc17 = self._resample_17_with_dz(x21, dz)
            foc17_stu = foc17
        else:
            foc17, dz = self.refocus_17(x21)
            if self.training and self.p_af_bypass > 0.0:
                b = int(x21.shape[0])
                bypass = torch.rand((b,), device=x21.device) < self.p_af_bypass
                if bypass.any():
                    dz_clamped = dz.float().clamp(-self.max_read_dz, self.max_read_dz)
                    dz_stu = torch.where(bypass.view(b, 1, 1, 1), dz_clamped * 0.0, dz_clamped)
                    foc17_stu = self._resample_17_with_dz(x21, dz_stu)
                else:
                    foc17_stu = foc17
            else:
                foc17_stu = foc17
        bb_in = self._select_backbone_input(foc17_stu)
        pass_mask = self.use_masked_gn and (ok_mask is not None)
        if return_chiral_rev:
            # Single fused DDP-safe backbone forward over [recto, reversed-verso] (every param fires strictly once!)
            if pass_mask:
                assert ok_mask is not None
                pair_logit = self.backbone(torch.cat((bb_in, bb_in.flip(2)), dim=0), ok_mask=torch.cat((ok_mask, ok_mask), dim=0))
            else:
                pair_logit = self.backbone(torch.cat((bb_in, bb_in.flip(2)), dim=0))
            raw_logit, rev_logit = pair_logit.chunk(2, dim=0)
            return {
                "ink_logit_raw": raw_logit,
                "ink_logit_rev": rev_logit,
                "dz_layers": dz,
                "focused_17": foc17,
                "backbone_17": bb_in,
            }
        raw_logit = self.backbone(bb_in, ok_mask=ok_mask) if pass_mask else self.backbone(bb_in)
        return {"ink_logit_raw": raw_logit, "dz_layers": dz, "focused_17": foc17, "backbone_17": bb_in}


def export_nestor_safetensors(
    backbone: nn.Module,
    arch: str,
    dst_path: Path,
    *,
    in_ch: int | None = None,
    input_norm: str | None = None,
    label_smoothing: float | None = None,
) -> int:
    """Export clean drop-in `.safetensors` matching `nestor_crossarch.py` with `in_ch` / `input_norm` metadata."""
    from safetensors.torch import save_file

    src_mod = backbone.inner if isinstance(backbone, PaddedLocal3DStem2DUNet) else backbone
    sd = fuse_split_dual_conv_in_state_dict(src_mod.state_dict(), src_mod)
    clean: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith(".num_batches_tracked"):
            continue
        if ".all_modules." in k:
            continue
        clean[k] = v.detach().cpu().contiguous()
    if arch == "nestor_resnet3d50_fpn" and len(clean) != 282:
        raise RuntimeError(f"Expected 282 tensors for nestor_resnet3d50_fpn export, got {len(clean)}")
    eff_in_ch = int(in_ch) if in_ch is not None else int(getattr(src_mod, "in_ch", 1))
    eff_norm = str(input_norm) if input_norm is not None else ("dual_mad_raw200" if eff_in_ch == 2 else "fast_mad")
    st_meta: dict[str, str] = {}
    if hasattr(src_mod, "export_metadata") and callable(src_mod.export_metadata):
        for mk, mv in src_mod.export_metadata().items():
            st_meta[str(mk)] = str(mv)
    st_meta.update(
        {
            "arch": str(arch),
            "in_ch": str(eff_in_ch),
            "input_norm": eff_norm,
            "input_depth": "16" if str(arch).startswith("paranke_") else "17",
        }
    )
    if label_smoothing is not None:
        st_meta["label_smoothing"] = f"{float(label_smoothing):.6g}"
    if hasattr(src_mod, "widths"):
        st_meta["widths"] = ",".join(str(int(w)) for w in src_mod.widths)
    if hasattr(src_mod, "counts"):
        st_meta["counts"] = ",".join(str(int(n)) for n in src_mod.counts)
    if hasattr(src_mod, "decoder_counts"):
        st_meta["decoder_counts"] = ",".join(str(int(n)) for n in src_mod.decoder_counts)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.tmp")
    save_file(clean, str(tmp), metadata=st_meta)
    os.replace(tmp, dst_path)
    return len(clean)


@torch.inference_mode()
def build_cached_blank_slabs(
    blank_crop_dir: Path,
    eval_cache_dir: Path,
    focus: AutoFocus3D,
    device: torch.device,
    *,
    read_depth_shift: float = 1.0,
    max_read_dz: float = 2.5,
    max_total_slabs: int = 32,
    dual_channel_raw200: bool = False,
    pure_raw200: bool = False,
    inpaint_1ch_invalid: bool = False,
    bypass_af: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pre-lift AutoFocus3D-aligned 17-slice `PHerc0800_blank` slabs for fast live blank-FP monitoring."""
    from vesuvius3d.pipeline.factorized_3d import FactorizedLift3DPredictor, _ct_normals_and_conf

    bdir = blank_crop_dir / "blocks"
    if not bdir.is_dir():
        return []
    cp = load_umbilicus("PHerc0800", eval_cache_dir)
    starts = [(12032 + dz, 4608 + dy, 4608 + dx) for dz in (0, 256) for dy in (0, 256) for dx in (0, 256)]
    per_crop = max(1, math.ceil(max_total_slabs / len(starts)))
    lifter = FactorizedLift3DPredictor(readers=[None], gate_mode="none", step=4, grid=8, tile=256, smax=128.0, device=str(device))  # type: ignore[list-item]
    T, size, half = 256, 256, 127.5
    a_lin = torch.arange(T, device=device, dtype=torch.float32) - (T - 1) / 2.0
    V_g, U_g = torch.meshgrid(a_lin, a_lin, indexing="ij")
    ks_v2r = torch.linspace(-10.0, 10.0, 21, device=device)
    z_out = torch.arange(-8, 9, device=device, dtype=torch.float32).view(1, 17, 1, 1)
    gx = torch.linspace(-1.0, 1.0, T, device=device).view(1, 1, 1, T)
    gy = torch.linspace(-1.0, 1.0, T, device=device).view(1, 1, T, 1)

    slabs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for st in starts:
        c = np.zeros((256, 256, 256), dtype=np.uint8)
        for dz in (0, 128):
            for dy in (0, 128):
                for dx in (0, 128):
                    bp = bdir / f"b_{st[0]+dz}_{st[1]+dy}_{st[2]+dx}.npz"
                    if not bp.is_file():
                        return slabs
                    d = np.load(bp)
                    c[dz : dz + 128, dy : dy + 128, dx : dx + 128] = d["block" if "block" in d else d.files[0]]
        zc = st[0] + 128.0
        out_v = np.array(
            [0.0, st[1] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 2])), st[2] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 1]))],
            dtype=np.float32,
        )
        out_v = out_v / max(float(np.linalg.norm(out_v)), 1e-6)
        ct = torch.from_numpy(c.astype(np.float32)).to(device)
        n_ds, conf_ds = _ct_normals_and_conf(ct)
        u, v, w = lifter._compute_frame(n_ds, conf_ds, out_v)
        s_vec, h_lo = lifter._solve_heights(n_ds, conf_ds, u, v, w, size)
        if len(s_vec) == 0:
            continue
        H = F.interpolate(h_lo[:, None], (T, T), mode="bilinear", align_corners=False)[:, 0]
        du_h = torch.gradient(H, dim=2)[0]
        dv_h = torch.gradient(H, dim=1)[0]
        N = w - du_h[..., None] * u - dv_h[..., None] * v
        N_unit = N / N.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        base = U_g[..., None] * u + V_g[..., None] * v
        vol_5d = ct[None, None]
        lo_i = min(4, max(0, len(s_vec) // 8))
        hi_i = max(lo_i + 1, len(s_vec) - lo_i)
        pick = np.linspace(lo_i, hi_i - 1, min(hi_i - lo_i, per_crop)).round().astype(int)
        for idx in sorted(set(pick.tolist())):
            c_pts = base[None] + H[idx : idx + 1][..., None] * w
            q = c_pts[:, None] - ks_v2r.view(1, 21, 1, 1, 1) * N_unit[idx : idx + 1][:, None]
            ins = (q.abs() <= half).all(-1)
            lay = F.grid_sample(
                vol_5d, (q / (size / 2.0)).flip(-1).view(1, 21, T, T, 3),
                mode="bilinear", padding_mode="border", align_corners=False,
            )[0, 0].view(1, 21, T, T)
            ok = ins & (lay > 0.0)
            valid_mid = ok[0].float().mean(0) > 0.5
            if float(valid_mid.float().mean().item()) < 0.35:
                continue
            focus_in_ch = int(getattr(focus, "in_ch", 1))
            if dual_channel_raw200 or pure_raw200 or focus_in_ch == 2:
                x21_dual = build_dual_mad_raw200_tensor(lay, ok, nb=2048, min_valid=500, inpaint_iters=6)
                x21_af = x21_dual if focus_in_ch == 2 else x21_dual[:, 0:1]
                if dual_channel_raw200:
                    x21_in = x21_dual
                elif pure_raw200:
                    x21_in = x21_dual[:, 1:2]
                else:
                    x21_in = x21_dual[:, 0:1]
            elif inpaint_1ch_invalid:
                inpainted_b = inpaint_invalid_slab_gpu(lay, ok, iters=6).float()
                x21_af = fast_mad(inpainted_b, ok, nb=2048, min_valid=500, zero_invalid=False).unsqueeze(1)
                x21_in = x21_af
            else:
                x21_af = fast_mad(lay, ok, nb=2048, min_valid=2000).unsqueeze(1)
                x21_in = x21_af
            if bypass_af:
                dz_r = torch.zeros((1, 1, T, T), device=device, dtype=torch.float32)
            else:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    dz_p, _, _ = focus.offset_and_side(x21_af)
                dz_r = dz_p.float().clamp(-max_read_dz, max_read_dz)
            gz = ((z_out + dz_r + float(read_depth_shift)) / 10.0).clamp(-1.0, 1.0)
            foc17 = F.grid_sample(
                x21_in.float(),
                torch.stack([gx.expand(1, 17, T, T), gy.expand(1, 17, T, T), gz], dim=-1),
                mode="bilinear", padding_mode="border", align_corners=True,
            )
            slabs.append((foc17.cpu(), valid_mid.unsqueeze(0).cpu()))
            if len(slabs) >= max_total_slabs:
                return slabs
    return slabs


@torch.inference_mode()
def evaluate_nestor_af(
    model: NestorAutoFocusModel,
    val_loader: DataLoader,
    shifted_loaders: dict[float, DataLoader],
    blank_slabs: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
    target_lo: float = 0.25,
    target_hi: float = 0.75,
) -> dict[str, Any]:
    """Evaluate strictly separating UNSEEN `PHerc1447` from in-dist `PHerc0841`, plus `PHerc0800_blank`."""
    model.eval()
    by_sc_y: dict[str, list[np.ndarray]] = {}
    by_sc_p: dict[str, list[np.ndarray]] = {}
    by_sc_pr: dict[str, list[np.ndarray]] = {}

    for batch in val_loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y_ink"]
        v = batch["valid_mask"].bool()
        ct_v = batch["ct_valid_mask"].bool() if "ct_valid_mask" in batch else v
        scrolls = list(batch["scroll"])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            vm_dev = ct_v.squeeze(1).to(device, non_blocking=True) if bool(getattr(model, "use_masked_gn", False)) else None
            out = model(x, ok_mask=vm_dev)
            pf = torch.sigmoid(out["ink_logit_raw"].float()).cpu()
            pr_l = model.backbone(out["backbone_17"].flip(2), ok_mask=vm_dev) if vm_dev is not None else model.backbone(out["backbone_17"].flip(2))
            pr = torch.sigmoid(pr_l.float()).cpu()
        for bi, sc in enumerate(scrolls):
            mb = v[bi]
            if mb.any():
                by_sc_y.setdefault(sc, []).append(y[bi][mb].numpy())
                by_sc_p.setdefault(sc, []).append(pf[bi][mb].numpy())
                by_sc_pr.setdefault(sc, []).append(pr[bi][mb].numpy())

    res: dict[str, Any] = {}
    for sc in sorted(by_sc_y):
        yc = np.concatenate(by_sc_y[sc])
        pc = np.concatenate(by_sc_p[sc])
        prc = np.concatenate(by_sc_pr[sc])
        auc, ap = _roc_auc_and_ap_np(yc, pc)
        auc_r, _ = _roc_auc_and_ap_np(yc, prc)
        fpr80 = _compute_fpr_at_recall(yc, pc, 0.80)
        res[f"val_auc_{sc}"] = round(auc, 5)
        res[f"val_auc_rev_{sc}"] = round(auc_r, 5)
        res[f"val_ap_{sc}"] = round(ap, 5)
        res[f"val_fpr80_{sc}"] = round(fpr80, 5)

    # Shifted validation specifically tracked on UNSEEN PHerc1447!
    shift_1447: list[float] = []
    if "val_auc_PHerc1447" in res and math.isfinite(res["val_auc_PHerc1447"]):
        shift_1447.append(float(res["val_auc_PHerc1447"]))
    for sh, sh_loader in sorted(shifted_loaders.items()):
        sy_14: list[np.ndarray] = []
        sp_14: list[np.ndarray] = []
        sy_all: list[np.ndarray] = []
        sp_all: list[np.ndarray] = []
        for batch in sh_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y_ink"]
            v = batch["valid_mask"].bool()
            ct_v = batch["ct_valid_mask"].bool() if "ct_valid_mask" in batch else v
            scrolls = list(batch["scroll"])
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                vm_dev = ct_v.squeeze(1).to(device, non_blocking=True) if bool(getattr(model, "use_masked_gn", False)) else None
                pf = torch.sigmoid(model(x, ok_mask=vm_dev)["ink_logit_raw"].float()).cpu()
            for bi, sc in enumerate(scrolls):
                mb = v[bi]
                if mb.any():
                    yv = y[bi][mb].numpy()
                    pv = pf[bi][mb].numpy()
                    sy_all.append(yv)
                    sp_all.append(pv)
                    if sc == "PHerc1447":
                        sy_14.append(yv)
                        sp_14.append(pv)
        tag = f"m{int(abs(sh))}" if sh < 0 else f"p{int(abs(sh))}"
        if sy_14:
            a14, _ = _roc_auc_and_ap_np(np.concatenate(sy_14), np.concatenate(sp_14))
            res[f"val_auc_PHerc1447_shift_{tag}"] = round(a14, 5)
            shift_1447.append(a14)
        if sy_all:
            aa, _ = _roc_auc_and_ap_np(np.concatenate(sy_all), np.concatenate(sp_all))
            res[f"val_auc_all_shift_{tag}"] = round(aa, 5)

    res["val_auc_PHerc1447_shift_mean"] = round(float(np.mean(shift_1447)), 5) if shift_1447 else float("nan")
    # Primary selection metric is STRICTLY unseen PHerc1447 (explicitly tag fallback when PHerc1447 is absent).
    if math.isfinite(res["val_auc_PHerc1447_shift_mean"]):
        res["select_metric"] = res["val_auc_PHerc1447_shift_mean"]
        res["select_metric_source"] = "PHerc1447_shift_mean"
    else:
        all_a = [v for k, v in res.items() if k.startswith("val_auc_") and "rev" not in k and "shift" not in k and math.isfinite(v)]
        res["select_metric"] = round(float(np.mean(all_a)), 5) if all_a else float("nan")
        res["select_metric_source"] = "fallback_all_scrolls_no_1447"
        print(
            "[nestor-val WARNING] PHerc1447 absent from val_items; select_metric fell back to non-1447 scrolls "
            f"({res['select_metric']}). Do NOT treat as unseen-1447 selection.",
            flush=True,
        )

    # Live PHerc0800_blank raw distribution monitoring!
    if blank_slabs:
        use_mgn_blank = bool(getattr(model, "use_masked_gn", False))
        b_chunks: list[np.ndarray] = []
        for i0 in range(0, len(blank_slabs), 8):
            sub = blank_slabs[i0 : i0 + 8]
            bx = torch.cat([s[0] for s in sub], dim=0).to(device)
            bm = torch.cat([s[1] for s in sub], dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                bl = model.backbone(bx, ok_mask=bm.to(device)) if use_mgn_blank else model.backbone(bx)
                bp = torch.sigmoid(bl.float()).cpu()[:, 0]
            b_chunks.append(bp[bm].numpy()[::4])
        pb = np.concatenate(b_chunks).astype(np.float32)
        span = max(target_hi - target_lo, 1e-4)
        p_lin = np.clip((pb - target_lo) / span, 0.0, 1.0)
        res["blank_raw_p50"] = round(float(np.percentile(pb, 50)), 4)
        res["blank_raw_p85"] = round(float(np.percentile(pb, 85)), 4)
        res["blank_raw_p95"] = round(float(np.percentile(pb, 95)), 4)
        res["blank_raw_p99"] = round(float(np.percentile(pb, 99)), 4)
        res["blank_cal_gt_0.35"] = round(float((p_lin > 0.35).mean()), 5)
        res["blank_cal_gt_0.50"] = round(float((p_lin > 0.50).mean()), 5)
    stem_rms = compute_dual_stem_rms(model.backbone)
    if stem_rms:
        res.update(stem_rms)
    return res


def _status_select_metric_fields(
    best_select: float,
    best_val: Mapping[str, Any],
    last_val: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep `best_unseen_1447_auc` strictly `None` whenever PHerc1447 was absent from val_items."""
    src = str(best_val.get("select_metric_source") or last_val.get("select_metric_source") or "")
    best_sel_out = float(best_select) if math.isfinite(float(best_select)) else None
    unseen_1447 = best_sel_out if src == "PHerc1447_shift_mean" else None
    return {
        "best_unseen_1447_auc": unseen_1447,
        "best_select_metric": best_sel_out,
        "select_metric_source": src or None,
    }


def train_nestor_af(cfg: TrainNestorAFConfig) -> dict[str, Any]:
    rank, world_size, local_rank, is_ddp = _init_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)

    out_dir = Path(cfg.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_dir / "config.json", asdict(cfg))
    if is_ddp:
        dist.barrier()

    stage_root = Path(cfg.nvme_stage_root)
    train_shards_raw = resolve_shard_sources(cfg.train_dir, stage_root, is_ddp=is_ddp, local_rank=local_rank)
    train_shards, n_excluded = filter_shard_sources(train_shards_raw, cfg.exclude_shard_patterns)
    val_shards_raw = resolve_shard_sources(cfg.val_dir, stage_root, is_ddp=is_ddp, local_rank=local_rank)
    val_shards, n_val_excluded = filter_shard_sources(val_shards_raw, cfg.val_exclude_patterns)

    # HARD FAIL-CLOSED Reserved-Z + Held-Out Validation Firewall + Row-Level Disclosure CSV on EVERY training shard!
    # NOTE: `--kfold-allow-scrolls` ONLY narrows the soft dev `heldout_scrolls` set for explicitly audited
    # K-Fold / legal multi-scroll experiments; whenever `--kfold-allow-scrolls` is non-empty, `margin_z >= 256`
    # AND strict 3D train-vs-val disjointness (`>= 256 vx`) are ALWAYS enforced fail-closed!
    kfold_allow_norm = frozenset(normalize_scroll_id(s, strict=True) for s in cfg.kfold_allow_scrolls if str(s).strip())
    effective_heldout_scrolls = HELDOUT_SCROLLS - kfold_allow_norm
    eff_margin_z = max(int(cfg.reserved_margin_z), 256) if kfold_allow_norm else int(cfg.reserved_margin_z)
    from concurrent.futures import ThreadPoolExecutor

    def _guard_and_disclose_one(tp: Path | TarShardRef) -> list[dict[str, Any]]:
        guard_res = assert_shard_npz_allowed(tp, margin_z=eff_margin_z, heldout_scrolls=effective_heldout_scrolls)
        rows: list[dict[str, Any]] = []
        stream_ctx = tp.open_stream() if isinstance(tp, TarShardRef) else None
        try:
            src: Any = stream_ctx if stream_ctx is not None else tp
            with np.load(src, allow_pickle=False) as d:
                # Fail-closed guard: NEVER allow Fold-B validation shards into training!
                if "source" in d.files:
                    src_tag = str(np.atleast_1d(np.asarray(d["source"]))[0]).strip().lower()
                    if src_tag.endswith("_val") or "foldb_val" in src_tag:
                        raise ValueError(f"FAIL-CLOSED: Validation shard {tp} (source={src_tag!r}) cannot be used for training!")
                sc_arr = np.atleast_1d(np.asarray(d["scroll"]))
                vid_arr = np.atleast_1d(np.asarray(d["volume_id"])) if "volume_id" in d.files else None
                bb_arr = np.asarray(d["bbox_zyx"]) if "bbox_zyx" in d.files else None
                if bb_arr is not None and bb_arr.ndim == 1:
                    bb_arr = bb_arr[None, :]
                lvl_arr = np.atleast_1d(np.asarray(d["level"])) if "level" in d.files else None
                meta_arr = np.atleast_1d(np.asarray(d["meta_json"])) if "meta_json" in d.files else None
                sid_arr = np.atleast_1d(np.asarray(d["shard_id"])) if "shard_id" in d.files else None
                n_items = max(len(sc_arr), len(bb_arr) if bb_arr is not None else 0)
                for i in range(n_items):
                    sc = normalize_scroll_id(str(sc_arr[min(i, len(sc_arr) - 1)]), strict=True)
                    vid_raw = str(vid_arr[min(i, len(vid_arr) - 1)]).strip() if vid_arr is not None else ""
                    vid = normalize_volume_id(vid_raw) if vid_raw else ""
                    lvl = 0
                    if lvl_arr is not None and len(lvl_arr) > 0:
                        lvl = int(lvl_arr[min(i, len(lvl_arr) - 1)])
                    elif meta_arr is not None and len(meta_arr) > 0:
                        raw_ms = str(meta_arr[min(i, len(meta_arr) - 1)]).strip()
                        if raw_ms:
                            m_obj = json.loads(raw_ms)
                            if isinstance(m_obj, dict):
                                ft = str(m_obj.get("fold_tag", "")).strip().lower()
                                if ft.endswith("_val") or "foldb_val" in ft:
                                    raise ValueError(
                                        f"FAIL-CLOSED: Validation shard {tp} (fold_tag={ft!r}) cannot be used for training!"
                                    )
                                if m_obj.get("level") is not None:
                                    lvl = int(m_obj["level"])
                    z0 = z1 = y0 = y1 = x0 = x1 = ""
                    z0_l0 = z1_l0 = ""
                    padded_z1_l0: Any = ""
                    z_res: Any = guard_res.get("z_reserved_start_level0", "") if isinstance(guard_res, dict) else ""
                    margin_below: Any = guard_res.get("margin_below_reserved_level0", "") if isinstance(guard_res, dict) else ""
                    if bb_arr is not None and len(bb_arr) > 0:
                        bb = [int(v) for v in bb_arr[min(i, len(bb_arr) - 1)].reshape(-1)[:6]]
                        if len(bb) >= 6:
                            z0, z1, y0, y1, x0, x1 = bb
                            z0_l0 = int(z0) << lvl
                            z1_l0 = int(z1) << lvl
                            padded_z1_l0 = int(z1_l0) + int(eff_margin_z)
                    elig = is_eligible_scroll(sc)
                    sid = str(sid_arr[min(i, len(sid_arr) - 1)]) if sid_arr is not None else f"{tp.stem}:{i}"
                    rows.append(
                        {
                            "shard_path": str(tp),
                            "scroll": sc,
                            "volume_id": vid,
                            "z0": z0,
                            "z1": z1,
                            "y0": y0,
                            "y1": y1,
                            "x0": x0,
                            "x1": x1,
                            "level": lvl,
                            "margin_z": eff_margin_z,
                            "z0_level0": z0_l0,
                            "z1_level0": z1_l0,
                            "padded_z1_level0": padded_z1_l0,
                            "is_eligible_scroll": elig,
                            "z_reserved_start": z_res,
                            "margin_below_reserved_vx": margin_below,
                            "shard_id": sid,
                            "split": "train",
                        }
                    )
        finally:
            if stream_ctx is not None:
                stream_ctx.close()
        return rows

    def _assert_kfold_train_val_disjoint(
        tr_rows: list[dict[str, Any]],
        va_shards: Sequence[Path | TarShardRef],
        allowed_scrolls: frozenset[str],
        min_sep_vx: float = 256.0,
    ) -> None:
        """Fail-closed P0 anti-leak check: if any kfold-allowed scroll appears in BOTH train and val,
        require exact `bbox_zyx` on every matching shard and strict 3D separation >= `min_sep_vx`!"""
        if not allowed_scrolls:
            return
        tr_by_scroll: dict[str, list[tuple[int, int, int, int, int, int]]] = {}
        for r in tr_rows:
            sc = str(r["scroll"])
            if sc in allowed_scrolls:
                if r["z0"] == "" or r["z1"] == "":
                    raise ValueError(
                        f"FAIL-CLOSED K-FOLD GUARD: train shard {r['shard_path']} on allowed scroll {sc} lacks bbox_zyx!"
                    )
                tr_by_scroll.setdefault(sc, []).append(
                    (int(r["z0"]), int(r["z1"]), int(r["y0"]), int(r["y1"]), int(r["x0"]), int(r["x1"]))
                )
        if not tr_by_scroll:
            return
        for vp in va_shards:
            stream_ctx = vp.open_stream() if isinstance(vp, TarShardRef) else None
            try:
                src: Any = stream_ctx if stream_ctx is not None else vp
                with np.load(src, allow_pickle=False) as d:
                    if "scroll" not in d.files:
                        continue
                    sc_v = normalize_scroll_id(str(np.atleast_1d(np.asarray(d["scroll"]))[0]), strict=False)
                    if sc_v not in tr_by_scroll:
                        continue
                    if "bbox_zyx" not in d.files:
                        raise ValueError(
                            f"FAIL-CLOSED K-FOLD LEAK GUARD: val shard {vp} on allowed train scroll {sc_v} "
                            f"lacks bbox_zyx (e.g. legacy val_v1.tar)! Pass --val-dir <bbox-verified Fold-B val tar> "
                            f"or --val-exclude-patterns to eliminate train/val overlap."
                        )
                    bb_v = [int(v) for v in np.asarray(d["bbox_zyx"]).reshape(-1)[:6]]
                    if len(bb_v) < 6:
                        raise ValueError(f"FAIL-CLOSED K-FOLD LEAK GUARD: malformed bbox_zyx on val shard {vp}")
                    vz0, vz1, vy0, vy1, vx0, vx1 = bb_v
                    for tz0, tz1, ty0, ty1, tx0, tx1 in tr_by_scroll[sc_v]:
                        dz = max(0, max(tz0 - vz1, vz0 - tz1))
                        dy = max(0, max(ty0 - vy1, vy0 - ty1))
                        dx = max(0, max(tx0 - vx1, vx0 - tx1))
                        dist3d = math.sqrt(dz * dz + dy * dy + dx * dx)
                        if dist3d < float(min_sep_vx):
                            raise ValueError(
                                f"FAIL-CLOSED K-FOLD LEAK GUARD: train/val overlap on {sc_v}: "
                                f"val shard {vp} bbox={bb_v} is only {dist3d:.1f} vx (< {min_sep_vx} vx) from train bbox!"
                            )
            finally:
                if stream_ctx is not None:
                    stream_ctx.close()

    disclosure_csv_path = out_dir / "training_disclosure_run.csv"
    if is_main:
        with ThreadPoolExecutor(max_workers=16) as ex:
            nested_rows = list(ex.map(_guard_and_disclose_one, train_shards))
        flat_rows = [r for grp in nested_rows for r in grp]
        _assert_kfold_train_val_disjoint(flat_rows, val_shards, kfold_allow_norm, min_sep_vx=256.0)
        disc_cols = [
            "shard_path", "scroll", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1",
            "level", "margin_z", "z0_level0", "z1_level0", "padded_z1_level0",
            "is_eligible_scroll", "z_reserved_start", "margin_below_reserved_vx",
            "shard_id", "split",
        ]
        tmp_csv = disclosure_csv_path.with_name(f".{disclosure_csv_path.name}.{os.getpid()}.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=disc_cols)
            w.writeheader()
            w.writerows(flat_rows)
        os.replace(tmp_csv, disclosure_csv_path)
    if is_ddp:
        dist.barrier()

    if cfg.dual_channel_raw200 and cfg.pure_raw200:
        raise ValueError("--dual-channel-raw200 and --pure-raw200 are mutually exclusive!")
    if (cfg.ch0_dropout > 0.0 or cfg.ch1_dropout > 0.0) and not cfg.dual_channel_raw200:
        raise ValueError("--ch0-dropout / --ch1-dropout require --dual-channel-raw200 (in_ch=2)!")
    if not (0.0 <= float(cfg.ch0_dropout) <= 1.0) or not (0.0 <= float(cfg.ch1_dropout) <= 1.0):
        raise ValueError(f"--ch0-dropout/--ch1-dropout must be in [0, 1], got {cfg.ch0_dropout}, {cfg.ch1_dropout}")
    if float(cfg.ch0_dropout) + float(cfg.ch1_dropout) > 1.0 + 1e-9:
        raise ValueError(f"--ch0-dropout + --ch1-dropout must be <= 1.0, got {cfg.ch0_dropout} + {cfg.ch1_dropout}")

    if not (0.0 <= float(cfg.p_intensity_aug) <= 1.0):
        raise ValueError(f"--p-intensity-aug must be in [0, 1], got {cfg.p_intensity_aug}")
    if not math.isfinite(float(cfg.teacher_temp)) or float(cfg.teacher_temp) <= 0.0:
        raise ValueError(f"--teacher-temp must be finite and > 0.0, got {cfg.teacher_temp}")
    if cfg.teacher_fusion not in ("arith", "geom"):
        raise ValueError(f"--teacher-fusion must be 'arith' or 'geom', got {cfg.teacher_fusion!r}")
    if cfg.kd_mode not in ("prob_bce", "matched_temp"):
        raise ValueError(f"--kd-mode must be 'prob_bce' or 'matched_temp', got {cfg.kd_mode!r}")

    # Fail-closed compliance check on init_ckpt, focus_ckpt, and every teacher_ckpt BEFORE loading!
    scratch_paranke = bool(
        cfg.paranke_slim
        or cfg.paranke_widths is not None
        or cfg.paranke_counts is not None
        or cfg.paranke_decoder_counts is not None
    )
    init_convnext = bool(cfg.convnext_pretrained or cfg.convnext_fallback_tiny)
    if scratch_paranke and init_convnext:
        raise ValueError("--convnext-pretrained/--convnext-fallback-tiny cannot be combined with --paranke-slim")
    if scratch_paranke:
        if cfg.init_ckpt:
            raise ValueError("--paranke-slim/--paranke-{widths,counts,decoder-counts} are scratch modes and cannot be combined with --init-ckpt")
        if bool(cfg.dual_channel_raw200) == bool(cfg.pure_raw200):
            raise ValueError(
                "Scratch Paranke mode requires exactly one of --dual-channel-raw200 or --pure-raw200 "
                "so exported checkpoints reload with matching input_norm ('dual_mad_raw200' or 'raw_ct200')."
            )
        if float(cfg.l2_sp_weight) > 0.0 and is_main:
            print("[nestor-af] scratch Paranke mode disables L2-SP because no pretrained student anchor exists", flush=True)
        if abs(float(cfg.ch1_lr_mult) - 1.0) > 1.0e-12:
            raise ValueError("--ch1-lr-mult is only for zero-expanded pretrained stems and must remain 1.0 in scratch Paranke mode")
        if abs(float(cfg.ch1_scale) - 1.0) > 1.0e-12:
            raise ValueError("--ch1-scale is only for zero-expanded pretrained stems and must remain 1.0 in scratch Paranke mode")
        if int(cfg.ch1_warmup_steps) > 0:
            raise ValueError("--ch1-warmup-steps is only for zero-expanded pretrained stems and must remain 0 in scratch Paranke mode")
        if not cfg.teacher_ckpts or float(cfg.w_kd) <= 0.0:
            raise ValueError("Scratch Paranke mode requires --teacher-ckpts and --w-kd > 0 for teacher distillation")
        if str(cfg.paranke_norm_type) == "batch" and bool(cfg.freeze_bn_stats):
            raise ValueError("Scratch Paranke mode with --paranke-norm-type batch requires --unfreeze-bn-stats")
        if abs((float(cfg.target_lo) + float(cfg.target_hi)) - 1.0) > 1.0e-6:
            raise ValueError(
                f"Scratch Paranke mode requires symmetric targets (target_lo + target_hi == 1.0) so exported "
                f"label_smoothing=2*target_lo matches training (got target_lo={cfg.target_lo}, target_hi={cfg.target_hi})"
            )
    elif init_convnext:
        if cfg.init_ckpt:
            raise ValueError("--convnext-pretrained/--convnext-fallback-tiny cannot be combined with --init-ckpt")
        if cfg.pure_raw200:
            raise ValueError("ConvNeXtSlabInkModel does not support --pure-raw200 (use 1-ch fast_mad or --dual-channel-raw200)")
        if cfg.convnext_pretrained:
            assert_train_ckpt_compliant(cfg.convnext_pretrained, role="convnext_pretrained")
        if float(cfg.l2_sp_weight) > 0.0 and is_main:
            print("[nestor-af] ConvNeXt pretrained transfer mode disables L2-SP (uses --convnext-encoder-lr-mult instead)", flush=True)
        if abs(float(cfg.ch1_lr_mult) - 1.0) > 1.0e-12:
            raise ValueError("--ch1-lr-mult must remain 1.0 in ConvNeXt mode")
        if abs(float(cfg.ch1_scale) - 1.0) > 1.0e-12:
            raise ValueError("--ch1-scale must remain 1.0 in ConvNeXt mode")
        if int(cfg.ch1_warmup_steps) > 0:
            raise ValueError("--ch1-warmup-steps must remain 0 in ConvNeXt mode")
        if not math.isfinite(float(cfg.convnext_encoder_lr_mult)) or float(cfg.convnext_encoder_lr_mult) <= 0.0:
            raise ValueError(f"--convnext-encoder-lr-mult must be finite and > 0, got {cfg.convnext_encoder_lr_mult}")
        if abs((float(cfg.target_lo) + float(cfg.target_hi)) - 1.0) > 1.0e-6:
            raise ValueError(
                f"ConvNeXt mode requires symmetric targets (target_lo + target_hi == 1.0) so exported "
                f"label_smoothing=2*target_lo matches training (got target_lo={cfg.target_lo}, target_hi={cfg.target_hi})"
            )
    else:
        if not cfg.init_ckpt:
            raise ValueError("--init-ckpt is required unless --paranke-slim, --paranke-widths, or --convnext-pretrained is set")
        assert_train_ckpt_compliant(cfg.init_ckpt, role="init_ckpt")
    assert_train_ckpt_compliant(cfg.focus_ckpt, role="focus_ckpt")
    focus = load_autofocus3d_checkpoint(cfg.focus_ckpt, device="cpu")
    focus_in_ch = int(getattr(focus, "in_ch", 1))
    if focus_in_ch not in (1, 2):
        raise ValueError(f"Loaded focus_ckpt {cfg.focus_ckpt} has unsupported in_ch={focus_in_ch}")
    need_raw_for_focus = focus_in_ch == 2
    if cfg.pu_safe_loss and (not cfg.teacher_ckpts or float(cfg.w_kd) <= 0.0):
        raise ValueError("--pu-safe-loss requires --teacher-ckpts and --w-kd > 0 so teacher background masking is active")
    teachers: list[KDTeacherSpec] = []
    if cfg.teacher_ckpts and cfg.w_kd > 0.0:
        teachers = load_kd_teachers(
            cfg.teacher_ckpts,
            teacher_weights_csv=cfg.teacher_weights,
            teacher_ls_csv=cfg.teacher_ls,
            teacher_floors_csv=cfg.teacher_floors,
            device=device,
        )
    need_raw_for_teachers = any(t.input_norm in ("raw_ct200", "dual_mad_raw200") for t in teachers)

    train_ds = DualChannelSlabShardDataset(
        train_shards,
        dual_channel_raw200=cfg.dual_channel_raw200,
        pure_raw200=cfg.pure_raw200,
        include_raw_ct200=(need_raw_for_teachers or need_raw_for_focus),
        inpaint_1ch_invalid=cfg.inpaint_1ch_invalid,
        mutually_exclusive_phys_aug=cfg.mutually_exclusive_phys_aug,
        scale_range=(cfg.scale_lo, cfg.scale_hi),
        p_scale_aug=cfg.p_scale_aug,
        p_m7_warp=cfg.p_m7_warp,
        m7_warp_amp=cfg.m7_warp_amp,
        p_edge_dropout=cfg.p_edge_dropout,
        peel_void_mode=cfg.peel_void_mode,
        tile_size=cfg.tile_size,
        train=True,
        max_d_off_jitter=cfg.max_d_off_jitter,
        p_reverse_polarity=cfg.p_reverse_polarity,
        p_vctomo_aug=cfg.p_vctomo_aug,
        p_fresnel_psf_aug=cfg.p_fresnel_psf_aug,
        p_crack_aug=cfg.p_crack_aug,
        p_intensity_aug=cfg.p_intensity_aug,
        min_valid=cfg.min_valid_px,
        seed=cfg.seed + rank,
    )
    in_ch_target = 2 if cfg.dual_channel_raw200 else (1 if (cfg.pure_raw200 or scratch_paranke or init_convnext) else None)
    if is_main:
        from collections import Counter

        _atomic_write_json(
            out_dir / "train_shards_disclosure.json",
            {
                "train_dir_spec": cfg.train_dir,
                "exclude_shard_patterns": list(cfg.exclude_shard_patterns),
                "val_exclude_patterns": list(cfg.val_exclude_patterns),
                "n_train_shards_before_exclude": len(train_shards_raw),
                "n_train_shards_excluded": int(n_excluded),
                "n_val_shards_excluded": int(n_val_excluded),
                "n_train_shards": len(train_shards),
                "n_entries": len(train_ds.scrolls),
                "scroll_entry_counts": dict(sorted(Counter(train_ds.scrolls).items())),
                "heldout_blocked_scrolls": sorted(effective_heldout_scrolls),
                "kfold_allowed_scrolls": sorted(kfold_allow_norm),
                "reserved_guard_margin_z": int(eff_margin_z),
                "reserved_guard_verified": True,
                "dual_channel_raw200": bool(cfg.dual_channel_raw200),
                "pure_raw200": bool(cfg.pure_raw200),
                "ch0_dropout": float(cfg.ch0_dropout),
                "ch1_dropout": float(cfg.ch1_dropout),
                "training_disclosure_csv": str(disclosure_csv_path),
            },
        )
    val_ds = DualChannelSlabShardDataset(
        val_shards,
        dual_channel_raw200=cfg.dual_channel_raw200,
        pure_raw200=cfg.pure_raw200,
        include_raw_ct200=need_raw_for_focus,
        inpaint_1ch_invalid=cfg.inpaint_1ch_invalid,
        tile_size=cfg.tile_size,
        train=False,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        min_valid=cfg.min_valid_px,
        seed=cfg.seed,
    )
    sampler = ScrollBalancedSampler(
        train_ds.scrolls,
        num_samples=max(len(train_ds), cfg.batch_size * max(1, int(cfg.grad_accum)) * world_size * 4),
        rank=rank,
        world_size=world_size,
        seed=cfg.seed,
        balance_alpha=cfg.balance_alpha,
        collapse_fragments=cfg.collapse_fragments,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True if is_ddp else False,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    shifted_loaders = {
        sh: DataLoader(
            DualChannelSlabShardDataset(
                val_shards,
                dual_channel_raw200=cfg.dual_channel_raw200,
                pure_raw200=cfg.pure_raw200,
                include_raw_ct200=need_raw_for_focus,
                inpaint_1ch_invalid=cfg.inpaint_1ch_invalid,
                tile_size=cfg.tile_size,
                train=False,
                max_d_off_jitter=0.0,
                fixed_shift=sh,
                p_reverse_polarity=0.0,
                min_valid=cfg.min_valid_px,
                seed=cfg.seed,
            ),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        for sh in (-3.0, 3.0)
    }

    # Load backbone via unified loader (auto zero-init expands 1->2 when dual_channel_raw200=True!)
    if scratch_paranke:
        p_widths = tuple(cfg.paranke_widths) if cfg.paranke_widths is not None else PARANKE_SLIM_WIDTHS
        p_counts = tuple(cfg.paranke_counts) if cfg.paranke_counts is not None else PARANKE_SLIM_COUNTS
        p_dec_counts = (
            tuple(cfg.paranke_decoder_counts)
            if cfg.paranke_decoder_counts is not None
            else PARANKE_SLIM_DECODER_COUNTS
        )
        p_in_ch = int(in_ch_target or 1)
        backbone = ParankeResUNet3D(
            widths=p_widths,
            counts=p_counts,
            decoder_counts=p_dec_counts,
            in_ch=p_in_ch,
            use_checkpoint=cfg.grad_checkpoint,
            norm_type=str(cfg.paranke_norm_type),
        )
        meta = {
            "arch": "paranke_resunet3d_slim",
            "in_ch": p_in_ch,
            "norm_type": str(cfg.paranke_norm_type),
            "input_norm": "dual_mad_raw200" if p_in_ch == 2 else ("raw_ct200" if cfg.pure_raw200 else "fast_mad"),
            "input_depth": 16,
            "widths": p_widths,
            "counts": p_counts,
            "decoder_counts": p_dec_counts,
            "scratch": True,
        }
    elif init_convnext:
        c_in_ch = int(in_ch_target or 1)
        resume_exists = bool(
            cfg.resume and (((out_dir / "latest.pt") if cfg.resume == "auto" else Path(cfg.resume)).is_file())
        )
        backbone = ConvNeXtSlabInkModel(
            model_name=cfg.convnext_model_name,
            pretrained_path=None if resume_exists else cfg.convnext_pretrained,
            input_depth=17,
            in_ch=c_in_ch,
            drop_path_rate=float(cfg.convnext_drop_path),
            init_prior_prob=max(0.05, float(cfg.target_lo)),
            use_fallback_tiny=bool(cfg.convnext_fallback_tiny),
        )
        meta = {
            "arch": "convnext_slab_ink",
            "model_name": cfg.convnext_model_name,
            "in_ch": c_in_ch,
            "input_norm": "dual_mad_raw200" if c_in_ch == 2 else "fast_mad",
            "input_depth": 17,
            "use_fallback_tiny": bool(cfg.convnext_fallback_tiny),
            "convnext_pretrained": cfg.convnext_pretrained,
        }
    else:
        assert cfg.init_ckpt is not None
        backbone, meta = load_any_compliant_backbone(
            cfg.init_ckpt, device="cpu", pad_xy_resnet=16, pad_xy_hybrid7=32, in_ch=in_ch_target, strict=True
        )
    arch = str(meta.get("arch") or meta.get("format") or "koine_6stage_unet")
    eff_in_ch = int(meta.get("in_ch", 2 if cfg.dual_channel_raw200 else 1))
    eff_input_norm = (
        "raw_ct200"
        if cfg.pure_raw200
        else ("dual_mad_raw200" if eff_in_ch == 2 else str(meta.get("input_norm") or "fast_mad"))
    )
    zero_init_expanded = bool(meta.get("zero_init_expanded", False))
    new_ch_idx = int(meta.get("new_ch_idx", 0 if arch.startswith("paranke_") else 1))
    if eff_in_ch == 2 and not cfg.dual_channel_raw200:
        raise ValueError(
            f"Loaded 2-channel checkpoint {cfg.init_ckpt} (in_ch=2), but --dual-channel-raw200 was not enabled!"
        )
    if float(cfg.ch1_scale) <= 0.0 or not math.isfinite(float(cfg.ch1_scale)):
        raise ValueError(f"--ch1-scale must be finite and > 0, got {cfg.ch1_scale!r}")
    if float(cfg.ch1_lr_mult) < 0.0 or not math.isfinite(float(cfg.ch1_lr_mult)):
        raise ValueError(f"--ch1-lr-mult must be finite and >= 0, got {cfg.ch1_lr_mult!r}")
    if int(cfg.ch1_warmup_steps) < 0:
        raise ValueError(f"--ch1-warmup-steps must be >= 0, got {cfg.ch1_warmup_steps!r}")
    if not (0.0 <= float(cfg.ch1_warmup_backbone_mult) <= 1.0):
        raise ValueError(f"--ch1-warmup-backbone-mult must be in [0, 1], got {cfg.ch1_warmup_backbone_mult!r}")

    split_conv: SplitDualInConv3d | None = None
    if eff_in_ch == 2 and (not scratch_paranke) and (not init_convnext):
        split_conv, _ = wrap_backbone_split_dual_conv3d(
            backbone, ch1_scale=cfg.ch1_scale, new_ch_idx=new_ch_idx
        )
    if cfg.grad_checkpoint:
        n_ckpt_blocks = set_grad_checkpoint(backbone, True)
        if is_main:
            print(
                f"[nestor-af] Gradient checkpointing enabled on {n_ckpt_blocks} block(s) ({arch})",
                flush=True,
            )
    if is_ddp and (not cfg.freeze_bn_stats):
        backbone = nn.SyncBatchNorm.convert_sync_batchnorm(backbone)

    if cfg.paranke_masked_gn and (not isinstance(backbone, ParankeResUNet3D) or cfg.paranke_norm_type != "group"):
        raise ValueError(
            f"--paranke-masked-gn requires a ParankeResUNet3D backbone with paranke_norm_type='group' "
            f"(got backbone={type(backbone).__name__}, paranke_norm_type={cfg.paranke_norm_type!r})"
        )

    raw_model = NestorAutoFocusModel(
        focus=focus,
        backbone=backbone,
        arch=arch,
        freeze_focus=(cfg.focus_lr_mult <= 0.0),
        freeze_bn_stats=cfg.freeze_bn_stats,
        read_depth_shift=cfg.read_depth_shift,
        max_read_dz=cfg.max_read_dz,
        pure_raw200=cfg.pure_raw200,
        ch0_dropout=cfg.ch0_dropout,
        ch1_dropout=cfg.ch1_dropout,
        p_af_bypass=cfg.p_af_bypass,
        bypass_af_all=cfg.bypass_af_all,
        use_masked_gn=cfg.paranke_masked_gn,
        p_energy_aug=cfg.p_energy_aug,
        energy_contrast_lo=cfg.energy_contrast_lo,
        energy_contrast_hi=cfg.energy_contrast_hi,
        energy_shift_max=cfg.energy_shift_max,
        energy_mad_noise_max=cfg.energy_mad_noise_max,
    ).to(device)

    # Partition backbone params: separate AdamW param group for `split_conv.new_conv.weight` (`lr * ch1_lr_mult`, `l2_sp = 0.0`)!
    ch1_params: list[nn.Parameter] = [split_conv.new_conv.weight] if split_conv is not None else []
    ch1_ids = {id(p) for p in ch1_params}
    bb_base_params = [p for p in raw_model.backbone.parameters() if p.requires_grad and id(p) not in ch1_ids]
    if scratch_paranke or init_convnext:
        l2_sp_params: list[nn.Parameter] = []
    else:
        l2_sp_params = (
            list(bb_base_params)
            if (split_conv is not None and cfg.l2_sp_exempt_new_ch)
            else (bb_base_params + ch1_params)
        )
    init_l2_sp_params = [p.detach().clone() for p in l2_sp_params]
    effective_l2_sp_weight = 0.0 if (scratch_paranke or init_convnext) else float(cfg.l2_sp_weight)

    ema = ModelEMA(raw_model, decay=cfg.ema_decay)
    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)
        if is_ddp
        else raw_model
    )

    if is_main and teachers:
        t_desc = ", ".join(
            f"{t.name}(arch={t.arch}, norm={t.input_norm}, d={t.input_depth}, ls={t.label_smoothing}, w={t.weight:.2f})"
            for t in teachers
        )
        print(f"[nestor-af] Loaded {len(teachers)} KD teacher(s): {t_desc}", flush=True)

    if init_convnext:
        enc_ids = {id(p) for p in raw_model.backbone.encoder.parameters() if p.requires_grad}
        enc_params = [p for p in bb_base_params if id(p) in enc_ids]
        head_params = [p for p in bb_base_params if id(p) not in enc_ids]
        param_groups: list[dict[str, Any]] = [
            {
                "name": "backbone",
                "params": head_params,
                "lr": cfg.lr,
                "lr_mult": 1.0,
                "weight_decay": cfg.weight_decay,
            },
            {
                "name": "convnext_encoder",
                "params": enc_params,
                "lr": cfg.lr * float(cfg.convnext_encoder_lr_mult),
                "lr_mult": float(cfg.convnext_encoder_lr_mult),
                "weight_decay": cfg.weight_decay,
            },
        ]
    else:
        param_groups = [
            {
                "name": "backbone",
                "params": bb_base_params,
                "lr": cfg.lr,
                "lr_mult": 1.0,
                "weight_decay": cfg.weight_decay,
            }
        ]
    if ch1_params:
        param_groups.append(
            {
                "name": "ch1",
                "params": ch1_params,
                "lr": cfg.lr * float(cfg.ch1_lr_mult),
                "lr_mult": float(cfg.ch1_lr_mult),
                "weight_decay": 0.0 if cfg.l2_sp_exempt_new_ch else cfg.weight_decay,
            }
        )
    if cfg.focus_lr_mult > 0.0:
        f_params = [p for p in raw_model.focus.parameters() if p.requires_grad]
        param_groups.append(
            {
                "name": "focus",
                "params": f_params,
                "lr": cfg.lr * cfg.focus_lr_mult,
                "lr_mult": cfg.focus_lr_mult,
                "weight_decay": cfg.weight_decay,
            }
        )
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)

    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = amp_map[cfg.amp_dtype]
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # Build cached blank papyrus slabs on rank 0 once for live FP tracking
    blank_slabs: list[tuple[torch.Tensor, torch.Tensor]] = []
    if is_main and cfg.blank_crop_dir and cfg.eval_cache_dir and Path(cfg.blank_crop_dir).is_dir():
        try:
            blank_slabs = build_cached_blank_slabs(
                Path(cfg.blank_crop_dir),
                Path(cfg.eval_cache_dir),
                raw_model.focus,
                device,
                read_depth_shift=cfg.read_depth_shift,
                max_read_dz=cfg.max_read_dz,
                max_total_slabs=cfg.max_blank_slabs,
                dual_channel_raw200=(eff_in_ch == 2),
                pure_raw200=cfg.pure_raw200,
                inpaint_1ch_invalid=cfg.inpaint_1ch_invalid,
                bypass_af=cfg.bypass_af_all,
            )
            print(
                f"[nestor-af] Prepared {len(blank_slabs)} live PHerc0800_blank slabs "
                f"({arch}, in_ch={eff_in_ch}, norm={eff_input_norm}, freeze_bn={cfg.freeze_bn_stats})",
                flush=True,
            )
        except Exception as e:
            print(f"[nestor-af] Warning: skipping live PHerc0800_blank monitor ({e})", flush=True)

    step = 0
    epoch = 0
    best_select = -1.0
    if cfg.resume:
        rp = (out_dir / "latest.pt") if cfg.resume == "auto" else Path(cfg.resume)
        if rp.is_file():
            ck = torch.load(str(rp), map_location="cpu", weights_only=False)
            raw_model.load_state_dict(
                unfuse_split_dual_conv_in_state_dict(ck["state_dict"], raw_model),
                strict=True,
            )
            if "ema_state_dict" in ck:
                ema.load_state_dict(
                    unfuse_split_dual_conv_in_state_dict(ck["ema_state_dict"], ema.ema)
                )
            if "optimizer" in ck:
                optimizer.load_state_dict(ck["optimizer"])
            step = int(ck.get("step", 0))
            epoch = int(ck.get("epoch", 0))
            best_select = float(ck.get("best_select", -1.0))
            prev_cfg = ck.get("config") or {}
            prev_kd = prev_cfg.get("kd_mode")
            if prev_kd is not None and str(prev_kd) != str(cfg.kd_mode) and float(cfg.w_kd) > 0.0:
                raise ValueError(
                    f"Resume KD mode mismatch: checkpoint {rp} was trained with kd_mode={prev_kd!r}, "
                    f"but current config has kd_mode={cfg.kd_mode!r}. Pass --kd-mode {prev_kd} explicitly to resume."
                )

    stop_requested = {"flag": False}
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop_requested.__setitem__("flag", True))

    def _save_ckpt(
        name: str,
        val_metrics: dict[str, Any] | None = None,
        export_st: bool = False,
        export_st_name: str = "best_nestor.safetensors",
    ) -> None:
        if not is_main:
            return
        p = out_dir / name
        tmp = p.with_name(f".{name}.{os.getpid()}.tmp")
        torch.save(
            {
                "step": step,
                "epoch": epoch,
                "arch": arch,
                "in_ch": eff_in_ch,
                "scratch_paranke": bool(scratch_paranke),
                "init_convnext": bool(init_convnext),
                "effective_l2_sp_weight": float(effective_l2_sp_weight),
                "input_norm": eff_input_norm,
                "label_smoothing": float(2.0 * cfg.target_lo) if (scratch_paranke or init_convnext) else None,
                "init_ckpt": cfg.init_ckpt,
                "best_select": best_select,
                "state_dict": fuse_split_dual_conv_in_state_dict(raw_model.state_dict(), raw_model),
                "ema_state_dict": fuse_split_dual_conv_in_state_dict(ema.state_dict(), ema.ema),
                "optimizer": optimizer.state_dict(),
                "val_metrics": val_metrics or {},
                "config": asdict(cfg),
            },
            tmp,
        )
        os.replace(tmp, p)
        if export_st:
            export_ls = float(2.0 * cfg.target_lo) if (scratch_paranke or init_convnext) else None
            st_path = out_dir / export_st_name
            n_k = export_nestor_safetensors(
                ema.ema.backbone,
                arch,
                st_path,
                in_ch=eff_in_ch,
                input_norm=eff_input_norm,
                label_smoothing=export_ls,
            )
            print(
                f"[nestor-af] Exported {n_k}-key drop-in safetensors (in_ch={eff_in_ch}, norm={eff_input_norm}) "
                f"-> {st_path}",
                flush=True,
            )

    def _write_status(state: str, extra: dict[str, Any] | None = None) -> None:
        if not is_main:
            return
        sel_fields = _status_select_metric_fields(best_select, best_val, last_val)
        payload: dict[str, Any] = {
            "status": state,
            "planned": int(cfg.max_steps),
            "done_now": int(step),
            "step": int(step),
            "arch": arch,
            **sel_fields,
            "updated_utc": _utc_now(),
        }
        if extra:
            payload.update(extra)
        _atomic_write_json(out_dir / "status.json", payload)
        if cfg.rc_out_dir:
            _atomic_write_json(Path(cfg.rc_out_dir) / "status.json", payload)

    log_fp = open(out_dir / "train.log", "a", encoding="utf-8") if is_main else None
    step0_val: dict[str, Any] = {}
    last_val: dict[str, Any] = {}
    best_val: dict[str, Any] = {}
    t_start = time.time()

    try:
        if step == 0:
            if is_main:
                step0_val = evaluate_nestor_af(
                    ema.ema, val_loader, shifted_loaders, blank_slabs, device,
                    use_amp=use_amp, amp_dtype=amp_dtype, target_lo=cfg.target_lo, target_hi=cfg.target_hi,
                )
                last_val = dict(step0_val)
                _atomic_write_json(out_dir / "step0_baseline.json", step0_val)
                _fsync_log(log_fp, json.dumps({"event": "val", "step": 0, **step0_val}))
                rms_s0 = (
                    f" | ch0_rms={step0_val['ch0_rms']:.5f} ch1_rms={step0_val['ch1_rms']:.5f} "
                    f"new_ch_ratio={100.0 * step0_val['new_ch_ratio']:.2f}%"
                    if "new_ch_ratio" in step0_val
                    else ""
                )
                print(
                    f"[nestor-step0] UNSEEN-1447 auc={step0_val.get('val_auc_PHerc1447', float('nan')):.4f} "
                    f"shift_mean={step0_val.get('val_auc_PHerc1447_shift_mean', float('nan')):.4f} "
                    f"ap={step0_val.get('val_ap_PHerc1447', float('nan')):.4f} "
                    f"fpr80={100*step0_val.get('val_fpr80_PHerc1447', float('nan')):.1f}% "
                    f"| (in-dist 0841={step0_val.get('val_auc_PHerc0841', float('nan')):.4f}) "
                    f"| blank p85={step0_val.get('blank_raw_p85', float('nan')):.3f} p99={step0_val.get('blank_raw_p99', float('nan')):.3f} >0.5={100*step0_val.get('blank_cal_gt_0.50', float('nan')):.2f}%"
                    f"{rms_s0}",
                    flush=True,
                )
                if (
                    cfg.save_step0_best
                    and (not scratch_paranke)
                    and (not init_convnext)
                    and math.isfinite(step0_val.get("select_metric", float("nan")))
                    and (not cfg.dual_channel_raw200 or blank_fp_gate(step0_val, threshold=cfg.max_blank_p99))
                ):
                    best_select = float(step0_val["select_metric"])
                    best_val = dict(step0_val)
                    _save_ckpt("best.pt", step0_val, export_st=True)
            if is_ddp:
                dist.barrier()

        _write_status("running", {"step0_val": step0_val})
        span_t = max(cfg.target_hi - cfg.target_lo, 1e-4)
        blank_neg_weight_eff = effective_blank_neg_weight(cfg)
        grad_accum = int(cfg.grad_accum)
        if grad_accum < 1:
            raise ValueError(f"--grad-accum must be >= 1, got {grad_accum}")
        dual_input_checked = False
        dual_update_checked = False
        dual_update_probe_steps = 0
        fail_fast_triggered = False
        micro_step = 0
        acc_losses: dict[str, float] = {k: 0.0 for k in ("tot", "bd", "hn", "rev", "blk", "chi", "kd")}
        optimizer.zero_grad(set_to_none=True)

        while step < cfg.max_steps and not stop_requested["flag"] and not fail_fast_triggered:
            sampler.set_epoch(epoch)
            model.train()
            for batch in train_loader:
                if step >= cfg.max_steps or stop_requested["flag"] or fail_fast_triggered:
                    break

                if micro_step == 0:
                    base_lr = _cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
                    in_ch1_warmup = bool(ch1_params and cfg.ch1_warmup_steps > 0 and step < cfg.ch1_warmup_steps)
                    bb_warm_mult = float(cfg.ch1_warmup_backbone_mult) if in_ch1_warmup else 1.0
                    for pg in optimizer.param_groups:
                        if pg.get("name") == "ch1":
                            pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0))
                        else:
                            pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0)) * bb_warm_mult
                    acc_losses = {k: 0.0 for k in ("tot", "bd", "hn", "rev", "blk", "chi", "kd")}

                x = batch["x"].to(device, non_blocking=True)
                y_ink = batch["y_ink"].to(device, non_blocking=True)
                valid = batch["valid_mask"].to(device, non_blocking=True)
                ct_valid = batch["ct_valid_mask"].to(device, non_blocking=True) if "ct_valid_mask" in batch else valid
                hard_neg = batch["hard_neg_mask"].to(device, non_blocking=True)
                air_crack = batch["air_crack_mask"].to(device, non_blocking=True)
                crack_rim = batch["crack_rim_mask"].to(device, non_blocking=True) if "crack_rim_mask" in batch else None
                is_blank_tile = batch["is_blank_tile"].to(device, non_blocking=True)
                is_rev = batch["is_reversed"].to(device, non_blocking=True)

                if cfg.dual_channel_raw200 and cfg.require_dual_channel_update and not dual_input_checked:
                    probe_stats = dual_channel_input_stats(x)
                    if probe_stats["input_ch0_rms"] > 1.0e-8 or probe_stats["input_ch1_rms"] > 1.0e-8:
                        input_stats = assert_dual_channel_input_active(x)
                        dual_input_checked = True
                        if is_main:
                            print(
                                "[nestor-af] dual-channel input active "
                                f"ch0_rms={input_stats['input_ch0_rms']:.6g} "
                                f"ch1_rms={input_stats['input_ch1_rms']:.6g} "
                                f"absdiff={input_stats['input_ch1_ch0_absdiff']:.6g}",
                                flush=True,
                            )

                fwd_mask = ~is_rev.view(-1, 1, 1, 1)
                eff_valid = valid.bool() & fwd_mask
                rev_valid = valid.bool() & (~fwd_mask)
                blank_tile_mask = is_blank_tile.bool().view(-1, 1, 1, 1) & eff_valid

                want_chiral_rev = cfg.w_chiral_margin > 0.0
                is_final_micro = (micro_step + 1) >= grad_accum
                sync_ctx = model.no_sync() if (is_ddp and not is_final_micro) else contextlib.nullcontext()
                with sync_ctx:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        outputs = model(x, return_chiral_rev=want_chiral_rev, ok_mask=ct_valid.squeeze(1) if cfg.paranke_masked_gn else None)
                        raw_l = outputs["ink_logit_raw"].float()
                        rev_l_paired = outputs.get("ink_logit_rev")
                        if rev_l_paired is not None:
                            rev_l_paired = rev_l_paired.float()
                        y_f = y_ink.float().view_as(raw_l)
                        m_v = eff_valid.view_as(raw_l)

                        # 0. Optional multi-norm teacher KD (computed before BCE/Dice when --pu-safe-loss needs confident teacher bg!)
                        l_kd = raw_l.sum() * 0.0
                        p_teacher_cal: torch.Tensor | None = None
                        if teachers and (cfg.w_kd > 0.0 or cfg.pu_safe_loss):
                            kd_valid_fwd = (
                                (ct_valid.bool() & fwd_mask).view_as(raw_l)
                                if (cfg.kd_on_ignore or cfg.pu_safe_loss)
                                else m_v
                            )
                            kd_out = compute_multi_norm_kd_loss(
                                raw_l,
                                outputs["focused_17"],
                                teachers,
                                valid_fwd_mask=kd_valid_fwd,
                                is_blank_tile=is_blank_tile,
                                target_lo=cfg.target_lo,
                                target_hi=cfg.target_hi,
                                device=device,
                                use_amp=use_amp,
                                amp_dtype=amp_dtype,
                                teacher_temp=cfg.teacher_temp,
                                teacher_fusion=cfg.teacher_fusion,
                                kd_mode=cfg.kd_mode,
                                return_teacher_prob=bool(cfg.pu_safe_loss),
                                ct_valid_mask=(ct_valid if cfg.peel_void_mode else None),
                                min_gn_teacher_cov=float(cfg.min_gn_teacher_cov),
                            )
                            if cfg.pu_safe_loss:
                                assert isinstance(kd_out, tuple)
                                l_kd_raw, p_teacher_cal = kd_out
                                l_kd = l_kd_raw if cfg.w_kd > 0.0 else (raw_l.sum() * 0.0)
                            else:
                                assert isinstance(kd_out, torch.Tensor)
                                l_kd = kd_out

                        # 1. Native [target_lo, target_hi] BCE + SoftDice on forward slabs
                        if cfg.pu_safe_loss:
                            m_bce, y_bce, m_dice = build_pu_safe_supervision_masks(
                                m_v=m_v,
                                y_f=y_f,
                                ct_valid=ct_valid.bool().view_as(raw_l),
                                fwd_mask=fwd_mask,
                                is_blank_tile=is_blank_tile.bool(),
                                p_teacher_cal=p_teacher_cal,
                                pu_bg_thresh=float(cfg.pu_bg_thresh),
                            )
                        else:
                            m_bce, y_bce, m_dice = m_v, y_f, m_v

                        if m_bce.any():
                            y_sm = cfg.target_lo + span_t * y_bce
                            l_bce = F.binary_cross_entropy_with_logits(raw_l[m_bce], y_sm[m_bce])
                        else:
                            l_bce = raw_l.sum() * 0.0
                        if m_dice.any() and float(y_f[m_dice].sum().item()) >= 1.0:
                            sig_p = torch.sigmoid(raw_l)
                            if cfg.smooth_dice:
                                p_lin = (F.softplus(sig_p - cfg.target_lo, beta=32.0) / span_t).clamp(0.0, 1.0)
                            else:
                                p_lin = ((sig_p - cfg.target_lo) / span_t).clamp(0.0, 1.0)
                            mf = m_dice.float()
                            inter = (p_lin * y_f * mf).sum()
                            denom = (p_lin * mf).sum() + (y_f * mf).sum()
                            l_dice = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)
                        else:
                            l_dice = raw_l.sum() * 0.0
                        l_bd = l_bce + cfg.w_dice * l_dice

                        # 2. Top-20% hard-negative crack/blank Brier excess above target_lo
                        if cfg.hard_neg_air_only:
                            hn_m = (air_crack.bool().view_as(raw_l) | blank_tile_mask.view_as(raw_l)) & m_v
                        else:
                            hn_m = hard_neg.bool().view_as(raw_l) & m_v
                        if hn_m.any() and cfg.w_hard_neg > 0.0:
                            ex = (torch.sigmoid(raw_l[hn_m]) - cfg.target_lo).clamp_min(0.0)
                            k_top = min(ex.numel(), max(64, int(0.20 * ex.numel())))
                            l_hn = (torch.topk(ex, k_top, sorted=False).values ** 2).mean()
                        else:
                            l_hn = raw_l.sum() * 0.0

                        # 2b. Explicit crack-rim (ct_min5 < 50) hard-negative suppression on forward non-ink pixels
                        if crack_rim is not None and cfg.w_crack_rim_neg > 0.0:
                            cr_m = crack_rim.bool().view_as(raw_l) & m_v & (y_f < 0.5)
                            if cr_m.any():
                                l_cr_bce = F.binary_cross_entropy_with_logits(
                                    raw_l[cr_m], torch.full_like(raw_l[cr_m], cfg.target_lo)
                                )
                                ex_cr = (torch.sigmoid(raw_l[cr_m]) - cfg.target_lo).clamp_min(0.0)
                                k_cr = min(ex_cr.numel(), max(64, int(0.25 * ex_cr.numel())))
                                l_cr_top = (torch.topk(ex_cr, k_cr, sorted=False).values ** 2).mean()
                                l_crack_rim = l_cr_bce + 2.0 * l_cr_top
                            else:
                                l_crack_rim = raw_l.sum() * 0.0
                        else:
                            l_crack_rim = raw_l.sum() * 0.0

                        # 3. Reversed-slab chirality suppression (keeps verso dark at calibrated target_lo!)
                        rm_v = rev_valid.view_as(raw_l)
                        if rm_v.any() and (cfg.w_rev_blank > 0.0 or blank_neg_weight_eff > 0.0):
                            ex_r = (torch.sigmoid(raw_l[rm_v]) - cfg.target_lo).clamp_min(0.0)
                            k_r = min(ex_r.numel(), max(64, int(0.20 * ex_r.numel())))
                            l_rev = (torch.topk(ex_r, k_r, sorted=False).values ** 2).mean()
                            if blank_neg_weight_eff > 0.0:
                                l_rev = l_rev + 0.5 * F.binary_cross_entropy_with_logits(
                                    raw_l[rm_v], torch.full_like(raw_l[rm_v], cfg.target_lo)
                                )
                        else:
                            l_rev = raw_l.sum() * 0.0

                        # 3b. Explicit blank-papyrus tile calibration & peak suppression (ls=0.5 anchor!)
                        bm_v = blank_tile_mask.view_as(raw_l)
                        if bm_v.any() and blank_neg_weight_eff > 0.0:
                            l_blank_bce = F.binary_cross_entropy_with_logits(
                                raw_l[bm_v], torch.full_like(raw_l[bm_v], cfg.target_lo)
                            )
                            ex_b = (torch.sigmoid(raw_l[bm_v]) - cfg.target_lo).clamp_min(0.0)
                            k_b = min(ex_b.numel(), max(64, int(0.20 * ex_b.numel())))
                            l_blank_top = (torch.topk(ex_b, k_b, sorted=False).values ** 2).mean()
                            l_blank = l_blank_bce + 2.0 * l_blank_top
                        else:
                            l_blank = raw_l.sum() * 0.0

                        # 3c. Explicit recto-vs-verso chiral margin on forward ink tiles (single fused DDP forward!)
                        l_chiral = raw_l.sum() * 0.0
                        if want_chiral_rev and rev_l_paired is not None:
                            # Always tie rev_l_paired into graph with 0.0*sum so DDP never sees unused outputs on all-blank ranks
                            l_chiral = rev_l_paired.sum() * 0.0
                            if m_v.any():
                                pos_rows = ((y_f > 0.5) & m_v).flatten(1).any(dim=1)
                                if pos_rows.any():
                                    fwd_l_pos = raw_l[pos_rows]
                                    rev_l_pos = rev_l_paired[pos_rows]
                                    m_pos_ink = (y_f[pos_rows] > 0.5) & m_v[pos_rows]
                                    m_pos_val = m_v[pos_rows]
                                    l_margin = F.relu(
                                        float(cfg.chiral_margin_m) - (fwd_l_pos[m_pos_ink] - rev_l_pos[m_pos_ink])
                                    ).mean()
                                    l_rev_cal = F.binary_cross_entropy_with_logits(
                                        rev_l_pos[m_pos_val], torch.full_like(rev_l_pos[m_pos_val], cfg.target_lo)
                                    )
                                    l_chiral = l_chiral + l_margin + 0.5 * l_rev_cal

                        # (l_kd already computed in step 0 above)

                        loss = (
                            cfg.w_bce_dice * l_bd
                            + cfg.w_hard_neg * l_hn
                            + cfg.w_crack_rim_neg * l_crack_rim
                            + cfg.w_rev_blank * l_rev
                            + blank_neg_weight_eff * l_blank
                            + cfg.w_chiral_margin * l_chiral
                            + cfg.w_kd * l_kd
                        )

                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss ({loss.item()}) at step {step}")

                    loss_scaled = loss / float(grad_accum) if grad_accum > 1 else loss
                    if scaler.is_enabled():
                        scaler.scale(loss_scaled).backward()
                    else:
                        loss_scaled.backward()

                acc_losses["tot"] += float(loss.detach().item()) / float(grad_accum)
                acc_losses["bd"] += float(l_bd.detach().item()) / float(grad_accum)
                acc_losses["hn"] += float(l_hn.detach().item()) / float(grad_accum)
                acc_losses["rev"] += float(l_rev.detach().item()) / float(grad_accum)
                acc_losses["blk"] += float(l_blank.detach().item()) / float(grad_accum)
                acc_losses["chi"] += float(l_chiral.detach().item()) / float(grad_accum)
                acc_losses["kd"] += float(l_kd.detach().item()) / float(grad_accum)
                micro_step += 1
                if not is_final_micro:
                    continue

                dual_ch1_pre_step: torch.Tensor | None = None
                check_dual_step = bool(
                    cfg.dual_channel_raw200
                    and cfg.require_dual_channel_update
                    and split_conv is not None
                    and (not dual_update_checked)
                )
                if check_dual_step and split_conv is not None:
                    dual_ch1_pre_step = split_conv.new_conv.weight.detach().clone()

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                    )
                    optimizer.step()

                if check_dual_step:
                    dual_update_probe_steps += 1
                    if split_conv is None or dual_ch1_pre_step is None:
                        raise RuntimeError("Dual-channel update guard could not locate SplitDualInConv3d")
                    new_w_param = split_conv.new_conv.weight
                    g1 = new_w_param.grad
                    g1_l1 = float(g1.detach().abs().sum().item()) if (g1 is not None and bool(torch.isfinite(g1).all().item())) else 0.0
                    delta = float((new_w_param.detach() - dual_ch1_pre_step).abs().sum().item())
                    new_ch_drop = cfg.ch0_dropout if split_conv.new_ch_idx == 0 else cfg.ch1_dropout
                    if math.isfinite(delta) and delta > 1.0e-12 and g1_l1 > 1.0e-12:
                        dual_update_checked = True
                        if is_main:
                            print(
                                f"[nestor-af] new-channel (ch{split_conv.new_ch_idx}) update guard passed at step={step + 1} "
                                f"grad_l1={g1_l1:.6g} delta_l1={delta:.6g}",
                                flush=True,
                            )
                    elif dual_update_probe_steps >= 5 or new_ch_drop <= 0.0:
                        raise RuntimeError(
                            f"Dual-channel training produced no new-channel (ch{split_conv.new_ch_idx}) update "
                            f"(grad_l1={g1_l1:.3g}, delta_l1={delta:.3g}). "
                            "Check --dual-channel-raw200, --ch1-lr-mult > 0, and dual-channel wiring."
                        )

                optimizer.zero_grad(set_to_none=True)
                micro_step = 0

                # Decoupled L2-SP elastic tether toward pretrained weights theta_0!
                # `conv_ch1` is completely excluded from `l2_sp_params` when `l2_sp_exempt_new_ch=True`!
                if effective_l2_sp_weight > 0.0 and bb_warm_mult > 0.0:
                    l2sp_alpha = min(0.05, (base_lr * bb_warm_mult) * effective_l2_sp_weight)
                    with torch.no_grad():
                        for p, p0 in zip(l2_sp_params, init_l2_sp_params):
                            p.add_(p0 - p, alpha=l2sp_alpha)

                ema.update(raw_model)
                step += 1

                if is_ddp:
                    sf_t = torch.tensor([1 if stop_requested["flag"] else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(sf_t, op=dist.ReduceOp.MAX)
                    if int(sf_t.item()) > 0:
                        stop_requested["flag"] = True

                if is_main and (step % cfg.log_every == 0 or step == cfg.max_steps):
                    live_rms = compute_dual_stem_rms(raw_model.backbone)
                    rec = {
                        "step": step,
                        "lr": round(base_lr * bb_warm_mult, 7),
                        "lr_ch1": round(base_lr * float(cfg.ch1_lr_mult), 7) if ch1_params else 0.0,
                        "tot": round(float(acc_losses["tot"]), 5),
                        "bd": round(float(acc_losses["bd"]), 5),
                        "hn": round(float(acc_losses["hn"]), 5),
                        "rev": round(float(acc_losses["rev"]), 5),
                        "blk": round(float(acc_losses["blk"]), 5),
                        "chi": round(float(acc_losses["chi"]), 5),
                        "kd": round(float(acc_losses["kd"]), 5),
                        **live_rms,
                        "elapsed_s": round(time.time() - t_start, 2),
                    }
                    _fsync_log(log_fp, json.dumps(rec))
                    rms_tr = (
                        f" ch0_rms={live_rms['ch0_rms']:.5f} ch1_rms={live_rms['ch1_rms']:.5f}"
                        f" new_ch_ratio={100.0 * live_rms['new_ch_ratio']:.2f}%"
                        if live_rms
                        else ""
                    )
                    print(
                        f"[nestor-af] step={step}/{cfg.max_steps} lr={rec['lr']:.2e} "
                        f"tot={rec['tot']:.4f} bd={rec['bd']:.4f} hn={rec['hn']:.4f} "
                        f"rev={rec['rev']:.4f} blk={rec['blk']:.4f} chi={rec['chi']:.4f} "
                        f"kd={rec['kd']:.4f}{rms_tr} ({rec['elapsed_s']:.0f}s)",
                        flush=True,
                    )
                    _write_status("running", {"last_train": rec})

                if step % cfg.val_every == 0 or step == cfg.max_steps:
                    if is_main:
                        last_val = evaluate_nestor_af(
                            ema.ema, val_loader, shifted_loaders, blank_slabs, device,
                            use_amp=use_amp, amp_dtype=amp_dtype, target_lo=cfg.target_lo, target_hi=cfg.target_hi,
                        )
                        _fsync_log(log_fp, json.dumps({"event": "val", "step": step, **last_val}))
                        rms_v = (
                            f" | ch0_rms={last_val['ch0_rms']:.5f} ch1_rms={last_val['ch1_rms']:.5f} "
                            f"new_ch_ratio={100.0 * last_val['new_ch_ratio']:.2f}%"
                            if "new_ch_ratio" in last_val
                            else ""
                        )
                        print(
                            f"[val step={step}] UNSEEN-1447 auc={last_val.get('val_auc_PHerc1447', float('nan')):.4f} "
                            f"shift_mean={last_val.get('val_auc_PHerc1447_shift_mean', float('nan')):.4f} "
                            f"ap={last_val.get('val_ap_PHerc1447', float('nan')):.4f} "
                            f"fpr80={100*last_val.get('val_fpr80_PHerc1447', float('nan')):.1f}% "
                            f"| (in-dist 0841={last_val.get('val_auc_PHerc0841', float('nan')):.4f}) "
                            f"| blank p85={last_val.get('blank_raw_p85', float('nan')):.3f} p99={last_val.get('blank_raw_p99', float('nan')):.3f} >0.5={100*last_val.get('blank_cal_gt_0.50', float('nan')):.2f}%"
                            f"{rms_v}",
                            flush=True,
                        )
                        sel = float(last_val.get("select_metric", float("nan")))
                        if (
                            math.isfinite(sel)
                            and sel > best_select
                            and (not cfg.dual_channel_raw200 or blank_fp_gate(last_val, threshold=cfg.max_blank_p99))
                        ):
                            best_select = sel
                            best_val = dict(last_val)
                            _save_ckpt("best.pt", last_val, export_st=True)
                        if (
                            cfg.fail_fast_step > 0
                            and step >= cfg.fail_fast_step
                            and (not math.isfinite(sel) or sel < float(cfg.fail_fast_min_auc))
                        ):
                            fail_fast_triggered = True
                            msg = (
                                f"[FAIL-FAST] step={step} >= {cfg.fail_fast_step}: "
                                f"select_metric={sel:.5f} < fail_fast_min_auc={cfg.fail_fast_min_auc:.4f}. "
                                "Stopping early to avoid wasting GPU hours on a stalled run."
                            )
                            print(msg, flush=True)
                            _fsync_log(log_fp, json.dumps({"event": "fail_fast", "step": step, "select_metric": sel, "min_auc": float(cfg.fail_fast_min_auc)}))
                        _write_status("running", {"last_val": last_val, "best_val": best_val})
                    if is_ddp:
                        ff_t = torch.tensor([1 if fail_fast_triggered else 0], device=device, dtype=torch.int32)
                        dist.all_reduce(ff_t, op=dist.ReduceOp.MAX)
                        if int(ff_t.item()) > 0:
                            fail_fast_triggered = True
                        dist.barrier()
                    model.train()
                    if fail_fast_triggered:
                        break

                if step % cfg.save_every == 0 or step == cfg.max_steps:
                    _save_ckpt("latest.pt", last_val, export_st=False)
            epoch += 1

        _save_ckpt(
            "latest.pt",
            last_val,
            export_st=bool(cfg.export_final_safetensors) and (not fail_fast_triggered),
            export_st_name="final_nestor.safetensors",
        )
        sel_fields_final = _status_select_metric_fields(best_select, best_val, last_val)
        final_summary = {
            "arch": arch,
            "in_ch": eff_in_ch,
            "scratch_paranke": bool(scratch_paranke),
            "init_convnext": bool(init_convnext),
            "convnext_pretrained": cfg.convnext_pretrained,
            "convnext_encoder_lr_mult": float(cfg.convnext_encoder_lr_mult) if init_convnext else None,
            "effective_l2_sp_weight": float(effective_l2_sp_weight),
            "input_norm": eff_input_norm,
            "pure_raw200": bool(cfg.pure_raw200),
            "ch0_dropout": float(cfg.ch0_dropout),
            "ch1_dropout": float(cfg.ch1_dropout),
            "zero_init_expanded": zero_init_expanded,
            "new_ch_idx": new_ch_idx,
            "grad_checkpoint": bool(cfg.grad_checkpoint),
            "dual_channel_input_guard_passed": bool(dual_input_checked) if cfg.dual_channel_raw200 else None,
            "dual_channel_update_guard_passed": bool(dual_update_checked) if (cfg.dual_channel_raw200 and split_conv is not None) else None,
            "effective_blank_neg_weight": float(blank_neg_weight_eff),
            "max_blank_p99_target": float(cfg.max_blank_p99),
            "init_ckpt": cfg.init_ckpt,
            "steps_completed": step,
            "best_unseen_1447_shift_mean": sel_fields_final["best_unseen_1447_auc"],
            "best_select_metric": sel_fields_final["best_select_metric"],
            "select_metric_source": sel_fields_final["select_metric_source"],
            "step0_baseline": step0_val,
            "best_val": best_val,
            "last_val": last_val,
            "best_safetensors": str(out_dir / "best_nestor.safetensors"),
            "best_safetensors_exists": (out_dir / "best_nestor.safetensors").is_file(),
            "final_safetensors": str(out_dir / "final_nestor.safetensors") if cfg.export_final_safetensors else None,
            "final_safetensors_exists": (out_dir / "final_nestor.safetensors").is_file() if cfg.export_final_safetensors else False,
            "training_disclosure_csv": str(disclosure_csv_path),
        }
        if is_main:
            final_summary["fail_fast_triggered"] = bool(fail_fast_triggered)
            _atomic_write_json(out_dir / "final_summary.json", final_summary)
            _write_status(
                "fail_fast" if fail_fast_triggered else ("preempted" if stop_requested["flag"] else "completed"),
                {"best_val": best_val, "fail_fast_triggered": bool(fail_fast_triggered)},
            )
        if fail_fast_triggered:
            raise SystemExit(2)
        return final_summary
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        if log_fp is not None:
            log_fp.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def parse_args(argv: list[str] | None = None) -> TrainNestorAFConfig:
    ap = argparse.ArgumentParser(description="DDP (1..8xA800) AutoFocus3D fine-tuner for NestorResNet3DFPN / NestorHybrid7UNet")
    ap.add_argument("--py-overlay", default=os.environ.get("VESUVIUS_PY_OVERLAY", ""), help="Optional Python site-packages overlay directory")
    ap.add_argument("--init-ckpt", default=None, help="Pretrained student checkpoint (omit for --paranke-slim scratch mode)")
    ap.add_argument("--paranke-slim", action="store_true", help="Train five-level slim ParankeResUNet3D (compact_w32_decoder2, 31.5M) from scratch with KD teachers")
    ap.add_argument("--paranke-widths", default=None, help="Optional comma-separated 5 Paranke stage widths for scratch KD (implies --paranke-slim)")
    ap.add_argument("--paranke-counts", default=None, help="Optional comma-separated 5 Paranke encoder block counts for scratch KD (implies --paranke-slim)")
    ap.add_argument("--paranke-decoder-counts", default=None, help="Optional comma-separated 4 Paranke decoder block counts for scratch KD (implies --paranke-slim)")
    ap.add_argument("--paranke-norm-type", default="group", choices=["group", "batch"], help="3D normalization layer for scratch ParankeResUNet3D ('group' or 'batch')")
    ap.add_argument("--paranke-masked-gn", action="store_true", help="Pass valid-pixel ok_mask into MaskedGroupNorm3d during Paranke training/val")
    ap.add_argument("--convnext-pretrained", default=None, help="Pretrained ImageNet-22k ConvNeXt .safetensors/.pt path to build ConvNeXtSlabInkModel (Family #3)")
    ap.add_argument("--convnext-model-name", default=DEFAULT_CONVNEXT_MODEL_NAME, help="timm ConvNeXt model name for --convnext-pretrained")
    ap.add_argument("--convnext-drop-path", type=float, default=0.15, help="Drop-path rate for ConvNeXtSlabInkModel encoder")
    ap.add_argument("--convnext-encoder-lr-mult", type=float, default=0.30, help="LR multiplier for pretrained ConvNeXt encoder vs scratch 3D stem + FPN decoder")
    ap.add_argument("--convnext-fallback-tiny", action="store_true", help="Use tiny fallback ConvNeXt backbone for offline CPU unit tests")
    ap.add_argument("--focus-ckpt", default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "runs/koine_af_s1_v2_full/latest.pt"))
    ap.add_argument("--train-dir", default=None, help="Comma-separated shard directories and/or .tar archives")
    ap.add_argument("--shard-tars", nargs="+", action="append", default=None, help="Modular shard .tar / dir paths (repeatable or comma-separated)")
    ap.add_argument("--exclude-shard-patterns", nargs="+", action="append", default=None, help="Substring or glob patterns to exclude from train shards")
    ap.add_argument("--val-exclude-patterns", nargs="+", action="append", default=None, help="Optional substring or glob patterns to exclude from val shards (e.g. Fold-B anti-leak)")
    ap.add_argument("--kfold-allow-scrolls", nargs="+", action="append", default=None, help="Explicit opt-in non-reserved scrolls to remove from soft HELDOUT_SCROLLS (ReservedZGuard ALWAYS enforced!)")
    ap.add_argument("--reserved-margin-z", type=int, default=0, help="Extra Z safety margin below z_reserved_start enforced by assert_shard_npz_allowed (default 0; pass 256 for Wave-22B)")
    ap.add_argument("--val-dir", required=True, help="Validation shard directory or .tar archive")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rc-out-dir", default=None)
    ap.add_argument("--no-auto-ddp", action="store_true")
    ap.add_argument("--blank-crop-dir", default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "eval_crops/pherc0800_blank"))
    ap.add_argument("--eval-cache-dir", default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "eval_crops"))
    ap.add_argument("--no-blank-monitor", action="store_true")
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--balance-alpha", type=float, default=0.0, help="Scroll sampling temp (0.0=uniform, 0.5=sqrt)")
    ap.add_argument("--collapse-fragments", action="store_true", help="Collapse Frag1..Frag6 into one sampling bucket")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps per optimizer update (default 1)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fail-fast-step", type=int, default=0, help="Optional fail-fast convergence guard step (0=disabled)")
    ap.add_argument("--fail-fast-min-auc", type=float, default=0.0, help="Fail-fast minimum val select_metric at >= --fail-fast-step")
    ap.add_argument("--warmup-steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--focus-lr-mult", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--l2-sp-weight", type=float, default=50.0)
    ap.add_argument("--unfreeze-bn-stats", action="store_true", help="Update BN running stats (uses SyncBN in DDP)")
    ap.add_argument(
        "--read-depth-shift",
        type=float,
        default=1.0,
        help="AutoFocus3D read-depth offset in voxels (Wave-18 launches MUST pass 0.5 to match PeelFirst v9_champ!)",
    )
    ap.add_argument("--max-read-dz", type=float, default=2.5)
    ap.add_argument("--target-lo", type=float, default=0.25)
    ap.add_argument("--target-hi", type=float, default=0.75)
    ap.add_argument("--max-d-off-jitter", type=float, default=3.5)
    ap.add_argument("--scale-lo", type=float, default=1.0, help="Lower bound of isotropic 3D physical-scale jitter (e.g. 0.88 for 9.362um parity)")
    ap.add_argument("--scale-hi", type=float, default=1.0, help="Upper bound of isotropic 3D physical-scale jitter (e.g. 1.12)")
    ap.add_argument("--p-scale-aug", type=float, default=0.0, help="Probability of isotropic 3D physical-scale jitter (default 0.0 = bit-exact legacy)")
    ap.add_argument("--p-m7-warp", type=float, default=0.0, help="Opt-in probability of smooth 2D M7 height-tracking wobble dh(y,x) during training (default 0.0)")
    ap.add_argument("--m7-warp-amp", type=float, default=0.0, help="Opt-in max amplitude in voxels of 2D M7 height-tracking wobble dh(y,x) (default 0.0; e.g. 1.8)")
    ap.add_argument("--p-edge-dropout", type=float, default=0.0, help="Opt-in probability of reflect_edt sheet-edge boundary cutout augmentation (default 0.0; e.g. 0.25)")
    ap.add_argument("--peel-void-mode", action="store_true", help="Realistic PeelFirst void-sea dropout (keep_frac 0.22-0.92, 100%% production inpaint6) when --p-edge-dropout > 0")
    ap.add_argument("--p-af-bypass", type=float, default=0.0, help="Opt-in Cross-Focus Teacher-Student AF bypass prob for student during training (teachers stay AF-centered; default 0.0)")
    ap.add_argument("--no-af-refocus", action="store_true", help="Peel-native focus=None mode: bypass AutoFocus3D in train, val, and blank-slab eval (exact production PeelFirst parity)")
    ap.add_argument("--w-crack-rim-neg", type=float, default=0.0, help="Extra BCE + top-25%% Brier suppression on ct_min5 < 50 crack-rim non-ink pixels")
    ap.add_argument("--p-reverse-polarity", type=float, default=0.25)
    ap.add_argument("--p-vctomo-aug", type=float, default=0.45)
    ap.add_argument("--p-fresnel-psf-aug", type=float, default=0.30)
    ap.add_argument("--p-crack-aug", type=float, default=0.0)
    ap.add_argument(
        "--p-intensity-aug",
        type=float,
        default=0.50,
        help="Probability of chirality-preserving CT intensity/contrast aug (default 0.50; set 0.0/0.15 for pure raw_ct200)",
    )
    ap.add_argument(
        "--p-energy-aug",
        type=float,
        default=0.0,
        help="Opt-in probability of student-only cross-energy low-contrast/shift CT aug (default 0.0; e.g. 0.50 for 88<->113/116 keV)",
    )
    ap.add_argument("--energy-contrast-lo", type=float, default=0.78, help="Lower contrast scale bound for --p-energy-aug (default 0.78)")
    ap.add_argument("--energy-contrast-hi", type=float, default=1.15, help="Upper contrast scale bound for --p-energy-aug (default 1.15)")
    ap.add_argument("--energy-shift-max", type=float, default=12.0, help="Max +/- CT intensity shift (0..255 units) for --p-energy-aug (default 12.0)")
    ap.add_argument("--energy-mad-noise-max", type=float, default=0.08, help="Max additive MAD-unit noise std on fast_mad for --p-energy-aug (default 0.08)")
    ap.add_argument("--min-gn-teacher-cov", type=float, default=0.80, help="Min ct_valid coverage required to include 16-slice GroupNorm teachers in peel_void_mode (default 0.80)")
    ap.add_argument("--w-bce-dice", type=float, default=1.0)
    ap.add_argument("--w-dice", type=float, default=0.25)
    ap.add_argument("--w-hard-neg", type=float, default=1.5)
    ap.add_argument("--w-rev-blank", type=float, default=0.40)
    ap.add_argument("--blank-neg-weight", type=float, default=0.0, help="Explicit blank-papyrus tile ls=0.5 BCE + top-20%% excess penalty")
    ap.add_argument("--dual-blank-neg-weight", type=float, default=0.0, help="Optional fallback blank penalty used by dual-channel runs when --blank-neg-weight is 0")
    ap.add_argument("--max-blank-p99", type=float, default=0.0, help="Optional blank_raw_p99 ceiling for best-checkpoint selection on dual-channel runs (<=0 disables)")
    ap.add_argument("--allow-zero-dual-channel-update", action="store_true", help="Disable fail-closed initial raw-channel gradient/update guard")
    ap.add_argument("--w-chiral-margin", type=float, default=0.0, help="Explicit recto-vs-verso chiral logit margin loss on ink tiles")
    ap.add_argument("--chiral-margin-m", type=float, default=1.5, help="Target recto-over-verso logit margin on ink pixels")
    ap.add_argument("--hard-neg-air-only", action="store_true", help="Restrict hard-neg Brier strictly to CLASS_AIR_CRACK & blank tiles (not stroke halos)")
    ap.add_argument("--smooth-dice", action="store_true", help="Use smooth softplus32 recalibration in SoftDice (non-zero grad below target_lo)")
    ap.add_argument("--dual-channel-raw200", action="store_true", help="Feed 2-channel [fast_mad, raw_ct.clamp(0,200)/255] with zero-init channel 1")
    ap.add_argument("--pure-raw200", action="store_true", help="Train 1-channel backbone strictly on raw_ct200 (inpaint->clamp(0,200)/255) while AutoFocus3D keeps reading fast_mad")
    ap.add_argument("--inpaint-1ch-invalid", action="store_true", help="Apply 6-iter invalid-border inpainting + zero_invalid=False on 1-ch fast_mad (bit-exact PeelFirst parity on real M7-peeled shards)")
    ap.add_argument("--ch0-dropout", type=float, default=0.0, help="Per-sample probability in train() to zero ch0 (fast_mad) after AutoFocus3D refocus (breaks fast_mad shortcut!)")
    ap.add_argument("--ch1-dropout", type=float, default=0.0, help="Per-sample probability in train() to zero ch1 (raw_ct200) after AutoFocus3D refocus (mutually exclusive with ch0-dropout)")
    ap.add_argument("--no-l2-sp-exempt-new-ch", action="store_true", help="Also pull newly zero-init channel 1 back toward 0 under L2-SP")
    ap.add_argument("--ch1-lr-mult", type=float, default=1.0, help="Separate AdamW LR multiplier on SplitDualInConv3d conv_ch1 (e.g. 10..25 to wake up zero-init raw_ct200)")
    ap.add_argument("--ch1-warmup-steps", type=int, default=0, help="Optional initial steps where backbone/ch0 LR is scaled by --ch1-warmup-backbone-mult while ch1 warms up")
    ap.add_argument("--ch1-warmup-backbone-mult", type=float, default=0.0, help="Backbone LR & L2-SP multiplier during --ch1-warmup-steps (default 0.0 = frozen ch0/backbone)")
    ap.add_argument("--ch1-scale", type=float, default=1.0, help="Optional training multiplier on newly added channel folded cleanly into exported weights on save (keep 1.0 default)")
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing on supported residual blocks (e.g. ParankeResUNet3D for batch_size=4 on 80GB A800)")
    ap.add_argument("--mutually-exclusive-phys-aug", action="store_true", help="Apply at most 1 of Fresnel/vctomo/crack physics augs per sample")
    ap.add_argument("--teacher-ckpts", default=None)
    ap.add_argument("--teacher-weights", default="0.40,0.30,0.30")
    ap.add_argument(
        "--teacher-ls",
        default=None,
        help="Optional comma-separated per-teacher label smoothing (auto: 0.45 if *softloss*, 0.0 other paranke, 0.5 others)",
    )
    ap.add_argument(
        "--teacher-temp",
        type=float,
        default=1.0,
        help="Logit temperature applied to ls=0.0 teachers before sigmoid (default 1.0; e.g. 2.5 for studio_multiscroll_cpt_ema)",
    )
    ap.add_argument(
        "--teacher-fusion",
        default="arith",
        choices=("arith", "geom"),
        help="Multi-teacher probability fusion mode (default 'arith' avoids floor-pixel veto; 'geom' = legacy geometric mean)",
    )
    ap.add_argument(
        "--kd-mode",
        default="prob_bce",
        choices=("prob_bce", "matched_temp"),
        help="KD loss formulation: 'prob_bce' (v10 backward-compatible default) or 'matched_temp' (Hinton matched-T KL, recommended for T > 1.0)",
    )
    ap.add_argument(
        "--kd-on-ignore",
        action="store_true",
        help="Allow forward non-blank teacher KD on valid CT CLASS_IGNORE pixels (Stage-2 ink-only PU shards; BCE remains strictly on labeled pixels)",
    )
    ap.add_argument(
        "--pu-safe-loss",
        action="store_true",
        help="Prevent positive-only BCE/SoftDice prior inflation on bg_px==0 PU shards: restrict SoftDice to dense tiles and balance PU ink BCE with confident teacher-bg negatives (p_teacher < --pu-bg-thresh)",
    )
    ap.add_argument(
        "--pu-bg-thresh",
        type=float,
        default=0.05,
        help="Calibrated T=1.0 multi-teacher probability ceiling for confident non-ink background pixels on PU shards (default 0.05)",
    )
    ap.add_argument("--teacher-floors", default=None)
    ap.add_argument("--w-kd", type=float, default=0.35)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--no-save-step0-best", action="store_true", help="Do not initialize best.pt/best_nestor.safetensors from step 0 (prevents noisy-blank init shadowing trained checkpoints)")
    ap.add_argument("--export-final-safetensors", action="store_true", help="Also export final_nestor.safetensors at end of training (for fixed-horizon production runs)")
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--nvme-stage-root", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "vesuvius_nestor_stage"))
    a = ap.parse_args(argv)

    def _parse_int_tuple(raw: str | None, n_expected: int, flag: str) -> tuple[int, ...] | None:
        if raw is None:
            return None
        try:
            vals = tuple(int(v.strip()) for v in str(raw).split(",") if v.strip())
        except ValueError as exc:
            ap.error(f"{flag} must be comma-separated integers: {exc}")
        if len(vals) != n_expected or any(v < 1 for v in vals):
            ap.error(f"{flag} must contain {n_expected} positive integers, got {vals}")
        return vals

    paranke_widths = _parse_int_tuple(a.paranke_widths, 5, "--paranke-widths")
    paranke_counts = _parse_int_tuple(a.paranke_counts, 5, "--paranke-counts")
    paranke_decoder_counts = _parse_int_tuple(a.paranke_decoder_counts, 4, "--paranke-decoder-counts")
    if any(x is not None for x in (paranke_widths, paranke_counts, paranke_decoder_counts)):
        a.paranke_slim = True
    if (float(a.p_m7_warp) > 0.0) != (float(a.m7_warp_amp) > 0.0):
        ap.error("--p-m7-warp and --m7-warp-amp must either both be 0.0 or both be > 0.0")
    init_convnext_cli = bool(a.convnext_pretrained or a.convnext_fallback_tiny)
    if sum(bool(x) for x in (a.init_ckpt is not None, a.paranke_slim, init_convnext_cli)) != 1:
        ap.error("Specify exactly one of --init-ckpt, --paranke-slim/--paranke-*, or --convnext-pretrained/--convnext-fallback-tiny")
    train_items: list[str] = []
    if a.train_dir:
        train_items.extend([s.strip() for s in str(a.train_dir).split(",") if s.strip()])
    if a.shard_tars:
        for grp in a.shard_tars:
            for raw in grp:
                train_items.extend([s.strip() for s in str(raw).split(",") if s.strip()])
    if not train_items:
        ap.error("Provide at least one training shard source via --train-dir and/or --shard-tars")
    excl_pats: list[str] = []
    if a.exclude_shard_patterns:
        for grp in a.exclude_shard_patterns:
            for raw in grp:
                excl_pats.extend([s.strip() for s in str(raw).split(",") if s.strip()])
    val_excl_pats: list[str] = []
    if a.val_exclude_patterns:
        for grp in a.val_exclude_patterns:
            for raw in grp:
                val_excl_pats.extend([s.strip() for s in str(raw).split(",") if s.strip()])
    kfold_allow: list[str] = []
    if a.kfold_allow_scrolls:
        for grp in a.kfold_allow_scrolls:
            for raw in grp:
                kfold_allow.extend([s.strip() for s in str(raw).split(",") if s.strip()])
    return TrainNestorAFConfig(
        init_ckpt=a.init_ckpt,
        focus_ckpt=a.focus_ckpt,
        train_dir=",".join(train_items),
        val_dir=a.val_dir,
        out_dir=a.out_dir,
        rc_out_dir=a.rc_out_dir,
        blank_crop_dir=None if a.no_blank_monitor else a.blank_crop_dir,
        eval_cache_dir=None if a.no_blank_monitor else a.eval_cache_dir,
        tile_size=a.tile_size,
        balance_alpha=a.balance_alpha,
        collapse_fragments=a.collapse_fragments,
        batch_size=a.batch_size,
        grad_accum=int(a.grad_accum),
        num_workers=a.num_workers,
        max_steps=a.max_steps,
        fail_fast_step=int(a.fail_fast_step),
        fail_fast_min_auc=float(a.fail_fast_min_auc),
        warmup_steps=a.warmup_steps,
        lr=a.lr,
        min_lr=a.min_lr,
        focus_lr_mult=a.focus_lr_mult,
        weight_decay=a.weight_decay,
        ema_decay=a.ema_decay,
        l2_sp_weight=a.l2_sp_weight,
        freeze_bn_stats=not a.unfreeze_bn_stats,
        read_depth_shift=a.read_depth_shift,
        max_read_dz=a.max_read_dz,
        target_lo=a.target_lo,
        target_hi=a.target_hi,
        max_d_off_jitter=a.max_d_off_jitter,
        scale_lo=a.scale_lo,
        scale_hi=a.scale_hi,
        p_scale_aug=a.p_scale_aug,
        p_m7_warp=a.p_m7_warp,
        m7_warp_amp=a.m7_warp_amp,
        p_edge_dropout=a.p_edge_dropout,
        peel_void_mode=bool(a.peel_void_mode),
        p_af_bypass=a.p_af_bypass,
        bypass_af_all=bool(a.no_af_refocus),
        w_crack_rim_neg=a.w_crack_rim_neg,
        p_reverse_polarity=a.p_reverse_polarity,
        p_vctomo_aug=a.p_vctomo_aug,
        p_fresnel_psf_aug=a.p_fresnel_psf_aug,
        p_crack_aug=a.p_crack_aug,
        p_intensity_aug=a.p_intensity_aug,
        p_energy_aug=float(a.p_energy_aug),
        energy_contrast_lo=float(a.energy_contrast_lo),
        energy_contrast_hi=float(a.energy_contrast_hi),
        energy_shift_max=float(a.energy_shift_max),
        energy_mad_noise_max=float(a.energy_mad_noise_max),
        min_gn_teacher_cov=float(a.min_gn_teacher_cov),
        w_bce_dice=a.w_bce_dice,
        w_dice=a.w_dice,
        w_hard_neg=a.w_hard_neg,
        w_rev_blank=a.w_rev_blank,
        blank_neg_weight=a.blank_neg_weight,
        dual_blank_neg_weight=a.dual_blank_neg_weight,
        require_dual_channel_update=not a.allow_zero_dual_channel_update,
        max_blank_p99=a.max_blank_p99,
        w_chiral_margin=a.w_chiral_margin,
        chiral_margin_m=a.chiral_margin_m,
        hard_neg_air_only=a.hard_neg_air_only,
        smooth_dice=a.smooth_dice,
        dual_channel_raw200=a.dual_channel_raw200,
        pure_raw200=a.pure_raw200,
        inpaint_1ch_invalid=bool(a.inpaint_1ch_invalid),
        ch0_dropout=a.ch0_dropout,
        ch1_dropout=a.ch1_dropout,
        l2_sp_exempt_new_ch=not a.no_l2_sp_exempt_new_ch,
        ch1_lr_mult=a.ch1_lr_mult,
        ch1_warmup_steps=a.ch1_warmup_steps,
        ch1_warmup_backbone_mult=a.ch1_warmup_backbone_mult,
        ch1_scale=a.ch1_scale,
        grad_checkpoint=a.grad_checkpoint,
        mutually_exclusive_phys_aug=a.mutually_exclusive_phys_aug,
        exclude_shard_patterns=tuple(excl_pats),
        val_exclude_patterns=tuple(val_excl_pats),
        kfold_allow_scrolls=tuple(kfold_allow),
        reserved_margin_z=int(a.reserved_margin_z),
        teacher_ckpts=a.teacher_ckpts,
        teacher_weights=a.teacher_weights,
        teacher_ls=a.teacher_ls,
        teacher_temp=a.teacher_temp,
        teacher_fusion=a.teacher_fusion,
        kd_mode=a.kd_mode,
        kd_on_ignore=bool(a.kd_on_ignore),
        pu_safe_loss=bool(a.pu_safe_loss),
        pu_bg_thresh=float(a.pu_bg_thresh),
        teacher_floors=a.teacher_floors,
        w_kd=a.w_kd,
        log_every=a.log_every,
        val_every=a.val_every,
        save_every=a.save_every,
        save_step0_best=not bool(a.no_save_step0_best),
        export_final_safetensors=bool(a.export_final_safetensors),
        amp_dtype=a.amp_dtype,
        seed=a.seed,
        resume=a.resume,
        nvme_stage_root=a.nvme_stage_root,
        paranke_slim=a.paranke_slim,
        paranke_widths=paranke_widths,
        paranke_counts=paranke_counts,
        paranke_decoder_counts=paranke_decoder_counts,
        paranke_norm_type=str(a.paranke_norm_type),
        paranke_masked_gn=bool(a.paranke_masked_gn),
        convnext_pretrained=a.convnext_pretrained,
        convnext_model_name=a.convnext_model_name,
        convnext_drop_path=float(a.convnext_drop_path),
        convnext_encoder_lr_mult=float(a.convnext_encoder_lr_mult),
        convnext_fallback_tiny=bool(a.convnext_fallback_tiny),
    )


if __name__ == "__main__":
    # Auto-launch multi-GPU DDP cleanly under `rc job run --gpus N` when invoked directly!
    if "RANK" not in os.environ and "--no-auto-ddp" not in sys.argv:
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpu > 1:
            env = os.environ.copy()
            if OVERLAY and os.path.isdir(OVERLAY):
                env["VESUVIUS_PY_OVERLAY"] = OVERLAY
            env.setdefault("OMP_NUM_THREADS", "4")
            env.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
            env.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
            import socket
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
    summary = train_nestor_af(parse_args())
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2), flush=True)
