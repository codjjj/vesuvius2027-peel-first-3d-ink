"""Clean PyTorch DDP / single-GPU bf16 trainer for cleanroom MIT `LocalizedReaderV5`.

Supports:
  - `torchrun --nproc_per_node=N` DistributedDataParallel AND single-GPU/CPU runs.
  - `in_ch=1` (Native CT) or `in_ch=2` (`[Native CT, Restored CT]`).
  - Chirality-preserving augmentations (`SlabShardDataset`), scroll-balanced batching,
    AdamW + linear warmup + cosine schedule, EMA (`0.999`), gradient clipping.
  - Preemption-safe `SIGTERM` / `SIGINT` checkpointing + `--resume`.
  - Shared-volume-safe logging (`flush() + os.fsync()`) and atomic `OUT/status.json`
    (`planned` / `done_now` for `rc --pool` progress tracking).
  - Full validation loop reporting `val_auc`, `val_ap`, `val_fpr80`, `dz_mae_vx`,
    `pol_acc`, and `depth_fwhm_vx`.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import tarfile
import time
from typing import Any, TextIO

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from vesuvius3d.losses.ink_losses import CompositeInkLoss
from vesuvius3d.readers.volumetric_v5 import LocalizedReaderV5
from vesuvius3d.train.dataset import (
    ScrollBalancedSampler,
    SlabShardDataset,
    TarShardRef,
    discover_shards,
    index_tar_shards,
)


@dataclass
class TrainLocalizedV5Config:
    train_dir: str
    out_dir: str
    val_dir: str | None = None
    in_ch: int = 1
    widths: tuple[int, int, int, int, int, int] = (16, 48, 96, 256, 384, 512)
    depth_out_slices: int = 11
    fpn_3d_ch: int = 24
    tile_size: int = 256
    batch_size: int = 4
    num_workers: int = 2
    max_steps: int = 10_000
    warmup_steps: int = 500
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    max_d_off_jitter: float = 5.0
    p_reverse_polarity: float = 0.25
    w_depth_3d: float = 0.0
    single_pass_focused: bool = True
    p_vctomo_aug: float = 0.40
    p_fresnel_psf_aug: float = 0.30
    p_crack_aug: float = 0.0
    balance_alpha: float = 0.0
    collapse_fragments: bool = False
    read_depth_shift: float = 0.0
    init_from_ckpt: str | None = None
    autofocus_init_ckpt: str | None = None
    focus_lr_mult: float = 0.05
    focus_freeze_steps: int = 500
    init_head_bias: float = -2.0
    teacher_ckpts: str | None = None
    teacher_weights: str = "0.45,0.30,0.25"
    teacher_floors: str | None = None
    teacher_read_depth_shift: float = 1.0
    w_kd: float = 0.65
    w_bce_dice: float = 0.50
    w_cldice: float = 0.15
    w_hard_neg: float = 0.50
    w_rev_blank: float = 0.40
    hard_neg_start_step: int = 0
    hard_neg_ramp_steps: int = 1000
    cldice_start_step: int = 0
    cldice_ramp_steps: int = 1000
    select_metric: str = "auto"  # "auto", "shift_mean", or "pherc1447"
    blank_crop_dir: str | None = None
    eval_cache_dir: str | None = None
    max_blank_slabs: int = 32
    nvme_stage_root: str = "/tmp/vesuvius_locv5_stage"
    mask_reversed_ink: bool = True
    log_every: int = 20
    val_every: int = 500
    save_every: int = 500
    amp_dtype: str = "bf16"  # "bf16", "fp16", or "fp32"
    seed: int = 42
    resume: str | None = None  # "auto" or explicit checkpoint path
    min_valid_px: int = 256


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fsync_log(fp: TextIO | None, line: str) -> None:
    if fp is None:
        return
    fp.write(line + "\n")
    fp.flush()
    os.fsync(fp.fileno())


class ModelEMA:
    """Exponential moving average tracker with timm-style warmup decay (prevents random-init lag!)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.ema.state_dict()

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        self.ema.load_state_dict(sd, strict=True)


def _roc_auc_and_ap_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Exact tie-aware ROC AUC and Average Precision in pure NumPy (matches sklearn to 1e-12)."""
    pos = (y_true > 0.5).astype(np.int64)
    n_pos = int(pos.sum())
    n_neg = int(len(pos) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    s_sorted = y_score[order]
    p_sorted = pos[order]
    distinct = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp = np.cumsum(p_sorted)[distinct].astype(np.float64)
    fp = (distinct + 1).astype(np.float64) - tp
    tpr = np.r_[0.0, tp / float(n_pos)]
    fpr = np.r_[0.0, fp / float(n_neg)]
    roc_auc = float(np.sum((fpr[1:] - fpr[:-1]) * 0.5 * (tpr[1:] + tpr[:-1])))
    prec = tp / np.maximum(tp + fp, 1.0)
    ap = float(np.sum((tpr[1:] - tpr[:-1]) * prec))
    return roc_auc, ap


def _compute_fpr_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.80) -> float:
    """Compute blank FPR at >= target_recall (handles degenerate single-class cleanly)."""
    pos = y_true > 0.5
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    tp = np.cumsum(pos[order])
    fp = np.cumsum(neg[order])
    need_tp = int(math.ceil(target_recall * n_pos))
    idx = int(np.searchsorted(tp, need_tp, side="left"))
    idx = min(idx, len(fp) - 1)
    return float(fp[idx]) / float(n_neg)


def _measure_axial_fwhm_1d(prof: np.ndarray) -> float:
    """Linearly-interpolated FWHM in depth slices of a 1D positive axial probability curve."""
    peak_i = int(np.argmax(prof))
    peak_v = float(prof[peak_i])
    if peak_v <= 1e-6:
        return float("nan")
    half = 0.5 * peak_v
    left = 0.0
    for i in range(peak_i, 0, -1):
        if prof[i - 1] <= half <= prof[i]:
            left = (i - 1) + (half - prof[i - 1]) / max(prof[i] - prof[i - 1], 1e-12)
            break
    right = float(len(prof) - 1)
    for i in range(peak_i, len(prof) - 1):
        if prof[i] >= half >= prof[i + 1]:
            right = i + (prof[i] - half) / max(prof[i] - prof[i + 1], 1e-12)
            break
    return float(max(0.0, right - left))


@torch.inference_mode()
def build_cached_blank_slabs_v5(
    blank_crop_dir: Path,
    eval_cache_dir: Path,
    focus: nn.Module,
    device: torch.device,
    *,
    max_total_slabs: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pre-lift AutoFocus3D-aligned 16-slice `PHerc0800_blank` slabs for live blank-FP monitoring."""
    import torch.nn.functional as F
    from vesuvius3d.eval.datasets import load_umbilicus
    from vesuvius3d.pipeline.factorized_3d import FactorizedLift3DPredictor, _ct_normals_and_conf
    from vesuvius3d.readers.koine_planar import fast_mad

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
            [
                0.0,
                st[1] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 2])),
                st[2] + 128.0 - float(np.interp(zc, cp[:, 0], cp[:, 1])),
            ],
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
                vol_5d,
                (q / (size / 2.0)).flip(-1).view(1, 21, T, T, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0, 0].view(1, 21, T, T)
            ok = ins & (lay > 0.0)
            valid_mid = ok[0].float().mean(0) > 0.5
            if float(valid_mid.float().mean().item()) < 0.35:
                continue
            x21 = fast_mad(lay, ok, nb=2048, min_valid=2000).unsqueeze(1)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                foc16, _, _, _ = focus(x21)
            slabs.append((foc16.float().cpu(), valid_mid.unsqueeze(0).cpu()))
            if len(slabs) >= max_total_slabs:
                return slabs
    return slabs


@torch.inference_mode()
def evaluate_localized_v5(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    return_3d: bool = False,
    shifted_val_loaders: dict[float, DataLoader] | None = None,
    blank_slabs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, float]:
    """Run full validation computing per-scroll AUC/rev-AUC/AP/FPR@80, shifted AUC, dz MAE, pol acc, and blank FP."""
    model.eval()
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    by_scroll_y: dict[str, list[np.ndarray]] = {}
    by_scroll_p: dict[str, list[np.ndarray]] = {}
    by_scroll_pr: dict[str, list[np.ndarray]] = {}
    dz_abs_errs: list[float] = []
    pol_correct = 0
    pol_total = 0
    fwhms: list[float] = []

    for batch in val_loader:
        x = batch["x"].to(device, non_blocking=True)
        y_ink = batch["y_ink"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)
        d_off = batch["d_off"].to(device, non_blocking=True)
        scrolls = batch.get("scroll")

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(x, return_3d=return_3d)
            out_rev = model(x.flip(2), return_3d=False)

        probs = torch.sigmoid(out["ink_logit"].float())
        probs_rev = torch.sigmoid(out_rev["ink_logit"].float())
        m = valid.bool()
        if m.any():
            all_y.append(y_ink[m].detach().cpu().numpy())
            all_p.append(probs[m].detach().cpu().numpy())
            if scrolls is not None:
                for bi, sc in enumerate(scrolls):
                    mb = m[bi]
                    if mb.any():
                        by_scroll_y.setdefault(str(sc), []).append(y_ink[bi][mb].detach().cpu().numpy())
                        by_scroll_p.setdefault(str(sc), []).append(probs[bi][mb].detach().cpu().numpy())
                        by_scroll_pr.setdefault(str(sc), []).append(probs_rev[bi][mb].detach().cpu().numpy())

            dz_pred = out["dz_layers"].float()
            dz_tgt = (-d_off.float()).view(-1, 1, 1, 1).expand_as(dz_pred)
            dz_abs_errs.append(float((dz_pred[m] - dz_tgt[m]).abs().mean().item()))

        pol_fwd = out["recto_logit"].float()
        pol_rev = out_rev["recto_logit"].float()
        pol_correct += int((pol_fwd > 0.0).sum().item()) + int((pol_rev < 0.0).sum().item())
        pol_total += int(pol_fwd.numel()) + int(pol_rev.numel())

        # Axial FWHM on positive ink pixels from 3D depth-selective head (when enabled)
        if "ink_3d_logit" in out:
            p3d = torch.sigmoid(out["ink_3d_logit"].float())  # (B, D, H, W)
            pos_2d = (y_ink[:, 0] > 0.5) & valid[:, 0]
            for bi in range(p3d.shape[0]):
                if pos_2d[bi].any():
                    prof = p3d[bi][:, pos_2d[bi]].mean(dim=1).detach().cpu().numpy()
                    fw = _measure_axial_fwhm_1d(prof)
                    if math.isfinite(fw):
                        fwhms.append(fw)

    if all_y:
        y_cat = np.concatenate(all_y)
        p_cat = np.concatenate(all_p)
        val_auc, val_ap = _roc_auc_and_ap_np(y_cat, p_cat)
        val_fpr80 = _compute_fpr_at_recall(y_cat, p_cat, 0.80)
    else:
        val_auc = val_ap = val_fpr80 = float("nan")

    result: dict[str, Any] = {
        "val_auc": val_auc,
        "val_ap": val_ap,
        "val_fpr80": val_fpr80,
        "dz_mae_vx": float(np.mean(dz_abs_errs)) if dz_abs_errs else float("nan"),
        "pol_acc": float(pol_correct / max(1, pol_total)),
        "depth_fwhm_vx": float(np.mean(fwhms)) if fwhms else float("nan"),
    }
    for sc in sorted(by_scroll_y):
        yc = np.concatenate(by_scroll_y[sc])
        pc = np.concatenate(by_scroll_p[sc])
        prc = np.concatenate(by_scroll_pr[sc])
        sc_auc, sc_ap = _roc_auc_and_ap_np(yc, pc)
        sc_auc_r, _ = _roc_auc_and_ap_np(yc, prc)
        sc_fpr = _compute_fpr_at_recall(yc, pc, 0.80)
        result[f"val_auc_{sc}"] = sc_auc
        result[f"val_auc_rev_{sc}"] = sc_auc_r
        result[f"val_ap_{sc}"] = sc_ap
        result[f"val_fpr80_{sc}"] = sc_fpr

    shift_1447: list[float] = []
    if "val_auc_PHerc1447" in result and math.isfinite(result["val_auc_PHerc1447"]):
        shift_1447.append(float(result["val_auc_PHerc1447"]))
    if shifted_val_loaders:
        for sh, sh_loader in sorted(shifted_val_loaders.items()):
            sh_y: list[np.ndarray] = []
            sh_p: list[np.ndarray] = []
            sh_14_y: list[np.ndarray] = []
            sh_14_p: list[np.ndarray] = []
            sh_dz_err: list[float] = []
            for batch in sh_loader:
                x_sh = batch["x"].to(device, non_blocking=True)
                y_ink = batch["y_ink"].to(device, non_blocking=True)
                valid = batch["valid_mask"].to(device, non_blocking=True)
                d_off = batch["d_off"].to(device, non_blocking=True)
                scrolls = batch.get("scroll")
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out_sh = model(x_sh, return_3d=False)
                probs_sh = torch.sigmoid(out_sh["ink_logit"].float())
                m = valid.bool()
                if m.any():
                    sh_y.append(y_ink[m].detach().cpu().numpy())
                    sh_p.append(probs_sh[m].detach().cpu().numpy())
                    dz_pred = out_sh["dz_layers"].float()
                    dz_tgt = (-d_off.float()).view(-1, 1, 1, 1).expand_as(dz_pred)
                    sh_dz_err.append(float((dz_pred[m] - dz_tgt[m]).abs().mean().item()))
                    if scrolls is not None:
                        for bi, sc in enumerate(scrolls):
                            if str(sc) == "PHerc1447" and m[bi].any():
                                sh_14_y.append(y_ink[bi][m[bi]].detach().cpu().numpy())
                                sh_14_p.append(probs_sh[bi][m[bi]].detach().cpu().numpy())
            tag = f"m{int(abs(sh))}" if sh < 0 else f"p{int(abs(sh))}"
            if sh_y:
                sa, _ = _roc_auc_and_ap_np(np.concatenate(sh_y), np.concatenate(sh_p))
                result[f"val_auc_shift_{tag}"] = sa
                result[f"dz_mae_shift_{tag}"] = float(np.mean(sh_dz_err))
            if sh_14_y:
                s14, _ = _roc_auc_and_ap_np(np.concatenate(sh_14_y), np.concatenate(sh_14_p))
                result[f"val_auc_PHerc1447_shift_{tag}"] = s14
                shift_1447.append(s14)

    auc_vals = [result.get(k, float("nan")) for k in ("val_auc_shift_m3", "val_auc", "val_auc_shift_p3")]
    finite_aucs = [v for v in auc_vals if isinstance(v, (int, float)) and math.isfinite(v)]
    result["val_auc_shift_mean"] = float(np.mean(finite_aucs)) if finite_aucs else val_auc
    if shift_1447:
        result["val_auc_PHerc1447_shift_mean"] = float(np.mean(shift_1447))

    if blank_slabs and hasattr(model, "volumetric"):
        b_chunks: list[np.ndarray] = []
        for i0 in range(0, len(blank_slabs), 8):
            sub = blank_slabs[i0 : i0 + 8]
            bx = torch.cat([s[0] for s in sub], dim=0).to(device)
            bm = torch.cat([s[1] for s in sub], dim=0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                bp = torch.sigmoid(model.volumetric(bx, return_3d=False).float()).cpu()[:, 0]
            b_chunks.append(bp[bm].numpy()[::4])
        if b_chunks:
            pb = np.concatenate(b_chunks).astype(np.float32)
            result["blank_raw_p50"] = round(float(np.percentile(pb, 50)), 4)
            result["blank_raw_p85"] = round(float(np.percentile(pb, 85)), 4)
            result["blank_raw_p99"] = round(float(np.percentile(pb, 99)), 4)
            result["blank_gt_0.50"] = round(float((pb > 0.50).mean()), 5)

    return result


def _cosine_lr(step: int, max_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    denom = max(1, max_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _linear_ramp(step: int, start_step: int, ramp_steps: int, target_val: float) -> float:
    """Return 0 before `start_step`, then linearly ramp to `target_val` over `ramp_steps`."""
    if target_val <= 0.0:
        return 0.0
    if start_step <= 0 and ramp_steps <= 0:
        return float(target_val)
    if step < start_step:
        return 0.0
    if ramp_steps <= 0:
        return float(target_val)
    frac = min(1.0, max(0.0, float(step - start_step + 1) / float(ramp_steps)))
    return float(target_val) * frac


def _resolve_shard_sources(
    spec: str,
    stage_root: Path,
    *,
    is_ddp: bool,
    local_rank: int,
) -> list[Path | TarShardRef]:
    """Resolve comma-separated shard directories and/or `.tar` archives with ZERO local-disk extraction for `.tar`."""
    items = [s.strip() for s in spec.split(",") if s.strip()]
    if not items:
        raise ValueError("Empty shard source specification")
    dirs: list[Path] = []
    tar_refs: list[TarShardRef] = []
    for raw in items:
        p = Path(raw)
        if p.is_dir():
            dirs.append(p)
        elif p.is_file() and p.suffix.lower() == ".tar":
            tar_refs.extend(index_tar_shards(p))
        elif p.is_file() and (p.suffix in (".tgz",) or p.name.endswith(".tar.gz")):
            tag = hashlib.sha1(f"{p.resolve()}::{p.stat().st_size}::{int(p.stat().st_mtime)}".encode()).hexdigest()[:12]
            dst = stage_root / f"{p.stem}_{tag}"
            flag = dst / ".extracted_ok"
            if local_rank == 0 and not flag.is_file():
                dst.mkdir(parents=True, exist_ok=True)
                with tarfile.open(str(p), "r:*") as tf:
                    try:
                        tf.extractall(dst, filter="data")
                    except TypeError:
                        tf.extractall(dst)
                flag.write_text("ok\n", encoding="utf-8")
            dirs.append(dst)
        else:
            raise FileNotFoundError(f"Shard source does not exist: {p}")
    if is_ddp:
        dist.barrier()
    seen: set[str] = set()
    out: list[Path | TarShardRef] = []
    all_items: list[Path | TarShardRef] = list(tar_refs)
    for d in dirs:
        all_items.extend(discover_shards(d))
    for s in sorted(all_items, key=lambda x: str(x)):
        ks = str(s)
        if ks not in seen:
            seen.add(ks)
            out.append(s)
    if not out:
        raise RuntimeError(f"No .npz shards discovered in {spec!r}")
    return out


def _init_distributed() -> tuple[int, int, int, bool]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, timeout=_dt.timedelta(minutes=30))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def train_localized_v5(cfg: TrainLocalizedV5Config) -> dict[str, Any]:
    """Run full DDP or single-device training for `LocalizedReaderV5` and return final summary."""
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
    train_shards = _resolve_shard_sources(cfg.train_dir, stage_root, is_ddp=is_ddp, local_rank=local_rank)
    if not cfg.val_dir:
        raise ValueError(
            "Explicit --val-dir is required for train_localized_v5 (refusing to evaluate on training shards!)"
        )
    val_shards = _resolve_shard_sources(cfg.val_dir, stage_root, is_ddp=is_ddp, local_rank=local_rank)

    # Startup FAIL-CLOSED Reserved-Z & Held-Out Validation Firewall check on ALL training shards
    from concurrent.futures import ThreadPoolExecutor
    from ..reserved_guard import assert_shard_npz_allowed

    _heldout_scrolls = {"PHerc0841", "PHerc1447", "PHerc0846A", "PHerc0846B", "PHerc0211", "PHerc0306B"}
    if is_main:
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda tp: assert_shard_npz_allowed(tp, heldout_scrolls=_heldout_scrolls), train_shards))
    if is_ddp:
        dist.barrier()

    train_ds = SlabShardDataset(
        train_shards,
        in_ch=cfg.in_ch,
        tile_size=cfg.tile_size,
        train=True,
        max_d_off_jitter=cfg.max_d_off_jitter,
        p_reverse_polarity=cfg.p_reverse_polarity,
        p_vctomo_aug=cfg.p_vctomo_aug,
        p_fresnel_psf_aug=cfg.p_fresnel_psf_aug,
        p_crack_aug=cfg.p_crack_aug,
        min_valid=cfg.min_valid_px,
        seed=cfg.seed + rank,
    )
    if is_main:
        from collections import Counter

        _atomic_write_json(
            out_dir / "train_shards_disclosure.json",
            {
                "train_dir_spec": cfg.train_dir,
                "n_train_shards": len(train_shards),
                "n_entries": len(train_ds.scrolls),
                "scroll_entry_counts": dict(sorted(Counter(train_ds.scrolls).items())),
                "heldout_blocked_scrolls": sorted(_heldout_scrolls),
                "reserved_guard_verified": True,
            },
        )
    val_ds = SlabShardDataset(
        val_shards,
        in_ch=cfg.in_ch,
        tile_size=cfg.tile_size,
        train=False,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        min_valid=cfg.min_valid_px,
        seed=cfg.seed,
    )

    sampler = ScrollBalancedSampler(
        train_ds.scrolls,
        num_samples=max(len(train_ds), cfg.batch_size * world_size * 4),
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
        drop_last=(is_ddp and len(sampler) >= cfg.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    shifted_val_loaders = {
        sh: DataLoader(
            SlabShardDataset(
                val_shards,
                in_ch=cfg.in_ch,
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

    raw_model = LocalizedReaderV5(
        in_ch=cfg.in_ch,
        widths=cfg.widths,
        depth_out_slices=cfg.depth_out_slices,
        fpn_3d_ch=cfg.fpn_3d_ch,
        single_pass_focused=cfg.single_pass_focused,
        read_depth_shift=cfg.read_depth_shift,
    ).to(device)
    # Initialize final ink conv bias to prior ink prevalence (~12%, bias=-2.0) to prevent step-0 collapse
    if cfg.init_head_bias != 0.0 and not cfg.init_from_ckpt:
        with torch.no_grad():
            last_2d = raw_model.volumetric.head[-1]
            if isinstance(last_2d, nn.Conv2d) and last_2d.bias is not None:
                nn.init.constant_(last_2d.bias, float(cfg.init_head_bias))
            last_3d = raw_model.volumetric.depth_head_3d.out_conv[-1]
            if isinstance(last_3d, nn.Conv3d) and last_3d.bias is not None:
                nn.init.constant_(last_3d.bias, float(cfg.init_head_bias))

    has_full_init = False
    if cfg.init_from_ckpt:
        init_p = Path(cfg.init_from_ckpt)
        if not init_p.is_file():
            raise FileNotFoundError(f"--init-from-ckpt not found: {init_p}")
        init_ck = torch.load(str(init_p), map_location="cpu", weights_only=False)
        init_sd = init_ck.get("ema_state_dict") or init_ck.get("state_dict") or init_ck
        if not isinstance(init_sd, dict):
            raise ValueError(f"Invalid --init-from-ckpt payload at {init_p}")
        cur_sd = raw_model.state_dict()
        filtered_init = {
            k: v for k, v in init_sd.items()
            if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape)
        }
        missing_init, unexpected_init = raw_model.load_state_dict(filtered_init, strict=False)
        has_full_init = True
        if is_main:
            src_k = "ema_state_dict" if init_ck.get("ema_state_dict") else "state_dict"
            print(
                f"[locv5] Warm-started LocalizedReaderV5 ({len(filtered_init)} tensors via {src_k}, "
                f"missing={len(missing_init)}, unexpected={len(unexpected_init)}, step=0 fresh optimizer) "
                f"from {init_p}",
                flush=True,
            )

    has_af_init = has_full_init or bool(cfg.autofocus_init_ckpt and Path(cfg.autofocus_init_ckpt).is_file())
    if cfg.autofocus_init_ckpt and Path(cfg.autofocus_init_ckpt).is_file():
        af_ck = torch.load(str(cfg.autofocus_init_ckpt), map_location="cpu", weights_only=False)
        af_sd = (
            af_ck.get("focus_ema_state_dict")
            or af_ck.get("ema_focus_state_dict")
            or af_ck.get("focus_state_dict")
            or af_ck
        )
        if isinstance(af_sd, dict):
            # Copy all matching AutoFocus3D weights (skipping non-persistent z_out buffer whose size differs 17 vs 16)
            filtered = {
                k: v for k, v in af_sd.items()
                if k in raw_model.focus.state_dict() and tuple(v.shape) == tuple(raw_model.focus.state_dict()[k].shape)
            }
            raw_model.focus.load_state_dict(filtered, strict=False)
            if is_main:
                src_key = (
                    "focus_ema_state_dict"
                    if af_ck.get("focus_ema_state_dict")
                    else ("ema_focus_state_dict" if af_ck.get("ema_focus_state_dict") else "focus_state_dict")
                )
                print(
                    f"[locv5] Warm-started AutoFocus3D ({len(filtered)} tensors via {src_key}) from {cfg.autofocus_init_ckpt}",
                    flush=True,
                )

    eff_focus_mult = cfg.focus_lr_mult if has_af_init else 1.0
    eff_focus_freeze = int(cfg.focus_freeze_steps) if has_af_init else 0
    focus_permanently_frozen = has_af_init and (eff_focus_mult <= 0.0 or eff_focus_freeze >= cfg.max_steps)
    if focus_permanently_frozen:
        for p in raw_model.focus.parameters():
            p.requires_grad_(False)
        raw_model.focus.eval()
        if is_main:
            print("[locv5] AutoFocus3D permanently frozen (requires_grad=False, zero backward overhead)", flush=True)

    ema = ModelEMA(raw_model, decay=cfg.ema_decay)
    model: nn.Module = (
        DDP(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=(cfg.w_depth_3d <= 0.0),
        )
        if is_ddp
        else raw_model
    )

    # Optional pre-lifted PHerc0800_blank slabs on rank 0 for live blank-FP monitoring
    blank_slabs: list[tuple[torch.Tensor, torch.Tensor]] = []
    if is_main and cfg.blank_crop_dir and Path(cfg.blank_crop_dir).is_dir():
        ec_dir = Path(cfg.eval_cache_dir) if cfg.eval_cache_dir else Path(cfg.blank_crop_dir).parent
        try:
            blank_slabs = build_cached_blank_slabs_v5(
                Path(cfg.blank_crop_dir),
                ec_dir,
                ema.ema.focus,
                device,
                max_total_slabs=cfg.max_blank_slabs,
            )
            print(f"[locv5] Pre-lifted {len(blank_slabs)} PHerc0800_blank slabs for live FP tracking", flush=True)
        except Exception as exc:
            print(f"[locv5] WARNING: failed to pre-lift PHerc0800_blank slabs ({exc}); continuing without blank monitor", flush=True)
    if is_ddp:
        dist.barrier()

    # Optional frozen multi-architecture teacher ensemble (Koine + Nestor) for smooth softplus-calibrated KD!
    teacher_models: list[tuple[nn.Module, float, float]] = []
    teacher_focus: nn.Module | None = None
    has_nestor_teacher = False
    z_out_17 = torch.arange(-8, 9, device=device, dtype=torch.float32).view(1, 17, 1, 1)
    if cfg.teacher_ckpts:
        from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
        from vesuvius3d.readers.volumetric_v5 import AutoFocus3D

        t_paths = [Path(s.strip()) for s in cfg.teacher_ckpts.split(",") if s.strip()]
        t_wts = [float(s.strip()) for s in cfg.teacher_weights.split(",") if s.strip()]
        if len(t_wts) != len(t_paths):
            t_wts = [1.0 / max(1, len(t_paths))] * len(t_paths)
        w_sum = sum(t_wts)
        t_wts = [w / w_sum for w in t_wts]
        t_floors = [float(s.strip()) for s in cfg.teacher_floors.split(",")] if cfg.teacher_floors else [0.29] * len(t_paths)
        if len(t_floors) != len(t_paths):
            t_floors = [0.29] * len(t_paths)
        for tp_ck, wt, flr in zip(t_paths, t_wts, t_floors):
            tm, tmeta = load_any_compliant_backbone(tp_ck, device=device, strict=True)
            if "nestor" in str(tmeta.get("arch", "")):
                has_nestor_teacher = True
            tm.eval()
            for p in tm.parameters():
                p.requires_grad_(False)
            teacher_models.append((tm, wt, flr))
        if cfg.autofocus_init_ckpt and Path(cfg.autofocus_init_ckpt).is_file():
            tf_ck = torch.load(str(cfg.autofocus_init_ckpt), map_location="cpu", weights_only=False)
            tf_sd = tf_ck.get("focus_ema_state_dict") or tf_ck.get("focus_state_dict") or tf_ck
            teacher_focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5).to(device).eval()
            teacher_focus.load_state_dict(
                {k: v for k, v in tf_sd.items() if k in teacher_focus.state_dict()}, strict=True
            )
            for p in teacher_focus.parameters():
                p.requires_grad_(False)
        elif has_full_init:
            teacher_focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5).to(device).eval()
            teacher_focus.load_state_dict(
                {
                    k: v.detach().clone()
                    for k, v in raw_model.focus.state_dict().items()
                    if k in teacher_focus.state_dict() and tuple(v.shape) == tuple(teacher_focus.state_dict()[k].shape)
                },
                strict=False,
            )
            for p in teacher_focus.parameters():
                p.requires_grad_(False)
        if is_main:
            print(
                f"[locv5-kd] Loaded {len(teacher_models)} frozen teachers (w_kd={cfg.w_kd}, "
                f"weights={[round(w, 3) for _, w, _ in teacher_models]}, nestor={has_nestor_teacher}, "
                f"teacher_focus={'yes' if teacher_focus else 'no'})",
                flush=True,
            )

    eff_w_bd = cfg.w_bce_dice if teacher_models else 1.0
    loss_fn = CompositeInkLoss(
        w_bce_dice=eff_w_bd,
        w_cldice=cfg.w_cldice,
        w_hard_neg=cfg.w_hard_neg,
        w_dz=0.0 if focus_permanently_frozen else 0.25,
        w_pol=0.0 if focus_permanently_frozen else 0.20,
        depth_out_slices=cfg.depth_out_slices,
        w_depth_3d=cfg.w_depth_3d,
    ).to(device)

    focus_params = list(raw_model.focus.parameters())
    focus_ids = {id(p) for p in focus_params}
    vol_params = [p for p in raw_model.parameters() if id(p) not in focus_ids]
    opt_groups: list[dict[str, Any]] = [
        {"params": vol_params, "lr": cfg.lr, "lr_mult": 1.0, "is_focus": False, "weight_decay": cfg.weight_decay}
    ]
    if not focus_permanently_frozen:
        opt_groups.append(
            {
                "params": focus_params,
                "lr": cfg.lr * eff_focus_mult,
                "lr_mult": eff_focus_mult,
                "is_focus": True,
                "weight_decay": cfg.weight_decay,
            }
        )
    optimizer = torch.optim.AdamW(
        opt_groups,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = amp_map[cfg.amp_dtype]
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = 0
    best_val_auc = -1.0
    epoch = 0

    # Resume handling
    resume_path: Path | None = None
    if cfg.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.is_file():
            resume_path = cand
    elif cfg.resume:
        resume_path = Path(cfg.resume)

    if resume_path is not None and resume_path.is_file():
        ck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["state_dict"], strict=True)
        if "ema_state_dict" in ck:
            ema.load_state_dict(ck["ema_state_dict"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))
        epoch = int(ck.get("epoch", 0))
        best_val_auc = float(ck.get("best_val_auc", -1.0))

    stop_requested = {"flag": False}

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    def _save_ckpt(name: str, val_metrics: dict[str, float] | None = None) -> None:
        if not is_main:
            return
        ckpt_path = out_dir / name
        tmp = ckpt_path.with_name(f".{name}.{os.getpid()}.tmp")
        payload = {
            "step": step,
            "epoch": epoch,
            "in_ch": cfg.in_ch,
            "widths": cfg.widths,
            "depth_out_slices": cfg.depth_out_slices,
            "fpn_3d_ch": cfg.fpn_3d_ch,
            "read_depth_shift": float(cfg.read_depth_shift),
            "best_val_auc": best_val_auc,
            "state_dict": raw_model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_metrics": val_metrics or {},
            "config": asdict(cfg),
        }
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)

    def _write_status(state: str, extra: dict[str, Any] | None = None) -> None:
        if not is_main:
            return
        payload = {
            "status": state,
            "planned": int(cfg.max_steps),
            "done_now": int(step),
            "step": int(step),
            "best_val_auc": float(best_val_auc),
            "updated_utc": _utc_now(),
        }
        if extra:
            payload.update(extra)
        _atomic_write_json(out_dir / "status.json", payload)

    log_fp = open(out_dir / "train.log", "a", encoding="utf-8") if is_main else None
    last_val_metrics: dict[str, float] = {}
    last_train_metrics: dict[str, float] = {}
    t_start = time.time()

    try:
        _write_status("running")
        while step < cfg.max_steps and not stop_requested["flag"]:
            sampler.set_epoch(epoch)
            model.train()
            if focus_permanently_frozen:
                raw_model.focus.eval()
            for batch in train_loader:
                if step >= cfg.max_steps or stop_requested["flag"]:
                    break

                cur_lr = _cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
                focus_frozen_now = step < eff_focus_freeze
                for pg in optimizer.param_groups:
                    if pg.get("is_focus", False) and focus_frozen_now:
                        pg["lr"] = 0.0
                        pg["weight_decay"] = 0.0
                    else:
                        pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))
                        pg["weight_decay"] = float(cfg.weight_decay)

                # Delayed ramp for TopKFocalHardNegLoss and SoftCLDiceLoss (prevents step-0 collapse!)
                loss_fn.w_hard_neg = _linear_ramp(step, cfg.hard_neg_start_step, cfg.hard_neg_ramp_steps, cfg.w_hard_neg)
                loss_fn.w_cldice = _linear_ramp(step, cfg.cldice_start_step, cfg.cldice_ramp_steps, cfg.w_cldice)

                x = batch["x"].to(device, non_blocking=True)
                y_ink = batch["y_ink"].to(device, non_blocking=True)
                valid = batch["valid_mask"].to(device, non_blocking=True)
                hard_neg = batch["hard_neg_mask"].to(device, non_blocking=True)
                pu_pos = batch["pu_pos_mask"].to(device, non_blocking=True)
                pu_unl = batch["pu_unlabeled_mask"].to(device, non_blocking=True)
                pu_ex_dense = batch["pu_exclude_dense"].to(device, non_blocking=True)
                d_off = batch["d_off"].to(device, non_blocking=True)
                pol_target = batch["pol_target"].to(device, non_blocking=True)
                is_rev = batch["is_reversed"].to(device, non_blocking=True)

                fwd_mask = ~is_rev.view(-1, 1, 1, 1)
                eff_valid = (valid & fwd_mask) if cfg.mask_reversed_ink else valid
                eff_hard_neg = (hard_neg & fwd_mask) if cfg.mask_reversed_ink else hard_neg

                # Compute frozen smooth-softplus geometric-mean teacher probabilities on forward samples (with confirmed-blank=0 override!)
                p_teacher: torch.Tensor | None = None
                kd_mask: torch.Tensor | None = None
                if teacher_models and cfg.w_kd > 0.0:
                    with torch.no_grad():
                        x1 = x[:, :1]  # (B, 1, 21, H, W)
                        b_sz, _, d_in, h_in, w_in = x1.shape
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            if teacher_focus is not None:
                                dz_t, _, _ = teacher_focus.offset_and_side(x1)
                            else:
                                dz_t = torch.zeros((b_sz, 1, h_in, w_in), device=device, dtype=torch.float32)
                        gx = torch.linspace(-1.0, 1.0, w_in, device=device).view(1, 1, 1, w_in).expand(b_sz, 17, h_in, w_in)
                        gy = torch.linspace(-1.0, 1.0, h_in, device=device).view(1, 1, h_in, 1).expand(b_sz, 17, h_in, w_in)
                        gz = ((z_out_17 + dz_t.float().clamp(-2.5, 2.5) + float(cfg.teacher_read_depth_shift)) / (0.5 * (d_in - 1))).clamp(-1.0, 1.0)
                        foc17 = torch.nn.functional.grid_sample(
                            x1.float(),
                            torch.stack([gx, gy, gz], dim=-1),
                            mode="bilinear",
                            padding_mode="border",
                            align_corners=True,
                        ).to(x1.dtype)
                        log_p_acc = torch.zeros((b_sz, 1, h_in, w_in), device=device, dtype=torch.float32)
                        for tm, wt, flr in teacher_models:
                            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                                tl = tm(foc17).float()
                            tp_raw = torch.sigmoid(tl)
                            # Smooth softplus knee calibration preserves faint-stroke dark knowledge!
                            tp_cal = (torch.nn.functional.softplus(tp_raw - flr, beta=32.0) / max(0.80 - flr, 1e-4)).clamp(1e-4, 1.0 - 1e-4)
                            log_p_acc = log_p_acc + float(wt) * torch.log(tp_cal)
                        p_teacher = torch.exp(log_p_acc).clamp(1e-4, 1.0 - 1e-4)

                        # Confirmed-blank override: force teacher target -> 0 on confirmed-blank tiles so student crushes FPs!
                        has_pos = ((y_ink > 0.5) & eff_valid).flatten(1).any(dim=1)  # (B,)
                        has_sup = eff_valid.flatten(1).any(dim=1)  # (B,)
                        confirmed_blank = (~has_pos) & has_sup & (~is_rev)
                        if confirmed_blank.any():
                            cb_mask = confirmed_blank.view(-1, 1, 1, 1) & eff_valid
                            p_teacher = torch.where(cb_mask, torch.zeros_like(p_teacher), p_teacher)

                        # Strict zero-floor soft-blank hygiene: prevent uncalibrated teacher noise on confirmed blank pixels
                        valid_ct = (x1[:, 0].abs().amax(dim=1, keepdim=True) > 1e-6)
                        # On ink tiles, supervise all valid CT pixels; on blank tiles, strictly inside confirmed blank mask
                        kd_mask = torch.where(
                            confirmed_blank.view(-1, 1, 1, 1),
                            eff_valid,
                            valid_ct & fwd_mask,
                        )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(x, return_3d=(cfg.w_depth_3d > 0.0))
                    # Focused-frame coordinate fix: when single_pass_focused=True, ink_3d_logit lives in
                    # the AutoFocus-centered frame where true recto sits at (-d_off - dz.detach()) ~ 0!
                    d3_tgt = (
                        (-d_off.float().view(-1, 1, 1, 1) - outputs["dz_layers"].detach().float())
                        if cfg.single_pass_focused
                        else None
                    )
                    y_3d = torch.maximum(y_ink, p_teacher) if (p_teacher is not None) else y_ink
                    loss, t_metrics = loss_fn(
                        outputs,
                        y_ink=y_ink,
                        valid_mask=eff_valid,
                        d_off=d_off,
                        pol_target=pol_target,
                        hard_neg_mask=eff_hard_neg,
                        pu_pos_mask=pu_pos if pu_pos.any() else None,
                        pu_unlabeled_mask=pu_unl if pu_pos.any() else None,
                        pu_exclude_dense=pu_ex_dense,
                        depth_3d_target=d3_tgt,
                        y_ink_3d=y_3d,
                    )
                    if cfg.w_rev_blank > 0.0:
                        rev_mask = valid.bool() & is_rev.view(-1, 1, 1, 1)
                        if rev_mask.any():
                            l_rev = torch.nn.functional.softplus(outputs["ink_logit"].float()[rev_mask]).mean()
                            loss = loss + float(cfg.w_rev_blank) * l_rev
                            t_metrics["rev_blank"] = float(l_rev.detach().item())
                            t_metrics["total"] = float(loss.detach().item())
                    if p_teacher is not None and kd_mask is not None and kd_mask.any():
                        l_kd = torch.nn.functional.binary_cross_entropy_with_logits(
                            outputs["ink_logit"].float()[kd_mask],
                            p_teacher[kd_mask],
                        )
                        loss = loss + float(cfg.w_kd) * l_kd
                        t_metrics["kd_bce"] = float(l_kd.detach().item())
                        t_metrics["total"] = float(loss.detach().item())

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss ({loss.item()}) at step {step}; aborting before weight corruption!"
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if focus_frozen_now:
                        for fp_p in focus_params:
                            fp_p.grad = None
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if focus_frozen_now:
                        for fp_p in focus_params:
                            fp_p.grad = None
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()

                ema.update(raw_model)
                step += 1
                last_train_metrics = t_metrics

                # Synchronize SIGTERM stop flag across all DDP ranks so no rank hangs at next barrier
                if is_ddp:
                    sf_t = torch.tensor([1 if stop_requested["flag"] else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(sf_t, op=dist.ReduceOp.MAX)
                    if int(sf_t.item()) > 0:
                        stop_requested["flag"] = True

                if is_main and (step % cfg.log_every == 0 or step == cfg.max_steps):
                    rec = {
                        "step": step,
                        "lr": round(cur_lr, 7),
                        "elapsed_s": round(time.time() - t_start, 2),
                        **{k: round(v, 5) for k, v in t_metrics.items()},
                    }
                    _fsync_log(log_fp, json.dumps(rec))
                    print(
                        f"[train] step={step}/{cfg.max_steps} lr={cur_lr:.2e} "
                        f"tot={t_metrics.get('total', 0.0):.4f} bd={t_metrics.get('bce_dice', 0.0):.4f} "
                        f"hn={t_metrics.get('hard_neg', 0.0):.4f} rev={t_metrics.get('rev_blank', 0.0):.4f} "
                        f"cl={t_metrics.get('cldice', 0.0):.4f} kd={t_metrics.get('kd_bce', 0.0):.4f} "
                        f"({rec['elapsed_s']:.0f}s)",
                        flush=True,
                    )
                    _write_status("running", {"last_train": rec})

                if step % cfg.val_every == 0 or step == cfg.max_steps:
                    if is_main:
                        last_val_metrics = evaluate_localized_v5(
                            ema.ema,
                            val_loader,
                            device,
                            use_amp=use_amp,
                            amp_dtype=amp_dtype,
                            return_3d=(cfg.w_depth_3d > 0.0),
                            shifted_val_loaders=shifted_val_loaders,
                            blank_slabs=blank_slabs,
                        )
                        _fsync_log(log_fp, json.dumps({"event": "val", "step": step, **last_val_metrics}))
                        sc_bits = " ".join(
                            f"{k.replace('val_auc_', 'auc_')}={v:.4f}"
                            for k, v in sorted(last_val_metrics.items())
                            if k.startswith("val_auc_") and isinstance(v, float) and math.isfinite(v)
                        )
                        blk_bits = (
                            f" 0800_p99={last_val_metrics['blank_raw_p99']:.4f} >0.5={last_val_metrics['blank_gt_0.50']:.5f}"
                            if "blank_raw_p99" in last_val_metrics
                            else ""
                        )
                        print(
                            f"[val] step={step}/{cfg.max_steps} auc={last_val_metrics['val_auc']:.4f} "
                            f"ap={last_val_metrics['val_ap']:.4f} fpr80={100*last_val_metrics['val_fpr80']:.2f}% "
                            f"dz_mae={last_val_metrics['dz_mae_vx']:.3f}vx pol={100*last_val_metrics['pol_acc']:.1f}% "
                            f"{sc_bits}{blk_bits}",
                            flush=True,
                        )
                        sel_mode = cfg.select_metric
                        if sel_mode == "auto":
                            sel_mode = "pherc1447" if has_nestor_teacher else "shift_mean"
                        if sel_mode == "pherc1447" and math.isfinite(
                            last_val_metrics.get("val_auc_PHerc1447_shift_mean", last_val_metrics.get("val_auc_PHerc1447", float("nan")))
                        ):
                            auc_v = last_val_metrics.get("val_auc_PHerc1447_shift_mean", last_val_metrics["val_auc_PHerc1447"])
                        else:
                            auc_v = last_val_metrics.get("val_auc_shift_mean", last_val_metrics.get("val_auc", float("nan")))
                        if math.isfinite(auc_v) and auc_v > best_val_auc:
                            best_val_auc = auc_v
                            _save_ckpt("best.pt", last_val_metrics)
                        _write_status("running", {"last_val": last_val_metrics})
                    if is_ddp:
                        dist.barrier()
                    model.train()
                    if focus_permanently_frozen:
                        raw_model.focus.eval()

                if step % cfg.save_every == 0 or step == cfg.max_steps:
                    _save_ckpt("latest.pt", last_val_metrics)

            epoch += 1

        if stop_requested["flag"]:
            _save_ckpt("latest.pt", last_val_metrics)
            _write_status("preempted", {"last_val": last_val_metrics})
        else:
            _save_ckpt("latest.pt", last_val_metrics)
            _write_status("completed", {"last_val": last_val_metrics})
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        if log_fp is not None:
            log_fp.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()

    return {
        "step": step,
        "best_val_auc": best_val_auc,
        "last_train": last_train_metrics,
        "last_val": last_val_metrics,
        "out_dir": str(out_dir),
    }


def parse_args(argv: list[str] | None = None) -> TrainLocalizedV5Config:
    ap = argparse.ArgumentParser(description="DDP / single-GPU trainer for cleanroom MIT LocalizedReaderV5")
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--in-ch", type=int, default=1, choices=[1, 2])
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=10_000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--max-d-off-jitter", type=float, default=5.0)
    ap.add_argument("--p-reverse-polarity", type=float, default=0.25)
    ap.add_argument("--w-depth-3d", type=float, default=0.0)
    ap.add_argument("--dual-pass-legacy", action="store_true", help="Enable legacy 2x forward pass (plain+focused)")
    ap.add_argument("--p-vctomo-aug", type=float, default=0.40)
    ap.add_argument("--p-fresnel-psf-aug", type=float, default=0.30)
    ap.add_argument("--p-crack-aug", type=float, default=0.0)
    ap.add_argument("--balance-alpha", type=float, default=0.0)
    ap.add_argument("--collapse-fragments", action="store_true")
    ap.add_argument("--read-depth-shift", type=float, default=0.0)
    ap.add_argument("--init-from-ckpt", default=None)
    ap.add_argument("--autofocus-init-ckpt", default=None)
    ap.add_argument("--focus-lr-mult", type=float, default=0.05)
    ap.add_argument("--focus-freeze-steps", type=int, default=500)
    ap.add_argument("--init-head-bias", type=float, default=-2.0)
    ap.add_argument("--teacher-ckpts", default=None)
    ap.add_argument("--teacher-weights", default="0.45,0.30,0.25")
    ap.add_argument("--teacher-floors", default=None)
    ap.add_argument("--teacher-read-depth-shift", type=float, default=1.0)
    ap.add_argument("--w-kd", type=float, default=0.65)
    ap.add_argument("--w-bce-dice", type=float, default=0.50)
    ap.add_argument("--w-cldice", type=float, default=0.15)
    ap.add_argument("--w-hard-neg", type=float, default=0.50)
    ap.add_argument("--w-rev-blank", type=float, default=0.40)
    ap.add_argument("--hard-neg-start-step", type=int, default=0)
    ap.add_argument("--hard-neg-ramp-steps", type=int, default=1000)
    ap.add_argument("--cldice-start-step", type=int, default=0)
    ap.add_argument("--cldice-ramp-steps", type=int, default=1000)
    ap.add_argument("--select-metric", default="auto", choices=["auto", "shift_mean", "pherc1447"])
    ap.add_argument("--blank-crop-dir", default=None)
    ap.add_argument("--eval-cache-dir", default=None)
    ap.add_argument("--max-blank-slabs", type=int, default=32)
    ap.add_argument("--nvme-stage-root", default="/tmp/vesuvius_locv5_stage")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args(argv)
    return TrainLocalizedV5Config(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        out_dir=args.out_dir,
        in_ch=args.in_ch,
        tile_size=args.tile_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        max_d_off_jitter=args.max_d_off_jitter,
        p_reverse_polarity=args.p_reverse_polarity,
        w_depth_3d=args.w_depth_3d,
        single_pass_focused=not args.dual_pass_legacy,
        p_vctomo_aug=args.p_vctomo_aug,
        p_fresnel_psf_aug=args.p_fresnel_psf_aug,
        p_crack_aug=args.p_crack_aug,
        balance_alpha=args.balance_alpha,
        collapse_fragments=args.collapse_fragments,
        read_depth_shift=args.read_depth_shift,
        init_from_ckpt=args.init_from_ckpt,
        autofocus_init_ckpt=args.autofocus_init_ckpt,
        focus_lr_mult=args.focus_lr_mult,
        focus_freeze_steps=args.focus_freeze_steps,
        init_head_bias=args.init_head_bias,
        teacher_ckpts=args.teacher_ckpts,
        teacher_weights=args.teacher_weights,
        teacher_floors=args.teacher_floors,
        teacher_read_depth_shift=args.teacher_read_depth_shift,
        w_kd=args.w_kd,
        w_bce_dice=args.w_bce_dice,
        w_cldice=args.w_cldice,
        w_hard_neg=args.w_hard_neg,
        w_rev_blank=args.w_rev_blank,
        hard_neg_start_step=args.hard_neg_start_step,
        hard_neg_ramp_steps=args.hard_neg_ramp_steps,
        cldice_start_step=args.cldice_start_step,
        cldice_ramp_steps=args.cldice_ramp_steps,
        select_metric=args.select_metric,
        blank_crop_dir=args.blank_crop_dir,
        eval_cache_dir=args.eval_cache_dir,
        max_blank_slabs=args.max_blank_slabs,
        nvme_stage_root=args.nvme_stage_root,
        log_every=args.log_every,
        val_every=args.val_every,
        save_every=args.save_every,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    summary = train_localized_v5(parse_args())
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2), flush=True)
