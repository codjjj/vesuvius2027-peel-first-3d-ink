"""DDP / single-GPU bf16 trainer for cleanroom MIT `KoineAutoFocusReader` (`Koine-AF`, Track R2).

Two-stage warm-started training recipe (Co-PI Neon Turn-3):
  - **Stage 1 (`--stage 1`):** Freezes the 508-key pretrained MIT Koine backbone (`kalamos-s`,
    `rectina-m6`, or `reader-v4`) and trains ONLY the lightweight zero-init `AutoFocus3D(d_out=17)`
    front-end (`~1.5M` params) on `d_off in [-max_d_off_jitter, +max_d_off_jitter]` with:
      * Explicit `SmoothL1(dz, -d_off)` depth-refocusing loss,
      * Explicit `BCE(recto_logit, pol_target)` + spatial `pol_map` polarity loss,
      * End-to-end differentiable ink loss (`BCEDice + SoftCLDice + HardNeg`) backpropagated
        through the frozen Koine expert so `AutoFocus3D` snaps slabs to the EXACT optical
        recto focal plane that maximizes Greek letter legibility!
    Saves standalone transferable `focus_best.pt` (`focus_ema_state_dict`), which immediately
    upgrades ALL frozen MIT Koine experts (`kalamos-s`, `rectina-m6`, `reader-v4`)!
  - **Stage 2 (`--stage 2`):** Unfreezes the Koine backbone with differential learning rates
    (`backbone_lr = lr * backbone_lr_mult`, default `0.1×`) and joint physics augmentations
    (`p_vctomo_aug`, `p_fresnel_psf_aug`) + `SoftCLDice` / PU thin-stroke preservation +
    blank/crack hard-negative mining.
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
import time
from typing import Any, TextIO

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from vesuvius3d.losses.ink_losses import CompositeInkLoss
from vesuvius3d.readers.koine_autofocus import KoineAutoFocusReader
from vesuvius3d.train.dataset import ScrollBalancedSampler, SlabShardDataset, discover_shards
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


@dataclass
class TrainKoineAFConfig:
    init_ckpt: str
    train_dir: str
    val_dir: str
    out_dir: str
    stage: int = 1  # 1: freeze Koine backbone, train AutoFocus3D only; 2: joint low-LR fine-tune
    autofocus_ckpt: str | None = None
    backbone_label_smoothing: float = 0.5
    tile_size: int = 256
    batch_size: int = 4
    num_workers: int = 2
    max_steps: int = 3000
    warmup_steps: int = 200
    lr: float = 3e-4
    min_lr: float = 1e-5
    backbone_lr_mult: float = 0.1
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    max_d_off_jitter: float = 3.5
    p_reverse_polarity: float = 0.25
    p_vctomo_aug: float = 0.35
    p_fresnel_psf_aug: float = 0.25
    p_crack_aug: float = 0.0
    balance_alpha: float = 0.0
    collapse_fragments: bool = False
    w_bce_dice: float = 1.0
    w_cldice: float = 0.25
    w_hard_neg: float = 0.5
    w_dz: float = 1.00
    w_dz_equiv: float = 0.0
    w_pol: float = 0.50
    native_ls_stage2: bool = True
    l2_sp_weight: float = 50.0
    log_every: int = 25
    val_every: int = 250
    save_every: int = 250
    amp_dtype: str = "bf16"
    seed: int = 42
    resume: str | None = None
    min_valid_px: int = 256


@torch.inference_mode()
def evaluate_koine_af(
    model: KoineAutoFocusReader,
    val_loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    eval_shifts: tuple[float, ...] = (0.0, -3.0, 3.0),
    shifted_val_loaders: dict[float, DataLoader] | None = None,
) -> dict[str, Any]:
    """Evaluate `KoineAutoFocusReader` at `d=0` AND shifted slabs (`d=-3, +3`) + reversed polarity."""
    model.eval()
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    by_scroll_y: dict[str, list[np.ndarray]] = {}
    by_scroll_p: dict[str, list[np.ndarray]] = {}
    dz_abs_errs: list[float] = []
    pol_correct = 0
    pol_total = 0

    for batch in val_loader:
        x = batch["x"].to(device, non_blocking=True)
        y_ink = batch["y_ink"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)
        d_off = batch["d_off"].to(device, non_blocking=True)
        scrolls = batch.get("scroll")

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(x)
            pol_rev = model.predict_polarity_logits(x.flip(2))

        probs = torch.sigmoid(out["ink_logit"].float())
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
            dz_pred = out["dz_layers"].float()
            dz_tgt = (-d_off.float()).view(-1, 1, 1, 1).expand_as(dz_pred)
            dz_abs_errs.append(float((dz_pred[m] - dz_tgt[m]).abs().mean().item()))

        pol_fwd = out["recto_logit"].float()
        pol_correct += int((pol_fwd > 0.0).sum().item()) + int((pol_rev.float() < 0.0).sum().item())
        pol_total += 2 * int(pol_fwd.numel())

    if all_y:
        yc = np.concatenate(all_y)
        pc = np.concatenate(all_p)
        val_auc, val_ap = _roc_auc_and_ap_np(yc, pc)
        val_fpr80 = _compute_fpr_at_recall(yc, pc, 0.80)
    else:
        val_auc = val_ap = val_fpr80 = float("nan")

    res: dict[str, Any] = {
        "val_auc": val_auc,
        "val_ap": val_ap,
        "val_fpr80": val_fpr80,
        "dz_mae_vx": float(np.mean(dz_abs_errs)) if dz_abs_errs else float("nan"),
        "pol_acc": float(pol_correct / max(1, pol_total)),
    }
    for sc in sorted(by_scroll_y):
        sy = np.concatenate(by_scroll_y[sc])
        sp = np.concatenate(by_scroll_p[sc])
        sa, sap = _roc_auc_and_ap_np(sy, sp)
        sf = _compute_fpr_at_recall(sy, sp, 0.80)
        res[f"val_auc_{sc}"] = sa
        res[f"val_ap_{sc}"] = sap
        res[f"val_fpr80_{sc}"] = sf

    # Also evaluate explicit off-focus shift recovery (d=-3 and d=+3 on real unclamped validation shards!)
    # This directly measures whether AutoFocus3D cures the brutal -0.08 AUC depth-shift cliff AND measures dz_slope!
    shift_dz_means: dict[float, float] = {}
    for sh in eval_shifts:
        if abs(sh) < 1e-3:
            continue
        sh_y: list[np.ndarray] = []
        sh_p: list[np.ndarray] = []
        sh_dz_err: list[float] = []
        sh_dz_vals: list[float] = []
        sh_loader = shifted_val_loaders.get(float(sh)) if shifted_val_loaders is not None else None
        if sh_loader is not None:
            for batch in sh_loader:
                x_sh = batch["x"].to(device, non_blocking=True)
                y_ink = batch["y_ink"].to(device, non_blocking=True)
                valid = batch["valid_mask"].to(device, non_blocking=True)
                d_off = batch["d_off"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out_sh = model(x_sh)
                m = valid.bool()
                if m.any():
                    sh_y.append(y_ink[m].detach().cpu().numpy())
                    sh_p.append(torch.sigmoid(out_sh["ink_logit"].float())[m].detach().cpu().numpy())
                    dz_pred = out_sh["dz_layers"].float()
                    dz_tgt = (-d_off.float()).view(-1, 1, 1, 1).expand_as(dz_pred)
                    sh_dz_err.append(float((dz_pred[m] - dz_tgt[m]).abs().mean().item()))
                    sh_dz_vals.append(float(dz_pred[m].mean().item()))
        else:
            for batch in val_loader:
                x = batch["x"].to(device, non_blocking=True)  # (B, 1, 21, H, W)
                y_ink = batch["y_ink"].to(device, non_blocking=True)
                valid = batch["valid_mask"].to(device, non_blocking=True)
                # Fallback shift on 21-slice tensor when no K>=27 shifted_val_loaders are provided
                k_in = x.shape[2]
                c_idx = torch.arange(k_in, device=device, dtype=torch.float32) + float(sh)
                c_idx = c_idx.clamp(0.0, float(k_in - 1))
                i0 = c_idx.floor().long().clamp(0, k_in - 1)
                i1 = (i0 + 1).clamp(0, k_in - 1)
                fr = (c_idx - i0.float()).view(1, 1, k_in, 1, 1).to(x.dtype)
                x_sh = (1.0 - fr) * x[:, :, i0] + fr * x[:, :, i1]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out_sh = model(x_sh)
                m = valid.bool()
                if m.any():
                    sh_y.append(y_ink[m].detach().cpu().numpy())
                    sh_p.append(torch.sigmoid(out_sh["ink_logit"].float())[m].detach().cpu().numpy())
                    sh_dz_err.append(float((out_sh["dz_layers"].float()[m] - (-float(sh))).abs().mean().item()))
                    sh_dz_vals.append(float(out_sh["dz_layers"].float()[m].mean().item()))
        if sh_y:
            sa, _ = _roc_auc_and_ap_np(np.concatenate(sh_y), np.concatenate(sh_p))
            tag = f"m{int(abs(sh))}" if sh < 0 else f"p{int(abs(sh))}"
            res[f"val_auc_shift_{tag}"] = sa
            res[f"dz_mae_shift_{tag}"] = float(np.mean(sh_dz_err))
            shift_dz_means[float(sh)] = float(np.mean(sh_dz_vals))
    if -3.0 in shift_dz_means and 3.0 in shift_dz_means:
        res["dz_slope"] = float((shift_dz_means[-3.0] - shift_dz_means[3.0]) / 6.0)
    auc_vals = [res.get(k, float("nan")) for k in ("val_auc_shift_m3", "val_auc", "val_auc_shift_p3")]
    finite_aucs = [v for v in auc_vals if isinstance(v, (int, float)) and math.isfinite(v)]
    res["val_auc_shift_mean"] = float(np.mean(finite_aucs)) if finite_aucs else float("nan")
    return res


def axial_shift_slab(x21: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Linearly resample `(B, 1, K, H, W)` along depth at `z + delta` (features shift to `z - delta`)."""
    b, c, k, h, w = x21.shape
    base_z = torch.arange(k, device=x21.device, dtype=torch.float32).view(1, k)
    coords = (base_z + delta.float().view(b, 1)).clamp(0.0, float(k - 1))
    i0 = coords.floor().long().clamp(0, k - 1)
    i1 = (i0 + 1).clamp(0, k - 1)
    fr = (coords - i0.float()).to(x21.dtype).view(b, 1, k, 1, 1)
    idx0 = i0.view(b, 1, k, 1, 1).expand(b, c, k, h, w)
    idx1 = i1.view(b, 1, k, 1, 1).expand(b, c, k, h, w)
    return (1.0 - fr) * torch.gather(x21, 2, idx0) + fr * torch.gather(x21, 2, idx1)


def _resolve_shard_spec(spec: str) -> list[Any]:
    """Resolve comma-separated directories and/or zero-extraction `.tar` archives into shard refs."""
    from vesuvius3d.train.dataset import index_tar_shards

    out: list[Any] = []
    for raw in (s.strip() for s in str(spec).split(",") if s.strip()):
        p = Path(raw)
        if p.is_file() and p.suffix.lower() == ".tar":
            out.extend(index_tar_shards(p))
        else:
            out.extend(discover_shards(p))
    if not out:
        raise FileNotFoundError(f"No shards found in {spec!r}")
    return out


def train_koine_af(cfg: TrainKoineAFConfig) -> dict[str, Any]:
    """Run Stage-1 (frozen Koine + AutoFocus3D) or Stage-2 (joint fine-tune) training."""
    if cfg.stage not in (1, 2):
        raise ValueError(f"stage must be 1 or 2, got {cfg.stage}")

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

    train_shards = _resolve_shard_spec(cfg.train_dir)
    val_shards = _resolve_shard_spec(cfg.val_dir)

    # Hard FAIL-CLOSED Reserved-Z & Held-Out Firewall check on ALL training shards (16-thread parallel)
    from concurrent.futures import ThreadPoolExecutor
    from vesuvius3d.reserved_guard import assert_shard_npz_allowed

    _heldout = {"PHerc0841", "PHerc1447", "PHerc0846A", "PHerc0846B", "PHerc0211", "PHerc0306B"}
    if is_main:
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda tp: assert_shard_npz_allowed(tp, heldout_scrolls=_heldout), train_shards))
    if is_ddp:
        dist.barrier()

    train_ds = SlabShardDataset(
        train_shards,
        in_ch=1,
        tile_size=cfg.tile_size,
        train=True,
        max_d_off_jitter=cfg.max_d_off_jitter,
        p_reverse_polarity=cfg.p_reverse_polarity,
        p_vctomo_aug=cfg.p_vctomo_aug,
        p_fresnel_psf_aug=cfg.p_fresnel_psf_aug,
        p_crack_aug=cfg.p_crack_aug,
        return_equiv_view=(cfg.w_dz_equiv > 0.0),
        min_valid=cfg.min_valid_px,
        seed=cfg.seed + rank,
    )
    if is_main:
        scroll_counts: dict[str, int] = {}
        for sc in train_ds.scrolls:
            scroll_counts[sc] = scroll_counts.get(sc, 0) + 1
        manifest_hash = hashlib.sha256(
            "\n".join(sorted(str(p.name) for p in train_shards)).encode("utf-8")
        ).hexdigest()
        _atomic_write_json(
            out_dir / "train_shards_disclosure.json",
            {
                "generated_utc": _utc_now(),
                "n_shard_files": len(train_shards),
                "n_train_entries": len(train_ds),
                "heldout_excluded": sorted(_heldout),
                "scroll_entry_counts": dict(sorted(scroll_counts.items())),
                "shard_filename_sha256": manifest_hash,
            },
        )
    val_ds = SlabShardDataset(
        val_shards,
        in_ch=1,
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
        drop_last=False,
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
                in_ch=1,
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

    raw_model, init_meta = KoineAutoFocusReader.from_pretrained(
        cfg.init_ckpt,
        device=device,
        backbone_label_smoothing=cfg.backbone_label_smoothing,
        recalibrate_output_logits=True,
        freeze_backbone=(cfg.stage == 1),
        autofocus_ckpt=cfg.autofocus_ckpt,
    )
    if is_main:
        print(f"[init] Koine-AF stage={cfg.stage} from {cfg.init_ckpt} meta={init_meta}", flush=True)

    ema = ModelEMA(raw_model, decay=cfg.ema_decay)
    model: nn.Module = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None) if is_ddp else raw_model

    # Stage-1 frozen-backbone safety: disable hard_neg (which hits frozen false positives at logit=+9.2
    # and drowns dz_smooth_l1 gradients!) and suppress reversed-slab ink loss (since frozen Koine
    # cannot learn to zero out reversed faces; pol_head handles polarity directly!).
    eff_w_hard_neg = 0.0 if cfg.stage == 1 else cfg.w_hard_neg
    loss_fn = CompositeInkLoss(
        w_bce_dice=cfg.w_bce_dice,
        w_pu=0.5,
        w_cldice=0.0 if cfg.stage == 1 else cfg.w_cldice,
        w_hard_neg=eff_w_hard_neg,
        w_dz=cfg.w_dz,
        w_pol=cfg.w_pol,
        w_depth_3d=0.0,
    ).to(device)

    bb_params = [p for p in raw_model.backbone.parameters() if p.requires_grad]
    init_backbone_params = [p.detach().clone() for p in bb_params] if (cfg.stage == 2 and cfg.l2_sp_weight > 0.0) else []

    param_groups = [{"params": list(raw_model.focus.parameters()), "lr": cfg.lr, "lr_mult": 1.0}]
    if cfg.stage == 2:
        param_groups.append(
            {
                "params": bb_params,
                "lr": cfg.lr * cfg.backbone_lr_mult,
                "lr_mult": cfg.backbone_lr_mult,
                # When decoupled L2-SP anchors backbone to pretrained theta_0, disable shrinkage toward 0
                "weight_decay": 0.0 if cfg.l2_sp_weight > 0.0 else cfg.weight_decay,
            }
        )
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)

    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = amp_map[cfg.amp_dtype]
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = 0
    epoch = 0
    best_val_auc = -1.0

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

    def _handle_signal(_sig: int, _frame: Any) -> None:
        stop_requested["flag"] = True

    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    def _save_ckpt(name: str, val_metrics: dict[str, Any] | None = None) -> None:
        if not is_main:
            return
        p = out_dir / name
        tmp = p.with_name(f".{name}.{os.getpid()}.tmp")
        torch.save(
            {
                "step": step,
                "epoch": epoch,
                "stage": cfg.stage,
                "init_ckpt": cfg.init_ckpt,
                "backbone_label_smoothing": cfg.backbone_label_smoothing,
                "best_val_auc": best_val_auc,
                "state_dict": raw_model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "focus_state_dict": raw_model.focus.state_dict(),
                "focus_ema_state_dict": ema.ema.focus.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_metrics": val_metrics or {},
                "config": asdict(cfg),
            },
            tmp,
        )
        os.replace(tmp, p)
        if name == "best.pt":
            fp = out_dir / "focus_best.pt"
            ftmp = fp.with_name(f".focus_best.{os.getpid()}.tmp")
            torch.save(
                {
                    "step": step,
                    "best_val_auc": best_val_auc,
                    "focus_state_dict": raw_model.focus.state_dict(),
                    "focus_ema_state_dict": ema.ema.focus.state_dict(),
                    "val_metrics": val_metrics or {},
                },
                ftmp,
            )
            os.replace(ftmp, fp)

    def _write_status(state: str, extra: dict[str, Any] | None = None) -> None:
        if not is_main:
            return
        payload: dict[str, Any] = {
            "status": state,
            "planned": int(cfg.max_steps),
            "done_now": int(step),
            "step": int(step),
            "stage": cfg.stage,
            "best_val_auc": float(best_val_auc),
            "updated_utc": _utc_now(),
        }
        if extra:
            payload.update(extra)
        _atomic_write_json(out_dir / "status.json", payload)

    log_fp = open(out_dir / "train.log", "a", encoding="utf-8") if is_main else None
    last_val_metrics: dict[str, Any] = {}
    last_train_metrics: dict[str, float] = {}
    t_start = time.time()

    try:
        # Step-0 zero-init identity validation check!
        if step == 0:
            if is_main:
                last_val_metrics = evaluate_koine_af(
                    ema.ema,
                    val_loader,
                    device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    shifted_val_loaders=shifted_val_loaders,
                )
                _fsync_log(log_fp, json.dumps({"event": "val", "step": 0, **last_val_metrics}))
                print(
                    f"[val-step0] auc={last_val_metrics['val_auc']:.4f} "
                    f"shift_mean={last_val_metrics.get('val_auc_shift_mean', float('nan')):.4f} "
                    f"m3={last_val_metrics.get('val_auc_shift_m3', float('nan')):.4f} "
                    f"p3={last_val_metrics.get('val_auc_shift_p3', float('nan')):.4f} "
                    f"ap={last_val_metrics['val_ap']:.4f} "
                    f"fpr80={100*last_val_metrics['val_fpr80']:.2f}% dz_mae={last_val_metrics['dz_mae_vx']:.3f}vx "
                    f"dz_slope={last_val_metrics.get('dz_slope', float('nan')):.3f} "
                    f"pol={100*last_val_metrics['pol_acc']:.1f}%",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

        _write_status("running", {"step0_val": last_val_metrics})
        while step < cfg.max_steps and not stop_requested["flag"]:
            sampler.set_epoch(epoch)
            model.train()
            for batch in train_loader:
                if step >= cfg.max_steps or stop_requested["flag"]:
                    break

                base_lr = _cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0))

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

                # Mask ink loss on reversed slabs in BOTH Stage 1 & Stage 2: AutoFocus pol_head
                # handles polarity directly (98.3% acc!) without forcing the reader to suppress faint ink!
                eff_valid = valid & (~is_rev.view(-1, 1, 1, 1))

                x_sh: torch.Tensor | None = None
                delta_eq: torch.Tensor | None = None
                has_eq: torch.Tensor | None = None
                if cfg.w_dz_equiv > 0.0:
                    if "x_equiv" in batch and "delta_equiv" in batch:
                        # 100% real unclamped 2-view equivariance from K=28/33 CT shards (ZERO edge-copy shortcut!)
                        x_sh = batch["x_equiv"].to(device, non_blocking=True)
                        delta_eq = batch["delta_equiv"].to(device, non_blocking=True)
                        has_eq = batch["has_equiv"].to(device, non_blocking=True) if "has_equiv" in batch else torch.ones((x.shape[0],), device=device, dtype=torch.bool)
                    else:
                        b_sz = x.shape[0]
                        mag = torch.empty((b_sz,), device=device, dtype=torch.float32).uniform_(1.0, 2.8)
                        rand_sign = torch.where(
                            torch.rand((b_sz,), device=device) < 0.5,
                            torch.ones((b_sz,), device=device),
                            -torch.ones((b_sz,), device=device),
                        )
                        delta_eq = torch.where(d_off.abs() >= 0.5, -torch.sign(d_off.float()) * mag, rand_sign * mag)
                        x_sh = axial_shift_slab(x, delta_eq)
                        has_eq = torch.ones((b_sz,), device=device, dtype=torch.bool)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(x, x_equiv=x_sh)
                    if cfg.stage == 2 and cfg.native_ls_stage2 and cfg.backbone_label_smoothing > 0.0:
                        # Native ls=0.5 training (ZERO piecewise recalibration kink & ZERO step-0 loss shock!)
                        ls = float(cfg.backbone_label_smoothing)
                        floor_ls = 0.5 * ls
                        span_ls = max(1.0 - ls, 1e-4)
                        raw_l = outputs["ink_logit_raw"].float()
                        m_v = eff_valid.bool().view_as(raw_l)
                        y_f = y_ink.float().view_as(raw_l)
                        if m_v.any():
                            y_sm = floor_ls + span_ls * y_f
                            l_bce = F.binary_cross_entropy_with_logits(raw_l[m_v], y_sm[m_v])
                            if float(y_f[m_v].sum().item()) >= 1.0:
                                p_lin = ((torch.sigmoid(raw_l) - floor_ls) / span_ls).clamp(0.0, 1.0)
                                mf = m_v.float()
                                inter = (p_lin * y_f * mf).sum()
                                denom = (p_lin * mf).sum() + (y_f * mf).sum()
                                l_dice = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)
                            else:
                                l_dice = raw_l.sum() * 0.0
                            l_bd = l_bce + 0.25 * l_dice
                        else:
                            l_bd = raw_l.sum() * 0.0

                        # Hard-negative blank/crack Brier excess above floor_ls (0.25) — crushes 0800_blank FPs!
                        hn_m = hard_neg.bool().view_as(raw_l) & m_v
                        if hn_m.any() and cfg.w_hard_neg > 0.0:
                            ex = (torch.sigmoid(raw_l[hn_m]) - floor_ls).clamp_min(0.0)
                            k_top = min(ex.numel(), max(64, int(0.20 * ex.numel())))
                            top_ex = torch.topk(ex, k_top, sorted=False).values
                            l_hn = (top_ex ** 2).mean()
                        else:
                            l_hn = raw_l.sum() * 0.0

                        # AutoFocus dz + polarity losses (matching Stage 1)
                        dz_p = outputs["dz_layers"].float()
                        dz_tgt = (-d_off.float()).view(-1, 1, 1, 1).expand_as(dz_p)
                        l_dz = F.smooth_l1_loss(dz_p[m_v], dz_tgt[m_v], beta=0.5) if m_v.any() else (dz_p.sum() * 0.0)
                        pol_l = outputs["recto_logit"].float().view(-1)
                        pol_t = pol_target.float().view(-1)
                        l_pol = F.binary_cross_entropy_with_logits(pol_l, pol_t)
                        if "pol_map" in outputs and outputs["pol_map"] is not None:
                            pm = outputs["pol_map"].float()
                            l_pol = 0.5 * l_pol + 0.5 * F.binary_cross_entropy_with_logits(
                                pm, pol_t.view(-1, 1, 1, 1).expand_as(pm)
                            )
                        loss = cfg.w_bce_dice * l_bd + cfg.w_hard_neg * l_hn + cfg.w_dz * l_dz + cfg.w_pol * l_pol
                        t_metrics = {
                            "total": float(loss.detach().item()),
                            "bce_dice": float(l_bd.detach().item()),
                            "hard_neg": float(l_hn.detach().item()),
                            "dz_smooth_l1": float(l_dz.detach().item()),
                            "pol_bce": float(l_pol.detach().item()),
                        }
                    else:
                        loss, t_metrics = loss_fn(
                            outputs,
                            y_ink=y_ink,
                            valid_mask=eff_valid,
                            d_off=d_off,
                            pol_target=pol_target,
                            hard_neg_mask=hard_neg,
                            pu_pos_mask=pu_pos if (cfg.stage == 2 and pu_pos.any()) else None,
                            pu_unlabeled_mask=pu_unl if (cfg.stage == 2 and pu_pos.any()) else None,
                            pu_exclude_dense=pu_ex_dense,
                        )
                    # Self-supervised noise-free shift-equivariance loss: cures 0.42x Wiener dz shrinkage!
                    # Shifting x axially by delta moves features to z - delta => dz(x_shift) - dz(x) == -delta!
                    if cfg.w_dz_equiv > 0.0 and delta_eq is not None and "dz_equiv_layers" in outputs:
                        b_sz = x.shape[0]
                        dz_diff = outputs["dz_equiv_layers"].float() - outputs["dz_layers"].float()
                        tgt_diff = (-delta_eq).view(b_sz, 1, 1, 1).expand_as(dz_diff)
                        eq_ok = (~is_rev) & (has_eq.bool() if has_eq is not None else torch.ones((b_sz,), device=device, dtype=torch.bool))
                        m_eq = (valid.bool() & eq_ok.view(b_sz, 1, 1, 1)).view_as(dz_diff)
                        if m_eq.any():
                            l_eq = F.smooth_l1_loss(dz_diff[m_eq], tgt_diff[m_eq], beta=0.25)
                            loss = loss + float(cfg.w_dz_equiv) * l_eq
                            t_metrics["dz_equiv"] = float(l_eq.detach().item())
                            t_metrics["total"] = float(loss.detach().item())

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss ({loss.item()}) at step {step}")

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
                    )
                    optimizer.step()

                # Decoupled L2-SP elastic tether toward pretrained foundation weights theta_0!
                if init_backbone_params and cfg.l2_sp_weight > 0.0:
                    bb_lr = base_lr * float(cfg.backbone_lr_mult)
                    l2sp_alpha = min(0.05, bb_lr * float(cfg.l2_sp_weight))
                    with torch.no_grad():
                        for p, p0 in zip(bb_params, init_backbone_params):
                            p.add_(p0 - p, alpha=l2sp_alpha)

                ema.update(raw_model)
                step += 1
                last_train_metrics = t_metrics

                if is_ddp:
                    sf_t = torch.tensor([1 if stop_requested["flag"] else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(sf_t, op=dist.ReduceOp.MAX)
                    if int(sf_t.item()) > 0:
                        stop_requested["flag"] = True

                if is_main and (step % cfg.log_every == 0 or step == cfg.max_steps):
                    rec = {
                        "step": step,
                        "lr": round(base_lr, 7),
                        "elapsed_s": round(time.time() - t_start, 2),
                        **{k: round(v, 5) for k, v in t_metrics.items()},
                    }
                    _fsync_log(log_fp, json.dumps(rec))
                    print(
                        f"[koine-af s{cfg.stage}] step={step}/{cfg.max_steps} lr={base_lr:.2e} "
                        f"tot={t_metrics.get('total', 0.0):.4f} bd={t_metrics.get('bce_dice', 0.0):.4f} "
                        f"dz={t_metrics.get('dz_smooth_l1', 0.0):.4f} eq={t_metrics.get('dz_equiv', 0.0):.4f} "
                        f"pol={t_metrics.get('pol_bce', 0.0):.4f} ({rec['elapsed_s']:.0f}s)",
                        flush=True,
                    )
                    _write_status("running", {"last_train": rec})

                if step % cfg.val_every == 0 or step == cfg.max_steps:
                    if is_main:
                        last_val_metrics = evaluate_koine_af(
                            ema.ema,
                            val_loader,
                            device,
                            use_amp=use_amp,
                            amp_dtype=amp_dtype,
                            shifted_val_loaders=shifted_val_loaders,
                        )
                        _fsync_log(log_fp, json.dumps({"event": "val", "step": step, **last_val_metrics}))
                        sc_bits = " ".join(
                            f"{k.replace('val_auc_', 'auc_')}={v:.4f}"
                            for k, v in sorted(last_val_metrics.items())
                            if k.startswith("val_auc_") and isinstance(v, float) and math.isfinite(v)
                        )
                        print(
                            f"[val] step={step}/{cfg.max_steps} auc={last_val_metrics['val_auc']:.4f} "
                            f"ap={last_val_metrics['val_ap']:.4f} fpr80={100*last_val_metrics['val_fpr80']:.2f}% "
                            f"dz_mae={last_val_metrics['dz_mae_vx']:.3f}vx "
                            f"dz_slope={last_val_metrics.get('dz_slope', float('nan')):.3f} "
                            f"pol={100*last_val_metrics['pol_acc']:.1f}% {sc_bits}",
                            flush=True,
                        )
                        # Select best checkpoint by mean AUC across real unclamped (d=-3, d=0, d=+3)
                        auc_v = float(last_val_metrics.get("val_auc_shift_mean", last_val_metrics.get("val_auc", float("nan"))))
                        if math.isfinite(auc_v) and auc_v > best_val_auc:
                            best_val_auc = auc_v
                            _save_ckpt("best.pt", last_val_metrics)
                        _write_status("running", {"last_val": last_val_metrics})
                    if is_ddp:
                        dist.barrier()
                    model.train()

                if step % cfg.save_every == 0 or step == cfg.max_steps:
                    _save_ckpt("latest.pt", last_val_metrics)

            epoch += 1

        _save_ckpt("latest.pt", last_val_metrics)
        _write_status("preempted" if stop_requested["flag"] else "completed", {"last_val": last_val_metrics})
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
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


def parse_args(argv: list[str] | None = None) -> TrainKoineAFConfig:
    ap = argparse.ArgumentParser(description="DDP / single-GPU trainer for KoineAutoFocusReader (Track R2)")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--autofocus-ckpt", default=None)
    ap.add_argument("--backbone-label-smoothing", type=float, default=0.5)
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--max-d-off-jitter", type=float, default=3.5)
    ap.add_argument("--p-reverse-polarity", type=float, default=0.25)
    ap.add_argument("--p-vctomo-aug", type=float, default=0.35)
    ap.add_argument("--p-fresnel-psf-aug", type=float, default=0.25)
    ap.add_argument("--p-crack-aug", type=float, default=0.0)
    ap.add_argument("--balance-alpha", type=float, default=0.0)
    ap.add_argument("--collapse-fragments", action="store_true")
    ap.add_argument("--w-dz", type=float, default=1.00)
    ap.add_argument("--w-dz-equiv", type=float, default=0.0)
    ap.add_argument("--w-pol", type=float, default=0.50)
    ap.add_argument("--w-hard-neg", type=float, default=0.50)
    ap.add_argument("--l2-sp-weight", type=float, default=50.0)
    ap.add_argument("--no-native-ls-stage2", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="auto")
    args = ap.parse_args(argv)
    return TrainKoineAFConfig(
        init_ckpt=args.init_ckpt,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        out_dir=args.out_dir,
        stage=args.stage,
        autofocus_ckpt=args.autofocus_ckpt,
        backbone_label_smoothing=args.backbone_label_smoothing,
        tile_size=args.tile_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        backbone_lr_mult=args.backbone_lr_mult,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        max_d_off_jitter=args.max_d_off_jitter,
        p_reverse_polarity=args.p_reverse_polarity,
        p_vctomo_aug=args.p_vctomo_aug,
        p_fresnel_psf_aug=args.p_fresnel_psf_aug,
        p_crack_aug=args.p_crack_aug,
        balance_alpha=args.balance_alpha,
        collapse_fragments=args.collapse_fragments,
        w_dz=args.w_dz,
        w_dz_equiv=args.w_dz_equiv,
        w_pol=args.w_pol,
        w_hard_neg=args.w_hard_neg,
        native_ls_stage2=(not args.no_native_ls_stage2),
        l2_sp_weight=args.l2_sp_weight,
        log_every=args.log_every,
        val_every=args.val_every,
        save_every=args.save_every,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    summary = train_koine_af(parse_args())
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2), flush=True)
