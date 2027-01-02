#!/usr/bin/env python3
"""DDP (1..8xA800) Sub-Pixel Trainer for Drop-In `AutoFocus3D-v3` (`Dreamskid v2026.12.27.1` `face_offset + written_side`).

Cures the `+1.0..+1.7 vx` inward writeback overshoot of Wave-5 `autofocus3d_v2.pt` at `+0.00 s/crop`
inference latency by directly supervising `AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5)` on HARMOS-aligned
`20261223 vctomo` slabs paired with `0.11 vx` precision `face_offset`, `written_side`, and `packing` rasters
(plus seamless fallback support for standard `v3p1`/`vctomo` shards via synthetic axial jitter).

Hard Competition & Parity Invariants:
  1. **100% Drop-In `.pt` Checkpoint (`focus_best.pt` / `best.pt` / `latest.pt`):**
     Saves exact `{"focus_ema_state_dict", "focus_state_dict", "max_shift": 5.5, ...}` loadable with
     `strict=True` in `roster_builder.py`, `PeelFirstAutoFocus3DPredictor`, `infer_volume.py`, and
     `train_nestor_af_lpai.py`.
  2. **Exact `PeelFirst` Input Normalization Parity:**
     Uses `inpaint_invalid_slab_gpu(iters=6)` -> `fast_mad(..., nb=2048, min_valid=500, zero_invalid=False)`
     matching `peel_first_3d.py:701-702` bit-for-bit!
  3. **Exact Sign Conventions (`verso -> recto` increasing depth index):**
     - Resampling at `z_in + d_jitter` moves physical written face `face_offset` to `z_new = face_offset - d_jitter`.
     - `target_dz_fwd = clamp(face_offset - d_jitter, -max_dz, +max_dz)` (`AutoFocus3D` predicts `+z_new`).
     - Under depth reversal (`is_reversed=True`), `target_dz_rev = -target_dz_fwd`, and `written_side` flips sign.
     - Supervises BOTH `recto_logit` (tile-level) AND `pol_map` (spatial) so every parameter fires in DDP (`find_unused_parameters=False`).
  4. **Fail-Closed Reserved-Z, Held-Out, Lockbox & `PHerc0800` Moat Firewall:**
     Blocks all 13 GP reserved top-1/3s, held-out/stress scrolls (`1447, 1451, 0841, 0211, 0358, 0826, 1545`),
     all 3 lockbox scrolls (`0306B, 0846A, 0846B`), and `PHerc0800` eval moats (`[5000,5600)`, `[6600,7200)`,
     `[11500,14000)`), provenance-checks `--init-focus-ckpt`, and writes row-level `training_disclosure_run.csv`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import fnmatch
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any, Sequence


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

from vesuvius3d.pipeline.roster_builder import assert_compliant_checkpoint_path
from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu
from vesuvius3d.readers.koine_planar import fast_mad
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D
from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    assert_shard_npz_allowed,
    is_eligible_scroll,
    load_eligible_scrolls,
    normalize_scroll_id,
    normalize_volume_id,
)
from vesuvius3d.train.dataset import (
    ScrollBalancedSampler,
    TarShardRef,
    discover_shards,
    index_tar_shards,
)
from vesuvius3d.train.train_localized_v5 import (
    ModelEMA,
    _atomic_write_json,
    _cosine_lr,
    _fsync_log,
    _init_distributed,
    _utc_now,
)

# Strict competition firewall: held-out dev + 4-scroll stress + 3-scroll virgin lockbox!
HELDOUT_AND_LOCKBOX_SCROLLS: frozenset[str] = frozenset(
    {
        "PHerc1447",
        "PHerc1451",
        "PHerc0841",
        "PHerc0211",
        "PHerc0358",
        "PHerc0826",
        "PHerc1545",
        "PHerc0306B",
        "PHerc0846A",
        "PHerc0846B",
    }
)
PHERC0800_MOAT_Z_RANGES: tuple[tuple[int, int], ...] = (
    (5000, 5600),
    (6600, 7200),
    (11500, 14000),
)


@dataclass
class TrainAutoFocusV3Config:
    train_dir: str
    out_dir: str
    val_dir: str | None = None
    val_split_frac: float = 0.08
    val_only_measured: bool = False
    margin_z: int = 256
    dreamskid_sample_frac: float = 0.0
    abs_dz_only_measured: bool = False
    w_dz_equiv: float = 0.0
    eq_valid_bound: float = 4.5
    init_focus_ckpt: str | None = None
    rc_out_dir: str | None = None
    exclude_shard_patterns: tuple[str, ...] = ()
    tile_size: int = 224
    layers: int = 21
    in_ch: int = 1
    spatial_stride: int = 16
    max_shift: float = 5.5
    max_dz_target: float = 4.5
    max_d_jitter: float = 3.5
    p_zero_jitter: float = 0.25
    p_reverse_polarity: float = 0.50
    paired_polarity: bool = True
    p_rot180: float = 0.50
    p_intensity_aug: float = 0.40
    p_vctomo_aug: float = 0.0
    balance_alpha: float = 0.5
    collapse_fragments: bool = True
    batch_size: int = 8
    num_workers: int = 4
    max_steps: int = 2000
    warmup_steps: int = 120
    lr: float = 2.0e-4
    min_lr: float = 1.0e-5
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.992
    l2_sp_weight: float = 15.0
    huber_beta: float = 0.50
    w_dz: float = 1.0
    w_dz_rev: float = 0.50
    w_pol_tile: float = 0.50
    w_pol_spatial: float = 0.35
    packed_weight: float = 1.50
    human_weight: float = 1.50
    subpix_weight: float = 1.50
    anti_shortcut_pol_weight: float = 1.0
    log_every: int = 25
    val_every: int = 100
    save_every: int = 200
    amp_dtype: str = "bf16"
    seed: int = 42
    resume: str | None = None
    nvme_stage_root: str = os.path.join(os.environ.get("TMPDIR", "/tmp"), "vesuvius_af3_stage")


# --------------------------------------------------------------------------- Shard Discovery & Firewall


def resolve_shard_sources(
    spec: str,
    stage_root: Path,
    *,
    is_ddp: bool,
    local_rank: int,
) -> list[Path | TarShardRef]:
    """Resolve comma-separated shard dirs and/or uncompressed `.tar` archives with zero extraction."""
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
        elif p.is_file() and p.suffix.lower() == ".npz":
            resolved_dirs.append(p)
        else:
            raise FileNotFoundError(f"Shard source does not exist: {p}")
    if is_ddp:
        dist.barrier()
    all_shards: list[Path | TarShardRef] = list(tar_refs)
    for d in resolved_dirs:
        all_shards.extend(discover_shards(d))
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
            elif pat in s_full or pat in s_name:
                matched = True
                break
        if matched:
            n_excl += 1
        else:
            kept.append(s)
    if not kept:
        raise RuntimeError(f"All {len(shards)} shards excluded by exclude_shard_patterns={pats!r}")
    return kept, n_excl


def guard_and_disclose_shard(
    tp: Path | TarShardRef,
    elig_cfg: dict[str, Any],
    *,
    split: str = "train",
    margin_z: int = 256,
) -> list[dict[str, Any]]:
    """Fail-closed Reserved-Z (`margin_z >= 256`), held-out, lockbox, and PHerc0800 moat firewall + disclosure rows."""
    mz = int(margin_z)
    if mz < 256:
        raise ValueError(f"margin_z must be >= 256 (fixed competition Reserved-Z firewall), got {margin_z!r}")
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
                # Explicit PHerc0800 eval-moat guard (level-0 coordinates, padded by margin_z)!
                if sc == "PHerc0800" and z0_l0 != "" and z1_l0 != "":
                    for m_lo, m_hi in PHERC0800_MOAT_Z_RANGES:
                        if (int(z1_l0) + mz) > m_lo and (int(z0_l0) - mz) < m_hi:
                            raise ReservedRegionViolationError(
                                f"PHERC0800 EVAL MOAT VIOLATION (margin_z={mz}): z=[{z0_l0}, {z1_l0}) overlaps [{m_lo}, {m_hi}) in {tp}"
                            )
                elig = is_eligible_scroll(sc)
                if elig and sc in elig_cfg["scrolls"] and z1_l0 != "":
                    z_res = int(elig_cfg["scrolls"][sc]["z_reserved_start"])
                    margin_below = int(z_res) - int(z1_l0)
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


# --------------------------------------------------------------------------- Depth Resampling & Dataset


def resample_depth_reflect_safe(
    vol_khw: torch.Tensor,
    shift_layers: float,
    out_layers: int,
    *,
    z_lo_valid: int = 0,
    z_hi_valid: int | None = None,
) -> torch.Tensor:
    """Continuously resample `(K, H, W)` along depth at `center + z_out + shift_layers`.

    If `shift_layers = +delta`, sampling at `z_in + delta` moves a feature sitting at `z = +f`
    to `z_new = f - delta` inside the output stack. Uses real unclamped slices whenever
    `[z_lo_valid, z_hi_valid]` covers the window, and smooth mirrored reflection (NEVER flat
    constant edge-duplication!) if a short `K == out_layers` stack shifts past its edge.
    """
    k_in = int(vol_khw.shape[0])
    lo = max(0, int(z_lo_valid))
    hi = (k_in - 1) if z_hi_valid is None else min(k_in - 1, int(z_hi_valid))
    if hi <= lo:
        lo, hi = 0, k_in - 1
    center_in = 0.5 * float(k_in - 1)
    half_out = 0.5 * float(out_layers - 1)
    coords = torch.linspace(-half_out, half_out, out_layers, dtype=torch.float32) + center_in + float(shift_layers)

    # Reflect coordinates smoothly inside [lo, hi] to avoid constant-slice border-copy shortcuts on K=21 shards
    span = float(hi - lo)
    if span > 0.0:
        rel = coords - float(lo)
        period = 2.0 * span
        mod = torch.remainder(rel, period)
        reflected = torch.where(mod > span, period - mod, mod) + float(lo)
        coords = reflected.clamp(float(lo), float(hi))
    else:
        coords = coords.clamp(0.0, float(k_in - 1))

    i0 = coords.floor().long().clamp(0, k_in - 1)
    i1 = (i0 + 1).clamp(0, k_in - 1)
    frac = (coords - i0.float()).view(out_layers, 1, 1)
    return (1.0 - frac) * vol_khw[i0] + frac * vol_khw[i1]


def compute_autofocus_targets(
    *,
    face_offset_hw: torch.Tensor,
    face_valid_hw: torch.Tensor,
    written_side_hw: torch.Tensor,
    d_jitter: float,
    is_reversed: bool,
    max_dz_target: float,
) -> dict[str, torch.Tensor]:
    """Exact sign-verified target generator for `AutoFocus3D-v3` depth (`dz`) and polarity (`pol`).

    Sign proof:
      - In unflipped (`verso -> recto`) coordinates, shifting the sampling grid by `+d_jitter`
        moves the physical written face from `face_offset` to `z_new = face_offset - d_jitter`.
      - Under depth reversal (`is_reversed=True`, `z -> -z`), the same physical written face moves
        to `z_rev = -(face_offset - d_jitter) = d_jitter - face_offset`, and `written_side` negates!
      - `pol_target_hw = 1.0` where effective `written_side > 0` (recto-up) and `0.0` where `< 0` (verso-up).
    """
    dz_signed = face_offset_hw.float() - float(d_jitter)
    if is_reversed:
        dz_signed = -dz_signed
    dz_target = dz_signed.clamp(-float(max_dz_target), float(max_dz_target))
    dz_target = torch.where(face_valid_hw, dz_target, torch.zeros_like(dz_target))

    eff_side = (-written_side_hw.float()) if is_reversed else written_side_hw.float()
    pol_valid = eff_side.abs() > 0.5
    pol_target_hw = (eff_side > 0.0).float()

    if bool(pol_valid.any().item()):
        mean_side = float(eff_side[pol_valid].mean().item())
        tile_pol_valid = abs(mean_side) >= 0.5
        tile_pol_target = 1.0 if mean_side > 0.0 else 0.0
    else:
        tile_pol_valid = False
        tile_pol_target = 0.0

    return {
        "dz_target": dz_target,
        "dz_valid": face_valid_hw.bool(),
        "pol_target_hw": pol_target_hw,
        "pol_valid_hw": pol_valid.bool(),
        "pol_tile_target": torch.tensor(tile_pol_target, dtype=torch.float32),
        "pol_tile_valid": torch.tensor(tile_pol_valid, dtype=torch.bool),
    }


def _load_af3_shard_payload(path: Path | TarShardRef, sample_idx: int | None = None) -> dict[str, Any]:
    """Load a `Dreamskid` sub-pixel `.npz` shard OR standard `v3p1`/`vctomo` `.npz` shard."""
    src: Any = io.BytesIO(path.read_bytes()) if isinstance(path, TarShardRef) else path

    def _pick(arr: np.ndarray, idx: int | None) -> np.ndarray:
        return arr[idx] if idx is not None else arr

    def _pick_scalar(arr: Any, idx: int | None, default: Any) -> Any:
        if arr is None:
            return default
        a = np.asarray(arr)
        if idx is not None and a.ndim >= 1:
            return a[idx].item() if hasattr(a[idx], "item") else a[idx]
        return a.item() if a.ndim == 0 else a[0].item()

    with np.load(src, allow_pickle=False) as d:
        ct_key = "ct_nat" if "ct_nat" in d.files else ("ct" if "ct" in d.files else None)
        if ct_key is None:
            raise KeyError(f"Shard {path} missing 'ct_nat' / 'ct' array (keys: {d.files})")
        raw_ct = d[ct_key]
        i = (0 if sample_idx is None else int(sample_idx)) if raw_ct.ndim == 4 else None
        ct = np.asarray(_pick(raw_ct, i), dtype=np.uint8)
        _, h, w = ct.shape

        d_off = float(_pick_scalar(d["d_off"], i, 0.0)) if "d_off" in d.files else 0.0
        scroll = str(_pick_scalar(d["scroll"], i, path.parent.name)) if "scroll" in d.files else path.parent.name
        if "label_source" in d.files:
            label_source = str(_pick_scalar(d["label_source"], i, "standard"))
        elif "source" in d.files:
            label_source = str(_pick_scalar(d["source"], i, "standard"))
        else:
            label_source = "standard"

        # Optional per-pixel Dreamskid sub-pixel rasters (`face_offset`: float16/32 (H,W), NaN where unmeasured)
        has_face_offset = "face_offset" in d.files
        if has_face_offset:
            fo = np.asarray(_pick(d["face_offset"], i), dtype=np.float32)
        else:
            # Standard v3p1/vctomo shards place true recto at `-d_off`
            fo = np.full((h, w), -d_off, dtype=np.float32)

        # `written_side`: supports BOTH scalar int8 (canonical w18_dreamskid_vctomo_subpix.tar) AND 2D (H, W) int8!
        if "written_side" in d.files:
            ws_raw = np.asarray(d["written_side"])
            if i is not None and ws_raw.ndim >= 1 and ws_raw.shape[0] == raw_ct.shape[0]:
                ws_raw = ws_raw[i]
            if ws_raw.ndim == 0 or ws_raw.size == 1:
                ws = np.full((h, w), int(ws_raw.reshape(-1)[0]), dtype=np.int8)
            elif ws_raw.shape == (h, w):
                ws = ws_raw.astype(np.int8)
            else:
                raise ValueError(f"Unsupported written_side shape {ws_raw.shape} for CT {(h, w)} in {path}")
        else:
            # Verified verso->recto standard shards have written_side = +1 everywhere on valid sheet
            ws = np.ones((h, w), dtype=np.int8)

        if "packing" in d.files:
            pk = np.nan_to_num(np.asarray(_pick(d["packing"], i), dtype=np.float32), nan=0.0)
        else:
            pk = np.zeros((h, w), dtype=np.float32)

        # Valid-sheet supervision mask: NEVER fall back to `ink_mask` (ink is sparse/empty on blank papyrus;
        # `face_offset` encodes unmeasured regions via NaN and `ct_valid_2d` filters zero CT borders!).
        if "mask" in d.files:
            sup_mask = np.asarray(_pick(d["mask"], i)) > 0
        elif "valid_mask" in d.files:
            sup_mask = np.asarray(_pick(d["valid_mask"], i)) > 0
        else:
            sup_mask = np.ones((h, w), dtype=bool)

        return {
            "ct": ct,
            "face_offset": fo,
            "has_face_offset": has_face_offset,
            "written_side": ws,
            "packing": pk,
            "sup_mask": sup_mask.astype(bool),
            "scroll": scroll,
            "label_source": label_source,
        }


class AutoFocusV3Dataset(Dataset):
    """Dataset delivering `PeelFirst`-identical `fast_mad` 21-layer slabs + sub-pixel `dz` & `pol` targets."""

    def __init__(
        self,
        shards: Sequence[Path | TarShardRef],
        *,
        layers: int = 21,
        tile_size: int = 224,
        in_ch: int = 1,
        max_dz_target: float = 4.5,
        max_d_jitter: float = 3.5,
        p_zero_jitter: float = 0.25,
        p_reverse_polarity: float = 0.50,
        p_rot180: float = 0.50,
        p_intensity_aug: float = 0.40,
        p_vctomo_aug: float = 0.0,
        include_equiv_view: bool = False,
        train: bool = True,
        fixed_jitter: float | None = None,
        force_reverse: bool | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.shards = list(shards)
        if not self.shards:
            raise ValueError("AutoFocusV3Dataset requires at least one shard")
        if int(in_ch) not in (1, 2):
            raise ValueError(f"AutoFocusV3Dataset supports in_ch in (1, 2), got {in_ch!r}")
        self.layers = int(layers)
        self.tile_size = int(tile_size)
        self.in_ch = int(in_ch)
        self.max_dz_target = float(max_dz_target)
        self.max_d_jitter = float(max_d_jitter)
        self.p_zero_jitter = float(p_zero_jitter)
        self.p_reverse_polarity = float(p_reverse_polarity)
        self.p_rot180 = float(p_rot180)
        self.p_intensity_aug = float(p_intensity_aug)
        self.p_vctomo_aug = float(p_vctomo_aug)
        self.include_equiv_view = bool(include_equiv_view)
        self.train = bool(train)
        self.fixed_jitter = fixed_jitter
        self.force_reverse = force_reverse
        self._base_seed = int(seed)
        self._epoch = 0
        self._call_counter = 0

        self._entries: list[tuple[Path | TarShardRef, int | None]] = []
        self.scrolls: list[str] = []
        self.has_face_offset: list[bool] = []

        def _inspect(p: Path | TarShardRef) -> list[tuple[int | None, str, bool]]:
            s_ctx = p.open_stream() if isinstance(p, TarShardRef) else None
            try:
                src: Any = s_ctx if s_ctx is not None else p
                with np.load(src, allow_pickle=False) as d:
                    has_fo = ("face_offset" in d.files) and bool(np.isfinite(np.asarray(d["face_offset"])).any())
                    if "scroll" in d.files:
                        sc_a = np.asarray(d["scroll"])
                        if sc_a.ndim >= 1 and sc_a.size > 1:
                            return [(i, str(sc_a[i]), has_fo) for i in range(int(sc_a.shape[0]))]
                        return [(None, str(sc_a.item() if sc_a.ndim == 0 else sc_a[0]), has_fo)]
                    return [(None, p.parent.name, has_fo)]
            finally:
                if s_ctx is not None:
                    s_ctx.close()

        if len(self.shards) >= 64:
            with ThreadPoolExecutor(max_workers=16) as ex:
                inspected = list(ex.map(_inspect, self.shards))
        else:
            inspected = [_inspect(p) for p in self.shards]
        for p, ent_list in zip(self.shards, inspected):
            for idx, sc, has_fo in ent_list:
                self._entries.append((p, idx))
                self.scrolls.append(sc)
                self.has_face_offset.append(bool(has_fo))

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _separable_blur3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Separable 3D Gaussian low-pass filter on `(K, H, W)` tensor (zero external deps)."""
        if sigma <= 0.1:
            return x
        rad = max(1, int(math.ceil(2.5 * float(sigma))))
        ax = torch.arange(-rad, rad + 1, dtype=x.dtype, device=x.device)
        k1 = torch.exp(-0.5 * (ax / float(sigma)) ** 2)
        k1 = k1 / k1.sum().clamp_min(1e-8)
        y = x.unsqueeze(0).unsqueeze(0)
        y = F.pad(y, (rad, rad, 0, 0, 0, 0), mode="replicate")
        y = F.conv3d(y, k1.view(1, 1, 1, 1, -1))
        y = F.pad(y, (0, 0, rad, rad, 0, 0), mode="replicate")
        y = F.conv3d(y, k1.view(1, 1, 1, -1, 1))
        y = F.pad(y, (0, 0, 0, 0, rad, rad), mode="replicate")
        y = F.conv3d(y, k1.view(1, 1, -1, 1, 1))
        return y[0, 0]

    @classmethod
    def _vctomo_spectral_aug(cls, ct: torch.Tensor, valid: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """Simulate `20261223 vctomo-pag1000` unsharp-mask + Nyquist white-noise + air-shift physics.

        Uses normalized Gaussian convolution (`blur(ct * valid) / blur(valid)`) so mask/hole borders
        never suffer artificial `+50..+75` bright halo rims from zero-filled invalid voxels.
        """
        sigma = float(rng.uniform(0.9, 1.4))
        alpha = float(rng.uniform(0.35, 1.25))
        vf = valid.to(ct.dtype)
        num = cls._separable_blur3d(ct * vf, sigma)
        den = cls._separable_blur3d(vf, sigma).clamp_min(1e-4)
        blurred = torch.where(valid, num / den, ct)
        x = ct + alpha * (ct - blurred)
        valid_sd = float(ct[valid].std().item()) if valid.any() else 25.0
        noise_sd = float(rng.uniform(0.06, 0.16)) * max(valid_sd, 10.0)
        x = x + torch.from_numpy(rng.normal(0.0, noise_sd, size=x.shape).astype(np.float32))
        air_shift = float(rng.uniform(-10.0, -2.0))
        x = x + air_shift
        return torch.where(valid, x.clamp(1.0, 255.0), torch.zeros_like(x))

    @staticmethod
    def _intensity_aug(ct: torch.Tensor, valid: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        gamma = float(rng.uniform(0.88, 1.15))
        scale = float(rng.uniform(0.92, 1.10))
        shift = float(rng.uniform(-8.0, 8.0))
        noise_sd = float(rng.uniform(0.0, 3.5))
        x = ((ct / 255.0).clamp(1e-4, 1.0).pow(gamma) * 255.0) * scale + shift
        if noise_sd > 0.0:
            x = x + torch.from_numpy(rng.normal(0.0, noise_sd, size=x.shape).astype(np.float32))
        return torch.where(valid, x.clamp(1.0, 255.0), torch.zeros_like(x))

    def __getitem__(self, index: int) -> dict[str, Any]:
        sp, s_idx = self._entries[index]
        pay = _load_af3_shard_payload(sp, sample_idx=s_idx)

        if self.train:
            w_info = torch.utils.data.get_worker_info()
            wid = int(w_info.id) if w_info is not None else 0
            self._call_counter += 1
            rng = np.random.default_rng(
                np.random.SeedSequence([self._base_seed, wid, self._epoch, int(index), self._call_counter])
            )
        else:
            rng = np.random.default_rng(self._base_seed + int(index))

        ct = torch.from_numpy(pay["ct"].astype(np.float32))  # (K, H, W)
        fo = torch.from_numpy(pay["face_offset"].astype(np.float32))
        ws = torch.from_numpy(pay["written_side"].astype(np.int8))
        pk = torch.from_numpy(pay["packing"].astype(np.float32))
        sup = torch.from_numpy(pay["sup_mask"].astype(bool))

        # Spatial crop or pad to tile_size
        _, h, w = ct.shape
        t = self.tile_size
        if h >= t and w >= t:
            if self.train:
                y0 = int(rng.integers(0, h - t + 1))
                x0 = int(rng.integers(0, w - t + 1))
            else:
                y0 = (h - t) // 2
                x0 = (w - t) // 2
            ct = ct[:, y0 : y0 + t, x0 : x0 + t]
            fo = fo[y0 : y0 + t, x0 : x0 + t]
            ws = ws[y0 : y0 + t, x0 : x0 + t]
            pk = pk[y0 : y0 + t, x0 : x0 + t]
            sup = sup[y0 : y0 + t, x0 : x0 + t]
        else:
            ph, pw = max(0, t - h), max(0, t - w)
            ct = F.pad(ct, (0, pw, 0, ph))[:, :t, :t]
            fo = F.pad(fo, (0, pw, 0, ph), value=float("nan"))[:t, :t]
            ws = F.pad(ws, (0, pw, 0, ph), value=0)[:t, :t]
            pk = F.pad(pk, (0, pw, 0, ph), value=0.0)[:t, :t]
            sup = F.pad(sup, (0, pw, 0, ph), value=False)[:t, :t]

        # Chirality-preserving rot180 ONLY (NEVER H/V mirror!)
        if self.train and rng.random() < self.p_rot180:
            ct = torch.rot90(ct, 2, dims=(1, 2))
            fo = torch.rot90(fo, 2, dims=(0, 1))
            ws = torch.rot90(ws, 2, dims=(0, 1))
            pk = torch.rot90(pk, 2, dims=(0, 1))
            sup = torch.rot90(sup, 2, dims=(0, 1))

        # Determine exact asymmetric reflection-free axial shift bounds [min_safe_delta, max_safe_delta]!
        # Matches `train_nestor_af_lpai.py:782-795`: even when valid slices are asymmetric (e.g. [2..24] in K=25),
        # sampled depth indices stay strictly inside [z_lo_v, z_hi_v] (ZERO mirror-fold shortcut!).
        k_in = int(ct.shape[0])
        nz = torch.nonzero((ct > 0.0).any(dim=(1, 2)), as_tuple=False).flatten()
        z_lo_v = int(nz[0].item()) if nz.numel() > 0 else 0
        z_hi_v = int(nz[-1].item()) if nz.numel() > 0 else (k_in - 1)
        center_in = 0.5 * float(k_in - 1)
        half_out = 0.5 * float(self.layers - 1)
        min_safe_delta = float(z_lo_v) + half_out - center_in
        max_safe_delta = float(z_hi_v) - half_out - center_in
        if min_safe_delta > max_safe_delta:
            eff_lo = eff_hi = 0.0
        else:
            eff_lo = max(-self.max_d_jitter, min_safe_delta)
            eff_hi = min(self.max_d_jitter, max_safe_delta)
            if eff_lo > eff_hi:
                eff_lo = eff_hi = 0.5 * (min_safe_delta + max_safe_delta)

        # Apply vctomo spectral augmentation on the full CT stack BEFORE slicing primary/equiv views
        # so both shifted views share identical scan-physics transfer (note: intensity aug still hits primary only).
        if self.train and self.p_vctomo_aug > 0.0 and rng.random() < self.p_vctomo_aug:
            ct = self._vctomo_spectral_aug(ct, ct > 0.0, rng)

        if self.fixed_jitter is not None:
            d_jitter = float(self.fixed_jitter)
        elif self.train and (eff_hi - eff_lo) > 1e-6:
            if rng.random() < self.p_zero_jitter and eff_lo <= 0.0 <= eff_hi:
                d_jitter = 0.0
            else:
                d_jitter = float(rng.uniform(eff_lo, eff_hi))
        else:
            d_jitter = float(min(max(0.0, eff_lo), eff_hi))

        ct_21 = resample_depth_reflect_safe(ct, d_jitter, self.layers, z_lo_valid=z_lo_v, z_hi_valid=z_hi_v)
        valid_ct = ct_21 > 0.0
        if self.train and self.p_intensity_aug > 0.0 and rng.random() < self.p_intensity_aug:
            ct_21 = self._intensity_aug(ct_21, valid_ct, rng)

        if self.force_reverse is not None:
            is_reversed = bool(self.force_reverse)
        elif self.train:
            is_reversed = bool(rng.random() < self.p_reverse_polarity)
        else:
            is_reversed = False

        if is_reversed:
            ct_21 = ct_21.flip(0)
            valid_ct = valid_ct.flip(0)

        # Canonical PeelFirst normalization (`peel_first_3d.py:701-702`) + optional ch1 raw_ct200!
        inpainted = inpaint_invalid_slab_gpu(ct_21.unsqueeze(0), valid_ct.unsqueeze(0), iters=6)[0]
        x_mad = fast_mad(inpainted.unsqueeze(0), valid_ct.unsqueeze(0), nb=2048, min_valid=500, zero_invalid=False)  # (1, 21, H, W)
        if self.in_ch == 2:
            x_raw = inpainted.float().clamp(0.0, 200.0).div(255.0).unsqueeze(0)
            x_norm = torch.cat((x_mad, x_raw), dim=0)  # (2, 21, H, W)
        else:
            x_norm = x_mad

        ct_valid_2d = valid_ct.float().mean(dim=0) > 0.5
        valid_2d = sup & ct_valid_2d
        face_valid = valid_2d & torch.isfinite(fo)
        ws_masked = torch.where(valid_2d, ws, torch.zeros_like(ws))
        tgts = compute_autofocus_targets(
            face_offset_hw=torch.nan_to_num(fo, nan=0.0),
            face_valid_hw=face_valid,
            written_side_hw=ws_masked,
            d_jitter=d_jitter,
            is_reversed=is_reversed,
            max_dz_target=self.max_dz_target,
        )

        is_packed = (pk >= 1.5) & valid_2d
        is_air = (pk >= 0.5) & (pk < 1.5) & valid_2d
        is_human = "human" in str(pay["label_source"]).lower()
        # Anti-shortcut air-gap brightness diagnostic: `c_wide = mean(lo) - mean(hi)` on the actual
        # 21-layer oriented slab. When `(2*pol - 1) * c_wide < 0` (e.g. recto-up sheet sitting in an air
        # gap with inverted dark->bright slope), brightness-gradient shortcuts fail!
        if bool(valid_2d.any().item()):
            lo_sl = ct_21[2:9][:, valid_2d].mean()
            hi_sl = ct_21[12:19][:, valid_2d].mean()
            c_wide_val = float((lo_sl - hi_sl).item())
        else:
            c_wide_val = 0.0
        pt_val_f = float(tgts["pol_tile_target"].item())
        is_anti_cwide = bool(tgts["pol_tile_valid"].item()) and (((2.0 * pt_val_f - 1.0) * c_wide_val) < 0.0)

        out_item: dict[str, Any] = {
            "x": x_norm.float(),
            "valid_2d": valid_2d.unsqueeze(0),
            "dz_target": tgts["dz_target"].unsqueeze(0),
            "dz_valid": tgts["dz_valid"].unsqueeze(0),
            "pol_target_hw": tgts["pol_target_hw"].unsqueeze(0),
            "pol_valid_hw": tgts["pol_valid_hw"].unsqueeze(0),
            "pol_tile_target": tgts["pol_tile_target"],
            "pol_tile_valid": tgts["pol_tile_valid"],
            "is_packed": is_packed.unsqueeze(0),
            "is_air": is_air.unsqueeze(0),
            "is_reversed": torch.tensor(is_reversed, dtype=torch.bool),
            "has_face_offset": torch.tensor(bool(pay["has_face_offset"]), dtype=torch.bool),
            "is_human": torch.tensor(is_human, dtype=torch.bool),
            "is_anti_cwide": torch.tensor(is_anti_cwide, dtype=torch.bool),
            "d_jitter": torch.tensor(d_jitter, dtype=torch.float32),
            "scroll": pay["scroll"],
        }
        if self.train and self.include_equiv_view:
            eq_lo = max(-4.5, min_safe_delta)
            eq_hi = min(4.5, max_safe_delta)
            if (eq_hi - eq_lo) < 0.5:
                delta_eq = 0.0
            else:
                hi_delta = eq_hi - d_jitter
                lo_delta = eq_lo - d_jitter
                span_eq = 0.5 * (eq_hi - eq_lo)
                max_mag = min(3.0, max(0.5, span_eq))
                min_mag = min(1.25, max(0.5, 0.5 * span_eq))
                cands: list[float] = []
                if hi_delta >= min_mag:
                    cands.append(float(rng.uniform(min_mag, min(max_mag, hi_delta))))
                if -lo_delta >= min_mag:
                    cands.append(-float(rng.uniform(min_mag, min(max_mag, -lo_delta))))
                if cands:
                    delta_eq = cands[int(rng.integers(0, len(cands)))]
                elif hi_delta >= 0.5 or -lo_delta >= 0.5:
                    delta_eq = hi_delta if hi_delta >= -lo_delta else lo_delta
                else:
                    delta_eq = 0.0
            ct_eq = resample_depth_reflect_safe(
                ct, d_jitter + delta_eq, self.layers, z_lo_valid=z_lo_v, z_hi_valid=z_hi_v
            )
            valid_eq = ct_eq > 0.0
            if is_reversed:
                ct_eq = ct_eq.flip(0)
                valid_eq = valid_eq.flip(0)
            inp_eq = inpaint_invalid_slab_gpu(ct_eq.unsqueeze(0), valid_eq.unsqueeze(0), iters=6)[0]
            x_mad_eq = fast_mad(inp_eq.unsqueeze(0), valid_eq.unsqueeze(0), nb=2048, min_valid=500, zero_invalid=False)
            if self.in_ch == 2:
                x_raw_eq = inp_eq.float().clamp(0.0, 200.0).div(255.0).unsqueeze(0)
                x_eq_norm = torch.cat((x_mad_eq, x_raw_eq), dim=0)
            else:
                x_eq_norm = x_mad_eq
            valid_2d_eq = sup & (valid_eq.float().mean(dim=0) > 0.5)
            out_item["x_eq"] = x_eq_norm.float()
            out_item["valid_2d_eq"] = valid_2d_eq.unsqueeze(0)
            out_item["delta_eq"] = torch.tensor(delta_eq, dtype=torch.float32)
        return out_item


# --------------------------------------------------------------------------- Loss & Evaluation


def make_antithetic_paired_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Append bit-exact depth-reversed antithetic twins on GPU (`0.0` diff vs pre-norm flip).

    Guarantees exact 50/50 polarity balance in every micro-batch, cancels symmetric `z_peak`
    shortcuts in `pol_head` / `pol_spatial`, and enforces `dz(flip(x)) == -dz(x)` anti-bias
    symmetry with ZERO extra disk/tar/CPU I/O!
    """
    rev: dict[str, Any] = {}
    for k, v in batch.items():
        if not isinstance(v, torch.Tensor):
            rev[k] = list(v) + list(v) if isinstance(v, (list, tuple)) else v
            continue
        if k in ("x", "x_eq"):
            v_rev = v.flip(2)
        elif k == "dz_target":
            v_rev = -v
        elif k in ("pol_target_hw", "pol_tile_target"):
            v_rev = 1.0 - v
        elif k == "is_reversed":
            v_rev = ~v
        else:
            v_rev = v
        rev[k] = torch.cat([v, v_rev], dim=0)
    return rev


class _MeasuredPoolBalancedSampler(torch.utils.data.Sampler[int]):
    """Deterministic DDP sampler maintaining exact `(measured_frac, 1 - measured_frac)` pool ratio with scroll balance."""

    def __init__(
        self,
        has_face_offset: Sequence[bool],
        scrolls: Sequence[str],
        *,
        num_samples: int,
        measured_frac: float = 0.40,
        balance_alpha: float = 0.5,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        n = len(has_face_offset)
        self.world_size = max(1, int(world_size))
        self.rank = int(rank) % self.world_size
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples_per_rank = max(1, int(math.ceil(float(num_samples) / float(self.world_size))))
        self.total_size = self.num_samples_per_rank * self.world_size

        pools: dict[str, list[int]] = {"measured": [], "unmeasured": []}
        for i, hfo in enumerate(has_face_offset):
            pools["measured" if hfo else "unmeasured"].append(i)
        mf = min(max(float(measured_frac), 0.05), 0.95)
        mass = {"measured": mf, "unmeasured": 1.0 - mf}
        active = sum(mass[k] for k, idxs in pools.items() if idxs)
        weights = np.zeros(n, dtype=np.float64)
        for k, idxs in pools.items():
            if not idxs:
                continue
            pm = mass[k] / max(active, 1e-12)
            cnts = Counter(scrolls[i] for i in idxs)
            rw = np.asarray([float(cnts[scrolls[i]]) ** (-float(balance_alpha)) for i in idxs], dtype=np.float64)
            rw /= max(float(rw.sum()), 1e-12)
            for j, idx in enumerate(idxs):
                weights[idx] = pm * rw[j]
        weights /= max(float(weights.sum()), 1e-12)
        self.weights = torch.from_numpy(weights)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * 9973)
        drawn = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        return iter(drawn[self.rank : self.total_size : self.world_size])

    def __len__(self) -> int:
        return self.num_samples_per_rank


def compute_af3_loss(
    dz_pred: torch.Tensor,
    recto_logit: torch.Tensor,
    pol_map: torch.Tensor,
    batch: dict[str, torch.Tensor],
    *,
    huber_beta: float = 0.50,
    w_dz: float = 1.0,
    w_dz_rev: float = 0.50,
    w_pol_tile: float = 0.50,
    w_pol_spatial: float = 0.35,
    packed_weight: float = 1.50,
    human_weight: float = 1.50,
    subpix_weight: float = 1.50,
    anti_shortcut_pol_weight: float = 1.0,
    abs_dz_only_measured: bool = False,
    dz_pred_eq: torch.Tensor | None = None,
    w_dz_equiv: float = 0.0,
    eq_valid_bound: float = 4.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted sub-pixel Huber `dz` loss + shift-equivariance + dual-scale polarity BCE."""
    dz_f = dz_pred.float()
    dz_tgt = batch["dz_target"].to(dz_f.device, dtype=torch.float32)
    dz_val = batch["dz_valid"].to(dz_f.device, dtype=torch.bool)
    is_packed = batch["is_packed"].to(dz_f.device, dtype=torch.bool)
    is_rev = batch["is_reversed"].to(dz_f.device, dtype=torch.bool)
    is_hum = batch["is_human"].to(dz_f.device, dtype=torch.bool)
    has_fo = batch["has_face_offset"].to(dz_f.device, dtype=torch.bool)

    if abs_dz_only_measured:
        dz_val = dz_val & has_fo.view(-1, 1, 1, 1)

    # Per-tile mean normalization prevents 200x dense-vs-sparse Dreamskid pixel count imbalance!
    l_dz = dz_f.sum() * 0.0
    if dz_val.any() and w_dz > 0.0:
        err = F.smooth_l1_loss(dz_f, dz_tgt, reduction="none", beta=float(huber_beta))
        wt = dz_val.float()
        if packed_weight != 1.0:
            wt = wt * torch.where(is_packed, float(packed_weight), 1.0)
        if human_weight != 1.0:
            wt = wt * torch.where(is_hum.view(-1, 1, 1, 1), float(human_weight), 1.0)
        if subpix_weight != 1.0:
            wt = wt * torch.where(has_fo.view(-1, 1, 1, 1), float(subpix_weight), 1.0)
        if w_dz_rev != 1.0:
            wt = wt * torch.where(is_rev.view(-1, 1, 1, 1), float(w_dz_rev), 1.0)
        tile_w = wt.sum(dim=(1, 2, 3))
        tile_ok = tile_w > 0.0
        if bool(tile_ok.any().item()):
            tile_loss = (err * wt).sum(dim=(1, 2, 3))[tile_ok] / tile_w[tile_ok].clamp_min(1.0)
            l_dz = l_dz + tile_loss.mean()

    l_eq = dz_f.sum() * 0.0
    if dz_pred_eq is not None:
        dz_eq_f = dz_pred_eq.float()
        l_eq = l_eq + dz_eq_f.sum() * 0.0
        if w_dz_equiv > 0.0 and "delta_eq" in batch:
            d_eq = batch["delta_eq"].to(dz_f.device, dtype=torch.float32).view(-1, 1, 1, 1)
            sign_eq = torch.where(is_rev.view(-1, 1, 1, 1), torch.ones_like(d_eq), -torch.ones_like(d_eq))
            exp_diff = sign_eq * d_eq
            v2_eq = batch["valid_2d"].to(dz_f.device, dtype=torch.bool) if "valid_2d" in batch else batch["dz_valid"].to(dz_f.device, dtype=torch.bool)
            if "valid_2d_eq" in batch:
                v2_eq = v2_eq & batch["valid_2d_eq"].to(dz_f.device, dtype=torch.bool)
            in_rng = (dz_f.detach().abs() <= float(eq_valid_bound)) & (dz_eq_f.detach().abs() <= float(eq_valid_bound))
            m_eq = (v2_eq & in_rng & (d_eq.abs() >= 0.5)).float()
            if bool((m_eq > 0.0).any().item()):
                eq_err = F.smooth_l1_loss(dz_eq_f - dz_f, exp_diff.expand_as(dz_f), reduction="none", beta=float(huber_beta))
                l_eq = l_eq + (eq_err * m_eq).sum() / m_eq.sum().clamp_min(1.0)

    r_log = recto_logit.float().reshape(-1)
    pt_tgt = batch["pol_tile_target"].to(r_log.device, dtype=torch.float32).reshape(-1)
    pt_val = batch["pol_tile_valid"].to(r_log.device, dtype=torch.bool).reshape(-1)
    is_anti_cw = (
        batch["is_anti_cwide"].to(r_log.device, dtype=torch.bool).reshape(-1)
        if "is_anti_cwide" in batch
        else torch.zeros_like(pt_val)
    )
    l_pol_t = r_log.sum() * 0.0
    if pt_val.any() and w_pol_tile > 0.0:
        bce_t = F.binary_cross_entropy_with_logits(r_log[pt_val], pt_tgt[pt_val], reduction="none")
        if anti_shortcut_pol_weight != 1.0:
            wt_t = torch.where(is_anti_cw[pt_val], float(anti_shortcut_pol_weight), 1.0)
            l_pol_t = l_pol_t + (bce_t * wt_t).sum() / wt_t.sum().clamp_min(1.0)
        else:
            l_pol_t = l_pol_t + bce_t.mean()

    pm = pol_map.float()
    pm_up = F.interpolate(pm, size=dz_f.shape[-2:], mode="bilinear", align_corners=False)
    ps_tgt = batch["pol_target_hw"].to(pm.device, dtype=torch.float32)
    ps_val = batch["pol_valid_hw"].to(pm.device, dtype=torch.bool)
    l_pol_s = pm.sum() * 0.0
    if ps_val.any() and w_pol_spatial > 0.0:
        bce_map = F.binary_cross_entropy_with_logits(pm_up, ps_tgt, reduction="none")
        wt_p = ps_val.float()
        if packed_weight != 1.0:
            wt_p = wt_p * torch.where(is_packed, float(packed_weight), 1.0)
        if anti_shortcut_pol_weight != 1.0:
            wt_p = wt_p * torch.where(is_anti_cw.view(-1, 1, 1, 1), float(anti_shortcut_pol_weight), 1.0)
        l_pol_s = l_pol_s + (bce_map * wt_p).sum() / wt_p.sum().clamp_min(1.0)

    tot = w_dz * l_dz + w_dz_equiv * l_eq + w_pol_tile * l_pol_t + w_pol_spatial * l_pol_s
    parts = {
        "tot": float(tot.detach().item()),
        "dz": float(l_dz.detach().item()),
        "dz_eq": float(l_eq.detach().item()),
        "pol_t": float(l_pol_t.detach().item()),
        "pol_s": float(l_pol_s.detach().item()),
    }
    return tot, parts


@torch.inference_mode()
def evaluate_autofocus_v3(
    focus: AutoFocus3D,
    val_loader: DataLoader,
    val_loader_rev: DataLoader,
    shifted_loaders: dict[float, DataLoader],
    device: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Evaluate sub-pixel depth MAE, signed bias, packed MAE, shift slope, and recto/verso polarity accuracy."""
    focus.eval()
    abs_errs: list[float] = []
    signed_errs: list[float] = []
    packed_abs_errs: list[float] = []
    packed_signed_errs: list[float] = []
    air_abs_errs: list[float] = []
    rev_abs_errs: list[float] = []
    pol_t_ok = 0
    pol_t_tot = 0
    pol_anti_ok = 0
    pol_anti_tot = 0
    pol_s_ok = 0
    pol_s_tot = 0

    for loader in (val_loader, val_loader_rev):
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            dz_tgt = batch["dz_target"].to(device, non_blocking=True)
            dz_val = batch["dz_valid"].to(device, non_blocking=True)
            is_pk = batch["is_packed"].to(device, non_blocking=True)
            is_air = batch["is_air"].to(device, non_blocking=True)
            pt_tgt = batch["pol_tile_target"].to(device, non_blocking=True)
            pt_val = batch["pol_tile_valid"].to(device, non_blocking=True)
            ps_tgt = batch["pol_target_hw"].to(device, non_blocking=True)
            ps_val = batch["pol_valid_hw"].to(device, non_blocking=True)
            is_rev = batch["is_reversed"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                dz_p, r_log, pol_map = focus.offset_and_side(x)
            dz_f = dz_p.float()
            fwd_m = dz_val & (~is_rev.view(-1, 1, 1, 1))
            if fwd_m.any():
                diff = dz_f[fwd_m] - dz_tgt[fwd_m]
                abs_errs.append(float(diff.abs().mean().item()))
                signed_errs.append(float(diff.mean().item()))
                pk_m = fwd_m & is_pk
                if pk_m.any():
                    diff_pk = dz_f[pk_m] - dz_tgt[pk_m]
                    packed_abs_errs.append(float(diff_pk.abs().mean().item()))
                    packed_signed_errs.append(float(diff_pk.mean().item()))
                air_m = fwd_m & is_air
                if air_m.any():
                    air_abs_errs.append(float((dz_f[air_m] - dz_tgt[air_m]).abs().mean().item()))
            rev_m = dz_val & is_rev.view(-1, 1, 1, 1)
            if rev_m.any():
                rev_abs_errs.append(float((dz_f[rev_m] - dz_tgt[rev_m]).abs().mean().item()))
            if pt_val.any():
                pred_t = (r_log.float().reshape(-1)[pt_val] > 0.0).float()
                pol_t_ok += int((pred_t == pt_tgt[pt_val]).sum().item())
                pol_t_tot += int(pt_val.sum().item())
                if "is_anti_cwide" in batch:
                    anti_m = pt_val & batch["is_anti_cwide"].to(device, non_blocking=True).reshape(-1)
                    if anti_m.any():
                        pred_a = (r_log.float().reshape(-1)[anti_m] > 0.0).float()
                        pol_anti_ok += int((pred_a == pt_tgt[anti_m]).sum().item())
                        pol_anti_tot += int(anti_m.sum().item())
            if ps_val.any():
                pm_up = F.interpolate(pol_map.float(), size=dz_f.shape[-2:], mode="bilinear", align_corners=False)
                pred_s = (pm_up[ps_val] > 0.0).float()
                pol_s_ok += int((pred_s == ps_tgt[ps_val]).sum().item())
                pol_s_tot += int(ps_val.sum().item())

    shift_means: dict[float, float] = {}
    shift_maes: dict[str, float] = {}
    for sh, sl in sorted(shifted_loaders.items()):
        s_vals: list[float] = []
        s_errs: list[float] = []
        for batch in sl:
            x = batch["x"].to(device, non_blocking=True)
            dz_tgt = batch["dz_target"].to(device, non_blocking=True)
            dz_val = batch["dz_valid"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                dz_p, _, _ = focus.offset_and_side(x)
            dz_f = dz_p.float()
            if dz_val.any():
                s_vals.append(float(dz_f[dz_val].mean().item()))
                s_errs.append(float((dz_f[dz_val] - dz_tgt[dz_val]).abs().mean().item()))
        if s_vals:
            shift_means[float(sh)] = float(np.mean(s_vals))
            tag = f"m{int(abs(sh))}" if sh < 0 else f"p{int(abs(sh))}"
            shift_maes[f"val_dz_mae_shift_{tag}"] = round(float(np.mean(s_errs)), 5)

    dz_mae = float(np.mean(abs_errs)) if abs_errs else float("nan")
    dz_bias = float(np.mean(signed_errs)) if signed_errs else float("nan")
    pk_mae = float(np.mean(packed_abs_errs)) if packed_abs_errs else float("nan")
    pk_bias = float(np.mean(packed_signed_errs)) if packed_signed_errs else float("nan")
    air_mae = float(np.mean(air_abs_errs)) if air_abs_errs else float("nan")
    rev_mae = float(np.mean(rev_abs_errs)) if rev_abs_errs else float("nan")
    pol_t_acc = (pol_t_ok / pol_t_tot) if pol_t_tot > 0 else float("nan")
    pol_anti_acc = (pol_anti_ok / pol_anti_tot) if pol_anti_tot > 0 else float("nan")
    pol_s_acc = (pol_s_ok / pol_s_tot) if pol_s_tot > 0 else float("nan")
    # Use reflection-free shift pair (-2, +2) when present (exact zero-reflection on K=25!), fallback to (-3, +3)
    sh_keys = sorted(shift_means.keys())
    if -2.0 in shift_means and 2.0 in shift_means:
        dz_slope = float((shift_means[-2.0] - shift_means[2.0]) / 4.0)
        sh_mae_pair = 0.5 * (shift_maes.get("val_dz_mae_shift_m2", dz_mae) + shift_maes.get("val_dz_mae_shift_p2", dz_mae))
    elif -3.0 in shift_means and 3.0 in shift_means:
        dz_slope = float((shift_means[-3.0] - shift_means[3.0]) / 6.0)
        sh_mae_pair = 0.5 * (shift_maes.get("val_dz_mae_shift_m3", dz_mae) + shift_maes.get("val_dz_mae_shift_p3", dz_mae))
    elif len(sh_keys) >= 2 and sh_keys[-1] > sh_keys[0]:
        dz_slope = float((shift_means[sh_keys[0]] - shift_means[sh_keys[-1]]) / (sh_keys[-1] - sh_keys[0]))
        sh_mae_pair = dz_mae
    else:
        dz_slope = float("nan")
        sh_mae_pair = dz_mae
    pol_pen = (1.0 - pol_t_acc) if math.isfinite(pol_t_acc) else 0.0
    slope_pen = abs(1.0 - dz_slope) if math.isfinite(dz_slope) else 0.0
    pk_term = pk_mae if math.isfinite(pk_mae) else dz_mae
    # Selection metric penalizes damped slope (<1.0), shifted MAE, AND packed MAE so a damped 0.4*dz predictor CANNOT win!
    select_loss = (
        0.4 * dz_mae + 0.3 * pk_term + 0.3 * sh_mae_pair + 1.0 * slope_pen + 0.5 * pol_pen
        if math.isfinite(dz_mae)
        else float("inf")
    )
    return {
        "val_dz_mae_vx": round(dz_mae, 5) if math.isfinite(dz_mae) else float("nan"),
        "val_dz_bias_vx": round(dz_bias, 5) if math.isfinite(dz_bias) else float("nan"),
        "val_dz_mae_packed_vx": round(pk_mae, 5) if math.isfinite(pk_mae) else float("nan"),
        "val_dz_bias_packed_vx": round(pk_bias, 5) if math.isfinite(pk_bias) else float("nan"),
        "val_dz_mae_air_vx": round(air_mae, 5) if math.isfinite(air_mae) else float("nan"),
        "val_dz_mae_rev_vx": round(rev_mae, 5) if math.isfinite(rev_mae) else float("nan"),
        "val_dz_slope": round(dz_slope, 4) if math.isfinite(dz_slope) else float("nan"),
        "val_pol_tile_acc": round(pol_t_acc, 5) if math.isfinite(pol_t_acc) else float("nan"),
        "val_pol_acc_anti_cwide": round(pol_anti_acc, 5) if math.isfinite(pol_anti_acc) else float("nan"),
        "val_pol_anti_n": int(pol_anti_tot),
        "val_pol_spatial_acc": round(pol_s_acc, 5) if math.isfinite(pol_s_acc) else float("nan"),
        "select_loss": round(select_loss, 5) if math.isfinite(select_loss) else float("inf"),
        **shift_maes,
    }


def load_focus_checkpoint_dropin(
    path: str | Path,
    *,
    max_shift: float | None = None,
    in_ch: int | None = None,
    spatial_stride: int | None = None,
) -> AutoFocus3D:
    """Load an `AutoFocus3D` drop-in `.pt` checkpoint, supporting 1-ch -> 2-ch and multi-stride warm-start.

    When loading a 1-ch checkpoint (`autofocus3d_v2.pt`) into `in_ch=2`:
      - Copies pretrained `fast_mad` (`ch0`) stem weights into `stem.0.weight[:, :1]`.
      - Zero-initializes `raw_ct200` (`ch1`) stem weights `stem.0.weight[:, 1:2] = 0.0`.
      - Guarantees exact step-0 output parity (`atol < 1e-6`) when `spatial_stride` matches!
    """
    p = Path(path)
    assert_compliant_checkpoint_path(p, role="init_focus_ckpt")
    fck = torch.load(str(p), map_location="cpu", weights_only=False)
    sd_raw = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck.get("focus_state_dict") or fck
    if not isinstance(sd_raw, dict) or "stem.0.weight" not in sd_raw:
        raise ValueError(f"Invalid AutoFocus3D checkpoint at {p}: missing stem.0.weight")
    if max_shift is not None:
        ms = float(max_shift)
    else:
        ms = float(fck.get("max_shift", 5.5)) if isinstance(fck, dict) else 5.5
    ckpt_in_ch = int(sd_raw["stem.0.weight"].shape[1])
    ckpt_stride = int(fck.get("spatial_stride", 16)) if isinstance(fck, dict) else 16
    target_in_ch = ckpt_in_ch if in_ch is None else int(in_ch)
    target_stride = ckpt_stride if spatial_stride is None else int(spatial_stride)

    sd_load = dict(sd_raw)
    expanded_1_to_2 = False
    if ckpt_in_ch == 1 and target_in_ch == 2:
        w0 = sd_raw["stem.0.weight"]
        new_w0 = torch.zeros((w0.shape[0], 2, *w0.shape[2:]), dtype=w0.dtype, device=w0.device)
        new_w0[:, :1] = w0
        sd_load["stem.0.weight"] = new_w0
        expanded_1_to_2 = True
    elif ckpt_in_ch != target_in_ch:
        raise ValueError(
            f"Incompatible AutoFocus3D checkpoint in_ch={ckpt_in_ch} for target in_ch={target_in_ch} at {p}"
        )

    mdl = AutoFocus3D(in_ch=target_in_ch, d_out=17, max_shift=ms, spatial_stride=target_stride)
    mdl.load_state_dict(sd_load, strict=True)
    mdl._expanded_1_to_2 = expanded_1_to_2  # type: ignore[attr-defined]
    return mdl


# --------------------------------------------------------------------------- Main Training Loop


def train_autofocus3d_v3(cfg: TrainAutoFocusV3Config) -> dict[str, Any]:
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
    raw_train_shards = resolve_shard_sources(cfg.train_dir, stage_root, is_ddp=is_ddp, local_rank=local_rank)
    all_train_shards, n_excluded = filter_shard_sources(raw_train_shards, cfg.exclude_shard_patterns)

    # Hard fail-closed firewall + row-level disclosure CSV on EVERY training shard BEFORE any split/read!
    if int(cfg.margin_z) < 256:
        raise ValueError(f"cfg.margin_z must be >= 256 (fixed competition Reserved-Z firewall), got {cfg.margin_z!r}")
    elig_cfg = load_eligible_scrolls()
    disclosure_csv_path = out_dir / "training_disclosure_run.csv"
    if is_main:
        with ThreadPoolExecutor(max_workers=16) as ex:
            nested_rows = list(
                ex.map(lambda tp: guard_and_disclose_shard(tp, elig_cfg, margin_z=cfg.margin_z), all_train_shards)
            )
        flat_rows = [r for grp in nested_rows for r in grp]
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

    if cfg.val_dir:
        train_shards = all_train_shards
        val_shards = resolve_shard_sources(cfg.val_dir, stage_root, is_ddp=is_ddp, local_rank=local_rank)
        # Fail-closed firewall on explicit --val-dir too (never leak reserved/held-out/lockbox into selection!)
        if is_main:
            with ThreadPoolExecutor(max_workers=16) as ex:
                list(ex.map(lambda vp: guard_and_disclose_shard(vp, elig_cfg, split="val", margin_z=cfg.margin_z), val_shards))
        if is_ddp:
            dist.barrier()
    elif cfg.val_only_measured:
        # Hold out strictly measured `has_face_offset == True` (Dreamskid) shards for 100% honest validation!
        def _is_measured(sh: Path | TarShardRef) -> bool:
            s_ctx = sh.open_stream() if isinstance(sh, TarShardRef) else None
            try:
                src: Any = s_ctx if s_ctx is not None else sh
                with np.load(src, allow_pickle=False) as d:
                    return ("face_offset" in d.files) and bool(np.isfinite(np.asarray(d["face_offset"])).any())
            finally:
                if s_ctx is not None:
                    s_ctx.close()

        with ThreadPoolExecutor(max_workers=16) as ex:
            meas_flags = list(ex.map(_is_measured, all_train_shards))
        meas_idxs = [i for i, fl in enumerate(meas_flags) if fl]
        if len(meas_idxs) < 2:
            raise ValueError(f"--val-only-measured requires >= 2 measured face_offset shards, found {len(meas_idxs)}")
        rng_sp = np.random.default_rng(cfg.seed)
        perm_m = rng_sp.permutation(len(meas_idxs)).tolist()
        n_val = max(1, min(len(meas_idxs) - 1, int(round(len(meas_idxs) * float(cfg.val_split_frac)))))
        val_set = {meas_idxs[j] for j in perm_m[:n_val]}
        val_shards = [all_train_shards[i] for i in sorted(val_set)]
        train_shards = [all_train_shards[i] for i in range(len(all_train_shards)) if i not in val_set]
    else:
        # Deterministic stratified shard-level holdout from clean train shards
        rng_sp = np.random.default_rng(cfg.seed)
        perm = rng_sp.permutation(len(all_train_shards)).tolist()
        n_val = max(1, min(len(all_train_shards) - 1, int(round(len(all_train_shards) * float(cfg.val_split_frac)))))
        val_set = set(perm[:n_val])
        val_shards = [all_train_shards[i] for i in sorted(val_set)]
        train_shards = [all_train_shards[i] for i in range(len(all_train_shards)) if i not in val_set]

    train_ds = AutoFocusV3Dataset(
        train_shards,
        layers=cfg.layers,
        tile_size=cfg.tile_size,
        in_ch=cfg.in_ch,
        max_dz_target=cfg.max_dz_target,
        max_d_jitter=cfg.max_d_jitter,
        p_zero_jitter=cfg.p_zero_jitter,
        p_reverse_polarity=(0.0 if cfg.paired_polarity else cfg.p_reverse_polarity),
        p_rot180=cfg.p_rot180,
        p_intensity_aug=cfg.p_intensity_aug,
        p_vctomo_aug=cfg.p_vctomo_aug,
        include_equiv_view=(cfg.w_dz_equiv > 0.0),
        train=True,
        seed=cfg.seed + rank,
    )
    if is_main:
        _atomic_write_json(
            out_dir / "train_shards_disclosure.json",
            {
                "train_dir_spec": cfg.train_dir,
                "exclude_shard_patterns": list(cfg.exclude_shard_patterns),
                "n_train_shards_before_exclude": len(raw_train_shards),
                "n_train_shards_excluded": int(n_excluded),
                "n_train_shards": len(train_shards),
                "n_val_shards": len(val_shards),
                "scroll_entry_counts": dict(sorted(Counter(train_ds.scrolls).items())),
                "heldout_blocked_scrolls": sorted(HELDOUT_AND_LOCKBOX_SCROLLS),
                "reserved_guard_verified": True,
                "training_disclosure_csv": str(disclosure_csv_path),
            },
        )

    val_ds = AutoFocusV3Dataset(
        val_shards, layers=cfg.layers, tile_size=cfg.tile_size, in_ch=cfg.in_ch, max_dz_target=cfg.max_dz_target,
        train=False, fixed_jitter=0.0, force_reverse=False, seed=cfg.seed,
    )
    val_ds_rev = AutoFocusV3Dataset(
        val_shards, layers=cfg.layers, tile_size=cfg.tile_size, in_ch=cfg.in_ch, max_dz_target=cfg.max_dz_target,
        train=False, fixed_jitter=0.0, force_reverse=True, seed=cfg.seed,
    )
    shifted_loaders = {
        sh: DataLoader(
            AutoFocusV3Dataset(
                val_shards, layers=cfg.layers, tile_size=cfg.tile_size, in_ch=cfg.in_ch, max_dz_target=cfg.max_dz_target,
                train=False, fixed_jitter=sh, force_reverse=False, seed=cfg.seed,
            ),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        for sh in (-2.0, 2.0)
    }

    if cfg.dreamskid_sample_frac > 0.0 and any(train_ds.has_face_offset) and not all(train_ds.has_face_offset):
        sampler: torch.utils.data.Sampler[int] = _MeasuredPoolBalancedSampler(
            train_ds.has_face_offset,
            train_ds.scrolls,
            num_samples=max(len(train_ds), cfg.batch_size * world_size * 4),
            measured_frac=cfg.dreamskid_sample_frac,
            balance_alpha=cfg.balance_alpha,
            rank=rank,
            world_size=world_size,
            seed=cfg.seed,
        )
    else:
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
        drop_last=True if is_ddp else False,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader_rev = DataLoader(val_ds_rev, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    # Initialize AutoFocus3D(in_ch, d_out=17, max_shift, spatial_stride) — optionally warm-started!
    expanded_1_to_2 = False
    if cfg.init_focus_ckpt:
        raw_focus = load_focus_checkpoint_dropin(
            cfg.init_focus_ckpt,
            max_shift=cfg.max_shift,
            in_ch=cfg.in_ch,
            spatial_stride=cfg.spatial_stride,
        )
        expanded_1_to_2 = bool(getattr(raw_focus, "_expanded_1_to_2", False))
    else:
        raw_focus = AutoFocus3D(
            in_ch=cfg.in_ch,
            d_out=17,
            max_shift=cfg.max_shift,
            spatial_stride=cfg.spatial_stride,
        )
    raw_focus = raw_focus.to(device)

    focus_named_params = [(n, p) for n, p in raw_focus.named_parameters() if p.requires_grad]
    focus_params = [p for _, p in focus_named_params]
    init_focus_params = (
        [(n, p.detach().clone()) for n, p in focus_named_params]
        if (cfg.init_focus_ckpt and cfg.l2_sp_weight > 0.0)
        else None
    )

    ema = ModelEMA(raw_focus, decay=cfg.ema_decay)

    class _AF3DDPWrapper(nn.Module):
        def __init__(self, inner: AutoFocus3D) -> None:
            super().__init__()
            self.focus = inner

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.focus.offset_and_side(x)

    ddp_wrap: nn.Module = _AF3DDPWrapper(raw_focus)
    model: nn.Module = (
        DDP(ddp_wrap, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)
        if is_ddp
        else ddp_wrap
    )

    optimizer = torch.optim.AdamW(focus_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = amp_map[cfg.amp_dtype]
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = 0
    epoch = 0
    best_select = float("inf")
    if cfg.resume:
        rp = (out_dir / "latest.pt") if cfg.resume == "auto" else Path(cfg.resume)
        if rp.is_file():
            ck = torch.load(str(rp), map_location="cpu", weights_only=False)
            raw_focus.load_state_dict(ck["focus_state_dict"], strict=True)
            if "focus_ema_state_dict" in ck:
                ema.ema.load_state_dict(ck["focus_ema_state_dict"], strict=True)
            if "optimizer" in ck:
                optimizer.load_state_dict(ck["optimizer"])
            step = int(ck.get("step", 0))
            epoch = int(ck.get("epoch", 0))
            best_select = float(ck.get("best_select_loss", float("inf")))

    stop_requested = {"flag": False}
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop_requested.__setitem__("flag", True))

    def _save_ckpt(name: str, val_metrics: dict[str, Any] | None = None, also_focus_best: bool = False) -> None:
        if not is_main:
            return
        in_ch_cur = int(raw_focus.in_ch)
        stride_cur = int(raw_focus.spatial_stride)
        arch_tag = "autofocus3d_v4" if (in_ch_cur != 1 or stride_cur != 16) else "autofocus3d_v3"
        input_norm = "dual_mad_raw200" if in_ch_cur == 2 else "fast_mad"
        payload: dict[str, Any] = {
            "step": step,
            "epoch": epoch,
            "arch": arch_tag,
            "in_ch": in_ch_cur,
            "spatial_stride": stride_cur,
            "input_norm": input_norm,
            "d_out": 17,
            "max_shift": float(raw_focus.max_shift),
            "init_focus_ckpt": cfg.init_focus_ckpt,
            "best_select_loss": best_select,
            "focus_state_dict": raw_focus.state_dict(),
            "focus_ema_state_dict": ema.ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_metrics": val_metrics or {},
            "training_disclosure_csv": str(disclosure_csv_path),
            "config": asdict(cfg),
        }
        p = out_dir / name
        tmp = p.with_name(f".{name}.{os.getpid()}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, p)
        if also_focus_best:
            fp = out_dir / "focus_best.pt"
            ftmp = fp.with_name(f".focus_best.{os.getpid()}.tmp")
            slim = {k: v for k, v in payload.items() if k != "optimizer"}
            torch.save(slim, ftmp)
            os.replace(ftmp, fp)

    def _write_status(state: str, extra: dict[str, Any] | None = None) -> None:
        if not is_main:
            return
        payload: dict[str, Any] = {
            "status": state,
            "planned": int(cfg.max_steps),
            "done_now": int(step),
            "step": int(step),
            "best_select_loss": float(best_select),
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
                step0_val = evaluate_autofocus_v3(
                    ema.ema, val_loader, val_loader_rev, shifted_loaders, device, use_amp=use_amp, amp_dtype=amp_dtype
                )
                last_val = dict(step0_val)
                _atomic_write_json(out_dir / "step0_baseline.json", step0_val)
                _fsync_log(log_fp, json.dumps({"event": "val", "step": 0, **step0_val}))
                print(
                    f"[af3-step0] dz_mae={step0_val['val_dz_mae_vx']:.4f}vx bias={step0_val['val_dz_bias_vx']:+.4f}vx "
                    f"packed_mae={step0_val['val_dz_mae_packed_vx']:.4f}vx slope={step0_val['val_dz_slope']:.3f} "
                    f"pol_tile={100*step0_val['val_pol_tile_acc']:.1f}% pol_sp={100*step0_val['val_pol_spatial_acc']:.1f}%",
                    flush=True,
                )
                sel0 = float(step0_val.get("select_loss", float("inf")))
                if math.isfinite(sel0):
                    best_select = sel0
                    best_val = dict(step0_val)
                    _save_ckpt("best.pt", step0_val, also_focus_best=True)
            if is_ddp:
                dist.barrier()

        _write_status("running", {"step0_val": step0_val})

        while step < cfg.max_steps and not stop_requested["flag"]:
            sampler.set_epoch(epoch)
            train_ds.set_epoch(epoch)
            model.train()
            for batch in train_loader:
                if step >= cfg.max_steps or stop_requested["flag"]:
                    break

                base_lr = _cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = base_lr

                step_batch = make_antithetic_paired_batch(batch) if cfg.paired_polarity else batch
                x = step_batch["x"].to(device, non_blocking=True)
                if cfg.w_dz_equiv > 0.0 and "x_eq" in step_batch:
                    if cfg.warmup_steps <= 1:
                        eq_ramp = 1.0
                    elif step < cfg.warmup_steps:
                        eq_ramp = 0.0
                    else:
                        eq_ramp = min(1.0, float(step - cfg.warmup_steps + 1) / float(max(cfg.warmup_steps, 1)))
                    w_eq_now = float(cfg.w_dz_equiv) * eq_ramp
                else:
                    w_eq_now = 0.0
                use_eq_step = (w_eq_now > 0.0) and ("x_eq" in step_batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if use_eq_step:
                        x_eq = step_batch["x_eq"].to(device, non_blocking=True)
                        b_m = int(x.shape[0])
                        dz_all, r_all, pm_all = model(torch.cat((x, x_eq), dim=0))
                        dz_p, dz_eq_p = dz_all[:b_m], dz_all[b_m:]
                        r_log, pol_map = r_all[:b_m], pm_all[:b_m]
                        # Touch eq polarity head outputs with 0.0 so DDP reducer never skips any slice!
                        eq_touch = 0.0 * (r_all[b_m:].float().sum() + pm_all[b_m:].float().sum())
                    else:
                        dz_p, r_log, pol_map = model(x)
                        dz_eq_p = None
                        eq_touch = dz_p.float().sum() * 0.0
                    loss, parts = compute_af3_loss(
                        dz_p,
                        r_log,
                        pol_map,
                        step_batch,
                        huber_beta=cfg.huber_beta,
                        w_dz=cfg.w_dz,
                        w_dz_rev=cfg.w_dz_rev,
                        w_pol_tile=cfg.w_pol_tile,
                        w_pol_spatial=cfg.w_pol_spatial,
                        packed_weight=cfg.packed_weight,
                        human_weight=cfg.human_weight,
                        subpix_weight=cfg.subpix_weight,
                        anti_shortcut_pol_weight=cfg.anti_shortcut_pol_weight,
                        abs_dz_only_measured=cfg.abs_dz_only_measured,
                        dz_pred_eq=dz_eq_p,
                        w_dz_equiv=w_eq_now,
                        eq_valid_bound=cfg.eq_valid_bound,
                    )
                    loss = loss + eq_touch

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss ({loss.item()}) at step {step}")

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(focus_params, cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(focus_params, cfg.grad_clip)
                    optimizer.step()

                if init_focus_params is not None and cfg.l2_sp_weight > 0.0:
                    l2sp_alpha = min(0.05, base_lr * float(cfg.l2_sp_weight))
                    with torch.no_grad():
                        for (pname, p), (_, p0) in zip(focus_named_params, init_focus_params):
                            if expanded_1_to_2 and pname == "stem.0.weight":
                                # Keep L2-SP strictly on pretrained ch0 (`fast_mad`), exempt zero-init ch1 (`raw_ct200`)!
                                p[:, :1].add_(p0[:, :1] - p[:, :1], alpha=l2sp_alpha)
                            else:
                                p.add_(p0 - p, alpha=l2sp_alpha)

                ema.update(raw_focus)
                step += 1

                if is_ddp:
                    sf_t = torch.tensor([1 if stop_requested["flag"] else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(sf_t, op=dist.ReduceOp.MAX)
                    if int(sf_t.item()) > 0:
                        stop_requested["flag"] = True

                if is_main and (step % cfg.log_every == 0 or step == cfg.max_steps):
                    rec = {
                        "step": step,
                        "lr": round(base_lr, 7),
                        **{k: round(v, 5) for k, v in parts.items()},
                        "elapsed_s": round(time.time() - t_start, 2),
                    }
                    if int(raw_focus.in_ch) == 2:
                        w0_cur = raw_focus.stem[0].weight.detach().float()
                        rec["ch0_rms"] = round(float(w0_cur[:, 0].pow(2).mean().sqrt().item()), 5)
                        rec["ch1_rms"] = round(float(w0_cur[:, 1].pow(2).mean().sqrt().item()), 5)
                    _fsync_log(log_fp, json.dumps(rec))
                    print(
                        f"[af3] step={step}/{cfg.max_steps} lr={base_lr:.2e} "
                        f"tot={rec['tot']:.4f} dz={rec['dz']:.4f} eq={rec['dz_eq']:.4f} pol_t={rec['pol_t']:.4f} pol_s={rec['pol_s']:.4f} "
                        f"({rec['elapsed_s']:.0f}s)",
                        flush=True,
                    )
                    _write_status("running", {"last_train": rec})

                if step % cfg.val_every == 0 or step == cfg.max_steps:
                    if is_main:
                        last_val = evaluate_autofocus_v3(
                            ema.ema, val_loader, val_loader_rev, shifted_loaders, device, use_amp=use_amp, amp_dtype=amp_dtype
                        )
                        _fsync_log(log_fp, json.dumps({"event": "val", "step": step, **last_val}))
                        print(
                            f"[af3-val step={step}] dz_mae={last_val['val_dz_mae_vx']:.4f}vx "
                            f"bias={last_val['val_dz_bias_vx']:+.4f}vx packed={last_val['val_dz_mae_packed_vx']:.4f}vx "
                            f"slope={last_val['val_dz_slope']:.3f} pol_tile={100*last_val['val_pol_tile_acc']:.1f}% "
                            f"pol_sp={100*last_val['val_pol_spatial_acc']:.1f}%",
                            flush=True,
                        )
                        sel = float(last_val.get("select_loss", float("inf")))
                        if math.isfinite(sel) and sel < best_select:
                            best_select = sel
                            best_val = dict(last_val)
                            _save_ckpt("best.pt", last_val, also_focus_best=True)
                        _write_status("running", {"last_val": last_val, "best_val": best_val})
                    if is_ddp:
                        dist.barrier()
                    model.train()

                if step % cfg.save_every == 0 or step == cfg.max_steps:
                    _save_ckpt("latest.pt", last_val, also_focus_best=False)
            epoch += 1

        _save_ckpt("latest.pt", last_val, also_focus_best=False)
        final_summary = {
            "arch": ("autofocus3d_v4" if (int(raw_focus.in_ch) != 1 or int(raw_focus.spatial_stride) != 16) else "autofocus3d_v3"),
            "in_ch": int(raw_focus.in_ch),
            "spatial_stride": int(raw_focus.spatial_stride),
            "input_norm": ("dual_mad_raw200" if int(raw_focus.in_ch) == 2 else "fast_mad"),
            "init_focus_ckpt": cfg.init_focus_ckpt,
            "steps_completed": step,
            "best_select_loss": best_select,
            "step0_baseline": step0_val,
            "best_val": best_val,
            "last_val": last_val,
            "focus_best_ckpt": str(out_dir / "focus_best.pt"),
            "training_disclosure_csv": str(disclosure_csv_path),
        }
        if is_main:
            _atomic_write_json(out_dir / "final_summary.json", final_summary)
            _write_status("preempted" if stop_requested["flag"] else "completed", {"best_val": best_val})
        return final_summary
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        if log_fp is not None:
            log_fp.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def parse_args(argv: list[str] | None = None) -> TrainAutoFocusV3Config:
    ap = argparse.ArgumentParser(description="Wave-18G Drop-In AutoFocus3D-v3 Sub-Pixel Trainer (Dreamskid face_offset + written_side)")
    ap.add_argument("--py-overlay", default=os.environ.get("VESUVIUS_PY_OVERLAY", ""))
    ap.add_argument("--train-dir", default=None, help="Comma-separated shard directories and/or .tar archives")
    ap.add_argument("--shard-tars", nargs="+", action="append", default=None, help="Modular shard .tar / dir paths")
    ap.add_argument("--exclude-shard-patterns", nargs="+", action="append", default=None)
    ap.add_argument("--val-dir", default=None, help="Optional separate validation shard dir / .tar (else stratified split)")
    ap.add_argument("--val-split-frac", type=float, default=0.08)
    ap.add_argument("--val-only-measured", action="store_true", help="Hold out val split strictly from measured face_offset shards")
    ap.add_argument("--margin-z", type=int, default=256, help="Fail-closed Reserved-Z margin (>= 256)")
    ap.add_argument("--dreamskid-sample-frac", type=float, default=0.0, help="Exact measured-pool sampling fraction (e.g. 0.40)")
    ap.add_argument("--abs-dz-only-measured", action="store_true", help="Apply L_dz ONLY on measured face_offset shards (no fake fo=0)")
    ap.add_argument("--w-dz-equiv", type=float, default=0.0, help="Post-warmup self-supervised shift-equivariance weight across ALL shards")
    ap.add_argument("--eq-valid-bound", type=float, default=4.5)
    ap.add_argument("--init-focus-ckpt", default=None, help="Optional warm-start autofocus3d_v2.pt checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rc-out-dir", default=None)
    ap.add_argument("--no-auto-ddp", action="store_true")
    ap.add_argument("--tile-size", type=int, default=224)
    ap.add_argument("--layers", type=int, default=21)
    ap.add_argument("--in-ch", type=int, choices=[1, 2], default=None, help="Input channels: 1 (fast_mad) or 2 ([fast_mad, raw_ct200])")
    ap.add_argument(
        "--dual-channel-raw200",
        action="store_true",
        help="Shorthand for --in-ch 2 ([fast_mad, raw_ct.clamp(0,200)/255])",
    )
    ap.add_argument("--spatial-stride", type=int, choices=[4, 8, 16], default=16, help="Spatial stem stride (16=legacy, 8, or 4=AF-v4 high-res)")
    ap.add_argument("--max-shift", type=float, default=5.5)
    ap.add_argument("--max-dz-target", type=float, default=4.5)
    ap.add_argument("--max-d-jitter", type=float, default=3.5)
    ap.add_argument("--p-zero-jitter", type=float, default=0.25)
    ap.add_argument("--p-reverse-polarity", type=float, default=0.50)
    ap.add_argument(
        "--no-paired-polarity",
        action="store_true",
        help="Disable antithetic GPU depth-reversed pairing (falls back to independent p_reverse_polarity)",
    )
    ap.add_argument("--p-rot180", type=float, default=0.50)
    ap.add_argument("--p-intensity-aug", type=float, default=0.40)
    ap.add_argument("--p-vctomo-aug", type=float, default=0.0)
    ap.add_argument("--balance-alpha", type=float, default=0.5)
    ap.add_argument("--no-collapse-fragments", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--warmup-steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--l2-sp-weight", type=float, default=15.0)
    ap.add_argument("--huber-beta", type=float, default=0.50)
    ap.add_argument("--w-dz", type=float, default=1.0)
    ap.add_argument("--w-dz-rev", type=float, default=0.50)
    ap.add_argument("--w-pol-tile", type=float, default=0.50)
    ap.add_argument("--w-pol-spatial", type=float, default=0.35)
    ap.add_argument("--packed-weight", type=float, default=1.50)
    ap.add_argument("--human-weight", type=float, default=1.50)
    ap.add_argument("--subpix-weight", type=float, default=1.50)
    ap.add_argument("--anti-shortcut-pol-weight", type=float, default=1.0, help="Up-weight polarity loss when (2*pol-1)*c_wide < 0 to defeat air-gap brightness shortcut")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--nvme-stage-root", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "vesuvius_af3_stage"))
    a = ap.parse_args(argv)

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

    if a.dual_channel_raw200 and a.in_ch == 1:
        ap.error("--dual-channel-raw200 cannot be combined with --in-ch 1")
    eff_in_ch = 2 if a.dual_channel_raw200 else (int(a.in_ch) if a.in_ch is not None else 1)

    return TrainAutoFocusV3Config(
        train_dir=",".join(train_items),
        val_dir=a.val_dir,
        val_split_frac=a.val_split_frac,
        val_only_measured=bool(a.val_only_measured),
        margin_z=int(a.margin_z),
        dreamskid_sample_frac=float(a.dreamskid_sample_frac),
        abs_dz_only_measured=bool(a.abs_dz_only_measured),
        w_dz_equiv=float(a.w_dz_equiv),
        eq_valid_bound=float(a.eq_valid_bound),
        init_focus_ckpt=a.init_focus_ckpt,
        out_dir=a.out_dir,
        rc_out_dir=a.rc_out_dir,
        exclude_shard_patterns=tuple(excl_pats),
        tile_size=a.tile_size,
        layers=a.layers,
        in_ch=eff_in_ch,
        spatial_stride=int(a.spatial_stride),
        max_shift=a.max_shift,
        max_dz_target=a.max_dz_target,
        max_d_jitter=a.max_d_jitter,
        p_zero_jitter=a.p_zero_jitter,
        p_reverse_polarity=a.p_reverse_polarity,
        paired_polarity=not a.no_paired_polarity,
        p_rot180=a.p_rot180,
        p_intensity_aug=a.p_intensity_aug,
        p_vctomo_aug=a.p_vctomo_aug,
        balance_alpha=a.balance_alpha,
        collapse_fragments=not a.no_collapse_fragments,
        batch_size=a.batch_size,
        num_workers=a.num_workers,
        max_steps=a.max_steps,
        warmup_steps=a.warmup_steps,
        lr=a.lr,
        min_lr=a.min_lr,
        weight_decay=a.weight_decay,
        grad_clip=a.grad_clip,
        ema_decay=a.ema_decay,
        l2_sp_weight=a.l2_sp_weight,
        huber_beta=a.huber_beta,
        w_dz=a.w_dz,
        w_dz_rev=a.w_dz_rev,
        w_pol_tile=a.w_pol_tile,
        w_pol_spatial=a.w_pol_spatial,
        packed_weight=a.packed_weight,
        human_weight=a.human_weight,
        subpix_weight=a.subpix_weight,
        anti_shortcut_pol_weight=float(a.anti_shortcut_pol_weight),
        log_every=a.log_every,
        val_every=a.val_every,
        save_every=a.save_every,
        amp_dtype=a.amp_dtype,
        seed=a.seed,
        resume=a.resume,
        nvme_stage_root=a.nvme_stage_root,
    )


if __name__ == "__main__":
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
    summary = train_autofocus3d_v3(parse_args())
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2), flush=True)
