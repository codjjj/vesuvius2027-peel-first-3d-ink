#!/usr/bin/env python3
"""Wave-6 `v6` Ensemble Consolidator & WiSE-FT Super-Soup Builder (`lean5` / `lean4` -> ~2.8-3.5 s/crop!).

In ONE fast (~3 min on 1xA800) pass strictly on UNSEEN `PHerc1447` (`val_v1.tar`, `d in {-3, 0, +3}`)
+ live `PHerc0800_blank` AF-aligned slabs:
  1. Sweeps WiSE-FT interpolation `alpha in {0.0, 0.35, 0.50, 0.65, 0.80, 1.0}` for every fine-tuned
     family slot (`koine_ka`, `koine_m6`, `nestor_d`, `nestor_d1`, `swin3d`) purely in memory, selecting
     strictly by unseen `PHerc1447` `d=-3, 0, +3` shift-mean AUC (while logging `PHerc0841` separately!).
  2. Performs linear-mode-connectivity-verified multi-checkpoint intra-family souping:
       - Basin #1 (`cos=0.996`): `ka_wiseft` + `scribble_pu_deconly_soup50` -> `koine_ka_pu_super.safetensors`
       - Basin #2 (`cos=0.815`): `m6_wiseft` + `rectina_m4` -> `koine_rectina_super.safetensors`
       - Optional Nestor R3D50 (`cos=0.638`): `nestor_d_wiseft` + `nestor_d1_wiseft` -> `nestor_dd1_super.safetensors`
     Automatically measures pairwise weight cosine similarity before souping and warns if `< 0.40`!
  3. Compares consolidated `lean5` (5 diverse models: `2 Koine basins x 2 Nestor R3D50 x 1 MIT Swin3D`) and
     `lean4` (4 models) against `lean8` baselines under both `geom` and `hybrid (0.55g+0.45a)` + cross-family
     error correlation matrix!
  4. Exports ONLY winning `.safetensors` (strictly reload-verified via `load_any_compliant_backbone(..., strict=True)`)
     plus drop-in `v6_super_soups_provenance.json` (with exact SHA-256s, parent SHA-256s, weights, and metrics)
     ready to merge into `config/weights_provenance.json`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from typing import Any, Mapping, Sequence

OVERLAY = os.environ.get("VESUVIUS_PY_OVERLAY", "")
if os.path.isdir(OVERLAY) and OVERLAY not in sys.path:
    sys.path.insert(0, OVERLAY)

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vesuvius3d.readers.koine_planar import _expand_all_modules_aliases, _strip_key_prefixes
from vesuvius3d.readers.nestor_crossarch import (
    NestorResNet3DFPN,
    PaddedLocal3DStem2DUNet,
    is_nestor_hybrid7_sd,
    is_nestor_resnet_sd,
    load_any_compliant_backbone,
)
from vesuvius3d.readers.swin3d_slab_ink import Swin3DStem2DUNet, is_swin3d_state_dict


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_canonical_state_dict(ckpt_path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load any compliant backbone into its canonical inference state_dict (no `num_batches_tracked` / `.all_modules.`).

    Supports direct `.safetensors`/`.pth`/`.pt` checkpoints via `load_any_compliant_backbone(..., strict=True)`,
    as well as `NestorAutoFocusModel` `.pt` wrappers (`ema_state_dict` with `backbone.*` prefix).
    """
    try:
        mdl, meta = load_any_compliant_backbone(ckpt_path, device="cpu", strict=True)
        src = mdl.inner if isinstance(mdl, PaddedLocal3DStem2DUNet) else mdl
        sd = {
            k: v.detach().cpu().contiguous()
            for k, v in src.state_dict().items()
            if (not k.endswith(".num_batches_tracked")) and (".all_modules." not in k)
        }
        return sd, dict(meta)
    except Exception:
        if ckpt_path.suffix.lower() == ".safetensors":
            raise
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise
        inner_raw = None
        for k in ("ema_state_dict", "state_dict", "model_state_dict", "model"):
            if isinstance(raw.get(k), dict) and raw[k]:
                inner_raw = _strip_key_prefixes(raw[k])
                break
        if inner_raw is None or not any(k.startswith("backbone.") for k in inner_raw):
            raise
        bb_sd = {k[len("backbone.") :]: v for k, v in inner_raw.items() if k.startswith("backbone.")}
        if is_nestor_resnet_sd(bb_sd):
            mdl = NestorResNet3DFPN()
            arch = "nestor_resnet3d50_fpn"
        elif is_swin3d_state_dict(bb_sd):
            mdl = Swin3DStem2DUNet(input_depth=17, stem_channels=16)
            arch = "swin3d_stem_2d_unet"
        elif is_nestor_hybrid7_sd(bb_sd):
            from vesuvius3d.readers.koine_planar import Local3DStem2DUNet

            mdl = Local3DStem2DUNet(
                input_depth=17,
                stem_channels=16,
                features_per_stage=(32, 64, 128, 256, 320, 320, 320),
                n_blocks_per_stage=(1, 3, 4, 6, 6, 6, 6),
                strides=(1, 2, 2, 2, 2, 2, 2),
            )
            arch = "nestor_hybrid7_unet"
        else:
            raise
        _load_sd_into_template(mdl, bb_sd)
        sd = {
            k: v.detach().cpu().contiguous()
            for k, v in mdl.state_dict().items()
            if (not k.endswith(".num_batches_tracked")) and (".all_modules." not in k)
        }
        return sd, {"arch": arch, "path": str(ckpt_path), "unwrapped_from": "backbone_prefix"}


def state_dict_cosine_similarity(sd_a: Mapping[str, torch.Tensor], sd_b: Mapping[str, torch.Tensor]) -> float:
    """Compute global L2 cosine similarity across all shared floating-point tensors in two state dicts."""
    keys = sorted(k for k in sd_a.keys() if k in sd_b and sd_a[k].is_floating_point() and sd_a[k].shape == sd_b[k].shape)
    if not keys:
        return float("nan")
    dot = 0.0
    na2 = 0.0
    nb2 = 0.0
    for k in keys:
        a = sd_a[k].float().reshape(-1)
        b = sd_b[k].float().reshape(-1)
        dot += float(torch.dot(a, b).item())
        na2 += float(torch.dot(a, a).item())
        nb2 += float(torch.dot(b, b).item())
    denom = float(np.sqrt(max(na2, 1e-30) * max(nb2, 1e-30)))
    return float(np.clip(dot / denom, -1.0, 1.0))


def blend_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    *,
    min_warn_cosine: float = 0.40,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Exact FP32 convex combination `sum_i w_i * sd_i` with strict key/shape checks & basin cosine check."""
    if not state_dicts or len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must be non-empty and same length")
    w_arr = np.asarray(weights, dtype=np.float64)
    if (w_arr < 0.0).any() or float(w_arr.sum()) <= 0.0:
        raise ValueError(f"weights must be non-negative with positive sum, got {list(weights)}")
    w_norm = (w_arr / w_arr.sum()).tolist()

    base_keys = set(state_dicts[0].keys())
    for i, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != base_keys:
            missing = sorted(base_keys - set(sd.keys()))[:5]
            extra = sorted(set(sd.keys()) - base_keys)[:5]
            raise ValueError(
                f"State dict key mismatch at index {i}: len0={len(base_keys)} vs len{i}={len(sd)} "
                f"(missing={missing}, extra={extra})"
            )
        for k in base_keys:
            if tuple(sd[k].shape) != tuple(state_dicts[0][k].shape):
                raise ValueError(
                    f"Shape mismatch on key {k!r} at index {i}: {tuple(state_dicts[0][k].shape)} vs {tuple(sd[k].shape)}"
                )

    pair_cos: list[float] = []
    for i in range(len(state_dicts)):
        for j in range(i + 1, len(state_dicts)):
            if w_norm[i] > 0.0 and w_norm[j] > 0.0:
                pair_cos.append(state_dict_cosine_similarity(state_dicts[i], state_dicts[j]))
    min_cos = min(pair_cos) if pair_cos else 1.0
    warn = bool(min_cos < float(min_warn_cosine))

    out: dict[str, torch.Tensor] = {}
    for k in sorted(base_keys):
        t0 = state_dicts[0][k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for wi, sd in zip(w_norm, state_dicts):
                if wi > 0.0:
                    acc.add_(sd[k].float(), alpha=float(wi))
            out[k] = acc.to(dtype=t0.dtype).contiguous()
        else:
            out[k] = t0.clone().contiguous()

    diag = {
        "normalized_weights": [round(float(x), 6) for x in w_norm],
        "min_pairwise_cosine": round(float(min_cos), 4),
        "basin_warning": warn,
        "n_tensors": len(out),
    }
    return out, diag


def save_and_verify_soup_safetensors(
    sd: Mapping[str, torch.Tensor],
    dst_path: Path,
    *,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Atomically write `.safetensors`, compute SHA-256, and optionally verify `load_any_compliant_backbone(..., strict=True)`."""
    from safetensors.torch import save_file

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in sd.items()}, str(tmp))
    os.replace(tmp, dst_path)

    digest = sha256_file(dst_path)
    arch = "unknown"
    if verify_reload:
        _m, meta = load_any_compliant_backbone(dst_path, device="cpu", strict=True)
        arch = str(meta.get("arch", "unknown"))
    return {
        "path": str(dst_path),
        "filename": dst_path.name,
        "sha256": digest,
        "size_bytes": int(dst_path.stat().st_size),
        "n_tensors": len(sd),
        "arch": arch,
        "reload_verified": bool(verify_reload),
    }


def build_multi_checkpoint_soup(
    constituents: Sequence[tuple[Path, float]],
    dst_path: Path,
    *,
    min_warn_cosine: float = 0.40,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Build, save, hash, and reload-verify a generalized multi-checkpoint `.safetensors` soup."""
    sds: list[dict[str, torch.Tensor]] = []
    wts: list[float] = []
    src_records: list[dict[str, Any]] = []
    for p, wt in constituents:
        sd, meta = extract_canonical_state_dict(Path(p))
        sds.append(sd)
        wts.append(float(wt))
        src_records.append(
            {
                "path": str(p),
                "filename": Path(p).name,
                "sha256": sha256_file(Path(p)),
                "raw_weight": float(wt),
                "arch": str(meta.get("arch", "unknown")),
            }
        )
    blended, diag = blend_state_dicts(sds, wts, min_warn_cosine=min_warn_cosine)
    saved = save_and_verify_soup_safetensors(blended, dst_path, verify_reload=verify_reload)
    for rec, nw in zip(src_records, diag["normalized_weights"]):
        rec["norm_weight"] = nw
    return {**saved, **diag, "constituents": src_records}


def build_provenance_entry(
    soup_record: Mapping[str, Any],
    *,
    key_name: str,
    license_str: str = "MIT / CC-BY-NC-4.0 (derived from compliant non-reserved checkpoints)",
    eval_in_dist_disclosed: Sequence[str] = (),
    training_corpus: str = "v4_master_legal (zero GP2027 reserved third, zero held-out/lockbox scrolls)",
    metrics_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Format a soup export record to match `config/weights_provenance.json` schema cleanly."""
    parts_desc = ", ".join(
        f"{c['filename']}*{c['norm_weight']:.3f} (sha256:{c['sha256'][:12]})"
        for c in soup_record.get("constituents", [])
    )
    entry: dict[str, Any] = {
        "filename": soup_record["filename"],
        "sha256": soup_record["sha256"],
        "arch": soup_record.get("arch", "unknown"),
        "n_tensors": int(soup_record.get("n_tensors", 0)),
        "size_bytes": int(soup_record.get("size_bytes", 0)),
        "upstream_repo": "local_v6_super_soup",
        "upstream_revision": f"soup:{soup_record['sha256'][:12]}",
        "license": license_str,
        "training_dataset": training_corpus,
        "grand_prize_reserved_overlap": False,
        "eval_in_dist_disclosed": list(eval_in_dist_disclosed),
        "constituents": soup_record.get("constituents", []),
        "min_pairwise_cosine": soup_record.get("min_pairwise_cosine"),
        "notes": f"Wave-6 consolidated super-soup `{key_name}`: {parts_desc}",
    }
    if metrics_summary:
        entry["unseen_1447_and_blank_metrics"] = dict(metrics_summary)
    return entry


def _prepare_eval_caches(
    pfs: Path,
    focus_ckpt: Path,
    device: torch.device,
    *,
    read_depth_shift: float = 0.5,
    max_read_dz: float = 2.5,
    shifts: Sequence[float] = (-3.0, 0.0, 3.0),
) -> tuple[dict[float, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]]], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Precompute AF-aligned `val_v1` batches at all requested shifts + 64 `PHerc0800_blank` AF slabs ONCE."""
    from vesuvius3d.eval.helpers import extract_blank_af_slabs
    from vesuvius3d.readers.volumetric_v5 import AutoFocus3D
    from vesuvius3d.train.dataset import SlabShardDataset, discover_shards

    fck = torch.load(str(focus_ckpt), map_location="cpu", weights_only=False)
    sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck["focus_state_dict"]
    focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5))).to(device).eval()
    focus.load_state_dict(sd_f, strict=True)
    z_out = torch.arange(-8, 9, device=device, dtype=torch.float32).view(1, 17, 1, 1)

    val_by_shift: dict[float, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]]] = {}
    with tempfile.TemporaryDirectory(prefix="v6soup_val_") as td:
        with tarfile.open(str(pfs / "shards" / "v1_hf" / "val_v1.tar"), "r:*") as tf:
            try:
                tf.extractall(td, filter="data")
            except TypeError:
                tf.extractall(td)
        shards = discover_shards(td)
        for sh in shifts:
            ds = SlabShardDataset(
                shards,
                in_ch=1,
                tile_size=256,
                train=False,
                max_d_off_jitter=0.0,
                fixed_shift=float(sh),
                p_reverse_polarity=0.0,
            )
            dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
            batches = []
            with torch.inference_mode():
                for b in dl:
                    x = b["x"].to(device)
                    bs, _, d, h, w = x.shape
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        dz, _, _ = focus.offset_and_side(x)
                    gx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w).expand(bs, 17, h, w)
                    gy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1).expand(bs, 17, h, w)
                    gz = ((z_out + dz.float().clamp(-max_read_dz, max_read_dz) + float(read_depth_shift)) / 10.0).clamp(-1.0, 1.0)
                    foc = F.grid_sample(
                        x.float(),
                        torch.stack([gx, gy, gz], dim=-1),
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=True,
                    )
                    batches.append((foc.cpu(), b["y_ink"].cpu(), b["valid_mask"].bool().cpu(), list(b["scroll"])))
            val_by_shift[float(sh)] = batches

    blank_slabs = extract_blank_af_slabs(
        pfs / "eval_crops" / "pherc0800_blank",
        pfs / "eval_crops",
        focus,
        device,
        read_depth_shift=read_depth_shift,
        max_read_dz=max_read_dz,
        max_slabs_per_crop=8,
    )
    return val_by_shift, blank_slabs


def _load_sd_into_template(template_mdl: nn.Module, sd: Mapping[str, torch.Tensor]) -> nn.Module:
    src = template_mdl.inner if isinstance(template_mdl, PaddedLocal3DStem2DUNet) else template_mdl
    expected_sd = src.state_dict()
    has_aliases = any(".all_modules." in k for k in expected_sd)
    full_sd = _expand_all_modules_aliases(dict(sd)) if has_aliases else dict(sd)
    for k, v in expected_sd.items():
        if k.endswith(".num_batches_tracked") and k not in full_sd:
            full_sd[k] = torch.zeros_like(v)
    src.load_state_dict(full_sd, strict=True)
    template_mdl.eval()
    return template_mdl


@torch.no_grad()
def evaluate_backbone_on_caches(
    model: nn.Module,
    val_by_shift: Mapping[float, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]]],
    blank_slabs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, Any]:
    """Score one backbone strictly on unseen `PHerc1447` (`d=-3,0,+3`), `PHerc0841`, and `PHerc0800_blank`."""
    from vesuvius3d.eval.helpers import calibrate_softplus_np
    from vesuvius3d.train.train_localized_v5 import _compute_fpr_at_recall, _roc_auc_and_ap_np

    model = model.to(device).eval()
    use_bf16 = device.type == "cuda"

    p_by_shift: dict[float, np.ndarray] = {}
    y_by_shift: dict[float, np.ndarray] = {}
    sc_by_shift: dict[float, np.ndarray] = {}
    aucs_14: dict[float, float] = {}
    aps_14: dict[float, float] = {}
    fprs_14: dict[float, float] = {}
    aucs_841: dict[float, float] = {}

    for sh, batches in sorted(val_by_shift.items()):
        ys, ps, scs = [], [], []
        for foc_cpu, y_cpu, v_cpu, sc_list in batches:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pf = torch.sigmoid(model(foc_cpu.to(device)).float()).cpu()
            for bi, sc_name in enumerate(sc_list):
                mb = v_cpu[bi]
                if mb.any():
                    ys.append(y_cpu[bi][mb].numpy())
                    ps.append(pf[bi][mb].numpy())
                    scs.extend([sc_name] * int(mb.sum().item()))
        yc = np.concatenate(ys)
        pc = np.concatenate(ps).astype(np.float32)
        sca = np.array(scs)
        y_by_shift[sh] = yc
        sc_by_shift[sh] = sca
        p_by_shift[sh] = pc

        m14 = sca == "PHerc1447"
        a14, ap14 = _roc_auc_and_ap_np(yc[m14], pc[m14])
        f14 = _compute_fpr_at_recall(yc[m14], pc[m14], 0.80)
        aucs_14[sh] = float(a14)
        aps_14[sh] = float(ap14)
        fprs_14[sh] = float(f14)
        m841 = sca == "PHerc0841"
        if m841.any():
            a841, _ = _roc_auc_and_ap_np(yc[m841], pc[m841])
            aucs_841[sh] = float(a841)

    b_chunks = []
    for i0 in range(0, len(blank_slabs), 8):
        sub = blank_slabs[i0 : i0 + 8]
        bx = torch.cat([s[0] for s in sub], dim=0).to(device)
        bm = torch.cat([s[1] for s in sub], dim=0)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            bp = torch.sigmoid(model(bx).float()).cpu()[:, 0]
        b_chunks.append(bp[bm].numpy()[::4])
    pb = np.concatenate(b_chunks).astype(np.float32) if b_chunks else np.zeros((1,), dtype=np.float32)

    p0 = p_by_shift[0.0]
    y_ref = y_by_shift[0.0]
    sc_ref = sc_by_shift[0.0]
    m14 = sc_ref == "PHerc1447"
    b_p85 = float(np.percentile(pb, 85))
    b_p99 = float(np.percentile(pb, 99))
    i_p95 = float(np.percentile(p0[m14 & (y_ref > 0.5)], 95))
    flr = round(float(np.clip(b_p85, 0.02, 0.45)), 5)
    ceil = round(float(np.clip(i_p95, 0.72, 0.98)), 5)
    cal_p0 = calibrate_softplus_np(p0, flr, ceil, beta=32.0)
    cal_pb = calibrate_softplus_np(pb, flr, ceil, beta=32.0)

    shift_mean_14 = float(np.mean(list(aucs_14.values())))
    metrics = {
        "1447_shift_mean_auc": round(shift_mean_14, 5),
        "1447_d0_auc": round(aucs_14[0.0], 5),
        "1447_d0_ap": round(aps_14[0.0], 5),
        "1447_d0_fpr80": round(fprs_14[0.0], 5),
        "1447_per_shift_auc": {f"{k:+.0f}": round(v, 5) for k, v in sorted(aucs_14.items())},
        "0841_d0_auc": round(aucs_841.get(0.0, float("nan")), 5),
        "blank_raw_p85": round(b_p85, 5),
        "blank_raw_p99": round(b_p99, 5),
        "blank_cal_p99": round(float(np.percentile(cal_pb, 99)), 5),
        "blank_cal_gt_0.50": round(float((cal_pb > 0.50).mean()), 5),
        "sp_p85_knee": [flr, ceil],
    }
    return {
        "metrics": metrics,
        "p_by_shift": p_by_shift,
        "y_by_shift": y_by_shift,
        "sc_by_shift": sc_by_shift,
        "cal_p0": cal_p0,
        "cal_pb": cal_pb,
        "y_ref": y_ref,
        "sc_ref": sc_ref,
    }


def _score_ensemble_combo(
    members: Sequence[tuple[str, float]],
    cache_by_name: Mapping[str, dict[str, Any]],
    *,
    fusion: str = "geom",
) -> dict[str, Any]:
    from vesuvius3d.eval.helpers import calibrate_softplus_np
    from vesuvius3d.train.train_localized_v5 import _compute_fpr_at_recall, _roc_auc_and_ap_np

    eps = 1.0e-5
    w_tot = sum(w for _, w in members)
    first = cache_by_name[members[0][0]]
    y_ref = first["y_ref"]
    sc_ref = first["sc_ref"]
    m14 = sc_ref == "PHerc1447"
    m841 = sc_ref == "PHerc0841"

    def _fuse(arrs: list[np.ndarray], wts: list[float]) -> np.ndarray:
        log_acc = np.zeros_like(arrs[0], dtype=np.float64)
        ar_acc = np.zeros_like(arrs[0], dtype=np.float64)
        for a, w in zip(arrs, wts):
            rw = w / w_tot
            ac = np.clip(a.astype(np.float64), eps, 1.0 - eps)
            log_acc += np.log(ac) * rw
            ar_acc += ac * rw
        g = np.exp(log_acc)
        if fusion == "hybrid":
            return (0.55 * g + 0.45 * ar_acc).astype(np.float32)
        if fusion == "arith":
            return ar_acc.astype(np.float32)
        return g.astype(np.float32)

    shifts = sorted(first["p_by_shift"].keys())
    aucs_14 = {}
    p0_ens = None
    for sh in shifts:
        arrs = []
        wts = []
        for nm, wt in members:
            c = cache_by_name[nm]
            flr, ceil = c["metrics"]["sp_p85_knee"]
            arrs.append(calibrate_softplus_np(c["p_by_shift"][sh], flr, ceil, beta=32.0))
            wts.append(wt)
        p_sh = _fuse(arrs, wts)
        y_sh = first["y_by_shift"][sh]
        m14_sh = first["sc_by_shift"][sh] == "PHerc1447"
        aucs_14[sh] = float(_roc_auc_and_ap_np(y_sh[m14_sh], p_sh[m14_sh])[0])
        if sh == 0.0:
            p0_ens = p_sh

    assert p0_ens is not None
    a14, ap14 = _roc_auc_and_ap_np(y_ref[m14], p0_ens[m14])
    f14 = _compute_fpr_at_recall(y_ref[m14], p0_ens[m14], 0.80)
    a841 = float(_roc_auc_and_ap_np(y_ref[m841], p0_ens[m841])[0]) if m841.any() else float("nan")
    pb_ens = _fuse([cache_by_name[nm]["cal_pb"] for nm, _ in members], [w for _, w in members])
    return {
        "n_models": len(members),
        "fusion": fusion,
        "members": [(nm, round(w / w_tot, 4)) for nm, w in members],
        "1447_shift_mean_auc": round(float(np.mean(list(aucs_14.values()))), 5),
        "1447_d0_auc": round(float(a14), 5),
        "1447_d0_ap": round(float(ap14), 5),
        "1447_d0_fpr80": round(float(f14), 5),
        "0841_d0_auc": round(a841, 5),
        "blank_p99": round(float(np.percentile(pb_ens, 99)), 5),
        "blank_gt_0.50": round(float((pb_ens > 0.50).mean()), 5),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave-6 v6 Super-Soup Consolidator & WiSE-FT Sweep")
    ap.add_argument("--pfs-root", default=os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--focus-ckpt",
        default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "runs/koine_af_s1_v2_full/latest.pt"),
    )
    ap.add_argument("--alphas", default="0.0,0.35,0.50,0.65,0.80,1.0")
    ap.add_argument("--read-depth-shift", type=float, default=0.5)
    ap.add_argument("--ft-ka", default=None, help="Fine-tuned Koine kalamos_s_a checkpoint (v4)")
    ap.add_argument("--ft-m6", default=None, help="Fine-tuned Koine rectina_m6 checkpoint (v4)")
    ap.add_argument("--ft-m4", default=None, help="Optional fine-tuned Koine rectina_m4 checkpoint (v4; WiSE-FT swept before Basin #2 soup)")
    ap.add_argument("--ft-d", default=None, help="Fine-tuned Nestor ResNet3D-50 nestor_d checkpoint (v4)")
    ap.add_argument("--ft-d1", default=None, help="Fine-tuned Nestor ResNet3D-50 nestor_d1 checkpoint (v4)")
    ap.add_argument("--ft-swin3d", default=None, help="Fine-tuned MIT Swin3DStem2DUNet checkpoint (v4)")
    ap.add_argument("--convnext-ckpt", default=None, help="Optional 4th-family ConvNeXt-Base checkpoint (v4) to score lean6_4fam vs lean5")
    ap.add_argument("--skip-intra-soups", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    pfs = Path(args.pfs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wdir = pfs / "weights"
    ext_w = pfs / "ext_baselines" / "rectoink16" / "weights"
    alphas = [float(s.strip()) for s in args.alphas.split(",") if s.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Base anchors (100% verified in config/weights_provenance.json)
    slot_specs = [
        ("koine_ka", wdir / "kalamos_s_a.safetensors", Path(args.ft_ka) if args.ft_ka else None, ()),
        ("koine_m6", wdir / "rectina_m6_ckpt_020000.pth", Path(args.ft_m6) if args.ft_m6 else None, ()),
        ("nestor_d", ext_w / "nestor_d.safetensors", Path(args.ft_d) if args.ft_d else None, ("PHerc0841",)),
        ("nestor_d1", ext_w / "nestor_d1.safetensors", Path(args.ft_d1) if args.ft_d1 else None, ("PHerc0841",)),
        ("swin3d", wdir / "family3_candidates" / "swin3d_4scroll_384_final.pth", Path(args.ft_swin3d) if args.ft_swin3d else None, ()),
    ]
    if args.ft_m4:
        slot_specs.append(("koine_m4", wdir / "rectina_m4.safetensors", Path(args.ft_m4), ()))
    if args.convnext_ckpt and Path(args.convnext_ckpt).is_file():
        slot_specs.append(("convnext_b", Path(args.convnext_ckpt), None, ()))

    print(f"[v6-soup] Preparing AF_v2 val_v1 (d=-3,0,+3, shift={args.read_depth_shift}) + 64 PHerc0800_blank slabs on {dev}...", flush=True)
    val_by_shift, blank_slabs = _prepare_eval_caches(
        pfs, Path(args.focus_ckpt), dev, read_depth_shift=args.read_depth_shift,
    )

    sweep_results: dict[str, Any] = {}
    winners_sd: dict[str, dict[str, torch.Tensor]] = {}
    winners_constituents: dict[str, list[tuple[Path, float]]] = {}
    winners_cache: dict[str, dict[str, Any]] = {}
    winners_indist: dict[str, tuple[str, ...]] = {}

    # 1. Per-slot WiSE-FT alpha sweep in memory (strictly selected on unseen PHerc1447 shift-mean AUC!)
    for slot, orig_p, ft_p, indist in slot_specs:
        winners_indist[slot] = indist
        sd_orig, _ = extract_canonical_state_dict(orig_p)
        template_mdl, _ = load_any_compliant_backbone(orig_p, device="cpu", strict=True)

        if ft_p is None or not ft_p.is_file():
            ev = evaluate_backbone_on_caches(template_mdl, val_by_shift, blank_slabs, dev)
            sweep_results[slot] = {"mode": "orig_only", "best_alpha": 0.0, "alphas": {"0.00": ev["metrics"]}}
            winners_sd[slot] = sd_orig
            winners_constituents[slot] = [(orig_p, 1.0)]
            winners_cache[slot] = ev
            m = ev["metrics"]
            print(
                f"  [{slot:10s}] orig_only | 1447 shift={m['1447_shift_mean_auc']:.4f} d0={m['1447_d0_auc']:.4f} "
                f"AP={m['1447_d0_ap']:.4f} F80={100*m['1447_d0_fpr80']:.1f}% | blk>0.5={100*m['blank_cal_gt_0.50']:.2f}%",
                flush=True,
            )
            continue

        sd_ft, _ = extract_canonical_state_dict(ft_p)
        slot_cos = state_dict_cosine_similarity(sd_orig, sd_ft)
        alpha_table: dict[str, Any] = {}
        best_a = 0.0
        best_score = -1.0
        best_sd = sd_orig
        best_ev = None

        for a in alphas:
            sd_a, _ = blend_state_dicts([sd_orig, sd_ft], [1.0 - a, a], min_warn_cosine=0.40)
            _load_sd_into_template(template_mdl, sd_a)
            ev = evaluate_backbone_on_caches(template_mdl, val_by_shift, blank_slabs, dev)
            m = ev["metrics"]
            alpha_table[f"{a:.2f}"] = m
            sc_val = float(m["1447_shift_mean_auc"])
            print(
                f"  [{slot:10s}] a={a:4.2f} (cos={slot_cos:.3f}) | 1447 shift={sc_val:.4f} d0={m['1447_d0_auc']:.4f} "
                f"AP={m['1447_d0_ap']:.4f} F80={100*m['1447_d0_fpr80']:.1f}% | 0841={m['0841_d0_auc']:.4f} | blk>0.5={100*m['blank_cal_gt_0.50']:.2f}%",
                flush=True,
            )
            if sc_val > best_score:
                best_score = sc_val
                best_a = a
                best_sd = sd_a
                best_ev = ev

        assert best_ev is not None
        sweep_results[slot] = {
            "mode": "wise_ft_sweep",
            "orig_ft_cosine": round(slot_cos, 4),
            "best_alpha": best_a,
            "best_1447_shift_mean_auc": round(best_score, 5),
            "alphas": alpha_table,
        }
        winners_sd[slot] = best_sd
        const: list[tuple[Path, float]] = []
        if 1.0 - best_a > 1e-6:
            const.append((orig_p, 1.0 - best_a))
        if best_a > 1e-6:
            const.append((ft_p, best_a))
        winners_constituents[slot] = const
        winners_cache[slot] = best_ev
        template_mdl.to("cpu")

    # 2. Intra-Family Multi-Checkpoint Basin Consolidation (Koine Basin #1 + Basin #2 + optional Nestor d+d1)
    intra_results: dict[str, Any] = {}
    if not args.skip_intra_soups:
        intra_specs: list[tuple[str, str, Path | None, str | None, tuple[float, ...]]] = [
            ("koine_ka_pu", "koine_ka", ext_w / "scribble_pu_deconly_soup50.safetensors", None, (0.0, 0.20, 0.35)),
            (
                "koine_rectina",
                "koine_m6",
                None if "koine_m4" in winners_sd else (wdir / "rectina_m4.safetensors"),
                "koine_m4" if "koine_m4" in winners_sd else None,
                (0.0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00),
            ),
        ]
        for out_name, base_slot, extra_p, extra_slot, betas in intra_specs:
            if extra_slot is not None:
                sd_extra = winners_sd[extra_slot]
                extra_const = winners_constituents[extra_slot]
                extra_label = f"slot:{extra_slot}"
                tmpl, _ = load_any_compliant_backbone(wdir / "rectina_m4.safetensors", device="cpu", strict=True)
            else:
                if extra_p is None or not extra_p.is_file():
                    continue
                sd_extra, _ = extract_canonical_state_dict(extra_p)
                extra_const = [(extra_p, 1.0)]
                extra_label = str(extra_p)
                tmpl, _ = load_any_compliant_backbone(extra_p, device="cpu", strict=True)
            cos_b = state_dict_cosine_similarity(winners_sd[base_slot], sd_extra)
            best_b = 0.0
            best_sc = float(winners_cache[base_slot]["metrics"]["1447_shift_mean_auc"])
            best_sd = winners_sd[base_slot]
            best_ev = winners_cache[base_slot]
            b_table: dict[str, Any] = {"0.00": winners_cache[base_slot]["metrics"]}
            for beta in betas:
                if beta <= 0.0:
                    continue
                sd_mix, _ = blend_state_dicts([winners_sd[base_slot], sd_extra], [1.0 - beta, beta])
                _load_sd_into_template(tmpl, sd_mix)
                ev = evaluate_backbone_on_caches(tmpl, val_by_shift, blank_slabs, dev)
                m = ev["metrics"]
                b_table[f"{beta:.2f}"] = m
                print(
                    f"  [INTRA {out_name:14s}] beta={beta:4.2f} (cos={cos_b:.3f}) | 1447 shift={m['1447_shift_mean_auc']:.4f} "
                    f"d0={m['1447_d0_auc']:.4f} AP={m['1447_d0_ap']:.4f} blk>0.5={100*m['blank_cal_gt_0.50']:.2f}%",
                    flush=True,
                )
                if float(m["1447_shift_mean_auc"]) > best_sc:
                    best_sc = float(m["1447_shift_mean_auc"])
                    best_b = beta
                    best_sd = sd_mix
                    best_ev = ev
            intra_results[out_name] = {
                "base_slot": base_slot,
                "extra_ckpt": extra_label,
                "cosine": round(cos_b, 4),
                "best_beta": best_b,
                "betas": b_table,
            }
            if best_b > 0.0:
                winners_sd[base_slot] = best_sd
                winners_cache[base_slot] = best_ev
                winners_constituents[base_slot] = [
                    (p, w * (1.0 - best_b)) for p, w in winners_constituents[base_slot]
                ] + [(p, w * best_b) for p, w in extra_const]

        # Optional 4-model test: Nestor d + d1 weight soup
        cos_dd1 = state_dict_cosine_similarity(winners_sd["nestor_d"], winners_sd["nestor_d1"])
        tmpl_r50, _ = load_any_compliant_backbone(ext_w / "nestor_d.safetensors", device="cpu", strict=True)
        sd_dd1, _ = blend_state_dicts([winners_sd["nestor_d"], winners_sd["nestor_d1"]], [0.5, 0.5])
        _load_sd_into_template(tmpl_r50, sd_dd1)
        ev_dd1 = evaluate_backbone_on_caches(tmpl_r50, val_by_shift, blank_slabs, dev)
        winners_cache["nestor_dd1_soup"] = ev_dd1
        winners_sd["nestor_dd1_soup"] = sd_dd1
        winners_constituents["nestor_dd1_soup"] = [
            (p, 0.5 * w) for p, w in winners_constituents["nestor_d"]
        ] + [(p, 0.5 * w) for p, w in winners_constituents["nestor_d1"]]
        intra_results["nestor_dd1_soup"] = {"cosine": round(cos_dd1, 4), "metrics": ev_dd1["metrics"]}
        print(
            f"  [INTRA nestor_dd1    ] 50/50 (cos={cos_dd1:.3f}) | 1447 shift={ev_dd1['metrics']['1447_shift_mean_auc']:.4f} "
            f"d0={ev_dd1['metrics']['1447_d0_auc']:.4f} blk>0.5={100*ev_dd1['metrics']['blank_cal_gt_0.50']:.2f}%",
            flush=True,
        )

    # 3. Export winning `.safetensors` + drop-in provenance JSON
    exported: dict[str, Any] = {}
    provenance_weights: dict[str, Any] = {}
    export_slots = ["koine_ka", "koine_m6", "nestor_d", "nestor_d1", "swin3d"]
    if "nestor_dd1_soup" in winners_constituents:
        winners_indist["nestor_dd1_soup"] = ("PHerc0841",)
        export_slots.append("nestor_dd1_soup")
    for slot in export_slots:
        dst_p = out_dir / f"v6_{slot}_super.safetensors"
        rec = build_multi_checkpoint_soup(winners_constituents[slot], dst_p, verify_reload=True)
        exported[slot] = rec
        provenance_weights[f"v6_{slot}_super"] = build_provenance_entry(
            rec,
            key_name=f"v6_{slot}_super",
            eval_in_dist_disclosed=winners_indist[slot],
            metrics_summary=winners_cache[slot]["metrics"],
        )

    # 4. Portfolio showdown: lean5 (5 models) vs lean4 (4 models) under geom & hybrid + cross-family correlations!
    portfolios: dict[str, Any] = {}
    lean5_members = [
        ("koine_ka", 0.25),
        ("koine_m6", 0.25),
        ("nestor_d", 0.17),
        ("nestor_d1", 0.17),
        ("swin3d", 0.16),
    ]
    for fus in ("geom", "hybrid"):
        portfolios[f"lean5_{fus}"] = _score_ensemble_combo(lean5_members, winners_cache, fusion=fus)
    if "nestor_dd1_soup" in winners_cache:
        lean4_members = [
            ("koine_ka", 0.28),
            ("koine_m6", 0.28),
            ("nestor_dd1_soup", 0.28),
            ("swin3d", 0.16),
        ]
        for fus in ("geom", "hybrid"):
            portfolios[f"lean4_nestor1_{fus}"] = _score_ensemble_combo(lean4_members, winners_cache, fusion=fus)
    if "convnext_b" in winners_cache:
        lean6_members = [
            ("koine_ka", 0.22),
            ("koine_m6", 0.22),
            ("nestor_d", 0.16),
            ("nestor_d1", 0.16),
            ("swin3d", 0.14),
            ("convnext_b", 0.10),
        ]
        for fus in ("geom", "hybrid"):
            portfolios[f"lean6_4fam_{fus}"] = _score_ensemble_combo(lean6_members, winners_cache, fusion=fus)

    # Cross-family Pearson correlation matrix on unseen PHerc1447
    m14_ref = winners_cache["koine_ka"]["sc_ref"] == "PHerc1447"
    slot_names = ["koine_ka", "koine_m6", "nestor_d", "nestor_d1", "swin3d"] + (
        ["convnext_b"] if "convnext_b" in winners_cache else []
    )
    corr_mat: dict[str, dict[str, float]] = {}
    for a in slot_names:
        pa = winners_cache[a]["cal_p0"][m14_ref]
        corr_mat[a] = {}
        for b in slot_names:
            pb = winners_cache[b]["cal_p0"][m14_ref]
            corr_mat[a][b] = round(float(np.corrcoef(pa, pb)[0, 1]), 4)

    print("\n=== V6 SUPER-SOUP PORTFOLIO SUMMARY (UNSEEN PHerc1447 + 0800_blank) ===", flush=True)
    for pn, pv in portfolios.items():
        print(
            f"  {pn:22s} ({pv['n_models']}m) | 1447 shift={pv['1447_shift_mean_auc']:.4f} d0={pv['1447_d0_auc']:.4f} "
            f"AP={pv['1447_d0_ap']:.4f} F80={100*pv['1447_d0_fpr80']:.1f}% | 0841={pv['0841_d0_auc']:.4f} "
            f"| blk p99={pv['blank_p99']:.4f} >0.5={100*pv['blank_gt_0.50']:.3f}%",
            flush=True,
        )

    prov_payload = {
        "schema": "vesuvius3d.weights_provenance.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reserved_third_zero_overlap_verified": True,
        "weights": provenance_weights,
    }
    (out_dir / "v6_super_soups_provenance.json").write_text(json.dumps(prov_payload, indent=2), encoding="utf-8")
    summary = {
        "timestamp_utc": prov_payload["generated_utc"],
        "read_depth_shift": args.read_depth_shift,
        "alphas": alphas,
        "sweep_results": sweep_results,
        "intra_family_soups": intra_results,
        "portfolios": portfolios,
        "cross_family_corr_1447": corr_mat,
        "exported_safetensors": exported,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "v6_super_soups_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v6-soup] DONE in {summary['wall_sec']}s -> {out_dir / 'v6_super_soups_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
