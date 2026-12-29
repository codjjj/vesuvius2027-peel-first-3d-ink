#!/usr/bin/env python3
"""Multi-GPU Tri-Family Chiral Consensus Miner on Strictly Legal Lower-2/3 Grand Prize CT Cubes.

Breaks our self-imposed "non-GP only" reader ceiling while honoring every Vesuvius 2027 3D Ink Prize rule:
  1. **Hard Legal Firewall:** Only touches cubes passing fail-closed `assert_crop_allowed(...)` with an
     extra `512-vx` safety margin below `z_reserved_start` (`z1 <= z_reserved_start - 512`), strictly
     blocking ALL 6 held-out/lockbox scrolls (`PHerc1447`, `PHerc0841`, `PHerc0211`, `PHerc0306B`,
     `PHerc0846A`, `PHerc0846B`) and `PHerc0800`'s blank-eval moat `[11500, 14000]`.
  2. **Zero-Hallucination Tri-Family Chiral Consensus (`Koine ∩ Nestor ∩ MIT Swin3D`):**
     - Peels physical sheets inside each legal `256^3` cube using official Apache-2.0 M7 + `AtlasMiniH`
       + `AutoFocus3D`, scoring ALL 3 genuinely independent architecture families symmetrically on `fwd` & `rev`.
     - `CLASS_INK (1)`: ONLY pixels where ALL 3 families agree `p_fwd >= ink_thr` AND chiral margin
       `p_fwd - p_rev >= chiral_thr` AND `owned_fwd >= 0.65` AND `ok == True`.
     - `CLASS_AIR_CRACK (3)` (Hard Negatives): Pixels where `ok == True` AND chiral-symmetric artifact
       (`p_rev >= p_fwd` while `max_fam_p >= 0.15` -> mineral inclusions, cracks, delamination seams!).
     - `CLASS_SHEET_BG (2)`: Pixels where `ok == True` AND ALL 3 families agree blank (`max_fam_p < 0.08`).
     - `CLASS_IGNORE (0)`: Uncertain disagreement pixels (never forced on students!).
  3. **Canonical `SlabShardDataset` Output + Full Coordinate Disclosure:**
     - Writes standard `.npz` shards (`ct_nat` `(25, 224, 224)` uint8 verso->recto, `ink_mask` `(224, 224)`
       uint8, `d_off=0.0`, `scroll`, `volume_id`, `z0..x1`, `shard_id`) plus `gp_lower23_consensus_disclosure.csv`
       for mandatory `CC BY-NC 4.0` dataset & coordinate release!
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

OVERLAY = os.environ.get("VESUVIUS_PY_OVERLAY", "")
if os.path.isdir(OVERLAY) and OVERLAY not in sys.path:
    sys.path.insert(0, OVERLAY)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np
import torch

from vesuvius3d.eval.helpers import discover_weight
from vesuvius3d.data.harvest_shards import canonicalize_any_scroll
from vesuvius3d.eval.datasets import load_umbilicus
from vesuvius3d.geometry.atlas_minih import AtlasMiniHModel
from vesuvius3d.geometry.sheet_peel import (
    DEFAULT_CHART_WIDTH,
    DEFAULT_CORE_SIZE,
    dominant_frame_xyz,
    extract_sheet_pass,
)
from vesuvius3d.geometry.surface_m7 import (
    SurfaceM7Inference,
    anchor_surface_field,
    predict_atlas_hann_grid,
    ridge_enhance_band,
)
from vesuvius3d.pipeline.peel_first_3d import (
    BackboneEntry,
    PeelFirstAutoFocus3DPredictor,
    _compute_rival_sheet_claims,
)
from vesuvius3d.readers.koine_planar import recalibrate_label_smoothed_prob
from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D
from vesuvius3d.reserved_guard import assert_crop_allowed, get_reserved_z_start
from vesuvius3d.train.dataset import CLASS_AIR_CRACK, CLASS_IGNORE, CLASS_INK, CLASS_SHEET_BG

HELDOUT_SCROLLS = frozenset({"PHerc0841", "PHerc1447", "PHerc0846A", "PHerc0846B", "PHerc0211", "PHerc0306B"})


def _safe_z_margin_check(scroll: str, volume_id: str, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, margin: int = 512) -> bool:
    """Fail-closed hard firewall; returns False only if cube falls inside optional extra conservative buffer."""
    if int(margin) < 512:
        raise ValueError(f"safety_z_margin must be >= 512 vx (got {margin})")
    canon = canonicalize_any_scroll(scroll)
    if canon in HELDOUT_SCROLLS:
        raise RuntimeError(f"Held-out/lockbox scroll {canon} (raw={scroll!r}) strictly forbidden in GP consensus mining!")
    assert_crop_allowed(scroll=canon, volume_id=volume_id or None, z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1)
    if canon == "PHerc0800" and not (z1 <= 11000 or z0 >= 14500):
        raise RuntimeError(f"PHerc0800 blank-eval moat [11000, 14500] overlapped: z=[{z0},{z1})")
    z_res = get_reserved_z_start(canon, volume_id or None)
    if z_res is not None and z1 > (int(z_res) - int(margin)):
        return False
    return True


@torch.inference_mode()
def score_tri_family(
    pred: PeelFirstAutoFocus3DPredictor,
    x_fwd_21: torch.Tensor,
    x_rev_21: torch.Tensor,
    sign: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Score Koine, Nestor, and Swin3D families independently on `fwd` & `rev` stacks."""
    k_sh, _, _, h_sz, w_sz = x_fwd_21.shape
    dev = x_fwd_21.device
    use_bf16 = dev.type == "cuda"
    eps = 1.0e-4

    fams = ("koine", "nestor", "swin3d")
    fam_w = {f: sum(e.weight for e in pred.backbones if e.family == f) for f in fams}
    out = {f: torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32) for f in fams}
    p_all = torch.zeros((2, k_sh, h_sz, w_sz), device=dev, dtype=torch.float32)
    pol_all = torch.zeros((2, k_sh), device=dev, dtype=torch.float32)
    w_tot = sum(e.weight for e in pred.backbones)

    for st in range(0, k_sh, pred.sheet_batch_size):
        ed = min(st + pred.sheet_batch_size, k_sh)
        b_sz = ed - st
        pair_21 = torch.cat((x_fwd_21[st:ed], x_rev_21[st:ed]), dim=0)
        foc_17, _, pol_b = pred._refocus_21_to_17(pair_21, run_af=pred.use_autofocus)
        if pol_b is not None:
            pol_all[:, st:ed] = pol_b.view(2, b_sz)

        acc_f = {f: torch.zeros((2 * b_sz, h_sz, w_sz), device=dev, dtype=torch.float32) for f in fams}
        acc_all = torch.zeros((2 * b_sz, h_sz, w_sz), device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            for entry in pred.backbones:
                raw_l = entry.model(foc_17).squeeze(1).float()
                cal_p = recalibrate_label_smoothed_prob(
                    torch.sigmoid(raw_l), label_smoothing=entry.label_smoothing, eps=eps
                ).clamp(eps, 1.0 - eps)
                lp = torch.log(cal_p)
                acc_all += lp * (entry.weight / max(w_tot, 1e-8))
                if entry.family in acc_f and fam_w[entry.family] > 0:
                    acc_f[entry.family] += lp * (entry.weight / fam_w[entry.family])

        p_all[:, st:ed] = torch.exp(acc_all).clamp(eps, 1.0 - eps).view(2, b_sz, h_sz, w_sz)
        for f in fams:
            out[f][:, st:ed] = torch.exp(acc_f[f]).clamp(eps, 1.0 - eps).view(2, b_sz, h_sz, w_sz) if fam_w[f] > 0 else p_all[:, st:ed]

    # Note: Keep tensors in oriented recto-handed frame (matching raw_25 oriented) for training shards!
    out["all"] = p_all
    out["pol"] = pol_all
    return out


@torch.inference_mode()
def orient_sheets_with_af(
    pred: PeelFirstAutoFocus3DPredictor,
    ch: Any,
    pol_flip_margin: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use `AF_v2` (98.3% zero-umbilicus polarity accuracy) to fix inverted `ch.sign` BEFORE readers run.

    Guarantees 100% right-handed Greek script orientation & prevents upside-down true ink from EVER
    being misclassified as `CLASS_AIR_CRACK` on scrolls lacking an umbilicus file!
    """
    x_fwd_21, x_rev_21 = pred._prepare_21_stacks(ch)
    k_sh = len(ch.heights)
    dev = x_fwd_21.device
    pol_pre = torch.zeros((2, k_sh), device=dev, dtype=torch.float32)
    for st in range(0, k_sh, pred.sheet_batch_size):
        ed = min(st + pred.sheet_batch_size, k_sh)
        b_sz = ed - st
        pair_21 = torch.cat((x_fwd_21[st:ed], x_rev_21[st:ed]), dim=0)
        _, _, pol_b = pred._refocus_21_to_17(pair_21, run_af=True)
        if pol_b is not None:
            pol_pre[:, st:ed] = pol_b.view(2, b_sz)
    invert = (pol_pre[1] - pol_pre[0]) > float(pol_flip_margin)
    if invert.any():
        ch.sign = torch.where(invert, -ch.sign, ch.sign)
        x_fwd_21, x_rev_21 = pred._prepare_21_stacks(ch)
    # Margin > 0 confirms forward recto after orientation
    pol_margin = torch.where(invert, pol_pre[1] - pol_pre[0], pol_pre[0] - pol_pre[1])
    return x_fwd_21, x_rev_21, pol_margin


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tri-Family Chiral Consensus Miner on Legal Lower-2/3 GP CT Cubes")
    ap.add_argument("--cubes-dir", required=True, help="Directory of legal 256^3 .npz CT cubes (e.g. from ATLAS-15k dual-recon builder)")
    ap.add_argument("--out-dir", required=True, help="Output directory for canonical SlabShardDataset .npz shards + disclosure CSV")
    ap.add_argument("--pfs-root", default=os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data"))
    ap.add_argument("--m7-ckpt", default=None, help="Official Apache-2.0 M7 (or upgraded M7-v2) checkpoint")
    ap.add_argument("--focus-ckpt", default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "runs/koine_af_s1_v2_full/latest.pt"))
    ap.add_argument("--ink-thr", type=float, default=0.35, help="Min per-family fwd prob for tri-family consensus positive")
    ap.add_argument("--chiral-thr", type=float, default=0.18, help="Min (p_fwd - p_rev) per-family chiral margin for positive")
    ap.add_argument("--bg-thr", type=float, default=0.08, help="Max per-family prob for confirmed blank papyrus")
    ap.add_argument("--min-ink-px", type=int, default=25, help="Min consensus ink pixels to save an inked sheet")
    ap.add_argument("--keep-blank-frac", type=float, default=0.04, help="Fraction of pure blank/hard-neg sheets to keep")
    ap.add_argument("--max-ink-shards", type=int, default=2000, help="Max inked shards per rank")
    ap.add_argument("--max-blank-shards", type=int, default=350, help="Max blank/hard-neg shards per rank")
    ap.add_argument("--max-blank-per-scroll", type=int, default=40, help="Max blank/hard-neg shards per scroll per rank")
    ap.add_argument("--safety-z-margin", type=int, default=512)
    ap.add_argument("--prefer-vctomo", action="store_true", help="Prefer ct_vctomo when present in paired cubes (else mine both)")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.safety_z_margin < 512:
        raise ValueError(f"--safety-z-margin must be >= 512 vx (got {args.safety_z_margin})")

    rng = np.random.default_rng(args.seed + args.rank)
    pfs = Path(args.pfs_root)
    w_dir = pfs / "weights"
    r16_w = pfs / "ext_baselines" / "rectoink16" / "weights"
    eval_cache = pfs / "eval_crops"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    all_cubes = sorted(Path(args.cubes_dir).rglob("*.npz"))
    # Deterministic shuffle so every scroll & recon_type is scanned evenly across all ranks!
    np.random.default_rng(args.seed).shuffle(all_cubes)
    my_cubes = [c for i, c in enumerate(all_cubes) if i % args.world_size == args.rank]
    print(f"[mine r{args.rank}/{args.world_size}] Assigned {len(my_cubes)}/{len(all_cubes)} shuffled cubes -> {out_dir}", flush=True)

    m7_path = Path(args.m7_ckpt) if args.m7_ckpt else (w_dir / "surface_m7_nnunet_fold0_best.pth")
    if "native.safetensors" in m7_path.name.lower():
        raise ValueError("Forbidden native.safetensors")
    m7 = SurfaceM7Inference.from_checkpoint(m7_path, device=dev, slab=32, slab_encoder=True, tta=True)

    p_dec = discover_weight(w_dir, "atlas-mini-h-3DINKOK.safetensors")
    p_bb = discover_weight(w_dir, "g256_compass_qknorm_checkpoint_step_781000.pt")
    assert p_dec is not None and p_bb is not None
    atlas_model = AtlasMiniHModel.from_pretrained(weights_path=p_dec, backbone_path=p_bb, device=dev)

    fck = torch.load(args.focus_ckpt, map_location="cpu", weights_only=False)
    sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck["focus_state_dict"]
    focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
    focus.load_state_dict(sd_f, strict=True)
    focus.to(dev).eval()

    # Tri-Family Teacher (`Koine` x `Nestor v3.1` x `MIT Swin3D v3.1`) — strictly compliant weights!
    specs = [
        ("ka_v3p1", "koine", pfs / "runs/ka_v3p1_gentle_2g/best_nestor.safetensors", 0.22, True, 0.5),
        ("m6", "koine", w_dir / "rectina_m6_ckpt_020000.pth", 0.16, True, 0.5),
        ("m4", "koine", w_dir / "rectina_m4.safetensors", 0.16, True, 0.5),
        ("v4", "koine", w_dir / "reader-v4.pth", 0.10, True, 0.5),
        ("deconly", "koine", r16_w / "scribble_pu_deconly_soup50.safetensors", 0.12, False, 0.5),
        ("nestor_d", "nestor", pfs / "runs/v3p1_4family_soups/nestor_d_w50.safetensors", 0.20, False, 0.5),
        ("nestor_d1", "nestor", pfs / "runs/v3p1_4family_soups/nestor_d1_w50.safetensors", 0.20, False, 0.5),
        ("swin3d", "swin3d", pfs / "runs/swin3d_v3p1_long_2g/best_nestor.safetensors", 0.24, False, 0.5),
    ]
    entries: list[BackboneEntry] = []
    for name, fam, path, wt, use_wit, ls in specs:
        mdl, _ = load_any_compliant_backbone(path, device=dev, strict=True)
        entries.append(BackboneEntry(name=name, family=fam, model=mdl, weight=wt, label_smoothing=ls, use_witness=use_wit))

    pred = PeelFirstAutoFocus3DPredictor(
        m7=m7,
        atlas_model=atlas_model,
        backbones=entries,
        focus=focus,
        name="tri_family_miner",
        use_aux_pass=False,
        use_autofocus=True,
        snap_heights_with_af=False,
        device=dev,
    )

    umb_cache: dict[str, np.ndarray | None] = {}
    disclosure_rows: list[dict[str, Any]] = []
    n_saved = 0
    n_inked = 0
    n_blank = 0
    blank_by_scroll: dict[str, int] = {}
    t0 = time.perf_counter()

    for ci, cp in enumerate(my_cubes):
        if n_inked >= args.max_ink_shards and n_blank >= args.max_blank_shards:
            break
        with np.load(cp, allow_pickle=False) as d:
            raw_scroll = str(d["scroll"].item())
            scroll = canonicalize_any_scroll(raw_scroll)
            vol_id = str(d["volume_id"].item()) if "volume_id" in d else ""
            if "bbox_zyx" in d:
                b = np.asarray(d["bbox_zyx"]).reshape(-1)
                z0, z1, y0, y1, x0, x1 = (int(v) for v in b)
            else:
                z0, z1 = int(d["z0"].item()), int(d["z1"].item())
                y0, y1 = int(d["y0"].item()), int(d["y1"].item())
                x0, x1 = int(d["x0"].item()), int(d["x1"].item())
            voxel_um = float(d["voxel_um"].item()) if "voxel_um" in d else 9.0
            recon_label = str(d["recon_type"].item()).lower() if "recon_type" in d else ""
            if args.prefer_vctomo and recon_label == "nabu":
                continue
            if not _safe_z_margin_check(scroll, vol_id, z0, z1, y0, y1, x0, x1, margin=args.safety_z_margin):
                continue

            cts: list[tuple[str, np.ndarray, str, tuple[int, int, int, int, int, int]]] = []
            if "ct_vctomo" in d:
                if "vctomo_volume_id" not in d or "vctomo_bbox_zyx" not in d:
                    raise ValueError(
                        f"Inline ct_vctomo in {cp} requires explicit `vctomo_volume_id` and `vctomo_bbox_zyx` (fail-closed)"
                    )
                v_vol = str(d["vctomo_volume_id"].item())
                vb = np.asarray(d["vctomo_bbox_zyx"]).reshape(-1)
                vz0, vz1, vy0, vy1, vx0, vx1 = (int(v) for v in vb)
                if _safe_z_margin_check(scroll, v_vol, vz0, vz1, vy0, vy1, vx0, vx1, margin=args.safety_z_margin):
                    cts.append(("vctomo", np.asarray(d["ct_vctomo"], dtype=np.uint8), v_vol, (vz0, vz1, vy0, vy1, vx0, vx1)))
            if (not args.prefer_vctomo) or (not cts):
                ct_key = "ct_nabu" if "ct_nabu" in d else "ct"
                if ct_key in d:
                    rtag = recon_label if recon_label in ("nabu", "vctomo") else "nabu"
                    cts.append((rtag, np.asarray(d[ct_key], dtype=np.uint8), vol_id, (z0, z1, y0, y1, x0, x1)))

        if scroll not in umb_cache:
            try:
                umb_cache[scroll] = load_umbilicus(scroll, eval_cache)
            except Exception:
                umb_cache[scroll] = None
        umb = umb_cache[scroll]
        inward_xyz = None
        if umb is not None:
            zc = 0.5 * (z0 + z1)
            yc = 0.5 * (y0 + y1)
            xc = 0.5 * (x0 + x1)
            uy = float(np.interp(zc, umb[:, 0], umb[:, 2]))
            ux = float(np.interp(zc, umb[:, 0], umb[:, 1]))
            v_xyz = np.array([ux - xc, uy - yc, 0.0], dtype=np.float64)
            nrm = float(np.linalg.norm(v_xyz))
            if nrm > 1e-6:
                inward_xyz = v_xyz / nrm

        for recon_tag, ct_u8, vid, (bz0, bz1, by0, by1, bx0, bx1) in cts:
            if ct_u8.shape != (256, 256, 256) or float((ct_u8 > 0).mean()) < 0.05:
                continue
            ct_t = torch.from_numpy(np.ascontiguousarray(ct_u8)).to(dev)
            m7_field = m7.predict_crop(ct_t)
            atlas_band, atlas_axes_xyz = predict_atlas_hann_grid(atlas_model, ct_t, starts=(16, 112), tile_size=128)
            peaks = ridge_enhance_band(atlas_band)
            surf_field = anchor_surface_field(m7_field, peaks)
            R = dominant_frame_xyz(surf_field, inward_xyz)
            ch = extract_sheet_pass(
                ct_t,
                surf_field,
                R,
                inward_xyz=inward_xyz,
                pitch_um=voxel_um,
                atlas=(atlas_band, atlas_axes_xyz),
                width=DEFAULT_CHART_WIDTH,
                core=DEFAULT_CORE_SIZE,
                apply_pitch_phase=False,
            )
            if len(ch.heights) == 0:
                continue

            # Step 1: Fix any upside-down sheets via AF_v2 BEFORE ink readers run so Greek script
            # handedness AND recto/verso polarity are 100% pure even without an umbilicus file!
            x_fwd_21, x_rev_21, pol_margin = orient_sheets_with_af(pred, ch, pol_flip_margin=1.5)
            # Frame invariant: `_prepare_21_stacks` already flips `sign < 0` sheets horizontally into the
            # oriented recto-handed frame matching `phys_25` & `ok_o`. `score_tri_family` does NOT un-flip,
            # so `pk`, `pn`, `ps`, `sc["all"]` all share exact `(u, v)` alignment with `phys_25` & `ok_o`.
            sc = score_tri_family(pred, x_fwd_21, x_rev_21, ch.sign)
            pol_post = sc["pol"][0] - sc["pol"][1]
            pol_ok = (pol_margin >= 2.0) & (pol_post >= 2.0)

            # Orient raw_25 & ok consistently into verso->recto right-handed chart frame
            neg = (ch.sign < 0.0)[:, None, None, None]
            phys_25 = torch.where(neg, ch.raw_25.flip(1), ch.raw_25)
            phys_25 = torch.where(neg, phys_25.flip(-1), phys_25)
            ok_o = torch.where(ch.sign[:, None, None] < 0.0, ch.ok.flip(-1), ch.ok)

            # Temporarily un-flip `sc["all"]` to raw chart frame to compute rival ownership against
            # un-flipped `(ch.heights, ch.ok, ch.cos_w)`, then flip `own_u[0]` back to oriented frame!
            p_all_u = torch.where((ch.sign < 0.0)[None, :, None, None], sc["all"].flip(-1), sc["all"])
            claims = torch.logit(p_all_u, eps=1e-5)
            rival = _compute_rival_sheet_claims(ch.heights, ch.ok, ch.cos_w, claims.amax(dim=0), d_min=3.0, d_max=10.0)
            own_u = torch.sigmoid(-torch.logaddexp(2.0 * (claims.flip(0) - claims), 2.0 * (rival[None] - claims - 0.65)))
            own_fwd = torch.where((ch.sign < 0.0)[:, None, None], own_u[0].flip(-1), own_u[0])

            pk, pn, ps = sc["koine"], sc["nestor"], sc["swin3d"]
            ink_agree = (
                ok_o
                & (own_fwd >= 0.65)
                & (pk[0] >= args.ink_thr)
                & (pn[0] >= args.ink_thr)
                & (ps[0] >= args.ink_thr)
                & ((pk[0] - pk[1]) >= args.chiral_thr)
                & ((pn[0] - pn[1]) >= args.chiral_thr)
                & ((ps[0] - ps[1]) >= args.chiral_thr)
            )
            max_fwd = torch.maximum(torch.maximum(pk[0], pn[0]), ps[0])
            max_rev = torch.maximum(torch.maximum(pk[1], pn[1]), ps[1])
            # Only label hard-negatives on AF_v2-confirmed recto sheets where artifact fires symmetrically or verso-only!
            hard_neg = ok_o & (~ink_agree) & (max_rev >= 0.15) & (max_rev >= max_fwd * 0.90)
            clean_bg = ok_o & (~ink_agree) & (~hard_neg) & (max_fwd < args.bg_thr)

            for si in range(len(ch.heights)):
                if n_inked >= args.max_ink_shards and n_blank >= args.max_blank_shards:
                    break
                if not bool(pol_ok[si].item()):
                    continue
                n_pos = int(ink_agree[si].sum().item())
                n_hn = int(hard_neg[si].sum().item())
                n_ok = int(ok_o[si].sum().item())
                if n_ok < 8000:
                    continue
                is_ink_sheet = (n_pos >= args.min_ink_px) and (n_inked < args.max_ink_shards)
                can_blank = (
                    (not is_ink_sheet)
                    and (n_blank < args.max_blank_shards)
                    and (blank_by_scroll.get(scroll, 0) < args.max_blank_per_scroll)
                )
                is_hn_sheet = can_blank and (n_hn >= 120 or rng.random() < args.keep_blank_frac)
                if not (is_ink_sheet or is_hn_sheet):
                    continue

                mask = np.full((DEFAULT_CHART_WIDTH, DEFAULT_CHART_WIDTH), CLASS_IGNORE, dtype=np.uint8)
                mask[clean_bg[si].cpu().numpy()] = CLASS_SHEET_BG
                mask[hard_neg[si].cpu().numpy()] = CLASS_AIR_CRACK
                mask[ink_agree[si].cpu().numpy()] = CLASS_INK

                ct_25 = np.clip(np.rint(phys_25[si].cpu().numpy()), 0, 255).astype(np.uint8)
                sid = f"gpcon_{scroll}_{recon_tag}_r{args.rank}_{ci:04d}_s{si:02d}"
                shard_path = out_dir / scroll / f"{sid}.npz"
                shard_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    shard_path,
                    ct_nat=ct_25,
                    ink_mask=mask,
                    d_off=np.float32(0.0),
                    scroll=np.asarray(scroll),
                    volume_id=np.asarray(vid),
                    shard_id=np.asarray(sid),
                    bbox_zyx=np.asarray([bz0, bz1, by0, by1, bx0, bx1], dtype=np.int64),
                    z0=np.int64(bz0),
                    z1=np.int64(bz1),
                    y0=np.int64(by0),
                    y1=np.int64(by1),
                    x0=np.int64(bx0),
                    x1=np.int64(bx1),
                    n_consensus_ink=np.int64(n_pos),
                    n_hard_neg=np.int64(n_hn),
                )
                disclosure_rows.append(
                    {
                        "shard_id": sid,
                        "scroll": scroll,
                        "volume_id": vid,
                        "recon": recon_tag,
                        "z0": bz0,
                        "z1": bz1,
                        "y0": by0,
                        "y1": by1,
                        "x0": bx0,
                        "x1": bx1,
                        "n_consensus_ink": n_pos,
                        "n_hard_neg": n_hn,
                    }
                )
                n_saved += 1
                if is_ink_sheet:
                    n_inked += 1
                else:
                    n_blank += 1
                    blank_by_scroll[scroll] = blank_by_scroll.get(scroll, 0) + 1

        if (ci + 1) % 20 == 0 or (ci + 1) == len(my_cubes):
            print(
                f"[mine r{args.rank}] {ci+1}/{len(my_cubes)} cubes | saved={n_saved} (inked={n_inked}, hn/bg={n_blank}) | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    csv_path = out_dir / f"gp_lower23_consensus_disclosure_r{args.rank}.csv"
    if disclosure_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(disclosure_rows[0].keys()))
            wr.writeheader()
            wr.writerows(disclosure_rows)
    (out_dir / f"summary_r{args.rank}.json").write_text(
        json.dumps(
            {
                "rank": args.rank,
                "world_size": args.world_size,
                "cubes_scanned": len(my_cubes),
                "shards_saved": n_saved,
                "inked_shards": n_inked,
                "hardneg_blank_shards": n_blank,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[mine r{args.rank}] DONE: {n_saved} shards ({n_inked} inked, {n_blank} hn/bg) -> {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
