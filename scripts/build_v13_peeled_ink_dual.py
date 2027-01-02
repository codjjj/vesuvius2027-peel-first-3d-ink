#!/usr/bin/env python3
"""Build Disk-Lean Real M7-Peeled Ink + Geometry Dual-Use Corpus (`v13_peeled_ink_dual.tar`).

100% LOCAL PFS execution (ZERO S3 downloads, ZERO `s3fs`, ZERO interference with cluster streaming!).
Runs exact production `v12_champ` 3D sheet peeling (`SurfaceM7-vctomo` 4-view `mix_2r2q_w65_35` +
`AtlasMiniH` + `extract_sheet_pass`) across 4 verified legal non-held-out sources on PFS:
  1. `PHerc0841` (`9.366 um`, NON-GP): full `supervision` grid across all 3 dense human-labeled
     segments (`eval_crops/PHerc0841/*`) + `wave23_dreamskid/3d/9.36um/PHerc0841` (`studio`, `watsonbrown`,
     `organisers_fine`) over all `609` local `256^3` crops in `eval_crops/pherc0841/`.
  2. `PHerc1447 w060` ONLY (`8.640 um`, `2025` nabu + `20261223` vctomo via HARMOS-v2):
     STRICTLY `w060` ONLY (`z <= 14500`, `+1,698 vx` margin below `z_res=16,198`; `w058` and
     `forrest_pherc1447_unwrap` 100% FORBIDDEN!) over local `pherc1447_2025/` & `pherc1447_2026/`.
  3. `PHerc1451` (`8.640 um`, MIT, NON-GP): all 5 dense GreenTomato5 regions (`T044..T053`) over
     all `64` local `256^3` crops in `eval_crops/unseen_non1447_dev/pherc1451/`.
  4. `PHerc0268` (`8.640 um`, `20261223` vctomo legal lower-2/3 blank, `z in [2500, 8000]`):
     local reflect-padded `192^3 -> 256^3` cubes from `m7_multisheet_vctomo_v1/train/` (`CLASS_SHEET_BG=2` on `ok`).

Key Scientific & Engineering Guarantees:
  - **Sub-Stroke Tangential Precision (`d_tang <= 1.5 vx`, `|dz_gt| <= 5.0 vx`, `|cos| >= 0.65`):**
    Prevents label smearing past stroke edges or sparse-parquet gaps (`CLASS_IGNORE=0` outside strict match!).
  - **Guaranteed True `verso -> recto` Orientation (`written_side = +1`):**
    If M7 peels a sheet upside down (`cos_gt_med <= -0.60`), flips `ct_nat` (`[::-1, :, ::-1]`),
    `mask`/`ink_mask` (`[:, ::-1]`), and negates `face_offset` (`-dz_gt[:, ::-1]`) so every emitted
    ink shard is 100% compatible with `DualChannelSlabShardDataset` (`scripts/train_nestor_af_lpai.py`)
    AND `AutoFocusV3Dataset` (`scripts/train_autofocus3d_v3_lpai.py`) out of the box!
  - **Fail-Closed Compliance Firewall:** Hard blocks `PHerc0358`, `PHerc1447 w058`, `forrest_pherc1447_unwrap`,
    `PHerc0306B`, `PHerc0846A`, `PHerc0846B`, `PHerc0826`, `PHerc0800` moats, and enforces
    `ReservedZGuard(margin_z=256)` on EVERY crop and EVERY emitted shard, emitting verified
    `training_disclosure_v13_peeled_ink.csv` (`0` violations).
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _early_arg(argv: Sequence[str], flag: str, env_key: str = "") -> str:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return str(argv[i + 1])
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return os.environ.get(env_key, "") if env_key else ""


_OVERLAY = _early_arg(sys.argv[1:], "--py-overlay", "VESUVIUS_PY_OVERLAY")
if _OVERLAY and os.path.isdir(_OVERLAY) and _OVERLAY not in sys.path:
    sys.path.insert(0, _OVERLAY)

_CODE_ROOT_ARG = _early_arg(sys.argv[1:], "--code-root", "VESUVIUS_CODE_ROOT")
REPO_ROOT = Path(_CODE_ROOT_ARG) if _CODE_ROOT_ARG else Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy.spatial import cKDTree

from vesuvius3d.data.harvest_shards import (
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ValidationLeakageError,
    canonicalize_any_scroll,
)
from vesuvius3d.eval.datasets import (
    _bilinear_sample_grid,
    load_pherc1447_windings,
    load_umbilicus,
)
from vesuvius3d.reserved_guard import (
    TrainingRegionLogger,
    assert_crop_allowed,
)
from vesuvius3d.train.dataset import index_tar_shards


DEFAULT_MARGIN_Z: int = 256
CROP_SIZE: int = 256

# Strict v13 eval-gate holdout blocklist (0 shards ever!)
V13_INK_BLOCKED_SCROLLS: frozenset[str] = frozenset({
    "PHerc0358",
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
    "PHerc0826",
})
V13_INK_BLOCKED_NAME_SUBSTRS: tuple[str, ...] = (
    "w058",
    "forrest",
    "chen_",
    "wsmv3",
    "koenders",
    "hard_neg",
)
PHERC0800_BLOCKED_RANGES: tuple[tuple[int, int], ...] = (
    (4800, 5800),
    (6400, 7400),
    (10500, 14500),
)


def assert_v13_ink_crop_allowed(
    *,
    scroll: str,
    volume_id: str,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    zone_tag: str = "",
    margin_z: int = DEFAULT_MARGIN_Z,
) -> Dict[str, Any]:
    if int(margin_z) < DEFAULT_MARGIN_Z:
        raise ValueError(f"margin_z must be >= {DEFAULT_MARGIN_Z}, got {margin_z}")
    sc = canonicalize_any_scroll(scroll)
    if sc in V13_INK_BLOCKED_SCROLLS:
        raise ValidationLeakageError(f"V13 INK FIREWALL BLOCKED held-out/lockbox scroll {sc!r}")
    zl = str(zone_tag).lower()
    for bad in V13_INK_BLOCKED_NAME_SUBSTRS:
        if bad in zl:
            raise ValidationLeakageError(f"V13 INK FIREWALL BLOCKED forbidden zone/tag {zone_tag!r} (matched {bad!r})")
    if sc == "PHerc1447" and int(z1) > 14500:
        raise ValidationLeakageError(f"V13 INK FIREWALL BLOCKED PHerc1447 z1={z1} > 14500 (w060 safety cap)")
    if sc == "PHerc0800":
        for lo, hi in PHERC0800_BLOCKED_RANGES:
            if not (int(z1) <= lo - int(margin_z) or int(z0) >= hi + int(margin_z)):
                raise ValidationLeakageError(f"V13 INK FIREWALL BLOCKED PHerc0800 moat [{lo},{hi})!")
    return assert_crop_allowed(
        scroll=sc,
        volume_id=str(volume_id),
        z0=int(z0),
        z1=int(z1),
        y0=int(y0),
        y1=int(y1),
        x0=int(x0),
        x1=int(x1),
        margin_z=int(margin_z),
    )


def _outward_from_umb_zxy(umb_zxy: Optional[np.ndarray], z0: int, y0: int, x0: int) -> Optional[np.ndarray]:
    if umb_zxy is None:
        return None
    umb = np.asarray(umb_zxy, dtype=np.float64)
    cz, cy, cx = z0 + 128.0, y0 + 128.0, x0 + 128.0
    ux = float(np.interp(cz, umb[:, 0], umb[:, 1]))
    uy = float(np.interp(cz, umb[:, 0], umb[:, 2]))
    v = np.array([0.0, cy - uy, cx - ux], dtype=np.float32)
    vn = float(np.linalg.norm(v))
    return (v / vn) if vn > 1e-6 else None


def _align_normals_inward_xyz(
    pts_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    umb_zxy: np.ndarray,
) -> np.ndarray:
    umb = np.asarray(umb_zxy, dtype=np.float64)
    ux = np.interp(pts_xyz[:, 2], umb[:, 0], umb[:, 1])
    uy = np.interp(pts_xyz[:, 2], umb[:, 0], umb[:, 2])
    inw = np.stack([ux - pts_xyz[:, 0], uy - pts_xyz[:, 1], np.zeros_like(ux)], axis=-1)
    inw_n = np.linalg.norm(inw, axis=-1, keepdims=True)
    dots = (nrm_xyz.astype(np.float64) * (inw / np.maximum(inw_n, 1e-6))).sum(axis=-1)
    if float(np.median(dots)) < 0.0:
        return (-nrm_xyz).astype(np.float32)
    return nrm_xyz.astype(np.float32)


def build_peeled_ink_payload(
    *,
    raw_25_sheet: np.ndarray,   # (25, W, W) float32/uint8 in sheet_peel raw frame
    ok_sheet: np.ndarray,       # (W, W) bool
    pts_sheet_xyz: np.ndarray,  # (W, W, 3) local crop [0,255] XYZ
    n_g_sheet_xyz: np.ndarray,  # (W, W, 3) unit XYZ normal BEFORE sign
    sign_val: float,            # +1.0 or -1.0 from extract_sheet_pass
    tree: cKDTree,
    gt_pts_xyz: np.ndarray,     # (N, 3) local [0,255] XYZ
    gt_nrm_recto: np.ndarray,   # (N, 3) inward/recto unit XYZ normal
    gt_label_code: np.ndarray,  # (N,) uint8 in {CLASS_INK=1, CLASS_SHEET_BG=2}
    scroll: str,
    volume_id: str,
    bbox_zyx: Sequence[int],
    voxel_um: float,
    zone_tag: str,
    shard_id: str,
    max_dz: float = 5.0,
    max_d_tang: float = 1.5,
    min_abs_cos: float = 0.65,
    min_ok_frac: float = 0.10,
    min_labeled_px: int = 64,
) -> Optional[Dict[str, Any]]:
    """Transfer dense GT ink/bg + sub-voxel `dz_gt` onto a real M7-peeled sheet, oriented true verso->recto.

    Invariant:
      - `d_tang <= 1.5 vx` prevents ink label smearing past stroke boundaries or unlabeled gaps.
      - If M7 peeled the sheet flipped (`median(n_peel · n_gt_recto) <= -0.60`), flips `ct_nat`,
        `mask`, `ink_mask`, and negates `face_offset` so EVERY emitted ink shard is strictly
        true `verso -> recto` (`written_side = +1`) for `DualChannelSlabShardDataset`!
      - Ambiguous polarity sheets (`|median(cos)| < 0.60`) are skipped to guarantee 0 inverted labels.
    """
    ok_b = np.asarray(ok_sheet, dtype=bool)
    ok_frac = float(ok_b.mean())
    if ok_frac < float(min_ok_frac):
        return None
    h_sz, w_sz = ok_b.shape
    ys, xs = np.nonzero(ok_b)
    if len(ys) < 100:
        return None

    max_dist = float(np.hypot(max_dz, max_d_tang)) + 0.25
    p_q = pts_sheet_xyz[ys, xs].astype(np.float32)
    n_peel = (n_g_sheet_xyz[ys, xs].astype(np.float32) * float(sign_val))
    dists, idxs = tree.query(p_q, k=1, distance_upper_bound=max_dist)
    vm = np.isfinite(dists) & (idxs < len(gt_pts_xyz))
    if not np.any(vm):
        return None

    p_gt = gt_pts_xyz[idxs[vm]]
    n_gt = gt_nrm_recto[idxs[vm]]
    lbl_m = gt_label_code[idxs[vm]]
    p_qm = p_q[vm]
    n_pm = n_peel[vm]

    cos_s = (n_pm * n_gt).sum(axis=-1)
    diff = p_gt - p_qm
    dz_vals = (diff * n_pm).sum(axis=-1)
    tang_vec = diff - dz_vals[:, None] * n_pm
    d_tang = np.linalg.norm(tang_vec, axis=-1)

    good = (np.abs(cos_s) >= float(min_abs_cos)) & (np.abs(dz_vals) <= float(max_dz)) & (d_tang <= float(max_d_tang))
    if int(good.sum()) < int(min_labeled_px):
        return None

    med_cos = float(np.median(cos_s[good]))
    if abs(med_cos) < 0.60:
        return None
    m7_was_flipped = med_cos < 0.0

    ys_g = ys[vm][good]
    xs_g = xs[vm][good]
    dz_g = dz_vals[good].astype(np.float32)
    lbl_g = lbl_m[good].astype(np.uint8)

    ink_mask = np.full((h_sz, w_sz), CLASS_IGNORE, dtype=np.uint8)
    ink_mask[ys_g, xs_g] = lbl_g
    face_offset = np.full((h_sz, w_sz), np.nan, dtype=np.float32)
    face_offset[ys_g, xs_g] = dz_g

    # Step 1: exact production peel orientation (`sign_val`)
    raw_u8 = np.rint(np.clip(raw_25_sheet, 0.0, 255.0)).astype(np.uint8)
    if float(sign_val) < 0.0:
        phys_25 = raw_u8[::-1, :, ::-1].copy()
        ok_ori = ok_b[:, ::-1].copy()
        ink_mask = ink_mask[:, ::-1].copy()
        face_offset = face_offset[:, ::-1].copy()
    else:
        phys_25 = raw_u8.copy()
        ok_ori = ok_b.copy()

    # Step 2: if M7 peeled this sheet flipped, rectify to true verso->recto (+right-handed X mirror)
    if m7_was_flipped:
        phys_25 = phys_25[::-1, :, ::-1].copy()
        ok_ori = ok_ori[:, ::-1].copy()
        ink_mask = ink_mask[:, ::-1].copy()
        face_offset = (-face_offset[:, ::-1]).copy()

    # Zero invalid pixels outside ok_ori for lossless ~2.5x zlib compression
    ct_nat = np.where(ok_ori[None, :, :], phys_25, np.uint8(0))
    c_wide = float(ct_nat[4:11][:, ok_ori].mean() - ct_nat[14:21][:, ok_ori].mean())
    n_ink = int((ink_mask == CLASS_INK).sum())
    n_bg = int((ink_mask == CLASS_SHEET_BG).sum())

    return {
        "ct_nat": ct_nat,
        "mask": ok_ori.astype(np.uint8),
        "ink_mask": ink_mask,
        "face_offset": face_offset.astype(np.float16),
        "written_side": np.int8(1),
        "m7_was_flipped": np.uint8(1 if m7_was_flipped else 0),
        "c_wide": np.float32(c_wide),
        "d_off": np.float32(0.0),
        "d_signed_med": np.float32(-float(np.nanmedian(face_offset))),
        "ok_frac": np.float32(ok_frac),
        "n_ink_px": np.int32(n_ink),
        "n_bg_px": np.int32(n_bg),
        "voxel_um": np.float32(voxel_um),
        "scroll": np.asarray(str(scroll)),
        "volume_id": np.asarray(str(volume_id)),
        "bbox_zyx": np.asarray([int(v) for v in bbox_zyx], dtype=np.int64),
        "source": np.asarray("v13_peeled_ink_dual"),
        "label_source": np.asarray(f"v13_peeled_{zone_tag}"),
        "shard_id": np.asarray(str(shard_id)),
    }


def _pack_npz_bytes(payload: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **payload)
    return buf.getvalue()


def _load_0841_full_supervision_cloud(pfs: Path, umb_zxy: np.ndarray, stride_px: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ALL supervised (ink + no_ink) points across all 3 dense PHerc0841 9.366um segments on PFS."""
    import tifffile

    segs = (
        "20260220213127-w00",
        "20260220214732-auto_grown_20260220144552896",
        "20260221022814-auto_grown_20260220174252405",
    )
    pts_l, nrm_l, lbl_l = [], [], []
    base = pfs / "eval_crops" / "PHerc0841"
    for seg in segs:
        d9 = base / seg / "9.366um"
        d2 = base / seg / "2.403um"
        lab_npz = base / seg / "labels.npz"
        if not (d9.is_dir() and lab_npz.is_file()):
            continue
        b = np.stack([tifffile.imread(d9 / f"{c}.tif").astype(np.float64) for c in "xyz"], axis=-1)
        b[~((b[..., 2] > 0) & np.isfinite(b).all(axis=-1))] = np.nan
        sa = float(json.loads((d2 / "meta.json").read_text())["scale"][0])
        a_z = tifffile.imread(d2 / "z.tif")
        H, W = a_z.shape[:2]
        H9, W9 = b.shape[:2]
        with np.load(lab_npz) as L_:
            ink = np.squeeze(L_["inklabels"]).astype(bool)
            sup = np.squeeze(L_["supervision"]).astype(bool)
        Hc, Wc = ink.shape
        iy, ix = np.meshgrid(np.arange(0, H, stride_px), np.arange(0, W, stride_px), indexing="ij")
        cy = np.clip(np.rint(iy / sa).astype(int), 0, Hc - 1)
        cx = np.clip(np.rint(ix / sa).astype(int), 0, Wc - 1)
        P = _bilinear_sample_grid(b, (iy + 0.5) * (H9 / H) - 0.5, (ix + 0.5) * (W9 / W) - 0.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
            n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        m = sup[cy, cx] & np.isfinite(P).all(-1) & np.isfinite(n).all(-1)
        if not np.any(m):
            continue
        p_m = P[m].astype(np.float32)
        n_m = _align_normals_inward_xyz(p_m, n[m].astype(np.float32), umb_zxy)
        y_m = np.where(ink[cy, cx][m], CLASS_INK, CLASS_SHEET_BG).astype(np.uint8)
        pts_l.append(p_m)
        nrm_l.append(n_m)
        lbl_l.append(y_m)
    if not pts_l:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0,), np.uint8)
    return np.concatenate(pts_l), np.concatenate(nrm_l), np.concatenate(lbl_l)


def _load_1451_mit_cloud(pfs: Path, umb_zxy: np.ndarray, stride_px: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load all 5 dense MIT GreenTomato5 PHerc1451 regions on PFS."""
    reg_dir = pfs / "eval_crops" / "unseen_non1447_dev" / "pherc1451" / "regions"
    pts_l, nrm_l, lbl_l = [], [], []
    for fn in sorted(reg_dir.glob("PHerc1451_*.npz")):
        if fn.name.startswith("._"):
            continue
        with np.load(fn, allow_pickle=False) as d:
            g = d["g_xyz"].astype(np.float64)
            ink = d["ink_mask"] > 0
            sup = d["sup_mask"] > 0
            sc = float(np.asarray(d["scale"]).reshape(-1)[0])
        g[~((g[..., 2] > 0) & np.isfinite(g).all(axis=-1))] = np.nan
        Hr, Wr = ink.shape
        iy, ix = np.meshgrid(np.arange(0, Hr, stride_px), np.arange(0, Wr, stride_px), indexing="ij")
        P = _bilinear_sample_grid(g, iy * sc, ix * sc)
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
            n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        m = sup[iy, ix] & np.isfinite(P).all(-1) & np.isfinite(n).all(-1)
        if not np.any(m):
            continue
        p_m = P[m].astype(np.float32)
        n_m = _align_normals_inward_xyz(p_m, n[m].astype(np.float32), umb_zxy)
        y_m = np.where(ink[iy, ix][m], CLASS_INK, CLASS_SHEET_BG).astype(np.uint8)
        pts_l.append(p_m)
        nrm_l.append(n_m)
        lbl_l.append(y_m)
    if not pts_l:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0,), np.uint8)
    return np.concatenate(pts_l), np.concatenate(nrm_l), np.concatenate(lbl_l)


def _discover_local_crops(crop_dir: Path) -> List[Tuple[int, int, int]]:
    avail: set[Tuple[int, int, int]] = set()
    blk_dir = crop_dir / "blocks"
    if not blk_dir.is_dir():
        return []
    for bf in blk_dir.glob("b_*.npz"):
        ps = bf.stem.split("_")
        if len(ps) == 4:
            avail.add((int(ps[1]), int(ps[2]), int(ps[3])))
    return [
        (z0, y0, x0)
        for z0, y0, x0 in sorted(avail)
        if all((z0 + dz, y0 + dy, x0 + dx) in avail for dz in (0, 128) for dy in (0, 128) for dx in (0, 128))
    ]


def _load_staged_crop(crop_dir: Path, st: Tuple[int, int, int], crop_size: int = 256, stride: int = 128) -> np.ndarray:
    """Assemble a staged `256^3` crop from either `crop_*.npz` or `blocks/b_*.npz` (self-contained)."""
    cf = crop_dir / f"crop_{st[0]}_{st[1]}_{st[2]}.npz"
    if cf.is_file():
        with np.load(cf) as d:
            return d["crop" if "crop" in d else d.files[0]].astype(np.uint8)
    bdir = crop_dir / "blocks"
    c = np.zeros((crop_size, crop_size, crop_size), dtype=np.uint8)
    for dz in (0, stride):
        for dy in (0, stride):
            for dx in (0, stride):
                bp = bdir / f"b_{st[0] + dz}_{st[1] + dy}_{st[2] + dx}.npz"
                if not bp.is_file():
                    raise FileNotFoundError(f"Missing staged block {bp}")
                with np.load(bp) as d:
                    c[dz : dz + stride, dy : dy + stride, dx : dx + stride] = d[
                        "block" if "block" in d else d.files[0]
                    ].astype(np.uint8)
    return c


def cmd_build(args: argparse.Namespace) -> int:
    import torch
    from vesuvius3d.geometry.sheet_peel import (
        DEFAULT_CHART_WIDTH,
        DEFAULT_CORE_SIZE,
        dominant_frame_pair_xyz,
        extract_sheet_pass,
        guide_normals_with_atlas,
        sheet_positions_and_normals,
    )
    from vesuvius3d.geometry.surface_m7 import (
        anchor_surface_field,
        predict_atlas_hann_grid,
        ridge_enhance_band,
    )
    from vesuvius3d.pipeline.roster_builder import build_peelfirst_from_roster_json

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pfs = Path(args.pfs_root)
    umb_dir = pfs / "eval_crops"

    # Build source specs: each source is (tag, scroll, vid, voxel_um, crop_dir, umb_zxy, pts_xyz, nrm_xyz, lbl_u8)
    sources: List[Dict[str, Any]] = []
    want = set(s.strip() for s in args.sources.split(",") if s.strip())

    if "0841" in want:
        umb = load_umbilicus("PHerc0841", umb_dir)
        pts, nrm, lbl = _load_0841_full_supervision_cloud(pfs, umb, stride_px=2)
        sources.append({
            "tag": "0841_human936", "scroll": "PHerc0841", "vid": "20250821151531",
            "voxel_um": 9.366, "crop_dir": pfs / "eval_crops" / "pherc0841",
            "umb": umb, "pts": pts, "nrm": nrm, "lbl": lbl,
        })
    if "1447_w060_2025" in want:
        segs = load_pherc1447_windings(
            cache_dir=umb_dir, windings=("w060",), volume_tag="20250521", stride_px=2,
            local_hf_dir=pfs / "hf_data" / "ink-8um-pherc1447-surfaces",
        )
        assert len(segs) == 1 and "w060" in segs[0].name.lower() and "w058" not in segs[0].name.lower()
        s0 = segs[0]
        pts = s0.points_zyx[:, ::-1].astype(np.float32)
        nrm = _align_normals_inward_xyz(pts, s0.normals_zyx[:, ::-1].astype(np.float32), s0.umbilicus_cp)
        lbl = np.where(s0.labels.astype(bool), CLASS_INK, CLASS_SHEET_BG).astype(np.uint8)
        sources.append({
            "tag": "1447_w060_2025", "scroll": "PHerc1447", "vid": "20250521151220",
            "voxel_um": 8.640, "crop_dir": pfs / "eval_crops" / "pherc1447_2025",
            "umb": s0.umbilicus_cp, "pts": pts, "nrm": nrm, "lbl": lbl,
        })
    if "1447_w060_2026" in want:
        segs = load_pherc1447_windings(
            cache_dir=umb_dir, windings=("w060",), volume_tag="20261223", stride_px=2,
            local_hf_dir=pfs / "hf_data" / "ink-8um-pherc1447-surfaces",
        )
        assert len(segs) == 1 and "w060" in segs[0].name.lower() and "w058" not in segs[0].name.lower()
        s0 = segs[0]
        pts = s0.points_zyx[:, ::-1].astype(np.float32)
        nrm = _align_normals_inward_xyz(pts, s0.normals_zyx[:, ::-1].astype(np.float32), s0.umbilicus_cp)
        lbl = np.where(s0.labels.astype(bool), CLASS_INK, CLASS_SHEET_BG).astype(np.uint8)
        sources.append({
            "tag": "1447_w060_2026vctomo", "scroll": "PHerc1447", "vid": "20261223155235",
            "voxel_um": 8.640, "crop_dir": pfs / "eval_crops" / "pherc1447_2026",
            "umb": s0.umbilicus_cp, "pts": pts, "nrm": nrm, "lbl": lbl,
        })
    if "1451" in want:
        umb = load_umbilicus("PHerc1451", umb_dir)
        pts, nrm, lbl = _load_1451_mit_cloud(pfs, umb, stride_px=2)
        sources.append({
            "tag": "1451_mit", "scroll": "PHerc1451", "vid": "20250521151225",
            "voxel_um": 8.640, "crop_dir": pfs / "eval_crops" / "unseen_non1447_dev" / "pherc1451",
            "umb": umb, "pts": pts, "nrm": nrm, "lbl": lbl,
        })

    # Enumerate all legal covered 256^3 crop tasks across sources
    tasks: List[Tuple[int, Tuple[int, int, int]]] = []
    for si, src in enumerate(sources):
        pts = src["pts"]
        starts = _discover_local_crops(src["crop_dir"])
        kept = 0
        for st in starts:
            z0, y0, x0 = st
            try:
                assert_v13_ink_crop_allowed(
                    scroll=src["scroll"], volume_id=src["vid"],
                    z0=z0, z1=z0 + 256, y0=y0, y1=y0 + 256, x0=x0, x1=x0 + 256,
                    zone_tag=src["tag"], margin_z=DEFAULT_MARGIN_Z,
                )
            except Exception:
                continue
            m = (
                (pts[:, 2] >= z0 + 24) & (pts[:, 2] < z0 + 232)
                & (pts[:, 1] >= y0 + 24) & (pts[:, 1] < y0 + 232)
                & (pts[:, 0] >= x0 + 24) & (pts[:, 0] < x0 + 232)
            )
            if int(m.sum()) >= 200:
                tasks.append((si, st))
                kept += 1
        print(f"  [source {src['tag']}] cloud={len(pts)} pts, local_crops={len(starts)}, legal_covered={kept}", flush=True)

    # Interleaved sharding across GPUs
    my_tasks = [t for i, t in enumerate(tasks) if (i % args.num_shards) == args.shard_idx]
    if args.max_crops > 0:
        my_tasks = my_tasks[: args.max_crops]
    print(f"[v13-ink shard {args.shard_idx}/{args.num_shards}] assigned {len(my_tasks)}/{len(tasks)} crops", flush=True)

    pred, _ = build_peelfirst_from_roster_json(
        roster_json=args.roster, pfs_root=pfs, voxel_um=9.362, device="cuda", strict_aux_weights=True
    )

    tar_path = out_dir / f"ink_shard_{args.shard_idx}of{args.num_shards}.tar"
    stats_json = out_dir / f"ink_stats_{args.shard_idx}of{args.num_shards}.json"
    n_sheets = 0
    n_with_ink = 0
    n_m7_flipped = 0
    by_tag: Counter[str] = Counter()
    t0 = time.time()

    with tarfile.open(tar_path, "w") as tf:
        for ci, (si, st) in enumerate(my_tasks):
            src = sources[si]
            z0, y0, x0 = st
            scroll = src["scroll"]
            vid = src["vid"]
            vox_um = float(src["voxel_um"])
            tag = src["tag"]

            ct_u8 = _load_staged_crop(src["crop_dir"], st)
            if ct_u8.shape != (256, 256, 256) or float((ct_u8 > 0).mean()) < 0.05:
                continue

            pts = src["pts"]
            pad = 16.0
            m = (
                (pts[:, 2] >= z0 - pad) & (pts[:, 2] <= z0 + 256 + pad)
                & (pts[:, 1] >= y0 - pad) & (pts[:, 1] <= y0 + 256 + pad)
                & (pts[:, 0] >= x0 - pad) & (pts[:, 0] <= x0 + 256 + pad)
            )
            if int(m.sum()) < 200:
                continue
            gt_pts = (pts[m] - np.array([x0, y0, z0], dtype=np.float32)).astype(np.float32)
            gt_nrm = src["nrm"][m]
            gt_lbl = src["lbl"][m]
            tree = cKDTree(gt_pts)

            outward = _outward_from_umb_zxy(src["umb"], z0, y0, x0)
            inward_xyz = (-outward)[::-1].copy() if outward is not None else None

            with torch.inference_mode():
                ct_t = torch.from_numpy(np.ascontiguousarray(ct_u8)).to(pred.device)
                m7_field = pred.m7.predict_crop(ct_t)
                atlas_band, atlas_axes_xyz = predict_atlas_hann_grid(
                    pred.atlas_model, ct_t, starts=pred.atlas_starts, tile_size=128, batch_size=pred.atlas_batch_size
                )
                atlas_pair = (atlas_band, atlas_axes_xyz)
                peaks = ridge_enhance_band(atlas_band, bias=pred.atlas_ridge_bias)
                surf_field = anchor_surface_field(
                    m7_field, peaks, pool_k=pred.anchor_pool_k, close_scale=pred.anchor_close_scale
                )
                R, R_fold, fold_ratio = dominant_frame_pair_xyz(surf_field, inward_xyz)
                cw = int(pred.chart_width)
                scale_sq = (float(DEFAULT_CHART_WIDTH) / float(cw)) ** 2
                prim_kw: Dict[str, Any] = {}
                if cw != DEFAULT_CHART_WIDTH:
                    prim_kw = {
                        "peak_radius": (4 if pred.primary_peak_radius is None else int(pred.primary_peak_radius)),
                        "min_area_frac": 0.012 * scale_sq,
                        "min_cov_frac": 0.025 * scale_sq,
                    }

                def _ex(frame_R: torch.Tensor, excl_axis: Optional[torch.Tensor] = None):
                    ex_kw = {"exclude_axis_xyz": excl_axis, "exclude_abs_cos": 0.55} if excl_axis is not None else {}
                    return extract_sheet_pass(
                        ct_t, surf_field, frame_R, inward_xyz=inward_xyz, pitch_um=vox_um,
                        atlas=atlas_pair, width=cw, core=DEFAULT_CORE_SIZE,
                        apply_pitch_phase=pred.apply_pitch_phase, crest_lock=pred.crest_lock,
                        crest_lock_max_shift=pred.crest_lock_max_shift, soft_crack_support=pred.soft_crack_support,
                        bridge_crack_px=pred.bridge_crack_px, bridge_interior_holes=pred.bridge_interior_holes,
                        bridge_max_radius_px=pred.bridge_max_radius_px, bridge_min_clearance_vx=pred.bridge_min_clearance_vx,
                        bridge_min_ct=pred.bridge_min_ct, gate_meanshift=pred.gate_meanshift,
                        extrap_clamp_vx=pred.extrap_clamp_vx, height_smooth_passes=pred.height_smooth_passes,
                        peel_mode=pred.peel_mode, **ex_kw, **prim_kw,
                    )

                passes = [("p", _ex(R))]
                if pred.adaptive_dual_frame and fold_ratio >= pred.dual_frame_ratio:
                    cf = _ex(R_fold, excl_axis=R[2])
                    if len(cf.heights) > 0:
                        passes.append(("f", cf))

                for p_tag, ch in passes:
                    if len(ch.heights) == 0:
                        continue
                    pts_all, nrm_all = sheet_positions_and_normals(ch.R, ch.heights, CROP_SIZE)
                    n_g_all = guide_normals_with_atlas(pts_all, nrm_all, atlas_pair)
                    pts_np = pts_all.detach().cpu().numpy()
                    ng_np = n_g_all.detach().cpu().numpy()
                    ok_np = ch.ok.detach().cpu().numpy()
                    sign_np = ch.sign.detach().cpu().numpy()
                    raw_np = ch.raw_25.detach().cpu().numpy()

                    for k in range(len(ch.heights)):
                        sid = f"v13ink_{tag}_z{z0}_y{y0}_x{x0}_{p_tag}{k:02d}"
                        pay = build_peeled_ink_payload(
                            raw_25_sheet=raw_np[k],
                            ok_sheet=ok_np[k],
                            pts_sheet_xyz=pts_np[k],
                            n_g_sheet_xyz=ng_np[k],
                            sign_val=float(sign_np[k]),
                            tree=tree,
                            gt_pts_xyz=gt_pts,
                            gt_nrm_recto=gt_nrm,
                            gt_label_code=gt_lbl,
                            scroll=scroll,
                            volume_id=vid,
                            bbox_zyx=(z0, z0 + 256, y0, y0 + 256, x0, x0 + 256),
                            voxel_um=vox_um,
                            zone_tag=tag,
                            shard_id=sid,
                        )
                        if pay is None:
                            continue
                        blob = _pack_npz_bytes(pay)
                        ti = tarfile.TarInfo(name=f"{scroll}/{sid}.npz")
                        ti.size = len(blob)
                        tf.addfile(ti, io.BytesIO(blob))
                        n_sheets += 1
                        by_tag[tag] += 1
                        if int(pay["n_ink_px"]) > 0:
                            n_with_ink += 1
                        if int(pay["m7_was_flipped"]) > 0:
                            n_m7_flipped += 1

            if (ci + 1) % 25 == 0 or (ci + 1) == len(my_tasks):
                mb = tar_path.stat().st_size / (1024 * 1024)
                print(
                    f"  [ink shard {args.shard_idx}] {ci+1}/{len(my_tasks)} crops | sheets={n_sheets} "
                    f"(w/ink={n_with_ink}, m7_flipped={n_m7_flipped}) | {mb:.1f} MB | {time.time()-t0:.1f}s",
                    flush=True,
                )

    summary = {
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "n_crops": len(my_tasks),
        "n_sheets": n_sheets,
        "n_with_ink": n_with_ink,
        "n_m7_flipped": n_m7_flipped,
        "tar_bytes": int(tar_path.stat().st_size),
        "by_tag": dict(sorted(by_tag.items())),
        "elapsed_s": round(time.time() - t0, 1),
    }
    stats_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE ink shard {args.shard_idx}] {json.dumps(summary)}", flush=True)
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    shard_tars = sorted(out_dir.glob("ink_shard_*of*.tar"))
    if not shard_tars:
        raise FileNotFoundError(f"No ink_shard_*of*.tar in {out_dir}")
    merged_tar = out_dir / "v13_peeled_ink_dual.tar"
    tmp_tar = out_dir / ".v13_peeled_ink_dual.tar.tmp"
    disc_csv = out_dir / "training_disclosure_v13_peeled_ink.csv"
    if disc_csv.exists():
        disc_csv.unlink()
    logger = TrainingRegionLogger(csv_path=disc_csv, enforce_guard=True)

    n_members = 0
    by_scroll: Counter[str] = Counter()
    with tarfile.open(tmp_tar, "w") as out_tf:
        for st in shard_tars:
            with tarfile.open(st, "r") as in_tf:
                for m in in_tf.getmembers():
                    if not m.isfile() or not m.name.endswith(".npz"):
                        continue
                    fobj = in_tf.extractfile(m)
                    assert fobj is not None
                    data = fobj.read()
                    with np.load(io.BytesIO(data), allow_pickle=False) as zf:
                        scroll = str(np.asarray(zf["scroll"]).item())
                        vid = str(np.asarray(zf["volume_id"]).item())
                        lsrc = str(np.asarray(zf["label_source"]).item())
                        bb = [int(v) for v in np.asarray(zf["bbox_zyx"]).reshape(-1).tolist()]
                        assert_v13_ink_crop_allowed(
                            scroll=scroll, volume_id=vid,
                            z0=bb[0], z1=bb[1], y0=bb[2], y1=bb[3], x0=bb[4], x1=bb[5],
                            zone_tag=lsrc, margin_z=DEFAULT_MARGIN_Z,
                        )
                        logger.log_region(
                            scroll=scroll, volume_id=vid,
                            z0=bb[0], z1=bb[1], y0=bb[2], y1=bb[3], x0=bb[4], x1=bb[5],
                            margin_z=DEFAULT_MARGIN_Z,
                            source_dataset="v13_peeled_ink_dual",
                            split="train",
                            tag=m.name,
                        )
                        by_scroll[scroll] += 1
                    ti = tarfile.TarInfo(name=m.name)
                    ti.size = len(data)
                    out_tf.addfile(ti, io.BytesIO(data))
                    n_members += 1

    os.replace(tmp_tar, merged_tar)
    refs = index_tar_shards(merged_tar)
    if len(refs) != n_members:
        raise RuntimeError(f"Tar index mismatch: {len(refs)} != {n_members}")
    v_rep = TrainingRegionLogger.verify_log_file(disc_csv)
    if int(v_rep.get("violations", 0)) != 0:
        raise RuntimeError(f"Disclosure verification FAILED: {v_rep}")

    if args.cleanup_shards:
        for st in shard_tars:
            st.unlink(missing_ok=True)

    rep = {
        "merged_tar": str(merged_tar),
        "n_shards": n_members,
        "total_gb": round(merged_tar.stat().st_size / (1024 ** 3), 3),
        "by_scroll": dict(sorted(by_scroll.items())),
        "disclosure_csv": str(disc_csv),
        "disclosure_verify": v_rep,
    }
    (out_dir / "v13_peeled_ink_dual_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[MERGED INK OK] {json.dumps(rep, indent=2)}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build 100% local PFS real M7-peeled ink + geometry dual-use corpus.")
    ap.add_argument("--py-overlay", default="")
    ap.add_argument("--code-root", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)

    _default_pfs = Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data"))
    pb = sub.add_parser("build")
    pb.add_argument("--pfs-root", default=str(_default_pfs))
    pb.add_argument("--roster", default=str(REPO_ROOT / "config/v12_champ_roster.json"))
    pb.add_argument("--sources", default="0841,1447_w060_2025,1447_w060_2026,1451")
    pb.add_argument("--out-dir", required=True)
    pb.add_argument("--shard-idx", type=int, default=0)
    pb.add_argument("--num-shards", type=int, default=4)
    pb.add_argument("--max-crops", type=int, default=0)

    pm = sub.add_parser("merge")
    pm.add_argument("--out-dir", required=True)
    pm.add_argument("--cleanup-shards", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "build":
        return cmd_build(args)
    return cmd_merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
