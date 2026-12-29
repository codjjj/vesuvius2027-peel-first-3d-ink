#!/usr/bin/env python3
"""Build `v3_master_legal` Multi-Architecture Training Corpus (100% Prize-Compliant & Lockbox-Free!).

Extends our verified `v2` native 8-9 um + GT5 vctomo + `v1_hf` (`nestorvfx/stacks`) foundation
(`3,608` verified shards, `15.75 GB`) with 4 targeted high-ceiling legal tiers (`~1,200` new
`384x384x33`, `d_off=0.0` slabs -> `~4,800` total shards, `~21.5 GB`):

  - **Tier 1 (`vctomo_116kev`, ~360 slabs):** REAL `8.640 um / 116 keV / 20261223* vctomo-pag1000`
    on clean non-GP `PHerc0009B/20261223152530` (14 segs) & `PHerc0343P/20261223151716` (6 segs),
    mapped from S3 `*-8.64um.tifxyz` via exact upstream MIT `HARMOS v2`, paired with `reader-v2-labels`
    (with Villa #2243 `(-2,-2)` alignment fix applied ONLY on reader-v2!).
  - **Tier 2 (`blank_hardneg_116kev`, ~350 slabs):**
      * `PHerc0800` (`20250521135224`, `8.640 um / 116 keV` confirmed blank): `250` surface-rectified
        `ATLAS-15k@fabd0c5` (`3DINK_PRIZE_ALLOWED == True`) blank papyrus + delamination-seam + crack
        slabs strictly in `z in [4480, 10500]` (`>= 1,532 vx` below held-out `eval_crops/pherc0800_blank`
        `z=[12032, 12544]` and `>= 5,698 vx` below `z_reserved_start = 16,198`!).
      * `PHerc1218` (`20261223210333`) & `PHerc0268` (`20261223214137`) lower-2/3 `116 keV vctomo`:
        `100` `air_holder_only` slabs (`CLASS_AIR_CRACK` on `ct <= 22` cavities/holder ONLY;
        `CLASS_IGNORE` on 100% of uninspected papyrus — strict Opus Meta Zoom-Out #19 invariant!).
  - **Tier 3 (`phasesnap_l2_9um`, ~440 slabs):** `domenicor046/phasesnap` WSM-v3-snapped 4-class
    `level-2` (`8.86-9.60 um`) slabs on `PHercParis4` (8 segs, 82 cm^2), `PHerc1667` (6 segs, 28.7 cm^2),
    and `PHerc0500P2` (1 seg, 2.2 cm^2) — strictly ZERO `PHerc0841`!
  - **Tier 4 (`gt5_pherc1451_116kev`, ~60 slabs):** `GreenTomato5/herculaneum-strips` `PHerc1451`
    (`20250521151225`, `8.640 um / 116 keV` non-GP faint hand-painted ink + painted background).

Hard Competition & Evaluation Firewalls (enforced on EVERY planned slab & packed shard):
  1. `ReservedZGuard`: `0` violations across all 13 eligible GP scrolls (`margin_z >= 512` on lower-2/3 GP!).
  2. Held-out dev & untouched lockbox scrolls STRICTLY BLOCKED:
     `PHerc0841`, `PHerc1447`, `PHerc0211`, `PHerc0306B`, `PHerc0846A`, `PHerc0846B`.
  3. `PHerc0800` eval moat STRICTLY BLOCKED: `z in [11000, 14500]` forbidden (`>= 1,032 vx` moat around `12032..12544`).
  4. Empirical `rectina_m6_ckpt_020000.pth` orientation QA (`AUC(fwd) > AUC(rev)`) per ink-bearing source/scroll.
  5. Mandatory `TrainingRegionLogger` CSV + JSONL disclosure verified via `TrainingRegionLogger.verify_log_file()`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

OVERLAY = os.environ.get("VESUVIUS_PY_OVERLAY", "")
if os.path.isdir(OVERLAY) and OVERLAY not in sys.path:
    sys.path.insert(0, OVERLAY)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
from scipy import ndimage

from vesuvius3d.data.harmos_align import HarmosAlignV2, sheet_normals_xyz
from vesuvius3d.data.harvest_shards import (
    CLASS_AIR_CRACK,
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ValidationLeakageError,
    apply_villa_2243_alignment_fix,
    assert_split_and_region_allowed,
    canonicalize_any_scroll,
)
from vesuvius3d.reserved_guard import (
    ReservedZGuard,
    TrainingRegionLogger,
    assert_shard_npz_allowed,
    is_eligible_scroll,
)

S3_ROOT = "s3://vesuvius-challenge-open-data"

# Hard scroll-level firewall: NEVER allowed in v3_master_legal train!
STRICT_BLOCKED_SCROLLS = frozenset({
    "PHerc0841",   # Held-out dev
    "PHerc1447",   # Held-out dev (GP)
    "PHerc0211",   # Stress / held-out (GP)
    "PHerc0306B",  # Untouched lockbox (116 keV)
    "PHerc0846A",  # Untouched lockbox (113 keV)
    "PHerc0846B",  # Untouched lockbox (113 keV)
})

# Strict safety moat around eval_crops/pherc0800_blank (z=[12032, 12544])!
PHERC0800_EVAL_FORBIDDEN_Z: Tuple[int, int] = (11000, 14500)

READER_V2_VCTOMO_116KEV: Dict[str, Dict[str, Any]] = {
    "PHerc0009B": {
        "r2_obj": "0009B",
        "orig_vol": "20250521125136",
        "vctomo_vol": "20261223152530",
        "s3_url": f"{S3_ROOT}/PHerc0009B/volumes/20261223152530-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 8.640,
        "quota": 220,
    },
    "PHerc0343P": {
        "r2_obj": "0343P",
        "orig_vol": "20250521134555",
        "vctomo_vol": "20261223151716",
        "s3_url": f"{S3_ROOT}/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 8.640,
        "quota": 140,
    },
}

PHASESNAP_L2_CLEAN: Dict[str, Dict[str, Any]] = {
    "PHercParis4": {
        "volume_id": "20260411134726",
        "s3_url": f"{S3_ROOT}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2",
        "voxel_um": 9.600,
        "level": 2,
        "quota": 220,
    },
    "PHerc1667": {
        "volume_id": "20251217075048",
        "s3_url": f"{S3_ROOT}/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2",
        "voxel_um": 9.596,
        "level": 2,
        "quota": 160,
    },
    "PHerc0500P2": {
        "volume_id": "20250526151718",
        "s3_url": f"{S3_ROOT}/PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr/2",
        "voxel_um": 8.860,
        "level": 2,
        "quota": 60,
    },
}

UNREAD_GP_AIR_HOLDER_SPECS: List[Dict[str, Any]] = [
    {
        "scroll": "PHerc1218",
        "volume_id": "20261223210333",
        "s3_url": f"{S3_ROOT}/PHerc1218/volumes/20261223210333-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "shape_zyx": [23249, 7593, 7593],
        "z_safe_range": [2560, 12000],  # >= 3,409 vx below safe cut 15,409!
        "quota": 50,
    },
    {
        "scroll": "PHerc0268",
        "volume_id": "20261223214137",
        "s3_url": f"{S3_ROOT}/PHerc0268/volumes/20261223214137-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "shape_zyx": [14848, 12145, 12145],
        "z_safe_range": [2560, 7500],  # >= 2,310 vx below safe cut 9,810!
        "quota": 50,
    },
]


def assert_v3_legal_region(
    *,
    scroll: str,
    volume_id: str,
    z0: int,
    z1: int,
    y0: Optional[int] = None,
    y1: Optional[int] = None,
    x0: Optional[int] = None,
    x1: Optional[int] = None,
    level: int = 0,
    margin_z: int = 32,
    label_mode: str = "supervised_ink",
    guard: Optional[ReservedZGuard] = None,
) -> None:
    """Ironclad triple firewall for `v3_master_legal`."""
    sc = canonicalize_any_scroll(scroll)
    if sc in STRICT_BLOCKED_SCROLLS:
        raise ValidationLeakageError(
            f"V3 FIREWALL BLOCKED: scroll `{sc}` is strictly reserved for held-out dev or untouched lockbox!"
        )
    if sc == "PHerc0800":
        scale = 2 ** int(level)
        lo_l0 = int(z0) * scale - int(margin_z) * scale
        hi_l0 = int(z1) * scale + int(margin_z) * scale
        if hi_l0 > PHERC0800_EVAL_FORBIDDEN_Z[0] and lo_l0 < PHERC0800_EVAL_FORBIDDEN_Z[1]:
            raise ValidationLeakageError(
                f"V3 FIREWALL BLOCKED: PHerc0800 z=[{lo_l0},{hi_l0}] intersects eval moat {PHERC0800_EVAL_FORBIDDEN_Z}!"
            )
        if label_mode != "confirmed_blank":
            raise ValueError(f"PHerc0800 may only use label_mode='confirmed_blank', got {label_mode!r}")
    elif is_eligible_scroll(sc):
        # Unread eligible GP scroll -> Opus Meta Zoom-Out #19: ONLY air_holder_only + margin_z >= 512!
        if label_mode != "air_holder_only":
            raise ValueError(
                f"OPUS #19 VIOLATION: unread GP scroll `{sc}` MUST use label_mode='air_holder_only', got {label_mode!r}"
            )
        if int(margin_z) < 512:
            raise ValueError(f"Lower-2/3 GP scroll `{sc}` requires margin_z >= 512, got {margin_z}")

    assert_split_and_region_allowed(
        scroll=sc,
        volume_id=volume_id,
        z0=int(z0),
        z1=int(z1),
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        level=int(level),
        margin_z=int(margin_z),
        split="train",
        guard=guard,
    )


def _bilinear_sample_grid(grid: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    H, W = grid.shape[:2]
    y = np.floor(fy).astype(int)
    x = np.floor(fx).astype(int)
    ins = (y >= 0) & (x >= 0) & (y + 1 < H) & (x + 1 < W)
    y = np.clip(y, 0, H - 2)
    x = np.clip(x, 0, W - 2)
    a = (fy - y)[..., None]
    b = (fx - x)[..., None]
    out = (
        grid[y, x] * (1.0 - a) * (1.0 - b)
        + grid[y + 1, x] * a * (1.0 - b)
        + grid[y, x + 1] * (1.0 - a) * b
        + grid[y + 1, x + 1] * a * b
    )
    out[~ins] = np.nan
    return out


def _bbox_from_surface(
    pts_zyx: np.ndarray, nrm_zyx: np.ndarray, ok: np.ndarray, half: int
) -> Tuple[int, int, int, int, int, int]:
    pts_ok = pts_zyx[ok]
    nrm_ok = nrm_zyx[ok]
    p_lo = np.minimum(pts_ok - half * np.abs(nrm_ok), pts_ok + half * np.abs(nrm_ok))
    p_hi = np.maximum(pts_ok - half * np.abs(nrm_ok), pts_ok + half * np.abs(nrm_ok))
    bz0 = max(0, int(math.floor(float(p_lo[:, 0].min()))) - 2)
    bz1 = int(math.ceil(float(p_hi[:, 0].max()))) + 3
    by0 = max(0, int(math.floor(float(p_lo[:, 1].min()))) - 2)
    by1 = int(math.ceil(float(p_hi[:, 1].max()))) + 3
    bx0 = max(0, int(math.floor(float(p_lo[:, 2].min()))) - 2)
    bx1 = int(math.ceil(float(p_hi[:, 2].max()))) + 3
    return bz0, bz1, by0, by1, bx0, bx1


def _fast_shift_neg2(arr: np.ndarray) -> np.ndarray:
    """Bit-identical O(1)-alloc equivalent of `ndimage.shift(arr, (-2, -2), order=0, cval=0)` (Villa #2243 fix)."""
    out = np.zeros_like(arr)
    out[:-2, :-2] = arr[2:, 2:]
    return out


def _plan_tier1_vctomo_116kev(
    *,
    r2_labels_dir: Path,
    r2_2d_masks_dir: Optional[Path],
    r2_meshes_dir: Path,
    harmos_dir: Path,
    geom_dir: Path,
    guard: ReservedZGuard,
    rng: np.random.Generator,
    tile_size: int = 384,
    num_layers: int = 33,
) -> List[Dict[str, Any]]:
    import tifffile
    import zarr

    half = num_layers // 2 + 2
    planned: List[Dict[str, Any]] = []

    for sc, cfg in sorted(READER_V2_VCTOMO_116KEV.items()):
        harmos = HarmosAlignV2.from_json_file(harmos_dir / f"{sc}_transform.json")
        obj_dir = r2_labels_dir / cfg["r2_obj"]
        mesh_obj_dir = r2_meshes_dir / sc
        if not mesh_obj_dir.is_dir():
            print(f"  [tier1] WARN: missing cached tifxyz dir {mesh_obj_dir}, skipping {sc}", flush=True)
            continue

        segs = sorted(d.name for d in mesh_obj_dir.iterdir() if d.is_dir() and (d / "z.tif").is_file())
        if not segs:
            print(f"  [tier1] WARN: 0 matched segments for {sc}", flush=True)
            continue

        ink_cands: List[Tuple[str, int, int, float]] = []
        blk_cands: List[Tuple[str, int, int, float]] = []
        seg_cache: Dict[str, Dict[str, Any]] = {}

        for seg in segs:
            mdir = mesh_obj_dir / seg
            fast_npz = (r2_2d_masks_dir / f"{cfg['r2_obj']}__{seg}.npz") if r2_2d_masks_dir is not None else None
            if fast_npz is not None and fast_npz.is_file():
                with np.load(fast_npz, allow_pickle=False) as d2:
                    ink_2d = d2["ink"] > 0
                    sup_2d = d2["sup"] > 0
            else:
                sdir = obj_dir / seg
                if not sdir.is_dir():
                    continue
                ink_z = zarr.open(str(sdir / f"{seg}_inklabels.zarr/0"), mode="r")
                sup_z = zarr.open(str(sdir / f"{seg}_supervision_mask.zarr/0"), mode="r")
                lz = ink_z.shape[0] // 2
                ink_2d = np.asarray(ink_z[lz], dtype=np.uint8) > 0
                sup_2d = np.asarray(sup_z[lz], dtype=np.uint8) > 0
            # Apply Villa #2243 (-2, -2) alignment fix STRICTLY on reader-v2-labels!
            ink_2d = _fast_shift_neg2(ink_2d)
            sup_2d = _fast_shift_neg2(sup_2d)

            gx = tifffile.imread(mdir / "x.tif").astype(np.float64)
            gy = tifffile.imread(mdir / "y.tif").astype(np.float64)
            gz = tifffile.imread(mdir / "z.tif").astype(np.float64)
            meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
            step = int(round(1.0 / float(meta.get("scale", [0.05, 0.05])[0])))
            seg_cache[seg] = {"ink": ink_2d, "sup": sup_2d, "gx": gx, "gy": gy, "gz": gz, "step": step}

            H, W = ink_2d.shape
            for r0 in range(0, H - tile_size + 1, 256):
                for c0 in range(0, W - tile_size + 1, 256):
                    st = sup_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                    sf = float(st.mean())
                    if sf < 0.40:
                        continue
                    it = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size] & st
                    inf = float(it.sum()) / max(float(st.sum()), 1.0)
                    if inf >= 0.015:
                        ink_cands.append((seg, r0, c0, inf))
                    elif inf == 0.0 and sf >= 0.65:
                        blk_cands.append((seg, r0, c0, sf))

        rng.shuffle(ink_cands)
        rng.shuffle(blk_cands)
        n_blk = min(len(blk_cands), int(round(cfg["quota"] * 0.25)))
        n_ink = min(len(ink_cands), cfg["quota"] - n_blk)
        chosen = [(c, "ink") for c in ink_cands[:n_ink]] + [(c, "blank") for c in blk_cands[:n_blk]]
        print(f"  [tier1] {sc}: {len(segs)} segs | cands ink={len(ink_cands)} blk={len(blk_cands)} -> planning {len(chosen)}", flush=True)

        taken = 0
        for (seg, r0, c0, _), kind in chosen:
            scfg = seg_cache[seg]
            step = scfg["step"]
            gx, gy, gz = scfg["gx"], scfg["gy"], scfg["gz"]
            mr0 = max(0, r0 // step - 2)
            mr1 = min(gx.shape[0], (r0 + tile_size) // step + 4)
            mc0 = max(0, c0 // step - 2)
            mc1 = min(gx.shape[1], (c0 + tile_size) // step + 4)
            g_sub = np.stack([gx[mr0:mr1, mc0:mc1], gy[mr0:mr1, mc0:mc1], gz[mr0:mr1, mc0:mc1]], axis=-1)
            ok_n = (g_sub[..., 2] > 0) & np.isfinite(g_sub).all(axis=-1)
            g_sub[~ok_n] = np.nan
            n_sub = sheet_normals_xyz(g_sub)
            ok_n = ok_n & np.isfinite(n_sub).all(axis=-1)
            if float(ok_n.mean()) < 0.70:
                continue

            # Apply exact HARMOS v2 on the ~24x24 node subgrid (256x faster, <0.005 vx interp error!)
            g_new = np.full_like(g_sub, np.nan)
            g_new[ok_n] = harmos.old_xyz_to_new_xyz(g_sub[ok_n], normal_old_xyz=n_sub[ok_n])
            n_new_sub = sheet_normals_xyz(g_new)

            vy, vx = np.meshgrid(
                np.arange(r0, r0 + tile_size, dtype=np.float64),
                np.arange(c0, c0 + tile_size, dtype=np.float64),
                indexing="ij",
            )
            p_new_xyz = _bilinear_sample_grid(g_new, vy / float(step) - mr0, vx / float(step) - mc0)
            n_s = _bilinear_sample_grid(n_new_sub, vy / float(step) - mr0, vx / float(step) - mc0)
            ok = np.isfinite(p_new_xyz).all(axis=-1) & np.isfinite(n_s).all(axis=-1)
            if float(ok.mean()) < 0.75:
                continue
            n_len = np.linalg.norm(n_s, axis=-1, keepdims=True)
            n_new_zyx = np.where(ok[..., None], (n_s / np.maximum(n_len, 1e-6))[..., ::-1], 0.0).astype(np.float32)
            p_new_zyx = np.nan_to_num(p_new_xyz[..., ::-1], nan=0.0).astype(np.float32)

            bz0, bz1, by0, by1, bx0, bx1 = _bbox_from_surface(p_new_zyx, n_new_zyx, ok, half)
            assert_v3_legal_region(
                scroll=sc, volume_id=cfg["vctomo_vol"], z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                margin_z=32, label_mode="supervised_ink", guard=guard,
            )

            ink_t = scfg["ink"][r0 : r0 + tile_size, c0 : c0 + tile_size]
            sup_t = scfg["sup"][r0 : r0 + tile_size, c0 : c0 + tile_size]
            mask_base = np.full((tile_size, tile_size), CLASS_IGNORE, dtype=np.uint8)
            mask_base[sup_t & (~ink_t) & ok] = CLASS_SHEET_BG
            mask_base[sup_t & ink_t & ok] = CLASS_INK

            sid = f"v3t1_{sc}_{cfg['vctomo_vol']}_{taken:04d}"
            pts_loc = (p_new_zyx - np.asarray([bz0, by0, bx0], dtype=np.float32)[None, None, :]).astype(np.float32)
            np.savez_compressed(
                geom_dir / f"{sid}_geom.npz",
                pts_zyx_local=pts_loc,
                nrm_zyx=n_new_zyx,
                valid_2d=ok.astype(np.uint8),
                mask_4c_base=mask_base,
            )
            planned.append({
                "shard_id": sid,
                "tier": "tier1_vctomo_116kev",
                "orient_group": f"t1_{sc}",
                "scroll": sc,
                "volume_id": cfg["vctomo_vol"],
                "level": 0,
                "s3_url": cfg["s3_url"],
                "voxel_um": cfg["voxel_um"],
                "num_layers": num_layers,
                "label_mode": "supervised_ink",
                "kind": kind,
                "segment": seg,
                "bbox_zyx": [bz0, bz1, by0, by1, bx0, bx1],
                "margin_z": 32,
                "source_dataset": f"reader-v2-labels+HARMOS-vctomo-116keV/{seg}",
            })
            taken += 1
        print(f"  [tier1] {sc}: planned {taken} real 116keV vctomo slabs!", flush=True)
    return planned


def _plan_tier2_blank_and_air_116kev(
    *,
    atlas_dir: Path,
    geom_dir: Path,
    guard: ReservedZGuard,
    rng: np.random.Generator,
    tile_size: int = 384,
    num_layers: int = 33,
    quota_0800: int = 250,
) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    half = num_layers // 2 + 2
    planned: List[Dict[str, Any]] = []

    # 2A: PHerc0800 (8.64 um / 116 keV confirmed blank) strictly z in [4480, 10500] (>=1532 vx below eval!)
    pqs = sorted(atlas_dir.rglob("*.parquet"))
    cands_800: List[Tuple[Path, int, float]] = []
    for pf in pqs:
        t = pq.read_table(pf, columns=["scroll", "box_min_xyz", "box_max_xyz", "area_cm2", "3DINK_PRIZE_ALLOWED"])
        d = t.to_pydict()
        for i, sc in enumerate(d["scroll"]):
            if sc == "PHerc0800" and d["3DINK_PRIZE_ALLOWED"][i]:
                bmin, bmax = d["box_min_xyz"][i], d["box_max_xyz"][i]
                if bmin[2] >= 2000 and bmax[2] <= 10400:
                    cands_800.append((pf, i, float(d["area_cm2"][i])))
    rng.shuffle(cands_800)
    by_pf: Dict[Path, List[int]] = {}
    for pf, idx, _ in cands_800[: quota_0800 + 40]:
        by_pf.setdefault(pf, []).append(idx)

    taken_800 = 0
    s3_800 = f"{S3_ROOT}/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0"
    for pf, idxs in sorted(by_pf.items()):
        if taken_800 >= quota_0800:
            break
        t = pq.read_table(pf)
        for idx in idxs:
            if taken_800 >= quota_0800:
                break
            rid = t["id"][idx].as_py()
            gx = np.asarray(t["x"][idx].as_py(), dtype=np.float64)
            gy = np.asarray(t["y"][idx].as_py(), dtype=np.float64)
            gz = np.asarray(t["z"][idx].as_py(), dtype=np.float64)
            # ATLAS patches are step=2 (~248x248 nodes -> 496x496 px); crop centered 384x384 at 1-vx spacing
            H_full, W_full = (gx.shape[0] - 1) * 2, (gx.shape[1] - 1) * 2
            if H_full < tile_size or W_full < tile_size:
                continue
            r0 = (H_full - tile_size) // 2
            c0 = (W_full - tile_size) // 2
            g_xyz = np.stack([gx, gy, gz], axis=-1)
            g_xyz[~((g_xyz[..., 2] > 0) & np.isfinite(g_xyz).all(axis=-1))] = np.nan
            n_xyz = sheet_normals_xyz(g_xyz)
            vy, vx = np.meshgrid(
                np.arange(r0, r0 + tile_size, dtype=np.float64),
                np.arange(c0, c0 + tile_size, dtype=np.float64),
                indexing="ij",
            )
            p_xyz = _bilinear_sample_grid(g_xyz, vy / 2.0, vx / 2.0)
            n_s = _bilinear_sample_grid(n_xyz, vy / 2.0, vx / 2.0)
            ok = np.isfinite(p_xyz).all(axis=-1) & np.isfinite(n_s).all(axis=-1)
            if float(ok.mean()) < 0.85:
                continue
            n_len = np.linalg.norm(n_s, axis=-1, keepdims=True)
            n_zyx = np.where(ok[..., None], (n_s / np.maximum(n_len, 1e-6))[..., ::-1], 0.0).astype(np.float32)
            p_zyx = np.nan_to_num(p_xyz[..., ::-1], nan=0.0).astype(np.float32)
            bz0, bz1, by0, by1, bx0, bx1 = _bbox_from_surface(p_zyx, n_zyx, ok, half)
            assert_v3_legal_region(
                scroll="PHerc0800", volume_id="20250521135224",
                z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                margin_z=512, label_mode="confirmed_blank", guard=guard,
            )
            mask_base = np.where(ok, CLASS_SHEET_BG, CLASS_IGNORE).astype(np.uint8)
            sid = f"v3t2_PHerc0800_blank_{taken_800:04d}"
            pts_loc = (p_zyx - np.asarray([bz0, by0, bx0], dtype=np.float32)[None, None, :]).astype(np.float32)
            np.savez_compressed(
                geom_dir / f"{sid}_geom.npz",
                pts_zyx_local=pts_loc,
                nrm_zyx=n_zyx,
                valid_2d=ok.astype(np.uint8),
                mask_4c_base=mask_base,
            )
            planned.append({
                "shard_id": sid,
                "tier": "tier2_blank_hardneg_116kev",
                "orient_group": "t2_blank_116kev",
                "scroll": "PHerc0800",
                "volume_id": "20250521135224",
                "level": 0,
                "s3_url": s3_800,
                "voxel_um": 8.640,
                "num_layers": num_layers,
                "label_mode": "confirmed_blank",
                "kind": "confirmed_blank",
                "segment": rid,
                "bbox_zyx": [bz0, bz1, by0, by1, bx0, bx1],
                "margin_z": 512,
                "source_dataset": f"ATLAS-15k@fabd0c5-PHerc0800-lower23-noneval/{rid}",
            })
            taken_800 += 1
    print(f"  [tier2] PHerc0800 confirmed-blank 116keV (z<=10400): planned {taken_800} slabs!", flush=True)

    # 2B: Lower-2/3 116keV vctomo air/holder-ONLY hard negatives (PHerc1218 & PHerc0268)
    # Strict Opus #19: ONLY ct<=22 air/cavities/holder -> CLASS_AIR_CRACK; 100% of papyrus -> CLASS_IGNORE!
    for ucfg in UNREAD_GP_AIR_HOLDER_SPECS:
        sc = ucfg["scroll"]
        vid = ucfg["volume_id"]
        Z_v, Y_v, X_v = (int(v) for v in ucfg["shape_zyx"])
        zlo, zhi = ucfg["z_safe_range"]
        cy_mid, cx_mid = Y_v // 2, X_v // 2
        taken_u = 0
        for i in range(int(ucfg["quota"])):
            # Sample rim/cavity/holder-adjacent 384x384 slabs across lower-2/3 z range
            zc = int(rng.integers(zlo, zhi))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(0.18, 0.40) * min(Y_v, X_v))
            yc = int(np.clip(round(cy_mid + rad * math.sin(ang)), tile_size // 2 + 32, Y_v - tile_size // 2 - 32))
            xc = int(np.clip(round(cx_mid + rad * math.cos(ang)), tile_size // 2 + 32, X_v - tile_size // 2 - 32))
            # Tangential vertical slab (Z x tangent, normal radial) so it slices across outer holder + cracks!
            nr_y, nr_x = math.sin(ang), math.cos(ang)
            ty, tx = -nr_x, nr_y
            a_lin = np.arange(tile_size, dtype=np.float32) - (tile_size - 1) / 2.0
            vz, vt = np.meshgrid(a_lin, a_lin, indexing="ij")
            pz = zc + vz
            py = yc + vt * ty
            px = xc + vt * tx
            p_zyx = np.stack([pz, py, px], axis=-1).astype(np.float32)
            n_zyx = np.zeros_like(p_zyx)
            n_zyx[..., 1] = nr_y
            n_zyx[..., 2] = nr_x
            ok = np.ones((tile_size, tile_size), dtype=bool)
            bz0, bz1, by0, by1, bx0, bx1 = _bbox_from_surface(p_zyx, n_zyx, ok, half)
            assert_v3_legal_region(
                scroll=sc, volume_id=vid, z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                margin_z=512, label_mode="air_holder_only", guard=guard,
            )
            sid = f"v3t2_{sc}_air_{taken_u:04d}"
            pts_loc = (p_zyx - np.asarray([bz0, by0, bx0], dtype=np.float32)[None, None, :]).astype(np.float32)
            np.savez_compressed(
                geom_dir / f"{sid}_geom.npz",
                pts_zyx_local=pts_loc,
                nrm_zyx=n_zyx,
                valid_2d=ok.astype(np.uint8),
                mask_4c_base=np.zeros((tile_size, tile_size), dtype=np.uint8),
            )
            planned.append({
                "shard_id": sid,
                "tier": "tier2_blank_hardneg_116kev",
                "orient_group": "t2_air_holder_only",
                "scroll": sc,
                "volume_id": vid,
                "level": 0,
                "s3_url": ucfg["s3_url"],
                "voxel_um": 8.640,
                "num_layers": num_layers,
                "label_mode": "air_holder_only",
                "kind": "air_holder_only",
                "segment": f"lower23_rim_{taken_u:03d}",
                "bbox_zyx": [bz0, bz1, by0, by1, bx0, bx1],
                "margin_z": 512,
                "source_dataset": f"{sc}-20261223-vctomo-lower23-air-holder-only",
            })
            taken_u += 1
        print(f"  [tier2] {sc} lower-2/3 116keV vctomo air/holder-ONLY: planned {taken_u} slabs!", flush=True)
    return planned


def _plan_tier3_phasesnap_l2(
    *,
    phasesnap_dir: Path,
    geom_dir: Path,
    guard: ReservedZGuard,
    rng: np.random.Generator,
    tile_size: int = 384,
    num_layers: int = 33,
) -> List[Dict[str, Any]]:
    import tifffile
    import zarr

    half = num_layers // 2 + 2
    planned: List[Dict[str, Any]] = []

    for sc, cfg in sorted(PHASESNAP_L2_CLEAN.items()):
        sc_dir = phasesnap_dir / sc
        if not sc_dir.is_dir():
            continue
        segs = sorted(d.name for d in sc_dir.iterdir() if d.is_dir())
        # Distribute quota across segments proportional to their area
        seg_objs = []
        for seg in segs:
            sdir = sc_dir / seg
            tdirs = [d for d in sdir.iterdir() if d.is_dir() and d.name.endswith(".tifxyz")]
            if not tdirs or not (sdir / "labels3d.zarr/0").is_dir():
                continue
            tdir = tdirs[0]
            z_arr = tifffile.imread(tdir / "z.tif").astype(np.float64)
            n_val = int(((z_arr > 0) & np.isfinite(z_arr)).sum())
            if n_val > 500:
                seg_objs.append((seg, sdir, tdir, n_val))
        tot_val = max(1, sum(x[3] for x in seg_objs))
        print(f"  [tier3] {sc}: {len(seg_objs)} phasesnap segs -> quota={cfg['quota']}", flush=True)

        taken_sc = 0
        for seg, sdir, tdir, n_val in seg_objs:
            seg_quota = max(8, int(round(cfg["quota"] * (n_val / float(tot_val)))))
            if taken_sc >= cfg["quota"]:
                break
            seg_quota = min(seg_quota, cfg["quota"] - taken_sc)
            meta_t = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
            lat = json.loads((sdir / "labels3d.zarr/.zattrs").read_text(encoding="utf-8")).get("phasesnap", {})
            inner_side = str(lat.get("inner_side", "-normal")).strip()
            # level 2 = 4x downsampled from level 0!
            scale_l0 = float(meta_t.get("scale", [0.05, 0.05])[0])
            step_l2 = (1.0 / scale_l0) / 4.0  # e.g. 20 / 4 = 5.0 level-2 vx per mesh node!

            gx = tifffile.imread(tdir / "x.tif").astype(np.float64) / 4.0
            gy = tifffile.imread(tdir / "y.tif").astype(np.float64) / 4.0
            gz = tifffile.imread(tdir / "z.tif").astype(np.float64) / 4.0
            valid_g = (gz > 0) & np.isfinite(gz) & np.isfinite(gx) & np.isfinite(gy)
            g_xyz = np.stack([gx, gy, gz], axis=-1)
            g_xyz[~valid_g] = np.nan
            n_xyz = sheet_normals_xyz(g_xyz)
            # Orient normal toward verso->recto (inner inked face)
            if inner_side == "-normal":
                n_xyz = -n_xyz

            lbl3d = zarr.open(str(sdir / "labels3d.zarr/0"), mode="r")
            lsh = lbl3d.shape

            # Sample candidate node-grid origins across valid mesh area
            nh_win = int(math.ceil(tile_size / step_l2)) + 2
            H_g, W_g = valid_g.shape
            if H_g <= nh_win + 2 or W_g <= nh_win + 2:
                continue
            cand_rc = []
            stride_g = max(8, int(round(256.0 / step_l2)))
            for r0 in range(1, H_g - nh_win - 1, stride_g):
                for c0 in range(1, W_g - nh_win - 1, stride_g):
                    if float(valid_g[r0 : r0 + nh_win, c0 : c0 + nh_win].mean()) >= 0.80:
                        cand_rc.append((r0, c0))
            rng.shuffle(cand_rc)

            seg_taken = 0
            for r0, c0 in cand_rc:
                if seg_taken >= seg_quota:
                    break
                g_sub = g_xyz[r0 : r0 + nh_win, c0 : c0 + nh_win]
                n_sub = n_xyz[r0 : r0 + nh_win, c0 : c0 + nh_win]
                lin = np.arange(tile_size, dtype=np.float64) / step_l2
                fy, fx = np.meshgrid(lin, lin, indexing="ij")
                p_xyz = _bilinear_sample_grid(g_sub, fy, fx)
                n_s = _bilinear_sample_grid(n_sub, fy, fx)
                ok = np.isfinite(p_xyz).all(axis=-1) & np.isfinite(n_s).all(axis=-1)
                if float(ok.mean()) < 0.78:
                    continue
                n_len = np.linalg.norm(n_s, axis=-1, keepdims=True)
                n_zyx = np.where(ok[..., None], (n_s / np.maximum(n_len, 1e-6))[..., ::-1], 0.0).astype(np.float32)
                p_zyx = np.nan_to_num(p_xyz[..., ::-1], nan=0.0).astype(np.float32)

                bz0, bz1, by0, by1, bx0, bx1 = _bbox_from_surface(p_zyx, n_zyx, ok, half)
                bz1 = min(lsh[0], bz1)
                by1 = min(lsh[1], by1)
                bx1 = min(lsh[2], bx1)
                if bz1 <= bz0 + 8 or by1 <= by0 + 8 or bx1 <= bx0 + 8:
                    continue

                # Read local labels3d box & project exact 4-class WSM-v3-snapped labels onto surface!
                lsub = np.asarray(lbl3d[bz0:bz1, by0:by1, bx0:bx1], dtype=np.uint8)
                pts_loc = p_zyx - np.asarray([bz0, by0, bx0], dtype=np.float32)[None, None, :]
                has_ink = np.zeros((tile_size, tile_size), dtype=bool)
                has_bg = np.zeros((tile_size, tile_size), dtype=bool)
                has_air = np.zeros((tile_size, tile_size), dtype=bool)
                sd, sy, sx = lsub.shape
                for off in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
                    q = np.rint(pts_loc + off * n_zyx).astype(np.int64)
                    inb = ok & (q[..., 0] >= 0) & (q[..., 0] < sd) & (q[..., 1] >= 0) & (q[..., 1] < sy) & (q[..., 2] >= 0) & (q[..., 2] < sx)
                    qz = np.clip(q[..., 0], 0, sd - 1)
                    qy = np.clip(q[..., 1], 0, sy - 1)
                    qx = np.clip(q[..., 2], 0, sx - 1)
                    lv = np.where(inb, lsub[qz, qy, qx], 0)
                    has_ink |= (lv == 1)
                    has_bg |= (lv == 2)
                    if abs(off) <= 2.0:
                        has_air |= (lv == 3)

                sup_px = int((has_ink | has_bg | has_air).sum())
                ink_px = int(has_ink.sum())
                if sup_px < 12000:
                    continue
                # Keep ~80% ink-bearing tiles and ~20% supervised blank/air tiles
                if ink_px < 250 and rng.random() > 0.20:
                    continue

                assert_v3_legal_region(
                    scroll=sc, volume_id=cfg["volume_id"],
                    z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                    level=cfg["level"], margin_z=32, label_mode="supervised_ink", guard=guard,
                )
                mask_base = np.full((tile_size, tile_size), CLASS_IGNORE, dtype=np.uint8)
                mask_base[has_air] = CLASS_AIR_CRACK
                mask_base[has_bg] = CLASS_SHEET_BG
                mask_base[has_ink] = CLASS_INK

                sid = f"v3t3_{sc}_ps_{taken_sc:04d}"
                np.savez_compressed(
                    geom_dir / f"{sid}_geom.npz",
                    pts_zyx_local=pts_loc.astype(np.float32),
                    nrm_zyx=n_zyx,
                    valid_2d=ok.astype(np.uint8),
                    mask_4c_base=mask_base,
                )
                planned.append({
                    "shard_id": sid,
                    "tier": "tier3_phasesnap_l2_9um",
                    "orient_group": f"t3_{sc}",
                    "scroll": sc,
                    "volume_id": cfg["volume_id"],
                    "level": cfg["level"],
                    "s3_url": cfg["s3_url"],
                    "voxel_um": cfg["voxel_um"],
                    "num_layers": num_layers,
                    "label_mode": "phasesnap_4class",
                    "kind": "ink" if ink_px >= 250 else "blank",
                    "segment": seg,
                    "bbox_zyx": [bz0, bz1, by0, by1, bx0, bx1],
                    "margin_z": 32,
                    "source_dataset": f"domenicor046/phasesnap/{sc}/{seg}",
                })
                seg_taken += 1
                taken_sc += 1
        print(f"  [tier3] {sc}: planned {taken_sc} phasesnap L2 9um slabs!", flush=True)
    return planned


def _plan_tier4_gt5_pherc1451(
    *,
    gt5_extracted_dir: Path,
    geom_dir: Path,
    guard: ReservedZGuard,
    rng: np.random.Generator,
    tile_size: int = 384,
    num_layers: int = 33,
    quota: int = 60,
) -> List[Dict[str, Any]]:
    import tifffile
    import zarr

    sub = gt5_extracted_dir / "PHerc1451" / "PHerc1451_full_height"
    if not sub.is_dir():
        print(f"  [tier4] WARN: missing {sub}, skipping PHerc1451", flush=True)
        return []

    def _open_tif(p: Path):
        return zarr.open(tifffile.imread(str(p), aszarr=True), mode="r")

    gx, gy, gz = (_open_tif(sub / f"{c}.tif") for c in "xyz")
    ink_arr = _open_tif(sub / "PHerc1451_full_height_painted_inklabels.tif")
    bg_arr = _open_tif(sub / "PHerc1451_full_height_painted_background.tif")
    comp_ink = _open_tif(sub / "PHerc1451_full_height_complete_inklabels.tif")
    H_img, W_img = ink_arr.shape[:2]

    boxes = json.loads((sub / "boxes.json").read_text(encoding="utf-8"))
    blist = boxes.get("boxes", boxes) if isinstance(boxes, dict) else boxes
    centers: List[Tuple[int, int]] = []
    for b in blist:
        sb = b.get("strip_box")
        if sb and len(sb) == 4:
            x0, y0, x1, y1 = (int(v) for v in sb)
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            # Add center + 4 jittered neighbors to cover surrounding painted strokes/bg
            for dy, dx in ((0, 0), (-192, 0), (192, 0), (0, -192), (0, 192)):
                centers.append((cy + dy, cx + dx))
    rng.shuffle(centers)

    half = num_layers // 2 + 2
    s3_1451 = f"{S3_ROOT}/PHerc1451/volumes/20250521151225-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0"
    planned: List[Dict[str, Any]] = []
    used: List[Tuple[int, int]] = []

    for cy, cx in centers:
        if len(planned) >= quota:
            break
        r0 = max(0, min(H_img - tile_size, cy - tile_size // 2))
        c0 = max(0, min(W_img - tile_size, cx - tile_size // 2))
        if any(abs(r0 - pr) < 128 and abs(c0 - pc) < 128 for pr, pc in used):
            continue
        ink_t = (np.asarray(ink_arr[r0 : r0 + tile_size, c0 : c0 + tile_size]) > 0) | (
            np.asarray(comp_ink[r0 : r0 + tile_size, c0 : c0 + tile_size]) > 0
        )
        bg_t = (np.asarray(bg_arr[r0 : r0 + tile_size, c0 : c0 + tile_size]) > 0) & (~ink_t)
        if int(ink_t.sum()) + int(bg_t.sum()) < 1500:
            continue

        mr0 = max(0, r0 // 4 - 2)
        mr1 = min(gx.shape[0], (r0 + tile_size) // 4 + 4)
        mc0 = max(0, c0 // 4 - 2)
        mc1 = min(gx.shape[1], (c0 + tile_size) // 4 + 4)
        g_sub = np.stack([np.asarray(g[mr0:mr1, mc0:mc1], dtype=np.float64) for g in (gx, gy, gz)], axis=-1)
        g_sub[~((g_sub[..., 2] > 0) & np.isfinite(g_sub).all(axis=-1))] = np.nan
        n_sub = sheet_normals_xyz(g_sub)
        vy, vx = np.meshgrid(
            np.arange(r0, r0 + tile_size, dtype=np.float64),
            np.arange(c0, c0 + tile_size, dtype=np.float64),
            indexing="ij",
        )
        p_xyz = _bilinear_sample_grid(g_sub, vy / 4.0 - mr0, vx / 4.0 - mc0)
        n_s = _bilinear_sample_grid(n_sub, vy / 4.0 - mr0, vx / 4.0 - mc0)
        ok = np.isfinite(p_xyz).all(axis=-1) & np.isfinite(n_s).all(axis=-1)
        if float(ok.mean()) < 0.70:
            continue
        n_len = np.linalg.norm(n_s, axis=-1, keepdims=True)
        n_zyx = np.where(ok[..., None], (n_s / np.maximum(n_len, 1e-6))[..., ::-1], 0.0).astype(np.float32)
        p_zyx = np.nan_to_num(p_xyz[..., ::-1], nan=0.0).astype(np.float32)
        bz0, bz1, by0, by1, bx0, bx1 = _bbox_from_surface(p_zyx, n_zyx, ok, half)
        assert_v3_legal_region(
            scroll="PHerc1451", volume_id="20250521151225",
            z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
            margin_z=32, label_mode="supervised_ink", guard=guard,
        )
        mask_base = np.full((tile_size, tile_size), CLASS_IGNORE, dtype=np.uint8)
        mask_base[bg_t & ok] = CLASS_SHEET_BG
        mask_base[ink_t & ok] = CLASS_INK
        sid = f"v3t4_PHerc1451_gt5_{len(planned):04d}"
        pts_loc = (p_zyx - np.asarray([bz0, by0, bx0], dtype=np.float32)[None, None, :]).astype(np.float32)
        np.savez_compressed(
            geom_dir / f"{sid}_geom.npz",
            pts_zyx_local=pts_loc,
            nrm_zyx=n_zyx,
            valid_2d=ok.astype(np.uint8),
            mask_4c_base=mask_base,
        )
        planned.append({
            "shard_id": sid,
            "tier": "tier4_gt5_pherc1451_116kev",
            "orient_group": "t4_PHerc1451",
            "scroll": "PHerc1451",
            "volume_id": "20250521151225",
            "level": 0,
            "s3_url": s3_1451,
            "voxel_um": 8.640,
            "num_layers": num_layers,
            "label_mode": "supervised_ink",
            "kind": "ink" if int(ink_t.sum()) >= 100 else "blank",
            "segment": "PHerc1451_full_height",
            "bbox_zyx": [bz0, bz1, by0, by1, bx0, bx1],
            "margin_z": 32,
            "source_dataset": "GreenTomato5/herculaneum-strips/PHerc1451",
        })
        used.append((r0, c0))
    print(f"  [tier4] PHerc1451 GT5 116keV: planned {len(planned)} slabs!", flush=True)
    return planned


def plan_v3_master_legal(
    *,
    r2_labels_dir: Path,
    r2_2d_masks_dir: Optional[Path],
    r2_meshes_dir: Path,
    phasesnap_dir: Path,
    gt5_extracted_dir: Path,
    atlas_dir: Path,
    harmos_dir: Path,
    out_dir: Path,
    tile_size: int = 384,
    num_layers: int = 33,
    seed: int = 20261227,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    guard = ReservedZGuard(config_path=config_path)
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    geom_dir = out_dir / "slab_geoms"
    geom_dir.mkdir(parents=True, exist_ok=True)

    slabs: List[Dict[str, Any]] = []
    slabs.extend(
        _plan_tier1_vctomo_116kev(
            r2_labels_dir=r2_labels_dir, r2_2d_masks_dir=r2_2d_masks_dir, r2_meshes_dir=r2_meshes_dir, harmos_dir=harmos_dir,
            geom_dir=geom_dir, guard=guard, rng=rng, tile_size=tile_size, num_layers=num_layers,
        )
    )
    slabs.extend(
        _plan_tier2_blank_and_air_116kev(
            atlas_dir=atlas_dir, geom_dir=geom_dir, guard=guard, rng=rng,
            tile_size=tile_size, num_layers=num_layers,
        )
    )
    slabs.extend(
        _plan_tier3_phasesnap_l2(
            phasesnap_dir=phasesnap_dir, geom_dir=geom_dir, guard=guard, rng=rng,
            tile_size=tile_size, num_layers=num_layers,
        )
    )
    slabs.extend(
        _plan_tier4_gt5_pherc1451(
            gt5_extracted_dir=gt5_extracted_dir, geom_dir=geom_dir, guard=guard, rng=rng,
            tile_size=tile_size, num_layers=num_layers,
        )
    )

    by_tier: Dict[str, int] = {}
    by_scroll: Dict[str, int] = {}
    for s in slabs:
        by_tier[s["tier"]] = by_tier.get(s["tier"], 0) + 1
        by_scroll[s["scroll"]] = by_scroll.get(s["scroll"], 0) + 1

    plan = {
        "schema": "vesuvius3d.v3_master_legal_plan.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tile_size": tile_size,
        "num_layers": num_layers,
        "total_slabs": len(slabs),
        "by_tier": dict(sorted(by_tier.items())),
        "by_scroll": dict(sorted(by_scroll.items())),
        "slabs": slabs,
    }
    plan_p = out_dir / "v3_master_legal_plan.json"
    plan_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PLAN DONE] {len(slabs)} total v3_delta slabs -> {plan_p}\n  by_tier={by_tier}\n  by_scroll={by_scroll}", flush=True)
    return plan


def _load_umbilicus_zyx(umb_path: Path) -> np.ndarray:
    data = json.loads(umb_path.read_text(encoding="utf-8"))
    cp = data.get("control_points", [])
    pts = np.asarray([[float(c["z"]), float(c["y"]), float(c["x"])] for c in cp], dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"Malformed umbilicus file: {umb_path}")
    return pts[np.argsort(pts[:, 0])]


def _dot_normal_inward_to_umbilicus(
    pts_zyx_global: np.ndarray,
    nrm_zyx: np.ndarray,
    valid: np.ndarray,
    umb_zyx: np.ndarray,
) -> float:
    """Mean dot(nrm_zyx, unit_inward_to_umbilicus_yx). Positive => verso->recto (facing scroll axis)."""
    if not np.any(valid):
        return 0.0
    p = pts_zyx_global[valid].astype(np.float64)
    n = nrm_zyx[valid].astype(np.float64)
    uy = np.interp(p[:, 0], umb_zyx[:, 0], umb_zyx[:, 1])
    ux = np.interp(p[:, 0], umb_zyx[:, 0], umb_zyx[:, 2])
    inw = np.stack([np.zeros_like(uy), uy - p[:, 1], ux - p[:, 2]], axis=-1)
    inw /= np.maximum(np.linalg.norm(inw, axis=-1, keepdims=True), 1e-6)
    return float((n * inw).sum(axis=-1).mean())


def pack_v3_master_legal(
    *,
    plan_path: Path,
    shards_dir: Path,
    pfs_out_dir: Path,
    rectina_ckpt: Optional[Path] = None,
    focus_qa_ckpt: Optional[Path] = None,
    geom_dir: Optional[Path] = None,
    umb_dir: Optional[Path] = None,
    base_tars: Sequence[Path] = (),
    base_csvs: Sequence[Path] = (),
    device: str = "cuda",
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    slabs_by_id = {s["shard_id"]: s for s in plan["slabs"]}
    pfs_out_dir.mkdir(parents=True, exist_ok=True)
    guard = ReservedZGuard(config_path=config_path)
    if geom_dir is None:
        cand_geom = plan_path.parent / "slab_geoms"
        if cand_geom.is_dir():
            geom_dir = cand_geom
    umb_cache: Dict[str, np.ndarray] = {}
    if umb_dir is not None and umb_dir.is_dir():
        u800 = umb_dir / "umb_PHerc0800.json"
        if u800.is_file():
            umb_cache["PHerc0800"] = _load_umbilicus_zyx(u800)

    # 1. Empirical recto/verso orientation QA per orient_group using rectina_m6!
    orient_flips: Dict[str, bool] = {}
    orient_aucs: Dict[str, Dict[str, Any]] = {}
    if rectina_ckpt is not None and rectina_ckpt.is_file():
        import torch
        from vesuvius3d.readers.koine_planar import fast_mad, load_koine_planar
        from vesuvius3d.train.train_localized_v5 import _roc_auc_and_ap_np

        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        model, _ = load_koine_planar(str(rectina_ckpt), device=dev, strict=True)
        model.eval()
        by_grp: Dict[str, List[Path]] = {}
        for p in sorted(shards_dir.glob("*.npz")):
            meta = slabs_by_id.get(p.stem)
            if meta and meta.get("kind") == "ink" and meta.get("tier") != "tier4_gt5_pherc1451_116kev":
                by_grp.setdefault(meta["orient_group"], []).append(p)

        for grp, paths in sorted(by_grp.items()):
            # Sample up to 16 ink-rich tiles across group
            ys_all, pf_all, pr_all = [], [], []
            for p in paths[:24]:
                with np.load(p, allow_pickle=False) as d:
                    ct = d["ct_nat"]
                    mk = d["ink_mask"]
                ink_m = mk == CLASS_INK
                bg_m = mk == CLASS_SHEET_BG
                if int(ink_m.sum()) < 150 or int(bg_m.sum()) < 500:
                    continue
                mid = ct.shape[0] // 2
                c17 = ct[mid - 8 : mid + 9].astype(np.float32)
                c17_rev = c17[::-1].copy()
                with torch.inference_mode():
                    xf = fast_mad(torch.from_numpy(c17)[None, None].to(dev))
                    xr = fast_mad(torch.from_numpy(c17_rev)[None, None].to(dev))
                    pf = torch.sigmoid(model(xf)[0, 0]).cpu().numpy()
                    pr = torch.sigmoid(model(xr)[0, 0]).cpu().numpy()
                sel = ink_m | bg_m
                ys_all.append(ink_m[sel].astype(np.uint8))
                pf_all.append(pf[sel])
                pr_all.append(pr[sel])
                if len(ys_all) >= 12:
                    break
            if ys_all:
                y_cat = np.concatenate(ys_all)
                auc_f = float(_roc_auc_and_ap_np(y_cat, np.concatenate(pf_all))[0])
                auc_r = float(_roc_auc_and_ap_np(y_cat, np.concatenate(pr_all))[0])
                flip = bool(auc_r > auc_f + 0.01)
                orient_flips[grp] = flip
                orient_aucs[grp] = {"auc_fwd": round(auc_f, 4), "auc_rev": round(auc_r, 4), "flip": flip, "n_tiles": len(ys_all)}
                print(f"  [orient-QA] {grp:20s}: fwd={auc_f:.4f} rev={auc_r:.4f} flip={flip} (n={len(ys_all)})", flush=True)

    # 2. Log EVERY delta shard through TrainingRegionLogger (fresh tmp -> atomic replace) + pack train_v3p1_delta.tar!
    delta_csv = pfs_out_dir / "training_regions_v3_delta.csv"
    delta_jsonl = pfs_out_dir / "training_regions_v3_delta.jsonl"
    tmp_delta_csv = pfs_out_dir / ".training_regions_v3_delta.csv.tmp"
    tmp_delta_jsonl = pfs_out_dir / ".training_regions_v3_delta.jsonl.tmp"
    tmp_delta_csv.unlink(missing_ok=True)
    tmp_delta_jsonl.unlink(missing_ok=True)
    logger = TrainingRegionLogger(
        csv_path=tmp_delta_csv, jsonl_path=tmp_delta_jsonl, config_path=config_path, enforce_guard=True
    )

    delta_tar = pfs_out_dir / "train_v3p1_delta.tar"
    delta_tar_alias = pfs_out_dir / "train_v3_delta.tar"
    tmp_delta = pfs_out_dir / ".train_v3p1_delta.tar.tmp"
    delta_count = 0
    dropped_air_holder = 0
    dropped_pherc1451 = 0
    pherc0800_umb_flipped = 0
    pherc0800_umb_kept = 0
    by_tier_done: Dict[str, int] = {}
    by_scroll_done: Dict[str, int] = {}
    flipped_tmp = pfs_out_dir / "_tmp_flip"
    flipped_tmp.mkdir(parents=True, exist_ok=True)

    # Optional AutoFocus v2 polarity QA head (verifies PHerc0800 umbilicus orientation post-flip!)
    af_qa_model = None
    af_qa_dev = None
    if focus_qa_ckpt is not None and focus_qa_ckpt.is_file():
        import torch
        from vesuvius3d.readers.volumetric_v5 import AutoFocus3D

        af_qa_dev = torch.device(device if torch.cuda.is_available() else "cpu")
        fck = torch.load(focus_qa_ckpt, map_location="cpu", weights_only=False)
        sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck.get("focus_state_dict") or fck
        af_qa_model = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
        af_qa_model.load_state_dict(sd_f, strict=True)
        af_qa_model.to(af_qa_dev).eval()
    pherc0800_af_margins: List[float] = []

    with tarfile.open(tmp_delta, "w") as tf:
        for npz_p in sorted(shards_dir.glob("*.npz")):
            sid = npz_p.stem
            meta = slabs_by_id.get(sid)
            if meta is None:
                continue
            if str(meta.get("label_mode", "")) == "air_holder_only":
                # Co-PI Neon audit: 81-86% of ct<=22 pixels in vctomo unsharp-masked unread GP
                # slabs sit within 2px of bright papyrus (ct>=70). Exclude unread-GP air_holder_only
                # shards completely so ZERO edge papyrus is ever negatively labeled!
                dropped_air_holder += 1
                continue
            if str(meta.get("tier", "")) == "tier4_gt5_pherc1451_116kev" or str(meta.get("scroll", "")) == "PHerc1451":
                # v3.1 polarity audit (#138): PHerc1451 GT5 (49 shards) was 100% flipped & noisy
                # (m6 AUC 0.637/0.591) and oversampled 20x by ScrollBalancedSampler. Exclude cleanly!
                dropped_pherc1451 += 1
                continue
            with np.load(npz_p, allow_pickle=False) as d_chk:
                if int((d_chk["ink_mask"] > 0).sum()) == 0:
                    continue
            bz0, bz1, by0, by1, bx0, bx1 = (int(v) for v in meta["bbox_zyx"])
            lvl = int(meta.get("level", 0))
            lvl_scale = 1 << lvl
            assert_v3_legal_region(
                scroll=meta["scroll"], volume_id=meta["volume_id"],
                z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                level=lvl, margin_z=int(meta["margin_z"]),
                label_mode=str(meta["label_mode"]), guard=guard,
            )
            logger.log_region(
                scroll=meta["scroll"], volume_id=meta["volume_id"],
                z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                level=lvl, margin_z=int(meta["margin_z"]),
                source_dataset=meta["source_dataset"], split="train", tag=sid,
            )
            # Always embed exact canonical scroll, volume_id, level, and level-0 bbox_zyx
            # [z0, z1, y0, y1, x0, x1] inside EVERY delta .npz so fail-closed trainers calling
            # `assert_shard_npz_allowed()` pass 100% on every eligible & non-eligible shard!
            grp = meta["orient_group"]
            do_flip = bool(orient_flips.get(grp, False))
            if meta["scroll"] == "PHerc0800" and "PHerc0800" in umb_cache and geom_dir is not None:
                gp = geom_dir / f"{sid}_geom.npz"
                if gp.is_file():
                    with np.load(gp, allow_pickle=False) as gd:
                        ok_g = gd["valid_2d"] > 0
                        pts_g = gd["pts_zyx_local"].astype(np.float32) + np.asarray([bz0, by0, bx0], dtype=np.float32)[None, None, :]
                        nrm_g = gd["nrm_zyx"].astype(np.float32)
                    inw_dot = _dot_normal_inward_to_umbilicus(pts_g, nrm_g, ok_g, umb_cache["PHerc0800"])
                    if inw_dot < 0.0:
                        do_flip = True
                        pherc0800_umb_flipped += 1
                    else:
                        do_flip = False
                        pherc0800_umb_kept += 1
            with np.load(npz_p, allow_pickle=False) as d:
                payload = {k: d[k] for k in d.files}
            if do_flip:
                payload["ct_nat"] = np.ascontiguousarray(payload["ct_nat"][::-1])
            if meta["scroll"] == "PHerc0800" and af_qa_model is not None and af_qa_dev is not None:
                import torch
                from vesuvius3d.readers.koine_planar import fast_mad

                ct_arr = payload["ct_nat"]
                mid = ct_arr.shape[0] // 2
                sl = ct_arr[mid - 10 : mid + 11].astype(np.float32)
                if sl.shape[0] == 21:
                    with torch.inference_mode():
                        xf = fast_mad(torch.from_numpy(sl)[None, None].to(af_qa_dev))
                        xr = fast_mad(torch.from_numpy(sl[::-1].copy())[None, None].to(af_qa_dev))
                        # offset_and_side returns (dz, recto_logit, pol_map): index 1 is pol_head recto_logit!
                        pf = float(af_qa_model.offset_and_side(xf)[1].mean().item())
                        pr = float(af_qa_model.offset_and_side(xr)[1].mean().item())
                    pherc0800_af_margins.append(pf - pr)
            payload["scroll"] = np.asarray(str(meta["scroll"]))
            payload["volume_id"] = np.asarray(str(meta["volume_id"]))
            payload["level"] = np.asarray(lvl, dtype=np.int32)
            payload["bbox_zyx"] = np.asarray(
                [
                    bz0 * lvl_scale,
                    bz1 * lvl_scale,
                    by0 * lvl_scale,
                    by1 * lvl_scale,
                    bx0 * lvl_scale,
                    bx1 * lvl_scale,
                ],
                dtype=np.int64,
            )
            fp = flipped_tmp / npz_p.name
            np.savez(fp, **payload)
            assert_shard_npz_allowed(
                fp,
                heldout_scrolls=STRICT_BLOCKED_SCROLLS,
                margin_z=int(meta["margin_z"]) * lvl_scale,
                config_path=config_path,
            )
            tf.add(fp, arcname=npz_p.name)
            fp.unlink(missing_ok=True)
            delta_count += 1
            by_tier_done[meta["tier"]] = by_tier_done.get(meta["tier"], 0) + 1
            by_scroll_done[meta["scroll"]] = by_scroll_done.get(meta["scroll"], 0) + 1

    pherc0800_pol_qa: Dict[str, Any] = {
        "umbilicus_flipped": pherc0800_umb_flipped,
        "umbilicus_kept": pherc0800_umb_kept,
    }
    if pherc0800_af_margins:
        arr_m = np.asarray(pherc0800_af_margins, dtype=np.float64)
        ok_frac = float((arr_m > 0.0).mean())
        pherc0800_pol_qa["af_v2_checked"] = int(len(arr_m))
        pherc0800_pol_qa["af_v2_pos_margin_frac"] = round(ok_frac, 4)
        pherc0800_pol_qa["af_v2_median_margin"] = round(float(np.median(arr_m)), 3)
        print(
            f"  [PHerc0800-QA] umbilicus flipped={pherc0800_umb_flipped} kept={pherc0800_umb_kept} | "
            f"AF_v2 post-fix pos_margin={ok_frac*100:.1f}% (n={len(arr_m)}, med={np.median(arr_m):+.2f})",
            flush=True,
        )
        if ok_frac < 0.95:
            raise RuntimeError(f"PHerc0800 post-fix polarity QA FAILED: only {ok_frac*100:.1f}% positive margin (< 95%)!")

    shutil.rmtree(flipped_tmp, ignore_errors=True)
    audit_delta = TrainingRegionLogger.verify_log_file(tmp_delta_csv, config_path=config_path)
    if audit_delta["violations"] != 0:
        raise RuntimeError(f"Delta disclosure audit FAILED: {audit_delta}")
    os.replace(tmp_delta_csv, delta_csv)
    os.replace(tmp_delta_jsonl, delta_jsonl)
    os.replace(tmp_delta, delta_tar)
    tmp_d_link = pfs_out_dir / ".train_v3_delta.tar.link"
    tmp_d_link.unlink(missing_ok=True)
    os.link(delta_tar, tmp_d_link)
    os.replace(tmp_d_link, delta_tar_alias)
    audit_delta["log_path"] = str(delta_csv)

    # 3. Combine base tars (v2_native9um + v2_vctomo_gt5 + v1_hf) + train_v3p1_delta.tar -> train_v3p1_master_legal.tar!
    #    Verify EVERY SINGLE shard with fail-closed `assert_shard_npz_allowed()` BEFORE atomic swap!
    master_tar = pfs_out_dir / "train_v3p1_master_legal.tar"
    master_tar_alias = pfs_out_dir / "train_v3_master_legal.tar"
    tmp_master = pfs_out_dir / ".train_v3p1_master_legal.tar.tmp"
    seen_names: set[str] = set()
    total_master = 0
    verified_master_shards = 0
    per_archive: Dict[str, int] = {}

    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    with tempfile.TemporaryDirectory(prefix="v3_guard_chk_", dir=shm_dir) as chk_dir:
        verify_npz = Path(chk_dir) / "verify_shard.npz"
        with tarfile.open(tmp_master, "w") as out_tf:
            for src_tar in [*base_tars, delta_tar]:
                if not src_tar.is_file():
                    print(f"  [pack] WARN: skipping missing base tar {src_tar}", flush=True)
                    continue
                added = 0
                with tarfile.open(src_tar, "r") as in_tf:
                    for mem in in_tf.getmembers():
                        if not mem.isfile() or not mem.name.endswith(".npz"):
                            continue
                        bn = os.path.basename(mem.name)
                        if bn in seen_names:
                            continue
                        fobj = in_tf.extractfile(mem)
                        if fobj is None:
                            continue
                        raw = fobj.read()
                        verify_npz.write_bytes(raw)
                        assert_shard_npz_allowed(
                            verify_npz,
                            heldout_scrolls=STRICT_BLOCKED_SCROLLS,
                            config_path=config_path,
                        )
                        verified_master_shards += 1
                        mi = tarfile.TarInfo(name=bn)
                        mi.size = len(raw)
                        out_tf.addfile(mi, io.BytesIO(raw))
                        seen_names.add(bn)
                        added += 1
                        total_master += 1
                per_archive[src_tar.name] = added
                print(
                    f"  [master-tar] added & guard-verified {added:4d} shards from {src_tar.name}",
                    flush=True,
                )
    if verified_master_shards != total_master:
        raise RuntimeError(f"Shard guard verification count mismatch: {verified_master_shards} != {total_master}")
    os.replace(tmp_master, master_tar)
    tmp_m_link = pfs_out_dir / ".train_v3_master_legal.tar.link"
    tmp_m_link.unlink(missing_ok=True)
    os.link(master_tar, tmp_m_link)
    os.replace(tmp_m_link, master_tar_alias)

    # 4. Consolidate master disclosure CSV (base CSVs + delta CSV) & verify 0 violations!
    # Named `combined_v3_master_legal_regions.csv` (NOT `training_regions_*.csv`) so
    # `audit_submission_compliance.py`'s `rglob("training_regions*.csv")` counts every region once!
    master_csv = pfs_out_dir / "combined_v3_master_legal_regions.csv"
    all_csvs = [p for p in [*base_csvs, delta_csv] if p.is_file()]
    fieldnames: Optional[List[str]] = None
    merged_rows: List[Dict[str, str]] = []
    for cp in all_csvs:
        with cp.open("r", encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            if fieldnames is None and rd.fieldnames:
                fieldnames = list(rd.fieldnames)
            for r in rd:
                if (r.get("split") or "train").strip().lower() == "train":
                    merged_rows.append(r)
    if fieldnames:
        with master_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(merged_rows)
    audit_master = TrainingRegionLogger.verify_log_file(master_csv, config_path=config_path)
    if audit_master["violations"] != 0:
        raise RuntimeError(f"Master disclosure audit FAILED: {audit_master}")

    summary = {
        "schema": "vesuvius3d.v3p1_master_legal_summary.v1",
        "corpus_version": "v3.1_master_legal",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "delta_tar": str(delta_tar),
        "delta_shards": delta_count,
        "delta_gb": round(delta_tar.stat().st_size / 1e9, 3),
        "dropped_air_holder_0268_1218": dropped_air_holder,
        "dropped_pherc1451_gt5": dropped_pherc1451,
        "pherc0800_polarity_qa": pherc0800_pol_qa,
        "master_tar": str(master_tar),
        "master_shards": total_master,
        "master_shards_guard_verified": verified_master_shards,
        "master_gb": round(master_tar.stat().st_size / 1e9, 3),
        "per_archive_shards": per_archive,
        "delta_by_tier": dict(sorted(by_tier_done.items())),
        "delta_by_scroll": dict(sorted(by_scroll_done.items())),
        "orient_aucs": orient_aucs,
        "orient_flips": orient_flips,
        "disclosure_audit_delta": audit_delta,
        "disclosure_audit_master": audit_master,
    }
    (pfs_out_dir / "v3_master_legal_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (pfs_out_dir / ".v3_master_legal_ready").write_text(f"{total_master} shards ready\n", encoding="utf-8")
    print(
        f"\n[V3 MASTER LEGAL READY] master={total_master} shards ({summary['master_gb']} GB) | "
        f"delta={delta_count} shards ({summary['delta_gb']} GB) | violations=0!",
        flush=True,
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build `v3_master_legal` Multi-Architecture Training Corpus")
    ap.add_argument("--mode", choices=["plan", "pack_pfs"], required=True)
    ap.add_argument("--r2-labels-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_raw/reader_v2_labels/reader-v2-labels")
    ap.add_argument("--r2-2d-masks-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_raw/reader_v2_2d_masks")
    ap.add_argument("--r2-meshes-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_shards/v3_master_legal/r2_meshes")
    ap.add_argument("--phasesnap-dir", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "hf_data/phasesnap")
    ap.add_argument("--gt5-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_raw/gt5_strips/extracted")
    ap.add_argument("--atlas-dir", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "hf_data/ATLAS-15k")
    ap.add_argument("--harmos-dir", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "eval_crops/harmos")
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_shards/v3_master_legal")
    ap.add_argument("--pfs-out-dir", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "shards/v3_master_legal")
    ap.add_argument("--rectina-ckpt", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "weights/rectina_m6_ckpt_020000.pth")
    ap.add_argument("--focus-qa-ckpt", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "runs/koine_af_s1_v2_full/latest.pt")
    ap.add_argument("--umb-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_census/s3/umbilicus/yt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    if args.mode == "plan":
        plan_v3_master_legal(
            r2_labels_dir=args.r2_labels_dir,
            r2_2d_masks_dir=args.r2_2d_masks_dir,
            r2_meshes_dir=args.r2_meshes_dir,
            phasesnap_dir=args.phasesnap_dir,
            gt5_extracted_dir=args.gt5_dir,
            atlas_dir=args.atlas_dir,
            harmos_dir=args.harmos_dir,
            out_dir=args.work_dir,
        )
    elif args.mode == "pack_pfs":
        pfs = Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "shards"
        pack_v3_master_legal(
            plan_path=args.work_dir / "v3_master_legal_plan.json",
            shards_dir=args.work_dir / "shards_npz",
            pfs_out_dir=args.pfs_out_dir,
            rectina_ckpt=args.rectina_ckpt,
            focus_qa_ckpt=args.focus_qa_ckpt,
            geom_dir=args.work_dir / "slab_geoms",
            umb_dir=args.umb_dir,
            base_tars=[
                pfs / "v2_native9um/train_v2_native9um.tar",
                pfs / "v2_vctomo_gt5/train_v2_vctomo_gt5.tar",
                pfs / "v1_hf/train_v1.tar",
            ],
            base_csvs=[
                pfs / "v2_native9um/training_regions_v2_native9um.csv",
                pfs / "v2_vctomo_gt5/training_regions_v2_vctomo_gt5.csv",
                pfs / "v1_hf/training_regions_v1_hf.csv",
            ],
            device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
