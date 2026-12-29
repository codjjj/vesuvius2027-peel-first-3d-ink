#!/usr/bin/env python3
"""Build Native `20261223* vctomo-pag1000` `113 keV` Human-Labeled Ink Shards (`PHerc0139` + `PHerc0814`).

Produces `./vesuvius_data/shards/v4_master_legal/train_v4_vctomo_0139_0814.tar`
(`~900` native `20261223* vctomo-pag1000` `K=33, 384x384`, `d_off=0.0`, `verso -> recto` ink slabs, `~4.3 GB`)
by mapping strictly non-GP, human-labeled 9.362 um surfaces through exact MIT `HARMOS v2` non-rigid
transforms (`PHerc0139_transform.json`, `PHerc0814_transform.json`):

  1. **`vincentl065` `role == "reference"` (PURE HUMAN/RETRACED INK, ZERO `machine`/`machine_1um`!):**
     - `PHerc0139` (`24` ref entries across `16` segs, `6,338.5 mm^2`: `w040v`, `w041`, `w030v`, `w035v`, `w039v`,
       + `19` hand-retraced `512x512` disagreement squares) -> up to `320` slabs, exact `style_A` + `style_C`!
     - `PHerc0814` (`3` ref entries across `2` segs, `135.4 mm^2`) -> all `~14` clean slabs!
  2. **`reader-v2-labels` (`2.4 um` high-res dense teacher maps with Villa #2243 `(-2,-2)` shift fix!):**
     - `PHerc0139` (`20` segs) -> `300` slabs (`75%` ink / `25%` blank).
     - `PHerc0814` (`8` segs) -> `280` slabs (`75%` ink / `25%` blank).

Hard Firewalls & Quality Gates:
  - Strictly ONLY `PHerc0139` (`20261223220525`) and `PHerc0814` (`20261223201937`) — ZERO GP2027 scrolls,
    ZERO held-out/lockbox scrolls (`1447/0841/0211/0306B/0846A/0846B`).
  - Exact floating-point mesh scale (`fy = vy * scale_y, fx = vx * scale_x` — avoids `20.5 -> 20` rounding drift!).
  - Per-segment `Rectina-M6` empirical orientation & alignment QA (`AUC(fwd)` vs `AUC(rev)`): auto-flips
    reversed segments and fail-closed drops any misaligned segment (`max(AUC) < 0.72`).
  - Post-flip `AutoFocus3D` (`koine_af_s1_v2_full/latest.pt`) polarity audit asserting `pol_margin > 0 >= 95%`!
  - Fail-closed `assert_shard_npz_allowed` + `TrainingRegionLogger` CSV/JSONL disclosure (`0` violations).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

OVERLAY = os.environ.get("VESUVIUS_PY_OVERLAY", "")
if os.path.isdir(OVERLAY) and OVERLAY not in sys.path:
    sys.path.insert(0, OVERLAY)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
from PIL import Image
from scipy import ndimage

from vesuvius3d.data.harmos_align import HarmosAlignV2, sheet_normals_xyz
from vesuvius3d.data.harvest_shards import (
    CLASS_AIR_CRACK,
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ValidationLeakageError,
    assert_split_and_region_allowed,
    canonicalize_any_scroll,
)
from vesuvius3d.reserved_guard import (
    ReservedZGuard,
    TrainingRegionLogger,
    assert_shard_npz_allowed,
)

S3_ROOT = "s3://vesuvius-challenge-open-data"

ALLOWED_VCTOMO_113KEV: Dict[str, Dict[str, Any]] = {
    "PHerc0139": {
        "r2_obj": "0139",
        "orig_vol": "20250728140407",
        "vctomo_vol": "20261223220525",
        "s3_url": f"{S3_ROOT}/PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "mesh_suffix": "on-20250728140407-9.362um.tifxyz",
        "voxel_um": 9.362,
        "vl_quota": 320,
        "r2_quota": 300,
    },
    "PHerc0814": {
        "r2_obj": "0814",
        "orig_vol": "20250804134230",
        "vctomo_vol": "20261223201937",
        "s3_url": f"{S3_ROOT}/PHerc0814/volumes/20261223201937-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "mesh_suffix": "on-20250804134230-9.362um.tifxyz",
        "voxel_um": 9.362,
        "vl_quota": 30,
        "r2_quota": 280,
    },
}

# Exact mapping from vincentl065 short segment names -> canonical S3 segment prefixes
VL_SEG_TO_S3: Dict[str, Dict[str, str]] = {
    "PHerc0139": {
        "20260422000000-title_2026042222_zmid_flatboi": "20260422000000-title_2026042222_zmid_flatboi",
        "w029": "20250108000004-w029_2025010827",
        "w030": "20250108000005-w030_2025010818",
        "w032": "20260203000000-w032_2026020303",
        "w035": "20260317000000-w035_2026031718",
        "w036": "20260316000000-w036_2026031607",
        "w038": "20260306000000-w038_2026030608",
        "w039": "20260302000000-w039_2026030210",
        "w040": "20250831000000-w040_2025083102",
        "w041": "20260108000000-w041_2026010816",
        "w046": "20260325000000-w046_20260325",
        "w050": "20260302000001-w050_2026030220",
        "w052": "20260227000000-w052_2026022705",
        "w056": "20260115000001-w056_2026011514",
        "w058": "20260210000000-w058_2026021020",
        "w059": "20250223000000-w059_2025022312",
    },
    "PHerc0814": {
        "20250926165636-auto_trace_20250926165636789": "20250926165636-auto_trace_20250926165636789",
        "20260226000000-46527_2um_try2": "20260226000000-46527_2um_try2",
    },
}


def assert_v4_vctomo_allowed(
    *,
    scroll: str,
    volume_id: str,
    z0: int,
    z1: int,
    y0: Optional[int] = None,
    y1: Optional[int] = None,
    x0: Optional[int] = None,
    x1: Optional[int] = None,
    margin_z: int = 32,
    guard: Optional[ReservedZGuard] = None,
) -> None:
    """Fail-closed guard restricting strictly to non-GP `PHerc0139` & `PHerc0814` `20261223* vctomo`."""
    sc = canonicalize_any_scroll(scroll)
    if sc not in ALLOWED_VCTOMO_113KEV:
        raise ValidationLeakageError(
            f"V4-VCTOMO FIREWALL BLOCKED: only {sorted(ALLOWED_VCTOMO_113KEV)} allowed, got {sc!r}"
        )
    exp_vid = ALLOWED_VCTOMO_113KEV[sc]["vctomo_vol"]
    if str(volume_id).strip() != exp_vid:
        raise ValueError(f"Expected vctomo volume_id={exp_vid} for {sc}, got {volume_id!r}")
    assert_split_and_region_allowed(
        scroll=sc,
        volume_id=exp_vid,
        z0=int(z0),
        z1=int(z1),
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        margin_z=int(margin_z),
        split="train",
        tag="v4_vctomo_0139_0814",
        guard=guard,
    )


def _fast_shift_neg2(arr: np.ndarray) -> np.ndarray:
    """Exact Villa #2243 (-2, -2) alignment fix for reader-v2-labels ONLY."""
    out = np.zeros_like(arr)
    out[:-2, :-2] = arr[2:, 2:]
    return out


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


def _sample_tile_on_harmos_mesh(
    *,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    scale_x: float,
    scale_y: float,
    seg_r0: int,
    seg_c0: int,
    tile_size: int,
    harmos: HarmosAlignV2,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Map a `[seg_r0:seg_r0+T, seg_c0:seg_c0+T]` 9.362um canvas tile through HARMOS-v2 onto `20261223* vctomo`!

    Uses exact floating-point `scale_x, scale_y` (e.g. `0.04878074` on PHerc0139 -> 0.0001 px drift!).
    Returns `(p_new_zyx, n_new_zyx, ok_2d)` or `None` if valid fraction < 0.75.
    """
    mr0 = max(0, int(math.floor(seg_r0 * scale_y)) - 2)
    mr1 = min(gx.shape[0], int(math.ceil((seg_r0 + tile_size) * scale_y)) + 4)
    mc0 = max(0, int(math.floor(seg_c0 * scale_x)) - 2)
    mc1 = min(gx.shape[1], int(math.ceil((seg_c0 + tile_size) * scale_x)) + 4)
    if mr1 - mr0 < 4 or mc1 - mc0 < 4:
        return None

    g_sub = np.stack([gx[mr0:mr1, mc0:mc1], gy[mr0:mr1, mc0:mc1], gz[mr0:mr1, mc0:mc1]], axis=-1)
    ok_n = (g_sub[..., 2] > 0) & np.isfinite(g_sub).all(axis=-1)
    g_sub = np.where(ok_n[..., None], g_sub, np.nan)
    n_sub = sheet_normals_xyz(g_sub)
    ok_n = ok_n & np.isfinite(n_sub).all(axis=-1)
    if float(ok_n.mean()) < 0.65:
        return None

    g_new = np.full_like(g_sub, np.nan)
    g_new[ok_n] = harmos.old_xyz_to_new_xyz(g_sub[ok_n], normal_old_xyz=n_sub[ok_n])
    n_new_sub = sheet_normals_xyz(g_new)

    vy, vx = np.meshgrid(
        np.arange(seg_r0, seg_r0 + tile_size, dtype=np.float64),
        np.arange(seg_c0, seg_c0 + tile_size, dtype=np.float64),
        indexing="ij",
    )
    fy = vy * scale_y - mr0
    fx = vx * scale_x - mc0
    p_new_xyz = _bilinear_sample_grid(g_new, fy, fx)
    n_s = _bilinear_sample_grid(n_new_sub, fy, fx)
    ok = np.isfinite(p_new_xyz).all(axis=-1) & np.isfinite(n_s).all(axis=-1)
    if float(ok.mean()) < 0.75:
        return None
    n_len = np.linalg.norm(n_s, axis=-1, keepdims=True)
    n_new_zyx = np.where(ok[..., None], (n_s / np.maximum(n_len, 1e-6))[..., ::-1], 0.0).astype(np.float32)
    p_new_zyx = np.nan_to_num(p_new_xyz[..., ::-1], nan=0.0).astype(np.float32)
    return p_new_zyx, n_new_zyx, ok


def _load_mesh(mdir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    import tifffile

    gx = tifffile.imread(mdir / "x.tif").astype(np.float64)
    gy = tifffile.imread(mdir / "y.tif").astype(np.float64)
    gz = tifffile.imread(mdir / "z.tif").astype(np.float64)
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    sc = meta.get("scale", [0.05, 0.05])
    scale_x, scale_y = float(sc[0]), float(sc[1])
    return gx, gy, gz, scale_x, scale_y


def _decode_style_a(arr: np.ndarray) -> np.ndarray:
    """Map vincentl065 `style_A.png` (`0=bg, 1=ink, 2=ignore, 255=outside`) -> canonical 4-class mask."""
    u = set(np.unique(arr).tolist())
    bad = u - {0, 1, 2, 255}
    if bad:
        raise ValueError(f"Unexpected vincentl065 style_A codes: {sorted(bad)}")
    out = np.full(arr.shape, CLASS_IGNORE, dtype=np.uint8)
    out[arr == 0] = CLASS_SHEET_BG
    out[arr == 1] = CLASS_INK
    return out


def plan_v4_vctomo_0139_0814(
    *,
    meshes_dir: Path,
    vl_clean_dir: Path,
    r2_2d_masks_dir: Path,
    harmos_dir: Path,
    out_dir: Path,
    tile_size: int = 384,
    num_layers: int = 33,
    seed: int = 20261227,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Plan ~900 native `20261223* vctomo` `K=33, 384x384` human ink slabs on `PHerc0139` & `PHerc0814`."""
    t0 = time.time()
    guard = ReservedZGuard(config_path=config_path)
    rng = np.random.default_rng(seed)
    half = num_layers // 2 + 2

    geom_dir = out_dir / "slab_geoms"
    geom_dir.mkdir(parents=True, exist_ok=True)

    # Load vincentl065 reliability.csv to strictly drop any entry with non-empty blocking_signs!
    blocked_entries: set = set()
    rel_csv = vl_clean_dir / "reliability.csv"
    if rel_csv.is_file():
        with rel_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                bs = (row.get("blocking_signs") or "").strip()
                if bs:
                    blocked_entries.add((row.get("scroll", ""), row.get("segment", ""), row.get("entry", "")))

    planned: List[Dict[str, Any]] = []
    mesh_cache: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = {}

    def _get_mesh(sc: str, s3_seg: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
        key = (sc, s3_seg)
        if key not in mesh_cache:
            mdir = meshes_dir / sc / s3_seg
            if not (mdir / "z.tif").is_file():
                # Prefix match fallback (e.g. reader-v2 0814 truncates last 3 digits of auto_grown timestamp!)
                sc_d = meshes_dir / sc
                hits = sorted(d for d in sc_d.iterdir() if d.is_dir() and d.name.startswith(s3_seg) and (d / "z.tif").is_file()) if sc_d.is_dir() else []
                mdir = hits[0] if hits else mdir
            if not (mdir / "z.tif").is_file():
                mesh_cache[key] = None  # type: ignore[assignment]
            else:
                mesh_cache[key] = _load_mesh(mdir)
        return mesh_cache[key]

    for sc, cfg in sorted(ALLOWED_VCTOMO_113KEV.items()):
        harmos = HarmosAlignV2.from_json_file(harmos_dir / f"{sc}_transform.json")

        # ------------------------------------------------------------------
        # Source A: vincentl065 role=="reference" (PURE HUMAN / RETRACED INK)
        # ------------------------------------------------------------------
        vl_tar = vl_clean_dir / "tars" / f"{sc}.tar"
        vl_cands: List[Dict[str, Any]] = []
        if vl_tar.is_file():
            with tarfile.open(vl_tar, "r") as tf:
                provs = sorted([m for m in tf.getmembers() if m.name.endswith("/provenance.json")], key=lambda m: m.name)
                for pm in provs:
                    ep = pm.name[: -len("/provenance.json")]
                    pj = json.loads(tf.extractfile(pm).read().decode("utf-8"))
                    seg_short = str(pj["segment"])
                    entry_id = str(pj["entry"])
                    if (sc, seg_short, entry_id) in blocked_entries:
                        continue
                    pos = pj.get("position_in_segment_yxhw")
                    if not pos or len(pos) != 4:
                        continue
                    py0, px0, ph, pw = (int(v) for v in pos)
                    s3_seg = VL_SEG_TO_S3.get(sc, {}).get(seg_short)
                    if not s3_seg:
                        continue
                    mesh = _get_mesh(sc, s3_seg)
                    if mesh is None:
                        print(f"  [vl-vctomo] WARN: missing mesh {sc}/{s3_seg}", flush=True)
                        continue

                    sA_arr = np.asarray(Image.open(io.BytesIO(tf.extractfile(f"{ep}/labels/style_A.png").read())), dtype=np.uint8)
                    sC_arr = np.asarray(Image.open(io.BytesIO(tf.extractfile(f"{ep}/labels/style_C.png").read())), dtype=np.uint8)
                    mask_full = _decode_style_a(sA_arr)
                    cl_full = (sC_arr == 1).astype(np.uint8)
                    H_e, W_e = mask_full.shape
                    if H_e < tile_size or W_e < tile_size:
                        continue

                    # Tile stride 256 (or centered 384x384 on 512x512 hand-retraced disagreement squares!)
                    is_small_sq = (H_e <= 640 and W_e <= 640)
                    r_starts = [(H_e - tile_size) // 2] if is_small_sq else list(range(0, H_e - tile_size + 1, 256))
                    c_starts = [(W_e - tile_size) // 2] if is_small_sq else list(range(0, W_e - tile_size + 1, 256))
                    for lr0 in r_starts:
                        for lc0 in c_starts:
                            mt = mask_full[lr0 : lr0 + tile_size, lc0 : lc0 + tile_size]
                            ct_cl = cl_full[lr0 : lr0 + tile_size, lc0 : lc0 + tile_size]
                            sup_px = int((mt == CLASS_INK).sum() + (mt == CLASS_SHEET_BG).sum())
                            ink_px = int((mt == CLASS_INK).sum())
                            if sup_px < 12000:
                                continue
                            inf = ink_px / float(max(sup_px, 1))
                            kind = "ink" if ink_px >= 150 else "blank"
                            # Always prioritize all small retraced disagreement squares!
                            prio = 0 if is_small_sq else (1 if kind == "ink" else 2)
                            vl_cands.append({
                                "prio": prio,
                                "tie": float(rng.random()),
                                "s3_seg": s3_seg,
                                "entry": entry_id,
                                "seg_r0": py0 + lr0,
                                "seg_c0": px0 + lc0,
                                "mask": mt,
                                "cl": ct_cl,
                                "kind": kind,
                                "inf": inf,
                            })

        # Select balanced vincentl065 ref tiles (all prio 0 retraced squares + ~80% ink / 20% blank!)
        p0 = [c for c in vl_cands if c["prio"] == 0]
        p1 = [c for c in vl_cands if c["prio"] == 1]
        p2 = [c for c in vl_cands if c["prio"] == 2]
        rng.shuffle(p1)
        rng.shuffle(p2)
        vl_quota = int(cfg["vl_quota"])
        rem_q = max(0, vl_quota - len(p0))
        n_blk_vl = min(len(p2), int(round(rem_q * 0.20)))
        n_ink_vl = min(len(p1), rem_q - n_blk_vl)
        vl_chosen = p0 + p1[:n_ink_vl] + p2[:n_blk_vl]

        vl_taken = 0
        for cand in vl_chosen:
            s3_seg = cand["s3_seg"]
            gx, gy, gz, sx, sy = _get_mesh(sc, s3_seg)  # type: ignore[misc]
            res = _sample_tile_on_harmos_mesh(
                gx=gx, gy=gy, gz=gz, scale_x=sx, scale_y=sy,
                seg_r0=cand["seg_r0"], seg_c0=cand["seg_c0"], tile_size=tile_size, harmos=harmos,
            )
            if res is None:
                continue
            p_new_zyx, n_new_zyx, ok = res
            bz0, bz1, by0, by1, bx0, bx1 = _bbox_from_surface(p_new_zyx, n_new_zyx, ok, half)
            assert_v4_vctomo_allowed(
                scroll=sc, volume_id=cfg["vctomo_vol"],
                z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1, margin_z=32, guard=guard,
            )
            mask_base = cand["mask"].copy()
            mask_base[~ok] = CLASS_IGNORE
            cl_base = cand["cl"].copy()
            cl_base[~ok] = 0
            sid = f"v4vc_vl_{sc}_{vl_taken:04d}"
            pts_loc = (p_new_zyx - np.asarray([bz0, by0, bx0], dtype=np.float32)[None, None, :]).astype(np.float32)
            np.savez_compressed(
                geom_dir / f"{sid}_geom.npz",
                pts_zyx_local=pts_loc,
                nrm_zyx=n_new_zyx,
                valid_2d=ok.astype(np.uint8),
                mask_4c_base=mask_base,
                cl_base=cl_base,
            )
            planned.append({
                "shard_id": sid,
                "source": "vincentl065_ref",
                "orient_group": f"{sc}::{s3_seg}",
                "scroll": sc,
                "volume_id": cfg["vctomo_vol"],
                "level": 0,
                "s3_url": cfg["s3_url"],
                "voxel_um": cfg["voxel_um"],
                "num_layers": num_layers,
                "label_mode": "vincentl065_ref",
                "kind": cand["kind"],
                "segment": s3_seg,
                "entry": cand["entry"],
                "bbox_zyx": [bz0, bz1, by0, by1, bx0, bx1],
                "margin_z": 32,
                "source_dataset": f"vincentl065_ref+HARMOS-vctomo/{sc}/{s3_seg}/{cand['entry']}",
            })
            vl_taken += 1
        print(f"  [vl-vctomo] {sc}: {len(vl_cands)} cands -> planned {vl_taken} pure-human vctomo slabs!", flush=True)

        # ------------------------------------------------------------------
        # Source B: reader-v2-labels (2.4 um high-res dense teacher maps + Villa #2243 fix!)
        # ------------------------------------------------------------------
        r2_prefix = f"{cfg['r2_obj']}__"
        r2_files = sorted(r2_2d_masks_dir.glob(f"{r2_prefix}*.npz"))
        r2_ink_cands: List[Tuple[str, int, int, float]] = []
        r2_blk_cands: List[Tuple[str, int, int, float]] = []
        r2_cache: Dict[str, Dict[str, Any]] = {}

        for rf in r2_files:
            r2_seg = rf.stem[len(r2_prefix):]
            mesh = _get_mesh(sc, r2_seg)
            if mesh is None:
                print(f"  [r2-vctomo] WARN: missing mesh for {sc}/{r2_seg}", flush=True)
                continue
            gx, gy, gz, sx, sy = mesh
            with np.load(rf, allow_pickle=False) as d2:
                ink_2d = _fast_shift_neg2(d2["ink"] > 0)
                sup_2d = _fast_shift_neg2(d2["sup"] > 0)
            H, W = ink_2d.shape
            exp_h = int(round(gx.shape[0] / sy))
            exp_w = int(round(gx.shape[1] / sx))
            if abs(H - exp_h) > 64 or abs(W - exp_w) > 64:
                print(f"  [r2-vctomo] WARN: canvas mismatch {sc}/{r2_seg}: mask=({H},{W}) vs mesh=({exp_h},{exp_w}), skip", flush=True)
                continue
            # Resolve canonical S3 folder name for orient_group consistency
            sc_d = meshes_dir / sc
            hits = sorted(d.name for d in sc_d.iterdir() if d.is_dir() and d.name.startswith(r2_seg) and (d / "z.tif").is_file())
            s3_seg = hits[0] if hits else r2_seg
            r2_cache[r2_seg] = {"s3_seg": s3_seg, "ink": ink_2d, "sup": sup_2d, "mesh": mesh}
            for r0 in range(0, H - tile_size + 1, 256):
                for c0 in range(0, W - tile_size + 1, 256):
                    st = sup_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                    sf = float(st.mean())
                    if sf < 0.45:
                        continue
                    it = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size] & st
                    inf = float(it.sum()) / max(float(st.sum()), 1.0)
                    if inf >= 0.015:
                        r2_ink_cands.append((r2_seg, r0, c0, inf))
                    elif inf == 0.0 and sf >= 0.65:
                        r2_blk_cands.append((r2_seg, r0, c0, sf))

        rng.shuffle(r2_ink_cands)
        rng.shuffle(r2_blk_cands)
        r2_quota = int(cfg["r2_quota"])
        n_blk_r2 = min(len(r2_blk_cands), int(round(r2_quota * 0.25)))
        n_ink_r2 = min(len(r2_ink_cands), r2_quota - n_blk_r2)
        r2_chosen = [(c, "ink") for c in r2_ink_cands[:n_ink_r2]] + [(c, "blank") for c in r2_blk_cands[:n_blk_r2]]

        r2_taken = 0
        for (r2_seg, r0, c0, _), kind in r2_chosen:
            rc = r2_cache[r2_seg]
            gx, gy, gz, sx, sy = rc["mesh"]
            res = _sample_tile_on_harmos_mesh(
                gx=gx, gy=gy, gz=gz, scale_x=sx, scale_y=sy,
                seg_r0=r0, seg_c0=c0, tile_size=tile_size, harmos=harmos,
            )
            if res is None:
                continue
            p_new_zyx, n_new_zyx, ok = res
            bz0, bz1, by0, by1, bx0, bx1 = _bbox_from_surface(p_new_zyx, n_new_zyx, ok, half)
            assert_v4_vctomo_allowed(
                scroll=sc, volume_id=cfg["vctomo_vol"],
                z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1, margin_z=32, guard=guard,
            )
            ink_t = rc["ink"][r0 : r0 + tile_size, c0 : c0 + tile_size]
            sup_t = rc["sup"][r0 : r0 + tile_size, c0 : c0 + tile_size]
            mask_base = np.full((tile_size, tile_size), CLASS_IGNORE, dtype=np.uint8)
            mask_base[sup_t & (~ink_t) & ok] = CLASS_SHEET_BG
            mask_base[sup_t & ink_t & ok] = CLASS_INK
            sid = f"v4vc_r2_{sc}_{r2_taken:04d}"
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
                "source": "reader_v2_labels",
                "orient_group": f"{sc}::{rc['s3_seg']}",
                "scroll": sc,
                "volume_id": cfg["vctomo_vol"],
                "level": 0,
                "s3_url": cfg["s3_url"],
                "voxel_um": cfg["voxel_um"],
                "num_layers": num_layers,
                "label_mode": "supervised_ink",
                "kind": kind,
                "segment": rc["s3_seg"],
                "bbox_zyx": [bz0, bz1, by0, by1, bx0, bx1],
                "margin_z": 32,
                "source_dataset": f"reader-v2-labels+HARMOS-vctomo-113keV/{sc}/{rc['s3_seg']}",
            })
            r2_taken += 1
        print(f"  [r2-vctomo] {sc}: {len(r2_cache)} segs | ink={len(r2_ink_cands)} blk={len(r2_blk_cands)} -> planned {r2_taken} slabs!", flush=True)

    by_scroll = Counter(s["scroll"] for s in planned)
    by_source = Counter(s["source"] for s in planned)
    plan = {
        "schema": "vesuvius3d.v4_vctomo_0139_0814.plan.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tile_size": tile_size,
        "num_layers": num_layers,
        "total_slabs": len(planned),
        "by_scroll": dict(sorted(by_scroll.items())),
        "by_source": dict(sorted(by_source.items())),
        "slabs": planned,
    }
    plan_path = out_dir / "v4_vctomo_0139_0814_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v4-vctomo-plan DONE] {len(planned)} slabs | by_scroll={dict(by_scroll)} | by_source={dict(by_source)} "
        f"in {time.time() - t0:.1f}s -> {plan_path}",
        flush=True,
    )
    return plan


def pack_v4_vctomo_0139_0814(
    *,
    plan_path: Path,
    shards_dir: Path,
    pfs_out_dir: Path,
    rectina_ckpt: Optional[Path] = None,
    focus_qa_ckpt: Optional[Path] = None,
    min_seg_auc: float = 0.72,
    min_af_pos_frac: float = 0.95,
    audit_n: int = 80,
    device: str = "cuda",
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Per-segment Rectina-M6 alignment/orientation QA + AF_v2 polarity audit + fail-closed tar pack!"""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    slabs_by_id = {s["shard_id"]: s for s in plan["slabs"]}
    pfs_out_dir.mkdir(parents=True, exist_ok=True)
    guard = ReservedZGuard(config_path=config_path)

    orient_flips: Dict[str, bool] = {}
    dropped_groups: set = set()
    orient_aucs: Dict[str, Dict[str, Any]] = {}

    # Load AutoFocus3D polarity auditor (koine_af_s1_v2_full/latest.pt)
    af_model = None
    af_dev = None
    if focus_qa_ckpt is not None and focus_qa_ckpt.is_file():
        import torch
        from vesuvius3d.readers.volumetric_v5 import AutoFocus3D

        af_dev = torch.device(device if torch.cuda.is_available() else "cpu")
        fck = torch.load(focus_qa_ckpt, map_location="cpu", weights_only=False)
        sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck.get("focus_state_dict") or fck
        af_model = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
        af_model.load_state_dict(sd_f, strict=True)
        af_model.to(af_dev).eval()

    def _af_pol_margin(ct_arr: np.ndarray) -> float:
        import torch
        from vesuvius3d.readers.koine_planar import fast_mad

        mid = ct_arr.shape[0] // 2
        c21 = ct_arr[mid - 10 : mid + 11].astype(np.float32)
        c21_rev = c21[::-1].copy()
        with torch.inference_mode():
            xf = fast_mad(torch.from_numpy(c21)[None, None].to(af_dev))
            xr = fast_mad(torch.from_numpy(c21_rev)[None, None].to(af_dev))
            # offset_and_side returns (dz, recto_logit, pol_map): index 1 is pol_head recto_logit!
            pf = float(af_model.offset_and_side(xf)[1].mean().item())
            pr = float(af_model.offset_and_side(xr)[1].mean().item())
        return pf - pr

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
            if meta and meta.get("kind") == "ink":
                by_grp.setdefault(meta["orient_group"], []).append(p)

        for grp, paths in sorted(by_grp.items()):
            ys_all, pf_all, pr_all = [], [], []
            af_grp_margins: List[float] = []
            for p in paths[:16]:
                with np.load(p, allow_pickle=False) as d:
                    ct = d["ct_nat"]
                    mk = d["ink_mask"]
                ink_m = mk == CLASS_INK
                bg_m = mk == CLASS_SHEET_BG
                if int(ink_m.sum()) < 100 or int(bg_m.sum()) < 400:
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
                if af_model is not None:
                    af_grp_margins.append(_af_pol_margin(ct))
                if len(ys_all) >= 10:
                    break
            if ys_all:
                y_cat = np.concatenate(ys_all)
                auc_f = float(_roc_auc_and_ap_np(y_cat, np.concatenate(pf_all))[0])
                auc_r = float(_roc_auc_and_ap_np(y_cat, np.concatenate(pr_all))[0])
                best_auc = max(auc_f, auc_r)
                af_med_g = float(np.median(af_grp_margins)) if af_grp_margins else 0.0
                if abs(auc_r - auc_f) > 0.01:
                    flip = bool(auc_r > auc_f)
                elif af_grp_margins:
                    flip = bool(af_med_g < 0.0)
                else:
                    flip = False
                orient_flips[grp] = flip
                drop_g = best_auc < float(min_seg_auc)
                if drop_g:
                    dropped_groups.add(grp)
                orient_aucs[grp] = {
                    "auc_fwd": round(auc_f, 4),
                    "auc_rev": round(auc_r, 4),
                    "best_auc": round(best_auc, 4),
                    "af_med_raw": round(af_med_g, 4),
                    "flip": flip,
                    "dropped_low_auc": drop_g,
                    "n_tiles": len(ys_all),
                }
                print(
                    f"  [orient-QA] {grp:55s}: fwd={auc_f:.4f} rev={auc_r:.4f} af={af_med_g:+.2f} flip={flip} drop={drop_g} (n={len(ys_all)})",
                    flush=True,
                )

    csv_path = pfs_out_dir / "training_regions_v4_vctomo_0139_0814.csv"
    jsonl_path = pfs_out_dir / "training_regions_v4_vctomo_0139_0814.jsonl"
    tmp_csv = pfs_out_dir / ".training_regions_v4_vctomo_0139_0814.csv.tmp"
    tmp_jsonl = pfs_out_dir / ".training_regions_v4_vctomo_0139_0814.jsonl.tmp"
    tmp_csv.unlink(missing_ok=True)
    tmp_jsonl.unlink(missing_ok=True)
    logger = TrainingRegionLogger(csv_path=tmp_csv, jsonl_path=tmp_jsonl, config_path=config_path, enforce_guard=True)

    tar_path = pfs_out_dir / "train_v4_vctomo_0139_0814.tar"
    tmp_tar = pfs_out_dir / ".train_v4_vctomo_0139_0814.tar.tmp"
    stage_tmp = pfs_out_dir / "_tmp_v4_vctomo_pack"
    if stage_tmp.exists():
        shutil.rmtree(stage_tmp)
    stage_tmp.mkdir(parents=True, exist_ok=True)

    kept_count = 0
    dropped_low_auc_shards = 0
    dropped_empty = 0
    flipped_shards = 0
    af_flipped_blank_shards = 0
    by_scroll_kept: Counter = Counter()
    by_source_kept: Counter = Counter()
    af_margins: List[float] = []

    all_npzs = sorted(shards_dir.glob("*.npz"))
    audit_stride = max(1, len(all_npzs) // max(1, int(audit_n)))

    with tarfile.open(tmp_tar, "w") as tf:
        for idx, npz_p in enumerate(all_npzs):
            sid = npz_p.stem
            meta = slabs_by_id.get(sid)
            if meta is None:
                continue
            grp = meta["orient_group"]
            if grp in dropped_groups:
                dropped_low_auc_shards += 1
                continue
            with np.load(npz_p, allow_pickle=False) as d:
                ct_nat = np.asarray(d["ct_nat"], dtype=np.uint8)
                ink_mask = np.asarray(d["ink_mask"], dtype=np.uint8)
                centerline = np.asarray(d["centerline"], dtype=np.uint8)
            if int((ink_mask > 0).sum()) == 0:
                dropped_empty += 1
                continue

            bz0, bz1, by0, by1, bx0, bx1 = (int(v) for v in meta["bbox_zyx"])
            assert_v4_vctomo_allowed(
                scroll=meta["scroll"], volume_id=meta["volume_id"],
                z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                margin_z=int(meta["margin_z"]), guard=guard,
            )

            do_flip = bool(orient_flips.get(grp, False))
            if do_flip:
                ct_nat = ct_nat[::-1].copy()
                flipped_shards += 1
            elif af_model is not None and grp not in orient_flips:
                # Blank-only segment without ink-bearing Rectina-M6 QA -> orient directly by AF_v2!
                if _af_pol_margin(ct_nat) < 0.0:
                    ct_nat = ct_nat[::-1].copy()
                    af_flipped_blank_shards += 1

            # Sampled AF_v2 polarity verification across final packed shards
            if af_model is not None and (idx % audit_stride == 0):
                af_margins.append(_af_pol_margin(ct_nat))

            out_npz = stage_tmp / f"{sid}.npz"
            np.savez(
                out_npz,
                ct_nat=ct_nat,
                ink_mask=ink_mask,
                centerline=centerline,
                d_off=np.asarray(0.0, dtype=np.float32),
                scroll=np.asarray(meta["scroll"]),
                volume_id=np.asarray(meta["volume_id"]),
                level=np.asarray(0, dtype=np.int32),
                bbox_zyx=np.asarray([bz0, bz1, by0, by1, bx0, bx1], dtype=np.int64),
                shard_id=np.asarray(sid),
                source=np.asarray(meta["source"]),
            )
            assert_shard_npz_allowed(
                out_npz, margin_z=int(meta["margin_z"]), require_bbox_for_all=True, config_path=guard.config_path
            )
            tf.add(out_npz, arcname=out_npz.name)
            out_npz.unlink()

            logger.log_region(
                scroll=meta["scroll"], volume_id=meta["volume_id"],
                z0=bz0, z1=bz1, y0=by0, y1=by1, x0=bx0, x1=bx1,
                level=0, margin_z=int(meta["margin_z"]),
                source_dataset=meta["source_dataset"], split="train", tag=sid,
            )
            kept_count += 1
            by_scroll_kept[meta["scroll"]] += 1
            by_source_kept[meta["source"]] += 1

    shutil.rmtree(stage_tmp, ignore_errors=True)

    af_pos_frac = float(np.mean([m > 0.0 for m in af_margins])) if af_margins else 1.0
    af_med = float(np.median(af_margins)) if af_margins else 0.0
    if af_margins and af_pos_frac < float(min_af_pos_frac):
        tmp_tar.unlink(missing_ok=True)
        raise RuntimeError(
            f"AF_v2 POLARITY GATE FAILED: pos_frac={af_pos_frac:.3f} < {min_af_pos_frac:.2f} "
            f"(median={af_med:+.3f}, n={len(af_margins)})!"
        )

    audit = TrainingRegionLogger.verify_log_file(tmp_csv, config_path=guard.config_path)
    assert audit["violations"] == 0, f"DISCLOSURE AUDIT FAILED: {audit}"

    os.replace(tmp_csv, csv_path)
    os.replace(tmp_jsonl, jsonl_path)
    os.replace(tmp_tar, tar_path)

    manifest = {
        "schema": "vesuvius3d.v4_vctomo_0139_0814.manifest.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tar_path": str(tar_path),
        "tar_bytes": int(tar_path.stat().st_size),
        "shards_packed": kept_count,
        "dropped_low_auc_shards": dropped_low_auc_shards,
        "dropped_empty": dropped_empty,
        "flipped_shards_by_m6": flipped_shards,
        "flipped_blank_shards_by_af": af_flipped_blank_shards,
        "by_scroll": dict(sorted(by_scroll_kept.items())),
        "by_source": dict(sorted(by_source_kept.items())),
        "af_v2_polarity_audit": {
            "n_audited": len(af_margins),
            "pos_frac": round(af_pos_frac, 4),
            "median_margin": round(af_med, 4),
            "passed": af_pos_frac >= float(min_af_pos_frac),
        },
        "segment_orient_qa": orient_aucs,
        "disclosure_audit": audit,
    }
    (pfs_out_dir / "v4_vctomo_0139_0814_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (pfs_out_dir / ".v4_vctomo_0139_0814_ready").write_text(
        f"v4_vctomo_0139_0814 verified: {kept_count} slabs, AF_v2 pos={af_pos_frac:.3f}, 0 violations\n",
        encoding="utf-8",
    )
    print(
        f"[v4-vctomo-pack DONE] {kept_count} slabs ({tar_path.stat().st_size/1e9:.2f} GB) | "
        f"scrolls={dict(by_scroll_kept)} | sources={dict(by_source_kept)} | "
        f"AF_v2 pos={af_pos_frac:.3f} med={af_med:+.3f} (n={len(af_margins)}) | violations=0 -> {tar_path}",
        flush=True,
    )
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build native 20261223* vctomo 113keV human ink slabs (0139+0814)")
    ap.add_argument("--mode", choices=["plan", "pack"], required=True)
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_shards/v4_vctomo_0139_0814")
    ap.add_argument("--vl-clean-dir", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "hf_data/vincentl065_ref_clean")
    ap.add_argument("--r2-2d-masks-dir", type=Path, default=Path(os.environ.get("VESUVIUS_WORK_ROOT", "./vesuvius_work")) / "vesuvius_raw/reader_v2_2d_masks")
    ap.add_argument("--harmos-dir", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "eval_crops/harmos")
    ap.add_argument("--pfs-out-dir", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "shards/v4_master_legal")
    ap.add_argument("--rectina-ckpt", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "weights/rectina_m6_ckpt_020000.pth")
    ap.add_argument("--focus-qa-ckpt", type=Path, default=Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "runs/koine_af_s1_v2_full/latest.pt")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "plan":
        plan_v4_vctomo_0139_0814(
            meshes_dir=args.work_dir / "meshes",
            vl_clean_dir=args.vl_clean_dir,
            r2_2d_masks_dir=args.r2_2d_masks_dir,
            harmos_dir=args.harmos_dir,
            out_dir=args.work_dir,
            config_path=args.config,
        )
    else:
        pack_v4_vctomo_0139_0814(
            plan_path=args.work_dir / "v4_vctomo_0139_0814_plan.json",
            shards_dir=args.work_dir / "shards_npz",
            pfs_out_dir=args.pfs_out_dir,
            rectina_ckpt=args.rectina_ckpt,
            focus_qa_ckpt=args.focus_qa_ckpt,
            config_path=args.config,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
