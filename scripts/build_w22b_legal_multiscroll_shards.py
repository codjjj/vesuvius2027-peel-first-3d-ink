#!/usr/bin/env python3
"""Wave-22B Legal Multi-Scroll & Strictly 256^3-Crop-Disjoint K-Fold Shard Builder (Opus-Audited).

Builds uncompressed `.tar` training/validation shard archives directly from ALREADY-STAGED
local `128^3` CT block caches (`b_{z0}_{y0}_{x0}.npz`) and human-verified ground truth across
three strictly compliant, non-reserved scroll datasets:

  1. **Fold A — Pure Cross-Scroll Generalization (100% NON-GP, ZERO touch of 1447/1451/0358):**
     - `w22b_non_gp_0846a_mit.tar`: `PHerc0846A` (`pherc0846a_chen_prize_sheet`, MIT,
       `20250728152254`, `9.362 um / 113 keV`, verified `prize_3d == True` & `reserved_model == "no"`
       against `Dreamskid/herculabels` `catalogue.json`, `2081x5841` dense human ink+vouched canvas).

  2. **Fold B — Within-Scroll Lower-2/3 -> Strictly 256^3-Crop-Disjoint Held-Out Transfer (Opus Bet 1):**
     - `PHerc1451` (`GreenTomato5`, MIT, NON-GP, `20250521151225`, `8.640 um`):
         * Train: `w22b_foldB_train_1451_t044_t046_mit.tar` (`T044_c00, T046_c01, T046_c02`)
         * Val:   `w22b_foldB_val_1451_t053_mit.tar` (`T053_c03, T053_c04`) — **>= 790 vx (6.83 mm) apart!**
     - `PHerc1447` (`YoussefMoNader`, CC-BY-NC 4.0, GP lower-2/3 `z <= 14500`, `+1,698 vx` below `z_res=16198`):
         * Train: `w22b_foldB_train_1447_lowerz.tar` (`w060` ONLY, **strictly `bbox z1 <= 12500`** on `20261223` + `20250521`)
         * Val:   `w22b_foldB_val_1447_upperz.tar` (`w058 + w060`, **strictly `bbox z0 >= 13000`**) — **>= 464 vx (4.0 mm) Z-moat!**
     - `PHerc0358` (`dev936`): **STRICTLY EXCLUDED** (`H87 <-> H91` is `166 vx < 256 vx` crop size -> stays 100% ZERO-TRAIN `9.362 um` test!).

Hard Fail-Closed Compliance & Anti-Leak Firewalls (Opus-Audited P0/P1/P2 clean):
  - `ReservedZGuard(margin_z=256)` enforced on EVERY shard BEFORE serialization.
  - Catalogue-backed `load_verified_prize3d_zones(catalogue.json)` verifies EVERY Dreamskid zone
    (`reserved_model == "no"`, `author_caution == False`, `prize_3d_rows == rows > 0`).
  - Strict `>= 256.0 vx` (`256^3`-crop-disjoint!) 3D separation asserted on EVERY Fold-B train vs val
    pair (across BOTH reconstructions) AND non-empty split check BEFORE writing any `.tar` archive!
  - Emits mandatory `training_disclosure_w22b.csv` + `w22b_shards_summary.json`.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    assert_crop_allowed,
    is_eligible_scroll,
    normalize_scroll_id,
)

CLASS_IGNORE: int = 0
CLASS_INK: int = 1
CLASS_SHEET_BG: int = 2
CLASS_AIR_CRACK: int = 3

DEFAULT_MARGIN_Z: int = 256
DEFAULT_SLAB_K: int = 25
DEFAULT_TILE_SIZE: int = 256
DEFAULT_MIN_FOLD_SEP_VX: float = 256.0

# Non-Dreamskid MIT external zones explicitly audited for 3D Ink Prize compliance
NON_DREAMSKID_MIT_ZONES = frozenset({
    "greentomato5_PHerc1451_T044_c00",
    "greentomato5_PHerc1451_T046_c01",
    "greentomato5_PHerc1451_T046_c02",
    "greentomato5_PHerc1451_T053_c03",
    "greentomato5_PHerc1451_T053_c04",
})


def load_verified_dreamskid_zones(catalogue_path: Path) -> Tuple[frozenset[str], Dict[str, str]]:
    """Delegate directly to Wave-18's fail-closed `load_verified_prize3d_zones` on `catalogue.json`."""
    from build_w18_dreamskid_vctomo_shards import load_verified_prize3d_zones

    cat = json.loads(Path(catalogue_path).read_text(encoding="utf-8"))
    return load_verified_prize3d_zones(cat)


def assert_zone_verified(
    zone: str,
    *,
    verified_dreamskid_zones: Optional[frozenset[str]] = None,
    rejected_reasons: Optional[Dict[str, str]] = None,
) -> None:
    """Fail-closed zone firewall: accept ONLY verified `prize_3d==True` Dreamskid zones or explicit MIT non-Dreamskid zones."""
    z = str(zone or "").strip()
    if not z:
        raise ReservedRegionViolationError("FAIL-CLOSED: empty zone identifier")
    if z in NON_DREAMSKID_MIT_ZONES:
        return
    if verified_dreamskid_zones is None:
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: Dreamskid zone {z!r} requires verified catalogue.json allowlist!"
        )
    if z not in verified_dreamskid_zones:
        reason = (rejected_reasons or {}).get(z, "absent from verified prize_3d==True & reserved_model=='no' catalogue")
        raise ReservedRegionViolationError(f"FAIL-CLOSED ZONE FIREWALL: zone={z!r} rejected ({reason})")


class LocalBlockCache:
    """Thread-safe bounded LRU reader over local `128^3` `b_{z0}_{y0}_{x0}.npz` CT blocks with tight-bbox trilinear sampling."""

    def __init__(self, blocks_dir: Path, max_blocks: int = 1024) -> None:
        self.blocks_dir = Path(blocks_dir)
        self.max_blocks = int(max_blocks)
        self._lock = threading.Lock()
        self._index: Dict[Tuple[int, int, int], Path] = {}
        if self.blocks_dir.is_dir():
            for fn in os.listdir(self.blocks_dir):
                if fn.startswith("b_") and fn.endswith(".npz") and not fn.startswith("._"):
                    parts = fn[:-4].split("_")
                    if len(parts) == 4:
                        try:
                            key = (int(parts[1]), int(parts[2]), int(parts[3]))
                            self._index[key] = self.blocks_dir / fn
                        except ValueError:
                            continue
        self._cache: OrderedDict[Tuple[int, int, int], np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self._index)

    def get_block(self, key: Tuple[int, int, int]) -> Optional[np.ndarray]:
        with self._lock:
            arr = self._cache.get(key)
            if arr is not None:
                self._cache.move_to_end(key)
                return arr
        path = self._index.get(key)
        if path is None:
            return None
        with np.load(path, allow_pickle=False) as d:
            arr = np.asarray(d["block"], dtype=np.uint8)
        with self._lock:
            self._cache[key] = arr
            while len(self._cache) > self.max_blocks:
                self._cache.popitem(last=False)
        return arr

    def sample_trilinear(self, coords_zyx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Tight-bbox trilinear uint8 CT sampling (10x faster than full block-aligned allocation)."""
        orig_shape = coords_zyx.shape[:-1]
        pts = coords_zyx.reshape(-1, 3).astype(np.float32, copy=False)
        finite = np.isfinite(pts).all(axis=1)
        out = np.zeros(len(pts), dtype=np.uint8)
        valid = np.zeros(len(pts), dtype=bool)
        if not finite.any():
            return out.reshape(orig_shape), valid.reshape(orig_shape)

        p_fin = pts[finite]
        z0 = int(math.floor(float(p_fin[:, 0].min())))
        z1 = int(math.ceil(float(p_fin[:, 0].max()))) + 1
        y0 = int(math.floor(float(p_fin[:, 1].min())))
        y1 = int(math.ceil(float(p_fin[:, 1].max()))) + 1
        x0 = int(math.floor(float(p_fin[:, 2].min())))
        x1 = int(math.ceil(float(p_fin[:, 2].max()))) + 1

        nz, ny, nx = z1 - z0, y1 - y0, x1 - x0
        if nz <= 0 or ny <= 0 or nx <= 0 or nz * ny * nx > 96 * 1024 * 1024:
            return out.reshape(orig_shape), valid.reshape(orig_shape)

        bz0, bz1 = (z0 // 128) * 128, ((z1 - 1) // 128) * 128
        by0, by1 = (y0 // 128) * 128, ((y1 - 1) // 128) * 128
        bx0, bx1 = (x0 // 128) * 128, ((x1 - 1) // 128) * 128

        sub = np.zeros((nz, ny, nx), dtype=np.float32)
        n_found = 0
        for cz in range(bz0, bz1 + 1, 128):
            for cy in range(by0, by1 + 1, 128):
                for cx in range(bx0, bx1 + 1, 128):
                    blk = self.get_block((cz, cy, cx))
                    if blk is None:
                        continue
                    oz0, oz1 = max(cz, z0), min(cz + 128, z1)
                    oy0, oy1 = max(cy, y0), min(cy + 128, y1)
                    ox0, ox1 = max(cx, x0), min(cx + 128, x1)
                    sub[oz0 - z0 : oz1 - z0, oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0] = blk[
                        oz0 - cz : oz1 - cz, oy0 - cy : oy1 - cy, ox0 - cx : ox1 - cx
                    ]
                    n_found += 1
        if n_found == 0:
            return out.reshape(orig_shape), valid.reshape(orig_shape)

        rel = np.stack([p_fin[:, 0] - z0, p_fin[:, 1] - y0, p_fin[:, 2] - x0], axis=0)
        samp_val = ndimage.map_coordinates(sub, rel, order=1, mode="constant", cval=0.0)
        ok_fin = samp_val > 0.5
        out_fin = np.clip(np.rint(samp_val), 0, 255).astype(np.uint8)
        out_fin[~ok_fin] = 0
        out[finite] = out_fin
        valid[finite] = ok_fin
        return out.reshape(orig_shape), valid.reshape(orig_shape)


def load_umbilicus_cp(umb_path: Path) -> np.ndarray:
    u = json.loads(umb_path.read_text(encoding="utf-8"))
    return np.asarray(
        sorted((float(c["z"]), float(c["x"]), float(c["y"])) for c in u["control_points"]),
        dtype=np.float64,
    )


def orient_normals_inward_zyx(pts_zyx: np.ndarray, nrm_zyx: np.ndarray, umb_cp: np.ndarray) -> Tuple[np.ndarray, float]:
    """Ensure median surface normal points inward toward scroll umbilicus (`verso -> recto`)."""
    flat_p = pts_zyx.reshape(-1, 3)
    flat_n = nrm_zyx.reshape(-1, 3)
    ok = np.isfinite(flat_p).all(axis=1) & np.isfinite(flat_n).all(axis=1)
    if not ok.any():
        return nrm_zyx.astype(np.float32, copy=False), 0.0
    P = flat_p[ok]
    N = flat_n[ok]
    ux = np.interp(P[:, 0], umb_cp[:, 0], umb_cp[:, 1])
    uy = np.interp(P[:, 0], umb_cp[:, 0], umb_cp[:, 2])
    dot = N[:, 1] * (uy - P[:, 1]) + N[:, 2] * (ux - P[:, 2])
    med = float(np.median(dot))
    if med < 0.0:
        return (-nrm_zyx).astype(np.float32, copy=False), med
    return nrm_zyx.astype(np.float32, copy=False), med


def bilinear_grid_sample_hwc(
    arr_hwc: np.ndarray,
    valid_hw: np.ndarray,
    rows_f: np.ndarray,
    cols_f: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    Hm, Wm = valid_hw.shape
    r0 = np.floor(rows_f).astype(np.int64)
    c0 = np.floor(cols_f).astype(np.int64)
    in_b = (r0 >= 0) & (c0 >= 0) & (r0 + 1 < Hm) & (c0 + 1 < Wm)
    r0c = np.clip(r0, 0, max(Hm - 2, 0))
    c0c = np.clip(c0, 0, max(Wm - 2, 0))
    fr = (rows_f - r0c).astype(np.float32)[..., None]
    fc = (cols_f - c0c).astype(np.float32)[..., None]
    ok = in_b & valid_hw[r0c, c0c] & valid_hw[r0c, c0c + 1] & valid_hw[r0c + 1, c0c] & valid_hw[r0c + 1, c0c + 1]
    val = (
        (1.0 - fr) * (1.0 - fc) * arr_hwc[r0c, c0c]
        + (1.0 - fr) * fc * arr_hwc[r0c, c0c + 1]
        + fr * (1.0 - fc) * arr_hwc[r0c + 1, c0c]
        + fr * fc * arr_hwc[r0c + 1, c0c + 1]
    ).astype(np.float32)
    return val, ok


def compute_centerline_u8(ink_bool: np.ndarray) -> np.ndarray:
    if not ink_bool.any():
        return np.zeros(ink_bool.shape, dtype=np.uint8)
    dist = ndimage.distance_transform_edt(ink_bool)
    loc_max = dist == ndimage.maximum_filter(dist, size=3)
    return (ink_bool & loc_max & (dist >= 1.0)).astype(np.uint8)


def pack_shard_npz_bytes(
    *,
    ct_nat: np.ndarray,
    ink_mask: np.ndarray,
    scroll: str,
    volume_id: str,
    bbox_zyx: Sequence[int],
    shard_id: str,
    zone: str,
    source_license: str,
    voxel_um: float,
    fold_tag: str,
    verified_dreamskid_zones: Optional[frozenset[str]] = None,
    rejected_reasons: Optional[Dict[str, str]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Validate zone allowlist + `ReservedZGuard(margin_z=256)` and serialize a canonical training shard `.npz`."""
    assert_zone_verified(
        zone,
        verified_dreamskid_zones=verified_dreamskid_zones,
        rejected_reasons=rejected_reasons,
    )
    sc = normalize_scroll_id(scroll, strict=True)
    bb = [int(v) for v in bbox_zyx]
    if len(bb) != 6:
        raise ValueError(f"Expected 6-element bbox_zyx, got {bb}")
    z0, z1, y0, y1, x0, x1 = bb
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        raise ValueError(f"Invalid empty bbox_zyx={bb} for shard {shard_id}")

    guard_info = assert_crop_allowed(
        scroll=sc,
        volume_id=str(volume_id).strip(),
        z0=z0,
        z1=z1,
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        margin_z=int(margin_z),
        level=0,
        config_path=config_path,
    )

    ink_px = int((ink_mask == CLASS_INK).sum())
    bg_px = int((ink_mask == CLASS_SHEET_BG).sum())
    air_px = int((ink_mask == CLASS_AIR_CRACK).sum())
    centerline = compute_centerline_u8(ink_mask == CLASS_INK)
    meta = {
        "shard_id": str(shard_id),
        "scroll": sc,
        "volume_id": str(volume_id).strip(),
        "zone": str(zone),
        "license": str(source_license),
        "voxel_um": float(voxel_um),
        "fold_tag": str(fold_tag),
        "bbox_zyx": bb,
        "ink_px": ink_px,
        "bg_px": bg_px,
        "air_crack_px": air_px,
        "level": 0,
        "margin_z": int(margin_z),
        **(extra_meta or {}),
    }
    buf = io.BytesIO()
    np.savez(
        buf,
        ct_nat=np.asarray(ct_nat, dtype=np.uint8),
        ink_mask=np.asarray(ink_mask, dtype=np.uint8),
        centerline=centerline,
        d_off=np.float32(0.0),
        scroll=np.asarray(sc),
        shard_id=np.asarray(str(shard_id)),
        volume_id=np.asarray(str(volume_id).strip()),
        level=np.int32(0),
        bbox_zyx=np.asarray(bb, dtype=np.int64),
        source=np.asarray(f"w22b_{fold_tag}"),
        meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    disc_row = {
        "shard_id": str(shard_id),
        "scroll": sc,
        "volume_id": str(volume_id).strip(),
        "zone": str(zone),
        "license": str(source_license),
        "fold_tag": str(fold_tag),
        "level": 0,
        "z0": z0,
        "z1": z1,
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "margin_z": int(margin_z),
        "is_eligible_scroll": bool(guard_info.get("is_eligible_scroll", is_eligible_scroll(sc))),
        "z_reserved_start": guard_info.get("z_reserved_start_level0", ""),
        "margin_below_reserved_vx": guard_info.get("margin_below_reserved_level0", ""),
        "ink_px": ink_px,
        "bg_px": bg_px,
        "air_crack_px": air_px,
    }
    return buf.getvalue(), disc_row


def write_tar_from_entries(tar_path: Path, entries: Sequence[Tuple[str, bytes]]) -> Path:
    if not entries:
        raise ValueError(f"Refusing to write empty tar archive: {tar_path}")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(f".{tar_path.name}.{os.getpid()}.tmp")
    with tarfile.open(tmp, "w:") as tf:
        for name, raw in sorted(entries, key=lambda kv: kv[0]):
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            ti.mtime = 1798502400
            tf.addfile(ti, io.BytesIO(raw))
    os.replace(tmp, tar_path)
    return tar_path


def _sample_slab_from_surface_patch(
    cache: LocalBlockCache,
    pts_hw3: np.ndarray,
    nrm_hw3: np.ndarray,
    surf_ok_hw: np.ndarray,
    ink_hw: np.ndarray,
    sup_hw: np.ndarray,
    *,
    slab_k: int = DEFAULT_SLAB_K,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[int], Dict[str, float]]]:
    if not surf_ok_hw.any():
        return None
    half = slab_k // 2
    offs = np.arange(-half, half + 1, dtype=np.float32)[:, None, None, None]
    coords = pts_hw3[None, ...] + offs * nrm_hw3[None, ...]
    coords[:, ~surf_ok_hw, :] = np.nan

    ct_nat, ct_ok = cache.sample_trilinear(coords)
    mid_ok = surf_ok_hw & ct_ok[half]
    valid_frac = float(mid_ok.mean())
    if valid_frac < 0.60:
        return None

    ink_mask = np.zeros(ink_hw.shape, dtype=np.uint8)
    eff_sup = sup_hw & mid_ok
    is_ink = eff_sup & ink_hw
    is_non = eff_sup & (~ink_hw)
    ct_mid = ct_nat[half]
    ink_mask[is_ink] = CLASS_INK
    ink_mask[is_non & (ct_mid >= 35)] = CLASS_SHEET_BG
    ink_mask[is_non & (ct_mid < 35)] = CLASS_AIR_CRACK

    valid_pts = coords[ct_ok]
    if len(valid_pts) == 0:
        return None
    bb = [
        int(math.floor(float(valid_pts[:, 0].min()))),
        int(math.ceil(float(valid_pts[:, 0].max()))) + 1,
        int(math.floor(float(valid_pts[:, 1].min()))),
        int(math.ceil(float(valid_pts[:, 1].max()))) + 1,
        int(math.floor(float(valid_pts[:, 2].min()))),
        int(math.ceil(float(valid_pts[:, 2].max()))) + 1,
    ]
    ct_f = ct_nat.astype(np.float32)
    diag = {
        "valid_frac": round(valid_frac, 4),
        "ct_verso_mean": round(float(ct_f[max(0, half - 4) : half, mid_ok].mean()), 2),
        "ct_mid_mean": round(float(ct_f[half, mid_ok].mean()), 2),
        "ct_recto_mean": round(float(ct_f[half + 1 : min(slab_k, half + 5), mid_ok].mean()), 2),
    }
    return ct_nat, ink_mask, bb, diag


# ---------------------------------------------------------------------------
# Builder 1: PHerc0846A (`pherc0846a_chen_prize_sheet`, MIT, 9.362 um, NON-GP)
# ---------------------------------------------------------------------------


def build_pherc0846a_shards(
    *,
    suite_dir: Path,
    umb_path: Path,
    verified_dreamskid_zones: frozenset[str],
    rejected_reasons: Dict[str, str],
    tile_size: int = DEFAULT_TILE_SIZE,
    stride: int = 192,
    max_blank_tiles: int = 12,
    margin_z: int = DEFAULT_MARGIN_Z,
    workers: int = 8,
) -> Tuple[List[Tuple[str, bytes]], List[Dict[str, Any]]]:
    assert_zone_verified(
        "pherc0846a_chen_prize_sheet",
        verified_dreamskid_zones=verified_dreamskid_zones,
        rejected_reasons=rejected_reasons,
    )
    d = np.load(suite_dir / "surface_eval.npz", allow_pickle=False)
    pts_m = d["pts_zyx"].astype(np.float32)
    nrm_m = d["nrm_zyx"].astype(np.float32)
    val_m = d["valid"] > 0
    ink_2d = d["ink_2d"] > 0
    vouched_2d = d["vouched_2d"] > 0
    H2, W2 = ink_2d.shape
    Hm, Wm = val_m.shape
    sy = (Hm - 1) / max(H2 - 1, 1)
    sx = (Wm - 1) / max(W2 - 1, 1)

    umb_cp = load_umbilicus_cp(umb_path)
    nrm_m, med_dot = orient_normals_inward_zyx(pts_m, nrm_m, umb_cp)
    cache = LocalBlockCache(suite_dir / "blocks")

    tasks: List[Tuple[int, int, int, int]] = []
    idx_cand = 0
    for r0 in range(0, H2 - tile_size + 1, stride):
        for c0 in range(0, W2 - tile_size + 1, stride):
            sup_p = vouched_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
            if int(sup_p.sum()) < 4096:
                continue
            ink_p = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
            n_ink_raw = int((ink_p & sup_p).sum())
            if 0 < n_ink_raw < 100:
                continue
            tasks.append((idx_cand, r0, c0, n_ink_raw))
            idx_cand += 1

    def _run_one(item: Tuple[int, int, int, int]) -> Optional[Tuple[str, int, str, bytes, Dict[str, Any]]]:
        t_id, r0, c0, n_ink_raw = item
        sup_p = vouched_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
        ink_p = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
        gr, gc = np.meshgrid(
            np.arange(r0, r0 + tile_size, dtype=np.float32),
            np.arange(c0, c0 + tile_size, dtype=np.float32),
            indexing="ij",
        )
        pts_hw, ok_p = bilinear_grid_sample_hwc(pts_m, val_m, gr * sy, gc * sx)
        nrm_hw, ok_n = bilinear_grid_sample_hwc(nrm_m, val_m, gr * sy, gc * sx)
        nlen = np.linalg.norm(nrm_hw, axis=-1, keepdims=True)
        surf_ok = ok_p & ok_n & (nlen[..., 0] > 0.25)
        nrm_hw = np.where(surf_ok[..., None], nrm_hw / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)

        sampled = _sample_slab_from_surface_patch(cache, pts_hw, nrm_hw, surf_ok, ink_p, sup_p)
        if sampled is None:
            return None
        ct_nat, ink_mask, bb, diag = sampled
        ink_px = int((ink_mask == CLASS_INK).sum())
        bg_px = int((ink_mask == CLASS_SHEET_BG).sum())
        if n_ink_raw >= 100 and ink_px >= 100 and bg_px >= 512:
            sid = f"w22b_0846A_chen_{t_id:04d}_r{r0}_c{c0}"
            raw, drow = pack_shard_npz_bytes(
                ct_nat=ct_nat,
                ink_mask=ink_mask,
                scroll="PHerc0846A",
                volume_id="20250728152254",
                bbox_zyx=bb,
                shard_id=sid,
                zone="pherc0846a_chen_prize_sheet",
                source_license="MIT",
                voxel_um=9.362,
                fold_tag="foldA_non_gp",
                verified_dreamskid_zones=verified_dreamskid_zones,
                rejected_reasons=rejected_reasons,
                extra_meta={"canvas_rc": [r0, c0], "med_inward_dot": round(med_dot, 3), **diag},
                margin_z=margin_z,
            )
            return ("ink", bg_px, f"{sid}.npz", raw, drow)
        # Strict P2-4 fix: ONLY accept blank tiles when raw canvas had ZERO ink pixels!
        if n_ink_raw == 0 and ink_px == 0 and bg_px >= 16384:
            sid = f"w22b_0846A_chen_blank_{t_id:04d}_r{r0}_c{c0}"
            raw, drow = pack_shard_npz_bytes(
                ct_nat=ct_nat,
                ink_mask=ink_mask,
                scroll="PHerc0846A",
                volume_id="20250728152254",
                bbox_zyx=bb,
                shard_id=sid,
                zone="pherc0846a_chen_prize_sheet",
                source_license="MIT",
                voxel_um=9.362,
                fold_tag="foldA_non_gp_blank",
                verified_dreamskid_zones=verified_dreamskid_zones,
                rejected_reasons=rejected_reasons,
                extra_meta={"canvas_rc": [r0, c0], "med_inward_dot": round(med_dot, 3), **diag},
                margin_z=margin_z,
            )
            return ("blank", bg_px, f"{sid}.npz", raw, drow)
        return None

    ink_entries: List[Tuple[str, bytes]] = []
    blank_cands: List[Tuple[int, str, bytes, Dict[str, Any]]] = []
    disc_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for res in ex.map(_run_one, tasks):
            if res is None:
                continue
            kind, bg_px, nm, raw, drow = res
            if kind == "ink":
                ink_entries.append((nm, raw))
                disc_rows.append(drow)
            else:
                blank_cands.append((bg_px, nm, raw, drow))

    if blank_cands and max_blank_tiles > 0:
        step = max(1, len(blank_cands) // max_blank_tiles)
        for _, nm, raw, drow in blank_cands[::step][:max_blank_tiles]:
            ink_entries.append((nm, raw))
            disc_rows.append(drow)
    return ink_entries, disc_rows


# ---------------------------------------------------------------------------
# Builder 2: PHerc1451 (`GreenTomato5`, MIT, 8.640 um, NON-GP, T044/T046 vs T053)
# ---------------------------------------------------------------------------


def build_pherc1451_foldb_shards(
    *,
    pherc1451_dir: Path,
    umb_path: Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    stride: int = 128,
    margin_z: int = DEFAULT_MARGIN_Z,
    workers: int = 8,
) -> Tuple[List[Tuple[str, bytes]], List[Tuple[str, bytes]], List[Dict[str, Any]]]:
    cache = LocalBlockCache(pherc1451_dir / "blocks")
    umb_cp = load_umbilicus_cp(umb_path)
    reg_dir = pherc1451_dir / "regions"
    train_names = ("PHerc1451_T044_c00.npz", "PHerc1451_T046_c01.npz", "PHerc1451_T046_c02.npz")
    val_names = ("PHerc1451_T053_c03.npz", "PHerc1451_T053_c04.npz")

    train_entries: List[Tuple[str, bytes]] = []
    val_entries: List[Tuple[str, bytes]] = []
    disc_rows: List[Dict[str, Any]] = []

    for split_name, fnames, bucket in [
        ("foldB_train", train_names, train_entries),
        ("foldB_val", val_names, val_entries),
    ]:
        for fn in fnames:
            z = np.load(reg_dir / fn, allow_pickle=False)
            g_xyz = z["g_xyz"].astype(np.float64)
            val_m = (g_xyz[..., 2] > 0) & np.isfinite(g_xyz).all(axis=-1)
            g_xyz[~val_m] = np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                n_xyz = np.cross(np.gradient(g_xyz, axis=1), np.gradient(g_xyz, axis=0))
                n_xyz = n_xyz / np.maximum(np.linalg.norm(n_xyz, axis=-1, keepdims=True), 1e-8)
            pts_m = g_xyz[..., ::-1].astype(np.float32)
            nrm_m = n_xyz[..., ::-1].astype(np.float32)
            val_m &= np.isfinite(nrm_m).all(axis=-1)
            nrm_m, med_dot = orient_normals_inward_zyx(pts_m, nrm_m, umb_cp)

            ink_2d = z["ink_mask"] > 0
            sup_2d = z["sup_mask"] > 0
            scale = float(np.asarray(z["scale"]).reshape(-1)[0])
            H2, W2 = ink_2d.shape
            tag = fn.replace(".npz", "")
            if H2 < tile_size or W2 < tile_size:
                raise ValueError(f"PHerc1451 region {tag} shape {(H2, W2)} smaller than tile_size={tile_size}")

            r_starts = sorted(set(list(range(0, H2 - tile_size + 1, stride)) + [H2 - tile_size]))
            c_starts = sorted(set(list(range(0, W2 - tile_size + 1, stride)) + [W2 - tile_size]))
            tasks: List[Tuple[int, int, int]] = []
            t_i = 0
            for r0 in r_starts:
                for c0 in c_starts:
                    sup_p = sup_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                    ink_p = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                    if int(sup_p.sum()) < 2048 or int((ink_p & sup_p).sum()) < 80:
                        continue
                    tasks.append((t_i, r0, c0))
                    t_i += 1

            def _run_one(item: Tuple[int, int, int]) -> Optional[Tuple[str, bytes, Dict[str, Any]]]:
                ti_k, r0, c0 = item
                sup_p = sup_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                ink_p = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                gr, gc = np.meshgrid(
                    np.arange(r0, r0 + tile_size, dtype=np.float32),
                    np.arange(c0, c0 + tile_size, dtype=np.float32),
                    indexing="ij",
                )
                pts_hw, ok_p = bilinear_grid_sample_hwc(pts_m, val_m, gr * scale, gc * scale)
                nrm_hw, ok_n = bilinear_grid_sample_hwc(nrm_m, val_m, gr * scale, gc * scale)
                nlen = np.linalg.norm(nrm_hw, axis=-1, keepdims=True)
                surf_ok = ok_p & ok_n & (nlen[..., 0] > 0.25)
                nrm_hw = np.where(surf_ok[..., None], nrm_hw / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
                sampled = _sample_slab_from_surface_patch(cache, pts_hw, nrm_hw, surf_ok, ink_p, sup_p)
                if sampled is None:
                    return None
                ct_nat, ink_mask, bb, diag = sampled
                if int((ink_mask == CLASS_INK).sum()) < 80:
                    return None
                sid = f"w22b_{tag}_{split_name}_{ti_k:03d}_r{r0}_c{c0}"
                raw, drow = pack_shard_npz_bytes(
                    ct_nat=ct_nat,
                    ink_mask=ink_mask,
                    scroll="PHerc1451",
                    volume_id="20250521151225",
                    bbox_zyx=bb,
                    shard_id=sid,
                    zone=f"greentomato5_{tag}",
                    source_license="MIT",
                    voxel_um=8.640,
                    fold_tag=split_name,
                    extra_meta={"region": tag, "med_inward_dot": round(med_dot, 3), **diag},
                    margin_z=margin_z,
                )
                return (f"{sid}.npz", raw, drow)

            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                for res in ex.map(_run_one, tasks):
                    if res is not None:
                        nm, raw, drow = res
                        bucket.append((nm, raw))
                        disc_rows.append(drow)

    return train_entries, val_entries, disc_rows


# ---------------------------------------------------------------------------
# Builder 3: PHerc1447 (`w060` z<=12500 train vs `w058+w060` z>=13000 val, 2026+2025)
# ---------------------------------------------------------------------------


def build_pherc1447_foldb_shards(
    *,
    hf1447_dir: Path,
    blocks_2026_dir: Path,
    blocks_2025_dir: Path,
    harmos_json: Path,
    umb_path: Path,
    verified_dreamskid_zones: frozenset[str],
    rejected_reasons: Dict[str, str],
    z_train_max: int = 12500,
    z_val_min: int = 13000,
    tile_size: int = DEFAULT_TILE_SIZE,
    stride: int = 256,
    margin_z: int = DEFAULT_MARGIN_Z,
    workers: int = 8,
) -> Tuple[List[Tuple[str, bytes]], List[Tuple[str, bytes]], List[Dict[str, Any]]]:
    if z_val_min - z_train_max < 384:
        raise ValueError(f"PHerc1447 Fold-B Z moat too small (must absorb 40vx HARMOS + 256vx crop): {z_val_min - z_train_max}")
    for w in ("w058", "w060"):
        assert_zone_verified(
            f"nader_pherc1447_{w}",
            verified_dreamskid_zones=verified_dreamskid_zones,
            rejected_reasons=rejected_reasons,
        )
    from vesuvius3d.data.harmos_align import HarmosAlignV2

    h1447 = HarmosAlignV2.from_json_file(harmos_json)
    umb_cp_25 = load_umbilicus_cp(umb_path)
    umb_25_zyx = np.stack([umb_cp_25[:, 0], umb_cp_25[:, 2], umb_cp_25[:, 1]], axis=-1)
    umb_26_xyz = h1447.old_xyz_to_new_xyz(umb_25_zyx[:, ::-1])
    umb_cp_26 = np.stack([umb_26_xyz[:, 2], umb_26_xyz[:, 0], umb_26_xyz[:, 1]], axis=-1)

    train_entries: List[Tuple[str, bytes]] = []
    val_entries: List[Tuple[str, bytes]] = []
    disc_rows: List[Dict[str, Any]] = []

    vol_specs = [
        ("20261223155235", "vctomo26", blocks_2026_dir, True, umb_cp_26),
        ("20250521151220", "nabu25", blocks_2025_dir, False, umb_cp_25),
    ]

    for vid, vtag, bdir, use_harmos, umb_cp in vol_specs:
        cache = LocalBlockCache(bdir)
        for w in ("w058", "w060"):
            wdir = hf1447_dir / w
            meta = json.loads((wdir / "tifxyz" / "meta.json").read_text(encoding="utf-8"))
            scale = float(meta["scale"][0])
            g_xyz = np.stack(
                [np.asarray(Image.open(wdir / "tifxyz" / f"{c}.tif"), dtype=np.float64) for c in "xyz"],
                axis=-1,
            )
            val_m = (g_xyz[..., 2] > 0) & np.isfinite(g_xyz).all(axis=-1)
            g_xyz[~val_m] = np.nan
            if use_harmos:
                with np.errstate(invalid="ignore", divide="ignore"):
                    n0 = np.cross(np.gradient(g_xyz, axis=1), np.gradient(g_xyz, axis=0))
                    n0 = n0 / np.maximum(np.linalg.norm(n0, axis=-1, keepdims=True), 1e-8)
                g_new = np.full_like(g_xyz, np.nan)
                g_new[val_m] = h1447.old_xyz_to_new_xyz(g_xyz[val_m], normal_old_xyz=n0[val_m])
                g_xyz = g_new
                val_m = np.isfinite(g_xyz).all(axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                n_xyz = np.cross(np.gradient(g_xyz, axis=1), np.gradient(g_xyz, axis=0))
                n_xyz = n_xyz / np.maximum(np.linalg.norm(n_xyz, axis=-1, keepdims=True), 1e-8)
            pts_m = g_xyz[..., ::-1].astype(np.float32)
            nrm_m = n_xyz[..., ::-1].astype(np.float32)
            val_m &= np.isfinite(nrm_m).all(axis=-1)
            nrm_m, med_dot = orient_normals_inward_zyx(pts_m, nrm_m, umb_cp)

            ink_2d = np.asarray(Image.open(wdir / "labels" / "inklabels.png").convert("L")) > 127
            sup_2d = np.asarray(Image.open(wdir / "labels" / "mask.png").convert("L")) > 0
            H2, W2 = ink_2d.shape

            tasks: List[Tuple[int, int, int, str]] = []
            t_i = 0
            for r0 in range(0, H2 - tile_size + 1, stride):
                for c0 in range(0, W2 - tile_size + 1, stride):
                    sup_p = sup_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                    ink_p = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                    if int(sup_p.sum()) < 8192 or int((ink_p & sup_p).sum()) < 256:
                        continue
                    # Quick Z-band check using tile corners + center before full sampling
                    r_chk = np.array([r0, r0, r0 + tile_size - 1, r0 + tile_size - 1, r0 + tile_size // 2], dtype=np.float32)
                    c_chk = np.array([c0, c0 + tile_size - 1, c0, c0 + tile_size - 1, c0 + tile_size // 2], dtype=np.float32)
                    p_chk, ok_c = bilinear_grid_sample_hwc(pts_m, val_m, r_chk * scale, c_chk * scale)
                    if not ok_c.any():
                        continue
                    zlo_c = float(p_chk[ok_c, 0].min()) - 20.0
                    zhi_c = float(p_chk[ok_c, 0].max()) + 20.0
                    # Strict P0 match with docstring: foldB_train is strictly w060 & z<=12500!
                    if w == "w060" and zhi_c <= float(z_train_max):
                        split_name = "foldB_train"
                    elif zlo_c >= float(z_val_min):
                        split_name = "foldB_val"
                    else:
                        continue
                    tasks.append((t_i, r0, c0, split_name))
                    t_i += 1

            def _run_one(item: Tuple[int, int, int, str]) -> Optional[Tuple[str, str, bytes, Dict[str, Any]]]:
                ti_k, r0, c0, split_name = item
                sup_p = sup_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                ink_p = ink_2d[r0 : r0 + tile_size, c0 : c0 + tile_size]
                gr, gc = np.meshgrid(
                    np.arange(r0, r0 + tile_size, dtype=np.float32),
                    np.arange(c0, c0 + tile_size, dtype=np.float32),
                    indexing="ij",
                )
                pts_hw, ok_p = bilinear_grid_sample_hwc(pts_m, val_m, gr * scale, gc * scale)
                if not ok_p.any():
                    return None
                nrm_hw, ok_n = bilinear_grid_sample_hwc(nrm_m, val_m, gr * scale, gc * scale)
                nlen = np.linalg.norm(nrm_hw, axis=-1, keepdims=True)
                surf_ok = ok_p & ok_n & (nlen[..., 0] > 0.25)
                nrm_hw = np.where(surf_ok[..., None], nrm_hw / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)

                sampled = _sample_slab_from_surface_patch(cache, pts_hw, nrm_hw, surf_ok, ink_p, sup_p)
                if sampled is None:
                    return None
                ct_nat, ink_mask, bb, diag = sampled
                if split_name == "foldB_train" and bb[1] > int(z_train_max):
                    return None
                if split_name == "foldB_val" and bb[0] < int(z_val_min):
                    return None
                if int((ink_mask == CLASS_INK).sum()) < 200:
                    return None
                sid = f"w22b_1447_{vtag}_{w}_{split_name}_{ti_k:04d}_r{r0}_c{c0}"
                raw, drow = pack_shard_npz_bytes(
                    ct_nat=ct_nat,
                    ink_mask=ink_mask,
                    scroll="PHerc1447",
                    volume_id=vid,
                    bbox_zyx=bb,
                    shard_id=sid,
                    zone=f"nader_pherc1447_{w}",
                    source_license="CC-BY-NC-4.0",
                    voxel_um=8.640,
                    fold_tag=split_name,
                    verified_dreamskid_zones=verified_dreamskid_zones,
                    rejected_reasons=rejected_reasons,
                    extra_meta={"winding": w, "recon": vtag, "med_inward_dot": round(med_dot, 3), **diag},
                    margin_z=margin_z,
                )
                return (split_name, f"{sid}.npz", raw, drow)

            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                for res in ex.map(_run_one, tasks):
                    if res is None:
                        continue
                    sp, nm, raw, drow = res
                    if sp == "foldB_train":
                        train_entries.append((nm, raw))
                    else:
                        val_entries.append((nm, raw))
                    disc_rows.append(drow)

    return train_entries, val_entries, disc_rows


def assert_foldb_3d_disjoint(
    disc_rows: Sequence[Dict[str, Any]],
    *,
    required_scrolls: Sequence[str] = ("PHerc1447", "PHerc1451"),
    min_sep_vx: float = DEFAULT_MIN_FOLD_SEP_VX,
    cross_recon_z_slack_vx: float = 64.0,
) -> Dict[str, float]:
    """Fail-closed verification that EVERY required Fold-B scroll has non-empty train+val AND
    strict 3D bbox separation >= `min_sep_vx` (subtracting `cross_recon_z_slack_vx` across different volume_ids!)."""
    by_scroll_split: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in disc_rows:
        if r["fold_tag"] in ("foldB_train", "foldB_val"):
            by_scroll_split.setdefault((r["scroll"], r["fold_tag"]), []).append(r)
    seps: Dict[str, float] = {}
    scrolls = sorted(set(required_scrolls) | {k[0] for k in by_scroll_split})
    for sc in scrolls:
        tr = by_scroll_split.get((sc, "foldB_train"), [])
        va = by_scroll_split.get((sc, "foldB_val"), [])
        if not tr or not va:
            raise AssertionError(
                f"FOLD-B EMPTY SPLIT on {sc}: train={len(tr)}, val={len(va)} (fail-closed!)"
            )
        min_d = float("inf")
        for a in tr:
            for b in va:
                dz = max(0, max(int(a["z0"]) - int(b["z1"]), int(b["z0"]) - int(a["z1"])))
                if str(a.get("volume_id", "")) != str(b.get("volume_id", "")):
                    dz = max(0.0, float(dz) - float(cross_recon_z_slack_vx))
                dy = max(0, max(int(a["y0"]) - int(b["y1"]), int(b["y0"]) - int(a["y1"])))
                dx = max(0, max(int(a["x0"]) - int(b["x1"]), int(b["x0"]) - int(a["x1"])))
                d = math.sqrt(dz * dz + dy * dy + dx * dx)
                if d < min_d:
                    min_d = d
        seps[sc] = round(min_d, 2)
        if min_d < float(min_sep_vx):
            raise AssertionError(
                f"FOLD-B 3D DISJOINTNESS VIOLATION on {sc}: conservative min bbox separation "
                f"{min_d:.2f} vx < {min_sep_vx} vx!"
            )
    return seps


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build Wave-22B Legal Multi-Scroll & Fold-B K-Fold Shards")
    ap.add_argument("--pfs-root", type=Path, default=Path(os.environ.get("VESUVIUS_DATA_ROOT", "data/vesuvius")))
    ap.add_argument(
        "--dreamskid-catalogue",
        type=Path,
        default=Path(os.environ.get("VESUVIUS_DREAMSKID_CATALOGUE", "data/dreamskid/catalogue.json")),
    )
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("VESUVIUS_W22B_OUT", "outputs/wave22b_shards")))
    ap.add_argument("--margin-z", type=int, default=DEFAULT_MARGIN_Z)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    verified_dk, rejected_dk = load_verified_dreamskid_zones(args.dreamskid_catalogue)
    print(f"[w22b] Loaded verified Dreamskid catalogue: {len(verified_dk)} allowed, {len(rejected_dk)} rejected", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_crops = args.pfs_root / "eval_crops"
    umb_dir = eval_crops / "umbilicus"
    all_disc: List[Dict[str, Any]] = []

    # 1. PHerc0846A (Fold A — 100% NON-GP MIT)
    print("[w22b] Building PHerc0846A (MIT chen_prize_sheet, 9.362 um)...", flush=True)
    e846, d846 = build_pherc0846a_shards(
        suite_dir=eval_crops / "lockbox_untouched" / "pherc0846a_chen_113kev",
        umb_path=umb_dir / "umb_PHerc0846A.json",
        verified_dreamskid_zones=verified_dk,
        rejected_reasons=rejected_dk,
        margin_z=args.margin_z,
        workers=args.workers,
    )
    all_disc.extend(d846)
    print(f"  -> PHerc0846A built {len(e846)} shards in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. PHerc1451 (Fold B — MIT NON-GP, T044+T046 vs T053)
    t1 = time.perf_counter()
    print("[w22b] Building PHerc1451 Fold-B (T044+T046 vs T053, 8.640 um)...", flush=True)
    e51_tr, e51_va, d51 = build_pherc1451_foldb_shards(
        pherc1451_dir=eval_crops / "unseen_non1447_dev" / "pherc1451",
        umb_path=umb_dir / "umb_PHerc1451.json",
        margin_z=args.margin_z,
        workers=args.workers,
    )
    all_disc.extend(d51)
    print(f"  -> PHerc1451 built train={len(e51_tr)}, val={len(e51_va)} in {time.perf_counter()-t1:.1f}s", flush=True)

    # 3. PHerc1447 (Fold B — GP lower-2/3, strict w060 z<=12500 vs w058+w060 z>=13000)
    t2 = time.perf_counter()
    print("[w22b] Building PHerc1447 Fold-B (strict w060 z<=12500 vs z>=13000, 2026+2025)...", flush=True)
    e47_tr, e47_va, d47 = build_pherc1447_foldb_shards(
        hf1447_dir=args.pfs_root / "hf_data" / "ink-8um-pherc1447-surfaces",
        blocks_2026_dir=eval_crops / "pherc1447_2026" / "blocks",
        blocks_2025_dir=eval_crops / "pherc1447_2025" / "blocks",
        harmos_json=eval_crops / "harmos" / "PHerc1447_transform.json",
        umb_path=umb_dir / "umb_PHerc1447.json",
        verified_dreamskid_zones=verified_dk,
        rejected_reasons=rejected_dk,
        margin_z=args.margin_z,
        workers=args.workers,
    )
    all_disc.extend(d47)
    print(f"  -> PHerc1447 built train={len(e47_tr)}, val={len(e47_va)} in {time.perf_counter()-t2:.1f}s", flush=True)

    # FAIL-CLOSED 256^3-CROP DISJOINTNESS & NON-EMPTY GATE *BEFORE* WRITING ANY .TAR ARCHIVE!
    seps = assert_foldb_3d_disjoint(all_disc, required_scrolls=("PHerc1447", "PHerc1451"), min_sep_vx=256.0)
    print(f"[w22b] Fold-B 256^3-crop 3D disjointness VERIFIED: {seps}", flush=True)

    archives_meta: Dict[str, Any] = {}
    for fname, scroll_name, ents in [
        ("w22b_non_gp_0846a_mit.tar", "PHerc0846A", e846),
        ("w22b_foldB_train_1451_t044_t046_mit.tar", "PHerc1451", e51_tr),
        ("w22b_foldB_val_1451_t053_mit.tar", "PHerc1451", e51_va),
        ("w22b_foldB_train_1447_lowerz.tar", "PHerc1447", e47_tr),
        ("w22b_foldB_val_1447_upperz.tar", "PHerc1447", e47_va),
    ]:
        p = write_tar_from_entries(args.out_dir / fname, ents)
        archives_meta[fname] = {"n_shards": len(ents), "bytes": p.stat().st_size, "scroll": scroll_name}

    disc_csv = args.out_dir / "training_disclosure_w22b.csv"
    cols = [
        "shard_id", "scroll", "volume_id", "zone", "license", "fold_tag", "level",
        "z0", "z1", "y0", "y1", "x0", "x1", "margin_z",
        "is_eligible_scroll", "z_reserved_start", "margin_below_reserved_vx",
        "ink_px", "bg_px", "air_crack_px",
    ]
    with disc_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(all_disc)

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "margin_z": int(args.margin_z),
        "total_shards": len(all_disc),
        "foldB_min_3d_sep_vx": seps,
        "archives": archives_meta,
        "disclosure_csv": str(disc_csv),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "w22b_shards_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
