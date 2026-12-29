#!/usr/bin/env python3
"""Build Multi-Sheet `192^3` `20261223 vctomo` Surface Cubes for `SurfaceM7-vctomo`.

Addresses the Wave-6/7 `max_gap4_drift` bottleneck diagnosed in single-sheet `ATLAS-15k`
fine-tuning by combining TWO complementary legal sources on `20261223* vctomo-pag1000` scans:
  (a) Dense multi-sheet `ROSSAAT/herculaneum-traced-sheets` (`clean_on_20261223_scan`,
      `>= 3` neighboring sheets per `192^3` cube):
      - `y = 1` (surface): watertight 3-vx surface band (`|d_perp| <= surf_radius_vx`).
      - `y = 0` (verified background): STRICTLY **sandwiched inter-sheet air gaps** lying
        between two distinct nearly-parallel traced sheets (`|n_i . n_j| >= 0.70`, opposite
        signed perpendicular offsets `s_i * s_j_aligned < 0`, total gap `|s_i| + |s_j| <= 14 vx`,
        `min_k |d_k| >= gap_min_vx`, and dark CT `(ct > 0) & (ct <= sandwich_ct_max)`).
      - `y = 2` (ignore): EVERYTHING outside the hull of traced sheets, transition buffer
        `(surf_radius_vx, gap_min_vx)`, wide gaps `> max_sandwich_gap_vx`, and `ct == 0`.
        Guarantees untraced outer sheets or missed middle sheets NEVER become false `y=0`!
  (b) HARMOS-mapped `Qualzz20/ATLAS-15k@fabd0c5` independent manual-GT patches:
      - Recovers real sheets missed by stock M7 (and therefore absent from `ROSSAAT`),
        strictly supervising `y = 1` on `|d_perp| <= surf_radius_vx` and `y = 2` (ignore)
        everywhere outside (ZERO single-sheet flank `y = 0`, preventing `max_gap4_drift`).

Hard Competition & Evaluation Firewalls (fail-closed on EVERY cube):
  1. `ReservedZGuard(margin_z=256)` on target `20261223*` coordinates AND source `2025*`
     coordinates (when HARMOS-mapped from `ATLAS-15k`).
  2. Strict Held-Out & Lockbox Scroll Blocklist (`PHerc1447`, `PHerc0211`, `PHerc0826`,
     `PHerc1545`, `PHerc0841`, `PHerc0306B`, `PHerc0846A`, `PHerc0846B` NEVER in `train`).
  3. `PHerc0800` blank-eval moat `[11500 - 256, 14000 + 256)` strictly blocked.
  4. Writes mandatory disclosure CSV + JSON (`scroll_id, volume_id, z0, z1, y0, y1, x0, x1`)
     verified programmatically via `TrainingRegionLogger.verify_log_file()`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def _early_py_overlay(argv: Sequence[str]) -> str:
    for i, tok in enumerate(argv):
        if tok == "--py-overlay" and i + 1 < len(argv):
            return str(argv[i + 1])
        if tok.startswith("--py-overlay="):
            return tok.split("=", 1)[1]
    return os.environ.get("VESUVIUS_PY_OVERLAY", "")


_OVERLAY = _early_py_overlay(sys.argv[1:])
if _OVERLAY and os.path.isdir(_OVERLAY) and _OVERLAY not in sys.path:
    sys.path.insert(0, _OVERLAY)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

# Allow lightweight CPU/S3 environments (without PyTorch) to import pure-NumPy vesuvius3d submodules
try:
    import torch as _torch_check  # noqa: F401
except ImportError:
    import types as _types

    if "vesuvius3d" not in sys.modules:
        _pkg = _types.ModuleType("vesuvius3d")
        _pkg.__path__ = [str(REPO_ROOT / "src" / "vesuvius3d")]
        sys.modules["vesuvius3d"] = _pkg

import numpy as np
from scipy import ndimage

from vesuvius3d.data.harmos_align import HarmosAlignV2, sheet_normals_xyz
from vesuvius3d.data.harvest_shards import ValidationLeakageError, canonicalize_any_scroll
from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    ReservedZGuard,
    TrainingRegionLogger,
    assert_crop_allowed,
    assert_shard_npz_allowed,
)

S3_ROOT = "s3://vesuvius-challenge-open-data"

# Hard scroll-level train blocklist (held-out dev, 4-scroll stress, and 3-scroll lockbox)
STRICT_HELD_OUT_SCROLLS = frozenset({
    "PHerc1447",
    "PHerc0211",
    "PHerc0358",
    "PHerc0826",
    "PHerc1545",
    "PHerc0841",
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
})

PHERC0800_BLANK_MOAT: Tuple[int, int] = (11500, 14000)
DEFAULT_MARGIN_Z: int = 256

# Geometric prior codes
PRIOR_OUTSIDE: int = 0
PRIOR_SURF: int = 1
PRIOR_BUFFER: int = 2
PRIOR_FLANK: int = 3
PRIOR_SANDWICH: int = 4

# Official M7 3-class label encoding (Dataset100_VesuviusSurface)
M7_BG: int = 0
M7_SURF: int = 1
M7_IGNORE: int = 2

# Canonical 20261223 vctomo-pag1000 S3 volume registry for legal training scrolls
VCTOMO_20261223_VOLUMES: Dict[str, Dict[str, Any]] = {
    # 116 keV / 8.640 um (legal non-held-out)
    "PHerc0009B": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20250521125136",
        "vctomo_vid": "20261223152530",
        "vctomo_s3": f"{S3_ROOT}/PHerc0009B/volumes/20261223152530-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0175B": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20250521125822",
        "vctomo_vid": "20261223152650",
        "vctomo_s3": f"{S3_ROOT}/PHerc0175B/volumes/20261223152650-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0268": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20251110183117",
        "vctomo_vid": "20261223214137",
        "vctomo_s3": f"{S3_ROOT}/PHerc0268/volumes/20261223214137-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0343": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20250521140437",
        "vctomo_vid": "20261223155043",
        "vctomo_s3": f"{S3_ROOT}/PHerc0343/volumes/20261223155043-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0483A": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20250521140913",
        "vctomo_vid": "20261223153213",
        "vctomo_s3": f"{S3_ROOT}/PHerc0483A/volumes/20261223153213-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0490A": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20250521151210",
        "vctomo_vid": "20261223153121",
        "vctomo_s3": f"{S3_ROOT}/PHerc0490A/volumes/20261223153121-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0490B": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20250521151215",
        "vctomo_vid": "20261223160523",
        "vctomo_s3": f"{S3_ROOT}/PHerc0490B/volumes/20261223160523-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc1218": {
        "energy_kev": 116,
        "voxel_um": 8.640,
        "nabu_vid": "20250521120456",
        "vctomo_vid": "20261223210333",
        "vctomo_s3": f"{S3_ROOT}/PHerc1218/volumes/20261223210333-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    # 113 keV / 9.362 um (legal non-held-out)
    "PHerc0125": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250821151825",
        "vctomo_vid": "20261223220532",
        "vctomo_s3": f"{S3_ROOT}/PHerc0125/volumes/20261223220532-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0139": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250728140407",
        "vctomo_vid": "20261223220525",
        "vctomo_s3": f"{S3_ROOT}/PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0191": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250821151635",
        "vctomo_vid": "20261223220531",
        "vctomo_s3": f"{S3_ROOT}/PHerc0191/volumes/20261223220531-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0257": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250821151750",
        "vctomo_vid": "20261223202814",
        "vctomo_s3": f"{S3_ROOT}/PHerc0257/volumes/20261223202814-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0358": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250821151737",
        "vctomo_vid": "20261223203033",
        "vctomo_s3": f"{S3_ROOT}/PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0813": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250821151723",
        "vctomo_vid": "20261223203449",
        "vctomo_s3": f"{S3_ROOT}/PHerc0813/volumes/20261223203449-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc0814": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250804134230",
        "vctomo_vid": "20261223201937",
        "vctomo_s3": f"{S3_ROOT}/PHerc0814/volumes/20261223201937-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
    "PHerc1203": {
        "energy_kev": 113,
        "voxel_um": 9.362,
        "nabu_vid": "20250820131727",
        "vctomo_vid": "20261223201356",
        "vctomo_s3": f"{S3_ROOT}/PHerc1203/volumes/20261223201356-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
    },
}


# ---------------------------------------------------------------------------
# 1. Fail-Closed Compliance Firewall
# ---------------------------------------------------------------------------


def assert_multisheet_train_cube_allowed(
    *,
    scroll: str,
    volume_id: str,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fail-closed guard enforcing ReservedZGuard(margin_z=256), held-out blocklist, and 0800 blank moat."""
    if int(margin_z) < DEFAULT_MARGIN_Z:
        raise ValueError(f"margin_z must be >= {DEFAULT_MARGIN_Z}, got {margin_z}")
    if int(z1) <= int(z0) or int(y1) <= int(y0) or int(x1) <= int(x0):
        raise ValueError(f"Invalid empty/reversed cube bbox: z=[{z0},{z1}) y=[{y0},{y1}) x=[{x0},{x1})")

    sc = canonicalize_any_scroll(scroll)
    if sc in STRICT_HELD_OUT_SCROLLS:
        raise ValidationLeakageError(
            f"MULTISHEET M7 FIREWALL BLOCKED: scroll `{sc}` is strictly excluded for held-out/stress/lockbox eval!"
        )
    if sc == "PHerc0800":
        lo_m = PHERC0800_BLANK_MOAT[0] - int(margin_z)
        hi_m = PHERC0800_BLANK_MOAT[1] + int(margin_z)
        if not (int(z1) <= lo_m or int(z0) >= hi_m):
            raise ValidationLeakageError(
                f"MULTISHEET M7 FIREWALL BLOCKED: PHerc0800 z=[{z0},{z1}) intersects blank moat [{lo_m},{hi_m})!"
            )

    return assert_crop_allowed(
        scroll=sc,
        volume_id=volume_id,
        z0=int(z0),
        z1=int(z1),
        y0=int(y0),
        y1=int(y1),
        x0=int(x0),
        x1=int(x1),
        margin_z=int(margin_z),
        config_path=config_path,
    )


# ---------------------------------------------------------------------------
# 2. Mesh Subdivision & Normal-Projected Multi-Sheet Hull Rasterization
# ---------------------------------------------------------------------------


def _subdivide_mesh_with_normals(
    mesh_xyz: np.ndarray,
    *,
    factor: int = 3,
    max_edge_jump: float = 24.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly subdivide `(H, W, 3)` mesh and return `(pts_xyz, normals_xyz)` `(N, 3)` float32.

    Refuses to bridge invalid (`<= 0` or non-finite) vertices or tears (`edge > max_edge_jump`).
    """
    pts = np.asarray(mesh_xyz, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[-1] != 3:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    h, w, _ = pts.shape
    if h < 2 or w < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    valid = np.isfinite(pts).all(axis=-1) & (pts[..., 2] > 0.0) & (pts[..., 0] >= 0.0) & (pts[..., 1] >= 0.0)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    p00 = pts[:-1, :-1]
    p10 = pts[1:, :-1]
    p01 = pts[:-1, 1:]
    p11 = pts[1:, 1:]
    q_ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if not np.any(q_ok):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    j2 = float(max_edge_jump) ** 2
    e_ok = (
        (np.sum((p10 - p00) ** 2, axis=-1) <= j2)
        & (np.sum((p01 - p00) ** 2, axis=-1) <= j2)
        & (np.sum((p11 - p10) ** 2, axis=-1) <= j2)
        & (np.sum((p11 - p01) ** 2, axis=-1) <= j2)
    )
    q_ok &= e_ok
    if not np.any(q_ok):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    # Consistent per-quad unit normals via cross product of quad diagonals
    d1 = p11[q_ok] - p00[q_ok]
    d2 = p01[q_ok] - p10[q_ok]
    nrm_q = np.cross(d1, d2)
    n_len = np.linalg.norm(nrm_q, axis=-1, keepdims=True)
    good_n = n_len[:, 0] > 1e-4
    if not np.any(good_n):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    q00 = p00[q_ok][good_n]
    q10 = p10[q_ok][good_n]
    q01 = p01[q_ok][good_n]
    q11 = p11[q_ok][good_n]
    nrm_q = (nrm_q[good_n] / n_len[good_n]).astype(np.float32)

    fac = max(1, int(factor))
    ts = np.linspace(0.0, 1.0, fac, endpoint=False, dtype=np.float32)
    p_chunks: List[np.ndarray] = []
    n_chunks: List[np.ndarray] = []
    for a in ts:
        for b in ts:
            w00 = (1.0 - a) * (1.0 - b)
            w10 = a * (1.0 - b)
            w01 = (1.0 - a) * b
            w11 = a * b
            p_chunks.append(w00 * q00 + w10 * q10 + w01 * q01 + w11 * q11)
            n_chunks.append(nrm_q)
    # Include far edge corners to prevent 1-px outer-boundary clipping
    p_chunks.append(q11)
    n_chunks.append(nrm_q)
    return np.concatenate(p_chunks, axis=0), np.concatenate(n_chunks, axis=0)


def _rasterize_single_sheet_local(
    mesh_xyz: np.ndarray,
    origin_zyx: Tuple[int, int, int],
    *,
    cube_size: int,
    subdiv_factor: int,
    max_edge_jump: float,
    max_dist_vx: float,
    max_tangential_vx: float,
) -> Optional[Dict[str, Any]]:
    """Compute exact tight-bbox Euclidean distance, signed normal offset, and normal field for one sheet."""
    cs = int(cube_size)
    oz, oy, ox = (float(v) for v in origin_zyx)
    pad = float(max_dist_vx) + 4.0

    pts_m = np.asarray(mesh_xyz, dtype=np.float32)
    if pts_m.ndim != 3 or pts_m.shape[-1] != 3:
        return None
    in_rough = (
        np.isfinite(pts_m[..., 0])
        & (pts_m[..., 0] >= ox - pad - max_edge_jump)
        & (pts_m[..., 0] <= ox + cs + pad + max_edge_jump)
        & (pts_m[..., 1] >= oy - pad - max_edge_jump)
        & (pts_m[..., 1] <= oy + cs + pad + max_edge_jump)
        & (pts_m[..., 2] >= oz - pad - max_edge_jump)
        & (pts_m[..., 2] <= oz + cs + pad + max_edge_jump)
    )
    if not np.any(in_rough):
        return None
    r_any = np.where(in_rough.any(axis=1))[0]
    c_any = np.where(in_rough.any(axis=0))[0]
    r0, r1 = max(0, int(r_any[0]) - 1), min(pts_m.shape[0], int(r_any[-1]) + 2)
    c0, c1 = max(0, int(c_any[0]) - 1), min(pts_m.shape[1], int(c_any[-1]) + 2)

    sub_pts, sub_nrm = _subdivide_mesh_with_normals(
        pts_m[r0:r1, c0:c1],
        factor=subdiv_factor,
        max_edge_jump=max_edge_jump,
    )
    if sub_pts.shape[0] == 0:
        return None

    # Local float coordinates in cube frame (z, y, x)
    fz = sub_pts[:, 2] - oz
    fy = sub_pts[:, 1] - oy
    fx = sub_pts[:, 0] - ox
    iz = np.rint(fz).astype(np.int32)
    iy = np.rint(fy).astype(np.int32)
    ix = np.rint(fx).astype(np.int32)
    ins = (iz >= 0) & (iz < cs) & (iy >= 0) & (iy < cs) & (ix >= 0) & (ix < cs)
    if not np.any(ins):
        return None

    iz, iy, ix = iz[ins], iy[ins], ix[ins]
    nrm_in = sub_nrm[ins]  # (M, 3) in XYZ order

    m = int(math.ceil(max_dist_vx)) + 1
    lz0, lz1 = max(0, int(iz.min()) - m), min(cs, int(iz.max()) + m + 1)
    ly0, ly1 = max(0, int(iy.min()) - m), min(cs, int(iy.max()) + m + 1)
    lx0, lx1 = max(0, int(ix.min()) - m), min(cs, int(ix.max()) + m + 1)
    sz, sy, sx = lz1 - lz0, ly1 - ly0, lx1 - lx0

    # Accumulate unit normal per occupied voxel (in ZYX order to match voxel indices)
    occ = np.zeros((sz, sy, sx), dtype=bool)
    occ[iz - lz0, iy - ly0, ix - lx0] = True
    n_sum = np.zeros((3, sz, sy, sx), dtype=np.float32)
    np.add.at(n_sum[0], (iz - lz0, iy - ly0, ix - lx0), nrm_in[:, 2])  # nz
    np.add.at(n_sum[1], (iz - lz0, iy - ly0, ix - lx0), nrm_in[:, 1])  # ny
    np.add.at(n_sum[2], (iz - lz0, iy - ly0, ix - lx0), nrm_in[:, 0])  # nx
    n_norm = np.linalg.norm(n_sum, axis=0, keepdims=True)
    valid_occ = occ & (n_norm[0] > 1e-4)
    if not np.any(valid_occ):
        return None
    n_unit = np.zeros_like(n_sum)
    n_unit[:, valid_occ] = n_sum[:, valid_occ] / n_norm[:, valid_occ]

    # Exact Euclidean distance + nearest surface voxel indices inside tight bbox
    dist, idx = ndimage.distance_transform_edt(~valid_occ, return_indices=True)
    nz_i, ny_i, nx_i = idx[0], idx[1], idx[2]

    # Vector from nearest surface voxel q to voxel p in ZYX
    zz, yy, xx = np.ogrid[0:sz, 0:sy, 0:sx]
    dz = (zz - nz_i).astype(np.float32)
    dy = (yy - ny_i).astype(np.float32)
    dx = (xx - nx_i).astype(np.float32)

    q_nz = n_unit[0, nz_i, ny_i, nx_i]
    q_ny = n_unit[1, nz_i, ny_i, nx_i]
    q_nx = n_unit[2, nz_i, ny_i, nx_i]

    signed_perp = dz * q_nz + dy * q_ny + dx * q_nx
    # Orthogonal projection residual = tangential distance past sheet boundary
    t_sq = np.maximum(0.0, dist.astype(np.float32) ** 2 - signed_perp ** 2)
    in_support = (dist <= float(max_dist_vx)) & (t_sq <= float(max_tangential_vx) ** 2)

    return {
        "slices": (slice(lz0, lz1), slice(ly0, ly1), slice(lx0, lx1)),
        "dist": dist.astype(np.float32),
        "signed_perp": signed_perp.astype(np.float32),
        "n_zyx": np.stack((q_nz, q_ny, q_nx), axis=0).astype(np.float32),
        "in_support": in_support,
        "valid_occ": valid_occ,
    }


def rasterize_multisheet_hull_prior(
    *,
    rossaat_meshes_xyz: Sequence[np.ndarray] = (),
    atlas_meshes_xyz: Sequence[np.ndarray] = (),
    origin_zyx: Tuple[int, int, int] = (0, 0, 0),
    cube_size: int = 192,
    surf_radius_vx: float = 1.5,
    gap_min_vx: float = 2.0,
    max_sandwich_gap_vx: float = 14.0,
    min_parallel_cos: float = 0.70,
    max_tangential_vx: float = 1.75,
    rossaat_subdiv: int = 10,
    atlas_subdiv: int = 3,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Build `(C, C, C)` `uint8` geometric prior separating multi-sheet sandwiched gaps from outer untraced regions.

    Key guarantees (zero single-sheet outer flanks — prevents `max_gap4_drift`!):
      1. `PRIOR_SURF (1)`: `|d| <= surf_radius_vx` (3-vx surface band when `surf_radius_vx=1.5`)
         for ANY active `ROSSAAT` or HARMOS-mapped `ATLAS-15k` sheet.
      2. `PRIOR_SANDWICH (4)`: voxel NOT in surface/buffer (`min_k |d_k| >= gap_min_vx`) AND
         strictly sandwiched between TWO distinct traced sheets `(i, j)` with nearly-parallel
         normals (`|n_i . n_j| >= min_parallel_cos`), opposite signed offsets along the shared
         normal (`s_i * s_j_aligned < 0`), both orthogonally covering the voxel (`d_tan <= max_tangential_vx`),
         and bounded total inter-sheet separation `|s_i| + |s_j| <= max_sandwich_gap_vx`.
      3. Single-sheet `ATLAS-15k` patches emit ONLY `PRIOR_SURF (y=1)` and `PRIOR_BUFFER`/`PRIOR_OUTSIDE (y=2)`
         (NEVER single-sheet flank `y=0`!). Only genuine `>= 2`-sheet sandwiched inter-sheet gaps emit `y=0`.
      4. `PRIOR_BUFFER (2)`: transition ring `(surf_radius_vx, gap_min_vx)`.
      5. `PRIOR_OUTSIDE (0)`: strictly `M7_IGNORE (2)` everywhere outside traced-sheet hulls!
    """
    cs = int(cube_size)
    sheets: List[Tuple[str, Dict[str, Any]]] = []

    for m in rossaat_meshes_xyz:
        res = _rasterize_single_sheet_local(
            m,
            origin_zyx,
            cube_size=cs,
            subdiv_factor=rossaat_subdiv,
            max_edge_jump=32.0,
            max_dist_vx=max_sandwich_gap_vx,
            max_tangential_vx=max_tangential_vx,
        )
        if res is not None:
            sheets.append(("rossaat", res))

    for m in atlas_meshes_xyz:
        res = _rasterize_single_sheet_local(
            m,
            origin_zyx,
            cube_size=cs,
            subdiv_factor=atlas_subdiv,
            max_edge_jump=12.0,
            max_dist_vx=max_sandwich_gap_vx,
            max_tangential_vx=max_tangential_vx,
        )
        if res is not None:
            sheets.append(("atlas", res))

    n_ross = sum(1 for k, _ in sheets if k == "rossaat")
    n_atlas = sum(1 for k, _ in sheets if k == "atlas")
    if not sheets:
        return np.zeros((cs, cs, cs), dtype=np.uint8), {
            "active_rossaat_sheets": 0,
            "active_atlas_sheets": 0,
            "active_total_sheets": 0,
            "surf_voxels": 0,
            "sandwich_voxels": 0,
            "outside_voxels": cs ** 3,
        }

    # Global nearest distance across all sheets + per-voxel positive/negative nearest covering sheet
    min_dist = np.full((cs, cs, cs), np.inf, dtype=np.float32)

    # Track closest sheet on each side of a voxel's local reference normal (`ref_n`)
    ref_n = np.zeros((3, cs, cs, cs), dtype=np.float32)
    has_ref = np.zeros((cs, cs, cs), dtype=bool)
    best_pos = np.full((cs, cs, cs), np.inf, dtype=np.float32)  # min s > 0 along ref_n
    best_neg = np.full((cs, cs, cs), np.inf, dtype=np.float32)  # min |s| for s < 0 along ref_n

    for _, sh in sheets:
        sl = sh["slices"]
        d = sh["dist"]
        s = sh["signed_perp"]
        n = sh["n_zyx"]
        sup = sh["in_support"]

        min_dist[sl] = np.minimum(min_dist[sl], d)

        # Align sheet normal with voxel's local reference normal (initialized by first covering sheet)
        r_sub = ref_n[(slice(None),) + sl]
        h_sub = has_ref[sl]
        init_here = sup & (~h_sub)
        if np.any(init_here):
            r_sub[:, init_here] = n[:, init_here]
            h_sub[init_here] = True

        dot = r_sub[0] * n[0] + r_sub[1] * n[1] + r_sub[2] * n[2]
        parallel = sup & (np.abs(dot) >= float(min_parallel_cos))
        if np.any(parallel):
            sign_align = np.where(dot >= 0.0, 1.0, -1.0).astype(np.float32)
            s_aligned = s * sign_align

            pos_m = parallel & (s_aligned > 0.0)
            neg_m = parallel & (s_aligned < 0.0)
            bp = best_pos[sl]
            bn = best_neg[sl]
            bp[pos_m] = np.minimum(bp[pos_m], s_aligned[pos_m])
            bn[neg_m] = np.minimum(bn[neg_m], -s_aligned[neg_m])

    # Exact multi-sheet hull sandwich: strictly between a +side sheet AND a -side sheet within max_sandwich_gap_vx!
    total_gap = best_pos + best_neg
    sandwich_mask = (
        np.isfinite(best_pos)
        & np.isfinite(best_neg)
        & (total_gap <= float(max_sandwich_gap_vx))
        & (min_dist >= float(gap_min_vx))
    )

    prior = np.full((cs, cs, cs), PRIOR_OUTSIDE, dtype=np.uint8)
    prior[sandwich_mask] = PRIOR_SANDWICH
    is_buf = (min_dist > float(surf_radius_vx)) & (min_dist < float(gap_min_vx))
    is_surf = min_dist <= float(surf_radius_vx)
    prior[is_buf] = PRIOR_BUFFER
    prior[is_surf] = PRIOR_SURF

    stats = {
        "active_rossaat_sheets": int(n_ross),
        "active_atlas_sheets": int(n_atlas),
        "active_total_sheets": int(n_ross + n_atlas),
        "surf_voxels": int((prior == PRIOR_SURF).sum()),
        "sandwich_voxels": int((prior == PRIOR_SANDWICH).sum()),
        "outside_voxels": int((prior == PRIOR_OUTSIDE).sum()),
    }
    return prior, stats


def synthesize_multisheet_m7_label(
    ct_u8: np.ndarray,
    geom_prior: np.ndarray,
    *,
    sandwich_ct_max: int = 90,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Synthesize strict 3-class M7 supervision mask (`0=bg, 1=surf, 2=ignore`) from `(ct_u8, geom_prior)`.

    ONLY genuine `>= 2`-sheet sandwiched inter-sheet air gaps (`PRIOR_SANDWICH` & `ct <= sandwich_ct_max`)
    emit `y=0 (M7_BG)`. Single-sheet patches and all outer untraced regions stay strictly `y=2 (M7_IGNORE)`.
    """
    ct = np.asarray(ct_u8, dtype=np.uint8)
    gp = np.asarray(geom_prior, dtype=np.uint8)
    if ct.shape != gp.shape:
        raise ValueError(f"Shape mismatch: ct={ct.shape} vs geom_prior={gp.shape}")

    label = np.full(ct.shape, M7_IGNORE, dtype=np.uint8)
    nz = ct > 0

    bg_sand = (gp == PRIOR_SANDWICH) & nz & (ct <= int(sandwich_ct_max))
    label[bg_sand] = M7_BG

    surf = (gp == PRIOR_SURF) & nz
    label[surf] = M7_SURF
    label[(gp == PRIOR_BUFFER) | (gp == PRIOR_OUTSIDE) | (~nz)] = M7_IGNORE

    stats = {
        "surf_voxels": int((label == M7_SURF).sum()),
        "bg_voxels": int((label == M7_BG).sum()),
        "bg_sandwich_voxels": int(bg_sand.sum()),
        "ignore_voxels": int((label == M7_IGNORE).sum()),
    }
    return label, stats


# ---------------------------------------------------------------------------
# 3. Candidate Cube Planner & Disclosure Writer
# ---------------------------------------------------------------------------


def _bbox_overlaps_cube(bbox_zyx: Sequence[int], oz: int, oy: int, ox: int, cs: int, pad: int = 8) -> bool:
    z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox_zyx)
    return (
        z1 >= oz - pad and z0 <= oz + cs + pad
        and y1 >= oy - pad and y0 <= oy + cs + pad
        and x1 >= ox - pad and x0 <= ox + cs + pad
    )


def warp_atlas_mesh_to_vctomo(mesh_old_xyz: np.ndarray, harmos: HarmosAlignV2) -> np.ndarray:
    """Warp `(H, W, 3)` `2025*` nabu `ATLAS-15k` XYZ mesh into exact `20261223 vctomo` coordinates via `HarmosAlignV2`."""
    pts = np.asarray(mesh_old_xyz, dtype=np.float32)
    ok = np.isfinite(pts).all(axis=-1) & (pts[..., 2] > 0.0)
    out = np.full_like(pts, np.nan, dtype=np.float32)
    if not np.any(ok):
        return out
    n_old = sheet_normals_xyz(np.where(ok[..., None], pts.astype(np.float64), np.nan))
    out[ok] = harmos.old_xyz_to_new_xyz(pts[ok], normal_old_xyz=n_old[ok]).astype(np.float32)
    return out


def warp_atlas_bbox_to_vctomo(bbox_nabu_zyx: Sequence[int], harmos: HarmosAlignV2) -> Tuple[List[int], Tuple[float, float, float]]:
    """Warp a `2025*` nabu `bbox_zyx` (`[z0,z1,y0,y1,x0,x1]`) to `20261223 vctomo` via `HarmosAlignV2`."""
    z0, z1, y0, y1, x0, x1 = (float(v) for v in bbox_nabu_zyx)
    corners_xyz = np.array(
        [[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
        + [[0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)]],
        dtype=np.float64,
    )
    mapped_xyz = harmos.old_xyz_to_new_xyz(corners_xyz)
    if not np.isfinite(mapped_xyz).all():
        raise ValueError("Non-finite HARMOS-mapped coordinates")
    ctr = mapped_xyz[-1]
    c8 = mapped_xyz[:-1]
    mapped_bbox = [
        int(math.floor(float(c8[:, 2].min()))),
        int(math.ceil(float(c8[:, 2].max()))),
        int(math.floor(float(c8[:, 1].min()))),
        int(math.ceil(float(c8[:, 1].max()))),
        int(math.floor(float(c8[:, 0].min()))),
        int(math.ceil(float(c8[:, 0].max()))),
    ]
    return mapped_bbox, (float(ctr[2]), float(ctr[1]), float(ctr[0]))


def plan_multisheet_vctomo_cubes(
    *,
    rossaat_index_path: Path,
    atlas_index_path: Path,
    out_dir: Path,
    harmos_dir: Optional[Path] = None,
    cube_size: int = 192,
    margin_z: int = DEFAULT_MARGIN_Z,
    min_rossaat_sheets: int = 3,
    target_rossaat_cubes: int = 500,
    target_atlas_cubes: int = 300,
    seed: int = 20261228,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Plan strict legal `192^3` `20261223` training cubes (multi-sheet ROSSAAT + HARMOS-warped ATLAS-15k) with full disclosure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    ross_doc = json.loads(rossaat_index_path.read_text(encoding="utf-8"))
    atlas_doc = json.loads(atlas_index_path.read_text(encoding="utf-8"))

    ross_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sh in ross_doc.get("sheets", []):
        sc = canonicalize_any_scroll(sh["scroll"])
        if sc in STRICT_HELD_OUT_SCROLLS or sc not in VCTOMO_20261223_VOLUMES:
            continue
        ross_by_sc[sc].append(sh)

    atlas_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in atlas_doc.get("patches", []):
        sc = canonicalize_any_scroll(p["scroll"])
        if sc in STRICT_HELD_OUT_SCROLLS or sc not in VCTOMO_20261223_VOLUMES:
            continue
        atlas_by_sc[sc].append(p)

    # 1) Propose dense multi-sheet ROSSAAT 192^3 cubes (cell stride = cube_size, >= min_rossaat_sheets overlapping!)
    ross_cands_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sc, sheets in sorted(ross_by_sc.items()):
        vmeta = VCTOMO_20261223_VOLUMES[sc]
        cell_hits: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        for idx, sh in enumerate(sheets):
            z0, z1, y0, y1, x0, x1 = (int(v) for v in sh["bbox_zyx"])
            for cz in range(z0 // cube_size, z1 // cube_size + 1):
                for cy in range(y0 // cube_size, y1 // cube_size + 1):
                    for cx in range(x0 // cube_size, x1 // cube_size + 1):
                        cell_hits[(cz, cy, cx)].append(idx)

        for (cz, cy, cx), hit_idxs in cell_hits.items():
            if len(hit_idxs) < int(min_rossaat_sheets):
                continue
            oz, oy, ox = cz * cube_size, cy * cube_size, cx * cube_size
            try:
                assert_multisheet_train_cube_allowed(
                    scroll=sc,
                    volume_id=vmeta["vctomo_vid"],
                    z0=oz, z1=oz + cube_size,
                    y0=oy, y1=oy + cube_size,
                    x0=ox, x1=ox + cube_size,
                    margin_z=margin_z,
                    config_path=config_path,
                )
            except (ReservedRegionViolationError, ValidationLeakageError):
                continue
            ross_cands_by_sc[sc].append({
                "source_kind": "rossaat_multisheet",
                "scroll": sc,
                "volume_id": vmeta["vctomo_vid"],
                "vctomo_s3": vmeta["vctomo_s3"],
                "energy_kev": int(vmeta["energy_kev"]),
                "voxel_um": float(vmeta["voxel_um"]),
                "bbox_zyx": [oz, oz + cube_size, oy, oy + cube_size, ox, ox + cube_size],
                "n_rossaat_hits": len(hit_idxs),
                "rossaat_pieces": [sheets[i]["piece"] for i in hit_idxs],
                "rossaat_dirs": [sheets[i]["tifxyz_dir"] for i in hit_idxs],
                "atlas_patch_ids": [],
            })

        print(f"[m7-plan] ROSSAAT {sc}: {len(sheets)} sheets -> {len(ross_cands_by_sc[sc])} legal >={min_rossaat_sheets}-sheet cells", flush=True)

    # Prioritize densest stacks per scroll, then round-robin balanced across scrolls
    for sc in ross_cands_by_sc:
        cands = ross_cands_by_sc[sc]
        order = rng.permutation(len(cands))
        cands = [cands[int(i)] for i in order]
        cands.sort(key=lambda c: c["n_rossaat_hits"], reverse=True)
        ross_cands_by_sc[sc] = cands

    selected_ross: List[Dict[str, Any]] = []
    ptrs = {sc: 0 for sc in ross_cands_by_sc}
    sc_list = sorted(ross_cands_by_sc)
    while len(selected_ross) < int(target_rossaat_cubes) and sc_list:
        progressed = False
        for sc in sc_list:
            if ptrs[sc] < len(ross_cands_by_sc[sc]) and len(selected_ross) < int(target_rossaat_cubes):
                selected_ross.append(ross_cands_by_sc[sc][ptrs[sc]])
                ptrs[sc] += 1
                progressed = True
        if not progressed:
            break

    # 2) Propose HARMOS-warped ATLAS-15k independent manual-GT cubes (strict margin_z>=256 on BOTH nabu AND HARMOS-mapped vctomo!)
    atlas_cands_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped_no_harmos: Dict[str, int] = {}
    for sc, patches in sorted(atlas_by_sc.items()):
        vmeta = VCTOMO_20261223_VOLUMES[sc]
        hp = (harmos_dir / f"{sc}_transform.json") if harmos_dir is not None else None
        if hp is None or not hp.is_file():
            # Fail-closed: NEVER copy unwarped nabu coordinates as 20261223 vctomo coordinates!
            skipped_no_harmos[sc] = len(patches)
            print(f"[m7-multisheet] Skipping {len(patches)} ATLAS-15k patches for {sc}: no HARMOS transform at {hp}", flush=True)
            continue
        harmos = HarmosAlignV2.from_json_file(hp)
        # Batch-vectorize HARMOS warp across all patches of this scroll (1 call instead of N scalar calls!)
        n_p = len(patches)
        if not n_p:
            continue
        all_corners = np.empty((n_p, 9, 3), dtype=np.float64)
        for i, p in enumerate(patches):
            z0_n, z1_n, y0_n, y1_n, x0_n, x1_n = (float(v) for v in p["bbox_zyx"])
            k = 0
            for zv in (z0_n, z1_n):
                for yv in (y0_n, y1_n):
                    for xv in (x0_n, x1_n):
                        all_corners[i, k] = (xv, yv, zv)
                        k += 1
            all_corners[i, 8] = (0.5 * (x0_n + x1_n), 0.5 * (y0_n + y1_n), 0.5 * (z0_n + z1_n))
        mapped_all = harmos.old_xyz_to_new_xyz(all_corners.reshape(-1, 3)).reshape(n_p, 9, 3)

        for i, p in enumerate(patches):
            m9 = mapped_all[i]
            if not np.isfinite(m9).all():
                continue
            z0_n, z1_n, y0_n, y1_n, x0_n, x1_n = (int(v) for v in p["bbox_zyx"])
            cz_n = (z0_n + z1_n) // 2
            cy_n = (y0_n + y1_n) // 2
            cx_n = (x0_n + x1_n) // 2
            oz_n = max(0, cz_n - cube_size // 2)
            oy_n = max(0, cy_n - cube_size // 2)
            ox_n = max(0, cx_n - cube_size // 2)
            c8, ctr = m9[:8], m9[8]
            mapped_patch_bb = [
                int(math.floor(float(c8[:, 2].min()))),
                int(math.ceil(float(c8[:, 2].max()))),
                int(math.floor(float(c8[:, 1].min()))),
                int(math.ceil(float(c8[:, 1].max()))),
                int(math.floor(float(c8[:, 0].min()))),
                int(math.ceil(float(c8[:, 0].max()))),
            ]
            cz_v, cy_v, cx_v = float(ctr[2]), float(ctr[1]), float(ctr[0])
            oz_v = max(0, int(round(cz_v)) - cube_size // 2)
            oy_v = max(0, int(round(cy_v)) - cube_size // 2)
            ox_v = max(0, int(round(cx_v)) - cube_size // 2)
            try:
                # Guard BOTH source 2025* nabu box AND HARMOS-mapped 20261223 vctomo box with margin_z>=256!
                assert_multisheet_train_cube_allowed(
                    scroll=sc,
                    volume_id=vmeta["nabu_vid"],
                    z0=min(z0_n, oz_n), z1=max(z1_n, oz_n + cube_size),
                    y0=oy_n, y1=oy_n + cube_size,
                    x0=ox_n, x1=ox_n + cube_size,
                    margin_z=margin_z,
                    config_path=config_path,
                )
                assert_multisheet_train_cube_allowed(
                    scroll=sc,
                    volume_id=vmeta["vctomo_vid"],
                    z0=min(mapped_patch_bb[0], oz_v), z1=max(mapped_patch_bb[1], oz_v + cube_size),
                    y0=oy_v, y1=oy_v + cube_size,
                    x0=ox_v, x1=ox_v + cube_size,
                    margin_z=margin_z,
                    config_path=config_path,
                )
            except (ReservedRegionViolationError, ValidationLeakageError):
                continue
            atlas_cands_by_sc[sc].append({
                "source_kind": "atlas15k_harmos",
                "scroll": sc,
                "volume_id": vmeta["vctomo_vid"],
                "source_nabu_volume_id": vmeta["nabu_vid"],
                "vctomo_s3": vmeta["vctomo_s3"],
                "energy_kev": int(vmeta["energy_kev"]),
                "voxel_um": float(vmeta["voxel_um"]),
                "source_nabu_bbox_zyx": [oz_n, oz_n + cube_size, oy_n, oy_n + cube_size, ox_n, ox_n + cube_size],
                "bbox_zyx": [oz_v, oz_v + cube_size, oy_v, oy_v + cube_size, ox_v, ox_v + cube_size],
                "harmos_transform_path": str(hp),
                "atlas_patch_ids": [p["id"]],
                "atlas_parquet": p["parquet"],
                "atlas_row_idx": int(p["row_idx"]),
                "rossaat_pieces": [],
                "rossaat_dirs": [],
            })
        print(f"[m7-plan] ATLAS {sc}: {n_p} patches -> {len(atlas_cands_by_sc[sc])} HARMOS-guarded cubes", flush=True)

    for sc in atlas_cands_by_sc:
        cands = atlas_cands_by_sc[sc]
        order = rng.permutation(len(cands))
        atlas_cands_by_sc[sc] = [cands[int(i)] for i in order]

    selected_atlas: List[Dict[str, Any]] = []
    ptrs_a = {sc: 0 for sc in atlas_cands_by_sc}
    sc_list_a = sorted(atlas_cands_by_sc)
    while len(selected_atlas) < int(target_atlas_cubes) and sc_list_a:
        progressed = False
        for sc in sc_list_a:
            if ptrs_a[sc] < len(atlas_cands_by_sc[sc]) and len(selected_atlas) < int(target_atlas_cubes):
                selected_atlas.append(atlas_cands_by_sc[sc][ptrs_a[sc]])
                ptrs_a[sc] += 1
                progressed = True
        if not progressed:
            break

    all_cubes: List[Dict[str, Any]] = []
    for idx, c in enumerate(selected_ross + selected_atlas):
        c = dict(c)
        c["cube_id"] = f"m7ms_{c['source_kind'][:4]}_{c['scroll']}_{idx:04d}"
        c["cube_size"] = int(cube_size)
        all_cubes.append(c)

    # Write mandatory disclosure CSV + JSON (scroll_id, volume_id, z0, z1, y0, y1, x0, x1) + TrainingRegionLogger audit
    disc_csv = out_dir / "disclosure_regions_m7_multisheet_vctomo.csv"
    disc_json = out_dir / "disclosure_regions_m7_multisheet_vctomo.json"
    tr_csv = out_dir / "training_regions_m7_multisheet_vctomo.csv"
    tr_jsonl = out_dir / "training_regions_m7_multisheet_vctomo.jsonl"
    for p in (tr_csv, tr_jsonl):
        if p.exists():
            p.unlink()

    logger = TrainingRegionLogger(
        csv_path=tr_csv,
        jsonl_path=tr_jsonl,
        enforce_guard=True,
        config_path=config_path,
    )
    disc_rows: List[Dict[str, Any]] = []
    for c in all_cubes:
        z0, z1, y0, y1, x0, x1 = (int(v) for v in c["bbox_zyx"])
        assert_multisheet_train_cube_allowed(
            scroll=c["scroll"],
            volume_id=c["volume_id"],
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
            margin_z=margin_z,
            config_path=config_path,
        )
        logger.log_region(
            scroll=c["scroll"],
            volume_id=c["volume_id"],
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
            margin_z=margin_z,
            source_dataset=c["source_kind"],
            split="train",
            tag="m7_multisheet_vctomo",
        )
        disc_rows.append({
            "cube_id": c["cube_id"],
            "source_kind": c["source_kind"],
            "scroll_id": c["scroll"],
            "volume_id": c["volume_id"],
            "z0": z0,
            "z1": z1,
            "y0": y0,
            "y1": y1,
            "x0": x0,
            "x1": x1,
        })

    with disc_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["cube_id", "source_kind", "scroll_id", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1"])
        w.writeheader()
        w.writerows(disc_rows)
    disc_json.write_text(json.dumps(disc_rows, indent=2) + "\n", encoding="utf-8")

    audit = TrainingRegionLogger.verify_log_file(tr_csv, config_path=config_path)
    assert audit["violations"] == 0, f"DISCLOSURE AUDIT FAILED: {audit}"

    plan = {
        "schema": "vesuvius3d.m7_multisheet_vctomo.plan.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cube_size": int(cube_size),
        "margin_z": int(margin_z),
        "min_rossaat_sheets": int(min_rossaat_sheets),
        "heldout_excluded": sorted(STRICT_HELD_OUT_SCROLLS),
        "total_cubes": len(all_cubes),
        "rossaat_multisheet_cubes": len(selected_ross),
        "atlas15k_harmos_cubes": len(selected_atlas),
        "skipped_no_harmos": skipped_no_harmos,
        "by_scroll": dict(sorted(Counter(c["scroll"] for c in all_cubes).items())),
        "by_energy_kev": {str(k): int(v) for k, v in sorted(Counter(c["energy_kev"] for c in all_cubes).items())},
        "disclosure_audit": audit,
        "disclosure_csv": str(disc_csv),
        "disclosure_json": str(disc_json),
        "cubes": all_cubes,
    }
    plan_path = out_dir / "m7_multisheet_vctomo_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def load_tifxyz_mesh(tifxyz_dir: Path) -> np.ndarray:
    """Load `(H, W, 3)` XYZ float32 mesh from a VC3D `tifxyz` directory (`x.tif, y.tif, z.tif`)."""
    import tifffile

    x = tifffile.imread(tifxyz_dir / "x.tif").astype(np.float32)
    y = tifffile.imread(tifxyz_dir / "y.tif").astype(np.float32)
    z = tifffile.imread(tifxyz_dir / "z.tif").astype(np.float32)
    return np.stack((x, y, z), axis=-1)


def build_single_cube_npz(
    *,
    ct_u8: np.ndarray,
    rossaat_meshes_xyz: Sequence[np.ndarray],
    atlas_meshes_xyz: Sequence[np.ndarray],
    scroll: str,
    volume_id: str,
    origin_zyx: Tuple[int, int, int],
    out_npz_path: Path,
    source_kind: str = "rossaat_multisheet",
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fail-closed cube synthesis & `.npz` writer verified by `ReservedZGuard(margin_z=256)`."""
    cs = int(ct_u8.shape[0])
    if ct_u8.shape != (cs, cs, cs) or ct_u8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 cubic CT volume, got shape={ct_u8.shape}, dtype={ct_u8.dtype}")
    oz, oy, ox = (int(v) for v in origin_zyx)
    assert_multisheet_train_cube_allowed(
        scroll=scroll,
        volume_id=volume_id,
        z0=oz, z1=oz + cs,
        y0=oy, y1=oy + cs,
        x0=ox, x1=ox + cs,
        margin_z=margin_z,
        config_path=config_path,
    )
    prior, pstats = rasterize_multisheet_hull_prior(
        rossaat_meshes_xyz=rossaat_meshes_xyz,
        atlas_meshes_xyz=atlas_meshes_xyz,
        origin_zyx=(oz, oy, ox),
        cube_size=cs,
    )
    label, lstats = synthesize_multisheet_m7_label(ct_u8, prior)
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    bbox_zyx = np.asarray([oz, oz + cs, oy, oy + cs, ox, ox + cs], dtype=np.int64)
    np.savez_compressed(
        out_npz_path,
        ct=ct_u8,
        label=label,
        geom_prior=prior,
        scroll=np.asarray(canonicalize_any_scroll(scroll)),
        volume_id=np.asarray(str(volume_id)),
        recon_type=np.asarray("vctomo"),
        source_kind=np.asarray(str(source_kind)),
        bbox_zyx=bbox_zyx,
    )
    # Fail-closed final shard verification
    assert_shard_npz_allowed(
        out_npz_path,
        heldout_scrolls=STRICT_HELD_OUT_SCROLLS,
        margin_z=margin_z,
        require_bbox_for_all=True,
        config_path=config_path,
    )
    return {"prior_stats": pstats, "label_stats": lstats, "bbox_zyx": bbox_zyx.tolist()}


def _extract_2d_arrow_f32(cell: Any) -> np.ndarray:
    """Zero-copy Arrow 2D list-of-list float32 extraction."""
    n_rows = len(cell)
    if n_rows == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n_cols = len(cell[0])
    return (
        cell.values.flatten()
        .to_numpy(zero_copy_only=False)
        .astype(np.float32, copy=False)
        .reshape(n_rows, n_cols)
        .copy()
    )


def _rasterize_rossaat_cube_task(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    c = payload["cube"]
    gp_dir = Path(payload["gp_dir"])
    min_surf = int(payload["min_surf_voxels"])
    min_sand = int(payload["min_sandwich_voxels"])
    cs = int(c["cube_size"])
    z0, _, y0, _, x0, _ = (int(v) for v in c["bbox_zyx"])
    gp_path = gp_dir / f"{c['cube_id']}_gp.npz"
    if gp_path.is_file() and gp_path.stat().st_size > 200:
        gp = np.load(gp_path)["geom_prior"]
        st = {
            "active_rossaat_sheets": int(c.get("n_rossaat_hits", 0)),
            "active_atlas_sheets": 0,
            "surf_voxels": int((gp == PRIOR_SURF).sum()),
            "sandwich_voxels": int((gp == PRIOR_SANDWICH).sum()),
        }
        if st["surf_voxels"] >= min_surf and st["sandwich_voxels"] >= min_sand:
            return {**c, "prior_stats": st, "gp_file": gp_path.name}
        gp_path.unlink(missing_ok=True)
        return None

    meshes = [load_tifxyz_mesh(Path(d)) for d in c["rossaat_dirs"] if Path(d).is_dir()]
    if len(meshes) < 2:
        return None
    prior, st = rasterize_multisheet_hull_prior(
        rossaat_meshes_xyz=meshes,
        atlas_meshes_xyz=[],
        origin_zyx=(z0, y0, x0),
        cube_size=cs,
        rossaat_subdiv=8,
    )
    if st["surf_voxels"] < min_surf or st["sandwich_voxels"] < min_sand:
        return None
    tmp = gp_path.with_name(f".{gp_path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, geom_prior=prior)
    os.replace(tmp, gp_path)
    return {**c, "prior_stats": st, "gp_file": gp_path.name}


def rasterize_multisheet_priors(
    *,
    plan_path: Path,
    atlas_dir: Path,
    out_dir: Path,
    keep_rossaat_cubes: int = 450,
    keep_atlas_cubes: int = 200,
    min_rossaat_surf: int = 5000,
    min_rossaat_sandwich: int = 2000,
    min_atlas_surf: int = 2500,
    workers: int = 16,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Rasterize `192^3` `geom_prior` masks for planned cubes, filtering for real sandwiched gaps & HARMOS ATLAS GT."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cubes = list(plan["cubes"])
    margin_z = int(plan["margin_z"])
    if margin_z < DEFAULT_MARGIN_Z:
        raise ValueError(f"FAIL-CLOSED: plan margin_z={margin_z} < {DEFAULT_MARGIN_Z}")

    gp_dir = out_dir / "geom_priors"
    gp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ross_cands = [c for c in cubes if c["source_kind"] == "rossaat_multisheet"]
    atlas_cands = [c for c in cubes if c["source_kind"] == "atlas15k_harmos"]

    # 1) Rasterize ROSSAAT multi-sheet candidates across spawn workers (strictly requiring real sandwiched gaps!)
    ross_kept: List[Dict[str, Any]] = []
    payloads = [
        {"cube": c, "gp_dir": str(gp_dir), "min_surf_voxels": min_rossaat_surf, "min_sandwich_voxels": min_rossaat_sandwich}
        for c in ross_cands
    ]
    print(f"[m7-rasterize] Rasterizing {len(payloads)} ROSSAAT multi-sheet candidates (workers={workers})...", flush=True)
    if workers > 1 and len(payloads) > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_rasterize_rossaat_cube_task, p) for p in payloads]
            done_n = 0
            for fut in as_completed(futs):
                res = fut.result()
                done_n += 1
                if res is not None:
                    ross_kept.append(res)
                if done_n % 100 == 0 or done_n == len(payloads):
                    print(f"  [rossaat {done_n}/{len(payloads)}] kept={len(ross_kept)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        for p in payloads:
            res = _rasterize_rossaat_cube_task(p)
            if res is not None:
                ross_kept.append(res)

    # Round-robin balance kept ROSSAAT cubes across scrolls up to keep_rossaat_cubes (preferring richest sandwich_voxels!)
    ross_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in ross_kept:
        ross_by_sc[c["scroll"]].append(c)
    for sc in ross_by_sc:
        ross_by_sc[sc].sort(key=lambda r: r["prior_stats"]["sandwich_voxels"], reverse=True)
    sel_ross: List[Dict[str, Any]] = []
    ptrs = {sc: 0 for sc in ross_by_sc}
    while len(sel_ross) < int(keep_rossaat_cubes) and ross_by_sc:
        progressed = False
        for sc in sorted(ross_by_sc):
            if ptrs[sc] < len(ross_by_sc[sc]) and len(sel_ross) < int(keep_rossaat_cubes):
                sel_ross.append(ross_by_sc[sc][ptrs[sc]])
                ptrs[sc] += 1
                progressed = True
        if not progressed:
            break

    # 2) Load & HARMOS-warp ATLAS-15k manual-GT meshes by parquet, then rasterize pure y=1 + y=2 ignore priors!
    sel_atlas: List[Dict[str, Any]] = []
    if atlas_cands and int(keep_atlas_cubes) > 0:
        import pyarrow.parquet as pq

        by_pq: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in atlas_cands:
            by_pq[str(c["atlas_parquet"])].append(c)
        harmos_cache: Dict[str, HarmosAlignV2] = {}
        atlas_kept: List[Dict[str, Any]] = []
        print(f"[m7-rasterize] Warping & rasterizing {len(atlas_cands)} HARMOS ATLAS-15k candidates across {len(by_pq)} parquets...", flush=True)
        for pq_name, pq_cubes in sorted(by_pq.items()):
            t = pq.read_table(atlas_dir / "data" / pq_name, columns=["x", "y", "z"])
            xs, ys, zs = t["x"], t["y"], t["z"]
            for c in pq_cubes:
                sc = c["scroll"]
                hp = str(c["harmos_transform_path"])
                if sc not in harmos_cache:
                    harmos_cache[sc] = HarmosAlignV2.from_json_file(Path(hp))
                ri = int(c["atlas_row_idx"])
                mesh_old = np.stack((_extract_2d_arrow_f32(xs[ri]), _extract_2d_arrow_f32(ys[ri]), _extract_2d_arrow_f32(zs[ri])), axis=-1)
                mesh_new = warp_atlas_mesh_to_vctomo(mesh_old, harmos_cache[sc])
                cs = int(c["cube_size"])
                z0, _, y0, _, x0, _ = (int(v) for v in c["bbox_zyx"])
                prior, st = rasterize_multisheet_hull_prior(
                    rossaat_meshes_xyz=[],
                    atlas_meshes_xyz=[mesh_new],
                    origin_zyx=(z0, y0, x0),
                    cube_size=cs,
                    atlas_subdiv=3,
                )
                if st["surf_voxels"] < int(min_atlas_surf):
                    continue
                gp_path = gp_dir / f"{c['cube_id']}_gp.npz"
                tmp = gp_path.with_name(f".{gp_path.name}.{os.getpid()}.tmp.npz")
                np.savez_compressed(tmp, geom_prior=prior)
                os.replace(tmp, gp_path)
                atlas_kept.append({**c, "prior_stats": st, "gp_file": gp_path.name})
        # Round-robin balance across scrolls
        a_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in atlas_kept:
            a_by_sc[c["scroll"]].append(c)
        ptrs_a = {sc: 0 for sc in a_by_sc}
        while len(sel_atlas) < int(keep_atlas_cubes) and a_by_sc:
            progressed = False
            for sc in sorted(a_by_sc):
                if ptrs_a[sc] < len(a_by_sc[sc]) and len(sel_atlas) < int(keep_atlas_cubes):
                    sel_atlas.append(a_by_sc[sc][ptrs_a[sc]])
                    ptrs_a[sc] += 1
                    progressed = True
            if not progressed:
                break

    final_cubes = sel_ross + sel_atlas
    kept_gps = {c["gp_file"] for c in final_cubes}
    for p in gp_dir.glob("*_gp.npz"):
        if p.name not in kept_gps:
            p.unlink(missing_ok=True)

    # Rewrite final trimmed disclosure CSV + JSON verified with TrainingRegionLogger
    tr_csv = out_dir / "training_cubes_disclosure_guard.csv"
    tr_jsonl = out_dir / "training_cubes_disclosure_guard.jsonl"
    disc_csv = out_dir / "training_cubes_disclosure.csv"
    disc_json = out_dir / "training_cubes_disclosure.json"
    for p in (tr_csv, tr_jsonl):
        p.unlink(missing_ok=True)
    logger = TrainingRegionLogger(csv_path=tr_csv, jsonl_path=tr_jsonl, enforce_guard=True, config_path=config_path)
    disc_rows: List[Dict[str, Any]] = []
    for c in final_cubes:
        z0, z1, y0, y1, x0, x1 = (int(v) for v in c["bbox_zyx"])
        assert_multisheet_train_cube_allowed(
            scroll=c["scroll"], volume_id=c["volume_id"],
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
            margin_z=margin_z, config_path=config_path,
        )
        if c["source_kind"] == "atlas15k_harmos" and "source_nabu_bbox_zyx" in c:
            nz0, nz1, ny0, ny1, nx0, nx1 = (int(v) for v in c["source_nabu_bbox_zyx"])
            assert_multisheet_train_cube_allowed(
                scroll=c["scroll"], volume_id=c["source_nabu_volume_id"],
                z0=nz0, z1=nz1, y0=ny0, y1=ny1, x0=nx0, x1=nx1,
                margin_z=margin_z, config_path=config_path,
            )
        logger.log_region(
            scroll=c["scroll"], volume_id=c["volume_id"],
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
            margin_z=margin_z, source_dataset=c["source_kind"], split="train", tag="m7_multisheet_vctomo",
        )
        disc_rows.append({
            "cube_id": c["cube_id"], "source_kind": c["source_kind"],
            "scroll_id": c["scroll"], "volume_id": c["volume_id"],
            "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
        })
    with disc_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["cube_id", "source_kind", "scroll_id", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1"])
        w.writeheader()
        w.writerows(disc_rows)
    disc_json.write_text(json.dumps(disc_rows, indent=2) + "\n", encoding="utf-8")
    audit = TrainingRegionLogger.verify_log_file(tr_csv, config_path=config_path)
    assert audit["violations"] == 0, f"DISCLOSURE AUDIT FAILED: {audit}"

    ready_plan = {
        **plan,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cubes": len(final_cubes),
        "rossaat_multisheet_cubes": len(sel_ross),
        "atlas15k_harmos_cubes": len(sel_atlas),
        "by_scroll": dict(sorted(Counter(c["scroll"] for c in final_cubes).items())),
        "by_energy_kev": {str(k): int(v) for k, v in sorted(Counter(c["energy_kev"] for c in final_cubes).items())},
        "disclosure_audit": audit,
        "disclosure_csv": str(disc_csv),
        "disclosure_json": str(disc_json),
        "cubes": final_cubes,
    }
    ready_path = out_dir / "m7_multisheet_vctomo_ready_plan.json"
    ready_path.write_text(json.dumps(ready_plan, indent=2) + "\n", encoding="utf-8")
    print(
        f"[m7-rasterize DONE] kept={len(final_cubes)} (rossaat={len(sel_ross)}, atlas={len(sel_atlas)}) "
        f"energy={ready_plan['by_energy_kev']} violations=0 in {time.time() - t0:.1f}s -> {ready_path}",
        flush=True,
    )
    return ready_plan


def _open_s3_vcd3d_array(s3_url: str) -> Any:
    import s3fs
    import zarr

    try:
        import vc_delta3d  # noqa: F401
    except ImportError:
        pass
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or os.environ.get("HTTP_PROXY")
    cfg = {"proxies": {"http": proxy, "https": proxy}} if proxy else {}
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True, config_kwargs=cfg)
    path = s3_url[5:] if s3_url.startswith("s3://") else s3_url
    return zarr.open_array(store=zarr.storage.FsspecStore(fs, path=path.rstrip("/")), mode="r")


def build_multisheet_cubes_from_s3(
    *,
    plan_path: Path,
    geom_prior_dir: Path,
    out_dir: Path,
    workers: int = 12,
    sync_batch: int = 40,
    rsync_to_remote: Optional[str] = None,
    config_path: Optional[Path] = None,
    array_opener: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Stream `192^3` `20261223` `.vcd3d.zarr/0` cubes from S3, synthesize 3-class labels, & save `.npz` (resume-safe)."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    margin_z = int(plan["margin_z"])
    if margin_z < DEFAULT_MARGIN_Z:
        raise ValueError(f"FAIL-CLOSED: plan margin_z={margin_z} < {DEFAULT_MARGIN_Z}")
    cubes: List[Dict[str, Any]] = list(plan["cubes"])
    opener = array_opener or _open_s3_vcd3d_array

    train_dir = out_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    # Resume-safe check (local or remote target dir)
    existing: set[str] = {p.name for p in train_dir.glob("*.npz")}
    remote_host: Optional[str] = None
    remote_path: Optional[str] = None
    if rsync_to_remote:
        if ":" not in rsync_to_remote:
            raise ValueError(f"--rsync-to-remote must be HOST:/abs/path, got {rsync_to_remote!r}")
        remote_host, remote_path = rsync_to_remote.split(":", 1)
        remote_path = remote_path.rstrip("/")
        subprocess.run(
            ["ssh", "-o", "ControlMaster=no", "-o", "BatchMode=yes", remote_host, f"mkdir -p '{remote_path}/train'"],
            check=True,
        )
        ex_out = subprocess.run(
            [
                "ssh", "-o", "ControlMaster=no", "-o", "BatchMode=yes", remote_host,
                f"find '{remote_path}/train' -maxdepth 1 -name '*.npz' -printf '%f\\n' 2>/dev/null || true",
            ],
            capture_output=True, text=True, check=True,
        ).stdout
        existing.update(ln.strip() for ln in ex_out.splitlines() if ln.strip().endswith(".npz"))

    pending = [c for c in cubes if f"{c['cube_id']}.npz" not in existing]
    print(f"[m7-build] total={len(cubes)}, existing={len(existing)}, pending={len(pending)}", flush=True)

    by_url: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in pending:
        # Fail-closed guard BEFORE streaming any voxels from S3!
        z0, z1, y0, y1, x0, x1 = (int(v) for v in c["bbox_zyx"])
        assert_multisheet_train_cube_allowed(
            scroll=c["scroll"], volume_id=c["volume_id"],
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
            margin_z=margin_z, config_path=config_path,
        )
        if c["source_kind"] == "atlas15k_harmos" and "source_nabu_bbox_zyx" in c:
            nz0, nz1, ny0, ny1, nx0, nx1 = (int(v) for v in c["source_nabu_bbox_zyx"])
            assert_multisheet_train_cube_allowed(
                scroll=c["scroll"], volume_id=c["source_nabu_volume_id"],
                z0=nz0, z1=nz1, y0=ny0, y1=ny1, x0=nx0, x1=nx1,
                margin_z=margin_z, config_path=config_path,
            )
        by_url[str(c["vctomo_s3"])].append(c)

    t0 = time.time()
    done_n = 0
    bytes_out = 0
    tot_surf = 0
    tot_bg = 0
    tot_ign = 0
    upload_ex = ThreadPoolExecutor(max_workers=2) if rsync_to_remote else None
    upload_futs: List[Any] = []

    def _upload_batch(files: List[Path]) -> None:
        assert remote_host is not None and remote_path is not None
        if not files:
            return
        cmd = [
            "rsync", "-a", "--remove-source-files",
            "-e", "ssh -o ControlMaster=no -o BatchMode=yes -o Compression=no",
            *[str(p) for p in files],
            f"{remote_host}:{remote_path}/train/",
        ]
        subprocess.run(cmd, check=True)

    try:
        for ui, (s3_url, u_cubes) in enumerate(sorted(by_url.items()), 1):
            arr = opener(s3_url)
            sh = tuple(int(x) for x in arr.shape)
            print(f"  [vol {ui}/{len(by_url)}] {u_cubes[0]['scroll']} shape={sh} ({len(u_cubes)} cubes)", flush=True)

            def _one(c: Dict[str, Any]) -> Tuple[Path, int, Dict[str, int]]:
                cid = c["cube_id"]
                out_p = train_dir / f"{cid}.npz"
                cs = int(c["cube_size"])
                z0, z1, y0, y1, x0, x1 = (int(v) for v in c["bbox_zyx"])
                sl = [slice(max(st, 0), min(st + cs, sh[i])) for i, st in enumerate((z0, y0, x0))]
                ct = np.zeros((cs, cs, cs), dtype=np.uint8)
                if all(s.stop > s.start for s in sl):
                    dst = tuple(slice(s.start - st, s.stop - st) for s, st in zip(sl, (z0, y0, x0)))
                    for att in range(6):
                        try:
                            ct[dst] = np.asarray(arr[tuple(sl)], dtype=np.uint8)
                            break
                        except Exception as exc:
                            if att == 5:
                                raise RuntimeError(f"Cube {cid} S3 read failed: {exc}") from exc
                            time.sleep(min(20.0, 2.0 * (att + 1)))

                gp_file = c.get("gp_file") or f"{cid}_gp.npz"
                gp = np.load(geom_prior_dir / gp_file)["geom_prior"]
                label, lstats = synthesize_multisheet_m7_label(ct, gp)
                tmp = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp.npz")
                np.savez_compressed(
                    tmp,
                    ct=ct,
                    label=label,
                    scroll=np.asarray(canonicalize_any_scroll(c["scroll"])),
                    volume_id=np.asarray(str(c["volume_id"])),
                    bbox_zyx=np.asarray([z0, z1, y0, y1, x0, x1], dtype=np.int64),
                    recon_type=np.asarray("vctomo"),
                    source_kind=np.asarray(str(c["source_kind"])),
                    voxel_um=np.asarray(float(c["voxel_um"]), dtype=np.float32),
                    energy_kev=np.asarray(int(c["energy_kev"]), dtype=np.int32),
                )
                os.replace(tmp, out_p)
                return out_p, out_p.stat().st_size, lstats

            for i0 in range(0, len(u_cubes), max(1, int(sync_batch))):
                while upload_futs and len(upload_futs) >= 4:
                    upload_futs.pop(0).result()
                batch = u_cubes[i0 : i0 + int(sync_batch)]
                built_paths: List[Path] = []
                with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                    for fut in as_completed([ex.submit(_one, c) for c in batch]):
                        p_b, sz_b, lst = fut.result()
                        built_paths.append(p_b)
                        bytes_out += sz_b
                        tot_surf += lst["surf_voxels"]
                        tot_bg += lst["bg_voxels"]
                        tot_ign += lst["ignore_voxels"]
                        done_n += 1
                dt = max(time.time() - t0, 1e-6)
                print(
                    f"    [{done_n}/{len(pending)}] {bytes_out/1e9:.2f} GB ({done_n/dt:.2f} cube/s) "
                    f"surf={tot_surf/1e6:.1f}M bg={tot_bg/1e6:.1f}M",
                    flush=True,
                )
                if upload_ex is not None and built_paths:
                    upload_futs.append(upload_ex.submit(_upload_batch, built_paths))

        for uf in upload_futs:
            uf.result()
    finally:
        if upload_ex is not None:
            upload_ex.shutdown(wait=True)

    return {
        "built_cubes": done_n,
        "total_planned": len(cubes),
        "bytes_written": bytes_out,
        "surf_voxels": tot_surf,
        "bg_voxels": tot_bg,
        "ignore_voxels": tot_ign,
        "elapsed_s": round(time.time() - t0, 2),
    }


def finalize_multisheet_cubes(
    *,
    out_dir: Path,
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fail-closed audit of every `.npz` cube under `out_dir/train/` + label stats & manifest."""
    if int(margin_z) < DEFAULT_MARGIN_Z:
        raise ValueError(f"FAIL-CLOSED: margin_z must be >= {DEFAULT_MARGIN_Z}, got {margin_z}")
    train_dir = out_dir / "train"
    npzs = sorted(p for p in train_dir.glob("*.npz") if not p.name.startswith("."))
    if not npzs:
        raise RuntimeError(f"No .npz cubes found under {train_dir}")

    tot_surf = tot_bg = tot_ign = 0
    by_scroll: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    disc_rows: List[Dict[str, Any]] = []
    tot_bytes = 0

    for p in npzs:
        assert_shard_npz_allowed(
            p,
            heldout_scrolls=STRICT_HELD_OUT_SCROLLS,
            margin_z=int(margin_z),
            require_bbox_for_all=True,
            config_path=config_path,
        )
        tot_bytes += p.stat().st_size
        with np.load(p, allow_pickle=False) as d:
            sc = canonicalize_any_scroll(str(np.asarray(d["scroll"]).reshape(-1)[0]))
            vid = str(np.asarray(d["volume_id"]).reshape(-1)[0])
            src_k = str(np.asarray(d["source_kind"]).reshape(-1)[0]) if "source_kind" in d.files else "unknown"
            bb = [int(v) for v in np.asarray(d["bbox_zyx"]).reshape(-1)[:6]]
            assert_multisheet_train_cube_allowed(
                scroll=sc, volume_id=vid,
                z0=bb[0], z1=bb[1], y0=bb[2], y1=bb[3], x0=bb[4], x1=bb[5],
                margin_z=int(margin_z), config_path=config_path,
            )
            lbl = d["label"]
            tot_surf += int((lbl == M7_SURF).sum())
            tot_bg += int((lbl == M7_BG).sum())
            tot_ign += int((lbl == M7_IGNORE).sum())
        by_scroll[sc] += 1
        by_source[src_k] += 1
        disc_rows.append({
            "cube_id": p.stem, "source_kind": src_k, "scroll_id": sc, "volume_id": vid,
            "z0": bb[0], "z1": bb[1], "y0": bb[2], "y1": bb[3], "x0": bb[4], "x1": bb[5],
        })

    if tot_surf <= 0 or tot_bg <= 0:
        raise RuntimeError(f"Degenerate dataset label counts: surf={tot_surf}, bg={tot_bg}")

    disc_csv = out_dir / "training_cubes_disclosure.csv"
    disc_json = out_dir / "training_cubes_disclosure.json"
    with disc_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["cube_id", "source_kind", "scroll_id", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1"])
        w.writeheader()
        w.writerows(disc_rows)
    disc_json.write_text(json.dumps(disc_rows, indent=2) + "\n", encoding="utf-8")

    tot_vox = max(1, tot_surf + tot_bg + tot_ign)
    manifest = {
        "schema": "vesuvius3d.m7_multisheet_vctomo.manifest.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verified_cubes": len(npzs),
        "verified_violations": 0,
        "margin_z": int(margin_z),
        "total_gb": round(tot_bytes / 1e9, 3),
        "by_source": dict(sorted(by_source.items())),
        "by_scroll": dict(sorted(by_scroll.items())),
        "label_distribution": {
            "bg_0_frac": round(tot_bg / tot_vox, 5),
            "surf_1_frac": round(tot_surf / tot_vox, 5),
            "ignore_2_frac": round(tot_ign / tot_vox, 5),
            "bg_0_voxels": tot_bg,
            "surf_1_voxels": tot_surf,
            "ignore_2_voxels": tot_ign,
        },
        "disclosure_csv": str(disc_csv),
        "disclosure_json": str(disc_json),
    }
    (out_dir / "m7_multisheet_vctomo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".m7_multisheet_ready").write_text(f"verified {len(npzs)} cubes, 0 violations\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_pfs = Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data"))
    ap = argparse.ArgumentParser(description="Build Multi-Sheet 192^3 20261223 vctomo Cubes for SurfaceM7-vctomo")
    ap.add_argument("--py-overlay", default="")
    ap.add_argument("--mode", choices=["plan", "rasterize", "plan_rasterize", "build", "finalize"], default="plan")
    ap.add_argument("--pfs-root", type=Path, default=default_pfs, help="Portable data root (or $VESUVIUS_PFS_ROOT)")
    ap.add_argument("--rossaat-index", type=Path, default=None)
    ap.add_argument("--atlas-index", type=Path, default=None)
    ap.add_argument("--atlas-dir", type=Path, default=None)
    ap.add_argument("--harmos-dir", type=Path, default=None)
    ap.add_argument("--plan-path", type=Path, default=None)
    ap.add_argument("--geom-prior-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rsync-to-remote", default=None, help="Optional HOST:/abs/path to stream built cubes via rsync")
    ap.add_argument("--cube-size", type=int, default=192)
    ap.add_argument("--margin-z", type=int, default=DEFAULT_MARGIN_Z)
    ap.add_argument("--min-rossaat-sheets", type=int, default=3)
    ap.add_argument("--target-rossaat-cubes", type=int, default=900)
    ap.add_argument("--target-atlas-cubes", type=int, default=250)
    ap.add_argument("--keep-rossaat-cubes", type=int, default=450)
    ap.add_argument("--keep-atlas-cubes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sync-batch", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args(argv)

    ross_idx = args.rossaat_index or (args.pfs_root / "disclosure_audit/rossaat_20261223_strict_m256_legal.json")
    atlas_idx = args.atlas_index or (args.pfs_root / "disclosure_audit/atlas15k_strict_m256_legal.json")
    atlas_dir = args.atlas_dir or (args.pfs_root / "hf_data/ATLAS-15k")
    harmos_dir = args.harmos_dir or (args.pfs_root / "eval_crops/harmos")
    out_dir = args.out_dir or (args.pfs_root / "shards/m7_multisheet_vctomo_v1")

    if args.mode in ("plan", "plan_rasterize"):
        plan = plan_multisheet_vctomo_cubes(
            rossaat_index_path=ross_idx,
            atlas_index_path=atlas_idx,
            out_dir=out_dir,
            harmos_dir=harmos_dir,
            cube_size=args.cube_size,
            margin_z=args.margin_z,
            min_rossaat_sheets=args.min_rossaat_sheets,
            target_rossaat_cubes=args.target_rossaat_cubes,
            target_atlas_cubes=args.target_atlas_cubes,
            seed=args.seed,
            config_path=args.config,
        )
        print(
            f"[m7-multisheet plan DONE] total={plan['total_cubes']} "
            f"(rossaat={plan['rossaat_multisheet_cubes']}, atlas={plan['atlas15k_harmos_cubes']}) "
            f"energy={plan['by_energy_kev']} violations={plan['disclosure_audit']['violations']}",
            flush=True,
        )
    if args.mode in ("rasterize", "plan_rasterize"):
        pp = args.plan_path or (out_dir / "m7_multisheet_vctomo_plan.json")
        rasterize_multisheet_priors(
            plan_path=pp,
            atlas_dir=atlas_dir,
            out_dir=out_dir,
            keep_rossaat_cubes=args.keep_rossaat_cubes,
            keep_atlas_cubes=args.keep_atlas_cubes,
            workers=args.workers,
            config_path=args.config,
        )
    elif args.mode == "build":
        pp = args.plan_path or (out_dir / "m7_multisheet_vctomo_ready_plan.json")
        gp_dir = args.geom_prior_dir or (out_dir / "geom_priors")
        res = build_multisheet_cubes_from_s3(
            plan_path=pp,
            geom_prior_dir=gp_dir,
            out_dir=out_dir,
            workers=args.workers,
            sync_batch=args.sync_batch,
            rsync_to_remote=args.rsync_to_remote,
            config_path=args.config,
        )
        print(f"[m7-multisheet build DONE] {json.dumps(res)}", flush=True)
    elif args.mode == "finalize":
        mf = finalize_multisheet_cubes(out_dir=out_dir, margin_z=args.margin_z, config_path=args.config)
        print(f"[m7-multisheet finalize DONE] {json.dumps(mf)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
