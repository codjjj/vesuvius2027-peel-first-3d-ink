#!/usr/bin/env python3
"""Wave-18 Clean Sub-Pixel `vctomo` + `AutoFocus3D-v3` + Legal Blank-Papyrus Shard Builder.

Builds TWO strictly compliant, uncompressed `.tar` shard archives compatible with
`SlabShardDataset` / `DualChannelSlabShardDataset` (`scripts/train_nestor_af_lpai.py`)
plus Wave-18 sub-voxel sidecar supervision (`face_offset`, `written_side`, `packing`, `score`):

  (A) `w18_dreamskid_vctomo_subpix.tar`:
      - Clean non-GP `Dreamskid/herculabels v2026.12.27.1` (`prize_3d == True`) ink slabs across
        `PHerc0009B, PHerc0139, PHerc0343P, PHerc0814` (HARMOS-warped onto `20261223* vctomo`)
        and `PHerc0500P2` (`20250820143440`, `9.362 um`), combining:
          1. 100% of valid dense human-labeled `2d/` canvases (`surface/{x,y,z}.tif`, `ink.png`,
             `vouched.png`, `geometry/{face_offset.tif,face_basis.png,packing.png}`, `written_side`),
          2. Diverse high-SNR local tangent-fitted `3d/` `team_2um_map_*` + human canvases
             (with per-pixel `face_offset`, `packing`, `written_side`, and `0-255` `score`).
      - Every slab is `K=25` layers (`verso -> recto`, `256x256`, `uint8`) centered on the
        measured written recto face (`face_offset`) with residual per-pixel `face_offset` (`float16`).

  (B) `w18_legal_blank_vctomo.tar`:
      - ~250-300 verified blank-papyrus `25x256x256` `uint8` `verso -> recto` slabs (`ink=0`,
        valid papyrus sheet mask, air-only tiles rejected) sampled strictly from:
          * `PHerc0268` (`20261223214137` `vctomo`, hard clamp `z in [2500, 8000]`,
            `>= +1,810 vx` below conservative `z_res_eff=9,810`) via legal ROSSAAT traced sheets.
          * `PHerc0800` (`20250521135224` confirmed-blank, hard clamp `z in [3500, 10500]`,
            `>= +1,000 vx` below `[11500, 14000)` eval moat & `>= +5,698 vx` below `z_res=16,198`)
            via legal `ATLAS-15k` (`3DINK_PRIZE_ALLOWED == True`) curved patches.

Hard Fail-Closed Compliance Firewalls (enforced from line 1 before ANY CT read or write):
  1. `ReservedZGuard` (`src/vesuvius3d/reserved_guard.py`, `margin_z=256`) on target AND source bboxes.
  2. Strict 10-scroll held-out / stress / virgin-lockbox blocklist
     (`PHerc1447, PHerc1451, PHerc0841, PHerc0211, PHerc0358, PHerc0826, PHerc1545,
       PHerc0306B, PHerc0846A, PHerc0846B`).
  3. Strict `PHerc0800` eval-moat firewall with extra safety buffer (`[10500, 14500)` blocked!).
  4. Strict task-specific scroll/volume/Z-window allowlists (`0` GP scrolls in ink corpus).
  5. Mandatory row-level disclosure CSV (`training_disclosure_w18.csv`) written via
     `TrainingRegionLogger` and verified with `TrainingRegionLogger.verify_log_file`.

Three modular subcommands for clean remote S3 streaming + local verification:
  - `plan`: Build verified `256x256` surface-grid tile specs (`w18_tile_specs/*.npz` + `w18_tile_plan.json`).
  - `stream`: Stream raw CT via in-memory block cache from S3 Zarr v2/v3 (`vcd3d`), sample `ct_nat`,
              verify every shard (`assert_shard_npz_allowed`), pack uncompressed `.tar` archives,
              and emit `training_disclosure_w18.csv`.
  - `verify`: Verify both `.tar` archives (`index_tar_shards`, `assert_shard_npz_allowed`,
              `TrainingRegionLogger.verify_log_file`, summary statistics).
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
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

# Allow pure-NumPy environments (without PyTorch) to import vesuvius3d geometry/guard helpers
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
from vesuvius3d.data.harvest_shards import (
    CLASS_AIR_CRACK,
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ValidationLeakageError,
    canonicalize_any_scroll,
)
from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    TrainingRegionLogger,
    assert_crop_allowed,
    assert_shard_npz_allowed,
)

S3_ROOT = "s3://vesuvius-challenge-open-data"

DEFAULT_MARGIN_Z: int = 256
DEFAULT_TILE_SIZE: int = 256
DEFAULT_SLAB_K: int = 25

# Hard 10-scroll held-out dev, 4-scroll stress, and 3-scroll virgin lockbox blocklist
W18_BLOCKED_SCROLLS = frozenset({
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
})

# PHerc0800 blank-eval moats ([5000, 5600), [6600, 7200), [11500, 14000)) with generous safety buffers!
W18_PHERC0800_MOAT_RAW: Tuple[int, int] = (11500, 14000)
W18_PHERC0800_MOAT_GUARDED: Tuple[int, int] = (10500, 14500)
W18_PHERC0800_MOATS_GUARDED: Tuple[Tuple[int, int], ...] = (
    (4800, 5800),
    (6400, 7400),
    (10500, 14500),
)

# Task-specific legal scroll/volume registries
W18_INK_VOLUMES: Dict[str, Dict[str, Any]] = {
    "PHerc0009B": {
        "nabu_vid": "20250521125136",
        "target_vid": "20261223152530",
        "s3_url": f"{S3_ROOT}/PHerc0009B/volumes/20261223152530-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 8.640,
        "energy_kev": 116,
        "needs_harmos": True,
        "recon_type": "vctomo",
        "shelf": "8.64um",
    },
    "PHerc0139": {
        "nabu_vid": "20250728140407",
        "target_vid": "20261223220525",
        "s3_url": f"{S3_ROOT}/PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 9.362,
        "energy_kev": 113,
        "needs_harmos": True,
        "recon_type": "vctomo",
        "shelf": "9.36um",
    },
    "PHerc0343P": {
        "nabu_vid": "20250521134555",
        "target_vid": "20261223151716",
        "s3_url": f"{S3_ROOT}/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 8.640,
        "energy_kev": 116,
        "needs_harmos": True,
        "recon_type": "vctomo",
        "shelf": "8.64um",
        # Dreamskid team_2um_map_pherc0343p written_side points outward away from umb_PHerc0343 (94.7% inverted); flip to inward verso->recto
        "team_map_ws_flip": True,
    },
    "PHerc0500P2": {
        "nabu_vid": "20250820143440",
        "target_vid": "20250820143440",
        "s3_url": f"{S3_ROOT}/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 9.362,
        "energy_kev": 113,
        "needs_harmos": False,
        "recon_type": "nabu",
        "shelf": "9.36um",
        # PHerc0500P2 was scanned 90 deg sideways relative to papyrus roll axis; rot90(k=1) aligns recto fibers horizontally (0% -> 100% polarity!)
        "canonical_rot90_k": 1,
    },
    "PHerc0814": {
        "nabu_vid": "20250804134230",
        "target_vid": "20261223201937",
        "s3_url": f"{S3_ROOT}/PHerc0814/volumes/20261223201937-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 9.362,
        "energy_kev": 113,
        "needs_harmos": True,
        "recon_type": "vctomo",
        "shelf": "9.36um",
    },
}

W18_BLANK_VOLUMES: Dict[str, Dict[str, Any]] = {
    "PHerc0268": {
        "target_vid": "20261223214137",
        "s3_url": f"{S3_ROOT}/PHerc0268/volumes/20261223214137-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 8.640,
        "energy_kev": 116,
        "recon_type": "vctomo",
        "z_window": (2500, 8000),  # >= +1,810 vx below z_res_eff=9,810!
    },
    "PHerc0800": {
        "target_vid": "20250521135224",
        "s3_url": f"{S3_ROOT}/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0",
        "voxel_um": 8.640,
        "energy_kev": 116,
        "recon_type": "nabu",
        "z_window": (3500, 10500),  # >= +1,000 vx below [11500, 14000) moat & >= +5,698 vx below z_res=16,198!
    },
}


# ---------------------------------------------------------------------------
# 1. Fail-Closed Compliance Guard (Enforced Before Any Read or Write!)
# ---------------------------------------------------------------------------


def assert_w18_region_allowed(
    *,
    scroll: str,
    volume_id: str,
    z0: int,
    z1: int,
    y0: Optional[int] = None,
    y1: Optional[int] = None,
    x0: Optional[int] = None,
    x1: Optional[int] = None,
    corpus: str = "ink",
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fail-closed Wave-18 compliance firewall for ink & blank-papyrus corpora."""
    sc = canonicalize_any_scroll(scroll)
    if sc in W18_BLOCKED_SCROLLS:
        raise ValidationLeakageError(
            f"W18 FIREWALL BLOCKED: scroll={sc!r} is in strict held-out/stress/lockbox blocklist"
        )

    if corpus == "ink":
        if sc not in W18_INK_VOLUMES:
            raise ValidationLeakageError(
                f"W18 INK FIREWALL BLOCKED: only clean non-GP scrolls {sorted(W18_INK_VOLUMES)} allowed, got {sc!r}"
            )
        vmeta = W18_INK_VOLUMES[sc]
        allowed_vids = {vmeta["target_vid"], vmeta["nabu_vid"]}
        if str(volume_id).strip() not in allowed_vids:
            raise ValidationLeakageError(
                f"W18 INK FIREWALL BLOCKED: unexpected volume_id={volume_id!r} for {sc} (allowed={sorted(allowed_vids)})"
            )
    elif corpus == "blank":
        if sc not in W18_BLANK_VOLUMES:
            raise ValidationLeakageError(
                f"W18 BLANK FIREWALL BLOCKED: only {sorted(W18_BLANK_VOLUMES)} allowed, got {sc!r}"
            )
        vmeta = W18_BLANK_VOLUMES[sc]
        if str(volume_id).strip() != vmeta["target_vid"]:
            raise ValidationLeakageError(
                f"W18 BLANK FIREWALL BLOCKED: expected volume_id={vmeta['target_vid']} for {sc}, got {volume_id!r}"
            )
        z_lo, z_hi = vmeta["z_window"]
        if int(z0) < z_lo or int(z1) > z_hi:
            raise ValidationLeakageError(
                f"W18 BLANK Z-WINDOW BLOCKED: {sc} [{z0}, {z1}) outside strict legal window [{z_lo}, {z_hi}]"
            )
    else:
        raise ValueError(f"Unknown corpus={corpus!r}; expected 'ink' or 'blank'")

    # Hard PHerc0800 blank-eval moat guards with generous safety buffers
    if sc == "PHerc0800":
        for moat_lo, moat_hi in W18_PHERC0800_MOATS_GUARDED:
            if int(z1) > moat_lo and int(z0) < moat_hi:
                raise ValidationLeakageError(
                    f"W18 PHERC0800 MOAT BLOCKED: z=[{z0}, {z1}) overlaps guarded blank-eval moat [{moat_lo}, {moat_hi})"
                )

    # Always enforce ReservedZGuard with margin_z (raises ReservedRegionViolationError on any overlap!)
    return assert_crop_allowed(
        scroll=sc,
        volume_id=str(volume_id).strip(),
        z0=int(z0),
        z1=int(z1),
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        margin_z=int(margin_z),
        level=0,
        config_path=config_path,
    )


def _parse_strict_nonneg_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        return iv if iv >= 0 else None
    return None


def is_catalogued_prize3d_entry(fentry: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    """Fail-closed per-file/per-canvas check requiring explicit `rows > 0` and `prize_3d_rows == rows`."""
    if not isinstance(fentry, dict):
        return False, "uncatalogued canvas/file entry (missing from catalogue.json)"
    r_tot = _parse_strict_nonneg_int(fentry.get("rows"))
    if r_tot is None or r_tot <= 0:
        return False, f"missing or non-positive rows={fentry.get('rows')!r}"
    r_p3 = _parse_strict_nonneg_int(fentry.get("prize_3d_rows"))
    if r_p3 is None or r_p3 <= 0:
        return False, f"missing or non-positive prize_3d_rows={fentry.get('prize_3d_rows')!r}"
    if r_p3 != r_tot:
        return False, f"partial prize_3d coverage ({r_p3}/{r_tot} rows)"
    return True, ""


def load_verified_prize3d_zones(
    catalogue: Dict[str, Any],
) -> Tuple[frozenset[str], Dict[str, str]]:
    """Fail-closed Dreamskid `catalogue.json` zone filter for the 3D Ink Detection Prize.

    A zone is accepted ONLY when ALL four conditions hold:
      1. Zone exists in `catalogue["zones"]` (list of dicts with `"id"`, or dict keyed by zone id).
      2. `str(zone.get("reserved_model") or "").strip().lower() == "no"`.
      3. `not bool(zone.get("author_caution"))` (zero author caution against 3D use).
      4. Every file entry for the zone in `catalogue["files"]` / `catalogue["model_map_files"]`
         explicitly declares `rows > 0` AND `prize_3d_rows == rows` (so aggregate `prize_3d_rows == rows > 0`,
         never silently accepting missing/zero `rows`).

    Rejects `chen_pherc0009b_hand`, `chen_pherc0500p2_hand`, `chen_pherc0814_hand`,
    `chen_pherc0139_hand`, and any `reserved_model="not recorded"` or unverified zone fail-closed!
    """
    if not isinstance(catalogue, dict):
        raise ValueError(f"Expected dict for Dreamskid catalogue.json, got {type(catalogue).__name__}")
    raw_zones = catalogue.get("zones")
    if not raw_zones:
        raise ValueError("Dreamskid catalogue.json missing required non-empty 'zones' registry (fail-closed)")

    zones_by_id: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_zones, list):
        for item in raw_zones:
            if isinstance(item, dict) and item.get("id"):
                zones_by_id[str(item["id"])] = item
    elif isinstance(raw_zones, dict):
        for zid, item in raw_zones.items():
            if isinstance(item, dict):
                zones_by_id[str(zid)] = item
    else:
        raise ValueError(f"Unsupported catalogue.json['zones'] type: {type(raw_zones).__name__}")
    if not zones_by_id:
        raise ValueError("Dreamskid catalogue.json['zones'] yielded zero zone entries (fail-closed)")

    zone_rows: Dict[str, int] = defaultdict(int)
    zone_p3_rows: Dict[str, int] = defaultdict(int)
    zone_bad_entry_reason: Dict[str, str] = {}
    for fk in ("files", "model_map_files"):
        for fentry in catalogue.get(fk) or []:
            if not isinstance(fentry, dict):
                continue
            zid = str(fentry.get("zone") or "").strip()
            if not zid:
                parts = str(fentry.get("path") or "").split("/")
                if len(parts) >= 4:
                    zid = parts[3]
            if not zid:
                continue
            ok_f, reason_f = is_catalogued_prize3d_entry(fentry)
            if not ok_f:
                zone_bad_entry_reason.setdefault(zid, reason_f)
                continue
            zone_rows[zid] += int(fentry["rows"])
            zone_p3_rows[zid] += int(fentry["prize_3d_rows"])

    allowed: set[str] = set()
    rejected: Dict[str, str] = {}
    for zid, zinfo in sorted(zones_by_id.items()):
        res_model = str(zinfo.get("reserved_model") or "").strip().lower()
        if res_model != "no":
            rejected[zid] = f"reserved_model={zinfo.get('reserved_model')!r} != 'no'"
            continue
        if zinfo.get("author_caution"):
            rejected[zid] = f"author_caution={zinfo.get('author_caution')!r}"
            continue
        if zid in zone_bad_entry_reason:
            rejected[zid] = f"invalid file entry ({zone_bad_entry_reason[zid]})"
            continue
        p3 = int(zone_p3_rows.get(zid, 0))
        tot = int(zone_rows.get(zid, 0))
        if tot <= 0 or p3 <= 0 or p3 != tot:
            rejected[zid] = f"unverified prize_3d row counts (prize_3d_rows={p3}, rows={tot})"
            continue
        allowed.add(zid)

    return frozenset(allowed), rejected


def assert_dreamskid_zone_allowed(
    zone: str,
    allowed_zones: frozenset[str],
    rejected_reasons: Optional[Dict[str, str]] = None,
) -> None:
    """Fail-closed guard raising `ValidationLeakageError` if `zone` is not in verified `prize_3d` zones."""
    z = str(zone or "").strip()
    if not z or z not in allowed_zones:
        reason = (rejected_reasons or {}).get(z, "absent from verified prize_3d==True catalogue zones")
        raise ValidationLeakageError(
            f"W18 DREAMSKID ZONE FIREWALL BLOCKED: zone={z!r} rejected ({reason})"
        )


# ---------------------------------------------------------------------------
# 2. Geometry Helpers (2D Dreamskid Canvas, 3D Tangent Fit, ROSSAAT, ATLAS)
# ---------------------------------------------------------------------------


def _load_tif_f32(path: Path) -> np.ndarray:
    try:
        import tifffile

        return np.asarray(tifffile.imread(str(path)), dtype=np.float32)
    except ImportError:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        return np.asarray(Image.open(str(path)), dtype=np.float32)


def _load_png_u8(path: Path) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(path), dtype=np.uint8)


def _extract_2d_arrow_f32(cell: Any) -> np.ndarray:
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


def _unit_normals_from_grid_zyx(pts_zyx: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute unit normals `(H, W, 3)` in `(z, y, x)` order via finite differences on `(H, W, 3)` grid."""
    pts = np.asarray(pts_zyx, dtype=np.float64)
    # Use xyz order for standard cross product, then reorder back to zyx
    pts_xyz = pts[..., ::-1]
    pts_clean = np.where(valid[..., None], pts_xyz, np.nan)
    n_xyz = sheet_normals_xyz(pts_clean)
    n_zyx = n_xyz[..., ::-1]
    norm = np.linalg.norm(n_zyx, axis=-1, keepdims=True)
    ok = np.isfinite(norm[..., 0]) & (norm[..., 0] > 1e-6)
    out = np.zeros_like(pts, dtype=np.float32)
    out[ok] = (n_zyx[ok] / norm[ok]).astype(np.float32)
    return out


def _align_normal_sign_to_reference(
    nrm_zyx: np.ndarray,
    valid: np.ndarray,
    ref_nrm_zyx: np.ndarray,
) -> float:
    """Return `+1.0` or `-1.0` aligning `nrm_zyx` with `ref_nrm_zyx` (median dot product > 0)."""
    ok = valid & (np.linalg.norm(nrm_zyx, axis=-1) > 0.5) & (np.linalg.norm(ref_nrm_zyx, axis=-1) > 0.5)
    if not np.any(ok):
        return 1.0
    dots = np.sum(nrm_zyx[ok] * ref_nrm_zyx[ok], axis=-1)
    return 1.0 if float(np.median(dots)) >= 0.0 else -1.0


def _align_normal_to_umbilicus_v2r(
    pts_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    valid: np.ndarray,
    center_xy: Tuple[float, float],
) -> np.ndarray:
    """Orient blank-papyrus surface normals consistently inward (`verso -> recto`, toward scroll axis)."""
    ok = valid & (np.linalg.norm(nrm_zyx, axis=-1) > 0.5)
    if not np.any(ok):
        return nrm_zyx
    cx, cy = float(center_xy[0]), float(center_xy[1])
    to_axis_y = cy - pts_zyx[ok, 1]
    to_axis_x = cx - pts_zyx[ok, 2]
    dots = to_axis_y * nrm_zyx[ok, 1] + to_axis_x * nrm_zyx[ok, 2]
    sign = 1.0 if float(np.median(dots)) >= 0.0 else -1.0
    return (nrm_zyx * sign).astype(np.float32)


def _upsample_lattice_to_tile(
    lattice_arr: np.ndarray,
    y0: int,
    x0: int,
    tile_size: int,
    *,
    order: int = 1,
    cval: float = float("nan"),
) -> np.ndarray:
    """Sample Dreamskid 1/4-lattice `(cell (i, j) = canvas pixel (4*i+2, 4*j+2))` onto a `tile_size^2` grid."""
    yy = (np.arange(y0, y0 + tile_size, dtype=np.float32) - 2.0) * 0.25
    xx = (np.arange(x0, x0 + tile_size, dtype=np.float32) - 2.0) * 0.25
    gy, gx = np.meshgrid(yy, xx, indexing="ij")
    coords = np.stack([gy, gx], axis=0)
    if order == 0:
        return ndimage.map_coordinates(lattice_arr, coords, order=0, mode="constant", cval=cval)
    # Bilinear interpolation respecting NaN mask
    arr = np.asarray(lattice_arr, dtype=np.float32)
    fin = np.isfinite(arr).astype(np.float32)
    vals = np.where(np.isfinite(arr), arr, 0.0)
    num = ndimage.map_coordinates(vals, coords, order=1, mode="constant", cval=0.0)
    den = ndimage.map_coordinates(fin, coords, order=1, mode="constant", cval=0.0)
    out = np.full((tile_size, tile_size), cval, dtype=np.float32)
    ok = den > 0.5
    out[ok] = num[ok] / den[ok]
    return out


def _sample_tifxyz_subgrid(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    scale_yx: Tuple[float, float],
    y0: int,
    x0: int,
    tile_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample `(tile_size, tile_size, 3)` level-0 `(z, y, x)` coordinates from a tifxyz mesh."""
    sy, sx = float(scale_yx[0]), float(scale_yx[1])
    gy = np.arange(y0, y0 + tile_size, dtype=np.float32) * sy
    gx = np.arange(x0, x0 + tile_size, dtype=np.float32) * sx
    mg_y, mg_x = np.meshgrid(gy, gx, indexing="ij")

    valid_src = (
        np.isfinite(x_grid) & np.isfinite(y_grid) & np.isfinite(z_grid)
        & ((x_grid != 0.0) | (y_grid != 0.0) | (z_grid != 0.0))
        & (x_grid > -1.0) & (y_grid > -1.0) & (z_grid > -1.0)
    )
    coords = np.stack([mg_y, mg_x], axis=0)
    v_interp = ndimage.map_coordinates(valid_src.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    valid = v_interp > 0.999

    out = np.full((tile_size, tile_size, 3), np.nan, dtype=np.float32)
    if np.any(valid):
        xs = ndimage.map_coordinates(np.where(valid_src, x_grid, 0.0), coords, order=1, mode="nearest")
        ys = ndimage.map_coordinates(np.where(valid_src, y_grid, 0.0), coords, order=1, mode="nearest")
        zs = ndimage.map_coordinates(np.where(valid_src, z_grid, 0.0), coords, order=1, mode="nearest")
        out[..., 0] = np.where(valid, zs, np.nan)
        out[..., 1] = np.where(valid, ys, np.nan)
        out[..., 2] = np.where(valid, xs, np.nan)
    return out, valid


def _warp_grid_zyx_harmos(
    pts_old_zyx: np.ndarray,
    valid: np.ndarray,
    harmos: HarmosAlignV2,
    *,
    grid_samples: int = 33,
) -> np.ndarray:
    """Warp `(H, W, 3)` `(z, y, x)` grid from `2025*` nabu to `20261223* vctomo` via `HarmosAlignV2`.

    Uses `33x33` displacement-field evaluation + normalized bilinear interpolation (~40x speedup,
    `~0.0004 vx` median / `~0.002 vx` max error vs exact), automatically falling back to exact
    per-pixel evaluation whenever a tile crosses any HARMOS `missing_slices` step or has sparse holes.
    """
    out = np.full_like(pts_old_zyx, np.nan, dtype=np.float32)
    if not np.any(valid):
        return out
    H, W = pts_old_zyx.shape[:2]
    pts_xyz = pts_old_zyx[..., ::-1].astype(np.float64)
    n_old_xyz = sheet_normals_xyz(np.where(valid[..., None], pts_xyz, np.nan))

    # Check whether any HARMOS missing-slice step discontinuity intersects this tile's Z span
    tx = getattr(harmos, "_tx", None)
    fine = getattr(tx, "fine", None) if tx is not None else None
    ms_list = (fine.get("missing_slices", ()) if isinstance(fine, dict) else ()) or getattr(tx, "_missing_slices_fallback", ())
    zv = pts_old_zyx[valid, 0]
    z_lo, z_hi = float(zv.min()) - 2.0, float(zv.max()) + 2.0
    hits_missing_slice = any(z_lo <= float(mz) <= z_hi for mz in ms_list)

    if (not hits_missing_slice) and H >= 64 and W >= 64:
        gs = min(int(grid_samples), H, W)
        iy = np.linspace(0, H - 1, gs).round().astype(int)
        ix = np.linspace(0, W - 1, gs).round().astype(int)
        sub_v = valid[np.ix_(iy, ix)]
        sub_p = pts_xyz[np.ix_(iy, ix)]
        sub_n = n_old_xyz[np.ix_(iy, ix)]
        if int(sub_v.sum()) >= 16:
            sub_disp = np.full((gs, gs, 3), np.nan, dtype=np.float64)
            mapped_sub = harmos.old_xyz_to_new_xyz(sub_p[sub_v], normal_old_xyz=sub_n[sub_v])
            sub_disp[sub_v] = mapped_sub - sub_p[sub_v]
            gy, gx = np.meshgrid(np.linspace(0.0, gs - 1.0, H), np.linspace(0.0, gs - 1.0, W), indexing="ij")
            coords = np.stack([gy, gx], axis=0)
            fin = np.isfinite(sub_disp[..., 0]).astype(np.float64)
            den = ndimage.map_coordinates(fin, coords, order=1, mode="nearest")
            if float((den[valid] > 0.5).mean()) > 0.999:
                disp_full = np.empty((H, W, 3), dtype=np.float64)
                for c in range(3):
                    num = ndimage.map_coordinates(np.where(fin > 0.5, sub_disp[..., c], 0.0), coords, order=1, mode="nearest")
                    disp_full[..., c] = num / np.maximum(den, 1e-6)
                mapped_xyz = pts_xyz + disp_full
                out[valid] = mapped_xyz[valid][:, ::-1].astype(np.float32)
                return out

    # Exact per-pixel fallback
    mapped_xyz = harmos.old_xyz_to_new_xyz(pts_xyz[valid], normal_old_xyz=n_old_xyz[valid])
    out[valid] = mapped_xyz[:, ::-1].astype(np.float32)
    return out


def _fit_local_cubic_sheet(
    pts_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    center_zyx: np.ndarray,
    n_v2r: np.ndarray,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Fit a smooth degree-3 polynomial sheet `w(u, v)` around `center_zyx` with Huber IRLS.

    Returns `(grid_pts_zyx, grid_nrm_zyx, e_u, e_v, med_residual)` or `None` if ill-conditioned.
    """
    n_v2r = np.asarray(n_v2r, dtype=np.float64)
    n_norm = float(np.linalg.norm(n_v2r))
    if not math.isfinite(n_norm) or n_norm < 1e-6:
        return None
    n_v2r = n_v2r / n_norm

    # Build stable right-handed tangent basis (e_u, e_v, n_v2r) aligned roughly with scroll Z axis
    z_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n_v2r, z_axis))) > 0.9:
        z_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_v = z_axis - float(np.dot(z_axis, n_v2r)) * n_v2r
    e_v /= max(float(np.linalg.norm(e_v)), 1e-8)
    e_u = np.cross(e_v, n_v2r)
    e_u /= max(float(np.linalg.norm(e_u)), 1e-8)

    rel = pts_zyx.astype(np.float64) - center_zyx.astype(np.float64)[None, :]
    u = rel @ e_u
    v = rel @ e_v
    w = rel @ n_v2r

    half = 0.5 * tile_size
    in_box = (np.abs(u) <= half + 24.0) & (np.abs(v) <= half + 24.0) & (np.abs(w) <= 24.0)
    if int(in_box.sum()) < 80:
        return None
    us = u[in_box] / half
    vs = v[in_box] / half
    ws = w[in_box]

    # Check spatial span (must cover at least 35% of tile in both u and v)
    if (us.max() - us.min()) < 0.7 or (vs.max() - vs.min()) < 0.7:
        return None

    def _design(ua: np.ndarray, va: np.ndarray) -> np.ndarray:
        return np.stack(
            [np.ones_like(ua), ua, va, ua * ua, ua * va, va * va, ua**3, ua * ua * va, ua * va * va, va**3],
            axis=-1,
        )

    A = _design(us, vs)
    wt = np.ones_like(ws)
    reg = np.diag([0.0, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 5e-3, 5e-3, 5e-3, 5e-3])
    coef = np.zeros(10, dtype=np.float64)
    for _ in range(3):
        Aw = A * wt[:, None]
        lhs = Aw.T @ A + reg
        rhs = Aw.T @ ws
        try:
            coef = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            return None
        res = np.abs(ws - A @ coef)
        wt = np.where(res <= 2.0, 1.0, 2.0 / np.maximum(res, 1e-6))

    med_res = float(np.median(np.abs(ws - A @ coef)))
    if med_res > 1.8:
        return None

    # Evaluate on exact (tile_size, tile_size) grid
    coords_1d = np.arange(tile_size, dtype=np.float64) - half + 0.5
    gv, gu = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    un = (gu / half).ravel()
    vn = (gv / half).ravel()
    w_grid = (_design(un, vn) @ coef).reshape(tile_size, tile_size)

    # Analytic derivatives dw/du, dw/dv for exact surface normal on the curved sheet
    c = coef
    dw_du = (c[1] + 2 * c[3] * un + c[4] * vn + 3 * c[6] * un * un + 2 * c[7] * un * vn + c[8] * vn * vn) / half
    dw_dv = (c[2] + c[4] * un + 2 * c[5] * vn + c[7] * un * un + 2 * c[8] * un * vn + 3 * c[9] * vn * vn) / half
    dw_du = dw_du.reshape(tile_size, tile_size)
    dw_dv = dw_dv.reshape(tile_size, tile_size)

    pts_grid = (
        center_zyx.astype(np.float64)[None, None, :]
        + gu[..., None] * e_u[None, None, :]
        + gv[..., None] * e_v[None, None, :]
        + w_grid[..., None] * n_v2r[None, None, :]
    ).astype(np.float32)

    # Normal = normalize(n_v2r - dw/du * e_u - dw/dv * e_v) (strictly oriented along +n_v2r!)
    n_grid = (
        n_v2r[None, None, :]
        - dw_du[..., None] * e_u[None, None, :]
        - dw_dv[..., None] * e_v[None, None, :]
    )
    n_grid /= np.maximum(np.linalg.norm(n_grid, axis=-1, keepdims=True), 1e-8)
    return pts_grid, n_grid.astype(np.float32), e_u.astype(np.float32), e_v.astype(np.float32), med_res


def _centerline_from_ink(ink_bin: np.ndarray) -> np.ndarray:
    """Extract clean 1-3 px medial centerline spine from a binary ink mask (pure SciPy, zero skimage req)."""
    b = np.asarray(ink_bin, dtype=bool)
    if not np.any(b):
        return np.zeros(b.shape, dtype=np.uint8)
    dist = ndimage.distance_transform_edt(b)
    loc_max = dist == ndimage.maximum_filter(dist, size=3)
    spine = b & loc_max & (dist >= 1.0)
    if not np.any(spine):
        spine = b
    return ndimage.binary_dilation(spine, iterations=1).astype(np.uint8) & b.astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Subcommand 1: `plan` (LPAI devspace -> builds verified tile specs)
# ---------------------------------------------------------------------------


def plan_w18_tiles(
    *,
    dreamskid_dir: Path,
    harmos_dir: Path,
    rossaat_index: Path,
    atlas_index: Path,
    atlas_dir: Path,
    out_dir: Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    slab_k: int = DEFAULT_SLAB_K,
    margin_z: int = DEFAULT_MARGIN_Z,
    max_human_2d_tiles: int = 500,
    max_team_map_tiles: int = 350,
    max_blank_0268: int = 150,
    max_blank_0800: int = 150,
    seed: int = 20261228,
    reuse_existing_human: bool = False,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Plan and save strictly compliance-verified Wave-18 tile specifications (zero S3 access required)."""
    _pq_mod: Any = None

    def _pq() -> Any:
        nonlocal _pq_mod
        if _pq_mod is None:
            import pyarrow.parquet as pq
            _pq_mod = pq
        return _pq_mod

    out_dir.mkdir(parents=True, exist_ok=True)
    spec_dir = out_dir / "tile_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    harmos_cache: Dict[str, HarmosAlignV2] = {}

    def _get_harmos(sc: str) -> HarmosAlignV2:
        if sc not in harmos_cache:
            hp = harmos_dir / f"{sc}_transform.json"
            if not hp.is_file():
                raise FileNotFoundError(f"Missing HARMOS transform for {sc}: {hp}")
            harmos_cache[sc] = HarmosAlignV2.from_json_file(hp)
        return harmos_cache[sc]

    cat_path = dreamskid_dir / "catalogue.json"
    if not cat_path.is_file():
        raise FileNotFoundError(f"Missing required Dreamskid compliance catalogue: {cat_path}")
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    allowed_zones, rejected_zone_reasons = load_verified_prize3d_zones(cat)
    print(
        f"[plan:catalogue] Verified prize_3d zones={len(allowed_zones)}, "
        f"rejected={len(rejected_zone_reasons)}",
        flush=True,
    )
    cat_by_canvas: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for f in cat.get("files", []) + cat.get("model_map_files", []):
        parts = f["path"].split("/")
        if len(parts) >= 5:
            cat_by_canvas[(parts[3], Path(parts[4]).stem)] = f

    planned_tiles: List[Dict[str, Any]] = []
    slab_half = slab_k // 2 + 4  # generous Z padding for bounding-box safety

    # Pre-index all 3d/*.parquet files by (scroll, zone, canvas) for exact pointwise normal verification
    p3d_index: Dict[Tuple[str, str, str], Path] = {}
    if (dreamskid_dir / "3d").is_dir():
        for p3 in (dreamskid_dir / "3d").rglob("*.parquet"):
            p3d_index[(canonicalize_any_scroll(p3.parts[-3]), p3.parts[-2], p3.stem)] = p3

    # ---- PART A1: ALL Human 2D Canvases (`PHerc0009B, PHerc0139, PHerc0814, PHerc0500P2`) ----
    dk2 = dreamskid_dir / "2d"
    existing_human = sorted(spec_dir.glob("w18dk_hum_*.npz")) if reuse_existing_human else []
    if existing_human:
        print(f"[plan:human2d] Reusing {len(existing_human)} already-verified dense human tile specs...", flush=True)
        for sp in existing_human:
            with np.load(sp, allow_pickle=False) as d_h:
                meta = json.loads(str(d_h["meta_json"].item()))
            zone_h = str(meta.get("zone", ""))
            assert_dreamskid_zone_allowed(zone_h, allowed_zones, rejected_zone_reasons)
            canvas_h = str(meta.get("canvas", "")).strip()
            if canvas_h:
                ok_c, reason_c = is_catalogued_prize3d_entry(cat_by_canvas.get((zone_h, canvas_h)))
                if not ok_c:
                    raise ValidationLeakageError(
                        f"W18 DREAMSKID CANVAS FIREWALL BLOCKED: {zone_h}/{canvas_h} rejected ({reason_c})"
                    )
            sc = canonicalize_any_scroll(meta["scroll"])
            vmeta = W18_INK_VOLUMES[sc]
            z0_b, z1_b, y0_b, y1_b, x0_b, x1_b = (int(v) for v in meta["bbox_zyx"])
            assert_w18_region_allowed(
                scroll=sc, volume_id=vmeta["target_vid"],
                z0=z0_b, z1=z1_b, y0=y0_b, y1=y1_b, x0=x0_b, x1=x1_b,
                corpus="ink", margin_z=margin_z, config_path=config_path,
            )
            planned_tiles.append({**meta, "s3_url": vmeta["s3_url"], "spec_file": sp.name})
    elif dk2.is_dir():
        human_candidates: List[Dict[str, Any]] = []
        rejected_human_by_zone: Counter = Counter()
        rec_files = sorted(dk2.rglob("record.json"))
        print(f"[plan:human2d] Scanning {len(rec_files)} staged 2d/ canvases...", flush=True)
        for rec_p in rec_files:
            cdir = rec_p.parent
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            sc = canonicalize_any_scroll(rec["scroll"])
            if sc not in W18_INK_VOLUMES:
                continue
            vmeta = W18_INK_VOLUMES[sc]
            zone = str(rec["zone"])
            canvas = str(rec["canvas"])
            # FAIL-CLOSED catalogue.json zone + canvas firewall (rejects reserved_model != 'no',
            # author_caution truthy, uncatalogued canvas, missing/zero rows, or prize_3d_rows != rows!)
            if zone not in allowed_zones:
                rejected_human_by_zone[zone] += 1
                continue
            cat_file = cat_by_canvas.get((zone, canvas))
            ok_canvas, _ = is_catalogued_prize3d_entry(cat_file)
            if not ok_canvas:
                rejected_human_by_zone[f"{zone}/{canvas}"] += 1
                continue
            smeta_p = cdir / "surface" / "meta.json"
            lat_p = cdir / "geometry" / "lattice.json"
            if not (smeta_p.is_file() and (cdir / "ink.png").is_file() and (cdir / "vouched.png").is_file()):
                continue
            x_g = _load_tif_f32(cdir / "surface" / "x.tif")
            y_g = _load_tif_f32(cdir / "surface" / "y.tif")
            z_g = _load_tif_f32(cdir / "surface" / "z.tif")
            ink_img = _load_png_u8(cdir / "ink.png") > 0
            vouch_img = _load_png_u8(cdir / "vouched.png") > 0
            H, W = ink_img.shape[:2]
            sy = float(x_g.shape[0] - 1) / max(float(H - 1), 1.0)
            sx = float(x_g.shape[1] - 1) / max(float(W - 1), 1.0)
            scale_yx = (sy, sx)

            ws_val = 1
            if lat_p.is_file():
                lat = json.loads(lat_p.read_text(encoding="utf-8"))
                if lat.get("written_side") in (-1, 1):
                    ws_val = int(lat["written_side"])
            elif (zone, canvas) in cat_by_canvas:
                w0 = cat_by_canvas[(zone, canvas)].get("written_side")
                if w0 in (-1, 1):
                    ws_val = int(w0)

            # Dreamskid library canvas normal = cross(d/dx, d/dy) = -sheet_normals_xyz(x, y, z)
            # (verified -0.9998..-1.0000 across 59/59 matched 2d/3d canvases). Still verify pointwise when 3d exists!
            ref_sign = -1.0
            p3d_cand = p3d_index.get((sc, zone, canvas))
            if p3d_cand is not None and p3d_cand.is_file():
                t_ref = _pq().ParquetFile(p3d_cand).read_row_group(0, columns=["points_zyx", "normals_zyx"])
                pts_r = t_ref["points_zyx"].to_pylist()
                nrm_r = t_ref["normals_zyx"].to_pylist()
                pts_g_zyx = np.stack([z_g, y_g, x_g], axis=-1).astype(np.float64)
                n_full_zyx = sheet_normals_xyz(pts_g_zyx[..., ::-1])[..., ::-1]
                ok_g = np.isfinite(pts_g_zyx).all(axis=-1) & np.isfinite(n_full_zyx).all(axis=-1) & (z_g > 0.0)
                pts_flat = pts_g_zyx[ok_g][::2]
                n_flat = n_full_zyx[ok_g][::2]
                if len(pts_flat) > 0 and pts_r:
                    step_r = max(1, len(pts_r) // 25)
                    dots = []
                    for pl, nl in zip(pts_r[::step_r], nrm_r[::step_r]):
                        if pl and nl and len(pl) == len(nl):
                            p0 = np.asarray(pl[0], dtype=np.float64)
                            n0 = np.asarray(nl[0], dtype=np.float64)
                            idx_near = int(np.argmin(np.sum((pts_flat - p0) ** 2, axis=-1)))
                            dots.append(float(np.dot(n_flat[idx_near], n0)))
                    if dots:
                        med_dot = float(np.median(dots))
                        ref_sign = 1.0 if med_dot >= 0.0 else -1.0

            # Tile grid over canvas (stride = tile_size so zero spatial duplicate tiles!)
            stride = tile_size
            for y0 in range(0, max(1, H - tile_size + 1), stride):
                for x0 in range(0, max(1, W - tile_size + 1), stride):
                    v_tile = vouch_img[y0 : y0 + tile_size, x0 : x0 + tile_size]
                    v_px = int(v_tile.sum())
                    if v_px < 4096:
                        continue
                    i_tile = ink_img[y0 : y0 + tile_size, x0 : x0 + tile_size] & v_tile
                    ink_px = int(i_tile.sum())
                    # Keep ALL ink-bearing tiles (>= 64 ink px) + up to 20% vouched pure-blank tiles
                    if ink_px < 64 and rng.random() > 0.15:
                        continue
                    human_candidates.append({
                        "cdir": cdir,
                        "scroll": sc,
                        "zone": zone,
                        "canvas": canvas,
                        "y0": y0,
                        "x0": x0,
                        "ink_px": ink_px,
                        "v_px": v_px,
                        "scale_yx": scale_yx,
                        "ws_val": ws_val,
                        "ref_sign": ref_sign,
                    })

        # Prioritize ALL ink-bearing tiles across all 4 scrolls evenly, then vouched blank tiles
        ink_cands = [c for c in human_candidates if c["ink_px"] >= 64]
        blk_cands = [c for c in human_candidates if c["ink_px"] < 64]
        rng.shuffle(ink_cands)
        rng.shuffle(blk_cands)
        # Round-robin across scrolls so no single scroll dominates
        by_sc_h: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in ink_cands:
            by_sc_h[c["scroll"]].append(c)
        for c in blk_cands:
            by_sc_h[c["scroll"]].append(c)

        sel_human: List[Dict[str, Any]] = []
        ptrs = {sc: 0 for sc in by_sc_h}
        while len(sel_human) < int(max_human_2d_tiles) and by_sc_h:
            prog = False
            for sc in sorted(by_sc_h):
                if ptrs[sc] < len(by_sc_h[sc]) and len(sel_human) < int(max_human_2d_tiles):
                    sel_human.append(by_sc_h[sc][ptrs[sc]])
                    ptrs[sc] += 1
                    prog = True
            if not prog:
                break

        # Group selected tiles by canvas dir so each canvas TIF/PNG is loaded strictly ONCE!
        sel_human.sort(key=lambda c: (str(c["cdir"]), int(c["y0"]), int(c["x0"])))
        canvas_cache: Dict[Path, Tuple[Any, ...]] = {}
        n_h_saved = 0
        for idx, cand in enumerate(sel_human):
            cdir = cand["cdir"]
            sc = cand["scroll"]
            vmeta = W18_INK_VOLUMES[sc]
            if cdir not in canvas_cache:
                canvas_cache.clear()  # keep RAM tiny!
                x_g = _load_tif_f32(cdir / "surface" / "x.tif")
                y_g = _load_tif_f32(cdir / "surface" / "y.tif")
                z_g = _load_tif_f32(cdir / "surface" / "z.tif")
                ink_i = _load_png_u8(cdir / "ink.png") > 0
                vou_i = _load_png_u8(cdir / "vouched.png") > 0
                fo_l = _load_tif_f32(cdir / "geometry" / "face_offset.tif") if (cdir / "geometry" / "face_offset.tif").is_file() else None
                fb_l = _load_png_u8(cdir / "geometry" / "face_basis.png") if (cdir / "geometry" / "face_basis.png").is_file() else None
                pk_l = _load_png_u8(cdir / "geometry" / "packing.png") if (cdir / "geometry" / "packing.png").is_file() else None
                canvas_cache[cdir] = (x_g, y_g, z_g, ink_i, vou_i, fo_l, fb_l, pk_l)
            x_g, y_g, z_g, ink_i, vou_i, fo_l, fb_l, pk_l = canvas_cache[cdir]

            y0, x0 = int(cand["y0"]), int(cand["x0"])
            pts_old, valid = _sample_tifxyz_subgrid(x_g, y_g, z_g, cand["scale_yx"], y0, x0, tile_size)
            if float(valid.mean()) < 0.70:
                continue

            # Compute unit normal in 2025 coords aligned to Dreamskid library convention, then multiply by written_side -> verso -> recto!
            nrm_old = _unit_normals_from_grid_zyx(pts_old, valid) * float(cand["ref_sign"])
            ws_sign = float(cand["ws_val"])

            # Sample face_offset (along library normal) & packing from 1/4 lattice
            fo_tile = np.full((tile_size, tile_size), np.nan, dtype=np.float32)
            if fo_l is not None:
                fo_raw = np.where(np.isfinite(fo_l), fo_l, np.nan)
                if fb_l is not None:
                    fo_raw = np.where(fb_l == 1, fo_raw, np.nan)
                fo_tile = _upsample_lattice_to_tile(fo_raw, y0, x0, tile_size, order=1, cval=float("nan"))
            pk_tile = np.zeros((tile_size, tile_size), dtype=np.float32)
            if pk_l is not None:
                pk_raw = np.where(pk_l <= 2, pk_l.astype(np.float32), 0.0)
                pk_tile = _upsample_lattice_to_tile(pk_raw, y0, x0, tile_size, order=0, cval=0.0)

            # Convert face_offset into verso->recto sign (`fo_v2r = fo_lib * ws_sign`), center slab on median measured recto face!
            fo_v2r = fo_tile * ws_sign
            fin_fo = np.isfinite(fo_v2r) & valid
            fo_med_v2r = float(np.median(fo_v2r[fin_fo])) if int(fin_fo.sum()) >= 64 else 0.0
            if abs(fo_med_v2r) > 16.0:
                continue
            fo_res_v2r = np.where(fin_fo, fo_v2r - fo_med_v2r, np.nan).astype(np.float16)

            # Shift sampling surface to true measured written recto face in 2025 coords BEFORE HARMOS warp!
            n_v2r_old = nrm_old * ws_sign
            pts_recto_old = pts_old + fo_med_v2r * n_v2r_old

            if vmeta["needs_harmos"]:
                harmos = _get_harmos(sc)
                pts_tgt = _warp_grid_zyx_harmos(pts_recto_old, valid, harmos)
                pts_plus = _warp_grid_zyx_harmos(pts_recto_old + n_v2r_old, valid, harmos)
                n_v2r_tgt = pts_plus - pts_tgt
                nn = np.linalg.norm(n_v2r_tgt, axis=-1, keepdims=True)
                ok_n = valid & np.isfinite(nn[..., 0]) & (nn[..., 0] > 0.2)
                n_v2r_tgt = np.where(ok_n[..., None], n_v2r_tgt / np.maximum(nn, 1e-6), 0.0).astype(np.float32)
                valid = ok_n & np.isfinite(pts_tgt).all(axis=-1)
            else:
                pts_tgt = pts_recto_old.astype(np.float32)
                n_v2r_tgt = n_v2r_old.astype(np.float32)
                valid = valid & np.isfinite(pts_tgt).all(axis=-1) & (np.linalg.norm(n_v2r_tgt, axis=-1) > 0.5)

            if float(valid.mean()) < 0.70:
                continue

            p_v = pts_tgt[valid]
            z0_b = max(0, int(math.floor(float(p_v[:, 0].min()))) - slab_half)
            z1_b = int(math.ceil(float(p_v[:, 0].max()))) + slab_half + 1
            y0_b = max(0, int(math.floor(float(p_v[:, 1].min()))) - slab_half)
            y1_b = int(math.ceil(float(p_v[:, 1].max()))) + slab_half + 1
            x0_b = max(0, int(math.floor(float(p_v[:, 2].min()))) - slab_half)
            x1_b = int(math.ceil(float(p_v[:, 2].max()))) + slab_half + 1

            # Fail-closed guard!
            assert_w18_region_allowed(
                scroll=sc, volume_id=vmeta["target_vid"],
                z0=z0_b, z1=z1_b, y0=y0_b, y1=y1_b, x0=x0_b, x1=x1_b,
                corpus="ink", margin_z=margin_z, config_path=config_path,
            )

            v_t = vou_i[y0 : y0 + tile_size, x0 : x0 + tile_size] & valid
            i_t = ink_i[y0 : y0 + tile_size, x0 : x0 + tile_size] & v_t
            ink_mask = np.full((tile_size, tile_size), CLASS_IGNORE, dtype=np.uint8)
            ink_mask[v_t & (~i_t)] = CLASS_SHEET_BG
            ink_mask[i_t] = CLASS_INK
            centerline = _centerline_from_ink(i_t)
            score_u8 = np.where(i_t, 255, 0).astype(np.uint8)

            shard_id = f"w18dk_hum_{sc}_{n_h_saved:04d}"
            meta = {
                "shard_id": shard_id,
                "corpus": "ink",
                "archive": "w18_dreamskid_vctomo_subpix.tar",
                "label_source": "human",
                "scroll": sc,
                "volume_id": vmeta["target_vid"],
                "recon_type": vmeta["recon_type"],
                "voxel_um": vmeta["voxel_um"],
                "energy_kev": vmeta["energy_kev"],
                "zone": cand["zone"],
                "canvas": cand["canvas"],
                "canvas_yx": [y0, x0],
                "written_side": 1,
                "dreamskid_raw_written_side": int(cand["ws_val"]),
                "face_offset_median_v2r_vx": round(fo_med_v2r, 4),
                "face_offset_measured_frac": round(float(fin_fo.mean()), 4),
                "ink_px": int(i_t.sum()),
                "bg_px": int((ink_mask == CLASS_SHEET_BG).sum()),
                "bbox_zyx": [z0_b, z1_b, y0_b, y1_b, x0_b, x1_b],
            }
            spec_p = spec_dir / f"{shard_id}.npz"
            np.savez_compressed(
                spec_p,
                pts_zyx=pts_tgt,
                nrm_zyx=n_v2r_tgt,
                valid_mask=valid.astype(np.uint8),
                ink_mask=ink_mask,
                centerline=centerline,
                face_offset=fo_res_v2r,
                written_side=np.int8(1),
                packing=pk_tile.astype(np.float16),
                score=score_u8,
                bbox_zyx=np.asarray([z0_b, z1_b, y0_b, y1_b, x0_b, x1_b], dtype=np.int64),
                meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
            )
            planned_tiles.append({**meta, "s3_url": vmeta["s3_url"], "spec_file": spec_p.name})
            n_h_saved += 1
            if n_h_saved % 100 == 0:
                print(f"  [plan:human2d] {n_h_saved}/{len(sel_human)} tiles saved ({time.time()-t0:.1f}s)", flush=True)
        if rejected_human_by_zone:
            print(
                f"[plan:human2d] Blocked {sum(rejected_human_by_zone.values())} non-compliant 2d/ canvases "
                f"by catalogue.json guard: {dict(sorted(rejected_human_by_zone.items()))}",
                flush=True,
            )
        print(f"[plan:human2d] Planned {n_h_saved} dense human tiles ({time.time()-t0:.1f}s)", flush=True)

    # ---- PART A2: High-SNR `team_2um_map_*` Tiles from `3d/` Parquets (all 5 clean scrolls!) ----
    mm_files_by_sc: Dict[str, List[Path]] = defaultdict(list)
    if (dreamskid_dir / "3d").is_dir():
        for p in sorted((dreamskid_dir / "3d").rglob("*.parquet")):
            sc = canonicalize_any_scroll(p.parts[-3])
            zone = p.parts[-2]
            if sc in W18_INK_VOLUMES and zone.startswith("team_2um_map_") and zone in allowed_zones:
                mm_files_by_sc[sc].append(p)

    # Budget evenly across available team_2um_map scrolls (0139, 0814, 0009B, 0343P, 0500P2)
    per_sc_quota = {
        "PHerc0139": 100,
        "PHerc0814": 90,
        "PHerc0009B": 75,
        "PHerc0500P2": 65,
        "PHerc0343P": 25,
    }
    n_mm_saved = 0
    for sc in sorted(mm_files_by_sc):
        quota = min(int(per_sc_quota.get(sc, 50)), max(0, int(max_team_map_tiles) - n_mm_saved))
        if quota <= 0:
            continue
        vmeta = W18_INK_VOLUMES[sc]
        flist = list(mm_files_by_sc[sc])
        rng.shuffle(flist)
        per_file_cap = max(3, int(math.ceil(quota / max(1, len(flist))) * 2))
        sc_saved = 0

        for pf_path in flist:
            if sc_saved >= quota:
                break
            rel = pf_path.relative_to(dreamskid_dir).as_posix()
            gp_path = dreamskid_dir / "geometry" / (rel[:-len(".parquet")] + ".geometry.parquet")
            sc_path = dreamskid_dir / "scores" / (rel[:-len(".parquet")] + ".scores.parquet")
            if not gp_path.is_file():
                continue

            # Read 3d parquet (row-level polylines) + geometry (point-level)
            tbl = _pq().read_table(pf_path, columns=["points_zyx", "normals_zyx", "label", "prize_3d"])
            gtbl = _pq().read_table(gp_path, columns=["row", "face_offset", "face_basis", "written_side", "packing"])
            score_by_row: Dict[int, np.ndarray] = {}
            if sc_path.is_file():
                stbl = _pq().read_table(sc_path, columns=["source_row", "score"])
                sr_r = stbl["source_row"].to_pylist()
                sr_s = stbl["score"].to_pylist()
                for ri_s, sc_vals in zip(sr_r, sr_s):
                    if ri_s is None or sc_vals is None:
                        continue
                    if isinstance(sc_vals, (list, tuple, np.ndarray)):
                        score_by_row[int(ri_s)] = np.clip(np.asarray(sc_vals, dtype=np.int32), 0, 255).astype(np.uint8)
                    else:
                        score_by_row[int(ri_s)] = np.asarray([int(max(0, min(255, int(sc_vals))))], dtype=np.uint8)

            # Flatten points using arrow offsets (fast & zero python loops over millions of points!)
            p3_arr = tbl["prize_3d"].to_numpy(zero_copy_only=False)
            lbl_py = tbl["label"].to_pylist()
            pts_col = tbl["points_zyx"].to_pylist()
            nrm_col = tbl["normals_zyx"].to_pylist()

            # Group geometry arrays by row index
            g_row = gtbl["row"].to_numpy(zero_copy_only=False)
            g_fo = gtbl["face_offset"].to_numpy(zero_copy_only=False).astype(np.float32)
            g_fb = gtbl["face_basis"].to_numpy(zero_copy_only=False)
            g_ws = gtbl["written_side"].to_numpy(zero_copy_only=False)
            g_pk = gtbl["packing"].to_numpy(zero_copy_only=False).astype(np.float32)

            # Fast row boundaries in g_row (sorted by row)
            row_starts = np.searchsorted(g_row, np.arange(tbl.num_rows), side="left")
            row_ends = np.searchsorted(g_row, np.arange(tbl.num_rows), side="right")

            pts_list, nrm_list, ink_list, fo_list, fb_list, pk_list, sc_list, ws_list = [], [], [], [], [], [], [], []
            for r_i in range(tbl.num_rows):
                if not p3_arr[r_i]:
                    continue
                pl = pts_col[r_i]
                nl = nrm_col[r_i]
                if not pl or not nl or len(pl) != len(nl):
                    continue
                n_p = len(pl)
                s0, s1 = int(row_starts[r_i]), int(row_ends[r_i])
                if (s1 - s0) != n_p:
                    continue
                pts_list.append(np.asarray(pl, dtype=np.float32))
                nrm_list.append(np.asarray(nl, dtype=np.float32))
                is_ink = 1 if str(lbl_py[r_i]) == "ink" else 0
                ink_list.append(np.full(n_p, is_ink, dtype=np.uint8))
                fo_list.append(g_fo[s0:s1])
                fb_list.append(g_fb[s0:s1])
                pk_list.append(g_pk[s0:s1])
                ws_list.append(g_ws[s0:s1])
                rv_arr = score_by_row.get(r_i)
                if rv_arr is not None and len(rv_arr) == n_p:
                    sc_list.append(rv_arr)
                elif rv_arr is not None and len(rv_arr) > 0:
                    sc_list.append(np.full(n_p, int(np.median(rv_arr)), dtype=np.uint8))
                else:
                    sc_list.append(np.full(n_p, 255 if is_ink else 0, dtype=np.uint8))

            if not pts_list:
                continue
            all_pts = np.concatenate(pts_list, axis=0)
            all_nrm = np.concatenate(nrm_list, axis=0)
            all_ink = np.concatenate(ink_list, axis=0)
            all_fo = np.concatenate(fo_list, axis=0)
            all_fb = np.concatenate(fb_list, axis=0)
            all_pk = np.concatenate(pk_list, axis=0)
            all_sc = np.concatenate(sc_list, axis=0)
            all_ws = np.concatenate(ws_list, axis=0)

            # Determine dominant file written_side
            ws_nz = all_ws[(all_ws == 1) | (all_ws == -1)]
            ws_sign = float(1 if int((ws_nz == 1).sum()) >= int((ws_nz == -1).sum()) else -1) if ws_nz.size else 1.0

            # Pick spatially separated ink seed points (stride >= 240 vx in 3D)
            ink_idxs = np.flatnonzero(all_ink == 1)
            if ink_idxs.size < 40:
                continue
            rng.shuffle(ink_idxs)
            chosen_centers: List[np.ndarray] = []
            file_saved = 0

            for idx_seed in ink_idxs[: min(ink_idxs.size, 800)]:
                if file_saved >= per_file_cap or sc_saved >= quota:
                    break
                ctr = all_pts[idx_seed]
                if any(float(np.linalg.norm(ctr - c0)) < 240.0 for c0 in chosen_centers):
                    continue
                # Fast bounding-box prefilter around ctr
                d_linf = np.max(np.abs(all_pts - ctr[None, :]), axis=-1)
                near = np.flatnonzero(d_linf <= 200.0)
                if near.size < 160:
                    continue
                n_c = all_nrm[idx_seed]
                n_c_norm = float(np.linalg.norm(n_c))
                if n_c_norm < 0.5:
                    continue
                n_c = n_c / n_c_norm
                same_ori = (all_nrm[near] @ n_c) >= 0.70
                near = near[same_ori]
                if near.size < 140:
                    continue
                if int((all_ink[near] == 1).sum()) < 30:
                    continue

                n_v2r_c = n_c * ws_sign
                fit = _fit_local_cubic_sheet(all_pts[near], all_nrm[near], ctr, n_v2r_c, tile_size=tile_size)
                if fit is None:
                    continue
                pts_old, n_v2r_old, e_u, e_v, med_res = fit

                # Project nearby points onto tile (u, v) to rasterize masks & geometry
                rel_p = all_pts[near].astype(np.float64) - ctr.astype(np.float64)[None, :]
                half = 0.5 * tile_size
                iu = np.floor(rel_p @ e_u.astype(np.float64) + half).astype(np.int32)
                iv = np.floor(rel_p @ e_v.astype(np.float64) + half).astype(np.int32)
                in_uv = (iu >= 0) & (iu < tile_size) & (iv >= 0) & (iv < tile_size)
                if int(in_uv.sum()) < 100:
                    continue
                iu, iv = iu[in_uv], iv[in_uv]
                sub_idx = near[in_uv]
                sub_ink = all_ink[sub_idx] == 1
                if int(sub_ink.sum()) < 25 or int((~sub_ink).sum()) < 40:
                    continue

                # Compute median measured face_offset in verso->recto coordinates
                sub_fo_v2r = all_fo[sub_idx] * ws_sign
                sub_fb = all_fb[sub_idx] == 1
                fo_med_v2r = float(np.median(sub_fo_v2r[sub_fb])) if int(sub_fb.sum()) >= 16 else 0.0
                if abs(fo_med_v2r) > 16.0:
                    continue

                # Rasterize sparse-to-dense 3-px strokes + background strokes + sidecars
                ink_raw = np.zeros((tile_size, tile_size), dtype=bool)
                bg_raw = np.zeros((tile_size, tile_size), dtype=bool)
                ink_raw[iv[sub_ink], iu[sub_ink]] = True
                bg_raw[iv[~sub_ink], iu[~sub_ink]] = True

                ink_dil = ndimage.binary_dilation(ink_raw, iterations=1)
                bg_dil = ndimage.binary_dilation(bg_raw, iterations=2) & (~ink_dil)
                ink_mask = np.full((tile_size, tile_size), CLASS_IGNORE, dtype=np.uint8)
                ink_mask[bg_dil] = CLASS_SHEET_BG
                ink_mask[ink_dil] = CLASS_INK
                centerline = ink_raw.astype(np.uint8)

                score_u8 = np.zeros((tile_size, tile_size), dtype=np.uint8)
                score_u8[iv, iu] = all_sc[sub_idx]
                score_u8 = ndimage.maximum_filter(score_u8, size=3)

                fo_res_tile = np.full((tile_size, tile_size), np.nan, dtype=np.float32)
                if np.any(sub_fb):
                    fo_res_tile[iv[sub_fb], iu[sub_fb]] = sub_fo_v2r[sub_fb] - fo_med_v2r
                pk_tile = np.zeros((tile_size, tile_size), dtype=np.float32)
                pk_tile[iv, iu] = all_pk[sub_idx]

                # Shift surface onto true measured written recto face, then HARMOS-warp to 20261223 vctomo!
                valid = np.ones((tile_size, tile_size), dtype=bool)
                pts_recto_old = pts_old + fo_med_v2r * n_v2r_old
                if vmeta["needs_harmos"]:
                    harmos = _get_harmos(sc)
                    pts_tgt = _warp_grid_zyx_harmos(pts_recto_old, valid, harmos)
                    pts_plus = _warp_grid_zyx_harmos(pts_recto_old + n_v2r_old, valid, harmos)
                    n_v2r_tgt = pts_plus - pts_tgt
                    nn = np.linalg.norm(n_v2r_tgt, axis=-1, keepdims=True)
                    valid = np.isfinite(pts_tgt).all(axis=-1) & np.isfinite(nn[..., 0]) & (nn[..., 0] > 0.2)
                    n_v2r_tgt = np.where(valid[..., None], n_v2r_tgt / np.maximum(nn, 1e-6), 0.0).astype(np.float32)
                else:
                    pts_tgt = pts_recto_old.astype(np.float32)
                    n_v2r_tgt = n_v2r_old.astype(np.float32)

                if float(valid.mean()) < 0.90:
                    continue
                p_v = pts_tgt[valid]
                z0_b = max(0, int(math.floor(float(p_v[:, 0].min()))) - slab_half)
                z1_b = int(math.ceil(float(p_v[:, 0].max()))) + slab_half + 1
                y0_b = max(0, int(math.floor(float(p_v[:, 1].min()))) - slab_half)
                y1_b = int(math.ceil(float(p_v[:, 1].max()))) + slab_half + 1
                x0_b = max(0, int(math.floor(float(p_v[:, 2].min()))) - slab_half)
                x1_b = int(math.ceil(float(p_v[:, 2].max()))) + slab_half + 1

                assert_w18_region_allowed(
                    scroll=sc, volume_id=vmeta["target_vid"],
                    z0=z0_b, z1=z1_b, y0=y0_b, y1=y1_b, x0=x0_b, x1=x1_b,
                    corpus="ink", margin_z=margin_z, config_path=config_path,
                )

                shard_id = f"w18dk_map_{sc}_{n_mm_saved:04d}"
                meta = {
                    "shard_id": shard_id,
                    "corpus": "ink",
                    "archive": "w18_dreamskid_vctomo_subpix.tar",
                    "label_source": "team_2um_map",
                    "scroll": sc,
                    "volume_id": vmeta["target_vid"],
                    "recon_type": vmeta["recon_type"],
                    "voxel_um": vmeta["voxel_um"],
                    "energy_kev": vmeta["energy_kev"],
                    "zone": pf_path.parts[-2],
                    "canvas": pf_path.stem,
                    "written_side": 1,
                    "dreamskid_raw_written_side": int(ws_sign),
                    "face_offset_median_v2r_vx": round(fo_med_v2r, 4),
                    "face_offset_measured_frac": round(float(sub_fb.mean()), 4),
                    "surface_fit_med_res_vx": round(med_res, 4),
                    "ink_px": int((ink_mask == CLASS_INK).sum()),
                    "bg_px": int((ink_mask == CLASS_SHEET_BG).sum()),
                    "bbox_zyx": [z0_b, z1_b, y0_b, y1_b, x0_b, x1_b],
                }
                spec_p = spec_dir / f"{shard_id}.npz"
                np.savez_compressed(
                    spec_p,
                    pts_zyx=pts_tgt,
                    nrm_zyx=n_v2r_tgt,
                    valid_mask=valid.astype(np.uint8),
                    ink_mask=ink_mask,
                    centerline=centerline,
                    face_offset=fo_res_tile.astype(np.float16),
                    written_side=np.int8(1),
                    packing=pk_tile.astype(np.float16),
                    score=score_u8,
                    bbox_zyx=np.asarray([z0_b, z1_b, y0_b, y1_b, x0_b, x1_b], dtype=np.int64),
                    meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
                )
                planned_tiles.append({**meta, "s3_url": vmeta["s3_url"], "spec_file": spec_p.name})
                chosen_centers.append(ctr)
                n_mm_saved += 1
                sc_saved += 1
                file_saved += 1
        print(f"[plan:team_map] {sc}: saved {sc_saved}/{quota} tiles (cum={n_mm_saved}, {time.time()-t0:.1f}s)", flush=True)

    # ---- PART B1: Legal Blank Papyrus on `PHerc0268` (`20261223214137` vctomo, `z in [2500, 8000]`) ----
    n_b0268 = 0
    if rossaat_index.is_file() and int(max_blank_0268) > 0:
        ross = json.loads(rossaat_index.read_text(encoding="utf-8"))
        sh_0268 = [s for s in ross.get("sheets", []) if canonicalize_any_scroll(s["scroll"]) == "PHerc0268"]
        vmeta = W18_BLANK_VOLUMES["PHerc0268"]
        # Exact PHerc0268 (shape [14848, 12145, 12145]) volume XY center for consistent verso->recto orientation
        ctr_xy_0268 = (6072.5, 6072.5)
        cands_0268 = []
        for sh in sh_0268:
            tdir = Path(sh["tifxyz_dir"])
            if not (tdir / "x.tif").is_file():
                continue
            xg = _load_tif_f32(tdir / "x.tif")
            yg = _load_tif_f32(tdir / "y.tif")
            zg = _load_tif_f32(tdir / "z.tif")
            m_p = tdir / "meta.json"
            m = json.loads(m_p.read_text(encoding="utf-8")) if m_p.is_file() else {"scale": [0.05, 0.05]}
            sc_yx = (float(m["scale"][1]), float(m["scale"][0]))
            H_full = int(round(xg.shape[0] / sc_yx[0]))
            W_full = int(round(xg.shape[1] / sc_yx[1]))
            for y0 in range(0, max(1, H_full - tile_size + 1), tile_size):
                for x0 in range(0, max(1, W_full - tile_size + 1), tile_size):
                    cands_0268.append((sh["piece"], tdir, sc_yx, y0, x0))
        rng.shuffle(cands_0268)
        ross_cache: Dict[Path, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for piece, tdir, sc_yx, y0, x0 in cands_0268:
            if n_b0268 >= int(max_blank_0268):
                break
            if tdir not in ross_cache:
                ross_cache[tdir] = (_load_tif_f32(tdir / "x.tif"), _load_tif_f32(tdir / "y.tif"), _load_tif_f32(tdir / "z.tif"))
            xg, yg, zg = ross_cache[tdir]
            pts_t, valid = _sample_tifxyz_subgrid(xg, yg, zg, sc_yx, y0, x0, tile_size)
            if float(valid.mean()) < 0.85:
                continue
            nrm_t = _unit_normals_from_grid_zyx(pts_t, valid)
            nrm_t = _align_normal_to_umbilicus_v2r(pts_t, nrm_t, valid, ctr_xy_0268)
            p_v = pts_t[valid]
            z0_b = max(0, int(math.floor(float(p_v[:, 0].min()))) - slab_half)
            z1_b = int(math.ceil(float(p_v[:, 0].max()))) + slab_half + 1
            y0_b = max(0, int(math.floor(float(p_v[:, 1].min()))) - slab_half)
            y1_b = int(math.ceil(float(p_v[:, 1].max()))) + slab_half + 1
            x0_b = max(0, int(math.floor(float(p_v[:, 2].min()))) - slab_half)
            x1_b = int(math.ceil(float(p_v[:, 2].max()))) + slab_half + 1
            try:
                assert_w18_region_allowed(
                    scroll="PHerc0268", volume_id=vmeta["target_vid"],
                    z0=z0_b, z1=z1_b, y0=y0_b, y1=y1_b, x0=x0_b, x1=x1_b,
                    corpus="blank", margin_z=margin_z, config_path=config_path,
                )
            except (ValidationLeakageError, ReservedRegionViolationError):
                continue

            shard_id = f"w18blk_PHerc0268_{n_b0268:04d}"
            ink_mask = np.where(valid, CLASS_SHEET_BG, CLASS_IGNORE).astype(np.uint8)
            meta = {
                "shard_id": shard_id,
                "corpus": "blank",
                "archive": "w18_legal_blank_vctomo.tar",
                "label_source": "blank_papyrus",
                "scroll": "PHerc0268",
                "volume_id": vmeta["target_vid"],
                "recon_type": vmeta["recon_type"],
                "voxel_um": vmeta["voxel_um"],
                "energy_kev": vmeta["energy_kev"],
                "zone": "rossaat_20261223_lower23",
                "canvas": piece,
                "written_side": 1,
                "face_offset_median_v2r_vx": 0.0,
                "ink_px": 0,
                "bg_px": int((ink_mask == CLASS_SHEET_BG).sum()),
                "bbox_zyx": [z0_b, z1_b, y0_b, y1_b, x0_b, x1_b],
            }
            spec_p = spec_dir / f"{shard_id}.npz"
            np.savez_compressed(
                spec_p,
                pts_zyx=pts_t,
                nrm_zyx=nrm_t,
                valid_mask=valid.astype(np.uint8),
                ink_mask=ink_mask,
                centerline=np.zeros((tile_size, tile_size), dtype=np.uint8),
                face_offset=np.full((tile_size, tile_size), np.nan, dtype=np.float16),
                written_side=np.int8(1),
                packing=np.zeros((tile_size, tile_size), dtype=np.float16),
                score=np.zeros((tile_size, tile_size), dtype=np.uint8),
                bbox_zyx=np.asarray([z0_b, z1_b, y0_b, y1_b, x0_b, x1_b], dtype=np.int64),
                meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
            )
            planned_tiles.append({**meta, "s3_url": vmeta["s3_url"], "spec_file": spec_p.name})
            n_b0268 += 1
        print(f"[plan:blank_0268] Planned {n_b0268} PHerc0268 20261223 vctomo blank tiles", flush=True)

    # ---- PART B2: Legal Confirmed-Blank Papyrus on `PHerc0800` (`20250521135224`, `z in [3500, 10500]`) ----
    n_b0800 = 0
    if atlas_index.is_file() and atlas_dir.is_dir() and int(max_blank_0800) > 0:
        adoc = json.loads(atlas_index.read_text(encoding="utf-8"))
        vmeta = W18_BLANK_VOLUMES["PHerc0800"]
        p0800 = [
            p for p in adoc.get("patches", [])
            if canonicalize_any_scroll(p["scroll"]) == "PHerc0800"
            and 3500 + slab_half <= int(p["bbox_zyx"][0])
            and int(p["bbox_zyx"][1]) <= 10500 - slab_half
        ]
        rng.shuffle(p0800)
        sel_p0800 = p0800[: min(len(p0800), int(max_blank_0800) + 20)]
        by_pq: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for p in sel_p0800:
            by_pq[str(p["parquet"])].append(p)
        # Exact PHerc0800 (shape [24298, 9867, 9867]) volume XY center
        ctr_xy_0800 = (4933.5, 4933.5)
        for pq_name, plist in sorted(by_pq.items()):
            if n_b0800 >= int(max_blank_0800):
                break
            tbl = _pq().read_table(atlas_dir / "data" / pq_name, columns=["x", "y", "z"])
            xs, ys, zs = tbl["x"], tbl["y"], tbl["z"]
            for p in plist:
                if n_b0800 >= int(max_blank_0800):
                    break
                ri = int(p["row_idx"])
                xg = _extract_2d_arrow_f32(xs[ri])
                yg = _extract_2d_arrow_f32(ys[ri])
                zg = _extract_2d_arrow_f32(zs[ri])
                if xg.shape[0] < 32 or xg.shape[1] < 32:
                    continue
                # Crop centered tile_size x tile_size at native ~1 px/vx resolution (ATLAS-15k patches are ~460x480 px!)
                H_a, W_a = xg.shape
                if H_a >= tile_size and W_a >= tile_size:
                    y0 = (H_a - tile_size) // 2
                    x0 = (W_a - tile_size) // 2
                    pts_t = np.stack([zg[y0:y0+tile_size, x0:x0+tile_size], yg[y0:y0+tile_size, x0:x0+tile_size], xg[y0:y0+tile_size, x0:x0+tile_size]], axis=-1).astype(np.float32)
                    valid = np.isfinite(pts_t).all(axis=-1) & (pts_t[..., 0] > 0.0)
                else:
                    sc_yx = (float(H_a - 1) / max(tile_size - 1, 1), float(W_a - 1) / max(tile_size - 1, 1))
                    pts_t, valid = _sample_tifxyz_subgrid(xg, yg, zg, sc_yx, 0, 0, tile_size)
                if float(valid.mean()) < 0.85:
                    continue
                nrm_t = _unit_normals_from_grid_zyx(pts_t, valid)
                nrm_t = _align_normal_to_umbilicus_v2r(pts_t, nrm_t, valid, ctr_xy_0800)
                p_v = pts_t[valid]
                z0_b = max(0, int(math.floor(float(p_v[:, 0].min()))) - slab_half)
                z1_b = int(math.ceil(float(p_v[:, 0].max()))) + slab_half + 1
                y0_b = max(0, int(math.floor(float(p_v[:, 1].min()))) - slab_half)
                y1_b = int(math.ceil(float(p_v[:, 1].max()))) + slab_half + 1
                x0_b = max(0, int(math.floor(float(p_v[:, 2].min()))) - slab_half)
                x1_b = int(math.ceil(float(p_v[:, 2].max()))) + slab_half + 1
                try:
                    assert_w18_region_allowed(
                        scroll="PHerc0800", volume_id=vmeta["target_vid"],
                        z0=z0_b, z1=z1_b, y0=y0_b, y1=y1_b, x0=x0_b, x1=x1_b,
                        corpus="blank", margin_z=margin_z, config_path=config_path,
                    )
                except (ValidationLeakageError, ReservedRegionViolationError):
                    continue

                shard_id = f"w18blk_PHerc0800_{n_b0800:04d}"
                ink_mask = np.where(valid, CLASS_SHEET_BG, CLASS_IGNORE).astype(np.uint8)
                meta = {
                    "shard_id": shard_id,
                    "corpus": "blank",
                    "archive": "w18_legal_blank_vctomo.tar",
                    "label_source": "blank_papyrus",
                    "scroll": "PHerc0800",
                    "volume_id": vmeta["target_vid"],
                    "recon_type": vmeta["recon_type"],
                    "voxel_um": vmeta["voxel_um"],
                    "energy_kev": vmeta["energy_kev"],
                    "zone": "atlas15k_pherc0800_lower23_blank",
                    "canvas": str(p["id"]),
                    "written_side": 1,
                    "face_offset_median_v2r_vx": 0.0,
                    "ink_px": 0,
                    "bg_px": int((ink_mask == CLASS_SHEET_BG).sum()),
                    "bbox_zyx": [z0_b, z1_b, y0_b, y1_b, x0_b, x1_b],
                }
                spec_p = spec_dir / f"{shard_id}.npz"
                np.savez_compressed(
                    spec_p,
                    pts_zyx=pts_t,
                    nrm_zyx=nrm_t,
                    valid_mask=valid.astype(np.uint8),
                    ink_mask=ink_mask,
                    centerline=np.zeros((tile_size, tile_size), dtype=np.uint8),
                    face_offset=np.full((tile_size, tile_size), np.nan, dtype=np.float16),
                    written_side=np.int8(1),
                    packing=np.zeros((tile_size, tile_size), dtype=np.float16),
                    score=np.zeros((tile_size, tile_size), dtype=np.uint8),
                    bbox_zyx=np.asarray([z0_b, z1_b, y0_b, y1_b, x0_b, x1_b], dtype=np.int64),
                    meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
                )
                planned_tiles.append({**meta, "s3_url": vmeta["s3_url"], "spec_file": spec_p.name})
                n_b0800 += 1
        print(f"[plan:blank_0800] Planned {n_b0800} PHerc0800 confirmed-blank lower-2/3 tiles", flush=True)

    plan = {
        "schema": "vesuvius3d.w18_tile_plan.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tile_size": int(tile_size),
        "slab_k": int(slab_k),
        "margin_z": int(margin_z),
        "total_tiles": len(planned_tiles),
        "by_archive": dict(sorted(Counter(t["archive"] for t in planned_tiles).items())),
        "by_label_source": dict(sorted(Counter(t["label_source"] for t in planned_tiles).items())),
        "by_scroll": dict(sorted(Counter(t["scroll"] for t in planned_tiles).items())),
        "tiles": planned_tiles,
    }
    plan_p = out_dir / "w18_tile_plan.json"
    plan_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        f"[plan DONE] total={len(planned_tiles)} | by_archive={plan['by_archive']} | "
        f"by_source={plan['by_label_source']} | by_scroll={plan['by_scroll']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return plan


# ---------------------------------------------------------------------------
# 4. Subcommand 2: `stream` (S3 cached block reader -> .tar archives + disclosure CSV)
# ---------------------------------------------------------------------------


def _open_s3_zarr_array(s3_url: str) -> Any:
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


class _BlockLRUCache:
    """Thread-safe in-memory LRU cache of `block_size^3` uint8 CT blocks from an S3 Zarr volume."""

    def __init__(self, arr: Any, block_size: int = 128, max_blocks: int = 1024) -> None:
        self._arr = arr
        self.shape = tuple(int(x) for x in arr.shape)
        self.block_size = int(block_size)
        self._max_blocks = int(max_blocks)
        self._cache: OrderedDict[Tuple[int, int, int], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get_block(self, bz: int, by: int, bx: int) -> np.ndarray:
        key = (int(bz), int(by), int(bx))
        with self._lock:
            blk = self._cache.get(key)
            if blk is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                return blk

        bs = self.block_size
        z0, y0, x0 = bz * bs, by * bs, bx * bs
        z1, y1, x1 = min(z0 + bs, self.shape[0]), min(y0 + bs, self.shape[1]), min(x0 + bs, self.shape[2])
        out = np.zeros((bs, bs, bs), dtype=np.uint8)
        if z1 > z0 and y1 > y0 and x1 > x0:
            for att in range(6):
                try:
                    sub = np.asarray(self._arr[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
                    out[: z1 - z0, : y1 - y0, : x1 - x0] = sub
                    break
                except Exception as exc:
                    if att == 5:
                        raise RuntimeError(f"S3 read failed at block {key}: {exc}") from exc
                    time.sleep(min(20.0, 2.0 * (att + 1)))

        with self._lock:
            self._cache[key] = out
            self._cache.move_to_end(key)
            self.misses += 1
            while len(self._cache) > self._max_blocks:
                self._cache.popitem(last=False)
        return out

    def sample_slab_trilinear(
        self,
        pts_zyx: np.ndarray,
        nrm_zyx: np.ndarray,
        valid_mask: np.ndarray,
        slab_k: int,
        fetch_workers: int = 8,
    ) -> np.ndarray:
        """Sample `(slab_k, H, W)` uint8 `verso -> recto` slab around `pts_zyx` along `nrm_zyx`."""
        H, W = pts_zyx.shape[:2]
        half = slab_k // 2
        offsets = np.arange(-half, -half + slab_k, dtype=np.float32)  # verso (-) -> recto (+)
        # All 3D sample points: (K, H, W, 3)
        sample_zyx = pts_zyx[None, :, :, :] + offsets[:, None, None, None] * nrm_zyx[None, :, :, :]
        v_mask = (
            valid_mask[None, :, :]
            & np.isfinite(sample_zyx).all(axis=-1)
            & (sample_zyx[..., 0] >= 0) & (sample_zyx[..., 0] <= self.shape[0] - 1.001)
            & (sample_zyx[..., 1] >= 0) & (sample_zyx[..., 1] <= self.shape[1] - 1.001)
            & (sample_zyx[..., 2] >= 0) & (sample_zyx[..., 2] <= self.shape[2] - 1.001)
        )
        if not np.any(v_mask):
            return np.zeros((slab_k, H, W), dtype=np.uint8)

        pv = sample_zyx[v_mask]
        z0 = max(0, int(math.floor(float(pv[:, 0].min()))))
        z1 = min(self.shape[0], int(math.ceil(float(pv[:, 0].max()))) + 2)
        y0 = max(0, int(math.floor(float(pv[:, 1].min()))))
        y1 = min(self.shape[1], int(math.ceil(float(pv[:, 1].max()))) + 2)
        x0 = max(0, int(math.floor(float(pv[:, 2].min()))))
        x1 = min(self.shape[2], int(math.ceil(float(pv[:, 2].max()))) + 2)

        bs = self.block_size
        # Exact sparse block set intersected by the curved thin slab (avoids fetching empty 3D bbox corners!)
        fl = np.floor(pv).astype(np.int32)
        b_lo = fl // bs
        b_hi = np.minimum(fl + 1, np.asarray(self.shape, dtype=np.int32) - 1) // bs
        # Collect unique (bz, by, bx) across all 8 trilinear neighbor block combinations
        uniq_keys = set()
        for dz in (0, 1):
            bz_v = b_lo[:, 0] if dz == 0 else b_hi[:, 0]
            for dy in (0, 1):
                by_v = b_lo[:, 1] if dy == 0 else b_hi[:, 1]
                for dx in (0, 1):
                    bx_v = b_lo[:, 2] if dx == 0 else b_hi[:, 2]
                    packed = (bz_v.astype(np.int64) << 32) | (by_v.astype(np.int64) << 16) | bx_v.astype(np.int64)
                    for code in np.unique(packed).tolist():
                        uniq_keys.add(((code >> 32) & 0xFFFF, (code >> 16) & 0xFFFF, code & 0xFFFF))
        needed = sorted(uniq_keys)
        if fetch_workers > 1 and len(needed) > 1:
            with ThreadPoolExecutor(max_workers=min(fetch_workers, len(needed))) as ex:
                blocks = list(ex.map(lambda b: (b, self.get_block(*b)), needed))
        else:
            blocks = [(b, self.get_block(*b)) for b in needed]

        # Assemble minimal local subvolume covering [z0:z1, y0:y1, x0:x1]
        sub = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
        for (bz, by, bx), blk in blocks:
            cz0, cy0, cx0 = bz * bs, by * bs, bx * bs
            iz0, iz1 = max(z0, cz0), min(z1, cz0 + bs)
            iy0, iy1 = max(y0, cy0), min(y1, cy0 + bs)
            ix0, ix1 = max(x0, cx0), min(x1, cx0 + bs)
            if iz1 > iz0 and iy1 > iy0 and ix1 > ix0:
                sub[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = blk[
                    iz0 - cz0 : iz1 - cz0, iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0
                ]

        # Trilinear interpolation on valid coordinates
        lz = pv[:, 0] - float(z0)
        ly = pv[:, 1] - float(y0)
        lx = pv[:, 2] - float(x0)
        vals = ndimage.map_coordinates(sub.astype(np.float32), [lz, ly, lx], order=1, mode="nearest")
        out = np.zeros((slab_k, H, W), dtype=np.uint8)
        out[v_mask] = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
        return out


def stream_and_build_w18_archives(
    *,
    plan_path: Path,
    spec_dir: Path,
    out_dir: Path,
    min_papyrus_median_ct: float = 45.0,
    min_papyrus_frac: float = 0.50,
    block_size: int = 128,
    fetch_workers: int = 16,
    max_blocks: int = 512,
    scroll_filter: Optional[Sequence[str]] = None,
    skip_pack: bool = False,
    config_path: Optional[Path] = None,
    array_opener: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Stream CT from S3, build verified uncompressed `.tar` archives, & emit disclosure CSV."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    margin_z = int(plan["margin_z"])
    slab_k = int(plan["slab_k"])
    tiles: List[Dict[str, Any]] = list(plan["tiles"])
    if scroll_filter:
        allow_sc = {canonicalize_any_scroll(s) for s in scroll_filter if s.strip()}
        tiles = [t for t in tiles if canonicalize_any_scroll(t["scroll"]) in allow_sc]
    opener = array_opener or _open_s3_zarr_array

    out_dir.mkdir(parents=True, exist_ok=True)
    shards_work = out_dir / "_shards_tmp"
    shards_work.mkdir(parents=True, exist_ok=True)

    # Group tiles by s3_url so each Zarr volume is opened once with hot block cache!
    by_url: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in tiles:
        z0, z1, y0, y1, x0, x1 = (int(v) for v in t["bbox_zyx"])
        assert_w18_region_allowed(
            scroll=t["scroll"], volume_id=t["volume_id"],
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
            corpus=t["corpus"], margin_z=margin_z, config_path=config_path,
        )
        by_url[str(t["s3_url"])].append(t)

    # Sort tiles spatially inside each volume by 256-vx superblock for maximum 64^3 LRU & Zarr-shard locality!
    for url in by_url:
        by_url[url].sort(key=lambda t: (t["bbox_zyx"][0] // 256, t["bbox_zyx"][2] // 256, t["bbox_zyx"][4] // 256))

    t0 = time.time()
    kept_records: List[Dict[str, Any]] = []
    dropped_air = 0
    total_blocks_fetched = 0

    for ui, (s3_url, u_tiles) in enumerate(sorted(by_url.items()), 1):
        # Skip opening S3 volume completely if every tile in this volume is already staged!
        all_done = all((shards_work / f"{t['shard_id']}.npz").is_file() or (shards_work / f"{t['shard_id']}.airdrop").is_file() for t in u_tiles)
        arr = None if all_done else opener(s3_url)
        cache = None if all_done else _BlockLRUCache(arr, block_size=block_size, max_blocks=max_blocks)
        sc0 = u_tiles[0]["scroll"]
        print(f"[stream {ui}/{len(by_url)}] {sc0} shape={'CACHED' if all_done else cache.shape} tiles={len(u_tiles)}", flush=True)
        for ti, t in enumerate(u_tiles, 1):
            sid = t["shard_id"]
            out_npz = shards_work / f"{sid}.npz"
            drop_flag = shards_work / f"{sid}.airdrop"
            if drop_flag.is_file():
                dropped_air += 1
                continue
            # Resume-friendly: reuse already-verified shard if present from an interrupted run
            if out_npz.is_file() and out_npz.stat().st_size > 1024:
                try:
                    assert_shard_npz_allowed(
                        out_npz,
                        heldout_scrolls=W18_BLOCKED_SCROLLS,
                        margin_z=margin_z,
                        require_bbox_for_all=True,
                        config_path=config_path,
                    )
                    with np.load(out_npz, allow_pickle=False) as d_ex:
                        meta_ex = json.loads(str(d_ex["meta_json"].item()))
                    kept_records.append({**t, "meta": meta_ex, "npz_path": out_npz})
                    continue
                except Exception:
                    out_npz.unlink(missing_ok=True)
            if cache is None:
                arr = opener(s3_url)
                cache = _BlockLRUCache(arr, block_size=block_size, max_blocks=max_blocks)
            spec = np.load(spec_dir / t["spec_file"], allow_pickle=False)
            pts_zyx = spec["pts_zyx"]
            nrm_zyx = spec["nrm_zyx"]
            valid_mask = spec["valid_mask"].astype(bool)
            ink_mask = spec["ink_mask"].copy()
            centerline = spec["centerline"]
            face_offset = spec["face_offset"]
            written_side = spec["written_side"]
            packing = spec["packing"]
            score = spec["score"]
            bbox_zyx = spec["bbox_zyx"]
            meta = json.loads(str(spec["meta_json"]))

            ct_nat = cache.sample_slab_trilinear(pts_zyx, nrm_zyx, valid_mask, slab_k=slab_k, fetch_workers=fetch_workers)
            mid_ct = ct_nat[slab_k // 2]
            v_ct = mid_ct[valid_mask]
            if v_ct.size == 0:
                dropped_air += 1
                drop_flag.write_text("empty\n", encoding="utf-8")
                continue
            med_ct = float(np.median(v_ct))
            pap_frac = float((v_ct >= min_papyrus_median_ct).mean())
            if med_ct < float(min_papyrus_median_ct) or pap_frac < float(min_papyrus_frac):
                dropped_air += 1
                drop_flag.write_text(f"med={med_ct:.2f},frac={pap_frac:.4f}\n", encoding="utf-8")
                continue

            # Tag dark air-cracks (ct < 40) inside confirmed non-ink sheet_bg as CLASS_AIR_CRACK=3!
            is_bg = ink_mask == CLASS_SHEET_BG
            is_crack = is_bg & (mid_ct < 40)
            ink_mask[is_crack] = CLASS_AIR_CRACK
            # Strict invariant for blank corpus: ZERO CLASS_INK pixels!
            if t["corpus"] == "blank":
                assert not np.any(ink_mask == CLASS_INK), f"Blank shard {sid} has CLASS_INK!"

            # Apply deterministic physical scan-axis & chirality canonicalization:
            #  - PHerc0500P2 scanned 90 deg sideways -> rot90(k=1) aligns recto fibers horizontally (0% -> 100% polarity).
            #  - PHerc0343P team_2um_map written_side points outward away from umbilicus -> depth-flip to inward verso->recto.
            #  - Blank papyrus corpus has unlabeled written_side=0 (and flips folded outer wraps where air sits on k<mid).
            v_cfg = W18_INK_VOLUMES.get(t["scroll"], {}) if t["corpus"] == "ink" else W18_BLANK_VOLUMES.get(t["scroll"], {})
            rot_k = int(v_cfg.get("canonical_rot90_k", 0))
            do_depth_flip = bool(t["label_source"] == "team_2um_map" and v_cfg.get("team_map_ws_flip", False))
            if t["corpus"] == "blank" and t["scroll"] == "PHerc0268":
                # For crushed/folded PHerc0268 outer wraps (e.g. C00000), orient air gap cleanly toward +k
                k_mid = slab_k // 2
                ct_lo_m = float(ct_nat[:k_mid, valid_mask].mean()) if np.any(valid_mask) else 0.0
                ct_hi_m = float(ct_nat[k_mid + 1 :, valid_mask].mean()) if np.any(valid_mask) else 0.0
                if (ct_hi_m - ct_lo_m) > 8.0:
                    do_depth_flip = True
            if do_depth_flip:
                ct_nat = ct_nat[::-1].copy()
                face_offset = (-face_offset.astype(np.float32)).astype(np.float16)
                meta["face_offset_median_v2r_vx"] = round(-float(meta.get("face_offset_median_v2r_vx", 0.0)), 4)
                meta["canonical_depth_flip"] = True
            if rot_k:
                ct_nat = np.rot90(ct_nat, k=rot_k, axes=(-2, -1)).copy()
                ink_mask = np.rot90(ink_mask, k=rot_k, axes=(-2, -1)).copy()
                centerline = np.rot90(centerline, k=rot_k, axes=(-2, -1)).copy()
                face_offset = np.rot90(face_offset, k=rot_k, axes=(-2, -1)).copy()
                packing = np.rot90(packing, k=rot_k, axes=(-2, -1)).copy()
                score = np.rot90(score, k=rot_k, axes=(-2, -1)).copy()
                meta["canonical_rot90_k"] = rot_k

            # Ink corpus slabs are canonical verso->recto (written_side=1); blank corpus is unlabeled (written_side=0).
            raw_ws = int(meta.get("dreamskid_raw_written_side", int(written_side)))
            ws_out = 1 if t["corpus"] == "ink" else 0
            meta["dreamskid_raw_written_side"] = raw_ws
            meta["written_side"] = ws_out
            meta["median_ct_mid"] = round(med_ct, 2)
            meta["papyrus_frac"] = round(pap_frac, 4)
            meta["air_crack_px"] = int(is_crack.sum())

            tmp_npz = out_npz.with_name(f".{sid}.{os.getpid()}.tmp.npz")
            np.savez(
                tmp_npz,
                ct_nat=ct_nat,
                ink_mask=ink_mask,
                centerline=centerline,
                d_off=np.float32(0.0),
                scroll=np.asarray(str(t["scroll"])),
                shard_id=np.asarray(sid),
                volume_id=np.asarray(str(t["volume_id"])),
                level=np.int32(0),
                bbox_zyx=bbox_zyx.astype(np.int64),
                source=np.asarray(f"w18_{t['label_source']}"),
                face_offset=face_offset.astype(np.float16),
                written_side=np.int8(ws_out),
                packing=packing.astype(np.float16),
                score=score.astype(np.uint8),
                meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
            )
            os.replace(tmp_npz, out_npz)
            # Fail-closed per-shard guard check!
            assert_shard_npz_allowed(
                out_npz,
                heldout_scrolls=W18_BLOCKED_SCROLLS,
                margin_z=margin_z,
                require_bbox_for_all=True,
                config_path=config_path,
            )
            kept_records.append({**t, "meta": meta, "npz_path": out_npz})
            if ti % 25 == 0 or ti == len(u_tiles):
                print(
                    f"  [{sc0} {ti}/{len(u_tiles)}] kept={len(kept_records)} drop_air={dropped_air} "
                    f"cache_hits={cache.hits if cache else 0} misses={cache.misses if cache else 0} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
        if cache is not None:
            total_blocks_fetched += cache.misses

    if skip_pack:
        part_rep = {
            "PASSED": True,
            "skip_pack": True,
            "kept_shards": len(kept_records),
            "dropped_air_tiles": dropped_air,
            "unique_ct_blocks_fetched": total_blocks_fetched,
        }
        print(f"[stream:part DONE] {json.dumps(part_rep)}", flush=True)
        return part_rep

    # Pack TWO uncompressed .tar archives (zero-extraction random access for index_tar_shards!)
    archive_names = ("w18_dreamskid_vctomo_subpix.tar", "w18_legal_blank_vctomo.tar")
    archive_counts: Dict[str, int] = {}
    archive_bytes: Dict[str, int] = {}
    for aname in archive_names:
        recs = [r for r in kept_records if r["archive"] == aname]
        tar_p = out_dir / aname
        tmp_tar = out_dir / f".{aname}.{os.getpid()}.tmp"
        with tarfile.open(str(tmp_tar), "w:") as tf:
            for r in sorted(recs, key=lambda x: x["shard_id"]):
                tf.add(str(r["npz_path"]), arcname=f"{r['shard_id']}.npz")
        os.replace(tmp_tar, tar_p)
        archive_counts[aname] = len(recs)
        archive_bytes[aname] = int(tar_p.stat().st_size)

    # Emit mandatory row-level disclosure CSV via TrainingRegionLogger & verify!
    disc_csv = out_dir / "training_disclosure_w18.csv"
    disc_jsonl = out_dir / "training_disclosure_w18.jsonl"
    for p in (disc_csv, disc_jsonl):
        p.unlink(missing_ok=True)
    logger = TrainingRegionLogger(csv_path=disc_csv, jsonl_path=disc_jsonl, enforce_guard=True, config_path=config_path)
    for r in sorted(kept_records, key=lambda x: x["shard_id"]):
        z0, z1, y0, y1, x0, x1 = (int(v) for v in r["bbox_zyx"])
        logger.log_region(
            scroll=r["scroll"],
            volume_id=r["volume_id"],
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
            margin_z=margin_z,
            level=0,
            source_dataset=f"{r['archive']}:{r['label_source']}",
            split="train",
            tag=r["shard_id"],
        )
    ver = TrainingRegionLogger.verify_log_file(disc_csv, config_path=config_path)
    assert ver["verified_rows"] == len(kept_records) and ver["violations"] == 0, f"Disclosure failed: {ver}"

    # Clean up temporary per-shard files & airdrop markers
    for r in kept_records:
        r["npz_path"].unlink(missing_ok=True)
    for df in shards_work.glob("*.airdrop"):
        df.unlink(missing_ok=True)
    try:
        shards_work.rmdir()
    except OSError:
        pass

    fo_meds = [float(r["meta"]["face_offset_median_v2r_vx"]) for r in kept_records if r["corpus"] == "ink"]
    summary = {
        "schema": "vesuvius3d.w18_shards_build_summary.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "PASSED": True,
        "total_shards": len(kept_records),
        "dropped_air_tiles": dropped_air,
        "unique_ct_blocks_fetched": total_blocks_fetched,
        "estimated_ct_streamed_GB": round(total_blocks_fetched * (block_size ** 3) / 1e9, 3),
        "archives": {
            aname: {"shards": archive_counts[aname], "bytes": archive_bytes[aname], "GB": round(archive_bytes[aname] / 1e9, 3)}
            for aname in archive_names
        },
        "by_label_source": dict(sorted(Counter(r["label_source"] for r in kept_records).items())),
        "by_scroll": dict(sorted(Counter(r["scroll"] for r in kept_records).items())),
        "ink_face_offset_v2r_stats": {
            "count": len(fo_meds),
            "median": round(float(np.median(fo_meds)), 3) if fo_meds else None,
            "p10": round(float(np.percentile(fo_meds, 10)), 3) if fo_meds else None,
            "p90": round(float(np.percentile(fo_meds, 90)), 3) if fo_meds else None,
        },
        "disclosure_csv": str(disc_csv.name),
        "disclosure_verified_rows": int(ver["verified_rows"]),
        "disclosure_violations": int(ver["violations"]),
    }
    (out_dir / "w18_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[stream DONE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 5. Subcommand 3: `verify` (Tar + Shard + Disclosure Integrity Check)
# ---------------------------------------------------------------------------


def verify_w18_archives(
    *,
    shards_dir: Path,
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify both `.tar` archives byte-by-byte against `ReservedZGuard` & `training_disclosure_w18.csv`."""
    disc_csv = shards_dir / "training_disclosure_w18.csv"
    ver = TrainingRegionLogger.verify_log_file(disc_csv, config_path=config_path)
    assert ver["violations"] == 0

    tot_tar_shards = 0
    by_arch: Dict[str, Any] = {}
    for aname, corpus in (
        ("w18_dreamskid_vctomo_subpix.tar", "ink"),
        ("w18_legal_blank_vctomo.tar", "blank"),
    ):
        tp = shards_dir / aname
        assert tp.is_file(), f"Missing archive: {tp}"
        cnt = 0
        sc_cnt = Counter()
        src_cnt = Counter()
        with tarfile.open(str(tp), "r:") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".npz"):
                    continue
                raw = tf.extractfile(m).read()
                with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                    assert d["ct_nat"].ndim == 3 and d["ct_nat"].shape[0] >= 21
                    assert d["ink_mask"].shape == d["ct_nat"].shape[1:]
                    for req_k in ("centerline", "d_off", "scroll", "shard_id", "volume_id", "bbox_zyx", "face_offset", "written_side", "packing", "score", "meta_json"):
                        assert req_k in d.files, f"{m.name} missing key {req_k}"
                    sc = str(d["scroll"].item())
                    vid = str(d["volume_id"].item())
                    z0, z1, y0, y1, x0, x1 = (int(v) for v in d["bbox_zyx"].tolist())
                    assert_w18_region_allowed(
                        scroll=sc, volume_id=vid,
                        z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
                        corpus=corpus, margin_z=margin_z, config_path=config_path,
                    )
                    if corpus == "blank":
                        assert not np.any(d["ink_mask"] == CLASS_INK), f"Blank shard {m.name} has CLASS_INK"
                    meta = json.loads(str(d["meta_json"].item()))
                    sc_cnt[sc] += 1
                    src_cnt[str(meta.get("label_source", "?"))] += 1
                cnt += 1
        tot_tar_shards += cnt
        by_arch[aname] = {"shards": cnt, "bytes": int(tp.stat().st_size), "by_scroll": dict(sorted(sc_cnt.items())), "by_source": dict(sorted(src_cnt.items()))}

    assert tot_tar_shards == int(ver["verified_rows"]), f"Tar count {tot_tar_shards} != CSV rows {ver['verified_rows']}"
    rep = {
        "PASSED": True,
        "total_shards_verified": tot_tar_shards,
        "disclosure_verified_rows": int(ver["verified_rows"]),
        "disclosure_violations": int(ver["violations"]),
        "archives": by_arch,
    }
    print(f"[verify PASSED] {json.dumps(rep, indent=2)}", flush=True)
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Wave-18 Clean Sub-Pixel vctomo + Blank-Papyrus Shard Builder")
    ap.add_argument("--py-overlay", type=str, default="")
    ap.add_argument("--config", type=Path, default=None, help="Path to configs/eligible_scrolls.json")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Build strictly guard-verified tile specs on LPAI")
    p_plan.add_argument("--dreamskid-dir", type=Path, required=True)
    p_plan.add_argument("--harmos-dir", type=Path, required=True)
    p_plan.add_argument("--rossaat-index", type=Path, required=True)
    p_plan.add_argument("--atlas-index", type=Path, required=True)
    p_plan.add_argument("--atlas-dir", type=Path, required=True)
    p_plan.add_argument("--out-dir", type=Path, required=True)
    p_plan.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    p_plan.add_argument("--slab-k", type=int, default=DEFAULT_SLAB_K)
    p_plan.add_argument("--margin-z", type=int, default=DEFAULT_MARGIN_Z)
    p_plan.add_argument("--max-human-2d-tiles", type=int, default=500)
    p_plan.add_argument("--max-team-map-tiles", type=int, default=350)
    p_plan.add_argument("--max-blank-0268", type=int, default=150)
    p_plan.add_argument("--max-blank-0800", type=int, default=150)
    p_plan.add_argument("--seed", type=int, default=20261228)
    p_plan.add_argument("--reuse-existing-human", action="store_true")

    p_str = sub.add_parser("stream", help="Stream CT from S3 and build uncompressed .tar archives + disclosure CSV")
    p_str.add_argument("--plan", type=Path, required=True)
    p_str.add_argument("--spec-dir", type=Path, required=True)
    p_str.add_argument("--out-dir", type=Path, required=True)
    p_str.add_argument("--min-papyrus-median-ct", type=float, default=45.0)
    p_str.add_argument("--min-papyrus-frac", type=float, default=0.50)
    p_str.add_argument("--block-size", type=int, default=128)
    p_str.add_argument("--fetch-workers", type=int, default=16)
    p_str.add_argument("--max-blocks", type=int, default=512)
    p_str.add_argument("--scrolls", type=str, default="", help="Optional comma-separated scrolls subset")
    p_str.add_argument("--skip-pack", action="store_true", help="Only stage per-shard .npz files without packing .tar")

    p_ver = sub.add_parser("verify", help="Verify staged .tar archives & training_disclosure_w18.csv")
    p_ver.add_argument("--shards-dir", type=Path, required=True)
    p_ver.add_argument("--margin-z", type=int, default=DEFAULT_MARGIN_Z)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        plan_w18_tiles(
            dreamskid_dir=args.dreamskid_dir,
            harmos_dir=args.harmos_dir,
            rossaat_index=args.rossaat_index,
            atlas_index=args.atlas_index,
            atlas_dir=args.atlas_dir,
            out_dir=args.out_dir,
            tile_size=args.tile_size,
            slab_k=args.slab_k,
            margin_z=args.margin_z,
            max_human_2d_tiles=args.max_human_2d_tiles,
            max_team_map_tiles=args.max_team_map_tiles,
            max_blank_0268=args.max_blank_0268,
            max_blank_0800=args.max_blank_0800,
            seed=args.seed,
            reuse_existing_human=args.reuse_existing_human,
            config_path=args.config,
        )
    elif args.cmd == "stream":
        stream_and_build_w18_archives(
            plan_path=args.plan,
            spec_dir=args.spec_dir,
            out_dir=args.out_dir,
            min_papyrus_median_ct=args.min_papyrus_median_ct,
            min_papyrus_frac=args.min_papyrus_frac,
            block_size=args.block_size,
            fetch_workers=args.fetch_workers,
            max_blocks=args.max_blocks,
            scroll_filter=[s for s in args.scrolls.split(",") if s.strip()] if args.scrolls else None,
            skip_pack=args.skip_pack,
            config_path=args.config,
        )
    elif args.cmd == "verify":
        verify_w18_archives(
            shards_dir=args.shards_dir,
            margin_z=args.margin_z,
            config_path=args.config,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
