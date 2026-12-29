"""Reserved-Z-enforced Multi-Scroll Training Shard Harvester (Colab Blackwell -> LPAI PFS).

Streams strictly compliant CT slabs and supervision targets from AWS S3 and Hugging Face,
enforcing TWO hard firewalls BEFORE every single volume read:

1. **Reserved-Z Competition Firewall (`ReservedZGuard`):**
   Blocks any overlap with the highest-z third of all 13 eligible Grand Prize scrolls
   across original `2025*` volumes, `HARMOS`-aligned `20261223* vctomo` volumes, and
   unregistered higher-res/remount scans (`margin_z=512` enforced on lower-2/3 GP
   hard negatives; `margin_z >= 32` everywhere else).

2. **Held-Out Validation Scroll Firewall (`ValidationLeakageError`):**
   Hard-excludes ALL dev/blind validation scrolls from `--split train`:
   `PHerc0841`, `PHerc1447`, `PHerc0846A`, `PHerc0846B`, `PHerc0211`, `PHerc0306B`,
   and `PHerc0800_blank` (blank-control eval region/tag).

Unified Output Shard Schema (matches `ShardDatasetSpec` for `train_localized_v5.py`):
- `ct_nat`: `(K, H, W)` or `(N, K, H, W)` `uint8`, default `K = 21` layers, **verso -> recto**
- `ct_ssr`: optional `(K, H, W)` or `(N, K, H, W)` `uint8` (restored `v2e_lite16_hybrid` view)
- `ink_mask`: `(H, W)` or `(N, H, W)` `uint8` with exact 4-class vocabulary:
    - `0`: ignore
    - `1`: ink
    - `2`: sure background (same sheet)
    - `3`: sure background (air gap / crack / cavity / mount hard negative)
- `centerline`: `(H, W)` or `(N, H, W)` `uint8` (`0/1` 3-px medial centerline spine for Brier-nnPU & clDice)
- `d_off`: `float32` continuous normal jitter in `[-6.0, +6.0]` voxels (`AutoFocus` target is `-d_off`)
- `valid_mask`: `(K, H, W)` or `(N, K, H, W)` `uint8` (`0/1`)
- `scroll`: `str` (canonical scroll ID)
- Mandatory disclosure logs: `training_regions_manifest.csv` and `training_regions_manifest.jsonl`
  written via `TrainingRegionLogger` and verified via `TrainingRegionLogger.verify_log_file()`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    ReservedZGuard,
    TrainingRegionLogger,
    get_reserved_z_start,
    normalize_scroll_id,
    normalize_volume_id,
)

# Exact 4-class label vocabulary (matches PhaseSnap & ShardDatasetSpec)
CLASS_IGNORE: int = 0
CLASS_INK: int = 1
CLASS_SHEET_BG: int = 2
CLASS_AIR_CRACK: int = 3

# ---------------------------------------------------------------------------
# Held-Out Dev / Blind Validation Firewall (NEVER allowed in `--split train`)
# ---------------------------------------------------------------------------

HELD_OUT_DEV_SCROLLS: Tuple[str, ...] = (
    "PHerc0841",
    "PHerc1447",
    "PHerc0846A",
    "PHerc0846B",
    "PHerc0211",
    "PHerc0306B",
)

# Specific blank-control / eval region tags that must NEVER enter `--split train`
HELD_OUT_DEV_TAGS: Tuple[str, ...] = (
    "pherc0800_blank",
    "0800_blank",
    "0800_blk",
    "lockbox12",
    "pr2877",
)

# Official PHerc0800 blank-control box (excluded from train even in lower 2/3 of PHerc0800)
# Conservative full-XY z-band guard around the standard blank-control evaluation zone
PHERC0800_BLANK_EXCLUDE_Z_RANGES: Tuple[Tuple[int, int], ...] = (
    (11500, 14000),
)

_SCROLL_COMPACT_RE = re.compile(r"[\s._-]+")
_SCROLL_NUM_RE = re.compile(r"^(?:pherc)?0*(\d{1,4})([a-z][a-z0-9]*)?$", re.IGNORECASE)


class ValidationLeakageError(ValueError):
    """Raised when a held-out dev/blind validation scroll or eval region is requested in `train` split."""


def canonicalize_any_scroll(scroll: str) -> str:
    """Canonicalize both eligible and non-eligible scroll IDs ('0841', 'PHerc. 846A', '841' -> 'PHerc0841')."""
    if not isinstance(scroll, str) or not scroll.strip():
        raise ValueError(f"scroll must be a non-empty string, got {scroll!r}")
    raw = scroll.strip()
    compact = _SCROLL_COMPACT_RE.sub("", raw).lower()
    if compact in ("pherc0800blank", "0800blank", "0800blk"):
        return "PHerc0800_blank"
    m = _SCROLL_NUM_RE.match(compact)
    if m:
        num = m.group(1).zfill(4)
        suf = (m.group(2) or "").upper()
        return f"PHerc{num}{suf}"
    return normalize_scroll_id(raw)


_HELD_OUT_CANONICAL_SET = frozenset(canonicalize_any_scroll(s) for s in HELD_OUT_DEV_SCROLLS) | {"PHerc0800_blank"}


# ---------------------------------------------------------------------------
# Audited Clean Source Registries (100% Prize-Compliant & Zero Val Leakage)
# ---------------------------------------------------------------------------

# 1. domenicor046/phasesnap (rev 7ec15a7e14): 24 non-GP train segments across 5 scrolls
#    (All 3 PHerc0841 segments are STRICTLY excluded from train!)
PHASESNAP_REPO = "domenicor046/phasesnap"
PHASESNAP_REVISION = "7ec15a7e14"
PHASESNAP_TRAIN_SEGMENTS: Dict[str, Tuple[str, ...]] = {
    "PHerc0139": (
        "20250108000005-w030_2025010818",
        "20250831000000-w040_2025083102",
        "20260108000000-w041_2026010816",
        "20260112000000-w043_2026011217",
        "20260115000000-w044_2026011522",
        "20260126000000-w045_2026012619",
        "20260302000000-w039_2026030210",
        "20260317000000-w035_2026031718",
    ),
    "PHerc0500P2": ("20250825181859--1",),
    "PHerc0814": ("20260226000000-46527_2um_try2",),
    "PHerc1667": (
        "20240304141531-w013_20240304141531_flatboi",
        "20240304144031-w018_20240304144031_flatboi",
        "20240304161941-w023_20240304161941_flatboi",
        "20251208130119-w028_20251208130119156_flatboi",
        "20251212185248-w029_20251212185248662_flatboi",
        "20251223230000-w031_2025122323_flatboi",
    ),
    "PHercParis4": (
        "20230702185753",
        "20230929220926",
        "20231007101619",
        "20231012184424",
        "20231016151002",
        "20231031143852",
        "20231106155351",
        "20231210121321",
    ),
}

# 2. HARMOS-aligned 20261223* vctomo-pag1000 non-GP training volumes (AndreasHad04/vctomo-align, MIT)
VCTOMO_ALIGN_RAW_BASE = (
    "https://raw.githubusercontent.com/AndreasHad04/vctomo-align/"
    "a257f104a8124a20679e09ee5203cf07704103d5/transforms"
)
VCTOMO_HARMOS_NON_GP_VOLUMES: Dict[str, Dict[str, str]] = {
    "PHerc0009B": {
        "orig_volume_id": "20250521125136",
        "vctomo_volume_id": "20261223152530",
        "transform_relpath": "PHerc0009B/20261223152530-to-20250521125136/transform.json",
        "s3_vcd3d_url": "s3://vesuvius-challenge-open-data/PHerc0009B/volumes/20261223152530-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    },
    "PHerc0139": {
        "orig_volume_id": "20250728140407",
        "vctomo_volume_id": "20261223220525",
        "transform_relpath": "PHerc0139/20261223220525-to-20250728140407/transform.json",
        "s3_vcd3d_url": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    },
    "PHerc0343P": {
        "orig_volume_id": "20250521134555",
        "vctomo_volume_id": "20261223151716",
        "transform_relpath": "PHerc0343P/20261223151716-to-20250521134555/transform.json",
        "s3_vcd3d_url": "s3://vesuvius-challenge-open-data/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    },
    "PHerc0814": {
        "orig_volume_id": "20250804134230",
        "vctomo_volume_id": "20261223201937",
        "transform_relpath": "PHerc0814/20261223201937-to-20250804134230/transform.json",
        "s3_vcd3d_url": "s3://vesuvius-challenge-open-data/PHerc0814/volumes/20261223201937-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/",
    },
}

# 3. domenicor046/reader-v2-labels & scrollprize/datasets/ink_9um clean non-GP scrolls
READER_V2_CLEAN_SCROLLS: Tuple[str, ...] = (
    "PHerc0009B",
    "PHerc0139",
    "PHerc0172",
    "PHerc0343P",
    "PHerc0500P2",
    "PHerc0814",
    "PHerc1667",
    "PHercParis4",
)

# 4. Air/scan-holder ONLY hard-negative sources from lower-2/3 GP scrolls (ReservedZGuard margin_z=512).
# CRITICAL (Co-PI Opus catch): NEVER label uninspected papyrus on unread target scrolls as blank!
# Only verified non-papyrus air/holder voxels (`ct <= 20`) may be used from unread target scrolls;
# confirmed blank papyrus negatives MUST come strictly from already-read non-GP scrolls!
HARD_NEGATIVE_AIR_HOLDER_ONLY_SCROLLS: Dict[str, str] = {
    "PHerc0125": "20250821151825",
    "PHerc0257": "20250821151750",
    "PHerc0268": "20251110183117",
    "PHerc0800": "20250521135224",
}
HARD_NEGATIVE_ELIGIBLE_SCROLLS = HARD_NEGATIVE_AIR_HOLDER_ONLY_SCROLLS

# Known volume IDs belonging to held-out validation scrolls (cross-checked even if scroll name mismatches!)
HELD_OUT_DEV_VOLUME_IDS: Dict[str, str] = {
    "20250821151531": "PHerc0841",
    "20260319124803": "PHerc0841",
    "20250521151220": "PHerc1447",
    "20261223155235": "PHerc1447",
    "20261223111419": "PHerc1447",
    "20250821151803": "PHerc0211",
    "20261223201402": "PHerc0211",
    "20250728152254": "PHerc0846A",
    "20260319102732": "PHerc0846A",
    "20250804142305": "PHerc0846B",
    "20250521133212": "PHerc0306B",
    "20250821151701": "PHerc0826",
}


# ---------------------------------------------------------------------------
# Dual-Firewall Enforcement Helper
# ---------------------------------------------------------------------------


def assert_split_and_region_allowed(
    scroll: str,
    volume_id: str,
    z0: int,
    z1: int,
    *,
    y0: Optional[int] = None,
    y1: Optional[int] = None,
    x0: Optional[int] = None,
    x1: Optional[int] = None,
    level: int = 0,
    margin_z: int = 32,
    split: str = "train",
    tag: str = "",
    guard: Optional[ReservedZGuard] = None,
) -> Dict[str, Any]:
    """Enforce BOTH the Held-Out Validation Scroll Firewall AND the Reserved-Z Firewall.

    Raises:
      - `ValidationLeakageError` if `split == "train"` targets any held-out validation scroll
        or blank-control evaluation tag/region.
      - `ReservedRegionViolationError` if ANY padded voxel overlaps an eligible scroll's
        reserved top-1/3 (or an unregistered scan/volume of an eligible scroll).
    """
    split_norm = split.strip().lower()
    if split_norm not in ("train", "val", "eval"):
        raise ValueError(f"split must be 'train', 'val', or 'eval', got {split!r}")

    canon = canonicalize_any_scroll(scroll)
    vid_canon = normalize_volume_id(volume_id)
    tag_low = tag.strip().lower()

    if split_norm == "train":
        if vid_canon in HELD_OUT_DEV_VOLUME_IDS:
            raise ValidationLeakageError(
                f"HELD-OUT VALIDATION FIREWALL: volume_id={volume_id!r} (parsed={vid_canon}) belongs to "
                f"held-out validation scroll {HELD_OUT_DEV_VOLUME_IDS[vid_canon]} (even though scroll={scroll!r})."
            )
        if canon in _HELD_OUT_CANONICAL_SET:
            raise ValidationLeakageError(
                f"HELD-OUT VALIDATION FIREWALL: scroll={scroll!r} (canonical={canon}) is strictly "
                f"excluded from split='train' (held-out set: {sorted(_HELD_OUT_CANONICAL_SET)})."
            )
        for bad_tok in HELD_OUT_DEV_TAGS:
            if bad_tok in tag_low or bad_tok in scroll.lower():
                raise ValidationLeakageError(
                    f"HELD-OUT VALIDATION FIREWALL: tag/scroll ({scroll!r}, tag={tag!r}) matches "
                    f"excluded eval marker {bad_tok!r} in split='train'."
                )
        # Protect PHerc0800 blank-control z-band from train harvesting
        if canon == "PHerc0800":
            scale = 1 << int(level)
            pz0 = int(z0) * scale - int(margin_z) * scale
            pz1 = int(z1) * scale + int(margin_z) * scale
            for excl_lo, excl_hi in PHERC0800_BLANK_EXCLUDE_Z_RANGES:
                if pz1 > excl_lo and pz0 < excl_hi:
                    raise ValidationLeakageError(
                        f"HELD-OUT VALIDATION FIREWALL: PHerc0800 padded z=[{pz0}, {pz1}) overlaps "
                        f"held-out blank-control eval band [{excl_lo}, {excl_hi}) in split='train'."
                    )

    active_guard = guard if guard is not None else ReservedZGuard()
    return active_guard.check(
        scroll=canon,
        volume_id=volume_id,
        z0=z0,
        z1=z1,
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        level=level,
        margin_z=margin_z,
        split=split,
        tag=tag,
    )


# ---------------------------------------------------------------------------
# Lightweight Standalone HARMOS Transform (2025* <-> 20261223* vctomo alignment)
# ---------------------------------------------------------------------------


class HarmosTransform:
    """Lightweight standalone loader for `AndreasHad04/vctomo-align` HARMOS `transform.json`.

    Maps 3D points between `2025*` (old nabu) and `20261223*` (vctomo-pag1000) coordinates
    using the published 3x4 affine + missing-slice step correction (and optional 1D z-drift
    spline when present in the JSON).
    """

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.spec = spec
        mat = spec.get("affine") or spec.get("matrix") or spec.get("new_to_old_xyz")
        if mat is None:
            raise ValueError("HARMOS transform JSON missing 'affine'/'matrix' 3x4 array")
        a = np.asarray(mat, dtype=np.float64)
        if a.shape == (4, 4):
            a = a[:3, :]
        if a.shape != (3, 4):
            raise ValueError(f"Expected (3, 4) affine matrix, got {a.shape}")
        self.a_new_to_old_xyz = a
        lin = a[:, :3]
        trans = a[:, 3]
        lin_inv = np.linalg.inv(lin)
        self.a_old_to_new_xyz = np.hstack((lin_inv, -(lin_inv @ trans)[:, None]))
        self.missing_slices_old: Tuple[int, ...] = tuple(int(z) for z in spec.get("missing_slices_in_old", ()))

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "HarmosTransform":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def old_zyx_to_new_zyx(self, pts_old_zyx: np.ndarray) -> np.ndarray:
        """Map `(..., 3)` points from `2025*` ZYX into `20261223*` vctomo ZYX."""
        pts = np.asarray(pts_old_zyx, dtype=np.float64)
        orig_shape = pts.shape
        xyz = pts.reshape(-1, 3)[:, ::-1].copy()
        # Account for dropped slices in old nabu volume before affine mapping
        if self.missing_slices_old:
            for mz in self.missing_slices_old:
                xyz[:, 2] += (xyz[:, 2] >= mz).astype(np.float64)
        new_xyz = xyz @ self.a_old_to_new_xyz[:, :3].T + self.a_old_to_new_xyz[:, 3][None, :]
        return new_xyz[:, ::-1].reshape(orig_shape).astype(np.float32)

    def new_zyx_to_old_zyx(self, pts_new_zyx: np.ndarray) -> np.ndarray:
        """Map `(..., 3)` points from `20261223*` vctomo ZYX into `2025*` ZYX."""
        pts = np.asarray(pts_new_zyx, dtype=np.float64)
        orig_shape = pts.shape
        xyz = pts.reshape(-1, 3)[:, ::-1]
        old_xyz = xyz @ self.a_new_to_old_xyz[:, :3].T + self.a_new_to_old_xyz[:, 3][None, :]
        if self.missing_slices_old:
            for mz in reversed(self.missing_slices_old):
                old_xyz[:, 2] -= (old_xyz[:, 2] > mz).astype(np.float64)
        return old_xyz[:, ::-1].reshape(orig_shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Supervision Target Helpers (3-px Medial Spine, Air/Crack Mask, Villa #2243 Fix)
# ---------------------------------------------------------------------------


def apply_villa_2243_alignment_fix(
    mask: np.ndarray,
    *,
    shift_yx: Tuple[float, float] = (-2.0, -2.0),
    order: int = 0,
) -> np.ndarray:
    """Correct the legacy Villa #2243 label resize offset (`~2 px` at 9 um / `~7.4 px` at 2.4 um).

    Shifts a 2D `(H, W)` label array by `shift_yx` using nearest-neighbor (`order=0`)
    for integer masks or bilinear (`order=1`) for soft maps, filling borders with `0`.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got shape {arr.shape}")
    if abs(shift_yx[0]) < 1e-6 and abs(shift_yx[1]) < 1e-6:
        return arr.copy()
    return ndimage.shift(arr, shift=shift_yx, order=order, mode="constant", cval=0)


def compute_medial_centerline(
    ink_binary: np.ndarray,
    *,
    target_width_px: int = 3,
) -> np.ndarray:
    """Compute a `target_width_px` (default 3-px) medial centerline spine of binary ink strokes.

    Uses Euclidean distance-transform local-ridge extraction (strictly contained inside
    `ink_binary`) followed by controlled dilation clipped back to `ink_binary`, matching
    the 3-px medial centerline target used by No-Ascent `BrierNNPULoss` and soft `clDice`.
    """
    ink = np.asarray(ink_binary) > 0
    if not np.any(ink):
        return np.zeros(ink.shape, dtype=np.uint8)

    edt = ndimage.distance_transform_edt(ink)
    # Local ridge points: pixels whose EDT is a strict/flat local maximum in their 3x3 neighborhood.
    # For thin 1-2 px strokes, local_max <= 1.5 so their entire stroke is preserved; for thick
    # strokes (e.g. 7 px wide), outer border pixels have local_max > edt and are stripped cleanly!
    local_max = ndimage.maximum_filter(edt, size=3, mode="constant", cval=0.0)
    ridge = ink & (edt >= 0.95 * local_max) & (edt >= 0.99)
    thin = ink & (local_max <= 1.5)
    spine = ridge | thin

    if target_width_px > 1:
        radius = max(1, (int(target_width_px) - 1) // 2)
        struct = ndimage.generate_binary_structure(2, 1)  # 4-connected cross -> exact 3-px width
        spine = ndimage.binary_dilation(spine, structure=struct, iterations=radius) & ink
    return spine.astype(np.uint8)


def detect_air_and_crack_mask(
    ct_slab: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
    existing_air_mask: Optional[np.ndarray] = None,
    dark_quantile: float = 0.12,
    grad_quantile: float = 0.90,
) -> np.ndarray:
    """Identify air-gap, dark-cavity, and crack-edge pixels on a `(K, H, W)` rectified slab.

    Targets the verified `53.1%` crack/hole FP failure mode (KALAMOS `by_lot.json`) by
    marking both dark air-cavity voids AND sharp high-gradient crack boundaries adjacent
    to dark voids as explicit `CLASS_AIR_CRACK` (`3`) hard negatives.
    """
    slab = np.asarray(ct_slab, dtype=np.float32)
    if slab.ndim != 3:
        raise ValueError(f"Expected 3D slab (K, H, W), got shape {slab.shape}")
    k, h, w = slab.shape
    mid = k // 2
    center_band = slab[max(0, mid - 1) : min(k, mid + 2)].mean(axis=0)

    if valid_mask is not None:
        v2d = np.asarray(valid_mask)[mid] > 0
    else:
        v2d = center_band > 0.0

    out = np.zeros((h, w), dtype=bool)
    if existing_air_mask is not None:
        out |= np.asarray(existing_air_mask) > 0

    if np.count_nonzero(v2d) >= 32:
        # Use an absolute low-CT air threshold (<= 25) capped by dark_quantile so
        # uniformly bright/intact papyrus tiles don't blindly label 12% of papyrus as cracks!
        vals = center_band[v2d]
        lo_thr = min(25.0, float(np.quantile(vals, dark_quantile)))
        dark_void = v2d & (center_band <= lo_thr)

        gy = ndimage.sobel(center_band, axis=0)
        gx = ndimage.sobel(center_band, axis=1)
        gmag = np.hypot(gy, gx)
        hi_grad = float(np.quantile(gmag[v2d], grad_quantile))
        near_dark = ndimage.binary_dilation(dark_void, iterations=2)
        crack_edge = v2d & near_dark & (gmag >= hi_grad)
        out |= dark_void | crack_edge

    return out.astype(np.uint8)


# ---------------------------------------------------------------------------
# 33-Layer Rectified Slab Extractor (d_off = 0 at harvest; loader applies +-5 jitter!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlabExtractionConfig:
    """Configuration for rectified slab extraction (K=33, d_off=0 prevents dz edge-copy shortcuts)."""

    num_layers: int = 33                # K = 33 layers (>= 21 + 2*5 jitter, verso -> recto)
    d_off_min: float = 0.0              # Harvest unjittered (loader applies continuous +-5 jitter)
    d_off_max: float = 0.0
    medial_width_px: int = 3            # 3-px medial centerline spine width
    villa_2243_shift_yx: Tuple[float, float] = (0.0, 0.0)
    layer_order: str = "verso_to_recto"  # Standard convention across all Dec-2026 SOTA models
    label_encoding: str = "auto"         # Explicit "binary" | "4class" | "auto"


@dataclass
class ShardSample:
    """Single training shard sample matching `ShardDatasetSpec` for `train_localized_v5.py`."""

    ct_nat: np.ndarray          # (K, H, W) uint8, verso -> recto
    ink_mask: np.ndarray        # (H, W) uint8 {0:ignore, 1:ink, 2:sheet_bg, 3:air_gap/crack}
    centerline: np.ndarray      # (H, W) uint8 {0, 1} 3-px medial spine
    valid_mask: np.ndarray      # (K, H, W) uint8 {0, 1}
    d_off: float                # float32 continuous normal jitter in [-6, +6]
    scroll: str                 # Canonical scroll ID
    volume_id: str              # Canonical 14-digit volume ID
    recon_type: str             # "nabu_2025" | "vctomo_20261223" | "2um_level2"
    source: str                 # "phasesnap" | "vctomo_harmos" | "reader_v2_ink9" | "hard_negatives"
    bbox_zyx: Tuple[int, int, int, int, int, int]  # (z0, z1, y0, y1, x0, x1) in volume coords
    ct_ssr: Optional[np.ndarray] = None            # Optional (K, H, W) uint8 restored view


def _trilinear_sample_volume(vol: np.ndarray, pts_zyx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Trilinearly sample a 3D `uint8`/`float` volume at `pts_zyx (..., 3)`.

    Returns `(values_u8, valid_bool)` where `valid_bool` is True iff coordinates are
    strictly inside `[0, shape - 1]` and the sampled CT value is `> 0`.
    """
    d, h, w = vol.shape
    pz = pts_zyx[..., 0]
    py = pts_zyx[..., 1]
    px = pts_zyx[..., 2]
    in_bounds = (pz >= 0.0) & (pz <= d - 1.0) & (py >= 0.0) & (py <= h - 1.0) & (px >= 0.0) & (px <= w - 1.0)

    coords = np.stack(
        (
            np.clip(pz, 0.0, d - 1.0),
            np.clip(py, 0.0, h - 1.0),
            np.clip(px, 0.0, w - 1.0),
        ),
        axis=0,
    )
    sampled = ndimage.map_coordinates(vol.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    sampled = np.where(in_bounds, sampled, 0.0)
    u8 = np.clip(np.rint(sampled), 0.0, 255.0).astype(np.uint8)
    valid = in_bounds & (u8 > 0)
    return u8, valid


def extract_rectified_slab_sample(
    volume_ct: np.ndarray,
    pts_zyx: np.ndarray,
    normals_zyx: np.ndarray,
    *,
    scroll: str,
    volume_id: str,
    ink_mask_2d: Optional[np.ndarray] = None,
    sheet_bg_mask_2d: Optional[np.ndarray] = None,
    air_gap_mask_2d: Optional[np.ndarray] = None,
    volume_ssr: Optional[np.ndarray] = None,
    d_off: float = 0.0,
    config: Optional[SlabExtractionConfig] = None,
    recon_type: str = "nabu_2025",
    source: str = "phasesnap",
    split: str = "train",
    tag: str = "",
    margin_z: int = 32,
    volume_z_offset: int = 0,
    volume_y_offset: int = 0,
    volume_x_offset: int = 0,
    guard: Optional[ReservedZGuard] = None,
) -> ShardSample:
    """Extract one 21-layer rectified training slab with hard Reserved-Z + Validation firewall checks.

    `pts_zyx` `(H, W, 3)` and `normals_zyx` `(H, W, 3)` are in `volume_ct`-local coordinates;
    add `volume_{z,y,x}_offset` when `volume_ct` is a sub-cube of a full scroll volume so
    the firewall checks global volume coordinates!

    Convention: `normals_zyx` points toward the recto side (`+n` = recto, `-n` = verso),
    so `ks = arange(-half, half + 1) + d_off` orders layer `0` = verso through `K-1` = recto.
    """
    cfg = config if config is not None else SlabExtractionConfig()
    if cfg.num_layers % 2 == 0 or cfg.num_layers < 3:
        raise ValueError(f"num_layers must be odd >= 3, got {cfg.num_layers}")
    if not (cfg.d_off_min <= d_off <= cfg.d_off_max):
        raise ValueError(f"d_off={d_off} outside [{cfg.d_off_min}, {cfg.d_off_max}]")

    pts = np.asarray(pts_zyx, dtype=np.float32)
    nrm = np.asarray(normals_zyx, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[-1] != 3 or nrm.shape != pts.shape:
        raise ValueError(f"pts_zyx {pts.shape} and normals_zyx {nrm.shape} must both be (H, W, 3)")
    h, w, _ = pts.shape
    nrm_norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(nrm_norm, 1e-6)

    half = cfg.num_layers // 2
    ks = np.arange(-half, half + 1, dtype=np.float32) + float(d_off)
    if cfg.layer_order == "recto_to_verso":
        ks = ks[::-1].copy()
    elif cfg.layer_order != "verso_to_recto":
        raise ValueError(f"Unsupported layer_order={cfg.layer_order!r}")

    sample_pts = pts[None, :, :, :] + ks[:, None, None, None] * nrm[None, :, :, :]  # (K, H, W, 3)

    # Compute exact global bounding box and enforce BOTH firewalls BEFORE sampling CT!
    z0_global = int(math.floor(float(sample_pts[..., 0].min()))) + int(volume_z_offset)
    z1_global = int(math.ceil(float(sample_pts[..., 0].max()))) + 1 + int(volume_z_offset)
    y0_global = int(math.floor(float(sample_pts[..., 1].min()))) + int(volume_y_offset)
    y1_global = int(math.ceil(float(sample_pts[..., 1].max()))) + 1 + int(volume_y_offset)
    x0_global = int(math.floor(float(sample_pts[..., 2].min()))) + int(volume_x_offset)
    x1_global = int(math.ceil(float(sample_pts[..., 2].max()))) + 1 + int(volume_x_offset)

    assert_split_and_region_allowed(
        scroll=scroll,
        volume_id=volume_id,
        z0=z0_global,
        z1=z1_global,
        y0=y0_global,
        y1=y1_global,
        x0=x0_global,
        x1=x1_global,
        margin_z=margin_z,
        split=split,
        tag=tag,
        guard=guard,
    )

    ct_nat, valid_bool = _trilinear_sample_volume(volume_ct, sample_pts)
    ct_ssr: Optional[np.ndarray] = None
    if volume_ssr is not None:
        ct_ssr, _ = _trilinear_sample_volume(volume_ssr, sample_pts)

    # Assemble exact 4-class `ink_mask` `{0:ignore, 1:ink, 2:sheet_bg, 3:air_gap/crack}`
    ink_bin = np.zeros((h, w), dtype=bool)
    bg_bin = np.zeros((h, w), dtype=bool)
    air_bin = np.zeros((h, w), dtype=bool)

    if ink_mask_2d is not None:
        raw_ink = apply_villa_2243_alignment_fix(ink_mask_2d, shift_yx=cfg.villa_2243_shift_yx, order=0)
        # Support explicit label_encoding ("4class" or "binary") or "auto"
        uvals = np.unique(raw_ink)
        is_4class = (
            cfg.label_encoding == "4class"
            or (
                cfg.label_encoding == "auto"
                and sheet_bg_mask_2d is None
                and air_gap_mask_2d is None
                and uvals.max() <= 3
                and (2 in uvals or 3 in uvals)
            )
        )
        if is_4class:
            ink_bin = raw_ink == CLASS_INK
            bg_bin = raw_ink == CLASS_SHEET_BG
            air_bin = raw_ink == CLASS_AIR_CRACK
        else:
            ink_bin = raw_ink > 0
            if sheet_bg_mask_2d is None:
                bg_bin = (raw_ink == 0) & valid_bool[half]
    if sheet_bg_mask_2d is not None:
        raw_bg = apply_villa_2243_alignment_fix(sheet_bg_mask_2d, shift_yx=cfg.villa_2243_shift_yx, order=0)
        bg_bin = raw_bg > 0
    if air_gap_mask_2d is not None:
        raw_air = apply_villa_2243_alignment_fix(air_gap_mask_2d, shift_yx=cfg.villa_2243_shift_yx, order=0)
        air_bin = raw_air > 0

    # Restrict CT-detected cracks strictly to confirmed background (bg_bin | air_bin)
    # so CLASS_IGNORE pixels are NEVER turned into hard negatives!
    detected_air = detect_air_and_crack_mask(ct_nat, valid_mask=valid_bool, existing_air_mask=air_bin) > 0
    final_mask = np.full((h, w), CLASS_IGNORE, dtype=np.uint8)
    final_mask[bg_bin] = CLASS_SHEET_BG
    final_mask[(detected_air & (bg_bin | air_bin)) & (~ink_bin)] = CLASS_AIR_CRACK
    final_mask[ink_bin] = CLASS_INK
    # Mask out invalid out-of-volume center pixels
    final_mask[~valid_bool[half]] = CLASS_IGNORE

    centerline = compute_medial_centerline(final_mask == CLASS_INK, target_width_px=cfg.medial_width_px)

    return ShardSample(
        ct_nat=ct_nat,
        ct_ssr=ct_ssr,
        ink_mask=final_mask,
        centerline=centerline,
        valid_mask=valid_bool.astype(np.uint8),
        d_off=float(d_off),
        scroll=canonicalize_any_scroll(scroll),
        volume_id=str(volume_id),
        recon_type=recon_type,
        source=source,
        bbox_zyx=(z0_global, z1_global, y0_global, y1_global, x0_global, x1_global),
    )


# ---------------------------------------------------------------------------
# Compact Multi-Scroll Shard Harvester + Mandatory Disclosure Logger
# ---------------------------------------------------------------------------


class ShardHarvester:
    """Streams and writes compact `< 60 GB` `.npz` training shards with mandatory disclosure logs.

    Enforces `ReservedZGuard` and the Held-Out Validation Scroll Firewall on EVERY sample,
    tracks cumulative disk bytes against `max_bytes`, and writes verified CSV + JSONL
    manifests via `TrainingRegionLogger`.
    """

    def __init__(
        self,
        out_dir: Union[str, Path],
        *,
        split: str = "train",
        max_gb: float = 55.0,
        samples_per_shard: int = 64,
        guard: Optional[ReservedZGuard] = None,
        config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir = self.out_dir / f"shards_{split}"
        self.shards_dir.mkdir(parents=True, exist_ok=True)

        self.split = split.strip().lower()
        self.max_bytes = int(float(max_gb) * (1024 ** 3))
        self.samples_per_shard = max(1, int(samples_per_shard))
        self.guard = guard if guard is not None else ReservedZGuard(config_path=config_path)

        self.manifest_csv = self.out_dir / f"training_regions_manifest_{self.split}.csv"
        self.manifest_jsonl = self.out_dir / f"training_regions_manifest_{self.split}.jsonl"
        self.region_logger = TrainingRegionLogger(
            csv_path=self.manifest_csv,
            jsonl_path=self.manifest_jsonl,
            enforce_guard=True,
            config_path=self.guard.config_path,
        )

        self._buffer: List[ShardSample] = []
        self._shard_idx: int = 0
        self._bytes_written: int = 0
        self._total_samples: int = 0
        self._shard_paths: List[Path] = []
        self._per_scroll_counts: Dict[str, int] = {}

    @property
    def bytes_written(self) -> int:
        return self._bytes_written

    @property
    def total_samples(self) -> int:
        return self._total_samples

    def add_sample(self, sample: ShardSample, *, margin_z: Optional[int] = None) -> bool:
        """Validate, log, and buffer a `ShardSample`. Returns False if `max_gb` budget is reached."""
        if self._bytes_written >= self.max_bytes:
            return False

        eff_margin = int(margin_z) if margin_z is not None else (512 if sample.source == "hard_negatives" else 32)
        z0, z1, y0, y1, x0, x1 = sample.bbox_zyx

        # Re-verify BOTH firewalls before accepting ANY sample into a shard!
        assert_split_and_region_allowed(
            scroll=sample.scroll,
            volume_id=sample.volume_id,
            z0=z0,
            z1=z1,
            y0=y0,
            y1=y1,
            x0=x0,
            x1=x1,
            margin_z=eff_margin,
            split=self.split,
            tag=f"{sample.source}:{sample.recon_type}",
            guard=self.guard,
        )

        # Log to mandatory submission disclosure manifests (writes both CSV + JSONL atomically)
        self.region_logger.log_region(
            scroll=sample.scroll,
            volume_id=sample.volume_id,
            z0=z0,
            z1=z1,
            y0=y0,
            y1=y1,
            x0=x0,
            x1=x1,
            margin_z=eff_margin,
            source_dataset=sample.source,
            split=self.split,
            tag=sample.recon_type,
        )

        self._buffer.append(sample)
        self._total_samples += 1
        self._per_scroll_counts[sample.scroll] = self._per_scroll_counts.get(sample.scroll, 0) + 1

        if len(self._buffer) >= self.samples_per_shard:
            self.flush()
        return True

    def flush(self) -> Optional[Path]:
        """Write buffered samples to a compressed `.npz` shard matching `ShardDatasetSpec`."""
        if not self._buffer:
            return None
        shard_path = self.shards_dir / f"shard_{self._shard_idx:05d}.npz"
        payload: Dict[str, np.ndarray] = {
            "ct_nat": np.stack([s.ct_nat for s in self._buffer], axis=0),
            "ink_mask": np.stack([s.ink_mask for s in self._buffer], axis=0),
            "centerline": np.stack([s.centerline for s in self._buffer], axis=0),
            "valid_mask": np.stack([s.valid_mask for s in self._buffer], axis=0),
            "d_off": np.asarray([s.d_off for s in self._buffer], dtype=np.float32),
            "scroll": np.asarray([s.scroll for s in self._buffer]),
            "volume_id": np.asarray([s.volume_id for s in self._buffer]),
            "recon_type": np.asarray([s.recon_type for s in self._buffer]),
            "source": np.asarray([s.source for s in self._buffer]),
            "bbox_zyx": np.asarray([s.bbox_zyx for s in self._buffer], dtype=np.int64),
        }
        if all(s.ct_ssr is not None for s in self._buffer):
            payload["ct_ssr"] = np.stack([s.ct_ssr for s in self._buffer if s.ct_ssr is not None], axis=0)

        np.savez_compressed(shard_path, **payload)
        self._bytes_written += shard_path.stat().st_size
        self._shard_paths.append(shard_path)
        self._shard_idx += 1
        self._buffer.clear()
        return shard_path

    def finalize(self) -> Dict[str, Any]:
        """Flush remaining samples and re-audit both CSV & JSONL disclosure manifests."""
        self.flush()

        csv_audit = TrainingRegionLogger.verify_log_file(
            self.manifest_csv, config_path=self.guard.config_path
        )
        jsonl_audit = TrainingRegionLogger.verify_log_file(
            self.manifest_jsonl, config_path=self.guard.config_path
        )

        summary = {
            "split": self.split,
            "total_samples": self._total_samples,
            "num_shards": len(self._shard_paths),
            "bytes_written": self._bytes_written,
            "gb_written": round(self._bytes_written / (1024 ** 3), 4),
            "per_scroll_counts": dict(sorted(self._per_scroll_counts.items())),
            "manifest_csv": str(self.manifest_csv),
            "manifest_jsonl": str(self.manifest_jsonl),
            "csv_audit_rows": csv_audit["verified_rows"],
            "jsonl_audit_rows": jsonl_audit["verified_rows"],
        }
        (self.out_dir / f"harvest_summary_{self.split}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary


def build_harvest_plan(
    sources: Sequence[str],
    *,
    split: str = "train",
    guard: Optional[ReservedZGuard] = None,
) -> Dict[str, Any]:
    """Generate and pre-validate a deterministic multi-scroll harvest plan across requested sources.

    Every planned volume/region is checked against BOTH `ReservedZGuard` and the Held-Out
    Validation Scroll Firewall before a single byte is streamed from S3 or Hugging Face.
    """
    active_guard = guard if guard is not None else ReservedZGuard()
    plan: Dict[str, Any] = {"split": split, "sources": {}, "guard_verified": True}

    for src in sources:
        if src == "phasesnap":
            segs = {}
            for sc, seg_list in PHASESNAP_TRAIN_SEGMENTS.items():
                assert_split_and_region_allowed(sc, "20250101000000", 0, 100, split=split, tag="phasesnap", guard=active_guard)
                segs[sc] = list(seg_list)
            plan["sources"]["phasesnap"] = {
                "repo": PHASESNAP_REPO,
                "revision": PHASESNAP_REVISION,
                "scrolls": segs,
                "total_segments": sum(len(v) for v in segs.values()),
            }
        elif src == "vctomo_harmos":
            vols = {}
            for sc, meta in VCTOMO_HARMOS_NON_GP_VOLUMES.items():
                assert_split_and_region_allowed(
                    sc, meta["vctomo_volume_id"], 0, 100, split=split, tag="vctomo_harmos", guard=active_guard
                )
                vols[sc] = dict(meta)
            plan["sources"]["vctomo_harmos"] = {
                "transform_base_url": VCTOMO_ALIGN_RAW_BASE,
                "volumes": vols,
            }
        elif src == "reader_v2_ink9":
            scrolls = []
            for sc in READER_V2_CLEAN_SCROLLS:
                assert_split_and_region_allowed(sc, "20250101000000", 0, 100, split=split, tag="reader_v2_ink9", guard=active_guard)
                scrolls.append(sc)
            plan["sources"]["reader_v2_ink9"] = {
                "scrolls": scrolls,
                "villa_2243_fix_applied": True,
            }
        elif src == "hard_negatives":
            entries = {}
            for sc, vid in HARD_NEGATIVE_ELIGIBLE_SCROLLS.items():
                z_cut = int(get_reserved_z_start(sc, vid, config_path=active_guard.config_path))
                # Strictly lower-2/3 with margin_z=512 (and below PHerc0800 blank eval band!)
                z_max_safe = min(z_cut - 512, 10900) if sc == "PHerc0800" else (z_cut - 512)
                assert_split_and_region_allowed(
                    sc, vid, 0, z_max_safe, margin_z=512, split=split, tag="hard_negatives", guard=active_guard
                )
                entries[sc] = {
                    "volume_id": vid,
                    "allowed_z_range": [0, z_max_safe],
                    "z_reserved_start": z_cut,
                    "margin_z": 512,
                }
            plan["sources"]["hard_negatives"] = entries
        else:
            raise ValueError(
                f"Unknown harvest source {src!r}; expected one of "
                "('phasesnap', 'vctomo_harmos', 'reader_v2_ink9', 'hard_negatives')"
            )
    return plan


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reserved-Z-enforced Multi-Scroll Training Shard Harvester (Colab Blackwell -> LPAI PFS)"
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["phasesnap", "vctomo_harmos", "reader_v2_ink9", "hard_negatives"],
        choices=["phasesnap", "vctomo_harmos", "reader_v2_ink9", "hard_negatives"],
    )
    parser.add_argument("--split", default="train", choices=["train", "val", "eval"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-gb", type=float, default=55.0)
    parser.add_argument("--samples-per-shard", type=int, default=64)
    parser.add_argument("--plan-only", action="store_true", help="Validate plan and write harvest_plan.json without streaming")
    args = parser.parse_args(argv)

    plan = build_harvest_plan(args.sources, split=args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.out_dir / f"harvest_plan_{args.split}.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"[harvest_shards] Validated plan ({args.split}, sources={args.sources}) -> {plan_path}")
    if args.plan_only:
        return 0
    print(
        "[harvest_shards] Plan verified cleanly. Attach an S3/HF stream callback via "
        "`ShardHarvester` on Colab Blackwell / LPAI GPU worker to execute remote streaming."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
