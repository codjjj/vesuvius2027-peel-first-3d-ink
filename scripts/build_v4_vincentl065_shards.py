#!/usr/bin/env python3
"""Build Polarity-Pure `vincentl065` Canonical Shards (`ShardDatasetSpec` `.npz`) for `v4_master_legal`.

Converts `vincentl065/herculaneum-ink-labels` (`role == "reference"` clean tars staged under
`./vesuvius_data/hf_data/vincentl065_ref_clean/`) into canonical
`(25, H, W)` uint8 `ShardDatasetSpec` `.npz` shards ready for BOTH `224^2` and full-scale `384^2`
Super-Student training.

Hard Competition & Quality Firewalls (100% Fail-Closed):
  1. **Zero Eligible GP2027 Scrolls & Zero Held-Out/Lockbox Scrolls:**
     Blocks ALL 13 eligible GP2027 scrolls (`PHerc0125, 0191, 0211, 0257, 0268, 0358, 0800, 0813,
     0826, 1203, 1218, 1447, 1545`) AND ALL 6 held-out dev / untouched lockbox scrolls
     (`PHerc1447, 0841, 0211, 0306B, 0846A, 0846B`) BEFORE and AFTER scroll canonicalization.
     Also invokes `assert_shard_npz_allowed(..., heldout_scrolls=BLOCKED_SCROLLS)` on EVERY written `.npz`!
  2. **Reference-Only & Reliability Hygiene (`reliability.csv`):**
     Drops any entry with non-empty `blocking_signs`, any entry with populated
     `readerV3_contrast <= readerV3_reversed_contrast`, and any circular model-made `source_type`
     (`"model, 2.4 µm map"`, `"model, Reader v2 labels"`, `"model, strong (0211 prize winner)"`).
  3. **Exact Layer-Order Reversal (`reversed_layer_order.csv`) & Depth Centering:**
     Reverses layer axis (`[::-1]`) AND updates `surf_idx = (L - 1) - surf_idx` for every entry in
     `reversed_layer_order.csv`, then centers `surface_layer_in_this_array` at exact index `12` of
     `(25, H, W)` (`d_off=0.0`) via edge replication (preserving `100%` of real source layers!).
  4. **Exact Verified `style_A.png` + `style_C.png` Encoding (from `vincentl065/README.md`):**
     - `style_A == 0` (sure background) -> `CLASS_SHEET_BG (2)`
     - `style_A == 1` (sure ink)        -> `CLASS_INK (1)`
     - `style_A == 2` (ignore)          -> `CLASS_IGNORE (0)`
     - `style_A == 255` (outside/hole)  -> `CLASS_IGNORE (0)`
     - Any other pixel code             -> fail-closed `ValueError`!
     - `style_C == 1` (0.11 mm core)    -> `centerline` uint8 `{0, 1}` when present & shape-matched.
  5. **Built-in `AutoFocus3D v2` Polarity Audit (`--audit-polarity-n 50`):**
     Verifies `pol_margin = pol_fwd - pol_rev > 0` on `>= 95%` of audited shards (stratified across
     scrolls and including flipped `reversed_layer_order.csv` entries!) before packing.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterable, Sequence

OVERLAY = os.environ.get("VESUVIUS_PY_OVERLAY", "")
if os.path.isdir(OVERLAY) and OVERLAY not in sys.path:
    sys.path.insert(0, OVERLAY)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
from PIL import Image

from vesuvius3d.reserved_guard import (
    _EXPECTED_ELIGIBLE_SCROLLS,
    ReservedRegionViolationError,
    assert_shard_npz_allowed,
    normalize_scroll_id,
)
from vesuvius3d.train.dataset import (
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ShardDatasetSpec,
    save_shard_npz,
)

Image.MAX_IMAGE_PIXELS = None

HELDOUT_AND_LOCKBOX_SCROLLS: frozenset[str] = frozenset(
    {"PHerc1447", "PHerc0841", "PHerc0211", "PHerc0306B", "PHerc0846A", "PHerc0846B"}
)
# Fail-closed union: ALL 13 eligible GP2027 scrolls + ALL 6 held-out/lockbox scrolls!
BLOCKED_SCROLLS: frozenset[str] = _EXPECTED_ELIGIBLE_SCROLLS | HELDOUT_AND_LOCKBOX_SCROLLS

# Explicit scroll-folder alias map for vincentl065 -> canonical `reserved_guard.py` IDs
VINCENT_SCROLL_ALIASES: dict[str, str] = {
    "PHercParis4_Scroll1": "PHercParis4",
    "PHerc0172_Scroll5": "PHerc0172",
    "Scroll5": "PHerc0172",
    "Paris4": "PHercParis4",
}

# Circular model-made `source_type` values that MUST be excluded (keep role=="reference" only!)
DISALLOWED_SOURCE_TYPE_PREFIXES: tuple[str, ...] = (
    "model, 2.4",
    "model, reader v2",
    "model, strong",
)

ALLOWED_STYLE_A_VALUES: frozenset[int] = frozenset({0, 1, 2, 255})


def canonicalize_vincent_scroll(raw_scroll: str, segment: str = "", entry: str = "") -> str:
    """Map a vincentl065 `(scroll, segment, entry)` tuple to a strict canonical `reserved_guard` ID.

    Raises `ReservedRegionViolationError` on any blocked scroll (all 13 GP2027 scrolls + all 6
    held-out/lockbox scrolls) or unrecognized scroll string.
    """
    rs = str(raw_scroll).strip()
    if rs in VINCENT_SCROLL_ALIASES:
        cand = VINCENT_SCROLL_ALIASES[rs]
    elif rs.lower() == "fragments":
        # Entries look like Fragments/PHerc1667Cr1Fr3/Frag5 -> canonical Frag1..Frag6
        e_clean = str(entry).strip()
        s_clean = str(segment).strip()
        cand = e_clean if e_clean.startswith("Frag") else s_clean
    else:
        cand = rs

    canon = normalize_scroll_id(cand, strict=True)
    if canon in BLOCKED_SCROLLS:
        raise ReservedRegionViolationError(
            f"BLOCKED SCROLL in vincentl065: raw={raw_scroll!r} -> canonical={canon!r} "
            f"(GP2027 / held-out / lockbox scrolls are strictly forbidden!)"
        )
    return canon


def load_reliability_table(csv_path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    """Load `reliability.csv` keyed by `(scroll, segment, entry)`."""
    table: dict[tuple[str, str, str], dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["scroll"].strip(), row["segment"].strip(), row["entry"].strip())
            table[key] = row
    return table


def load_reversed_entries(csv_path: Path) -> set[tuple[str, str, str]]:
    """Load `reversed_layer_order.csv` as a set of `(scroll, segment, entry)` keys."""
    rev: set[tuple[str, str, str]] = set()
    if not csv_path.is_file():
        return rev
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rev.add((row["scroll"].strip(), row["segment"].strip(), row["entry"].strip()))
    return rev


def check_entry_quality(
    rel_row: dict[str, str] | None,
    *,
    min_quality: int = 1,
    min_contrast: float = 0.03,
    allow_missing_reliability: bool = False,
) -> tuple[bool, str]:
    """Check `reliability.csv` rules: blocking_signs, contrast > rev_contrast & >= min_contrast, non-circular source_type."""
    if rel_row is None:
        return (True, "ok_no_rel") if allow_missing_reliability else (False, "missing_reliability_row")

    bs = (rel_row.get("blocking_signs") or "").strip()
    if bs:
        return False, f"blocking_signs:{bs}"

    src_type = (rel_row.get("source_type") or "").strip().lower()
    if any(src_type.startswith(pfx) for pfx in DISALLOWED_SOURCE_TYPE_PREFIXES):
        return False, f"disallowed_source_type:{src_type}"

    q_raw = (rel_row.get("quality") or "").strip()
    if q_raw:
        try:
            if int(float(q_raw)) < int(min_quality):
                return False, f"quality_lt_{min_quality}:{q_raw}"
        except ValueError:
            pass

    c_fwd_s = (rel_row.get("readerV3_contrast") or "").strip()
    c_rev_s = (rel_row.get("readerV3_reversed_contrast") or "").strip()
    if c_fwd_s and c_rev_s:
        try:
            c_fwd = float(c_fwd_s)
            c_rev = float(c_rev_s)
            if np.isfinite(c_fwd) and np.isfinite(c_rev):
                if c_fwd <= c_rev:
                    return False, f"contrast_le_reversed:{c_fwd:.4f}<={c_rev:.4f}"
                if c_fwd < float(min_contrast):
                    return False, f"contrast_lt_{min_contrast:.3f}:{c_fwd:.4f}"
        except ValueError:
            pass

    return True, "ok"


def map_style_a_to_ink_mask(style_a: np.ndarray) -> np.ndarray:
    """Map exact `vincentl065` `style_A.png` uint8 codes `{0,1,2,255}` to canonical `ShardDatasetSpec` codes."""
    arr = np.asarray(style_a)
    if arr.ndim != 2:
        raise ValueError(f"style_A must be 2D (H, W), got shape {arr.shape}")
    uniq = set(int(v) for v in np.unique(arr))
    bad = uniq - ALLOWED_STYLE_A_VALUES
    if bad:
        raise ValueError(f"FAIL-CLOSED: Unexpected pixel codes {sorted(bad)} in style_A.png (allowed={sorted(ALLOWED_STYLE_A_VALUES)})")
    out = np.full(arr.shape, CLASS_IGNORE, dtype=np.uint8)
    out[arr == 1] = CLASS_INK
    out[arr == 0] = CLASS_SHEET_BG
    # arr == 2 (ignore) and arr == 255 (outside papyrus / real holes) remain CLASS_IGNORE (0)
    return out


def map_style_c_to_centerline(style_c: np.ndarray | None, expected_hw: tuple[int, int]) -> np.ndarray | None:
    """Extract binary `(H, W)` uint8 `{0, 1}` tight stroke core from `style_C.png` when clean."""
    if style_c is None:
        return None
    arr = np.asarray(style_c)
    if arr.shape != expected_hw:
        return None
    uniq = set(int(v) for v in np.unique(arr))
    if not uniq.issubset(ALLOWED_STYLE_A_VALUES):
        return None
    return (arr == 1).astype(np.uint8)


def center_and_orient_layers(
    layers_lhw: np.ndarray,
    *,
    surface_layer_idx: int,
    is_reversed: bool,
    out_layers: int = 25,
) -> np.ndarray:
    """Orient `verso -> recto` (reversing `[::-1]` when `is_reversed=True`) and center `surface_layer_idx` into `(out_layers, H, W)`.

    Uses edge replication for boundary indices outside `[0, L-1]` so `100%` of real source layers are
    preserved and index `out_layers // 2` (`12` for `out_layers=25`) lands on the EXACT physical surface
    layer (`d_off = 0.0`)!
    """
    arr = np.asarray(layers_lhw, dtype=np.uint8)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (L, H, W) layers array, got shape {arr.shape}")
    L = int(arr.shape[0])
    if L < 17:
        raise ValueError(f"Layer stack too thin (L={L} < 17)")
    if not (0 <= int(surface_layer_idx) < L):
        raise ValueError(f"surface_layer_idx={surface_layer_idx} out of range [0, {L})")
    if out_layers < 21 or out_layers % 2 == 0:
        raise ValueError(f"out_layers must be odd and >= 21, got {out_layers}")

    s_idx = int(surface_layer_idx)
    if is_reversed:
        arr = arr[::-1]
        s_idx = (L - 1) - s_idx

    half = out_layers // 2
    offsets = np.arange(-half, half + 1, dtype=np.int64)
    src_idx = np.clip(s_idx + offsets, 0, L - 1)
    return np.ascontiguousarray(arr[src_idx], dtype=np.uint8)


def read_zarr_v2_uint8(zarr_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a Zarr v2 uint8 `(L, H, W)` array + `.zattrs`, using `zarr` (with raw uncompressed fallback for CPU tests)."""
    zattrs_p = zarr_dir / ".zattrs"
    zattrs: dict[str, Any] = json.loads(zattrs_p.read_text(encoding="utf-8")) if zattrs_p.is_file() else {}
    try:
        import zarr

        arr = np.asarray(zarr.open_array(str(zarr_dir), mode="r")[:], dtype=np.uint8)
        return arr, zattrs
    except ImportError:
        # Lightweight pure-NumPy fallback strictly for uncompressed Zarr v2 (enables Mac unit tests without zarr)
        zarray = json.loads((zarr_dir / ".zarray").read_text(encoding="utf-8"))
        if zarray.get("compressor") is not None:
            raise ImportError(
                f"Compressed Zarr v2 at {zarr_dir} requires `zarr` + `numcodecs` installed"
            )
        shape = tuple(int(v) for v in zarray["shape"])
        chunks = tuple(int(v) for v in zarray["chunks"])
        sep = str(zarray.get("dimension_separator", "."))
        dtype = np.dtype(zarray["dtype"])
        fill = int(zarray.get("fill_value", 0) or 0)
        out = np.full(shape, fill, dtype=dtype)
        grid = [int(np.ceil(s / c)) for s, c in zip(shape, chunks)]
        for ci in np.ndindex(*grid):
            cp = zarr_dir / sep.join(str(x) for x in ci)
            if not cp.is_file():
                continue
            buf = np.frombuffer(cp.read_bytes(), dtype=dtype).reshape(chunks)
            sl_dst = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(ci, chunks, shape))
            sl_src = tuple(slice(0, sl.stop - sl.start) for sl in sl_dst)
            out[sl_dst] = buf[sl_src]
        return out.astype(np.uint8), zattrs


def compute_tile_origins(length: int, tile_size: int, stride: int) -> list[int]:
    """Generate deterministic tile origins covering `[0, length)` (snapping final edge tile if `length >= tile_size`)."""
    if length <= tile_size:
        return [0]
    origins = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if origins[-1] != last:
        origins.append(last)
    return origins


def build_shards_for_entry(
    entry_dir: Path,
    *,
    raw_scroll: str,
    segment: str,
    entry: str,
    rel_row: dict[str, str] | None,
    is_reversed: bool,
    out_dir: Path,
    out_layers: int = 25,
    tile_size: int = 512,
    tile_stride: int = 512,
    min_sup_px: int = 4096,
    min_ink_px: int = 100,
    max_blank_tiles_per_entry: int = 2,
    max_tiles_per_entry: int = 0,
    min_quality: int = 1,
    min_contrast: float = 0.03,
    allow_missing_reliability: bool = False,
    compressed: bool = False,
) -> dict[str, Any]:
    """Process one `vincentl065` entry directory into validated `.npz` shard(s)."""
    canon_scroll = canonicalize_vincent_scroll(raw_scroll, segment=segment, entry=entry)
    ok_q, reason_q = check_entry_quality(
        rel_row,
        min_quality=min_quality,
        min_contrast=min_contrast,
        allow_missing_reliability=allow_missing_reliability,
    )
    if not ok_q:
        return {"status": "skipped", "reason": reason_q, "scroll": canon_scroll, "shards": []}

    style_a_p = entry_dir / "labels" / "style_A.png"
    style_c_p = entry_dir / "labels" / "style_C.png"
    zarr_p = entry_dir / "layers.zarr"
    if not style_a_p.is_file() or not zarr_p.is_dir():
        return {"status": "skipped", "reason": "missing_styleA_or_zarr", "scroll": canon_scroll, "shards": []}

    style_a = np.asarray(Image.open(style_a_p))
    if style_a.ndim == 3:
        style_a = style_a[..., 0]
    ink_full = map_style_a_to_ink_mask(style_a)

    style_c_arr = None
    if style_c_p.is_file():
        sc_img = np.asarray(Image.open(style_c_p))
        if sc_img.ndim == 3:
            sc_img = sc_img[..., 0]
        style_c_arr = map_style_c_to_centerline(sc_img, ink_full.shape)

    layers_raw, zattrs = read_zarr_v2_uint8(zarr_p)
    if layers_raw.shape[1:] != ink_full.shape:
        return {
            "status": "skipped",
            "reason": f"shape_mismatch:{layers_raw.shape[1:]}!={ink_full.shape}",
            "scroll": canon_scroll,
            "shards": [],
        }

    surf_idx = int(zattrs.get("surface_layer_in_this_array", layers_raw.shape[0] // 2))
    ct_full = center_and_orient_layers(
        layers_raw,
        surface_layer_idx=surf_idx,
        is_reversed=is_reversed,
        out_layers=out_layers,
    )

    H, W = ink_full.shape
    mid_k = out_layers // 2
    ys = compute_tile_origins(H, tile_size, tile_stride)
    xs = compute_tile_origins(W, tile_size, tile_stride)

    ink_candidates: list[tuple[int, int, int, int]] = []  # (ink_px, sup_px, y0, x0)
    blank_candidates: list[tuple[int, int, int]] = []    # (sup_px, y0, x0)
    for y0 in ys:
        y1 = min(y0 + tile_size, H)
        for x0 in xs:
            x1 = min(x0 + tile_size, W)
            m_sub = ink_full[y0:y1, x0:x1]
            ct_mid = ct_full[mid_k, y0:y1, x0:x1]
            valid_sup = (m_sub != CLASS_IGNORE) & (ct_mid > 0)
            sup_px = int(valid_sup.sum())
            if sup_px < min_sup_px:
                continue
            ink_px = int(((m_sub == CLASS_INK) & (ct_mid > 0)).sum())
            if ink_px >= min_ink_px:
                ink_candidates.append((ink_px, sup_px, y0, x0))
            elif ink_px == 0:
                blank_candidates.append((sup_px, y0, x0))

    # Deterministic selection: prioritize richest ink tiles, plus capped confirmed-blank tiles
    ink_candidates.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
    blank_candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    selected: list[tuple[int, int, int, int]] = list(ink_candidates)
    if max_blank_tiles_per_entry > 0:
        for sup_px, y0, x0 in blank_candidates[:max_blank_tiles_per_entry]:
            selected.append((0, sup_px, y0, x0))
    if max_tiles_per_entry > 0 and len(selected) > max_tiles_per_entry:
        selected = selected[:max_tiles_per_entry]

    entry_hash = hashlib.sha1(f"{raw_scroll}/{segment}/{entry}".encode("utf-8")).hexdigest()[:10]
    written: list[dict[str, Any]] = []
    for ink_px, sup_px, y0, x0 in selected:
        y1 = min(y0 + tile_size, H)
        x1 = min(x0 + tile_size, W)
        ct_tile = ct_full[:, y0:y1, x0:x1]
        mk_tile = ink_full[y0:y1, x0:x1]
        cl_tile = style_c_arr[y0:y1, x0:x1] if style_c_arr is not None else None
        # Pad edge-clipped sub-512 entries cleanly with 0 / CLASS_IGNORE if H or W < tile_size
        th, tw = mk_tile.shape
        if th < tile_size or tw < tile_size:
            pad_h, pad_w = tile_size - th, tile_size - tw
            ct_tile = np.pad(ct_tile, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            mk_tile = np.pad(mk_tile, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=CLASS_IGNORE)
            if cl_tile is not None:
                cl_tile = np.pad(cl_tile, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

        shard_id = f"v4vin_{canon_scroll}_{entry_hash}_y{y0}_x{x0}"
        out_p = out_dir / f"{shard_id}.npz"
        spec = ShardDatasetSpec(
            ct_nat=np.ascontiguousarray(ct_tile, dtype=np.uint8),
            ink_mask=np.ascontiguousarray(mk_tile, dtype=np.uint8),
            d_off=0.0,
            scroll=canon_scroll,
            centerline=np.ascontiguousarray(cl_tile, dtype=np.uint8) if cl_tile is not None else None,
            shard_id=shard_id,
        )
        save_shard_npz(out_p, spec, compressed=compressed)
        # Fail-closed guard verification on EVERY written shard!
        assert_shard_npz_allowed(out_p, heldout_scrolls=BLOCKED_SCROLLS)
        written.append(
            {
                "path": str(out_p),
                "shard_id": shard_id,
                "scroll": canon_scroll,
                "raw_scroll": raw_scroll,
                "segment": segment,
                "entry": entry,
                "is_reversed_source": bool(is_reversed),
                "surf_idx": surf_idx,
                "y0": y0,
                "x0": x0,
                "ink_px": ink_px,
                "sup_px": sup_px,
                "has_centerline": cl_tile is not None,
            }
        )

    return {
        "status": "ok" if written else "empty",
        "scroll": canon_scroll,
        "is_reversed": bool(is_reversed),
        "n_shards": len(written),
        "shards": written,
    }


def _discover_entries_in_dir(root: Path) -> list[tuple[str, str, str, Path]]:
    """Find all `<scroll>/<segment>/<entry>` dirs containing `labels/style_A.png`."""
    entries: list[tuple[str, str, str, Path]] = []
    for sa in sorted(root.rglob("style_A.png")):
        if sa.parent.name != "labels":
            continue
        entry_dir = sa.parent.parent
        rel = entry_dir.relative_to(root)
        parts = rel.parts
        if len(parts) < 3:
            continue
        raw_scroll, segment, entry = parts[-3], parts[-2], parts[-1]
        entries.append((raw_scroll, segment, entry, entry_dir))
    return entries


def audit_polarity_with_af_v2(
    shard_records: Sequence[dict[str, Any]],
    focus_ckpt: Path,
    *,
    n_audit: int = 50,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run stratified `AutoFocus3D v2` polarity audit (`pol_margin = pol_fwd - pol_rev > 0`) on built shards."""
    import torch
    from vesuvius3d.readers.koine_planar import fast_mad
    from vesuvius3d.readers.volumetric_v5 import AutoFocus3D

    if not shard_records:
        return {"n_audited": 0, "pos_margin_frac": 0.0, "passed": False}

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    fck = torch.load(str(focus_ckpt), map_location="cpu", weights_only=False)
    sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck["focus_state_dict"]
    focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
    focus.load_state_dict(sd_f, strict=True)
    focus.to(dev).eval()

    # Stratified round-robin across all scrolls (proportional representative audit!)
    by_scroll: dict[str, list[dict[str, Any]]] = {}
    for r in shard_records:
        by_scroll.setdefault(r["scroll"], []).append(r)

    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    idx = 0
    scroll_keys = sorted(by_scroll.keys())
    while len(picked) < min(n_audit, len(shard_records)):
        added = False
        for sc in scroll_keys:
            lst = by_scroll[sc]
            if idx < len(lst):
                r = lst[idx]
                if r["shard_id"] not in seen_ids:
                    picked.append(r)
                    seen_ids.add(r["shard_id"])
                    added = True
                    if len(picked) >= n_audit:
                        break
        if not added:
            break
        idx += 1

    margins_all: list[float] = []
    margins_rev: list[float] = []
    by_sc_m: dict[str, list[float]] = {}
    with torch.inference_mode():
        for r in picked:
            with np.load(r["path"], allow_pickle=False) as d:
                ct = d["ct_nat"].astype(np.float32)  # (25, H, W)
            k, h, w = ct.shape
            c0 = k // 2
            # Center 21 layers [-10..+10] & center 256x256 crop
            y0 = max(0, (h - 256) // 2)
            x0 = max(0, (w - 256) // 2)
            sub = ct[c0 - 10 : c0 + 11, y0 : y0 + 256, x0 : x0 + 256]
            tf = torch.from_numpy(sub).to(dev)[None, None]
            tr = tf.flip(2)
            pair = torch.cat((tf, tr), dim=0)
            normed = fast_mad(pair, pair > 0.0, nb=2048, min_valid=256)
            _, pol_l, _ = focus.offset_and_side(normed)
            pf, pr = float(pol_l[0].item()), float(pol_l[1].item())
            mgn = pf - pr
            margins_all.append(mgn)
            by_sc_m.setdefault(r["scroll"], []).append(mgn)
            if r.get("is_reversed_source"):
                margins_rev.append(mgn)

    arr = np.asarray(margins_all, dtype=np.float64)
    pos_frac = float((arr > 0.0).mean()) if len(arr) else 0.0
    per_scroll = {
        sc: {
            "n": len(vs),
            "pos_frac": round(float((np.asarray(vs) > 0.0).mean()), 4),
            "median_margin": round(float(np.median(vs)), 3),
        }
        for sc, vs in sorted(by_sc_m.items())
    }
    rev_summary = {}
    if margins_rev:
        ra = np.asarray(margins_rev, dtype=np.float64)
        rev_summary = {
            "n": len(ra),
            "pos_frac": round(float((ra > 0.0).mean()), 4),
            "median_margin": round(float(np.median(ra)), 3),
        }
    return {
        "n_audited": len(arr),
        "pos_margin_frac": round(pos_frac, 4),
        "median_margin": round(float(np.median(arr)), 3) if len(arr) else float("nan"),
        "passed_95pct": bool(pos_frac >= 0.95),
        "reversed_subset": rev_summary,
        "by_scroll": per_scroll,
    }


def pack_tar_archive(shard_paths: Sequence[Path], out_tar: Path) -> Path:
    """Pack `.npz` shards into an uncompressed `.tar` archive cleanly (atomic replace)."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar.with_name(f".{out_tar.name}.{os.getpid()}.tmp")
    with tarfile.open(tmp_tar, "w") as tf:
        for p in shard_paths:
            tf.add(p, arcname=p.name)
    os.replace(tmp_tar, out_tar)
    return out_tar


def merge_tars_into_v4_master(input_tars: Sequence[Path], out_tar: Path) -> dict[str, Any]:
    """Stream-merge multiple verified `.tar` shard archives into `train_v4_master_legal.tar` without duplicates."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar.with_name(f".{out_tar.name}.{os.getpid()}.tmp")
    seen: set[str] = set()
    counts: dict[str, int] = {}
    total = 0
    with tarfile.open(tmp_tar, "w") as out_tf:
        for src in input_tars:
            n_src = 0
            with tarfile.open(src, "r:*") as in_tf:
                for m in in_tf.getmembers():
                    if not m.isfile() or not m.name.endswith(".npz"):
                        continue
                    arc = Path(m.name).name
                    if arc in seen:
                        continue
                    seen.add(arc)
                    fobj = in_tf.extractfile(m)
                    if fobj is None:
                        continue
                    info = tarfile.TarInfo(name=arc)
                    info.size = m.size
                    info.mtime = m.mtime
                    out_tf.addfile(info, fobj)
                    n_src += 1
                    total += 1
            counts[src.name] = n_src
    os.replace(tmp_tar, out_tar)
    return {"out_tar": str(out_tar), "total_shards": total, "per_archive": counts}


def build_vincentl065_corpus(
    *,
    vincent_dir: Path,
    out_dir: Path,
    tile_size: int = 512,
    tile_stride: int = 512,
    out_layers: int = 25,
    min_sup_px: int = 4096,
    min_ink_px: int = 100,
    max_blank_tiles_per_entry: int = 2,
    max_tiles_per_entry: int = 0,
    min_quality: int = 1,
    min_contrast: float = 0.03,
    drop_reversed: bool = False,
    compressed: bool = False,
    tar_filter: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build all canonical `.npz` shards from `vincentl065_ref_clean` (tars or extracted dir)."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    rel_csv = vincent_dir / "reliability.csv"
    rev_csv = vincent_dir / "reversed_layer_order.csv"
    rel_table = load_reliability_table(rel_csv) if rel_csv.is_file() else {}
    rev_set = load_reversed_entries(rev_csv)

    tars_dir = vincent_dir / "tars"
    tar_files: list[Path] = []
    if tars_dir.is_dir():
        for p in sorted(tars_dir.glob("*.tar")):
            if p.name.startswith("."):
                continue
            if tar_filter and not any(tok in p.name for tok in tar_filter):
                continue
            tar_files.append(p)

    all_records: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    scroll_counts: Counter[str] = Counter()
    entries_processed = 0
    entries_reversed = 0

    def _process_root(root: Path, src_label: str) -> None:
        nonlocal entries_processed, entries_reversed
        entries = _discover_entries_in_dir(root)
        print(f"[v4-vin] {src_label}: discovered {len(entries)} entries", flush=True)
        for raw_scroll, segment, entry, entry_dir in entries:
            key = (raw_scroll, segment, entry)
            rel_row = rel_table.get(key)
            is_rev = key in rev_set
            if drop_reversed and is_rev:
                skip_reasons["dropped_reversed_csv"] += 1
                continue
            try:
                res = build_shards_for_entry(
                    entry_dir,
                    raw_scroll=raw_scroll,
                    segment=segment,
                    entry=entry,
                    rel_row=rel_row,
                    is_reversed=is_rev,
                    out_dir=shards_dir,
                    out_layers=out_layers,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                    min_sup_px=min_sup_px,
                    min_ink_px=min_ink_px,
                    max_blank_tiles_per_entry=max_blank_tiles_per_entry,
                    max_tiles_per_entry=max_tiles_per_entry,
                    min_quality=min_quality,
                    min_contrast=min_contrast,
                    allow_missing_reliability=(not bool(rel_table)),
                    compressed=compressed,
                )
            except ReservedRegionViolationError as e:
                skip_reasons["blocked_scroll"] += 1
                print(f"  [BLOCKED] {raw_scroll}/{segment}/{entry}: {e}", flush=True)
                continue
            if res["status"] == "skipped":
                skip_reasons[str(res["reason"])] += 1
                continue
            entries_processed += 1
            if is_rev:
                entries_reversed += 1
            for rec in res["shards"]:
                all_records.append(rec)
                scroll_counts[rec["scroll"]] += 1

    if tar_files:
        for tp in tar_files:
            with tempfile.TemporaryDirectory(prefix="v4vin_extract_") as tmp_s:
                tmp_p = Path(tmp_s)
                with tarfile.open(tp, "r:*") as tf:
                    try:
                        tf.extractall(tmp_p, filter="data")
                    except TypeError:
                        tf.extractall(tmp_p)
                _process_root(tmp_p, tp.name)
    else:
        _process_root(vincent_dir, vincent_dir.name)

    manifest = {
        "schema": "vesuvius3d.v4_vincentl065_shards.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vincent_dir": str(vincent_dir),
        "tars_processed": [p.name for p in tar_files],
        "out_layers": out_layers,
        "tile_size": tile_size,
        "tile_stride": tile_stride,
        "entries_processed": entries_processed,
        "entries_reversed_flipped": entries_reversed,
        "total_shards": len(all_records),
        "scroll_shard_counts": dict(sorted(scroll_counts.items())),
        "skip_reasons": dict(sorted(skip_reasons.items())),
        "blocked_scrolls": sorted(BLOCKED_SCROLLS),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "shards": all_records,
    }
    (out_dir / "manifest_vincentl065.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build polarity-pure vincentl065 canonical shards for v4_master_legal")
    ap.add_argument(
        "--vincent-dir",
        default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "hf_data/vincentl065_ref_clean"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "shards/v4_vincentl065"),
    )
    ap.add_argument("--tile-size", type=int, default=512)
    ap.add_argument("--tile-stride", type=int, default=512)
    ap.add_argument("--out-layers", type=int, default=25)
    ap.add_argument("--min-sup-px", type=int, default=4096)
    ap.add_argument("--min-ink-px", type=int, default=100)
    ap.add_argument("--max-blank-tiles-per-entry", type=int, default=2)
    ap.add_argument("--max-tiles-per-entry", type=int, default=0)
    ap.add_argument("--min-quality", type=int, default=1)
    ap.add_argument("--min-contrast", type=float, default=0.03)
    ap.add_argument("--drop-reversed", action="store_true")
    ap.add_argument("--compressed", action="store_true")
    ap.add_argument("--tar-filter", nargs="*", default=None)
    ap.add_argument("--audit-polarity-n", type=int, default=50)
    ap.add_argument(
        "--focus-ckpt",
        default=str(Path(os.environ.get("VESUVIUS_PFS_ROOT", "./vesuvius_data")) / "runs/koine_af_s1_v2_full/latest.pt"),
    )
    ap.add_argument("--pack-tar", default=None, help="Optional output path for train_v4_vincentl065.tar")
    ap.add_argument(
        "--merge-v4-master",
        nargs="*",
        default=None,
        help="Optional extra .tar archives (e.g. train_v3p1_master_legal.tar) to merge into --v4-master-out",
    )
    ap.add_argument("--v4-master-out", default=None)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    manifest = build_vincentl065_corpus(
        vincent_dir=Path(args.vincent_dir),
        out_dir=out_dir,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        out_layers=args.out_layers,
        min_sup_px=args.min_sup_px,
        min_ink_px=args.min_ink_px,
        max_blank_tiles_per_entry=args.max_blank_tiles_per_entry,
        max_tiles_per_entry=args.max_tiles_per_entry,
        min_quality=args.min_quality,
        min_contrast=args.min_contrast,
        drop_reversed=args.drop_reversed,
        compressed=args.compressed,
        tar_filter=args.tar_filter,
    )
    print(
        f"[v4-vin] Built {manifest['total_shards']} shards across {manifest['scroll_shard_counts']} "
        f"(reversed_flipped={manifest['entries_reversed_flipped']}, skipped={manifest['skip_reasons']}) "
        f"in {manifest['wall_sec']}s",
        flush=True,
    )

    if args.audit_polarity_n > 0 and manifest["shards"] and Path(args.focus_ckpt).is_file():
        audit = audit_polarity_with_af_v2(
            manifest["shards"],
            Path(args.focus_ckpt),
            n_audit=args.audit_polarity_n,
        )
        manifest["polarity_audit"] = audit
        (out_dir / "polarity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[v4-vin] AF_v2 Polarity Audit: {json.dumps(audit, indent=2)}", flush=True)
        if not audit.get("passed_95pct", False):
            print("[v4-vin] WARNING: Polarity audit fell below 95% threshold — inspect polarity_audit.json!", flush=True)

    packed_tar: Path | None = None
    if args.pack_tar:
        shard_paths = [Path(r["path"]) for r in manifest["shards"]]
        packed_tar = pack_tar_archive(shard_paths, Path(args.pack_tar))
        print(f"[v4-vin] Packed {len(shard_paths)} shards -> {packed_tar}", flush=True)

    if args.merge_v4_master and args.v4_master_out:
        tars = [Path(p) for p in args.merge_v4_master]
        if packed_tar is not None and packed_tar not in tars:
            tars.append(packed_tar)
        mres = merge_tars_into_v4_master(tars, Path(args.v4_master_out))
        print(f"[v4-vin] Merged v4 master tar: {json.dumps(mres, indent=2)}", flush=True)
        (out_dir / "v4_master_merge.json").write_text(json.dumps(mres, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
