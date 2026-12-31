#!/usr/bin/env python3
"""Vesuvius 2027 `v12` Stage-2 Legal GP + PHerc1451 MIT Shard Builder & Verifier.

Builds and verifies the 3 Stage-2 `.tar` archives under `--out-dir` (strictly separate from Stage-1;
ZERO GPU jobs launched; untouched until Stage-1 locks architecture):

  1. `w33_stage2_1451_mit_full.tar`:
     - `PHerc1451` (`GreenTomato5`, MIT, NON-GP, `20250521151225`, `8.640 um`) full 5-region dense shards
       (`T044_c00`, `T046_c01`, `T046_c02`, `T053_c03`, `T053_c04`; `1.19M` ink / `1.72M` bg px).
       Renders tiles covered by local cache locally and exports compact specs for missing blocks to
       stream cleanly from public S3.
  2. `w33_stage2_gp_dense_1447_0358.tar`:
     - Lower-2/3 legal dense GP zones (`has_vouched_blank == True`) across BOTH `2025*` nabu & `20261223*` vctomo
       via HARMOS-v2:
       * `PHerc1447`: `nader_pherc1447_w058` (`ws=-1`), `nader_pherc1447_w060` (`ws=-1`)
       * `PHerc0358`: `tschudi_pherc0358_h87`, `tschudi_pherc0358_h91` (catalogue raw `written_side=+1` overridden
         to empirically verified `inward` `effective_written_side=-1` matching `written_side_detail["measured"]=-1`
         and proven by `nestor_d1` + `AutoFocus3D`), strictly truncated by `prize_3d.png` AND dual-recon
         `ReservedZGuard(margin_z=256)` on BOTH 2025 & 2026.
         Honest masks: `CLASS_SHEET_BG=2` ONLY where genuinely vouched; `CLASS_IGNORE=0` everywhere else!
  3. `w33_stage2_gp_inkonly_5scrolls.tar`:
     - Lower-2/3 legal INK-ONLY GP zones (`has_vouched_blank == False`, 5 GP scrolls!) strictly with `CLASS_INK=1`
       and `CLASS_IGNORE=0` on all unlabeled papyrus (**ZERO fabricated `CLASS_SHEET_BG`!**):
       * `PHerc1447`: `forrest_pherc1447_unwrap` (4 canvases, 2025 + 2026)
       * `PHerc0211`: `pherc0211_aranke` (1 canvas, 2025 + 2026)
       * `PHerc1218`: `pherc1218_aranke` (1 canvas, 2025 + 2026)
       * `PHerc1545`: `pherc1545_garden_variety` (1 canvas, 2025 only — no 2026 vctomo exists)
       * `PHerc0358`: `pherc0358_siteB_X5c` (1 canvas, 2025 + 2026, strictly truncated below `z_res - 256` on BOTH!)

Hard Fail-Closed Compliance Firewalls:
  - Strict Stage-2 whitelist: rejects ALL banned/unverified zones (`chen_*_hand`, `wsmv3`, `koenders`,
    `pherc0257_aranke`, `vesuvius_hard_negatives`, `reserved_model != "no"`, `author_caution == True`).
  - Dual-recon `ReservedZGuard(margin_z=256)` enforced on EVERY SINGLE SHARD (both own recon AND paired recon!).
  - Polarity Contract: orients `verso -> recto` strictly by `effective_written_side * normals_zyx` with
    fail-closed validation across catalogue `written_side_detail["measured"]`, whitelist `polarity_mode`, and
    emitted meta (`H87/H91` raw `+1` -> empirically verified `inward` `-1` with explicit `polarity_override_reason`),
    then empirically proves `nestor_d1_auc_fwd > rev` & `autofocus_pol_margin_median > 0` on EVERY archive AND
    individually on `H87/H91`!
  - Emits `v12_stage2_disclosure.csv` + `build_report.json` with `violations == 0` proof and
    `DualChannelSlabShardDataset` loader smoke PASS on all 3 archives.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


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
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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

from vesuvius3d.data.harmos_align import sheet_normals_xyz
from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    TrainingRegionLogger,
    assert_crop_allowed,
    is_eligible_scroll,
    normalize_scroll_id,
)

CLASS_IGNORE: int = 0
CLASS_INK: int = 1
CLASS_SHEET_BG: int = 2
CLASS_AIR_CRACK: int = 3

DEFAULT_MARGIN_Z: int = 256
DEFAULT_TILE_SIZE: int = 256
DEFAULT_SLAB_K: int = 25

EMPIRICAL_INWARD_OVERRIDE_ZONES = frozenset({
    "tschudi_pherc0358_h87",
    "tschudi_pherc0358_h91",
})
EMPIRICAL_INWARD_OVERRIDE_REASON: str = (
    "empirical_nestor_d1_and_autofocus3d_verified_inward_matches_measured_minus1"
)

STAGE2_TARS: Tuple[str, ...] = (
    "w33_stage2_1451_mit_full.tar",
    "w33_stage2_gp_dense_1447_0358.tar",
    "w33_stage2_gp_inkonly_5scrolls.tar",
)

# Strict Stage-2 Quarantined Whitelist: (scroll, volume_id, source_zone) -> spec
V12_STAGE2_WHITELIST: Dict[Tuple[str, str, str], Dict[str, Any]] = {
    # --- Archive 1: PHerc1451 MIT Full (5 regions, NON-GP, 2025 nabu) ---
    **{
        ("PHerc1451", "20250521151225", f"greentomato5_{reg}"): {
            "tar_name": "w33_stage2_1451_mit_full.tar",
            "licence_spdx": "MIT",
            "voxel_um": 8.640,
            "recon_type": "nabu",
            "label_mode": "dense",
            "polarity_mode": "inward",
            "paired_volume_id": None,
            "allow_strict_truncation": False,
        }
        for reg in (
            "PHerc1451_T044_c00",
            "PHerc1451_T046_c01",
            "PHerc1451_T046_c02",
            "PHerc1451_T053_c03",
            "PHerc1451_T053_c04",
        )
    },
    # --- Archive 2: GP Dense (PHerc1447 w058/w060 + PHerc0358 H87/H91, dual-recon 2025 + 2026) ---
    ("PHerc1447", "20250521151220", "nader_pherc1447_w058"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "nabu",
        "label_mode": "dense",
        "polarity_mode": "inward",
        "paired_volume_id": "20261223155235",
        "allow_strict_truncation": False,
    },
    ("PHerc1447", "20261223155235", "nader_pherc1447_w058"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "vctomo",
        "label_mode": "dense",
        "polarity_mode": "inward",
        "paired_volume_id": "20250521151220",
        "allow_strict_truncation": False,
    },
    ("PHerc1447", "20250521151220", "nader_pherc1447_w060"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "nabu",
        "label_mode": "dense",
        "polarity_mode": "inward",
        "paired_volume_id": "20261223155235",
        "allow_strict_truncation": False,
    },
    ("PHerc1447", "20261223155235", "nader_pherc1447_w060"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "vctomo",
        "label_mode": "dense",
        "polarity_mode": "inward",
        "paired_volume_id": "20250521151220",
        "allow_strict_truncation": False,
    },
    ("PHerc0358", "20250821151737", "tschudi_pherc0358_h87"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "nabu",
        "label_mode": "dense",
        "polarity_mode": "inward",  # Empirically verified: inward (-1) = 0.805 nestor_d1 / +5.66 AF vs 0.337 / -5.66 outward!
        "paired_volume_id": "20261223203033",
        "allow_strict_truncation": True,
    },
    ("PHerc0358", "20261223203033", "tschudi_pherc0358_h87"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "vctomo",
        "label_mode": "dense",
        "polarity_mode": "inward",
        "paired_volume_id": "20250821151737",
        "allow_strict_truncation": True,
    },
    ("PHerc0358", "20250821151737", "tschudi_pherc0358_h91"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "nabu",
        "label_mode": "dense",
        "polarity_mode": "inward",  # Empirically verified: inward (-1) = 0.937 nestor_d1 / +2.64 AF vs 0.274 / -2.64 outward!
        "paired_volume_id": "20261223203033",
        "allow_strict_truncation": True,
    },
    ("PHerc0358", "20261223203033", "tschudi_pherc0358_h91"): {
        "tar_name": "w33_stage2_gp_dense_1447_0358.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "vctomo",
        "label_mode": "dense",
        "polarity_mode": "inward",
        "paired_volume_id": "20250821151737",
        "allow_strict_truncation": True,
    },
    # --- Archive 3: GP Ink-Only 5 Scrolls (ZERO fabricated bg: strictly CLASS_INK=1 & CLASS_IGNORE=0!) ---
    ("PHerc1447", "20250521151220", "forrest_pherc1447_unwrap"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "nabu",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20261223155235",
        "allow_strict_truncation": False,
    },
    ("PHerc1447", "20261223155235", "forrest_pherc1447_unwrap"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "vctomo",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20250521151220",
        "allow_strict_truncation": False,
    },
    ("PHerc0211", "20250821151803", "pherc0211_aranke"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "nabu",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20261223201402",
        "allow_strict_truncation": False,
    },
    ("PHerc0211", "20261223201402", "pherc0211_aranke"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "vctomo",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20250821151803",
        "allow_strict_truncation": False,
    },
    ("PHerc1218", "20250521120456", "pherc1218_aranke"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "nabu",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20261223210333",
        "allow_strict_truncation": False,
    },
    ("PHerc1218", "20261223210333", "pherc1218_aranke"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 8.640,
        "recon_type": "vctomo",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20250521120456",
        "allow_strict_truncation": False,
    },
    ("PHerc1545", "20250821151648", "pherc1545_garden_variety"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "MIT",
        "voxel_um": 9.362,
        "recon_type": "nabu",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": None,
        "allow_strict_truncation": False,
    },
    ("PHerc0358", "20250821151737", "pherc0358_siteB_X5c"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "nabu",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20261223203033",
        "allow_strict_truncation": True,
    },
    ("PHerc0358", "20261223203033", "pherc0358_siteB_X5c"): {
        "tar_name": "w33_stage2_gp_inkonly_5scrolls.tar",
        "licence_spdx": "CC-BY-NC-4.0",
        "voxel_um": 9.362,
        "recon_type": "vctomo",
        "label_mode": "ink_only",
        "polarity_mode": "inward",
        "paired_volume_id": "20250821151737",
        "allow_strict_truncation": True,
    },
}

V12_STAGE2_BANNED_ZONES = frozenset({
    "pherc0846b_wsmv3_hand",
    "pherc0846b_koenders",
    "pherc0257_aranke",
    "vesuvius_hard_negatives",
    "team_2um_map_pherc0841",
    "chen_pherc0139_hand",
    "chen_pherc0009b_hand",
    "chen_pherc0500p2_hand",
    "chen_pherc0814_hand",
    "chen_pherc1447_hand",
    "chen_pherc0358_hand",
    "tschudi_pherc1545_h127",
    "tschudi_pherc1545_h91",
    "nader_pherc1447_w062",
})

V12_STAGE2_BANNED_SCROLLS = frozenset({
    "PHerc0257",
    "PHerc0306B",
    "PHerc0800",
    "PHerc0826",
    "PHerc0125",
    "PHerc0191",
    "PHerc0268",
    "PHerc0813",
    "PHerc1203",
})

DREAMSKID_STAGE2_ZONES: Tuple[Tuple[str, bool, str], ...] = (
    # (zone_id, allow_strict_truncation, expected_polarity_mode)
    ("nader_pherc1447_w058", False, "inward"),
    ("nader_pherc1447_w060", False, "inward"),
    ("tschudi_pherc0358_h87", True, "inward"),
    ("tschudi_pherc0358_h91", True, "inward"),
    ("forrest_pherc1447_unwrap", False, "inward"),
    ("pherc0211_aranke", False, "inward"),
    ("pherc1218_aranke", False, "inward"),
    ("pherc1545_garden_variety", False, "inward"),
    ("pherc0358_siteB_X5c", True, "inward"),
)

DISCLOSURE_COLUMNS: Tuple[str, ...] = (
    "shard_id",
    "tar_archive",
    "scroll",
    "volume_id",
    "zone",
    "licence",
    "level",
    "z0",
    "z1",
    "y0",
    "y1",
    "x0",
    "x1",
    "margin_z",
    "is_eligible_scroll",
    "z_reserved_start_level0",
    "margin_below_reserved_level0",
    "min_margin_below_reserved_level0",
    "recon_type",
    "voxel_um",
    "label_mode",
    "polarity_mode",
    "written_side_raw",
    "ink_px",
    "bg_px",
    "air_crack_px",
    "ignore_px",
    "med_inward_dot",
    "sha256",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_v12_stage2_allowed(
    *,
    scroll: str,
    volume_id: str,
    zone: str,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    paired_volume_id: Optional[str] = None,
    paired_bbox_zyx: Optional[Sequence[int]] = None,
    expected_tar: Optional[str] = None,
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fail-closed Stage-2 compliance firewall with mandatory dual-recon ReservedZGuard(margin_z=256)."""
    sc = normalize_scroll_id(scroll, config_path=config_path, strict=True)
    vid = str(volume_id or "").strip()
    zn = str(zone or "").strip()

    if sc in V12_STAGE2_BANNED_SCROLLS:
        raise ReservedRegionViolationError(
            f"V12 STAGE-2 FIREWALL BLOCKED: scroll {sc!r} is strictly banned in Stage-2!"
        )
    if zn in V12_STAGE2_BANNED_ZONES or ("chen_" in zn.lower() and is_eligible_scroll(sc, config_path=config_path)):
        raise ReservedRegionViolationError(
            f"V12 STAGE-2 FIREWALL BLOCKED: banned/unverified zone {zn!r} on {sc!r}!"
        )
    key = (sc, vid, zn)
    if key not in V12_STAGE2_WHITELIST:
        raise ReservedRegionViolationError(
            f"V12 STAGE-2 FIREWALL BLOCKED: ({sc!r}, {vid!r}, {zn!r}) not in strict Stage-2 whitelist!"
        )
    spec = V12_STAGE2_WHITELIST[key]
    if expected_tar is not None and spec["tar_name"] != expected_tar:
        raise ReservedRegionViolationError(
            f"V12 STAGE-2 FIREWALL BLOCKED: {key} belongs to {spec['tar_name']!r}, not {expected_tar!r}!"
        )

    guard_info = assert_crop_allowed(
        scroll=sc,
        volume_id=vid,
        z0=int(z0),
        z1=int(z1),
        y0=int(y0),
        y1=int(y1),
        x0=int(x0),
        x1=int(x1),
        margin_z=int(margin_z),
        level=0,
        config_path=config_path,
    )

    paired_guard_info: Optional[Dict[str, Any]] = None
    expected_paired = spec.get("paired_volume_id")
    if expected_paired is not None:
        if paired_bbox_zyx is None:
            raise ReservedRegionViolationError(
                f"V12 STAGE-2 DUAL-RECON FIREWALL: {key} requires paired_bbox_zyx for paired recon {expected_paired!r}!"
            )
        pvid = str(paired_volume_id or expected_paired).strip()
        if pvid != expected_paired:
            raise ReservedRegionViolationError(
                f"V12 STAGE-2 DUAL-RECON FIREWALL: paired_volume_id={pvid!r} != expected {expected_paired!r} for {key}"
            )
        pbb = [int(v) for v in paired_bbox_zyx]
        if len(pbb) != 6:
            raise ReservedRegionViolationError(f"Malformed paired_bbox_zyx={pbb} for {key}")
        paired_guard_info = assert_crop_allowed(
            scroll=sc,
            volume_id=pvid,
            z0=pbb[0],
            z1=pbb[1],
            y0=pbb[2],
            y1=pbb[3],
            x0=pbb[4],
            x1=pbb[5],
            margin_z=int(margin_z),
            level=0,
            config_path=config_path,
        )

    m_own = guard_info.get("margin_below_reserved_level0")
    m_pair = paired_guard_info.get("margin_below_reserved_level0") if paired_guard_info else None
    margins = [m for m in (m_own, m_pair) if m is not None]
    min_margin = min(margins) if margins else None

    return {
        **spec,
        "scroll": sc,
        "volume_id": vid,
        "zone": zn,
        "guard_info": guard_info,
        "paired_guard_info": paired_guard_info,
        "min_margin_below_reserved_level0": min_margin,
    }


def verify_stage2_dreamskid_catalogue_zone(
    catalogue: Mapping[str, Any],
    zone_id: str,
    *,
    allow_strict_truncation: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Fail-closed catalogue verifier supporting strictly truncated PHerc0358 zones alongside full-pass GP zones."""
    zones_by_id = {str(z["id"]): z for z in catalogue.get("zones", []) if isinstance(z, dict) and z.get("id")}
    if zone_id not in zones_by_id:
        raise ReservedRegionViolationError(f"FAIL-CLOSED: zone {zone_id!r} absent from catalogue.json")
    zinfo = zones_by_id[zone_id]
    res_model = str(zinfo.get("reserved_model") or "").strip().lower()
    if res_model != "no":
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: zone {zone_id!r} has reserved_model={zinfo.get('reserved_model')!r} != 'no'"
        )
    if zinfo.get("author_caution"):
        raise ReservedRegionViolationError(f"FAIL-CLOSED: zone {zone_id!r} has author_caution=True")
    lic = str(zinfo.get("licence_spdx") or "").strip()
    if lic not in ("MIT", "CC-BY-NC-4.0"):
        raise ReservedRegionViolationError(
            f"FAIL-CLOSED: zone {zone_id!r} has disallowed licence_spdx={lic!r}"
        )

    flist = sorted(
        [
            f
            for f in catalogue.get("files", [])
            if isinstance(f, dict) and (f.get("zone") or str(f.get("path", "")).split("/")[3]) == zone_id
        ],
        key=lambda x: str(x["path"]),
    )
    if not flist:
        raise ReservedRegionViolationError(f"FAIL-CLOSED: zone {zone_id!r} has zero files in catalogue.json")

    for fe in flist:
        rows = int(fe.get("rows") or 0)
        p3 = int(fe.get("prize_3d_rows") or 0)
        if rows <= 0 or p3 <= 0:
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: {fe.get('path')} has rows={rows}, prize_3d_rows={p3}"
            )
        if (not allow_strict_truncation) and p3 != rows:
            raise ReservedRegionViolationError(
                f"FAIL-CLOSED: {fe.get('path')} has prize_3d_rows={p3} != rows={rows} (truncation not enabled)"
            )
    return zinfo, flist


def _require_written_side_int(value: Any, field_name: str, context: str) -> int:
    """Fail-closed validator ensuring a written_side value is strictly integer -1 or +1 (rejects bool/None/0)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"FAIL-CLOSED: {field_name} must be integer -1 or +1 on {context}, got {value!r}")
    iv = int(value)
    if iv not in (-1, 1):
        raise ValueError(f"FAIL-CLOSED: invalid {field_name}={iv} on {context} (must be -1 or +1)")
    return iv


def resolve_stage2_written_side(
    zone_id: str,
    file_entry: Mapping[str, Any],
    polarity_mode: str,
    *,
    scroll: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed resolver uniting catalogue `written_side`, `written_side_detail['measured']`, and whitelist polarity."""
    pol = str(polarity_mode or "").strip()
    if pol not in ("inward", "outward"):
        raise ValueError(f"FAIL-CLOSED: invalid polarity_mode={polarity_mode!r} for zone {zone_id!r}")

    wl_matches = [
        spec
        for (wl_sc, _wl_vid, wl_zn), spec in V12_STAGE2_WHITELIST.items()
        if wl_zn == zone_id and (scroll is None or wl_sc == scroll)
    ]
    if not wl_matches:
        raise ValueError(f"FAIL-CLOSED: zone {zone_id!r} (scroll={scroll!r}) absent from V12_STAGE2_WHITELIST")
    wl_pols = {str(sp["polarity_mode"]) for sp in wl_matches}
    if wl_pols != {pol}:
        raise ValueError(
            f"FAIL-CLOSED: polarity_mode mismatch for {zone_id!r}: requested={pol!r} vs whitelist={sorted(wl_pols)}"
        )
    for ds_zn, _allow_t, ds_pol in DREAMSKID_STAGE2_ZONES:
        if ds_zn == zone_id and ds_pol != pol:
            raise ValueError(
                f"FAIL-CLOSED: polarity_mode mismatch for {zone_id!r}: requested={pol!r} vs DREAMSKID_STAGE2_ZONES={ds_pol!r}"
            )

    ctx = f"{zone_id}/{file_entry.get('path') or file_entry.get('canvas') or '<entry>'}"
    raw_ws = _require_written_side_int(file_entry.get("written_side"), "written_side", ctx)

    ws_detail = file_entry.get("written_side_detail")
    if not isinstance(ws_detail, Mapping) or "measured" not in ws_detail:
        raise ValueError(
            f"FAIL-CLOSED: missing written_side_detail['measured'] on {ctx}; cannot verify polarity safely"
        )
    measured_ws = _require_written_side_int(ws_detail.get("measured"), "written_side_detail.measured", ctx)

    if zone_id in EMPIRICAL_INWARD_OVERRIDE_ZONES:
        if pol != "inward":
            raise ValueError(
                f"FAIL-CLOSED: {zone_id!r} must use empirically verified polarity_mode='inward', got {pol!r}"
            )
        if measured_ws != -1:
            raise ValueError(
                f"FAIL-CLOSED: {zone_id!r} requires measured_written_side==-1 to confirm inward override, got {measured_ws!r}"
            )
        eff_ws = -1
        override_reason: Optional[str] = (
            EMPIRICAL_INWARD_OVERRIDE_REASON if eff_ws != raw_ws else None
        )
    else:
        if measured_ws != raw_ws:
            raise ValueError(
                f"FAIL-CLOSED: unreviewed written_side disagreement on {ctx}: raw={raw_ws} vs measured={measured_ws}"
            )
        eff_ws = raw_ws
        override_reason = None

    if zone_id in EMPIRICAL_INWARD_OVERRIDE_ZONES and eff_ws != -1:
        raise ValueError(f"FAIL-CLOSED: {zone_id!r} effective_written_side must be -1, got {eff_ws}")

    return {
        "written_side": eff_ws,
        "effective_written_side": eff_ws,
        "dreamskid_raw_written_side": raw_ws,
        "measured_written_side": measured_ws,
        "polarity_mode": pol,
        "polarity_override_reason": override_reason,
    }


def validate_stage2_zone_meta_consistency(zone_meta: Mapping[str, Any]) -> None:
    """Fail-closed consistency check across a Stage-2 `v12_stage2_meta.json` zone record and whitelist."""
    zid = str(zone_meta.get("zone") or "").strip()
    sc = str(zone_meta.get("scroll") or "").strip()
    pol = str(zone_meta.get("polarity_mode") or "").strip()
    wl_matches = [
        spec
        for (wl_sc, _wl_vid, wl_zn), spec in V12_STAGE2_WHITELIST.items()
        if wl_zn == zid and wl_sc == sc
    ]
    if not wl_matches:
        raise ValueError(f"FAIL-CLOSED: meta zone ({sc!r}, {zid!r}) absent from V12_STAGE2_WHITELIST")
    wl_pols = {str(sp["polarity_mode"]) for sp in wl_matches}
    if wl_pols != {pol}:
        raise ValueError(f"FAIL-CLOSED: meta zone {zid!r} polarity_mode={pol!r} != whitelist={sorted(wl_pols)}")

    files = zone_meta.get("files") or []
    if not files:
        raise ValueError(f"FAIL-CLOSED: meta zone {zid!r} has no file entries")
    for fe in files:
        ctx = f"{zid}/{fe.get('canvas') or fe.get('parquet_rel_path') or '<file>'}"
        eff_ws = _require_written_side_int(fe.get("effective_written_side"), "effective_written_side", ctx)
        ws_val = _require_written_side_int(fe.get("written_side"), "written_side", ctx)
        raw_ws = _require_written_side_int(fe.get("dreamskid_raw_written_side"), "dreamskid_raw_written_side", ctx)
        meas_ws = _require_written_side_int(fe.get("measured_written_side"), "measured_written_side", ctx)
        if ws_val != eff_ws:
            raise ValueError(f"FAIL-CLOSED: {ctx} written_side={ws_val} != effective_written_side={eff_ws}")
        reason = fe.get("polarity_override_reason")
        if eff_ws != raw_ws and not reason:
            raise ValueError(f"FAIL-CLOSED: {ctx} overrides raw_ws={raw_ws} -> eff_ws={eff_ws} without polarity_override_reason")
        if zid in EMPIRICAL_INWARD_OVERRIDE_ZONES:
            if pol != "inward" or eff_ws != -1 or meas_ws != -1:
                raise ValueError(
                    f"FAIL-CLOSED: {ctx} violated H87/H91 inward contract: pol={pol!r}, eff_ws={eff_ws}, measured={meas_ws}"
                )
            if raw_ws == 1 and reason != EMPIRICAL_INWARD_OVERRIDE_REASON:
                raise ValueError(
                    f"FAIL-CLOSED: {ctx} unexpected H87/H91 polarity_override_reason={reason!r}"
                )


def load_umbilicus_cp(path: Path) -> List[List[float]]:
    u = json.loads(path.read_text(encoding="utf-8"))
    return sorted([float(c["z"]), float(c["x"]), float(c["y"])] for c in u["control_points"])


def compute_centerline_u8(ink_bool: np.ndarray) -> np.ndarray:
    b = np.asarray(ink_bool, dtype=bool)
    if not b.any():
        return np.zeros(b.shape, dtype=np.uint8)
    dist = ndimage.distance_transform_edt(b)
    loc_max = dist == ndimage.maximum_filter(dist, size=3)
    spine = b & loc_max & (dist >= 1.0)
    if not spine.any():
        spine = b
    return (ndimage.binary_dilation(spine, iterations=1) & b).astype(np.uint8)


class LocalBlockCache:
    """Bounded LRU reader over local `128^3` `b_{z}_{y}_{x}.npz` CT blocks (100% block coverage required)."""

    def __init__(self, blocks_dirs: Sequence[Path], max_blocks: int = 1024) -> None:
        self.max_blocks = int(max_blocks)
        self._index: Dict[Tuple[int, int, int], Path] = {}
        for bd in blocks_dirs:
            p = Path(bd)
            if not p.is_dir():
                continue
            for fn in os.listdir(p):
                if fn.startswith("b_") and fn.endswith(".npz") and not fn.startswith("._"):
                    parts = fn[:-4].split("_")
                    if len(parts) == 4:
                        try:
                            key = (int(parts[1]), int(parts[2]), int(parts[3]))
                            self._index.setdefault(key, p / fn)
                        except ValueError:
                            continue
        self._cache: OrderedDict[Tuple[int, int, int], np.ndarray] = OrderedDict()

    def get_block(self, key: Tuple[int, int, int]) -> Optional[np.ndarray]:
        arr = self._cache.get(key)
        if arr is not None:
            self._cache.move_to_end(key)
            return arr
        path = self._index.get(key)
        if path is None:
            return None
        with np.load(path, allow_pickle=False) as d:
            arr = np.asarray(d["block" if "block" in d.files else d.files[0]], dtype=np.uint8)
        self._cache[key] = arr
        while len(self._cache) > self.max_blocks:
            self._cache.popitem(last=False)
        return arr

    def sample_slab(
        self,
        pts_zyx: np.ndarray,
        nrm_zyx: np.ndarray,
        valid_mask: np.ndarray,
        slab_k: int = DEFAULT_SLAB_K,
    ) -> Optional[np.ndarray]:
        """Sample `(slab_k, H, W)` uint8 slab ONLY if 100% of needed `128^3` blocks exist locally."""
        half = slab_k // 2
        offs = np.arange(-half, -half + slab_k, dtype=np.float32)
        coords = pts_zyx[None, ...] + offs[:, None, None, None] * nrm_zyx[None, ...]
        v_mask = valid_mask[None, ...] & np.isfinite(coords).all(axis=-1)
        if not v_mask.any():
            return None
        pv = coords[v_mask]
        z0, z1 = int(math.floor(float(pv[:, 0].min()))), int(math.ceil(float(pv[:, 0].max()))) + 2
        y0, y1 = int(math.floor(float(pv[:, 1].min()))), int(math.ceil(float(pv[:, 1].max()))) + 2
        x0, x1 = int(math.floor(float(pv[:, 2].min()))), int(math.ceil(float(pv[:, 2].max()))) + 2
        if z0 < 0 or y0 < 0 or x0 < 0 or (z1 - z0) * (y1 - y0) * (x1 - x0) > 96 * 1024 * 1024:
            return None

        k_probe = sorted(set([0, half // 2, half, (half + slab_k - 1) // 2, slab_k - 1]))
        p_probe = coords[k_probe][v_mask[k_probe]]
        fl = np.floor(p_probe).astype(np.int32)
        b_lo = fl // 128
        b_hi = (fl + 1) // 128
        needed = set()
        for dz in (0, 1):
            bz = b_lo[:, 0] if dz == 0 else b_hi[:, 0]
            for dy in (0, 1):
                by = b_lo[:, 1] if dy == 0 else b_hi[:, 1]
                for dx in (0, 1):
                    bx = b_lo[:, 2] if dx == 0 else b_hi[:, 2]
                    packed = (bz.astype(np.int64) << 32) | (by.astype(np.int64) << 16) | bx.astype(np.int64)
                    for code in np.unique(packed).tolist():
                        needed.add((((code >> 32) & 0xFFFF) * 128, ((code >> 16) & 0xFFFF) * 128, (code & 0xFFFF) * 128))
        if any(k not in self._index for k in needed):
            return None

        sub = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.float32)
        for cz, cy, cx in needed:
            blk = self.get_block((cz, cy, cx))
            if blk is None:
                return None
            oz0, oz1 = max(cz, z0), min(cz + 128, z1)
            oy0, oy1 = max(cy, y0), min(cy + 128, y1)
            ox0, ox1 = max(cx, x0), min(cx + 128, x1)
            if oz1 > oz0 and oy1 > oy0 and ox1 > ox0:
                sub[oz0 - z0 : oz1 - z0, oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0] = blk[
                    oz0 - cz : oz1 - cz, oy0 - cy : oy1 - cy, ox0 - cx : ox1 - cx
                ]
        rel = np.stack([pv[:, 0] - z0, pv[:, 1] - y0, pv[:, 2] - x0], axis=0)
        vals = ndimage.map_coordinates(sub, rel, order=1, mode="nearest")
        out = np.zeros((slab_k, pts_zyx.shape[0], pts_zyx.shape[1]), dtype=np.uint8)
        out[v_mask] = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
        return out


# ---------------------------------------------------------------------------
# Subcommand 1: `prepare-meta` (LPAI -> verifies 9 GP parquets + plans full PHerc1451 MIT specs)
# ---------------------------------------------------------------------------


def prepare_stage2_meta(
    *,
    w23_dreamskid: Path,
    eval_crops_dir: Path,
    pherc1451_dir: Path,
    out_dir: Path,
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify every Stage-2 Dreamskid parquet (sha256 + dual-recon ReservedZGuard) and build PHerc1451 specs."""
    import pyarrow.parquet as pq
    from vesuvius3d.data.harmos_align import HarmosAlignV2

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cat29_path = w23_dreamskid / "catalogue_20261229.json"
    cat29 = json.loads(cat29_path.read_text(encoding="utf-8"))

    harmos_dir = eval_crops_dir / "harmos"
    harmos_by_scroll: Dict[str, HarmosAlignV2] = {
        sc: HarmosAlignV2.from_json_file(harmos_dir / f"{sc}_transform.json")
        for sc in ("PHerc1447", "PHerc0358", "PHerc0211", "PHerc1218")
    }
    vol25_by_scroll = {
        "PHerc1447": "20250521151220",
        "PHerc0358": "20250821151737",
        "PHerc0211": "20250821151803",
        "PHerc1218": "20250521120456",
        "PHerc1545": "20250821151648",
    }
    vol26_by_scroll = {
        "PHerc1447": "20261223155235",
        "PHerc0358": "20261223203033",
        "PHerc0211": "20261223201402",
        "PHerc1218": "20261223210333",
    }

    zones_meta: Dict[str, Any] = {}
    for zid, allow_trunc, pol_mode in DREAMSKID_STAGE2_ZONES:
        zinfo, flist = verify_stage2_dreamskid_catalogue_zone(
            cat29, zid, allow_strict_truncation=allow_trunc
        )
        sc = normalize_scroll_id(zinfo["scroll"], config_path=config_path, strict=True)
        lic = str(zinfo["licence_spdx"])
        files_meta: List[Dict[str, Any]] = []
        for fe in flist:
            rel_path = str(fe["path"])
            full_p = w23_dreamskid / rel_path
            if not full_p.is_file():
                raise FileNotFoundError(f"Missing verified Stage-2 parquet: {full_p}")
            disk_sha = sha256_file(full_p)
            if disk_sha != fe["sha256"]:
                raise ValueError(f"SHA256 mismatch on {rel_path}: disk={disk_sha} want={fe['sha256']}")

            tbl = pq.read_table(full_p, columns=["points_zyx", "normals_zyx", "label", "prize_3d"])
            d = tbl.to_pydict()
            p3_flags = [bool(x) for x in d["prize_3d"]]
            n_p3 = sum(p3_flags)
            if n_p3 != int(fe["prize_3d_rows"]):
                raise ValueError(f"prize_3d row count mismatch on {rel_path}: {n_p3} != {fe['prize_3d_rows']}")
            if (not allow_trunc) and n_p3 != len(tbl):
                raise ReservedRegionViolationError(f"FAIL-CLOSED: non-prize_3d row in {rel_path}")

            # Verify EVERY prize_3d==True point in parquet against dual-recon ReservedZGuard(margin_z=256)!
            kept_pts_all: List[np.ndarray] = []
            ref_pts, ref_nrms = [], []
            kept_indices = [i for i, ok in enumerate(p3_flags) if ok]
            step = max(1, len(kept_indices) // 48)
            sample_set = set(kept_indices[::step][:48])

            for idx in kept_indices:
                pl, nl = d["points_zyx"][idx], d["normals_zyx"][idx]
                if not pl or not nl or len(pl) != len(nl):
                    continue
                pa = np.asarray(pl, dtype=np.float64)
                na = np.asarray(nl, dtype=np.float64)
                fin = np.isfinite(pa).all(axis=1) & np.isfinite(na).all(axis=1)
                if not fin.any():
                    continue
                kept_pts_all.append(pa[fin])
                if idx in sample_set and len(ref_pts) < 48:
                    mid = len(pa) // 2
                    p0, n0 = pa[mid], na[mid]
                    if np.isfinite(p0).all() and np.isfinite(n0).all() and np.linalg.norm(n0) > 0.5:
                        ref_pts.append([round(float(v), 2) for v in p0])
                        ref_nrms.append([round(float(v), 5) for v in (n0 / np.linalg.norm(n0))])

            pts_cat = np.concatenate(kept_pts_all, axis=0)
            z0_25 = max(0, int(math.floor(float(pts_cat[:, 0].min()))))
            z1_25 = int(math.ceil(float(pts_cat[:, 0].max()))) + 1
            rec25 = assert_crop_allowed(
                scroll=sc, volume_id=vol25_by_scroll[sc], z0=z0_25, z1=z1_25, margin_z=margin_z, config_path=config_path
            )
            clr25 = rec25["margin_below_reserved_level0"]
            clr26 = None
            if sc in harmos_by_scroll:
                pts_26_xyz = harmos_by_scroll[sc].old_xyz_to_new_xyz(pts_cat[:, ::-1])
                z0_26 = max(0, int(math.floor(float(pts_26_xyz[:, 2].min()))))
                z1_26 = int(math.ceil(float(pts_26_xyz[:, 2].max()))) + 1
                rec26 = assert_crop_allowed(
                    scroll=sc, volume_id=vol26_by_scroll[sc], z0=z0_26, z1=z1_26, margin_z=margin_z, config_path=config_path
                )
                clr26 = rec26["margin_below_reserved_level0"]

            ws_info = resolve_stage2_written_side(zid, fe, pol_mode, scroll=sc)
            fentry: Dict[str, Any] = {
                "canvas": Path(rel_path).stem,
                "parquet_rel_path": rel_path,
                "parquet_sha256": disk_sha,
                "rows": int(fe["rows"]),
                "prize_3d_rows": int(n_p3),
                "written_side": ws_info["effective_written_side"],
                "effective_written_side": ws_info["effective_written_side"],
                "dreamskid_raw_written_side": ws_info["dreamskid_raw_written_side"],
                "measured_written_side": ws_info["measured_written_side"],
                "polarity_override_reason": ws_info["polarity_override_reason"],
                "vouched_blank_px": int(fe.get("vouched_blank_px") or 0),
                "has_vouched_blank": bool(fe.get("has_vouched_blank")),
                "parquet_z_clearance_25": clr25,
                "parquet_z_clearance_26": clr26,
                "ref_pts_zyx": ref_pts,
                "ref_nrms_zyx": ref_nrms,
            }
            files_meta.append(fentry)

        zones_meta[zid] = {
            "zone": zid,
            "scroll": sc,
            "licence_spdx": lic,
            "reserved_model": str(zinfo.get("reserved_model")),
            "allow_strict_truncation": bool(allow_trunc),
            "polarity_mode": pol_mode,
            "n_files": len(files_meta),
            "files": files_meta,
        }
        validate_stage2_zone_meta_consistency(zones_meta[zid])
        print(
            f"  [meta-s2] verified {zid:28s} ({sc}, {lic}, {len(files_meta)}f, pol={pol_mode}, "
            f"clr25={min(f['parquet_z_clearance_25'] for f in files_meta)}, "
            f"clr26={min(f['parquet_z_clearance_26'] for f in files_meta) if files_meta[0]['parquet_z_clearance_26'] is not None else None})",
            flush=True,
        )

    # Umbilicus control points for all 6 Stage-2 scrolls
    umb_dir = eval_crops_dir / "umbilicus"
    umbilicus = {
        sc: load_umbilicus_cp(umb_dir / f"umb_{sc}.json")
        for sc in ("PHerc1451", "PHerc1447", "PHerc0358", "PHerc0211", "PHerc1218", "PHerc1545")
    }

    # --- Prepare full PHerc1451 MIT 5-region tile specs (render local cache hits + export missing to public S3) ---
    specs_1451_dir = out_dir / "_specs_1451_mit"
    specs_1451_dir.mkdir(parents=True, exist_ok=True)
    staging_1451_dir = out_dir / "_staging" / "w33_stage2_1451_mit_full"
    staging_1451_dir.mkdir(parents=True, exist_ok=True)

    pfs_1451_cache = LocalBlockCache([pherc1451_dir / "blocks"])
    umb_1451 = np.asarray(umbilicus["PHerc1451"], dtype=np.float64)

    reg_names = (
        "PHerc1451_T044_c00",
        "PHerc1451_T046_c01",
        "PHerc1451_T046_c02",
        "PHerc1451_T053_c03",
        "PHerc1451_T053_c04",
    )
    local_1451_rendered = 0
    pending_1451_specs: List[Dict[str, Any]] = []
    reg_counts: Dict[str, Dict[str, int]] = {}
    tile_sz = DEFAULT_TILE_SIZE
    stride_1451 = 128
    half_pad = DEFAULT_SLAB_K // 2 + 2

    for reg in reg_names:
        z_arr = np.load(pherc1451_dir / "regions" / f"{reg}.npz", allow_pickle=False)
        g_xyz = z_arr["g_xyz"].astype(np.float64)
        ink_2d = z_arr["ink_mask"] > 0
        sup_2d = z_arr["sup_mask"] > 0
        scale = float(np.asarray(z_arr["scale"]).reshape(-1)[0])
        H2, W2 = ink_2d.shape

        val_m = (g_xyz[..., 2] > 0.0) & np.isfinite(g_xyz).all(axis=-1)
        g_xyz_clean = np.where(val_m[..., None], g_xyz, np.nan)
        n_xyz = sheet_normals_xyz(g_xyz_clean)
        pts_m = g_xyz_clean[..., ::-1].astype(np.float32)  # (Hm, Wm, 3) zyx
        nrm_m = n_xyz[..., ::-1].astype(np.float32)
        val_m &= np.isfinite(nrm_m).all(axis=-1) & (np.linalg.norm(nrm_m, axis=-1) > 0.5)

        # Orient region normals inward toward PHerc1451 umbilicus
        pv_m = pts_m[val_m].astype(np.float64)
        nv_m = nrm_m[val_m].astype(np.float64)
        ux_m = np.interp(pv_m[:, 0], umb_1451[:, 0], umb_1451[:, 1])
        uy_m = np.interp(pv_m[:, 0], umb_1451[:, 0], umb_1451[:, 2])
        inw_m = (nv_m[:, 1] * (uy_m - pv_m[:, 1]) + nv_m[:, 2] * (ux_m - pv_m[:, 2])) / np.maximum(
            np.hypot(ux_m - pv_m[:, 2], uy_m - pv_m[:, 1]), 1.0
        )
        med_inw_reg = float(np.median(inw_m))
        if med_inw_reg < 0.0:
            nrm_m = (-nrm_m).astype(np.float32)
            med_inw_reg = -med_inw_reg
        if med_inw_reg <= 0.15:
            raise RuntimeError(f"PHerc1451 polarity guard failed on {reg}: med_inward_dot={med_inw_reg:.4f}")

        r_starts = sorted(set(list(range(0, H2 - tile_sz + 1, stride_1451)) + [H2 - tile_sz]))
        c_starts = sorted(set(list(range(0, W2 - tile_sz + 1, stride_1451)) + [W2 - tile_sz]))

        n_loc_r = n_pend_r = n_ink_r = n_blk_r = 0
        t_idx = 0
        for r0 in r_starts:
            for c0 in c_starts:
                sup_p = sup_2d[r0 : r0 + tile_sz, c0 : c0 + tile_sz]
                ink_p = ink_2d[r0 : r0 + tile_sz, c0 : c0 + tile_sz]
                n_sup = int(sup_p.sum())
                n_ink_raw = int((ink_p & sup_p).sum())
                is_ink_tile = (n_sup >= 2048) and (n_ink_raw >= 80)
                is_blk_tile = (n_ink_raw == 0) and (n_sup >= 8192)
                if not (is_ink_tile or is_blk_tile):
                    continue

                gy, gx = np.meshgrid(
                    np.arange(r0, r0 + tile_sz, dtype=np.float32) * scale,
                    np.arange(c0, c0 + tile_sz, dtype=np.float32) * scale,
                    indexing="ij",
                )
                coords = np.stack([gy, gx], axis=0)
                v_i = ndimage.map_coordinates(val_m.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
                valid_t = v_i > 0.999
                if float(valid_t.mean()) < 0.65:
                    continue
                pts_t = np.zeros((tile_sz, tile_sz, 3), dtype=np.float32)
                nrm_t = np.zeros((tile_sz, tile_sz, 3), dtype=np.float32)
                for ch in range(3):
                    pts_t[..., ch] = ndimage.map_coordinates(
                        np.where(val_m, pts_m[..., ch], 0.0).astype(np.float32), coords, order=1, mode="nearest"
                    )
                    nrm_t[..., ch] = ndimage.map_coordinates(
                        np.where(val_m, nrm_m[..., ch], 0.0).astype(np.float32), coords, order=1, mode="nearest"
                    )
                nlen = np.linalg.norm(nrm_t, axis=-1, keepdims=True)
                valid_t &= np.isfinite(pts_t).all(axis=-1) & np.isfinite(nlen[..., 0]) & (nlen[..., 0] > 0.25)
                if float(valid_t.mean()) < 0.65:
                    continue
                nrm_t = np.where(valid_t[..., None], nrm_t / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)

                ink_mask = np.full((tile_sz, tile_sz), CLASS_IGNORE, dtype=np.uint8)
                eff_sup = sup_p & valid_t
                ink_mask[eff_sup & (~ink_p)] = CLASS_SHEET_BG
                ink_mask[eff_sup & ink_p] = CLASS_INK
                if is_ink_tile and int((ink_mask == CLASS_INK).sum()) < 80:
                    continue
                if is_blk_tile and (int((ink_mask == CLASS_INK).sum()) > 0 or int((ink_mask == CLASS_SHEET_BG).sum()) < 8192):
                    continue

                pv = pts_t[valid_t]
                bb = [
                    max(0, int(math.floor(float(pv[:, 0].min()))) - half_pad),
                    int(math.ceil(float(pv[:, 0].max()))) + half_pad + 1,
                    max(0, int(math.floor(float(pv[:, 1].min()))) - half_pad),
                    int(math.ceil(float(pv[:, 1].max()))) + half_pad + 1,
                    max(0, int(math.floor(float(pv[:, 2].min()))) - half_pad),
                    int(math.ceil(float(pv[:, 2].max()))) + half_pad + 1,
                ]
                zone_1451 = f"greentomato5_{reg}"
                assert_v12_stage2_allowed(
                    scroll="PHerc1451",
                    volume_id="20250521151225",
                    zone=zone_1451,
                    z0=bb[0], z1=bb[1], y0=bb[2], y1=bb[3], x0=bb[4], x1=bb[5],
                    expected_tar="w33_stage2_1451_mit_full.tar",
                    margin_z=margin_z,
                    config_path=config_path,
                )

                nv = nrm_t[valid_t].astype(np.float64)
                ux_t = np.interp(pv[:, 0], umb_1451[:, 0], umb_1451[:, 1])
                uy_t = np.interp(pv[:, 0], umb_1451[:, 0], umb_1451[:, 2])
                tile_inw = float(
                    np.median(
                        (nv[:, 1] * (uy_t - pv[:, 1]) + nv[:, 2] * (ux_t - pv[:, 2]))
                        / np.maximum(np.hypot(ux_t - pv[:, 2], uy_t - pv[:, 1]), 1.0)
                    )
                )
                if tile_inw <= 0.05:
                    continue

                kind_tag = "" if is_ink_tile else "_blk"
                sid = f"w33_{reg}{kind_tag}_{t_idx:03d}_r{r0}_c{c0}"
                t_idx += 1

                out_npz = staging_1451_dir / f"{sid}.npz"
                spec_p = specs_1451_dir / f"{sid}.npz"
                if out_npz.is_file() and out_npz.stat().st_size > 1024:
                    local_1451_rendered += 1
                    n_loc_r += 1
                    if is_ink_tile:
                        n_ink_r += 1
                    else:
                        n_blk_r += 1
                    continue

                meta_tile = {
                    "shard_id": sid,
                    "scroll": "PHerc1451",
                    "volume_id": "20250521151225",
                    "zone": zone_1451,
                    "licence_spdx": "MIT",
                    "recon_type": "nabu",
                    "voxel_um": 8.640,
                    "region": reg,
                    "canvas": reg,
                    "canvas_rc": [int(r0), int(c0)],
                    "label_mode": "dense",
                    "polarity_mode": "inward",
                    "dreamskid_raw_written_side": 1,
                    "effective_written_side": 1,
                    "written_side": 1,
                    "face_offset_median_v2r_vx": 0.0,
                    "med_inward_dot": round(tile_inw, 4),
                    "bbox_zyx": bb,
                    "level": 0,
                    "margin_z": int(margin_z),
                }

                ct_local = pfs_1451_cache.sample_slab(pts_t, nrm_t, valid_t, slab_k=DEFAULT_SLAB_K)
                if ct_local is not None:
                    mid_ct = ct_local[DEFAULT_SLAB_K // 2]
                    v_ct = mid_ct[valid_t]
                    if v_ct.size == 0 or float(np.median(v_ct)) < 40.0 or float((v_ct >= 40.0).mean()) < 0.45:
                        continue
                    mk = ink_mask.copy()
                    mk[mid_ct == 0] = CLASS_IGNORE
                    is_crack = (mk == CLASS_SHEET_BG) & (mid_ct < 35)
                    mk[is_crack] = CLASS_AIR_CRACK
                    if is_ink_tile and int((mk == CLASS_INK).sum()) < 80:
                        continue
                    cl = compute_centerline_u8(mk == CLASS_INK)
                    half = DEFAULT_SLAB_K // 2
                    ct_f = ct_local.astype(np.float32)
                    meta_tile.update({
                        "ink_px": int((mk == CLASS_INK).sum()),
                        "bg_px": int((mk == CLASS_SHEET_BG).sum()),
                        "air_crack_px": int((mk == CLASS_AIR_CRACK).sum()),
                        "ignore_px": int((mk == CLASS_IGNORE).sum()),
                        "ct_verso_mean": round(float(ct_f[max(0, half - 4) : half, valid_t].mean()), 2),
                        "ct_mid_mean": round(float(ct_f[half, valid_t].mean()), 2),
                        "ct_recto_mean": round(float(ct_f[half + 1 : min(DEFAULT_SLAB_K, half + 5), valid_t].mean()), 2),
                        "rendered_from": "local_pfs_cache",
                    })
                    tmp_out = out_npz.with_name(f".{out_npz.name}.{os.getpid()}.tmp.npz")
                    np.savez(
                        tmp_out,
                        ct_nat=ct_local.astype(np.uint8),
                        ink_mask=mk.astype(np.uint8),
                        centerline=cl.astype(np.uint8),
                        d_off=np.float32(0.0),
                        scroll=np.asarray("PHerc1451"),
                        shard_id=np.asarray(sid),
                        volume_id=np.asarray("20250521151225"),
                        level=np.int32(0),
                        bbox_zyx=np.asarray(bb, dtype=np.int64),
                        source=np.asarray(f"w33_{zone_1451}"),
                        face_offset=np.full((tile_sz, tile_sz), np.nan, dtype=np.float16),
                        written_side=np.int8(1),
                        packing=np.zeros((tile_sz, tile_sz), dtype=np.float16),
                        score=np.where(mk == CLASS_INK, 255, 0).astype(np.uint8),
                        meta_json=np.asarray(json.dumps(meta_tile, sort_keys=True)),
                    )
                    os.replace(tmp_out, out_npz)
                    local_1451_rendered += 1
                    n_loc_r += 1
                else:
                    if not (spec_p.is_file() and spec_p.stat().st_size > 1024):
                        tmp_sp = spec_p.with_name(f".{spec_p.name}.{os.getpid()}.tmp.npz")
                        np.savez_compressed(
                            tmp_sp,
                            pts_zyx=pts_t,
                            nrm_zyx=nrm_t,
                            valid_mask=valid_t.astype(np.uint8),
                            ink_mask=ink_mask,
                            bbox_zyx=np.asarray(bb, dtype=np.int64),
                            meta_json=np.asarray(json.dumps(meta_tile, sort_keys=True)),
                        )
                        os.replace(tmp_sp, spec_p)
                    pending_1451_specs.append({
                        "shard_id": sid,
                        "spec_file": spec_p.name,
                        "region": reg,
                        "zone": zone_1451,
                        "is_ink": bool(is_ink_tile),
                        "bbox_zyx": bb,
                        "med_inw": round(tile_inw, 4),
                    })
                    n_pend_r += 1
                if is_ink_tile:
                    n_ink_r += 1
                else:
                    n_blk_r += 1
        reg_counts[reg] = {"local": n_loc_r, "pending_s3": n_pend_r, "ink": n_ink_r, "blk": n_blk_r}
        print(
            f"  [1451] {reg}: med_inw={med_inw_reg:.3f} | local={n_loc_r} pending_s3={n_pend_r} (ink={n_ink_r} blk={n_blk_r})",
            flush=True,
        )

    # Include exact eligible_scrolls reserved cutoffs so the S3 streamer can fail-closed enforce dual-recon ReservedZGuard!
    from vesuvius3d.reserved_guard import get_reserved_z_start

    reserved_z_cutoffs: Dict[str, int] = {}
    for (sc, vid, _), _sp in V12_STAGE2_WHITELIST.items():
        if is_eligible_scroll(sc, config_path=config_path):
            z_res = get_reserved_z_start(sc, vid, level=0, config_path=config_path)
            reserved_z_cutoffs[f"{sc}:{vid}"] = int(z_res)

    meta_out = {
        "schema": "vesuvius3d.v12_stage2_meta.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "catalogue_20261229_sha256": sha256_file(cat29_path),
        "margin_z": int(margin_z),
        "tile_size": DEFAULT_TILE_SIZE,
        "slab_k": DEFAULT_SLAB_K,
        "reserved_z_cutoffs": reserved_z_cutoffs,
        "zones": zones_meta,
        "umbilicus": umbilicus,
        "pherc1451_local_rendered": local_1451_rendered,
        "pherc1451_pending_specs": pending_1451_specs,
        "pherc1451_by_region": reg_counts,
    }
    meta_path = out_dir / "v12_stage2_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prepare-meta DONE] wrote {meta_path} ({meta_path.stat().st_size/1e3:.1f} KB) | "
        f"1451 local={local_1451_rendered} pending_s3={len(pending_1451_specs)} in {time.time()-t0:.1f}s",
        flush=True,
    )
    return meta_out


# ---------------------------------------------------------------------------
# Subcommand 2: `pack-and-verify` (LPAI -> dual-recon guard + polarity/nestor QA + tar + disclosure + smoke)
# ---------------------------------------------------------------------------


def _eval_nestor_and_autofocus_subset(
    sample_paths: Sequence[Path],
    *,
    nestor: Any,
    af: Any,
    is_ink_only: bool,
) -> Dict[str, Any]:
    """Run nestor_d1 + AutoFocus3D polarity QA on a subset of shards.

    On dense shards (`is_ink_only=False`), evaluates exact ROC-AUC/AP on `CLASS_INK` vs `CLASS_SHEET_BG`.
    On ink-only shards (`is_ink_only=True`, where `CLASS_SHEET_BG == 0` strictly!), evaluates QA-only ROC-AUC/AP
    of `CLASS_INK` vs unlabeled papyrus (`mk == CLASS_IGNORE & ct_mid >= 50`) PLUS mean `P(ink)` on `CLASS_INK`
    pixels (`fwd` vs `rev`) AND `AutoFocus3D` raw-CT polarity margin (`pol_f - pol_r > 0`)!
    """
    import torch
    from vesuvius3d.readers.koine_planar import fast_mad
    from vesuvius3d.train.train_localized_v5 import _roc_auc_and_ap_np

    out: Dict[str, Any] = {
        "n_samples": len(sample_paths),
        "qa_bg_mode": "qa_only_unlabeled_papyrus_ct50" if is_ink_only else "annotated_sheet_bg",
    }
    if not sample_paths:
        return out

    if nestor is not None:
        ys, pfs, prs = [], [], []
        ink_pf_means, ink_pr_means = [], []
        per_tile_fwd_wins = 0
        with torch.inference_mode():
            for p in sample_paths:
                with np.load(p, allow_pickle=False) as d:
                    ct = d["ct_nat"]
                    mk = d["ink_mask"]
                mid = ct.shape[0] // 2
                c17 = ct[mid - 8 : mid + 9].astype(np.float32)
                c17_r = c17[::-1].copy()
                xf = fast_mad(torch.from_numpy(c17)[None, None])
                xr = fast_mad(torch.from_numpy(c17_r)[None, None])
                pf = torch.sigmoid(nestor(xf)[0, 0]).numpy()
                pr = torch.sigmoid(nestor(xr)[0, 0]).numpy()
                ink_sel = mk == CLASS_INK
                if is_ink_only:
                    bg_sel = (mk == CLASS_IGNORE) & (ct[mid] >= 50)
                else:
                    bg_sel = mk == CLASS_SHEET_BG
                if not ink_sel.any() or not bg_sel.any():
                    continue
                ink_pf_means.append(float(pf[ink_sel].mean()))
                ink_pr_means.append(float(pr[ink_sel].mean()))
                sel = ink_sel | bg_sel
                yi = (mk[sel] == CLASS_INK).astype(np.uint8)
                ys.append(yi)
                pfs.append(pf[sel])
                prs.append(pr[sel])
                af_i, _ = _roc_auc_and_ap_np(yi, pf[sel])
                ar_i, _ = _roc_auc_and_ap_np(yi, pr[sel])
                if af_i >= ar_i:
                    per_tile_fwd_wins += 1
        if ys:
            y_all = np.concatenate(ys)
            auc_f, ap_f = _roc_auc_and_ap_np(y_all, np.concatenate(pfs))
            auc_r, ap_r = _roc_auc_and_ap_np(y_all, np.concatenate(prs))
            out["nestor_d1_auc_fwd"] = round(float(auc_f), 4)
            out["nestor_d1_auc_rev"] = round(float(auc_r), 4)
            out["nestor_d1_ap_fwd"] = round(float(ap_f), 4)
            out["nestor_d1_ap_rev"] = round(float(ap_r), 4)
            out["nestor_d1_p_ink_fwd_mean"] = round(float(np.mean(ink_pf_means)), 4)
            out["nestor_d1_p_ink_rev_mean"] = round(float(np.mean(ink_pr_means)), 4)
            out["nestor_d1_fwd_gt_rev"] = bool(auc_f > auc_r)
            out["nestor_d1_tile_win_frac"] = round(per_tile_fwd_wins / max(len(ys), 1), 4)

    if af is not None:
        margins, dzs = [], []
        with torch.inference_mode():
            for p in sample_paths:
                with np.load(p, allow_pickle=False) as d:
                    ct = d["ct_nat"]
                mid = ct.shape[0] // 2
                c21 = ct[mid - 10 : mid + 11].astype(np.float32)
                xf = fast_mad(torch.from_numpy(c21)[None, None])
                xr = fast_mad(torch.from_numpy(c21[::-1].copy())[None, None])
                dz_f, pol_f, _ = af.offset_and_side(xf)
                _, pol_r, _ = af.offset_and_side(xr)
                margins.append(float(pol_f.mean().item() - pol_r.mean().item()))
                dzs.append(float(dz_f.mean().item()))
        if margins:
            out["autofocus_pol_margin_median"] = round(float(np.median(margins)), 4)
            out["autofocus_pol_pos_frac"] = round(float(np.mean([m > 0.0 for m in margins])), 4)
            out["autofocus_dz_median_vx"] = round(float(np.median(dzs)), 4)

    return out


def _run_polarity_and_nestor_qa(
    shard_paths: Sequence[Path],
    *,
    nestor_ckpt: Optional[Path],
    focus_ckpt: Optional[Path],
    is_ink_only_archive: bool,
    max_samples_per_zone: int = 16,
    max_samples_total: int = 48,
) -> Dict[str, Any]:
    """Run empirical `nestor_d1` (`AUC_fwd vs AUC_rev`) + `AutoFocus3D` polarity QA overall AND per-zone."""
    import torch
    from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
    from vesuvius3d.readers.volumetric_v5 import AutoFocus3D

    by_zone_all: Dict[str, List[Path]] = {}
    by_zone_inw: Dict[str, List[float]] = {}
    by_zone_pol_mode: Dict[str, str] = {}
    ct_v_means, ct_m_means, ct_r_means = [], [], []
    ink_cands: List[Path] = []
    by_zone_cands: Dict[str, List[Path]] = {}

    for p in shard_paths:
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"].item()))
            zn = str(meta["zone"])
            by_zone_all.setdefault(zn, []).append(p)
            by_zone_pol_mode[zn] = str(meta.get("polarity_mode", "inward"))
            if "med_inward_dot" in meta and meta["med_inward_dot"] is not None:
                by_zone_inw.setdefault(zn, []).append(float(meta["med_inward_dot"]))
            if "ct_verso_mean" in meta:
                ct_v_means.append(float(meta["ct_verso_mean"]))
                ct_m_means.append(float(meta["ct_mid_mean"]))
                ct_r_means.append(float(meta["ct_recto_mean"]))
            ink_px = int(meta.get("ink_px", 0))
            bg_px = int(meta.get("bg_px", 0))
            if is_ink_only_archive:
                if ink_px >= 60:
                    ink_cands.append(p)
                    by_zone_cands.setdefault(zn, []).append(p)
            else:
                if ink_px >= 60 and bg_px >= 128:
                    ink_cands.append(p)
                    by_zone_cands.setdefault(zn, []).append(p)

    # Balanced sampling across ALL zones so smaller zones (like H87/H91 or siteB_X5c) are ALWAYS tested!
    sample_paths: List[Path] = []
    per_zone_samples: Dict[str, List[Path]] = {}
    for zn, cands in sorted(by_zone_cands.items()):
        step = max(1, len(cands) // max(1, max_samples_per_zone))
        picked = cands[::step][:max_samples_per_zone]
        per_zone_samples[zn] = picked
        sample_paths.extend(picked)
    if len(sample_paths) > max_samples_total:
        step = max(1, len(sample_paths) // max_samples_total)
        sample_paths = sample_paths[::step][:max_samples_total]

    dev = torch.device("cpu")
    torch.set_num_threads(min(16, os.cpu_count() or 8))

    nestor = None
    if nestor_ckpt is not None and nestor_ckpt.is_file():
        nestor, _ = load_any_compliant_backbone(str(nestor_ckpt), device=dev, strict=True)
        nestor.eval()

    af = None
    if focus_ckpt is not None and focus_ckpt.is_file():
        fck = torch.load(str(focus_ckpt), map_location="cpu", weights_only=False)
        sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck.get("focus_state_dict") or fck
        af = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
        af.load_state_dict(sd_f, strict=True)
        af.eval()

    overall = _eval_nestor_and_autofocus_subset(
        sample_paths, nestor=nestor, af=af, is_ink_only=is_ink_only_archive
    )
    by_zone_qa: Dict[str, Any] = {}
    for zn in sorted(by_zone_all.keys()):
        inws = by_zone_inw.get(zn, [])
        z_qa = _eval_nestor_and_autofocus_subset(
            per_zone_samples.get(zn, []), nestor=nestor, af=af, is_ink_only=is_ink_only_archive
        )
        z_qa["n_shards_total"] = len(by_zone_all[zn])
        z_qa["polarity_mode"] = by_zone_pol_mode.get(zn, "inward")
        z_qa["inward_dot_min"] = round(float(min(inws)), 4) if inws else None
        z_qa["inward_dot_median"] = round(float(np.median(inws)), 4) if inws else None
        z_qa["inward_dot_max"] = round(float(max(inws)), 4) if inws else None
        by_zone_qa[zn] = z_qa

    qa: Dict[str, Any] = {
        **overall,
        "ct_profile_mean_verso_mid_recto": (
            [round(float(np.mean(ct_v_means)), 2), round(float(np.mean(ct_m_means)), 2), round(float(np.mean(ct_r_means)), 2)]
            if ct_v_means
            else None
        ),
        "by_zone": by_zone_qa,
    }
    return qa


def run_dataloader_smoke(
    tar_paths: Sequence[Path],
    *,
    margin_z: int = DEFAULT_MARGIN_Z,
    max_batches: int = 8,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify exact `train_nestor_af_lpai.py` compatibility (`resolve_shard_sources` + `DualChannelSlabShardDataset` + `ReservedZGuard`)."""
    from torch.utils.data import DataLoader
    from train_nestor_af_lpai import (
        DualChannelSlabShardDataset,
        HELDOUT_SCROLLS,
        resolve_shard_sources,
    )
    from vesuvius3d.reserved_guard import assert_shard_npz_allowed

    spec_str = ",".join(str(p) for p in tar_paths)
    refs = resolve_shard_sources(spec_str, Path("/tmp/v12_stage2_smoke_stage"), is_ddp=False, local_rank=0)
    # Stage-2 quarantined opt-in scrolls removed from soft Stage-1 HELDOUT_SCROLLS while ReservedZGuard(margin_z=256) stays 100% STRICT!
    stage2_opt_in = frozenset({"PHerc1447", "PHerc0211"})
    eff_heldout = (HELDOUT_SCROLLS - stage2_opt_in) | V12_STAGE2_BANNED_SCROLLS

    for r in refs:
        assert_shard_npz_allowed(
            r,
            margin_z=margin_z,
            heldout_scrolls=eff_heldout,
            require_bbox_for_all=True,
            config_path=config_path,
        )

    ds = DualChannelSlabShardDataset(
        refs,
        dual_channel_raw200=True,
        tile_size=256,
        train=True,
        max_d_off_jitter=2.0,
        p_reverse_polarity=0.25,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_intensity_aug=0.0,
        seed=42,
    )
    idxs = np.linspace(0, len(ds) - 1, min(len(ds), max_batches * 4)).round().astype(int).tolist()
    sub = [ds[i] for i in idxs]
    loader = DataLoader(sub, batch_size=4, shuffle=False, num_workers=0)

    n_batches = 0
    n_samples = 0
    any_nan = False
    any_black = False
    ink_px_sum = 0
    valid_px_sum = 0
    scroll_counts: Counter = Counter()
    for batch in loader:
        x = batch["x"]
        y = batch["y_ink"]
        v = batch["valid_mask"]
        if not bool(x.isfinite().all().item()) or not bool(y.isfinite().all().item()):
            any_nan = True
        for bi in range(x.shape[0]):
            if float(x[bi, 1].abs().max().item()) < 1e-6:
                any_black = True
            n_samples += 1
            scroll_counts[str(batch["scroll"][bi])] += 1
        ink_px_sum += int(((y > 0.5) & v).sum().item())
        valid_px_sum += int(v.sum().item())
        n_batches += 1

    if any_nan:
        raise RuntimeError("SMOKE FAILED: NaN/Inf detected in DataLoader batch!")
    if any_black:
        raise RuntimeError("SMOKE FAILED: All-black CT slab detected in DataLoader batch!")

    return {
        "PASSED": True,
        "tar_files": [p.name for p in tar_paths],
        "n_shards_indexed": len(refs),
        "n_guard_verified": len(refs),
        "n_smoke_samples": n_samples,
        "n_smoke_batches": n_batches,
        "any_nan": any_nan,
        "any_black": any_black,
        "smoke_ink_px_total": ink_px_sum,
        "smoke_valid_px_total": valid_px_sum,
        "smoke_ink_frac_of_valid": round(ink_px_sum / max(valid_px_sum, 1), 5),
        "smoke_scrolls": dict(sorted(scroll_counts.items())),
    }


def _update_consolidated_disclosure_and_report(
    out_dir: Path,
    tar_name: str,
    tar_rows: List[Dict[str, Any]],
    tar_report: Dict[str, Any],
    *,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Atomically merge `tar_name`'s disclosure rows & report into unified `v12_stage2_disclosure.csv` + `build_report.json`."""
    disc_csv = out_dir / "v12_stage2_disclosure.csv"
    rep_json = out_dir / "build_report.json"

    existing_rows: List[Dict[str, Any]] = []
    if disc_csv.is_file():
        with disc_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("tar_archive") != tar_name:
                    existing_rows.append(row)
    all_rows = sorted(existing_rows + tar_rows, key=lambda r: (str(r["tar_archive"]), str(r["shard_id"])))
    tmp_csv = disc_csv.with_name(f".{disc_csv.name}.{os.getpid()}.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=DISCLOSURE_COLUMNS)
        w.writeheader()
        w.writerows(all_rows)
    os.replace(tmp_csv, disc_csv)

    ver = TrainingRegionLogger.verify_log_file(disc_csv, config_path=config_path)
    if int(ver["violations"]) != 0 or int(ver["verified_rows"]) != len(all_rows):
        raise RuntimeError(f"Disclosure verification failed: {ver}")

    report: Dict[str, Any] = {}
    if rep_json.is_file():
        report = json.loads(rep_json.read_text(encoding="utf-8"))
    report.setdefault("schema", "vesuvius3d.v12_stage2_gp_build_report.v1")
    report["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["quarantined_stage2_only"] = True
    report.setdefault("archives", {})
    report["archives"][tar_name] = tar_report
    report["disclosure_csv"] = str(disc_csv)
    report["disclosure_verified_rows"] = int(ver["verified_rows"])
    report["disclosure_violations"] = int(ver["violations"])
    report["disclosure_by_scroll"] = ver["by_scroll"]
    report["total_shards_all_tars"] = len(all_rows)

    tmp_rep = rep_json.with_name(f".{rep_json.name}.{os.getpid()}.tmp")
    tmp_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_rep, rep_json)
    return report


def pack_and_verify_tar(
    *,
    out_dir: Path,
    tar_name: str,
    staging_dir: Path,
    nestor_ckpt: Optional[Path] = None,
    focus_ckpt: Optional[Path] = None,
    margin_z: int = DEFAULT_MARGIN_Z,
    cleanup_staging: bool = True,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit every staged Stage-2 shard fail-closed (dual-recon ReservedZGuard + honest mask + polarity QA) and pack `.tar`."""
    t0 = time.time()
    if not tar_name.endswith(".tar"):
        tar_name = tar_name + ".tar"
    if tar_name not in STAGE2_TARS:
        raise ValueError(f"Unknown Stage-2 tar_name={tar_name!r}; expected one of {STAGE2_TARS}")
    is_ink_only_archive = tar_name == "w33_stage2_gp_inkonly_5scrolls.tar"

    npz_paths = sorted(p for p in staging_dir.glob("*.npz") if not p.name.startswith("."))
    if not npz_paths:
        raise RuntimeError(f"No staged .npz shards found in {staging_dir}")

    print(f"[pack-and-verify-s2] Auditing {len(npz_paths)} staged shards for {tar_name}...", flush=True)
    req_keys = ("ct_nat", "ink_mask", "centerline", "d_off", "scroll", "shard_id", "volume_id", "level", "bbox_zyx", "source", "meta_json")

    disc_rows: List[Dict[str, Any]] = []
    zone_cnt: Counter = Counter()
    zone_recon_cnt: Counter = Counter()
    scroll_cnt: Counter = Counter()
    vol_cnt: Counter = Counter()
    lic_cnt: Counter = Counter()
    tot_ink_px = tot_bg_px = tot_crack_px = tot_ign_px = 0
    n_ink_shards = n_blank_shards = 0
    min_margin_by_zone: Dict[str, Optional[int]] = {}

    tar_path = out_dir / tar_name
    tmp_tar = out_dir / f".{tar_name}.{os.getpid()}.tmp"

    with tarfile.open(str(tmp_tar), "w:") as tf:
        for idx, p in enumerate(npz_paths):
            raw_bytes = p.read_bytes()
            shard_sha = sha256_bytes(raw_bytes)
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as d:
                for rk in req_keys:
                    if rk not in d.files:
                        raise ValueError(f"Shard {p.name} missing required key {rk!r}")
                ct = d["ct_nat"]
                mk = d["ink_mask"]
                if ct.dtype != np.uint8 or ct.ndim != 3 or ct.shape[0] < 21 or ct.shape[1:] != (256, 256):
                    raise ValueError(f"Shard {p.name} invalid ct_nat shape/dtype: {ct.shape} {ct.dtype}")
                if mk.dtype != np.uint8 or mk.shape != (256, 256):
                    raise ValueError(f"Shard {p.name} invalid ink_mask shape/dtype: {mk.shape} {mk.dtype}")
                if int(ct.max()) == 0:
                    raise ValueError(f"Shard {p.name} is all-black (ct_nat.max()==0)!")
                u_mk = set(np.unique(mk).tolist())
                if not u_mk.issubset({CLASS_IGNORE, CLASS_INK, CLASS_SHEET_BG, CLASS_AIR_CRACK}):
                    raise ValueError(f"Shard {p.name} has invalid ink_mask classes: {sorted(u_mk)}")

                sc = str(d["scroll"].item())
                vid = str(d["volume_id"].item())
                sid = str(d["shard_id"].item())
                lvl = int(d["level"].item())
                bb = [int(v) for v in d["bbox_zyx"].tolist()]
                meta = json.loads(str(d["meta_json"].item()))
                zone = str(meta["zone"])
                paired_vid = meta.get("paired_recon_volume_id")
                paired_bb = meta.get("paired_recon_bbox_zyx")

                wl = assert_v12_stage2_allowed(
                    scroll=sc,
                    volume_id=vid,
                    zone=zone,
                    z0=bb[0], z1=bb[1], y0=bb[2], y1=bb[3], x0=bb[4], x1=bb[5],
                    paired_volume_id=paired_vid,
                    paired_bbox_zyx=paired_bb,
                    expected_tar=tar_name,
                    margin_z=margin_z,
                    config_path=config_path,
                )

                # Polarity mode + H87/H91 override metadata consistency checks (fail-closed)
                pol_mode = wl["polarity_mode"]
                meta_pol = meta.get("polarity_mode")
                if meta_pol is not None and str(meta_pol) != pol_mode:
                    raise ValueError(
                        f"Shard {p.name} ({zone}) polarity_mode mismatch: meta={meta_pol!r} != whitelist={pol_mode!r}"
                    )
                if zone in EMPIRICAL_INWARD_OVERRIDE_ZONES:
                    if pol_mode != "inward":
                        raise ValueError(
                            f"Shard {p.name} ({zone}) whitelist polarity_mode must be 'inward', got {pol_mode!r}"
                        )
                    eff_ws_meta = _require_written_side_int(
                        meta.get("effective_written_side"), "meta.effective_written_side", f"{p.name} ({zone})"
                    )
                    raw_ws_meta = _require_written_side_int(
                        meta.get("dreamskid_raw_written_side"), "meta.dreamskid_raw_written_side", f"{p.name} ({zone})"
                    )
                    if eff_ws_meta != -1:
                        raise ValueError(
                            f"Shard {p.name} ({zone}) violated H87/H91 effective_written_side==-1 guard: got {eff_ws_meta}"
                        )
                    if raw_ws_meta != eff_ws_meta and not meta.get("polarity_override_reason"):
                        raise ValueError(
                            f"Shard {p.name} ({zone}) missing polarity_override_reason for raw_ws={raw_ws_meta} -> eff_ws={eff_ws_meta}"
                        )
                inw_dot = meta.get("med_inward_dot")
                if inw_dot is not None:
                    val_inw = float(inw_dot)
                    if pol_mode == "inward" and val_inw <= 0.0:
                        raise ValueError(f"Shard {p.name} ({zone}) violated inward polarity guard: med_inward_dot={val_inw}")
                    if pol_mode == "outward" and val_inw >= 0.0:
                        raise ValueError(
                            f"Shard {p.name} ({zone}) violated outward polarity guard: med_inward_dot={val_inw}"
                        )

                ink_px = int((mk == CLASS_INK).sum())
                bg_px = int((mk == CLASS_SHEET_BG).sum())
                crk_px = int((mk == CLASS_AIR_CRACK).sum())
                ign_px = int((mk == CLASS_IGNORE).sum())

                # ZERO fabricated background on ink-only zones!
                if wl["label_mode"] == "ink_only":
                    if bg_px != 0 or crk_px != 0:
                        raise ValueError(
                            f"HONEST MASK VIOLATION on ink-only shard {p.name} ({zone}): bg_px={bg_px}, air_crack_px={crk_px} (MUST be 0!)"
                        )
                    if ink_px <= 0:
                        raise ValueError(f"Ink-only shard {p.name} ({zone}) has 0 ink pixels!")

                tot_ink_px += ink_px
                tot_bg_px += bg_px
                tot_crack_px += crk_px
                tot_ign_px += ign_px
                if ink_px > 0:
                    n_ink_shards += 1
                else:
                    n_blank_shards += 1

                zone_cnt[zone] += 1
                zone_recon_cnt[f"{wl['scroll']}:{zone}:{wl['recon_type']}"] += 1
                scroll_cnt[wl["scroll"]] += 1
                vol_cnt[f"{wl['scroll']}:{vid}"] += 1
                lic_cnt[wl["licence_spdx"]] += 1

                gi = wl["guard_info"]
                m_own = gi.get("margin_below_reserved_level0")
                m_min = wl["min_margin_below_reserved_level0"]
                if m_min is not None:
                    prev_m = min_margin_by_zone.get(zone)
                    min_margin_by_zone[zone] = m_min if prev_m is None else min(prev_m, m_min)

                disc_rows.append({
                    "shard_id": sid,
                    "tar_archive": tar_name,
                    "scroll": wl["scroll"],
                    "volume_id": vid,
                    "zone": zone,
                    "licence": wl["licence_spdx"],
                    "level": lvl,
                    "z0": bb[0],
                    "z1": bb[1],
                    "y0": bb[2],
                    "y1": bb[3],
                    "x0": bb[4],
                    "x1": bb[5],
                    "margin_z": int(margin_z),
                    "is_eligible_scroll": bool(gi["is_eligible_scroll"]),
                    "z_reserved_start_level0": "" if gi.get("z_reserved_start_level0") is None else int(gi["z_reserved_start_level0"]),
                    "margin_below_reserved_level0": "" if m_own is None else int(m_own),
                    "min_margin_below_reserved_level0": "" if m_min is None else int(m_min),
                    "recon_type": wl["recon_type"],
                    "voxel_um": wl["voxel_um"],
                    "label_mode": wl["label_mode"],
                    "polarity_mode": pol_mode,
                    "written_side_raw": int(meta.get("dreamskid_raw_written_side", 1)),
                    "ink_px": ink_px,
                    "bg_px": bg_px,
                    "air_crack_px": crk_px,
                    "ignore_px": ign_px,
                    "med_inward_dot": "" if inw_dot is None else round(float(inw_dot), 4),
                    "sha256": shard_sha,
                })

            ti = tarfile.TarInfo(name=f"{sid}.npz")
            ti.size = len(raw_bytes)
            ti.mtime = 1798675200
            tf.addfile(ti, io.BytesIO(raw_bytes))
            if (idx + 1) % 200 == 0 or (idx + 1) == len(npz_paths):
                print(f"  [{tar_name}] verified & packed {idx+1}/{len(npz_paths)} shards ({time.time()-t0:.1f}s)", flush=True)

    os.replace(tmp_tar, tar_path)
    tar_sha = sha256_file(tar_path)
    tar_bytes = int(tar_path.stat().st_size)

    print(f"  [{tar_name}] Running nestor_d1 + AutoFocus3D polarity QA (overall + per-zone)...", flush=True)
    pol_qa = _run_polarity_and_nestor_qa(
        npz_paths,
        nestor_ckpt=nestor_ckpt,
        focus_ckpt=focus_ckpt,
        is_ink_only_archive=is_ink_only_archive,
    )
    print(f"  [{tar_name}] Polarity QA: {json.dumps(pol_qa, indent=2)}", flush=True)
    if pol_qa.get("nestor_d1_fwd_gt_rev") is False:
        raise RuntimeError(f"POLARITY QA FAILED on {tar_name}: nestor_d1 AUC(fwd) <= AUC(rev): {pol_qa}")
    # Also enforce nestor_d1 fwd > rev individually on empirically inward-verified H87 & H91!
    for special_zn in ("tschudi_pherc0358_h87", "tschudi_pherc0358_h91"):
        zqa = pol_qa.get("by_zone", {}).get(special_zn)
        if zqa is not None and zqa.get("nestor_d1_fwd_gt_rev") is False:
            raise RuntimeError(
                f"POLARITY QA FAILED on {special_zn}: nestor_d1 AUC(fwd) <= AUC(rev): {zqa}"
            )

    print(f"  [{tar_name}] Running DualChannelSlabShardDataset loader smoke test...", flush=True)
    smoke = run_dataloader_smoke([tar_path], margin_z=margin_z, max_batches=8, config_path=config_path)
    print(f"  [{tar_name}] Smoke PASSED: {json.dumps(smoke)}", flush=True)

    tot_px = max(tot_ink_px + tot_bg_px + tot_crack_px + tot_ign_px, 1)
    tar_report = {
        "tar_path": str(tar_path),
        "tar_bytes": tar_bytes,
        "tar_gb": round(tar_bytes / 1e9, 3),
        "tar_sha256": tar_sha,
        "n_shards": len(disc_rows),
        "n_ink_shards": n_ink_shards,
        "n_blank_shards": n_blank_shards,
        "is_ink_only_archive": is_ink_only_archive,
        "zero_fabricated_bg_verified": bool(is_ink_only_archive and tot_bg_px == 0 and tot_crack_px == 0) if is_ink_only_archive else None,
        "by_scroll": dict(sorted(scroll_cnt.items())),
        "by_volume": dict(sorted(vol_cnt.items())),
        "by_zone": dict(sorted(zone_cnt.items())),
        "by_zone_and_recon": dict(sorted(zone_recon_cnt.items())),
        "by_licence": dict(sorted(lic_cnt.items())),
        "min_margin_below_reserved_by_zone": dict(sorted(min_margin_by_zone.items())),
        "mask_pixel_totals": {
            "ink_px": tot_ink_px,
            "bg_px": tot_bg_px,
            "air_crack_px": tot_crack_px,
            "ignore_px": tot_ign_px,
            "ink_pct_all": round(100.0 * tot_ink_px / tot_px, 3),
            "bg_pct_all": round(100.0 * tot_bg_px / tot_px, 3),
            "air_crack_pct_all": round(100.0 * tot_crack_px / tot_px, 3),
            "ignore_pct_all": round(100.0 * tot_ign_px / tot_px, 3),
            "ink_pct_of_supervised": round(100.0 * tot_ink_px / max(tot_ink_px + tot_bg_px + tot_crack_px, 1), 3),
        },
        "polarity_qa": pol_qa,
        "loader_smoke": smoke,
        "zero_reserved_violations_verified": True,
        "wall_seconds": round(time.time() - t0, 2),
    }

    _update_consolidated_disclosure_and_report(
        out_dir, tar_name, disc_rows, tar_report, config_path=config_path
    )

    if cleanup_staging:
        shutil.rmtree(staging_dir, ignore_errors=True)

    print(
        f"[pack-and-verify-s2 DONE] {tar_path} ({len(disc_rows)} shards, {tar_bytes/1e9:.3f} GB, sha256={tar_sha[:16]}...)",
        flush=True,
    )
    return tar_report


def run_final_smoke(
    *,
    out_dir: Path,
    margin_z: int = DEFAULT_MARGIN_Z,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run final combined DataLoader smoke test + disclosure audit across ALL 3 `v12` Stage-2 `.tar` archives."""
    expected = [out_dir / t for t in STAGE2_TARS]
    for p in expected:
        if not p.is_file():
            raise FileNotFoundError(f"Missing expected Stage-2 archive: {p}")

    disc_csv = out_dir / "v12_stage2_disclosure.csv"
    ver = TrainingRegionLogger.verify_log_file(disc_csv, config_path=config_path)
    if int(ver["violations"]) != 0:
        raise RuntimeError(f"Final Stage-2 disclosure audit failed: {ver}")
    for sc in ver["by_scroll"]:
        if sc in V12_STAGE2_BANNED_SCROLLS:
            raise ReservedRegionViolationError(f"FATAL: banned scroll {sc!r} found in {disc_csv}!")

    smoke_all = run_dataloader_smoke(expected, margin_z=margin_z, max_batches=16, config_path=config_path)

    rep_json = out_dir / "build_report.json"
    rep = json.loads(rep_json.read_text(encoding="utf-8")) if rep_json.is_file() else {}
    rep["final_combined_smoke"] = smoke_all
    rep["final_disclosure_verification"] = ver
    rep["ALL_PASSED"] = True
    rep["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[final-smoke-s2 ALL PASSED] {json.dumps(smoke_all, indent=2)}", flush=True)
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Vesuvius 2027 v12 Stage-2 Quarantined Legal GP + 1451 Shard Builder & Verifier (LPAI)")
    ap.add_argument("--py-overlay", default="")
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_meta = sub.add_parser("prepare-meta")
    p_meta.add_argument("--w23-dreamskid", type=Path, default=Path("data/dreamskid"))
    p_meta.add_argument("--eval-crops-dir", type=Path, default=Path("data/eval_crops"))
    p_meta.add_argument("--pherc1451-dir", type=Path, default=Path("data/eval_crops/pherc1451"))
    p_meta.add_argument("--out-dir", type=Path, default=Path("data/v12_stage2_gp_shards"))
    p_meta.add_argument("--margin-z", type=int, default=DEFAULT_MARGIN_Z)

    p_pack = sub.add_parser("pack-and-verify")
    p_pack.add_argument("--out-dir", type=Path, default=Path("data/v12_stage2_gp_shards"))
    p_pack.add_argument("--tar-name", required=True)
    p_pack.add_argument("--staging-dir", type=Path, required=True)
    p_pack.add_argument("--nestor-ckpt", type=Path, default=Path("weights/nestor_d1.safetensors"))
    p_pack.add_argument("--focus-ckpt", type=Path, default=Path("weights/autofocus3d_v2.pt"))
    p_pack.add_argument("--margin-z", type=int, default=DEFAULT_MARGIN_Z)
    p_pack.add_argument("--keep-staging", action="store_true")

    p_fin = sub.add_parser("final-smoke")
    p_fin.add_argument("--out-dir", type=Path, default=Path("data/v12_stage2_gp_shards"))
    p_fin.add_argument("--margin-z", type=int, default=DEFAULT_MARGIN_Z)

    args = ap.parse_args(argv)
    if args.cmd == "prepare-meta":
        prepare_stage2_meta(
            w23_dreamskid=args.w23_dreamskid,
            eval_crops_dir=args.eval_crops_dir,
            pherc1451_dir=args.pherc1451_dir,
            out_dir=args.out_dir,
            margin_z=args.margin_z,
            config_path=args.config,
        )
    elif args.cmd == "pack-and-verify":
        pack_and_verify_tar(
            out_dir=args.out_dir,
            tar_name=args.tar_name,
            staging_dir=args.staging_dir,
            nestor_ckpt=args.nestor_ckpt,
            focus_ckpt=args.focus_ckpt,
            margin_z=args.margin_z,
            cleanup_staging=not args.keep_staging,
            config_path=args.config,
        )
    elif args.cmd == "final-smoke":
        run_final_smoke(out_dir=args.out_dir, margin_z=args.margin_z, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
