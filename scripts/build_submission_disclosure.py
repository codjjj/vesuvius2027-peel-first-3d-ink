#!/usr/bin/env python3
"""Unified Competition Training-Coordinate Disclosure Merger for Vesuvius Challenge 2027.

Consolidates ALL training disclosure CSVs across the full `v10` / `v11` / `v12` stack:
  - Ink & blank-papyrus corpora (`--ink-csvs`, e.g. `training_disclosure_v4_master.csv`,
    `training_disclosure_w18.csv`)
  - Surface / M7 multi-sheet corpora (`--m7-csv`, e.g. `training_disclosure_m7_vctomo_597.csv`)
  - Per-run training disclosures (`--run-disclosure-csvs`, e.g. `training_disclosure_run.csv`
    emitted by `train_nestor_af_lpai.py` / `train_autofocus3d_v3_lpai.py`)
  - Upstream pretrained checkpoint legal GP coordinates (`--upstream-csvs`, e.g.
    `config/upstream_kalamos_s_a_gp_sheets_59.csv` for `kalamos_s_a` / `ka_v4_w35`)

Normalizes & deduplicates exact `(corpus_role, scroll_id, volume_id, reconstruction, level,
x0, x1, y0, y1, z0, z1, source_tar, shard_id)` rows into ONE competition-ready CSV
(`training_disclosure_v12_unified.csv` or `training_disclosure_v10_unified.csv`) +
machine-readable summary JSON, stripping any internal filesystem prefixes from
`source_tar` / `shard_id` for clean public submission.

Fail-Closed Compliance Firewalls (100% of rows verified before writing output):
  1. `reserved_guard.assert_crop_allowed(..., level=level, margin_z=margin_z)` across ALL
     13 eligible GP2027 scrolls (including `20261223* vctomo` cross-scan physical z-mapping
     and `level > 0` pyramid scaling!).
  2. Strict zero-leak guard for held-out unseen dev scrolls (`PHerc1447`, `PHerc1451`) and
     the virgin 3-scroll lockbox (`PHerc0306B`, `PHerc0846A`, `PHerc0846B`).
  3. Strict `PHerc0800` blank-eval moat firewall (`[11500, 14000)` level-0 Z strictly blocked).
  4. Reports tightest `margin_below_reserved_level0` per eligible GP2027 scroll.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius3d.data.harvest_shards import (
    PHERC0800_BLANK_EXCLUDE_Z_RANGES,
    ValidationLeakageError,
    canonicalize_any_scroll,
)
from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    assert_crop_allowed,
    is_eligible_scroll,
    load_eligible_scrolls,
)

# Strict held-out unseen dev + virgin 3-scroll lockbox scrolls (v10/v11 default: NEVER allowed in train split!)
STRICT_HELDOUT_AND_LOCKBOX_SCROLLS = frozenset({
    "PHerc1447",
    "PHerc1451",
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
})

# Stage-2 legal lower-2/3 GP corpus mode (opt-in `--allow-legal-gp-stage2-scrolls`):
# permits legal lower-2/3 non-reserved PHerc1447/PHerc1451 training shards (plus inherited v10
# v4_master_legal lower-2/3 PHerc0358 consensus rows at margin >= 512 vx; all v12 Stage-2 runs
# independently hold out PHerc0358 with 0 run_disclosure rows) while keeping the 3-scroll Lockbox
# (0306B/0846A/0846B), PHerc0800 blank moat, and ALL 13 GP reserved thirds strictly blocked fail-closed!
STRICT_STAGE2_LOCKBOX_SCROLLS = frozenset({
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
})

# v13 Peel-Native legal lower-2/3 GP corpus mode (opt-in `--allow-legal-gp-v13-scrolls`):
# identical to Stage-2 mode EXCEPT permits non-eligible scroll PHerc0841 peeled shards from
# `v13_peeled_ink_dual.tar` (`v13ink_0841_*`, 810 shards; PHerc0841 is NOT one of the 13 eligible
# GP2027 scrolls), while keeping Lockbox (0306B/0846A/0846B), PHerc0800 blank moat, PHerc0358 in
# run_disclosure, w058/forrest_unwrap shards, and ALL 13 GP reserved thirds strictly fail-closed!
STRICT_V13_LOCKBOX_SCROLLS = STRICT_STAGE2_LOCKBOX_SCROLLS

UNIFIED_DEDUP_KEY_COLS: Tuple[str, ...] = (
    "corpus_role",
    "scroll_id",
    "volume_id",
    "reconstruction",
    "level",
    "x0",
    "x1",
    "y0",
    "y1",
    "z0",
    "z1",
    "source_tar",
    "shard_id",
)

UNIFIED_CSV_FIELDNAMES: Tuple[str, ...] = (
    "corpus_role",
    "scroll_id",
    "scroll",
    "volume_id",
    "reconstruction",
    "level",
    "margin_z",
    "x0",
    "x1",
    "y0",
    "y1",
    "z0",
    "z1",
    "z0_level0",
    "z1_level0",
    "padded_z1_level0",
    "is_eligible_scroll",
    "z_reserved_start_level0",
    "margin_below_reserved_level0",
    "source_tar",
    "shard_id",
    "split",
    "source_disclosure_file",
)


def _parse_int_required(val: Any, field: str, ctx: str) -> int:
    if val is None or str(val).strip() == "":
        raise ValueError(f"Missing required integer field {field!r} in {ctx}")
    s = str(val).strip()
    try:
        iv = int(s)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {field!r}={val!r} in {ctx}") from exc
    return iv


def _parse_int_optional(val: Any, field: str, ctx: str) -> Optional[int]:
    if val is None or str(val).strip() == "":
        return None
    return _parse_int_required(val, field, ctx)


def _parse_level_strict(val: Any, ctx: str) -> int:
    if val is None or str(val).strip() == "":
        return 0
    s = str(val).strip()
    if s.lower() in ("true", "false"):
        raise ReservedRegionViolationError(f"Boolean level={val!r} rejected fail-closed in {ctx}")
    try:
        iv = int(s)
    except ValueError as exc:
        raise ReservedRegionViolationError(f"Non-integer level={val!r} rejected fail-closed in {ctx}") from exc
    if iv < 0 or iv > 16:
        raise ReservedRegionViolationError(f"Out-of-range level={iv} (must be 0..16) in {ctx}")
    return iv


def _sanitize_basename(raw: str) -> str:
    """Strip any local or cluster directory path so public disclosure CSVs contain basenames only."""
    s = str(raw or "").strip()
    if not s:
        return ""
    # Handle tar::member notation from TarShardRef paths
    if "::" in s:
        left = s.split("::", 1)[0].strip()
        return Path(left).name if ("/" in left or "\\" in left) else left
    # Keep dataset slugs like "domenicor046/reader-v2-labels" or "Qualzz20/ATLAS-15k@fabd0c5" intact
    # while stripping absolute filesystem paths ("/...") or relative "./" paths ending in .tar/.npz/.csv
    if s.startswith("/") or s.startswith("./") or s.startswith("../") or "\\" in s:
        return Path(s.replace("\\", "/")).name
    return s


def _infer_reconstruction(
    volume_id: str,
    *,
    volume_s3_url: str = "",
    source_tar: str = "",
    source_dataset: str = "",
    tag: str = "",
) -> str:
    vid = str(volume_id or "").strip()
    blob = " ".join((vid, volume_s3_url, source_tar, source_dataset, tag)).lower()
    if vid.startswith("20261223") or "vctomo" in blob:
        return "vctomo_20261223"
    if vid.startswith("2025"):
        return "nabu_2025"
    if vid.startswith("2026"):
        return "alt_2026"
    if not vid:
        return "fragment_or_legacy"
    return f"vol_{vid[:8]}"


def _extract_source_tar_and_shard_id(row: Dict[str, Any], csv_path: Path) -> Tuple[str, str]:
    raw_shard_path = str(row.get("shard_path") or "").strip()
    raw_source_tar = str(row.get("source_tar") or row.get("source_archive") or "").strip()
    raw_source_ds = str(row.get("source_dataset") or "").strip()
    raw_shard_id = str(row.get("shard_id") or row.get("tag") or "").strip()

    # Extract source_tar cleanly (no cluster paths!)
    source_tar = ""
    if raw_source_tar:
        source_tar = _sanitize_basename(raw_source_tar)
    elif raw_shard_path:
        source_tar = _sanitize_basename(raw_shard_path)
    elif raw_source_ds:
        # e.g. "w18_dreamskid_vctomo_subpix.tar:human" -> "w18_dreamskid_vctomo_subpix.tar"
        head = raw_source_ds.split(":", 1)[0].strip()
        source_tar = _sanitize_basename(head) if head.endswith((".tar", ".tgz", ".tar.gz")) else raw_source_ds
    else:
        source_tar = csv_path.name

    # Extract shard_id cleanly
    shard_id = ""
    if raw_shard_id:
        shard_id = _sanitize_basename(raw_shard_id)
    elif "::" in raw_shard_path:
        shard_id = _sanitize_basename(raw_shard_path.split("::", 1)[1])
    elif raw_shard_path:
        shard_id = _sanitize_basename(raw_shard_path)
    else:
        shard_id = ""

    return source_tar, shard_id


def _normalize_and_validate_row(
    row: Dict[str, Any],
    *,
    corpus_role: str,
    csv_path: Path,
    row_num: int,
    config_path: Optional[Path] = None,
    blocked_scrolls: frozenset[str] = STRICT_HELDOUT_AND_LOCKBOX_SCROLLS,
    allow_v13_peeled_0841: bool = False,
) -> Dict[str, Any]:
    ctx = f"{csv_path.name}:row#{row_num}"
    raw_scroll = str(row.get("scroll_id") or row.get("scroll") or "").strip()
    if not raw_scroll:
        raise ValueError(f"Missing scroll/scroll_id in {ctx}")
    scroll_id = canonicalize_any_scroll(raw_scroll)

    split = str(row.get("split") or "train").strip().lower() or "train"
    volume_id = str(row.get("volume_id") or "").strip()
    level = _parse_level_strict(row.get("level"), ctx)
    margin_z = _parse_int_optional(row.get("margin_z"), "margin_z", ctx)
    margin_z = 0 if margin_z is None else int(margin_z)
    if margin_z < 0:
        raise ReservedRegionViolationError(f"Negative margin_z={margin_z} rejected in {ctx}")

    raw_z0 = str(row.get("z0") if row.get("z0") is not None else "").strip()
    raw_z1 = str(row.get("z1") if row.get("z1") is not None else "").strip()
    if raw_z0 == "" and raw_z1 == "" and not is_eligible_scroll(scroll_id, config_path=config_path):
        # Pre-cropped 2D non-GP shards (e.g. domenicor046/reader-v2-labels `v2rv2_*`) have no global CT z bbox;
        # normalize strictly for non-eligible scrolls to (0, 1) matching compile_v4_master_disclosure.py,
        # while remaining 100% fail-closed on missing z0/z1 for ALL 13 eligible GP2027 scrolls!
        z0, z1 = 0, 1
    else:
        z0 = _parse_int_required(row.get("z0"), "z0", ctx)
        z1 = _parse_int_required(row.get("z1"), "z1", ctx)
    y0 = _parse_int_optional(row.get("y0"), "y0", ctx)
    y1 = _parse_int_optional(row.get("y1"), "y1", ctx)
    x0 = _parse_int_optional(row.get("x0"), "x0", ctx)
    x1 = _parse_int_optional(row.get("x1"), "x1", ctx)

    # 1. Fail-closed Reserved-Z Firewall (handles all 13 GP2027 scrolls, cross-scan 20261223 mapping, and level>0!)
    rec = assert_crop_allowed(
        scroll=scroll_id,
        volume_id=volume_id or None,
        z0=z0,
        z1=z1,
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        margin_z=margin_z,
        level=level,
        config_path=config_path,
    )

    # 2. Fail-closed held-out dev (`PHerc1447`, `PHerc1451`) & virgin 3-scroll lockbox (`0306B`, `0846A`, `0846B`) guard
    if split == "train" and scroll_id in blocked_scrolls:
        raise ValidationLeakageError(
            f"DISCLOSURE FIREWALL BLOCKED: train row in {ctx} references held-out/lockbox scroll {scroll_id!r}"
        )

    # 3. Fail-closed PHerc0800 blank-eval moat [11500, 14000) guard (level-0 coordinates, including margin_z!)
    z0_l0 = int(rec["z0_level0"])
    z1_l0 = int(rec["z1_level0"])
    padded_z1_l0 = int(rec["padded_z1_level0"])
    if split == "train" and scroll_id == "PHerc0800":
        for moat_lo, moat_hi in PHERC0800_BLANK_EXCLUDE_Z_RANGES:
            if z1_l0 > moat_lo and z0_l0 < moat_hi:
                raise ValidationLeakageError(
                    f"DISCLOSURE FIREWALL BLOCKED: PHerc0800 train row in {ctx} z_level0=[{z0_l0}, {z1_l0}) "
                    f"overlaps blank-eval moat [{moat_lo}, {moat_hi})"
                )

    source_tar, shard_id = _extract_source_tar_and_shard_id(row, csv_path)
    # 3b. In Stage-2 / v13 mode, enforce that per-run disclosures NEVER include PHerc0358,
    #     PHerc1447 w058, or excluded forrest_pherc1447_unwrap shards (while inherited v10
    #     v4_master_legal `corpus_role == "ink"` legal lower-2/3 PHerc0358 rows remain allowed).
    #     In v12 Stage-2 mode, PHerc0841 is also blocked in run_disclosure; in v13 mode
    #     (`allow_v13_peeled_0841=True`), non-eligible PHerc0841 is allowed ONLY for explicitly
    #     peeled `v13ink_0841_*` shards from `v13_peeled_ink_dual.tar`.
    if split == "train" and corpus_role == "run_disclosure" and blocked_scrolls == STRICT_STAGE2_LOCKBOX_SCROLLS:
        low_sid = shard_id.lower()
        if scroll_id == "PHerc0358":
            raise ValidationLeakageError(
                f"STAGE-2 RUN DISCLOSURE FIREWALL BLOCKED: run_disclosure row in {ctx} references excluded scroll {scroll_id!r}"
            )
        if scroll_id == "PHerc0841":
            is_v13_peeled = allow_v13_peeled_0841 and (
                "v13ink_0841_" in low_sid or source_tar == "v13_peeled_ink_dual.tar"
            )
            if not is_v13_peeled:
                raise ValidationLeakageError(
                    f"STAGE-2 RUN DISCLOSURE FIREWALL BLOCKED: run_disclosure row in {ctx} references excluded scroll {scroll_id!r}"
                )
        if (
            "w33_1447_w058" in low_sid
            or "w33_1447_unw" in low_sid
            or "w33_0358_" in low_sid
            or "v13ink_1447_w058" in low_sid
            or "v13ink_0358" in low_sid
        ):
            raise ValidationLeakageError(
                f"STAGE-2 RUN DISCLOSURE FIREWALL BLOCKED: run_disclosure row in {ctx} references excluded shard {shard_id!r}"
            )
    reconstruction = str(row.get("reconstruction") or "").strip() or _infer_reconstruction(
        volume_id,
        volume_s3_url=str(row.get("volume_s3_url") or ""),
        source_tar=source_tar,
        source_dataset=str(row.get("source_dataset") or ""),
        tag=str(row.get("tag") or ""),
    )

    return {
        "corpus_role": str(corpus_role),
        "scroll_id": scroll_id,
        "scroll": scroll_id,
        "volume_id": volume_id,
        "reconstruction": reconstruction,
        "level": level,
        "margin_z": margin_z,
        "x0": "" if x0 is None else x0,
        "x1": "" if x1 is None else x1,
        "y0": "" if y0 is None else y0,
        "y1": "" if y1 is None else y1,
        "z0": z0,
        "z1": z1,
        "z0_level0": z0_l0,
        "z1_level0": z1_l0,
        "padded_z1_level0": padded_z1_l0,
        "is_eligible_scroll": bool(rec["is_eligible_scroll"]),
        "z_reserved_start_level0": "" if rec["z_reserved_start_level0"] is None else int(rec["z_reserved_start_level0"]),
        "margin_below_reserved_level0": (
            "" if rec["margin_below_reserved_level0"] is None else int(rec["margin_below_reserved_level0"])
        ),
        "source_tar": source_tar,
        "shard_id": shard_id,
        "split": split,
        "source_disclosure_file": csv_path.name,
    }


def _dedup_key(norm_row: Dict[str, Any]) -> Tuple[Any, ...]:
    return tuple(norm_row[k] for k in UNIFIED_DEDUP_KEY_COLS)


def merge_submission_disclosures(
    *,
    ink_csvs: Sequence[Path] = (),
    m7_csvs: Sequence[Path] = (),
    run_disclosure_csvs: Sequence[Path] = (),
    upstream_csvs: Sequence[Path] = (),
    out_csv: Optional[Path] = None,
    out_summary_json: Optional[Path] = None,
    config_path: Optional[Path] = None,
    blocked_scrolls: frozenset[str] = STRICT_HELDOUT_AND_LOCKBOX_SCROLLS,
    allow_v13_peeled_0841: bool = False,
) -> Dict[str, Any]:
    """Merge, deduplicate, and fail-closed validate all training disclosure CSVs."""
    inputs: List[Tuple[str, Path]] = []
    for role, paths in (
        ("ink", ink_csvs),
        ("surface_m7", m7_csvs),
        ("run_disclosure", run_disclosure_csvs),
        ("upstream", upstream_csvs),
    ):
        for p in paths:
            p_obj = Path(p)
            if not p_obj.is_file():
                raise FileNotFoundError(f"Missing {role} disclosure CSV: {p_obj}")
            inputs.append((role, p_obj))

    if not inputs:
        raise ValueError(
            "At least one disclosure CSV must be supplied (--ink-csvs, --m7-csv, --run-disclosure-csvs, or --upstream-csvs)"
        )

    # Validate config loads cleanly up front
    elig_cfg = load_eligible_scrolls(config_path)
    gp13_scrolls = sorted(elig_cfg["scrolls"].keys())

    dedup_map: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    per_input_stats: List[Dict[str, Any]] = []
    raw_rows_total = 0
    duplicates_dropped = 0

    for role, csv_p in inputs:
        n_file_rows = 0
        n_file_dups = 0
        roles_seen: set[str] = set()
        with csv_p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ValueError(f"Empty disclosure CSV (no header): {csv_p}")
            for row_num, raw_row in enumerate(reader, start=2):
                effective_role = (
                    (str(raw_row.get("corpus_role") or "").strip() or "upstream")
                    if role == "upstream"
                    else role
                )
                roles_seen.add(effective_role)
                norm = _normalize_and_validate_row(
                    raw_row,
                    corpus_role=effective_role,
                    csv_path=csv_p,
                    row_num=row_num,
                    config_path=config_path,
                    blocked_scrolls=blocked_scrolls,
                    allow_v13_peeled_0841=allow_v13_peeled_0841,
                )
                n_file_rows += 1
                raw_rows_total += 1
                dk = _dedup_key(norm)
                prev = dedup_map.get(dk)
                if prev is not None:
                    n_file_dups += 1
                    duplicates_dropped += 1
                    # Keep the more conservative (larger) margin_z record if identical region is repeated
                    if int(norm["margin_z"]) > int(prev["margin_z"]):
                        dedup_map[dk] = norm
                else:
                    dedup_map[dk] = norm
        if n_file_rows == 0:
            raise ValueError(f"Disclosure CSV has header but 0 data rows: {csv_p}")
        per_input_stats.append({
            "corpus_role": next(iter(roles_seen)) if len(roles_seen) == 1 else role,
            "file": csv_p.name,
            "raw_rows": n_file_rows,
            "duplicates_in_merge": n_file_dups,
        })

    # Deterministic sorted output
    unified_rows = sorted(
        dedup_map.values(),
        key=lambda r: (
            r["corpus_role"],
            r["scroll_id"],
            r["volume_id"],
            int(r["level"]),
            int(r["z0"]),
            int(r["z1"]),
            str(r["shard_id"]),
            str(r["source_tar"]),
        ),
    )

    # Atomic write unified CSV
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = out_csv.with_name(f".{out_csv.name}.{os.getpid()}.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(UNIFIED_CSV_FIELDNAMES))
            writer.writeheader()
            writer.writerows(unified_rows)
        os.replace(tmp_csv, out_csv)

    # Compute rich compliance summary & tightest z-margin per GP2027 scroll (broken down per volume
    # so scrolls with multiple reconstructions never mix max_padded_z1 and z_reserved_start across volumes!)
    by_role = Counter(r["corpus_role"] for r in unified_rows)
    by_recon = Counter(r["reconstruction"] for r in unified_rows)
    by_scroll: Dict[str, Dict[str, Any]] = {}
    gp_margins: Dict[str, Dict[str, Any]] = {}

    for r in unified_rows:
        sc = r["scroll_id"]
        ent = by_scroll.setdefault(
            sc,
            {
                "rows": 0,
                "is_eligible_gp_scroll": bool(r["is_eligible_scroll"]),
                "corpus_roles": set(),
                "volumes": set(),
                "reconstructions": set(),
                "min_z0_level0": None,
                "max_z1_level0": None,
                "max_padded_z1_level0": None,
                "z_reserved_start_level0": None,
                "tightest_margin_below_reserved_level0": None,
                "tightest_volume_id": None,
                "by_volume": {},
            },
        )
        ent["rows"] += 1
        ent["corpus_roles"].add(r["corpus_role"])
        vid = r["volume_id"] or "<unspecified>"
        if r["volume_id"]:
            ent["volumes"].add(r["volume_id"])
        ent["reconstructions"].add(r["reconstruction"])
        z0_l0 = int(r["z0_level0"])
        z1_l0 = int(r["z1_level0"])
        pz1_l0 = int(r["padded_z1_level0"])
        ent["min_z0_level0"] = z0_l0 if ent["min_z0_level0"] is None else min(ent["min_z0_level0"], z0_l0)
        ent["max_z1_level0"] = z1_l0 if ent["max_z1_level0"] is None else max(ent["max_z1_level0"], z1_l0)

        vent = ent["by_volume"].setdefault(
            vid,
            {
                "rows": 0,
                "corpus_roles": set(),
                "reconstructions": set(),
                "min_z0_level0": None,
                "max_z1_level0": None,
                "max_padded_z1_level0": None,
                "z_reserved_start_level0": None,
                "tightest_margin_below_reserved_level0": None,
            },
        )
        vent["rows"] += 1
        vent["corpus_roles"].add(r["corpus_role"])
        vent["reconstructions"].add(r["reconstruction"])
        vent["min_z0_level0"] = z0_l0 if vent["min_z0_level0"] is None else min(vent["min_z0_level0"], z0_l0)
        vent["max_z1_level0"] = z1_l0 if vent["max_z1_level0"] is None else max(vent["max_z1_level0"], z1_l0)
        vent["max_padded_z1_level0"] = (
            pz1_l0 if vent["max_padded_z1_level0"] is None else max(vent["max_padded_z1_level0"], pz1_l0)
        )
        if r["is_eligible_scroll"] and r["margin_below_reserved_level0"] != "":
            m_vx = int(r["margin_below_reserved_level0"])
            zr_vx = int(r["z_reserved_start_level0"])
            vent["z_reserved_start_level0"] = (
                zr_vx if vent["z_reserved_start_level0"] is None else min(vent["z_reserved_start_level0"], zr_vx)
            )
            vent["tightest_margin_below_reserved_level0"] = (
                m_vx
                if vent["tightest_margin_below_reserved_level0"] is None
                else min(vent["tightest_margin_below_reserved_level0"], m_vx)
            )
            if (
                ent["tightest_margin_below_reserved_level0"] is None
                or m_vx < ent["tightest_margin_below_reserved_level0"]
            ):
                ent["tightest_margin_below_reserved_level0"] = m_vx
                ent["tightest_volume_id"] = vid
                ent["z_reserved_start_level0"] = zr_vx
                ent["max_padded_z1_level0"] = pz1_l0
        elif not r["is_eligible_scroll"]:
            ent["max_padded_z1_level0"] = (
                pz1_l0 if ent["max_padded_z1_level0"] is None else max(ent["max_padded_z1_level0"], pz1_l0)
            )

    for sc, ent in by_scroll.items():
        ent["corpus_roles"] = sorted(ent["corpus_roles"])
        ent["volumes"] = sorted(ent["volumes"])
        ent["reconstructions"] = sorted(ent["reconstructions"])
        clean_vols: Dict[str, Dict[str, Any]] = {}
        for vid, vent in sorted(ent["by_volume"].items()):
            vent["corpus_roles"] = sorted(vent["corpus_roles"])
            vent["reconstructions"] = sorted(vent["reconstructions"])
            clean_vols[vid] = vent
        ent["by_volume"] = clean_vols
        if ent["tightest_volume_id"] is not None and ent["tightest_volume_id"] in clean_vols:
            tv = clean_vols[ent["tightest_volume_id"]]
            ent["max_padded_z1_level0"] = tv["max_padded_z1_level0"]
            ent["z_reserved_start_level0"] = tv["z_reserved_start_level0"]

    for gp_sc in gp13_scrolls:
        if gp_sc in by_scroll:
            ent = by_scroll[gp_sc]
            gp_margins[gp_sc] = {
                "rows": ent["rows"],
                "corpus_roles": ent["corpus_roles"],
                "volumes": ent["volumes"],
                "tightest_volume_id": ent["tightest_volume_id"],
                "min_z0_level0": ent["min_z0_level0"],
                "max_z1_level0": ent["max_z1_level0"],
                "max_padded_z1_level0": ent["max_padded_z1_level0"],
                "z_reserved_start_level0": ent["z_reserved_start_level0"],
                "tightest_margin_below_reserved_level0": ent["tightest_margin_below_reserved_level0"],
                "by_volume": ent["by_volume"],
            }
        else:
            gp_margins[gp_sc] = {"rows": 0, "tightest_margin_below_reserved_level0": None, "by_volume": {}}

    summary = {
        "schema": "vesuvius3d.unified_submission_disclosure.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "PASSED": True,
        "out_csv": str(out_csv.name) if out_csv is not None else None,
        "input_files_count": len(inputs),
        "raw_rows_read": raw_rows_total,
        "duplicates_deduped": duplicates_dropped,
        "unified_rows": len(unified_rows),
        "reserved_violations": 0,
        "heldout_and_lockbox_leaks": 0,
        "blocked_scrolls": sorted(blocked_scrolls),
        "pherc0800_moat_hits": 0,
        "by_corpus_role": dict(sorted(by_role.items())),
        "by_reconstruction": dict(sorted(by_recon.items())),
        "eligible_gp2027_tightest_margins": gp_margins,
        "by_scroll": dict(sorted(by_scroll.items())),
        "per_input_file": per_input_stats,
    }

    if out_summary_json is not None:
        out_summary_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = out_summary_json.with_name(f".{out_summary_json.name}.{os.getpid()}.tmp")
        tmp_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_json, out_summary_json)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Merge, deduplicate, and fail-closed verify competition training disclosures into one unified CSV."
    )
    ap.add_argument(
        "--ink-csvs",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        help="Ink / blank-papyrus training disclosure CSV(s)",
    )
    ap.add_argument(
        "--m7-csv",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        help="Surface / M7 training disclosure CSV(s)",
    )
    ap.add_argument(
        "--run-disclosure-csvs",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        help="Per-run training_disclosure_run.csv file(s)",
    )
    ap.add_argument(
        "--upstream-csvs",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        help="Upstream pretrained checkpoint legal GP training-coordinate disclosure CSV(s) (e.g. config/upstream_kalamos_s_a_gp_sheets_59.csv)",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        required=True,
        help="Output path for unified competition disclosure CSV",
    )
    ap.add_argument(
        "--out-summary-json",
        type=Path,
        required=True,
        help="Output path for unified disclosure audit summary JSON",
    )
    ap.add_argument("--config", type=Path, default=None, help="Optional path to configs/eligible_scrolls.json")
    ap.add_argument(
        "--allow-legal-gp-stage2-scrolls",
        action="store_true",
        help=(
            "Opt-in Stage-2 legal lower-2/3 GP disclosure mode: allow legal non-reserved PHerc1447 (w060) / "
            "PHerc1451 / Stage-2 GP lower-2/3 rows and inherited v10 v4_master_legal (corpus_role='ink') "
            "legal lower-2/3 PHerc0358 rows, while keeping Lockbox (0306B/0846A/0846B), PHerc0800 moat, "
            "v12 run_disclosure exclusions (PHerc0358, PHerc0841, w33_1447_w058, w33_1447_unw), and ALL 13 "
            "GP reserved thirds strictly fail-closed."
        ),
    )
    ap.add_argument(
        "--allow-legal-gp-v13-scrolls",
        action="store_true",
        help=(
            "Opt-in v13 Peel-Native legal lower-2/3 GP disclosure mode: extends --allow-legal-gp-stage2-scrolls "
            "to also permit non-eligible scroll PHerc0841 peeled shards (`v13ink_0841_*` from "
            "`v13_peeled_ink_dual.tar`), while keeping Lockbox (0306B/0846A/0846B), PHerc0800 moat, "
            "PHerc0358 in run_disclosure, w058/forrest_unwrap shards, and ALL 13 GP reserved thirds strictly fail-closed."
        ),
    )
    args = ap.parse_args(argv)

    use_stage2 = bool(args.allow_legal_gp_stage2_scrolls or args.allow_legal_gp_v13_scrolls)
    blocked = STRICT_STAGE2_LOCKBOX_SCROLLS if use_stage2 else STRICT_HELDOUT_AND_LOCKBOX_SCROLLS
    summary = merge_submission_disclosures(
        ink_csvs=args.ink_csvs,
        m7_csvs=args.m7_csv,
        run_disclosure_csvs=args.run_disclosure_csvs,
        upstream_csvs=args.upstream_csvs,
        out_csv=args.out_csv,
        out_summary_json=args.out_summary_json,
        config_path=args.config,
        blocked_scrolls=blocked,
        allow_v13_peeled_0841=bool(args.allow_legal_gp_v13_scrolls),
    )
    print(
        f"[disclosure-merger] PASSED={summary['PASSED']} | inputs={summary['input_files_count']} "
        f"raw_rows={summary['raw_rows_read']} deduped={summary['duplicates_deduped']} "
        f"unified_rows={summary['unified_rows']} by_role={summary['by_corpus_role']}",
        flush=True,
    )
    print("[disclosure-merger] Tightest level-0 Z margin below reserved third per eligible GP2027 scroll:", flush=True)
    for gp_sc, info in sorted(summary["eligible_gp2027_tightest_margins"].items()):
        if info["rows"] == 0:
            print(f"  {gp_sc}: 0 training rows (100% untouched)", flush=True)
        else:
            print(
                f"  {gp_sc}: rows={info['rows']:4d} | roles={info['corpus_roles']} | "
                f"z_l0=[{info['min_z0_level0']}, {info['max_z1_level0']}] (padded_max={info['max_padded_z1_level0']}) | "
                f"z_res={info['z_reserved_start_level0']} | tightest_margin=+{info['tightest_margin_below_reserved_level0']} vx",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
