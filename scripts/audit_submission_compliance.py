#!/usr/bin/env python3
"""Master Mandatory Competition Disclosure & Compliance Auditor for Vesuvius Challenge 2027.

Verifies EVERY training disclosure CSV, weight manifest, and training run config on PFS
before any checkpoint is promoted to final submission:
  1. Audits every `training_regions*.csv` under `--pfs-shards-root` via
     `ReservedZGuard` (`TrainingRegionLogger.verify_log_file`) -> MUST have `0` violations!
  2. Verifies ZERO held-out validation scrolls (`PHerc0841`, `PHerc1447`, `PHerc0846A/B`,
     `PHerc0211`, `PHerc0306B`, `PHerc0826`, `PHerc0800_blank`) leaked into any `split == "train"` row!
  3. Verifies ZERO disqualified weights (`reader-v5`, `kalamos_l`, `WSM-v1`) or forbidden
     diagnostic volumes (`yupengtang/vesuvius-3d-ink`, `ink96`) appear in any training run config!
  4. Consolidates all verified training regions into a single competition-ready
     `training_disclosure_master.csv` + `training_disclosure_summary.json`!
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius3d.data.harvest_shards import (
    HELD_OUT_DEV_SCROLLS,
    PHERC0800_BLANK_EXCLUDE_Z_RANGES,
    canonicalize_any_scroll,
)
from vesuvius3d.reserved_guard import (
    ReservedRegionViolationError,
    TrainingRegionLogger,
    assert_crop_allowed,
    is_eligible_scroll,
)

# Zero-torch canonical 21-marker forbidden blocklist (synced 1-to-1 with
# vesuvius3d.pipeline.roster_builder.FORBIDDEN_CKPT_MARKERS; locked by tests/test_release_packaging.py).
FORBIDDEN_MARKERS: Tuple[str, ...] = (
    "reader-v5",
    "reader_v5",
    "kalamos_l",
    "kalamos-l",
    "winding_surface_model_v1",
    "wsm_v1",
    "wsm-v1",
    "yupengtang/vesuvius-3d-ink",
    "ink96-im1",
    "native.safetensors",
    "paranke/vesuvius-surface-model-v2",
    "vesuvius-surface-model-v2",
    "vesuvius_surface_model_v2",
    "dinovol_v3_9.6um",
    "dinovol-v3-9.6um",
    "dinovol_v3",
    "dinovol-v3",
    "dinovol_9.6um",
    "dinovol-9.6um",
    "vesuvius-hard-negatives",
    "vesuvius_hard_negatives",
)

# Primary-source audited SAFE_FOR_KD ParankeResUNet3D ink teachers (completely distinct from
# permanently BANNED `paranke/vesuvius-surface-model-v2`!):
#   - 0 GP2027 training pixels, 0 overlap with PHerc1447 / PHerc1451 / lockbox (0306B/0846A/0846B)
#   - Weights & training data CC-BY-NC-4.0 (explicitly allowed for 3D Ink Prize), code MIT
SAFE_FOR_KD_TEACHERS: Dict[str, Dict[str, Any]] = {
    "studio_multiscroll_cpt_ema.safetensors": {
        "verdict": "SAFE_FOR_KD",
        "sha256": "ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5",
        "upstream_repo": "paranke/vesuvius-studio-multiscroll-cpt-20261023",
        "revision": "850062aad84a0fe61111f46ee0c564c250a0809b",
        "revision_short": "850062aad84a",
        "license": "CC-BY-NC-4.0",
        "grand_prize_reserved_overlap": False,
    },
    "studio_softloss_ema.safetensors": {
        "verdict": "SAFE_FOR_KD",
        "sha256": "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90",
        "upstream_repo": "paranke/vesuvius-studio-multiscroll-cpt-20261023",
        "revision": "850062aad84a0fe61111f46ee0c564c250a0809b",
        "revision_short": "850062aad84a",
        "license": "CC-BY-NC-4.0",
        "grand_prize_reserved_overlap": False,
    },
    "expanded9_model.safetensors": {
        "verdict": "SAFE_FOR_KD",
        "sha256": "4865e1133e85be5943da8f2cd64afcf9fcfb1407d23a8624d8f7f44a6bee80da",
        "upstream_repo": "paranke/vesuvius-expanded9-resunet",
        "revision": "c5ee0a187a8295542533ec04dfb52cec86609820",
        "revision_short": "c5ee0a187a82",
        "license": "CC-BY-NC-4.0",
        "grand_prize_reserved_overlap": False,
    },
    "paranke_thin15_w96.safetensors": {
        "verdict": "SAFE_FOR_KD",
        "sha256": "4089ad2641f607cf6704d26b32f7cee17c85336938de70e3ac6b45907e41632f",
        "upstream_repo": "paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011",
        "revision": "0c37f75ad6091f03fed2f1c7fdda9f292470fb79",
        "revision_short": "0c37f75ad609",
        "license": "CC-BY-NC-4.0",
        "grand_prize_reserved_overlap": False,
    },
}

_SAFE_KD_BY_SHA256: Dict[str, Tuple[str, Dict[str, Any]]] = {
    spec["sha256"]: (fname, spec) for fname, spec in SAFE_FOR_KD_TEACHERS.items()
}

_STRICT_UNIFIED_BLOCKED_SCROLLS = frozenset({
    "PHerc1447",
    "PHerc1451",
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
})

_STRICT_STAGE2_BLOCKED_SCROLLS = frozenset({
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
})

_STRICT_STAGE2_CSV_BLOCKED_SCROLLS = frozenset({
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
    "PHerc0841",
})

_STRICT_V13_CSV_BLOCKED_SCROLLS = frozenset({
    "PHerc0306B",
    "PHerc0846A",
    "PHerc0846B",
})

_UNIFIED_REQUIRED_COLS: Tuple[str, ...] = (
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


def audit_training_csvs(
    csv_paths: Sequence[Path],
    *,
    config_path: Optional[Path] = None,
    master_csv_out: Optional[Path] = None,
    blocked_scrolls: Optional[frozenset[str]] = None,
) -> Dict[str, Any]:
    held_out = (
        {canonicalize_any_scroll(s) for s in blocked_scrolls}
        if blocked_scrolls is not None
        else {canonicalize_any_scroll(s) for s in HELD_OUT_DEV_SCROLLS}
    )
    per_file: Dict[str, Any] = {}
    total_rows = 0
    total_reserved_violations = 0
    held_out_train_leaks: List[Dict[str, Any]] = []
    by_scroll_vol: Dict[str, Dict[str, Any]] = {}
    master_rows: List[Dict[str, str]] = []
    master_fieldnames: Optional[List[str]] = None

    for csv_p in sorted(csv_paths):
        res = TrainingRegionLogger.verify_log_file(csv_p, config_path=config_path)
        per_file[str(csv_p)] = res
        total_rows += int(res["verified_rows"])
        total_reserved_violations += int(res["violations"])

        with csv_p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if master_fieldnames is None and reader.fieldnames:
                master_fieldnames = list(reader.fieldnames) + ["disclosure_source_file"]
            for row in reader:
                sc = canonicalize_any_scroll(row["scroll"])
                split = (row.get("split") or "train").strip().lower()
                if split == "train" and sc in held_out:
                    held_out_train_leaks.append({"file": str(csv_p), "scroll": sc, "volume_id": row.get("volume_id")})
                if split == "train" and sc == "PHerc0800":
                    lvl_scale = 2 ** int(row.get("level", 0) or 0)
                    z0_l0 = int(row["z0"]) * lvl_scale
                    z1_l0 = int(row["z1"]) * lvl_scale
                    for ex_lo, ex_hi in PHERC0800_BLANK_EXCLUDE_Z_RANGES:
                        if z1_l0 > ex_lo and z0_l0 < ex_hi:
                            held_out_train_leaks.append(
                                {"file": str(csv_p), "scroll": "PHerc0800_blank_eval_moat", "z_range": [z0_l0, z1_l0]}
                            )
                key = f"{sc}/{row.get('volume_id', '')}"
                entry = by_scroll_vol.setdefault(
                    key,
                    {
                        "scroll": sc,
                        "volume_id": row.get("volume_id", ""),
                        "is_eligible_gp_scroll": bool(is_eligible_scroll(sc, config_path=config_path)),
                        "rows": 0,
                        "min_z0": None,
                        "max_z1": None,
                        "sources": set(),
                    },
                )
                entry["rows"] += 1
                z0 = int(row["z0"])
                z1 = int(row["z1"])
                entry["min_z0"] = z0 if entry["min_z0"] is None else min(entry["min_z0"], z0)
                entry["max_z1"] = z1 if entry["max_z1"] is None else max(entry["max_z1"], z1)
                if row.get("source_dataset"):
                    entry["sources"].add(row["source_dataset"])
                row_copy = dict(row)
                row_copy["disclosure_source_file"] = csv_p.name
                master_rows.append(row_copy)

    if master_csv_out is not None and master_fieldnames is not None:
        master_csv_out.parent.mkdir(parents=True, exist_ok=True)
        with master_csv_out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=master_fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(master_rows)

    for v in by_scroll_vol.values():
        v["sources"] = sorted(v["sources"])

    return {
        "files_audited": len(csv_paths),
        "total_verified_rows": total_rows,
        "reserved_violations": total_reserved_violations,
        "held_out_train_leaks": held_out_train_leaks,
        "by_scroll_volume": dict(sorted(by_scroll_vol.items())),
        "per_file": per_file,
    }


def audit_run_configs(runs_root: Path) -> Dict[str, Any]:
    checked = 0
    violations: List[Dict[str, str]] = []
    if runs_root.is_dir():
        for cfg_p in sorted(runs_root.glob("*/config.json")):
            checked += 1
            txt = cfg_p.read_text(encoding="utf-8", errors="ignore").lower()
            for marker in FORBIDDEN_MARKERS:
                if marker in txt:
                    violations.append({"config": str(cfg_p), "forbidden_marker": marker})
    return {"run_configs_checked": checked, "forbidden_hits": violations}


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PENDING_URL_RE = re.compile(
    r"(pending_hf_release|placeholder|(?:^|[^a-z0-9])todo(?:[^a-z0-9]|$))",
    re.IGNORECASE,
)


def _audit_weight_entries(
    entries: Dict[str, Any],
    *,
    section: str,
    issues: List[str],
    strict_release: bool = False,
    allow_pending_urls: bool = False,
) -> int:
    for name, entry in sorted(entries.items()):
        label = f"{section}.{name}" if section != "weights" else name
        if not isinstance(entry, dict):
            issues.append(f"{label}: entry is not an object")
            continue
        if entry.get("grand_prize_reserved_overlap") is not False:
            issues.append(f"{label}: grand_prize_reserved_overlap must be false")
        if "upstream_url" in entry and entry["upstream_url"] is None:
            issues.append(f"{label}: upstream_url is null")
        if "url" in entry and entry["url"] is None:
            issues.append(f"{label}: url is null")
        u_url = str(entry.get("upstream_url") or "").strip()
        if not u_url.startswith("https://"):
            issues.append(f"{label}: missing valid https:// upstream_url ({u_url!r})")
        if strict_release and not allow_pending_urls:
            for field in ("upstream_url", "download_url", "upstream_repo"):
                val = str(entry.get(field) or "").strip()
                if not val:
                    continue
                m = _PENDING_URL_RE.search(val)
                if m:
                    issues.append(
                        f"{label}: {field} contains pending/placeholder marker {m.group(1)!r} ({val!r}); "
                        "replace with final published URL or pass --allow-pending-urls for pre-upload dev CI"
                    )
        sha = str(entry.get("sha256") or "").strip().lower()
        if not _HEX64_RE.fullmatch(sha):
            issues.append(f"{label}: missing or invalid 64-hex sha256 ({sha!r})")
        if not str(entry.get("license") or "").strip():
            issues.append(f"{label}: missing license")
        if not str(entry.get("upstream_repo") or "").strip():
            issues.append(f"{label}: missing upstream_repo")
    return len(entries)


def verify_safe_kd_teacher_entry(name: str, entry: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Verify a provenance KD teacher entry against `SAFE_FOR_KD_TEACHERS` and `FORBIDDEN_MARKERS`.

    Returns `(verdict, issues)` where `verdict` is `"SAFE_FOR_KD"` or `"BANNED_OR_UNVERIFIED"`.
    """
    issues: List[str] = []
    blob = json.dumps(entry, sort_keys=True).lower()
    for marker in FORBIDDEN_MARKERS:
        if marker in blob or marker in name.lower():
            issues.append(f"kd_teachers.{name}: contains hard-BANNED marker {marker!r}")
    if issues:
        return "BANNED_OR_UNVERIFIED", issues

    sha = str(entry.get("sha256") or "").strip().lower()
    fname = Path(str(entry.get("filename") or name)).name
    repo = str(entry.get("upstream_repo") or "").strip()
    rev = str(entry.get("revision") or entry.get("upstream_revision") or "").strip()
    lic = str(entry.get("license") or "").strip()

    expected: Optional[Dict[str, Any]] = None
    if sha in _SAFE_KD_BY_SHA256:
        _, expected = _SAFE_KD_BY_SHA256[sha]
    elif fname in SAFE_FOR_KD_TEACHERS:
        expected = SAFE_FOR_KD_TEACHERS[fname]

    if expected is None:
        # Non-Paranke clean teachers (e.g. MIT Koine/Nestor/Swin3D) still pass standard weight checks,
        # but ANY `paranke` reference MUST match one of the 3 audited SAFE_FOR_KD ink checkpoints!
        if "paranke" in blob or "paranke" in name.lower():
            issues.append(
                f"kd_teachers.{name}: unverified paranke asset (sha256={sha!r}, repo={repo!r}); "
                f"only audited ink teachers {sorted(SAFE_FOR_KD_TEACHERS)} are SAFE_FOR_KD"
            )
            return "BANNED_OR_UNVERIFIED", issues
        return "SAFE_FOR_KD", []

    if sha != expected["sha256"]:
        issues.append(
            f"kd_teachers.{name}: sha256 mismatch ({sha!r} != audited {expected['sha256']!r})"
        )
    if repo != expected["upstream_repo"]:
        issues.append(
            f"kd_teachers.{name}: upstream_repo mismatch ({repo!r} != audited {expected['upstream_repo']!r})"
        )
    if rev and not (expected["revision"].startswith(rev) or rev == expected["revision_short"]):
        issues.append(
            f"kd_teachers.{name}: revision mismatch ({rev!r} != audited {expected['revision_short']!r})"
        )
    if lic.upper().replace(" ", "-") != expected["license"]:
        issues.append(
            f"kd_teachers.{name}: license mismatch ({lic!r} != audited {expected['license']!r})"
        )
    if entry.get("grand_prize_reserved_overlap") is not False:
        issues.append(f"kd_teachers.{name}: grand_prize_reserved_overlap must be false")
    return ("SAFE_FOR_KD" if not issues else "BANNED_OR_UNVERIFIED"), issues


def audit_unified_disclosure_csv(
    csv_path: Path,
    *,
    config_path: Optional[Path] = None,
    blocked_scrolls: frozenset[str] = _STRICT_UNIFIED_BLOCKED_SCROLLS,
    enforce_stage2_run_exclusions: bool = False,
    allow_v13_peeled_0841: bool = False,
) -> Dict[str, Any]:
    """Fail-closed audit of a unified competition disclosure CSV built by `build_submission_disclosure.py`."""
    issues: List[str] = []
    if not csv_path.is_file():
        return {
            "csv_path": str(csv_path),
            "verified_rows": 0,
            "reserved_violations": 0,
            "held_out_leaks": [],
            "duplicate_keys": 0,
            "internal_path_hits": [],
            "tightest_gp_margins": {},
            "issues": [f"Missing --unified-disclosure-csv file: {csv_path}"],
        }

    verified_rows = 0
    reserved_violations = 0
    held_out_leaks: List[Dict[str, Any]] = []
    internal_path_hits: List[str] = []
    seen_keys: set[Tuple[str, ...]] = set()
    dup_keys = 0
    tightest_gp: Dict[str, int] = {}

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = set(reader.fieldnames or ())
        missing_cols = [c for c in _UNIFIED_REQUIRED_COLS if c not in fnames]
        if missing_cols:
            issues.append(f"{csv_path.name}: missing required unified columns {missing_cols}")
            return {
                "csv_path": str(csv_path),
                "verified_rows": 0,
                "reserved_violations": 0,
                "held_out_leaks": [],
                "duplicate_keys": 0,
                "internal_path_hits": [],
                "tightest_gp_margins": {},
                "issues": issues,
            }

        for row_num, row in enumerate(reader, start=2):
            dk = tuple(str(row.get(c) or "").strip() for c in _UNIFIED_REQUIRED_COLS)
            if dk in seen_keys:
                dup_keys += 1
            else:
                seen_keys.add(dk)

            # Ensure zero internal cluster path strings leaked into public disclosure columns
            for col in ("source_tar", "shard_id", "source_disclosure_file"):
                v_str = str(row.get(col) or "")
                low_v = v_str.lower()
                for bad in _PRIVATE_LEAK_PATTERNS:
                    if bad in low_v:
                        internal_path_hits.append(f"row#{row_num}.{col}: contains internal path {bad!r} ({v_str!r})")

            sc = canonicalize_any_scroll(str(row.get("scroll_id") or row.get("scroll") or ""))
            vid = str(row.get("volume_id") or "").strip() or None
            split = str(row.get("split") or "train").strip().lower() or "train"
            try:
                lvl = int(str(row.get("level") or "0").strip())
                if lvl < 0 or lvl > 16:
                    raise ValueError(f"level={lvl} out of range")
                mz = int(str(row.get("margin_z") or "0").strip())
                z0 = int(str(row["z0"]).strip())
                z1 = int(str(row["z1"]).strip())
                y0 = int(str(row["y0"]).strip()) if str(row.get("y0") or "").strip() != "" else None
                y1 = int(str(row["y1"]).strip()) if str(row.get("y1") or "").strip() != "" else None
                x0 = int(str(row["x0"]).strip()) if str(row.get("x0") or "").strip() != "" else None
                x1 = int(str(row["x1"]).strip()) if str(row.get("x1") or "").strip() != "" else None
                rec = assert_crop_allowed(
                    scroll=sc,
                    volume_id=vid,
                    z0=z0,
                    z1=z1,
                    y0=y0,
                    y1=y1,
                    x0=x0,
                    x1=x1,
                    margin_z=mz,
                    level=lvl,
                    config_path=config_path,
                )
            except (ReservedRegionViolationError, ValueError) as exc:
                reserved_violations += 1
                issues.append(f"row#{row_num} ({sc}): {exc}")
                continue

            if split == "train" and sc in blocked_scrolls:
                held_out_leaks.append({"row": row_num, "scroll": sc, "volume_id": vid})
            if split == "train" and enforce_stage2_run_exclusions:
                role_s = str(row.get("corpus_role") or "").strip().lower()
                sid_low = str(row.get("shard_id") or "").strip().lower()
                src_tar = str(row.get("source_tar") or "").strip()
                if role_s == "run_disclosure":
                    if sc == "PHerc0358":
                        held_out_leaks.append({"row": row_num, "scroll": f"{sc}_in_v12_run_disclosure", "volume_id": vid})
                    elif sc == "PHerc0841":
                        is_v13_peeled = allow_v13_peeled_0841 and (
                            "v13ink_0841_" in sid_low or src_tar == "v13_peeled_ink_dual.tar"
                        )
                        if not is_v13_peeled:
                            held_out_leaks.append({"row": row_num, "scroll": f"{sc}_in_v12_run_disclosure", "volume_id": vid})
                    elif (
                        "w33_1447_w058" in sid_low
                        or "w33_1447_unw" in sid_low
                        or "w33_0358_" in sid_low
                        or "v13ink_1447_w058" in sid_low
                        or "v13ink_0358" in sid_low
                    ):
                        held_out_leaks.append({"row": row_num, "scroll": sc, "shard_id": str(row.get("shard_id") or "")})
            if split == "train" and sc == "PHerc0800":
                z0_l0 = int(rec["z0_level0"])
                z1_l0 = int(rec["z1_level0"])
                for ex_lo, ex_hi in PHERC0800_BLANK_EXCLUDE_Z_RANGES:
                    if z1_l0 > ex_lo and z0_l0 < ex_hi:
                        held_out_leaks.append({"row": row_num, "scroll": "PHerc0800_blank_eval_moat", "z_range": [z0_l0, z1_l0]})
            if rec["is_eligible_scroll"] and rec["margin_below_reserved_level0"] is not None:
                m_vx = int(rec["margin_below_reserved_level0"])
                tightest_gp[sc] = m_vx if sc not in tightest_gp else min(tightest_gp[sc], m_vx)
            verified_rows += 1

    if verified_rows == 0:
        issues.append(f"{csv_path.name}: contains 0 verified rows")
    if dup_keys > 0:
        issues.append(f"{csv_path.name}: contains {dup_keys} duplicate deduplication keys")
    if internal_path_hits:
        issues.append(f"{csv_path.name}: contains {len(internal_path_hits)} internal cluster path hits")

    return {
        "csv_path": str(csv_path),
        "verified_rows": verified_rows,
        "reserved_violations": reserved_violations,
        "held_out_leaks": held_out_leaks,
        "duplicate_keys": dup_keys,
        "internal_path_hits": internal_path_hits[:10],
        "tightest_gp_margins": dict(sorted(tightest_gp.items())),
        "issues": issues,
    }


def audit_weights_provenance(
    provenance_path: Path,
    *,
    strict_release: bool = False,
    allow_pending_urls: bool = False,
) -> Dict[str, Any]:
    """Audit weights provenance JSON (weights + optional intermediate_training_parents + kd_teachers)."""
    issues: List[str] = []
    if not provenance_path.is_file():
        return {
            "provenance_path": str(provenance_path),
            "weights_checked": 0,
            "intermediate_parents_checked": 0,
            "kd_teachers_checked": 0,
            "issues": ["missing provenance file"],
        }
    raw_txt = provenance_path.read_text(encoding="utf-8")
    low_txt = raw_txt.lower()
    for marker in FORBIDDEN_MARKERS:
        if marker in low_txt:
            issues.append(f"forbidden marker in provenance file: {marker}")
    from vesuvius3d.pipeline.roster_builder import FORBIDDEN_CKPT_SHA256S

    for bad_sha, reason in FORBIDDEN_CKPT_SHA256S.items():
        if bad_sha.lower() in low_txt:
            issues.append(f"forbidden checkpoint SHA-256 in provenance file: {bad_sha} ({reason})")
    data = json.loads(raw_txt)
    if data.get("reserved_third_zero_overlap_verified") is not True:
        issues.append("reserved_third_zero_overlap_verified is not true")
    weights = data.get("weights")
    if not isinstance(weights, dict) or not weights:
        issues.append("weights dict is missing or empty")
        return {
            "provenance_path": str(provenance_path),
            "weights_checked": 0,
            "intermediate_parents_checked": 0,
            "kd_teachers_checked": 0,
            "issues": issues,
        }

    n_weights = _audit_weight_entries(
        weights,
        section="weights",
        issues=issues,
        strict_release=strict_release,
        allow_pending_urls=allow_pending_urls,
    )
    n_parents = 0
    if "intermediate_training_parents" in data:
        parents = data["intermediate_training_parents"]
        if not isinstance(parents, dict):
            issues.append("intermediate_training_parents must be an object when present")
        else:
            n_parents = _audit_weight_entries(
                parents,
                section="intermediate_training_parents",
                issues=issues,
                strict_release=strict_release,
                allow_pending_urls=allow_pending_urls,
            )

    n_kd_teachers = 0
    if "kd_teachers" in data:
        kd_teachers = data["kd_teachers"]
        if not isinstance(kd_teachers, dict):
            issues.append("kd_teachers must be an object when present")
        else:
            n_kd_teachers = _audit_weight_entries(
                kd_teachers,
                section="kd_teachers",
                issues=issues,
                strict_release=strict_release,
                allow_pending_urls=allow_pending_urls,
            )
            for t_name, t_entry in sorted(kd_teachers.items()):
                if isinstance(t_entry, dict):
                    _, t_issues = verify_safe_kd_teacher_entry(t_name, t_entry)
                    issues.extend(t_issues)

    return {
        "provenance_path": str(provenance_path),
        "weights_checked": n_weights,
        "intermediate_parents_checked": n_parents,
        "kd_teachers_checked": n_kd_teachers,
        "issues": issues,
    }


def audit_weights_provenance_manifests(
    provenance_paths: Sequence[Path],
    *,
    strict_release: bool = False,
    allow_pending_urls: bool = False,
) -> Dict[str, Any]:
    """Audit one or more weight provenance manifests and aggregate counts & issues cleanly."""
    paths = [Path(p) for p in provenance_paths]
    if not paths:
        return {
            "provenance_path": "",
            "manifests_audited": [],
            "per_manifest": [],
            "weights_checked": 0,
            "intermediate_parents_checked": 0,
            "kd_teachers_checked": 0,
            "issues": ["No provenance manifest paths supplied"],
        }
    per_manifest = [
        audit_weights_provenance(
            p,
            strict_release=strict_release,
            allow_pending_urls=allow_pending_urls,
        )
        for p in paths
    ]
    if len(per_manifest) == 1:
        single = dict(per_manifest[0])
        single["manifests_audited"] = [str(paths[0])]
        single["per_manifest"] = per_manifest
        return single

    combined_issues: List[str] = []
    for p, rep in zip(paths, per_manifest):
        for iss in rep["issues"]:
            combined_issues.append(f"{p.name}: {iss}")

    return {
        "provenance_path": str(paths[0]),
        "manifests_audited": [str(p) for p in paths],
        "per_manifest": per_manifest,
        "weights_checked": sum(int(r["weights_checked"]) for r in per_manifest),
        "intermediate_parents_checked": sum(int(r["intermediate_parents_checked"]) for r in per_manifest),
        "kd_teachers_checked": sum(int(r.get("kd_teachers_checked", 0)) for r in per_manifest),
        "issues": combined_issues,
    }


_PRIVATE_LEAK_PATTERNS: Tuple[str, ...] = (
    "/mnt/volumes/",
    "/lpai/",
    "/users/mac/",
    "vesuvius_private_eval",
)
_INTERNAL_PATH_REGEXES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("/mnt/volumes", re.compile(r"/mnt/volumes", re.IGNORECASE)),
    ("/lpai/", re.compile(r"/lpai/", re.IGNORECASE)),
    ("dingjian", re.compile(r"dingjian", re.IGNORECASE)),
    ("lpai-test-dj", re.compile(r"lpai-test-dj", re.IGNORECASE)),
    ("cmac", re.compile(r"\bcmac\b", re.IGNORECASE)),
    ("/Users/mac", re.compile(r"/Users/mac", re.IGNORECASE)),
    ("render_tierb", re.compile(r"render_tierb", re.IGNORECASE)),
    ("tier_b_6scroll_reserved", re.compile(r"tier_b_6scroll_reserved", re.IGNORECASE)),
    ("se-corpus-bd-ga", re.compile(r"se-corpus-bd-ga", re.IGNORECASE)),
    ("jfs-ppl-alg-disk", re.compile(r"jfs-ppl-alg-disk", re.IGNORECASE)),
)
_EXPORTED_TREE_SCAN_EXTS = frozenset({".py", ".md", ".sh", ".toml", ".txt", ".json", ".csv"})
_EXPORTED_TREE_SKIP_RELPATHS = frozenset({
    "scripts/audit_submission_compliance.py",
    "scripts/export_public_release_tree.py",
})
_RESERVED_MEDIA_RE = re.compile(r"(reserved|panoramic|private_eval).*\.(png|jpg|jpeg|tif|tiff|npz|npy)$", re.IGNORECASE)


def audit_exported_tree_internal_paths(repo_root: Path) -> Dict[str, Any]:
    """Scan all exported text/code/config/test files for personal or internal-cluster path strings."""
    repo_root = repo_root.resolve()
    files_scanned = 0
    hits: List[str] = []
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        rel_path = p.relative_to(repo_root)
        parts = rel_path.parts
        if any(part.startswith(".") for part in parts):
            continue
        if parts and parts[0] in ("results", "outputs", "__pycache__"):
            continue
        if len(parts) >= 2 and parts[0] == "docs" and parts[1] == "reviews":
            continue
        rel_posix = rel_path.as_posix()
        if rel_posix in _EXPORTED_TREE_SKIP_RELPATHS:
            continue
        if p.suffix.lower() not in _EXPORTED_TREE_SCAN_EXTS:
            continue
        files_scanned += 1
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in _INTERNAL_PATH_REGEXES:
            if pat.search(txt):
                hits.append(f"{rel_posix}: contains internal/personal path marker {label!r}")
    return {"files_scanned": files_scanned, "hits": hits}


def audit_release_repo(
    repo_root: Path,
    *,
    strict_release: bool = False,
    audit_exported_tree: bool = False,
) -> Dict[str, Any]:
    """Scan core library (`src/`), inference CLI (`scripts/infer_volume.py`), and `results/`
    for accidental private/reserved path leaks, reserved renders, or hardcoded cluster paths.
    When `audit_exported_tree=True`, also performs a fail-closed whole-tree internal/personal path scan.
    """
    hard_issues: List[str] = []
    warnings: List[str] = []
    files_scanned = 0

    scan_targets: List[Path] = []
    src_dir = repo_root / "src"
    if src_dir.is_dir():
        scan_targets.extend(sorted(src_dir.rglob("*.py")))
    for cli_name in ("infer_volume.py", "download_weights.py"):
        cli_p = repo_root / "scripts" / cli_name
        if cli_p.is_file():
            scan_targets.append(cli_p)

    for p in scan_targets:
        files_scanned += 1
        low = p.read_text(encoding="utf-8", errors="ignore").lower()
        for bad in _PRIVATE_LEAK_PATTERNS:
            if bad in low:
                hard_issues.append(f"{p.relative_to(repo_root)}: contains private/cluster path marker {bad!r}")

    exported_tree_files_scanned = 0
    exported_tree_hits: List[str] = []
    if audit_exported_tree:
        tree_scan = audit_exported_tree_internal_paths(repo_root)
        exported_tree_files_scanned = int(tree_scan["files_scanned"])
        exported_tree_hits = list(tree_scan["hits"])
        hard_issues.extend(exported_tree_hits)

    results_dir = repo_root / "results"
    if results_dir.is_dir():
        for p in sorted(results_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(repo_root))
            if _RESERVED_MEDIA_RE.search(rel):
                hard_issues.append(f"{rel}: potential reserved/private media file inside results/")

    if (repo_root / "configs" / "weights_manifest.json").exists():
        msg = "Stale configs/weights_manifest.json exists (superseded by config/weights_provenance.json)"
        if strict_release:
            hard_issues.append(msg)
        else:
            warnings.append(msg)

    if not (repo_root / "LICENSE").is_file():
        msg = "Missing root LICENSE file (required before public Jan 10 open-source release)"
        if strict_release:
            hard_issues.append(msg)
        else:
            warnings.append(msg)

    return {
        "repo_root": str(repo_root),
        "files_scanned": files_scanned,
        "exported_tree_files_scanned": exported_tree_files_scanned,
        "exported_tree_internal_path_hits": exported_tree_hits,
        "hard_issues": hard_issues,
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Master Vesuvius 2027 Competition Compliance & Disclosure Auditor")
    ap.add_argument(
        "--pfs-shards-root",
        type=Path,
        default=None,
        help="Optional directory containing training_regions*.csv disclosure files (fails closed if missing/empty)",
    )
    ap.add_argument(
        "--disclosure-csv",
        type=Path,
        action="append",
        default=[],
        help="Explicit training disclosure CSV file(s) to audit (repeatable; fails closed if missing)",
    )
    ap.add_argument(
        "--unified-disclosure-csv",
        type=Path,
        default=None,
        help="Optional unified competition disclosure CSV built by scripts/build_submission_disclosure.py",
    )
    ap.add_argument(
        "--require-disclosure",
        action="store_true",
        help="Fail closed if zero disclosure CSV files or zero verified training rows are audited",
    )
    ap.add_argument(
        "--pfs-runs-root",
        type=Path,
        default=None,
        help="Optional directory containing training run config.json files (omit on clean external machines)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/compliance_audit"),
        help="Portable output directory for audit JSON/CSV artifacts (defaults to repo-relative outputs/compliance_audit)",
    )
    ap.add_argument(
        "--provenance",
        type=Path,
        default=None,
        help=(
            "Explicit weight provenance manifest JSON to audit. When omitted, audits "
            "`<repo-root>/config/weights_provenance.json`, and under `--strict-release` "
            "automatically also audits `<repo-root>/config/v7_trained_weights_provenance.json` when present."
        ),
    )
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument(
        "--strict-release",
        action="store_true",
        help="Fail closed on pre-release items (root LICENSE, stale manifests, PENDING_HF_RELEASE/PLACEHOLDER/TODO URLs)",
    )
    ap.add_argument(
        "--allow-pending-urls",
        action="store_true",
        help="Opt-in for pre-upload dev CI only: allow PENDING_HF_RELEASE/PLACEHOLDER/TODO URLs under --strict-release",
    )
    ap.add_argument(
        "--audit-exported-tree",
        action="store_true",
        help="Fail-closed whole-tree scan of exported .py/.md/.sh/.toml/.txt/.json files for internal/personal paths",
    )
    ap.add_argument(
        "--allow-legal-gp-stage2-scrolls",
        action="store_true",
        help=(
            "Opt-in Stage-2 legal lower-2/3 GP audit mode: allow legal non-reserved Stage-2 GP lower-2/3 rows "
            "(PHerc1447 w060, PHerc0211, PHerc1218, PHerc1545, PHerc1451) and inherited v10 v4_master_legal "
            "(corpus_role='ink') legal lower-2/3 PHerc0358 rows, while keeping Lockbox (0306B/0846A/0846B), "
            "PHerc0800 moat, v12 run_disclosure exclusions (PHerc0358, PHerc0841, w33_1447_w058, w33_1447_unw), "
            "and ALL 13 GP reserved thirds strictly fail-closed."
        ),
    )
    ap.add_argument(
        "--allow-legal-gp-v13-scrolls",
        action="store_true",
        help=(
            "Opt-in v13 Peel-Native legal lower-2/3 GP audit mode: extends --allow-legal-gp-stage2-scrolls to "
            "also allow non-eligible scroll PHerc0841 peeled shards (`v13ink_0841_*` from "
            "`v13_peeled_ink_dual.tar`), while keeping Lockbox (0306B/0846A/0846B), PHerc0800 moat, "
            "PHerc0358 in run_disclosure, w058/forrest_unwrap shards, and ALL 13 GP reserved thirds strictly fail-closed."
        ),
    )
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    use_stage2 = bool(args.allow_legal_gp_stage2_scrolls or args.allow_legal_gp_v13_scrolls)
    allow_v13_0841 = bool(args.allow_legal_gp_v13_scrolls)

    disclosure_issues: List[str] = []
    csv_set: List[Path] = []
    seen_csvs: set[Path] = set()

    if args.pfs_shards_root is not None:
        if not args.pfs_shards_root.is_dir():
            disclosure_issues.append(f"--pfs-shards-root directory does not exist: {args.pfs_shards_root}")
        else:
            found_pfs_csvs = sorted(args.pfs_shards_root.rglob("training_regions*.csv"))
            if not found_pfs_csvs:
                disclosure_issues.append(
                    f"--pfs-shards-root {args.pfs_shards_root} yielded 0 training_regions*.csv files"
                )
            for p in found_pfs_csvs:
                rp = p.resolve()
                if rp not in seen_csvs:
                    seen_csvs.add(rp)
                    csv_set.append(p)

    for disc_p in args.disclosure_csv:
        if not disc_p.is_file():
            disclosure_issues.append(f"Missing --disclosure-csv file: {disc_p}")
            continue
        rp = disc_p.resolve()
        if rp not in seen_csvs:
            seen_csvs.add(rp)
            csv_set.append(disc_p)

    csvs = sorted(csv_set)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    master_csv = args.out_dir / "training_disclosure_master.csv"
    eff_unified_blocked = (
        _STRICT_STAGE2_BLOCKED_SCROLLS if use_stage2 else _STRICT_UNIFIED_BLOCKED_SCROLLS
    )
    if allow_v13_0841:
        eff_csv_blocked = _STRICT_V13_CSV_BLOCKED_SCROLLS
    elif args.allow_legal_gp_stage2_scrolls:
        eff_csv_blocked = _STRICT_STAGE2_CSV_BLOCKED_SCROLLS
    else:
        eff_csv_blocked = None
    csv_report = audit_training_csvs(
        csvs,
        config_path=args.config,
        master_csv_out=master_csv if csvs else None,
        blocked_scrolls=eff_csv_blocked,
    )

    unified_report: Optional[Dict[str, Any]] = None
    if args.unified_disclosure_csv is not None:
        unified_report = audit_unified_disclosure_csv(
            args.unified_disclosure_csv,
            config_path=args.config,
            blocked_scrolls=eff_unified_blocked,
            enforce_stage2_run_exclusions=use_stage2,
            allow_v13_peeled_0841=allow_v13_0841,
        )
        disclosure_issues.extend(unified_report["issues"])
        if unified_report["held_out_leaks"]:
            disclosure_issues.append(
                f"unified disclosure has {len(unified_report['held_out_leaks'])} held-out/lockbox/moat leaks"
            )

    total_audited_files = int(csv_report["files_audited"]) + (1 if unified_report is not None and unified_report["verified_rows"] > 0 else 0)
    total_audited_rows = int(csv_report["total_verified_rows"]) + (int(unified_report["verified_rows"]) if unified_report is not None else 0)
    if args.require_disclosure and (total_audited_files == 0 or total_audited_rows == 0):
        disclosure_issues.append(
            f"--require-disclosure set but audited files={total_audited_files}, "
            f"rows={total_audited_rows} (must audit >=1 non-empty disclosure CSV)"
        )
    run_report = audit_run_configs(args.pfs_runs_root) if (args.pfs_runs_root and args.pfs_runs_root.is_dir()) else {"run_configs_checked": 0, "forbidden_hits": []}
    if args.provenance is not None:
        prov_paths = [args.provenance]
    else:
        prov_paths = [args.repo_root / "config" / "weights_provenance.json"]
        trained_prov = args.repo_root / "config" / "v7_trained_weights_provenance.json"
        if args.strict_release and trained_prov.is_file():
            prov_paths.append(trained_prov)

    prov_report = audit_weights_provenance_manifests(
        prov_paths,
        strict_release=args.strict_release,
        allow_pending_urls=args.allow_pending_urls,
    )
    repo_report = audit_release_repo(
        args.repo_root,
        strict_release=args.strict_release,
        audit_exported_tree=args.audit_exported_tree,
    )
    prov_out = args.out_dir / "weights_provenance.json"
    if not prov_report["issues"]:
        for p in prov_paths:
            if p.is_file():
                dst_p = args.out_dir / p.name
                if p.resolve() != dst_p.resolve():
                    shutil.copy2(p, dst_p)

    passed = (
        len(disclosure_issues) == 0
        and csv_report["reserved_violations"] == 0
        and len(csv_report["held_out_train_leaks"]) == 0
        and (unified_report is None or (unified_report["reserved_violations"] == 0 and len(unified_report["held_out_leaks"]) == 0 and len(unified_report["issues"]) == 0))
        and len(run_report["forbidden_hits"]) == 0
        and len(prov_report["issues"]) == 0
        and len(repo_report["hard_issues"]) == 0
    )
    full = {
        "schema": "vesuvius3d.submission_compliance_audit.v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "PASSED": passed,
        "master_csv": str(master_csv) if csvs else None,
        "unified_disclosure": unified_report,
        "weights_provenance_copy": str(prov_out) if prov_out.is_file() else None,
        "disclosure_issues": disclosure_issues,
        "training_regions": csv_report,
        "run_configs": run_report,
        "weights_provenance": prov_report,
        "release_repo": repo_report,
    }
    out_json = args.out_dir / "training_disclosure_summary.json"
    out_json.write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    print(
        f"[compliance-audit] PASSED={passed} | csvs={total_audited_files} "
        f"rows={total_audited_rows} reserved_violations={csv_report['reserved_violations'] + (unified_report['reserved_violations'] if unified_report else 0)} "
        f"held_out_leaks={len(csv_report['held_out_train_leaks']) + (len(unified_report['held_out_leaks']) if unified_report else 0)} "
        f"disclosure_issues={len(disclosure_issues)} "
        f"run_configs={run_report['run_configs_checked']} forbidden_hits={len(run_report['forbidden_hits'])} "
        f"manifests={len(prov_paths)} "
        f"weights_checked={prov_report['weights_checked']} "
        f"parents_checked={prov_report['intermediate_parents_checked']} "
        f"kd_teachers_checked={prov_report.get('kd_teachers_checked', 0)} "
        f"provenance_issues={len(prov_report['issues'])} "
        f"repo_hard_issues={len(repo_report['hard_issues'])} repo_warnings={len(repo_report['warnings'])}",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
