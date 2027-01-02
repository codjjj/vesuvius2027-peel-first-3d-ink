"""Unit tests for Track 18N: Unified Competition Disclosure Merger & Paranke KD Provenance Audit."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import audit_submission_compliance as asc
import build_submission_disclosure as bsd
from vesuvius3d.data.harvest_shards import ValidationLeakageError
from vesuvius3d.reserved_guard import ReservedRegionViolationError


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


def test_unified_disclosure_merge_dedup_sanitization_and_compliance_audit(tmp_path: Path) -> None:
    # 1. Mixed schemas matching real v4_master, w18, m7_vctomo_597, and per-run training_disclosure_run.csv
    ink_v4 = _write_csv(
        tmp_path / "training_disclosure_v4_master.csv",
        ["scroll", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1", "source_archive", "level", "margin_z", "shard_id", "source_dataset", "split"],
        [
            {
                "scroll": "PHerc0009B",
                "volume_id": "20250521125136",
                "z0": 1000, "z1": 1256, "y0": 500, "y1": 756, "x0": 400, "x1": 656,
                "source_archive": "train_v3p1_master_legal.tar",
                "level": 0, "margin_z": 128,
                "shard_id": "v2rv2_PHerc0009B_00001",
                "source_dataset": "domenicor046/reader-v2-labels",
                "split": "train",
            },
            # Intentional exact duplicate with larger margin_z (256 > 128) -> must dedup keeping margin_z=256!
            {
                "scroll": "PHerc0009B",
                "volume_id": "20250521125136",
                "z0": 1000, "z1": 1256, "y0": 500, "y1": 756, "x0": 400, "x1": 656,
                "source_archive": "train_v3p1_master_legal.tar",
                "level": 0, "margin_z": 256,
                "shard_id": "v2rv2_PHerc0009B_00001",
                "source_dataset": "domenicor046/reader-v2-labels",
                "split": "train",
            },
            {
                "scroll": "PHerc0800",
                "volume_id": "20250521135224",
                "z0": 8000, "z1": 8300, "y0": 1000, "y1": 1300, "x0": 1000, "x1": 1300,
                "source_archive": "train_v3p1_master_legal.tar",
                "level": 0, "margin_z": 256,
                "shard_id": "blk_PHerc0800_0001",
                "source_dataset": "Qualzz20/ATLAS-15k",
                "split": "train",
            },
        ],
    )
    ink_w18 = _write_csv(
        tmp_path / "training_disclosure_w18.csv",
        ["scroll", "volume_id", "level", "z0", "z1", "y0", "y1", "x0", "x1", "margin_z", "source_dataset", "split", "tag"],
        [
            {
                "scroll": "PHerc0268",
                "volume_id": "20261223214137",
                "level": 0, "z0": 6000, "z1": 6300, "y0": 2000, "y1": 2300, "x0": 2000, "x1": 2300,
                "margin_z": 256,
                "source_dataset": "w18_legal_blank_vctomo.tar:blank_papyrus",
                "split": "train",
                "tag": "w18blk_PHerc0268_0000",
            }
        ],
    )
    m7_csv = _write_csv(
        tmp_path / "training_disclosure_m7_vctomo_597.csv",
        ["scroll", "volume_id", "level", "z0", "z1", "y0", "y1", "x0", "x1", "margin_z", "source_dataset", "split", "tag"],
        [
            {
                "scroll": "PHerc0125",
                "volume_id": "20261223220532",
                "level": 0, "z0": 10000, "z1": 10256, "y0": 3000, "y1": 3256, "x0": 3000, "x1": 3256,
                "margin_z": 256,
                "source_dataset": "Qualzz20/ATLAS-15k@fabd0c5",
                "split": "train",
                "tag": "m7ms_PHerc0125_0001.npz",
            }
        ],
    )
    run_csv = _write_csv(
        tmp_path / "training_disclosure_run.csv",
        ["shard_path", "scroll", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1", "level", "margin_z", "shard_id", "split"],
        [
            {
                # Absolute cluster path prefix MUST be stripped to clean basename!
                "shard_path": "/cluster/private/shards/w18_dreamskid_vctomo_subpix.tar::w18dk_hum_PHerc0139_0000.npz",
                "scroll": "PHerc0139",
                "volume_id": "20261223220525",
                "z0": 4000, "z1": 4300, "y0": 1500, "y1": 1800, "x0": 1500, "x1": 1800,
                "level": 0, "margin_z": 256,
                "shard_id": "w18dk_hum_PHerc0139_0000",
                "split": "train",
            }
        ],
    )

    out_csv = tmp_path / "training_disclosure_v10_unified.csv"
    out_json = tmp_path / "training_disclosure_v10_summary.json"
    summary = bsd.merge_submission_disclosures(
        ink_csvs=[ink_v4, ink_w18],
        m7_csvs=[m7_csv],
        run_disclosure_csvs=[run_csv],
        out_csv=out_csv,
        out_summary_json=out_json,
    )
    assert summary["PASSED"] is True
    assert summary["raw_rows_read"] == 6
    assert summary["duplicates_deduped"] == 1
    assert summary["unified_rows"] == 5
    assert summary["by_corpus_role"] == {"ink": 3, "run_disclosure": 1, "surface_m7": 1}
    assert summary["eligible_gp2027_tightest_margins"]["PHerc0125"]["tightest_margin_below_reserved_level0"] > 3000
    assert summary["eligible_gp2027_tightest_margins"]["PHerc0268"]["tightest_margin_below_reserved_level0"] > 3000
    assert summary["eligible_gp2027_tightest_margins"]["PHerc0800"]["tightest_margin_below_reserved_level0"] > 7000
    assert summary["eligible_gp2027_tightest_margins"]["PHerc1447"]["rows"] == 0

    # Verify unified CSV sanitized internal path prefix & retained conservative margin_z=256 on deduped row
    raw_out = out_csv.read_text(encoding="utf-8")
    assert "/cluster/private" not in raw_out
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    r9b = [r for r in rows if r["scroll_id"] == "PHerc0009B"][0]
    assert int(r9b["margin_z"]) == 256
    assert r9b["reconstruction"] == "nabu_2025"
    r139 = [r for r in rows if r["scroll_id"] == "PHerc0139"][0]
    assert r139["source_tar"] == "w18_dreamskid_vctomo_subpix.tar"
    assert r139["reconstruction"] == "vctomo_20261223"

    # Full audit_submission_compliance --unified-disclosure-csv PASSES cleanly!
    urep = asc.audit_unified_disclosure_csv(out_csv)
    assert urep["verified_rows"] == 5
    assert urep["reserved_violations"] == 0
    assert urep["held_out_leaks"] == []
    assert urep["duplicate_keys"] == 0
    assert urep["issues"] == []


@pytest.mark.parametrize(
    "case_name,row,expected_exc",
    [
        (
            "gp_reserved_z_level0",
            {"scroll": "PHerc0125", "volume_id": "20261223220532", "level": 0, "margin_z": 256, "z0": 13500, "z1": 13800},
            ReservedRegionViolationError,
        ),
        (
            "gp_reserved_z_level1_scaled",
            # level=1 -> [6818, 6950) scales to [13636, 13900) > z_reserved_start=13893!
            {"scroll": "PHerc0125", "volume_id": "20250821151825", "level": 1, "margin_z": 0, "z0": 6818, "z1": 6950},
            ReservedRegionViolationError,
        ),
        (
            "gp_cross_scan_20261223_reserved",
            {"scroll": "PHerc0268", "volume_id": "20261223214137", "level": 0, "margin_z": 256, "z0": 9500, "z1": 9700},
            ReservedRegionViolationError,
        ),
        (
            "heldout_pherc1447_leak",
            {"scroll": "PHerc1447", "volume_id": "20261223155235", "level": 0, "margin_z": 256, "z0": 5000, "z1": 5256},
            ValidationLeakageError,
        ),
        (
            "heldout_pherc1451_leak",
            {"scroll": "PHerc1451", "volume_id": "20250820143440", "level": 0, "margin_z": 0, "z0": 2000, "z1": 2256},
            ValidationLeakageError,
        ),
        (
            "lockbox_pherc0306B_leak",
            {"scroll": "PHerc0306B", "volume_id": "20250821151820", "level": 0, "margin_z": 256, "z0": 3000, "z1": 3256},
            ValidationLeakageError,
        ),
        (
            "lockbox_pherc0846A_leak",
            {"scroll": "PHerc0846A", "volume_id": "20250821151810", "level": 0, "margin_z": 256, "z0": 3000, "z1": 3256},
            ValidationLeakageError,
        ),
        (
            "lockbox_pherc0846B_leak",
            {"scroll": "PHerc0846B", "volume_id": "20250821151811", "level": 0, "margin_z": 256, "z0": 3000, "z1": 3256},
            ValidationLeakageError,
        ),
        (
            "pherc0800_eval_moat_hit",
            {"scroll": "PHerc0800", "volume_id": "20250521135224", "level": 0, "margin_z": 0, "z0": 12000, "z1": 12256},
            ValidationLeakageError,
        ),
    ],
)
def test_unified_disclosure_merger_fail_closed_on_violations(
    tmp_path: Path,
    case_name: str,
    row: dict[str, object],
    expected_exc: type[Exception],
) -> None:
    bad_csv = _write_csv(
        tmp_path / f"bad_{case_name}.csv",
        ["scroll", "volume_id", "level", "margin_z", "z0", "z1", "y0", "y1", "x0", "x1", "split", "tag"],
        [{**row, "y0": 100, "y1": 356, "x0": 100, "x1": 356, "split": "train", "tag": f"bad_{case_name}"}],
    )
    with pytest.raises(expected_exc):
        bsd.merge_submission_disclosures(
            ink_csvs=[bad_csv],
            out_csv=tmp_path / "out.csv",
            out_summary_json=tmp_path / "out.json",
        )


def test_paranke_kd_teacher_safe_allow_and_banned_assets_hard_rejected(tmp_path: Path) -> None:
    # 1. All 3 audited ParankeResUNet3D ink teachers PASS provenance audit cleanly
    prov_ok = tmp_path / "prov_paranke_kd_ok.json"
    prov_ok.write_text(
        json.dumps(
            {
                "reserved_third_zero_overlap_verified": True,
                "weights": {
                    "student_swin3d": {
                        "filename": "student_swin3d.safetensors",
                        "sha256": "a" * 64,
                        "upstream_repo": "scrollprize/example-student",
                        "upstream_url": "https://huggingface.co/scrollprize/example-student/resolve/main/student.safetensors",
                        "license": "CC-BY-NC-4.0",
                        "grand_prize_reserved_overlap": False,
                    }
                },
                "kd_teachers": {
                    fname: {
                        "filename": fname,
                        "sha256": spec["sha256"],
                        "upstream_repo": spec["upstream_repo"],
                        "revision": spec["revision_short"],
                        "upstream_url": f"https://huggingface.co/{spec['upstream_repo']}/resolve/{spec['revision']}/{fname}",
                        "license": spec["license"],
                        "grand_prize_reserved_overlap": False,
                    }
                    for fname, spec in asc.SAFE_FOR_KD_TEACHERS.items()
                },
            }
        ),
        encoding="utf-8",
    )
    rep_ok = asc.audit_weights_provenance(prov_ok, strict_release=True)
    assert rep_ok["issues"] == []
    assert rep_ok["kd_teachers_checked"] == len(asc.SAFE_FOR_KD_TEACHERS) == 4

    # 2. Spoofed SHA-256 on a Paranke teacher MUST fail closed!
    prov_bad_sha = tmp_path / "prov_bad_sha.json"
    bad_data = json.loads(prov_ok.read_text(encoding="utf-8"))
    bad_data["kd_teachers"]["studio_softloss_ema.safetensors"]["sha256"] = "f" * 64
    prov_bad_sha.write_text(json.dumps(bad_data), encoding="utf-8")
    rep_bad_sha = asc.audit_weights_provenance(prov_bad_sha, strict_release=True)
    assert any("sha256 mismatch" in i for i in rep_bad_sha["issues"])

    # 3. Every hard-BANNED asset (incl. paranke/vesuvius-surface-model-v2, dinovol_v3_9.6um,
    #    vesuvius-hard-negatives, kalamos-l, reader-v5, native.safetensors) MUST be rejected!
    runs_dir = tmp_path / "runs"
    for idx, banned in enumerate(
        (
            "paranke/vesuvius-surface-model-v2",
            "kalamos-l",
            "reader-v5",
            "dinovol_v3_9.6um",
            "native.safetensors",
            "vesuvius-hard-negatives",
        )
    ):
        rdir = runs_dir / f"run_{idx}"
        rdir.mkdir(parents=True)
        (rdir / "config.json").write_text(json.dumps({"teacher_ckpt": banned}), encoding="utf-8")
    run_rep = asc.audit_run_configs(runs_dir)
    assert run_rep["run_configs_checked"] == 6
    assert len(run_rep["forbidden_hits"]) >= 6

    # Also verify provenance JSON rejects paranke/vesuvius-surface-model-v2!
    prov_banned = tmp_path / "prov_banned_surface.json"
    banned_data = json.loads(prov_ok.read_text(encoding="utf-8"))
    banned_data["kd_teachers"]["paranke_surface_v2"] = {
        "filename": "model.safetensors",
        "sha256": "b" * 64,
        "upstream_repo": "paranke/vesuvius-surface-model-v2",
        "upstream_url": "https://huggingface.co/paranke/vesuvius-surface-model-v2/resolve/main/model.safetensors",
        "license": "MIT",
        "grand_prize_reserved_overlap": False,
    }
    prov_banned.write_text(json.dumps(banned_data), encoding="utf-8")
    rep_banned = asc.audit_weights_provenance(prov_banned, strict_release=True)
    assert any("vesuvius-surface-model-v2" in i for i in rep_banned["issues"])


def test_cli_unified_disclosure_end_to_end(tmp_path: Path) -> None:
    ink_csv = _write_csv(
        tmp_path / "ink.csv",
        ["scroll", "volume_id", "level", "margin_z", "z0", "z1", "y0", "y1", "x0", "x1", "split", "tag"],
        [
            {
                "scroll": "PHerc0268", "volume_id": "20261223214137", "level": 0, "margin_z": 256,
                "z0": 5000, "z1": 5256, "y0": 1000, "y1": 1256, "x0": 1000, "x1": 1256,
                "split": "train", "tag": "blk_0268_0",
            }
        ],
    )
    out_csv = tmp_path / "unified.csv"
    out_json = tmp_path / "summary.json"
    p1 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_submission_disclosure.py"),
            "--ink-csvs", str(ink_csv),
            "--out-csv", str(out_csv),
            "--out-summary-json", str(out_json),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0, p1.stdout + p1.stderr
    assert out_csv.is_file() and out_json.is_file()

    p2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--require-disclosure",
            "--allow-pending-urls",
            "--provenance", str(REPO_ROOT / "config" / "v7_trained_weights_provenance.json"),
            "--unified-disclosure-csv", str(out_csv),
            "--out-dir", str(tmp_path / "audit_out"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert "PASSED=True" in p2.stdout


def test_checked_in_kalamos_s_a_upstream_59_sheets_csv_strict_compliance() -> None:
    up_csv = REPO_ROOT / "config" / "upstream_kalamos_s_a_gp_sheets_59.csv"
    assert up_csv.is_file()

    with up_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == bsd.UNIFIED_CSV_FIELDNAMES
        rows = list(reader)

    assert len(rows) == 59
    counts: dict[str, int] = {}
    forbidden_overlap = {"PHerc1447", "PHerc1451", "PHerc0841", "PHerc0306B", "PHerc0846A", "PHerc0846B"}
    for r in rows:
        assert r["corpus_role"] == "upstream_ink_kalamos_s_a"
        assert r["split"] == "train"
        assert int(r["level"]) == 0
        assert int(r["margin_z"]) == 0
        assert r["is_eligible_scroll"] == "True"
        assert int(r["margin_below_reserved_level0"]) > 0
        assert r["scroll_id"] not in forbidden_overlap
        counts[r["scroll_id"]] = counts.get(r["scroll_id"], 0) + 1

    assert counts == {
        "PHerc0125": 1,
        "PHerc0257": 10,
        "PHerc0800": 2,
        "PHerc0813": 7,
        "PHerc1203": 3,
        "PHerc1218": 36,
    }

    urep = asc.audit_unified_disclosure_csv(up_csv)
    assert urep["verified_rows"] == 59
    assert urep["reserved_violations"] == 0
    assert urep["held_out_leaks"] == []
    assert urep["duplicate_keys"] == 0
    assert urep["internal_path_hits"] == []
    assert urep["issues"] == []
    assert urep["tightest_gp_margins"]["PHerc1218"] == 56


def test_upstream_csvs_merge_cli_and_fail_closed_validation(tmp_path: Path) -> None:
    ink_csv = _write_csv(
        tmp_path / "ink.csv",
        ["scroll", "volume_id", "level", "margin_z", "z0", "z1", "y0", "y1", "x0", "x1", "split", "tag"],
        [
            {
                "scroll": "PHerc0268", "volume_id": "20261223214137", "level": 0, "margin_z": 256,
                "z0": 5000, "z1": 5256, "y0": 1000, "y1": 1256, "x0": 1000, "x1": 1256,
                "split": "train", "tag": "blk_0268_0",
            }
        ],
    )
    plain_upstream = _write_csv(
        tmp_path / "upstream_plain.csv",
        ["scroll", "volume_id", "level", "margin_z", "z0", "z1", "y0", "y1", "x0", "x1", "split", "shard_id"],
        [
            {
                "scroll": "PHerc0813", "volume_id": "20250821151723", "level": 0, "margin_z": 0,
                "z0": 2000, "z1": 2512, "y0": 1000, "y1": 1512, "x0": 1000, "x1": 1512,
                "split": "train", "shard_id": "plain_up_01",
            }
        ],
    )
    up59 = REPO_ROOT / "config" / "upstream_kalamos_s_a_gp_sheets_59.csv"
    out_csv = tmp_path / "unified_with_upstream.csv"
    out_json = tmp_path / "summary_with_upstream.json"

    p1 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_submission_disclosure.py"),
            "--ink-csvs", str(ink_csv),
            "--upstream-csvs", str(up59), str(plain_upstream),
            "--out-csv", str(out_csv),
            "--out-summary-json", str(out_json),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0, p1.stdout + p1.stderr
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["PASSED"] is True
    assert summary["unified_rows"] == 61
    assert summary["by_corpus_role"] == {
        "ink": 1,
        "upstream": 1,
        "upstream_ink_kalamos_s_a": 59,
    }
    assert summary["eligible_gp2027_tightest_margins"]["PHerc1218"]["tightest_margin_below_reserved_level0"] == 56

    p2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_submission_compliance.py"),
            "--strict-release",
            "--require-disclosure",
            "--allow-pending-urls",
            "--provenance", str(REPO_ROOT / "config" / "v7_trained_weights_provenance.json"),
            "--unified-disclosure-csv", str(out_csv),
            "--out-dir", str(tmp_path / "audit_up_out"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert "PASSED=True" in p2.stdout

    # Poisoned --upstream-csvs MUST fail closed on reserved-Z (level 0 & level 1) AND held-out leaks!
    bad_up_res = _write_csv(
        tmp_path / "bad_up_res.csv",
        ["corpus_role", "scroll", "volume_id", "level", "margin_z", "z0", "z1", "y0", "y1", "x0", "x1", "split", "shard_id"],
        [
            {
                "corpus_role": "upstream_ink_kalamos_s_a",
                "scroll": "PHerc1218", "volume_id": "20250521120456", "level": 0, "margin_z": 0,
                "z0": 15000, "z1": 15500, "y0": 1000, "y1": 2000, "x0": 1000, "x1": 2000,
                "split": "train", "shard_id": "bad_res_sheet",
            }
        ],
    )
    with pytest.raises(ReservedRegionViolationError):
        bsd.merge_submission_disclosures(upstream_csvs=[bad_up_res])

    bad_up_lvl1 = _write_csv(
        tmp_path / "bad_up_lvl1.csv",
        ["corpus_role", "scroll", "volume_id", "level", "margin_z", "z0", "z1", "y0", "y1", "x0", "x1", "split", "shard_id"],
        [
            {
                "corpus_role": "upstream_ink_kalamos_s_a",
                "scroll": "PHerc0125", "volume_id": "20250821151825", "level": 1, "margin_z": 0,
                "z0": 6900, "z1": 6950, "y0": 500, "y1": 1000, "x0": 500, "x1": 1000,
                "split": "train", "shard_id": "bad_lvl1_sheet",
            }
        ],
    )
    with pytest.raises(ReservedRegionViolationError):
        bsd.merge_submission_disclosures(upstream_csvs=[bad_up_lvl1])

    bad_up_leak = _write_csv(
        tmp_path / "bad_up_leak.csv",
        ["corpus_role", "scroll", "volume_id", "level", "margin_z", "z0", "z1", "y0", "y1", "x0", "x1", "split", "shard_id"],
        [
            {
                "corpus_role": "upstream_ink_kalamos_s_a",
                "scroll": "PHerc1447", "volume_id": "20250521151220", "level": 0, "margin_z": 0,
                "z0": 3000, "z1": 4000, "y0": 1000, "y1": 2000, "x0": 1000, "x1": 2000,
                "split": "train", "shard_id": "bad_heldout_sheet",
            }
        ],
    )
    with pytest.raises(ValidationLeakageError):
        bsd.merge_submission_disclosures(upstream_csvs=[bad_up_leak])


def test_run_disclosure_empty_z_allowed_only_for_non_gp_and_fail_closed_for_gp(tmp_path: Path) -> None:
    # 1. Pre-cropped 2D non-GP rows (e.g. reader-v2-labels `v2rv2_*`) with empty z0/z1 normalize cleanly to (0, 1)
    #    and deduplicate across multiple --run-disclosure-csvs while passing audit_unified_disclosure_csv!
    cols = [
        "shard_path", "scroll", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1",
        "level", "margin_z", "shard_id", "split",
    ]
    run1 = _write_csv(
        tmp_path / "run1_disclosure.csv",
        cols,
        [
            {
                "shard_path": "/cluster/private/shards/train_v3p1_master_legal.tar::v2rv2_PHerc0009B_00000.npz",
                "scroll": "PHerc0009B", "volume_id": "",
                "z0": "", "z1": "", "y0": "", "y1": "", "x0": "", "x1": "",
                "level": 0, "margin_z": 0, "shard_id": "v2rv2_PHerc0009B_00000", "split": "train",
            },
            {
                "shard_path": "/cluster/private/shards/w18_legal_blank_vctomo.tar::w18blk_PHerc0268_0000.npz",
                "scroll": "PHerc0268", "volume_id": "20261223214137",
                "z0": 4000, "z1": 4256, "y0": 1000, "y1": 1256, "x0": 1000, "x1": 1256,
                "level": 0, "margin_z": 256, "shard_id": "w18blk_PHerc0268_0000", "split": "train",
            },
        ],
    )
    run2 = _write_csv(
        tmp_path / "run2_disclosure.csv",
        cols,
        [
            {
                "shard_path": "/cluster/private/shards/train_v3p1_master_legal.tar::v2rv2_PHerc0009B_00000.npz",
                "scroll": "PHerc0009B", "volume_id": "",
                "z0": "", "z1": "", "y0": "", "y1": "", "x0": "", "x1": "",
                "level": 0, "margin_z": 0, "shard_id": "v2rv2_PHerc0009B_00000", "split": "train",
            },
        ],
    )
    out_csv = tmp_path / "unified_run_non_gp_empty_z.csv"
    out_json = tmp_path / "unified_run_non_gp_empty_z.json"
    summary = bsd.merge_submission_disclosures(
        run_disclosure_csvs=[run1, run2],
        out_csv=out_csv,
        out_summary_json=out_json,
    )
    assert summary["PASSED"] is True
    assert summary["raw_rows_read"] == 3
    assert summary["duplicates_deduped"] == 1
    assert summary["unified_rows"] == 2
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    r_rv2 = [r for r in rows if r["shard_id"] == "v2rv2_PHerc0009B_00000"][0]
    assert int(r_rv2["z0"]) == 0 and int(r_rv2["z1"]) == 1
    assert int(r_rv2["z0_level0"]) == 0 and int(r_rv2["z1_level0"]) == 1
    assert r_rv2["is_eligible_scroll"] == "False"
    assert r_rv2["source_tar"] == "train_v3p1_master_legal.tar"

    urep = asc.audit_unified_disclosure_csv(out_csv)
    assert urep["verified_rows"] == 2
    assert urep["reserved_violations"] == 0
    assert urep["duplicate_keys"] == 0
    assert urep["issues"] == []

    # 2. Eligible GP scroll with missing z0/z1 MUST STILL fail closed!
    bad_gp_empty_z = _write_csv(
        tmp_path / "bad_gp_empty_z.csv",
        cols,
        [
            {
                "shard_path": "train_v3p1_master_legal.tar::bad_gp_0125.npz",
                "scroll": "PHerc0125", "volume_id": "20261223220532",
                "z0": "", "z1": "", "y0": "", "y1": "", "x0": "", "x1": "",
                "level": 0, "margin_z": 0, "shard_id": "bad_gp_0125", "split": "train",
            }
        ],
    )
    with pytest.raises(ValueError, match="Missing required integer field 'z0'"):
        bsd.merge_submission_disclosures(run_disclosure_csvs=[bad_gp_empty_z])

    # 3. Non-GP scroll with HALF-missing z0/z1 MUST STILL fail closed!
    bad_half_z = _write_csv(
        tmp_path / "bad_half_z.csv",
        cols,
        [
            {
                "shard_path": "train_v3p1_master_legal.tar::bad_half_0009B.npz",
                "scroll": "PHerc0009B", "volume_id": "",
                "z0": "100", "z1": "", "y0": "", "y1": "", "x0": "", "x1": "",
                "level": 0, "margin_z": 0, "shard_id": "bad_half_0009B", "split": "train",
            }
        ],
    )
    with pytest.raises(ValueError, match="Missing required integer field 'z1'"):
        bsd.merge_submission_disclosures(run_disclosure_csvs=[bad_half_z])


@pytest.mark.parametrize(
    "marker_field,marker_val",
    [
        ("upstream_repo", "paranke/vesuvius-surface-model-v2"),
        ("filename", "vesuvius-surface-model-v2.safetensors"),
        ("upstream_url", "https://huggingface.co/scrollprize/dinovol_v3_9.6um/resolve/main/model.pt"),
        ("filename", "dinovol_v3_checkpoint.pt"),
        ("upstream_repo", "someone/vesuvius-hard-negatives"),
        ("upstream_url", "https://huggingface.co/yupengtang/vesuvius-3d-ink/resolve/main/ckpt.pt"),
        ("filename", "winding_surface_model_v1.pth"),
    ],
)
def test_download_weights_forbidden_name_markers_synced_with_compliance_audit(
    tmp_path: Path,
    marker_field: str,
    marker_val: str,
) -> None:
    import download_weights as dw

    # Verify full parity: every marker in audit_submission_compliance.FORBIDDEN_MARKERS is enforced!
    assert set(asc.FORBIDDEN_MARKERS).issubset(set(dw.FORBIDDEN_NAME_MARKERS))

    # Real repo manifests must still load cleanly with zero false positives
    real_entries = dw.load_provenance_entries(
        REPO_ROOT / "config" / "weights_provenance.json",
        extra_manifests=[REPO_ROOT / "config" / "v7_trained_weights_provenance.json"],
    )
    assert len(real_entries) >= 20

    # Poisoned manifest matching any forbidden marker MUST fail closed with WeightVerificationError!
    entry = {
        "filename": "clean.safetensors",
        "sha256": "1" * 64,
        "upstream_repo": "clean/repo",
        "upstream_url": "https://huggingface.co/clean/repo/resolve/main/clean.safetensors",
        "license": "MIT",
        "grand_prize_reserved_overlap": False,
    }
    entry[marker_field] = marker_val
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps({"reserved_third_zero_overlap_verified": True, "weights": {"bad_w": entry}}),
        encoding="utf-8",
    )
    with pytest.raises(dw.WeightVerificationError, match="forbidden marker"):
        dw.load_provenance_entries(bad_manifest)


def test_v13_peeled_disclosure_mode_allows_0841_and_blocks_heldout_and_reserved(tmp_path: Path) -> None:
    """Verify --allow-legal-gp-v13-scrolls permits v13ink_0841_* while keeping v12 strict and blocking leaks."""
    cols = [
        "shard_path", "scroll", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1",
        "level", "margin_z", "shard_id", "split",
    ]
    run_v13 = _write_csv(
        tmp_path / "run_v13.csv",
        cols,
        [
            {
                "shard_path": "/cluster/v13_peeled_ink_dual.tar::v13ink_0841_human936_z12928_y2944_x3712_p02.npz",
                "scroll": "PHerc0841", "volume_id": "20250821151531",
                "z0": 12928, "z1": 13184, "y0": 2944, "y1": 3200, "x0": 3712, "x1": 3968,
                "level": 0, "margin_z": 256,
                "shard_id": "v13ink_0841_human936_z12928_y2944_x3712_p02", "split": "train",
            },
            {
                "shard_path": "/cluster/v13_peeled_ink_dual.tar::v13ink_1447_w060_2026_z11000_y2000_x2000_p01.npz",
                "scroll": "PHerc1447", "volume_id": "20261223155235",
                "z0": 11000, "z1": 11256, "y0": 2000, "y1": 2256, "x0": 2000, "x1": 2256,
                "level": 0, "margin_z": 256,
                "shard_id": "v13ink_1447_w060_2026_z11000_y2000_x2000_p01", "split": "train",
            },
        ],
    )

    # 1. Legacy v12 Stage-2 mode MUST STILL block PHerc0841 in run_disclosure
    with pytest.raises(ValidationLeakageError, match="PHerc0841"):
        bsd.merge_submission_disclosures(
            run_disclosure_csvs=[run_v13],
            blocked_scrolls=bsd.STRICT_STAGE2_LOCKBOX_SCROLLS,
            allow_v13_peeled_0841=False,
        )

    # 2. v13 mode MUST pass and audit cleanly with 0 leaks
    out_csv = tmp_path / "v13_unified.csv"
    out_json = tmp_path / "v13_summary.json"
    summary = bsd.merge_submission_disclosures(
        run_disclosure_csvs=[run_v13],
        out_csv=out_csv,
        out_summary_json=out_json,
        blocked_scrolls=bsd.STRICT_V13_LOCKBOX_SCROLLS,
        allow_v13_peeled_0841=True,
    )
    assert summary["PASSED"] is True
    assert summary["unified_rows"] == 2
    assert summary["reserved_violations"] == 0

    urep_v13 = asc.audit_unified_disclosure_csv(
        out_csv,
        blocked_scrolls=asc._STRICT_STAGE2_BLOCKED_SCROLLS,
        enforce_stage2_run_exclusions=True,
        allow_v13_peeled_0841=True,
    )
    assert urep_v13["verified_rows"] == 2
    assert urep_v13["reserved_violations"] == 0
    assert urep_v13["held_out_leaks"] == []
    assert urep_v13["issues"] == []

    # 3. Same unified CSV audited under strict v12 mode MUST still flag PHerc0841
    urep_v12 = asc.audit_unified_disclosure_csv(
        out_csv,
        blocked_scrolls=asc._STRICT_STAGE2_BLOCKED_SCROLLS,
        enforce_stage2_run_exclusions=True,
        allow_v13_peeled_0841=False,
    )
    assert len(urep_v12["held_out_leaks"]) == 1

    # 4. v13 mode MUST STILL block PHerc0358, w058, and Lockbox PHerc0306B!
    for bad_sc, bad_vid, bad_sid in (
        ("PHerc0358", "20261223203033", "v13ink_0358_z5000_p01"),
        ("PHerc1447", "20261223155235", "v13ink_1447_w058_z11000_p01"),
        ("PHerc0306B", "20250521130000", "v13ink_0306b_z5000_p01"),
    ):
        bad_csv = _write_csv(
            tmp_path / f"bad_{bad_sid}.csv",
            cols,
            [
                {
                    "shard_path": f"/cluster/v13_peeled_ink_dual.tar::{bad_sid}.npz",
                    "scroll": bad_sc, "volume_id": bad_vid,
                    "z0": 5000, "z1": 5256, "y0": 1000, "y1": 1256, "x0": 1000, "x1": 1256,
                    "level": 0, "margin_z": 256, "shard_id": bad_sid, "split": "train",
                }
            ],
        )
        with pytest.raises(ValidationLeakageError):
            bsd.merge_submission_disclosures(
                run_disclosure_csvs=[bad_csv],
                blocked_scrolls=bsd.STRICT_V13_LOCKBOX_SCROLLS,
                allow_v13_peeled_0841=True,
            )
