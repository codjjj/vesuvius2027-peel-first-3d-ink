"""Comprehensive test suite for Reserved-Z Firewall and TrainingRegionLogger."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

# Ensure src/ is importable without requiring editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius3d.reserved_guard import (  # noqa: E402
    ReservedRegionViolationError,
    ReservedZGuard,
    TrainingRegionLogger,
    assert_crop_allowed,
    get_reserved_z_start,
    is_crop_allowed,
    is_eligible_scroll,
    load_eligible_scrolls,
    normalize_scroll_id,
    normalize_volume_id,
)

# Ground-truth table independently cross-checked against S3 metadata.json,
# yupengtang/vesuvius-3d-ink scrolls.tsv, and Qualzz20/ATLAS-15k (rev fabd0c5).
EXPECTED_13_SCROLLS = {
    "PHerc0125": ("20250821151825", 20840, 13893),
    "PHerc0191": ("20250821151635", 18977, 12651),
    "PHerc0211": ("20250821151803", 19416, 12944),
    "PHerc0257": ("20250821151750", 18872, 12581),
    "PHerc0268": ("20251110183117", 14833, 9888),
    "PHerc0358": ("20250821151737", 14744, 9829),
    "PHerc0800": ("20250521135224", 24298, 16198),
    "PHerc0813": ("20250821151723", 16993, 11328),
    "PHerc0826": ("20250821151701", 16920, 11280),
    "PHerc1203": ("20250820131727", 18977, 12651),
    "PHerc1218": ("20250521120456", 23247, 15498),
    "PHerc1447": ("20250521151220", 24297, 16198),
    "PHerc1545": ("20250821151648", 20961, 13974),
}


def test_config_completeness_and_exact_cutoffs():
    cfg = load_eligible_scrolls()
    assert cfg["n_eligible_scrolls"] == 13
    assert cfg["n_eligible_volumes"] == 23
    assert set(cfg["scrolls"].keys()) == set(EXPECTED_13_SCROLLS.keys())
    for scroll, (orig_vid, z_orig, z_res) in EXPECTED_13_SCROLLS.items():
        sc = cfg["scrolls"][scroll]
        assert sc["original_volume_id"] == orig_vid
        assert sc["z_orig"] == z_orig
        assert sc["z_reserved_start"] == z_res
        assert sc["z_reserved_start"] == (2 * z_orig) // 3
        assert sc["volumes"][orig_vid]["shape_zyx"][0] == z_orig
        assert sc["volumes"][orig_vid]["physical_z_alignment"]["z_reserved_start"] == z_res


@pytest.mark.parametrize(
    "scroll,orig_vid,z_res",
    [(s, v, zr) for s, (v, _, zr) in EXPECTED_13_SCROLLS.items()],
)
def test_exact_boundary_all_13_original_volumes(scroll: str, orig_vid: str, z_res: int):
    # Half-open [z_res - 256, z_res): last voxel is z_res - 1 -> ALLOWED
    rec = assert_crop_allowed(scroll, orig_vid, z_res - 256, z_res, y0=100, y1=356, x0=100, x1=356)
    assert rec["margin_below_reserved_level0"] == 0
    assert rec["is_eligible_scroll"] is True

    # [z_res - 256, z_res + 1): includes voxel z_res -> MUST RAISE
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed(scroll, orig_vid, z_res - 256, z_res + 1)

    # Margin padding pushes [z_res - 256, z_res) to z_res + 1 -> MUST RAISE
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed(scroll, orig_vid, z_res - 256, z_res, margin_z=1)

    # Margin padding reaching exactly z_res -> ALLOWED
    rec_m = assert_crop_allowed(scroll, orig_vid, z_res - 288, z_res - 32, margin_z=32)
    assert rec_m["padded_z1_level0"] == z_res
    assert rec_m["margin_below_reserved_level0"] == 0

    # Margin padding 1 voxel over -> MUST RAISE
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed(scroll, orig_vid, z_res - 288, z_res - 32, margin_z=33)


def test_20261223_vctomo_alternate_volumes_non_rigid_alignment():
    cfg = load_eligible_scrolls()
    alt_scrolls = [s for s, d in cfg["scrolls"].items() if len(d["eligible_volume_ids"]) == 2]
    assert len(alt_scrolls) == 10

    for s in alt_scrolls:
        d = cfg["scrolls"][s]
        alt_vid = d["eligible_volume_ids"][1]
        assert alt_vid.startswith("20261223")
        alt_vol = d["volumes"][alt_vid]
        phys = alt_vol["physical_z_alignment"]
        z_safe = phys["z_reserved_start"]
        assert z_safe == phys["z_reserved_start_exact_min"] - 64

        # Exactly at safe cutoff -> ALLOWED
        rec = assert_crop_allowed(s, alt_vid, z_safe - 256, z_safe)
        assert rec["z_reserved_start_level0"] == z_safe

        # 1 slice past safe cutoff -> BLOCKED
        with pytest.raises(ReservedRegionViolationError):
            assert_crop_allowed(s, alt_vid, z_safe - 256, z_safe + 1)

    # Critical regression checks against naive 2/3*Z_new and unshifted Z_orig bugs:
    # 1. PHerc0211 20261223201402 has Z_new=19982 (naive 2/3 = 13321), but HARMOS z_orig=12944
    #    maps to z_new=12977.65 (safe cutoff = 12913). Naive 13321 leaks 340+ slices -> MUST BLOCK!
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc0211", "20261223201402", 13000, 13256)
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc0211", "20261223201402", 12800, 12978)
    assert is_crop_allowed("PHerc0211", "20261223201402", 12657, 12913) is True

    # 2. PHerc1447 20261223155235 has negative shift (-73..0 vx): z_orig=16198 maps to z_new=16172.90!
    #    Using the original cutoff 16198 on the vctomo volume leaks 25 slices -> MUST BLOCK!
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc1447", "20261223155235", 15942, 16198)
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc1447", "20261223155235", 15916, 16173)
    assert is_crop_allowed("PHerc1447", "20261223155235", 15852, 16108) is True

    # 3. PHerc1218 20261223210333 also has negative shift (-70..-1 vx): z_orig=15498 -> z_new=15473.96
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc1218", "20261223210333", 15242, 15498)
    assert is_crop_allowed("PHerc1218", "20261223210333", 15153, 15409) is True

    # 4. PHerc0125 earlier Dec 2 vctomo 20261202110721 (S3 official affine)
    z_res_dec2 = get_reserved_z_start("PHerc0125", "20261202110721")
    assert z_res_dec2 is not None and z_res_dec2 < 13930
    assert is_crop_allowed("PHerc0125", "20261202110721", 0, z_res_dec2) is True
    assert is_crop_allowed("PHerc0125", "20261202110721", 0, z_res_dec2 + 1) is False


def test_unregistered_higher_res_and_unknown_volumes_fail_closed():
    # PHerc1203 2.403 um higher-res scan has no landmark registration -> fail-closed
    assert get_reserved_z_start("PHerc1203", "20260319130212") == 0
    with pytest.raises(ReservedRegionViolationError, match="unregistered"):
        assert_crop_allowed("PHerc1203", "20260319130212", 0, 256)

    # PHerc1447 8.139 um 99 keV Dec 2026 remount scan -> fail-closed
    assert get_reserved_z_start("PHerc1447", "20261223111419") == 0
    with pytest.raises(ReservedRegionViolationError, match="unregistered"):
        assert_crop_allowed("PHerc1447", "20261223111419", 0, 256)

    # Completely unknown/future volume ID on an eligible scroll -> fail-closed
    with pytest.raises(ReservedRegionViolationError, match="FAIL-CLOSED"):
        assert_crop_allowed("PHerc0125", "20270101000000", 0, 100)
    with pytest.raises(ReservedRegionViolationError, match="FAIL-CLOSED"):
        get_reserved_z_start("PHerc0800", "20261231999999")


def test_downsampled_pyramid_levels():
    # PHerc0125 orig z_reserved_start = 13893 (odd!).
    # At level=1 (2x), voxel 6946 covers level-0 [13892, 13894) -> overlaps 13893!
    assert get_reserved_z_start("PHerc0125", "20250821151825", level=1) == 6946
    rec_ok = assert_crop_allowed("PHerc0125", "20250821151825", 6818, 6946, level=1)
    assert rec_ok["z1_level0"] == 13892
    assert rec_ok["margin_below_reserved_level0"] == 1

    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc0125", "20250821151825", 6818, 6947, level=1)

    # margin_z=1 at level=1 expands by 2 level-0 voxels -> 13892 + 2 = 13894 > 13893 -> BLOCKED
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc0125", "20250821151825", 6818, 6946, margin_z=1, level=1)

    # PHerc0211 orig z_reserved_start = 12944 (divisible by 4 -> level=2 exact 3236)
    assert get_reserved_z_start("PHerc0211", "20250821151803", level=2) == 3236
    assert is_crop_allowed("PHerc0211", "20250821151803", 3100, 3236, level=2) is True
    assert is_crop_allowed("PHerc0211", "20250821151803", 3100, 3237, level=2) is False


def test_non_eligible_scrolls_allowed():
    for non_elig in ("PHerc0841", "PHerc0139", "PHercParis4", "PHerc0009B", "PHerc1667", "PHerc0846A", "PHerc0846B"):
        assert is_eligible_scroll(non_elig) is False
        assert get_reserved_z_start(non_elig, "20250821151531") is None
        rec = assert_crop_allowed(non_elig, "20250821151531", 18000, 19400, margin_z=64)
        assert rec["is_eligible_scroll"] is False
        assert rec["z_reserved_start_level0"] is None


def test_alias_and_url_canonicalization_prevents_bypass():
    for alias in ("PHerc0125", "pherc0125", "PHerc. 0125", "PHerc 125", "0125", "125"):
        assert normalize_scroll_id(alias) == "PHerc0125"
        assert is_eligible_scroll(alias) is True
        with pytest.raises(ReservedRegionViolationError):
            assert_crop_allowed(alias, "20250821151825", 13800, 13894)

    s3_url = (
        "s3://vesuvius-challenge-open-data/PHerc1447/volumes/"
        "20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0"
    )
    assert normalize_volume_id(s3_url) == "20261223155235"
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("pherc. 1447", s3_url, 15942, 16198)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        assert_crop_allowed("PHerc0841", "20250821151531", -1, 100)
    with pytest.raises(ValueError):
        assert_crop_allowed("PHerc0841", "20250821151531", 100, 100)
    with pytest.raises(ValueError):
        assert_crop_allowed("PHerc0841", "20250821151531", 100, 90)
    with pytest.raises(ValueError):
        assert_crop_allowed("PHerc0841", "20250821151531", 0, 100, margin_z=-1)
    with pytest.raises(ValueError):
        assert_crop_allowed("PHerc0841", "20250821151531", 0, 100, y0=50)
    with pytest.raises(ValueError):
        assert_crop_allowed("PHerc0841", "20250821151531", 0, 100, level=-1)


def test_training_region_logger_and_audit_verification(tmp_path: Path):
    csv_log = tmp_path / "disclosure" / "training_regions.csv"
    jsonl_log = tmp_path / "disclosure" / "training_regions.jsonl"
    logger = TrainingRegionLogger(csv_path=csv_log, jsonl_path=jsonl_log)
    guard = ReservedZGuard(default_margin_z=16, logger=logger)

    guard.check(
        "PHerc0841",
        "20250821151531",
        12000,
        12256,
        y0=3000,
        y1=3256,
        x0=3500,
        x1=3756,
        source_dataset="GreenTomato5/herculaneum-strips",
        tag="non-elig",
    )
    guard.check(
        "PHerc0211",
        "20250821151803",
        7500,
        9320,
        y0=3200,
        y1=4300,
        x0=2480,
        x1=4300,
        source_dataset="public-segment-lower-2-3",
        tag="elig-safe",
    )
    guard.check(
        "PHerc1447",
        "20261223155235",
        11000,
        14000,
        source_dataset="vctomo-safe",
        tag="vctomo",
    )

    # Attempted violation MUST raise and MUST NOT append to either log file
    with pytest.raises(ReservedRegionViolationError):
        guard.check("PHerc1447", "20261223155235", 16000, 16100)  # +16 margin -> 16116 > 16108

    assert logger.count == 3

    # Verify both CSV and JSONL logs pass independent re-audit
    csv_report = TrainingRegionLogger.verify_log_file(csv_log)
    jsonl_report = TrainingRegionLogger.verify_log_file(jsonl_log)
    assert csv_report["verified_rows"] == 3
    assert csv_report["violations"] == 0
    assert jsonl_report["verified_rows"] == 3
    assert set(csv_report["by_scroll"].keys()) == {"PHerc0211", "PHerc0841", "PHerc1447"}
    assert csv_report["by_scroll"]["PHerc0211"]["min_margin_below_reserved_level0"] == 12944 - (9320 + 16)

    # Tampering a log file with a violating crop MUST be caught by verify_log_file
    with jsonl_log.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "scroll": "PHerc0125",
                    "volume_id": "20250821151825",
                    "z0": 13800,
                    "z1": 14056,
                    "margin_z": 0,
                    "level": 0,
                }
            )
            + "\n"
        )
    with pytest.raises(ReservedRegionViolationError):
        TrainingRegionLogger.verify_log_file(jsonl_log)

    # Confirm CSV header & row count remained intact (3 rows)
    with csv_log.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3


def test_p0_p1_fail_closed_hardening():
    # P0: unknown / suffixed scroll names MUST fail closed even with known volume IDs
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc1447-w060", "20250521151220", 20000, 20256)
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc0125-sheet-01", "20250821151825", 0, 256)
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc. No. 125", "20250821151825", 0, 256)
    # P0: mismatched eligible volume_id paired with non-eligible scroll MUST fail closed
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc0841", "20250521151220", 20000, 20256)
    # P1: volume_id=None MUST fail closed on eligible scrolls
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed("PHerc1447", None, 15942, 16198)
    with pytest.raises(ReservedRegionViolationError):
        get_reserved_z_start("PHerc1447", None)
    # P1: trailing pyramid /N in Zarr URL mismatching level MUST fail closed
    with pytest.raises(ReservedRegionViolationError):
        assert_crop_allowed(
            "PHerc1447",
            "s3://vesuvius-challenge-open-data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/2",
            4050,
            4160,
            level=0,
        )
    # P1: multiple distinct 14-digit IDs in path MUST fail closed
    with pytest.raises(ReservedRegionViolationError):
        normalize_volume_id("/data/20250521151220/20261223155235.zarr")
    # P2: TrainingRegionLogger must be picklable for spawn workers
    import pickle
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        lg = TrainingRegionLogger(csv_path=Path(td) / "a.csv")
        lg2 = pickle.loads(pickle.dumps(lg))
        assert lg2.csv_path == lg.csv_path
