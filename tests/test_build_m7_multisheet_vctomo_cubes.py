"""Unit tests for multi-sheet 192^3 SurfaceM7-vctomo cube builder & compliance firewall."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import build_m7_multisheet_vctomo_cubes as m7b
from vesuvius3d.data.harvest_shards import ValidationLeakageError
from vesuvius3d.reserved_guard import ReservedRegionViolationError


def _make_flat_z_sheet(
    z_plane: float,
    x0: float = 8.0,
    x1: float = 56.0,
    y0: float = 8.0,
    y1: float = 56.0,
    step: float = 4.0,
    flip_normal: bool = False,
) -> np.ndarray:
    xs = np.arange(x0, x1 + 0.1, step, dtype=np.float32)
    ys = np.arange(y0, y1 + 0.1, step, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    if flip_normal:
        xx = xx[:, ::-1].copy()
        yy = yy[:, ::-1].copy()
    zz = np.full_like(xx, float(z_plane))
    return np.stack((xx, yy, zz), axis=-1)


def test_multisheet_sandwiched_gap_and_outer_ignore_mask() -> None:
    """3 parallel ROSSAAT sheets produce exact sandwiched y=0 gaps while keeping untraced outer regions IGNORE."""
    cs = 64
    # 3 traced sheets at z=20, 28, 36 (gap = 8 vx <= 14 vx); sheet 2 intentionally has flipped normal!
    s1 = _make_flat_z_sheet(20.0, step=4.0, flip_normal=False)
    s2 = _make_flat_z_sheet(28.0, step=4.0, flip_normal=True)
    s3 = _make_flat_z_sheet(36.0, step=4.0, flip_normal=False)

    prior, pstats = m7b.rasterize_multisheet_hull_prior(
        rossaat_meshes_xyz=[s1, s2, s3],
        atlas_meshes_xyz=[],
        origin_zyx=(0, 0, 0),
        cube_size=cs,
        surf_radius_vx=1.5,
        gap_min_vx=2.0,
        max_sandwich_gap_vx=14.0,
        rossaat_subdiv=5,
    )
    assert pstats["active_rossaat_sheets"] == 3
    assert pstats["surf_voxels"] > 0
    assert pstats["sandwich_voxels"] > 0

    # Synthetic CT: bright papyrus on sheets (160) + UNTRACED 4th outer sheet at z=44 (160), dark air (30) elsewhere
    ct = np.full((cs, cs, cs), 30, dtype=np.uint8)
    for zp in (20, 28, 36, 44):
        ct[zp - 1 : zp + 2, 8:56, 8:56] = 160

    label, lstats = m7b.synthesize_multisheet_m7_label(ct, prior)

    # Interior XY center (y=32, x=32):
    # 1) All 3 traced sheets have 3-vx surface band y=1
    for zp in (20, 28, 36):
        assert label[zp, 32, 32] == m7b.M7_SURF
        assert label[zp - 1, 32, 32] == m7b.M7_SURF
        assert label[zp + 1, 32, 32] == m7b.M7_SURF

    # 2) Sandwiched midpoints z=24 (between 20 & 28) and z=32 (between 28 & 36) MUST be y=0 (BG)!
    assert label[24, 32, 32] == m7b.M7_BG
    assert label[32, 32, 32] == m7b.M7_BG

    # 3) Outer regions (z < 18, z > 38 — including the untraced 4th outer sheet at z=44 AND outer air at z=16, 40!)
    #    MUST remain strictly IGNORE (2) so untraced outer sheets NEVER create false negatives!
    assert np.all(label[:18, :, :] == m7b.M7_IGNORE)
    assert np.all(label[39:, :, :] == m7b.M7_IGNORE)
    assert label[44, 32, 32] == m7b.M7_IGNORE

    # 4) Lateral outside region (x < 6 or x > 58) MUST stay IGNORE (2)
    assert np.all(label[:, :, :5] == m7b.M7_IGNORE)
    assert np.all(label[:, :, 60:] == m7b.M7_IGNORE)
    assert lstats["bg_sandwich_voxels"] > 0
    assert lstats["bg_voxels"] == lstats["bg_sandwich_voxels"]


def test_wide_gap_with_missed_middle_sheet_stays_ignore() -> None:
    """If two traced sheets are > max_sandwich_gap_vx apart (or contain bright untraced papyrus), stay IGNORE."""
    cs = 64
    # Two sheets 24 vx apart (> max_sandwich_gap_vx=14) with an untraced middle sheet at z=32
    s_lo = _make_flat_z_sheet(20.0, step=4.0)
    s_hi = _make_flat_z_sheet(44.0, step=4.0)
    prior, _ = m7b.rasterize_multisheet_hull_prior(
        rossaat_meshes_xyz=[s_lo, s_hi],
        origin_zyx=(0, 0, 0),
        cube_size=cs,
        max_sandwich_gap_vx=14.0,
        rossaat_subdiv=5,
    )
    ct = np.full((cs, cs, cs), 30, dtype=np.uint8)
    ct[31:34, 8:56, 8:56] = 155
    label, _ = m7b.synthesize_multisheet_m7_label(ct, prior)
    assert np.all(label[23:42, 32, 32] == m7b.M7_IGNORE)

    # Even within a 10-vx gap, a bright untraced papyrus peak (ct=140 > sandwich_ct_max=90) stays IGNORE!
    s_a = _make_flat_z_sheet(20.0, step=4.0)
    s_b = _make_flat_z_sheet(30.0, step=4.0)
    prior2, _ = m7b.rasterize_multisheet_hull_prior(
        rossaat_meshes_xyz=[s_a, s_b],
        origin_zyx=(0, 0, 0),
        cube_size=cs,
        max_sandwich_gap_vx=14.0,
        rossaat_subdiv=5,
    )
    ct2 = np.full((cs, cs, cs), 30, dtype=np.uint8)
    ct2[25, 8:56, 8:56] = 140  # bright anomaly inside gap
    lbl2, _ = m7b.synthesize_multisheet_m7_label(ct2, prior2, sandwich_ct_max=90)
    assert lbl2[25, 32, 32] == m7b.M7_IGNORE
    assert lbl2[23, 32, 32] == m7b.M7_BG


def test_atlas_manual_gt_patch_strict_y1_and_ignore() -> None:
    """Astra P1 #8: Single HARMOS ATLAS-15k patch emits ONLY y=1 (|d|<=1.5) and y=2 (IGNORE) everywhere else (0 flank y=0!)."""
    cs = 64
    atlas_patch = _make_flat_z_sheet(32.0, x0=16.0, x1=48.0, y0=16.0, y1=48.0, step=2.0)
    prior, pstats = m7b.rasterize_multisheet_hull_prior(
        rossaat_meshes_xyz=[],
        atlas_meshes_xyz=[atlas_patch],
        origin_zyx=(0, 0, 0),
        cube_size=cs,
        surf_radius_vx=1.5,
        gap_min_vx=2.0,
        atlas_subdiv=3,
    )
    assert pstats["active_atlas_sheets"] == 1
    assert pstats["sandwich_voxels"] == 0

    ct = np.full((cs, cs, cs), 35, dtype=np.uint8)
    ct[31:34, 16:48, 16:48] = 165
    label, lstats = m7b.synthesize_multisheet_m7_label(ct, prior)

    assert label[32, 32, 32] == m7b.M7_SURF
    assert label[31, 32, 32] == m7b.M7_SURF
    assert label[33, 32, 32] == m7b.M7_SURF
    # Strictly ZERO single-sheet flank background voxels anywhere!
    assert lstats["bg_voxels"] == 0
    assert label[29, 32, 32] == m7b.M7_IGNORE
    assert label[35, 32, 32] == m7b.M7_IGNORE
    assert label[32, 6, 6] == m7b.M7_IGNORE


def test_fail_closed_firewall_blocks_reserved_heldout_and_0800_moat() -> None:
    """Firewall blocks held-out/lockbox scrolls, margin_z=256 reserved overlap, and PHerc0800 blank moat."""
    # 1. All 8 held-out/stress/lockbox scrolls strictly blocked
    for sc in ("PHerc1447", "PHerc0211", "PHerc0826", "PHerc1545", "PHerc0841", "PHerc0306B", "PHerc0846A", "PHerc0846B"):
        with pytest.raises(ValidationLeakageError):
            m7b.assert_multisheet_train_cube_allowed(
                scroll=sc, volume_id="20261223201402",
                z0=3000, z1=3192, y0=1000, y1=1192, x0=1000, x1=1192,
            )

    # 2. Eligible scroll 20261223 reserved cutoff + margin_z=256 (PHerc0125 20261223220532 z_cut=13865 -> max z1=13609)
    with pytest.raises(ReservedRegionViolationError):
        m7b.assert_multisheet_train_cube_allowed(
            scroll="PHerc0125", volume_id="20261223220532",
            z0=13418, z1=13610, y0=1000, y1=1192, x0=1000, x1=1192,
            margin_z=256,
        )
    rec = m7b.assert_multisheet_train_cube_allowed(
        scroll="PHerc0125", volume_id="20261223220532",
        z0=13417, z1=13609, y0=1000, y1=1192, x0=1000, x1=1192,
        margin_z=256,
    )
    assert rec["margin_below_reserved_level0"] == 0

    # 3. margin_z < 256 refused
    with pytest.raises(ValueError):
        m7b.assert_multisheet_train_cube_allowed(
            scroll="PHerc0125", volume_id="20261223220532",
            z0=4000, z1=4192, y0=1000, y1=1192, x0=1000, x1=1192,
            margin_z=64,
        )

    # 4. PHerc0800 blank moat [11500-256, 14000+256) strictly blocked, outside allowed
    with pytest.raises(ValidationLeakageError):
        m7b.assert_multisheet_train_cube_allowed(
            scroll="PHerc0800", volume_id="20250521135224",
            z0=11100, z1=11292, y0=1000, y1=1192, x0=1000, x1=1192,
            margin_z=256,
        )
    rec800 = m7b.assert_multisheet_train_cube_allowed(
        scroll="PHerc0800", volume_id="20250521135224",
        z0=8000, z1=8192, y0=1000, y1=1192, x0=1000, x1=1192,
        margin_z=256,
    )
    assert rec800["scroll"] == "PHerc0800"


def test_build_single_cube_npz_and_plan_disclosure(tmp_path: Path) -> None:
    """End-to-end synthetic cube .npz writer + planner disclosure CSV/JSON verification."""
    cs = 32
    ct = np.full((cs, cs, cs), 30, dtype=np.uint8)
    s1 = _make_flat_z_sheet(5008.0, x0=1004.0, x1=1028.0, y0=1004.0, y1=1028.0, step=4.0)
    s2 = _make_flat_z_sheet(5016.0, x0=1004.0, x1=1028.0, y0=1004.0, y1=1028.0, step=4.0)
    s3 = _make_flat_z_sheet(5024.0, x0=1004.0, x1=1028.0, y0=1004.0, y1=1028.0, step=4.0)
    for zp in (8, 16, 24):
        ct[zp - 1 : zp + 2, 4:28, 4:28] = 160

    npz_p = tmp_path / "cube_ok.npz"
    res = m7b.build_single_cube_npz(
        ct_u8=ct,
        rossaat_meshes_xyz=[s1, s2, s3],
        atlas_meshes_xyz=[],
        scroll="PHerc0125",
        volume_id="20261223220532",
        origin_zyx=(5000, 1000, 1000),
        out_npz_path=npz_p,
        margin_z=256,
    )
    assert npz_p.is_file()
    assert res["label_stats"]["surf_voxels"] > 0
    assert res["label_stats"]["bg_sandwich_voxels"] > 0

    # Synthetic planner test with HARMOS transform (Astra P1 #7):
    # - PHerc0139 has real HARMOS JSON shifting old->new by (+15x, -10y, +42z) -> mapped bbox differs from nabu!
    # - PHerc0814 has NO HARMOS JSON -> skipped cleanly (NEVER copies unwarped nabu coords!)
    # - PHerc0125 patch near reserved cutoff where HARMOS +42z shift pushes it over z_cut-256 -> blocked!
    harmos_dir = tmp_path / "harmos"
    harmos_dir.mkdir()
    # new_to_old affine shifting (-15x, +10y, -42z) => old_to_new shifts (+15x, -10y, +42z)
    h_spec = {
        "transformation_matrix": [
            [1.0, 0.0, 0.0, -15.0],
            [0.0, 1.0, 0.0, 10.0],
            [0.0, 0.0, 1.0, -42.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
    (harmos_dir / "PHerc0139_transform.json").write_text(json.dumps(h_spec), encoding="utf-8")
    (harmos_dir / "PHerc0125_transform.json").write_text(json.dumps(h_spec), encoding="utf-8")

    ross_idx = tmp_path / "ross.json"
    atlas_idx = tmp_path / "atlas.json"
    ross_idx.write_text(json.dumps({
        "sheets": [
            {"scroll": "PHerc0125", "piece": f"P{i}", "volume_id": "20261223220532", "tifxyz_dir": f"/tmp/P{i}", "bbox_zyx": [5000, 5200, 1000, 1200, 1000, 1200]}
            for i in range(3)
        ] + [
            {"scroll": "PHerc1447", "piece": f"H{i}", "volume_id": "20261223155235", "tifxyz_dir": f"/tmp/H{i}", "bbox_zyx": [5000, 5200, 1000, 1200, 1000, 1200]}
            for i in range(4)
        ]
    }), encoding="utf-8")
    atlas_idx.write_text(json.dumps({
        "patches": [
            {"id": "A0", "scroll": "PHerc0139", "volume_id": "20250728140407", "parquet": "train-00000.parquet", "row_idx": 0, "bbox_zyx": [4000, 4200, 2000, 2200, 2000, 2200]},
            {"id": "A_NO_HARMOS", "scroll": "PHerc0814", "volume_id": "20250804134230", "parquet": "train-00000.parquet", "row_idx": 1, "bbox_zyx": [4000, 4200, 2000, 2200, 2000, 2200]},
            # PHerc0125 nabu z_res=13893 (m256->13637), vctomo z_res=13865 (m256->13609):
            # nabu [13400, 13592] is safe on nabu, BUT HARMOS +42z maps to [13442, 13634] > 13609 -> MUST BE BLOCKED!
            {"id": "A_WARP_BLOCKED", "scroll": "PHerc0125", "volume_id": "20250821151825", "parquet": "train-00000.parquet", "row_idx": 2, "bbox_zyx": [13400, 13592, 2000, 2200, 2000, 2200]},
        ]
    }), encoding="utf-8")

    out_plan_dir = tmp_path / "plan_out"
    plan = m7b.plan_multisheet_vctomo_cubes(
        rossaat_index_path=ross_idx,
        atlas_index_path=atlas_idx,
        out_dir=out_plan_dir,
        harmos_dir=harmos_dir,
        cube_size=192,
        margin_z=256,
        min_rossaat_sheets=3,
        target_rossaat_cubes=10,
        target_atlas_cubes=10,
    )
    assert plan["disclosure_audit"]["violations"] == 0
    assert plan["rossaat_multisheet_cubes"] >= 1
    assert plan["atlas15k_harmos_cubes"] == 1
    assert plan["skipped_no_harmos"] == {"PHerc0814": 1}
    assert "PHerc1447" not in plan["by_scroll"]

    # Verify A0 was actually HARMOS-warped by (+42z, -10y, +15x)!
    atlas_cube = [c for c in plan["cubes"] if c["source_kind"] == "atlas15k_harmos"][0]
    assert atlas_cube["bbox_zyx"][0] == atlas_cube["source_nabu_bbox_zyx"][0] + 42
    assert atlas_cube["bbox_zyx"][2] == atlas_cube["source_nabu_bbox_zyx"][2] - 10
    assert atlas_cube["bbox_zyx"][4] == atlas_cube["source_nabu_bbox_zyx"][4] + 15

    assert (out_plan_dir / "disclosure_regions_m7_multisheet_vctomo.csv").is_file()
    disc_rows = json.loads((out_plan_dir / "disclosure_regions_m7_multisheet_vctomo.json").read_text())
    assert len(disc_rows) == plan["total_cubes"]
    for row in disc_rows:
        for col in ("scroll_id", "volume_id", "z0", "z1", "y0", "y1", "x0", "x1"):
            assert col in row


def test_build_and_finalize_mode_with_mocked_s3_array(tmp_path: Path) -> None:
    """End-to-end test for `--mode build` + `--mode finalize` using a mocked S3 array (zero network I/O)."""
    cs = 32
    gp_dir = tmp_path / "geom_priors"
    gp_dir.mkdir()
    prior = np.full((cs, cs, cs), m7b.PRIOR_OUTSIDE, dtype=np.uint8)
    prior[10:13, 4:28, 4:28] = m7b.PRIOR_SURF
    prior[15:18, 4:28, 4:28] = m7b.PRIOR_SANDWICH
    np.savez_compressed(gp_dir / "m7ms_ross_PHerc0139_0000_gp.npz", geom_prior=prior)

    plan_p = tmp_path / "ready_plan.json"
    plan_p.write_text(json.dumps({
        "margin_z": 256,
        "cubes": [{
            "cube_id": "m7ms_ross_PHerc0139_0000",
            "source_kind": "rossaat_multisheet",
            "scroll": "PHerc0139",
            "volume_id": "20261223220525",
            "vctomo_s3": "s3://mock/PHerc0139/0",
            "cube_size": cs,
            "bbox_zyx": [10, 42, 10, 42, 10, 42],
            "energy_kev": 113,
            "voxel_um": 9.362,
            "gp_file": "m7ms_ross_PHerc0139_0000_gp.npz",
        }],
    }), encoding="utf-8")

    # Mock remote 64^3 S3 volume: bright sheet (150), dark sandwiched gap (35)
    mock_vol = np.full((64, 64, 64), 35, dtype=np.uint8)
    mock_vol[20:23, 14:38, 14:38] = 150

    out_dir = tmp_path / "built_out"
    res = m7b.build_multisheet_cubes_from_s3(
        plan_path=plan_p,
        geom_prior_dir=gp_dir,
        out_dir=out_dir,
        workers=1,
        array_opener=lambda _url: mock_vol,
    )
    assert res["built_cubes"] == 1
    assert res["surf_voxels"] > 0 and res["bg_voxels"] > 0

    mf = m7b.finalize_multisheet_cubes(out_dir=out_dir, margin_z=256)
    assert mf["verified_cubes"] == 1
    assert mf["verified_violations"] == 0
    assert mf["label_distribution"]["bg_0_voxels"] > 0
    assert mf["label_distribution"]["surf_1_voxels"] > 0
    assert (out_dir / ".m7_multisheet_ready").is_file()
    assert (out_dir / "training_cubes_disclosure.csv").is_file()


def test_no_hardcoded_internal_paths() -> None:
    """Ensure portable script contains zero hardcoded internal cluster or personal paths."""
    src = (REPO_ROOT / "scripts" / "build_m7_multisheet_vctomo_cubes.py").read_text(encoding="utf-8")
    banned_tokens = (
        "/" + "mnt/" + "volumes",
        "/" + "lpai" + "/",
        "/" + "Users" + "/",
        "se-" + "corpus",
        "jfs-" + "ppl",
    )
    for banned in banned_tokens:
        assert banned not in src, f"Found hardcoded internal token {banned!r} in build_m7_multisheet_vctomo_cubes.py"
