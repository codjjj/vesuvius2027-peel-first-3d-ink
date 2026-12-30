"""Fail-closed compliance, 256^3-crop 3D-disjointness, and schema unit tests for Wave-22B (Opus-audited)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_w22b_legal_multiscroll_shards as w22b
import train_nestor_af_lpai as tnaf
from vesuvius3d.reserved_guard import ReservedRegionViolationError, assert_shard_npz_allowed
from vesuvius3d.train.dataset import index_tar_shards, load_shard

VERIFIED_DK = frozenset({
    "pherc0846a_chen_prize_sheet",
    "nader_pherc1447_w058",
    "nader_pherc1447_w060",
})


def test_pack_shard_rejects_reserved_third_and_unverified_zones() -> None:
    ct = np.full((25, 256, 256), 110, dtype=np.uint8)
    mask = np.full((256, 256), 2, dtype=np.uint8)
    mask[10:20, 10:20] = 1

    # 1. Reserved third of PHerc1447 (z_res=16198, margin_z=256 -> z1 > 15942 MUST FAIL CLOSED!)
    with pytest.raises(ReservedRegionViolationError):
        w22b.pack_shard_npz_bytes(
            ct_nat=ct,
            ink_mask=mask,
            scroll="PHerc1447",
            volume_id="20261223155235",
            bbox_zyx=[15800, 16000, 2000, 2256, 2000, 2256],
            shard_id="bad_reserved_1447",
            zone="nader_pherc1447_w058",
            source_license="CC-BY-NC-4.0",
            voxel_um=8.640,
            fold_tag="foldB_val",
            verified_dreamskid_zones=VERIFIED_DK,
            margin_z=256,
        )

    # 2. Unverified / banned Dreamskid zones (vskinox, pherc0846a_chen, jonathan8520) MUST FAIL CLOSED!
    for bad_zone in ("pherc0846b_vskinox", "pherc0846a_chen", "jonathan8520_pherc0846a_foo"):
        with pytest.raises(ReservedRegionViolationError):
            w22b.pack_shard_npz_bytes(
                ct_nat=ct,
                ink_mask=mask,
                scroll="PHerc0846A",
                volume_id="20250728152254",
                bbox_zyx=[5000, 5256, 2000, 2256, 2000, 2256],
                shard_id=f"bad_{bad_zone}",
                zone=bad_zone,
                source_license="unknown",
                voxel_um=9.362,
                fold_tag="foldA_non_gp",
                verified_dreamskid_zones=VERIFIED_DK,
                margin_z=256,
            )


def test_pack_shard_roundtrip_and_local_block_cache(tmp_path: Path) -> None:
    ct = np.full((25, 256, 256), 120, dtype=np.uint8)
    mask = np.full((256, 256), 2, dtype=np.uint8)
    mask[32:64, 32:64] = 1
    raw, drow = w22b.pack_shard_npz_bytes(
        ct_nat=ct,
        ink_mask=mask,
        scroll="PHerc0846A",
        volume_id="20250728152254",
        bbox_zyx=[12000, 12256, 3000, 3256, 4000, 4256],
        shard_id="w22b_0846A_unit_0000",
        zone="pherc0846a_chen_prize_sheet",
        source_license="MIT",
        voxel_um=9.362,
        fold_tag="foldA_non_gp",
        verified_dreamskid_zones=VERIFIED_DK,
        margin_z=256,
    )
    tar_path = w22b.write_tar_from_entries(tmp_path / "test_0846a.tar", [("w22b_0846A_unit_0000.npz", raw)])
    refs = index_tar_shards(tar_path)
    assert len(refs) == 1
    spec = load_shard(refs[0])
    assert spec.ct_nat.shape == (25, 256, 256)
    assert spec.ink_mask.shape == (256, 256)
    assert spec.scroll == "PHerc0846A"
    assert drow["ink_px"] == 32 * 32

    # Default HELDOUT_SCROLLS blocks PHerc0846A; explicit opt-in allows it while keeping ReservedZGuard active!
    with pytest.raises(Exception):
        assert_shard_npz_allowed(refs[0], heldout_scrolls=tnaf.HELDOUT_SCROLLS)
    assert_shard_npz_allowed(refs[0], margin_z=256, heldout_scrolls=tnaf.HELDOUT_SCROLLS - frozenset({"PHerc0846A"}))

    # Tight-bbox LocalBlockCache trilinear check
    bdir = tmp_path / "blocks"
    bdir.mkdir()
    blk = np.arange(128, dtype=np.uint8)[:, None, None] * np.ones((1, 128, 128), dtype=np.uint8)
    np.savez(bdir / "b_128_256_384.npz", block=blk)
    cache = w22b.LocalBlockCache(bdir)
    coords = np.array([[[128 + 10.5, 256 + 20.0, 384 + 30.0]]], dtype=np.float32)
    vals, ok = cache.sample_trilinear(coords)
    assert bool(ok[0, 0]) and int(vals[0, 0]) in (10, 11)


def test_foldb_256_crop_disjointness_and_empty_split_guards() -> None:
    good_rows = [
        {"scroll": "PHerc1447", "volume_id": "20261223155235", "fold_tag": "foldB_train", "z0": 11100, "z1": 12450, "y0": 2000, "y1": 2300, "x0": 2000, "x1": 2300},
        {"scroll": "PHerc1447", "volume_id": "20250521151220", "fold_tag": "foldB_val",   "z0": 13050, "z1": 14400, "y0": 2000, "y1": 2300, "x0": 2000, "x1": 2300},
        {"scroll": "PHerc1451", "volume_id": "20250521151225", "fold_tag": "foldB_train", "z0": 13656, "z1": 14743, "y0": 2000, "y1": 3800, "x0": 3200, "x1": 4600},
        {"scroll": "PHerc1451", "volume_id": "20250521151225", "fold_tag": "foldB_val",   "z0": 11527, "z1": 13236, "y0": 1600, "y1": 3300, "x0": 3000, "x1": 4800},
    ]
    seps = w22b.assert_foldb_3d_disjoint(good_rows, required_scrolls=("PHerc1447", "PHerc1451"), min_sep_vx=256.0)
    # 600 - 64 cross-recon slack = 536 >= 256
    assert seps["PHerc1447"] == 536.0
    assert seps["PHerc1451"] == 420.0

    # Empty split must fail closed!
    with pytest.raises(AssertionError, match="FOLD-B EMPTY SPLIT"):
        w22b.assert_foldb_3d_disjoint(good_rows[:2], required_scrolls=("PHerc1447", "PHerc1451"), min_sep_vx=256.0)

    # Insufficient separation (< 256 vx) must fail closed!
    bad_rows = [
        {"scroll": "PHerc1447", "volume_id": "20261223155235", "fold_tag": "foldB_train", "z0": 11100, "z1": 12800, "y0": 2000, "y1": 2300, "x0": 2000, "x1": 2300},
        {"scroll": "PHerc1447", "volume_id": "20261223155235", "fold_tag": "foldB_val",   "z0": 13000, "z1": 14400, "y0": 2000, "y1": 2300, "x0": 2000, "x1": 2300},
    ]
    with pytest.raises(AssertionError, match="FOLD-B 3D DISJOINTNESS VIOLATION"):
        w22b.assert_foldb_3d_disjoint(bad_rows, required_scrolls=("PHerc1447",), min_sep_vx=256.0)


def test_train_nestor_kfold_cli_defaults_preserved() -> None:
    cfg = tnaf.parse_args([
        "--init-ckpt", "a.safetensors",
        "--train-dir", "b.tar",
        "--val-dir", "c.tar",
        "--out-dir", "out",
    ])
    assert cfg.kfold_allow_scrolls == ()
    assert cfg.val_exclude_patterns == ()
    assert cfg.reserved_margin_z == 0

    cfg2 = tnaf.parse_args([
        "--init-ckpt", "a.safetensors",
        "--train-dir", "b.tar",
        "--val-dir", "c.tar",
        "--out-dir", "out",
        "--kfold-allow-scrolls", "PHerc0846A", "PHerc1447",
        "--val-exclude-patterns", "*w060_t0000*",
        "--reserved-margin-z", "256",
    ])
    assert cfg2.kfold_allow_scrolls == ("PHerc0846A", "PHerc1447")
    assert cfg2.val_exclude_patterns == ("*w060_t0000*",)
    assert cfg2.reserved_margin_z == 256
