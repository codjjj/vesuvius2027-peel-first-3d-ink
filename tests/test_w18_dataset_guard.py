"""Unit tests for Wave-18 Clean Sub-Pixel vctomo + Blank-Papyrus Shard Builder & Fail-Closed Firewalls."""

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

import build_w18_dreamskid_vctomo_shards as w18
from vesuvius3d.data.harvest_shards import CLASS_AIR_CRACK, CLASS_INK, CLASS_SHEET_BG, ValidationLeakageError
from vesuvius3d.reserved_guard import ReservedRegionViolationError
from vesuvius3d.train.dataset import index_tar_shards, load_shard


def test_w18_firewall_blocks_all_heldout_stress_lockbox_and_gp_ink() -> None:
    # 1. All 10 blocked eval/stress/lockbox scrolls MUST raise ValidationLeakageError
    for sc in sorted(w18.W18_BLOCKED_SCROLLS):
        for corpus in ("ink", "blank"):
            with pytest.raises(ValidationLeakageError):
                w18.assert_w18_region_allowed(
                    scroll=sc,
                    volume_id="20250521151220",
                    z0=1000,
                    z1=1256,
                    corpus=corpus,
                )

    # 2. Eligible GP scrolls are strictly forbidden in `ink` corpus (0 GP scrolls in ink!)
    for gp_sc, vid in (("PHerc0125", "20261223220532"), ("PHerc0268", "20261223214137"), ("PHerc0800", "20250521135224")):
        with pytest.raises(ValidationLeakageError):
            w18.assert_w18_region_allowed(scroll=gp_sc, volume_id=vid, z0=3000, z1=3256, corpus="ink")

    # 3. Clean non-GP 20261223 vctomo + 0500P2 ink scrolls pass cleanly
    for sc, meta in w18.W18_INK_VOLUMES.items():
        rec = w18.assert_w18_region_allowed(
            scroll=sc, volume_id=meta["target_vid"], z0=2000, z1=2300, y0=1000, y1=1300, x0=1000, x1=1300, corpus="ink"
        )
        assert rec["scroll"] == sc
        assert rec["is_eligible_scroll"] is False


def test_w18_blank_firewall_clamps_pherc0268_and_pherc0800_moat() -> None:
    # Legal PHerc0268 inside [2500, 8000] passes (+1,810+ vx below z_res_eff=9,810)
    rec268 = w18.assert_w18_region_allowed(
        scroll="PHerc0268", volume_id="20261223214137", z0=4000, z1=4300, corpus="blank"
    )
    assert rec268["is_eligible_scroll"] is True
    assert rec268["margin_below_reserved_level0"] > 5000

    # PHerc0268 exceeding 8000 or approaching reserved cut fails closed!
    with pytest.raises((ValidationLeakageError, ReservedRegionViolationError)):
        w18.assert_w18_region_allowed(scroll="PHerc0268", volume_id="20261223214137", z0=7900, z1=8100, corpus="blank")
    with pytest.raises((ValidationLeakageError, ReservedRegionViolationError)):
        w18.assert_w18_region_allowed(scroll="PHerc0268", volume_id="20261223214137", z0=9600, z1=9850, corpus="blank")

    # Legal PHerc0800 inside [3500, 10500] outside guarded moats passes (>= +1,000 vx below [11500, 14000) moat!)
    rec800 = w18.assert_w18_region_allowed(
        scroll="PHerc0800", volume_id="20250521135224", z0=8000, z1=8300, corpus="blank"
    )
    assert rec800["is_eligible_scroll"] is True
    assert rec800["margin_below_reserved_level0"] > 7000

    # PHerc0800 touching ANY guarded moat ([4800, 5800), [6400, 7400), [10500, 14500)) or reserved >= 16198 fails closed!
    for bad_z0, bad_z1 in ((5000, 5300), (6600, 7000), (10400, 10600), (11500, 12000), (13800, 14100), (16000, 16250)):
        with pytest.raises((ValidationLeakageError, ReservedRegionViolationError)):
            w18.assert_w18_region_allowed(
                scroll="PHerc0800", volume_id="20250521135224", z0=bad_z0, z1=bad_z1, corpus="blank"
            )


def test_w18_local_cubic_fit_and_synthetic_stream_verify_roundtrip(tmp_path: Path) -> None:
    # 1. Cubic sheet fit recovers curved paraboloid sub-voxel accurately
    rng = np.random.default_rng(7)
    tile = 64
    u = rng.uniform(-30.0, 30.0, size=400)
    v = rng.uniform(-30.0, 30.0, size=400)
    w = 0.002 * (u ** 2) - 0.0015 * (v ** 2) + 0.05 * u
    ctr = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    # Plane with normal along +x = (0, 0, 1)
    pts = np.stack([ctr[0] + v, ctr[1] + u, ctr[2] + w], axis=-1).astype(np.float32)
    nrms = np.broadcast_to(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), pts.shape).copy()
    fit = w18._fit_local_cubic_sheet(pts, nrms, ctr, np.array([0.0, 0.0, 1.0]), tile_size=tile)
    assert fit is not None
    pts_g, nrm_g, _, _, med_res = fit
    assert pts_g.shape == (tile, tile, 3) and nrm_g.shape == (tile, tile, 3)
    assert med_res < 0.05

    # 2. Synthetic end-to-end stream + tar packing + SlabShardDataset compatibility + verify roundtrip!
    spec_dir = tmp_path / "specs"
    spec_dir.mkdir()
    out_dir = tmp_path / "shards"

    # Synthetic 160x160x160 CT volume: papyrus sheet at x=80 (bright=135), air crack on left strip (ct=15)
    vol_ct = np.full((160, 160, 160), 120, dtype=np.uint8)
    vol_ct[:, :, :10] = 15

    # One ink tile (PHerc0139 20261223220525) + one blank tile (PHerc0268 20261223214137) + one air-only tile (dropped!)
    gy, gx = np.meshgrid(np.linspace(40.0, 103.0, tile), np.linspace(40.0, 103.0, tile), indexing="ij")
    pts_tile = np.stack([gy, gx, np.full_like(gy, 80.0)], axis=-1).astype(np.float32)
    nrm_tile = np.zeros_like(pts_tile)
    nrm_tile[..., 2] = 1.0

    # Offset bbox_zyx into valid scroll z-range for disclosure check while keeping synthetic vol coords inside 160^3
    plan_tiles = []
    for sid, corpus, arch, sc, vid, z_off, lsrc, ct_val in (
        ("w18dk_hum_PHerc0139_0000", "ink", "w18_dreamskid_vctomo_subpix.tar", "PHerc0139", "20261223220525", 4000, "human", 130),
        ("w18blk_PHerc0268_0000", "blank", "w18_legal_blank_vctomo.tar", "PHerc0268", "20261223214137", 4000, "blank_papyrus", 130),
        ("w18blk_PHerc0268_airdrop", "blank", "w18_legal_blank_vctomo.tar", "PHerc0268", "20261223214137", 4500, "blank_papyrus", 10),
    ):
        ink_m = np.full((tile, tile), CLASS_SHEET_BG, dtype=np.uint8)
        cl = np.zeros((tile, tile), dtype=np.uint8)
        if corpus == "ink":
            ink_m[20:30, 20:30] = CLASS_INK
            cl[24:26, 20:30] = 1
        bbox = [z_off, z_off + 96, 1000, 1096, 1000, 1096]
        meta = {
            "shard_id": sid,
            "corpus": corpus,
            "archive": arch,
            "label_source": lsrc,
            "scroll": sc,
            "volume_id": vid,
            "face_offset_median_v2r_vx": 0.75 if corpus == "ink" else 0.0,
            "bbox_zyx": bbox,
        }
        pts_use = pts_tile.copy()
        if ct_val < 40:
            pts_use[..., 2] = 5.0  # sits in dark air strip -> must be filtered out!
        np.savez_compressed(
            spec_dir / f"{sid}.npz",
            pts_zyx=pts_use,
            nrm_zyx=nrm_tile,
            valid_mask=np.ones((tile, tile), dtype=np.uint8),
            ink_mask=ink_m,
            centerline=cl,
            face_offset=np.zeros((tile, tile), dtype=np.float16),
            written_side=np.int8(1),
            packing=np.ones((tile, tile), dtype=np.float16),
            score=np.where(ink_m == CLASS_INK, 255, 0).astype(np.uint8),
            bbox_zyx=np.asarray(bbox, dtype=np.int64),
            meta_json=np.asarray(json.dumps(meta)),
        )
        plan_tiles.append({**meta, "s3_url": f"mock://{sc}", "spec_file": f"{sid}.npz"})

    plan_p = tmp_path / "plan.json"
    plan_p.write_text(
        json.dumps({"tile_size": tile, "slab_k": 25, "margin_z": 256, "tiles": plan_tiles}),
        encoding="utf-8",
    )

    summary = w18.stream_and_build_w18_archives(
        plan_path=plan_p,
        spec_dir=spec_dir,
        out_dir=out_dir,
        block_size=64,
        fetch_workers=2,
        array_opener=lambda _url: vol_ct,
    )
    assert summary["PASSED"] is True
    assert summary["total_shards"] == 2
    assert summary["dropped_air_tiles"] == 1
    assert summary["disclosure_violations"] == 0

    # Verify both .tar archives load cleanly via zero-extraction index_tar_shards + load_shard!
    ink_refs = index_tar_shards(out_dir / "w18_dreamskid_vctomo_subpix.tar")
    blk_refs = index_tar_shards(out_dir / "w18_legal_blank_vctomo.tar")
    assert len(ink_refs) == 1 and len(blk_refs) == 1
    s_ink = load_shard(ink_refs[0])
    s_blk = load_shard(blk_refs[0])
    assert s_ink.ct_nat.shape == (25, tile, tile) and s_ink.scroll == "PHerc0139"
    assert s_blk.ct_nat.shape == (25, tile, tile) and s_blk.scroll == "PHerc0268"
    assert not np.any(s_blk.ink_mask == CLASS_INK)

    # Full verifier roundtrip
    ver_rep = w18.verify_w18_archives(shards_dir=out_dir, margin_z=256)
    assert ver_rep["PASSED"] is True and ver_rep["total_shards_verified"] == 2


def test_w18_sparse_block_cache_skips_empty_corners_and_matches_trilinear() -> None:
    # 128^3 linear ramp volume divided into 8 blocks of 64^3
    zz, yy, xx = np.meshgrid(np.arange(128), np.arange(128), np.arange(128), indexing="ij")
    vol = np.clip((zz + yy + xx) // 2, 0, 255).astype(np.uint8)
    cache = w18._BlockLRUCache(vol, block_size=64, max_blocks=16)

    # Diagonal thin plane z in [10..50] (bz=0 only!), y == x in [10..110]: touches (0,0,0) and (0,1,1) ONLY (2/8 blocks)!
    u = np.linspace(12.0, 110.0, 48, dtype=np.float32)
    v = np.linspace(12.0, 50.0, 48, dtype=np.float32)
    gv, gu = np.meshgrid(v, u, indexing="ij")
    pts = np.stack([gv, gu, gu], axis=-1)  # (48, 48, 3) along y==x diagonal in bz=0
    nrm = np.broadcast_to(np.array([0.0, 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)], dtype=np.float32), pts.shape).copy()
    slab = cache.sample_slab_trilinear(pts, nrm, np.ones((48, 48), dtype=bool), slab_k=5, fetch_workers=2)
    assert slab.shape == (5, 48, 48)
    # Must skip empty corners (0,0,1), (0,1,0), and all bz=1 blocks -> strictly <= 4 blocks fetched (not 8!)
    assert cache.misses <= 4, f"Expected sparse block fetch <= 4 blocks, got {cache.misses}"
    # Center slice (offset=0) must match analytic linear ramp within 1 uint8 unit!
    expected_mid = np.clip(np.rint((gv + gu + gu) / 2.0), 0, 255).astype(np.uint8)
    assert int(np.max(np.abs(slab[2].astype(np.int32) - expected_mid.astype(np.int32)))) <= 1


def test_w18_catalogue_guard_rejects_missing_rows_and_uncatalogued_2d_canvas(tmp_path: Path) -> None:
    """Verify Astra P0 Dreamskid firewall: missing/zero `rows` AND uncatalogued `2d/` canvases fail closed!"""
    cat = {
        "zones": [
            {"id": "studio_pherc0814", "scroll": "PHerc0814", "reserved_model": "no", "author_caution": None},
            {"id": "no_rows_zone", "scroll": "PHerc0139", "reserved_model": "no", "author_caution": None},
            {"id": "zero_rows_zone", "scroll": "PHerc0139", "reserved_model": "no", "author_caution": None},
        ],
        "files": [
            {"path": "3d/9.36um/PHerc0814/studio_pherc0814/known_canvas.parquet", "zone": "studio_pherc0814", "rows": 120, "prize_3d_rows": 120},
            {"path": "3d/9.36um/PHerc0139/no_rows_zone/c1.parquet", "zone": "no_rows_zone", "prize_3d_rows": 120},
            {"path": "3d/9.36um/PHerc0139/zero_rows_zone/c1.parquet", "zone": "zero_rows_zone", "rows": 0, "prize_3d_rows": 0},
        ],
        "model_map_files": [],
    }
    allowed, rejected = w18.load_verified_prize3d_zones(cat)
    assert allowed == frozenset({"studio_pherc0814"})
    assert "no_rows_zone" in rejected and "zero_rows_zone" in rejected

    # End-to-end 2d/ planner scan: an uncatalogued canvas inside an otherwise allowed zone MUST be rejected!
    dk_dir = tmp_path / "dreamskid_2d_test"
    uncat_dir = dk_dir / "2d" / "9.36um" / "PHerc0814" / "studio_pherc0814" / "uncatalogued_canvas"
    (uncat_dir / "surface").mkdir(parents=True)
    (dk_dir / "catalogue.json").write_text(json.dumps(cat), encoding="utf-8")
    (uncat_dir / "record.json").write_text(
        json.dumps({"scroll": "PHerc0814", "zone": "studio_pherc0814", "canvas": "uncatalogued_canvas"}),
        encoding="utf-8",
    )
    (uncat_dir / "surface" / "meta.json").write_text("{}", encoding="utf-8")
    # Also test reuse_existing_human rejecting an uncatalogued canvas inside an allowed zone!
    out_plan = tmp_path / "plan_out"
    spec_dir = out_plan / "tile_specs"
    spec_dir.mkdir(parents=True)
    uncat_meta = {
        "shard_id": "w18dk_hum_PHerc0814_0000",
        "scroll": "PHerc0814",
        "zone": "studio_pherc0814",
        "canvas": "uncatalogued_canvas",
        "bbox_zyx": [2000, 2256, 1000, 1256, 1000, 1256],
    }
    np.savez(spec_dir / "w18dk_hum_PHerc0814_0000.npz", meta_json=np.asarray(json.dumps(uncat_meta)))
    with pytest.raises(ValidationLeakageError, match="uncatalogued"):
        w18.plan_w18_tiles(
            dreamskid_dir=dk_dir,
            harmos_dir=tmp_path,
            rossaat_index=tmp_path / "missing_r.json",
            atlas_index=tmp_path / "missing_a.json",
            atlas_dir=tmp_path,
            out_dir=out_plan,
            reuse_existing_human=True,
        )

    # Fresh 2d/ scan (without reuse_existing_human) must skip the uncatalogued canvas (never crashing trying to read missing x.tif!)
    out_fresh = tmp_path / "plan_fresh"
    # Empty ROSSAAT / ATLAS indices so blank branch exits cleanly after 2d/ scan
    (tmp_path / "empty_r.json").write_text(json.dumps({"entries": []}), encoding="utf-8")
    (tmp_path / "empty_a.json").write_text(json.dumps({"patches": []}), encoding="utf-8")
    plan_res = w18.plan_w18_tiles(
        dreamskid_dir=dk_dir,
        harmos_dir=tmp_path,
        rossaat_index=tmp_path / "empty_r.json",
        atlas_index=tmp_path / "empty_a.json",
        atlas_dir=tmp_path,
        out_dir=out_fresh,
        reuse_existing_human=False,
    )
    assert plan_res["total_tiles"] == 0


