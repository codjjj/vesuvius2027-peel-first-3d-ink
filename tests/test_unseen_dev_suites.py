"""Unit tests for Track 16C offline unseen dev suite loader (`unseen_dev_suites.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vesuvius3d.eval.unseen_dev_suites import load_staged_pherc1451_segments


def test_load_staged_pherc1451_segments_synthetic(tmp_path: Path) -> None:
    staged = tmp_path / "pherc1451"
    (staged / "regions").mkdir(parents=True)
    eval_cache = tmp_path / "eval_cache"
    (eval_cache / "umbilicus").mkdir(parents=True)

    # Umbilicus center at (x=2500, y=2500) across z=[0..18000]
    umb = {
        "control_points": [
            {"z": 0.0, "y": 2500.0, "x": 2500.0},
            {"z": 18000.0, "y": 2500.0, "x": 2500.0},
        ]
    }
    (eval_cache / "umbilicus" / "umb_PHerc1451.json").write_text(json.dumps(umb))

    # Flat sheet at x=3000 (outward from umbilicus x=2500), spanning z=[5000..5256], y=[2400..2656]
    # scale=0.25 -> mesh (65, 65) maps to pixel grid (256, 256)
    hm, wm = 65, 65
    zz, yy = np.meshgrid(np.linspace(5000.0, 5256.0, hm), np.linspace(2400.0, 2656.0, wm), indexing="ij")
    xx = np.full_like(zz, 3000.0)
    g_xyz = np.stack([xx, yy, zz], axis=-1).astype(np.float32)

    ink = np.zeros((256, 256), dtype=np.uint8)
    sup = np.ones((256, 256), dtype=np.uint8)
    ink[40:200, 40:120] = 1

    np.savez_compressed(
        staged / "regions" / "PHerc1451_T053_c00.npz",
        g_xyz=g_xyz,
        ink_mask=ink,
        sup_mask=sup,
        scale=np.array([0.25], dtype=np.float32),
    )
    manifest = {
        "scroll": "PHerc1451",
        "volume_s3_url": "s3://vesuvius-challenge-open-data/PHerc1451/volumes/20250521151225-8.640um-1.2m-116keV-masked.zarr/0",
        "voxel_um": 8.640,
        "regions": [{"region_name": "PHerc1451_T053_c00"}],
        "crop_starts_256": [[4992, 2304, 2944]],
    }
    (staged / "manifest.json").write_text(json.dumps(manifest))

    segs, grids, man_out = load_staged_pherc1451_segments(staged, eval_cache, stride_px=4)
    assert man_out["scroll"] == "PHerc1451"
    assert len(segs) == 1 and len(grids) == 1
    seg = segs[0]
    gm = grids[0]
    assert seg.scroll == "PHerc1451"
    assert abs(seg.voxel_um - 8.640) < 1e-6
    assert len(seg.points_zyx) == len(seg.labels) == len(gm["pt_r"]) == len(gm["pt_c"])
    assert int(seg.labels.sum()) > 100 and int((~seg.labels).sum()) > 100
    # Normals MUST point strictly inward toward umbilicus (x=2500 from x=3000 -> nx < 0!)
    assert float(np.median(seg.normals_zyx[:, 2])) < -0.95
