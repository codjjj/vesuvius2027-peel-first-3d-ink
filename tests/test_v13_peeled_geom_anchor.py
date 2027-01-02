"""Unit tests for `scripts/build_v13_peeled_geom_anchor.py` (sign parity, compression, firewall, AF3 loader)."""
from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_v13_peeled_geom_anchor as bg
from vesuvius3d.data.harvest_shards import ValidationLeakageError
from vesuvius3d.reserved_guard import ReservedRegionViolationError
from vesuvius3d.train.dataset import index_tar_shards


def test_v13_geom_firewall_blocks_heldout_reserved_and_moat() -> None:
    # Held-out / lockbox scroll blocked
    for sc in ("PHerc0358", "PHerc0846A", "PHerc1447", "PHerc0306B"):
        with pytest.raises(ValidationLeakageError):
            bg.assert_v13_geom_crop_allowed(
                scroll=sc, volume_id="20261223203033",
                z0=1000, z1=1256, y0=1000, y1=1256, x0=1000, x1=1256,
            )

    # Reserved-Z on eligible legal scroll PHerc0125 (z_res=13893, margin_z=256 -> max z1=13637)
    with pytest.raises(ReservedRegionViolationError):
        bg.assert_v13_geom_crop_allowed(
            scroll="PHerc0125", volume_id="20261223220532",
            z0=13500, z1=13756, y0=1000, y1=1256, x0=1000, x1=1256,
        )

    # PHerc0800 blank moat blocked
    with pytest.raises(ValidationLeakageError):
        bg.assert_v13_geom_crop_allowed(
            scroll="PHerc0800", volume_id="20250521135224",
            z0=11000, z1=11256, y0=1000, y1=1256, x0=1000, x1=1256,
        )

    # Safe legal lower-2/3 PHerc0125 passes
    res = bg.assert_v13_geom_crop_allowed(
        scroll="PHerc0125", volume_id="20261223220532",
        z0=8000, z1=8256, y0=1000, y1=1256, x0=1000, x1=1256,
    )
    assert res["scroll"] == "PHerc0125"


@pytest.mark.parametrize("sign_val,n_gt_z,expected_ws,expected_dz", [
    (1.0,  1.0,  1, -2.0),   # Correct polarity, peeled +2 into air along +z => GT sits at -2 in phys_25
    (-1.0, -1.0, 1, -2.0),   # Correct polarity with sign=-1, peeled +2 along -z (=n_peel) => GT sits at -2 in phys_25
    (1.0, -1.0, -1, -2.0),   # Flipped polarity, peeled +2 along +z (=n_peel) => GT still sits at -2 in phys_25, ws=-1
    (-1.0, 1.0, -1, +2.0),   # Flipped polarity, peeled +2 along +z (=-n_peel) => GT sits at +2 in phys_25, ws=-1
])
def test_peeled_sheet_payload_sign_mirror_and_af3_loader(
    tmp_path: Path,
    sign_val: float,
    n_gt_z: float,
    expected_ws: int,
    expected_dz: float,
) -> None:
    # Build a synthetic 64x64 peeled sheet in the z=100 plane with ok on x in [10..40) (asymmetric X to test mirror!)
    h, w = 64, 64
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    pts_peel = np.stack([xx, yy, np.full_like(xx, 100.0)], axis=-1)
    n_g = np.zeros((h, w, 3), dtype=np.float32)
    n_g[..., 2] = 1.0  # raw normal along +z
    ok = np.zeros((h, w), dtype=bool)
    ok[10:54, 10:42] = True  # asymmetric X in [10..42), mirrored -> [22..54)

    # Place GT surface so (p_gt - p_peel) · (sign_val * n_g) == expected_dz
    gt_z = 100.0 + expected_dz * sign_val
    gt_pts = np.stack([xx.ravel(), yy.ravel(), np.full(h * w, gt_z, dtype=np.float32)], axis=-1)
    gt_nrm = np.zeros_like(gt_pts)
    gt_nrm[:, 2] = n_gt_z
    gt_conf = np.ones((h * w,), dtype=bool)
    tree = cKDTree(gt_pts)

    # Raw 25-slice stack with distinct verso vs recto brightness so c_wide is exact
    raw_25 = np.full((25, h, w), 100.0, dtype=np.float32)
    # Put bright on low t (0..11) and dark on high t (13..24) in raw frame
    raw_25[:12] = 140.0
    raw_25[13:] = 80.0

    pay = bg.build_peeled_sheet_payload(
        raw_25_sheet=raw_25,
        ok_sheet=ok,
        pts_sheet_xyz=pts_peel,
        n_g_sheet_xyz=n_g,
        sign_val=sign_val,
        tree=tree,
        gt_pts_xyz=gt_pts,
        gt_nrm_xyz=gt_nrm,
        gt_pol_conf=gt_conf,
        scroll="PHerc0125",
        volume_id="20261223220532",
        bbox_zyx=(8000, 8256, 1000, 1256, 1000, 1256),
        voxel_um=9.362,
        iac=0.85,
        peel_used_umbilicus=True,
        shard_id="test_sh00",
    )
    assert pay is not None
    assert int(pay["written_side"]) == expected_ws
    mask = pay["mask"].astype(bool)
    fo = pay["face_offset"].astype(np.float32)
    assert np.allclose(fo[mask], expected_dz, atol=1e-2)
    assert np.all(np.isnan(fo[~mask]))
    # Check invalid pixels zeroed in ct_nat for compression
    assert int(pay["ct_nat"][:, ~mask].max()) == 0
    # Check X mirror parity when sign_val < 0
    if sign_val < 0:
        assert mask[20, 25] and not mask[20, 12]
        assert pay["c_wide"] < -50.0  # raw reversed along depth => low t is now 80, high t is 140!
    else:
        assert mask[20, 12] and not mask[20, 50]
        assert pay["c_wide"] > 50.0

    # Round-trip pack into uncompressed tar and load via TarShardRef + train_autofocus3d_v3_lpai loader!
    tar_p = tmp_path / "test_geom.tar"
    blob = bg._pack_npz_bytes(pay)
    with tarfile.open(tar_p, "w") as tf:
        ti = tarfile.TarInfo(name="PHerc0125/test_sh00.npz")
        ti.size = len(blob)
        tf.addfile(ti, io.BytesIO(blob))

    refs = index_tar_shards(tar_p)
    assert len(refs) == 1
    from train_autofocus3d_v3_lpai import _load_af3_shard_payload
    loaded = _load_af3_shard_payload(refs[0])
    assert loaded["ct"].shape == (25, h, w)
    assert loaded["has_face_offset"] is True
    assert int(loaded["written_side"][mask][0]) == expected_ws
    assert np.allclose(loaded["face_offset"][mask], expected_dz, atol=1e-2)


def test_cmd_merge_end_to_end_disclosure_verify(tmp_path: Path) -> None:
    h, w = 32, 32
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    pts_peel = np.stack([xx, yy, np.full_like(xx, 50.0)], axis=-1)
    n_g = np.zeros((h, w, 3), dtype=np.float32)
    n_g[..., 2] = 1.0
    ok = np.ones((h, w), dtype=bool)
    gt_pts = np.stack([xx.ravel(), yy.ravel(), np.full(h * w, 48.5, dtype=np.float32)], axis=-1)
    gt_nrm = np.zeros_like(gt_pts)
    gt_nrm[:, 2] = 1.0
    tree = cKDTree(gt_pts)
    pay = bg.build_peeled_sheet_payload(
        raw_25_sheet=np.full((25, h, w), 120.0, dtype=np.float32),
        ok_sheet=ok, pts_sheet_xyz=pts_peel, n_g_sheet_xyz=n_g, sign_val=1.0,
        tree=tree, gt_pts_xyz=gt_pts, gt_nrm_xyz=gt_nrm, gt_pol_conf=np.ones(h * w, dtype=bool),
        scroll="PHerc0125", volume_id="20261223220532", bbox_zyx=(8000, 8256, 1000, 1256, 1000, 1256),
        voxel_um=9.362, iac=0.9, peel_used_umbilicus=True, shard_id="merge_s0",
    )
    assert pay is not None
    blob = bg._pack_npz_bytes(pay)
    for idx in (0, 1):
        with tarfile.open(tmp_path / f"geom_shard_{idx}of2.tar", "w") as tf:
            ti = tarfile.TarInfo(name=f"PHerc0125/merge_s{idx}.npz")
            ti.size = len(blob)
            tf.addfile(ti, io.BytesIO(blob))
    rc = bg.main(["merge", "--out-dir", str(tmp_path), "--cleanup-shards"])
    assert rc == 0
    assert (tmp_path / "v13_peeled_geom_anchor.tar").is_file()
    assert (tmp_path / "training_disclosure_v13_peeled_geom.csv").is_file()
    assert not (tmp_path / "geom_shard_0of2.tar").exists()
    assert len(index_tar_shards(tmp_path / "v13_peeled_geom_anchor.tar")) == 2


def test_load_rossaat_crop_cloud_clips_reserved_vertices_before_polarity_vote(tmp_path: Path) -> None:
    import tifffile

    # Build a continuous sheet (all adjacent vertex steps <= 20 vx so the mesh loader keeps every edge):
    # legal rows 0..9 (z=100..280) have +y along u, while reserved rows 10..39 (z=300..880) have flipped
    # winding so an unclipped majority vote is dominated by the reserved rows (losing legal polarity!).
    mesh_dir = tmp_path / "mesh0"
    mesh_dir.mkdir()
    h, w = 40, 16
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    z = 100.0 + v * 20.0  # rows 0..9 -> z in [100, 280]; rows 10..39 -> z in [300, 880]
    y = np.where(v < 10, 100.0 + u * 5.0, 100.0 + (w - 1 - u) * 5.0)
    x = np.full((h, w), 500.0, dtype=np.float32)
    z = np.broadcast_to(z, (h, w)).astype(np.float32)
    tifffile.imwrite(str(mesh_dir / "x.tif"), x)
    tifffile.imwrite(str(mesh_dir / "y.tif"), y)
    tifffile.imwrite(str(mesh_dir / "z.tif"), z)

    # Umbilicus at x=0, y=100 (inward from x=500 is -x = (-1, 0, 0))
    umb = np.array([[0.0, 0.0, 100.0], [2000.0, 0.0, 100.0]], dtype=np.float64)

    # Control WITHOUT max_legal_z: reserved rows dominate the piece-wide vote and break polarity confidence!
    _, _, conf_unclipped, st_unclipped = bg.load_rossaat_crop_cloud(
        [str(mesh_dir)], origin_zyx=(80, 0, 400), umb_zxy=umb, subdiv_factor=1, max_legal_z=None
    )
    assert st_unclipped["opp_area"] > 0.15
    assert not bool(conf_unclipped.all())

    # With max_legal_z=295.0: ONLY legal vertices vote AND only legal vertices are emitted!
    pts_clip, nrm_clip, conf_clip, st_clip = bg.load_rossaat_crop_cloud(
        [str(mesh_dir)], origin_zyx=(80, 0, 400), umb_zxy=umb, subdiv_factor=1, max_legal_z=295.0
    )
    assert len(pts_clip) > 0
    assert float((pts_clip[:, 2] + 80.0).max()) < 295.0
    assert st_clip["opp_area"] < 0.01
    assert bool(conf_clip.all())
    assert float(nrm_clip[:, 0].mean()) < -0.90
