"""Unit tests for `scripts/build_v13_peeled_ink_dual.py` (tangential precision, M7-flip rectification, firewall)."""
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

import build_v13_peeled_ink_dual as bi
from vesuvius3d.data.harvest_shards import CLASS_IGNORE, CLASS_INK, CLASS_SHEET_BG, ValidationLeakageError
from vesuvius3d.reserved_guard import ReservedRegionViolationError
from vesuvius3d.train.dataset import index_tar_shards


def test_v13_ink_firewall_blocks_w058_heldout_and_reserved() -> None:
    for sc in ("PHerc0358", "PHerc0306B", "PHerc0846A", "PHerc0846B", "PHerc0826"):
        with pytest.raises(ValidationLeakageError):
            bi.assert_v13_ink_crop_allowed(
                scroll=sc, volume_id="20261223203033",
                z0=1000, z1=1256, y0=1000, y1=1256, x0=1000, x1=1256, zone_tag="test",
            )
    # w058 strictly forbidden
    with pytest.raises(ValidationLeakageError):
        bi.assert_v13_ink_crop_allowed(
            scroll="PHerc1447", volume_id="20261223155235",
            z0=12000, z1=12256, y0=1000, y1=1256, x0=1000, x1=1256, zone_tag="1447_w058_2026",
        )
    # PHerc1447 z1 > 14500 blocked
    with pytest.raises(ValidationLeakageError):
        bi.assert_v13_ink_crop_allowed(
            scroll="PHerc1447", volume_id="20261223155235",
            z0=14400, z1=14656, y0=1000, y1=1256, x0=1000, x1=1256, zone_tag="1447_w060_2026",
        )
    # Reserved-Z blocked on eligible scroll
    with pytest.raises(ReservedRegionViolationError):
        bi.assert_v13_ink_crop_allowed(
            scroll="PHerc0268", volume_id="20261223214137",
            z0=9500, z1=9756, y0=1000, y1=1256, x0=1000, x1=1256, zone_tag="0268_blank",
        )
    # Legal PHerc1447 w060 & PHerc0841 pass
    bi.assert_v13_ink_crop_allowed(
        scroll="PHerc1447", volume_id="20261223155235",
        z0=12000, z1=12256, y0=1000, y1=1256, x0=1000, x1=1256, zone_tag="1447_w060_2026",
    )
    bi.assert_v13_ink_crop_allowed(
        scroll="PHerc0841", volume_id="20250821151531",
        z0=1000, z1=1256, y0=1000, y1=1256, x0=1000, x1=1256, zone_tag="0841_human936",
    )


@pytest.mark.parametrize("sign_val,n_gt_z,expect_m7_flip", [
    (1.0,  1.0, False),
    (-1.0, -1.0, False),
    (1.0, -1.0, True),   # M7 flipped! Must rectify ct_nat -> true verso->recto & negate face_offset!
    (-1.0, 1.0, True),
])
def test_peeled_ink_tangential_guard_and_m7_flip_rectification(
    tmp_path: Path,
    sign_val: float,
    n_gt_z: float,
    expect_m7_flip: bool,
) -> None:
    h, w = 64, 64
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    pts_peel = np.stack([xx, yy, np.full_like(xx, 100.0)], axis=-1)
    n_g = np.zeros((h, w, 3), dtype=np.float32)
    n_g[..., 2] = 1.0
    ok = np.ones((h, w), dtype=bool)

    # GT patch covers ONLY x in [10..30), y in [10..30) at z = 100.0 - 2.0 * n_gt_z
    # (so along +n_gt_recto, GT sits at -2.0 vx below peeled surface => rectified face_offset == -2.0!)
    m_gt = (yy >= 10) & (yy < 30) & (xx >= 10) & (xx < 30)
    gt_pts = np.stack([xx[m_gt], yy[m_gt], np.full(int(m_gt.sum()), 100.0 - 2.0 * n_gt_z, dtype=np.float32)], axis=-1)
    gt_nrm = np.zeros_like(gt_pts)
    gt_nrm[:, 2] = n_gt_z
    # Put ink on left half of GT patch (x < 20), sheet_bg on right half (x >= 20)
    gt_lbl = np.where(xx[m_gt] < 20, CLASS_INK, CLASS_SHEET_BG).astype(np.uint8)
    tree = cKDTree(gt_pts)

    # Raw CT where true verso (low along n_gt_z) is bright=150, true recto (high along n_gt_z) is dark=70
    raw_25 = np.full((25, h, w), 110.0, dtype=np.float32)
    if n_gt_z > 0:
        raw_25[:12] = 150.0
        raw_25[13:] = 70.0
    else:
        raw_25[:12] = 70.0
        raw_25[13:] = 150.0

    pay = bi.build_peeled_ink_payload(
        raw_25_sheet=raw_25, ok_sheet=ok, pts_sheet_xyz=pts_peel, n_g_sheet_xyz=n_g,
        sign_val=sign_val, tree=tree, gt_pts_xyz=gt_pts, gt_nrm_recto=gt_nrm, gt_label_code=gt_lbl,
        scroll="PHerc0841", volume_id="20250821151531", bbox_zyx=(1000, 1256, 1000, 1256, 1000, 1256),
        voxel_um=9.366, zone_tag="0841_human936", shard_id="ink_s0",
    )
    assert pay is not None
    assert int(pay["written_side"]) == 1
    assert bool(pay["m7_was_flipped"]) is expect_m7_flip
    # After rectification, ct_nat MUST ALWAYS be true verso(150) -> recto(70) => c_wide > 0!
    assert float(pay["c_wide"]) > 50.0
    # After rectification, face_offset on labeled pixels MUST ALWAYS be -2.0!
    im = pay["ink_mask"]
    fo = pay["face_offset"].astype(np.float32)
    lab = im != CLASS_IGNORE
    assert np.allclose(fo[lab], -2.0, atol=1e-2)
    # Tangential guard: pixels > 1.5 vx outside [10..30) MUST remain CLASS_IGNORE (no smearing!)
    assert int((im[50:, :] != CLASS_IGNORE).sum()) == 0
    assert int(pay["n_ink_px"]) > 150 and int(pay["n_bg_px"]) > 150

    # End-to-end merge + disclosure verification
    blob = bi._pack_npz_bytes(pay)
    with tarfile.open(tmp_path / "ink_shard_0of1.tar", "w") as tf:
        ti = tarfile.TarInfo(name="PHerc0841/ink_s0.npz")
        ti.size = len(blob)
        tf.addfile(ti, io.BytesIO(blob))
    assert bi.main(["merge", "--out-dir", str(tmp_path), "--cleanup-shards"]) == 0
    assert len(index_tar_shards(tmp_path / "v13_peeled_ink_dual.tar")) == 1


def test_inpaint_1ch_invalid_matches_dual_ch0_bit_for_bit(tmp_path: Path):
    """Opt-in --inpaint-1ch-invalid must match PeelFirst / build_dual_mad_raw200_tensor ch0 bit-for-bit."""
    import torch
    import train_nestor_af_lpai as tn
    from vesuvius3d.train.dataset import CLASS_SHEET_BG, CLASS_INK

    rng = np.random.default_rng(7)
    k, h, w = 25, 64, 64
    ct = rng.uniform(55.0, 175.0, size=(k, h, w)).astype(np.float32)
    # Real peeled border hole (zeroed outside sheet ok mask)
    ct[:, :12, :] = 0.0
    ct[:, :, -10:] = 0.0
    ink = np.full((h, w), CLASS_SHEET_BG, dtype=np.int16)
    ink[20:40, 20:40] = CLASS_INK
    p = tmp_path / "peeled_s0.npz"
    np.savez(
        p,
        ct_nat=ct.astype(np.float16),
        ink_mask=ink,
        d_off=np.float32(0.0),
        scroll="PHerc0841",
        volume_id="20250821151531",
        bbox_zyx=np.asarray([1000, 1256, 1000, 1256, 1000, 1256], dtype=np.int32),
    )

    ds_dual = tn.DualChannelSlabShardDataset([p], dual_channel_raw200=True, tile_size=64, layers=21, train=False)
    ds_1ch_inp = tn.DualChannelSlabShardDataset([p], inpaint_1ch_invalid=True, tile_size=64, layers=21, train=False)
    ds_1ch_leg = tn.DualChannelSlabShardDataset([p], inpaint_1ch_invalid=False, tile_size=64, layers=21, train=False)

    x_dual = ds_dual[0]["x"]
    x_1ch_inp = ds_1ch_inp[0]["x"]
    x_1ch_leg = ds_1ch_leg[0]["x"]

    assert x_1ch_inp.shape == (1, 21, 64, 64)
    assert torch.allclose(x_1ch_inp[0], x_dual[0], atol=1e-6, rtol=1e-6)
    # Legacy path zeros invalid border pixels, whereas inpaint_1ch_invalid fills them smoothly
    assert float(x_1ch_leg[0, :, :12, :].abs().max().item()) == 0.0
    assert float(x_1ch_inp[0, :, :12, :].abs().max().item()) > 0.05
    cfg = tn.parse_args(["--init-ckpt", "a.safetensors", "--train-dir", str(tmp_path), "--val-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"), "--inpaint-1ch-invalid"])
    assert cfg.inpaint_1ch_invalid is True

