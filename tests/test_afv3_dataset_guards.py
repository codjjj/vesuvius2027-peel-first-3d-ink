"""Unit tests for AutoFocus3D-v3 reflection-free jitter guard and normalized vctomo spectral augmentation."""
from __future__ import annotations

from pathlib import Path
import sys

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import numpy as np
import pytest
import torch

from train_autofocus3d_v3_lpai import AutoFocusV3Dataset, compute_af3_loss


def _write_synthetic_af_shard(path: Path, *, k: int = 21, zero_lo: int = 0) -> Path:
    rng = np.random.default_rng(123)
    ct = rng.integers(80, 170, size=(k, 64, 64), dtype=np.uint8)
    if zero_lo > 0:
        ct[:zero_lo] = 0
    ink = np.full((64, 64), 2, dtype=np.uint8)
    fo = np.full((64, 64), 0.5, dtype=np.float16)
    pk = np.full((64, 64), 2.0, dtype=np.float16)
    np.savez(
        path,
        ct_nat=ct,
        ink_mask=ink,
        face_offset=fo,
        written_side=np.int8(1),
        packing=pk,
        scroll=np.asarray("PHerc0139"),
        source=np.asarray("w18_human"),
    )
    return path


def test_k_equals_layers_forces_zero_jitter_and_masks_equiv_loss(tmp_path: Path) -> None:
    shard_p = _write_synthetic_af_shard(tmp_path / "k21.npz", k=21)
    ds = AutoFocusV3Dataset(
        [shard_p],
        layers=21,
        tile_size=64,
        in_ch=2,
        max_d_jitter=3.5,
        p_zero_jitter=0.0,
        p_intensity_aug=0.0,
        p_vctomo_aug=0.0,
        include_equiv_view=True,
        train=True,
        seed=7,
    )
    for _ in range(5):
        item = ds[0]
        assert float(item["d_jitter"].item()) == pytest.approx(0.0)
        assert float(item["delta_eq"].item()) == pytest.approx(0.0)

    # Confirm compute_af3_loss masks out delta_eq == 0.0 pairs so l_eq is strictly 0.0
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()}
    dz_p = torch.zeros((1, 1, 64, 64), dtype=torch.float32, requires_grad=True)
    dz_eq = torch.full((1, 1, 64, 64), 2.5, dtype=torch.float32, requires_grad=True)
    r_log = torch.zeros((1,), dtype=torch.float32)
    pol_m = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    _, parts = compute_af3_loss(dz_p, r_log, pol_m, batch, dz_pred_eq=dz_eq, w_dz_equiv=1.0)
    assert parts["dz_eq"] == pytest.approx(0.0)


def test_asymmetric_valid_depth_and_k23_stay_strictly_reflection_free(tmp_path: Path) -> None:
    # K=25 with valid slices [2..24]: center_in=12, half_out=10 -> safe delta range is [0.0, +2.0] ONLY!
    asym_p = _write_synthetic_af_shard(tmp_path / "k25_asym.npz", k=25, zero_lo=2)
    ds_asym = AutoFocusV3Dataset(
        [asym_p],
        layers=21,
        tile_size=64,
        in_ch=2,
        max_d_jitter=3.5,
        p_zero_jitter=0.0,
        p_intensity_aug=0.0,
        p_vctomo_aug=0.0,
        include_equiv_view=True,
        train=True,
        seed=19,
    )
    for _ in range(10):
        it = ds_asym[0]
        dj = float(it["d_jitter"].item())
        deq = float(it["delta_eq"].item())
        assert 0.0 - 1e-5 <= dj <= 2.0 + 1e-5
        assert 0.0 - 1e-5 <= dj + deq <= 2.0 + 1e-5

    # K=23 with layers=21: safe delta range is [-1.0, +1.0]
    k23_p = _write_synthetic_af_shard(tmp_path / "k23.npz", k=23, zero_lo=0)
    ds_k23 = AutoFocusV3Dataset(
        [k23_p],
        layers=21,
        tile_size=64,
        in_ch=2,
        max_d_jitter=3.5,
        p_zero_jitter=0.0,
        p_intensity_aug=0.0,
        p_vctomo_aug=0.0,
        include_equiv_view=True,
        train=True,
        seed=23,
    )
    for _ in range(10):
        it = ds_k23[0]
        dj = float(it["d_jitter"].item())
        deq = float(it["delta_eq"].item())
        assert -1.0 - 1e-5 <= dj <= 1.0 + 1e-5
        assert -1.0 - 1e-5 <= dj + deq <= 1.0 + 1e-5

    # K=25 with train=False and fixed_jitter=None MUST keep d_jitter == 0.0 (never jump to eff_lo=-2.0!)
    k25_p = _write_synthetic_af_shard(tmp_path / "k25_eval.npz", k=25, zero_lo=0)
    ds_eval = AutoFocusV3Dataset(
        [k25_p],
        layers=21,
        tile_size=64,
        in_ch=2,
        max_d_jitter=3.5,
        fixed_jitter=None,
        train=False,
        seed=29,
    )
    assert float(ds_eval[0]["d_jitter"].item()) == pytest.approx(0.0)


def test_vctomo_aug_perturbs_ct_without_hole_rim_halo(tmp_path: Path) -> None:
    shard_p = _write_synthetic_af_shard(tmp_path / "k25.npz", k=25)
    ds_off = AutoFocusV3Dataset(
        [shard_p],
        layers=21,
        tile_size=64,
        in_ch=2,
        max_d_jitter=0.0,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_intensity_aug=0.0,
        p_vctomo_aug=0.0,
        include_equiv_view=False,
        train=True,
        seed=11,
    )
    ds_on = AutoFocusV3Dataset(
        [shard_p],
        layers=21,
        tile_size=64,
        in_ch=2,
        max_d_jitter=0.0,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_intensity_aug=0.0,
        p_vctomo_aug=1.0,
        include_equiv_view=False,
        train=True,
        seed=11,
    )
    x_off = ds_off[0]["x"]
    x_on = ds_on[0]["x"]
    assert not torch.allclose(x_off, x_on, atol=1e-4)
    assert torch.isfinite(x_on).all()

    # Constant CT=120 with a zero-masked hole in the left half must produce ZERO unsharp bright rim at the edge!
    ct_flat = torch.full((21, 32, 32), 120.0, dtype=torch.float32)
    ct_flat[:, :, :16] = 0.0
    valid = ct_flat > 0.0
    rng = np.random.default_rng(99)
    out = AutoFocusV3Dataset._vctomo_spectral_aug(ct_flat, valid, rng)
    # Valid voxels right on the hole border (col 16) vs deep interior (col 28) must have identical mean (no +54 halo!)
    border_mean = float(out[:, :, 16].mean().item())
    interior_mean = float(out[:, :, 28].mean().item())
    assert abs(border_mean - interior_mean) < 2.0
    assert float(out[:, :, :16].abs().max().item()) == 0.0
