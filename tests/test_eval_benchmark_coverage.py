"""Unit tests for `benchmark.py` exact `in_crop_coverage` vs `winding_subset_frac` and `strict_coverage`."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius3d.eval.benchmark import evaluate_predictors
from vesuvius3d.eval.datasets import EvalSegment
from vesuvius3d.eval.predictor import CropPredictor


class _StubPredictor(CropPredictor):
    def __init__(self, name: str, *, drop_frac: float = 0.0) -> None:
        self.name = name
        self.drop_frac = float(drop_frac)

    def predict_crop(self, crop_u8: np.ndarray, outward_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d, h, w = crop_u8.shape
        pred = np.full((d, h, w), 0.1, dtype=np.float32)
        pred[:, :, w // 2 :] = 0.8
        valid = np.ones((d, h, w), dtype=np.float32)
        if self.drop_frac > 0.0:
            # Drop a contiguous spatial band of voxels as valid=0 (simulating broken sparse valid_3d!)
            cut = int(round(h * self.drop_frac))
            valid[:, :cut, :] = 0.0
        return pred, valid


def _make_subsetted_winding_fixture(tmp_path: Path) -> tuple[EvalSegment, Path, set[tuple[int, int, int]]]:
    """Build a synthetic winding spanning 5 non-overlapping 64^3 regions, while `allowed_starts` selects only 1."""
    crop_dir = tmp_path / "crops"
    crop_dir.mkdir()
    np.savez(crop_dir / "crop_0_0_0.npz", crop=np.full((64, 64, 64), 120, dtype=np.uint8))

    pts_list: list[np.ndarray] = []
    lbl_list: list[np.ndarray] = []
    # 100 points inside crop (0, 0, 0) core [16..48] + 400 points outside (x=128..512) -> ~20% winding_subset_frac!
    for block_i in range(5):
        xs = np.linspace(18.0, 46.0, 10, dtype=np.float32) + block_i * 128.0
        ys = np.linspace(18.0, 46.0, 10, dtype=np.float32)
        xg, yg = np.meshgrid(xs, ys, indexing="ij")
        zg = np.full_like(xg, 32.0)
        pts_list.append(np.stack((zg.ravel(), yg.ravel(), xg.ravel()), axis=-1))
        # Balanced ink/bg labels inside every region
        lbl_list.append((xg.ravel() >= (32.0 + block_i * 128.0)))

    pts = np.concatenate(pts_list, axis=0)
    lbl = np.concatenate(lbl_list, axis=0)
    nrm = np.zeros_like(pts)
    nrm[:, 0] = 1.0  # normal along +Z

    seg = EvalSegment(
        name="PHerc0841_stub_w001",
        scroll="PHerc0841",
        volume_url="s3://mock/PHerc0841/vol/0",
        voxel_um=9.366,
        points_zyx=pts,
        normals_zyx=nrm,
        labels=lbl,
        umbilicus_cp=np.array([[0.0, 32.0, 32.0], [1000.0, 32.0, 32.0]], dtype=np.float32),
        vis_windows=[],
    )
    return seg, crop_dir, {(0, 0, 0)}


def test_subsetted_winding_has_100pct_in_crop_coverage_and_no_false_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seg, crop_dir, allowed = _make_subsetted_winding_fixture(tmp_path)
    res, _ = evaluate_predictors(
        [seg],
        [_StubPredictor("dense_ok", drop_frac=0.0)],
        crop_size=64,
        stride=32,
        blend_mode="core_cosine",
        core_margin=8,
        device="cpu",
        offsets=(-4, -2, 0, 2, 4),
        collect_vis=False,
        allowed_starts=allowed,
        local_crop_dir=crop_dir,
        offline_only=True,
        strict_coverage=True,
    )
    captured = capsys.readouterr().out
    assert "LOW COVERAGE" not in captured

    m = res["models"]["dense_ok"]
    assert m["min_in_crop_coverage"] == 1.0
    assert 0.15 <= m["min_winding_subset_frac"] <= 0.25
    assert 0.15 <= m["min_segment_coverage"] <= 0.25
    seg_m = m["segments"][seg.name]
    assert seg_m["n_in_crops"] == 100
    assert seg_m["n_valid_in_crops"] == 100
    assert seg_m["in_crop_coverage"] == 1.0
    assert seg_m["winding_subset_frac"] == 0.2


def test_sparse_valid3d_triggers_warning_and_strict_coverage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seg, crop_dir, allowed = _make_subsetted_winding_fixture(tmp_path)

    # 1. Default strict_coverage=False emits LOW COVERAGE warning with exact in_crop_coverage < 0.95
    res, _ = evaluate_predictors(
        [seg],
        [_StubPredictor("sparse_bad", drop_frac=0.50)],
        crop_size=64,
        stride=32,
        blend_mode="core_cosine",
        core_margin=8,
        device="cpu",
        offsets=(-4, -2, 0, 2, 4),
        collect_vis=False,
        allowed_starts=allowed,
        local_crop_dir=crop_dir,
        offline_only=True,
        strict_coverage=False,
    )
    captured = capsys.readouterr().out
    assert "LOW COVERAGE min_in_crop_coverage=" in captured
    m = res["models"]["sparse_bad"]
    assert m["min_in_crop_coverage"] < 0.70

    # 2. strict_coverage=True fails closed with RuntimeError
    with pytest.raises(RuntimeError, match="LOW COVERAGE min_in_crop_coverage="):
        evaluate_predictors(
            [seg],
            [_StubPredictor("sparse_bad", drop_frac=0.50)],
            crop_size=64,
            stride=32,
            blend_mode="core_cosine",
            core_margin=8,
            device="cpu",
            offsets=(-4, -2, 0, 2, 4),
            collect_vis=False,
            allowed_starts=allowed,
            local_crop_dir=crop_dir,
            offline_only=True,
            strict_coverage=True,
        )


def test_gaussian_blend_respects_predictor_core_margin_for_strict_coverage(tmp_path: Path) -> None:
    """Under `blend_mode='gaussian'`, predictors with `core_margin>0` emit valid=0 in outer halo without false LOW COVERAGE."""

    class _CoreOnlyPredictor(CropPredictor):
        def __init__(self, name: str, *, margin: int = 8, drop_core: bool = False) -> None:
            self.name = name
            self.core_margin = margin
            self.drop_core = drop_core

        def predict_crop(self, crop_u8: np.ndarray, outward_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d, h, w = crop_u8.shape
            m = self.core_margin
            pred = np.zeros((d, h, w), dtype=np.float32)
            valid = np.zeros((d, h, w), dtype=np.float32)
            pred[m : d - m, m : h - m, m : w - m] = 0.2
            pred[m : d - m, m : h - m, w // 2 : w - m] = 0.8
            valid[m : d - m, m : h - m, m : w - m] = 1.0
            if self.drop_core:
                valid[m : d - m, m : h // 2, m : w - m] = 0.0
            return pred, valid

    crop_dir = tmp_path / "crops_g"
    crop_dir.mkdir()
    np.savez(crop_dir / "crop_0_0_0.npz", crop=np.full((64, 64, 64), 120, dtype=np.uint8))

    # Include points BOTH in the [8..56] core AND in the outer [2..7] halo where core-only predictors emit valid=0!
    xs = np.linspace(3.0, 60.0, 12, dtype=np.float32)
    ys = np.linspace(12.0, 50.0, 8, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    zg = np.full_like(xg, 32.0)
    pts = np.stack((zg.ravel(), yg.ravel(), xg.ravel()), axis=-1)
    nrm = np.zeros_like(pts)
    nrm[:, 0] = 1.0
    lbl = xg.ravel() >= 32.0
    seg = EvalSegment(
        name="PHerc1447_stub_gauss",
        scroll="PHerc1447",
        volume_url="s3://mock/PHerc1447/vol/0",
        voxel_um=8.64,
        points_zyx=pts,
        normals_zyx=nrm,
        labels=lbl,
        umbilicus_cp=np.array([[0.0, 32.0, 32.0], [1000.0, 32.0, 32.0]], dtype=np.float32),
        vis_windows=[],
    )

    res, _ = evaluate_predictors(
        [seg],
        [_CoreOnlyPredictor("core_ok", margin=8, drop_core=False)],
        crop_size=64,
        stride=32,
        blend_mode="gaussian",
        device="cpu",
        offsets=(-4, -2, 0, 2, 4),
        collect_vis=False,
        allowed_starts={(0, 0, 0)},
        local_crop_dir=crop_dir,
        offline_only=True,
        strict_coverage=True,
    )
    assert res["models"]["core_ok"]["min_in_crop_coverage"] == 1.0

    with pytest.raises(RuntimeError, match="LOW COVERAGE min_in_crop_coverage="):
        evaluate_predictors(
            [seg],
            [_CoreOnlyPredictor("core_drop", margin=8, drop_core=True)],
            crop_size=64,
            stride=32,
            blend_mode="gaussian",
            device="cpu",
            offsets=(-4, -2, 0, 2, 4),
            collect_vis=False,
            allowed_starts={(0, 0, 0)},
            local_crop_dir=crop_dir,
            offline_only=True,
            strict_coverage=True,
        )


def test_core_gaussian_blend_window_parity_and_in_crop_coverage(tmp_path: Path) -> None:
    """Verify `blend_mode='core_gaussian'` parity with `single_pass_volume` and exact `in_crop_coverage`."""
    import torch
    from vesuvius3d.eval.benchmark import _make_eval_blend_window_3d
    from vesuvius3d.pipeline.single_pass_volume import make_core_gaussian_blend_window

    # 1. Exact bit-for-bit parity at both production (256/128/32) and test (64/32/8) scales
    for crop, stride, margin in ((256, 128, 32), (64, 32, 8)):
        w_spv = make_core_gaussian_blend_window(crop=crop, margin=margin, step=stride)
        w_bm = _make_eval_blend_window_3d(
            crop, stride, 0.1875, torch.device("cpu"), blend_mode="core_gaussian", core_margin=margin
        ).numpy()
        assert float(np.abs(w_spv - w_bm).max()) < 1.0e-6
        assert float(w_spv[:margin].max()) == 0.0
        assert float(w_spv[crop - margin :].max()) == 0.0

    # 2. in_crop_coverage under core_gaussian: 1.0 for healthy core-only predictor, fails closed when core drops
    class _CoreOnlyPred(CropPredictor):
        def __init__(self, name: str, *, margin: int = 8, drop_core: bool = False) -> None:
            self.name = name
            self.core_margin = margin
            self.drop_core = drop_core

        def predict_crop(self, crop_u8: np.ndarray, outward_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d, h, w = crop_u8.shape
            m = self.core_margin
            pred = np.zeros((d, h, w), dtype=np.float32)
            valid = np.zeros((d, h, w), dtype=np.float32)
            pred[m : d - m, m : h - m, m : w - m] = 0.2
            pred[m : d - m, m : h - m, w // 2 : w - m] = 0.8
            valid[m : d - m, m : h - m, m : w - m] = 1.0
            if self.drop_core:
                valid[m : d - m, m : h // 2, m : w - m] = 0.0
            return pred, valid

    crop_dir = tmp_path / "crops_cg"
    crop_dir.mkdir()
    np.savez(crop_dir / "crop_0_0_0.npz", crop=np.full((64, 64, 64), 120, dtype=np.uint8))

    xs = np.linspace(3.0, 60.0, 12, dtype=np.float32)
    ys = np.linspace(12.0, 50.0, 8, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    zg = np.full_like(xg, 32.0)
    pts = np.stack((zg.ravel(), yg.ravel(), xg.ravel()), axis=-1)
    nrm = np.zeros_like(pts)
    nrm[:, 0] = 1.0
    lbl = xg.ravel() >= 32.0
    seg = EvalSegment(
        name="PHerc1447_stub_core_gauss",
        scroll="PHerc1447",
        volume_url="s3://mock/PHerc1447/vol/0",
        voxel_um=8.64,
        points_zyx=pts,
        normals_zyx=nrm,
        labels=lbl,
        umbilicus_cp=np.array([[0.0, 32.0, 32.0], [1000.0, 32.0, 32.0]], dtype=np.float32),
        vis_windows=[],
    )

    res, _ = evaluate_predictors(
        [seg],
        [_CoreOnlyPred("core_ok", margin=8, drop_core=False)],
        crop_size=64,
        stride=32,
        blend_mode="core_gaussian",
        core_margin=8,
        device="cpu",
        offsets=(-4, -2, 0, 2, 4),
        collect_vis=False,
        allowed_starts={(0, 0, 0)},
        local_crop_dir=crop_dir,
        offline_only=True,
        strict_coverage=True,
    )
    assert res["models"]["core_ok"]["min_in_crop_coverage"] == 1.0

    with pytest.raises(RuntimeError, match="LOW COVERAGE min_in_crop_coverage="):
        evaluate_predictors(
            [seg],
            [_CoreOnlyPred("core_drop", margin=8, drop_core=True)],
            crop_size=64,
            stride=32,
            blend_mode="core_gaussian",
            core_margin=8,
            device="cpu",
            offsets=(-4, -2, 0, 2, 4),
            collect_vis=False,
            allowed_starts={(0, 0, 0)},
            local_crop_dir=crop_dir,
            offline_only=True,
            strict_coverage=True,
        )


