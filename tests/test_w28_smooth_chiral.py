"""Unit tests for Wave-28 `height_smooth_passes` and `chiral_b26_log60` / `chiral_b30_log60`."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius3d.geometry.sheet_peel import SheetChartPass, extend_sheet_surfaces
from vesuvius3d.pipeline.peel_first_3d import (
    BackboneEntry,
    PeelFirstAutoFocus3DPredictor,
    PHOTOMETRY_MODES,
)
from vesuvius3d.pipeline.roster_builder import parse_roster_spec


class _DummyBackbone(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], 1, x.shape[-2], x.shape[-1]), device=x.device, dtype=x.dtype)


def _make_predictor(**kwargs) -> PeelFirstAutoFocus3DPredictor:
    entry = BackboneEntry(name="dummy", family="koine", model=_DummyBackbone(), weight=1.0)
    return PeelFirstAutoFocus3DPredictor(
        m7=object(),  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[entry],
        device="cpu",
        **kwargs,
    )


def test_extend_sheet_surfaces_height_smooth_parity_and_noise_reduction() -> None:
    torch.manual_seed(0)
    n = 15
    width = 32
    sparse = torch.zeros((1, 4, n, n), dtype=torch.float32)
    jitter = torch.randn((n, n)) * 1.5
    sparse[0, 0] = 4.0 + jitter
    sparse[0, 3] = 1.0
    scan = torch.zeros((n, n, 31), dtype=torch.float32)
    scan[..., 19] = 0.4

    h_default, tr_default = extend_sheet_surfaces(sparse, scan, width=width)
    h0, tr0 = extend_sheet_surfaces(sparse, scan, width=width, height_smooth_passes=0)
    h1, tr1 = extend_sheet_surfaces(sparse, scan, width=width, height_smooth_passes=1)
    h2, tr2 = extend_sheet_surfaces(sparse, scan, width=width, height_smooth_passes=2)

    # Bit-exact parity when omitted vs 0, and identical trust across all smoothing levels
    assert torch.equal(h_default, h0)
    assert torch.equal(tr_default, tr0)
    assert torch.equal(tr0, tr1)
    assert torch.equal(tr0, tr2)
    # Smoothing strictly reduces high-frequency spatial roughness while preserving mean height
    assert float(h2.std().item()) < float(h1.std().item()) < float(h0.std().item())
    assert abs(float(h2.mean().item()) - float(h0.mean().item())) < 0.05

    # Exact constant preservation on uniform flat sheet
    sparse_const = torch.zeros((1, 4, n, n), dtype=torch.float32)
    sparse_const[0, 0] = 5.25
    sparse_const[0, 3] = 1.0
    scan_zero = torch.zeros((n, n, 31), dtype=torch.float32)
    hc0, trc = extend_sheet_surfaces(sparse_const, scan_zero, width=width, height_smooth_passes=0)
    hc2, _ = extend_sheet_surfaces(sparse_const, scan_zero, width=width, height_smooth_passes=2)
    sup = trc >= 0.05
    assert bool(sup.any().item())
    assert torch.allclose(hc2[sup], hc0[sup], atol=1e-5)

    # Validation bounds (reject out-of-range, bools, and non-int floats)
    for bad in (-1, 5, True, False, 1.5, 2.7):
        with pytest.raises(ValueError, match="height_smooth_passes"):
            extend_sheet_surfaces(sparse, scan, width=width, height_smooth_passes=bad)  # type: ignore[arg-type]


def test_chiral_b26_and_b30_log60_monotonic_ordering() -> None:
    assert "chiral_b26_log60" in PHOTOMETRY_MODES
    assert "chiral_b30_log60" in PHOTOMETRY_MODES

    pred = _make_predictor(photometry_mode="chiral_b26_log60", chiral_agree_mode="soft_3fam")
    assert pred.config_signature()["photometry_mode"] == "chiral_b26_log60"
    assert "height_smooth_passes" not in pred.config_signature()
    pred_sm = _make_predictor(height_smooth_passes=2)
    assert pred_sm.config_signature()["height_smooth_passes"] == 2
    for bad in (-1, 5, True):
        with pytest.raises(ValueError, match="height_smooth_passes"):
            _make_predictor(height_smooth_passes=bad)  # type: ignore[arg-type]

    shape = (2, 1, 4, 4)
    ok = torch.ones((1, 4, 4), dtype=torch.bool)
    heights = torch.zeros((1, 4, 4), dtype=torch.float32)
    cos_w = torch.ones((1, 4, 4), dtype=torch.float32)
    ch = SheetChartPass(
        R=torch.eye(3, dtype=torch.float32),
        heights=heights,
        ok=ok,
        cos_w=cos_w,
        sign=torch.ones(1, dtype=torch.float32),
        raw_25=torch.zeros((1, 25, 4, 4), dtype=torch.float32),
        diag={},
    )

    # Disagreement: only Nestor fires fwd; Koine and Swin negative -> v1 < 0 => agree == 0.0
    p_all = torch.full(shape, 0.02)
    p_all[0] = 0.25
    p_koine = torch.full(shape, 0.10)
    p_koine[0] = 0.05
    p_nestor = torch.full(shape, 0.02)
    p_nestor[0] = 0.40
    p_swin = torch.full(shape, 0.08)
    p_swin[0] = 0.06
    scores = {
        "p_all": p_all,
        "p_koine": p_koine,
        "p_nestor": p_nestor,
        "p_swin": p_swin,
        "p_resunet": None,
        "p_wit": p_all,
    }
    vals = {
        m: float(pred._fuse_sheet_photometry(ch, scores, heights_use=heights, mode=m).mean().item())
        for m in ("chiral_pure_log60", "chiral_b30_log60", "chiral_b26_log60", "p2_shares_log60")
    }
    assert vals["chiral_pure_log60"] < vals["chiral_b30_log60"] < vals["chiral_b26_log60"] < vals["p2_shares_log60"]

    # Full agreement: all 3 families strongly agree -> agree == 1.0 => all 4 modes coincide identically!
    p_agree = torch.full(shape, 0.02)
    p_agree[0] = 0.45
    scores_agree = {
        "p_all": p_agree,
        "p_koine": p_agree,
        "p_nestor": p_agree,
        "p_swin": p_agree,
        "p_resunet": None,
        "p_wit": p_agree,
    }
    v_ref = pred._fuse_sheet_photometry(ch, scores_agree, heights_use=heights, mode="p2_shares_log60")
    for m in ("chiral_pure_log60", "chiral_b30_log60", "chiral_b26_log60"):
        v_m = pred._fuse_sheet_photometry(ch, scores_agree, heights_use=heights, mode=m)
        assert torch.allclose(v_m, v_ref, atol=1e-6)


def test_chiral_nopf_modes_drop_whole_sheet_facing_and_preserve_ordering() -> None:
    for m in ("chiral_nopf_log60", "chiral_nopf_b30_log60", "chiral_nopf_b27_log60"):
        assert m in PHOTOMETRY_MODES

    pred = _make_predictor(photometry_mode="chiral_nopf_b30_log60", chiral_agree_mode="soft_3fam")
    assert pred.config_signature()["photometry_mode"] == "chiral_nopf_b30_log60"

    ok = torch.ones((1, 4, 4), dtype=torch.bool)
    heights = torch.zeros((1, 4, 4), dtype=torch.float32)
    cos_w = torch.ones((1, 4, 4), dtype=torch.float32)
    ch = SheetChartPass(
        R=torch.eye(3, dtype=torch.float32),
        heights=heights,
        ok=ok,
        cos_w=cos_w,
        sign=torch.ones(1, dtype=torch.float32),
        raw_25=torch.zeros((1, 25, 4, 4), dtype=torch.float32),
        diag={},
    )

    # Construct a sheet where the right half has a strong verso signal (driving whole-sheet pf < 0.5)
    # while the left half has real recto ink; nopf must rescue the left half strictly above pf-gated modes.
    p_all = torch.full((2, 1, 4, 4), 0.02)
    p_all[0, :, :, :2] = 0.35
    p_all[1, :, :, 2:] = 0.75
    p_koine = p_all.clone()
    p_nestor = p_all.clone()
    p_swin = torch.full((2, 1, 4, 4), 0.08)
    p_swin[0, :, :, :2] = 0.06  # disagreement on Swin; Koine & Nestor agree on left half
    scores_dis = {
        "p_all": p_all,
        "p_koine": torch.full((2, 1, 4, 4), 0.10),
        "p_nestor": p_all,
        "p_swin": p_swin,
        "p_resunet": None,
        "p_wit": p_all,
    }
    scores_dis["p_koine"][0, :, :, :2] = 0.05  # Koine & Swin negative -> agree == 0.0

    out_pf = pred._fuse_sheet_photometry(ch, scores_dis, heights_use=heights, mode="chiral_pure_log60")[:, :, :2]
    out_nopf = pred._fuse_sheet_photometry(ch, scores_dis, heights_use=heights, mode="chiral_nopf_log60")[:, :, :2]
    out_b30 = pred._fuse_sheet_photometry(ch, scores_dis, heights_use=heights, mode="chiral_nopf_b30_log60")[:, :, :2]
    out_b27 = pred._fuse_sheet_photometry(ch, scores_dis, heights_use=heights, mode="chiral_nopf_b27_log60")[:, :, :2]
    assert float(out_pf.mean()) < float(out_nopf.mean()) < float(out_b30.mean()) < float(out_b27.mean())

    # On verso-dominated right half, owned[0] still crushes false verso ink near zero even without pf!
    out_verso = pred._fuse_sheet_photometry(ch, scores_dis, heights_use=heights, mode="chiral_nopf_b27_log60")[:, :, 2:]
    assert float(out_verso.max()) < 0.01


def test_roster_builder_and_infer_volume_dry_run_w28(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    dummy = tmp_path / "w.safetensors"
    dummy.write_bytes(b"0")
    roster_obj = {
        "name": "w28_test",
        "m7_ckpt": str(dummy),
        "atlas_ckpt": None,
        "dinovol_ckpt": None,
        "focus_ckpt": None,
        "height_smooth_passes": 2,
        "photometry_mode": "chiral_b26_log60",
        "chiral_agree_mode": "soft_3fam",
        "backbones": [{"name": "b0", "family": "koine", "path": str(dummy), "weight": 1.0}],
    }
    roster_file = tmp_path / "r_w28.json"
    roster_file.write_text(json.dumps(roster_obj), encoding="utf-8")

    parsed = parse_roster_spec(roster_json=roster_file, pfs_root=tmp_path)
    cfg = parsed["predictor_cfg"]
    assert cfg["height_smooth_passes"] == 2
    assert cfg["photometry_mode"] == "chiral_b26_log60"

    bad_file = tmp_path / "r_w28_bad.json"
    bad_file.write_text(json.dumps({**roster_obj, "height_smooth_passes": 5}), encoding="utf-8")
    with pytest.raises(ValueError, match="height_smooth_passes"):
        parse_roster_spec(roster_json=bad_file, pfs_root=tmp_path)

    vol_npy = tmp_path / "vol.npy"
    np.save(vol_npy, np.zeros((32, 32, 32), dtype=np.uint8))

    cmd = [
        sys.executable,
        str(repo / "scripts" / "infer_volume.py"),
        "--roster-json",
        str(roster_file),
        "--volume",
        str(vol_npy),
        "--out",
        str(tmp_path / "out.zarr"),
        "--voxel-um",
        "8.64",
        "--dry-run",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dry = json.loads(proc.stdout)
    assert dry["height_smooth_passes"] == 2
    assert dry["photometry_mode"] == "chiral_b26_log60"

    proc_ovr = subprocess.run(cmd + ["--height-smooth-passes", "1"], capture_output=True, text=True, check=True)
    assert json.loads(proc_ovr.stdout)["height_smooth_passes"] == 1

    proc_bad = subprocess.run(cmd + ["--height-smooth-passes", "9"], capture_output=True, text=True)
    assert proc_bad.returncode != 0
    assert "--height-smooth-passes" in (proc_bad.stderr + proc_bad.stdout)
