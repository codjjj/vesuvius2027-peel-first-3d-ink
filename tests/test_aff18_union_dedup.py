"""Unit tests for pure-MIT Clean-Aff18-Open v1.1 integration & Coplanar Sheet Merge/Dedup."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius3d.geometry.clean_aff18_open import (
    CleanAff18OpenNet,
    predict_clean_aff18_tensors,
    predict_crop,
)
from vesuvius3d.geometry.sheet_peel import SheetChartPass, merge_and_dedup_sheet_passes
from vesuvius3d.geometry.surface_m7 import aff18_ridge_field, ridge_enhance_band
from vesuvius3d.pipeline.roster_builder import build_peelfirst_from_roster_json, parse_roster_spec


def test_clean_aff18_zero_copy_tensor_parity_and_air_mask() -> None:
    rng = np.random.default_rng(13)
    ct = rng.integers(10, 240, size=(20, 20, 20), dtype=np.uint8)
    mdl = CleanAff18OpenNet(
        decoder_dims=(16, 16, 16, 16), embed_dim=48, depth=1, num_heads=2, mlp_hidden=64
    ).eval()
    b_np, n_np, _a_np, g_np = predict_crop(ct, model=mdl, amp=False, return_gap=True)
    b_t, g_t, n_t = predict_clean_aff18_tensors(mdl, torch.from_numpy(ct), amp=False, mask_zero_ct=False)
    assert b_t.shape == (20, 20, 20)
    assert g_t.shape == (20, 20, 20)
    assert n_t.shape == (3, 20, 20, 20)
    assert np.allclose(b_np, b_t.numpy(), atol=1e-6)
    assert np.allclose(g_np, g_t.numpy(), atol=1e-6)
    assert np.allclose(n_np, n_t.numpy(), atol=1e-6)

    ct0 = ct.copy()
    ct0[0, 1, 2] = 0
    b0, _, _ = predict_clean_aff18_tensors(mdl, torch.from_numpy(ct0), amp=False, mask_zero_ct=True)
    assert float(b0[0, 1, 2]) == 0.0


def test_aff18_ridge_field_and_atlas_ridge_bias_parity() -> None:
    torch.manual_seed(0)
    band = torch.rand((16, 16, 16))
    gap = torch.rand((16, 16, 16)) * 0.5
    r_def = ridge_enhance_band(band)
    r_exp = ridge_enhance_band(band, bias=0.22)
    assert torch.equal(r_def, r_exp)
    r_soft = ridge_enhance_band(band, bias=0.05)
    assert (r_soft >= r_def - 1e-6).all()

    ar = aff18_ridge_field(band, gap, k=7, bias=0.10, smooth=False)
    ar_sm = aff18_ridge_field(band, gap, k=7, bias=0.10, smooth=True)
    assert ar.shape == band.shape and float(ar.min()) >= 0.0 and float(ar.max()) <= 1.0
    assert ar_sm.shape == band.shape and float(ar_sm.min()) >= 0.0 and float(ar_sm.max()) <= 1.0


def _make_pass(
    R: torch.Tensor,
    heights: torch.Tensor,
    ok: torch.Tensor,
    sign: torch.Tensor,
    raw_fill: float = 100.0,
) -> SheetChartPass:
    k, h, w = heights.shape
    return SheetChartPass(
        R=R,
        heights=heights.clone(),
        ok=ok.clone(),
        cos_w=torch.ones((k, h, w), dtype=torch.float32),
        sign=sign.clone(),
        raw_25=torch.full((k, 25, h, w), float(raw_fill), dtype=torch.float32),
        diag={"inward_abs_cos": torch.full((k,), 0.9, dtype=torch.float32)},
    )


def test_merge_and_dedup_restitches_coplanar_fragments_and_trims_duplicates() -> None:
    R = torch.eye(3, dtype=torch.float32)
    H, W = 32, 32
    # Primary has left half of sheet at z=10.0; extra has overlapping right half at z=10.4 (coplanar!)
    # PLUS a duplicate sheet at z=11.0 (within dedup_dist=2.6 -> should be dropped!),
    # PLUS a distinct sheet at z=18.0 (separated by 8 vx -> should be preserved!).
    ok_p = torch.zeros((1, H, W), dtype=torch.bool)
    ok_p[0, :, :20] = True
    h_p = torch.full((1, H, W), 10.0)
    prim = _make_pass(R, h_p, ok_p, torch.tensor([1.0]), raw_fill=111.0)

    ok_e = torch.zeros((3, H, W), dtype=torch.bool)
    ok_e[0, :, 12:] = True  # 8*32=256 px overlap with primary -> merges columns 20..31!
    ok_e[1, :, :20] = True  # exact duplicate shadow -> dropped!
    ok_e[2, :, :] = True    # distinct sheet at z=18.0 -> kept!
    h_e = torch.stack((
        torch.full((H, W), 10.4),
        torch.full((H, W), 11.0),
        torch.full((H, W), 18.0),
    ), dim=0)
    ext = _make_pass(R, h_e, ok_e, torch.tensor([1.0, 1.0, 1.0]), raw_fill=222.0)

    out = merge_and_dedup_sheet_passes(
        prim, ext, merge_dist_vx=1.8, dedup_dist_vx=2.6, min_merge_ov=60, min_keep_px=100
    )
    assert len(out.heights) == 2
    # Sheet 0 should now cover ALL 32x32 pixels: primary raw=111 on cols 0..19, merged extra raw=222 on cols 20..31!
    assert bool(out.ok[0].all().item())
    assert float(out.raw_25[0, 0, 0, 5]) == pytest.approx(111.0)
    assert float(out.raw_25[0, 0, 0, 28]) == pytest.approx(222.0)
    assert float(out.heights[0, 0, 5]) == pytest.approx(10.0)
    assert float(out.heights[0, 0, 28]) == pytest.approx(10.4)
    # Sheet 1 is the distinct sheet at z=18.0
    assert float(out.heights[1, 0, 0]) == pytest.approx(18.0)
    assert out.diag["dedup_merged"] == 1
    assert out.diag["dedup_dropped"] == 1


def test_merge_and_dedup_updates_alignment_metadata_conservatively() -> None:
    R = torch.eye(3, dtype=torch.float32)
    H, W = 16, 16
    ok_p = torch.zeros((1, H, W), dtype=torch.bool)
    ok_p[0, :, :10] = True  # 160 px, iac = 0.8
    prim = _make_pass(R, torch.full((1, H, W), 10.0), ok_p, torch.tensor([1.0]))
    prim.diag["inward_abs_cos"] = torch.tensor([0.8], dtype=torch.float32)

    ok_e = torch.zeros((1, H, W), dtype=torch.bool)
    ok_e[0, :, 6:] = True  # 64 px overlap, 96 px new, iac = 0.2
    ext = _make_pass(R, torch.full((1, H, W), 10.2), ok_e, torch.tensor([1.0]))
    ext.diag["inward_abs_cos"] = torch.tensor([0.2], dtype=torch.float32)

    out = merge_and_dedup_sheet_passes(prim, ext, min_merge_ov=20, min_keep_px=20)
    expected_iac = (0.8 * 160.0 + 0.2 * 96.0) / 256.0
    assert float(out.diag["inward_abs_cos"][0].item()) == pytest.approx(expected_iac, abs=1e-5)

    # Missing alignment metadata on extra must default to conservative 0.0 (never 1.0)
    ext_missing = _make_pass(R, torch.full((1, H, W), 20.0), torch.ones((1, H, W), dtype=torch.bool), torch.tensor([1.0]))
    ext_missing.diag["inward_abs_cos"] = None
    out2 = merge_and_dedup_sheet_passes(prim, ext_missing, min_merge_ov=20, min_keep_px=20)
    assert float(out2.diag["inward_abs_cos"][1].item()) == pytest.approx(0.0)


def test_merge_and_dedup_does_not_merge_opposite_sign_or_mismatched_frame() -> None:
    R = torch.eye(3, dtype=torch.float32)
    H, W = 16, 16
    ok1 = torch.ones((1, H, W), dtype=torch.bool)
    p1 = _make_pass(R, torch.full((1, H, W), 5.0), ok1, torch.tensor([1.0]), raw_fill=50.0)
    p2 = _make_pass(R, torch.full((1, H, W), 5.2), ok1, torch.tensor([-1.0]), raw_fill=80.0)
    out = merge_and_dedup_sheet_passes(p1, p2, dedup_dist_vx=2.6, min_merge_ov=10, min_keep_px=10)
    # Opposite sign must NOT merge, and overlapping pixels are trimmed -> only primary kept
    assert len(out.heights) == 1
    assert out.diag["dedup_merged"] == 0
    assert float(out.raw_25[0, 0, 0, 0]) == pytest.approx(50.0)

    p_bad_r = _make_pass(-R, torch.full((1, H, W), 5.0), ok1, torch.tensor([1.0]))
    with pytest.raises(ValueError, match="share frame R"):
        merge_and_dedup_sheet_passes(p1, p_bad_r)


def test_roster_builder_parses_aff18_and_fails_closed_without_ckpt(tmp_path: Path) -> None:
    dummy_m7 = tmp_path / "m7.safetensors"
    dummy_bk = tmp_path / "bk.safetensors"
    dummy_aff = tmp_path / "clean_aff18_open_v1_1.safetensors"
    for p in (dummy_m7, dummy_bk, dummy_aff):
        p.write_bytes(b"stub")

    spec = {
        "name": "w34f_test",
        "m7_ckpt": str(dummy_m7),
        "atlas_ckpt": None,
        "dinovol_ckpt": None,
        "focus_ckpt": None,
        "aff18_ckpt": str(dummy_aff),
        "aff18_mode": "union_dedup",
        "primary_peak_radius": 3,
        "aff18_peak_radius": 2,
        "sheet_dedup_dist_vx": 2.6,
        "sheet_min_keep_px": 1400,
        "chart_width": 256,
        "use_aux_pass": False,
        "backbones": [{"name": "bk", "path": str(dummy_bk), "weight": 1.0, "family": "koine"}],
    }
    rj = tmp_path / "roster.json"
    rj.write_text(json.dumps(spec), encoding="utf-8")

    parsed = parse_roster_spec(roster_json=rj, pfs_root=tmp_path)
    assert parsed["aff18_ckpt"] == dummy_aff
    assert parsed["predictor_cfg"]["aff18_mode"] == "union_dedup"
    assert parsed["predictor_cfg"]["primary_peak_radius"] == 3
    assert parsed["predictor_cfg"]["sheet_min_keep_px"] == 1400

    # Fail-closed immediately in parse_roster_spec if aff18_mode != "off" and aff18_ckpt is null
    spec_bad = dict(spec, aff18_ckpt=None)
    rj_bad = tmp_path / "roster_bad.json"
    rj_bad.write_text(json.dumps(spec_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="aff18_ckpt is null"):
        parse_roster_spec(roster_json=rj_bad, pfs_root=tmp_path)

    # Off mode does NOT load aff18_ckpt into memory even when path is set
    spec_off = dict(spec, aff18_mode="off")
    rj_off = tmp_path / "roster_off.json"
    rj_off.write_text(json.dumps(spec_off), encoding="utf-8")
    loaded_aff = {"called": False}

    def _boom_aff(*a, **kw):
        loaded_aff["called"] = True
        raise AssertionError("aff18_loader should not be called in off mode")

    build_peelfirst_from_roster_json(
        roster_json=rj_off,
        pfs_root=tmp_path,
        device="cpu",
        m7_loader=lambda *a, **kw: object(),
        aff18_loader=_boom_aff,
        backbone_loader=lambda *a, **kw: (torch.nn.Identity(), {"arch": "koine"}),
    )
    assert loaded_aff["called"] is False


def test_peelfirst_predictor_runs_union_dedup_and_anchor_dedup_end_to_end() -> None:
    """Exercise full PeelFirstAutoFocus3DPredictor.predict_crop_multi with aff18_mode='union_dedup'/'anchor_dedup'."""
    from vesuvius3d.contracts import CropInput
    from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor

    class _DummyM7:
        def predict_crop(self, ct_t: torch.Tensor) -> torch.Tensor:
            d, h, w = ct_t.shape
            z = torch.arange(d, device=ct_t.device, dtype=torch.float32)
            # Single clean planar sheet at z=128
            sheet = torch.exp(-0.5 * ((z - 128.0) / 1.5).square())
            return sheet[:, None, None].expand(d, h, w).contiguous()

    class _DummyAff18(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x_norm: torch.Tensor) -> dict[str, torch.Tensor]:
            b, _, d, h, w = x_norm.shape
            z = torch.arange(d, device=x_norm.device, dtype=torch.float32)
            # Two sheets: z=128 (matches M7) + z=145 (M7 dropout rescue!)
            s1 = torch.exp(-0.5 * ((z - 128.0) / 2.0).square())
            s2 = torch.exp(-0.5 * ((z - 145.0) / 2.0).square())
            band_p = torch.maximum(s1, s2).clamp(0.02, 0.98)
            band_logits = torch.logit(band_p)[None, None, :, None, None].expand(b, 1, d, h, w).contiguous()
            gap_logits = torch.full((b, 1, d, h, w), -3.0, device=x_norm.device)
            nrm = torch.zeros((b, 3, d, h, w), device=x_norm.device)
            nrm[:, 2] = 1.0
            return {"band_logits": band_logits, "gap_logits": gap_logits, "normal_raw": nrm}

    class _DummyKoine(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], 1, x.shape[-2], x.shape[-1]), -1.0, device=x.device)

    ct_np = np.full((256, 256, 256), 120, dtype=np.uint8)
    inp = CropInput(ct_u8=ct_np, voxel_um=9.362, outward_zyx=np.array([-1.0, 0.0, 0.0], dtype=np.float32))
    bk = BackboneEntry(name="dummy", family="koine", model=_DummyKoine(), weight=1.0, use_witness=False)

    for mode in ("union_dedup", "anchor_dedup"):
        pred = PeelFirstAutoFocus3DPredictor(
            m7=_DummyM7(),  # type: ignore[arg-type]
            atlas_model=None,
            aff18_model=_DummyAff18().eval(),
            aff18_mode=mode,  # type: ignore[arg-type]
            primary_peak_radius=3,
            aff18_peak_radius=2,
            sheet_dedup_dist_vx=2.6,
            sheet_min_keep_px=500,
            backbones=[bk],
            focus=None,
            use_aux_pass=False,
            use_autofocus=False,
            chart_width=256,
            rot_tta=1,
            device="cpu",
        )
        out = pred.predict_crop_multi(inp)["peel_first_v4"]
        assert out.prob_dhw.shape == (256, 256, 256)
        assert bool(torch.isfinite(out.prob_dhw).all().item())
        assert float(out.valid_dhw[32:224, 32:224, 32:224].min().item()) == 1.0

