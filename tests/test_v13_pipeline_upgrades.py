"""Unit tests for Wave-43 / v13 surgical pipeline upgrades in `PeelFirstAutoFocus3DPredictor`."""
from __future__ import annotations

import torch
import torch.nn as nn

from vesuvius3d.geometry.sheet_peel import SheetChartPass, pitch_phase_offset
from vesuvius3d.pipeline.peel_first_3d import (
    BackboneEntry,
    PeelFirstAutoFocus3DPredictor,
)


class _ConstReader(nn.Module):
    def __init__(self, logit_val: float = 0.0) -> None:
        super().__init__()
        self.logit_val = float(logit_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, _, h, w = x.shape
        return torch.full((b, 1, h, w), self.logit_val, device=x.device, dtype=torch.float32)


class _CountingFocus(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.in_ch = 1
        self.register_buffer("z_out", torch.arange(-8, 9, dtype=torch.float32), persistent=False)

    def offset_and_side(self, x: torch.Tensor):
        self.calls += 1
        b, _, _, h, w = x.shape
        return (
            torch.zeros((b, 1, h, w), device=x.device),
            torch.zeros((b,), device=x.device),
            torch.zeros((b, 1, h, w), device=x.device),
        )


class _DummyM7:
    slab = 0
    tta_views = 2
    contrast_mode = "raw"


def _make_pred(**kw) -> PeelFirstAutoFocus3DPredictor:
    bb_k = BackboneEntry(name="koine", family="koine", model=_ConstReader(0.0), weight=0.5, label_smoothing=0.0)
    bb_n = BackboneEntry(name="nestor", family="nestor", model=_ConstReader(0.0), weight=0.5, label_smoothing=0.0)
    return PeelFirstAutoFocus3DPredictor(
        m7=_DummyM7(),  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[bb_k, bb_n],
        device="cpu",
        **kw,
    )


def test_catmull_rom_depth_exact_integer_and_preserves_half_voxel_peak():
    # Sharp 1-voxel ink impulse at center slice z=10 in a 21-layer stack
    x = torch.zeros((2, 1, 21, 8, 8), dtype=torch.float32)
    x[:, :, 10, :, :] = 1.0
    # 1. Exact integer shift (0.0 and -1.0) must match exact slice copy!
    out0 = PeelFirstAutoFocus3DPredictor._sample_depth_catmull_rom_17(x, 0.0)
    assert torch.allclose(out0[:, :, 8], torch.ones((2, 1, 8, 8)), atol=1e-6)
    assert float(out0[:, :, 7].abs().max()) < 1e-6
    out_m1 = PeelFirstAutoFocus3DPredictor._sample_depth_catmull_rom_17(x, -1.0)
    assert torch.allclose(out_m1[:, :, 9], torch.ones((2, 1, 8, 8)), atol=1e-6)
    # 2. Half-integer shift (+0.5): Catmull-Rom keeps peak at 0.5625 > 0.5000 (bilinear box-filter!)
    out_h = PeelFirstAutoFocus3DPredictor._sample_depth_catmull_rom_17(x, 0.5)
    assert abs(float(out_h[0, 0, 7, 0, 0]) - 0.5625) < 1e-5
    assert abs(float(out_h[0, 0, 8, 0, 0]) - 0.5625) < 1e-5
    assert abs(float(out_h[0, 0, 6, 0, 0]) - (-0.0625)) < 1e-5


def test_dead_write_focus_skipped_when_af_write_scale_zero_and_no_pol_rescue():
    wf = _CountingFocus()
    pred = _make_pred(
        focus=None,
        write_focus=wf,
        af_write_scale=0.0,
        af_polarity_rescue=False,
        grazing_polarity_cos_thr=0.25,
        rot_tta=2,
        focal_scout_offsets=(),
    )
    xf = torch.randn((2, 1, 21, 16, 16))
    xr = torch.randn((2, 1, 21, 16, 16))
    sign = torch.ones((2,))
    # Without polarity_rescue_mask or af_write_scale != 0, write_focus must be called ZERO times!
    pred._score_oriented_stacks_native(xf, xr, sign, run_af=True)
    assert wf.calls == 0
    # With polarity_rescue_mask active on k_rot=0 ONLY (still af_write_scale=0), called ONCE (NOT on k_rot=2)!
    pred._score_oriented_stacks_native(
        xf, xr, sign, run_af=True, polarity_rescue_mask=torch.tensor([True, False])
    )
    assert wf.calls == 1


def test_soft_kn_and_use_rival_claims_false_and_nopf_p1_b20():
    pred_rival_on = _make_pred(
        photometry_mode="chiral_nopf_b27_log60",
        chiral_agree_mode="soft_kn",
        use_witness_claims=False,
        use_rival_claims=True,
    )
    pred_rival_off = _make_pred(
        photometry_mode="chiral_nopf_b27_log60",
        chiral_agree_mode="soft_kn",
        use_witness_claims=False,
        use_rival_claims=False,
    )
    pred_p1 = _make_pred(
        photometry_mode="chiral_nopf_p1_b20",
        chiral_agree_mode="soft_kn",
        use_witness_claims=False,
        use_rival_claims=False,
    )
    # Two neighboring sheets separated by 6 vx where sheet 1 has strong ink (0.9) and sheet 0 has medium ink (0.4)
    h = torch.stack([torch.full((16, 16), 100.0), torch.full((16, 16), 106.0)], dim=0)
    ok = torch.ones((2, 16, 16), dtype=torch.bool)
    cos_w = torch.ones((2, 16, 16))
    ch = SheetChartPass(R=torch.eye(3), heights=h, ok=ok, cos_w=cos_w, sign=torch.ones(2), raw_25=torch.zeros((2, 25, 16, 16)), diag={})
    p_fwd = torch.stack([torch.full((16, 16), 0.40), torch.full((16, 16), 0.90)], dim=0)
    p_rev = torch.full((2, 16, 16), 0.05)
    p_pair = torch.stack([p_fwd, p_rev], dim=0)
    # Make weak Swin3D negative chiral (`rev > fwd`) — soft_kn MUST ignore Swin3D!
    p_swin_bad = torch.stack([torch.full((2, 16, 16), 0.05), torch.full((2, 16, 16), 0.60)], dim=0)
    scores = {
        "p_all": p_pair, "p_koine": p_pair, "p_nestor": p_pair,
        "p_swin": p_swin_bad, "p_wit": p_pair, "p_resunet": None,
    }
    ink_on = pred_rival_on._fuse_sheet_photometry(ch, scores, heights_use=h, mode="chiral_nopf_b27_log60")
    ink_off = pred_rival_off._fuse_sheet_photometry(ch, scores, heights_use=h, mode="chiral_nopf_b27_log60")
    ink_p1 = pred_p1._fuse_sheet_photometry(ch, scores, heights_use=h, mode="chiral_nopf_p1_b20")
    # Without rival veto, sheet 0's real ink (0.40) is NOT crushed by neighboring sheet 1 (0.90)!
    assert float(ink_off[0].mean()) > float(ink_on[0].mean()) + 0.05
    # Under chiral_nopf_p1_b20 with strong Koine x Nestor agreement, sheet 0 outputs ~0.40 linearly (not ~0.16!)
    assert 0.36 <= float(ink_p1[0].mean()) <= 0.41


def test_fix_flipped_pitch_phase_inverts_2x_shift_on_flipped_sheets_only():
    pred = _make_pred(voxel_um=9.362, apply_pitch_phase=True, af_write_scale=0.0, fix_flipped_pitch_phase=True)
    p_shift = float(pitch_phase_offset(9.362))
    assert abs(p_shift) > 0.1
    # Sheet 0 flipped (old_sign=+1 -> new_sign=-1), sheet 1 not flipped (sign=+1)
    h0 = torch.full((2, 8, 8), 100.0)
    ch = SheetChartPass(
        R=torch.eye(3), heights=h0, ok=torch.ones((2, 8, 8), dtype=torch.bool),
        cos_w=torch.ones((2, 8, 8)), sign=torch.tensor([1.0, 1.0]),
        raw_25=torch.zeros((2, 25, 8, 8)), diag={},
    )
    h_out = pred._snap_heights(
        ch, None, sign_override=torch.tensor([-1.0, 1.0]), pol_flipped=torch.tensor([True, False])
    )
    assert abs(float(h_out[0].mean()) - (100.0 + 2.0 * p_shift)) < 1e-5
    assert abs(float(h_out[1].mean()) - 100.0) < 1e-5


def test_infer_volume_v13_roster_and_cli_dry_run_roundtrip(tmp_path, capsys):
    import importlib.util
    import json
    from pathlib import Path
    import numpy as np

    repo_root = Path(__file__).resolve().parents[1]
    vol_p = tmp_path / "tiny32.npy"
    np.save(vol_p, np.full((32, 32, 32), 100, dtype=np.uint8))
    for nm in ("m7.safetensors", "atlas.safetensors", "dinovol.pt", "af6.pt", "bb1.safetensors", "bb2.safetensors"):
        (tmp_path / nm).write_bytes(f"dummy-{nm}".encode("utf-8"))

    roster = {
        "name": "v13_dry_test",
        "blend_mode": "core_gaussian",
        "preferred_slab_offsets": [-4, -3, -2, -1, 0, 1, 2, 3, 4],
        "m7_ckpt": str(tmp_path / "m7.safetensors"),
        "atlas_ckpt": str(tmp_path / "atlas.safetensors"),
        "dinovol_ckpt": str(tmp_path / "dinovol.pt"),
        "focus_ckpt": None,
        "write_focus_ckpt": str(tmp_path / "af6.pt"),
        "photometry_mode": "chiral_nopf_p1_b20",
        "chiral_agree_mode": "soft_kn",
        "use_witness_claims": False,
        "use_rival_claims": False,
        "z_interp_mode": "catmull_rom",
        "chiral_pol_rescue_cos_thr": 0.45,
        "grazing_polarity_cos_thr": 0.0,
        "af_polarity_thresh": 1.5,
        "fix_flipped_pitch_phase": True,
        "compile_models": True,
        "compile_eager_max_batch": 4,
        "q4_pad_px": 0,
        "focal_scout_mode": "primary_chiral",
        "scout_prepass_skip_thr": 0.035,
        "backbones": [
            {"name": "bb1", "family": "nestor", "path": str(tmp_path / "bb1.safetensors"), "weight": 0.6, "depth_offset": 0.0, "input_norm": "dual_mad_raw200"},
            {"name": "bb2", "family": "koine", "path": str(tmp_path / "bb2.safetensors"), "weight": 0.4, "depth_offset": 0.0, "input_norm": "fast_mad"},
        ],
    }
    roster_p = tmp_path / "v13_test_roster.json"
    roster_p.write_text(json.dumps(roster), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("infer_vol_v13_test", str(repo_root / "scripts" / "infer_volume.py"))
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    rc = cli_mod.main([
        "--volume", str(vol_p),
        "--out", str(tmp_path / "out.zarr"),
        "--voxel-um", "8.640",
        "--roster-json", str(roster_p),
        "--device", "cpu",
        "--dry-run",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["photometry_mode"] == "chiral_nopf_p1_b20"
    assert payload["chiral_agree_mode"] == "soft_kn"
    assert payload["use_witness_claims"] is False
    assert payload["use_rival_claims"] is False
    assert payload["z_interp_mode"] == "catmull_rom"
    assert abs(float(payload["chiral_pol_rescue_cos_thr"]) - 0.45) < 1e-6
    assert abs(float(payload["af_polarity_thresh"]) - 1.5) < 1e-6
    assert payload["fix_flipped_pitch_phase"] is True
    assert payload["compile_models"] is True
    assert payload["compile_eager_max_batch"] == 4
    assert payload["q4_pad_px"] == 0
    assert payload["focal_scout_mode"] == "primary_chiral"
    assert abs(float(payload["scout_prepass_skip_thr"]) - 0.035) < 1e-6

    # Explicit CLI override beats roster JSON
    rc2 = cli_mod.main([
        "--volume", str(vol_p),
        "--out", str(tmp_path / "out2.zarr"),
        "--voxel-um", "8.640",
        "--roster-json", str(roster_p),
        "--rival-claims",
        "--z-interp-mode", "bilinear",
        "--compile-eager-max-batch", "8",
        "--device", "cpu",
        "--dry-run",
    ])
    assert rc2 == 0
    p2 = json.loads(capsys.readouterr().out)
    assert p2["use_rival_claims"] is True
    assert p2["z_interp_mode"] == "bilinear"
    assert p2["compile_eager_max_batch"] == 8


def test_soft_kn_end_to_end_ignores_swin_and_resunet_in_p_nestor():
    """End-to-end check through `_score_oriented_stacks_native`: `soft_kn` MUST NOT pool swin/resunet into p_nestor."""
    bb_k = BackboneEntry(name="koine", family="koine", model=_ConstReader(0.0), weight=0.35, label_smoothing=0.0)
    bb_n = BackboneEntry(name="nestor", family="nestor", model=_ConstReader(0.0), weight=0.35, label_smoothing=0.0)
    # Give resunet3d & swin3d extreme +6.0 logits (p~0.9975); under soft_kn, p_nestor MUST stay at 0.50!
    bb_r = BackboneEntry(name="pslim", family="resunet3d", model=_ConstReader(6.0), weight=0.15, label_smoothing=0.0)
    bb_s = BackboneEntry(name="swin", family="swin3d", model=_ConstReader(6.0), weight=0.15, label_smoothing=0.0)
    pred = PeelFirstAutoFocus3DPredictor(
        m7=_DummyM7(),  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[bb_k, bb_n, bb_r, bb_s],
        chiral_agree_mode="soft_kn",
        photometry_mode="chiral_nopf_b27_log60",
        use_witness_claims=False,
        rot_tta=1,
        focal_scout_offsets=(),
        device="cpu",
    )
    xf = torch.zeros((1, 1, 21, 16, 16))
    xr = torch.zeros((1, 1, 21, 16, 16))
    out = pred._score_oriented_stacks_native(xf, xr, torch.ones((1,)), run_af=False)
    assert abs(float(out["p_koine"][0].mean()) - 0.5) < 1e-4
    assert abs(float(out["p_nestor"][0].mean()) - 0.5) < 1e-4
    assert float(out["p_all"][0].mean()) > 0.60


def test_catmull_rom_raw_channel_clamped_to_200_over_255():
    """Catmull-Rom cubic resampling of raw_ct200 must clamp overshoot strictly inside [0, 200/255]."""
    captured: list[torch.Tensor] = []

    class _CaptureReader(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            captured.append(x.detach().clone())
            b, _, _, h, w = x.shape
            return torch.zeros((b, 1, h, w), device=x.device, dtype=torch.float32)

    bb_k = BackboneEntry(name="koine", family="koine", model=_ConstReader(0.0), weight=0.5, label_smoothing=0.0)
    bb_n = BackboneEntry(
        name="nestor2", family="nestor", model=_CaptureReader(), weight=0.5,
        label_smoothing=0.0, input_norm="dual_mad_raw200",
    )
    pred = PeelFirstAutoFocus3DPredictor(
        m7=_DummyM7(),  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[bb_k, bb_n],
        z_interp_mode="catmull_rom",
        read_depth_shift=0.5,
        rot_tta=1,
        focal_scout_offsets=(),
        device="cpu",
    )
    xf = torch.zeros((1, 1, 21, 8, 8))
    # Sharp step 0 -> 255 in raw CT creates Catmull-Rom ringing > 200/255 and < 0 without post-clamp!
    raw = torch.zeros((1, 1, 21, 8, 8))
    raw[:, :, 10:, :, :] = 255.0
    pred._score_oriented_stacks_native(xf, xf, torch.ones((1,)), run_af=False, raw_fwd_21=raw, raw_rev_21=raw)
    assert len(captured) == 1
    ch1 = captured[0][:, 1]
    assert float(ch1.min()) >= 0.0
    assert float(ch1.max()) <= (200.0 / 255.0) + 1e-6
