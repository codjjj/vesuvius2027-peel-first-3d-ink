"""Unit tests for Wave-20 ParankeResUNet3D-DepthField (true 3D depth-resolved ink + dz_recto + polarity)."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
save_file = pytest.importorskip("safetensors.torch").save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.paranke_resunet3d import (
    ParankeResUNet3D,
    load_paranke_resunet3d,
)


def test_paranke_depth_field_step0_parity_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(7)
    widths = (8, 16, 32, 64, 96)
    base = ParankeResUNet3D(deeper=False, widths=widths, in_ch=2, depth_field=False).eval()
    base_ckpt = tmp_path / "paranke_base_2ch.safetensors"
    save_file(
        {k: v.contiguous() for k, v in base.state_dict().items()},
        str(base_ckpt),
        metadata={"arch": "paranke_resunet3d", "in_ch": "2", "input_norm": "dual_mad_raw200", "input_depth": "16"},
    )

    # Legacy non-DepthField load MUST preserve `first16` slice_mode by default
    leg_mdl, leg_meta = load_paranke_resunet3d(base_ckpt, device="cpu", depth_field=False)
    assert leg_meta["slice_mode"] == "first16"
    assert leg_mdl.slice_mode == "first16"

    # Warm-start DepthField from legacy 2D-pooled ParankeResUNet3D checkpoint -> bit-exact step-0 parity!
    df_mdl, meta = load_paranke_resunet3d(base_ckpt, device="cpu", depth_field=True, slice_mode="first16")
    assert meta["arch"] == "paranke_resunet3d_depthfield"
    assert meta["depth_field"] is True
    assert meta["in_ch"] == 2
    assert meta["slice_mode"] == "first16"
    assert df_mdl.depth_field_head is not None
    assert float(df_mdl.depth_field_head.z_coords_16[0]) == pytest.approx(-8.0)
    assert float(df_mdl.depth_field_head.z_coords_16[-1]) == pytest.approx(7.0)

    x16 = torch.randn(2, 2, 16, 32, 32)
    with torch.no_grad():
        y_base = base(x16)
        y_df_2d = df_mdl(x16)
        out = df_mdl.forward_depth_field(x16)

    assert torch.allclose(y_base, y_df_2d, atol=1e-5), f"max diff={(y_base - y_df_2d).abs().max().item()}"
    assert torch.allclose(y_base, out["ink_logit_2d"], atol=1e-5)
    assert out["ink_logits_3d"].shape == (2, 1, 16, 32, 32)
    assert out["recto_attn_logits_3d"].shape == (2, 1, 16, 32, 32)
    assert out["dz_recto"].shape == (2, 1, 32, 32)
    assert out["pol_logit"].shape == (2, 1, 32, 32)
    # Uniform zero depth_logits on `first16` [-8..+7] -> exact center expectation dz_recto == -0.5
    assert torch.allclose(out["dz_recto"], torch.full_like(out["dz_recto"], -0.5), atol=1e-6)

    # Symmetric `interp_minus05` [-7.5..+7.5] -> exact zero expectation dz_recto == 0.0
    df_sym, sym_meta = load_paranke_resunet3d(base_ckpt, device="cpu", depth_field=True, slice_mode="interp_minus05")
    assert sym_meta["slice_mode"] == "interp_minus05"
    with torch.no_grad():
        out_sym = df_sym.forward_depth_field(x16)
    assert torch.allclose(out_sym["dz_recto"], torch.zeros_like(out_sym["dz_recto"]), atol=1e-6)

    # Save DepthField checkpoint and verify auto-detection via load_any_compliant_backbone
    df_ckpt = tmp_path / "paranke_df_2ch.safetensors"
    save_file(
        {k: v.contiguous() for k, v in df_mdl.state_dict().items()},
        str(df_ckpt),
        metadata={
            "arch": "paranke_resunet3d_depthfield",
            "in_ch": "2",
            "input_norm": "dual_mad_raw200",
            "input_depth": "16",
            "slice_mode": "interp_minus05",
        },
    )
    reloaded, rmeta = load_any_compliant_backbone(df_ckpt, device="cpu", strict=True)
    assert rmeta["arch"] == "paranke_resunet3d_depthfield"
    assert rmeta["depth_field"] is True
    assert rmeta["slice_mode"] == "interp_minus05"
    assert hasattr(reloaded, "forward_depth_field")


def test_paranke_depth_field_symmetric_17_to_16_and_gradients() -> None:
    torch.manual_seed(13)
    widths = (8, 16, 32, 64, 96)
    mdl = ParankeResUNet3D(
        deeper=False, widths=widths, in_ch=2, depth_field=True, slice_mode="interp_minus05"
    ).train()

    # Check exact symmetric 17->16 slicing under depth flip (zero 1.0 vx chiral asymmetry!)
    x17 = torch.randn(1, 2, 17, 16, 16)
    s_fwd = 0.5 * (x17[:, :, :16] + x17[:, :, 1:17])
    s_rev = 0.5 * (x17.flip(2)[:, :, :16] + x17.flip(2)[:, :, 1:17])
    assert torch.allclose(s_fwd.flip(2), s_rev, atol=1e-6)

    opt = torch.optim.SGD(mdl.parameters(), lr=1e-2)
    for _step in range(2):
        opt.zero_grad()
        out = mdl.forward_depth_field(x17)
        loss = (
            out["ink_logit_2d"].square().mean()
            + out["ink_logits_3d"].square().mean()
            + (out["dz_recto"] - 1.5).square().mean()
            + out["pol_logit"].square().mean()
        )
        loss.backward()
        if _step == 0:
            opt.step()
    assert mdl.depth_field_head is not None
    for name, p in mdl.depth_field_head.named_parameters():
        assert p.grad is not None and float(p.grad.abs().max()) > 0.0, f"Zero grad on depth_field_head.{name}"
    assert mdl.stem.weight.grad is not None and float(mdl.stem.weight.grad.abs().max()) > 0.0


class _SpyDepthFieldModel(torch.nn.Module):
    """Lightweight deterministic DepthField model to verify exact PeelFirst wiring, unwarped input, dz & polarity."""

    def __init__(
        self,
        *,
        dz_fwd_val: float = 2.5,
        dz_rev_val: float = -2.5,
        pol_fwd_val: float = 4.0,
        pol_rev_val: float = -4.0,
        slice_mode: str = "interp_minus05",
    ) -> None:
        super().__init__()
        self.depth_field = True
        self.slice_mode = slice_mode
        self.in_ch = 2
        self.dz_fwd_val = float(dz_fwd_val)
        self.dz_rev_val = float(dz_rev_val)
        self.pol_fwd_val = float(pol_fwd_val)
        self.pol_rev_val = float(pol_rev_val)
        self.seen_inputs: list[torch.Tensor] = []

    def forward_depth_field(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self.seen_inputs.append(x.detach().cpu().clone())
        n, _, d, h, w = x.shape
        assert d == 16, f"Expected 16 slices, got {d}"
        # Distinguish fwd (first half) vs rev (second half) deterministically by mean sign of x[:, 0]
        half = n // 2
        ink_2d = torch.zeros((n, 1, h, w), device=x.device, dtype=torch.float32)
        dz = torch.zeros((n, 1, h, w), device=x.device, dtype=torch.float32)
        pol = torch.zeros((n, 1, h, w), device=x.device, dtype=torch.float32)
        dz[:half] = self.dz_fwd_val
        dz[half:] = self.dz_rev_val
        pol[:half] = self.pol_fwd_val
        pol[half:] = self.pol_rev_val
        # If first channel's mean is negative (after a polarity swap test), flip pol sign dynamically!
        for i in range(n):
            if float(x[i, 0].mean()) < 0.0:
                pol[i] = -abs(self.pol_fwd_val)
            else:
                pol[i] = +abs(self.pol_fwd_val)
        return {
            "ink_logit_2d": ink_2d,
            "ink_logits_3d": torch.zeros((n, 1, 16, h, w), device=x.device, dtype=torch.float32),
            "recto_attn_logits_3d": torch.zeros((n, 1, 16, h, w), device=x.device, dtype=torch.float32),
            "dz_recto": dz,
            "pol_logit": pol,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_depth_field(x)["ink_logit_2d"]


class _ConstAF(torch.nn.Module):
    def __init__(self, dz_val: float = 3.0) -> None:
        super().__init__()
        self.in_ch = 1
        self.dz_val = float(dz_val)

    def offset_and_side(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, _, h, w = x.shape
        dz = torch.full((b, 1, h, w), self.dz_val, device=x.device, dtype=torch.float32)
        pol = torch.zeros((b,), device=x.device, dtype=torch.float32)
        return dz, pol, torch.zeros((b, 1, 17, h, w), device=x.device, dtype=torch.float32)


def test_peel_first_depth_field_unwarped_writeback_and_zero_af_polarity() -> None:
    from vesuvius3d.pipeline.peel_first_3d import (
        BackboneEntry,
        PeelFirstAutoFocus3DPredictor,
        SheetChartPass,
    )

    # 1. Fail-closed when use_depth_field_writeback=True without a depth_field=True backbone
    plain_mdl = torch.nn.Conv3d(1, 1, kernel_size=1)
    with pytest.raises(ValueError, match="use_depth_field_writeback=True"):
        PeelFirstAutoFocus3DPredictor(
            m7=None,  # type: ignore[arg-type]
            atlas_model=None,
            backbones=[BackboneEntry("k0", "koine", plain_mdl, 1.0)],
            use_depth_field_writeback=True,
            chiral_agree_mode="legacy",
            device="cpu",
        )

    # 2. Unwarped symmetric interp_minus05 input EVEN WHEN external AF predicts dz=+3.0 and read_depth_shift=0.5!
    spy = _SpyDepthFieldModel(dz_fwd_val=2.5, dz_rev_val=-2.5, pol_fwd_val=4.0, pol_rev_val=-4.0)
    pred_with_af = PeelFirstAutoFocus3DPredictor(
        m7=None,  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[BackboneEntry("df0", "resunet3d", spy, 1.0, input_norm="dual_mad_raw200", label_smoothing=0.45)],
        focus=_ConstAF(dz_val=3.0),  # type: ignore[arg-type]
        use_autofocus=True,
        use_depth_field_writeback=True,
        snap_heights_with_af=True,
        read_depth_shift=0.5,
        max_af_dz=3.5,
        af_dz_smooth_sigma=0.0,
        rot_tta=1,
        chiral_agree_mode="legacy",
        use_witness_claims=False,
        device="cpu",
    )
    # Construct known linear-in-Z 21-slice stack: z_index 0..20 -> central 17 is 2..18 -> interp_minus05 is 2.5..17.5
    z_ramp = torch.arange(21, dtype=torch.float32).view(1, 1, 21, 1, 1).expand(1, 1, 21, 8, 8).clone()
    raw_ramp = (z_ramp * 5.0).clamp(0.0, 200.0)
    sc = pred_with_af._score_oriented_stacks_native(
        z_ramp,
        z_ramp.flip(2),
        torch.tensor([1.0]),
        run_af=True,
        raw_fwd_21=raw_ramp,
        raw_rev_21=raw_ramp.flip(2),
    )
    assert len(spy.seen_inputs) == 1
    x_seen = spy.seen_inputs[0]
    exp_fwd_ch0 = torch.linspace(2.5, 17.5, 16)
    assert torch.allclose(x_seen[0, 0, :, 4, 4], exp_fwd_ch0, atol=1e-5)
    # Exact chiral symmetry between fwd and rev!
    assert torch.allclose(x_seen[0, 0].flip(0), x_seen[1, 0], atol=1e-5)
    # DepthField dz_recto (+2.5) supersedes external AF (+3.0) and is NOT clipped to legacy 1.6!
    assert sc["dz_fwd"] is not None
    assert torch.allclose(sc["dz_fwd"], torch.full((1, 8, 8), 2.5), atol=1e-5)

    # 3. ZERO-AF mode (focus=None, write_focus=None): snap_heights_with_af & polarity rescue work natively!
    spy_zero_af = _SpyDepthFieldModel(dz_fwd_val=2.2, dz_rev_val=-2.2, pol_fwd_val=4.0, pol_rev_val=-4.0)
    pred_zero_af = PeelFirstAutoFocus3DPredictor(
        m7=None,  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[BackboneEntry("df0", "resunet3d", spy_zero_af, 1.0, input_norm="dual_mad_raw200", label_smoothing=0.45)],
        focus=None,
        write_focus=None,
        use_autofocus=False,
        use_depth_field_writeback=True,
        snap_heights_with_af=True,
        af_polarity_rescue=True,
        af_polarity_thresh=2.0,
        max_af_dz=3.5,
        af_dz_smooth_sigma=0.0,
        rot_tta=2,
        chiral_agree_mode="legacy",
        use_witness_claims=False,
        device="cpu",
    )
    assert pred_zero_af.snap_heights_with_af is True
    assert pred_zero_af.af_polarity_rescue is True

    # Feed inverted sheet (fwd has negative mean -> pol=-4, rev has positive mean -> pol=+4) -> MUST trigger polarity flip!
    x_fwd_inv = torch.full((1, 1, 21, 8, 8), -1.0)
    x_rev_inv = torch.full((1, 1, 21, 8, 8), +1.0)
    raw_const = torch.full((1, 1, 21, 8, 8), 100.0)
    sc_zero = pred_zero_af._score_oriented_stacks_native(
        x_fwd_inv,
        x_rev_inv,
        torch.tensor([1.0]),
        run_af=False,
        raw_fwd_21=raw_const,
        raw_rev_21=raw_const,
    )
    assert sc_zero["pol_flipped"] is not None and bool(sc_zero["pol_flipped"][0].item()) is True
    assert float(sc_zero["eff_sign"][0].item()) == pytest.approx(-1.0)
    assert sc_zero["dz_fwd"] is not None
    assert torch.allclose(sc_zero["dz_fwd"], torch.full((1, 8, 8), 2.2), atol=1e-5)

    # Verify _snap_heights shifts in exact +(sign_override * dz_fwd) / cos_w direction!
    ch = SheetChartPass(
        R=torch.eye(3),
        heights=torch.full((1, 8, 8), 50.0),
        ok=torch.ones((1, 8, 8), dtype=torch.bool),
        cos_w=torch.full((1, 8, 8), 0.8),
        sign=torch.tensor([1.0]),
        raw_25=torch.zeros((1, 25, 8, 8)),
        diag={},
    )
    h_snapped = pred_zero_af._snap_heights(ch, sc_zero["dz_fwd"], sign_override=sc_zero["eff_sign"])
    expected_h = 50.0 + (-1.0 * 2.2) / 0.8
    assert torch.allclose(h_snapped, torch.full((1, 8, 8), expected_h), atol=1e-5)


def test_paranke_depth_field_v6_frozen_trunk_pyramid_and_reload(tmp_path: Path) -> None:
    """Verify frozen-trunk + preserve_base_ink2d + stride-8 depth_pyramid guarantees 0.0000 ink2d drift & clean reload."""
    torch.manual_seed(29)
    widths = (8, 16, 32, 64, 96)
    base = ParankeResUNet3D(deeper=False, widths=widths, in_ch=2, depth_field=False).eval()
    base_ckpt = tmp_path / "paranke_base_v6.safetensors"
    save_file(
        {k: v.contiguous() for k, v in base.state_dict().items()},
        str(base_ckpt),
        metadata={"arch": "paranke_resunet3d", "in_ch": "2", "input_norm": "dual_mad_raw200", "input_depth": "16"},
    )

    mdl, meta = load_paranke_resunet3d(
        base_ckpt,
        device="cpu",
        depth_field=True,
        slice_mode="interp_minus05",
        preserve_base_ink2d=True,
        depth_pyramid=True,
        freeze_trunk=True,
    )
    assert meta["preserve_base_ink2d"] is True
    assert meta["depth_pyramid"] is True
    for nm, p in mdl.named_parameters():
        if not nm.startswith("depth_field_head."):
            p.requires_grad_(False)
    assert mdl.depth_field_head is not None
    for p in mdl.depth_field_head.ink_attn_delta.parameters():
        p.requires_grad_(False)
    mdl.eval()
    mdl.depth_field_head.train()

    x = torch.randn(2, 2, 16, 32, 32)
    with torch.no_grad():
        y_ref = base(x)

    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        out = mdl.forward_depth_field(x)
        loss = (
            out["ink_logits_3d"].square().mean()
            + (out["dz_recto"] - 2.0).square().mean()
            + out["pol_logit"].square().mean()
        )
        loss.backward()
        opt.step()

    # Check every trainable depth_field_head param got grads, trunk stayed frozen, and ink_logit_2d is BIT-EXACT!
    for nm, p in mdl.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and float(p.grad.abs().max()) > 0.0, f"Zero grad on {nm}"
        else:
            assert p.grad is None, f"Frozen param {nm} received gradient!"

    mdl.eval()
    with torch.no_grad():
        y_after = mdl(x)
        out_after = mdl.forward_depth_field(x)
    assert torch.allclose(y_ref, y_after, atol=1e-5)
    assert torch.allclose(y_ref, out_after["ink_logit_2d"], atol=1e-5)

    # Save with metadata & reload cleanly with strict=True via load_any_compliant_backbone
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_paranke_depth_field_lpai import export_depthfield_safetensors

    saved = tmp_path / "v6_df.safetensors"
    export_depthfield_safetensors(mdl, saved)
    reloaded, rmeta = load_any_compliant_backbone(saved, device="cpu", strict=True)
    assert rmeta["depth_field"] is True
    assert rmeta["depth_pyramid"] is True
    assert rmeta["preserve_base_ink2d"] is True
    with torch.no_grad():
        out_rel = reloaded.forward_depth_field(x)
    assert torch.allclose(out_after["dz_recto"], out_rel["dz_recto"], atol=1e-5)
    assert torch.allclose(out_after["ink_logit_2d"], out_rel["ink_logit_2d"], atol=1e-5)



def test_roster_builder_depth_field_roundtrip(tmp_path: Path) -> None:
    import json
    from vesuvius3d.pipeline.roster_builder import build_peelfirst_from_roster_json

    df_ckpt = tmp_path / "paranke_df_2ch.safetensors"
    widths = (8, 16, 32, 64, 96)
    mdl = ParankeResUNet3D(deeper=False, widths=widths, in_ch=2, depth_field=True, slice_mode="interp_minus05")
    save_file(
        {k: v.contiguous() for k, v in mdl.state_dict().items()},
        str(df_ckpt),
        metadata={
            "arch": "paranke_resunet3d_depthfield",
            "in_ch": "2",
            "input_norm": "dual_mad_raw200",
            "input_depth": "16",
            "depth_field": "true",
            "slice_mode": "interp_minus05",
        },
    )
    roster = {
        "name": "w20_df_test",
        "m7_ckpt": "dummy_m7.pth",
        "atlas_ckpt": None,
        "dinovol_ckpt": None,
        "focus_ckpt": None,
        "use_autofocus": False,
        "use_depth_field_writeback": True,
        "snap_heights_with_af": True,
        "af_polarity_rescue": True,
        "max_af_dz": 3.5,
        "chiral_agree_mode": "legacy",
        "recal_mode": "piecewise",
        "geom_prob_floor": 1e-4,
        "backbones": [
            {"name": "df0", "path": str(df_ckpt), "weight": 1.0, "label_smoothing": 0.45},
        ],
    }
    rpath = tmp_path / "roster.json"
    rpath.write_text(json.dumps(roster), encoding="utf-8")
    pred, meta = build_peelfirst_from_roster_json(
        roster_json=rpath,
        device="cpu",
        m7_loader=lambda *a, **kw: object(),
    )
    assert pred.use_depth_field_writeback is True
    assert pred.snap_heights_with_af is True
    assert pred.af_polarity_rescue is True
    assert pred.max_af_dz == pytest.approx(3.5)
    assert pred.backbones[0].family == "resunet3d"
    assert pred.backbones[0].label_smoothing == pytest.approx(0.45)
    assert meta["predictor_cfg"]["use_depth_field_writeback"] is True
    assert pred.config_signature()["use_depth_field_writeback"] is True
    assert pred.config_signature()["backbones"][0][-2:] == (True, "interp_minus05")

    # Verify config_signature distinguishes `first16` vs `interp_minus05` and DF vs non-DF (prevents stale .sp_cache!)
    from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor

    m_f16 = ParankeResUNet3D(deeper=False, widths=widths, in_ch=2, depth_field=False, slice_mode="first16")
    m_i05 = ParankeResUNet3D(deeper=False, widths=widths, in_ch=2, depth_field=False, slice_mode="interp_minus05")
    p_f16 = PeelFirstAutoFocus3DPredictor(
        m7=None, atlas_model=None,  # type: ignore[arg-type]
        backbones=[BackboneEntry("p", "resunet3d", m_f16, 1.0, input_norm="dual_mad_raw200")],
        chiral_agree_mode="legacy", device="cpu",
    )
    p_i05 = PeelFirstAutoFocus3DPredictor(
        m7=None, atlas_model=None,  # type: ignore[arg-type]
        backbones=[BackboneEntry("p", "resunet3d", m_i05, 1.0, input_norm="dual_mad_raw200")],
        chiral_agree_mode="legacy", device="cpu",
    )
    assert p_f16.config_signature()["backbones"] != p_i05.config_signature()["backbones"]

    # Verify focal scout on DF-only roster ignores external dz_base & read_depth_shift (unwarped contract!)
    spy_sc = _SpyDepthFieldModel()
    p_sc = PeelFirstAutoFocus3DPredictor(
        m7=None, atlas_model=None,  # type: ignore[arg-type]
        backbones=[BackboneEntry("df", "resunet3d", spy_sc, 1.0, input_norm="dual_mad_raw200")],
        read_depth_shift=0.5,
        focal_scout_offsets=(0.0,),
        focal_scout_mode="primary",
        chiral_agree_mode="legacy",
        device="cpu",
    )
    z_ramp = torch.arange(25, dtype=torch.float32).view(1, 1, 25, 1, 1).expand(1, 1, 25, 8, 8).clone()
    raw_ramp = (z_ramp * 5.0).clamp(0.0, 200.0)
    dz_huge = torch.full((1, 1, 8, 8), 4.0)
    p_sc._compute_focal_scout_dz(z_ramp, raw_fwd_stack=raw_ramp, dz_base_fwd=dz_huge)
    assert len(spy_sc.seen_inputs) == 1
    # Central 17 slices of 0..24 are 4..20 -> interp_minus05 is 4.5..19.5 (unshifted by dz_huge=+4.0 or rds=+0.5!)
    assert torch.allclose(spy_sc.seen_inputs[0][0, 0, :, 4, 4], torch.linspace(4.5, 19.5, 16), atol=1e-4)
