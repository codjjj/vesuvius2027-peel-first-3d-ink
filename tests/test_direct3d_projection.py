"""Unit tests for Wave-21 Direct-3D On-Sheet Ink Field (projection, PeelFirst wiring, Boltzmann MIL, & trainer)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vesuvius3d.geometry.sheet_peel import (
    SheetChartPass,
    _nearest_sheet_query_3d,
    project_charts_to_core_192,
    slab_profile_kernel,
)
from vesuvius3d.pipeline.peel_first_3d import (
    BackboneEntry,
    PeelFirstAutoFocus3DPredictor,
)
from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.paranke_resunet3d import (
    ParankeResUNet3D,
    load_paranke_resunet3d,
)
import train_paranke_direct3d_lpai as t_d3d


def test_nearest_sheet_query_3d_exact_sign_tilt_and_modes() -> None:
    """Verify exact d_signed = sign * (w - h) * cos_w for sign=+1/-1, tilted cos_w=0.6, direct3d & profile_mod."""
    R = torch.eye(3, dtype=torch.float32)  # u=X, v=Y, w=Z
    w_sz = 33
    heights = torch.zeros((1, w_sz, w_sz), dtype=torch.float32)
    ok = torch.ones((1, w_sz, w_sz), dtype=torch.bool)
    cos_w = torch.full((1, w_sz, w_sz), 0.6, dtype=torch.float32)

    # Sharp 3D Gaussian peak at d_signed = +3.5 vx (exact slice 11 of [-7.5..+7.5]) + small background floor 0.02
    z_grid = torch.linspace(-7.5, 7.5, 16, dtype=torch.float32)
    prof_1d = 0.02 + 0.88 * torch.exp(-0.5 * ((z_grid - 3.5) / 0.65).square())
    ink_3d = prof_1d.view(1, 16, 1, 1).expand(1, 16, w_sz, w_sz).contiguous()
    ink_2d = torch.full((1, w_sz, w_sz), 0.75, dtype=torch.float32)

    # Probe points along Z (u=0, v=0, w in [-12..+12])
    w_probe = torch.linspace(-12.0, 12.0, 241, dtype=torch.float32)
    xyz = torch.stack((torch.zeros_like(w_probe), torch.zeros_like(w_probe), w_probe), dim=-1)

    for sign_val in (+1.0, -1.0):
        sign = torch.tensor([sign_val], dtype=torch.float32)
        expected_w = sign_val * 3.5 / 0.6  # d_signed = sign * w * 0.6 == +3.5 -> w = sign * 5.8333

        _, val_d3d = _nearest_sheet_query_3d(
            R, heights, ok, cos_w, sign, ink_3d, xyz, mode="direct3d"
        )
        peak_w_d3d = float(w_probe[int(val_d3d.argmax().item())].item())
        assert abs(peak_w_d3d - expected_w) < 0.15, f"sign={sign_val}: got peak at {peak_w_d3d}, expected {expected_w}"
        # Perpendicular FWHM must match prof_1d (zero 1/cos_w widening!)
        above_half = val_d3d >= 0.5 * float(val_d3d.max().item())
        fwhm_w = float((w_probe[above_half][-1] - w_probe[above_half][0]).item())
        fwhm_perp = fwhm_w * 0.6
        assert 1.2 <= fwhm_perp <= 2.2, f"Unexpected perpendicular FWHM={fwhm_perp:.3f} vx"

        _, val_pm = _nearest_sheet_query_3d(
            R, heights, ok, cos_w, sign, ink_3d, xyz, ink_2d=ink_2d, mode="profile_mod"
        )
        peak_w_pm = float(w_probe[int(val_pm.argmax().item())].item())
        assert abs(peak_w_pm - expected_w) < 0.15
        # Peak value equals ink_2d (0.75), while off-recto background (at d_signed = -4.0) is EXACT 0.0!
        assert float(val_pm.max().item()) == pytest.approx(0.75, abs=0.04)
        idx_opp = int((w_probe - (-expected_w)).abs().argmin().item())
        assert float(val_pm[idx_opp].item()) < 1e-4

    # Uniform weak 0.06 noise across ALL 16 slices -> prom_3d == 0 -> conf_3d == 0 -> falls back to razor-sharp k_std!
    ink_3d_unif = torch.full((1, 16, w_sz, w_sz), 0.06, dtype=torch.float32)
    dist_u, val_u = _nearest_sheet_query_3d(
        R, heights, ok, torch.ones_like(cos_w), torch.tensor([1.0]), ink_3d_unif, xyz, ink_2d=ink_2d, mode="profile_mod"
    )
    k_ref = 0.75 * slab_profile_kernel(dist_u, flat_vx=0.50, zero_vx=2.10)
    assert torch.allclose(val_u, k_ref, atol=1e-5), "Uniform 3D noise must fall back to razor-sharp slab_profile_kernel!"

    # All-zero blank volume -> zero NaNs, clean fallback
    ink_3d_zero = torch.zeros_like(ink_3d)
    _, val_z = _nearest_sheet_query_3d(
        R, heights, ok, torch.ones_like(cos_w), torch.tensor([1.0]), ink_3d_zero, xyz, ink_2d=torch.zeros_like(ink_2d), mode="profile_mod"
    )
    assert torch.isfinite(val_z).all() and float(val_z.abs().max().item()) == 0.0

    # Asymmetric first16 z_bounds=(-8.0, 7.0) smooth edge taper at BOTH ends
    ink_3d_ones = torch.ones((1, 16, w_sz, w_sz), dtype=torch.float32)
    _, val_f16 = _nearest_sheet_query_3d(
        R, heights, ok, torch.ones_like(cos_w), torch.tensor([1.0]), ink_3d_ones, xyz, mode="direct3d", z_lo=-8.0, z_hi=7.0
    )
    assert float(val_f16[int((w_probe - (-8.0)).abs().argmin())]) == pytest.approx(0.0, abs=1e-4)
    assert float(val_f16[int((w_probe - 7.0).abs().argmin())]) == pytest.approx(0.0, abs=1e-4)
    assert float(val_f16[int((w_probe - (-0.5)).abs().argmin())]) == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ValueError, match="Invalid depth bounds"):
        _nearest_sheet_query_3d(
            R, heights, ok, torch.ones_like(cos_w), torch.tensor([1.0]), ink_3d_ones, xyz, mode="direct3d", z_lo=5.0, z_hi=5.0
        )


def test_project_charts_to_core_192_direct3d_end_to_end() -> None:
    R = torch.eye(3, dtype=torch.float32)
    w_sz = 224
    heights = torch.zeros((1, w_sz, w_sz), dtype=torch.float32)
    ok = torch.ones((1, w_sz, w_sz), dtype=torch.bool)
    cos_w = torch.ones((1, w_sz, w_sz), dtype=torch.float32)
    sign = torch.tensor([-1.0], dtype=torch.float32)
    z_grid = torch.linspace(-7.5, 7.5, 16, dtype=torch.float32)
    prof_1d = torch.exp(-0.5 * ((z_grid - 3.5) / 0.6).square())
    ink_3d = prof_1d.view(1, 16, 1, 1).expand(1, 16, w_sz, w_sz).contiguous()
    ink_2d = torch.full((1, w_sz, w_sz), 0.80, dtype=torch.float32)

    core = project_charts_to_core_192(
        R, heights, ok, cos_w, ink_2d, main_ink_3d=ink_3d, main_sign=sign, direct3d_mode="profile_mod"
    )
    assert core.shape == (192, 192, 192)
    assert torch.isfinite(core).all()
    # Center of core (lin = arange(192) - 95.5); sign=-1, d_signed=+3.5 -> w = -3.5 -> z_idx = 95.5 - 3.5 = 92
    z_col = core[:, 96, 96]
    z_peak = int(z_col.argmax().item())
    assert z_peak in (91, 92, 93), f"Expected peak near z=92 (w=-3.5), got {z_peak}"
    assert float(z_col[z_peak].item()) == pytest.approx(0.80, abs=0.06)
    assert float(z_col[99].item()) < 0.02  # opposite side w=+3.5 must be ~0!


class _SpyDirect3DModel(torch.nn.Module):
    def __init__(self, slice_mode: str = "interp_minus05") -> None:
        super().__init__()
        self.depth_field = True
        self.slice_mode = slice_mode
        self.in_ch = 2

    def forward_depth_field(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        n, _, d, h, w = x.shape
        assert d == 16
        z_prof = torch.full((1, 1, 16, 1, 1), -2.5, device=x.device, dtype=torch.float32)
        z_prof[0, 0, 11, 0, 0] = 0.0
        # Carry pixel-wise signal from ch0 so rot_tta=2 un-rotation & sign<0 un-flip are verified cleanly!
        ink_3d = z_prof.expand(n, 1, 16, h, w) + x[:, 0:1].float()
        ink_2d = t_d3d.boltzmann_mil_pool_3d(ink_3d, tau=0.50)
        return {
            "ink_logit_2d": ink_2d,
            "ink_logits_3d": ink_3d,
            "recto_attn_logits_3d": torch.zeros_like(ink_3d),
            "dz_recto": torch.full((n, 1, h, w), 3.0, device=x.device, dtype=torch.float32),
            "pol_logit": torch.zeros((n, 1, h, w), device=x.device, dtype=torch.float32),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_depth_field(x)["ink_logit_2d"]


def test_peel_first_direct3d_wiring_rot_unflip_and_config_sig() -> None:
    plain = torch.nn.Conv3d(1, 1, 1)
    with pytest.raises(ValueError, match="direct3d_mode"):
        PeelFirstAutoFocus3DPredictor(
            m7=None,  # type: ignore[arg-type]
            atlas_model=None,
            backbones=[BackboneEntry("k0", "koine", plain, 1.0)],
            direct3d_mode="profile_mod",
            chiral_agree_mode="legacy",
            device="cpu",
        )

    spy_a = _SpyDirect3DModel(slice_mode="interp_minus05")
    spy_b = _SpyDirect3DModel(slice_mode="first16")
    with pytest.raises(ValueError, match="share one slice_mode"):
        PeelFirstAutoFocus3DPredictor(
            m7=None,  # type: ignore[arg-type]
            atlas_model=None,
            backbones=[
                BackboneEntry("d0", "resunet3d", spy_a, 0.5, input_norm="dual_mad_raw200"),
                BackboneEntry("d1", "resunet3d", spy_b, 0.5, input_norm="dual_mad_raw200"),
            ],
            direct3d_mode="direct3d",
            chiral_agree_mode="legacy",
            device="cpu",
        )

    with pytest.raises(ValueError, match="depth_offset == 0.0"):
        PeelFirstAutoFocus3DPredictor(
            m7=None,  # type: ignore[arg-type]
            atlas_model=None,
            backbones=[
                BackboneEntry("d0", "resunet3d", spy_a, 1.0, input_norm="dual_mad_raw200", depth_offset=0.5),
            ],
            direct3d_mode="direct3d",
            chiral_agree_mode="legacy",
            device="cpu",
        )

    pred_off = PeelFirstAutoFocus3DPredictor(
        m7=None,  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[BackboneEntry("d0", "resunet3d", spy_a, 1.0, input_norm="dual_mad_raw200", label_smoothing=0.45)],
        direct3d_mode="off",
        chiral_agree_mode="legacy",
        use_witness_claims=False,
        device="cpu",
    )
    pred_pm = PeelFirstAutoFocus3DPredictor(
        m7=None,  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[BackboneEntry("d0", "resunet3d", spy_a, 1.0, input_norm="dual_mad_raw200", label_smoothing=0.45)],
        direct3d_mode="profile_mod",
        rot_tta=2,
        chiral_agree_mode="legacy",
        use_witness_claims=False,
        device="cpu",
    )
    assert "direct3d_mode" not in pred_off.config_signature()
    assert pred_pm.config_signature()["direct3d_mode"] == "profile_mod"
    assert pred_pm._direct3d_z_bounds == (-7.5, 7.5)

    # Verify spatial orientation & un-flip for sign=-1.0 under rot_tta=2!
    # Put bright stripe strictly on RIGHT half of chart (cols 4..7); because sign=-1 flips input before scoring,
    # oriented stack has stripe on LEFT half (cols 0..3), and un-flip MUST restore it back to RIGHT half (cols 4..7)!
    x_chart = torch.full((1, 1, 21, 8, 8), -0.5, dtype=torch.float32)
    x_chart[:, :, :, :, 4:] = 1.5
    raw_chart = torch.full((1, 1, 21, 8, 8), 100.0, dtype=torch.float32)
    sign_neg = torch.tensor([-1.0], dtype=torch.float32)
    # Emulate _prepare_oriented_stacks horizontal mirror for sign < 0:
    sc = pred_pm._score_oriented_stacks_native(
        x_chart.flip(-1),
        x_chart.flip(2).flip(-1),
        sign_neg,
        run_af=False,
        raw_fwd_21=raw_chart.flip(-1),
        raw_rev_21=raw_chart.flip(2).flip(-1),
    )
    p3 = sc["p_ink_3d"]
    assert p3 is not None and p3.shape == (1, 16, 8, 8)
    # Peak slice index 11 must have strictly higher probability on RIGHT half (cols 4..7) than LEFT half (cols 0..3)!
    assert float(p3[0, 11, :, 4:].mean()) > float(p3[0, 11, :, :4].mean()) + 0.50
    # Off-peak slice index 2 must be ~0!
    assert float(p3[0, 2].mean()) < 0.05

    # Verify roster_builder parses direct3d_mode cleanly from roster JSON
    from vesuvius3d.pipeline.roster_builder import parse_roster_spec

    spec = parse_roster_spec(
        roster_json={
            "name": "d3d_test",
            "direct3d_mode": "profile_mod",
            "backbones": [{"name": "d0", "path": "ka_v4.safetensors", "weight": 1.0}],
        }
    )
    assert spec["predictor_cfg"]["direct3d_mode"] == "profile_mod"


def test_boltzmann_mil_properties_metadata_roundtrip_and_ddp_grads(tmp_path: Path) -> None:
    # 1. Exact zero bias on uniform background: f(c, ..., c) == c
    for c_val in (-2.5, -1.2, 0.0, 1.5):
        u = torch.full((2, 1, 16, 8, 8), c_val)
        assert torch.allclose(t_d3d.boltzmann_mil_pool_3d(u, tau=0.50), torch.full((2, 1, 8, 8), c_val), atol=1e-6)

    # 2. Zero dilution from 15/16 negative planes: 1 plane at +2.0, 15 planes at -2.0 -> MIL > +1.95!
    sp = torch.full((1, 1, 16, 4, 4), -2.0)
    sp[0, 0, 9] = 2.0
    out_mil = t_d3d.boltzmann_mil_pool_3d(sp, tau=0.50)
    assert float(out_mil.mean().item()) > 1.95

    # 3. Roundtrip safetensors metadata persistence for mil_pool_tau + DDP unused-param safety!
    pytest.importorskip("safetensors.torch")
    torch.manual_seed(17)
    widths = (8, 16, 32, 64, 96)
    mdl = ParankeResUNet3D(
        deeper=False, widths=widths, in_ch=2, depth_field=True, slice_mode="interp_minus05", mil_pool_tau=0.50
    )
    ckpt = tmp_path / "best_direct3d.safetensors"
    t_d3d.export_direct3d_safetensors(mdl, ckpt, label_smoothing=0.45)

    reloaded, meta = load_paranke_resunet3d(ckpt, device="cpu", strict=True)
    assert meta["mil_pool_tau"] == pytest.approx(0.50)
    assert meta["label_smoothing"] == pytest.approx(0.45)
    assert reloaded.mil_pool_tau == pytest.approx(0.50)
    assert reloaded.depth_field_head is not None and reloaded.depth_field_head.mil_pool_tau == pytest.approx(0.50)

    reloaded2, meta2 = load_any_compliant_backbone(ckpt, device="cpu", strict=True)
    assert meta2["mil_pool_tau"] == pytest.approx(0.50)
    assert meta2["label_smoothing"] == pytest.approx(0.45)
    assert float(getattr(reloaded2, "mil_pool_tau", 0.0)) == pytest.approx(0.50)

    # Verify DDP safety: freeze unused legacy heads exactly as in train_paranke_direct3d and assert 100% grad coverage!
    mdl.depth_logits.requires_grad_(False)
    assert mdl.depth_field_head is not None
    for mod_u in (
        mdl.depth_field_head.ink_attn_delta,
        mdl.depth_field_head.depth_attn_head,
        mdl.depth_field_head.pol_head,
    ):
        for p in mod_u.parameters():
            p.requires_grad_(False)

    x = torch.randn(2, 2, 16, 32, 32)
    out = mdl.forward_depth_field(x)
    losses = t_d3d.compute_direct3d_losses(
        out,
        y_ink=torch.tensor([1.0, 0.0]).view(2, 1, 1).expand(2, 32, 32),
        valid_2d=torch.ones(2, 32, 32, dtype=torch.bool),
        valid_depth_2d=torch.ones(2, 32, 32, dtype=torch.bool),
        has_face_offset=torch.tensor([True, False]),
        dz_target=torch.zeros(2, 32, 32),
        dz_valid=torch.ones(2, 32, 32, dtype=torch.bool),
        is_packed=torch.zeros(2, 32, 32, dtype=torch.bool),
        is_blank=torch.tensor([False, True]),
        is_reversed=torch.tensor([False, False]),
        scale_s=torch.ones(2),
        d_jitter=torch.zeros(2),
        is_crack=torch.tensor([False, False]),
    )
    losses["total"].backward()
    missing = [nm for nm, p in mdl.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"DDP find_unused_parameters=False violation! Params missing grad: {missing}"


def test_scale_resample_depth_shift_and_direct3d_losses_and_dataset(tmp_path: Path) -> None:
    # 1. Exact resample_depth_scaled_safe physical coordinate proof: z_out = (fo - shift) * scale_s
    k_in = 31
    center = 15.0
    fo = 2.0
    z_in = torch.arange(k_in, dtype=torch.float32)
    vol = torch.exp(-0.5 * ((z_in - (center + fo)) / 0.6).square()).view(k_in, 1, 1).expand(k_in, 8, 8)
    z_out = torch.linspace(-7.5, 7.5, 16)
    for shift_v, sc_v in ((1.0, 0.90), (-1.5, 1.10)):
        out16 = t_d3d.resample_depth_scaled_safe(vol, shift_v, 16, scale_s=sc_v)
        prof = out16[:, 4, 4]
        z_pred = float((prof / prof.sum() * z_out).sum().item())
        z_exp = (fo - shift_v) * sc_v
        assert abs(z_pred - z_exp) < 0.08, f"shift={shift_v}, scale={sc_v}: got {z_pred:.3f}, expected {z_exp:.3f}"

    # 2. Exact shift_volume_depth_1d sign & bounds
    v0 = torch.zeros((2, 1, 16, 4, 4), dtype=torch.float32)
    v0[0, 0, 6] = 1.0
    v0[1, 0, 10] = 1.0
    sh, in_b = t_d3d.shift_volume_depth_1d(v0, torch.tensor([+2.0, -3.0]))
    assert int(sh[0, 0, :, 2, 2].argmax()) == 8
    assert int(sh[1, 0, :, 2, 2].argmax()) == 7
    assert bool(in_b[0, 0, 0, 0, 0]) is False and bool(in_b[0, 0, 2, 0, 0]) is True
    assert bool(in_b[1, 0, 15, 0, 0]) is False and bool(in_b[1, 0, 12, 0, 0]) is True

    # 3. Corridor + confidence gate on L_sharp_3d AND is_crack guard on L_eq3d
    ink3d_low = torch.full((1, 1, 16, 8, 8), -1.2, requires_grad=True)
    out_low = {"ink_logits_3d": ink3d_low, "ink_logit_2d": t_d3d.boltzmann_mil_pool_3d(ink3d_low, 0.5)}
    l_low = t_d3d.compute_direct3d_losses(
        out_low,
        y_ink=torch.ones(1, 8, 8),
        valid_2d=torch.ones(1, 8, 8, dtype=torch.bool),
        valid_depth_2d=torch.ones(1, 8, 8, dtype=torch.bool),
        has_face_offset=torch.tensor([False]),
        dz_target=torch.zeros(1, 8, 8),
        dz_valid=torch.zeros(1, 8, 8, dtype=torch.bool),
        is_packed=torch.zeros(1, 8, 8, dtype=torch.bool),
        is_blank=torch.tensor([False]),
        is_reversed=torch.tensor([False]),
        scale_s=torch.ones(1),
        d_jitter=torch.zeros(1),
        is_crack=torch.tensor([True]),
        out_eq=out_low,
        eq_indices=torch.tensor([0]),
        delta_eq=torch.tensor([2.0]),
    )
    # Peak logit < 0.0 -> L_sharp_3d MUST be exact 0.0! And is_crack=True -> L_eq3d MUST be exact 0.0!
    assert float(l_low["sharp3d"].item()) == 0.0
    assert float(l_low["eq3d"].item()) == 0.0

    # 4. Direct3DSlabDataset roundtrip on synthetic NPZ shard with scale jitter
    sh_path = tmp_path / "syn_dk_shard.npz"
    ct_syn = np.full((25, 256, 256), 120.0, dtype=np.float32)
    ink_syn = np.ones((256, 256), dtype=np.uint8)  # CLASS_SHEET_BG
    ink_syn[80:140, 80:140] = 2  # CLASS_INK
    fo_syn = np.full((256, 256), 1.5, dtype=np.float32)
    np.savez(
        sh_path,
        ct_nat=ct_syn,
        ink_mask=ink_syn,
        face_offset=fo_syn,
        mask=np.ones((256, 256), dtype=np.uint8),
        packing=np.full((256, 256), 2.0, dtype=np.float32),
        scroll=np.array("PHerc0001"),
    )
    ds = t_d3d.Direct3DSlabDataset(
        [sh_path],
        tile_size=192,
        train=True,
        max_d_jitter=2.5,
        scale_range=(0.88, 1.12),
        p_scale_aug=1.0,
        p_reverse_polarity=0.0,
        include_equiv_view=True,
        seed=99,
    )
    item = ds[0]
    assert item["x"].shape == (2, 16, 192, 192)
    assert item["x_eq"].shape == (2, 16, 192, 192)
    sc_s = float(item["scale_s"].item())
    dj = float(item["d_jitter"].item())
    assert 0.85 <= sc_s <= 1.15 and abs(sc_s - 1.0) > 1e-4
    exp_dz = max(-6.5, min(6.5, (1.5 - dj) * sc_s))
    assert float(item["dz_target"][96, 96].item()) == pytest.approx(exp_dz, abs=1e-3)

    # 5. Narrow valid depth span must clamp jitter & delta_eq to exact 0.0 (zero reflection folding!)
    sh_nar = tmp_path / "syn_narrow_shard.npz"
    ct_nar = np.zeros((25, 192, 192), dtype=np.float32)
    ct_nar[5:21] = 120.0  # only 16 valid slices -> safe_lim == 0.0!
    np.savez(
        sh_nar,
        ct_nat=ct_nar,
        ink_mask=np.ones((192, 192), dtype=np.uint8),
        mask=np.ones((192, 192), dtype=np.uint8),
        scroll=np.array("PHerc0001"),
    )
    ds_nar = t_d3d.Direct3DSlabDataset(
        [sh_nar], tile_size=192, train=True, max_d_jitter=3.0, p_scale_aug=0.0, include_equiv_view=True, seed=7
    )
    it_nar = ds_nar[0]
    assert float(it_nar["d_jitter"].item()) == 0.0
    assert float(it_nar["delta_eq"].item()) == 0.0


def test_nestor_dual_channel_3d_scale_jitter_reflection_free(tmp_path: Path) -> None:
    import train_nestor_af_lpai as t_naf

    sh = tmp_path / "syn_256_k25.npz"
    ct = np.full((25, 256, 256), 110.0, dtype=np.float32)
    ink = np.ones((256, 256), dtype=np.uint8)
    ink[100:150, 100:150] = 2
    np.savez(
        sh,
        ct_nat=ct,
        ink_mask=ink,
        d_off=np.float32(0.0),
        scroll=np.array("PHerc0001"),
        shard_id=np.array("syn0"),
    )
    # Test BOTH tile_size=224 (no pad needed) AND tile_size=256 (reflect-pad + CLASS_IGNORE border on scale<1.0!)
    for t_sz in (224, 256):
        ds = t_naf.DualChannelSlabShardDataset(
            [sh],
            dual_channel_raw200=True,
            tile_size=t_sz,
            layers=21,
            train=True,
            max_d_off_jitter=2.0,
            scale_range=(0.88, 0.92),
            p_scale_aug=1.0,
            p_reverse_polarity=0.0,
            p_vctomo_aug=0.0,
            p_fresnel_psf_aug=0.0,
            p_crack_aug=0.0,
            p_intensity_aug=0.0,
            seed=123,
        )
        it = ds[0]
        assert it["x"].shape == (2, 21, t_sz, t_sz)
        assert torch.isfinite(it["x"]).all()
        assert it["valid_mask"].shape == (1, t_sz, t_sz)
        if t_sz == 256:
            # Outer padded border on 256x256 when scale < 0.92 MUST be CLASS_IGNORE (valid_mask False at corner)!
            assert bool(it["valid_mask"][0, 0, 0].item()) is False
            assert bool(it["valid_mask"][0, 128, 128].item()) is True

    # Regression for Astra P0 #2: near-1.0 scale draw (win == t) on 512x512 shard must NEVER double-crop!
    sh512 = tmp_path / "syn_512_k25.npz"
    ct512 = np.full((25, 512, 512), 110.0, dtype=np.float32)
    ct512[0, :, :256] = 0.0  # spatially heterogeneous zero slice on left half!
    np.savez(
        sh512,
        ct_nat=ct512,
        ink_mask=np.ones((512, 512), dtype=np.uint8),
        d_off=np.float32(0.0),
        scroll=np.array("PHerc0001"),
        shard_id=np.array("syn512"),
    )
    ds_near1 = t_naf.DualChannelSlabShardDataset(
        [sh512],
        dual_channel_raw200=True,
        tile_size=256,
        layers=21,
        train=True,
        max_d_off_jitter=2.0,
        scale_range=(0.998, 1.002),
        p_scale_aug=1.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        seed=7,
    )
    for _ in range(4):
        it512 = ds_near1[0]
        assert it512["x"].shape == (2, 21, 256, 256)
        assert it512["valid_mask"].shape == (1, 256, 256)


def test_mil_anchor_2d_step0_parity_and_dilated_roundtrip(tmp_path: Path) -> None:
    """Verify Wave-21A v3 `mil_anchor_2d=True` + `ink3d_dilated=True` prevents step-0 MIL boundary-slice collapse."""
    pytest.importorskip("safetensors.torch")
    from train_paranke_direct3d_lpai import compute_direct3d_losses, export_direct3d_safetensors
    from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D, load_paranke_resunet3d

    torch.manual_seed(42)
    base = ParankeResUNet3D(widths=(8, 16, 32, 64, 64), in_ch=2, depth_field=False, slice_mode="interp_minus05").eval()
    # Simulate real pretrained depth_logits peaking sharply at center slices, leaving outer slices unconstrained
    with torch.no_grad():
        base.depth_logits.copy_(torch.tensor([-8.0, -6.0, -4.0, -2.0, -1.0, 0.0, 2.0, 4.0, 4.0, 2.0, 0.0, -1.0, -2.0, -4.0, -6.0, -8.0]))
    base_p = tmp_path / "base_paranke.pt"
    torch.save({"state_dict": base.state_dict()}, base_p)

    # Warm-start v3 Direct-3D with mil_anchor_2d=True & ink3d_dilated=True
    m_v3, meta_v3 = load_paranke_resunet3d(
        base_p,
        device=torch.device("cpu"),
        in_ch=2,
        depth_field=True,
        depth_pyramid=False,
        slice_mode="interp_minus05",
        mil_pool_tau=0.50,
        mil_anchor_2d=True,
        ink3d_dilated=True,
        strict=True,
    )
    assert m_v3.mil_anchor_2d is True and m_v3.ink3d_dilated is True
    assert meta_v3["mil_anchor_2d"] is True and meta_v3["ink3d_dilated"] is True

    x = torch.randn(2, 2, 17, 32, 32)
    with torch.no_grad():
        y_base = base(x)
        out_v3 = m_v3.forward_depth_field(x)
        # Exact step-0 parity with base ParankeResUNet3D (even when boundary slices of base_logits_3d are wild!)
        assert torch.allclose(out_v3["ink_logit_2d"], y_base, atol=1e-5)
        # All 16 depth slices equal y_base at step 0
        assert torch.allclose(out_v3["ink_logits_3d"], y_base.unsqueeze(2).expand_as(out_v3["ink_logits_3d"]), atol=1e-5)

    # Verify export -> reload roundtrip preserves mil_anchor_2d, ink3d_dilated, mil_pool_tau, label_smoothing!
    st_p = tmp_path / "v3_direct3d.safetensors"
    export_direct3d_safetensors(m_v3, st_p, label_smoothing=0.45)
    m_re, meta_re = load_paranke_resunet3d(st_p, device=torch.device("cpu"), strict=True)
    assert m_re.mil_anchor_2d is True
    assert m_re.ink3d_dilated is True
    assert abs(m_re.mil_pool_tau - 0.50) < 1e-6
    assert abs(float(meta_re["label_smoothing"]) - 0.45) < 1e-6
    with torch.no_grad():
        out_re = m_re.forward_depth_field(x)
        assert torch.allclose(out_re["ink_logits_3d"], out_v3["ink_logits_3d"], atol=1e-6)

    # Verify DDP-clean backward: 100% of trainable params (trunk + head + ALL 3 dilated ink3d_delta convs) get grads!
    m_v3.train()
    m_v3.depth_logits.requires_grad_(False)
    assert m_v3.depth_field_head is not None
    for nm, p in m_v3.depth_field_head.named_parameters():
        if not nm.startswith("ink3d_delta."):
            p.requires_grad_(False)
    x_tr = torch.randn(2, 2, 17, 32, 32)
    x_eq = torch.randn(1, 2, 17, 32, 32)
    out_tr = m_v3.forward_depth_field(x_tr)
    out_eq = m_v3.forward_depth_field(x_eq)
    y_ink = torch.zeros(2, 1, 32, 32)
    y_ink[:, :, 8:24, 8:24] = 1.0
    losses = compute_direct3d_losses(
        out_tr,
        y_ink=y_ink,
        valid_2d=torch.ones(2, 1, 32, 32, dtype=torch.bool),
        valid_depth_2d=torch.ones(2, 1, 32, 32, dtype=torch.bool),
        dz_target=torch.zeros(2, 1, 32, 32),
        dz_valid=torch.ones(2, 1, 32, 32, dtype=torch.bool),
        has_face_offset=torch.tensor([True, False]),
        is_blank=torch.tensor([False, False]),
        is_reversed=torch.tensor([False, False]),
        is_packed=torch.ones(2, 1, 32, 32, dtype=torch.bool),
        scale_s=torch.tensor([1.0, 0.95]),
        out_eq=out_eq,
        eq_indices=torch.tensor([0]),
        delta_eq=torch.tensor([2.0]),
        valid_depth_2d_eq=torch.ones(2, 1, 32, 32, dtype=torch.bool),
        is_crack=torch.tensor([False, False]),
        d_jitter=torch.tensor([0.0, 0.0]),
    )
    losses["total"].backward()
    missing_grads = [nm for nm, p in m_v3.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_grads, f"Trainable params missing gradients (DDP fail): {missing_grads}"

    # Opus P1-1 regression test: on a measured ink pixel with flat anchor A=+0.5, L_dk3d MUST push A UP (grad < 0),
    # NEVER drag A down via the 14 off-sheet negative targets!
    A = torch.full((1, 1, 1, 8, 8), 0.5, requires_grad=True)
    delta = torch.zeros((1, 1, 16, 8, 8), requires_grad=True)
    i3d = A + delta
    i2d = i3d.mean(dim=2)
    l_p1 = compute_direct3d_losses(
        {"ink_logit_2d": i2d, "ink_logits_3d": i3d, "base_anchor": A, "ink3d_delta": delta},
        y_ink=torch.ones(1, 1, 8, 8),
        valid_2d=torch.ones(1, 1, 8, 8, dtype=torch.bool),
        valid_depth_2d=torch.ones(1, 1, 8, 8, dtype=torch.bool),
        has_face_offset=torch.tensor([True]),
        dz_target=torch.zeros(1, 1, 8, 8),
        dz_valid=torch.ones(1, 1, 8, 8, dtype=torch.bool),
        is_packed=torch.ones(1, 1, 8, 8, dtype=torch.bool),
        is_blank=torch.tensor([False]),
        is_reversed=torch.tensor([False]),
        scale_s=torch.tensor([1.0]),
        w_mil_2d=0.0,
        w_hard_neg=0.0,
        w_dk_3d=1.0,
        w_sharp_3d=0.0,
        w_equiv_3d=0.0,
        w_bg_3d=0.0,
    )
    l_p1["dk3d"].backward()
    assert A.grad is not None and float(A.grad.mean().item()) < 0.0, (
        f"P1-1 regression: L_dk3d pushed anchor A DOWN on flat ink pixel (grad={A.grad.mean().item():.4f})"
    )
    assert delta.grad is not None and float(delta.grad[:, :, 0].mean().item()) > 0.0  # off-sheet pushes delta down!

    # Opus P1-2 regression test: flat +1.2 anchored volume MUST give sharp3d == 0.0 (no tie-breaking noise lock!)
    flat_pos = torch.full((1, 1, 16, 8, 8), 1.2)
    l_p2 = compute_direct3d_losses(
        {"ink_logit_2d": flat_pos[:, :, 0], "ink_logits_3d": flat_pos, "base_anchor": flat_pos[:, :, :1], "ink3d_delta": torch.zeros_like(flat_pos)},
        y_ink=torch.ones(1, 1, 8, 8),
        valid_2d=torch.ones(1, 1, 8, 8, dtype=torch.bool),
        valid_depth_2d=torch.ones(1, 1, 8, 8, dtype=torch.bool),
        has_face_offset=torch.tensor([False]),
        dz_target=torch.zeros(1, 1, 8, 8),
        dz_valid=torch.zeros(1, 1, 8, 8, dtype=torch.bool),
        is_packed=torch.zeros(1, 1, 8, 8, dtype=torch.bool),
        is_blank=torch.tensor([False]),
        is_reversed=torch.tensor([False]),
        scale_s=torch.tensor([1.0]),
        d_jitter=torch.tensor([0.0]),
    )
    assert float(l_p2["sharp3d"].item()) == 0.0, f"P1-2 regression: flat +1.2 got sharp3d={l_p2['sharp3d'].item()}"

    # Opus P1-3 regression test: dilated checkpoint missing mil_anchor_2d metadata MUST fail closed!
    from safetensors.torch import load_file as st_load, save_file as st_save

    stripped_p = tmp_path / "stripped_dilated.safetensors"
    st_save(st_load(str(st_p)), str(stripped_p))  # no metadata!
    with pytest.raises(ValueError, match="mil_anchor_2d"):
        load_paranke_resunet3d(stripped_p, device=torch.device("cpu"), strict=True)

    # Opus P2-4 regression test: use_depth_field_writeback=True with mil_pool_tau > 0 MUST fail closed!
    from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor

    with pytest.raises(ValueError, match="use_depth_field_writeback=True is incompatible"):
        PeelFirstAutoFocus3DPredictor(
            m7=None,  # type: ignore[arg-type]
            atlas_model=None,
            backbones=[BackboneEntry("d0", "resunet3d", m_re, 1.0, input_norm="dual_mad_raw200")],
            use_depth_field_writeback=True,
            chiral_agree_mode="legacy",
            device="cpu",
        )
