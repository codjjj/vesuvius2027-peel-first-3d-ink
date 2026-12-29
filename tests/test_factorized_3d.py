"""Unit tests for FactorizedLift3DPredictor (Option B dz-zerocross + Option C AtlasMiniH axial gate)
and critical mid-sprint fixes (valid_3d=ct_mask, zero-free K=28/K=33 delta_z clamping, 9-tile AtlasMiniH)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from vesuvius3d.contracts import CropInput, ReaderSpec, SlabOutput
from vesuvius3d.geometry.atlas_minih import AtlasMiniHInference, AtlasMiniHOutput
from vesuvius3d.pipeline.factorized_3d import (
    FactorizedLift3DPredictor,
    apply_rival_sheet_ownership,
    compute_atlas_ridge_gate_1d,
    compute_dz_zerocross_gate_1d,
    compute_focus_snap_gate_1d,
    sharpen_atlas_band_axial,
    snap_sheets_to_atlas_smooth,
)
from vesuvius3d.train.dataset import CLASS_INK, CLASS_SHEET_BG, ShardDatasetSpec, SlabShardDataset, save_shard_npz


class _MockAFReader:
    """Mock 21-layer AutoFocus reader whose `dz` points smoothly toward a ground-truth sheet at x=32."""

    def __init__(self) -> None:
        self.spec = ReaderSpec(
            arch="mock_af",
            input_layers=21,
            layer_order="verso_to_recto",
            norm_mode="robust_mad_valid",
            default_tile=64,
            tile_divisibility=16,
            outputs_dz=True,
            outputs_polarity=True,
            label_smoothing=0.0,
        )

    def predict_slab(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> SlabOutput:
        # Bright CT sheet sits at the center of the crop; predict positive ink everywhere near the sheet
        # and predict exact dz = index of brightest layer minus center (10)
        b, k, h, w = raw_layers.shape
        peak_idx = raw_layers.argmax(dim=1).float()  # (B, H, W)
        dz = (peak_idx - (k // 2)).clamp(-5.5, 5.5)
        prob = torch.full((b, h, w), 0.85, device=raw_layers.device, dtype=torch.float32)
        return SlabOutput(
            ink_prob=prob,
            ink_logit=torch.logit(prob),
            dz_layers=dz,
            recto_logit=torch.ones(b, device=raw_layers.device),
        )

    def predict_polarity(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor | None:
        return torch.ones(raw_layers.shape[0], device=raw_layers.device)


def test_dz_zerocross_gate_sharp_fwhm_and_zero_ripples() -> None:
    # 1D column along w in [-20..20] with true recto sheets at w = -6.0 and w = +8.0
    # Lifted heights every 4 vx: H = [-16, -12, -8, -4, 0, 4, 8, 12, 16]
    # Along w (outward), sign_dir = -1.0 -> delta_w = -DZ * NL points toward nearest sheet!
    s_vals = torch.arange(-16.0, 17.0, 4.0)  # S=9
    S, T = len(s_vals), 4
    H = s_vals[:, None, None].expand(S, T, T).clone()
    NL = torch.ones_like(H)
    G = torch.ones_like(H)

    # Ideal delta_w = (nearest sheet w) - H  (so DZ = -delta_w under sign_dir=-1.0)
    sheets = torch.tensor([-6.0, 8.0])
    dist = (sheets[None, :] - s_vals[:, None]).abs()
    nearest = sheets[dist.argmin(dim=1)]
    delta_w = nearest - s_vals
    DZ = (-delta_w)[:, None, None].expand(S, T, T).clone()

    wi = torch.arange(-18.0, 19.0, 1.0)
    gate = compute_dz_zerocross_gate_1d(H, DZ, NL, G, wi, zero_vx=2.1, sign_dir=-1.0)
    prof = gate[0]  # (L,)

    # Exact peaks at w = -6 and w = +8 (~1.0), exact zeros in inter-sheet gap (w = 0, +1, +2)
    idx_m6 = int((wi == -6.0).nonzero()[0].item())
    idx_p8 = int((wi == 8.0).nonzero()[0].item())
    idx_gap = int((wi == 1.0).nonzero()[0].item())
    assert float(prof[idx_m6].item()) > 0.98
    assert float(prof[idx_p8].item()) > 0.98
    assert float(prof[idx_gap].item()) == pytest.approx(0.0, abs=1e-5)
    # FWHM around w=-6 must be ~2.1-2.6 vx (strictly <= 3.0 vx!)
    above_half = (prof[: int((wi == 1.0).nonzero()[0].item())] >= 0.5).sum().item()
    assert 2 <= above_half <= 3


def test_sharpen_atlas_band_axial_suppresses_flanks() -> None:
    d, h, w = 32, 32, 32
    xx = torch.arange(w, dtype=torch.float32).view(1, 1, w).expand(d, h, w)
    # Broad Gaussian sheet band (sigma=2.5 vx) at x = 16
    band = torch.exp(-0.5 * ((xx - 16.0) / 2.5) ** 2)
    nrm = torch.zeros((3, d, h, w), dtype=torch.float32)
    nrm[2] = 1.0
    gate = sharpen_atlas_band_axial(band, nrm, zero_vx=2.1, peak_thresh=0.25, sharpness_gamma=1.8)
    # Peak at x=16 stays near 1.0, while flank at x=12 (4 vx off) is strongly suppressed!
    assert float(gate[16, 16, 16].item()) > 0.95
    assert float(gate[16, 16, 12].item()) < 0.15


def test_factorized_lift_3d_authoritative_valid_mask_and_modes() -> None:
    # 64^3 crop with two sharp bright papyrus sheets at x = 22 and x = 42
    d, h, w = 64, 64, 64
    xx = np.arange(w, dtype=np.float32)[None, None, :]
    ct_f = 40.0 + 170.0 * np.maximum(
        np.exp(-0.5 * ((xx - 22.0) / 1.5) ** 2),
        np.exp(-0.5 * ((xx - 42.0) / 1.5) ** 2),
    )
    ct_u8 = np.broadcast_to(ct_f, (d, h, w)).astype(np.uint8).copy()

    class _MockAtlas:
        def predict_crop_256(self, ct_t: torch.Tensor, return_features: bool = False) -> AtlasMiniHOutput:
            bp = torch.from_numpy(
                np.maximum(
                    np.exp(-0.5 * ((xx - 22.0) / 1.5) ** 2),
                    np.exp(-0.5 * ((xx - 42.0) / 1.5) ** 2),
                ).astype(np.float32)
            ).expand(d, h, w).clone()
            nrm = torch.zeros((3, d, h, w), dtype=torch.float32)
            nrm[2] = 1.0
            return AtlasMiniHOutput(band_prob=bp, normal_zyx=nrm, feats_32=None)

    pred = FactorizedLift3DPredictor(
        readers=[_MockAFReader()],
        name="fact_test",
        gate_mode="dz_zerocross",
        atlas_minih=_MockAtlas(),  # type: ignore[arg-type]
        step=4,
        grid=8,
        tile=64,
        smax=32.0,
        iters=3,
        cg_iters=10,
        rot180=False,
        device="cpu",
    )
    inp = CropInput(ct_u8=ct_u8, voxel_um=9.0, outward_zyx=np.array([0.0, 0.0, 1.0], dtype=np.float32))
    out_all = pred.predict_crop_multi(inp, return_all_modes=True)
    assert set(out_all.keys()) == {"fact_test_voronoi", "fact_test_dzgate", "fact_test_atlasgate"}
    for k, cp in out_all.items():
        assert cp.prob_dhw.shape == (d, h, w)
        # Authoritative valid_3d == ct_mask (1.0 everywhere ct > 0, NEVER 0 in inter-sheet gaps!)
        assert float(cp.valid_dhw.min().item()) == 1.0, f"{k} dropped valid gap voxels!"
    # Both dzgate and atlasgate suppress the x=32 inter-sheet gap sharply vs x=22/42 sheet peaks!
    for gk in ("fact_test_dzgate", "fact_test_atlasgate"):
        p3 = out_all[gk].prob_dhw
        peak = float(p3[32, 32, 22].item())
        gap = float(p3[32, 32, 32].item())
        assert peak > 0.55 and gap < 0.05, f"{gk}: expected peak>0.55 & gap<0.05, got {peak:.3f} vs {gap:.3f}"


def test_zero_padded_k28_in_k33_never_leaks_zero_slices_on_jitter(tmp_path: Path) -> None:
    """Co-PI Neon critical catch: K=28 zero-padded inside K=33 MUST clamp delta_z strictly inside non-zero slices."""
    ct_33 = np.zeros((33, 64, 64), dtype=np.uint8)
    ct_33[2:30] = 120  # 28 real non-zero layers at indices [2..29], 0s at [0,1,30,31,32]
    mask = np.full((64, 64), CLASS_SHEET_BG, dtype=np.uint8)
    mask[20:40, 20:40] = CLASS_INK
    sp = save_shard_npz(
        tmp_path / "padded_k28.npz",
        ShardDatasetSpec(ct_nat=ct_33, ink_mask=mask, d_off=0.0, scroll="PHerc0139"),
    )
    ds = SlabShardDataset(
        [sp], in_ch=1, layers=21, tile_size=64, train=True, max_d_off_jitter=5.0, p_intensity_aug=0.0, seed=0
    )
    # Draw 40 random samples — ZERO samples may contain an all-zero boundary slice!
    for _ in range(40):
        item = ds[0]
        # Every sampled slice in the 21-layer slab came from non-zero CT (120) -> zero edge zero-slices!
        assert abs(float(item["d_off"].item())) <= 4.01
        assert torch.isfinite(item["x"]).all()


def test_atlas_minih_9_tile_center_seam_fix() -> None:
    # Verify tile_stride==tile_size adds the 9th center tile at (64,64,64) on a 256^3 crop!
    seen_coords: list[int] = []

    class _CountingModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor, return_features: bool = False, normal_order: str = "zyx"):
            seen_coords.append(x.shape[0])
            b, d, h, w = x.shape
            bl = torch.zeros((b, 1, d, h, w), device=x.device)
            n = torch.zeros((b, 3, d, h, w), device=x.device)
            n[:, 2] = 1.0
            if return_features:
                return bl, n, torch.zeros((b, 32, d, h, w), device=x.device)
            return bl, n

    inf = AtlasMiniHInference(_CountingModel(), tile_size=128, tile_stride=128, batch_size=9, add_center_tile=True)
    out = inf.predict_crop_256(np.ones((256, 256, 256), dtype=np.uint8), return_features=False)
    assert sum(seen_coords) == 9  # 8 octants + 1 center (64, 64, 64)!
    assert out.band_prob.shape == (256, 256, 256)


def test_focus_snap_gate_no_dropout_and_exact_gap_zero() -> None:
    s_vals = torch.arange(-16.0, 17.0, 4.0)
    S, T = len(s_vals), 4
    H = s_vals[:, None, None].expand(S, T, T).clone()
    NL = torch.ones_like(H)
    G = torch.ones_like(H)
    sheets = torch.tensor([-6.0, 8.0])
    dist = (sheets[None, :] - s_vals[:, None]).abs()
    nearest = sheets[dist.argmin(dim=1)]
    # Add +0.4 vx constant bias (could break tight sign-flip bracket, must NOT drop focus_snap!)
    delta_w = nearest - s_vals + 0.4
    DZ = (-delta_w)[:, None, None].expand(S, T, T).clone()
    wi = torch.arange(-18.0, 19.0, 1.0)
    gate = compute_focus_snap_gate_1d(H, DZ, NL, G, wi, flat_vx=1.5, zero_vx=4.0, sign_dir=-1.0)
    prof = gate[0]
    idx_m6 = int((wi == -6.0).nonzero()[0].item())
    idx_p8 = int((wi == 8.0).nonzero()[0].item())
    idx_gap = int((wi == 1.0).nonzero()[0].item())
    assert float(prof[idx_m6].item()) > 0.99
    assert float(prof[idx_p8].item()) > 0.99
    assert float(prof[idx_gap].item()) == pytest.approx(0.0, abs=1e-5)


def test_factorized_auto_polarity_flip_recovers_inverted_umbilicus() -> None:
    """When outward_zyx is inverted, AutoFocus pol_head auto-flip must reverse sampling & dz sign cleanly."""
    d, h, w = 64, 64, 64
    xx = np.arange(w, dtype=np.float32)[None, None, :]
    # Asymmetric sheet at x=32: brighter on low-x side (verso->recto = +x, so outward=-x is true, +x is inverted!)
    ct_f = 40.0 + 160.0 * np.exp(-0.5 * ((xx - 32.0) / 1.5) ** 2) + 40.0 * np.exp(-0.5 * ((xx - 34.0) / 1.5) ** 2)
    ct_u8 = np.broadcast_to(ct_f, (d, h, w)).astype(np.uint8).copy()

    class _PolarityAwareMockReader(_MockAFReader):
        def __init__(self) -> None:
            super().__init__()
            self.seen_mean_diff: list[float] = []

        def predict_polarity(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
            # Expects brighter shoulder on higher layer index (recto side = +x); negative if reversed!
            hi = raw_layers[:, 11:].mean(dim=(1, 2, 3))
            lo = raw_layers[:, :10].mean(dim=(1, 2, 3))
            return (hi - lo) * 0.5

        def predict_slab(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> SlabOutput:
            hi = raw_layers[:, 11:].mean()
            lo = raw_layers[:, :10].mean()
            self.seen_mean_diff.append(float((hi - lo).item()))
            return super().predict_slab(raw_layers, valid_mask)

    reader = _PolarityAwareMockReader()
    pred = FactorizedLift3DPredictor(
        readers=[reader],
        name="fact_autopol",
        gate_mode="focus_snap",
        auto_polarity_mode="always",
        auto_polarity_thresh=-0.1,
        flat_vx=1.5,
        zero_vx=4.0,
        step=4,
        grid=8,
        tile=64,
        smax=32.0,
        iters=3,
        cg_iters=10,
        rot180=False,
        device="cpu",
    )
    # Intentionally pass INVERTED outward_zyx = +x (so default -N_unit samples toward -x = WRONG!)
    inp = CropInput(ct_u8=ct_u8, voxel_um=9.0, outward_zyx=np.array([0.0, 0.0, 1.0], dtype=np.float32))
    out = pred.predict_crop(inp)
    assert float(out.prob_dhw[32, 32, 32].item()) > 0.55
    # After auto-flip, the sheets near x=32 must have seen positive (hi - lo) orientation!
    assert max(reader.seen_mean_diff) > 0.0


def test_fail_closed_shard_guard_blocks_missing_and_placeholder_bboxes(tmp_path: Path) -> None:
    from vesuvius3d.reserved_guard import ReservedRegionViolationError, assert_shard_npz_allowed

    # 1. Missing scroll -> FAIL CLOSED
    p_noscroll = tmp_path / "no_scroll.npz"
    np.savez(p_noscroll, ct_nat=np.zeros((1, 4, 4), dtype=np.uint8))
    with pytest.raises(ReservedRegionViolationError):
        assert_shard_npz_allowed(p_noscroll)

    # 2. Eligible scroll missing bbox_zyx -> FAIL CLOSED
    p_elig_nobb = tmp_path / "elig_nobb.npz"
    np.savez(p_elig_nobb, scroll=np.array("PHerc1447"), volume_id=np.array("20250521151220"))
    with pytest.raises(ReservedRegionViolationError):
        assert_shard_npz_allowed(p_elig_nobb)

    # 3. Eligible scroll with placeholder bbox z=[0, 1) -> FAIL CLOSED
    p_elig_ph = tmp_path / "elig_placeholder.npz"
    np.savez(
        p_elig_ph,
        scroll=np.array("PHerc1447"),
        volume_id=np.array("20250521151220"),
        bbox_zyx=np.array([0, 1, 0, 100, 0, 100], dtype=np.int64),
    )
    with pytest.raises(ReservedRegionViolationError):
        assert_shard_npz_allowed(p_elig_ph)

    # 4. Eligible scroll strictly below reserved z_cut (16198) with real bbox -> PASSES!
    p_elig_ok = tmp_path / "elig_ok.npz"
    np.savez(
        p_elig_ok,
        scroll=np.array("PHerc1447"),
        volume_id=np.array("20250521151220"),
        bbox_zyx=np.array([10000, 12000, 100, 500, 100, 500], dtype=np.int64),
    )
    assert assert_shard_npz_allowed(p_elig_ok)["checked"] == 1

    # 5. Verified non-eligible scroll without bbox -> PASSES (when require_bbox_for_all=False)
    p_nongp = tmp_path / "nongp.npz"
    np.savez(p_nongp, scroll=np.array("PHerc0139"))
    assert assert_shard_npz_allowed(p_nongp)["checked"] == 1


def test_v3_rival_sheet_ownership_and_atlas_ridge_gate() -> None:
    # Two sheets 10 vx apart: Sheet 1 (w=0) has true ink P=0.92; Sheet 2 (w=10) has ghost bleed P=0.55!
    S, T = 4, 8
    P = torch.zeros((S, T, T), dtype=torch.float32)
    Hf = torch.zeros((S, T, T), dtype=torch.float32)
    G = torch.ones((S, T, T), dtype=torch.float32)
    Hf[0], P[0] = 0.0, 0.92   # Sheet 1 true ink
    Hf[1], P[1] = 1.0, 0.90   # Same Sheet 1 sample (|dHf|=1.0 < 4.5 -> MUST NOT suppress!)
    Hf[2], P[2] = 10.0, 0.55  # Adjacent blank Sheet 2 ghost bleed!
    Hf[3], P[3] = 20.0, 0.05  # Far blank Sheet 3

    P_own = apply_rival_sheet_ownership(P, Hf, G, beta=1.5, margin=0.6, d_min=4.5, d_max=13.0)
    # Sheet 1 true ink preserved (>0.88), Sheet 2 ghost bleed crushed (<0.12)!
    assert float(P_own[0].mean().item()) > 0.88
    assert float(P_own[1].mean().item()) > 0.86
    assert float(P_own[2].mean().item()) < 0.12

    # Test 2D-closed foliation-tangent AtlasMiniH ridge gate heals a 5x5 thick-ink dropout hole!
    d, h, w_sz = 32, 32, 32
    xx = torch.arange(w_sz, dtype=torch.float32).view(1, 1, w_sz).expand(d, h, w_sz)
    bp = torch.exp(-0.5 * ((xx - 16.0) / 1.8) ** 2).clone()
    # Punch a 3x3 thick-ink hole right in the middle of the sheet at x=16!
    bp[14:17, 14:17, :] = 0.0
    T_g = 32
    a_lin = torch.arange(T_g, dtype=torch.float32) - (T_g - 1) / 2.0
    V_g, U_g = torch.meshgrid(a_lin, a_lin, indexing="ij")
    u_v = torch.tensor([0.0, 1.0, 0.0])
    v_v = torch.tensor([1.0, 0.0, 0.0])
    w_v = torch.tensor([0.0, 0.0, 1.0])
    base = U_g[..., None] * u_v + V_g[..., None] * v_v
    H_mid = torch.zeros((T_g, T_g), dtype=torch.float32)
    wi = torch.arange(-15.0, 16.0, 1.0)
    gate = compute_atlas_ridge_gate_1d(bp, H_mid, base, w_v, wi, w_sz, flat_vx=0.5, zero_vx=2.1)
    gate_3d = gate.reshape(T_g, T_g, wi.numel())
    # Center of the punched hole (15, 15) MUST be healed (~1.0 at peak wi=0.5->idx 15/16) and 0.0 at +-4 vx!
    idx_peak = int((wi == 0.0).nonzero()[0].item())
    idx_off = int((wi == 5.0).nonzero()[0].item())
    assert float(gate_3d[15, 15, idx_peak].item()) > 0.80
    assert float(gate_3d[15, 15, idx_off].item()) == pytest.approx(0.0, abs=1e-5)


def test_v3p1_smooth_sheet_atlas_snap_no_sawtooth_and_crack_continuity() -> None:
    """Factorized v3.1: per-sheet smooth AtlasMiniH snap must lock sub-voxel peak, bridge cracks, and kill sawtooth."""
    d, h, w_sz = 48, 48, 48
    # True physical sheet sits at x = 25.5 (w = +1.5 relative to center 23.5 -> H_af=0 needs dw=+1.5!)
    # Note: Factorized grid uses (coord / (size/2)) with align_corners=False, center = 23.5 -> x=25.5 is w=+2.0!
    xx = torch.arange(w_sz, dtype=torch.float32).view(1, 1, w_sz).expand(d, h, w_sz)
    bp = torch.exp(-0.5 * ((xx - 25.5) / 1.4) ** 2).clone()
    # Punch a 6x6 zero crack right through the center AND inject salt-and-pepper noise off-sheet!
    bp[21:27, 21:27, :] = 0.0
    bp[10, 10, 20] = 0.95  # isolated 1-px noise spike 5.5 vx off sheet (must be smoothed away!)

    T = 48
    a_lin = torch.arange(T, dtype=torch.float32) - (T - 1) / 2.0
    V_g, U_g = torch.meshgrid(a_lin, a_lin, indexing="ij")
    u_v = torch.tensor([0.0, 1.0, 0.0])
    v_v = torch.tensor([1.0, 0.0, 0.0])
    w_v = torch.tensor([0.0, 0.0, 1.0])
    base = U_g[..., None] * u_v + V_g[..., None] * v_v
    H = torch.zeros((1, T, T), dtype=torch.float32)
    DZ = torch.zeros_like(H)
    NL = torch.ones_like(H)
    G = torch.ones_like(H)

    H_snap, conf, valid = snap_sheets_to_atlas_smooth(
        H, DZ, NL, G, bp, base, w_v, w_sz, sign_dir=-1.0
    )
    assert valid.all(), "Real sheet must NEVER be dropped at a crack!"
    # Confident region (away from crack) snaps cleanly near w=+2.0 (true sheet at x=25.5)!
    assert abs(float(H_snap[0, 35, 35].item()) - 2.0) < 0.35
    # Isolated 1-px spike at (10,10) must NOT create a >1.0 vx sawtooth jump!
    assert abs(float(H_snap[0, 10, 10].item()) - float(H_snap[0, 10, 12].item())) < 0.5
    # Inside crack (24,24): smooth continuous height between 0.0 and 2.0 (zero NaNs/dropouts!)
    assert 0.0 <= float(H_snap[0, 24, 24].item()) <= 2.3


def test_v3p1_sparse_rev_veto_and_5arm_multi() -> None:
    """Factorized v3.1: sparse reverse-face veto crushes depth-symmetric artifacts while preserving chiral recto ink."""
    d, h, w_sz = 64, 64, 64
    xx = np.arange(w_sz, dtype=np.float32)[None, None, :]
    # Two sheets: x=22 has chiral shoulder (true recto ink), x=42 is depth-symmetric (delamination artifact!)
    ct_f = (
        40.0
        + 150.0 * np.exp(-0.5 * ((xx - 22.0) / 1.4) ** 2)
        + 55.0 * np.exp(-0.5 * ((xx - 24.5) / 1.4) ** 2)  # chiral shoulder on +x side -> flipped differs!
        + 170.0 * np.exp(-0.5 * ((xx - 42.0) / 1.4) ** 2)  # perfectly symmetric -> p_fwd == p_rev == 0.85!
    )
    ct_u8 = np.broadcast_to(ct_f, (d, h, w_sz)).astype(np.uint8).copy()

    class _ChiralMockReader(_MockAFReader):
        def predict_slab(self, raw_layers: torch.Tensor, valid_mask: torch.Tensor) -> SlabOutput:
            b, k, hh, ww = raw_layers.shape
            # Find local peak slice inside slab; check shoulder asymmetry around the peak itself!
            peak_i = raw_layers.argmax(dim=1, keepdim=True).clamp(3, k - 4)
            lo_sh = raw_layers.gather(1, peak_i - 3)[:, 0]
            hi_sh = raw_layers.gather(1, peak_i + 3)[:, 0]
            # Chiral sheet has bright shoulder on low-idx (+x) side when forward, high-idx side when flipped!
            asym = lo_sh - hi_sh
            on_sheet = raw_layers[:, k // 2 - 2 : k // 2 + 3].amax(dim=1) > 100.0
            prob = torch.where(on_sheet & (asym >= -12.0), torch.full_like(lo_sh, 0.85), torch.full_like(lo_sh, 0.03))
            dz = torch.zeros((b, hh, ww), device=raw_layers.device, dtype=torch.float32)
            return SlabOutput(
                ink_prob=prob,
                ink_logit=torch.logit(prob),
                dz_layers=dz,
                recto_logit=torch.ones(b, device=raw_layers.device),
            )

    class _MockAtlas:
        def predict_crop_256(self, ct_t: torch.Tensor, return_features: bool = False) -> AtlasMiniHOutput:
            bp = torch.from_numpy(
                np.maximum(
                    np.exp(-0.5 * ((xx - 22.0) / 1.4) ** 2),
                    np.exp(-0.5 * ((xx - 42.0) / 1.4) ** 2),
                ).astype(np.float32)
            ).expand(d, h, w_sz).clone()
            nrm = torch.zeros((3, d, h, w_sz), dtype=torch.float32)
            nrm[2] = 1.0
            return AtlasMiniHOutput(band_prob=bp, normal_zyx=nrm, feats_32=None)

    pred = FactorizedLift3DPredictor(
        readers=[_ChiralMockReader()],
        name="fact_v3p1",
        gate_mode="sheet_atlas_snap",
        atlas_minih=_MockAtlas(),  # type: ignore[arg-type]
        rival_ownership_beta=1.5,
        rev_veto_gamma=0.75,
        step=4,
        grid=8,
        tile=64,
        smax=32.0,
        iters=3,
        cg_iters=10,
        rot180=False,
        device="cpu",
    )
    inp = CropInput(ct_u8=ct_u8, voxel_um=9.0, outward_zyx=np.array([0.0, 0.0, 1.0], dtype=np.float32))
    out5 = pred.predict_crop_multi(inp, return_v3p1_snap=True)
    assert set(out5.keys()) == {
        "fact_v3p1_rival_snap48",
        "fact_v3p1_rival_snap36",
        "fact_v3p1_rival_snap26",
        "fact_v3p1_rival_snap48_rev",
        "fact_v3p1_rival_snap36_rev",
    }
    p_rev = out5["fact_v3p1_rival_snap36_rev"].prob_dhw
    # Chiral true-ink sheet at x=22 stays strong (>0.70), symmetric delamination at x=42 is crushed (<0.30), gap at x=32 is ~0!
    assert float(p_rev[32, 32, 22].item()) > 0.70
    assert float(p_rev[32, 32, 42].item()) < 0.30
    assert float(p_rev[32, 32, 32].item()) < 0.02


def test_v3p2_central_witness_amplifies_rival_ghost_suppression() -> None:
    """Factorized v3.2: central-7-slice witness doubles ghost-killing margin on adjacent blank sheets."""
    from vesuvius3d.readers.koine_planar import Local3DStem2DUNet

    # 1. Verify forward_with_witness matches forward() exactly on full 17-slice branch
    mdl = Local3DStem2DUNet(input_depth=17, stem_channels=4, features_per_stage=(8, 16, 32, 32, 32, 32), n_blocks_per_stage=(1, 1, 1, 1, 1, 1))
    mdl.eval()
    x = torch.randn(1, 1, 17, 64, 64)
    with torch.inference_mode():
        y_plain = mdl(x)
        y_full, y_cen = mdl.forward_with_witness(x)
    assert torch.allclose(y_plain, y_full, atol=1e-5)
    assert y_cen.shape == y_full.shape

    # 2. Verify claims_prob boosts ghost suppression on Sheet 2 (P_full=0.65 ghost, witness=0.02 blank!)
    S, T = 2, 4
    P = torch.zeros((S, T, T))
    W = torch.zeros((S, T, T))
    Hf = torch.zeros((S, T, T))
    G = torch.ones((S, T, T))
    Hf[0], P[0], W[0] = 0.0, 0.90, 0.85   # True inked Sheet A
    Hf[1], P[1], W[1] = 10.0, 0.65, 0.02  # Adjacent blank Sheet B with strong outer-slice ghost!

    p_no_wit = apply_rival_sheet_ownership(P, Hf, G, beta=1.5, margin=1.0)
    p_with_wit = apply_rival_sheet_ownership(P, Hf, G, claims_prob=W, beta=1.5, margin=1.0)
    # True inked Sheet A stays >=0.85 in both, while ghost Sheet B is crushed far deeper by central witness!
    assert float(p_with_wit[0].mean()) > 0.85
    assert float(p_with_wit[1].mean()) < 0.05
    assert float(p_with_wit[1].mean()) < 0.25 * float(p_no_wit[1].mean())


def test_umbilicus_table_loads_dict_and_list_control_points(tmp_path: Path) -> None:
    import json
    from vesuvius3d.pipeline.single_pass_volume import UmbilicusTable

    p_dict = tmp_path / "umb_dict.json"
    p_dict.write_text(json.dumps({"control_points": [{"z": 100.0, "y": 200.0, "x": 300.0}, {"z": 500.0, "y": 240.0, "x": 340.0}]}))
    u1 = UmbilicusTable.load(p_dict)
    assert u1.at_z(300.0) == pytest.approx((220.0, 320.0))

    p_list = tmp_path / "umb_list.json"
    p_list.write_text(json.dumps({"control_points": [[300.0, 200.0, 100.0], [340.0, 240.0, 500.0]]}))
    u2 = UmbilicusTable.load(p_list)
    assert u2.at_z(300.0) == pytest.approx((220.0, 320.0))


def test_chiral_reverse_veto_preserves_cracked_ink_and_crushes_symmetric_artifacts() -> None:
    from vesuvius3d.pipeline.factorized_3d import apply_chiral_reverse_veto

    p_fwd = torch.tensor([0.90, 0.92, 0.25, 0.65, 0.50, 0.05], dtype=torch.float32)
    p_rev = torch.tensor([0.35, 0.45, 0.04, 0.65, 0.80, 0.01], dtype=torch.float32)
    out = apply_chiral_reverse_veto(p_fwd, p_rev, beta=1.5, margin=0.6, tau=0.15)
    # 1. Cracked real chiral ink (0.90 vs 0.35): preserves >95% (vs old mult 72.4%!)
    assert float(out[0]) > 0.86
    # 2. Heavy-bleed chiral ink (0.92 vs 0.45): preserves >94% (vs old mult 63.9%!)
    assert float(out[1]) > 0.87
    # 3. Faint ink (0.25 vs 0.04): untouched (>0.24)
    assert float(out[2]) > 0.24
    # 4. Depth-symmetric cavity FP (0.65 vs 0.65): crushed <0.21
    assert float(out[3]) < 0.21
    # 5. Verso ghost (0.50 vs 0.80): annihilated <0.03
    assert float(out[4]) < 0.03
    # 6. Noise floor (0.05 vs 0.01): untouched (>0.046)
    assert float(out[5]) > 0.046


def test_v3p3_unified_3way_ownership_and_nestor_crossarch() -> None:
    from vesuvius3d.pipeline.factorized_3d import apply_unified_3way_ownership
    from vesuvius3d.readers.koine_autofocus import calibrate_softplus_knee, inpaint_invalid_slab_gpu
    from vesuvius3d.readers.nestor_crossarch import NestorResNet3DFPN, PaddedLocal3DStem2DUNet
    from vesuvius3d.readers.koine_planar import Local3DStem2DUNet

    # 1. Unified 3-way ownership: Sheet 0 inked chiral, Sheet 1 adjacent ghost, Sheet 2 depth-symmetric blank!
    S, T = 3, 8
    Pf = torch.zeros((S, T, T))
    Pr = torch.zeros((S, T, T))
    Wf = torch.zeros((S, T, T))
    Wr = torch.zeros((S, T, T))
    H = torch.zeros((S, T, T))
    G = torch.ones((S, T, T))
    H[0], Pf[0], Pr[0], Wf[0], Wr[0] = 0.0, 0.90, 0.25, 0.88, 0.15   # True chiral ink
    H[1], Pf[1], Pr[1], Wf[1], Wr[1] = 8.0, 0.60, 0.05, 0.04, 0.02   # Adjacent ghost (weak central witness!)
    H[2], Pf[2], Pr[2], Wf[2], Wr[2] = 24.0, 0.65, 0.65, 0.60, 0.60  # Symmetric cavity FP (isolated sheet)

    out = apply_unified_3way_ownership(Pf, Pr, H, G, witness_fwd=Wf, witness_rev=Wr, use_sheet_shares=True)
    assert float(out[0].mean()) > 0.82, f"True chiral ink must be preserved, got {float(out[0].mean()):.3f}"
    assert float(out[1].mean()) < 0.05, f"Adjacent ghost must be crushed, got {float(out[1].mean()):.3f}"
    assert float(out[2].mean()) < 0.15, f"Symmetric cavity FP must be crushed by chiral+shares, got {float(out[2].mean()):.3f}"

    # 2. GPU boundary inpainting fills invalid zeros cleanly from neighbors
    raw = torch.full((1, 3, 16, 16), 120.0)
    mask = torch.ones((1, 3, 16, 16), dtype=torch.bool)
    raw[:, :, 6:10, 6:10] = 0.0
    mask[:, :, 6:10, 6:10] = False
    filled = inpaint_invalid_slab_gpu(raw, mask, iters=6)
    assert torch.allclose(filled, torch.full_like(raw, 120.0), atol=1e-3)

    # 3. Softplus knee suppresses blank background <= floor while keeping ceiling=1.0
    p_in = torch.tensor([0.20, 0.31, 0.80])
    p_cal = calibrate_softplus_knee(p_in, floor=0.31, ceiling=0.80)
    assert float(p_cal[0]) < 0.01 and float(p_cal[2]) > 0.98

    # 4. NestorResNet3DFPN exact 282 active keys (excl. 56 num_batches_tracked) + forward shape (B, 1, H, W)
    rn = NestorResNet3DFPN(pad_xy=16).eval()
    active_keys = [k for k in rn.state_dict() if not k.endswith(".num_batches_tracked")]
    assert len(active_keys) == 282
    with torch.inference_mode():
        y_rn = rn(torch.zeros((1, 1, 17, 64, 64)))
    assert y_rn.shape == (1, 1, 64, 64)

    # 5. PaddedLocal3DStem2DUNet wraps 7-stage nestor_a cleanly on 256x256 (divisibility 64)
    inner = Local3DStem2DUNet(
        input_depth=17, stem_channels=4,
        features_per_stage=(4, 8, 8, 8, 8, 8, 8),
        n_blocks_per_stage=(1, 1, 1, 1, 1, 1, 1),
        strides=(1, 2, 2, 2, 2, 2, 2),
    ).eval()
    h7 = PaddedLocal3DStem2DUNet(inner, pad_xy=0, divisibility=64).eval()
    with torch.inference_mode():
        yf, yc = h7.forward_with_witness(torch.zeros((1, 1, 17, 128, 128)))
    assert yf.shape == (1, 1, 128, 128) and yc.shape == (1, 1, 128, 128)


def test_adaptive_dual_frame_recovers_90deg_corner_fold() -> None:
    """Adaptive dual-frame triggers on L-shaped 90° fold (λ1/λ2 >= 0.22) and recovers BOTH orthogonal legs!"""
    d, h, w_sz = 64, 64, 64
    yy = np.arange(h, dtype=np.float32)[None, :, None]
    xx = np.arange(w_sz, dtype=np.float32)[None, None, :]
    # Leg 1 (larger): vertical sheet at x=20 across y in [0..64) -> normal +x
    # Leg 2 (orthogonal 90°): horizontal sheet at y=44 across x in [28..64) -> normal +y
    leg1 = np.exp(-0.5 * ((xx - 20.0) / 1.5) ** 2) * np.ones((d, h, w_sz), dtype=np.float32)
    leg2 = np.exp(-0.5 * ((yy - 44.0) / 1.5) ** 2) * (xx >= 28.0).astype(np.float32)
    ct_u8 = (40.0 + 160.0 * np.maximum(leg1, leg2)).clip(0, 255).astype(np.uint8)

    class _MockLAtlas:
        def predict_crop_256(self, ct_t: torch.Tensor, return_features: bool = False) -> AtlasMiniHOutput:
            bp = torch.from_numpy(np.maximum(leg1, leg2).astype(np.float32))
            nrm = torch.zeros((3, d, h, w_sz), dtype=torch.float32)
            m2 = torch.from_numpy(leg2 > leg1)
            nrm[2] = torch.where(m2, 0.0, 1.0)  # +x on Leg 1
            nrm[1] = torch.where(m2, 1.0, 0.0)  # +y on Leg 2
            return AtlasMiniHOutput(band_prob=bp, normal_zyx=nrm, feats_32=None)

    common = dict(
        readers=[_MockAFReader()],
        gate_mode="sheet_atlas_snap",
        atlas_minih=_MockLAtlas(),  # type: ignore[arg-type]
        step=4,
        grid=8,
        tile=64,
        smax=32.0,
        iters=3,
        cg_iters=10,
        rot180=False,
        device="cpu",
    )
    inp = CropInput(ct_u8=ct_u8, voxel_um=9.0, outward_zyx=None)
    p_single = FactorizedLift3DPredictor(name="single", adaptive_dual_frame=False, **common).predict_crop(inp).prob_dhw
    p_dual = FactorizedLift3DPredictor(name="dual", adaptive_dual_frame=True, dual_frame_ratio=0.15, **common).predict_crop(inp).prob_dhw

    # Both recover dominant Leg 1 (x=20, y=20); ONLY dual-frame cleanly recovers orthogonal 90° Leg 2 (x=48, y=44)!
    assert float(p_dual[32, 20, 20].item()) > 0.55
    assert float(p_dual[32, 44, 48].item()) > 0.55
    assert float(p_dual[32, 44, 48].item()) > float(p_single[32, 44, 48].item()) + 0.25
