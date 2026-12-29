"""Fast CPU unit tests for Track 1B: Geometry Engine & Multi-Scroll Shard Data Factory.

Covers:
1. `AtlasMiniH`: decoder shapes, XYZ->ZYX normal flip, Cardano `eigh_3x3_symmetric`
   parity with `torch.linalg.eigh`, and antipodal-safe nematic tile blending.
2. `SignedFiberHead` & Triple-Cue Polarity: parameter count, forward/backward gradient
   flow, exact mathematical odd/even probe symmetry under `n -> -n`, `fibre_side_dir`
   recto recovery, CT-only umbilicus recovery, and smooth `|cos(n, r_umb)|` Bayes gate.
3. `sheet_extract`: Tangent-Consistent Mode-Linking on a synthetic 3D volume with
   2 parallel curved sheets 10 vx apart (recovers BOTH cleanly with ZERO merge, even
   across a missing-band hole!) + Adaptive Multi-Frame Height-Field Lift (1 frame on
   flat wrap, 2-3 frames when normal spread > 30 deg, non-crossing cummax + neural mix).
4. `harvest_shards`: hard Reserved-Z rejection (original + vctomo + margin_z=512 hard negs),
   hard Held-Out Validation Scroll Firewall (`PHerc0841`, `PHerc1447`, `PHerc0846A/B`,
   `PHerc0211`, `PHerc0306B`, `PHerc0800_blank` + aliases), HARMOS transform round-trip,
   Villa #2243 shift, 21-layer continuous `d_off` slab extraction, 3-px medial spine,
   air/crack mask, `.npz` ShardHarvester round-trip, and `TrainingRegionLogger.verify_log_file`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from vesuvius3d.data.harvest_shards import (
    CLASS_AIR_CRACK,
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    HarmosTransform,
    ShardHarvester,
    SlabExtractionConfig,
    ValidationLeakageError,
    apply_villa_2243_alignment_fix,
    assert_split_and_region_allowed,
    build_harvest_plan,
    compute_medial_centerline,
    extract_rectified_slab_sample,
)
from vesuvius3d.geometry.atlas_minih import (
    AtlasMiniHDecoder,
    AtlasMiniHInference,
    eigh_3x3_symmetric,
    standardise_ct,
)
from vesuvius3d.geometry.polarity import (
    SignedFiberHead,
    UmbilicusCurve,
    compute_polarity_probes,
    compute_signed_fiber_losses,
    estimate_umbilicus_from_crop,
    fibre_side_dir,
    fuse_triple_cue_polarity,
)
from vesuvius3d.geometry.sheet_extract import (
    extract_sheets_adaptive_heightfield,
    extract_sheets_mode_linking,
    select_adaptive_frames,
)
from vesuvius3d.reserved_guard import ReservedRegionViolationError, TrainingRegionLogger


# ---------------------------------------------------------------------------
# 1. AtlasMiniH & Cardano 3x3 Eigendecomposition Tests
# ---------------------------------------------------------------------------


def test_cardano_eigh_3x3_symmetric_matches_torch_eigh() -> None:
    rng = torch.Generator().manual_seed(2026)
    # Mix random PSD, strongly anisotropic, and near-rank-1 tensors
    a = torch.randn((512, 3, 3), generator=rng)
    mat = a @ a.transpose(-1, -2) + 0.05 * torch.eye(3)[None]
    # Add explicit rank-1 cases (exact nematic n n^T)
    vecs = torch.randn((128, 3), generator=rng)
    vecs = vecs / vecs.norm(dim=-1, keepdim=True)
    rank1 = vecs[:, :, None] * vecs[:, None, :]
    all_m = torch.cat((mat, rank1), dim=0)

    ev_ref, evec_ref = torch.linalg.eigh(all_m.double())
    ev_card, vmax_card = eigh_3x3_symmetric(
        all_m[:, 0, 0],
        all_m[:, 1, 1],
        all_m[:, 2, 2],
        all_m[:, 0, 1],
        all_m[:, 0, 2],
        all_m[:, 1, 2],
    )
    max_ev_err = float((ev_card.double() - ev_ref).abs().max().item())
    assert max_ev_err < 2e-5, f"Cardano eigenvalue max error too large: {max_ev_err}"

    # Check principal eigenvector alignment wherever top two eigenvalues are separated
    sep = (ev_ref[:, 2] - ev_ref[:, 1]) > 1e-3
    v_ref_top = evec_ref[:, :, 2].float()
    dots = (vmax_card.T[sep] * v_ref_top[sep]).sum(dim=-1).abs()
    assert float(dots.min().item()) > 0.9999, f"Eigenvector alignment dropped to {dots.min().item()}"


def test_atlas_minih_decoder_shapes_xyz_to_zyx_flip_and_nematic_tiling() -> None:
    torch.manual_seed(7)
    dec = AtlasMiniHDecoder()
    b, d, h, w = 1, 16, 16, 16
    ct = torch.randn(b, 1, d, h, w)
    tokens = torch.randn(b, 480, d // 8, h // 8, w // 8)
    skips = [
        torch.randn(b, 32, d, h, w),
        torch.randn(b, 64, d // 2, h // 2, w // 2),
        torch.randn(b, 128, d // 4, h // 4, w // 4),
    ]
    band_z, n_zyx, feats = dec(ct, tokens, skips, return_features=True, normal_order="zyx")
    _, n_xyz = dec(ct, tokens, skips, return_features=False, normal_order="xyz")

    assert band_z.shape == (1, 1, 16, 16, 16)
    assert n_zyx.shape == (1, 3, 16, 16, 16)
    assert feats.shape == (1, 32, 16, 16, 16)
    assert torch.allclose(n_zyx, n_xyz.flip(1), atol=1e-6)
    assert torch.allclose(n_zyx.norm(dim=1), torch.ones(1, 16, 16, 16), atol=1e-5)

    # Test antipodal-safe nematic tile blending: mock model flips normal sign on alternating tiles!
    class _AlternatingSignMockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.decoder = type("D", (), {"out_feat_channels": 32})()
            self.call_count = 0

        def forward(self, ct_batch: torch.Tensor, *, return_features: bool = True, normal_order: str = "zyx"):
            bs, t_d, t_h, t_w = ct_batch.shape
            band_logits = torch.full((bs, 1, t_d, t_h, t_w), 2.0, device=ct_batch.device)
            n = torch.zeros((bs, 3, t_d, t_h, t_w), device=ct_batch.device)
            # True axis is (0.0, 0.6, 0.8), alternating +1 and -1 sign across tiles!
            for i in range(bs):
                sgn = 1.0 if ((self.call_count + i) % 2 == 0) else -1.0
                n[i, 1] = sgn * 0.6
                n[i, 2] = sgn * 0.8
            self.call_count += bs
            feats_out = torch.ones((bs, 32, t_d, t_h, t_w), device=ct_batch.device) * 0.5
            return (band_logits, n, feats_out) if return_features else (band_logits, n)

    mock = _AlternatingSignMockModel()
    infer = AtlasMiniHInference(mock, tile_size=16, tile_stride=8, batch_size=2, use_amp=False)
    crop = np.full((24, 24, 24), 120, dtype=np.uint8)
    out = infer.predict_crop_256(crop, return_features=True)

    assert out.band_prob.shape == (24, 24, 24)
    assert out.normal_zyx.shape == (3, 24, 24, 24)
    assert out.feats_32.shape == (32, 24, 24, 24)
    # Even though overlapping tiles emitted opposite signs (+n and -n), nematic blending
    # MUST recover the exact axis (0, 0.6, 0.8) up to global sign with unit length!
    target = torch.tensor([0.0, 0.6, 0.8]).view(3, 1, 1, 1)
    cos_abs = (out.normal_zyx * target).sum(dim=0).abs()
    assert float(cos_abs.min().item()) > 0.9999
    assert float((out.feats_32 - 0.5).abs().max().item()) < 1e-5
    assert float((standardise_ct(torch.from_numpy(crop))).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 2. SignedFiberHead & Triple-Cue Polarity Tests
# ---------------------------------------------------------------------------


def test_signed_fiber_head_forward_backward_and_odd_symmetry_probes() -> None:
    torch.manual_seed(42)
    head = SignedFiberHead(feat_ch=32, hidden_ch=48, fiber_dim=4, use_fiber_aniso_probes=True)
    n_params = sum(p.numel() for p in head.parameters())
    assert 600_000 <= n_params <= 760_000, f"Expected compact ~0.68M head, got {n_params:,}"

    b, d, h, w = 1, 16, 16, 16
    ct_raw = torch.randn(b, 1, d, h, w) * 35.0 + 128.0
    feat = torch.randn(b, 32, d, h, w, requires_grad=True)
    n_raw = torch.randn(b, 3, d, h, w)
    n_zyx = n_raw / n_raw.norm(dim=1, keepdim=True).clamp_min(1e-6)
    band_prob = torch.rand(b, 1, d, h, w)

    # 1. Exact mathematical odd/even symmetry under n -> -n
    ct_std = standardise_ct(ct_raw)
    p_pos = compute_polarity_probes(ct_std, n_zyx)
    p_neg = compute_polarity_probes(ct_std, -n_zyx)

    assert torch.allclose(p_neg.dct_15, -p_pos.dct_15, atol=1e-5), "dct_15 must be strictly odd under n -> -n"
    assert torch.allclose(p_neg.dct_30, -p_pos.dct_30, atol=1e-5), "dct_30 must be strictly odd under n -> -n"
    assert torch.allclose(p_neg.daniso_15, -p_pos.daniso_15, atol=1e-5), "daniso_15 must be strictly odd under n -> -n"
    assert torch.allclose(p_neg.daniso_rv, -p_pos.daniso_rv, atol=1e-5), "daniso_rv must be strictly odd under n -> -n"
    assert torch.allclose(p_neg.lap_15, p_pos.lap_15, atol=1e-5), "lap_15 must be strictly even under n -> -n"
    assert torch.allclose(p_neg.aniso_hv, p_pos.aniso_hv, atol=1e-5), "aniso_hv must be strictly even under n -> -n"

    # 2. Full forward + composite loss backward pass
    out = head(feat, ct_raw, n_zyx, band_prob)
    assert out.signed_normal.shape == (b, 3, d, h, w)
    assert out.sign_logit.shape == (b, 1, d, h, w)
    assert out.fiber_embed.shape == (b, 4, d, h, w)

    gt_n = torch.zeros_like(n_zyx)
    gt_n[:, 2] = 1.0
    sheet_mask = (band_prob > 0.3).float()
    loss, stats = compute_signed_fiber_losses(
        out,
        ct_raw=ct_raw,
        normal_zyx=n_zyx,
        band_prob=band_prob,
        gt_normal_zyx=gt_n,
        sheet_mask=sheet_mask,
    )
    assert math.isfinite(float(loss.item()))
    assert stats["loss"] == pytest.approx(float(loss.item()))
    loss.backward()

    assert feat.grad is not None and torch.isfinite(feat.grad).all() and float(feat.grad.abs().sum().item()) > 0.0
    for name, p in head.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"


def test_fibre_side_dir_umbilicus_estimator_and_bayes_gate() -> None:
    # 1. Synthetic papyrus sheet at x=16 with normal +x:
    #    - At x > 16 (+n side, recto): horizontal fibers oscillating along Z (high E_v, low E_u)
    #    - At x < 16 (-n side, verso): vertical fibers oscillating along Y (high E_u, low E_v)
    d, h, w = 32, 32, 32
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    ct = np.full((d, h, w), 128.0, dtype=np.float32)
    ct[xx > 16] += 40.0 * np.sin(2.0 * np.pi * zz[xx > 16] / 4.0)
    ct[xx < 16] += 40.0 * np.sin(2.0 * np.pi * yy[xx < 16] / 4.0)
    ct_u8 = np.clip(ct, 0, 255).astype(np.uint8)

    nrm = torch.zeros((3, d, h, w), dtype=torch.float32)
    nrm[2] = 1.0  # +x normal
    band_mask = torch.zeros((d, h, w), dtype=torch.bool)
    band_mask[4:-4, 4:-4, 16] = True

    res_pos = fibre_side_dir(ct_u8, nrm, band_mask, sample_offset_vox=2.0)
    res_neg = fibre_side_dir(ct_u8, -nrm, band_mask, sample_offset_vox=2.0)
    assert res_pos.t6 > 1.0 and res_pos.recto_sign == 1.0 and res_pos.confident
    assert res_neg.t6 < -1.0 and res_neg.recto_sign == -1.0 and res_neg.confident

    # 2. CT-only umbilicus center recovery on concentric cylindrical wraps centered at (cy=20, cx=24)
    cy_true, cx_true = 20.0, 24.0
    r_grid = np.hypot(yy - cy_true, xx - cx_true)
    ct_cyl = np.clip(128.0 + 60.0 * np.sin(2.0 * np.pi * r_grid / 8.0), 10, 245).astype(np.uint8)
    cy_est, cx_est = estimate_umbilicus_from_crop(ct_cyl)
    assert abs(cy_est - cy_true) < 1.5 and abs(cx_est - cx_true) < 1.5

    # Verify UmbilicusCurve inward radial vector
    curve = UmbilicusCurve([0.0, 100.0], [20.0, 20.0], [24.0, 24.0])
    inw = curve.inward_radial_zyx(50.0, 20.0, 40.0)
    assert np.allclose(inw, [0.0, 0.0, -1.0], atol=1e-5)

    # 3. Smooth |cos(n, r_umb)| Bayes gate: >0.40 trusts umbilicus, <0.28 hands off to local cues
    # Four test voxels along axis: |cos| = 0.80, 0.40, 0.34, 0.15
    cos_vals = torch.tensor([0.80, 0.40, 0.34, 0.15], dtype=torch.float32)
    sin_vals = torch.sqrt(1.0 - cos_vals ** 2)
    n_test = torch.stack((torch.zeros_like(cos_vals), sin_vals, cos_vals), dim=0)  # (3, 4)
    inward = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)  # points +x -> cos = n_x > 0
    # Local fiber cues strongly vote NEGATIVE (disagreeing with umbilicus!)
    fused = fuse_triple_cue_polarity(
        n_test,
        inward_umb_zyx=inward,
        signed_fiber_logit=torch.full((4,), -3.0),
        fibre_t6=-4.0,
        autofocus_pol_logit=-2.0,
        umb_low=0.28,
        umb_high=0.40,
    )
    assert float(fused.umb_weight[0].item()) == pytest.approx(1.0)
    assert float(fused.umb_weight[1].item()) == pytest.approx(1.0)
    assert 0.0 < float(fused.umb_weight[2].item()) < 1.0
    assert float(fused.umb_weight[3].item()) == pytest.approx(0.0)
    # High |cos| voxels (>=0.40) trust umbilicus -> NOT flipped; low |cos| (0.15) hands off -> FLIPPED!
    assert not bool(fused.flip_mask[0].item())
    assert not bool(fused.flip_mask[1].item())
    assert bool(fused.flip_mask[3].item())


# ---------------------------------------------------------------------------
# 3. Sheet Extraction Tests (Mode-Linking + Adaptive Multi-Frame Height-Field)
# ---------------------------------------------------------------------------


def test_mode_linking_recovers_two_parallel_curved_sheets_10vx_apart_zero_merge() -> None:
    # Synthetic 64^3 volume with 2 parallel curved sheets spaced EXACTLY 10 vx apart along X,
    # PLUS a 3-voxel-wide vertical dropout gap on sheet 1 to test tangent-consistent bridging!
    d, h, w = 64, 64, 64
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    cy, cz = (h - 1) * 0.5, (d - 1) * 0.5

    # Gentle quadratic dome curvature (~4 vx bend across crop, 10 vx constant separation)
    curve_offset = 0.004 * ((yy - cy) ** 2 + 0.5 * (zz - cz) ** 2) - 2.0
    x_sheet1 = 26.0 + curve_offset
    x_sheet2 = 36.0 + curve_offset  # Exact 10.0 vx separation!

    sigma_band = 1.15
    band1 = np.exp(-0.5 * ((xx - x_sheet1) / sigma_band) ** 2)
    band2 = np.exp(-0.5 * ((xx - x_sheet2) / sigma_band) ** 2)

    # Punch a narrow vertical gap across sheet 1 (y in [30, 32]) so tangent bridging must reconnect it
    gap_mask = (yy >= 30) & (yy <= 32)
    band1 = np.where(gap_mask, 0.0, band1)

    band_prob = np.maximum(band1, band2).astype(np.float32)

    res = extract_sheets_mode_linking(
        band_prob,
        inward_zyx=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        width=56,
        lat_stride=2,
        peak_thresh=0.35,
        min_bridge_votes=2,
        min_area_frac=0.10,
    )

    assert len(res.sheets) == 2, f"Expected exactly 2 distinct sheets (zero merge!), got {len(res.sheets)} ({res.diagnostics})"
    s1, s2 = res.sheets[0], res.sheets[1]
    sep = s2.mean_height_w - s1.mean_height_w
    assert abs(sep - 10.0) < 0.6, f"Expected 10 vx separation between sheets, got {sep:.2f}"

    # Verify sub-voxel 3D accuracy against analytical curved sheets on all valid interior points
    for s_idx, (sheet, x_base) in enumerate(((s1, 26.0), (s2, 36.0))):
        pts = sheet.pts_zyx.numpy()
        vm = sheet.valid_mask.numpy()
        assert int(vm.sum()) > 500, f"Sheet {s_idx} valid area unexpectedly small: {vm.sum()}"
        pz, py, px = pts[vm, 0], pts[vm, 1], pts[vm, 2]
        x_expected = x_base + 0.004 * ((py - cy) ** 2 + 0.5 * (pz - cz) ** 2) - 2.0
        mae = float(np.abs(px - x_expected).mean())
        assert mae < 0.5, f"Sheet {s_idx} 3D recovery MAE too large: {mae:.3f} vx"


def test_mode_linking_adaptive_multiframe_recovers_orthogonal_hairpin_wraps() -> None:
    """Adaptive multi-frame mode-linking must peel two near-orthogonal sheets (>45 deg tilt)."""
    d, h, w = 64, 64, 64
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    sigma = 1.15
    # Sheet A sits in left half with normal along +X (x = 20)
    band_a = np.where(xx < 34, np.exp(-0.5 * ((xx - 20.0) / sigma) ** 2), 0.0)
    # Sheet B sits in right half with normal tilted 80 deg (near +Y, y = 40)
    band_b = np.where(xx >= 34, np.exp(-0.5 * ((yy - 40.0) / sigma) ** 2), 0.0)
    band_prob = np.maximum(band_a, band_b).astype(np.float32)

    nrm = np.zeros((3, d, h, w), dtype=np.float32)
    nrm[2, :, :, :34] = 1.0  # +X normal in left half
    nrm[1, :, :, 34:] = 1.0  # +Y normal in right half

    res_single = extract_sheets_mode_linking(
        band_prob,
        normal_zyx=torch.from_numpy(nrm),
        width=56,
        lat_stride=2,
        peak_thresh=0.35,
        min_area_frac=0.04,
        adaptive_frames=False,
    )
    res_multi = extract_sheets_mode_linking(
        band_prob,
        normal_zyx=torch.from_numpy(nrm),
        width=56,
        lat_stride=2,
        peak_thresh=0.35,
        min_area_frac=0.04,
        adaptive_frames=True,
    )
    assert res_single.diagnostics["num_frames"] == 1
    assert res_multi.diagnostics["num_frames"] >= 2
    assert res_multi.diagnostics["spread_deg"] > 60.0
    # Verify both near-X and near-Y sheets are recovered in multi-frame mode
    mean_nrms = [sh.normals_zyx[sh.valid_mask].mean(dim=0).abs().numpy() for sh in res_multi.sheets]
    has_x_sheet = any(mn[2] > 0.7 for mn in mean_nrms)
    has_y_sheet = any(mn[1] > 0.7 for mn in mean_nrms)
    assert has_x_sheet and has_y_sheet, f"Expected both X and Y sheets recovered, got {mean_nrms}"


def test_adaptive_heightfield_frame_selection_and_non_crossing() -> None:
    # 1. Flat wrap (spread ~ 0 deg) -> selects 1 frame
    n_flat = torch.zeros((3, 16, 16, 16), dtype=torch.float32)
    n_flat[2] = 1.0
    conf = torch.ones((16, 16, 16), dtype=torch.float32)
    frames_1, spread_1 = select_adaptive_frames(n_flat, conf, inward_zyx=[0.0, 0.0, 1.0])
    assert len(frames_1) == 1 and spread_1 < 5.0

    # 2. Tightly curved wrap (azimuth varies from -40 deg to +40 deg -> spread ~ 72 deg > 30 deg) -> 2 frames
    theta = torch.linspace(-math.radians(40), math.radians(40), 16).view(1, 16, 1).expand(16, 16, 16)
    n_curved = torch.stack((torch.zeros_like(theta), torch.sin(theta), torch.cos(theta)), dim=0)
    frames_2, spread_2 = select_adaptive_frames(n_curved, conf, inward_zyx=[0.0, 0.0, 1.0])
    assert len(frames_2) == 2 and spread_2 > 30.0

    # 3. Hairpin / highly wrapped crop (-70 deg to +70 deg -> spread > 105 deg) -> 3 frames
    theta3 = torch.linspace(-math.radians(70), math.radians(70), 16).view(1, 16, 1).expand(16, 16, 16)
    n_hairpin = torch.stack((torch.zeros_like(theta3), torch.sin(theta3), torch.cos(theta3)), dim=0)
    frames_3, spread_3 = select_adaptive_frames(n_hairpin, conf, inward_zyx=[0.0, 0.0, 1.0])
    assert len(frames_3) == 3 and spread_3 > 105.0

    # 4. End-to-end adaptive height-field extraction with neural normal mixing
    d, h, w = 48, 48, 48
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    ct = np.clip(128.0 + 70.0 * np.cos(2.0 * np.pi * xx / 10.0), 10, 245).astype(np.uint8)
    n_nn = torch.zeros((3, d, h, w), dtype=torch.float32)
    n_nn[2] = 1.0
    b_nn = torch.ones((d, h, w), dtype=torch.float32)
    res = extract_sheets_adaptive_heightfield(
        ct,
        inward_zyx=[0.0, 0.0, 1.0],
        neural_normal_zyx=n_nn,
        neural_band_prob=b_nn,
        mix_neural=0.5,
        step=8,
        grid=8,
        iters=3,
        cg_iters=15,
    )
    assert res.diagnostics["num_frames"] == 1
    assert len(res.sheets) >= 3
    # Verify monotonic non-crossing ordering across height stack
    heights = [s.mean_height_w for s in res.sheets]
    assert all(heights[i] < heights[i + 1] for i in range(len(heights) - 1))


# ---------------------------------------------------------------------------
# 4. Harvest Shards: Firewalls, HARMOS, Supervision Targets & Round-Trip Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_scroll",
    [
        "PHerc0841",
        "0841",
        "PHerc. 841",
        "PHerc1447",
        "1447",
        "PHerc0846A",
        "846a",
        "PHerc0846B",
        "PHerc0211",
        "PHerc0306B",
        "PHerc0800_blank",
    ],
)
def test_harvest_firewall_rejects_held_out_validation_scrolls_in_train(bad_scroll: str) -> None:
    with pytest.raises(ValidationLeakageError):
        assert_split_and_region_allowed(
            scroll=bad_scroll,
            volume_id="20250821151531",
            z0=100,
            z1=356,
            split="train",
        )


def test_harvest_firewall_rejects_reserved_z_and_pherc0800_blank_band() -> None:
    # 1. Eligible original volume crossing z_reserved_start -> ReservedRegionViolationError
    with pytest.raises(ReservedRegionViolationError):
        assert_split_and_region_allowed(
            scroll="PHerc0125",
            volume_id="20250821151825",
            z0=13500,
            z1=13756,
            margin_z=256,  # 13756 + 256 = 14012 > 13893!
            split="train",
        )

    # 2. Eligible vctomo 20261223* volume crossing HARMOS safe_cut (PHerc0268 safe_cut=9810)
    with pytest.raises(ReservedRegionViolationError):
        assert_split_and_region_allowed(
            scroll="PHerc0268",
            volume_id="20261223214137",
            z0=9600,
            z1=9811,
            margin_z=0,
            split="train",
        )

    # 3. Hard negative with margin_z=512 near boundary -> rejected
    with pytest.raises(ReservedRegionViolationError):
        assert_split_and_region_allowed(
            scroll="PHerc0257",
            volume_id="20250821151750",
            z0=12000,
            z1=12256,
            margin_z=512,  # 12256 + 512 = 12768 > 12581
            split="train",
        )

    # 4. PHerc0800 blank-control z-band excluded from train even though below z_reserved_start=16198
    with pytest.raises(ValidationLeakageError):
        assert_split_and_region_allowed(
            scroll="PHerc0800",
            volume_id="20250521135224",
            z0=12000,
            z1=12256,
            margin_z=32,
            split="train",
        )

    # 5. PHerc0800 lower clean hard-negatives well below blank band and reserved third -> ALLOWED!
    rec = assert_split_and_region_allowed(
        scroll="PHerc0800",
        volume_id="20250521135224",
        z0=2000,
        z1=2256,
        margin_z=512,
        split="train",
    )
    assert rec["scroll"] == "PHerc0800"

    # 6. Validation split allows non-reserved PHerc0841 & PHerc1447, still blocks PHerc1447 reserved third!
    assert_split_and_region_allowed("PHerc0841", "20250821151531", 1000, 1256, split="val")
    assert_split_and_region_allowed("PHerc1447", "20250521151220", 11000, 11256, split="val")
    with pytest.raises(ReservedRegionViolationError):
        assert_split_and_region_allowed("PHerc1447", "20250521151220", 16000, 16256, split="val")


def test_harvest_plan_validates_all_four_clean_sources() -> None:
    plan = build_harvest_plan(
        ["phasesnap", "vctomo_harmos", "reader_v2_ink9", "hard_negatives"],
        split="train",
    )
    assert plan["guard_verified"] is True
    assert "PHerc0841" not in plan["sources"]["phasesnap"]["scrolls"]
    assert plan["sources"]["phasesnap"]["total_segments"] == 24
    assert set(plan["sources"]["vctomo_harmos"]["volumes"].keys()) == {
        "PHerc0009B",
        "PHerc0139",
        "PHerc0343P",
        "PHerc0814",
    }
    for sc, entry in plan["sources"]["hard_negatives"].items():
        assert entry["allowed_z_range"][1] + entry["margin_z"] <= entry["z_reserved_start"]


def test_harmos_transform_and_villa_2243_and_slab_harvester_end_to_end(tmp_path: Path) -> None:
    # 1. HARMOS round-trip accuracy
    spec = {
        "affine": [
            [1.0, 0.0, 0.0, 1.5],
            [0.0, 1.0, 0.0, -2.5],
            [0.0, 0.0, 0.9967, 40.0],
        ],
        "missing_slices_in_old": [5000],
    }
    ht = HarmosTransform(spec)
    pts_old = np.array([[1000.0, 200.0, 300.0], [8000.0, 400.0, 500.0]], dtype=np.float32)
    pts_new = ht.old_zyx_to_new_zyx(pts_old)
    pts_back = ht.new_zyx_to_old_zyx(pts_new)
    assert np.allclose(pts_back, pts_old, atol=1e-3)

    # 2. Villa #2243 alignment shift check
    m = np.zeros((16, 16), dtype=np.uint8)
    m[8, 8] = 1
    shifted = apply_villa_2243_alignment_fix(m, shift_yx=(-2.0, -2.0))
    assert shifted[6, 6] == 1 and shifted[8, 8] == 0

    # 3. Synthetic 40x32x32 CT volume with bright sheet at z=20 and dark crack at y=4..6
    ct = np.full((40, 32, 32), 140, dtype=np.uint8)
    ct[20, :, :] = 230  # Peak exactly at z = 20
    ct[:, 4:7, :] = 20  # Dark air-gap/crack band

    h_sz, w_sz = 24, 24
    yy, xx = np.meshgrid(np.arange(4, 4 + h_sz), np.arange(4, 4 + w_sz), indexing="ij")
    pts_zyx = np.stack((np.full((h_sz, w_sz), 20.0), yy.astype(np.float32), xx.astype(np.float32)), axis=-1)
    normals_zyx = np.zeros_like(pts_zyx)
    normals_zyx[..., 0] = 1.0  # +z normal

    ink_2d = np.zeros((h_sz, w_sz), dtype=np.uint8)
    ink_2d[10:17, 6:18] = 1  # Thick 7-px horizontal stroke

    # Extract with explicit opt-in jitter d_off = +2.5 vx -> peak at z=20 should sit at layer index 10 - 2.5 = 7.5!
    sample = extract_rectified_slab_sample(
        ct,
        pts_zyx,
        normals_zyx,
        scroll="PHerc0139",
        volume_id="20250728140407",
        ink_mask_2d=ink_2d,
        volume_ssr=ct,
        d_off=2.5,
        config=SlabExtractionConfig(num_layers=21, d_off_min=-6.0, d_off_max=6.0, medial_width_px=3),
        source="phasesnap",
        recon_type="nabu_2025",
        split="train",
    )
    assert sample.ct_nat.shape == (21, h_sz, w_sz)
    assert sample.ct_ssr is not None and sample.ct_ssr.shape == (21, h_sz, w_sz)
    assert sample.d_off == pytest.approx(2.5)
    # Peak in ct_nat at clean papyrus pixel (12, 12): sampled at z = 20 + (k - 10 + 2.5) -> z=20 when k=7.5 -> k=7 & 8 peak!
    prof = sample.ct_nat[:, 12, 12].astype(np.float32)
    assert int(np.argmax(prof)) in (7, 8)
    assert prof[7] > 180 and prof[8] > 180

    # Verify 4-class mask + 3-px medial spine strictly inside ink
    assert int((sample.ink_mask == CLASS_INK).sum()) == int(ink_2d.sum())
    assert int((sample.ink_mask == CLASS_AIR_CRACK).sum()) > 0  # Dark crack band flagged!
    assert int((sample.ink_mask == CLASS_SHEET_BG).sum()) > 0
    assert int(sample.centerline.sum()) > 0
    assert np.all(sample.centerline[sample.ink_mask != CLASS_INK] == 0)
    # Medial spine must be strictly thinner than the 7-px thick stroke!
    assert int(sample.centerline.sum()) < int(ink_2d.sum())
    # Also verify standalone compute_medial_centerline on empty input
    assert int(compute_medial_centerline(np.zeros((8, 8), dtype=np.uint8)).sum()) == 0

    # 4. ShardHarvester `.npz` round-trip + TrainingRegionLogger disclosure audit
    harvester = ShardHarvester(tmp_path, split="train", max_gb=1.0, samples_per_shard=2)
    assert harvester.add_sample(sample) is True
    summary = harvester.finalize()
    assert summary["total_samples"] == 1
    assert summary["num_shards"] == 1
    assert summary["csv_audit_rows"] == 1
    assert summary["jsonl_audit_rows"] == 1

    shard_npz = np.load(tmp_path / "shards_train" / "shard_00000.npz")
    for required_key in ("ct_nat", "ct_ssr", "ink_mask", "centerline", "valid_mask", "d_off", "scroll"):
        assert required_key in shard_npz
    assert shard_npz["ct_nat"].shape == (1, 21, h_sz, w_sz)
    assert shard_npz["ink_mask"].dtype == np.uint8
    assert str(shard_npz["scroll"][0]) == "PHerc0139"

    # Re-verify disclosure log externally
    ver = TrainingRegionLogger.verify_log_file(summary["manifest_csv"])
    assert ver["verified_rows"] == 1 and ver["violations"] == 0
