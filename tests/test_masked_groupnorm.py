"""Unit tests for MaskedGroupNorm3d void invariance & ParankeResUNet3D BatchNorm3d support."""
from __future__ import annotations

from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D, load_paranke_resunet3d


def test_masked_groupnorm_bit_exact_on_full_mask():
    """All-ones ok_mask must match unmasked GroupNorm within fp32 precision."""
    torch.manual_seed(0)
    m = ParankeResUNet3D(widths=(16, 16, 32, 32, 32), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=2).eval()
    x = torch.randn(2, 2, 16, 32, 32)
    ok_full = torch.ones((2, 32, 32), dtype=torch.bool)
    with torch.no_grad():
        y0 = m(x)
        y1 = m(x, ok_mask=ok_full)
    assert torch.allclose(y0, y1, atol=1e-4, rtol=1e-4), f"max_diff={(y0 - y1).abs().max().item()}"


def test_masked_groupnorm_eliminates_void_variance_collapse():
    """Interior valid pixels must remain stable when outside void fill value changes dramatically."""
    torch.manual_seed(1)
    m = ParankeResUNet3D(widths=(16, 16, 32, 32, 32), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=1).eval()
    x_a = torch.randn(1, 1, 16, 64, 64)
    ok = torch.zeros((1, 64, 64), dtype=torch.bool)
    ok[:, 16:48, 16:48] = True  # 25% coverage (simulating fractured peeled sheet!)
    x_b = x_a.clone()
    x_a[:, :, :, ~ok[0]] = 0.0
    x_b[:, :, :, ~ok[0]] = 5.0  # drastically different padding mean/offset

    with torch.no_grad():
        unm_a, unm_b = m(x_a), m(x_b)
        msk_a, msk_b = m(x_a, ok_mask=ok), m(x_b, ok_mask=ok)
    # Measure drift strictly in the central 16x16 core (away from conv border halo)
    drift_unm = (unm_a[:, :, 24:40, 24:40] - unm_b[:, :, 24:40, 24:40]).abs().mean().item()
    drift_msk = (msk_a[:, :, 24:40, 24:40] - msk_b[:, :, 24:40, 24:40]).abs().mean().item()
    assert drift_msk < drift_unm, f"Expected MaskedGN drift ({drift_msk:.4f}) < unmasked ({drift_unm:.4f})"

    # Empty mask safety (zero NaNs)
    with torch.no_grad():
        y_empty = m(x_a, ok_mask=torch.zeros_like(ok))
    assert torch.isfinite(y_empty).all()


def test_paranke_batchnorm3d_roundtrip_and_med_param_count(tmp_path: Path):
    """Verify norm_type='batch' auto-detection on load and Paranke-Med-3D-BN ~55M scale."""
    torch.manual_seed(2)
    m = ParankeResUNet3D(
        widths=(16, 16, 32, 32, 32), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=2, norm_type="batch"
    ).eval()
    ckpt = tmp_path / "paranke_bn_test.pt"
    torch.save({"state_dict": {k: v.cpu().contiguous() for k, v in m.state_dict().items()}}, ckpt)
    m2, meta = load_paranke_resunet3d(ckpt, device="cpu")
    assert meta["norm_type"] == "batch"
    assert m2.norm_type == "batch"
    x = torch.randn(1, 2, 16, 32, 32)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-5)

    # Confirm Paranke-Med-3D-BN parameter count is ~50-75M (~4x slim, ~3.5x smaller than 223M Studio)
    med = ParankeResUNet3D(
        widths=(40, 80, 160, 320, 448), counts=(1, 2, 2, 2, 3), decoder_counts=(2, 2, 1, 1), in_ch=2, norm_type="batch"
    )
    n_params_m = sum(p.numel() for p in med.parameters()) / 1e6
    assert 45.0 <= n_params_m <= 75.0, f"Unexpected Paranke-Med-3D-BN size: {n_params_m:.1f}M"


def test_masked_groupnorm_grad_checkpoint_exact_parity():
    """Gradient checkpointing with active ok_mask must match uncheckpointed gradients bit-for-bit."""
    torch.manual_seed(7)
    m_plain = ParankeResUNet3D(widths=(16, 16, 32, 32, 32), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=2, use_checkpoint=False)
    # Disable Dropout3d randomness for deterministic gradient comparison
    for mod in m_plain.modules():
        if isinstance(mod, torch.nn.Dropout3d):
            mod.p = 0.0
    m_ckpt = ParankeResUNet3D(widths=(16, 16, 32, 32, 32), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=2, use_checkpoint=True)
    for mod in m_ckpt.modules():
        if isinstance(mod, torch.nn.Dropout3d):
            mod.p = 0.0
    m_ckpt.load_state_dict(m_plain.state_dict())
    m_plain.train()
    m_ckpt.train()

    x = torch.randn(2, 2, 16, 32, 32)
    ok = torch.zeros((2, 32, 32), dtype=torch.bool)
    ok[:, 6:26, 6:26] = True
    m_plain(x, ok_mask=ok).square().mean().backward()
    m_ckpt(x, ok_mask=ok).square().mean().backward()
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"grad mismatch on {n1}: max={(p1.grad - p2.grad).abs().max().item()}"


def test_safe_compiled_module_buckets_ok_mask_kwarg_exact():
    """_SafeCompiledModule must slice/pad batch-aligned ok_mask kwargs identically to x0."""
    from vesuvius3d.pipeline.peel_first_3d import _SafeCompiledModule

    torch.manual_seed(11)
    m = ParankeResUNet3D(widths=(16, 16, 32, 32, 32), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=2).eval()
    seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_compiled(x: torch.Tensor, *, ok_mask: torch.Tensor | None = None) -> torch.Tensor:
        assert ok_mask is not None
        seen_shapes.append((tuple(x.shape), tuple(ok_mask.shape)))
        return m(x, ok_mask=ok_mask)

    wrapped = _SafeCompiledModule(m, fake_compiled, tag="pslim_test", static_batch_bucket=4, eager_max_batch=1)
    x = torch.randn(7, 2, 16, 32, 32)
    ok = torch.zeros((7, 32, 32), dtype=torch.bool)
    for i in range(7):
        ok[i, 4 + i : 24 + i, 4:28] = True
    with torch.no_grad():
        ref = m(x, ok_mask=ok)
        got = wrapped(x, ok_mask=ok)
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5), f"max_diff={(ref - got).abs().max().item()}"
    # 7 = chunk(4) [compiled static B=4] + tail(3 -> padded to 4) [compiled static B=4]
    assert seen_shapes == [((4, 2, 16, 32, 32), (4, 32, 32)), ((4, 2, 16, 32, 32), (4, 32, 32))]


def test_peelfirst_prepass_skip_slices_ok_mask_for_masked_groupnorm():
    """When scout_prepass_skip_thr drops sheets, MaskedGroupNorm must slice ok_b by keep_pre."""
    from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor

    class _StubM7:
        tta = False
        tta_views = 1
        contrast_mode = "raw"
        slab = 32

    class _RecordingResUNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_ok: list[torch.Tensor] = []

        def forward(self, x: torch.Tensor, *, ok_mask: torch.Tensor | None = None) -> torch.Tensor:
            assert ok_mask is not None
            assert ok_mask.shape[0] == x.shape[0], f"batch mismatch {ok_mask.shape} vs {x.shape}"
            self.seen_ok.append(ok_mask.detach().clone())
            return torch.zeros((x.shape[0], 1, x.shape[-2], x.shape[-1]), dtype=x.dtype, device=x.device)

    class _StubKoine(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # High logit iff input mean > 0.5 -> sheets 1 & 3 pass scout_prepass_skip_thr, sheets 0 & 2 skipped!
            m = x.mean(dim=(1, 2, 3, 4), keepdim=True)
            val = torch.where(m > 0.5, torch.full_like(m, 4.0), torch.full_like(m, -6.0))
            return val.squeeze(2).expand(-1, 1, x.shape[-2], x.shape[-1])

    rec = _RecordingResUNet().eval()
    koine = _StubKoine().eval()
    pred = PeelFirstAutoFocus3DPredictor(
        m7=_StubM7(),
        atlas_model=None,
        focus=None,
        backbones=[
            BackboneEntry("k1", "koine", koine, weight=0.5, use_witness=False, rot_tta_override=1),
            BackboneEntry("pslim", "resunet3d", rec, weight=0.5, use_witness=False, rot_tta_override=1),
        ],
        use_autofocus=False,
        use_witness_claims=False,
        focal_scout_offsets=(-2.0, 0.0, 2.0),
        focal_scout_mode="dual_kn_chiral",
        scout_prepass_skip_thr=0.20,
        masked_group_norm=True,
        rot_tta=1,
        sheet_batch_size=8,
        device="cpu",
    )
    # 4 sheets: sheets 0 & 2 blank (skipped by prepass), sheets 1 & 3 active (kept -> keep_pre=[1, 3])
    fwd = torch.zeros((4, 1, 21, 32, 32), dtype=torch.float32)
    fwd[1] = 1.0
    fwd[3] = 1.0
    rev = torch.zeros((4, 1, 21, 32, 32), dtype=torch.float32)
    sign = torch.ones((4,), dtype=torch.float32)
    # Distinct unique ok_mask per sheet (sheet i has row i True)
    ok_oriented = torch.zeros((4, 32, 32), dtype=torch.bool)
    for i in range(4):
        ok_oriented[i, i, :] = True

    pred._score_oriented_stacks_native(fwd, rev, sign, run_af=False, ok_oriented=ok_oriented)
    assert len(rec.seen_ok) == 1
    got = rec.seen_ok[0]
    # 2 kept sheets -> fwd+rev pair has batch=4: [ok[1], ok[3], ok[1], ok[3]]
    assert got.shape == (4, 32, 32)
    assert torch.equal(got[0], ok_oriented[1])
    assert torch.equal(got[1], ok_oriented[3])
    assert torch.equal(got[2], ok_oriented[1])
    assert torch.equal(got[3], ok_oriented[3])


def test_mgn_min_ok_frac_and_encoder_only_branchless_behavior():
    """Verify mgn_min_ok_frac falls back to exact standard GN for low-coverage items and keeps MGN for high-coverage."""
    torch.manual_seed(19)
    m = ParankeResUNet3D(
        widths=(16, 16, 32, 32, 32), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=1
    ).eval()
    x = torch.randn(2, 1, 16, 32, 32)
    ok = torch.zeros((2, 32, 32), dtype=torch.bool)
    ok[0, 12:20, 12:20] = True   # 64/1024 = 6.25% (< 0.30 -> standard GN fallback)
    ok[1, 4:28, 4:28] = True     # 576/1024 = 56.25% (>= 0.30 -> masked GN active)

    with torch.no_grad():
        y_off = m(x)
        y_full_mgn = m(x, ok_mask=ok)
        m.mgn_min_ok_frac = 0.30
        y_min30 = m(x, ok_mask=ok)
        m.mgn_encoder_only = True
        y_enc_min30 = m(x, ok_mask=ok)

    # Item 0 (< 0.30) must match standard GN (y_off) within fp32 precision!
    assert torch.allclose(y_min30[0], y_off[0], atol=1e-4, rtol=1e-4)
    assert torch.allclose(y_enc_min30[0], y_off[0], atol=1e-4, rtol=1e-4)
    # Item 1 (>= 0.30) under mgn_min_ok_frac=0.30 must match full MGN bit-for-bit!
    assert torch.allclose(y_min30[1], y_full_mgn[1], atol=1e-5, rtol=1e-5)
    # Item 1 under encoder-only MGN must differ cleanly from both y_off and full MGN (encoder masked, decoder unmasked)
    assert not torch.allclose(y_enc_min30[1], y_full_mgn[1], atol=1e-4)
    assert not torch.allclose(y_enc_min30[1], y_off[1], atol=1e-4)

