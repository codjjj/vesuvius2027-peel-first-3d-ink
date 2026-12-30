"""Unit tests for Wave-19 Surgery #2A: 2-ch `ParankeResUNet3D`, grad checkpointing, `SplitDualInConv3d(new_ch_idx=0)`, and `PeelFirst` 16-plane parity."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.train_nestor_af_lpai import (
    KDTeacherSpec,
    SplitDualInConv3d,
    _find_stem_conv_param,
    compute_dual_stem_rms,
    export_nestor_safetensors,
    fuse_split_dual_conv_in_state_dict,
    parse_args,
    select_teacher_input,
    set_grad_checkpoint,
    unfuse_split_dual_conv_in_state_dict,
    wrap_backbone_split_dual_conv3d,
)
from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor
from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.paranke_resunet3d import (
    ParankeResBlock3D,
    ParankeResUNet3D,
    load_paranke_resunet3d,
)


_TINY_WIDTHS = (4, 8, 16, 32, 32)


def _make_tiny_paranke(*, in_ch: int = 1, use_checkpoint: bool = False, seed: int = 17) -> ParankeResUNet3D:
    torch.manual_seed(seed)
    mdl = ParankeResUNet3D(deeper=False, widths=_TINY_WIDTHS, in_ch=in_ch, use_checkpoint=use_checkpoint)
    mdl.eval()
    return mdl


def test_paranke_1ch_to_2ch_zero_init_expansion_bit_exact_parity(tmp_path: Path) -> None:
    """Verify 1->2 expansion copies pretrained `raw_ct200` into `ch1` and zero-inits `ch0` (`fast_mad`) with <1e-6 parity."""
    save_file = pytest.importorskip("safetensors.torch").save_file

    m1_orig = _make_tiny_paranke(in_ch=1, seed=11)
    st_path = tmp_path / "paranke_1ch.safetensors"
    pt_path = tmp_path / "paranke_1ch.pt"
    save_file({k: v.detach().cpu().contiguous() for k, v in m1_orig.state_dict().items()}, str(st_path))
    torch.save({"ema_state_dict": m1_orig.state_dict()}, pt_path)

    for ckpt_p in (st_path, pt_path):
        m1, meta1 = load_any_compliant_backbone(ckpt_p, device="cpu", in_ch=1, strict=True)
        assert isinstance(m1, ParankeResUNet3D) and m1.in_ch == 1
        assert meta1["arch"] == "paranke_resunet3d"
        assert meta1["in_ch"] == 1
        assert meta1["input_norm"] == "raw_ct200"
        assert meta1["input_depth"] == 16
        assert meta1["zero_init_expanded"] is False
        assert meta1["new_ch_idx"] == 1

        m2, meta2 = load_any_compliant_backbone(ckpt_p, device="cpu", in_ch=2, strict=True)
        assert isinstance(m2, ParankeResUNet3D) and m2.in_ch == 2
        assert meta2["arch"] == "paranke_resunet3d"
        assert meta2["in_ch"] == 2
        assert meta2["input_norm"] == "dual_mad_raw200"
        assert meta2["input_depth"] == 16
        assert meta2["zero_init_expanded"] is True
        assert meta2["new_ch_idx"] == 0

        # CRITICAL channel order: ch0 (`fast_mad`) == 0, ch1 (`raw_ct200`) == pretrained 1-ch weight!
        assert torch.equal(m2.stem.weight[:, 0:1], torch.zeros_like(m1.stem.weight))
        assert torch.equal(m2.stem.weight[:, 1:2], m1.stem.weight)

        # Bit-exact step-0 parity even with huge random ch0 (`fast_mad`) noise on both 16-plane and 17-plane inputs!
        torch.manual_seed(99)
        for depth in (16, 17):
            raw_ct200 = torch.rand((2, 1, depth, 16, 16), dtype=torch.float32) * 0.78
            fast_mad_huge = torch.randn((2, 1, depth, 16, 16), dtype=torch.float32) * 50.0
            x_dual = torch.cat((fast_mad_huge, raw_ct200), dim=1)
            with torch.inference_mode():
                y1 = m1(raw_ct200)
                y2 = m2(x_dual)
            assert y1.shape == (2, 1, 16, 16) and y2.shape == (2, 1, 16, 16)
            max_diff = float((y1 - y2).abs().max().item())
            assert max_diff < 1.0e-6, f"Step-0 1->2 expansion drift ({ckpt_p.name}, D={depth}): {max_diff}"

    # Fail-closed checks: unsupported in_ch, shrinking 2-ch -> 1-ch, and wrong channel input
    with pytest.raises(ValueError, match="in_ch"):
        ParankeResUNet3D(widths=_TINY_WIDTHS, in_ch=3)
    with pytest.raises(ValueError, match="in_ch"):
        load_paranke_resunet3d(st_path, in_ch=3)
    p2_path = tmp_path / "paranke_2ch.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in m2.state_dict().items()}, str(p2_path))
    with pytest.raises(ValueError, match="shrink"):
        load_paranke_resunet3d(p2_path, in_ch=1)
    with pytest.raises(ValueError, match="in_ch=2"):
        m2(torch.zeros((1, 1, 16, 16, 16)))


def test_split_dual_in_conv3d_paranke_new_ch0_forward_backward_step_and_fuse_roundtrip(tmp_path: Path) -> None:
    """Verify `SplitDualInConv3d(new_ch_idx=0)` on `ParankeResUNet3D.stem`: step-0 parity, grad/step, fuse/unfuse, and export/reload."""
    save_file = pytest.importorskip("safetensors.torch").save_file

    m1 = _make_tiny_paranke(in_ch=1, seed=23)
    st1 = tmp_path / "paranke_base_1ch.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in m1.state_dict().items()}, str(st1))

    m2, meta = load_any_compliant_backbone(st1, device="cpu", in_ch=2, strict=True)
    assert isinstance(m2, ParankeResUNet3D)
    assert _find_stem_conv_param(m2) is m2.stem.weight

    split, path = wrap_backbone_split_dual_conv3d(m2, ch1_scale=4.0, new_ch_idx=meta["new_ch_idx"])
    assert path == "stem"
    assert isinstance(split, SplitDualInConv3d)
    assert split.new_ch_idx == 0
    assert split.new_conv is split.conv_ch0
    assert split.base_conv is split.conv_ch1

    rms0 = compute_dual_stem_rms(m2)
    assert rms0["ch0_rms"] == 0.0
    assert rms0["ch1_rms"] > 0.0
    assert rms0["new_ch_idx"] == 0
    assert rms0["new_ch_ratio"] == 0.0

    # Step-0 forward parity against 1-ch pretrained model
    torch.manual_seed(5)
    raw_ct200 = torch.rand((2, 1, 16, 16, 16), dtype=torch.float32) * 0.75
    fast_mad_x = torch.randn((2, 1, 16, 16, 16), dtype=torch.float32)
    x_dual = torch.cat((fast_mad_x, raw_ct200), dim=1)
    with torch.inference_mode():
        assert float((m2(x_dual) - m1(raw_ct200)).abs().max().item()) < 1.0e-6

    # Optimize ONLY `split.new_conv.weight` (`conv_ch0`) while keeping `conv_ch1` untouched!
    w1_before = split.conv_ch1.weight.detach().clone()
    opt = torch.optim.SGD([split.new_conv.weight], lr=0.25)
    m2.train()
    opt.zero_grad(set_to_none=True)
    loss = m2(x_dual).square().mean()
    loss.backward()
    assert split.new_conv.weight.grad is not None
    assert float(split.new_conv.weight.grad.abs().sum().item()) > 0.0
    opt.step()

    assert torch.equal(split.conv_ch1.weight, w1_before)
    fused_w = split.fuse_weight()
    assert torch.allclose(fused_w[:, 0:1], split.conv_ch0.weight * 4.0, atol=1.0e-6)
    assert torch.equal(fused_w[:, 1:2], w1_before)
    rms1 = compute_dual_stem_rms(m2)
    assert rms1["ch0_rms"] > 0.0 and rms1["new_ch_ratio"] > 0.0

    # Fuse <-> Unfuse state dict roundtrip preserves ch1_scale=4.0 on ch0 (NOT ch1!)
    sd_raw = {k: v.detach().clone() for k, v in m2.state_dict().items()}
    sd_fused = fuse_split_dual_conv_in_state_dict(sd_raw, m2)
    assert "stem.weight" in sd_fused and "stem.conv_ch0.weight" not in sd_fused
    assert torch.allclose(sd_fused["stem.weight"], fused_w, atol=1.0e-6)
    sd_unfused = unfuse_split_dual_conv_in_state_dict(sd_fused, m2)
    assert torch.allclose(sd_unfused["stem.conv_ch0.weight"], sd_raw["stem.conv_ch0.weight"], atol=1.0e-6)
    assert torch.allclose(sd_unfused["stem.conv_ch1.weight"], sd_raw["stem.conv_ch1.weight"], atol=1.0e-6)

    # Export clean drop-in safetensors & reload via load_any_compliant_backbone -> bit-exact parity!
    m2.eval()
    with torch.inference_mode():
        y_pre_export = m2(x_dual)
    exp_path = tmp_path / "best_paranke_dual.safetensors"
    n_keys = export_nestor_safetensors(
        m2, "paranke_resunet3d", exp_path, in_ch=2, input_norm="dual_mad_raw200"
    )
    assert n_keys == len(sd_fused)
    m2_reloaded, meta_rel = load_any_compliant_backbone(exp_path, device="cpu", strict=True)
    assert isinstance(m2_reloaded, ParankeResUNet3D) and m2_reloaded.in_ch == 2
    assert meta_rel["input_norm"] == "dual_mad_raw200"
    assert meta_rel["input_depth"] == 16
    assert meta_rel["zero_init_expanded"] is False
    assert meta_rel["new_ch_idx"] == 0
    assert meta_rel["safetensors_metadata"]["input_depth"] == "16"
    with torch.inference_mode():
        y_reloaded = m2_reloaded(x_dual)
    assert float((y_pre_export - y_reloaded).abs().max().item()) < 1.0e-6

    # Also verify CLI --grad-checkpoint flag wiring & backbone.-prefixed .pt reload
    cfg_cli = parse_args(["--init-ckpt", "a", "--val-dir", "b", "--out-dir", "c", "--train-dir", "d", "--grad-checkpoint"])
    assert cfg_cli.grad_checkpoint is True
    cfg_def = parse_args(["--init-ckpt", "a", "--val-dir", "b", "--out-dir", "c", "--train-dir", "d"])
    assert cfg_def.grad_checkpoint is False
    wrapped_pt = tmp_path / "train_best.pt"
    torch.save(
        {"ema_state_dict": {f"backbone.{k}": v for k, v in m2_reloaded.state_dict().items()}},
        wrapped_pt,
    )
    m2_pt, meta_pt = load_any_compliant_backbone(wrapped_pt, device="cpu", strict=True)
    assert isinstance(m2_pt, ParankeResUNet3D) and meta_pt["in_ch"] == 2
    with torch.inference_mode():
        assert float((m2_pt(x_dual) - y_reloaded).abs().max().item()) < 1.0e-6


def test_paranke_grad_checkpoint_exact_output_and_gradient_parity() -> None:
    """Verify `use_checkpoint=True` & `set_grad_checkpoint` produce exact output and gradient parity with eager forward/backward."""
    m_eager = _make_tiny_paranke(in_ch=2, use_checkpoint=False, seed=31)
    m_ckpt = _make_tiny_paranke(in_ch=2, use_checkpoint=False, seed=31)
    m_ckpt.load_state_dict(m_eager.state_dict(), strict=True)

    # Toggle via set_grad_checkpoint helper (2+3+4+5+6 encoder + 3+3+2+2 decoder = 30 ParankeResBlock3D blocks)
    n_toggled = set_grad_checkpoint(m_ckpt, True)
    n_expected = sum(1 for m in m_ckpt.modules() if isinstance(m, ParankeResBlock3D))
    assert n_toggled == n_expected == 30
    assert m_ckpt.use_checkpoint is True
    assert all(m.use_checkpoint for m in m_ckpt.modules() if isinstance(m, ParankeResBlock3D))

    # Disable stochastic Dropout3d to verify exact deterministic forward + backward gradient parity
    for mdl in (m_eager, m_ckpt):
        for m in mdl.modules():
            if isinstance(m, nn.Dropout3d):
                m.p = 0.0
        mdl.train()

    torch.manual_seed(42)
    x_e = torch.randn((2, 2, 16, 16, 16), dtype=torch.float32, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)

    y_e = m_eager(x_e)
    y_c = m_ckpt(x_c)
    assert float((y_e - y_c).abs().max().item()) < 1.0e-6

    y_e.square().mean().backward()
    y_c.square().mean().backward()
    assert x_e.grad is not None and x_c.grad is not None
    assert float((x_e.grad - x_c.grad).abs().max().item()) < 1.0e-5
    for (n1, p1), (n2, p2) in zip(m_eager.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
        assert torch.isfinite(p2.grad).all(), f"Non-finite grad for {n1}"
        assert float((p1.grad - p2.grad).abs().max().item()) < 1.0e-5, f"Grad mismatch on {n1}"

    # Verify turning off via set_grad_checkpoint(False) cleanly disables all blocks
    assert set_grad_checkpoint(m_ckpt, False) == 30
    assert m_ckpt.use_checkpoint is False
    assert all(not m.use_checkpoint for m in m_ckpt.modules() if isinstance(m, ParankeResBlock3D))


def test_peelfirst_resunet3d_dual_mad_raw200_16plane_scoring_and_scout_parity() -> None:
    """Verify `PeelFirst` feeds exact `(B, 2, 16, H, W)` to `family='resunet3d', input_norm='dual_mad_raw200'` in BOTH scout & scoring."""
    base_paranke = _make_tiny_paranke(in_ch=2, seed=47)

    class _ShapeRecordingResUNet(nn.Module):
        def __init__(self, inner: ParankeResUNet3D) -> None:
            super().__init__()
            self.inner = inner
            self.seen_shapes: list[tuple[int, ...]] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.ndim == 5 and x.shape[1] == 2 and x.shape[2] == 16, (
                f"Expected exact (B, 2, 16, H, W) for resunet3d+dual_mad_raw200, got {tuple(x.shape)}"
            )
            self.seen_shapes.append(tuple(int(s) for s in x.shape))
            return self.inner(x)

    class _DummyM7:
        def predict_crop(self, ct_u8: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(ct_u8, dtype=torch.float32)

    rec_mdl = _ShapeRecordingResUNet(base_paranke)
    entry = BackboneEntry(
        name="paranke_dual",
        family="resunet3d",
        model=rec_mdl,
        weight=1.0,
        label_smoothing=0.0,
        use_witness=False,
        input_norm="dual_mad_raw200",
    )

    # 1. With focal_scout_offsets active AND micro-batch cap (resunet3d_batch_size=2 with 3 sheets -> 6 fwd+rev!)
    pred_scout = PeelFirstAutoFocus3DPredictor(
        m7=_DummyM7(),  # type: ignore[arg-type]
        atlas_model=None,
        focus=None,
        backbones=[entry],
        focal_scout_offsets=(-2.5, 0.0, 2.5),
        focal_scout_mode="primary_chiral",
        rot_tta=1,
        device="cpu",
    )
    pred_scout.resunet3d_batch_size = 2

    torch.manual_seed(77)
    k_sh, h_sz, w_sz = 3, 16, 16
    x_fwd_25 = torch.randn((k_sh, 1, 25, h_sz, w_sz), dtype=torch.float32)
    x_rev_25 = x_fwd_25.flip(2).contiguous()
    raw_fwd_25 = torch.rand((k_sh, 1, 25, h_sz, w_sz), dtype=torch.float32) * 240.0
    raw_rev_25 = raw_fwd_25.flip(2).contiguous()
    sign = torch.ones((k_sh,), dtype=torch.float32)

    out_scout = pred_scout._score_oriented_stacks(
        x_fwd_25,
        x_rev_25,
        sign,
        run_af=False,
        raw_fwd_21=raw_fwd_25,
        raw_rev_21=raw_rev_25,
    )
    assert len(rec_mdl.seen_shapes) >= 2
    assert all(sh[1] == 2 and sh[2] == 16 and sh[0] <= 2 for sh in rec_mdl.seen_shapes), (
        f"Unexpected shapes recorded: {rec_mdl.seen_shapes}"
    )
    assert out_scout["p_all"] is not None and torch.isfinite(out_scout["p_all"]).all()
    assert out_scout["p_resunet"] is not None and torch.isfinite(out_scout["p_resunet"]).all()

    # 2. Direct scoring parity (no focal scout, 21-layer stack -> central 17 -> [:16]!)
    rec_mdl.seen_shapes.clear()
    pred_direct = PeelFirstAutoFocus3DPredictor(
        m7=_DummyM7(),  # type: ignore[arg-type]
        atlas_model=None,
        focus=None,
        backbones=[entry],
        rot_tta=1,
        recal_mode="piecewise",
        device="cpu",
    )
    x_fwd_21 = x_fwd_25[:, :, 2:23].contiguous()
    x_rev_21 = x_rev_25[:, :, 2:23].contiguous()
    raw_fwd_21 = raw_fwd_25[:, :, 2:23].contiguous()
    raw_rev_21 = raw_rev_25[:, :, 2:23].contiguous()
    out_dir = pred_direct._score_oriented_stacks(
        x_fwd_21, x_rev_21, sign, run_af=False, raw_fwd_21=raw_fwd_21, raw_rev_21=raw_rev_21
    )
    assert all(sh[1] == 2 and sh[2] == 16 for sh in rec_mdl.seen_shapes)
    # Exact manual forward on central 17 slices [:16] (indices 2..18 of 21-layer stack)
    manual_fwd_16 = torch.cat(
        (x_fwd_21[:, :, 2:18].float(), raw_fwd_21[:, :, 2:18].float().clamp(0.0, 200.0).div(255.0)),
        dim=1,
    )
    with torch.inference_mode():
        manual_p_fwd = torch.sigmoid(base_paranke(manual_fwd_16).squeeze(1).float()).clamp(1.0e-4, 1.0 - 1.0e-4)
    assert out_dir["p_resunet"] is not None
    assert float((out_dir["p_resunet"][0] - manual_p_fwd).abs().max().item()) < 1.0e-5

    # 3. KD teacher helper slices 17 -> 16 cleanly for 2-ch dual_mad_raw200 Paranke teacher
    t_spec = KDTeacherSpec(
        model=base_paranke,
        weight=1.0,
        input_norm="dual_mad_raw200",
        input_depth=16,
        label_smoothing=0.0,
        arch="paranke_resunet3d",
        name="paranke_dual",
    )
    foc17 = torch.randn((2, 2, 17, 16, 16), dtype=torch.float32)
    t_in = select_teacher_input(foc17, t_spec)
    assert t_in.shape == (2, 2, 16, 16, 16)
    assert torch.equal(t_in, foc17[:, :, :16])
