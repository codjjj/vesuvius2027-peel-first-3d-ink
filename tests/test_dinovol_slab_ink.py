"""Unit tests for `DINOvolSlabInkModel` (3D-ViT Ink Reader family)."""
from __future__ import annotations

import torch
import torch.nn as nn

from vesuvius3d.readers.dinovol_slab_ink import DINOvolSlabInkModel


class _DummyDINOvolBackbone(nn.Module):
    """Lightweight shape-exact stub matching `g256_compassrope_qknorm_step_781000` outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(480, 480) for _ in range(10)])
        self.norm = nn.LayerNorm(480)
        self.stem0 = nn.Conv3d(1, 32, kernel_size=3, padding=1)
        self.stem1 = nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1)
        self.stem2 = nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1)
        self.stem3 = nn.Conv3d(128, 480, kernel_size=3, stride=2, padding=1)

    def forward_features(self, x: torch.Tensor) -> dict[str, object]:
        s0 = self.stem0(x)
        s1 = self.stem1(s0)
        s2 = self.stem2(s1)
        t3 = self.stem3(s2)  # (B, 480, D/8, H/8, W/8)
        tok = t3.flatten(2).transpose(1, 2)  # (B, N, 480)
        for blk in self.blocks[-2:]:
            tok = tok + 0.01 * blk(tok)
        tok = self.norm(tok)
        return {"x_norm_patchtokens": tok, "embed_skips": [s0, s1, s2]}


def test_dinovol_slab_ink_forward_backward_and_delta_roundtrip() -> None:
    bb = _DummyDINOvolBackbone()
    model = DINOvolSlabInkModel(backbone=bb, trainable_blocks=2, init_prior_prob=0.25)

    # Verify early blocks are frozen and last 2 blocks + norm + decoder are trainable
    assert not any(p.requires_grad for p in model.backbone.blocks[0].parameters())
    assert all(p.requires_grad for p in model.backbone.blocks[-1].parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())

    # Test 17-slice slab (224x224 exact multiple of 8) AND non-multiple (68x68)
    for hw in (64, 68):
        x = torch.randn(2, 1, 17, hw, hw)
        out = model(x)
        assert out.shape == (2, 1, hw, hw)
        assert torch.isfinite(out).all()
        # Step-0 prior calibration check (~0.25 mean prob)
        mean_p = float(torch.sigmoid(out).mean().item())
        assert 0.10 < mean_p < 0.45, f"Unexpected step-0 prior mean prob: {mean_p}"

    # Verify backward gradient flows cleanly into BOTH decoder AND unfrozen last ViT block!
    x = torch.randn(2, 1, 17, 64, 64)
    loss = model(x).square().mean()
    loss.backward()
    assert model.decoder.head.weight.grad is not None and float(model.decoder.head.weight.grad.abs().sum()) > 0
    assert model.backbone.blocks[-1].weight.grad is not None and float(model.backbone.blocks[-1].weight.grad.abs().sum()) > 0

    # Verify compact delta export & reload round-trip is bit-exact
    delta = model.delta_state_dict()
    assert any(k.startswith("decoder.") for k in delta)
    assert any(k.startswith("backbone.blocks.9.") for k in delta)
    assert not any(k.startswith("backbone.blocks.0.") for k in delta)

    model.eval()
    with torch.no_grad():
        ref = model(x)
    model2 = DINOvolSlabInkModel(backbone=_DummyDINOvolBackbone(), trainable_blocks=0)
    # Copy frozen weights + load trained delta
    model2.backbone.load_state_dict(model.backbone.state_dict())
    model2.load_delta_state_dict(delta, strict=True)
    model2.eval()
    with torch.no_grad():
        got = model2(x)
    assert torch.allclose(ref, got, atol=1e-5)

    # Regression for Codex audit P0 #4: exact chiral commutation of 17->16 resampling!
    x17 = torch.randn(2, 1, 17, 16, 16)
    w_mat = model._w_17_to_16
    fwd_16 = torch.einsum("kd,bcdhw->bckhw", w_mat, x17)
    rev_16 = torch.einsum("kd,bcdhw->bckhw", w_mat, x17.flip(2))
    assert torch.allclose(rev_16, fwd_16.flip(2), atol=1e-6), "17->16 resampling must commute with flip(2)"

    # Regression for Codex audit P0 #6: ModelEMA (all requires_grad=False!) must STILL export ViT blocks!
    from vesuvius3d.train.train_localized_v5 import ModelEMA

    ema = ModelEMA(model, decay=0.99)
    assert not any(p.requires_grad for p in ema.ema.parameters())
    ema_delta = ema.ema.delta_state_dict()
    assert any(k.startswith("backbone.blocks.9.") for k in ema_delta), "EMA export dropped trained ViT blocks!"
    assert any(k.startswith("backbone.blocks.8.") for k in ema_delta), "EMA export dropped trained ViT blocks!"
    assert any(k.startswith("backbone.norm.") for k in ema_delta), "EMA export dropped final norm!"
    assert any(k.startswith("decoder.") for k in ema_delta)
