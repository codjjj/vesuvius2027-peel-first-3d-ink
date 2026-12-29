"""Unit tests for cleanroom Family #3 `ConvNeXtSlabInkModel` (2.5D ConvNeXt + Chiral 3D Stem + FPN)."""
from __future__ import annotations

from pathlib import Path

import torch

from vesuvius3d.readers.convnext_slab_ink import (
    ConvNeXtSlabInkModel,
    is_convnext_slab_ink_sd,
    load_convnext_slab_ink,
)
from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone


def test_convnext_slab_ink_forward_chiral_and_arbitrary_shapes() -> None:
    torch.manual_seed(0)
    model = ConvNeXtSlabInkModel(use_fallback_tiny=True, init_prior_prob=0.25).eval()

    x224 = torch.randn(2, 1, 17, 64, 64)
    y224 = model(x224)
    assert y224.shape == (2, 1, 64, 64)
    assert torch.isfinite(y224).all()

    # Arbitrary non-multiple-of-32 shape (e.g. 74x90) pads cleanly via reflect and restores exact shape
    x_odd = torch.randn(1, 1, 17, 74, 90)
    y_odd = model(x_odd)
    assert y_odd.shape == (1, 1, 74, 90)
    assert torch.isfinite(y_odd).all()

    # Exact depth chirality: reversing depth MUST produce a distinct output!
    x_asym = torch.zeros(1, 1, 17, 64, 64)
    x_asym[:, :, :5] = 2.0
    x_asym[:, :, 12:] = -2.0
    y_fwd = model(x_asym)
    y_rev = model(x_asym.flip(2))
    assert float((y_fwd - y_rev).abs().max().item()) > 1.0e-3


def test_convnext_slab_ink_checkpoint_roundtrip_and_unified_loader(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = ConvNeXtSlabInkModel(use_fallback_tiny=True, init_prior_prob=0.25).eval()
    sd = model.state_dict()
    assert is_convnext_slab_ink_sd(sd)

    pt_path = tmp_path / "best_convnext_ink.pt"
    torch.save({"ema_state_dict": sd, "model_name": model.model_name, "use_fallback_tiny": True}, pt_path)

    loaded, meta = load_any_compliant_backbone(pt_path, device="cpu", strict=True)
    assert meta["arch"] == "convnext_slab_ink"
    x = torch.randn(1, 1, 17, 64, 64)
    torch.testing.assert_close(model(x), loaded(x), atol=1e-5, rtol=1e-5)

    # Also test safetensors roundtrip with embedded metadata when safetensors is installed
    try:
        from safetensors.torch import save_file
    except ImportError:
        return
    st_path = tmp_path / "best_convnext_ink.safetensors"
    save_file({k: v.contiguous() for k, v in sd.items()}, str(st_path), metadata=model.export_metadata())
    loaded_st, meta_st = load_convnext_slab_ink(st_path, device="cpu", strict=True)
    assert meta_st["arch"] == "convnext_slab_ink"
    torch.testing.assert_close(model(x), loaded_st(x), atol=1e-5, rtol=1e-5)
