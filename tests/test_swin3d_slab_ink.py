"""Unit tests for MIT Family #3 `Swin3DStem2DUNet` loader, forward shape, and `load_any_compliant_backbone`."""
from __future__ import annotations

from pathlib import Path

import torch

from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.swin3d_slab_ink import (
    Swin3DStem2DUNet,
    is_swin3d_state_dict,
    load_swin3d_slab_ink,
)


def test_swin3d_forward_shapes_and_ckpt_roundtrip(tmp_path: Path) -> None:
    model = Swin3DStem2DUNet(input_depth=17, stem_channels=16).eval()
    sd = model.state_dict()
    assert len(sd) == 622, f"Expected exact 622 state_dict keys matching villa#3047, got {len(sd)}"
    assert is_swin3d_state_dict(sd)

    # Non-multiple-of-32 H/W padding round-trip
    x = torch.randn(1, 1, 17, 72, 80)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (1, 1, 72, 80)
    assert torch.isfinite(y).all()

    ckpt = tmp_path / "swin3d_test.pth"
    torch.save({"model": sd, "config": {}, "step": 100}, ckpt)
    loaded, meta = load_any_compliant_backbone(ckpt, device="cpu", strict=True)
    assert meta["arch"] == "swin3d_stem_2d_unet"
    assert isinstance(loaded, Swin3DStem2DUNet)
    with torch.inference_mode():
        y2 = loaded(x)
    assert torch.allclose(y, y2, atol=1e-5)
