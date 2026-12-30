"""Unit tests for 1-ch / 2-ch WiSE-FT souping across all 4 reader families."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
save_file = pytest.importorskip("safetensors.torch").save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_dual_wiseft_soup as bds
from vesuvius3d.readers.koine_planar import Local3DStem2DUNet
from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D


def test_paranke_1ch_to_2ch_wiseft_preserves_ch1_and_scales_ch0(tmp_path: Path) -> None:
    torch.manual_seed(0)
    widths = (8, 16, 32, 64, 96)
    p1 = ParankeResUNet3D(deeper=False, widths=widths, in_ch=1)
    p2 = ParankeResUNet3D(deeper=False, widths=widths, in_ch=2)

    with torch.no_grad():
        for k, v in p1.state_dict().items():
            if k == "stem.weight":
                p2.state_dict()[k][:, 1:2].copy_(v * 2.0)
                p2.state_dict()[k][:, 0:1].fill_(0.5)
            elif v.is_floating_point():
                p2.state_dict()[k].copy_(v * 3.0)

    p1_path = tmp_path / "paranke_parent_1ch.safetensors"
    p2_path = tmp_path / "paranke_ft_2ch.safetensors"
    out_path = tmp_path / "paranke_soup_2ch.safetensors"
    save_file({k: v.contiguous() for k, v in p1.state_dict().items()}, str(p1_path))
    save_file(
        {k: v.contiguous() for k, v in p2.state_dict().items()},
        str(p2_path),
        metadata={"arch": "paranke_resunet3d", "in_ch": "2", "input_norm": "dual_mad_raw200", "input_depth": "16"},
    )

    rep = bds.build_dual_wiseft_soup(parent_ckpt=p1_path, ft_ckpt=p2_path, alpha=0.4, out_path=out_path)
    assert rep["reload_verified"] is True
    assert rep["arch"] == "paranke_resunet3d"
    assert rep["in_ch"] == 2
    assert rep["input_norm"] == "dual_mad_raw200"
    assert rep["parent_zero_expanded"] is True

    reloaded, meta = load_any_compliant_backbone(out_path, device="cpu", strict=True)
    assert meta["in_ch"] == 2
    assert meta["input_norm"] == "dual_mad_raw200"
    # ch0: (1 - 0.4)*0 + 0.4*0.5 = 0.20
    assert torch.allclose(reloaded.stem.weight[:, 0:1], torch.full_like(reloaded.stem.weight[:, 0:1], 0.20), atol=1e-6)
    # ch1: (1 - 0.4)*w1 + 0.4*(2*w1) = 1.4*w1
    assert torch.allclose(reloaded.stem.weight[:, 1:2], p1.stem.weight * 1.4, atol=1e-5)


def test_koine_1ch_to_2ch_wiseft_preserves_ch0_and_scales_ch1(tmp_path: Path) -> None:
    torch.manual_seed(1)
    k1 = Local3DStem2DUNet(in_ch=1)
    k2 = Local3DStem2DUNet(in_ch=2)
    stem_key = next(k for k, v in k1.state_dict().items() if v.ndim == 5 and v.shape[1] == 1 and ".all_modules." not in k)

    with torch.no_grad():
        for name, v in k1.state_dict().items():
            if (not v.is_floating_point()) or (".all_modules." in name):
                continue
            if name == stem_key:
                k2.state_dict()[name][:, 0:1].copy_(v * 2.0)
                k2.state_dict()[name][:, 1:2].fill_(0.8)
            else:
                k2.state_dict()[name].copy_(v * 2.0)

    k1_path = tmp_path / "koine_parent_1ch.safetensors"
    k2_path = tmp_path / "koine_ft_2ch.safetensors"
    out_path = tmp_path / "koine_soup_2ch.safetensors"
    save_file(
        {
            k: v.contiguous()
            for k, v in k1.state_dict().items()
            if (not k.endswith(".num_batches_tracked")) and (".all_modules." not in k)
        },
        str(k1_path),
    )
    save_file(
        {
            k: v.contiguous()
            for k, v in k2.state_dict().items()
            if (not k.endswith(".num_batches_tracked")) and (".all_modules." not in k)
        },
        str(k2_path),
        metadata={"arch": "koine_6stage_unet", "in_ch": "2", "input_norm": "dual_mad_raw200", "input_depth": "17"},
    )

    rep = bds.build_dual_wiseft_soup(parent_ckpt=k1_path, ft_ckpt=k2_path, alpha=0.5, out_path=out_path)
    assert rep["reload_verified"] is True
    assert rep["arch"] == "koine_6stage_unet"
    assert rep["in_ch"] == 2
    assert rep["parent_zero_expanded"] is True

    reloaded, meta = load_any_compliant_backbone(out_path, device="cpu", strict=True)
    assert meta["in_ch"] == 2
    reloaded_inner = reloaded.inner if hasattr(reloaded, "inner") else reloaded
    stem_w = reloaded_inner.state_dict()[stem_key]
    # ch0: 0.5*w1 + 0.5*(2*w1) = 1.5*w1
    assert torch.allclose(stem_w[:, 0:1], k1.state_dict()[stem_key] * 1.5, atol=1e-5)
    # ch1: 0.5*0 + 0.5*0.8 = 0.4
    assert torch.allclose(stem_w[:, 1:2], torch.full_like(stem_w[:, 1:2], 0.4), atol=1e-6)


def test_build_dual_wiseft_soup_rejects_bad_alpha(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="alpha"):
        bds.build_dual_wiseft_soup(parent_ckpt=tmp_path / "a", ft_ckpt=tmp_path / "b", alpha=1.2, out_path=tmp_path / "c")
