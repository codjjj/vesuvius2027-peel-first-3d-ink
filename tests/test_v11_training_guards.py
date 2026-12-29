from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from scripts.train_nestor_af_lpai import (
    SplitDualInConv3d,
    TrainNestorAFConfig,
    assert_dual_channel_input_active,
    blank_fp_gate,
    compute_dual_stem_rms,
    dual_channel_input_stats,
    effective_blank_neg_weight,
    wrap_backbone_split_dual_conv3d,
)
from vesuvius3d.readers.koine_planar import Local3DStem2DUNet


def test_dual_channel_input_guard_requires_real_raw_channel() -> None:
    x = torch.zeros((2, 2, 3, 4, 4), dtype=torch.float32)
    x[:, 0] = 0.2
    x[:, 1] = 0.6
    stats = assert_dual_channel_input_active(x)
    assert stats["input_ch1_rms"] > 0.0
    assert stats["input_ch1_ch0_absdiff"] > 0.0

    with pytest.raises(RuntimeError, match="raw_ct200 channel is zero"):
        assert_dual_channel_input_active(torch.cat((x[:, :1], torch.zeros_like(x[:, :1])), dim=1))
    with pytest.raises(RuntimeError, match="indistinguishable from fast_mad"):
        assert_dual_channel_input_active(torch.cat((x[:, :1], x[:, :1]), dim=1))


def test_blank_neg_weight_and_blank_fp_gate() -> None:
    single = TrainNestorAFConfig("a", "b", "c", "d", "e")
    dual_default = TrainNestorAFConfig("a", "b", "c", "d", "e", dual_channel_raw200=True)
    dual_fallback = TrainNestorAFConfig(
        "a", "b", "c", "d", "e", dual_channel_raw200=True, dual_blank_neg_weight=1.0
    )
    dual_explicit = TrainNestorAFConfig(
        "a", "b", "c", "d", "e", dual_channel_raw200=True, blank_neg_weight=2.5, dual_blank_neg_weight=1.0
    )
    assert effective_blank_neg_weight(single) == 0.0
    assert effective_blank_neg_weight(dual_default) == 0.0
    assert effective_blank_neg_weight(dual_fallback) == 1.0
    assert effective_blank_neg_weight(dual_explicit) == 2.5

    assert blank_fp_gate({"blank_raw_p99": 0.90}, threshold=0.0)
    assert blank_fp_gate({"blank_raw_p99": 0.449}, threshold=0.45)
    assert not blank_fp_gate({"blank_raw_p99": 0.45}, threshold=0.45)
    assert blank_fp_gate({}, threshold=0.45)


def test_split_dual_stem_koine_gradient_update_and_fused_parity() -> None:
    torch.manual_seed(3)
    koine = Local3DStem2DUNet(in_ch=2)
    with torch.no_grad():
        koine.depth_fusion.features[0].weight[:, 1].zero_()
    split, path = wrap_backbone_split_dual_conv3d(koine, ch1_scale=4.0)
    assert path == "depth_fusion.features.0"
    assert compute_dual_stem_rms(koine)["ch1_rms"] == 0.0

    opt = torch.optim.SGD([split.conv_ch1.weight], lr=0.1)
    x = torch.rand((1, 2, 17, 64, 64), dtype=torch.float32)
    out = koine(x)
    y = out["ink"] if isinstance(out, dict) else out
    y.square().mean().backward()
    assert split.conv_ch1.weight.grad is not None
    assert float(split.conv_ch1.weight.grad.abs().sum()) > 0.0
    opt.step()
    assert float(split.fuse_weight()[:, 1].abs().sum()) > 0.0
    assert compute_dual_stem_rms(koine)["ch1_rms"] > 0.0


def test_dual_channel_stats_rejects_wrong_shape_and_nonfinite() -> None:
    with pytest.raises(ValueError, match="shape"):
        dual_channel_input_stats(torch.zeros((2, 1, 3, 4, 4)))
    x = torch.zeros((1, 2, 2, 2, 2))
    x[0, 1, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        dual_channel_input_stats(x)
