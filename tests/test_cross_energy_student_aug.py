"""Unit tests for student-only cross-energy CT augmentation and scroll balancing in `train_nestor_af_lpai.py`."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_nestor_af_lpai as trainer
from vesuvius3d.readers.koine_autofocus import AutoFocus3D
from vesuvius3d.train.dataset import ScrollBalancedSampler


class _TinyStemBackbone(nn.Module):
    def __init__(self, in_ch: int = 2) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.stem = nn.Conv3d(in_ch, 4, kernel_size=3, padding=1)
        self.head = nn.Conv2d(4, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).mean(dim=2)
        return self.head(h)


def test_cross_energy_aug_zero_prob_is_bit_exact() -> None:
    x = torch.randn(3, 2, 17, 16, 16)
    x[:, 1] = x[:, 1].sigmoid() * (200.0 / 255.0)
    out = trainer.apply_cross_energy_student_aug(x, p_energy_aug=0.0)
    assert out is x or torch.equal(out, x)


def test_cross_energy_aug_raw_ct200_domain_and_zero_void_preserved() -> None:
    g = torch.Generator().manual_seed(1234)
    x = torch.zeros(4, 2, 17, 24, 24, dtype=torch.float32)
    x[:, 0] = torch.randn(4, 17, 24, 24, generator=g)
    x[:, 1, :, 4:20, 4:20] = (0.35 + 0.16 * torch.randn(4, 17, 16, 16, generator=g)).clamp(0.05, 200.0 / 255.0)

    out = trainer.apply_cross_energy_student_aug(
        x,
        pure_raw200=False,
        p_energy_aug=1.0,
        contrast_lo=0.78,
        contrast_hi=1.15,
        shift_max=12.0,
        mad_noise_max=0.08,
        generator=torch.Generator().manual_seed(99),
    )
    assert out.shape == x.shape and out.dtype == x.dtype
    assert torch.isfinite(out).all()
    void_m = x[:, 1] == 0.0
    assert torch.equal(out[:, 1][void_m], torch.zeros_like(out[:, 1][void_m]))
    assert float(out[:, 1].min().item()) >= 0.0
    assert float(out[:, 1].max().item()) <= (200.0 / 255.0) + 1e-6
    assert float((out[:, 1] - x[:, 1]).abs().max().item()) > 1e-3
    assert float((out[:, 0] - x[:, 0]).abs().max().item()) > 1e-3
    assert float(out[:, 0].abs().max().item()) <= 20.0 + 1e-6


def test_cross_energy_aug_1ch_fast_mad_and_pure_raw200() -> None:
    g = torch.Generator().manual_seed(7)
    x1 = torch.randn(2, 1, 17, 16, 16, generator=g)
    out_mad = trainer.apply_cross_energy_student_aug(
        x1, pure_raw200=False, p_energy_aug=1.0, mad_noise_max=0.08, generator=torch.Generator().manual_seed(11)
    )
    assert out_mad.shape == x1.shape
    assert float((out_mad - x1).abs().max().item()) > 1e-3

    x_raw = torch.rand(2, 1, 17, 16, 16, generator=g) * (200.0 / 255.0)
    out_raw = trainer.apply_cross_energy_student_aug(
        x_raw, pure_raw200=True, p_energy_aug=1.0, contrast_lo=0.78, contrast_hi=0.80, shift_max=12.0,
        generator=torch.Generator().manual_seed(13),
    )
    assert float(out_raw.min().item()) >= 0.0
    assert float(out_raw.max().item()) <= (200.0 / 255.0) + 1e-6
    assert float(out_raw.std().item()) < float(x_raw.std().item())


def test_cross_energy_aug_validation_fails_closed() -> None:
    x = torch.zeros(1, 2, 17, 8, 8)
    with pytest.raises(ValueError, match="p_energy_aug"):
        trainer.apply_cross_energy_student_aug(x, p_energy_aug=1.2)
    with pytest.raises(ValueError, match="contrast"):
        trainer.apply_cross_energy_student_aug(x, p_energy_aug=0.5, contrast_lo=1.2, contrast_hi=0.8)
    with pytest.raises(ValueError, match="energy_shift_max"):
        trainer.apply_cross_energy_student_aug(x, p_energy_aug=0.5, shift_max=50.0)
    with pytest.raises(ValueError, match="energy_mad_noise_max"):
        trainer.apply_cross_energy_student_aug(x, p_energy_aug=0.5, mad_noise_max=1.0)


@pytest.mark.parametrize("in_ch", [1, 2])
def test_nestor_af_student_only_energy_aug_keeps_teachers_clean_and_eval_exact(in_ch: int) -> None:
    focus = AutoFocus3D(in_ch=1)
    bb = _TinyStemBackbone(in_ch=in_ch)
    model_aug = trainer.NestorAutoFocusModel(
        focus=focus,
        backbone=bb,
        arch="nestor_resnet3d50_fpn",
        freeze_focus=True,
        read_depth_shift=0.5,
        p_af_bypass=0.60,
        bypass_af_all=False,
        p_energy_aug=1.0,
        energy_contrast_lo=0.78,
        energy_contrast_hi=1.15,
        energy_shift_max=12.0,
        energy_mad_noise_max=0.08,
    )
    model_clean = trainer.NestorAutoFocusModel(
        focus=focus,
        backbone=bb,
        arch="nestor_resnet3d50_fpn",
        freeze_focus=True,
        read_depth_shift=0.5,
        p_af_bypass=0.0,
        bypass_af_all=False,
        p_energy_aug=0.0,
    )

    x21 = torch.randn(2, 2, 21, 16, 16)
    x21[:, 1] = x21[:, 1].sigmoid() * (200.0 / 255.0)

    model_aug.eval()
    model_clean.eval()
    with torch.no_grad():
        o_aug_ev = model_aug(x21)
        o_cln_ev = model_clean(x21)
    assert torch.equal(o_aug_ev["focused_17"], o_cln_ev["focused_17"])
    assert torch.equal(o_aug_ev["backbone_17"], o_cln_ev["backbone_17"])
    assert torch.equal(o_aug_ev["ink_logit_raw"], o_cln_ev["ink_logit_raw"])

    model_aug.train()
    o_tr = model_aug(x21)
    assert torch.equal(o_tr["focused_17"], o_cln_ev["focused_17"])
    assert o_tr["backbone_17"].shape[1] == in_ch
    assert float((o_tr["backbone_17"] - o_cln_ev["backbone_17"]).abs().max().item()) > 1e-3
    o_tr["ink_logit_raw"].square().mean().backward()
    assert bb.stem.weight.grad is not None and float(bb.stem.weight.grad.abs().sum().item()) > 0.0


def test_parse_args_cross_energy_flags() -> None:
    cfg = trainer.parse_args(
        [
            "--init-ckpt", "/tmp/d1_2ch.safetensors",
            "--train-dir", "/tmp/a.tar",
            "--val-dir", "/tmp/b.tar",
            "--out-dir", "/tmp/out",
            "--balance-alpha", "0.35",
            "--p-energy-aug", "0.50",
            "--energy-contrast-lo", "0.78",
            "--energy-contrast-hi", "1.15",
            "--energy-shift-max", "12.0",
            "--energy-mad-noise-max", "0.08",
            "--min-gn-teacher-cov", "0.80",
            "--p-af-bypass", "0.60",
            "--read-depth-shift", "0.5",
            "--peel-void-mode",
            "--p-edge-dropout", "0.45",
            "--p-m7-warp", "0.65",
            "--m7-warp-amp", "2.5",
            "--w-crack-rim-neg", "0.5",
        ]
    )
    assert abs(cfg.balance_alpha - 0.35) < 1e-9
    assert abs(cfg.p_energy_aug - 0.50) < 1e-9
    assert abs(cfg.energy_contrast_lo - 0.78) < 1e-9
    assert abs(cfg.energy_contrast_hi - 1.15) < 1e-9
    assert abs(cfg.energy_shift_max - 12.0) < 1e-9
    assert abs(cfg.energy_mad_noise_max - 0.08) < 1e-9
    assert abs(cfg.min_gn_teacher_cov - 0.80) < 1e-9
    assert cfg.bypass_af_all is False


def test_balance_alpha_035_reduces_1447_dominance_over_050() -> None:
    counts = {
        "PHerc1447": 2610,
        "PHerc0139": 1796,
        "PHerc0009B": 1171,
        "PHerc0814": 1097,
        "PHerc0841": 810,
        "PHerc0500P2": 673,
        "PHerc1451": 552,
        "PHerc0343P": 493,
        "PHerc0211": 382,
        "PHerc0800": 282,
        "PHercParis4": 220,
        "PHerc0172": 200,
        "PHerc1667": 189,
        "PHerc0268": 150,
        "PHerc1218": 102,
        "PHerc1545": 47,
    }
    scrolls = [sc for sc, n in counts.items() for _ in range(n)]
    s50 = ScrollBalancedSampler(scrolls, balance_alpha=0.50, seed=0)
    s35 = ScrollBalancedSampler(scrolls, balance_alpha=0.35, seed=0)
    is_1447 = np.array([sc == "PHerc1447" for sc in scrolls], dtype=bool)
    p50_1447 = float(s50.probs[is_1447].sum())
    p35_1447 = float(s35.probs[is_1447].sum())
    assert p35_1447 < p50_1447 - 0.02, f"Expected alpha=0.35 ({p35_1447:.4f}) < alpha=0.50 ({p50_1447:.4f})"
