"""Unit tests for Track 18M: Multi-Norm ParankeResUNet3D Teacher KD, Blank-Safety Guard & `--p-intensity-aug`."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_nestor_af_lpai as trainer
from vesuvius3d.readers.koine_planar import recalibrate_label_smoothed_prob
from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D


class _StubParanke16Teacher(nn.Module):
    """Strict 16-slice `raw_ct200` teacher verifying `(B, 1, 16, H, W)` shape & non-zero forward."""

    def __init__(self, logit_val: float = 1.9459101) -> None:
        super().__init__()
        self.logit_val = float(logit_val)
        self.calls = 0
        self.seen_shapes: list[tuple[int, ...]] = []
        self.seen_inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 5 and x.shape[1] == 1 and x.shape[2] == 16, f"Expected (B,1,16,H,W), got {tuple(x.shape)}"
        assert float(x.min()) >= -1e-6 and float(x.max()) <= (200.0 / 255.0) + 1e-4
        self.calls += 1
        self.seen_shapes.append(tuple(x.shape))
        self.seen_inputs.append(x.detach().clone())
        return torch.full((x.shape[0], 1, x.shape[-2], x.shape[-1]), self.logit_val, device=x.device, dtype=torch.float32)


class _TinyStudent17(nn.Module):
    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.conv = nn.Conv3d(self.in_ch, 4, kernel_size=3, padding=1)
        self.head = nn.Conv2d(4, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == self.in_ch and x.shape[2] == 17, f"Expected (B,{self.in_ch},17,H,W), got {tuple(x.shape)}"
        h = F.silu(self.conv(x)).mean(dim=2)
        return self.head(h)


def _write_synthetic_shard(path: Path, *, seed: int = 0, with_ink: bool = True) -> None:
    rng = np.random.default_rng(seed)
    ct = rng.integers(60, 180, size=(25, 64, 64), dtype=np.uint8)
    ink = np.zeros((64, 64), dtype=np.uint8)
    if with_ink:
        ink[16:40, 16:40] = 1
    np.savez(
        path,
        ct_nat=ct,
        ink_mask=ink,
        scroll=np.asarray("PHerc0139"),
        volume_id=np.asarray("20261223"),
        shard_id=np.asarray(path.stem),
        bbox_zyx=np.asarray([1000, 1256, 1000, 1256, 1000, 1256], dtype=np.int64),
        d_off=np.asarray(0.0, dtype=np.float32),
        meta_json=np.asarray(json.dumps({"level": 0})),
    )


# --------------------------------------------------------------------------- 1. 16-Slice Raw200 Teacher + All 3 Student Modalities


@pytest.mark.parametrize(
    ("student_mode", "student_in_ch"),
    [
        ("fast_mad", 1),
        ("raw_ct200", 1),
        ("dual_mad_raw200", 2),
    ],
)
def test_paranke16_teacher_with_all_three_student_modalities_fwd_bwd(
    student_mode: str, student_in_ch: int
) -> None:
    """16-slice `raw_ct200` teacher + 17-slice (`fast_mad` / `raw_ct200` / `dual_mad_raw200`) student runs fwd+bwd cleanly."""
    torch.manual_seed(11)
    focus = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5).eval()
    student_bb = _TinyStudent17(in_ch=student_in_ch)
    model = trainer.NestorAutoFocusModel(
        focus=focus,
        backbone=student_bb,
        arch="tiny_student",
        freeze_focus=True,
        read_depth_shift=0.5,
        pure_raw200=(student_mode == "raw_ct200"),
        ch0_dropout=(0.5 if student_mode == "dual_mad_raw200" else 0.0),
    )
    model.train()

    # Batch of 2 tiles: sample 0 = forward ink tile, sample 1 = forward ink tile
    ch0 = torch.randn((2, 1, 21, 32, 32))
    ch1 = torch.rand((2, 1, 21, 32, 32)) * (200.0 / 255.0)
    x21 = torch.cat((ch0, ch1), dim=1)
    out = model(x21)
    raw_l = out["ink_logit_raw"]
    assert raw_l.shape == (2, 1, 32, 32)

    t_mod = _StubParanke16Teacher(logit_val=1.9459101)  # sigmoid ≈ 0.875 (top of ls=0.25!)
    teacher = trainer.KDTeacherSpec(
        model=t_mod,
        weight=1.0,
        input_norm="raw_ct200",
        input_depth=16,
        label_smoothing=0.25,
        arch="paranke_resunet3d",
        name="studio_softloss_ema",
    )
    m_v = torch.ones((2, 1, 32, 32), dtype=torch.bool)
    is_blank = torch.tensor([False, False], dtype=torch.bool)

    loss = trainer.compute_multi_norm_kd_loss(
        raw_l,
        out["focused_17"],
        [teacher],
        valid_fwd_mask=m_v,
        is_blank_tile=is_blank,
        target_lo=0.25,
        target_hi=0.75,
        device=torch.device("cpu"),
        use_amp=False,
        amp_dtype=torch.float32,
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert t_mod.calls == 1 and t_mod.seen_shapes == [(2, 1, 16, 32, 32)]
    loss.backward()
    for p in student_bb.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


# --------------------------------------------------------------------------- 2. Exact ls=0.25 -> [0.25, 0.75] Recalibration Math


def test_teacher_ls_045_recalibration_and_arith_vs_geom_fusion_exact() -> None:
    """Verify `studio_softloss_ema` (`ls=0.45` default), `--teacher-temp 2.5`, and `arith` vs `geom` fusion."""
    assert trainer.infer_default_teacher_ls("studio_softloss_ema.safetensors", {"arch": "paranke_resunet3d"}) == pytest.approx(0.45)
    assert trainer.infer_default_teacher_ls("studio_multiscroll_cpt_ema.safetensors", {"arch": "paranke_resunet3d"}) == pytest.approx(0.0)
    assert trainer.infer_default_teacher_ls("expanded9_model.safetensors", {"arch": "paranke_resunet3d"}) == pytest.approx(0.0)
    assert trainer.infer_default_teacher_ls("ka_v4_w35.safetensors", {"arch": "koine_6stage_unet"}) == pytest.approx(0.5)

    # ls=0.45 has floor=0.225, ceil=0.775 -> maps [0.225, 0.500, 0.775] -> student [0.25, 0.50, 0.75]!
    p_raw = torch.tensor([0.225, 0.500, 0.775], dtype=torch.float32)
    p_cal = recalibrate_label_smoothed_prob(p_raw, label_smoothing=0.45, eps=1e-4)
    y_kd = 0.25 + 0.50 * p_cal
    assert float(y_kd[0]) == pytest.approx(0.25, abs=1e-3)
    assert float(y_kd[1]) == pytest.approx(0.50, abs=1e-5)
    assert float(y_kd[2]) == pytest.approx(0.75, abs=1e-3)

    t_mod = _StubParanke16Teacher(logit_val=float(np.log(0.775 / 0.225)))
    teacher = trainer.KDTeacherSpec(
        model=t_mod, weight=1.0, input_norm="raw_ct200", input_depth=16,
        label_smoothing=0.45, arch="paranke_resunet3d", name="studio_softloss_ema",
    )
    raw_l = torch.zeros((1, 1, 16, 16), dtype=torch.float32, requires_grad=True)
    foc17 = torch.cat((torch.zeros((1, 1, 17, 16, 16)), torch.full((1, 1, 17, 16, 16), 0.5)), dim=1)
    m_v = torch.ones((1, 1, 16, 16), dtype=torch.bool)
    l_kd = trainer.compute_multi_norm_kd_loss(
        raw_l, foc17, [teacher],
        valid_fwd_mask=m_v, is_blank_tile=torch.tensor([False]),
        target_lo=0.25, target_hi=0.75,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        kd_mode="prob_bce",
    )
    raw_l1 = torch.ones((1, 1, 16, 16), dtype=torch.float32, requires_grad=True)
    l_kd1 = trainer.compute_multi_norm_kd_loss(
        raw_l1, foc17, [teacher],
        valid_fwd_mask=m_v, is_blank_tile=torch.tensor([False]),
        target_lo=0.25, target_hi=0.75,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        kd_mode="prob_bce",
    )
    expected_bce1 = float(F.binary_cross_entropy_with_logits(torch.tensor(1.0), y_kd[2]))
    assert float(l_kd.item()) == pytest.approx(float(np.log(2.0)), abs=1e-4)
    assert float(l_kd1.item()) == pytest.approx(expected_bce1, abs=1e-4)

    # Verify BOTH `arith` (default: NO floor veto!) AND `geom` when softloss hits floor (`p_cal ≈ 1e-4`)
    # while cpt_ema (ls=0.0, T=2.5) predicts faint ink (`logit=-3.07 -> sigmoid(-3.07/2.5)=0.2265`)!
    t_cpt = _StubParanke16Teacher(logit_val=-3.07)
    t_soft_floor = _StubParanke16Teacher(logit_val=-10.0)  # hits eps=1e-4 floor!
    spec_cpt = trainer.KDTeacherSpec(
        model=t_cpt, weight=0.5, input_norm="raw_ct200", input_depth=16,
        label_smoothing=0.0, arch="paranke_resunet3d", name="studio_multiscroll_cpt_ema",
    )
    spec_soft = trainer.KDTeacherSpec(
        model=t_soft_floor, weight=0.5, input_norm="raw_ct200", input_depth=16,
        label_smoothing=0.45, arch="paranke_resunet3d", name="studio_softloss_ema",
    )
    p_cpt_t25 = float(torch.sigmoid(torch.tensor(-3.07 / 2.5)))
    assert p_cpt_t25 == pytest.approx(0.2265, abs=1e-3)
    p_soft_fl = float(recalibrate_label_smoothed_prob(torch.sigmoid(torch.tensor(-10.0)), label_smoothing=0.45, eps=1e-4))
    p_arith = 0.5 * p_cpt_t25 + 0.5 * p_soft_fl  # ≈ 0.1133 (preserves faint-ink signal!)
    p_geom = math.sqrt(p_cpt_t25 * p_soft_fl)    # ≈ 0.0048 (vetoed by softloss floor!)
    assert p_arith > 20.0 * p_geom

    raw_l2 = torch.full((1, 1, 16, 16), 0.7, dtype=torch.float32, requires_grad=True)
    l_arith = trainer.compute_multi_norm_kd_loss(
        raw_l2, foc17, [spec_soft, spec_cpt],
        valid_fwd_mask=m_v, is_blank_tile=torch.tensor([False]),
        target_lo=0.25, target_hi=0.75,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=2.5, teacher_fusion="arith", kd_mode="prob_bce",
    )
    l_geom = trainer.compute_multi_norm_kd_loss(
        raw_l2, foc17, [spec_soft, spec_cpt],
        valid_fwd_mask=m_v, is_blank_tile=torch.tensor([False]),
        target_lo=0.25, target_hi=0.75,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=2.5, teacher_fusion="geom", kd_mode="prob_bce",
    )
    exp_arith = float(F.binary_cross_entropy_with_logits(torch.tensor(0.7), torch.tensor(0.25 + 0.50 * p_arith)))
    exp_geom = float(F.binary_cross_entropy_with_logits(torch.tensor(0.7), torch.tensor(0.25 + 0.50 * p_geom)))
    assert float(l_arith.item()) == pytest.approx(exp_arith, abs=1e-4)
    assert float(l_geom.item()) == pytest.approx(exp_geom, abs=1e-4)


# --------------------------------------------------------------------------- 3. Blank-Tile & Reversed-Verso Strict Zero KD Guard


def test_kd_loss_strictly_zero_on_blank_and_reversed_tiles() -> None:
    """KD MUST be strictly `0.0` (and skip teacher forward!) on blank-papyrus and reversed-verso tiles."""
    t_mod = _StubParanke16Teacher(logit_val=3.0)
    teacher = trainer.KDTeacherSpec(
        model=t_mod, weight=1.0, input_norm="raw_ct200", input_depth=16,
        label_smoothing=0.25, arch="paranke_resunet3d", name="studio_softloss_ema",
    )
    foc17 = torch.cat((torch.zeros((3, 1, 17, 16, 16)), torch.full((3, 1, 17, 16, 16), 0.4)), dim=1)
    raw_l = torch.randn((3, 1, 16, 16), requires_grad=True)

    # Case A: tile 0 = blank forward, tile 1 = reversed verso, tile 2 = blank forward -> ALL masked out!
    is_rev = torch.tensor([False, True, False])
    is_blank = torch.tensor([True, False, True])
    valid_fwd = torch.ones((3, 1, 16, 16), dtype=torch.bool) & (~is_rev.view(-1, 1, 1, 1))
    l_zero = trainer.compute_multi_norm_kd_loss(
        raw_l, foc17, [teacher],
        valid_fwd_mask=valid_fwd, is_blank_tile=is_blank,
        target_lo=0.25, target_hi=0.75,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
    )
    assert float(l_zero.item()) == 0.0
    assert t_mod.calls == 0, "Teacher forward should be completely skipped on all-blank/all-rev batches!"

    # Case B: mixed batch — tile 0 = ink forward, tile 1 = blank forward, tile 2 = reversed verso
    # Teacher runs ONLY on tile 0 (batch=1), and blank/reversed tiles receive ZERO KD gradient!
    raw_l2 = torch.randn((3, 1, 16, 16), requires_grad=True)
    is_rev2 = torch.tensor([False, False, True])
    is_blank2 = torch.tensor([False, True, False])
    valid_fwd2 = torch.ones((3, 1, 16, 16), dtype=torch.bool) & (~is_rev2.view(-1, 1, 1, 1))
    l_mix = trainer.compute_multi_norm_kd_loss(
        raw_l2, foc17, [teacher],
        valid_fwd_mask=valid_fwd2, is_blank_tile=is_blank2,
        target_lo=0.25, target_hi=0.75,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
    )
    assert t_mod.calls == 1 and t_mod.seen_shapes[-1] == (1, 1, 16, 16, 16)
    l_mix.backward()
    assert raw_l2.grad is not None
    assert float(raw_l2.grad[0].abs().max()) > 0.0
    assert float(raw_l2.grad[1].abs().max()) == 0.0, "Blank tile received non-zero KD gradient!"
    assert float(raw_l2.grad[2].abs().max()) == 0.0, "Reversed verso tile received non-zero KD gradient!"


# --------------------------------------------------------------------------- 4. `--p-intensity-aug 0.0` Leaves Raw CT Unperturbed


def test_p_intensity_aug_zero_preserves_exact_raw_ct200_and_cli_parse(tmp_path: Path) -> None:
    """`--p-intensity-aug 0.0` must leave `raw_ct200` strictly unperturbed vs eval (no Hounsfield drift)."""
    shard_p = tmp_path / "sh0.npz"
    _write_synthetic_shard(shard_p, seed=7, with_ink=True)

    ds_tr0 = trainer.DualChannelSlabShardDataset(
        [shard_p],
        pure_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        seed=123,
    )
    ds_ev = trainer.DualChannelSlabShardDataset(
        [shard_p],
        pure_raw200=True,
        tile_size=64,
        train=False,
        max_d_off_jitter=0.0,
        seed=123,
    )
    x_tr0 = ds_tr0[0]["x"][1]  # raw_ct200 channel
    x_ev = ds_ev[0]["x"][1]
    assert torch.allclose(x_tr0, x_ev, atol=1e-6), "p_intensity_aug=0.0 perturbed raw_ct200!"

    # Verify p_intensity_aug=1.0 DOES perturb raw_ct200
    ds_tr1 = trainer.DualChannelSlabShardDataset(
        [shard_p],
        pure_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=1.0,
        seed=123,
    )
    x_tr1 = ds_tr1[0]["x"][1]
    assert float((x_tr1 - x_ev).abs().max()) > 1e-3

    # Verify CLI parsing for --p-intensity-aug and --teacher-ls
    cfg = trainer.parse_args([
        "--init-ckpt", "init.safetensors",
        "--train-dir", str(tmp_path),
        "--val-dir", str(tmp_path),
        "--out-dir", str(tmp_path / "out"),
        "--p-intensity-aug", "0.0",
        "--teacher-ckpts", "studio_softloss_ema.safetensors,studio_multiscroll_cpt_ema.safetensors",
        "--teacher-weights", "0.5,0.5",
        "--teacher-ls", "0.45,0.0",
        "--teacher-temp", "2.5",
        "--teacher-fusion", "arith",
    ])
    assert cfg.p_intensity_aug == pytest.approx(0.0)
    assert cfg.teacher_ls == "0.45,0.0"
    assert cfg.teacher_temp == pytest.approx(2.5)
    assert cfg.teacher_fusion == "arith"


# --------------------------------------------------------------------------- 5. Provenance Compliance Firewall + Paranke Auto-Load


def test_provenance_firewall_allows_clean_paranke_ink_and_blocks_surface_model_v2(tmp_path: Path) -> None:
    """Clean Paranke ink teachers pass while banned `vesuvius-surface-model-v2` / `reader-v5` / `kalamos-l` fail closed."""
    for ok_name in (
        "studio_softloss_ema.safetensors",
        "studio_multiscroll_cpt_ema.safetensors",
        "expanded9_model.safetensors",
    ):
        p = tmp_path / ok_name
        assert trainer.assert_train_ckpt_compliant(p, role="teacher_ckpt") == p

    for bad_path in (
        tmp_path / "paranke" / "vesuvius-surface-model-v2" / "model.safetensors",
        tmp_path / "surface_model_v2.pth",
        tmp_path / "dinovol_v3_9.6um.pt",
        tmp_path / "dinovol-v3-9.6um.safetensors",
        tmp_path / "vesuvius-hard-negatives" / "model.pt",
        tmp_path / "reader-v5.pt",
        tmp_path / "kalamos-l.safetensors",
        tmp_path / "native.safetensors",
    ):
        with pytest.raises(ValueError, match="Forbidden/non-compliant"):
            trainer.assert_train_ckpt_compliant(bad_path, role="teacher_ckpt")

    # End-to-end load_kd_teachers on a real tiny ParankeResUNet3D `.pt` checkpoint named `studio_softloss_ema.pt`
    tiny_paranke = ParankeResUNet3D(deeper=False, widths=(4, 8, 16, 32, 64))
    ck_p = tmp_path / "studio_softloss_ema.pt"
    torch.save({"ema_state_dict": tiny_paranke.state_dict()}, ck_p)
    loaded = trainer.load_kd_teachers(str(ck_p), device="cpu")
    assert len(loaded) == 1
    assert loaded[0].arch == "paranke_resunet3d"
    assert loaded[0].input_norm == "raw_ct200"
    assert loaded[0].input_depth == 16
    assert loaded[0].label_smoothing == pytest.approx(0.45)

    # Negative / non-finite teacher weights and non-finite floors fail closed!
    with pytest.raises(ValueError, match="teacher_weights"):
        trainer.load_kd_teachers(str(ck_p), teacher_weights_csv="-0.5", device="cpu")
    with pytest.raises(ValueError, match="teacher-floors"):
        trainer.load_kd_teachers(str(ck_p), teacher_floors_csv="nan", device="cpu")


# --------------------------------------------------------------------------- 6. Track 18P: Matched-Temp Hinton KD


def test_matched_temp_kd_zero_bg_bias_smooth_faint_ink_grad_and_blank_guard(tmp_path: Path) -> None:
    """Verify `--kd-mode matched_temp` eliminates one-sided T=2.5 bg lift while boosting faint-ink grad."""
    foc17 = torch.cat((torch.zeros((1, 1, 17, 8, 8)), torch.full((1, 1, 17, 8, 8), 0.5)), dim=1)
    m_v = torch.ones((1, 1, 8, 8), dtype=torch.bool)
    not_blank = torch.tensor([False])
    lo, hi, T = 0.25, 0.75, 2.5

    # (a) Exact zero stationary-point bias on negative background (t_logit = -5.0 -> true p_s* = 0.253346, NOT 0.3096!)
    t_bg = trainer.KDTeacherSpec(
        model=_StubParanke16Teacher(logit_val=-5.0),
        weight=1.0,
        input_norm="raw_ct200",
        input_depth=16,
        label_smoothing=0.0,
        arch="paranke_resunet3d",
        name="studio_multiscroll_cpt_ema",
    )
    true_bg_p = lo + (hi - lo) * float(torch.sigmoid(torch.tensor(-5.0)))
    assert true_bg_p == pytest.approx(0.253346, abs=1e-5)

    # Optimize from BOTH above (p=0.50) and below target_lo (p=0.18) -> both converge cleanly to 0.253346!
    for init_p in (0.50, 0.18):
        raw_opt = torch.full((1, 1, 8, 8), math.log(init_p / (1.0 - init_p)), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([raw_opt], lr=0.05)
        for _ in range(350):
            opt.zero_grad()
            loss = trainer.compute_multi_norm_kd_loss(
                raw_opt, foc17, [t_bg],
                valid_fwd_mask=m_v, is_blank_tile=not_blank,
                target_lo=lo, target_hi=hi,
                device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
                teacher_temp=T, kd_mode="matched_temp",
            )
            loss.backward()
            opt.step()
        got_p = float(torch.sigmoid(raw_opt).mean().item())
        assert got_p == pytest.approx(true_bg_p, abs=1e-4)

    # At the exact stationary point raw_l = logit(0.253346), matched_temp grad == 0 whereas legacy prob_bce pulls UP!
    raw_star = torch.full((1, 1, 8, 8), math.log(true_bg_p / (1.0 - true_bg_p)), dtype=torch.float32, requires_grad=True)
    l_mt_star = trainer.compute_multi_norm_kd_loss(
        raw_star, foc17, [t_bg],
        valid_fwd_mask=m_v, is_blank_tile=not_blank,
        target_lo=lo, target_hi=hi,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=T, kd_mode="matched_temp",
    )
    g_mt_star = float(torch.autograd.grad(l_mt_star, raw_star)[0].sum().item())
    assert abs(g_mt_star) < 1e-4

    l_pb_star = trainer.compute_multi_norm_kd_loss(
        raw_star, foc17, [t_bg],
        valid_fwd_mask=m_v, is_blank_tile=not_blank,
        target_lo=lo, target_hi=hi,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=T, kd_mode="prob_bce",
    )
    g_pb_star = float(torch.autograd.grad(l_pb_star, raw_star)[0].sum().item())
    assert g_pb_star < -0.04, "Sanity check: legacy one-sided prob_bce at T=2.5 pulls negative bg UP!"

    # (b) Smooth non-zero bounded gradient AT raw_l = logit(0.25) AND boosted faint-ink gradient on t_logit = -3.07!
    t_faint = trainer.KDTeacherSpec(
        model=_StubParanke16Teacher(logit_val=-3.07),
        weight=1.0,
        input_norm="raw_ct200",
        input_depth=16,
        label_smoothing=0.0,
        arch="paranke_resunet3d",
        name="studio_multiscroll_cpt_ema",
    )
    raw_at_lo = torch.full((1, 1, 8, 8), math.log(0.25 / 0.75), dtype=torch.float32, requires_grad=True)
    l_lo_bg = trainer.compute_multi_norm_kd_loss(
        raw_at_lo, foc17, [t_bg],
        valid_fwd_mask=m_v, is_blank_tile=not_blank,
        target_lo=lo, target_hi=hi,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=T, kd_mode="matched_temp",
    )
    g_lo_bg = float(torch.autograd.grad(l_lo_bg, raw_at_lo)[0].mean().item()) * 64.0
    assert math.isfinite(g_lo_bg) and (-1.5 < g_lo_bg < -1e-3)

    # Compare faint-ink grad (at student bg 0.253346) for matched_temp T=2.5 vs T=1.0 prob_bce
    l_faint_mt = trainer.compute_multi_norm_kd_loss(
        raw_star, foc17, [t_faint],
        valid_fwd_mask=m_v, is_blank_tile=not_blank,
        target_lo=lo, target_hi=hi,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=T, kd_mode="matched_temp",
    )
    l_faint_t1 = trainer.compute_multi_norm_kd_loss(
        raw_star, foc17, [t_faint],
        valid_fwd_mask=m_v, is_blank_tile=not_blank,
        target_lo=lo, target_hi=hi,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=1.0, kd_mode="prob_bce",
    )
    g_faint_mt = float(torch.autograd.grad(l_faint_mt, raw_star)[0].sum().item())
    g_faint_t1 = float(torch.autograd.grad(l_faint_t1, raw_star)[0].sum().item())
    assert g_faint_mt < 0.0 and abs(g_faint_mt) > 5.0 * abs(g_faint_t1)
    assert abs(g_faint_mt) < 1.5, "Matched-temp gradient must remain smoothly bounded (no 1/u explosion!)"

    # (c) Dual-teacher fusion (softloss ls=0.45 + cpt_ema ls=0.0): exact zero bias when both agree on z=+1.0!
    p_soft_for_z1 = 0.225 + 0.55 * float(torch.sigmoid(torch.tensor(1.0)))
    t_soft_z1 = trainer.KDTeacherSpec(
        model=_StubParanke16Teacher(logit_val=math.log(p_soft_for_z1 / (1.0 - p_soft_for_z1))),
        weight=0.5, input_norm="raw_ct200", input_depth=16, label_smoothing=0.45,
        arch="paranke_resunet3d", name="studio_softloss_ema",
    )
    t_cpt_z1 = trainer.KDTeacherSpec(
        model=_StubParanke16Teacher(logit_val=1.0),
        weight=0.5, input_norm="raw_ct200", input_depth=16, label_smoothing=0.0,
        arch="paranke_resunet3d", name="studio_multiscroll_cpt_ema",
    )
    true_z1_p = lo + (hi - lo) * float(torch.sigmoid(torch.tensor(1.0)))
    raw_z1 = torch.full((1, 1, 8, 8), math.log(true_z1_p / (1.0 - true_z1_p)), dtype=torch.float32, requires_grad=True)
    l_dual_z1 = trainer.compute_multi_norm_kd_loss(
        raw_z1, foc17, [t_soft_z1, t_cpt_z1],
        valid_fwd_mask=m_v, is_blank_tile=not_blank,
        target_lo=lo, target_hi=hi,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=T, teacher_fusion="arith", kd_mode="matched_temp",
    )
    g_dual_z1 = float(torch.autograd.grad(l_dual_z1, raw_z1)[0].sum().item())
    assert abs(g_dual_z1) < 1e-4

    # (d) Blank & reversed tiles STILL get strictly 0.0 KD loss & 0.0 KD grad under matched_temp!
    t_mod_g = _StubParanke16Teacher(logit_val=2.5)
    t_guard = trainer.KDTeacherSpec(
        model=t_mod_g, weight=1.0, input_norm="raw_ct200", input_depth=16,
        label_smoothing=0.0, arch="paranke_resunet3d", name="studio_multiscroll_cpt_ema",
    )
    foc3 = torch.cat((torch.zeros((3, 1, 17, 8, 8)), torch.full((3, 1, 17, 8, 8), 0.4)), dim=1)
    raw3 = torch.randn((3, 1, 8, 8), requires_grad=True)
    is_rev3 = torch.tensor([False, False, True])
    is_blank3 = torch.tensor([False, True, False])
    valid_fwd3 = torch.ones((3, 1, 8, 8), dtype=torch.bool) & (~is_rev3.view(-1, 1, 1, 1))
    l_mix_mt = trainer.compute_multi_norm_kd_loss(
        raw3, foc3, [t_guard],
        valid_fwd_mask=valid_fwd3, is_blank_tile=is_blank3,
        target_lo=lo, target_hi=hi,
        device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
        teacher_temp=T, kd_mode="matched_temp",
    )
    assert t_mod_g.calls == 1 and t_mod_g.seen_shapes[-1] == (1, 1, 16, 8, 8)
    l_mix_mt.backward()
    assert raw3.grad is not None
    assert float(raw3.grad[0].abs().max()) > 0.0
    assert float(raw3.grad[1].abs().max()) == 0.0, "Blank tile got non-zero matched_temp KD grad!"
    assert float(raw3.grad[2].abs().max()) == 0.0, "Reversed tile got non-zero matched_temp KD grad!"

    # (e) CLI parsing for --kd-mode (v10 backward-compatible default prob_bce + explicit matched_temp)
    cfg_def = trainer.parse_args([
        "--init-ckpt", "init.safetensors", "--train-dir", str(tmp_path),
        "--val-dir", str(tmp_path), "--out-dir", str(tmp_path / "o1"),
    ])
    assert cfg_def.kd_mode == "prob_bce"
    cfg_pb = trainer.parse_args([
        "--init-ckpt", "init.safetensors", "--train-dir", str(tmp_path),
        "--val-dir", str(tmp_path), "--out-dir", str(tmp_path / "o1b"),
        "--kd-mode", "prob_bce", "--teacher-temp", "1.0",
    ])
    assert cfg_pb.kd_mode == "prob_bce"
    cfg_mt = trainer.parse_args([
        "--init-ckpt", "init.safetensors", "--train-dir", str(tmp_path),
        "--val-dir", str(tmp_path), "--out-dir", str(tmp_path / "o2"),
        "--kd-mode", "matched_temp", "--teacher-temp", "2.5",
    ])
    assert cfg_mt.kd_mode == "matched_temp"
    with pytest.raises(ValueError, match="kd_mode"):
        trainer.compute_multi_norm_kd_loss(
            raw_star, foc17, [t_bg],
            valid_fwd_mask=m_v, is_blank_tile=not_blank,
            target_lo=lo, target_hi=hi,
            device=torch.device("cpu"), use_amp=False, amp_dtype=torch.float32,
            kd_mode="bad_mode",
        )
