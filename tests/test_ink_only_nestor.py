"""Regression checks for Nestor's ink-only / positive-unlabeled shard semantics & `--kd-on-ignore`.

Ink-only shards deliberately use ``CLASS_IGNORE`` for every unlabeled papyrus
pixel. By default (`kd_on_ignore=False`), all supervised and KD masks stay
strictly restricted to labeled pixels. With opt-in `--kd-on-ignore`, forward
non-blank teacher KD also supervises valid CT ``CLASS_IGNORE`` papyrus pixels
(excluding zero-padded/air voxels, blank tiles, and reversed tiles) while BCE
and SoftDice remain strictly restricted to labeled pixels.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vesuvius3d.train.dataset import CLASS_IGNORE, CLASS_INK, ShardDatasetSpec, save_shard_npz


def _load_trainer():
    path = REPO_ROOT / "scripts" / "train_nestor_af_lpai.py"
    spec = importlib.util.spec_from_file_location("train_nestor_af_lpai_ink_only", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _ZeroTeacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return torch.full(
            (x.shape[0], 1, x.shape[-2], x.shape[-1]), 2.0, dtype=torch.float32, device=x.device
        )


def test_ink_only_dual_dataset_loads_and_exposes_ct_valid_mask(tmp_path: Path) -> None:
    ct = np.full((25, 64, 64), 100, dtype=np.uint8)
    ct[:, :8, :] = 0  # invalid air/border padding (must stay excluded even under --kd-on-ignore)
    ct_ssr = np.full_like(ct, 95)
    mask = np.full((64, 64), CLASS_IGNORE, dtype=np.uint8)
    mask[20:30, 20:30] = CLASS_INK
    path = save_shard_npz(
        tmp_path / "ink_only.npz",
        ShardDatasetSpec(ct_nat=ct, ct_ssr=ct_ssr, ink_mask=mask, scroll="INK", shard_id="ink_only"),
    )
    trainer = _load_trainer()
    ds = trainer.DualChannelSlabShardDataset(
        [path],
        dual_channel_raw200=True,
        tile_size=64,
        train=False,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
    )
    out = ds[0]
    assert torch.isfinite(out["x"]).all()
    assert int(out["y_ink"].sum()) == 100
    assert int(out["valid_mask"].sum()) == 100
    assert int(out["ct_valid_mask"].sum()) == 56 * 64
    assert int(out["ct_valid_mask"][:, :8, :].sum()) == 0
    assert int(out["hard_neg_mask"].sum()) == 0
    assert not bool(out["is_blank_tile"])


def test_ink_only_kd_default_vs_kd_on_ignore_and_cli_parsing() -> None:
    trainer = _load_trainer()
    h = w = 8
    raw = torch.zeros((1, 1, h, w), requires_grad=True)
    valid = torch.zeros((1, 1, h, w), dtype=torch.bool)
    valid[..., 2:4, 2:4] = True  # labeled ink pixels only
    ct_valid = torch.ones((1, 1, h, w), dtype=torch.bool)
    ct_valid[..., :2, :] = False  # air/padding border
    y = torch.ones_like(raw)

    # 1. Native BCE strictly respects valid_mask (zero grad on CLASS_IGNORE)
    y_sm = 0.25 + 0.50 * y
    l_bce = F.binary_cross_entropy_with_logits(raw[valid], y_sm[valid])
    l_bce.backward(retain_graph=True)
    assert float(raw.grad[~valid].abs().max()) == 0.0
    assert float(raw.grad[valid].abs().max()) > 0.0

    # 2. Default KD (kd_on_ignore=False): zero grad on CLASS_IGNORE
    raw.grad.zero_()
    teacher_mod = _ZeroTeacher()
    teacher = trainer.KDTeacherSpec(
        model=teacher_mod,
        weight=1.0,
        input_norm="raw_ct200",
        input_depth=16,
        label_smoothing=0.0,
        arch="paranke_resunet3d",
        name="zero",
    )
    focused = torch.zeros((1, 2, 17, h, w))
    kd = trainer.compute_multi_norm_kd_loss(
        raw,
        focused,
        [teacher],
        valid_fwd_mask=valid,
        is_blank_tile=torch.tensor([False]),
        target_lo=0.25,
        target_hi=0.75,
        device=torch.device("cpu"),
        use_amp=False,
        amp_dtype=torch.float32,
    )
    assert torch.isfinite(kd)
    kd.backward()
    assert float(raw.grad[~valid].abs().max()) == 0.0
    assert float(raw.grad[valid].abs().max()) > 0.0
    assert teacher_mod.calls == 1

    # 3. Opt-in --kd-on-ignore: supervises valid CT CLASS_IGNORE papyrus, ZERO grad on ct==0 air/pad,
    #    ZERO grad on blank tiles, ZERO grad on reversed tiles!
    raw.grad.zero_()
    kd_ign = trainer.compute_multi_norm_kd_loss(
        raw,
        focused,
        [teacher],
        valid_fwd_mask=ct_valid,
        is_blank_tile=torch.tensor([False]),
        target_lo=0.25,
        target_hi=0.75,
        device=torch.device("cpu"),
        use_amp=False,
        amp_dtype=torch.float32,
        kd_mode="matched_temp",
        teacher_temp=2.5,
    )
    assert torch.isfinite(kd_ign)
    kd_ign.backward()
    ignore_papyrus = ct_valid & (~valid)
    assert float(raw.grad[ignore_papyrus].abs().max()) > 0.0
    assert float(raw.grad[~ct_valid].abs().max()) == 0.0

    # Blank tiles still strictly skip KD even when ct_valid is True!
    raw.grad.zero_()
    calls_before = teacher_mod.calls
    kd_blank = trainer.compute_multi_norm_kd_loss(
        raw,
        focused,
        [teacher],
        valid_fwd_mask=ct_valid,
        is_blank_tile=torch.tensor([True]),
        target_lo=0.25,
        target_hi=0.75,
        device=torch.device("cpu"),
        use_amp=False,
        amp_dtype=torch.float32,
    )
    assert float(kd_blank.detach()) == 0.0
    assert teacher_mod.calls == calls_before

    # All-CLASS_IGNORE tile with kd_on_ignore=False returns autograd-connected exact 0.0
    raw2 = torch.randn((1, 1, h, w), requires_grad=True)
    empty = torch.zeros_like(valid)
    kd0 = trainer.compute_multi_norm_kd_loss(
        raw2,
        focused,
        [teacher],
        valid_fwd_mask=empty,
        is_blank_tile=torch.tensor([False]),
        target_lo=0.25,
        target_hi=0.75,
        device=torch.device("cpu"),
        use_amp=False,
        amp_dtype=torch.float32,
    )
    assert float(kd0.detach()) == 0.0
    assert teacher_mod.calls == calls_before

    # CLI default False vs opt-in True
    cfg_def = trainer.parse_args(["--paranke-slim", "--val-dir", "/tmp/v", "--out-dir", "/tmp/o", "--train-dir", "/tmp/t"])
    assert cfg_def.kd_on_ignore is False
    assert cfg_def.save_step0_best is True
    assert cfg_def.export_final_safetensors is False
    cfg_on = trainer.parse_args(
        [
            "--paranke-slim",
            "--val-dir",
            "/tmp/v",
            "--out-dir",
            "/tmp/o",
            "--train-dir",
            "/tmp/t",
            "--kd-on-ignore",
            "--pu-safe-loss",
            "--pu-bg-thresh",
            "0.04",
            "--no-save-step0-best",
            "--export-final-safetensors",
        ]
    )
    assert cfg_on.kd_on_ignore is True
    assert cfg_on.pu_safe_loss is True
    assert abs(cfg_on.pu_bg_thresh - 0.04) < 1e-8
    assert cfg_on.save_step0_best is False
    assert cfg_on.export_final_safetensors is True


def test_pu_safe_supervision_masks_prevent_positive_only_prior_collapse() -> None:
    trainer = _load_trainer()
    # Batch of 3 tiles (8x8):
    #   b=0: dense tile (ink + bg labeled) -> unchanged BCE + SoftDice
    #   b=1: PU ink-only tile (bg_px==0) with confident teacher bg -> balanced BCE, ZERO SoftDice, ambiguous halo ignored
    #   b=2: PU ink-only tile with NO confident teacher bg -> fail-closed excluded from BOTH BCE & SoftDice!
    m_v = torch.zeros((3, 1, 8, 8), dtype=torch.bool)
    y_f = torch.zeros((3, 1, 8, 8), dtype=torch.float32)
    ct_valid = torch.ones((3, 1, 8, 8), dtype=torch.bool)
    ct_valid[:, :, :1, :] = False  # top border is air/pad
    fwd_mask = torch.ones((3, 1, 1, 1), dtype=torch.bool)  # exact trainer broadcast shape (B,1,1,1)
    is_blank = torch.tensor([False, False, False])

    # b=0 dense
    m_v[0, :, 1:, :] = True
    y_f[0, :, 2:4, 2:4] = 1.0
    # b=1 PU ink-only (only 4 ink px labeled; 0 bg px labeled)
    m_v[1, :, 2:4, 2:4] = True
    y_f[1, :, 2:4, 2:4] = 1.0
    # b=2 PU ink-only with high teacher prob everywhere (no confident bg)
    m_v[2, :, 2:4, 2:4] = True
    y_f[2, :, 2:4, 2:4] = 1.0

    p_t = torch.full((3, 1, 8, 8), 0.25, dtype=torch.float32)  # ambiguous halo default
    p_t[1, :, 4:8, :] = 0.01  # 32 confident bg pixels on b=1 (all valid CT!)
    p_t[1, :, 0, :] = 0.00    # invalid air row (must stay excluded!)

    m_bce, y_bce, m_dice = trainer.build_pu_safe_supervision_masks(
        m_v=m_v,
        y_f=y_f,
        ct_valid=ct_valid,
        fwd_mask=fwd_mask,
        is_blank_tile=is_blank,
        p_teacher_cal=p_t,
        pu_bg_thresh=0.05,
        min_pu_bg_px=16,
    )
    # b=0 dense: exact original masks
    assert torch.equal(m_bce[0], m_v[0])
    assert torch.equal(m_dice[0], m_v[0])
    assert torch.equal(y_bce[0], y_f[0])
    # b=1 PU: SoftDice strictly disabled; BCE includes 4 ink px (y=1) + 32 confident bg px (y=0); ambiguous & air excluded!
    assert int(m_dice[1].sum()) == 0
    assert int((m_bce[1] & (y_bce[1] > 0.5)).sum()) == 4
    assert int((m_bce[1] & (y_bce[1] < 0.5)).sum()) == 32
    assert int(m_bce[1, :, 0, :].sum()) == 0  # air row excluded
    assert int(m_bce[1, :, 1, :].sum()) == 0  # ambiguous p=0.25 row excluded
    # b=2 PU without confident bg: fail-closed excluded from BOTH BCE and SoftDice!
    assert int(m_bce[2].sum()) == 0
    assert int(m_dice[2].sum()) == 0

    # Verify compute_multi_norm_kd_loss(..., return_teacher_prob=True) returns valid [0,1] probs
    raw = torch.zeros((1, 1, 8, 8), requires_grad=True)
    teacher = trainer.KDTeacherSpec(
        model=_ZeroTeacher(),
        weight=1.0,
        input_norm="raw_ct200",
        input_depth=16,
        label_smoothing=0.0,
        arch="paranke_resunet3d",
        name="zero",
    )
    loss_kd, p_cal = trainer.compute_multi_norm_kd_loss(
        raw,
        torch.zeros((1, 2, 17, 8, 8)),
        [teacher],
        valid_fwd_mask=ct_valid[:1],
        is_blank_tile=torch.tensor([False]),
        target_lo=0.25,
        target_hi=0.75,
        device=torch.device("cpu"),
        use_amp=False,
        amp_dtype=torch.float32,
        teacher_temp=2.5,
        kd_mode="matched_temp",
        return_teacher_prob=True,
    )
    assert torch.isfinite(loss_kd)
    assert p_cal is not None and p_cal.shape == raw.shape
    # _ZeroTeacher outputs logit +2.0 -> sigmoid(2.0) ~= 0.8808 at T=1.0!
    assert float(p_cal.mean()) > 0.85


class _ConstFocus(nn.Module):
    def __init__(self, dz_val: float = 2.0) -> None:
        super().__init__()
        self.in_ch = 1
        self.dz_val = float(dz_val)
        self.dummy = nn.Parameter(torch.zeros(1))

    def offset_and_side(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, _, h, w = x.shape
        dz = torch.full((b, 1, h, w), self.dz_val, device=x.device, dtype=torch.float32)
        side = torch.zeros((b, 1), device=x.device, dtype=torch.float32)
        return dz, side, side


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_ch = 1
        self.conv = nn.Conv3d(1, 1, kernel_size=(17, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).squeeze(2)


def test_m7_warp_edge_dropout_and_cross_focus_af_bypass(tmp_path: Path) -> None:
    trainer = _load_trainer()
    # Linearly graded depth volume so axial shifts produce exact, detectable changes!
    z_grad = np.linspace(40.0, 180.0, 25, dtype=np.float32)[:, None, None]
    ct = np.broadcast_to(z_grad, (25, 64, 64)).copy().astype(np.uint8)
    ct_ssr = ct.copy()
    mask = np.full((64, 64), CLASS_IGNORE, dtype=np.uint8)
    mask[24:40, 24:40] = CLASS_INK
    path = save_shard_npz(
        tmp_path / "m7_warp_test.npz",
        ShardDatasetSpec(ct_nat=ct, ct_ssr=ct_ssr, ink_mask=mask, scroll="WARP", shard_id="m7_warp_test"),
    )

    # 1. Default opt-in flags are strictly 0.0 and bit-exact reproducible
    ds_base_a = trainer.DualChannelSlabShardDataset(
        [path],
        dual_channel_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        seed=123,
    )
    ds_base_b = trainer.DualChannelSlabShardDataset(
        [path],
        dual_channel_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        p_m7_warp=0.0,
        m7_warp_amp=0.0,
        p_edge_dropout=0.0,
        seed=123,
    )
    out_a = ds_base_a[0]
    out_b = ds_base_b[0]
    assert torch.equal(out_a["x"], out_b["x"])
    assert torch.equal(out_a["ct_valid_mask"], out_b["ct_valid_mask"])

    # 2. 2D M7 height-warp dh(y, x): raw_ct200 varies spatially across (y, x) while finite and label-aligned
    ds_warp = trainer.DualChannelSlabShardDataset(
        [path],
        dual_channel_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        p_m7_warp=1.0,
        m7_warp_amp=1.8,
        seed=123,
    )
    out_w = ds_warp[0]
    assert torch.isfinite(out_w["x"]).all()
    raw_mid_base = out_a["x"][1, 10]
    raw_mid_warp = out_w["x"][1, 10]
    assert float(raw_mid_base.std()) < 1e-5
    assert float(raw_mid_warp.std()) > 1e-3  # smooth 2D depth variation applied!
    assert int(out_w["y_ink"].sum()) == 256  # labels stay spatially aligned!

    # 3. Sheet-edge dropout: masks ct_valid_mask & valid_mask on cutout, never turns ink or sparse-blank into wrong type!
    ds_edge = trainer.DualChannelSlabShardDataset(
        [path],
        dual_channel_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        p_edge_dropout=1.0,
        seed=77,
    )
    cut_observed = False
    for _ in range(12):
        oe = ds_edge[0]
        assert torch.isfinite(oe["x"]).all()
        assert not bool(oe["is_blank_tile"])
        if int(oe["ct_valid_mask"].sum()) < 64 * 64:
            cut_observed = True
            assert int(oe["valid_mask"].sum()) <= int(oe["ct_valid_mask"].sum())
            assert not bool((oe["valid_mask"] & (~oe["ct_valid_mask"])).any())
    assert cut_observed

    # 3b. Sparse-labeled blank tile must NEVER flip is_blank_tile -> False under edge dropout,
    #     and reversed tile with edge dropout keeps cut pixels excluded!
    from vesuvius3d.train.dataset import CLASS_SHEET_BG

    blank_mask = np.full((64, 64), CLASS_IGNORE, dtype=np.uint8)
    blank_mask[0:6, 0:6] = CLASS_SHEET_BG  # sparse corner blank label
    blank_path = save_shard_npz(
        tmp_path / "sparse_blank.npz",
        ShardDatasetSpec(ct_nat=ct, ct_ssr=ct_ssr, ink_mask=blank_mask, scroll="BLK", shard_id="sparse_blank"),
    )
    ds_blank_edge = trainer.DualChannelSlabShardDataset(
        [blank_path],
        dual_channel_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        p_edge_dropout=1.0,
        seed=91,
    )
    for _ in range(16):
        ob = ds_blank_edge[0]
        assert bool(ob["is_blank_tile"]) is True
        assert int(ob["valid_mask"].sum()) > 0

    ds_rev_edge = trainer.DualChannelSlabShardDataset(
        [path],
        dual_channel_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_reverse_polarity=1.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        p_edge_dropout=1.0,
        seed=55,
    )
    orv = ds_rev_edge[0]
    assert bool(orv["is_reversed"]) is True
    assert bool(orv["is_blank_tile"]) is False
    assert not bool((orv["valid_mask"] & (~orv["ct_valid_mask"])).any())

    # 3c. Half-configured warp fails closed!
    import pytest

    with pytest.raises(ValueError, match="p_m7_warp and m7_warp_amp"):
        trainer.DualChannelSlabShardDataset([path], p_m7_warp=0.5, m7_warp_amp=0.0)
    with pytest.raises(ValueError, match="p_m7_warp and m7_warp_amp"):
        trainer.DualChannelSlabShardDataset([path], p_m7_warp=0.0, m7_warp_amp=1.8)

    # 4. Cross-Focus Teacher-Student AF bypass: teachers ALWAYS stay AF-centered; student gets dz=0 on bypassed rows!
    focus = _ConstFocus(dz_val=2.0)
    bb = _TinyBackbone()
    mdl = trainer.NestorAutoFocusModel(
        focus=focus,
        backbone=bb,
        arch="test_arch",
        freeze_focus=False,
        read_depth_shift=0.5,
        max_read_dz=2.5,
        p_af_bypass=1.0,
    )
    z_in = torch.linspace(0.0, 1.0, 21, dtype=torch.float32).view(1, 1, 21, 1, 1).expand(2, 1, 21, 8, 8).contiguous()
    mdl.train()
    tr_out = mdl(z_in)
    # Teacher tensor (`focused_17`) used dz=+2.0 while student tensor (`backbone_17`) used dz=0.0!
    assert float((tr_out["focused_17"] - tr_out["backbone_17"]).abs().mean()) > 0.05
    # Verify graph stays connected even under full bypass when focus is unfrozen
    tr_out["ink_logit_raw"].sum().backward()
    assert bb.conv.weight.grad is not None

    # Mixed batch bypass (p_af_bypass=0.5 over B=16): some rows bypassed, some kept AF-centered!
    torch.manual_seed(0)
    mdl_mix = trainer.NestorAutoFocusModel(
        focus=_ConstFocus(dz_val=2.0),
        backbone=_TinyBackbone(),
        arch="test_arch",
        read_depth_shift=0.5,
        max_read_dz=2.5,
        p_af_bypass=0.5,
    )
    mdl_mix.train()
    z_mix = torch.linspace(0.0, 1.0, 21, dtype=torch.float32).view(1, 1, 21, 1, 1).expand(16, 1, 21, 8, 8).contiguous()
    mix_out = mdl_mix(z_mix)
    row_diffs = (mix_out["focused_17"] - mix_out["backbone_17"]).abs().mean(dim=(1, 2, 3, 4))
    assert int((row_diffs > 0.05).sum()) > 0
    assert int((row_diffs < 1e-6).sum()) > 0

    mdl.eval()
    ev_out = mdl(z_in)
    # In eval(), AF bypass is strictly disabled -> focused_17 == backbone_17!
    assert torch.allclose(ev_out["focused_17"], ev_out["backbone_17"], atol=1e-6)

    # 5. CLI default vs opt-in parsing + half-configured CLI fail-closed
    cfg_def = trainer.parse_args(["--paranke-slim", "--val-dir", "/tmp/v", "--out-dir", "/tmp/o", "--train-dir", "/tmp/t"])
    assert cfg_def.p_m7_warp == 0.0 and cfg_def.m7_warp_amp == 0.0 and cfg_def.p_edge_dropout == 0.0 and cfg_def.p_af_bypass == 0.0
    with pytest.raises(SystemExit):
        trainer.parse_args(["--paranke-slim", "--val-dir", "/tmp/v", "--out-dir", "/tmp/o", "--train-dir", "/tmp/t", "--p-m7-warp", "0.5"])
    cfg_on = trainer.parse_args(
        [
            "--paranke-slim",
            "--val-dir", "/tmp/v",
            "--out-dir", "/tmp/o",
            "--train-dir", "/tmp/t",
            "--p-m7-warp", "0.5",
            "--m7-warp-amp", "1.8",
            "--p-edge-dropout", "0.25",
            "--p-af-bypass", "0.5",
        ]
    )
    assert abs(cfg_on.p_m7_warp - 0.5) < 1e-8
    assert abs(cfg_on.m7_warp_amp - 1.8) < 1e-8
    assert abs(cfg_on.p_edge_dropout - 0.25) < 1e-8
    assert abs(cfg_on.p_af_bypass - 0.5) < 1e-8

    # 6. Peel-native mode: bypass_af_all skips focus in BOTH train() & eval(), peel_void_mode & crack_rim_mask
    class _ExplodingFocus(torch.nn.Module):
        in_ch = 1

        def offset_and_side(self, x):
            raise AssertionError("bypass_af_all=True must never call focus.offset_and_side!")

    mdl_noaf = trainer.NestorAutoFocusModel(
        focus=_ExplodingFocus(),
        backbone=_TinyBackbone(),
        arch="test_arch",
        read_depth_shift=0.0,
        bypass_af_all=True,
    )
    mdl_noaf.train()
    out_tr = mdl_noaf(z_in)
    mdl_noaf.eval()
    out_ev = mdl_noaf(z_in)
    assert torch.allclose(out_tr["focused_17"], out_tr["backbone_17"], atol=1e-6)
    assert torch.allclose(out_ev["focused_17"], out_ev["backbone_17"], atol=1e-6)
    assert float(out_ev["dz_layers"].abs().max()) == 0.0

    ct_cr = ct.copy()
    ct_cr[:, 40:48, 40:48] = 20  # dark crack-rim non-ink zone
    mask_cr = mask.copy()
    mask_cr[40:48, 40:48] = CLASS_SHEET_BG
    cr_path = save_shard_npz(
        tmp_path / "crack_void.npz",
        ShardDatasetSpec(ct_nat=ct_cr, ct_ssr=ct_ssr, ink_mask=mask_cr, scroll="CRK", shard_id="crack_void"),
    )
    ds_pv = trainer.DualChannelSlabShardDataset(
        [cr_path],
        dual_channel_raw200=True,
        tile_size=64,
        train=True,
        max_d_off_jitter=0.0,
        p_reverse_polarity=0.0,
        p_vctomo_aug=0.0,
        p_fresnel_psf_aug=0.0,
        p_crack_aug=0.0,
        p_intensity_aug=0.0,
        p_edge_dropout=1.0,
        peel_void_mode=True,
        seed=123,
    )
    seen_cut = False
    seen_cr = False
    for _ in range(16):
        sp = ds_pv[0]
        if float(sp["ct_valid_mask"].float().mean()) < 0.90:
            seen_cut = True
        if bool(sp["crack_rim_mask"].any()):
            seen_cr = True
        assert not bool((sp["crack_rim_mask"] & (sp["y_ink"] > 0.5)).any())
    assert seen_cut and seen_cr

    cfg_pn = trainer.parse_args(
        [
            "--paranke-slim",
            "--val-dir", "/tmp/v",
            "--out-dir", "/tmp/o",
            "--train-dir", "/tmp/t",
            "--no-af-refocus",
            "--peel-void-mode",
            "--w-crack-rim-neg", "0.5",
        ]
    )
    assert cfg_pn.bypass_af_all is True and cfg_pn.peel_void_mode is True and abs(cfg_pn.w_crack_rim_neg - 0.5) < 1e-8

    # 7. GroupNorm 16-slice teacher guard: partial-area void tiles (<80% cov) skip 16-slice teacher and fall back cleanly to 17-slice BN teacher!
    calls = {"gn": 0, "bn": 0}

    class _GNTeacher(torch.nn.Module):
        def forward(self, x):
            calls["gn"] += int(x.shape[0])
            return torch.full((x.shape[0], 1, x.shape[-2], x.shape[-1]), 3.0, dtype=x.dtype, device=x.device)

    class _BNTeacher(torch.nn.Module):
        def forward(self, x):
            calls["bn"] += int(x.shape[0])
            return torch.full((x.shape[0], 1, x.shape[-2], x.shape[-1]), -3.0, dtype=x.dtype, device=x.device)

    t_gn = trainer.KDTeacherSpec(
        name="gn_paranke", arch="paranke_resunet3d", model=_GNTeacher(), weight=0.7,
        label_smoothing=0.0, input_norm="raw_ct200", input_depth=16, floor=None,
    )
    t_bn = trainer.KDTeacherSpec(
        name="bn_nestor", arch="nestor_resnet3d50_fpn", model=_BNTeacher(), weight=0.3,
        label_smoothing=0.5, input_norm="dual_mad_raw200", input_depth=17, floor=None,
    )
    raw_l_kd = torch.zeros((2, 1, 8, 8), dtype=torch.float32, requires_grad=True)
    foc17_kd = torch.zeros((2, 2, 17, 8, 8), dtype=torch.float32)
    ct_val_kd = torch.ones((2, 1, 8, 8), dtype=torch.bool)
    ct_val_kd[1, :, :, 4:] = False  # row 1 has 50% coverage -> must skip GN teacher!
    kd_loss, p_cal_kd = trainer.compute_multi_norm_kd_loss(
        raw_l_kd, foc17_kd, [t_gn, t_bn],
        valid_fwd_mask=ct_val_kd, is_blank_tile=torch.zeros((2,), dtype=torch.bool),
        target_lo=0.25, target_hi=0.75, device=torch.device("cpu"),
        use_amp=False, amp_dtype=torch.float32, teacher_temp=2.5,
        teacher_fusion="arith", kd_mode="matched_temp", return_teacher_prob=True,
        ct_valid_mask=ct_val_kd, min_gn_teacher_cov=0.80,
    )
    assert torch.isfinite(kd_loss) and p_cal_kd is not None
    assert calls["gn"] == 1 and calls["bn"] == 2  # row 1 skipped GN teacher, ran BN teacher!
    # Row 0 got 0.7*high + 0.3*low > 0.5; row 1 got 100% BN low < 0.2!
    assert float(p_cal_kd[0].mean()) > 0.5 and float(p_cal_kd[1, :, :, :4].mean()) < 0.2



