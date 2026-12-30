"""Unit tests for Wave-19 Surgery #1: High-Res `stride 4` Dual-Channel `AF-v4` (`AutoFocus3D` + trainer)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_autofocus3d_v3_lpai as af_tr
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D


def _write_synthetic_shard(path: Path, *, scroll: str = "PHerc0139", seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    k, h, w = 21, 96, 96
    z = np.arange(k, dtype=np.float32)[:, None, None] - 10.0
    ct = (110.0 + 35.0 * np.exp(-0.5 * ((z - 1.5) / 1.8) ** 2) + rng.normal(0.0, 4.0, (k, h, w))).clip(20, 220).astype(np.uint8)
    fo = np.full((h, w), 1.5, dtype=np.float32)
    ws = np.ones((h, w), dtype=np.int8)
    pk = np.full((h, w), 2.0, dtype=np.float32)
    np.savez(
        path,
        ct_nat=ct,
        face_offset=fo,
        written_side=ws,
        packing=pk,
        mask=np.ones((h, w), dtype=np.uint8),
        scroll=np.asarray(scroll),
        volume_id=np.asarray("20261223220525"),
        bbox_zyx=np.asarray([1000, 1256, 2000, 2256, 2000, 2256], dtype=np.int64),
        level=np.asarray(0, dtype=np.int32),
        shard_id=np.asarray(path.stem),
        label_source=np.asarray("dreamskid_v2026.12.27.1_human"),
    )


def test_autofocus3d_legacy_1ch_stride16_state_dict_parity() -> None:
    """`AutoFocus3D(in_ch=1, spatial_stride=16)` preserves exact legacy keys, shapes, and outputs."""
    torch.manual_seed(7)
    m_def = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5)
    torch.manual_seed(7)
    m_exp = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5, spatial_stride=16)

    sd_def = m_def.state_dict()
    sd_exp = m_exp.state_dict()
    assert list(sd_def.keys()) == list(sd_exp.keys())
    assert sd_def["stem.0.weight"].shape == (16, 1, 3, 5, 5)
    assert sd_def["stem.3.weight"].shape == (32, 16, 3, 3, 3)
    assert sd_def["stem.6.weight"].shape == (48, 32, 3, 3, 3)
    assert sd_def["stem.9.weight"].shape == (64, 48, 3, 3, 3)
    for k in sd_def:
        assert torch.equal(sd_def[k], sd_exp[k])

    x = torch.randn(2, 1, 21, 96, 96)
    dz1, rl1, pm1 = m_def.offset_and_side(x)
    dz2, rl2, pm2 = m_exp.offset_and_side(x)
    assert torch.equal(dz1, dz2) and torch.equal(rl1, rl2) and torch.equal(pm1, pm2)
    assert pm1.shape == (2, 1, 96 // 16, 96 // 16)


def test_autofocus3d_fail_closed_validation() -> None:
    with pytest.raises(ValueError, match="spatial_stride"):
        AutoFocus3D(in_ch=1, spatial_stride=2)
    with pytest.raises(ValueError, match="spatial_stride"):
        AutoFocus3D(in_ch=2, spatial_stride=32)
    with pytest.raises(ValueError, match="in_ch"):
        AutoFocus3D(in_ch=3, spatial_stride=4)
    with pytest.raises(ValueError, match="in_ch"):
        AutoFocus3D(in_ch=0, spatial_stride=16)


@pytest.mark.parametrize("stride", [4, 8, 16])
@pytest.mark.parametrize("in_ch", [1, 2])
def test_autofocus3d_v4_shapes_and_all_params_grad_ddp_safe(stride: int, in_ch: int) -> None:
    """Every parameter receives a finite non-zero grad for in_ch in (1,2) & spatial_stride in (4,8,16)."""
    torch.manual_seed(11 + stride + in_ch)
    mdl = AutoFocus3D(in_ch=in_ch, d_out=17, max_shift=5.5, spatial_stride=stride)
    h, w = 64, 64
    x = torch.randn(2, in_ch, 21, h, w)

    dz, rlog, pmap = mdl.offset_and_side(x)
    assert dz.shape == (2, 1, h, w)
    assert rlog.shape == (2,)
    assert pmap.shape == (2, 1, h // stride, w // stride)

    # Also test full forward() refocusing for both in_ch=1 and in_ch=2
    y_foc, dz_f, rl_f, pm_f = mdl(x)
    assert y_foc.shape == (2, in_ch, 17, h, w)
    assert dz_f.shape == (2, 1, h, w) and rl_f.shape == (2,) and pm_f.shape == (2, 1, h // stride, w // stride)

    loss = dz.square().mean() + rlog.square().mean() + pmap.square().mean()
    loss.backward()
    for name, p in mdl.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad for {name} (DDP risk!)"


def test_warm_start_1ch_to_2ch_exact_parity_and_stride4_transfer(tmp_path: Path) -> None:
    """1-ch -> 2-ch warm-start matches 1-ch output to atol < 1e-6 (any ch1!) and transfers cleanly to stride 4."""
    torch.manual_seed(123)
    m1 = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5, spatial_stride=16).eval()
    ck_p = tmp_path / "autofocus3d_v2.pt"
    torch.save(
        {
            "focus_ema_state_dict": m1.state_dict(),
            "focus_state_dict": m1.state_dict(),
            "max_shift": 5.5,
        },
        ck_p,
    )

    # 1. Exact parity when spatial_stride matches (16 -> 16, 1ch -> 2ch)
    m2_s16 = af_tr.load_focus_checkpoint_dropin(ck_p, in_ch=2, spatial_stride=16).eval()
    assert m2_s16.in_ch == 2 and m2_s16.spatial_stride == 16
    assert torch.equal(m2_s16.stem[0].weight[:, :1], m1.stem[0].weight)
    assert float(m2_s16.stem[0].weight[:, 1:2].abs().max().item()) == 0.0

    x0 = torch.randn(2, 1, 21, 64, 64)
    x1_wild = torch.randn(2, 1, 21, 64, 64) * 5.0 + 3.0  # arbitrary raw_ct200 channel!
    x_dual = torch.cat((x0, x1_wild), dim=1)
    with torch.no_grad():
        dz1, rl1, pm1 = m1.offset_and_side(x0)
        dz2, rl2, pm2 = m2_s16.offset_and_side(x_dual)
    assert torch.allclose(dz1, dz2, atol=1e-6), f"max diff={float((dz1 - dz2).abs().max().item())}"
    assert torch.allclose(rl1, rl2, atol=1e-6)
    assert torch.allclose(pm1, pm2, atol=1e-6)

    # 2. Clean weight transfer into high-res stride=4 + 2-ch
    m2_s4 = af_tr.load_focus_checkpoint_dropin(ck_p, in_ch=2, spatial_stride=4).eval()
    assert m2_s4.in_ch == 2 and m2_s4.spatial_stride == 4
    with torch.no_grad():
        dz4, rl4, pm4 = m2_s4.offset_and_side(x_dual)
    assert dz4.shape == (2, 1, 64, 64)
    assert pm4.shape == (2, 1, 16, 16)
    assert torch.isfinite(dz4).all() and torch.isfinite(rl4).all() and torch.isfinite(pm4).all()


def test_train_autofocus_v4_e2e_dual_ch_stride4_and_ckpt_metadata(tmp_path: Path) -> None:
    """End-to-end 2-step CPU training of AF-v4 (in_ch=2, stride=4) persists metadata & grows ch1."""
    tr_dir = tmp_path / "train"
    va_dir = tmp_path / "val"
    out_dir = tmp_path / "out_v4"
    tr_dir.mkdir()
    va_dir.mkdir()
    for i in range(4):
        _write_synthetic_shard(tr_dir / f"s{i}.npz", scroll=("PHerc0139" if i % 2 == 0 else "PHerc0814"), seed=i)
    _write_synthetic_shard(va_dir / "v0.npz", scroll="PHerc0139", seed=99)

    init_m = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5, spatial_stride=16)
    init_p = tmp_path / "init_v2.pt"
    torch.save({"focus_ema_state_dict": init_m.state_dict(), "max_shift": 5.5}, init_p)

    # CLI flag check: --dual-channel-raw200 + --spatial-stride 4
    cfg = af_tr.parse_args(
        [
            "--train-dir", str(tr_dir),
            "--val-dir", str(va_dir),
            "--init-focus-ckpt", str(init_p),
            "--out-dir", str(out_dir),
            "--dual-channel-raw200",
            "--spatial-stride", "4",
            "--tile-size", "64",
            "--batch-size", "2",
            "--num-workers", "0",
            "--max-steps", "2",
            "--val-every", "2",
            "--save-every", "2",
            "--log-every", "1",
            "--amp-dtype", "fp32",
            "--no-auto-ddp",
        ]
    )
    assert cfg.in_ch == 2 and cfg.spatial_stride == 4

    summary = af_tr.train_autofocus3d_v3(cfg)
    assert summary["in_ch"] == 2
    assert summary["spatial_stride"] == 4
    assert summary["input_norm"] == "dual_mad_raw200"
    assert summary["arch"] == "autofocus3d_v4"

    for ck_name in ("focus_best.pt", "best.pt", "latest.pt"):
        ck_path = out_dir / ck_name
        assert ck_path.is_file(), f"Missing {ck_name}"
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        assert ck["in_ch"] == 2
        assert ck["spatial_stride"] == 4
        assert ck["input_norm"] == "dual_mad_raw200"
        reloaded = af_tr.load_focus_checkpoint_dropin(ck_path)
        assert reloaded.in_ch == 2 and reloaded.spatial_stride == 4
        # Verify ch1 actually moved off zero after 2 steps (not trapped by L2-SP!)
        if ck_name == "latest.pt":
            ch1_rms = float(ck["focus_state_dict"]["stem.0.weight"][:, 1].pow(2).mean().sqrt().item())
            assert ch1_rms > 0.0, "Zero-init ch1 weights did not update during training!"


# --------------------------------------------------------------------------- Track D3: Decoupled write_focus + AF-v4 Inference Wiring


class _SyntheticPlaneM7:
    def predict_crop(self, ct_t: torch.Tensor) -> torch.Tensor:
        d, h, w = ct_t.shape
        z = torch.arange(d, device=ct_t.device, dtype=torch.float32) - 128.0
        return (torch.exp(-0.5 * (z / 1.4) ** 2) * 0.90)[:, None, None].expand(d, h, w).contiguous()


class _RecordingBackbone(torch.nn.Module):
    """Records input slice values to prove readers refocus strictly from `focus` (NOT `write_focus`)."""

    def __init__(self, logit_val: float = 0.8) -> None:
        super().__init__()
        self.logit_val = float(logit_val)
        self.recorded_center_means: list[float] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Center slice of 17-layer refocused stack is index 8
        self.recorded_center_means.append(float(x[: x.shape[0] // 2, 0, 8].mean().item()))
        return torch.full((x.shape[0], 1, x.shape[-2], x.shape[-1]), self.logit_val, device=x.device, dtype=torch.float32)


class _SpyFocus(torch.nn.Module):
    """Spy AutoFocus3D verifying exact input channels, call count, dz, and polarity."""

    def __init__(self, *, in_ch: int, spatial_stride: int, dz_const: float, pol_fwd: float, pol_rev: float) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.spatial_stride = int(spatial_stride)
        self.max_shift = 5.5
        self.dz_const = float(dz_const)
        self.pol_fwd = float(pol_fwd)
        self.pol_rev = float(pol_rev)
        self.calls: int = 0
        self.seen_in_chs: list[int] = []

    def offset_and_side(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.calls += 1
        self.seen_in_chs.append(int(x.shape[1]))
        assert x.shape[1] == self.in_ch, f"Expected in_ch={self.in_ch}, got {x.shape[1]}"
        b, _, _, h, w = x.shape
        half = b // 2
        dz = torch.full((b, 1, h, w), self.dz_const, device=x.device, dtype=torch.float32)
        pol = torch.empty((b,), device=x.device, dtype=torch.float32)
        pol[:half] = self.pol_fwd
        pol[half:] = self.pol_rev
        pmap = torch.zeros((b, 1, h // self.spatial_stride, w // self.spatial_stride), device=x.device)
        return dz, pol, pmap


def test_peelfirst_write_focus_none_bit_identical_and_config_signature() -> None:
    """`write_focus=None` keeps `config_signature()` and `predict_crop` 100% bit-identical to `v10_champ`."""
    from vesuvius3d.contracts import CropInput
    from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor

    torch.manual_seed(33)
    foc_v2 = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5, spatial_stride=16).eval()
    wf_v4 = AutoFocus3D(in_ch=2, d_out=17, max_shift=5.5, spatial_stride=4).eval()
    entries = [
        BackboneEntry("n0", "nestor", _RecordingBackbone(1.2), weight=0.6, input_norm="fast_mad"),
        BackboneEntry("k0", "koine", _RecordingBackbone(1.0), weight=0.4, input_norm="fast_mad"),
    ]
    common = dict(
        m7=_SyntheticPlaneM7(),
        atlas_model=None,
        backbones=entries,
        focus=foc_v2,
        use_aux_pass=False,
        use_autofocus=True,
        snap_heights_with_af=True,
        focal_scout_offsets=(),
        rot_tta=1,
        q4_weave_align=False,
        device="cpu",
    )
    p_legacy = PeelFirstAutoFocus3DPredictor(**common)  # type: ignore[arg-type]
    p_none = PeelFirstAutoFocus3DPredictor(**common, write_focus=None)  # type: ignore[arg-type]
    p_wf = PeelFirstAutoFocus3DPredictor(**common, write_focus=wf_v4)  # type: ignore[arg-type]

    assert p_legacy.config_signature() == p_none.config_signature()
    assert "write_focus" not in p_legacy.config_signature()
    assert not p_legacy._has_raw_ct200

    assert p_wf.config_signature()["write_focus"] == {"in_ch": 2, "spatial_stride": 4, "max_shift": 5.5}
    assert p_wf._has_raw_ct200 is True

    z = np.arange(256, dtype=np.float32)[:, None, None]
    ct = (100.0 + 25.0 * np.exp(-0.5 * ((z - 128.0) / 1.5) ** 2)).clip(40, 200).astype(np.uint8)
    ct = np.broadcast_to(ct, (256, 256, 256)).copy()
    inp = CropInput(ct_u8=ct, voxel_um=8.64, outward_zyx=np.array([1.0, 0.0, 0.0], dtype=np.float32))
    r1 = p_legacy.predict_crop(inp)
    r2 = p_none.predict_crop(inp)
    assert torch.equal(r1.prob_dhw, r2.prob_dhw)

    # Also verify 2-ch AF-v4 directly as primary `focus` (write_focus=None) auto-enables raw_ct200
    p_prim_v4 = PeelFirstAutoFocus3DPredictor(
        **{**common, "focus": wf_v4},  # type: ignore[arg-type]
    )
    assert p_prim_v4._has_raw_ct200 is True
    r_v4 = p_prim_v4.predict_crop(inp)
    assert torch.isfinite(r_v4.prob_dhw).all()


def test_decoupled_write_focus_drives_writeback_and_grazing_polarity_while_focus_drives_readers() -> None:
    """`write_focus` drives grazing polarity rescue & writeback `dz_fwd`; `focus` exclusively drives reader refocus_17."""
    from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor

    read_foc = _SpyFocus(in_ch=1, spatial_stride=16, dz_const=2.0, pol_fwd=5.0, pol_rev=-5.0)
    write_foc = _SpyFocus(in_ch=2, spatial_stride=4, dz_const=-1.2, pol_fwd=-5.0, pol_rev=5.0)
    bk_n = _RecordingBackbone(1.0)
    bk_k = _RecordingBackbone(1.0)

    pred = PeelFirstAutoFocus3DPredictor(
        m7=_SyntheticPlaneM7(),  # type: ignore[arg-type]
        atlas_model=None,
        backbones=[
            BackboneEntry("n0", "nestor", bk_n, weight=0.5, input_norm="fast_mad"),
            BackboneEntry("k0", "koine", bk_k, weight=0.5, input_norm="fast_mad"),
        ],
        focus=read_foc,  # type: ignore[arg-type]
        write_focus=write_foc,  # type: ignore[arg-type]
        use_aux_pass=False,
        use_autofocus=True,
        snap_heights_with_af=True,
        af_dz_smooth_sigma=0.0,
        max_af_dz=3.0,
        af_polarity_rescue=False,
        grazing_polarity_cos_thr=0.25,
        focal_scout_offsets=(),
        rot_tta=1,
        q4_weave_align=False,
        device="cpu",
    )

    # Build a depth-ramp x_fwd_21 where slice z_in in [-10..+10] has exact value z_in,
    # so refocusing with dz=+2.0 shifts center slice (index 8) to value +2.0 (vs -1.2 if write_focus leaked into readers!).
    k_sh, h, w = 2, 32, 32
    z_ramp = torch.arange(-10, 11, dtype=torch.float32).view(1, 1, 21, 1, 1).expand(k_sh, 1, 21, h, w).clone()
    # Keep rev = -z_ramp so even on swapped sheet 0 we can predict exact refocused value
    x_fwd = z_ramp.clone()
    x_rev = -z_ramp.clone()
    raw_fwd = torch.full((k_sh, 1, 21, h, w), 120.0, dtype=torch.float32)
    raw_rev = torch.full((k_sh, 1, 21, h, w), 120.0, dtype=torch.float32)
    sign = torch.tensor([1.0, 1.0], dtype=torch.float32)
    # Only sheet 0 is grazing (should flip by write_focus!); sheet 1 is aligned (must NOT flip!)
    g_mask = torch.tensor([True, False], dtype=torch.bool)

    sc = pred._score_oriented_stacks(
        x_fwd,
        x_rev,
        sign,
        run_af=True,
        raw_fwd_21=raw_fwd,
        raw_rev_21=raw_rev,
        polarity_rescue_mask=g_mask,
    )

    # 1. Exact channel routing & zero duplicate k_rot=0 write_focus call!
    assert read_foc.seen_in_chs == [1]
    assert write_foc.seen_in_chs == [2]
    assert write_foc.calls == 1, f"Expected 1 k_rot=0 write_focus call (reused), got {write_foc.calls}"

    # 2. Grazing polarity rescue driven by write_focus flipped ONLY sheet 0!
    assert sc["pol_flipped"] is not None
    assert sc["pol_flipped"].tolist() == [True, False]
    assert sc["eff_sign"] is not None
    assert sc["eff_sign"].tolist() == [-1.0, 1.0]

    # 3. Writeback dz_fwd comes strictly from write_focus (-1.2), NOT read_focus (+2.0)!
    assert sc["dz_fwd"] is not None
    assert torch.allclose(sc["dz_fwd"], torch.full_like(sc["dz_fwd"], -1.2), atol=1e-5)

    # 4. Reader refocused strictly with read_focus (+2.0):
    #    Sheet 0 swapped to x_rev=-z_ramp -> at z_in=+2.0, value is -2.0;
    #    Sheet 1 stayed x_fwd=+z_ramp -> at z_in=+2.0, value is +2.0; mean across 2 sheets = 0.0.
    #    Verify directly on an unflipped run (g_mask all False) that center slice == +2.0 (NOT -1.2)!
    bk_n.recorded_center_means.clear()
    _ = pred._score_oriented_stacks(
        x_fwd, x_rev, sign, run_af=True, raw_fwd_21=raw_fwd, raw_rev_21=raw_rev, polarity_rescue_mask=None
    )
    assert bk_n.recorded_center_means[-1] == pytest.approx(2.0, abs=1e-4)


def test_roster_builder_autodetect_and_write_focus_ckpt_roundtrip(tmp_path: Path) -> None:
    """`roster_builder` auto-detects legacy 1-ch stride-16 & AF-v4 2-ch stride-4 checkpoints and wires `write_focus_ckpt`."""
    import json

    from vesuvius3d.contracts import CropInput
    from vesuvius3d.pipeline.roster_builder import (
        build_peelfirst_from_roster_json,
        load_autofocus3d_checkpoint,
        parse_roster_spec,
    )

    wdir = tmp_path / "weights"
    wdir.mkdir()
    # Stub m7 & backbone paths
    (wdir / "m7_stub.safetensors").write_bytes(b"m7")
    (wdir / "bk_n.safetensors").write_bytes(b"n")
    (wdir / "bk_k.safetensors").write_bytes(b"k")

    # 1. Legacy v2 checkpoint WITHOUT in_ch / spatial_stride keys
    m_v2 = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5, spatial_stride=16)
    v2_p = wdir / "autofocus3d_v2.pt"
    torch.save({"focus_ema_state_dict": m_v2.state_dict(), "max_shift": 5.5}, v2_p)

    # 2. AF-v4 checkpoint WITH in_ch=2, spatial_stride=4
    m_v4 = AutoFocus3D(in_ch=2, d_out=17, max_shift=5.5, spatial_stride=4)
    v4_p = wdir / "afv4_s4_dual.pt"
    torch.save(
        {
            "focus_ema_state_dict": m_v4.state_dict(),
            "in_ch": 2,
            "spatial_stride": 4,
            "input_norm": "dual_mad_raw200",
            "max_shift": 5.5,
        },
        v4_p,
    )

    # Auto-detect verification
    ld_v2 = load_autofocus3d_checkpoint(v2_p, device="cpu")
    ld_v4 = load_autofocus3d_checkpoint(v4_p, device="cpu")
    assert ld_v2.in_ch == 1 and ld_v2.spatial_stride == 16
    assert ld_v4.in_ch == 2 and ld_v4.spatial_stride == 4

    # Forbidden write_focus_ckpt fails closed
    bad_rj = {
        "name": "bad_wf",
        "m7_ckpt": "m7_stub.safetensors",
        "atlas_ckpt": None,
        "dinovol_ckpt": None,
        "focus_ckpt": "autofocus3d_v2.pt",
        "write_focus_ckpt": "reader-v5-bad.pt",
        "backbones": [{"name": "n0", "family": "nestor", "path": "bk_n.safetensors", "weight": 1.0}],
    }
    with pytest.raises(ValueError, match="Forbidden/non-compliant"):
        parse_roster_spec(roster_json=bad_rj, weights_dir=wdir)

    # Full build_peelfirst_from_roster_json roundtrip with REAL AutoFocus3D checkpoints (no focus_loader mock!)
    rj_p = tmp_path / "v11_afv4_roster.json"
    rj_p.write_text(
        json.dumps(
            {
                "name": "v11_afv4_test",
                "m7_ckpt": "m7_stub.safetensors",
                "atlas_ckpt": None,
                "dinovol_ckpt": None,
                "focus_ckpt": "autofocus3d_v2.pt",
                "write_focus_ckpt": "afv4_s4_dual.pt",
                "grazing_polarity_cos_thr": 0.25,
                "focal_scout_offsets": [],
                "rot_tta": 2,
                "q4_weave_align": True,
                "backbones": [
                    {"name": "n0", "family": "nestor", "path": "bk_n.safetensors", "weight": 0.6, "input_norm": "fast_mad"},
                    {"name": "k0", "family": "koine", "path": "bk_k.safetensors", "weight": 0.4, "input_norm": "fast_mad"},
                ],
            }
        ),
        encoding="utf-8",
    )

    def _bk_loader(ck_p: Path, *, device: torch.device, dinovol_backbone_path: Path | None):
        fam = "nestor" if "bk_n" in ck_p.name else "koine"
        return _RecordingBackbone(1.0).to(device), {"arch": f"{fam}_mock", "input_norm": "fast_mad"}

    pred, meta = build_peelfirst_from_roster_json(
        roster_json=rj_p,
        weights_dir=wdir,
        device="cpu",
        m7_loader=lambda *_a, **_kw: _SyntheticPlaneM7(),
        backbone_loader=_bk_loader,
    )
    assert pred.focus is not None and pred.focus.in_ch == 1 and pred.focus.spatial_stride == 16
    assert pred.write_focus is not None and pred.write_focus.in_ch == 2 and pred.write_focus.spatial_stride == 4
    assert pred._has_raw_ct200 is True
    assert meta["write_focus_ckpt"] == str(v4_p)
    assert "write_focus" in pred.config_signature()

    z = np.arange(256, dtype=np.float32)[:, None, None]
    y = np.arange(256, dtype=np.float32)[None, :, None]
    x = np.arange(256, dtype=np.float32)[None, None, :]
    ct = (100.0 + 10.0 * np.sin(0.3 * y + 0.1 * x) + 20.0 * np.exp(-0.5 * ((z - 128.0) / 1.5) ** 2)).clip(40, 200).astype(np.uint8)
    out = pred.predict_crop(CropInput(ct_u8=ct, voxel_um=8.64, outward_zyx=np.array([0.05, 0.99, 0.0], dtype=np.float32)))
    assert torch.isfinite(out.prob_dhw).all()


def test_p1_2_p1_3_infer_volume_write_focus_manifest_and_afv4_consumers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify P1-2 (`write_focus_ckpt` in `infer_volume` weight manifest & dry-run) and P1-3 (direct `AutoFocus3D` consumers)."""
    import hashlib
    import json

    import infer_volume as infer_cli
    from train_nestor_af_lpai import NestorAutoFocusModel
    from vesuvius3d.readers.koine_planar import Local3DStem2DUNet

    wdir = tmp_path / "weights_p1"
    wdir.mkdir()
    (wdir / "m7_stub.safetensors").write_bytes(b"m7-stub")
    (wdir / "bk_n.safetensors").write_bytes(b"bk-n-stub")

    v2_p = wdir / "autofocus3d_v2.pt"
    torch.save(
        {"focus_ema_state_dict": AutoFocus3D(in_ch=1, d_out=17, spatial_stride=16).state_dict(), "max_shift": 5.5},
        v2_p,
    )
    v4_2ch_p = wdir / "afv4_s4_dual.pt"
    torch.save(
        {
            "focus_ema_state_dict": AutoFocus3D(in_ch=2, d_out=17, spatial_stride=4).state_dict(),
            "in_ch": 2,
            "spatial_stride": 4,
            "max_shift": 5.5,
        },
        v4_2ch_p,
    )
    v4_1ch_p = wdir / "afv4_s4_1ch.pt"
    torch.save(
        {
            "focus_ema_state_dict": AutoFocus3D(in_ch=1, d_out=17, spatial_stride=4).state_dict(),
            "in_ch": 1,
            "spatial_stride": 4,
            "max_shift": 5.5,
        },
        v4_1ch_p,
    )

    # --- P1-2: `write_focus_ckpt` MUST appear in dry-run JSON and `weights_sha256` manifest ---
    vol_p = tmp_path / "tiny_p1.npy"
    np.save(vol_p, np.full((64, 64, 64), 100, dtype=np.uint8))
    rj_p = tmp_path / "roster_wf.json"
    rj_p.write_text(
        json.dumps(
            {
                "name": "wf_manifest_test",
                "m7_ckpt": "m7_stub.safetensors",
                "atlas_ckpt": None,
                "dinovol_ckpt": None,
                "focus_ckpt": "autofocus3d_v2.pt",
                "write_focus_ckpt": "afv4_s4_dual.pt",
                "backbones": [{"name": "n0", "family": "nestor", "path": "bk_n.safetensors", "weight": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    cli_args = [
        "--roster-json", str(rj_p),
        "--weights-dir", str(wdir),
        "--volume", str(vol_p),
        "--out", str(tmp_path / "out_wf.zarr"),
        "--voxel-um", "9.0",
        "--dry-run",
    ]
    assert infer_cli.main(cli_args) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["write_focus_ckpt"] == str(v4_2ch_p)
    assert "afv4_s4_dual.pt" in dry["weights_sha256"]
    expected_sha = hashlib.sha256(v4_2ch_p.read_bytes()).hexdigest()
    assert dry["weights_sha256"]["afv4_s4_dual.pt"]["sha256"] == expected_sha

    # Changing write_focus_ckpt contents updates weights_sha256; removing it fails closed!
    torch.save(
        {
            "focus_ema_state_dict": AutoFocus3D(in_ch=2, d_out=17, spatial_stride=4).state_dict(),
            "in_ch": 2,
            "spatial_stride": 4,
            "max_shift": 5.5,
            "salt": "v2",
        },
        v4_2ch_p,
    )
    assert infer_cli.main(cli_args) == 0
    dry2 = json.loads(capsys.readouterr().out)
    assert dry2["weights_sha256"]["afv4_s4_dual.pt"]["sha256"] != expected_sha

    v4_2ch_p.unlink()
    with pytest.raises(FileNotFoundError, match="afv4_s4_dual.pt"):
        infer_cli.main(cli_args)

    # Restore v4_2ch_p for P1-3 checks
    torch.save(
        {
            "focus_ema_state_dict": AutoFocus3D(in_ch=2, d_out=17, spatial_stride=4).state_dict(),
            "in_ch": 2,
            "spatial_stride": 4,
            "max_shift": 5.5,
        },
        v4_2ch_p,
    )

    # --- P1-3a: `infer_volume._load_readers` (`koine_af_ensemble`) fails closed on 2-ch AF-v4 & accepts 1-ch stride-4 ---
    koine_1ch = Local3DStem2DUNet(input_depth=17, stem_channels=16, in_ch=1)
    k_ck = wdir / "koine_stub.pt"
    torch.save({"state_dict": koine_1ch.state_dict()}, k_ck)
    with pytest.raises(ValueError, match="1-channel fast_mad"):
        infer_cli._load_readers(
            ckpts=[str(k_ck)],
            arch="koine_af_ensemble",
            preset="kalamos-s",
            focus_ckpt=str(v4_2ch_p),
            weights_csv=None,
            read_depth_shift=0.5,
            max_read_dz=2.5,
            fusion="geom",
            use_central_witness=False,
            reflect_inpaint=False,
            full_rev_ensemble=False,
            knees_json=None,
            device=torch.device("cpu"),
        )
    readers_s4, _ = infer_cli._load_readers(
        ckpts=[str(k_ck)],
        arch="koine_af_ensemble",
        preset="kalamos-s",
        focus_ckpt=str(v4_1ch_p),
        weights_csv=None,
        read_depth_shift=0.5,
        max_read_dz=2.5,
        fusion="geom",
        use_central_witness=False,
        reflect_inpaint=False,
        full_rev_ensemble=False,
        knees_json=None,
        device=torch.device("cpu"),
    )
    assert readers_s4[0].focus.spatial_stride == 4 and readers_s4[0].focus.in_ch == 1

    # --- P1-3b: `NestorAutoFocusModel.refocus_17` seamlessly feeds 2-ch AF-v4 & fails closed on 1-ch input ---
    import torch.nn as nn

    class _StubBB(nn.Module):
        def __init__(self, in_ch: int) -> None:
            super().__init__()
            self.in_ch = in_ch
            self.conv = nn.Conv3d(in_ch, 1, kernel_size=(17, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert int(x.shape[1]) == self.in_ch
            return self.conv(x).squeeze(2)

    af_v4 = AutoFocus3D(in_ch=2, d_out=17, spatial_stride=4).eval()
    m_1ch_bb = NestorAutoFocusModel(af_v4, _StubBB(1), arch="koine_6stage_unet", freeze_focus=True)
    m_2ch_bb = NestorAutoFocusModel(af_v4, _StubBB(2), arch="nestor_resnet3d50_fpn", freeze_focus=True)

    with pytest.raises(ValueError, match="requires in_ch=2"):
        m_1ch_bb.refocus_17(torch.randn((1, 1, 21, 32, 32)))

    x21_dual = torch.randn((1, 2, 21, 32, 32))
    with torch.inference_mode():
        out_1 = m_1ch_bb(x21_dual)
        out_2 = m_2ch_bb(x21_dual)
    assert out_1["ink_logit_raw"].shape == (1, 1, 32, 32) and out_1["backbone_17"].shape == (1, 1, 17, 32, 32)
    assert out_2["ink_logit_raw"].shape == (1, 1, 32, 32) and out_2["backbone_17"].shape == (1, 2, 17, 32, 32)


def test_autofocus_v5_measured_only_and_shift_equivariance() -> None:
    """Verify AF-v5 abs_dz_only_measured masks fake fo=0 shards and shift-equivariance enforces exact fwd/rev sign."""
    from train_autofocus3d_v3_lpai import (
        compute_af3_loss,
        make_antithetic_paired_batch,
    )

    b_eq = {
        "x": torch.randn(2, 2, 21, 16, 16),
        "x_eq": torch.randn(2, 2, 21, 16, 16),
        "delta_eq": torch.tensor([2.0, -1.5]),
        "valid_2d": torch.ones(2, 1, 16, 16, dtype=torch.bool),
        "dz_target": torch.tensor([1.0, 0.0]).view(2, 1, 1, 1).expand(2, 1, 16, 16).clone(),
        "dz_valid": torch.ones(2, 1, 16, 16, dtype=torch.bool),
        "pol_target_hw": torch.ones(2, 1, 16, 16),
        "pol_valid_hw": torch.ones(2, 1, 16, 16, dtype=torch.bool),
        "pol_tile_target": torch.ones(2),
        "pol_tile_valid": torch.ones(2, dtype=torch.bool),
        "is_packed": torch.zeros(2, 1, 16, 16, dtype=torch.bool),
        "is_reversed": torch.zeros(2, dtype=torch.bool),
        "has_face_offset": torch.tensor([False, False]),
        "is_human": torch.zeros(2, dtype=torch.bool),
    }
    b_pair = make_antithetic_paired_batch(b_eq)
    assert torch.equal(b_pair["x_eq"][2:], b_eq["x_eq"].flip(2))
    assert torch.equal(b_pair["delta_eq"][2:], b_eq["delta_eq"])
    assert bool(b_pair["is_reversed"][2:].all())

    dz_p = torch.zeros(4, 1, 16, 16, requires_grad=True)
    exp_d = torch.tensor([-2.0, 1.5, 2.0, -1.5]).view(4, 1, 1, 1).expand(4, 1, 16, 16)
    dz_eq_exact = dz_p + exp_d
    r_log = torch.zeros(4, requires_grad=True)
    p_map = torch.zeros(4, 1, 4, 4, requires_grad=True)
    _, parts_exact = compute_af3_loss(
        dz_p, r_log, p_map, b_pair, abs_dz_only_measured=True, dz_pred_eq=dz_eq_exact, w_dz_equiv=1.0
    )
    assert parts_exact["dz"] == 0.0, f"Unmeasured shards leaked into L_dz: {parts_exact}"
    assert parts_exact["dz_eq"] == pytest.approx(0.0, abs=1e-6)

    _, parts_wrong = compute_af3_loss(
        dz_p, r_log, p_map, b_pair, abs_dz_only_measured=True, dz_pred_eq=(dz_p - exp_d), w_dz_equiv=1.0
    )
    assert parts_wrong["dz_eq"] > 2.0


