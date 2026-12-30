"""Slim five-level ParankeResUNet3D construction, layout inference, and scratch KD trainer tests."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D, load_paranke_resunet3d
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D
from vesuvius3d.train.dataset import CLASS_INK, CLASS_SHEET_BG


def test_paranke_slim_forward_backward_and_roundtrip(tmp_path: Path) -> None:
    widths = (8, 12, 16, 24, 32)
    counts = (1, 1, 2, 1, 2)
    decoder_counts = (2, 2, 1, 1)
    model = ParankeResUNet3D(
        widths=widths,
        counts=counts,
        decoder_counts=decoder_counts,
        in_ch=2,
    )
    x = torch.randn(1, 2, 16, 32, 32)
    y = model(x)
    assert y.shape == (1, 1, 32, 32)
    loss = y.square().mean()
    loss.backward()
    assert model.stem.weight.grad is not None
    assert torch.isfinite(model.stem.weight.grad).all()

    ckpt = tmp_path / "slim.pt"
    torch.save({"state_dict": model.state_dict(), "in_ch": 2}, ckpt)
    loaded, meta = load_paranke_resunet3d(ckpt, device="cpu", strict=True)
    assert loaded.widths == widths
    assert loaded.counts == counts
    assert loaded.decoder_counts == decoder_counts
    assert meta["widths"] == widths
    assert meta["counts"] == counts
    assert meta["decoder_counts"] == decoder_counts
    assert meta["deeper"] is False
    loaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(x), loaded(x), rtol=0.0, atol=0.0)

    loaded2, meta2 = load_any_compliant_backbone(ckpt, device="cpu", strict=True)
    assert isinstance(loaded2, ParankeResUNet3D)
    assert meta2["widths"] == widths
    assert meta2["counts"] == counts
    assert meta2["decoder_counts"] == decoder_counts


def test_paranke_slim_train_cli_guards(tmp_path: Path) -> None:
    import train_nestor_af_lpai as tr

    cfg = tr.parse_args(
        [
            "--paranke-slim",
            "--paranke-widths",
            "32,64,128,256,384",
            "--paranke-counts",
            "1,1,2,2,3",
            "--paranke-decoder-counts",
            "2,2,1,1",
            "--dual-channel-raw200",
            "--train-dir",
            str(tmp_path),
            "--val-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert cfg.paranke_slim is True
    assert cfg.init_ckpt is None
    assert cfg.paranke_widths == (32, 64, 128, 256, 384)
    assert cfg.paranke_counts == (1, 1, 2, 2, 3)
    assert cfg.paranke_decoder_counts == (2, 2, 1, 1)

    with pytest.raises(SystemExit):
        tr.parse_args(
            [
                "--paranke-slim",
                "--init-ckpt",
                "foo.safetensors",
                "--train-dir",
                str(tmp_path),
                "--val-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )


def _write_synthetic_shard(path: Path, *, scroll: str, seed: int, size: int = 32) -> None:
    rng = np.random.default_rng(seed)
    layers = rng.integers(40, 180, size=(25, size, size), dtype=np.uint8)
    cls_map = np.full((size, size), CLASS_SHEET_BG, dtype=np.uint8)
    cls_map[4 : size // 2, 4 : size // 2] = CLASS_INK
    np.savez(
        path,
        ct_nat=layers,
        ink_mask=cls_map,
        d_off=np.array(0.0, dtype=np.float32),
        scroll=np.array(scroll),
        volume_id=np.array("20250101000000"),
        z0=np.array(100, dtype=np.int64),
        z1=np.array(164, dtype=np.int64),
        y0=np.array(100, dtype=np.int64),
        y1=np.array(164, dtype=np.int64),
        x0=np.array(100, dtype=np.int64),
        x1=np.array(164, dtype=np.int64),
    )


@pytest.mark.skipif(importlib.util.find_spec("safetensors") is None, reason="safetensors required")
def test_paranke_slim_scratch_train_export_reload_and_resume_cpu(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    import train_nestor_af_lpai as tr

    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    out_dir = tmp_path / "out"
    train_dir.mkdir()
    val_dir.mkdir()
    _write_synthetic_shard(train_dir / "PHerc0139_s0.npz", scroll="PHerc0139", seed=1, size=32)
    _write_synthetic_shard(train_dir / "PHerc0139_s1.npz", scroll="PHerc0139", seed=2, size=32)
    _write_synthetic_shard(val_dir / "PHerc1447_v0.npz", scroll="PHerc1447", seed=3, size=32)

    focus = AutoFocus3D(in_ch=1)
    focus_ckpt = tmp_path / "focus.pt"
    torch.save(focus.state_dict(), focus_ckpt)

    teacher = ParankeResUNet3D(widths=(4, 8, 12, 16, 20), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=1)
    teacher_ckpt = tmp_path / "teacher.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in teacher.state_dict().items()}, str(teacher_ckpt))

    base_args = [
        "--paranke-slim",
        "--paranke-widths", "4,8,12,16,20",
        "--paranke-counts", "1,1,1,1,1",
        "--paranke-decoder-counts", "1,1,1,1",
        "--focus-ckpt", str(focus_ckpt),
        "--train-dir", str(train_dir),
        "--val-dir", str(val_dir),
        "--out-dir", str(out_dir),
        "--no-blank-monitor",
        "--tile-size", "32",
        "--batch-size", "2",
        "--num-workers", "0",
        "--amp-dtype", "fp32",
        "--teacher-ckpts", str(teacher_ckpt),
        "--teacher-weights", "1.0",
        "--w-kd", "0.4",
        "--target-lo", "0.225",
        "--target-hi", "0.775",
        "--lr", "1e-3",
        "--warmup-steps", "1",
        "--max-steps", "2",
        "--val-every", "2",
        "--save-every", "2",
        "--log-every", "1",
        "--p-vctomo-aug", "0.0",
        "--p-fresnel-psf-aug", "0.0",
        "--p-intensity-aug", "0.0",
        "--p-crack-aug", "0.0",
        "--p-reverse-polarity", "0.0",
    ]

    # Guard: missing both --dual-channel-raw200 and --pure-raw200 must fail closed!
    with pytest.raises(ValueError, match="exactly one"):
        tr.train_nestor_af(tr.parse_args(base_args))

    # Guard: asymmetric targets in scratch mode must fail closed!
    with pytest.raises(ValueError, match="symmetric targets"):
        tr.train_nestor_af(
            tr.parse_args([*base_args, "--dual-channel-raw200", "--target-lo", "0.2", "--target-hi", "0.9"])
        )

    # Guard: non-default --ch1-scale in scratch mode must fail closed!
    with pytest.raises(ValueError, match="ch1-scale"):
        tr.train_nestor_af(tr.parse_args([*base_args, "--dual-channel-raw200", "--ch1-scale", "2.0"]))

    # Run 2 steps on CPU -> exports best_nestor.safetensors with exact input_norm + label_smoothing!
    cfg1 = tr.parse_args([*base_args, "--dual-channel-raw200"])
    summary1 = tr.train_nestor_af(cfg1)
    assert summary1["scratch_paranke"] is True
    assert summary1["effective_l2_sp_weight"] == 0.0
    assert summary1["dual_channel_update_guard_passed"] is None
    st_path = out_dir / "best_nestor.safetensors"
    assert st_path.is_file()

    reloaded, meta = load_any_compliant_backbone(st_path, device="cpu", strict=True)
    assert isinstance(reloaded, ParankeResUNet3D)
    assert reloaded.widths == (4, 8, 12, 16, 20)
    assert reloaded.counts == (1, 1, 1, 1, 1)
    assert reloaded.decoder_counts == (1, 1, 1, 1)
    assert meta["in_ch"] == 2
    assert meta["input_norm"] == "dual_mad_raw200"
    assert meta["label_smoothing"] == pytest.approx(0.45, abs=1e-6)

    # Check forward parity against saved ema_state_dict in best.pt
    best_pt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    ref_mdl = ParankeResUNet3D(widths=(4, 8, 12, 16, 20), counts=(1, 1, 1, 1, 1), decoder_counts=(1, 1, 1, 1), in_ch=2)
    ref_sd = {k[len("backbone."):]: v for k, v in best_pt["ema_state_dict"].items() if k.startswith("backbone.")}
    ref_mdl.load_state_dict(ref_sd, strict=True)
    ref_mdl.eval()
    reloaded.eval()
    x_probe = torch.randn(1, 2, 16, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(reloaded(x_probe), ref_mdl(x_probe), rtol=0.0, atol=0.0)

    # Resume for 1 more step cleanly from latest.pt!
    cfg2 = tr.parse_args(
        [
            *base_args,
            "--dual-channel-raw200",
            "--resume", str(out_dir / "latest.pt"),
            "--max-steps", "3",
            "--val-every", "3",
            "--save-every", "3",
        ]
    )
    summary2 = tr.train_nestor_af(cfg2)
    assert summary2["steps_completed"] == 3
    assert summary2["step0_baseline"] == {}
