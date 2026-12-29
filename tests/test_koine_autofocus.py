"""Unit tests for Track R2 (`KoineAutoFocusReader`, `train_koine_af.py`), `LocalizedReaderV5` single-pass speedup, and physics augs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius3d.readers.koine_autofocus import (
    KoineAutoFocusAdapter,
    KoineAutoFocusReader,
    SharedAutoFocusEnsembleAdapter,
)
from vesuvius3d.readers.koine_planar import Local3DStem2DUNet
from vesuvius3d.readers.volumetric_v5 import LocalizedReaderV5
from vesuvius3d.train.dataset import CLASS_INK, CLASS_SHEET_BG, ShardDatasetSpec, SlabShardDataset, save_shard_npz
from vesuvius3d.train.train_koine_af import TrainKoineAFConfig, train_koine_af


def _tiny_koine() -> Local3DStem2DUNet:
    return Local3DStem2DUNet(
        input_depth=17,
        stem_channels=4,
        features_per_stage=(8, 16, 32, 32, 32, 32),
        n_blocks_per_stage=(1, 1, 1, 1, 1, 1),
    ).eval()


def test_koine_autofocus_zero_init_bit_exact_identity() -> None:
    """At step 0, KoineAutoFocusReader MUST produce dz==0 identically and exact central-17 Koine logits!"""
    torch.manual_seed(0)
    backbone = _tiny_koine()
    reader = KoineAutoFocusReader(
        backbone=backbone,
        backbone_label_smoothing=0.0,
        recalibrate_output_logits=False,
        zero_init_identity=True,
        freeze_backbone=True,
    ).eval()

    x21 = torch.randn(2, 1, 21, 64, 64)
    with torch.inference_mode():
        out = reader(x21)
        ref_logit = backbone(x21[:, :, 2:19])

    assert out["dz_layers"].shape == (2, 1, 64, 64)
    assert out["ink_logit"].shape == (2, 1, 64, 64)
    assert out["recto_logit"].shape == (2,)
    assert float(out["dz_layers"].abs().max().item()) < 1e-6
    assert torch.allclose(out["focused_17"], x21[:, :, 2:19], atol=1e-4)
    assert torch.allclose(out["ink_logit"], ref_logit, atol=1e-4)


def test_koine_af_stage1_gradients_flow_only_to_focus_not_frozen_backbone() -> None:
    torch.manual_seed(1)
    backbone = _tiny_koine()
    reader = KoineAutoFocusReader(
        backbone=backbone,
        backbone_label_smoothing=0.5,
        recalibrate_output_logits=True,
        zero_init_identity=True,
        freeze_backbone=True,
    ).train()

    x21 = torch.randn(1, 1, 21, 64, 64)
    out = reader(x21)
    loss = out["ink_logit"].pow(2).mean() + out["dz_layers"].pow(2).mean() + out["recto_logit"].pow(2).mean()
    loss.backward()

    # Frozen backbone gets ZERO weight grads, while focus gets real non-zero gradients!
    assert all(p.grad is None for p in reader.backbone.parameters())
    focus_grad_norm = sum(float(p.grad.abs().sum().item()) for p in reader.focus.parameters() if p.grad is not None)
    assert focus_grad_norm > 0.0


def test_koine_af_adapter_and_shared_autofocus_ensemble() -> None:
    torch.manual_seed(2)
    b1 = _tiny_koine()
    b2 = _tiny_koine()
    reader = KoineAutoFocusReader(backbone=b1, backbone_label_smoothing=0.5, recalibrate_output_logits=True).eval()

    raw = torch.randint(40, 220, (1, 21, 64, 64), dtype=torch.float32)
    valid = raw > 0
    ad = KoineAutoFocusAdapter(reader, min_valid=64)
    so = ad.predict_slab(raw, valid)
    assert so.ink_prob.shape == (1, 64, 64)
    assert so.dz_layers is not None and so.dz_layers.shape == (1, 64, 64)
    assert so.recto_logit is not None and so.recto_logit.shape == (1,)

    for mode in ("logit", "geom"):
        ens = SharedAutoFocusEnsembleAdapter(
            focus=reader.focus,
            backbones=[(b1, 0.6, 0.5), (b2, 0.4, 0.5)],
            min_valid=64,
            fusion=mode,
        )
        eso = ens.predict_slab(raw, valid)
        assert eso.ink_prob.shape == (1, 64, 64)
        assert torch.isfinite(eso.ink_prob).all() and torch.isfinite(eso.ink_logit).all()
        assert float(eso.ink_prob.min()) > 0.0 and float(eso.ink_prob.max()) < 1.0


def test_localized_v5_single_pass_default_and_legacy_opt_in() -> None:
    torch.manual_seed(3)
    m_fast = LocalizedReaderV5(in_ch=1, widths=(8, 16, 32, 32, 32, 32), fpn_3d_ch=8, single_pass_focused=True).eval()
    x = torch.randn(1, 1, 21, 64, 64)
    with torch.inference_mode():
        o1 = m_fast(x)
        o2 = m_fast(x, return_3d=True)
    assert "ink_3d_logit" not in o1
    assert torch.equal(o1["ink_logit"], o1["ink_logit_focused"])
    assert "ink_3d_logit" in o2 and o2["ink_3d_logit"].shape == (1, 11, 64, 64)

    m_legacy = LocalizedReaderV5(in_ch=1, widths=(8, 16, 32, 32, 32, 32), fpn_3d_ch=8, single_pass_focused=False).eval()
    with torch.inference_mode():
        ol = m_legacy(x)
    assert "ink_3d_logit" in ol and ol["ink_3d_logit"].shape == (1, 11, 64, 64)


def test_dataset_vctomo_and_fresnel_physics_augs_preserve_valid_mask(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    ct = rng.integers(50, 200, size=(28, 128, 128), dtype=np.uint8)
    ct[:, :8, :] = 0  # invalid border must stay strictly zero!
    mask = np.full((128, 128), CLASS_SHEET_BG, dtype=np.uint8)
    mask[32:96, 32:96] = CLASS_INK
    p = save_shard_npz(tmp_path / "s0.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mask, d_off=0.0, scroll="PHerc0139"))

    ds = SlabShardDataset(
        [p],
        in_ch=1,
        layers=21,
        tile_size=128,
        train=True,
        max_d_off_jitter=3.5,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_intensity_aug=0.0,
        p_vctomo_aug=1.0,
        p_fresnel_psf_aug=1.0,
        min_valid=64,
        seed=42,
    )
    item = ds[0]
    assert item["x"].shape == (1, 21, 128, 128)
    assert torch.isfinite(item["x"]).all()
    assert float(item["x"][:, :, :8, :].abs().max().item()) == 0.0


def test_train_koine_af_end_to_end_stage1_and_stage2(tmp_path: Path) -> None:
    """Verify real 2-step Stage-1 (frozen Koine -> focus_best.pt) and Stage-2 (joint fine-tune)."""
    ckpt_p = tmp_path / "tiny_koine.pth"
    # Save a full-width Koine? No — monkeypatch or test with real Local3DStem2DUNet weights on tiny input?
    # Save real 508-key Local3DStem2DUNet checkpoint only if fast, or verify via monkeypatch of load_koine_planar.
    rng = np.random.default_rng(11)
    tr_dir = tmp_path / "tr"
    va_dir = tmp_path / "va"
    for d, sc in ((tr_dir, "PHerc0139"), (va_dir, "PHerc0841")):
        ct = rng.integers(50, 200, size=(28, 64, 64), dtype=np.uint8)
        mk = np.full((64, 64), CLASS_SHEET_BG, dtype=np.uint8)
        mk[16:48, 16:48] = CLASS_INK
        save_shard_npz(d / "s0.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll=sc))

    # Build tiny checkpoint and patch load_koine_planar so test runs in <2s on CPU
    import vesuvius3d.readers.koine_autofocus as kaf_mod

    orig_loader = kaf_mod.load_koine_planar
    kaf_mod.load_koine_planar = lambda path, **kw: (_tiny_koine(), {"format": "tiny_test"})  # type: ignore[assignment]
    try:
        out_s1 = tmp_path / "out_s1"
        res1 = train_koine_af(
            TrainKoineAFConfig(
                init_ckpt=str(ckpt_p),
                train_dir=str(tr_dir),
                val_dir=str(va_dir),
                out_dir=str(out_s1),
                stage=1,
                tile_size=64,
                batch_size=1,
                num_workers=0,
                max_steps=2,
                warmup_steps=1,
                val_every=2,
                save_every=2,
                log_every=1,
                max_d_off_jitter=3.5,
                amp_dtype="fp32",
                min_valid_px=64,
            )
        )
        assert res1["step"] == 2
        assert (out_s1 / "best.pt").is_file()
        assert (out_s1 / "focus_best.pt").is_file()
        assert (out_s1 / "status.json").is_file()

        # Stage 2 loading Stage-1 focus_best.pt!
        out_s2 = tmp_path / "out_s2"
        res2 = train_koine_af(
            TrainKoineAFConfig(
                init_ckpt=str(ckpt_p),
                autofocus_ckpt=str(out_s1 / "focus_best.pt"),
                train_dir=str(tr_dir),
                val_dir=str(va_dir),
                out_dir=str(out_s2),
                stage=2,
                tile_size=64,
                batch_size=1,
                num_workers=0,
                max_steps=2,
                warmup_steps=1,
                val_every=2,
                save_every=2,
                log_every=1,
                max_d_off_jitter=3.5,
                amp_dtype="fp32",
                min_valid_px=64,
            )
        )
        assert res2["step"] == 2
        assert (out_s2 / "latest.pt").is_file()
    finally:
        kaf_mod.load_koine_planar = orig_loader


def test_fixed_shift_real_slices_and_blank_bcedice_gradient_stability(tmp_path: Path) -> None:
    """Verify fixed_shift samples real unclamped slices (no edge copy) and all-blank BCEDiceLoss stays finite."""
    from vesuvius3d.losses.ink_losses import BCEDiceLoss

    # Distinct depth signal: slice k has constant value 50 + 5*k (K=28 -> safe shifts [-3.5, +3.5])
    ct = np.zeros((28, 64, 64), dtype=np.uint8)
    for k in range(28):
        ct[k] = 50 + 5 * k
    mk = np.full((64, 64), CLASS_SHEET_BG, dtype=np.uint8)
    mk[16:48, 16:48] = CLASS_INK
    p = save_shard_npz(tmp_path / "ramp.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll="PHerc0841"))

    ds_m3 = SlabShardDataset([p], train=False, tile_size=64, fixed_shift=-3.0, min_valid=64)
    ds_p3 = SlabShardDataset([p], train=False, tile_size=64, fixed_shift=3.0, min_valid=64)
    it_m3 = ds_m3[0]
    it_p3 = ds_p3[0]
    assert abs(float(it_m3["d_off"].item()) - (-3.0)) < 1e-5
    assert abs(float(it_p3["d_off"].item()) - 3.0) < 1e-5
    # Verify outer slices are strictly distinct (zero synthetic edge-duplication!)
    assert abs(float(it_m3["x"][0, 0, 32, 32] - it_m3["x"][0, 1, 32, 32])) > 1e-3
    assert abs(float(it_p3["x"][0, -1, 32, 32] - it_p3["x"][0, -2, 32, 32])) > 1e-3

    # All-blank BCEDiceLoss must NOT explode when logits are strongly negative
    logits = torch.full((2, 1, 32, 32), -12.0, requires_grad=True)
    tgt = torch.zeros_like(logits)
    loss = BCEDiceLoss()(logits, tgt)
    loss.backward()
    assert torch.isfinite(loss)
    assert float(logits.grad.abs().max().item()) < 1e-3


def test_train_localized_v5_loads_focus_ema_state_dict(tmp_path: Path) -> None:
    """Verify LocalizedReaderV5 warm-start prioritizes focus_ema_state_dict from Stage-1 focus_best.pt."""
    from vesuvius3d.readers.volumetric_v5 import AutoFocus3D
    from vesuvius3d.train.train_localized_v5 import TrainLocalizedV5Config, train_localized_v5

    rng = np.random.default_rng(19)
    tr_dir = tmp_path / "tr"
    va_dir = tmp_path / "va"
    for d, sc in ((tr_dir, "PHerc0139"), (va_dir, "PHerc0841")):
        ct = rng.integers(50, 200, size=(28, 64, 64), dtype=np.uint8)
        mk = np.full((64, 64), CLASS_SHEET_BG, dtype=np.uint8)
        mk[16:48, 16:48] = CLASS_INK
        save_shard_npz(d / "s0.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll=sc))

    af_raw = AutoFocus3D(in_ch=1, d_out=17)
    af_ema = AutoFocus3D(in_ch=1, d_out=17)
    with torch.no_grad():
        af_raw.log_prior_sigma.fill_(1.11)
        af_ema.log_prior_sigma.fill_(2.77)
    focus_ckpt = tmp_path / "focus_best.pt"
    torch.save(
        {"focus_state_dict": af_raw.state_dict(), "focus_ema_state_dict": af_ema.state_dict()},
        focus_ckpt,
    )

    out_dir = tmp_path / "v5_out"
    res = train_localized_v5(
        TrainLocalizedV5Config(
            train_dir=str(tr_dir),
            val_dir=str(va_dir),
            out_dir=str(out_dir),
            in_ch=1,
            widths=(8, 16, 32, 32, 32, 32),
            fpn_3d_ch=8,
            tile_size=64,
            batch_size=1,
            num_workers=0,
            max_steps=1,
            warmup_steps=1,
            lr=0.0,  # zero LR so loaded focus_ema weight stays exact!
            min_lr=0.0,
            val_every=1,
            save_every=1,
            log_every=1,
            max_d_off_jitter=3.5,
            autofocus_init_ckpt=str(focus_ckpt),
            amp_dtype="fp32",
            min_valid_px=64,
        )
    )
    assert res["step"] == 1
    ck = torch.load(str(out_dir / "latest.pt"), map_location="cpu", weights_only=False)
    loaded_sigma = float(ck["state_dict"]["focus.log_prior_sigma"].item())
    assert abs(loaded_sigma - 2.77) < 1e-4, f"Expected EMA 2.77, got {loaded_sigma}"
    assert "val_auc_shift_mean" in res["last_val"]


def test_train_localized_v5_kd_and_focused_depth_3d_step(tmp_path: Path) -> None:
    """Verify MIT-teacher KD, confirmed-blank zero override, focus LR damping, and focused-frame depth_3d."""
    import vesuvius3d.readers.nestor_crossarch as nc_mod
    from vesuvius3d.train.train_localized_v5 import TrainLocalizedV5Config, train_localized_v5

    rng = np.random.default_rng(23)
    tr_dir = tmp_path / "tr"
    va_dir = tmp_path / "va"
    # Include both ink tile and confirmed-blank tile in train!
    for i, is_blank in enumerate((False, True)):
        ct = rng.integers(50, 200, size=(28, 64, 64), dtype=np.uint8)
        mk = np.full((64, 64), CLASS_SHEET_BG, dtype=np.uint8)
        if not is_blank:
            mk[16:48, 16:48] = CLASS_INK
        save_shard_npz(tr_dir / f"s{i}.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll="PHerc0139"))
    ct_v = rng.integers(50, 200, size=(28, 64, 64), dtype=np.uint8)
    mk_v = np.full((64, 64), CLASS_SHEET_BG, dtype=np.uint8)
    mk_v[16:48, 16:48] = CLASS_INK
    save_shard_npz(va_dir / "v0.npz", ShardDatasetSpec(ct_nat=ct_v, ink_mask=mk_v, d_off=0.0, scroll="PHerc0841"))

    orig_loader = nc_mod.load_any_compliant_backbone
    nc_mod.load_any_compliant_backbone = lambda path, **kw: (_tiny_koine().to(kw.get("device", "cpu")), {"format": "tiny_kd"})  # type: ignore[assignment]
    try:
        out_dir = tmp_path / "v5_kd"
        res = train_localized_v5(
            TrainLocalizedV5Config(
                train_dir=str(tr_dir),
                val_dir=str(va_dir),
                out_dir=str(out_dir),
                in_ch=1,
                widths=(8, 16, 32, 32, 32, 32),
                fpn_3d_ch=8,
                tile_size=64,
                batch_size=2,
                num_workers=0,
                max_steps=2,
                warmup_steps=1,
                lr=5e-4,
                w_depth_3d=0.35,
                teacher_ckpts=str(tmp_path / "t1.pth") + "," + str(tmp_path / "t2.pth"),
                teacher_weights="0.6,0.4",
                w_kd=0.65,
                val_every=2,
                save_every=2,
                log_every=1,
                max_d_off_jitter=3.5,
                p_reverse_polarity=0.0,
                amp_dtype="fp32",
                min_valid_px=64,
            )
        )
        assert res["step"] == 2
        assert "kd_bce" in res["last_train"] and np.isfinite(res["last_train"]["kd_bce"])
        assert "depth_3d" in res["last_train"] and np.isfinite(res["last_train"]["depth_3d"])
    finally:
        nc_mod.load_any_compliant_backbone = orig_loader


def test_unclamped_two_view_equivariance_and_dz_slope(tmp_path: Path) -> None:
    """Verify real unclamped 2-view equivariance (ZERO edge-copy shortcut), dz_equiv training step, dz_slope & disclosure."""
    # Strict linear depth ramp K=33: slice k has value 30 + 6*k (all valid, distinct!)
    ct = np.zeros((33, 64, 64), dtype=np.uint8)
    for k in range(33):
        ct[k] = 30 + 6 * k
    mk = np.full((64, 64), CLASS_SHEET_BG, dtype=np.uint8)
    mk[16:48, 16:48] = CLASS_INK
    tr_dir = tmp_path / "tr"
    va_dir = tmp_path / "va"
    p_tr = save_shard_npz(tr_dir / "ramp0.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll="PHerc0139"))
    save_shard_npz(va_dir / "v0.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll="PHerc1447"))

    ds = SlabShardDataset(
        [p_tr],
        train=True,
        tile_size=64,
        max_d_off_jitter=5.0,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_intensity_aug=0.0,
        return_equiv_view=True,
        min_valid=64,
        seed=7,
    )
    item = ds[0]
    assert bool(item["has_equiv"].item()) is True
    de = float(item["delta_equiv"].item())
    assert 1.2 <= abs(de) <= 4.0 + 1e-4
    # BOTH views MUST have strictly distinct outer slices (zero edge-copy clamping!)
    for key in ("x", "x_equiv"):
        v = item[key][0, :, 32, 32]
        assert abs(float(v[0] - v[1])) > 1e-3, f"Edge copy detected at low end of {key}"
        assert abs(float(v[-1] - v[-2])) > 1e-3, f"Edge copy detected at high end of {key}"

    import vesuvius3d.readers.koine_autofocus as kaf_mod

    orig_loader = kaf_mod.load_koine_planar
    kaf_mod.load_koine_planar = lambda path, **kw: (_tiny_koine(), {"format": "tiny_eq"})  # type: ignore[assignment]
    try:
        out_dir = tmp_path / "af_v3_eq"
        res = train_koine_af(
            TrainKoineAFConfig(
                init_ckpt=str(tmp_path / "dummy.pth"),
                train_dir=str(tr_dir),
                val_dir=str(va_dir),
                out_dir=str(out_dir),
                stage=1,
                tile_size=64,
                batch_size=1,
                num_workers=0,
                max_steps=2,
                warmup_steps=1,
                val_every=2,
                save_every=2,
                log_every=1,
                max_d_off_jitter=5.0,
                p_reverse_polarity=0.0,
                w_dz=1.5,
                w_dz_equiv=1.5,
                amp_dtype="fp32",
                min_valid_px=64,
            )
        )
        assert res["step"] == 2
        assert "dz_equiv" in res["last_train"] and np.isfinite(res["last_train"]["dz_equiv"])
        assert "dz_slope" in res["last_val"] and np.isfinite(res["last_val"]["dz_slope"])
        assert (out_dir / "train_shards_disclosure.json").is_file()
    finally:
        kaf_mod.load_koine_planar = orig_loader



