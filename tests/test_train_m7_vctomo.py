"""Smoke & invariant unit tests for `scripts/train_m7_vctomo_lpai.py`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import train_m7_vctomo_lpai as tm7
from vesuvius3d.geometry.surface_m7 import M7_BLOCKS, SurfaceM7Inference
from vesuvius3d.reserved_guard import ReservedRegionViolationError


def _make_synthetic_m7_weights(ch_scale: int = 1) -> dict[str, torch.Tensor]:
    """Build exact 264-tensor ResEncUNet-L weight dict (matching official M7 keys/shapes)."""
    feats = [32 // ch_scale, 64 // ch_scale, 128 // ch_scale, 256 // ch_scale, 320 // ch_scale, 320 // ch_scale]
    w: dict[str, torch.Tensor] = {}

    def _add_cn(prefix: str, cin: int, cout: int, k: int = 3, bias: bool = True) -> None:
        w[f"{prefix}.conv.weight"] = torch.randn(cout, cin, k, k, k) * 0.02
        if bias:
            w[f"{prefix}.conv.bias"] = torch.zeros(cout)
        w[f"{prefix}.norm.weight"] = torch.ones(cout)
        w[f"{prefix}.norm.bias"] = torch.zeros(cout)

    _add_cn("encoder.stem.convs.0", 1, feats[0], 3)
    prev = feats[0]
    for si, (cnt, f_out) in enumerate(zip(M7_BLOCKS, feats)):
        for bj in range(cnt):
            base = f"encoder.stages.{si}.blocks.{bj}"
            if prev != f_out:
                _add_cn(f"{base}.skip.1", prev, f_out, 1, bias=False)
            _add_cn(f"{base}.conv1", prev, f_out, 3)
            _add_cn(f"{base}.conv2", f_out, f_out, 3)
            prev = f_out

    for di in range(5):
        c_hi = feats[5 - di]
        c_lo = feats[4 - di]
        w[f"decoder.transpconvs.{di}.weight"] = torch.randn(c_hi, c_lo, 2, 2, 2) * 0.02
        w[f"decoder.transpconvs.{di}.bias"] = torch.zeros(c_lo)
        _add_cn(f"decoder.stages.{di}.convs.0", c_lo * 2, c_lo, 3)
        w[f"decoder.seg_layers.{di}.weight"] = torch.randn(2, c_lo, 1, 1, 1) * 0.02
        w[f"decoder.seg_layers.{di}.bias"] = torch.zeros(2)
    return w


def test_masked_multiscale_loss_strictly_ignores_label_2() -> None:
    """Voxels with label==2 (M7_IGNORE outside traced hull) MUST receive strictly zero gradient."""
    # 5 dyadic scales corresponding to 32^3 full-res
    shapes = [(1, 1, 2, 2, 2), (1, 1, 4, 4, 4), (1, 1, 8, 8, 8), (1, 1, 16, 16, 16), (1, 1, 32, 32, 32)]
    logits = [torch.randn(*sh, requires_grad=True) for sh in shapes]
    lbl = torch.full((1, 32, 32, 32), tm7.M7_IGNORE, dtype=torch.long)
    # Supervise ONLY the lower z-half (z in [0, 16)): z=6..8 surf, z=10..12 bg; z >= 16 strictly IGNORE!
    lbl[:, 6:9, 8:24, 8:24] = tm7.M7_SURF
    lbl[:, 10:13, 8:24, 8:24] = tm7.M7_BG

    loss, info = tm7.compute_masked_m7_loss(logits, lbl, w_bce=0.5, w_dice=0.5)
    assert torch.isfinite(loss)
    assert info["bce_full"] > 0.0 and info["dice_full"] > 0.0
    loss.backward()

    # Full-res head: strictly zero gradient on every label==2 voxel (z >= 16)!
    g_full = logits[-1].grad
    assert g_full is not None
    assert float(g_full[:, :, 16:, :, :].abs().max()) == 0.0
    assert float(g_full[:, :, 6:9, 8:24, 8:24].abs().max()) > 0.0
    assert float(g_full[:, :, 10:13, 8:24, 8:24].abs().max()) > 0.0

    # Coarser deep-supervision heads also receive non-zero gradient on valid lower half and zero on upper half!
    for head_g in logits[:-1]:
        assert head_g.grad is not None
        mid_z = head_g.shape[2] // 2
        assert float(head_g.grad[:, :, mid_z:, :, :].abs().max()) == 0.0
        assert float(head_g.grad[:, :, :mid_z, :, :].abs().max()) > 0.0


def test_deep_supervision_m7_parity_and_256_key_export() -> None:
    """DeepSupervisionSurfaceM7 matches SurfaceM7Inference bit-for-bit and exports exact 256 inference keys."""
    torch.manual_seed(0)
    # Scaled-down channel width (1/8) keeps CPU unit test < 1s while exercising all 264 exact tensor keys!
    w264 = _make_synthetic_m7_weights(ch_scale=8)
    assert len(w264) == 264

    mdl = tm7.DeepSupervisionSurfaceM7(w264, deep_supervision=True, grad_checkpoint=False)
    mdl.eval()
    ct = torch.randint(10, 200, (1, 1, 64, 64, 64), dtype=torch.uint8).float()
    with torch.no_grad():
        outs = mdl.forward_multiscale_logits(ct)
    assert len(outs) == 5
    assert [tuple(o.shape) for o in outs] == [
        (1, 1, 4, 4, 4),
        (1, 1, 8, 8, 8),
        (1, 1, 16, 16, 16),
        (1, 1, 32, 32, 32),
        (1, 1, 64, 64, 64),
    ]

    exported = mdl.export_m7_state_dict()
    assert len(exported) == 256
    assert "decoder.seg_layers.4.weight" in exported
    assert "decoder.seg_layers.0.weight" not in exported

    # Verify exact numerical parity with SurfaceM7Inference on full-res head!
    inf = SurfaceM7Inference(exported, device="cpu", dtype=torch.float32, slab=0, tta=False)
    p_inf = inf.predict_crop(ct[0, 0])
    p_ds = torch.sigmoid(outs[-1][0, 0]).masked_fill(ct[0, 0] <= 0, 0.0)
    assert float((p_inf - p_ds).abs().max()) < 1e-5


def test_m7_cube_dataset_and_firewall_blocks_heldout_reserved_moat_and_low_margin(tmp_path: Path) -> None:
    """Dataset loads cubes cleanly; firewall blocks held-out, reserved, normalized 0800 moat, and margin_z < 256."""
    ok_p = tmp_path / "ok.npz"
    np.savez(
        ok_p,
        ct=np.full((32, 32, 32), 100, dtype=np.uint8),
        label=np.full((32, 32, 32), tm7.M7_IGNORE, dtype=np.uint8),
        scroll=np.asarray("PHerc0139"),
        volume_id=np.asarray("20261223220525"),
        bbox_zyx=np.asarray([4000, 4192, 1000, 1192, 1000, 1192], dtype=np.int64),
    )
    ds = tm7.MultiSheetM7CubeDataset([ok_p], patch_size=32)
    item = ds[0]
    assert tuple(item["ct"].shape) == (1, 32, 32, 32)
    assert tuple(item["label"].shape) == (32, 32, 32)

    rec = tm7.audit_m7_cube_with_moat_check(ok_p, heldout_scrolls=tm7.STRICT_HELD_OUT_SCROLLS, margin_z=256)
    assert rec["scroll"] == "PHerc0139" and rec["z0"] == 4000

    # Astra P1 #2: margin_z < 256 strictly refused!
    with pytest.raises(ValueError, match="margin_z must be >= 256"):
        tm7.audit_m7_cube_with_moat_check(ok_p, margin_z=128)

    # Held-out PHerc1545 strictly rejected
    bad_p = tmp_path / "bad_1545.npz"
    np.savez(
        bad_p,
        ct=np.full((32, 32, 32), 100, dtype=np.uint8),
        label=np.full((32, 32, 32), tm7.M7_IGNORE, dtype=np.uint8),
        scroll=np.asarray("PHerc1545"),
        volume_id=np.asarray("20250821151648"),
        bbox_zyx=np.asarray([4000, 4192, 1000, 1192, 1000, 1192], dtype=np.int64),
    )
    with pytest.raises(ReservedRegionViolationError):
        tm7.audit_m7_cube_with_moat_check(bad_p, heldout_scrolls=tm7.STRICT_HELD_OUT_SCROLLS, margin_z=256)

    # Astra P1 #1: unconditional normalized PHerc0800 moat check (non-canonical string "pherc. 800", unrelated filename)
    moat_p = tmp_path / "cube_misc.npz"
    np.savez(
        moat_p,
        ct=np.full((32, 32, 32), 100, dtype=np.uint8),
        label=np.full((32, 32, 32), tm7.M7_IGNORE, dtype=np.uint8),
        scroll=np.asarray("pherc. 800"),
        volume_id=np.asarray("20250521135224"),
        bbox_zyx=np.asarray([11200, 11392, 1000, 1192, 1000, 1192], dtype=np.int64),
    )
    with pytest.raises(ReservedRegionViolationError):
        tm7.audit_m7_cube_with_moat_check(moat_p, heldout_scrolls=tm7.STRICT_HELD_OUT_SCROLLS, margin_z=256)


def test_m7_mini_train_grad_accum_carry_and_disclosure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mini end-to-end M7 smoke test verifying Astra P1 #2, #5 (grad_accum carry), and disclosure JSON."""
    import json

    cdir = tmp_path / "cubes"
    cdir.mkdir()
    for i in range(5):
        lbl = np.full((64, 64, 64), tm7.M7_IGNORE, dtype=np.uint8)
        lbl[20:23, 16:48, 16:48] = tm7.M7_SURF
        lbl[26:29, 16:48, 16:48] = tm7.M7_BG
        np.savez(
            cdir / f"c{i}.npz",
            ct=np.full((64, 64, 64), 120, dtype=np.uint8),
            label=lbl,
            scroll=np.asarray("PHerc0139"),
            volume_id=np.asarray("20261223220525"),
            bbox_zyx=np.asarray([4000 + i * 200, 4192 + i * 200, 1000, 1192, 1000, 1192], dtype=np.int64),
        )

    w264 = _make_synthetic_m7_weights(ch_scale=16)
    monkeypatch.setattr(
        tm7.DeepSupervisionSurfaceM7,
        "from_checkpoint",
        classmethod(lambda cls, path, deep_supervision=True, grad_checkpoint=True: cls(w264, deep_supervision=deep_supervision, grad_checkpoint=False)),
    )
    try:
        import safetensors  # noqa: F401
    except ImportError:
        def _mock_save_m7(mdl: tm7.DeepSupervisionSurfaceM7, dst: Path) -> int:
            sd = mdl.export_m7_state_dict()
            dst.parent.mkdir(parents=True, exist_ok=True)
            torch.save(sd, dst)
            return len(sd)

        monkeypatch.setattr(tm7, "_save_m7_safetensors", _mock_save_m7)

    out_dir = tmp_path / "m7_out"
    cfg = tm7.TrainM7VctomoConfig(
        init_m7_ckpt=str(tmp_path / "unused.pth"),
        train_dir=str(cdir),
        out_dir=str(out_dir),
        pfs_root=str(tmp_path),
        patch_size=64,
        batch_size=1,
        grad_accum=3,  # 5 cubes / accum=3 -> carries epoch-tail microbatches seamlessly!
        num_workers=0,
        max_steps=3,
        warmup_steps=1,
        val_every=3,
        log_every=1,
        margin_z=256,
    )
    summary = tm7.train_m7_vctomo(cfg)
    assert summary["status"] == "complete"
    assert summary["steps"] == 3
    assert (out_dir / "best_m7_vctomo.safetensors").is_file()
    disc = json.loads((out_dir / "training_cubes_disclosure.json").read_text())
    assert disc["n_cubes"] == 5 and disc["verified_violations"] == 0
    assert disc["cubes"][0]["scroll"] == "PHerc0139"

    # margin_z < 256 strictly rejected at entry
    with pytest.raises(ValueError, match="margin_z must be >= 256"):
        tm7.train_m7_vctomo(tm7.TrainM7VctomoConfig(init_m7_ckpt="x", train_dir=str(cdir), out_dir=str(tmp_path / "b"), margin_z=128))


def test_anchored_m7_loss_erosion_zero_anchor_drift_and_equal_balance() -> None:
    """Verify Track 16D-r2 anchored loss: 3-vx erosion -> 1-vx crest, 0 KL at ref parity, strong penalty on gap drift."""
    lbl = torch.full((1, 16, 16, 16), tm7.M7_IGNORE, dtype=torch.long)
    lbl[:, 6:9, 2:14, 2:14] = tm7.M7_SURF  # 3-vx thick sheet -> 3x3x3 erosion keeps only z=7 inner plane!
    lbl[:, 12:14, 2:14, 2:14] = tm7.M7_BG  # sandwiched air gap

    ref = [torch.full((1, 1, 2, 2, 2), -2.5), torch.full((1, 1, 4, 4, 4), -2.5), torch.full((1, 1, 8, 8, 8), -2.5), torch.full((1, 1, 16, 16, 16), -2.5)]
    # When student == ref everywhere, anchor KL must be ~0 while L_pos rescues missed thin crest!
    stu_same = [t.clone().requires_grad_(True) for t in ref]
    loss_same, d_same = tm7.compute_anchored_m7_loss(stu_same, ref, lbl, w_pos=0.5, w_neg=0.5, w_neg_hinge=2.0, w_anchor=2.0, w_dice=0.0)
    assert d_same["l_anc"] < 1.0e-5, f"Expected ~0 KL at student==ref, got {d_same}"
    assert d_same["l_pos"] > 0.5, f"Expected strong rescue gradient on missed sheet, got {d_same}"
    loss_same.backward()
    # Outer eroded fringe (z=6, z=8) must have ZERO gradient (neither inflated nor crushed)!
    g_full = stu_same[-1].grad
    assert g_full is not None
    assert float(g_full[0, 0, 6, 8, 8].abs()) == 0.0
    assert float(g_full[0, 0, 8, 8, 8].abs()) == 0.0
    assert float(g_full[0, 0, 7, 8, 8]) < -1.0e-5  # pushes medial crest logit UP!

    # Inflating untraced ignore voxels (z=0..4) must strongly increase l_anc!
    stu_drift = [t.clone() for t in ref]
    stu_drift[-1][:, :, 0:4, :, :] = 1.5
    _, d_drift = tm7.compute_anchored_m7_loss(stu_drift, ref, lbl, w_pos=0.5, w_neg=0.5, w_neg_hinge=2.0, w_anchor=2.0, w_dice=0.0)
    assert d_drift["l_anc"] > 0.25, f"Anchor KL failed to penalize untraced gap drift: {d_drift}"

    # Verify 6-connected erosion preserves 3D diagonal sheets (n=(1,1,1)/sqrt(3), |d|<=1.5) intact!
    zz, yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), torch.arange(16), indexing="ij")
    d_diag = ((zz + yy + xx - 22.0).float() / (3.0 ** 0.5)).abs()
    lbl_diag = torch.full((1, 16, 16, 16), tm7.M7_IGNORE, dtype=torch.long)
    lbl_diag[0, d_diag <= 1.5] = tm7.M7_SURF
    stu_diag = [t.clone().requires_grad_(True) for t in ref]
    l_diag, d_diag_m = tm7.compute_anchored_m7_loss(stu_diag, ref, lbl_diag, w_pos=0.5, w_neg=0.5, w_anchor=2.0, w_dice=0.0)
    assert d_diag_m["l_pos"] > 0.5
    l_diag.backward()
    # Centerline voxel (7, 7, 8) -> sum=22 -> d=0 must get positive pull, outer (7, 7, 10) -> d=1.15 must be eroded!
    assert float(stu_diag[-1].grad[0, 0, 7, 7, 8]) < -1.0e-5
    assert float(stu_diag[-1].grad[0, 0, 7, 7, 10].abs()) == 0.0


def test_m7_wiseft_soup_builder_and_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact 256-key linear WiSE-FT soups (w50/w70), SHA-256 logging, and clean SurfaceM7Inference load."""
    import json

    w_stock = _make_synthetic_m7_weights(ch_scale=16)
    w_best = {k: (v + 2.0) for k, v in w_stock.items() if not (k.startswith("decoder.seg_layers.") and not k.startswith("decoder.seg_layers.4."))}
    stock_p = tmp_path / "stock.pth"
    best_p = tmp_path / "best.pth"
    torch.save({"network_weights": w_stock}, stock_p)
    torch.save(w_best, best_p)

    try:
        import safetensors  # noqa: F401
    except ImportError:
        def _mock_save_sd(sd, dst: Path) -> int:
            dst.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(sd), dst)
            return len(sd)

        monkeypatch.setattr(tm7, "_save_state_dict_safetensors", _mock_save_sd)
        orig_from_ckpt = tm7.SurfaceM7Inference.from_checkpoint

        def _mock_from_ckpt(cls, path, **kw):
            with open(str(path), "rb") as fh:
                raw = torch.load(fh, map_location="cpu", weights_only=False)
            return cls(raw, **{k: v for k, v in kw.items() if k in ("device", "dtype", "slab", "slab_encoder", "tta", "tta_views")})

        monkeypatch.setattr(tm7.SurfaceM7Inference, "from_checkpoint", classmethod(_mock_from_ckpt))

    rep = tm7.build_and_eval_m7_wiseft_soups(
        stock_ckpt_path=stock_p,
        best_ckpt_path=best_p,
        out_dir=tmp_path / "soups",
        alphas=(0.50, 0.70),
        val_items=[],
        device=torch.device("cpu"),
    )
    assert "m7_vctomo_wiseft_w50" in rep["artifacts"]
    assert "m7_vctomo_wiseft_w70" in rep["artifacts"]
    assert len(rep["artifacts"]["m7_vctomo_wiseft_w50"]["sha256"]) == 64
    assert (tmp_path / "soups" / "wiseft_soup_eval.json").is_file()
    saved_rep = json.loads((tmp_path / "soups" / "wiseft_soup_eval.json").read_text())
    assert saved_rep["artifacts"]["m7_vctomo_wiseft_w70"]["n_keys"] == 256


def test_m7_trainer_has_zero_hardcoded_internal_paths() -> None:
    src = (REPO_ROOT / "scripts" / "train_m7_vctomo_lpai.py").read_text(encoding="utf-8")
    banned_tokens = (
        "/" + "mnt/" + "volumes",
        "/" + "lpai" + "/",
        "/" + "Users" + "/",
        "se-" + "corpus",
        "jfs-" + "ppl",
    )
    for tok in banned_tokens:
        assert tok not in src, f"Hardcoded internal token {tok!r} found in train_m7_vctomo_lpai.py"


def test_m7_v2_aff18_kd_and_scale_jitter_invariants(tmp_path: Path) -> None:
    """Verify opt-in clean_aff18 KD rescue/gap loss & 3D isotropic scale jitter border masking."""
    b, d, h, w = 1, 16, 16, 16
    z = torch.zeros((b, 1, d, h, w), dtype=torch.float32, requires_grad=True)
    ref = torch.full((b, 1, d, h, w), -3.0, dtype=torch.float32)  # stock M7 misses (<0.05)
    lbl = torch.full((b, d, h, w), tm7.M7_IGNORE, dtype=torch.long)

    # Legacy parity: w_aff_kd=0.0 produces exact zero aff loss
    loss0, d0 = tm7.compute_anchored_m7_loss([z], [ref], lbl, w_anchor=1.0, w_aff_kd=0.0)
    assert d0["l_aff"] == 0.0 and torch.isfinite(loss0)

    # Rescue voxel (p_ref < 0.30 & aff_ridge > 0.40) must push logit UP (negative grad on z!),
    # while gap voxel (aff_gap > 0.50 & aff_ridge < 0.15) pushes logit DOWN (positive grad on z!).
    aff_r = torch.zeros((b, 1, d, h, w), dtype=torch.float32)
    aff_g = torch.zeros((b, 1, d, h, w), dtype=torch.float32)
    aff_v = torch.ones((b, 1, d, h, w), dtype=torch.bool)
    aff_r[:, :, 4:8, 4:8, 4:8] = 0.85
    aff_g[:, :, 10:14, 10:14, 10:14] = 0.80
    aff_v[:, :, 0:2, :, :] = False  # invalid padded border must receive zero KD grad!

    z_kd = torch.zeros((b, 1, d, h, w), dtype=torch.float32, requires_grad=True)
    loss_kd, d_kd = tm7.compute_anchored_m7_loss(
        [z_kd], [ref], lbl, w_anchor=0.0, w_aff_kd=1.0, aff_ridge=aff_r, aff_gap=aff_g, aff_valid=aff_v
    )
    assert d_kd["l_aff"] > 0.0 and torch.isfinite(loss_kd)
    loss_kd.backward()
    assert z_kd.grad is not None
    assert float(z_kd.grad[:, :, 4:8, 4:8, 4:8].mean()) < -1.0e-5, "rescue voxels must pull logit upward"
    assert float(z_kd.grad[:, :, 10:14, 10:14, 10:14].mean()) > 1.0e-5, "gap voxels must push logit downward"
    assert float(z_kd.grad[:, :, 0:2, :, :].abs().max()) == 0.0, "aff_valid=False border must get zero grad"

    # Scale jitter: scale < 1.0 masks padded frame (aff_valid=False, lbl=M7_IGNORE); scale > 1.0 stays all-valid
    ct = np.full((32, 32, 32), 120.0, dtype=np.float32)
    lb = np.full((32, 32, 32), tm7.M7_SURF, dtype=np.uint8)
    ar = np.full((32, 32, 32), 0.7, dtype=np.float32)
    ag = np.full((32, 32, 32), 0.1, dtype=np.float32)
    ct_lo, lb_lo, ar_lo, ag_lo, v_lo = tm7.MultiSheetM7CubeDataset._apply_isotropic_scale_3d(ct, lb, ar, ag, 0.70)
    assert ct_lo.shape == (32, 32, 32) and ar_lo is not None and ag_lo is not None
    assert not bool(v_lo[0, 0, 0]) and bool(v_lo[16, 16, 16])
    assert int(lb_lo[0, 0, 0]) == tm7.M7_IGNORE
    ct_hi, lb_hi, ar_hi, ag_hi, v_hi = tm7.MultiSheetM7CubeDataset._apply_isotropic_scale_3d(ct, lb, ar, ag, 1.30)
    assert ct_hi.shape == (32, 32, 32) and bool(v_hi.all())

