"""Unit tests for Wave-18G Drop-In `AutoFocus3D-v3` sub-pixel depth + polarity trainer."""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import tarfile

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_autofocus3d_v3_lpai import (
    AutoFocusV3Dataset,
    TrainAutoFocusV3Config,
    compute_af3_loss,
    compute_autofocus_targets,
    guard_and_disclose_shard,
    load_focus_checkpoint_dropin,
    make_antithetic_paired_batch,
    parse_args,
    resample_depth_reflect_safe,
    resolve_shard_sources,
    train_autofocus3d_v3,
)
from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu
from vesuvius3d.readers.koine_planar import fast_mad
from vesuvius3d.readers.volumetric_v5 import AutoFocus3D
from vesuvius3d.reserved_guard import ReservedRegionViolationError, assert_shard_npz_allowed, load_eligible_scrolls


def _make_synthetic_sheet_ct(
    *,
    k: int = 25,
    h: int = 64,
    w: int = 64,
    face_offset: float = 0.0,
    written_side: int = 1,
    noise_sd: float = 8.0,
    seed: int = 0,
) -> np.ndarray:
    """Create a crisp asymmetric papyrus sheet with bright recto ridge at `z = center + face_offset`."""
    rng = np.random.default_rng(seed)
    c = 0.5 * float(k - 1)
    z = np.arange(k, dtype=np.float32) - c
    # Asymmetric verso-to-recto profile: darker verso trough at face-3.5, sharp bright recto peak at face_offset!
    sign = 1.0 if written_side >= 0 else -1.0
    dz_rel = (z - float(face_offset)) * sign
    recto_peak = 75.0 * np.exp(-0.5 * (dz_rel / 1.2) ** 2)
    verso_trough = -45.0 * np.exp(-0.5 * ((dz_rel + 3.5) / 1.5) ** 2)
    prof = 120.0 + recto_peak + verso_trough
    ct = prof[:, None, None] + rng.normal(0.0, noise_sd, size=(k, h, w)).astype(np.float32)
    return np.clip(ct, 15.0, 245.0).astype(np.uint8)


def _write_dreamskid_shard(
    path: Path,
    *,
    scroll: str = "PHerc0139",
    volume_id: str = "20261223220525",
    bbox_zyx: tuple[int, int, int, int, int, int] = (1000, 1256, 2000, 2256, 2000, 2256),
    k: int = 25,
    h: int = 64,
    w: int = 64,
    face_offset: float = 1.25,
    written_side: int = 1,
    written_side_2d: bool = False,
    packing: float = 2.0,
    source: str = "dreamskid_v2026.12.27.1_human",
    nan_border: int = 0,
    seed: int = 0,
) -> None:
    """Write an `.npz` matching exact `#348` `w18_dreamskid_vctomo_subpix.tar` schema (scalar int8 written_side, no `mask`)."""
    ct = _make_synthetic_sheet_ct(k=k, h=h, w=w, face_offset=face_offset, written_side=written_side, seed=seed)
    fo = np.full((h, w), face_offset, dtype=np.float16)
    if nan_border > 0:
        fo[:nan_border, :] = np.float16(np.nan)
    ws_arr = np.full((h, w), written_side, dtype=np.int8) if written_side_2d else np.int8(written_side)
    np.savez(
        path,
        ct_nat=ct,
        face_offset=fo,
        written_side=ws_arr,
        packing=np.full((h, w), packing, dtype=np.float16),
        score=np.zeros((h, w), dtype=np.uint8),
        ink_mask=np.zeros((h, w), dtype=np.uint8),
        centerline=np.zeros((h, w), dtype=np.uint8),
        scroll=np.asarray(scroll),
        volume_id=np.asarray(volume_id),
        level=np.int32(0),
        bbox_zyx=np.asarray(bbox_zyx, dtype=np.int32),
        source=np.asarray(source),
        meta_json=np.asarray('{"dreamskid_raw_written_side": -1}'),
        shard_id=np.asarray(path.stem),
    )


def test_exact_sign_conventions_face_offset_jitter_and_reverse() -> None:
    """Verify exact sign conventions: `z_new = face_offset - d_jitter`, flipped under `is_reversed=True`."""
    h, w = 32, 32
    fo = torch.full((h, w), 1.4, dtype=torch.float32)
    fval = torch.ones((h, w), dtype=torch.bool)
    ws = torch.ones((h, w), dtype=torch.int8)

    # 1. Unflipped + d_jitter = +2.2 -> written face moves from +1.4 to 1.4 - 2.2 = -0.8!
    t_fwd = compute_autofocus_targets(
        face_offset_hw=fo, face_valid_hw=fval, written_side_hw=ws, d_jitter=2.2, is_reversed=False, max_dz_target=4.5
    )
    assert torch.allclose(t_fwd["dz_target"], torch.full((h, w), -0.8), atol=1e-5)
    assert float(t_fwd["pol_tile_target"]) == 1.0 and bool(t_fwd["pol_tile_valid"]) is True
    assert bool((t_fwd["pol_target_hw"] == 1.0).all())

    # Verify physical resampling matches: bright peak at z = c + 1.4 lands at z_out = -0.8 after shift +2.2!
    ct = torch.from_numpy(_make_synthetic_sheet_ct(k=31, h=h, w=w, face_offset=1.4, written_side=1, seed=0).astype(np.float32))
    res_fwd = resample_depth_reflect_safe(ct, shift_layers=2.2, out_layers=21)
    # Peak index in 21-layer stack (center=10) should be near 10 + (-0.8) = 9.2!
    prof_fwd = res_fwd.mean(dim=(1, 2))
    z_coords = torch.arange(21, dtype=torch.float32) - 10.0
    w_pk = torch.softmax((prof_fwd - prof_fwd.mean()) * 0.2, dim=0)
    z_pk_fwd = float((w_pk * z_coords).sum())
    assert abs(z_pk_fwd - (-0.8)) < 0.35, f"Expected peak near -0.8, got {z_pk_fwd:.3f}"

    # 2. Reversed polarity: same resampled slab flipped -> peak moves to +0.8 & polarity flips to 0.0!
    t_rev = compute_autofocus_targets(
        face_offset_hw=fo, face_valid_hw=fval, written_side_hw=ws, d_jitter=2.2, is_reversed=True, max_dz_target=4.5
    )
    assert torch.allclose(t_rev["dz_target"], torch.full((h, w), +0.8), atol=1e-5)
    assert float(t_rev["pol_tile_target"]) == 0.0 and bool(t_rev["pol_tile_valid"]) is True
    assert bool((t_rev["pol_target_hw"] == 0.0).all())

    res_rev = res_fwd.flip(0)
    prof_rev = res_rev.mean(dim=(1, 2))
    w_pk_r = torch.softmax((prof_rev - prof_rev.mean()) * 0.2, dim=0)
    z_pk_rev = float((w_pk_r * z_coords).sum())
    assert abs(z_pk_rev - (+0.8)) < 0.35, f"Expected reversed peak near +0.8, got {z_pk_rev:.3f}"

    # 3. Undecided written_side == 0 -> excluded from polarity supervision!
    t_unk = compute_autofocus_targets(
        face_offset_hw=fo,
        face_valid_hw=fval,
        written_side_hw=torch.zeros((h, w), dtype=torch.int8),
        d_jitter=0.0,
        is_reversed=False,
        max_dz_target=4.5,
    )
    assert bool(t_unk["pol_tile_valid"]) is False
    assert not bool(t_unk["pol_valid_hw"].any())

    # 4. Clamp guard at +-max_dz_target
    t_cl = compute_autofocus_targets(
        face_offset_hw=torch.full((h, w), 3.0),
        face_valid_hw=fval,
        written_side_hw=ws,
        d_jitter=-3.5,
        is_reversed=False,
        max_dz_target=4.5,
    )
    assert float(t_cl["dz_target"].max()) == 4.5


def test_dataset_normalization_matches_peelfirst_and_supports_dreamskid_tar_schema(tmp_path: Path) -> None:
    """Prove bit-exact PeelFirst norm parity + exact `#348` `.tar` schema (scalar int8 written_side, NaN face_offset, zero ink_mask) + K=21."""
    # 1. Exact `#348` `w18_dreamskid_vctomo_subpix.tar` schema: scalar int8 written_side, all-zero ink_mask, NaN face_offset border, K=25!
    dk_shard = tmp_path / "dk25.npz"
    _write_dreamskid_shard(
        dk_shard,
        scroll="PHerc0814",
        volume_id="20261223201937",
        bbox_zyx=(1000, 1256, 1000, 1256, 1000, 1256),
        k=25,
        h=64,
        w=64,
        face_offset=1.25,
        written_side=1,
        written_side_2d=False,  # scalar int8!
        packing=2.0,
        nan_border=8,  # top 8 rows unmeasured NaN!
        seed=3,
    )
    # Also test a K=21 shard with zero-CT hole and 2D written_side
    k21_shard = tmp_path / "k21_hole.npz"
    ct = _make_synthetic_sheet_ct(k=21, h=64, w=64, face_offset=-1.0, written_side=1, seed=5)
    ct[:, :6, :] = 0  # invalid zero border!
    np.savez(
        k21_shard,
        ct_nat=ct,
        face_offset=np.full((64, 64), -1.0, dtype=np.float16),
        written_side=np.ones((64, 64), dtype=np.int8),
        packing=np.full((64, 64), 1.0, dtype=np.float16),
        mask=np.ones((64, 64), dtype=np.uint8),
        scroll=np.asarray("PHerc0814"),
        volume_id=np.asarray("20261223201937"),
        bbox_zyx=np.asarray([1000, 1256, 1000, 1256, 1000, 1256], dtype=np.int32),
    )
    tar_p = tmp_path / "w18_dreamskid_vctomo_subpix.tar"
    with tarfile.open(tar_p, "w") as tf:
        tf.add(dk_shard, arcname="dk25.npz")
        tf.add(k21_shard, arcname="k21_hole.npz")

    # End-to-end zero-extraction tar resolve -> firewall -> dataset!
    refs = resolve_shard_sources(str(tar_p), tmp_path / "stage", is_ddp=False, local_rank=0)
    assert len(refs) == 2
    elig_cfg = load_eligible_scrolls()
    for r in refs:
        rows = guard_and_disclose_shard(r, elig_cfg)
        assert len(rows) == 1 and rows[0]["scroll"] == "PHerc0814"

    ds_tar = AutoFocusV3Dataset(refs, layers=21, tile_size=64, train=False, fixed_jitter=0.0, force_reverse=False)
    # Item 0 is dk25.npz (sorted alphabetically): all-zero ink_mask MUST NOT suppress dz_valid; top 8 NaN rows MUST be False!
    item_dk = ds_tar[0]
    assert int(item_dk["dz_valid"].sum().item()) == (64 - 8) * 64
    assert not bool(item_dk["dz_valid"][:, :8, :].any())
    assert bool(item_dk["dz_valid"][:, 8:, :].all())
    assert float(item_dk["pol_tile_target"]) == 1.0 and bool(item_dk["pol_tile_valid"]) is True
    assert bool(item_dk["is_packed"].all()) and not bool(item_dk["is_air"].any())
    assert torch.allclose(item_dk["dz_target"][item_dk["dz_valid"]], torch.tensor(1.25), atol=1e-3)

    # Item 1 is k21_hole.npz: bit-exact PeelFirst normalization parity (<1e-6) + is_air!
    item_k21 = ds_tar[1]
    ct_t = torch.from_numpy(ct.astype(np.float32))
    obs_t = ct_t > 0.0
    inp_pf = inpaint_invalid_slab_gpu(ct_t.unsqueeze(0), obs_t.unsqueeze(0), iters=6)[0]
    mad_pf = fast_mad(inp_pf.unsqueeze(0), obs_t.unsqueeze(0), nb=2048, min_valid=500, zero_invalid=False)
    assert float((item_k21["x"] - mad_pf).abs().max().item()) < 1e-6
    assert bool(item_k21["is_air"][:, 6:, :].all()) and not bool(item_k21["is_packed"].any())

    # Verify bit-exact 0.0 commutativity of make_antithetic_paired_batch with pre-norm depth flip!
    ds_rev = AutoFocusV3Dataset([dk_shard], layers=21, tile_size=64, train=False, fixed_jitter=0.0, force_reverse=True)
    it_r = ds_rev[0]
    b_single = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item_dk.items()}
    b_pair = make_antithetic_paired_batch(b_single)
    assert float((b_pair["x"][1] - it_r["x"]).abs().max().item()) == 0.0
    assert torch.equal(b_pair["dz_target"][1], it_r["dz_target"])
    assert torch.equal(b_pair["pol_target_hw"][1], it_r["pol_target_hw"])
    assert float(b_pair["pol_tile_target"][1]) == float(it_r["pol_tile_target"])
    assert bool(b_pair["is_reversed"][1]) is True

    # Verify K=21 with non-zero jitter reflects smoothly (no NaN, no flat copy crash!)
    ds_jit = AutoFocusV3Dataset([k21_shard], layers=21, tile_size=64, train=False, fixed_jitter=2.5, force_reverse=False)
    item_j = ds_jit[0]
    assert torch.isfinite(item_j["x"]).all()
    assert torch.allclose(item_j["dz_target"][item_j["dz_valid"]], torch.tensor(-3.5), atol=1e-4)


def test_fail_closed_reserved_heldout_moat_and_init_ckpt_guards(tmp_path: Path) -> None:
    """Verify fail-closed blocks on GP reserved top-1/3, held-out/lockbox scrolls, 0800 moat, and banned init ckpt."""
    # 1. Held-out / stress / lockbox scroll blocked!
    for bad_scroll in ("PHerc1447", "PHerc1451", "PHerc0841", "PHerc0211", "PHerc0306B", "PHerc0846A", "PHerc1545"):
        d_bad = tmp_path / f"bad_{bad_scroll}"
        d_bad.mkdir()
        _write_dreamskid_shard(d_bad / "s0.npz", scroll=bad_scroll)
        with pytest.raises(ReservedRegionViolationError):
            train_autofocus3d_v3(
                TrainAutoFocusV3Config(train_dir=str(d_bad), out_dir=str(tmp_path / f"o_{bad_scroll}"), max_steps=1)
            )

    # 2. Eligible GP reserved top-1/3 blocked (PHerc0268 z_reserved=10066)!
    d_res = tmp_path / "bad_reserved"
    d_res.mkdir()
    _write_dreamskid_shard(
        d_res / "s_res.npz",
        scroll="PHerc0268",
        volume_id="20261223214137",
        bbox_zyx=(11000, 11256, 1000, 1256, 1000, 1256),
    )
    with pytest.raises(ReservedRegionViolationError):
        train_autofocus3d_v3(
            TrainAutoFocusV3Config(train_dir=str(d_res), out_dir=str(tmp_path / "o_res"), max_steps=1)
        )

    # 3. PHerc0800 held-out blank eval moat [11500, 14000) blocked!
    d_moat = tmp_path / "bad_0800_moat"
    d_moat.mkdir()
    _write_dreamskid_shard(
        d_moat / "s_moat.npz",
        scroll="PHerc0800",
        volume_id="20250521135224",
        bbox_zyx=(12032, 12288, 4608, 4864, 4608, 4864),
    )
    with pytest.raises(ReservedRegionViolationError, match="MOAT"):
        train_autofocus3d_v3(
            TrainAutoFocusV3Config(train_dir=str(d_moat), out_dir=str(tmp_path / "o_moat"), max_steps=1)
        )

    # 4. Forbidden init_focus_ckpt marker blocked!
    d_ok = tmp_path / "ok_shards"
    d_ok.mkdir()
    _write_dreamskid_shard(d_ok / "s0.npz", scroll="PHerc0139")
    _write_dreamskid_shard(d_ok / "s1.npz", scroll="PHerc0814")
    bad_ckpt = tmp_path / "reader_v5_focus.pt"
    bad_ckpt.write_bytes(b"stub")
    with pytest.raises(ValueError, match="Forbidden/non-compliant"):
        train_autofocus3d_v3(
            TrainAutoFocusV3Config(
                train_dir=str(d_ok),
                val_dir=str(d_ok),
                init_focus_ckpt=str(bad_ckpt),
                out_dir=str(tmp_path / "o_bad_ck"),
                max_steps=1,
            )
        )


    # 5. Held-out scroll passed to --val-dir is ALSO fail-closed blocked (never leak selection)!
    d_bad_val = tmp_path / "bad_val_1447"
    d_bad_val.mkdir()
    _write_dreamskid_shard(d_bad_val / "v0.npz", scroll="PHerc1447")
    with pytest.raises(ReservedRegionViolationError):
        train_autofocus3d_v3(
            TrainAutoFocusV3Config(
                train_dir=str(d_ok),
                val_dir=str(d_bad_val),
                out_dir=str(tmp_path / "o_bad_val"),
                max_steps=1,
            )
        )


def test_autofocus3d_v3_synthetic_convergence_ddp_grads_and_dropin_load(tmp_path: Path) -> None:
    """Prove all params receive finite grads (DDP-safe), synthetic convergence lowers MAE & pol error, and drop-in load works!"""
    # 1. Verify EVERY parameter in AutoFocus3D receives a finite non-None grad (DDP find_unused_parameters=False safe!)
    tr_dir = tmp_path / "train"
    va_dir = tmp_path / "val"
    tr_dir.mkdir()
    va_dir.mkdir()
    offsets = [-2.0, -1.0, 0.0, 1.0, 2.0, 2.5]
    for i, off in enumerate(offsets):
        _write_dreamskid_shard(
            tr_dir / f"tr_{i}.npz",
            scroll=("PHerc0139" if i % 2 == 0 else "PHerc0814"),
            k=29,
            h=64,
            w=64,
            face_offset=off,
            written_side=1,
            packing=(2.0 if i % 2 == 0 else 1.0),
            seed=100 + i,
        )
    for i, off in enumerate((-1.5, 0.0, 1.5)):
        _write_dreamskid_shard(
            va_dir / f"va_{i}.npz",
            scroll="PHerc0009B",
            volume_id="20261223152530",
            k=29,
            h=64,
            w=64,
            face_offset=off,
            written_side=1,
            packing=2.0,
            seed=200 + i,
        )

    # Check single-step grad coverage across every AutoFocus3D parameter
    ds_check = AutoFocusV3Dataset(sorted(tr_dir.glob("*.npz")), layers=21, tile_size=64, train=True, seed=7)
    b0 = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in ds_check[0].items()}
    af_tmp = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5)
    dz_p, r_log, p_map = af_tmp.offset_and_side(b0["x"])
    loss_tmp, _ = compute_af3_loss(dz_p, r_log, p_map, b0)
    loss_tmp.backward()
    for pname, param in af_tmp.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/non-finite grad on {pname}"

    # 2. Warm-start from an autofocus3d_v2-style checkpoint and verify real convergence!
    init_af = AutoFocus3D(in_ch=1, d_out=17, max_shift=5.5)
    init_ck = tmp_path / "autofocus3d_v2_stub.pt"
    torch.save({"focus_ema_state_dict": init_af.state_dict(), "max_shift": 5.5}, init_ck)

    out_dir = tmp_path / "run_af3"
    cfg = parse_args(
        [
            "--shard-tars", str(tr_dir),
            "--val-dir", str(va_dir),
            "--init-focus-ckpt", str(init_ck),
            "--out-dir", str(out_dir),
            "--tile-size", "64",
            "--batch-size", "6",
            "--num-workers", "0",
            "--max-steps", "55",
            "--warmup-steps", "4",
            "--lr", "1.5e-3",
            "--l2-sp-weight", "0.0",
            "--ema-decay", "0.70",
            "--w-pol-tile", "1.0",
            "--w-pol-spatial", "0.75",
            "--p-intensity-aug", "0.0",
            "--log-every", "15",
            "--val-every", "15",
            "--save-every", "55",
            "--amp-dtype", "fp32",
            "--seed", "42",
        ]
    )
    summary = train_autofocus3d_v3(cfg)
    assert summary["steps_completed"] == 55
    s0 = summary["step0_baseline"]
    best = summary["best_val"]

    # Prove convergence: depth MAE drops cleanly, slope is high, AND polarity learns recto vs verso!
    assert best["val_dz_mae_vx"] < s0["val_dz_mae_vx"] * 0.50, (
        f"Expected dz MAE to drop cleanly: step0={s0['val_dz_mae_vx']:.4f} -> best={best['val_dz_mae_vx']:.4f}"
    )
    assert best["val_dz_slope"] >= 0.70, f"Expected shift slope >= 0.70, got {best['val_dz_slope']}"
    assert best["val_pol_tile_acc"] >= 0.90, f"Expected polarity tile acc >= 0.90, got {best['val_pol_tile_acc']}"
    assert best["val_pol_spatial_acc"] >= 0.90, f"Expected polarity spatial acc >= 0.90, got {best['val_pol_spatial_acc']}"

    # 3. Verify row-level disclosure CSV exists and matches exact train shards
    disc_csv = Path(summary["training_disclosure_csv"])
    assert disc_csv.is_file()
    with disc_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(offsets)

    # 4. Verify 100% drop-in reload into AutoFocus3D (strict=True, exact roster_builder.py contract!)
    for ck_name in ("focus_best.pt", "best.pt", "latest.pt"):
        ck_path = out_dir / ck_name
        assert ck_path.is_file()
        loaded_af = load_focus_checkpoint_dropin(ck_path)
        loaded_af.eval()
        # Verify exact roster_builder.py loading path too
        fck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        sd_f = fck.get("focus_ema_state_dict") or fck.get("ema_focus_state_dict") or fck.get("focus_state_dict") or fck
        rb_af = AutoFocus3D(in_ch=1, d_out=17, max_shift=float(fck.get("max_shift", 5.5)))
        rb_af.load_state_dict(sd_f, strict=True)
        with torch.inference_mode():
            x_test = torch.randn(1, 1, 21, 64, 64)
            dz1, pol1, _ = loaded_af.offset_and_side(x_test)
            dz2, pol2, _ = rb_af.offset_and_side(x_test)
        assert dz1.shape == (1, 1, 64, 64) and pol1.shape == (1,)
        assert torch.equal(dz1, dz2) and torch.equal(pol1, pol2)


def test_reserved_guard_shard_level_gt0_fail_closed(tmp_path: Path) -> None:
    """P0 regression test: `assert_shard_npz_allowed` MUST enforce level>0 scaled level-0 Z cutoffs fail-closed."""
    # PHerc0125 orig (20250821151825) has z_reserved_start = 13893!
    # At level=1 (2x), z=[6818, 6947) -> level-0 [13636, 13894) overlaps 13893 -> MUST BE REJECTED!
    # At level=1 (2x), z=[6818, 6946) -> level-0 [13636, 13892) strictly below 13893 -> ALLOWED!
    def _save_lvl_shard(path: Path, z0: int, z1: int, *, level: object = None, meta_json: str | None = None) -> None:
        payload: dict[str, object] = {
            "ct_nat": np.full((21, 16, 16), 100, dtype=np.uint8),
            "scroll": np.asarray("PHerc0125"),
            "volume_id": np.asarray("20250821151825"),
            "bbox_zyx": np.asarray([z0, z1, 1000, 1256, 1000, 1256], dtype=np.int32),
        }
        if level is not None:
            payload["level"] = np.asarray(level)
        if meta_json is not None:
            payload["meta_json"] = np.asarray(meta_json)
        np.savez(path, **payload)

    # 1. Top-level `level=1` violating reserved Z -> BLOCKED!
    p_bad_top = tmp_path / "lvl1_bad_top.npz"
    _save_lvl_shard(p_bad_top, 6818, 6947, level=np.int32(1))
    with pytest.raises(ReservedRegionViolationError, match="level=1"):
        assert_shard_npz_allowed(p_bad_top)

    # 2. `meta_json["level"] = 1` violating reserved Z -> BLOCKED!
    p_bad_meta = tmp_path / "lvl1_bad_meta.npz"
    _save_lvl_shard(p_bad_meta, 6818, 6947, meta_json='{"level": 1}')
    with pytest.raises(ReservedRegionViolationError, match="level=1"):
        assert_shard_npz_allowed(p_bad_meta)

    # 3. Safe `level=1` (`z1_level0 = 13892 < 13893`) -> ALLOWED!
    p_ok = tmp_path / "lvl1_ok.npz"
    _save_lvl_shard(p_ok, 6818, 6946, level=np.int32(1), meta_json='{"level": 1}')
    res_ok = assert_shard_npz_allowed(p_ok)
    assert res_ok["checked"] == 1

    # 4. Fail-closed on negative, non-integer, boolean, malformed JSON, and conflicting top-level vs meta_json levels!
    for tag, kw in (
        ("neg", {"level": np.int32(-1)}),
        ("float", {"level": np.float32(1.5)}),
        ("bool", {"level": np.bool_(True)}),
        ("bad_str", {"level": "one"}),
        ("bad_json", {"meta_json": "{not-valid-json"}),
        ("conflict", {"level": np.int32(0), "meta_json": '{"level": 1}'}),
    ):
        p_inv = tmp_path / f"lvl_inv_{tag}.npz"
        _save_lvl_shard(p_inv, 1000, 1256, **kw)
        with pytest.raises(ReservedRegionViolationError):
            assert_shard_npz_allowed(p_inv)
