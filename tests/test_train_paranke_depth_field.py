"""Unit tests for Wave-20 ParankeDepthField trainer (loss math, sign parity, holdout split, end-to-end 2-step run)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
save_file = pytest.importorskip("safetensors.torch").save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_paranke_depth_field_lpai as tdf
from vesuvius3d.readers.nestor_crossarch import load_any_compliant_backbone
from vesuvius3d.readers.paranke_resunet3d import ParankeResUNet3D
from vesuvius3d.reserved_guard import ReservedRegionViolationError, load_eligible_scrolls
from vesuvius3d.train.dataset import CLASS_AIR_CRACK, CLASS_IGNORE, CLASS_INK, CLASS_SHEET_BG


def test_equivariance_sign_identity_fwd_and_rev() -> None:
    delta = torch.tensor([2.5, -1.75, 3.0, -2.0])
    is_rev = torch.tensor([False, False, True, True])
    exp = tdf.expected_equivariance_dz_delta(delta, is_rev)
    assert torch.allclose(exp, torch.tensor([-2.5, +1.75, +3.0, -2.0]))


def test_deterministic_holdout_split_disjoint() -> None:
    paths = [Path(f"shard_{i:03d}.npz") for i in range(40)]
    tr, va = tdf.deterministic_holdout_split(paths, val_frac=0.15)
    assert len(tr) > 0 and len(va) > 0
    assert set(tr).isdisjoint(set(va))
    assert len(tr) + len(va) == len(paths)


def test_depth_field_3d_ink_loss_separates_recto_from_off_recto_and_ignores_v3p1_depth() -> None:
    b, h, w = 2, 16, 16
    ink_3d = torch.zeros(b, 1, 16, h, w, requires_grad=True)
    attn_3d = torch.zeros(b, 1, 16, h, w, requires_grad=True)
    dz = torch.zeros(b, 1, h, w, requires_grad=True)
    pol = torch.zeros(b, 1, h, w, requires_grad=True)
    ink_2d = torch.zeros(b, 1, h, w, requires_grad=True)
    out = {
        "ink_logit_2d": ink_2d,
        "ink_logits_3d": ink_3d,
        "recto_attn_logits_3d": attn_3d,
        "dz_recto": dz,
        "pol_logit": pol,
    }
    y_ink = torch.zeros(b, h, w)
    y_ink[0, 4:10, 4:10] = 1.0  # sample 0: Dreamskid with face_offset=+2.0
    y_ink[1, 4:10, 4:10] = 1.0  # sample 1: standard shard with has_face_offset=False
    valid_2d = torch.ones(b, h, w, dtype=torch.bool)
    has_fo = torch.tensor([True, False])
    dz_target = torch.full((b, h, w), 2.0)
    dz_valid = torch.tensor([True, False]).view(b, 1, 1).expand(b, h, w)
    is_packed = torch.tensor([True, False]).view(b, 1, 1).expand(b, h, w)
    pol_target = torch.ones(b, h, w)
    pol_valid = torch.ones(b, h, w, dtype=torch.bool)
    is_blank = torch.tensor([False, False])
    is_rev = torch.tensor([False, False])

    losses = tdf.compute_depth_field_losses(
        out,
        y_ink=y_ink,
        valid_2d=valid_2d,
        has_face_offset=has_fo,
        dz_target=dz_target,
        dz_valid=dz_valid,
        is_packed=is_packed,
        pol_target=pol_target,
        pol_valid=pol_valid,
        is_blank=is_blank,
        is_reversed=is_rev,
    )
    losses["total"].backward()

    # Sample 0 ink pixel: z_coords_16 index 9 (+1.5) & 10 (+2.5) are within <=1.0 of +2.0 -> POSITIVE grad pushes UP (dL/dlogit < 0)!
    assert float(ink_3d.grad[0, 0, 9, 6, 6]) < 0.0
    assert float(ink_3d.grad[0, 0, 10, 6, 6]) < 0.0
    # Index 2 (-5.5, dist=7.5 >= 3.0) is off-recto -> NEGATIVE target_lo=0.225 -> pushes DOWN (dL/dlogit > 0)!
    assert float(ink_3d.grad[0, 0, 2, 6, 6]) > 0.0
    # Index 8 (+0.5, dist=1.5 in transition band (1.0, 3.0)) -> strictly masked (grad == 0)!
    assert float(ink_3d.grad[0, 0, 8, 6, 6]) == pytest.approx(0.0, abs=1e-7)
    # Sample 1 (has_face_offset=False): ZERO absolute depth gradient on attn_3d[1] AND ZERO L_ink3d bg-bomb grad on ink_3d[1]!
    assert float(attn_3d.grad[1].abs().max()) == pytest.approx(0.0, abs=1e-7)
    assert float(ink_3d.grad[1].abs().max()) == pytest.approx(0.0, abs=1e-7)
    assert float(attn_3d.grad[0].abs().max()) > 0.0


def _write_synth_shard(
    path: Path,
    *,
    scroll: str,
    with_fo: bool,
    is_blank: bool = False,
    seed: int = 0,
    bbox_zyx: list[int] | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    ct = rng.integers(70, 160, size=(25, 32, 32), dtype=np.uint8)
    # Canonical 4-class Vesuvius taxonomy: 0=IGNORE, 1=INK, 2=SHEET_BG, 3=AIR_CRACK
    ink = np.full((32, 32), CLASS_SHEET_BG, dtype=np.uint8)
    ink[:2, :] = CLASS_IGNORE
    ink[26:28, :] = CLASS_AIR_CRACK
    if not is_blank:
        ink[8:20, 8:20] = CLASS_INK
    bb = bbox_zyx if bbox_zyx is not None else [1000, 1256, 1000, 1256, 1000, 1256]
    payload = dict(
        ct_nat=ct,
        ink_mask=ink,
        scroll=np.asarray(scroll),
        volume_id=np.asarray("20261223214137" if scroll == "PHerc0268" else "20261223"),
        shard_id=np.asarray(path.stem),
        bbox_zyx=np.asarray(bb, dtype=np.int64),
        level=np.asarray(0, dtype=np.int32),
        is_blank=np.asarray(is_blank, dtype=np.bool_),
        label_source=np.asarray("legal_blank" if is_blank else ("dreamskid" if with_fo else "vctomo")),
    )
    if with_fo:
        payload["face_offset"] = np.full((32, 32), 1.5, dtype=np.float32)
        payload["written_side"] = np.asarray(1, dtype=np.int8)
        payload["packing"] = np.full((32, 32), 2.0, dtype=np.float32)
    np.savez(path, **payload)


def test_depth_field_dataset_four_class_ink_taxonomy(tmp_path: Path) -> None:
    p_ink = tmp_path / "ink_4cls.npz"
    _write_synth_shard(p_ink, scroll="PHerc0139", with_fo=True, is_blank=False, seed=11)
    ds = tdf.DepthFieldSlabDataset([p_ink], tile_size=32, train=False, include_equiv_view=False)
    item = ds[0]
    y = item["y_ink"]
    v2 = item["valid_2d"]
    vd2 = item["valid_depth_2d"]
    # CLASS_IGNORE (rows 0:2) -> valid_2d=False, valid_depth_2d=True
    assert not bool(v2[:2, :].any())
    assert bool(vd2[:2, :].all())
    # CLASS_INK (8:20, 8:20) -> y_ink=1.0, valid_2d=True
    assert bool((y[8:20, 8:20] == 1.0).all())
    assert bool(v2[8:20, 8:20].all())
    # CLASS_SHEET_BG (rows 2:8) & CLASS_AIR_CRACK (rows 26:28) -> y_ink=0.0, valid_2d=True!
    assert bool((y[2:8, :] == 0.0).all()) and bool(v2[2:8, :].all())
    assert bool((y[26:28, :] == 0.0).all()) and bool(v2[26:28, :].all())


def test_reserved_margin_z_256_fails_closed(tmp_path: Path) -> None:
    elig_cfg = load_eligible_scrolls()
    z_res = int(elig_cfg["scrolls"]["PHerc0268"]["z_reserved_start"])
    # Within 256 vx margin of z_reserved_start -> MUST FAIL CLOSED!
    p_bad = tmp_path / "near_reserved.npz"
    _write_synth_shard(
        p_bad,
        scroll="PHerc0268",
        with_fo=False,
        is_blank=True,
        bbox_zyx=[z_res - 356, z_res - 100, 1000, 1256, 1000, 1256],
    )
    with pytest.raises(ReservedRegionViolationError):
        tdf.guard_and_disclose_shard_with_margin(p_bad, elig_cfg, margin_z=256)

    # Strictly >= 256 vx below per-volume z_reserved_start (9810 for 20261223214137) -> MUST PASS and log margin_z=256!
    p_ok = tmp_path / "safe_below_reserved.npz"
    _write_synth_shard(
        p_ok,
        scroll="PHerc0268",
        with_fo=False,
        is_blank=True,
        bbox_zyx=[z_res - 700, z_res - 400, 1000, 1256, 1000, 1256],
    )
    # Weakening margin_z below 256 MUST fail closed (P0 firewall invariant)!
    with pytest.raises(ValueError, match="margin_z must be >= 256"):
        tdf.guard_and_disclose_shard_with_margin(p_ok, elig_cfg, margin_z=0)
    with pytest.raises(ValueError, match="margin_z must be >= 256"):
        tdf.guard_and_disclose_shard_with_margin(p_ok, elig_cfg, margin_z=255)

    rows = tdf.guard_and_disclose_shard_with_margin(p_ok, elig_cfg, margin_z=256)
    assert len(rows) == 1
    assert rows[0]["margin_z"] == 256
    assert rows[0]["margin_below_reserved_vx"] == 400


def test_pol_loss_inverse_prior_balanced_and_pool_sampler_ratios() -> None:
    # 3 forward tiles (pol=1) + 1 reversed tile (pol=0) with p_reverse_polarity=0.25 -> exact 50/50 gradient balance!
    b, h, w = 4, 8, 8
    pol = torch.zeros(b, 1, h, w, requires_grad=True)
    out = {
        "ink_logit_2d": torch.zeros(b, 1, h, w, requires_grad=True),
        "ink_logits_3d": torch.zeros(b, 1, 16, h, w, requires_grad=True),
        "recto_attn_logits_3d": torch.zeros(b, 1, 16, h, w, requires_grad=True),
        "dz_recto": torch.zeros(b, 1, h, w, requires_grad=True),
        "pol_logit": pol,
    }
    pol_t = torch.cat([torch.ones(3, h, w), torch.zeros(1, h, w)], dim=0)
    losses = tdf.compute_depth_field_losses(
        out,
        y_ink=torch.zeros(b, h, w),
        valid_2d=torch.ones(b, h, w, dtype=torch.bool),
        has_face_offset=torch.zeros(b, dtype=torch.bool),
        dz_target=torch.zeros(b, h, w),
        dz_valid=torch.zeros(b, h, w, dtype=torch.bool),
        is_packed=torch.zeros(b, h, w, dtype=torch.bool),
        pol_target=pol_t,
        pol_valid=torch.ones(b, h, w, dtype=torch.bool),
        is_blank=torch.zeros(b, dtype=torch.bool),
        is_reversed=torch.tensor([False, False, False, True]),
        p_reverse_polarity=0.25,
    )
    losses["pol"].backward()
    # At logit=0, net gradient sum across 3 pos + 1 neg MUST equal 0.0 (zero constant-bias drift!)
    assert float(pol.grad.sum().item()) == pytest.approx(0.0, abs=1e-6)

    # DistributedPoolBalancedSampler hits target (35% dreamskid, 10% blank, 55% extra) regardless of pool sizes!
    tags = ["dreamskid"] * 20 + ["blank"] * 10 + ["extra"] * 200
    scrolls = ["PHerc0139"] * 20 + ["PHerc0268"] * 10 + (["PHerc0814"] * 100 + ["PHerc0125"] * 100)
    samp = tdf.DistributedPoolBalancedSampler(
        tags, scrolls, num_samples=4000, dreamskid_frac=0.35, blank_frac=0.10, rank=0, world_size=1, seed=9
    )
    draws = list(samp)
    dk_r = sum(tags[i] == "dreamskid" for i in draws) / len(draws)
    blk_r = sum(tags[i] == "blank" for i in draws) / len(draws)
    assert 0.31 <= dk_r <= 0.39, f"Unexpected dreamskid ratio: {dk_r}"
    assert 0.07 <= blk_r <= 0.13, f"Unexpected blank ratio: {blk_r}"


def test_depth_equiv_zero_on_blank_and_ddp_zero_tie_all_heads() -> None:
    b, h, w = 2, 16, 16
    out = {
        "ink_logit_2d": torch.zeros(b, 1, h, w, requires_grad=True),
        "ink_logits_3d": torch.zeros(b, 1, 16, h, w, requires_grad=True),
        "recto_attn_logits_3d": torch.zeros(b, 1, 16, h, w, requires_grad=True),
        "dz_recto": torch.zeros(b, 1, h, w, requires_grad=True),
        "pol_logit": torch.zeros(b, 1, h, w, requires_grad=True),
    }
    out_eq = {
        "ink_logit_2d": torch.zeros(1, 1, h, w, requires_grad=True),
        "ink_logits_3d": torch.zeros(1, 1, 16, h, w, requires_grad=True),
        "recto_attn_logits_3d": torch.zeros(1, 1, 16, h, w, requires_grad=True),
        "dz_recto": torch.full((1, 1, h, w), 2.5, requires_grad=True),
        "pol_logit": torch.zeros(1, 1, h, w, requires_grad=True),
    }
    losses = tdf.compute_depth_field_losses(
        out,
        y_ink=torch.zeros(b, h, w),
        valid_2d=torch.ones(b, h, w, dtype=torch.bool),
        has_face_offset=torch.tensor([False, False]),
        dz_target=torch.zeros(b, h, w),
        dz_valid=torch.zeros(b, h, w, dtype=torch.bool),
        is_packed=torch.zeros(b, h, w, dtype=torch.bool),
        pol_target=torch.zeros(b, h, w),
        pol_valid=torch.zeros(b, h, w, dtype=torch.bool),
        is_blank=torch.tensor([True, True]),
        is_reversed=torch.tensor([False, False]),
        out_eq=out_eq,
        eq_indices=torch.tensor([0]),
        delta_eq=torch.tensor([2.0, -2.0]),
    )
    assert float(losses["depth_equiv"].item()) == pytest.approx(0.0, abs=1e-7)
    assert float(losses["depth_abs"].item()) == pytest.approx(0.0, abs=1e-7)
    assert float(losses["pol"].item()) == pytest.approx(0.0, abs=1e-7)
    losses["total"].backward()
    for nm, t in list(out.items()) + [(f"eq_{k}", v) for k, v in out_eq.items()]:
        assert t.grad is not None, f"Missing grad on {nm} would hang DDP reducer!"


def test_train_paranke_depth_field_2step_smoke_and_reload(tmp_path: Path) -> None:
    # Build tiny Paranke 2-ch init ckpt & synthetic legal shards (0 GP scrolls)
    torch.manual_seed(0)
    widths = (8, 16, 32, 64, 96)
    init_m = ParankeResUNet3D(deeper=False, widths=widths, in_ch=2, depth_field=False)
    init_ckpt = tmp_path / "init_paranke_2ch.safetensors"
    save_file(
        {k: v.contiguous() for k, v in init_m.state_dict().items()},
        str(init_ckpt),
        metadata={"arch": "paranke_resunet3d", "in_ch": "2", "input_norm": "dual_mad_raw200", "input_depth": "16"},
    )

    dk_dir = tmp_path / "dk"
    ex_dir = tmp_path / "extra"
    blk_dir = tmp_path / "blank"
    val_dir = tmp_path / "val1447"
    for d in (dk_dir, ex_dir, blk_dir, val_dir):
        d.mkdir()
    for i in range(6):
        _write_synth_shard(dk_dir / f"dk_{i:02d}.npz", scroll="PHerc0139", with_fo=True, seed=i)
    for i in range(2):
        _write_synth_shard(ex_dir / f"ex_{i:02d}.npz", scroll="PHerc0814", with_fo=False, seed=100 + i)
    for i in range(4):
        _write_synth_shard(blk_dir / f"blk_{i:02d}.npz", scroll="PHerc0268", with_fo=False, is_blank=True, seed=200 + i)
    for i in range(2):
        _write_synth_shard(val_dir / f"v1447_{i:02d}.npz", scroll="PHerc1447", with_fo=False, seed=300 + i)

    out_dir = tmp_path / "run_out"
    cfg = tdf.TrainDepthFieldConfig(
        init_ckpt=str(init_ckpt),
        dreamskid_tar=str(dk_dir),
        extra_shard_tars=[str(ex_dir)],
        exclude_shard_patterns=[],
        blank_tar=str(blk_dir),
        val_1447_tar=str(val_dir),
        out_dir=str(out_dir),
        margin_z=256,
        dreamskid_val_frac=0.25,
        blank_val_frac=0.25,
        tile_size=32,
        batch_size=2,
        equiv_k=1,
        max_steps=2,
        warmup_steps=1,
        val_every=2,
        log_every=1,
        max_blank_p99=0.95,
        grad_checkpoint=False,
        num_workers=0,
        amp_dtype="fp32",
        seed=7,
    )
    res = tdf.train_paranke_depth_field(cfg)
    assert (out_dir / "best_depthfield.safetensors").is_file()
    assert (out_dir / "training_disclosure_run.csv").is_file()
    assert (out_dir / "step0_baseline.json").is_file()
    disc = json.loads((out_dir / "train_shards_disclosure.json").read_text())
    assert disc["margin_z"] == 256
    assert disc["n_blank_train"] >= 1 and disc["n_blank_val_holdout"] >= 1
    assert "val_dz_slope" in res["best_val"]
    assert "val_dz_mae_packed_vx" in res["best_val"]
    assert "val_f32_auc_1447_d0" in res["best_val"]

    reloaded, meta = load_any_compliant_backbone(out_dir / "best_depthfield.safetensors", device="cpu", strict=True)
    assert meta["arch"] == "paranke_resunet3d_depthfield"
    assert meta["depth_field"] is True
    assert meta["in_ch"] == 2
    assert meta["slice_mode"] == "interp_minus05"
