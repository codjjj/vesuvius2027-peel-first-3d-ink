"""Unit tests for `build_v4_vincentl065_shards.py` AND `SlabShardDataset(p_crack_aug=...)`."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v4_vincentl065_shards import (
    BLOCKED_SCROLLS,
    build_vincentl065_corpus,
    canonicalize_vincent_scroll,
    center_and_orient_layers,
    check_entry_quality,
    map_style_a_to_ink_mask,
    map_style_c_to_centerline,
)
from vesuvius3d.reserved_guard import ReservedRegionViolationError, assert_shard_npz_allowed
from vesuvius3d.train.dataset import (
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ShardDatasetSpec,
    SlabShardDataset,
    load_shard,
    save_shard_npz,
)


def _write_uncompressed_zarr_v2(zarr_dir: Path, arr: np.ndarray, *, surf_idx: int = 11) -> None:
    zarr_dir.mkdir(parents=True, exist_ok=True)
    L, H, W = arr.shape
    (zarr_dir / ".zarray").write_text(
        json.dumps(
            {
                "shape": [L, H, W],
                "chunks": [L, H, W],
                "dtype": "|u1",
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": ".",
                "compressor": None,
                "zarr_format": 2,
            }
        ),
        encoding="utf-8",
    )
    (zarr_dir / ".zattrs").write_text(
        json.dumps({"surface_layer_in_this_array": surf_idx, "source_layers": 28, "um_per_px": 9.362}),
        encoding="utf-8",
    )
    (zarr_dir / "0.0.0").write_bytes(np.ascontiguousarray(arr, dtype=np.uint8).tobytes())


def _make_fake_vincent_entry(
    root: Path,
    raw_scroll: str,
    segment: str,
    entry: str,
    *,
    hw: tuple[int, int] = (512, 512),
    surf_idx: int = 11,
) -> Path:
    H, W = hw
    edir = root / raw_scroll / segment / entry
    (edir / "labels").mkdir(parents=True, exist_ok=True)
    # Distinct layer values so orientation & centering are 100% verifiable!
    layers = np.zeros((21, H, W), dtype=np.uint8)
    for k in range(21):
        layers[k] = np.uint8(20 + 10 * k)  # layer 11 -> 130, layer 0 -> 20, layer 20 -> 220
    _write_uncompressed_zarr_v2(edir / "layers.zarr", layers, surf_idx=surf_idx)

    # style_A: 0=bg, 1=ink, 2=ignore, 255=outside
    sa = np.zeros((H, W), dtype=np.uint8)
    sa[64:224, 64:224] = 1
    sa[224:256, 64:224] = 2
    sa[:16, :] = 255
    Image.fromarray(sa).save(edir / "labels" / "style_A.png")

    sc = np.full((H, W), 2, dtype=np.uint8)
    sc[100:180, 100:180] = 1
    Image.fromarray(sc).save(edir / "labels" / "style_C.png")
    return edir


def test_scroll_canonicalization_and_fail_closed_blocking() -> None:
    assert canonicalize_vincent_scroll("PHercParis4_Scroll1") == "PHercParis4"
    assert canonicalize_vincent_scroll("PHerc0172_Scroll5") == "PHerc0172"
    assert canonicalize_vincent_scroll("Fragments", segment="PHerc1667Cr1Fr3", entry="Frag5") == "Frag5"
    assert canonicalize_vincent_scroll("PHerc0139") == "PHerc0139"

    # Every GP2027 scroll and every held-out/lockbox scroll MUST fail closed!
    for bad in ("PHerc1447", "PHerc0841", "PHerc0211", "PHerc0306B", "PHerc0846A", "PHerc0846B", "PHerc0125", "PHerc0800"):
        with pytest.raises(ReservedRegionViolationError):
            canonicalize_vincent_scroll(bad)

    # Unrecognized scroll name MUST fail closed!
    with pytest.raises(ReservedRegionViolationError):
        canonicalize_vincent_scroll("PHerc9999_mystery")


def test_style_a_and_c_mapping_and_unknown_code_rejection() -> None:
    sa = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    mk = map_style_a_to_ink_mask(sa)
    assert mk.tolist() == [[CLASS_SHEET_BG, CLASS_INK], [CLASS_IGNORE, CLASS_IGNORE]]

    sc = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    cl = map_style_c_to_centerline(sc, (2, 2))
    assert cl is not None and cl.tolist() == [[0, 1], [0, 0]]

    # Unknown code (e.g. 3 or 128) must fail closed!
    with pytest.raises(ValueError):
        map_style_a_to_ink_mask(np.array([[0, 3]], dtype=np.uint8))


def test_quality_filter_rules() -> None:
    ok, _ = check_entry_quality(
        {
            "blocking_signs": "",
            "source_type": "human, Grand Prize 2023 (verified)",
            "quality": "5",
            "readerV3_contrast": "0.21",
            "readerV3_reversed_contrast": "0.01",
        }
    )
    assert ok

    bad_blk, r_blk = check_entry_quality({"blocking_signs": "A_mostly_1um", "source_type": "human", "quality": "5"})
    assert (not bad_blk) and "blocking_signs" in r_blk

    bad_con, r_con = check_entry_quality(
        {
            "blocking_signs": "",
            "source_type": "human",
            "quality": "5",
            "readerV3_contrast": "0.02",
            "readerV3_reversed_contrast": "0.15",
        }
    )
    assert (not bad_con) and "contrast_le_reversed" in r_con

    bad_mdl, r_mdl = check_entry_quality(
        {"blocking_signs": "", "source_type": "model, 2.4 µm map", "quality": "3"}
    )
    assert (not bad_mdl) and "disallowed_source_type" in r_mdl

    bad_neg_con, r_neg = check_entry_quality(
        {
            "blocking_signs": "",
            "source_type": "human, re-traced on this 9 µm scan",
            "quality": "5",
            "readerV3_contrast": "-0.0007",
            "readerV3_reversed_contrast": "-0.0534",
        }
    )
    assert (not bad_neg_con) and "contrast_lt_" in r_neg


def test_center_and_orient_layers_normal_and_reversed() -> None:
    arr = np.arange(21, dtype=np.uint8)[:, None, None] * np.ones((1, 4, 4), dtype=np.uint8)
    # Normal: surf_idx=11 sits at center index 12; increasing index = verso->recto
    out_fwd = center_and_orient_layers(arr, surface_layer_idx=11, is_reversed=False, out_layers=25)
    assert out_fwd.shape == (25, 4, 4)
    assert int(out_fwd[12, 0, 0]) == 11
    assert int(out_fwd[13, 0, 0]) == 12
    assert int(out_fwd[11, 0, 0]) == 10
    # Edge replication at boundaries
    assert int(out_fwd[0, 0, 0]) == 0 and int(out_fwd[1, 0, 0]) == 0
    assert int(out_fwd[24, 0, 0]) == 20 and int(out_fwd[21, 0, 0]) == 20

    # Reversed: arr[::-1] puts orig 11 at index 9; centered at index 12 with order inverted!
    out_rev = center_and_orient_layers(arr, surface_layer_idx=11, is_reversed=True, out_layers=25)
    assert out_rev.shape == (25, 4, 4)
    assert int(out_rev[12, 0, 0]) == 11
    assert int(out_rev[13, 0, 0]) == 10  # inverted direction!
    assert int(out_rev[11, 0, 0]) == 12


def test_end_to_end_tar_build_and_slab_dataset_k25_compat(tmp_path: Path) -> None:
    vdir = tmp_path / "vincent"
    stage = tmp_path / "stage"
    (vdir / "tars").mkdir(parents=True)

    # 1. Valid normal entry (PHerc0139) + 2. Valid reversed entry (PHercParis4_Scroll1) + 3. Blocked scroll (PHerc0211)
    _make_fake_vincent_entry(stage, "PHerc0139", "w029", "e_ok", hw=(512, 512), surf_idx=11)
    _make_fake_vincent_entry(stage, "PHercParis4_Scroll1", "gp_seg", "e_rev", hw=(512, 512), surf_idx=11)
    _make_fake_vincent_entry(stage, "PHerc0211", "seg0", "e_blocked", hw=(512, 512), surf_idx=11)
    _make_fake_vincent_entry(stage, "PHerc0139", "w029", "e_bad_sign", hw=(512, 512), surf_idx=11)

    with tarfile.open(vdir / "tars" / "test_bundle.tar", "w") as tf:
        for p in stage.iterdir():
            tf.add(p, arcname=p.name)

    with (vdir / "reliability.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["scroll", "segment", "entry", "quality", "source_type", "blocking_signs", "readerV3_contrast", "readerV3_reversed_contrast"],
        )
        w.writeheader()
        w.writerow({"scroll": "PHerc0139", "segment": "w029", "entry": "e_ok", "quality": "5", "source_type": "human", "blocking_signs": "", "readerV3_contrast": "0.3", "readerV3_reversed_contrast": "0.0"})
        w.writerow({"scroll": "PHercParis4_Scroll1", "segment": "gp_seg", "entry": "e_rev", "quality": "5", "source_type": "human", "blocking_signs": "", "readerV3_contrast": "0.2", "readerV3_reversed_contrast": "0.0"})
        w.writerow({"scroll": "PHerc0211", "segment": "seg0", "entry": "e_blocked", "quality": "5", "source_type": "human", "blocking_signs": "", "readerV3_contrast": "0.3", "readerV3_reversed_contrast": "0.0"})
        w.writerow({"scroll": "PHerc0139", "segment": "w029", "entry": "e_bad_sign", "quality": "5", "source_type": "human", "blocking_signs": "bad", "readerV3_contrast": "0.3", "readerV3_reversed_contrast": "0.0"})

    with (vdir / "reversed_layer_order.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scroll", "segment", "entry"])
        w.writeheader()
        w.writerow({"scroll": "PHercParis4_Scroll1", "segment": "gp_seg", "entry": "e_rev"})

    out_dir = tmp_path / "out_shards"
    man = build_vincentl065_corpus(vincent_dir=vdir, out_dir=out_dir, tile_size=512, tile_stride=512)
    assert man["total_shards"] == 2
    assert man["scroll_shard_counts"] == {"PHerc0139": 1, "PHercParis4": 1}
    assert man["entries_reversed_flipped"] == 1
    assert man["skip_reasons"]["blocked_scroll"] == 1
    assert man["skip_reasons"]["blocking_signs:bad"] == 1

    # Verify both shards load cleanly in SlabShardDataset at tile_size=384 AND max_d_off_jitter=3.5!
    shard_paths = [Path(r["path"]) for r in man["shards"]]
    for sp in shard_paths:
        assert_shard_npz_allowed(sp, heldout_scrolls=BLOCKED_SCROLLS)
        spec = load_shard(sp)
        assert spec.ct_nat.shape == (25, 512, 512)
        assert spec.centerline is not None and spec.centerline.shape == (512, 512)
        assert int(spec.ct_nat[12, 100, 100]) == 130  # exact surface_layer_in_this_array=11!
        if spec.scroll == "PHercParis4":
            assert int(spec.ct_nat[13, 100, 100]) == 120  # reversed!
        else:
            assert int(spec.ct_nat[13, 100, 100]) == 140  # forward!

    ds = SlabShardDataset(
        shard_paths,
        in_ch=1,
        layers=21,
        tile_size=384,
        train=True,
        max_d_off_jitter=3.5,
        p_crack_aug=0.0,
        min_valid=64,
        seed=7,
    )
    item = ds[0]
    assert item["x"].shape == (1, 21, 384, 384)
    assert abs(float(item["d_off"].item())) <= 2.0 + 1e-5
    assert torch.isfinite(item["x"]).all()


def test_slab_dataset_p_crack_aug_zero_parity_and_full_aug_invariants(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    ct = rng.integers(60, 210, size=(25, 128, 128), dtype=np.uint8)
    ct[:, :8, :] = 0  # invalid air border must stay strictly zero!
    mk = np.full((128, 128), CLASS_SHEET_BG, dtype=np.uint8)
    mk[24:104, 24:104] = CLASS_INK
    sp = save_shard_npz(tmp_path / "crack_test.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll="PHerc0139"))

    # 1. Exact bit-for-bit reproducibility with p_crack_aug=0.0 (default)
    ds_def = SlabShardDataset([sp], tile_size=128, train=True, max_d_off_jitter=2.0, p_intensity_aug=0.5, seed=99)
    ds_zero = SlabShardDataset(
        [sp], tile_size=128, train=True, max_d_off_jitter=2.0, p_intensity_aug=0.5, p_crack_aug=0.0, seed=99
    )
    a, b = ds_def[0], ds_zero[0]
    assert torch.equal(a["x"], b["x"])
    assert torch.equal(a["y_ink"], b["y_ink"])
    assert torch.equal(a["valid_mask"], b["valid_mask"])
    assert float(a["d_off"].item()) == float(b["d_off"].item())

    # 2. p_crack_aug=1.0: finite, exact shapes/dtypes, preserves zero invalid border, modifies CT realistically
    ds_cr = SlabShardDataset(
        [sp],
        tile_size=128,
        train=True,
        max_d_off_jitter=2.0,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_intensity_aug=0.0,
        p_crack_aug=1.0,
        return_equiv_view=True,
        min_valid=64,
        seed=42,
    )
    ds_clean = SlabShardDataset(
        [sp],
        tile_size=128,
        train=True,
        max_d_off_jitter=2.0,
        p_rot180=0.0,
        p_reverse_polarity=0.0,
        p_intensity_aug=0.0,
        p_crack_aug=0.0,
        return_equiv_view=True,
        min_valid=64,
        seed=42,
    )
    item_cr = ds_cr[0]
    item_cl = ds_clean[0]
    assert item_cr["x"].shape == (1, 21, 128, 128) and item_cr["x"].dtype == torch.float32
    assert item_cr["x_equiv"].shape == (1, 21, 128, 128) and torch.isfinite(item_cr["x_equiv"]).all()
    assert item_cr["y_ink"].shape == (1, 128, 128) and item_cr["valid_mask"].dtype == torch.bool
    assert torch.isfinite(item_cr["x"]).all()
    # Invalid border (:8) MUST stay strictly zero!
    assert float(item_cr["x"][:, :, :8, :].abs().max().item()) == 0.0
    # Crack cleft must measurably alter valid CT relative to clean baseline
    assert float((item_cr["x"] - item_cl["x"]).abs().max().item()) > 0.15
    # Majority of ink label must stay intact (no bulk wipeout, no mirror flip!)
    overlap = float((item_cr["y_ink"] * item_cl["y_ink"]).sum().item()) / max(float(item_cl["y_ink"].sum().item()), 1.0)
    assert overlap > 0.85

    # 3. Verify K=21 with max_d_off_jitter=3.5 STILL fails closed!
    ct21 = rng.integers(60, 210, size=(21, 128, 128), dtype=np.uint8)
    sp21 = save_shard_npz(tmp_path / "short21.npz", ShardDatasetSpec(ct_nat=ct21, ink_mask=mk, d_off=0.0, scroll="PHerc0139"))
    ds21 = SlabShardDataset([sp21], tile_size=128, train=True, max_d_off_jitter=3.5, seed=0)
    with pytest.raises(ValueError, match="has K=21 layers"):
        _ = ds21[0]


def test_zero_extraction_tar_shard_ref_parity_and_firewall(tmp_path: Path) -> None:
    """Verify TarShardRef + _TarSliceReader gives bit-exact parity with disk .npz AND enforces ReservedZGuard."""
    from vesuvius3d.reserved_guard import ReservedRegionViolationError
    from vesuvius3d.train.dataset import index_tar_shards

    rng = np.random.default_rng(7)
    ct = rng.integers(40, 220, size=(25, 128, 128), dtype=np.uint8)
    mk = np.full((128, 128), CLASS_SHEET_BG, dtype=np.uint8)
    mk[32:96, 32:96] = CLASS_INK

    sp_ok = save_shard_npz(tmp_path / "ok.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll="PHerc0139"), compressed=True)
    sp_bad = save_shard_npz(tmp_path / "bad.npz", ShardDatasetSpec(ct_nat=ct, ink_mask=mk, d_off=0.0, scroll="PHerc1447"), compressed=True)

    tar_ok = tmp_path / "ok.tar"
    with tarfile.open(tar_ok, "w") as tf:
        tf.add(sp_ok, arcname="PHerc0139/ok.npz")
    tar_bad = tmp_path / "bad.tar"
    with tarfile.open(tar_bad, "w") as tf:
        tf.add(sp_bad, arcname="PHerc1447/bad.npz")

    refs_ok = index_tar_shards(tar_ok)
    assert len(refs_ok) == 1
    assert_shard_npz_allowed(refs_ok[0], heldout_scrolls={"PHerc1447"})

    # Held-out scroll inside .tar MUST fail closed!
    refs_bad = index_tar_shards(tar_bad)
    with pytest.raises(ReservedRegionViolationError):
        assert_shard_npz_allowed(refs_bad[0], heldout_scrolls={"PHerc1447"})

    # Bit-exact parity between disk .npz and zero-extraction TarShardRef!
    ds_disk = SlabShardDataset([sp_ok], tile_size=128, train=False, max_d_off_jitter=0.0, seed=11)
    ds_tar = SlabShardDataset(refs_ok, tile_size=128, train=False, max_d_off_jitter=0.0, seed=11)
    a, b = ds_disk[0], ds_tar[0]
    assert torch.equal(a["x"], b["x"])
    assert torch.equal(a["y_ink"], b["y_ink"])
    assert a["scroll"] == b["scroll"] == "PHerc0139"

    # Regression guard: corner crop with <21 non-zero layers inside K=25 shard disables jitter instead of crashing DDP!
    ct_thin = np.zeros((25, 128, 128), dtype=np.uint8)
    ct_thin[7:18] = rng.integers(50, 200, size=(11, 128, 128), dtype=np.uint8)
    sp_thin = save_shard_npz(tmp_path / "thin_corner.npz", ShardDatasetSpec(ct_nat=ct_thin, ink_mask=mk, d_off=0.0, scroll="PHerc1667"))
    ds_thin = SlabShardDataset([sp_thin], tile_size=128, train=True, max_d_off_jitter=4.0, return_equiv_view=True, seed=3)
    it = ds_thin[0]
    assert it["x"].shape == (1, 21, 128, 128) and torch.isfinite(it["x"]).all()
    assert float(it["d_off"].item()) == 0.0
