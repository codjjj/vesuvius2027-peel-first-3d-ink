"""Focused CPU unit tests for `SinglePassVolumeRunner` coarse-scan `crop=128` blending & multi-worker safety."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius3d.contracts import CropInput, CropPrediction
from vesuvius3d.pipeline.single_pass_volume import (
    OMEZarrVolumeStore,
    SinglePassVolumeRunner,
    VolumeSource,
    global_crop_starts,
    make_core_cosine_blend_window,
)


class _Coarse128CorePred:
    """Mock PeelFirst predictor with default `core_margin=32` that emits `[16:112]^3` valid core on `128^3` crops."""

    name = "mock_peelfirst_128"
    core_margin = 32
    preferred_slab_offsets = (-2, -1, 0, 1, 2)

    def predict_crop(self, inp: CropInput) -> CropPrediction:
        c = inp.shape[0]
        m = 16 if c <= 128 else 32
        p = torch.zeros(inp.shape, dtype=torch.float32)
        v = torch.zeros(inp.shape, dtype=torch.float32)
        p[m : c - m, m : c - m, m : c - m] = (
            torch.from_numpy(inp.ct_u8[m : c - m, m : c - m, m : c - m].astype(np.float32)) / 255.0
        )
        v[m : c - m, m : c - m, m : c - m] = (
            torch.from_numpy(inp.ct_u8[m : c - m, m : c - m, m : c - m] > 0).float()
        )
        return CropPrediction(prob_dhw=p, valid_dhw=v)


def test_coarse_crop128_step64_core_margin16_zero_holes_and_multiworker_bit_exact(tmp_path: Path) -> None:
    """Verify P1-3: `(crop=128, step=64)` auto-adapts `core_margin=32 -> 16` with exact partition of unity & bit-exact 2-worker merge."""
    # 1. Exact 1D partition-of-unity check across [0, 256) with zero overlap gaps or edge holes
    D = 256
    win = make_core_cosine_blend_window(128, margin=16, step=64)
    # 64 lies inside the flat plateau [48, 80), so win[64, 64, :] equals the exact 1D raised-cosine profile!
    w1d = win[64, 64, :]
    starts = global_crop_starts(0, D, crop=128, step=64, core_margin=16)
    assert starts[0] == -64
    wsum = np.zeros(D, dtype=np.float32)
    for st in starts:
        lo, hi = max(0, st), min(D, st + 128)
        wsum[lo:hi] += w1d[lo - st : hi - st]
    assert np.allclose(wsum, 1.0, atol=1e-5), f"Weight hole/bump at crop=128,step=64: min={wsum.min()}, max={wsum.max()}"

    # 2. Full 3D synthetic stitch at voxel_um=16.0 with SinglePassVolumeRunner (workers=1 vs workers=2)
    zz, yy, xx = np.meshgrid(
        np.linspace(40, 220, 256),
        np.linspace(50, 210, 192),
        np.linspace(30, 230, 192),
        indexing="ij",
    )
    vol_arr = np.clip(np.rint(0.4 * zz + 0.3 * yy + 0.3 * xx), 10, 245).astype(np.uint8)
    src = VolumeSource.from_array(vol_arr, source_id="coarse_16um_256")
    pred = _Coarse128CorePred()

    out1 = tmp_path / "w1_128.zarr"
    r1 = SinglePassVolumeRunner(src, out1, pred, voxel_um=16.0, crop=128, step=64, chunk=128, workers=1)
    assert r1.core_margin == 16 and r1.blend_mode == "core_cosine"
    r1.run(resume=False)
    rec1 = OMEZarrVolumeStore.open_existing(out1)[0:256, 0:192, 0:192]
    # Exact reconstruction everywhere including 0..16 edges and overlap ramps (zero weight holes!)
    assert int(np.abs(rec1.astype(np.int32) - vol_arr.astype(np.int32)).max()) <= 1

    out2 = tmp_path / "w2_128.zarr"
    SinglePassVolumeRunner(src, out2, pred, voxel_um=16.0, crop=128, step=64, chunk=128, worker=0, workers=2).run(resume=False)
    SinglePassVolumeRunner(src, out2, pred, voxel_um=16.0, crop=128, step=64, chunk=128, worker=1, workers=2).run(resume=False)
    rec2 = OMEZarrVolumeStore.open_existing(out2)[0:256, 0:192, 0:192]
    assert np.array_equal(rec1, rec2), "2-worker crop=128, step=64 output diverged from 1-worker reference!"


def test_multiworker_resume_false_fails_closed_on_stale_merge_markers(tmp_path: Path) -> None:
    """Verify P1-2: `workers > 1, resume=False` fails closed on stale `L*.merged`/`L*.done` without breaking fresh concurrent launches."""
    rng = np.random.default_rng(7)
    vol_arr = rng.integers(30, 220, size=(512, 256, 256), dtype=np.uint8)
    src = VolumeSource.from_array(vol_arr, source_id="stale_guard_512")

    class _Core192Pred:
        name = "mock_256"
        core_margin = 32
        preferred_slab_offsets = (-2, -1, 0, 1, 2)

        def predict_crop(self, inp: CropInput) -> CropPrediction:
            p = torch.zeros(inp.shape, dtype=torch.float32)
            v = torch.zeros(inp.shape, dtype=torch.float32)
            p[32:224, 32:224, 32:224] = torch.from_numpy(inp.ct_u8[32:224, 32:224, 32:224].astype(np.float32)) / 255.0
            v[32:224, 32:224, 32:224] = 1.0
            return CropPrediction(prob_dhw=p, valid_dhw=v)

    pred = _Core192Pred()
    out_dir = tmp_path / "mw_stale.zarr"
    w0 = SinglePassVolumeRunner(src, out_dir, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=0, workers=2)
    w1 = SinglePassVolumeRunner(src, out_dir, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=1, workers=2)
    w0.run(resume=False)
    res1 = w1.run(resume=False)
    assert res1["merge"]["layers_merged"] >= 1
    assert list(w0.mdir.glob("L*.merged"))

    # 1. Re-running either worker with resume=False MUST fail closed (and preserve existing w0/done.json!)
    with pytest.raises(FileExistsError, match="--resume"):
        w0.run(resume=False)
    assert (w0.wdir / "done.json").is_file()
    with pytest.raises(FileExistsError, match="--resume"):
        w1.run(resume=False)

    # 2. Passing resume=True on the exact same directory still succeeds!
    res0_resume = w0.run(resume=True)
    assert res0_resume["resumed_done"] is True

    # 3. Stale L*.done marker ALSO fails closed with resume=False
    out_done = tmp_path / "mw_done_marker.zarr"
    d0 = SinglePassVolumeRunner(src, out_done, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=0, workers=2)
    d0.mdir.mkdir(parents=True, exist_ok=True)
    (d0.mdir / "L1.done").write_text("stale", encoding="utf-8")
    with pytest.raises(FileExistsError, match="L1.done"):
        d0.run(resume=False)

    # 4. Fresh concurrent 3-worker launch: Workers 1 & 2 finish and merge their shared boundary layer BEFORE
    #    Worker 0 even starts with resume=False -> MUST NOT false-fail and MUST match workers=1 bit-for-bit!
    vol_3w = rng.integers(30, 220, size=(768, 256, 256), dtype=np.uint8)
    src_3w = VolumeSource.from_array(vol_3w, source_id="fresh_3w_768")
    ref_3w = tmp_path / "ref_3w.zarr"
    SinglePassVolumeRunner(src_3w, ref_3w, pred, voxel_um=8.64, crop=256, step=128, chunk=128, workers=1).run(resume=False)

    out_3w = tmp_path / "conc_3w.zarr"
    t0 = SinglePassVolumeRunner(src_3w, out_3w, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=0, workers=3)
    t1 = SinglePassVolumeRunner(src_3w, out_3w, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=1, workers=3)
    t2 = SinglePassVolumeRunner(src_3w, out_3w, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=2, workers=3)
    t1.run(resume=False)
    r2 = t2.run(resume=False)
    assert r2["merge"]["layers_merged"] >= 1, "Workers 1 & 2 should have merged their shared layer before Worker 0 started"
    # Now Worker 0 starts fresh with resume=False while L*.merged for Workers 1&2 already exists!
    r0 = t0.run(resume=False)
    assert r0["merge"]["layers_merged"] >= 1
    assert np.array_equal(
        OMEZarrVolumeStore.open_existing(ref_3w)[0:768, 0:256, 0:256],
        OMEZarrVolumeStore.open_existing(out_3w)[0:768, 0:256, 0:256],
    )


def test_single_pass_invalid_crop_step_and_region_fail_closed(tmp_path: Path) -> None:
    """Verify Astra turn-005 fixes: fail closed on step<=0, crop<=0, step>=crop, and reverse/empty regions."""
    # 1. global_crop_starts parameter guards
    for bad_crop, bad_step in ((0, 64), (-128, 64), (256, 0), (256, -32), (256, 256), (128, 192)):
        with pytest.raises(ValueError):
            global_crop_starts(0, 512, crop=bad_crop, step=bad_step)

    # 2. SinglePassVolumeRunner.__init__ parameter & region guards
    vol_arr = np.full((256, 128, 128), 80, dtype=np.uint8)
    src = VolumeSource.from_array(vol_arr, source_id="guard_256")
    pred = _Coarse128CorePred()

    for kwargs in (
        {"crop": 0, "step": 64},
        {"crop": 128, "step": 0},
        {"crop": 128, "step": -16},
        {"crop": 128, "step": 128},
        {"crop": 128, "step": 160},
        {"crop": 128, "step": 64, "chunk": 0},
        {"crop": 128, "step": 64, "z_range": (200, 100)},
        {"crop": 128, "step": 64, "z_range": (100, 100)},
        {"crop": 128, "step": 64, "z_range": (400, 500)},
        {"crop": 128, "step": 64, "y_range": (64, 32)},
        {"crop": 128, "step": 64, "x_range": (32, 32)},
    ):
        with pytest.raises(ValueError):
            SinglePassVolumeRunner(src, tmp_path / "bad.zarr", pred, **kwargs)


def test_multiworker_metadata_non_clobber_and_stale_meta_lock_recovery(tmp_path: Path) -> None:
    """Verify Astra turn-005 fix: multi-worker runs create OME-Zarr metadata once without concurrent overwrite."""
    import json
    import socket
    import time

    vol_arr = np.full((512, 256, 256), 111, dtype=np.uint8)
    src = VolumeSource.from_array(vol_arr, source_id="meta_race_512")

    class _Core192Pred:
        name = "mock_meta_256"
        core_margin = 32
        preferred_slab_offsets = (-2, -1, 0, 1, 2)

        def predict_crop(self, inp: CropInput) -> CropPrediction:
            p = torch.zeros(inp.shape, dtype=torch.float32)
            v = torch.zeros(inp.shape, dtype=torch.float32)
            p[32:224, 32:224, 32:224] = 0.5
            v[32:224, 32:224, 32:224] = 1.0
            return CropPrediction(prob_dhw=p, valid_dhw=v)

    pred = _Core192Pred()
    out_dir = tmp_path / "mw_meta.zarr"
    # Plant a stale dead-PID .zarr_meta.lock BEFORE Worker 1 (out-of-order!) initializes the store
    out_dir.mkdir(parents=True)
    stale_meta_lk = out_dir / ".zarr_meta.lock"
    stale_meta_lk.write_text(
        json.dumps({"pid": 999999999, "host": socket.gethostname(), "ts": time.time()}),
        encoding="utf-8",
    )

    w1 = SinglePassVolumeRunner(src, out_dir, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=1, workers=2)
    w0 = SinglePassVolumeRunner(src, out_dir, pred, voxel_um=8.64, crop=256, step=128, chunk=128, worker=0, workers=2)

    # Worker 1 starts first (out-of-order), recovers stale lock, and writes .zgroup/.zarray/.zattrs
    w1.run(resume=False)
    assert not stale_meta_lk.exists()
    zattrs_p = out_dir / ".zattrs"
    zarray_p = out_dir / "0" / ".zarray"
    zgroup_p = out_dir / ".zgroup"
    assert zattrs_p.is_file() and zarray_p.is_file() and zgroup_p.is_file()

    # Record original inode & contents (incl. sentinel field) to prove Worker 0 does NOT clobber metadata!
    st_attrs_before = zattrs_p.stat()
    st_arr_before = zarray_p.stat()
    st_grp_before = zgroup_p.stat()
    attrs_txt_before = zattrs_p.read_text(encoding="utf-8")

    w0.run(resume=False)
    assert zattrs_p.stat().st_ino == st_attrs_before.st_ino
    assert zarray_p.stat().st_ino == st_arr_before.st_ino
    assert zgroup_p.stat().st_ino == st_grp_before.st_ino
    assert zattrs_p.read_text(encoding="utf-8") == attrs_txt_before

    # Incompatible shape on existing store with overwrite_metadata=False MUST fail closed
    with pytest.raises(ValueError, match="incompatible shape/chunks"):
        OMEZarrVolumeStore(out_dir, (256, 256, 256), chunk=128, create=True, overwrite_metadata=False)

    # Incompatible run metadata (changed step / u8_gamma / weights_sha256) on --resume MUST fail closed
    out_res = tmp_path / "resume_sig_guard.zarr"
    r_init = SinglePassVolumeRunner(
        src, out_res, pred, voxel_um=8.64, crop=256, step=128, chunk=128, workers=1, u8_gamma=1.0
    )
    r_init.run(resume=False)
    # Identical config resumes cleanly
    assert r_init.run(resume=True)["resumed_done"] is True
    # Changed u8_gamma fails closed on resume
    r_bad_gamma = SinglePassVolumeRunner(
        src, out_res, pred, voxel_um=8.64, crop=256, step=128, chunk=128, workers=1, u8_gamma=0.5
    )
    with pytest.raises(ValueError, match="incompatible run signature/metadata"):
        r_bad_gamma.run(resume=True)
    # Changed weight manifest fails closed on resume
    r_bad_w = SinglePassVolumeRunner(
        src,
        out_res,
        pred,
        voxel_um=8.64,
        crop=256,
        step=128,
        chunk=128,
        workers=1,
        u8_gamma=1.0,
        weight_manifest={"m7.safetensors": {"sha256": "a" * 64, "size_bytes": 1}},
    )
    with pytest.raises(ValueError, match="incompatible run signature/metadata"):
        r_bad_w.run(resume=True)


def test_wave19_c1_blend_sigma_window_run_key_resume_guard_and_cli(tmp_path: Path, capsys) -> None:
    """Verify Wave-19 Track C1 configurable `blend_sigma`:
      (a) `make_core_gaussian_blend_window(..., sigma=72.0)` preserves exact 0.0 outside `[32:224]^3`
          while raising peripheral overlap weight vs `sigma=48.0`; `make_gaussian_blend_window(256)` defaults to 48.0.
      (b) `SinglePassVolumeRunner(blend_sigma=None)` keeps exact `48.0` and bit-identical `run_key` vs `48.0`,
          while `blend_sigma=72.0` yields a distinct `run_key` and fails closed on `--resume` mismatch.
      (c) Non-finite or `<= 0` `blend_sigma` fails closed across window helpers, runner, and `infer_volume.py`.
      (d) `scripts/infer_volume.py --blend-mode core_gaussian --blend-sigma 72 --dry-run` wires `blend_sigma=72.0`.
    """
    import json
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import infer_volume as infer_cli
    from vesuvius3d.pipeline.single_pass_volume import (
        make_core_gaussian_blend_window,
        make_gaussian_blend_window,
    )

    # (a) Window math for sigma=48 vs sigma=72
    w_g_def = make_gaussian_blend_window(256)
    w_g_48 = make_gaussian_blend_window(256, sigma=48.0)
    w_g_72 = make_gaussian_blend_window(256, sigma=72.0)
    assert np.array_equal(w_g_def, w_g_48)
    assert float(w_g_72[128, 128, 64]) > float(w_g_48[128, 128, 64])

    w_cg_48 = make_core_gaussian_blend_window(256, margin=32, step=128, sigma=None)
    w_cg_72 = make_core_gaussian_blend_window(256, margin=32, step=128, sigma=72.0)
    assert float(w_cg_72[:32].max()) == 0.0 and float(w_cg_72[224:].max()) == 0.0
    assert float(w_cg_72[128, 128, 64] / w_cg_72[128, 128, 128]) > float(
        w_cg_48[128, 128, 64] / w_cg_48[128, 128, 128]
    )

    # (b) Runner run_key bit-identity at default None vs 48.0, distinct run_key & resume guard at 72.0
    vol_arr = np.full((256, 256, 256), 100, dtype=np.uint8)
    src = VolumeSource.from_array(vol_arr, source_id="sigma_guard_256")

    class _Core192Stub:
        name = "stub_sigma_256"
        core_margin = 32
        preferred_slab_offsets = (-2, -1, 0, 1, 2)

        def predict_crop(self, inp: CropInput) -> CropPrediction:
            p = torch.zeros(inp.shape, dtype=torch.float32)
            v = torch.zeros(inp.shape, dtype=torch.float32)
            p[32:224, 32:224, 32:224] = 0.4
            v[32:224, 32:224, 32:224] = 1.0
            return CropPrediction(prob_dhw=p, valid_dhw=v)

    pred = _Core192Stub()
    out_dir = tmp_path / "sigma_res.zarr"
    r_none = SinglePassVolumeRunner(src, out_dir, pred, voxel_um=8.64, crop=256, step=128, chunk=128, blend_sigma=None)
    r_48 = SinglePassVolumeRunner(src, out_dir, pred, voxel_um=8.64, crop=256, step=128, chunk=128, blend_sigma=48.0)
    r_72 = SinglePassVolumeRunner(src, out_dir, pred, voxel_um=8.64, crop=256, step=128, chunk=128, blend_sigma=72.0)

    assert r_none.blend_sigma == pytest.approx(48.0)
    assert r_none.run_key == r_48.run_key
    assert r_72.blend_sigma == pytest.approx(72.0)
    assert r_72.run_key != r_none.run_key

    # Configure core_gaussian -> uses runner.blend_sigma=72.0 exactly!
    infer_cli.configure_runner_blend_mode(r_none, "core_gaussian")
    infer_cli.configure_runner_blend_mode(r_72, "core_gaussian")
    assert np.array_equal(r_none.blend_win, w_cg_48)
    assert np.array_equal(r_72.blend_win, w_cg_72)
    assert r_72.run_key != r_none.run_key

    r_none.run(resume=False)
    za = json.loads((out_dir / ".zattrs").read_text(encoding="utf-8"))
    assert za["blend_mode"] == "core_gaussian"
    assert za["blend_sigma"] == pytest.approx(48.0)
    assert r_none.run(resume=True)["resumed_done"] is True
    with pytest.raises(ValueError, match="incompatible run signature/metadata"):
        r_72.run(resume=True)

    # (c) Fail-closed validation on invalid blend_sigma
    for bad_sig in (0.0, -12.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="sigma"):
            make_gaussian_blend_window(256, sigma=bad_sig)
        with pytest.raises(ValueError, match="sigma"):
            make_core_gaussian_blend_window(256, margin=32, step=128, sigma=bad_sig)
        with pytest.raises(ValueError, match="blend_sigma"):
            SinglePassVolumeRunner(src, tmp_path / "bad_sig.zarr", pred, blend_sigma=bad_sig)

    # (d) infer_volume.py --blend-mode core_gaussian --blend-sigma 72 --dry-run
    vol_p = tmp_path / "vol_sig.npy"
    np.save(vol_p, np.zeros((256, 256, 256), dtype=np.uint8))
    ck_p = tmp_path / "nestor_d1.safetensors"
    m7_p = tmp_path / "surface_m7.pth"
    ck_p.write_bytes(b"fake-ckpt")
    m7_p.write_bytes(b"fake-m7")

    base_cli = [
        "--volume", str(vol_p),
        "--out", str(tmp_path / "cli_sig.zarr"),
        "--voxel-um", "9.0",
        "--m7-ckpt", str(m7_p),
        "--ckpt", str(ck_p),
        "--blend-mode", "core_gaussian",
        "--dry-run",
    ]
    assert infer_cli.main(base_cli) == 0
    d_def = json.loads(capsys.readouterr().out)
    assert d_def["blend_mode"] == "core_gaussian"
    assert d_def["blend_sigma"] == pytest.approx(48.0)

    assert infer_cli.main(base_cli + ["--blend-sigma", "72"]) == 0
    d_72 = json.loads(capsys.readouterr().out)
    assert d_72["blend_mode"] == "core_gaussian"
    assert d_72["blend_sigma"] == pytest.approx(72.0)

    for bad_s in ("0", "-5", "nan"):
        with pytest.raises(ValueError, match="--blend-sigma"):
            infer_cli.main(base_cli + ["--blend-sigma", bad_s])


def test_single_pass_skip_empty_crops_bit_identical_multiworker_resume_and_peelfirst_empty_core(
    tmp_path: Path,
) -> None:
    """Verify P0-B empty/air-crop skip:
      (a) `skip_empty_crops=True` skips strictly all-zero CT crops without calling `predict_crop`,
          remaining bit-identical to `skip_empty_crops=False`, across 2-worker sharding and crash-safe `--resume`.
      (b) `PeelFirstAutoFocus3DPredictor` fast-returns exact zero on crops whose `[32:224]^3` core is all-zero
          (non-zero voxels only in outer halo `[0:32)`), never invoking `m7.predict_crop`.
    """
    from vesuvius3d.pipeline.peel_first_3d import PeelFirstAutoFocus3DPredictor

    # (a) 256x256x256 sparse volume (`crop=128, step=64`): papyrus only inside [128:224]^3, rest strictly 0!
    vol_arr = np.zeros((256, 256, 256), dtype=np.uint8)
    zz, yy, xx = np.meshgrid(
        np.linspace(60, 200, 96),
        np.linspace(70, 210, 96),
        np.linspace(50, 220, 96),
        indexing="ij",
    )
    vol_arr[128:224, 128:224, 128:224] = np.clip(np.rint(0.4 * zz + 0.3 * yy + 0.3 * xx), 10, 245).astype(np.uint8)
    src = VolumeSource.from_array(vol_arr, source_id="sparse_scroll_256")

    class _CountingCorePred:
        name = "counting_peelfirst_128"
        core_margin = 16
        preferred_slab_offsets = (-2, -1, 0, 1, 2)

        def __init__(self) -> None:
            self.calls = 0

        def predict_crop(self, inp: CropInput) -> CropPrediction:
            self.calls += 1
            c = inp.shape[0]
            m = 16
            p = torch.zeros(inp.shape, dtype=torch.float32)
            v = torch.zeros(inp.shape, dtype=torch.float32)
            core = inp.ct_u8[m : c - m, m : c - m, m : c - m]
            p[m : c - m, m : c - m, m : c - m] = torch.from_numpy(core.astype(np.float32)) / 255.0
            v[m : c - m, m : c - m, m : c - m] = torch.from_numpy(core > 0).float()
            return CropPrediction(prob_dhw=p, valid_dhw=v)

    pred_noskip = _CountingCorePred()
    out_noskip = tmp_path / "noskip.zarr"
    res_noskip = SinglePassVolumeRunner(
        src, out_noskip, pred_noskip, voxel_um=16.0, crop=128, step=64, chunk=128, workers=1, skip_empty_crops=False
    ).run(resume=False)
    assert res_noskip["crops_skipped_empty"] == 0

    pred_skip = _CountingCorePred()
    out_skip = tmp_path / "skip.zarr"
    res_skip = SinglePassVolumeRunner(
        src, out_skip, pred_skip, voxel_um=16.0, crop=128, step=64, chunk=128, workers=1, skip_empty_crops=True
    ).run(resume=False)
    assert res_skip["crops_skipped_empty"] > 0
    assert pred_skip.calls + res_skip["crops_skipped_empty"] == pred_noskip.calls
    assert pred_skip.calls < pred_noskip.calls

    rec_noskip = OMEZarrVolumeStore.open_existing(out_noskip)[0:256, 0:256, 0:256]
    rec_skip = OMEZarrVolumeStore.open_existing(out_skip)[0:256, 0:256, 0:256]
    assert np.array_equal(rec_noskip, rec_skip)

    # 2-worker sharding + skip_empty_crops=True matches bit-for-bit!
    out_2w = tmp_path / "skip_2w.zarr"
    SinglePassVolumeRunner(
        src, out_2w, _CountingCorePred(), voxel_um=16.0, crop=128, step=64, chunk=128, worker=0, workers=2, skip_empty_crops=True
    ).run(resume=False)
    SinglePassVolumeRunner(
        src, out_2w, _CountingCorePred(), voxel_um=16.0, crop=128, step=64, chunk=128, worker=1, workers=2, skip_empty_crops=True
    ).run(resume=False)
    assert np.array_equal(rec_noskip, OMEZarrVolumeStore.open_existing(out_2w)[0:256, 0:256, 0:256])

    # Mid-run stop_after_crops + resume preserves crops_skipped_empty and bit-exact output!
    out_res = tmp_path / "skip_resume.zarr"
    r_p1 = SinglePassVolumeRunner(
        src, out_res, _CountingCorePred(), voxel_um=16.0, crop=128, step=64, chunk=128, workers=1, skip_empty_crops=True
    )
    mid = r_p1.run(resume=False, stop_after_crops=10)
    assert mid["completed"] is False and mid["crops_skipped_empty"] > 0
    r_p2 = SinglePassVolumeRunner(
        src, out_res, _CountingCorePred(), voxel_um=16.0, crop=128, step=64, chunk=128, workers=1, skip_empty_crops=True
    )
    fin = r_p2.run(resume=True)
    assert fin["completed"] is True and fin["crops_skipped_empty"] == res_skip["crops_skipped_empty"]
    assert np.array_equal(rec_noskip, OMEZarrVolumeStore.open_existing(out_res)[0:256, 0:256, 0:256])

    # (b) PeelFirst empty-core guard: halo-only non-zero CT returns exact zeros without touching m7!
    class _FailIfCalledM7:
        def predict_crop(self, _ct):
            raise AssertionError("m7.predict_crop must NOT be called when [32:224]^3 core is strictly zero!")

    pf_stub = object.__new__(PeelFirstAutoFocus3DPredictor)
    pf_stub.name = "pf_empty_core_stub"
    pf_stub.device = torch.device("cpu")
    pf_stub.core_margin = 32
    pf_stub.m7 = _FailIfCalledM7()
    halo_only = np.zeros((256, 256, 256), dtype=np.uint8)
    halo_only[0:32, :, :] = 180  # >12% non-zero overall, but 0% inside [32:224]^3 core!
    out_halo = pf_stub.predict_crop(CropInput(ct_u8=halo_only, voxel_um=8.64))
    assert float(out_halo.prob_dhw.abs().max().item()) == 0.0
    assert float(out_halo.valid_dhw.abs().max().item()) == 0.0

    # (c) Coarse crop=128 with non-zero CT strictly inside [16:32) core MUST NOT be skipped!
    class _SentinalCalledM7:
        def predict_crop(self, _ct):
            raise RuntimeError("CALLED_M7_EXPECTED")

    pf_stub.m7 = _SentinalCalledM7()
    pf_stub.speed_stats = {"crops": 0}
    pf_stub.m7_blur_sigma = 0.0
    c128_core = np.zeros((128, 128, 128), dtype=np.uint8)
    c128_core[16:32, 16:32, 16:32] = 180  # inside [16:112]^3 core, outside [32:96]^3!
    with pytest.raises(RuntimeError, match="CALLED_M7_EXPECTED"):
        pf_stub.predict_crop(CropInput(ct_u8=c128_core, voxel_um=16.0))


def test_multiworker_stride_144_bit_exact_and_covering_points(tmp_path: Path) -> None:
    """Verify multi-worker sharding is bit-identical when crop/2 < step < crop - 2*margin (e.g. crop=128, step=72)."""
    from vesuvius3d.eval.benchmark import _crops_covering_points

    rng = np.random.default_rng(7)
    vol = rng.integers(20, 220, size=(192, 160, 160), dtype=np.uint8)
    src = VolumeSource.from_array(vol, source_id="stride144_test")

    class _RampPred:
        name = "ramp_core"
        core_margin = 16
        preferred_slab_offsets = (-4, -3, -2, -1, 0, 1, 2, 3, 4)

        def predict_crop(self, inp: CropInput) -> CropPrediction:
            c = inp.shape[0]
            m = 16
            p = torch.zeros(inp.shape, dtype=torch.float32)
            v = torch.zeros(inp.shape, dtype=torch.float32)
            core = inp.ct_u8[m : c - m, m : c - m, m : c - m]
            p[m : c - m, m : c - m, m : c - m] = torch.from_numpy(core.astype(np.float32)) / 255.0
            v[m : c - m, m : c - m, m : c - m] = 1.0
            return CropPrediction(prob_dhw=p, valid_dhw=v)

    # crop=128, margin=16 -> core=96; step=72 satisfies crop/2=64 < 72 < 96 (exact half-scale analogue of 256/144!)
    out_1w = tmp_path / "s72_1w.zarr"
    SinglePassVolumeRunner(
        src, out_1w, _RampPred(), voxel_um=16.0, crop=128, step=72, chunk=64, workers=1
    ).run(resume=False)

    out_2w = tmp_path / "s72_2w.zarr"
    for w in range(2):
        SinglePassVolumeRunner(
            src, out_2w, _RampPred(), voxel_um=16.0, crop=128, step=72, chunk=64, worker=w, workers=2
        ).run(resume=False)

    a1 = OMEZarrVolumeStore.open_existing(out_1w)[0:192, 0:160, 0:160]
    a2 = OMEZarrVolumeStore.open_existing(out_2w)[0:192, 0:160, 0:160]
    assert np.array_equal(a1, a2), "2-worker stride>crop/2 merge must match 1-worker bit-for-bit!"

    # Also verify _crops_covering_points returns EVERY overlapping lattice crop for stride=144 / 160!
    pts = np.array([[200.0, 200.0, 200.0], [319.0, 319.0, 319.0]], dtype=np.float32)
    for st in (128, 144, 160):
        crops = set(_crops_covering_points(pts, stride=st, crop_size=256))
        for p in pts:
            for kz in range(0, 6):
                for ky in range(0, 6):
                    for kx in range(0, 6):
                        cz, cy, cx = kz * st, ky * st, kx * st
                        covers = (cz <= p[0] < cz + 256) and (cy <= p[1] < cy + 256) and (cx <= p[2] < cx + 256)
                        if covers:
                            assert (cz, cy, cx) in crops, f"Missing covering crop {(cz, cy, cx)} for stride={st}, pt={p}"





