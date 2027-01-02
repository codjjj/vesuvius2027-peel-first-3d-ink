"""Cheap delivery guards for organizer-facing inference invariants."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import importlib.util

_SPEC = importlib.util.spec_from_file_location("infer_volume_delivery", ROOT / "scripts" / "infer_volume.py")
assert _SPEC is not None and _SPEC.loader is not None
infer_volume = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(infer_volume)

from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor


def _write_ome_attrs(root: Path, spacing: list[float]) -> Path:
    root.mkdir()
    (root / "0").mkdir()
    (root / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "axes": [{"name": a, "unit": "micrometer"} for a in ("z", "y", "x")],
                        "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": spacing}]}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return root


def test_voxel_metadata_guard_matches_fails_closed_and_allows_audited_override(tmp_path: Path) -> None:
    store = _write_ome_attrs(tmp_path / "vol.zarr", [9.362, 9.362, 9.362])
    assert infer_volume._validate_input_voxel_um(store, 9.362) == pytest.approx((9.362,) * 3)
    with pytest.raises(ValueError, match="disagrees with --voxel-um"):
        infer_volume._validate_input_voxel_um(store, 8.640)
    assert infer_volume._validate_input_voxel_um(store, 8.640, allow_override=True) == pytest.approx((9.362,) * 3)


def test_voxel_metadata_guard_warns_and_allows_missing_metadata(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = tmp_path / "no_metadata.zarr"
    store.mkdir()
    assert infer_volume._validate_input_voxel_um(store, 9.362) is None
    assert "no physical voxel-size metadata" in capsys.readouterr().err


def test_eligible_scroll_umbilicus_resolution_is_fail_closed(tmp_path: Path) -> None:
    umb_dir = tmp_path / "umbilicus"
    umb_dir.mkdir()
    path = umb_dir / "PHerc1447.json"
    path.write_text("{}", encoding="utf-8")
    assert infer_volume._resolve_umbilicus_path("PHerc1447", None, umb_dir) == str(path)
    with pytest.raises(FileNotFoundError, match="No built-in umbilicus"):
        infer_volume._resolve_umbilicus_path("PHerc0358", None, umb_dir)
    assert infer_volume._resolve_umbilicus_path("PHerc0358", None, umb_dir, allow_no_umbilicus=True) is None


def test_umbilicus_manifest_resolves_and_verifies_sha256(tmp_path: Path) -> None:
    umb_dir = tmp_path / "manifest_bundle"
    umb_dir.mkdir()
    path = umb_dir / "PHerc1447.json"
    payload = b'{"points": []}'
    path.write_bytes(payload)
    import hashlib

    (umb_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "vesuvius3d.umbilicus_bundle.v1",
                "scrolls": {
                    "PHerc1447": {
                        "file": path.name,
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert infer_volume._resolve_umbilicus_path("PHerc1447", None, umb_dir) == str(path)
    (umb_dir / "manifest.json").write_text(
        json.dumps({"scrolls": {"PHerc1447": {"file": path.name, "sha256": "bad"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        infer_volume._resolve_umbilicus_path("PHerc1447", None, umb_dir)


class _StubM7:
    tta = True
    tta_views = 2
    contrast_mode = "raw"
    slab = 32


def test_config_signature_changes_when_masked_group_norm_changes() -> None:
    model = nn.Identity()
    predictor = PeelFirstAutoFocus3DPredictor(
        m7=_StubM7(),
        atlas_model=None,
        focus=None,
        backbones=[BackboneEntry("d1", "nestor", model, weight=1.0)],
        use_autofocus=False,
        use_witness_claims=False,
        rot_tta=1,
        device="cpu",
    )
    predictor.masked_group_norm = False
    sig_off = predictor.config_signature()
    predictor.masked_group_norm = True
    sig_on = predictor.config_signature()
    assert "masked_group_norm" not in sig_off
    assert sig_on["masked_group_norm"] is True
    assert sig_off != sig_on


class _ConstPredictor:
    name = "const_stub"
    core_margin = 0
    preferred_slab_offsets = (0,)

    def predict_crop(self, inp):
        import numpy as np
        from vesuvius3d.contracts import CropPrediction

        return CropPrediction(
            prob_dhw=torch.full(inp.shape, 0.25, dtype=torch.float32),
            valid_dhw=torch.ones(inp.shape, dtype=torch.float32),
        )


def test_out_dir_overwrite_guard_single_and_multiworker_and_progress(tmp_path: Path) -> None:
    import numpy as np
    from vesuvius3d.pipeline.single_pass_volume import SinglePassVolumeRunner, VolumeSource

    vol = VolumeSource.from_array(np.full((64, 64, 64), 100, dtype=np.uint8), source_id="guard_64")
    pred = _ConstPredictor()

    # 1. Single-worker: fresh dir passes; rerun without --resume/--overwrite fails closed; --resume / --overwrite pass
    out1 = tmp_path / "single.zarr"
    r1 = SinglePassVolumeRunner(vol, out1, pred, voxel_um=8.64, crop=32, step=16, chunk=32, workers=1, ckpt_crops=2)
    infer_volume._assert_out_dir_safe_to_start(r1, resume=False, overwrite=False)
    events: list[dict] = []
    r1.run(resume=False, progress_cb=events.append)
    assert len(events) >= 2
    assert events[-1]["crops"] == events[-1]["total_crops"] == len(r1.rows) * r1.ny * r1.nx
    assert events[-1]["crops"] > 0
    assert events[-1]["workers"] == 1
    # Check no duplicate crop counts emitted (periodic ckpt_crops + row end deduped)
    crop_seq = [e["crops"] for e in events]
    assert crop_seq == sorted(set(crop_seq))

    with pytest.raises(FileExistsError, match="Refusing to overwrite existing output/progress"):
        infer_volume._assert_out_dir_safe_to_start(r1, resume=False, overwrite=False)
    with pytest.raises(ValueError, match="mutually exclusive"):
        infer_volume._assert_out_dir_safe_to_start(r1, resume=True, overwrite=True)
    infer_volume._assert_out_dir_safe_to_start(r1, resume=True, overwrite=False)
    infer_volume._assert_out_dir_safe_to_start(r1, resume=False, overwrite=True)

    # Interrupted before writing any chunks (only .sp_cache present, no 0/ dir yet) also fails closed!
    out_partial = tmp_path / "partial_cache.zarr"
    rp = SinglePassVolumeRunner(vol, out_partial, pred, voxel_um=8.64, crop=32, step=16, chunk=32, workers=1)
    (out_partial / ".sp_cache" / "prior_run" / "w0").mkdir(parents=True)
    (out_partial / ".sp_cache" / "prior_run" / "w0" / "progress.json").write_text('{"ord": 5}', encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"\.sp_cache/"):
        infer_volume._assert_out_dir_safe_to_start(rp, resume=False, overwrite=False)

    # 2. Multi-worker: sibling worker 0's output must NOT block worker 1's fresh start,
    #    while re-running worker 0 itself without --resume/--overwrite DOES fail closed!
    out2 = tmp_path / "multi.zarr"
    w0 = SinglePassVolumeRunner(vol, out2, pred, voxel_um=8.64, crop=32, step=16, chunk=32, worker=0, workers=2)
    w1 = SinglePassVolumeRunner(vol, out2, pred, voxel_um=8.64, crop=32, step=16, chunk=32, worker=1, workers=2)
    w0.run(resume=False)
    infer_volume._assert_out_dir_safe_to_start(w1, resume=False, overwrite=False)
    with pytest.raises(FileExistsError, match="Refusing to overwrite existing output/progress"):
        infer_volume._assert_out_dir_safe_to_start(w0, resume=False, overwrite=False)

    # 3. Progress formatting uses live crops_this_call (accurate ETA after --resume!)
    line = infer_volume._format_progress_line(
        {
            "worker": 2,
            "workers": 8,
            "row": 1440,
            "crops": 1032,
            "crops_this_call": 32,
            "total_crops": 2032,
            "crops_skipped_empty": 120,
            "sec": 128.0,
        }
    )
    assert "w2/8" in line
    assert "crops=1032/2032 (50.8%)" in line
    assert "rate=4.00 s/crop" in line
    assert "eta=1h06m" in line


def test_voxel_metadata_guard_zarr_v3_ome_and_unitless_v2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Zarr v3 (.vcd3d.zarr) layout: zarr.json -> attributes.ome.multiscales with explicit micrometer unit
    v3_store = tmp_path / "vol_v3.vcd3d.zarr"
    v3_store.mkdir()
    (v3_store / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {
                    "ome": {
                        "version": "0.5",
                        "multiscales": [
                            {
                                "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in ("z", "y", "x")],
                                "datasets": [
                                    {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [8.64, 8.64, 8.64]}]}
                                ],
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert infer_volume._validate_input_voxel_um(v3_store, 8.64) == pytest.approx((8.64, 8.64, 8.64))
    with pytest.raises(ValueError, match="disagrees with --voxel-um"):
        infer_volume._validate_input_voxel_um(v3_store, 9.362)

    # 2. Zarr v2 (-masked.zarr) with unitless [1, 1, 1] axes must NOT falsely reject 9.362 um!
    v2_unitless = tmp_path / "PHerc0358_masked.zarr"
    v2_unitless.mkdir()
    (v2_unitless / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "axes": [{"name": a, "type": "space"} for a in ("z", "y", "x")],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert infer_volume._validate_input_voxel_um(v2_unitless, 9.362) is None
    assert "no physical voxel-size metadata" in capsys.readouterr().err


def test_blend_mode_reconfigure_before_overwrite_guard_and_scroll_volume_guards(tmp_path: Path) -> None:
    import os
    import socket
    import time
    import numpy as np
    from vesuvius3d.pipeline.single_pass_volume import SinglePassVolumeRunner, VolumeSource, _is_lock_stale

    vol = VolumeSource.from_array(np.full((64, 64, 64), 100, dtype=np.uint8), source_id="blend_guard_64")
    pred = _ConstPredictor()
    out_g = tmp_path / "multi_gauss.zarr"

    # Multi-worker run with core_gaussian reconfigures run_key/wdir; guard must check the post-reconfigure wdir!
    w0 = SinglePassVolumeRunner(vol, out_g, pred, voxel_um=8.64, crop=32, step=16, chunk=32, worker=0, workers=2)
    infer_volume.configure_runner_blend_mode(w0, "core_gaussian")
    w0.run(resume=False)

    w0_retry = SinglePassVolumeRunner(vol, out_g, pred, voxel_um=8.64, crop=32, step=16, chunk=32, worker=0, workers=2)
    infer_volume.configure_runner_blend_mode(w0_retry, "core_gaussian")
    with pytest.raises(FileExistsError, match="Refusing to overwrite existing output/progress"):
        infer_volume._assert_out_dir_safe_to_start(w0_retry, resume=False, overwrite=False)

    # Scroll/volume cross-check catches wrong scroll even with --z-range, and infers eligible scroll when --scroll omitted
    assert infer_volume._infer_eligible_scroll_from_volume("s3://bucket/PHerc1447/volumes/20261223155235.vcd3d.zarr") == "PHerc1447"
    with pytest.raises(ValueError, match="conflicting with --scroll"):
        infer_volume._assert_scroll_volume_id_consistent(
            "PHerc0125", None, "s3://bucket/PHerc0358/volumes/20261223000000.vcd3d.zarr"
        )

    # Live same-host PID lock MUST NEVER be considered stale even if older than stale_lock_sec
    lk_live = tmp_path / "L1.lock"
    lk_live.write_text(
        json.dumps({"worker": 0, "pid": os.getpid(), "host": socket.gethostname(), "ts": time.time() - 9999.0}),
        encoding="utf-8",
    )
    assert _is_lock_stale(lk_live, stale_lock_sec=10.0) is False

    lk_dead = tmp_path / "L2.lock"
    lk_dead.write_text(
        json.dumps({"worker": 0, "pid": 999999999, "host": socket.gethostname(), "ts": time.time()}),
        encoding="utf-8",
    )
    assert _is_lock_stale(lk_dead, stale_lock_sec=600.0) is True
