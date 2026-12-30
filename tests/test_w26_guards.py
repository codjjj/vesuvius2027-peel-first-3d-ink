"""Unit tests for Wave-26 PeelFirst geometry/polarity guards, roster/CLI sync, and Fresnel/crack hole safety."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from vesuvius3d.geometry.surface_m7 import anchor_surface_field
from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor
from vesuvius3d.pipeline.roster_builder import parse_roster_spec
from vesuvius3d.train.dataset import CLASS_IGNORE, SlabShardDataset


class _StubRNG:
    """Deterministic stub RNG forcing specific branches in `_apply_crack_delam_and_freq_aug`."""

    def __init__(self, random_vals: list[float]) -> None:
        self._rvals = list(random_vals)
        self._idx = 0

    def integers(self, low: int, high: int | None = None, size=None):
        return int(low)

    def uniform(self, low: float = 0.0, high: float = 1.0, size=None):
        return 0.5 * (float(low) + float(high))

    def choice(self, a, size=None):
        return a[0]

    def random(self) -> float:
        if self._idx < len(self._rvals):
            v = self._rvals[self._idx]
            self._idx += 1
            return v
        return 0.99


def test_anchor_surface_field_pool_k_and_close_scale() -> None:
    m7 = torch.zeros((15, 15, 15), dtype=torch.float32)
    m7[7, 7, 7] = 1.0  # Intact neighbor peak at center
    atlas = torch.ones((15, 15, 15), dtype=torch.float32)

    out_def = anchor_surface_field(m7, atlas)
    assert float(out_def[7, 7, 10]) == pytest.approx(0.0, abs=1e-6)

    out_k5 = anchor_surface_field(m7, atlas, pool_k=5, close_scale=1.0)
    assert float(out_k5[7, 7, 10]) == pytest.approx(0.45, abs=1e-6)
    assert float(out_k5[7, 7, 9]) == pytest.approx(0.0, abs=1e-6)

    out_soft = anchor_surface_field(m7, atlas, pool_k=5, close_scale=0.65)
    assert float(out_soft[7, 7, 9]) == pytest.approx(0.45 * 0.35, abs=1e-6)

    with pytest.raises(ValueError, match="positive odd int"):
        anchor_surface_field(m7, atlas, pool_k=4)
    with pytest.raises(ValueError, match="close_scale"):
        anchor_surface_field(m7, atlas, close_scale=1.2)


def test_roster_builder_and_predictor_signature_w26_flags(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.safetensors"
    dummy.write_bytes(b"ok")
    rj = tmp_path / "w26.json"
    rj.write_text(
        json.dumps(
            {
                "name": "w26_test",
                "m7_ckpt": str(dummy),
                "atlas_ckpt": None,
                "dinovol_ckpt": None,
                "focus_ckpt": None,
                "adaptive_aux_amp": True,
                "dropout_aux_amp": 0.95,
                "aux_peak_radius": 4,
                "anchor_pool_k": 5,
                "anchor_close_scale": 0.65,
                "auto_no_umbilicus_pol_rescue": False,
                "backbones": [{"name": "b0", "path": str(dummy), "weight": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_roster_spec(roster_json=rj, pfs_root=tmp_path)
    cfg = parsed["predictor_cfg"]
    assert cfg["adaptive_aux_amp"] is True
    assert cfg["dropout_aux_amp"] == pytest.approx(0.95)
    assert cfg["aux_peak_radius"] == 4
    assert cfg["anchor_pool_k"] == 5
    assert cfg["anchor_close_scale"] == pytest.approx(0.65)
    assert cfg["auto_no_umbilicus_pol_rescue"] is False

    # Reject out-of-range aux_peak_radius (<4 violates sheet_peel @njit buffer sizing)
    rj_bad = tmp_path / "w26_bad.json"
    rj_bad.write_text(
        json.dumps(
            {
                "name": "w26_bad",
                "m7_ckpt": str(dummy),
                "atlas_ckpt": None,
                "dinovol_ckpt": None,
                "focus_ckpt": None,
                "aux_peak_radius": 3,
                "backbones": [{"name": "b0", "path": str(dummy), "weight": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="aux_peak_radius"):
        parse_roster_spec(roster_json=rj_bad, pfs_root=tmp_path)

    # Check PeelFirstAutoFocus3DPredictor config_signature omits defaults and records non-defaults
    dummy_entry = BackboneEntry(name="b0", model=torch.nn.Identity(), family="koine", weight=1.0)
    pred_def = PeelFirstAutoFocus3DPredictor(m7=torch.nn.Identity(), atlas_model=None, backbones=[dummy_entry], device="cpu")
    sig_def = pred_def.config_signature()
    assert "aux_peak_radius" not in sig_def
    assert "anchor_pool_k" not in sig_def
    assert "anchor_close_scale" not in sig_def
    assert "auto_no_umbilicus_pol_rescue" not in sig_def

    pred_w26 = PeelFirstAutoFocus3DPredictor(
        m7=torch.nn.Identity(),
        atlas_model=None,
        backbones=[dummy_entry],
        adaptive_aux_amp=True,
        dropout_aux_amp=0.95,
        aux_peak_radius=4,
        anchor_pool_k=5,
        anchor_close_scale=0.65,
        auto_no_umbilicus_pol_rescue=False,
        device="cpu",
    )
    sig_w26 = pred_w26.config_signature()
    assert sig_w26["adaptive_aux_amp"] is True
    assert sig_w26["dropout_aux_amp"] == pytest.approx(0.95)
    assert sig_w26["aux_peak_radius"] == 4
    assert sig_w26["anchor_pool_k"] == 5
    assert sig_w26["anchor_close_scale"] == pytest.approx(0.65)
    assert sig_w26["auto_no_umbilicus_pol_rescue"] is False


def test_infer_volume_dry_run_syncs_and_validates_w26_flags(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.safetensors"
    dummy.write_bytes(b"ok")
    vol_p = tmp_path / "vol.npy"
    np.save(vol_p, np.zeros((128, 128, 128), dtype=np.uint8))
    rj = tmp_path / "w26_cli.json"
    rj.write_text(
        json.dumps(
            {
                "name": "w26_cli",
                "m7_ckpt": str(dummy),
                "atlas_ckpt": None,
                "dinovol_ckpt": None,
                "focus_ckpt": None,
                "dropout_aux_amp": 0.92,
                "aux_peak_radius": 4,
                "anchor_pool_k": 5,
                "anchor_close_scale": 0.65,
                "auto_no_umbilicus_pol_rescue": False,
                "backbones": [{"name": "b0", "path": str(dummy), "weight": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "infer_volume.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--volume",
            str(vol_p),
            "--voxel-um",
            "9.362",
            "--out",
            str(tmp_path / "out"),
            "--roster-json",
            str(rj),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dropout_aux_amp"] == pytest.approx(0.92)
    assert payload["aux_peak_radius"] == 4
    assert payload["anchor_pool_k"] == 5
    assert payload["anchor_close_scale"] == pytest.approx(0.65)
    assert payload["auto_no_umbilicus_pol_rescue"] is False

    # Bad --anchor-pool-k must fail fast even on --dry-run
    bad = subprocess.run(
        [
            sys.executable,
            str(script),
            "--volume",
            str(vol_p),
            "--voxel-um",
            "9.362",
            "--out",
            str(tmp_path / "out_bad"),
            "--roster-json",
            str(rj),
            "--anchor-pool-k",
            "4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "anchor-pool-k" in bad.stderr


def test_fresnel_and_crack_freq_aug_no_hole_halo_both_branches() -> None:
    ct = torch.full((17, 64, 64), 120.0, dtype=torch.float32)
    valid = torch.ones((17, 64, 64), dtype=torch.bool)
    valid[:, 24:40, 24:40] = False
    ct = torch.where(valid, ct, torch.zeros_like(ct))
    ink_mask = torch.full((64, 64), CLASS_IGNORE, dtype=torch.long)

    ds = object.__new__(SlabShardDataset)
    out_fresnel = ds._apply_fresnel_psf_aug(ct, valid, np.random.default_rng(42))
    assert float((out_fresnel[valid] - 120.0).abs().max().item()) < 1e-3
    assert float(out_fresnel[~valid].abs().max().item()) == 0.0

    # Force BOTH the unsharp half (r_freq=0.10, r_half=0.20) AND the blur half (r_freq=0.10, r_half=0.80)
    # Place crack far from hole via stub RNG (uniform=midpoint) and check rim pixels around valid hole:
    # Actually place hole at [4:16, 4:16] while stub uniform puts crack center at (32, 32) with angle pi/2!
    ct2 = torch.full((17, 64, 64), 120.0, dtype=torch.float32)
    valid2 = torch.ones((17, 64, 64), dtype=torch.bool)
    valid2[:, 2:14, 2:14] = False
    ct2 = torch.where(valid2, ct2, torch.zeros_like(ct2))
    rim_mask = torch.zeros((64, 64), dtype=torch.bool)
    rim_mask[1:15, 1:15] = True
    rim_mask &= valid2[0]

    # Call order inside _apply_crack_delam_and_freq_aug (1 crack):
    # r0: delam step (<0.50 -> skip with 0.9), r1: is_through (<0.55 -> skip with 0.9),
    # r2: freq jitter (<0.30 -> enter with 0.10), r3: unsharp (<0.55 -> 0.20) vs blur (>=0.55 -> 0.80)
    out_unsharp, _ = ds._apply_crack_delam_and_freq_aug(ct2, valid2, ink_mask, _StubRNG([0.9, 0.9, 0.10, 0.20]))
    rim_u = out_unsharp[:, rim_mask]
    assert float((rim_u - 120.0).abs().max().item()) < 1e-2
    assert float(out_unsharp[~valid2].abs().max().item()) == 0.0

    out_blur, _ = ds._apply_crack_delam_and_freq_aug(ct2, valid2, ink_mask, _StubRNG([0.9, 0.9, 0.10, 0.80]))
    rim_b = out_blur[:, rim_mask]
    assert float((rim_b - 120.0).abs().max().item()) < 1e-2
    assert float(out_blur[~valid2].abs().max().item()) == 0.0
