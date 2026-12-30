"""Unit tests for opt-in cross-family Voronoi mid-plane sheet-competition projection guarding."""
from __future__ import annotations

import math
import pytest
import torch

from vesuvius3d.geometry.sheet_peel import (
    project_charts_to_core_192,
    voronoi_gap_gate,
    voronoi_rival_gate,
)
from vesuvius3d.pipeline.peel_first_3d import BackboneEntry, PeelFirstAutoFocus3DPredictor
from vesuvius3d.pipeline.roster_builder import parse_roster_spec


def _make_parallel_sheets(zs: list[float], w: int = 224) -> tuple[torch.Tensor, ...]:
    R = torch.eye(3, dtype=torch.float32)  # u=x, v=y, w=z
    k = len(zs)
    heights = torch.zeros((k, w, w), dtype=torch.float32)
    for i, zv in enumerate(zs):
        heights[i].fill_(float(zv))
    ok = torch.ones((k, w, w), dtype=torch.bool)
    cos_w = torch.ones((k, w, w), dtype=torch.float32)
    ink = torch.ones((k, w, w), dtype=torch.float32)
    return R, heights, ok, cos_w, ink


def _make_tilted_sheets(zs: list[float], angle_deg: float = 45.0, w: int = 224) -> tuple[torch.Tensor, ...]:
    R = torch.eye(3, dtype=torch.float32)
    slope = math.tan(math.radians(angle_deg))
    cos_val = math.cos(math.radians(angle_deg))
    uv = torch.arange(w, dtype=torch.float32) - (w - 1) / 2.0
    _, xx = torch.meshgrid(uv, uv, indexing="ij")
    heights = torch.stack([slope * xx + float(zv) / cos_val for zv in zs], dim=0)
    ok = torch.ones((len(zs), w, w), dtype=torch.bool)
    cos_w = torch.full((len(zs), w, w), cos_val, dtype=torch.float32)
    ink = torch.ones((len(zs), w, w), dtype=torch.float32)
    return R, heights, ok, cos_w, ink


def test_voronoi_disabled_is_bit_exact_legacy() -> None:
    R, heights, ok, cos_w, ink = _make_parallel_sheets([-10.0, 10.0])
    out_legacy = project_charts_to_core_192(R, heights, ok, cos_w, ink, flat_vx=0.5, zero_vx=3.5)
    out_zero = project_charts_to_core_192(
        R, heights, ok, cos_w, ink, flat_vx=0.5, zero_vx=3.5, voronoi_margin_vx=0.0, voronoi_ramp_vx=0.0
    )
    assert torch.equal(out_legacy, out_zero)


def test_voronoi_prevents_tight_wrap_merge_and_preserves_centers_and_outer_flanks() -> None:
    # Two sheets pinched strictly 4.0 vx apart at z=-2.0 and z=+2.0 (bisector z=0.0).
    # margin=0.5, ramp=1.5 -> sheet centers at z=+-2.0 AND outer flanks (z=-4.5, +4.5) must NOT be dimmed!
    R, heights, ok, cos_w, ink = _make_parallel_sheets([-2.0, 2.0])
    out_unguarded = project_charts_to_core_192(R, heights, ok, cos_w, ink, flat_vx=0.5, zero_vx=4.0)
    out_voronoi = project_charts_to_core_192(
        R, heights, ok, cos_w, ink, flat_vx=0.5, zero_vx=4.0, voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5
    )
    # z=-0.5 (idx 95), z=+0.5 (idx 96): inside bisector margin -> exact 0.0!
    assert float(out_unguarded[95, 96, 96]) > 0.5
    assert float(out_voronoi[95, 96, 96]) == 0.0
    assert float(out_voronoi[96, 96, 96]) == 0.0

    # At z=-2.5 (idx 93, outer flank d1=0.5 from z=-2.0, d2=4.5 from z=+2.0): exact 1.0!
    assert float(out_voronoi[93, 96, 96]) == pytest.approx(1.0, abs=1e-6)
    assert float(out_voronoi[98, 96, 96]) == pytest.approx(1.0, abs=1e-6)
    # Deeper outer flank z=-3.5 (idx 92, d1=1.5): MUST equal unguarded (zero outer-flank dimming!)
    assert float(out_voronoi[92, 96, 96]) == pytest.approx(float(out_unguarded[92, 96, 96]), abs=1e-6)


def test_voronoi_cross_family_main_aux_and_fold_competition() -> None:
    # P1 #1a (missed rival): main=[-3], aux=[+3] -> bisector at z=0 MUST be exact 0.0!
    Rm, hm, okm, cm, inkm = _make_parallel_sheets([-3.0])
    Ra, ha, oka, ca, inka = _make_parallel_sheets([3.0])
    out_ma = project_charts_to_core_192(
        Rm, hm, okm, cm, inkm,
        aux_tuple=(Ra, ha, oka, ca, inka),
        flat_vx=0.5, zero_vx=4.0,
        voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5,
    )
    assert float(out_ma[95, 96, 96]) == 0.0
    assert float(out_ma[96, 96, 96]) == 0.0
    assert float(out_ma[93, 96, 96]) == pytest.approx(1.0, abs=1e-6)

    # P1 #1b (refilled gap): main=[-3, +3], aux=[-3], fold=[-3] -> aux & fold must NOT refill z=-0.5!
    Rm2, hm2, okm2, cm2, inkm2 = _make_parallel_sheets([-3.0, 3.0])
    out_refill = project_charts_to_core_192(
        Rm2, hm2, okm2, cm2, inkm2,
        aux_tuple=(Rm, hm, okm, cm, inkm),
        fold_tuple=(Rm, hm, okm, cm, inkm),
        flat_vx=0.5, zero_vx=4.0,
        voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5,
    )
    assert float(out_refill[95, 96, 96]) == 0.0
    assert float(out_refill[96, 96, 96]) == 0.0
    assert float(out_refill[93, 96, 96]) == pytest.approx(1.0, abs=1e-6)


def test_voronoi_tilted_45deg_and_three_sheet_stack() -> None:
    # Tilted 45-deg parallel sheets separated by 6.0 vx perpendicularly: z_perp in {-3, +3}
    Rt, ht, okt, ct, inkt = _make_tilted_sheets([-3.0, 3.0], angle_deg=45.0)
    out_t = project_charts_to_core_192(
        Rt, ht, okt, ct, inkt, flat_vx=0.5, zero_vx=4.0, voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5
    )
    # At (x=-0.5, y=0.5, z=-0.5) -> z - x == 0 -> exact bisector d1=d2=3.0 (unguarded kernel=0.1883, Voronoi=0.0!)
    out_t_un = project_charts_to_core_192(Rt, ht, okt, ct, inkt, flat_vx=0.5, zero_vx=4.0)
    assert float(out_t[95, 96, 95]) == 0.0
    assert float(out_t_un[95, 96, 95]) == pytest.approx(0.188255, abs=1e-3)

    # Three sheets at z=-6, 0, +6: BOTH bisectors z=-3 (idx 92/93) and z=+3 (idx 98/99) must be exact 0.0!
    R3, h3, ok3, c3, ink3 = _make_parallel_sheets([-6.0, 0.0, 6.0])
    out_3 = project_charts_to_core_192(
        R3, h3, ok3, c3, ink3, flat_vx=0.5, zero_vx=4.0, voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5
    )
    # z=-2.5 (idx 93): d1=2.5 (to 0), d2=3.5 (to -6) -> half_gap=0.5 <= margin -> 0.0
    assert float(out_3[93, 96, 96]) == 0.0
    assert float(out_3[98, 96, 96]) == 0.0
    # Center sheet at z=-0.5/+0.5 (idx 95/96): d1=0.5, d2=5.5 -> exact 1.0!
    assert float(out_3[95, 96, 96]) == pytest.approx(1.0, abs=1e-6)
    assert float(out_3[96, 96, 96]) == pytest.approx(1.0, abs=1e-6)


def test_voronoi_smooth_separation_ramp_and_duplicate_immunity() -> None:
    # P1 #4: separation ramp [2.5, 3.5] must be C^1-smooth (no discontinuity!) and ignore duplicates <= 2.5 vx.
    R_dup, h_dup, ok_dup, c_dup, ink_dup = _make_parallel_sheets([0.0, 0.5])
    out_dup = project_charts_to_core_192(
        R_dup, h_dup, ok_dup, c_dup, ink_dup, flat_vx=0.5, zero_vx=3.5, voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5
    )
    assert float(out_dup[95, 96, 96]) == pytest.approx(1.0, abs=1e-6)
    assert float(out_dup[96, 96, 96]) == pytest.approx(1.0, abs=1e-6)

    # Check continuity across sep in [2.5, 3.5] at bisector (d1 == d_rival == sep/2)
    seps = torch.tensor([2.5, 2.75, 3.0, 3.25, 3.5, 4.0])
    d_mid = 0.5 * seps
    g = voronoi_rival_gate(d_mid, d_mid, seps, margin_vx=0.5, ramp_vx=1.5, sep_lo_vx=2.5, sep_hi_vx=3.5)
    assert float(g[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(g[2]) == pytest.approx(0.5, abs=1e-6)
    assert float(g[4]) == pytest.approx(0.0, abs=1e-6)
    assert float(g[5]) == pytest.approx(0.0, abs=1e-6)
    assert bool((g[:-1] >= g[1:]).all().item())


def test_voronoi_fail_closed_validation_and_config_signature() -> None:
    # Direct-3D + Voronoi must fail closed (P1 #2)
    R, h, ok, c, ink = _make_parallel_sheets([0.0])
    ink_3d = torch.ones((1, 16, 224, 224), dtype=torch.float32)
    sign = torch.ones((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="Direct-3D"):
        project_charts_to_core_192(
            R, h, ok, c, ink, main_ink_3d=ink_3d, main_sign=sign,
            voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5,
        )

    # margin >= 0.5 * sep_lo must fail closed (P1 #3)
    with pytest.raises(ValueError, match="voronoi_margin_vx"):
        project_charts_to_core_192(
            R, h, ok, c, ink, voronoi_margin_vx=1.25, voronoi_ramp_vx=1.0, voronoi_sep_lo_vx=2.5
        )

    # Roster parsing + config_signature omission when disabled vs inclusion when enabled
    spec = {
        "name": "test_voronoi",
        "voronoi_margin_vx": 0.5,
        "voronoi_ramp_vx": 1.5,
        "voronoi_sep_lo_vx": 2.5,
        "voronoi_sep_hi_vx": 3.5,
        "backbones": [{"name": "b", "path": "dummy.safetensors", "weight": 1.0}],
    }
    parsed = parse_roster_spec(roster_json=spec, strict_aux_weights=False)
    assert parsed["predictor_cfg"]["voronoi_margin_vx"] == pytest.approx(0.5)
    assert parsed["predictor_cfg"]["voronoi_sep_lo_vx"] == pytest.approx(2.5)

    with pytest.raises(ValueError, match="voronoi_margin_vx"):
        parse_roster_spec(roster_json=dict(spec, voronoi_margin_vx=1.5), strict_aux_weights=False)

    # Verify config_signature omits keys at 0 and includes all 4 when active
    dummy_bb = BackboneEntry(name="d", family="nestor", model=torch.nn.Identity(), weight=1.0)
    pred_off = PeelFirstAutoFocus3DPredictor(m7=torch.nn.Identity(), atlas_model=None, backbones=[dummy_bb], device="cpu")
    sig_off = pred_off.config_signature()
    for k in ("voronoi_margin_vx", "voronoi_ramp_vx", "voronoi_sep_lo_vx", "voronoi_sep_hi_vx"):
        assert k not in sig_off
    pred_on = PeelFirstAutoFocus3DPredictor(
        m7=torch.nn.Identity(), atlas_model=None, backbones=[dummy_bb],
        voronoi_margin_vx=0.5, voronoi_ramp_vx=1.5, voronoi_sep_lo_vx=2.5, voronoi_sep_hi_vx=3.5,
        device="cpu",
    )
    sig_on = pred_on.config_signature()
    assert sig_on["voronoi_margin_vx"] == pytest.approx(0.5)
    assert sig_on["voronoi_ramp_vx"] == pytest.approx(1.5)
    assert sig_on["voronoi_sep_lo_vx"] == pytest.approx(2.5)
    assert sig_on["voronoi_sep_hi_vx"] == pytest.approx(3.5)

    # Legacy wrapper sanity
    g_w = voronoi_gap_gate(torch.tensor([0.0, 2.0, 3.0]), torch.tensor([10.0, 4.0, 3.0]), margin_vx=0.5, ramp_vx=1.5)
    assert float(g_w[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(g_w[2]) == pytest.approx(0.0, abs=1e-6)
