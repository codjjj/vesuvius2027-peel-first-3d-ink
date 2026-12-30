"""Unit tests for `extend_sheet_surfaces(extrap_clamp_vx=...)` crack-edge needle suppression."""
from __future__ import annotations

import torch

from vesuvius3d.geometry.sheet_peel import extend_sheet_surfaces


def test_extrap_clamp_preserves_intact_tilted_plane() -> None:
    n = 33
    m = 65
    t = torch.arange(n, dtype=torch.float32) - (n - 1) / 2.0
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    slope_x = 1.6
    slope_y = -0.8
    h = slope_x * xx + slope_y * yy
    sparse = torch.stack(
        [h, torch.full_like(h, slope_x), torch.full_like(h, slope_y), torch.ones_like(h)],
        dim=0,
    ).unsqueeze(0)
    scan = torch.zeros((n, n, m), dtype=torch.float32)
    z0, tr0 = extend_sheet_surfaces(sparse, scan, width=64, gate_meanshift=True, extrap_clamp_vx=0.0)
    zc, trc = extend_sheet_surfaces(sparse, scan, width=64, gate_meanshift=True, extrap_clamp_vx=3.5)
    # Strictly interior region (away from grid border truncation): exact zero bias on tilted plane!
    assert torch.allclose(z0[:, 18:-18, 18:-18], zc[:, 18:-18, 18:-18], atol=1e-4)
    assert torch.allclose(tr0, trc, atol=1e-6)


def test_extrap_clamp_kills_crack_edge_vertical_needle() -> None:
    n = 33
    m = 65
    sparse = torch.zeros((1, 4, n, n), dtype=torch.float32)
    # Solid flat sheet on left half (x < 14), steep crack-wall slope p=3.0 right at edge col x=13, empty crack on x >= 14
    sparse[0, 0, :, :14] = 0.0
    sparse[0, 3, :, :14] = 1.0
    sparse[0, 1, :, 13] = 3.0  # pathological crack-wall optical tangent blow-up
    scan = torch.zeros((n, n, m), dtype=torch.float32)

    z_raw, _ = extend_sheet_surfaces(sparse, scan, width=64, gate_meanshift=True, extrap_clamp_vx=0.0)
    z_clamped, _ = extend_sheet_surfaces(sparse, scan, width=64, gate_meanshift=True, extrap_clamp_vx=3.5)

    # Unclamped shoots way off into the crack (vertical needle > 6 vx); clamped stays within lim + 0.5 (bicubic/crest)!
    assert float(z_raw.abs().max().item()) > 6.0
    assert float(z_clamped.abs().max().item()) <= 4.0
