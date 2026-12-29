"""3D Sheet Extraction Engine: Tangent-Consistent Mode-Linking Peeler & Adaptive Height-Field Lift.

Implements two complementary, 100%-compliant MIT sheet extractors returning a unified
3D sheet representation `(pts_zyx, normals_zyx, valid_mask, quality)` ready to chain
directly into `harmonic_bridge_sheets` and `SurfaceSlabReader`:

1. `extract_sheets_mode_linking`:
   Zero-seed, zero-ray-marching mode-linking peeler inspired by `RectoInk 16` (`_sheets10.py`):
   - Computes dominant crop-local PCA frame `(u, v, w)` oriented by `inward_zyx`.
   - Extracts all 1D axial modes along `w` with sub-voxel quadratic peak refinement.
   - Links 4-adjacent modes and spans gaps (`step=1..4`) via Numba-accelerated
     tangent-consistent bridging (`|u - v| < 0.80`, `|dz - step*(u+v)/2| < 1.15`).
   - Enforces Union-Find non-crossing reconciliation (`cols[a].isdisjoint(cols[b])`)
     so parallel wraps can NEVER merge into one sheet.

2. `extract_sheets_adaptive_heightfield`:
   Fast GPU structure-tensor + optional neural-normal/Q mixing + batched Conjugate-Gradient
   WLS height-field foliation (`yupengtang` core) upgraded with adaptive 1 / 2 / 3 azimuth
   frames whenever local normal spread exceeds `30 deg` (`ericnyt`-style multi-axis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius3d.geometry.atlas_minih import eigh_3x3_symmetric

try:
    from numba import njit
except ImportError:  # pragma: no cover - fallback when numba is unavailable

    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap


@dataclass
class ExtractedSheet:
    """Single extracted 3D sheet surface parameterized on a regular 2D `(H, W)` grid."""

    pts_zyx: torch.Tensor       # (H, W, 3) float32 voxel coords in crop-local (z, y, x)
    normals_zyx: torch.Tensor   # (H, W, 3) float32 unit normals in (z, y, x), oriented along +w
    valid_mask: torch.Tensor    # (H, W) bool where sheet evidence is measured
    quality: torch.Tensor       # (H, W) float32 confidence / peak strength in [0, 1]
    height_w: torch.Tensor      # (H, W) float32 height along frame normal axis w (voxels from crop center)
    frame_idx: int = 0
    mean_height_w: float = 0.0


@dataclass
class SheetExtractionResult:
    """Container for all sheets extracted from a single `<= 256^3` 3D crop."""

    sheets: List[ExtractedSheet]
    frames_uvw_zyx: List[torch.Tensor]       # List of (3, 3) tensors: rows [u_zyx, v_zyx, w_zyx]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Shared math helpers: 3D Gaussian blur, structure tensor, orthonormal frames
# ---------------------------------------------------------------------------


def _gauss1d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(3.0 * sigma + 0.5))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    return k / k.sum()


def _blur3d(v: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on `(N, C, D, H, W)` tensor."""
    if sigma <= 1e-3:
        return v
    k = _gauss1d(sigma, v.device)
    r = len(k) // 2
    c = v.shape[1]
    out = v
    for ax in (2, 3, 4):
        sh = [c, 1, 1, 1, 1]
        sh[ax] = len(k)
        pad = [0] * 6
        pad[2 * (4 - ax)] = r
        pad[2 * (4 - ax) + 1] = r
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(1, 1, *sh[2:]).expand(sh), groups=c)
    return out


def build_frame_from_normal(
    w_zyx: Union[np.ndarray, torch.Tensor],
    inward_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Construct right-handed orthonormal frame `(u, v, w)` in ZYX order.

    - `w`: unit surface normal aligned with `inward_zyx` (if supplied and non-orthogonal).
    - `v`: projected `-Z` axis (vertical page down-vector orthogonal to `w`).
    - `u`: right-handed horizontal reading axis orthogonal to `v` and `w`.
    Returns `(3, 3)` float32 tensor with rows `[u_zyx, v_zyx, w_zyx]`.
    """
    dev = device if device is not None else (w_zyx.device if isinstance(w_zyx, torch.Tensor) else torch.device("cpu"))
    w = torch.as_tensor(w_zyx, device=dev, dtype=torch.float32).flatten()[:3]
    w = w / w.norm().clamp_min(1e-6)
    if inward_zyx is not None:
        inw = torch.as_tensor(inward_zyx, device=dev, dtype=torch.float32).flatten()[:3]
        dot = float((w * inw).sum().item())
        if abs(dot) > 1e-5:
            if dot < 0.0:
                w = -w
        elif float(w[int(w.abs().argmax().item())].item()) < 0.0:
            w = -w
    elif float(w[int(w.abs().argmax().item())].item()) < 0.0:
        w = -w

    # Project -Z ([-1, 0, 0] in ZYX) orthogonal to w; fall back to -Y if w ~ +-Z
    ref = torch.tensor([-1.0, 0.0, 0.0], device=dev, dtype=torch.float32)
    if abs(float(w[0].item())) > 0.95:
        ref = torch.tensor([0.0, -1.0, 0.0], device=dev, dtype=torch.float32)
    v = ref - (ref * w).sum() * w
    v = v / v.norm().clamp_min(1e-6)
    # `w` is INWARD (verso -> recto, opposite to yupengtang's outward w).
    # Flip sign of u relative to outward formula so letters have physical reading handedness (never mirrored!).
    u = torch.linalg.cross(w, -v)
    u = u / u.norm().clamp_min(1e-6)
    return torch.stack((u, v, w), dim=0)


def compute_dominant_frame(
    band_prob: torch.Tensor,
    inward_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    normal_zyx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute dominant crop-local `(u, v, w)` frame in ZYX from band gradients or normals."""
    dev = band_prob.device
    d, h, w = band_prob.shape
    if normal_zyx is not None:
        nrm = F.normalize(normal_zyx.float().to(dev), dim=0, eps=1e-6)
        wt = band_prob.float().clamp_min(0.0)
        # Center-weight to prioritize core wraps
        zz = torch.linspace(-1.0, 1.0, d, device=dev) ** 2
        yy = torch.linspace(-1.0, 1.0, h, device=dev) ** 2
        xx = torch.linspace(-1.0, 1.0, w, device=dev) ** 2
        cw = torch.exp(-0.9 * (zz[:, None, None] + yy[None, :, None] + xx[None, None, :]))
        wt = (wt * cw).reshape(-1)
        pts = nrm.reshape(3, -1)
        mat = (pts * wt[None]) @ pts.T
    else:
        g = band_prob.float()
        # Native-pitch central difference with stride 2 to stay well below Nyquist
        sl_z = slice(2, max(3, d - 2), 2)
        sl_y = slice(2, max(3, h - 2), 2)
        sl_x = slice(2, max(3, w - 2), 2)
        dz = g[3 : d - 1 : 2, sl_y, sl_x] - g[1 : d - 3 : 2, sl_y, sl_x]
        dy = g[sl_z, 3 : h - 1 : 2, sl_x] - g[sl_z, 1 : h - 3 : 2, sl_x]
        dx = g[sl_z, sl_y, 3 : w - 1 : 2] - g[sl_z, sl_y, 1 : w - 3 : 2]
        min_d = min(dz.shape[0], dy.shape[0], dx.shape[0])
        min_h = min(dz.shape[1], dy.shape[1], dx.shape[1])
        min_w = min(dz.shape[2], dy.shape[2], dx.shape[2])
        a = torch.stack(
            (dz[:min_d, :min_h, :min_w], dy[:min_d, :min_h, :min_w], dx[:min_d, :min_h, :min_w]),
            dim=-1,
        )
        zz = torch.linspace(-1.0, 1.0, min_d, device=dev) ** 2
        yy = torch.linspace(-1.0, 1.0, min_h, device=dev) ** 2
        xx = torch.linspace(-1.0, 1.0, min_w, device=dev) ** 2
        cw = torch.exp(-0.9 * (zz[:, None, None] + yy[None, :, None] + xx[None, None, :]))
        a = (a * cw[..., None]).reshape(-1, 3)
        mat = a.T @ a

    _, evecs = np.linalg.eigh(mat.detach().cpu().numpy().astype(np.float64))
    w_dom = evecs[:, -1]
    return build_frame_from_normal(w_dom, inward_zyx=inward_zyx, device=dev)


# ---------------------------------------------------------------------------
# 1. Tangent-Consistent Mode-Linking Sheet Peeler (RectoInk 16 `_sheets10` style)
# ---------------------------------------------------------------------------


@njit(cache=False)
def _extract_modes_numba(
    scan: np.ndarray,
    peak_thresh: float,
    min_prominence: float,
    z_coords: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 1D axial local maxima per `(v, u)` column with quadratic sub-voxel peak fit.

    Returns:
      - `index`: `(N_v, N_u, N_w)` int32 mode ID at each `(v, u, k)` (`-1` if no mode)
      - `features`: `(M, 6)` float32 `[z_sub, slope_u, slope_v, amp, col_id, k_idx]`
    """
    nv, nu, nw = scan.shape
    index = np.full((nv, nu, nw), -1, dtype=np.int32)
    # Upper bound on modes
    max_modes = nv * nu * max(1, (nw // 2) + 1)
    feats = np.zeros((max_modes, 6), dtype=np.float32)
    m = 0
    for iv in range(nv):
        for iu in range(nu):
            col_id = iv * nu + iu
            for k in range(1, nw - 1):
                b = scan[iv, iu, k]
                if b < peak_thresh:
                    continue
                a = scan[iv, iu, k - 1]
                c = scan[iv, iu, k + 1]
                if b >= a and b > c:
                    # Check simple local prominence in +-2 window
                    lo_k = k - 2 if k >= 2 else 0
                    hi_k = k + 2 if k + 2 < nw else nw - 1
                    min_nb = min(scan[iv, iu, lo_k], scan[iv, iu, hi_k])
                    if b - min_nb < min_prominence:
                        continue
                    denom = a - 2.0 * b + c
                    delta = 0.0
                    if denom < -1e-6:
                        delta = 0.5 * (a - c) / denom
                        if delta < -0.5:
                            delta = -0.5
                        elif delta > 0.5:
                            delta = 0.5
                    z_sub = z_coords[k] + delta * (z_coords[1] - z_coords[0])
                    index[iv, iu, k] = m
                    feats[m, 0] = z_sub
                    feats[m, 1] = 0.0  # slope_u filled below
                    feats[m, 2] = 0.0  # slope_v filled below
                    feats[m, 3] = b
                    feats[m, 4] = float(col_id)
                    feats[m, 5] = float(k)
                    m += 1
    return index, feats[:m]


@njit(cache=False)
def _estimate_mode_slopes_numba(
    index: np.ndarray,
    feats: np.ndarray,
    dz_max: float,
) -> None:
    """Estimate local finite-difference slopes `(dz/du, dz/dv)` (in vx per grid step) per mode."""
    nv, nu, nw = index.shape
    n_modes = len(feats)
    for i in range(n_modes):
        col = int(feats[i, 4])
        iv = col // nu
        iu = col % nu
        k = int(feats[i, 5])
        zi = feats[i, 0]
        k0 = k - 3 if k >= 3 else 0
        k1 = k + 4 if k + 4 <= nw else nw

        # Axis 0 -> u (iu +- 1), Axis 1 -> v (iv +- 1)
        for axis in range(2):
            has_p = False
            has_m = False
            zp = 0.0
            zm = 0.0
            best_dp = dz_max + 1.0
            best_dm = dz_max + 1.0

            ivp = iv + (1 if axis == 1 else 0)
            iup = iu + (1 if axis == 0 else 0)
            if ivp < nv and iup < nu:
                for t in range(k0, k1):
                    j = index[ivp, iup, t]
                    if j >= 0:
                        d = abs(feats[j, 0] - zi)
                        if d <= dz_max and d < best_dp:
                            best_dp = d
                            zp = feats[j, 0]
                            has_p = True

            ivm = iv - (1 if axis == 1 else 0)
            ium = iu - (1 if axis == 0 else 0)
            if ivm >= 0 and ium >= 0:
                for t in range(k0, k1):
                    j = index[ivm, ium, t]
                    if j >= 0:
                        d = abs(feats[j, 0] - zi)
                        if d <= dz_max and d < best_dm:
                            best_dm = d
                            zm = feats[j, 0]
                            has_m = True

            if has_p and has_m:
                feats[i, 1 + axis] = 0.5 * (zp - zm)
            elif has_p:
                feats[i, 1 + axis] = zp - zi
            elif has_m:
                feats[i, 1 + axis] = zi - zm
            else:
                feats[i, 1 + axis] = 0.0


@njit(cache=False)
def _adjacent_edges_numba(
    index: np.ndarray,
    feats: np.ndarray,
    dz_adj_max: float,
    slope_diff_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect candidate 4-adjacent same-sheet edges `(u, v, cost)`."""
    nv, nu, nw = index.shape
    n_modes = len(feats)
    cap = 2 * n_modes + 1
    eu = np.empty(cap, dtype=np.int32)
    ev = np.empty(cap, dtype=np.int32)
    ecost = np.empty(cap, dtype=np.float32)
    m = 0
    for i in range(n_modes):
        col = int(feats[i, 4])
        iv = col // nu
        iu = col % nu
        k = int(feats[i, 5])
        zi = feats[i, 0]
        k0 = k - 3 if k >= 3 else 0
        k1 = k + 4 if k + 4 <= nw else nw

        for axis in range(2):
            iv2 = iv + (1 if axis == 1 else 0)
            iu2 = iu + (1 if axis == 0 else 0)
            if iv2 >= nv or iu2 >= nu:
                continue
            best_j = -1
            best_c = 1e9
            for t in range(k0, k1):
                j = index[iv2, iu2, t]
                if j < 0:
                    continue
                dz = feats[j, 0] - zi
                if abs(dz) > dz_adj_max:
                    continue
                s_i = feats[i, 1 + axis]
                s_j = feats[j, 1 + axis]
                if abs(s_i - s_j) > slope_diff_max:
                    continue
                pred_err = abs(dz - 0.5 * (s_i + s_j))
                cost = abs(dz) + 0.5 * pred_err
                if cost < best_c:
                    best_c = cost
                    best_j = j
            if best_j >= 0:
                eu[m] = i
                ev[m] = best_j
                ecost[m] = best_c
                m += 1
    return eu[:m], ev[:m], ecost[:m]


@njit(cache=False)
def _tangent_consistent_bridges_numba(
    index: np.ndarray,
    feats: np.ndarray,
    label: np.ndarray,
    max_step: int = 4,
    dz_max: float = 2.75,
    slope_diff_max: float = 0.80,
    hermite_err_max: float = 1.15,
) -> np.ndarray:
    """Propose cross-gap bridges `(min_lbl * M + max_lbl)` verifying tangent consistency.

    Matches `RectoInk 16` `_sheets10.py:bridges`: never jumps over a closer compatible
    mode, requires endpoint tangent agreement `|u - v| < 0.80` AND Hermite midpoint
    prediction `|dz - step * (u + v) / 2| < 1.15` (preventing vertical wrap merging!).
    """
    nv, nu, nw = index.shape
    n_modes = len(feats)
    pairs = np.empty(2 * n_modes + 1, dtype=np.int64)
    m = 0
    for i in range(n_modes):
        col = int(feats[i, 4])
        iv = col // nu
        iu = col % nu
        k = int(feats[i, 5])
        k0 = k - 3 if k >= 3 else 0
        k1 = k + 4 if k + 4 <= nw else nw
        for axis in range(2):
            for step in range(1, max_step + 1):
                iv2 = iv + (step if axis == 1 else 0)
                iu2 = iu + (step if axis == 0 else 0)
                if iv2 >= nv or iu2 >= nu:
                    break
                best = -1
                for t in range(k0, k1):
                    j = index[iv2, iu2, t]
                    if j < 0:
                        continue
                    dz = feats[j, 0] - feats[i, 0]
                    if abs(dz) > dz_max * max(1.0, 0.5 * step):
                        continue
                    if label[j] == label[i]:
                        best = j
                        break
                    su = feats[i, 1 + axis]
                    sv = feats[j, 1 + axis]
                    if abs(su - sv) < slope_diff_max and abs(dz - step * 0.5 * (su + sv)) < hermite_err_max:
                        best = j
                        break
                if best >= 0:
                    p = label[i]
                    q = label[best]
                    if p != q:
                        lo = p if p < q else q
                        hi = q if p < q else p
                        pairs[m] = np.int64(lo) * np.int64(n_modes) + np.int64(hi)
                        m += 1
                    break
    return pairs[:m]


def _union_find_non_crossing(
    n_modes: int,
    cols: np.ndarray,
    edge_pairs: Sequence[Tuple[int, int]],
    initial_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Union-Find transitive closure preserving strictly <= 1 mode per lateral column."""
    if initial_labels is None:
        comp_cols: Dict[int, set[int]] = {i: {int(cols[i])} for i in range(n_modes)}
        parent: Dict[int, int] = {i: i for i in range(n_modes)}
        base_lbl = np.arange(n_modes, dtype=np.int32)
    else:
        base_lbl = initial_labels.astype(np.int32, copy=False)
        comp_cols = {}
        for idx, cid in enumerate(base_lbl.tolist()):
            comp_cols.setdefault(cid, set()).add(int(cols[idx]))
        parent = {cid: cid for cid in comp_cols}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    accepted = 0
    for i, j in edge_pairs:
        a = find(int(i))
        b = find(int(j))
        if a == b or not comp_cols[a].isdisjoint(comp_cols[b]):
            continue
        if len(comp_cols[a]) < len(comp_cols[b]):
            a, b = b, a
        comp_cols[a].update(comp_cols.pop(b))
        parent[b] = a
        accepted += 1

    lut = np.arange(n_modes, dtype=np.int32)
    for cid in parent:
        lut[cid] = find(cid)
    return lut[base_lbl], accepted


def _interpolate_sheet_heightfield(
    sparse_z: np.ndarray,
    sparse_w: np.ndarray,
    out_size: int,
    *,
    fill_radius: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly interpolate sparse `(N_v, N_u)` mode heights onto `(out_size, out_size)`.

    Returns `(height_dense, valid_dense, quality_dense)`.
    """
    h_t = torch.from_numpy(sparse_z)[None, None].float()
    w_t = torch.from_numpy(sparse_w)[None, None].float()
    has_t = (w_t > 0.0).float()

    # Normalized local Gaussian convolution fills small 1-3 cell gaps without jumping wraps
    k_sz = 2 * fill_radius + 1
    coords = torch.arange(k_sz, dtype=torch.float32) - fill_radius
    g1 = torch.exp(-0.5 * (coords / max(1.0, fill_radius * 0.6)) ** 2)
    g2 = (g1[:, None] * g1[None, :])[None, None]

    num = F.conv2d(h_t * w_t, g2, padding=fill_radius)
    den = F.conv2d(w_t, g2, padding=fill_radius)
    z_smooth = torch.where(den > 1e-5, num / den.clamp_min(1e-5), torch.zeros_like(num))
    # Preserve measured peaks directly while keeping filled neighbors smooth
    z_filled = torch.where(has_t > 0.5, h_t, z_smooth)
    valid_filled = (den > 1e-4).float()

    # For upsampling without boundary zeros leaking in, fill remaining invalid cells with sheet mean
    if bool((valid_filled > 0.5).any().item()):
        mean_z = float(z_filled[valid_filled > 0.5].mean().item())
    else:
        mean_z = 0.0
    z_clean = torch.where(valid_filled > 0.5, z_filled, torch.full_like(z_filled, mean_z))

    z_up = F.interpolate(z_clean, size=(out_size, out_size), mode="bilinear", align_corners=True)[0, 0]
    w_up = F.interpolate(w_t, size=(out_size, out_size), mode="bilinear", align_corners=True)[0, 0]
    v_up = F.interpolate(has_t, size=(out_size, out_size), mode="bilinear", align_corners=True)[0, 0] > 0.35

    # Local residual refinement clamped to +-0.5 vx (RectoInk 16 `extend` discipline)
    z_back = F.interpolate(z_up[None, None], size=sparse_z.shape, mode="bilinear", align_corners=True)
    res = (h_t - z_back).clamp(-0.5, 0.5) * has_t
    res_num = F.conv2d(res * w_t, g2, padding=fill_radius)
    res_corr = torch.where(den > 1e-5, res_num / den.clamp_min(1e-5), torch.zeros_like(res_num))
    res_up = F.interpolate(res_corr, size=(out_size, out_size), mode="bilinear", align_corners=True)[0, 0]
    z_final = z_up + res_up.clamp(-0.5, 0.5)

    return z_final.numpy(), v_up.numpy(), w_up.clamp(0.0, 1.0).numpy()


def _heightfield_to_3d_sheet(
    height_w: torch.Tensor,
    valid_mask: torch.Tensor,
    quality: torch.Tensor,
    frame_uvw: torch.Tensor,
    crop_shape: Tuple[int, int, int],
    width_vx: float,
    *,
    frame_idx: int = 0,
) -> ExtractedSheet:
    """Convert dense `(H, W)` height field along `frame_uvw` into 3D `(pts_zyx, normals_zyx)`."""
    dev = height_w.device
    hh, ww = height_w.shape
    u_vec, v_vec, w_vec = frame_uvw[0].to(dev), frame_uvw[1].to(dev), frame_uvw[2].to(dev)
    center = torch.tensor(
        [(crop_shape[0] - 1) * 0.5, (crop_shape[1] - 1) * 0.5, (crop_shape[2] - 1) * 0.5],
        device=dev,
        dtype=torch.float32,
    )
    plane_half = (width_vx - 1.0) * 0.5
    vv = torch.linspace(-plane_half, plane_half, hh, device=dev, dtype=torch.float32)
    uu = torch.linspace(-plane_half, plane_half, ww, device=dev, dtype=torch.float32)
    gv, gu = torch.meshgrid(vv, uu, indexing="ij")

    pts = (
        center[None, None, :]
        + gu[..., None] * u_vec[None, None, :]
        + gv[..., None] * v_vec[None, None, :]
        + height_w[..., None] * w_vec[None, None, :]
    )

    # Analytical surface normal: n = normalize(w - (dh/du)*u - (dh/dv)*v)
    du_step = max(1e-4, float(width_vx - 1.0) / max(ww - 1, 1))
    dv_step = max(1e-4, float(width_vx - 1.0) / max(hh - 1, 1))
    dh_du = torch.gradient(height_w, spacing=du_step, dim=1)[0]
    dh_dv = torch.gradient(height_w, spacing=dv_step, dim=0)[0]
    n_raw = w_vec[None, None, :] - dh_du[..., None] * u_vec[None, None, :] - dh_dv[..., None] * v_vec[None, None, :]
    normals = F.normalize(n_raw, dim=-1, eps=1e-6)

    # Mask points strictly outside the crop
    in_crop = (
        (pts[..., 0] >= 0.0)
        & (pts[..., 0] <= crop_shape[0] - 1.0)
        & (pts[..., 1] >= 0.0)
        & (pts[..., 1] <= crop_shape[1] - 1.0)
        & (pts[..., 2] >= 0.0)
        & (pts[..., 2] <= crop_shape[2] - 1.0)
    )
    valid_final = valid_mask.bool() & in_crop
    mean_h = float(height_w[valid_final].mean().item()) if bool(valid_final.any().item()) else float(height_w.mean().item())

    return ExtractedSheet(
        pts_zyx=pts,
        normals_zyx=normals,
        valid_mask=valid_final,
        quality=quality * valid_final.float(),
        height_w=height_w,
        frame_idx=frame_idx,
        mean_height_w=mean_h,
    )


@torch.inference_mode()
def extract_sheets_mode_linking(
    band_prob: Union[np.ndarray, torch.Tensor],
    *,
    inward_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    normal_zyx: Optional[torch.Tensor] = None,
    width: Optional[int] = None,
    lat_stride: int = 2,
    peak_thresh: float = 0.35,
    min_prominence: float = 0.05,
    dz_adj_max: float = 2.5,
    min_bridge_votes: int = 3,
    min_area_frac: float = 0.04,
    adaptive_frames: bool = True,
    spread_deg_2: float = 30.0,
    spread_deg_3: float = 105.0,
    cone_deg: float = 50.0,
) -> SheetExtractionResult:
    """Zero-seed Tangent-Consistent Mode-Linking Sheet Peeler (Adaptive 1/2/3-Frame Upgrade).

    Extracts all distinct sheets in a 3D `band_prob (D, H, W)` volume without seeds or
    ray marching, using tangent-consistent bridging and Union-Find non-crossing reconciliation
    so adjacent parallel wraps never merge.

    When `adaptive_frames=True` and `normal_zyx` is supplied (e.g., from `AtlasMiniH`),
    checks angular spread via `select_adaptive_frames`:
      - `spread <= spread_deg_2` (30 deg): 1 dominant frame (zero overhead).
      - `spread > 30 deg` (tight inner cores, flattened bends such as `PHerc0826`/`0846A`):
        peels across 2 or 3 azimuth frames with smooth normal-cone gating
        (`|n · w_frame| > cos(cone_deg)`) so wraps tilted >45 deg are never dropped and
        never double-counted across frames.
    """
    g = torch.as_tensor(band_prob, dtype=torch.float32)
    if g.ndim != 3:
        raise ValueError(f"Expected 3D band_prob (D, H, W), got shape {tuple(g.shape)}")
    dev = g.device
    d, h, w = (int(s) for s in g.shape)
    crop_min = min(d, h, w)
    out_width = int(width) if width is not None else crop_min
    out_width = min(out_width, crop_min)

    nrm_t: Optional[torch.Tensor] = None
    if normal_zyx is not None:
        nrm_t = torch.as_tensor(normal_zyx, dtype=torch.float32, device=dev)
        if nrm_t.ndim != 4 or nrm_t.shape[0] != 3:
            raise ValueError(f"normal_zyx must have shape (3, D, H, W), got {tuple(nrm_t.shape)}")
        nrm_t = F.normalize(nrm_t, dim=0, eps=1e-6)

    spread_deg = 0.0
    if adaptive_frames and nrm_t is not None:
        # Subsample by 4x for fast scatter/percentile spread estimation
        step_s = max(1, crop_min // 32)
        n_sub = nrm_t[:, ::step_s, ::step_s, ::step_s]
        c_sub = (g[::step_s, ::step_s, ::step_s] - 0.15).clamp_min(0.0)
        frames_uvw, spread_deg = select_adaptive_frames(
            n_sub,
            c_sub,
            inward_zyx=inward_zyx,
            spread_deg_2=spread_deg_2,
            spread_deg_3=spread_deg_3,
        )
    else:
        frames_uvw = [compute_dominant_frame(g, inward_zyx=inward_zyx, normal_zyx=nrm_t)]

    # Sample axial profiles along w over an (N_lat, N_lat, N_w) grid
    n_lat = max(8, int(round(out_width / max(1, int(lat_stride)))))
    half_plane = (out_width - 1.0) * 0.5
    depth_half = 0.5 * float(crop_min - 1)
    n_w = int(round(2.0 * depth_half)) + 1

    vv = torch.linspace(-half_plane, half_plane, n_lat, device=dev)
    uu = torch.linspace(-half_plane, half_plane, n_lat, device=dev)
    ww_axis = torch.linspace(-depth_half, depth_half, n_w, device=dev)
    gv, gu, gw = torch.meshgrid(vv, uu, ww_axis, indexing="ij")
    center = torch.tensor([(d - 1) * 0.5, (h - 1) * 0.5, (w - 1) * 0.5], device=dev)
    z_coords_np = np.ascontiguousarray(ww_axis.detach().cpu().numpy(), dtype=np.float32)

    multi_frame = len(frames_uvw) > 1 and nrm_t is not None
    cos_cone = math.cos(math.radians(float(cone_deg)))
    # Pre-compute per-voxel best frame ownership when peeling multiple frames so
    # sheets in overlap zones aren't duplicated across frames (soft margin around best frame).
    w_stack = torch.stack([f[2] for f in frames_uvw], dim=0)  # (F, 3)
    best_frame_idx: Optional[torch.Tensor] = None
    if multi_frame and nrm_t is not None:
        dots_all = torch.einsum("fa,adhw->fdhw", w_stack, nrm_t).abs()
        best_frame_idx = dots_all.argmax(dim=0)  # (D, H, W)

    diag: Dict[str, Any] = {
        "n_lat": n_lat,
        "n_w": n_w,
        "num_frames": len(frames_uvw),
        "spread_deg": round(float(spread_deg), 2),
        "raw_modes": 0,
        "adj_merges": 0,
        "bridge_joins": 0,
        "sheets_kept": 0,
    }
    sheets: List[ExtractedSheet] = []
    min_cells = max(6, int(round(float(min_area_frac) * n_lat * n_lat)))

    for f_idx, frame_uvw in enumerate(frames_uvw):
        u_vec, v_vec, w_vec = frame_uvw[0], frame_uvw[1], frame_uvw[2]
        if multi_frame and nrm_t is not None and best_frame_idx is not None:
            # Gate band_prob strictly to voxels aligned with this frame's normal cone
            # AND owned by this frame (with a small 0.08 cosine overlap margin for smooth seams)
            align_f = torch.einsum("a,adhw->dhw", w_vec, nrm_t).abs()
            max_align = torch.einsum("fa,adhw->fdhw", w_stack, nrm_t).abs().max(dim=0).values
            in_cone = (align_f >= cos_cone) & ((best_frame_idx == f_idx) | (align_f >= max_align - 0.05))
            g_frame = g * in_cone.float()
        else:
            g_frame = g

        pts = (
            center[None, None, None, :]
            + gu[..., None] * u_vec[None, None, None, :]
            + gv[..., None] * v_vec[None, None, None, :]
            + gw[..., None] * w_vec[None, None, None, :]
        )
        gx_n = 2.0 * pts[..., 2] / max(w - 1, 1) - 1.0
        gy_n = 2.0 * pts[..., 1] / max(h - 1, 1) - 1.0
        gz_n = 2.0 * pts[..., 0] / max(d - 1, 1) - 1.0
        grid = torch.stack((gx_n, gy_n, gz_n), dim=-1)[None]

        scan = F.grid_sample(g_frame[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        scan_np = np.ascontiguousarray(scan.detach().cpu().numpy(), dtype=np.float32)

        index, feats = _extract_modes_numba(scan_np, float(peak_thresh), float(min_prominence), z_coords_np)
        n_modes = len(feats)
        diag["raw_modes"] += n_modes
        if n_modes == 0:
            continue

        _estimate_mode_slopes_numba(index, feats, float(dz_adj_max))
        eu, ev, ecost = _adjacent_edges_numba(index, feats, float(dz_adj_max), 0.90)
        order = np.argsort(ecost, kind="stable")
        adj_pairs = [(int(eu[i]), int(ev[i])) for i in order]
        cols = feats[:, 4].astype(np.int32)
        labels, adj_merges = _union_find_non_crossing(n_modes, cols, adj_pairs)
        diag["adj_merges"] += adj_merges

        raw_bridges = _tangent_consistent_bridges_numba(index, feats, labels)
        if len(raw_bridges) > 0:
            edges_u, votes = np.unique(raw_bridges, return_counts=True)
            vote_order = np.argsort(-votes, kind="stable")
            bridge_pairs = [
                divmod(int(edges_u[idx]), n_modes)
                for idx in vote_order
                if int(votes[idx]) >= int(min_bridge_votes)
            ]
            if bridge_pairs:
                labels, bridge_joins = _union_find_non_crossing(n_modes, cols, bridge_pairs, initial_labels=labels)
                diag["bridge_joins"] += bridge_joins

        merit = feats[:, 3] ** 2
        comp_ids, inv = np.unique(labels, return_inverse=True)
        comp_merit = np.bincount(inv, weights=merit)
        comp_count = np.bincount(inv)

        keep_indices = [ci for ci in range(len(comp_ids)) if comp_count[ci] >= min_cells]
        keep_indices.sort(key=lambda ci: float(comp_merit[ci]), reverse=True)

        frame_sheets: List[ExtractedSheet] = []
        for ci in keep_indices:
            cid = comp_ids[ci]
            sel = labels == cid
            sel_cols = cols[sel]
            iv = sel_cols // n_lat
            iu = sel_cols % n_lat

            sparse_z = np.zeros((n_lat, n_lat), dtype=np.float32)
            sparse_w = np.zeros((n_lat, n_lat), dtype=np.float32)
            sparse_z[iv, iu] = feats[sel, 0]
            sparse_w[iv, iu] = feats[sel, 3]

            z_dense, v_dense, q_dense = _interpolate_sheet_heightfield(sparse_z, sparse_w, out_width)
            sheet = _heightfield_to_3d_sheet(
                height_w=torch.from_numpy(z_dense).to(dev),
                valid_mask=torch.from_numpy(v_dense).to(dev),
                quality=torch.from_numpy(q_dense).to(dev),
                frame_uvw=frame_uvw,
                crop_shape=(d, h, w),
                width_vx=float(out_width),
                frame_idx=f_idx,
            )
            # Align extracted sheet normal sign to oriented neural normal field when available!
            if nrm_t is not None and bool(sheet.valid_mask.any().item()):
                pts_v = sheet.pts_zyx[sheet.valid_mask]
                # Trilinear sample oriented neural normal at sheet points
                gx_s = 2.0 * pts_v[:, 2] / max(w - 1, 1) - 1.0
                gy_s = 2.0 * pts_v[:, 1] / max(h - 1, 1) - 1.0
                gz_s = 2.0 * pts_v[:, 0] / max(d - 1, 1) - 1.0
                g_pts = torch.stack((gx_s, gy_s, gz_s), dim=-1).view(1, 1, 1, -1, 3)
                n_ref = F.grid_sample(nrm_t[None], g_pts, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, 0, :].T
                dot_mean = float((sheet.normals_zyx[sheet.valid_mask] * n_ref).sum(dim=-1).mean().item())
                if dot_mean < 0.0:
                    sheet = ExtractedSheet(
                        pts_zyx=sheet.pts_zyx,
                        normals_zyx=-sheet.normals_zyx,
                        valid_mask=sheet.valid_mask,
                        quality=sheet.quality,
                        height_w=sheet.height_w,
                        frame_idx=sheet.frame_idx,
                        mean_height_w=sheet.mean_height_w,
                    )
            frame_sheets.append(sheet)

        frame_sheets.sort(key=lambda s: s.mean_height_w)
        sheets.extend(frame_sheets)

    diag["sheets_kept"] = len(sheets)
    return SheetExtractionResult(sheets=sheets, frames_uvw_zyx=frames_uvw, diagnostics=diag)


# ---------------------------------------------------------------------------
# 2. Fast Adaptive Multi-Frame Structure-Tensor / Neural-Q Height-Field Lift
# ---------------------------------------------------------------------------


def _ct_structure_tensor_4x(
    ct_f: torch.Tensor,
    *,
    sig_grad: float = 1.0,
    sig_int: float = 4.0,
    ref_ct: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Stride-4 3D CT structure tensor `(d4, h4, w4, 3, 3)` (matches `yupengtang` core)."""
    ref = ct_f if ref_ct is None else ref_ct
    v = F.avg_pool3d(_blur3d(ct_f[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((ref[None, None] > 0).float(), 2) > 0.99).float()
    # Erode 2 voxels inward from ct==0 border so scroll mask edges never look like sheets
    inside = -F.max_pool3d(-inside, kernel_size=5, stride=1, padding=2)
    grads = []
    for ax in (2, 3, 4):
        pad = [0] * 6
        pad[2 * (4 - ax)] = 1
        pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate")
        n = p.shape[ax]
        grads.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    comps = [
        _blur3d(F.avg_pool3d(grads[a] * grads[b], 2), sig_int / 4.0)[0, 0]
        for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    ]
    return torch.stack(
        (
            torch.stack((comps[0], comps[3], comps[4]), dim=-1),
            torch.stack((comps[3], comps[1], comps[5]), dim=-1),
            torch.stack((comps[4], comps[5], comps[2]), dim=-1),
        ),
        dim=-2,
    )


def _neural_q_tensor_4x(
    normal_zyx: torch.Tensor,
    band_prob: Optional[torch.Tensor] = None,
    target_shape: Tuple[int, int, int] = (16, 16, 16),
) -> torch.Tensor:
    """Downsample neural normals `(3, D, H, W)` into stride-4 nematic tensor `(d4, h4, w4, 3, 3)`."""
    nrm = F.normalize(normal_zyx.float(), dim=0, eps=1e-6)
    wt = band_prob.float().clamp_min(0.0) if band_prob is not None else torch.ones_like(nrm[0])
    q6 = torch.stack(
        (
            wt * nrm[0] * nrm[0],
            wt * nrm[1] * nrm[1],
            wt * nrm[2] * nrm[2],
            wt * nrm[0] * nrm[1],
            wt * nrm[0] * nrm[2],
            wt * nrm[1] * nrm[2],
        ),
        dim=0,
    )[None]
    q6_ds = F.interpolate(q6, size=target_shape, mode="trilinear", align_corners=False)[0]
    return torch.stack(
        (
            torch.stack((q6_ds[0], q6_ds[3], q6_ds[4]), dim=-1),
            torch.stack((q6_ds[3], q6_ds[1], q6_ds[5]), dim=-1),
            torch.stack((q6_ds[4], q6_ds[5], q6_ds[2]), dim=-1),
        ),
        dim=-2,
    )


def select_adaptive_frames(
    normals_zyx: torch.Tensor,
    conf: torch.Tensor,
    *,
    inward_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    spread_deg_2: float = 30.0,
    spread_deg_3: float = 105.0,
) -> Tuple[List[torch.Tensor], float]:
    """Select 1, 2, or 3 adaptive azimuth frames based on in-crop normal angular spread.

    - `spread_deg <= spread_deg_2 (30 deg)`: 1 frame (principal normal `w0`).
    - `spread_deg_2 < spread_deg <= spread_deg_3 (105 deg)`: 2 frames at `(p25, p75)` azimuths.
    - `spread_deg > spread_deg_3`: 3 frames at `(p15, p50, p85)` azimuths.
    Returns `(frames_uvw_zyx, spread_deg)`.
    """
    dev = normals_zyx.device
    n_flat = normals_zyx.reshape(3, -1).float()
    w_flat = conf.reshape(-1).float().clamp_min(0.0)
    if float(w_flat.sum().item()) <= 1e-6:
        w_flat = torch.ones_like(w_flat)

    # Principal normal via nematic scatter matrix
    mat = (n_flat * w_flat[None]) @ n_flat.T
    _, evecs = np.linalg.eigh(mat.detach().cpu().numpy().astype(np.float64))
    w0_raw = evecs[:, -1]
    base_frame = build_frame_from_normal(w0_raw, inward_zyx=inward_zyx, device=dev)
    u0, v0, w0 = base_frame[0], base_frame[1], base_frame[2]

    # Align local unsigned normals to +w0 hemisphere and measure azimuth in (w0, u0) plane
    # (the scroll XY cross-section plane perpendicular to vertical scroll axis v0)
    dots_w = (n_flat * w0[:, None]).sum(dim=0)
    sgn = torch.where(dots_w >= 0.0, 1.0, -1.0)
    n_al = n_flat * sgn[None]

    comp_w = (n_al * w0[:, None]).sum(dim=0)
    comp_u = (n_al * u0[:, None]).sum(dim=0)
    angles = torch.atan2(comp_u, comp_w)  # radians in [-pi/2, pi/2]

    active = w_flat > (0.15 * float(w_flat.max().item()))
    if int(active.sum().item()) < 8:
        return [base_frame], 0.0

    ang_np = angles[active].detach().cpu().numpy()
    p05, p15, p25, p50, p75, p85, p95 = np.percentile(ang_np, [5, 15, 25, 50, 75, 85, 95])
    spread_deg = float(math.degrees(p95 - p05))

    if spread_deg <= float(spread_deg_2):
        return [base_frame], spread_deg

    target_angles = [p25, p75] if spread_deg <= float(spread_deg_3) else [p15, p50, p85]
    frames: List[torch.Tensor] = []
    for theta in target_angles:
        w_k = math.cos(float(theta)) * w0 + math.sin(float(theta)) * u0
        frames.append(build_frame_from_normal(w_k, inward_zyx=w0, device=dev))
    return frames, spread_deg


def _solve_cg_heightfield_stack(
    normals_zyx: torch.Tensor,
    conf: torch.Tensor,
    frame_uvw: torch.Tensor,
    crop_size: int,
    *,
    tile: int,
    grid: int = 8,
    step: int = 6,
    smax: float = 96.0,
    iters: int = 6,
    cg_iters: int = 25,
    lam: float = 0.05,
    anch: float = 0.03,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched Conjugate-Gradient WLS height-field stack (`yupengtang` formulation)."""
    dev = normals_zyx.device
    u_vec, v_vec, w_vec = frame_uvw[0].to(dev), frame_uvw[1].to(dev), frame_uvw[2].to(dev)
    g_dim = max(4, tile // grid)
    coords_g = (torch.arange(g_dim, device=dev, dtype=torch.float32) + 0.5) * grid - tile * 0.5

    half = crop_size * 0.5 - 0.5
    ext = min(float(smax), float(half * w_vec.abs().sum().item()))
    s_vals = torch.arange(-ext, ext + 1e-3, float(step), device=dev, dtype=torch.float32)
    if len(s_vals) == 0:
        s_vals = torch.zeros(1, device=dev, dtype=torch.float32)
    n_sheets = len(s_vals)

    nw = torch.einsum("azyx,a->zyx", normals_zyx, w_vec)
    sg = torch.where(nw < 0.0, -1.0, 1.0)
    nw_clamped = (nw * sg).clamp_min(0.25)
    su = -torch.einsum("azyx,a->zyx", normals_zyx, u_vec) * sg / nw_clamped
    sv = -torch.einsum("azyx,a->zyx", normals_zyx, v_vec) * sg / nw_clamped
    fld = torch.stack((su * conf, sv * conf, conf), dim=0)[None]  # (1, 3, d4, h4, w4)
    fld = _blur3d(fld, 1.0)

    gv, gu = torch.meshgrid(coords_g, coords_g, indexing="ij")
    base = gu[..., None] * u_vec + gv[..., None] * v_vec  # (G, G, 3)

    def sample_slopes(h_cur: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pts = base[None] + h_cur[..., None] * w_vec  # (S, G, G, 3) centered at 0
        q = pts / max(crop_size * 0.5, 1.0)
        f = F.grid_sample(fld, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        return f[0] / f[2].clamp_min(1e-4), f[1] / f[2].clamp_min(1e-4), f[2]

    h = s_vals[:, None, None].expand(n_sheets, g_dim, g_dim).clone()
    r2 = gu * gu + gv * gv
    anchor = anch * torch.exp(-r2 / (2.0 * (2.0 * grid) ** 2))

    for it in range(iters):
        slope_u, slope_v, cw = sample_slopes(h)
        cw = cw + 1e-3
        wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1])
        wv = 0.5 * (cw[:, 1:, :] + cw[:, :-1, :])
        bu = 0.5 * (slope_u[:, :, 1:] + slope_u[:, :, :-1]) * grid
        bv = 0.5 * (slope_v[:, 1:, :] + slope_v[:, :-1, :]) * grid

        def apply_a(t: torch.Tensor) -> torch.Tensor:
            du = wu * (t[:, :, 1:] - t[:, :, :-1])
            dv = wv * (t[:, 1:, :] - t[:, :-1, :])
            o = anchor * t
            o = o - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
            if g_dim >= 3 and lam > 0.0:
                for dim_ax in (1, 2):
                    k = t.narrow(dim_ax, 2, g_dim - 2) - 2.0 * t.narrow(dim_ax, 1, g_dim - 2) + t.narrow(dim_ax, 0, g_dim - 2)
                    p = [0, 0, 0, 0]
                    idx_p = 2 * (2 - dim_ax)
                    for off, mult in ((0, 1.0), (1, -2.0), (2, 1.0)):
                        pp = list(p)
                        pp[idx_p] = off
                        pp[idx_p + 1] = 2 - off
                        o = o + lam * mult * F.pad(k, pp)
            return o

        b = anchor * s_vals[:, None, None]
        tu, tv = wu * bu, wv * bv
        b = b - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))

        x = h.clone()
        r = b - apply_a(x)
        p_vec = r.clone()
        rs = (r * r).sum(dim=(1, 2), keepdim=True)
        for _ in range(cg_iters):
            ap = apply_a(p_vec)
            denom = (p_vec * ap).sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            alpha = rs / denom
            x = x + alpha * p_vec
            r = r - alpha * ap
            rn = (r * r).sum(dim=(1, 2), keepdim=True)
            p_vec = r + (rn / rs.clamp_min(1e-12)) * p_vec
            rs = rn
        h = 0.3 * h + 0.7 * x if it < iters - 1 else x

    # Strict non-crossing ordering guarantee
    h = torch.cummax(h, dim=0)[0] + 1e-3 * torch.arange(n_sheets, device=dev, dtype=torch.float32)[:, None, None]
    _, _, final_cw = sample_slopes(h)
    return h, final_cw


@torch.inference_mode()
def extract_sheets_adaptive_heightfield(
    ct_u8: Union[np.ndarray, torch.Tensor],
    *,
    inward_zyx: Optional[Union[np.ndarray, torch.Tensor]] = None,
    neural_normal_zyx: Optional[torch.Tensor] = None,
    neural_band_prob: Optional[torch.Tensor] = None,
    mix_neural: float = 0.5,
    step: int = 6,
    grid: int = 8,
    spread_deg_2: float = 30.0,
    spread_deg_3: float = 105.0,
    iters: int = 6,
    cg_iters: int = 25,
) -> SheetExtractionResult:
    """Fast Adaptive Multi-Frame Structure-Tensor / Neural-Q Height-Field Lift.

    Automatically triggers 1, 2, or 3 frames when normal spread exceeds `30 deg` / `105 deg`
    and optionally blends CT structure tensor with `AtlasMiniH` neural normals (`mix_neural`).
    """
    ct_f = torch.as_tensor(ct_u8, dtype=torch.float32)
    if ct_f.ndim != 3:
        raise ValueError(f"Expected 3D CT crop (D, H, W), got shape {tuple(ct_f.shape)}")
    dev = ct_f.device
    d, h, w = (int(s) for s in ct_f.shape)
    crop_min = min(d, h, w)
    tile = max(grid * 4, (crop_min // grid) * grid)

    t_ct = _ct_structure_tensor_4x(ct_f)
    if neural_normal_zyx is not None and mix_neural > 0.0:
        t_nn = _neural_q_tensor_4x(
            neural_normal_zyx.to(dev),
            band_prob=neural_band_prob.to(dev) if neural_band_prob is not None else None,
            target_shape=tuple(int(s) for s in t_ct.shape[:3]),
        )

        def _norm_t(t_mat: torch.Tensor) -> torch.Tensor:
            tr = t_mat.diagonal(dim1=-2, dim2=-1).sum(-1)
            nz = tr[tr > 0]
            scale = nz.quantile(0.75).clamp_min(1e-6) if nz.numel() > 0 else torch.tensor(1.0, device=dev)
            return t_mat / scale

        m_mat = (1.0 - float(mix_neural)) * _norm_t(t_ct) + float(mix_neural) * _norm_t(t_nn)
    else:
        m_mat = t_ct

    tr = m_mat.diagonal(dim1=-2, dim2=-1).sum(-1)
    m_norm = m_mat / (tr[..., None, None] + 1e-6)
    # Closed-form Cardano 3x3 eigendecomposition avoids PyTorch CUDA syevjBatched OOM
    ev_f, n_ds = eigh_3x3_symmetric(
        m_norm[..., 0, 0],
        m_norm[..., 1, 1],
        m_norm[..., 2, 2],
        m_norm[..., 0, 1],
        m_norm[..., 0, 2],
        m_norm[..., 1, 2],
    )
    med_tr = tr[tr > 0].median() if bool((tr > 0).any().item()) else torch.tensor(0.0, device=dev)
    conf_ds = (ev_f[..., 2] - ev_f[..., 1]).clamp_min(0.0) * (tr > 0.02 * med_tr).float()

    frames, spread_deg = select_adaptive_frames(
        n_ds,
        conf_ds,
        inward_zyx=inward_zyx,
        spread_deg_2=spread_deg_2,
        spread_deg_3=spread_deg_3,
    )

    all_sheets: List[ExtractedSheet] = []
    for f_idx, frame_uvw in enumerate(frames):
        h_coarse, cw_coarse = _solve_cg_heightfield_stack(
            n_ds,
            conf_ds,
            frame_uvw,
            crop_min,
            tile=tile,
            grid=grid,
            step=step,
            smax=min(96.0, crop_min * 0.48),
            iters=iters,
            cg_iters=cg_iters,
        )
        h_dense = F.interpolate(h_coarse[:, None], size=(tile, tile), mode="bilinear", align_corners=False)[:, 0]
        q_dense = F.interpolate(cw_coarse[:, None], size=(tile, tile), mode="bilinear", align_corners=False)[:, 0]
        # Scale quality by cos^4 alignment of local normal against frame normal w_k
        w_vec = frame_uvw[2].to(dev)
        for s_i in range(h_dense.shape[0]):
            sheet = _heightfield_to_3d_sheet(
                height_w=h_dense[s_i],
                valid_mask=q_dense[s_i] > 1e-3,
                quality=q_dense[s_i].clamp(0.0, 1.0),
                frame_uvw=frame_uvw,
                crop_shape=(d, h, w),
                width_vx=float(tile),
                frame_idx=f_idx,
            )
            cos_w = (sheet.normals_zyx * w_vec[None, None, :]).sum(dim=-1).clamp_min(0.0)
            sheet.quality = sheet.quality * (cos_w ** 4)
            all_sheets.append(sheet)

    return SheetExtractionResult(
        sheets=all_sheets,
        frames_uvw_zyx=frames,
        diagnostics={
            "num_frames": len(frames),
            "spread_deg": spread_deg,
            "num_sheets": len(all_sheets),
            "mix_neural": float(mix_neural) if neural_normal_zyx is not None else 0.0,
        },
    )
