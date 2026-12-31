"""Cleanroom MIT Discrete Physical Sheet Peeling & Direct Integer-Voxel Core Projection.

Extracts discrete physical papyrus sheets directly from a 3D surface-evidence field
(`anchored(M7, AtlasMiniH_ridge)` + optional `aux = AtlasMiniH_ridge`) via:
  1. Weighted gradient structure-tensor frame `R = [u, v, w]` (XYZ coordinates, `w` aligned
     with inward umbilicus vector);
  2. Stride-3 1D axial profile sampling + Numba-JIT sub-voxel parabolic peak & optical tangent
     detection (with pure-Python fallback when Numba is absent);
  3. Bucketed Kruskal 1-mode-per-column union-find + gap-bridging reconciliation across cracks;
  4. Multiscale local-tangent surface extension + bounded mean-shift refit + crest correction;
  5. `AtlasMiniH` normal guidance + 25-layer extended CT slab sampling (`tap 12` centered,
     providing BOTH 21-layer `AutoFocus3D` stacks AND 17-layer reader stacks with zero re-sampling);
  6. Direct integer-voxel `[32:224]^3` (`192^3`) core projection using exact perpendicular
     sheet distance `d_perp = |H - w| * cos` and `raised_cosine(d_perp, flat=0.50, zero=2.1)`
     (`FWHM ~ 22.5-24.3 um`, zero 3D rotation blur!).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover — fallback on lightweight CPU-only environments
    _HAS_NUMBA = False

    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        def _wrap(fn):
            return fn
        return _wrap


DEFAULT_CHART_WIDTH = 224
DEFAULT_CORE_SIZE = 192
PeelMode = Literal["standard", "high_recall"]
PEEL_MODES: tuple[PeelMode, ...] = ("standard", "high_recall")


@dataclass
class SheetChartPass:
    """Discrete physical sheet charts extracted in one orthonormal frame `R` (XYZ)."""

    R: torch.Tensor            # (3, 3) float32 rows [u, v, w] in XYZ
    heights: torch.Tensor      # (K, W, W) float32 sheet heights along w
    ok: torch.Tensor           # (K, W, W) bool valid support mask
    cos_w: torch.Tensor        # (K, W, W) float32 normal · w cosine (>= 0.55 on ok)
    sign: torch.Tensor         # (K,) float32 (+1 or -1) verso->recto sign along guided normal
    raw_25: torch.Tensor       # (K, 25, W, W) float32 CT samples centered at tap 12 ([-12..+12])
    diag: dict[str, Any]


def _build_orthonormal_frame_from_w(
    w: np.ndarray,
    inward_xyz: np.ndarray | Sequence[float] | None,
    device: torch.device,
) -> torch.Tensor:
    w = np.asarray(w, dtype=np.float64).copy()
    w /= max(float(np.linalg.norm(w)), 1.0e-8)
    if inward_xyz is not None:
        inw = np.asarray(inward_xyz, dtype=np.float64)
        v_dot = float(w @ inw)
    else:
        v_dot = 0.0
    if (v_dot if abs(v_dot) > 1.0e-5 else float(w[int(np.argmax(np.abs(w)))])) < 0.0:
        w = -w
    # Image-screen right-handed frame (`col=u`, `row=v` increasing downward => screen_UP = -v):
    # `u = w x ref`, `v = u x w` yields `u x (-v) = -(u x v) = +w` (out of page toward recto viewer!),
    # matching the non-mirrored 2D CNN reader convention (`Koine`, `Nestor`, `RectoInk 16`).
    ref_axis = np.array([0.0, 0.0, 1.0] if abs(w[2]) < 0.97 else [0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(w, ref_axis)
    u /= max(float(np.linalg.norm(u)), 1.0e-8)
    v = np.cross(u, w)
    v /= max(float(np.linalg.norm(v)), 1.0e-8)
    return torch.tensor(np.stack((u, v, w)), device=device, dtype=torch.float32)


def dominant_frame_pair_xyz(
    score_zyx: torch.Tensor,
    inward_xyz: np.ndarray | Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute primary `(e_2)` & orthogonal secondary `(e_1)` frames + fold anisotropy `λ_1 / λ_2`."""
    q = score_zyx[4:-4:3, 4:-4:3, 4:-4:3].float()
    dz, dy, dx = torch.gradient(q)
    grad_xyz = torch.stack((dx, dy, dz), dim=-1)
    lin = torch.linspace(-1.0, 1.0, len(q), device=score_zyx.device).square()
    wt = torch.exp(-0.9 * (lin[:, None, None] + lin[None, :, None] + lin[None, None, :]))[..., None]
    a = (grad_xyz * wt).reshape(-1, 3)
    cov = (a.T @ a).cpu().numpy().astype(np.float64)
    evals, evecs = np.linalg.eigh(cov)
    l1 = max(float(evals[1]), 0.0)
    l2 = max(float(evals[2]), 1.0e-8)
    fold_ratio = l1 / l2
    R1 = _build_orthonormal_frame_from_w(evecs[:, 2], inward_xyz, score_zyx.device)
    R2 = _build_orthonormal_frame_from_w(evecs[:, 1], inward_xyz, score_zyx.device)
    return R1, R2, fold_ratio


def dominant_frame_xyz(
    score_zyx: torch.Tensor,
    inward_xyz: np.ndarray | Sequence[float] | None = None,
) -> torch.Tensor:
    """Compute dominant sheet-normal orthonormal frame `R = [u, v, w]` in XYZ coordinates."""
    R1, _, _ = dominant_frame_pair_xyz(score_zyx, inward_xyz)
    return R1


def sample_field_profiles(
    score_zyx: torch.Tensor,
    R: torch.Tensor,
    width: int = DEFAULT_CHART_WIDTH,
    core: int = DEFAULT_CORE_SIZE,
) -> torch.Tensor:
    """Sample 1D smoothed surface profiles `(n, n, M)` along `R[2]` on stride-3 `(u, v)` grid."""
    side = len(score_zyx)
    zmax = math.ceil(math.sqrt(3.0) * core / 2.0) + 6
    n = 2 * round((width - 1) / 6.0) + 1
    t = torch.arange(-zmax, zmax + 1, device=score_zyx.device, dtype=torch.float32)
    a = torch.linspace(-(width - 1) / 2.0, (width - 1) / 2.0, n, device=score_zyx.device)
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    pos = (xx[..., None] * R[0] + yy[..., None] * R[1])[:, :, None, :] + t[None, None, :, None] * R[2]
    pos = pos * (2.0 / max(side - 1, 1))
    valid = pos.abs().amax(-1) < (1.0 - 4.0 / max(side - 1, 1))
    scan = F.grid_sample(
        score_zyx[None, None].float(),
        pos[None],
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0]
    z = scan.clone()
    z[..., 1:-1] = 0.25 * (scan[..., :-2] + 2.0 * scan[..., 1:-1] + scan[..., 2:])
    return z.masked_fill_(~valid, -1.0).contiguous()


@njit(cache=False)
def _detect_profile_modes(
    g: np.ndarray,
    radius: int = 4,
    peak_min: float = 0.075,
    prom_min: float = 0.018,
) -> tuple[np.ndarray, np.ndarray]:
    n, _, m = g.shape
    index = np.full(g.shape, -1, np.int32)
    z0 = m // 2
    feats = np.zeros((n * n * (m // 5 + 1), 6), np.float32)
    size = 0
    margin = max(5, radius)
    for y in range(n):
        for x in range(n):
            a = g[y, x]
            for k in range(margin, m - margin):
                peak = a[k]
                if peak < peak_min or a[k - 5] < 0.0 or a[k + 5] < 0.0 or peak < a[k + 1] or peak <= a[k - 1]:
                    continue
                ok_peak = True
                for t in range(2, radius + 1):
                    if a[k - t] >= peak or a[k + t] > peak:
                        ok_peak = False
                        break
                if not ok_peak:
                    continue
                lo_l = min(a[k - 5], a[k - 4], a[k - 3])
                lo_r = min(a[k + 3], a[k + 4], a[k + 5])
                prom = peak - 0.5 * (lo_l + lo_r)
                if prom < prom_min:
                    continue
                h = k - z0 + 0.5 * (a[k + 1] - a[k - 1]) / max(1.0e-5, 2.0 * peak - a[k + 1] - a[k - 1])
                denom = 0.0007
                du = 0.0
                dv = 0.0
                for j in range(k - 2, k + 3):
                    gt = 0.5 * (a[j + 1] - a[j - 1])
                    denom += gt * gt
                    if x > 0 and x + 1 < n and min(g[y, x - 1, j], g[y, x + 1, j]) >= 0.0:
                        du -= 0.5 * gt * (g[y, x + 1, j] - g[y, x - 1, j])
                    if y > 0 and y + 1 < n and min(g[y - 1, x, j], g[y + 1, x, j]) >= 0.0:
                        dv -= 0.5 * gt * (g[y + 1, x, j] - g[y - 1, x, j])
                index[y, x, k] = size
                feats[size, 0] = h
                feats[size, 1] = max(-3.0, min(3.0, du / denom))
                feats[size, 2] = max(-3.0, min(3.0, dv / denom))
                feats[size, 3] = min(1.0, (0.55 * prom + 0.45 * peak) / 0.36)
                feats[size, 4] = y * n + x
                feats[size, 5] = k
                size += 1
    return index, feats[:size]


@njit(cache=False)
def _uf_root(parent: np.ndarray, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=False)
def _link_components_kruskal(index: np.ndarray, f: np.ndarray) -> np.ndarray:
    n, _, _ = index.shape
    length = len(f)
    heads = np.full(512, -1, np.int32)
    edges = np.empty((length * 2, 3), np.int32)
    count = 0
    for i in range(length):
        col = int(f[i, 4])
        y = col // n
        x = col % n
        k = int(f[i, 5])
        for a in range(2):
            yy = y + a
            xx = x + (1 - a)
            if yy >= n or xx >= n:
                continue
            best = 1.0e6
            neighbor = -1
            for t in range(k - 4, k + 5):
                j = index[yy, xx, t]
                if j < 0:
                    continue
                dz = f[j, 0] - f[i, 0]
                du = f[i, a + 1]
                dv = f[j, a + 1]
                err = abs(dz - 0.5 * (du + dv))
                if err > 2.60 or abs(dz) > 4.20:
                    continue
                cost = err + 0.20 * abs(du - dv) + 0.12 * abs(dz) + 0.65 * (1.0 - min(f[j, 3], f[i, 3]))
                if cost < best:
                    best = cost
                    neighbor = j
            if neighbor >= 0:
                b = min(511, int(96.0 * best))
                edges[count, 0] = i
                edges[count, 1] = neighbor
                edges[count, 2] = heads[b]
                heads[b] = count
                count += 1
    parent = np.arange(length, dtype=np.int32)
    sizes = np.ones(length, np.int32)
    words = (n * n + 63) // 64
    bits = np.zeros((length, words), np.uint64)
    for i in range(length):
        col = int(f[i, 4])
        bits[i, col // 64] = np.uint64(1) << np.uint64(col % 64)
    for b in range(512):
        e = heads[b]
        while e >= 0:
            i = _uf_root(parent, edges[e, 0])
            j = _uf_root(parent, edges[e, 1])
            e = edges[e, 2]
            if i == j:
                continue
            disjoint = True
            for w in range(words):
                if bits[i, w] & bits[j, w]:
                    disjoint = False
                    break
            if not disjoint:
                continue
            if sizes[j] > sizes[i]:
                i, j = j, i
            parent[j] = i
            sizes[i] += sizes[j]
            for w in range(words):
                bits[i, w] |= bits[j, w]
    for i in range(length):
        parent[i] = _uf_root(parent, i)
    return parent


@njit(cache=False)
def _find_gap_bridges(index: np.ndarray, f: np.ndarray, label: np.ndarray) -> np.ndarray:
    n, _, _ = index.shape
    length = len(f)
    pairs = np.empty(length * 2, np.int64)
    m = 0
    for i in range(length):
        col = int(f[i, 4])
        y = col // n
        x = col % n
        k = int(f[i, 5])
        for a in range(2):
            for step in (2, 3):
                yy = y + a * step
                xx = x + (1 - a) * step
                if yy >= n or xx >= n:
                    break
                best = -1
                for t in range(k - 3, k + 4):
                    j = index[yy, xx, t]
                    if j < 0:
                        continue
                    dz = f[j, 0] - f[i, 0]
                    if abs(dz) > 2.75:
                        continue
                    if label[j] == label[i]:
                        best = j
                        break
                    u, v = f[i, a + 1], f[j, a + 1]
                    if abs(u - v) < 0.80 and abs(dz - step * 0.5 * (u + v)) < 1.15:
                        best = j
                        break
                if best >= 0:
                    p, q = label[i], label[best]
                    if p != q:
                        lo_p = p if p < q else q
                        hi_p = q if p < q else p
                        pairs[m] = np.int64(lo_p) * np.int64(length) + np.int64(hi_p)
                        m += 1
                    break
    return pairs[:m]


def _reconcile_bridges(index: np.ndarray, f: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, int]:
    raw_pairs = _find_gap_bridges(index, f, label)
    if len(raw_pairs) == 0:
        return label, 0
    edges, votes = np.unique(raw_pairs, return_counts=True)
    ids = np.argsort(-votes, kind="stable")
    length = len(f)
    pairs = [divmod(int(edges[i]), length) for i in ids if votes[i] >= 3]
    if not pairs:
        return label, 0
    targets = np.zeros(length, dtype=bool)
    targets[np.asarray(pairs)] = True
    active = np.flatnonzero(targets[label])
    cols: dict[int, set[int]] = {}
    for k_id, c_id in zip(label[active].tolist(), f[active, 4].astype(np.int32).tolist(), strict=True):
        cols.setdefault(k_id, set()).add(c_id)
    parent = {i: i for i in cols}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    accepted = 0
    for i, j in pairs:
        a, b = find(i), find(j)
        if a == b or not cols[a].isdisjoint(cols[b]):
            continue
        if len(cols[a]) < len(cols[b]):
            a, b = b, a
        cols[a].update(cols.pop(b))
        parent[b] = a
        accepted += 1
    lut = np.arange(length, dtype=np.int32)
    for i in parent:
        lut[i] = find(i)
    return lut[label], accepted


def group_profile_sheets(
    scan_np: np.ndarray,
    R_np: np.ndarray,
    *,
    core: int = DEFAULT_CORE_SIZE,
    width: int = DEFAULT_CHART_WIDTH,
    peak_radius: int | None = None,
    min_area_frac: float | None = None,
    peak_min: float = 0.075,
    prom_min: float = 0.018,
) -> tuple[np.ndarray, dict[str, int]]:
    """Link 1D axial modes into discrete 1-mode-per-column physical sheet tables `(K, 4, n, n)`."""
    radius = int(peak_radius) if peak_radius is not None else (4 if width <= DEFAULT_CHART_WIDTH else 7)
    index, features = _detect_profile_modes(scan_np, radius, float(peak_min), float(prom_min))
    label = _link_components_kruskal(index, features)
    n = len(scan_np)
    diag = {"before": 0, "after": 0, "joins": 0, "max_simultaneous": 0, "raw_modes": 0}
    if len(label) == 0:
        return np.zeros((0, 4, n, n), dtype=np.float32), diag
    cols = features[:, 4].astype(np.int32)
    y, x = np.divmod(cols, n)
    plane = (width - 1) / 2.0
    pts = (
        np.stack(((x * 2.0 / max(n - 1, 1) - 1.0) * plane, (y * 2.0 / max(n - 1, 1) - 1.0) * plane, features[:, 0]), -1)
        @ R_np
    )
    rad = np.abs(pts).max(-1)
    merit = (features[:, 3] ** 2) * np.clip((core / 2.0 + 6.0 - rad) / 22.0, 0.0, 1.0)
    area_frac = float(min_area_frac) if min_area_frac is not None else (0.018 if width <= DEFAULT_CHART_WIDTH else 0.013)
    min_area = max(5.0, area_frac * n * n)

    def _eligible(ids: np.ndarray) -> np.ndarray:
        area = np.bincount(ids, weights=merit, minlength=len(ids))
        keep = np.flatnonzero(area >= min_area)
        return keep[np.argsort(-area[keep], kind="stable")]

    diag["before"] = len(_eligible(label))
    label, diag["joins"] = _reconcile_bridges(index, features, label)
    ranked = _eligible(label)
    diag["after"] = len(ranked)
    diag["raw_modes"] = len(label)
    if len(ranked) == 0:
        return np.zeros((0, 4, n, n), dtype=np.float32), diag
    mapping = np.full(len(label), -1, np.int32)
    mapping[ranked] = np.arange(len(ranked), dtype=np.int32)
    ch = mapping[label]
    ok = ch >= 0
    table = np.zeros((len(ranked), n, n, 4), dtype=np.float32)
    table[ch[ok], y[ok], x[ok]] = features[ok, :4]
    diag["max_simultaneous"] = int(np.bincount(cols[ok & (merit > 0)]).max(initial=0))
    return table.transpose(0, 3, 1, 2).copy(), diag


def _avg2d(x: torch.Tensor, k: int) -> torch.Tensor:
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def extend_sheet_surfaces(
    sparse: torch.Tensor,
    scan: torch.Tensor,
    width: int = DEFAULT_CHART_WIDTH,
    *,
    gate_meanshift: bool = False,
    extrap_clamp_vx: float = 0.0,
    height_smooth_passes: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multiscale local-tangent regression + bounded mean-shift refit + crest residual correction."""
    if isinstance(height_smooth_passes, bool) or not isinstance(height_smooth_passes, int) or height_smooth_passes < 0 or height_smooth_passes > 4:
        raise ValueError(f"height_smooth_passes must be an int in [0, 4], got {height_smooth_passes!r}")
    h, p, q, w = sparse.unbind(1)
    n = h.shape[-1]
    t = torch.arange(n, device=h.device, dtype=torch.float32) - (n - 1) / 2.0
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    moments = torch.stack(((h - p * xx - q * yy) * w, p * w, q * w, w, (w > 0).float()), dim=1)
    small, med, large = (_avg2d(moments, k) for k in (3, 9, 17))
    b = small + 0.28 * med + 0.075 * large
    z = (b[:, 0] + xx * b[:, 1] + yy * b[:, 2]) / b[:, 3].clamp_min(1.0e-6)
    if float(extrap_clamp_vx) > 0.0:
        # Clamp one-sided crack-edge linear tangent extrapolation relative to the zero-order weighted
        # local mean height `z_flat`: exact 0.000 vx delta on any intact tilted plane (`z_flat == z`),
        # while strictly eliminating +-150 um vertical needle blow-ups along sharp crack walls!
        hw = (h * w)[:, None]
        bh = (_avg2d(hw, 3) + 0.28 * _avg2d(hw, 9) + 0.075 * _avg2d(hw, 17))[:, 0]
        z_flat = bh / b[:, 3].clamp_min(1.0e-6)
        lim = float(extrap_clamp_vx)
        z = z_flat + (z - z_flat).clamp(-lim, lim)

    taps = torch.arange(-2, 3, device=h.device, dtype=torch.float32)
    k_idx = z[..., None] + (scan.shape[-1] // 2) + taps
    i0 = k_idx.floor().long().clamp(0, scan.shape[-1] - 2)
    fields = scan[None].expand(len(h), -1, -1, -1)
    vals = torch.lerp(fields.gather(-1, i0), fields.gather(-1, i0 + 1), (k_idx - i0).clamp(0.0, 1.0))
    dz = ((vals / 0.095 - 0.21 * taps.square()).softmax(-1) * taps).sum(-1)
    if gate_meanshift:
        # Gate local mean-shift pull by M7 peak confidence so dark cracks stay smoothly bridged
        # by the tangent plane instead of getting sucked +-40-60 um onto delamination walls!
        ms_conf = ((vals.amax(-1) - 0.08) / 0.14).clamp(0.0, 1.0)
        dz = dz * ms_conf
    z = z + 0.65 * _avg2d(dz, 3)

    support = small[:, 4] + 0.5 * med[:, 4] + 0.22 * large[:, 4]
    trust = ((support - 0.032) / 0.28).clamp(0.0, 1.0)

    z_full = F.interpolate(z[:, None], (width, width), mode="bicubic", align_corners=True)[:, 0]
    trust_full = F.interpolate(trust[:, None], (width, width), mode="bilinear", align_corners=True)[:, 0]

    # Coherent crest residual correction (clamped to +-0.5 vx)
    z_down = F.interpolate(z_full[:, None], (n, n), mode="bicubic", align_corners=True)[:, 0]
    residual = sparse[:, 0] - z_down
    corr = _avg2d(sparse[:, 3] * residual.clamp(-0.5, 0.5), 3)
    z_corr = F.interpolate(corr[:, None], (width, width), mode="bicubic", align_corners=True)[:, 0].clamp(-0.5, 0.5)
    z_out = z_full + z_corr
    n_sm = int(height_smooth_passes)
    if n_sm > 0 and len(z_out) > 0:
        # Trust-weighted separable normalized 5x5 Gaussian smoothing strictly on finite supported heights:
        # dampens crack-wall corrugation while keeping low-trust crack lips from pulling intact letters
        # (`0` => bit-exact legacy parity).
        fin = torch.isfinite(z_out) & (trust_full >= 0.05)
        w_tr = torch.where(fin, trust_full.float().clamp(0.0, 1.0), torch.zeros_like(trust_full, dtype=torch.float32))
        h0 = (torch.where(fin, z_out.float(), torch.zeros_like(z_out, dtype=torch.float32)) * w_tr).unsqueeze(1)
        m0 = w_tr.unsqueeze(1)
        k1 = torch.tensor([0.06136, 0.24477, 0.38774, 0.24477, 0.06136], device=z_out.device, dtype=torch.float32)
        kh = k1.view(1, 1, 1, 5)
        kv = k1.view(1, 1, 5, 1)
        for _ in range(n_sm):
            h0 = F.conv2d(F.conv2d(h0, kh, padding=(0, 2)), kv, padding=(2, 0))
            m0 = F.conv2d(F.conv2d(m0, kh, padding=(0, 2)), kv, padding=(2, 0))
        m_sq = m0.squeeze(1)
        z_out = torch.where(fin & (m_sq > 1.0e-4), (h0.squeeze(1) / m_sq.clamp_min(1.0e-4)), z_out.float()).to(z_out.dtype)
    return z_out, trust_full


def sheet_positions_and_normals(
    R: torch.Tensor,
    heights: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert `(K, W, W)` chart heights to 3D XYZ coordinates and analytic unit normals."""
    w_sz = heights.shape[-1]
    uv = torch.arange(w_sz, device=heights.device, dtype=torch.float32) - (w_sz - 1) / 2.0
    yy, xx = torch.meshgrid(uv, uv, indexing="ij")
    pts = (side - 1) / 2.0 + xx[..., None] * R[0] + yy[..., None] * R[1] + heights[..., None] * R[2]
    dy, dx = torch.gradient(heights, dim=(1, 2))
    nrm = F.normalize(R[2] - dx[..., None] * R[0] - dy[..., None] * R[1], dim=-1, eps=1.0e-6)
    return pts, nrm


def guide_normals_with_atlas(
    pts_xyz: torch.Tensor,
    analytic_nrm_xyz: torch.Tensor,
    atlas: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """Blend analytic sheet normals with confident `AtlasMiniH` XYZ normals."""
    if atlas is None:
        return analytic_nrm_xyz
    band, axes_xyz = atlas
    grid = pts_xyz * (2.0 / max(len(band) - 1, 1)) - 1.0
    a = F.grid_sample(axes_xyz[None], grid[None], mode="nearest", align_corners=True)[0].movedim(0, -1)
    conf = F.grid_sample(band[None, None], grid[None], mode="nearest", align_corners=True)[0, 0]
    dot = (analytic_nrm_xyz * a).sum(-1)
    factor = 0.45 * conf * ((dot.abs() - 0.75) * 4.0).clamp(0.0, 1.0)
    return F.normalize(
        torch.lerp(analytic_nrm_xyz, a * dot.sign()[..., None], factor[..., None]),
        dim=-1,
        eps=1.0e-6,
    )


def sample_extended_ct_profiles(
    ct_zyx: torch.Tensor,
    pts_xyz: torch.Tensor,
    nrm_xyz: torch.Tensor,
    *,
    eligible: torch.Tensor | None = None,
    radius: int = 12,
    soft_crack_support: bool = False,
    bridge_crack_px: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `(K, 2*radius+1, W, W)` CT profiles with edge reflection & missing-voxel healing."""
    k_sh, w_sz = pts_xyz.shape[:2]
    side = len(ct_zyx)
    offs = torch.arange(-radius, radius + 1, device=ct_zyx.device, dtype=torch.float32)
    coords = pts_xyz[:, None] + nrm_xyz[:, None] * offs[None, :, None, None, None]
    grid = coords.mul_(2.0 / max(side - 1, 1)).sub_(1.0)
    vol = torch.stack((ct_zyx.float(), (ct_zyx > 0).float()), dim=0)
    raw = F.grid_sample(
        vol[None],
        grid.flatten(0, 1)[None],
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    x_val, s_cov = raw[0].reshape(2, k_sh, 2 * radius + 1, w_sz, w_sz)
    inside = grid.abs().amax(-1) <= 1.0
    observed = inside & (s_cov >= 0.5)
    if eligible is not None:
        observed = observed & eligible[:, None]
    val = x_val / s_cov.clamp_min(0.5)
    cnt = F.avg_pool2d(observed.float(), 3, 1, 1, divisor_override=1)
    tot = F.avg_pool2d(val * observed.float(), 3, 1, 1, divisor_override=1)
    fixed = torch.where(observed, val, tot / cnt.clamp_min(1.0)).clamp(0.0, 255.0)
    if radius == 12:
        for edge, refl in ((2, 4), (-3, -5), (1, 5), (-2, -6), (0, 6), (-1, -7)):
            seen = inside[:, edge] & (observed[:, edge] | (cnt[:, edge] >= 5.0))
            fixed[:, edge] = torch.where(seen, fixed[:, edge], fixed[:, refl])
        obs_c, ins_c, cnt_c = observed[:, 3:-3], inside[:, 3:-3], cnt[:, 3:-3]
    else:
        obs_c, ins_c, cnt_c = observed, inside, cnt
    mid = obs_c.shape[1] // 2
    if soft_crack_support:
        # Allow GPU boundary inpainting to bridge narrow 1-3 px vertical cracks across letters
        # instead of dropping pixels to hard zero whenever a single crack voxel hits the center tap.
        mid_ok = obs_c[:, mid] | (cnt_c[:, mid] >= 4.0)
        good = ins_c.all(1) & mid_ok & (obs_c.sum(1) >= min(13, obs_c.shape[1]))
        good = good & (obs_c | (cnt_c >= 3.0)).all(1)
    else:
        good = ins_c.all(1) & obs_c[:, mid] & (obs_c.sum(1) >= min(17, obs_c.shape[1]))
        good = good & (obs_c | (cnt_c >= 5.0)).all(1)
    bridge_px = int(bridge_crack_px)
    if bridge_px > 0 and k_sh > 0:
        # Morphological 2D closing strictly inside `ins_c.all(1)` bridges hairline cracks <= bridge_px
        # wide without expanding into wide voids or exterior air, and heals air-zero CT taps smoothly!
        rad_b = max(1, (bridge_px + 1) // 2)
        ker_b = 2 * rad_b + 1
        dil = F.max_pool2d(good.float().unsqueeze(1), ker_b, 1, rad_b)
        closed = (1.0 - F.max_pool2d(1.0 - dil, ker_b, 1, rad_b)).squeeze(1) > 0.5
        closed = closed & ins_c.all(1)
        bridged = closed & (~good)
        if bridged.any():
            # Iteratively diffuse observed CT values across the narrow bridged crack so readers never see 0s
            cur = fixed
            known = observed.float()
            for _ in range(max(6, bridge_px + 3)):
                nb_w = F.avg_pool2d(known, 3, 1, 1, divisor_override=1)
                nb_v = F.avg_pool2d(cur * known, 3, 1, 1, divisor_override=1)
                fill = nb_v / nb_w.clamp_min(1.0)
                upd = (known < 0.5) & (nb_w > 0.5)
                cur = torch.where(upd, fill, cur)
                known = torch.where(upd, torch.ones_like(known), known)
            fixed = torch.where(bridged[:, None], cur.clamp(0.0, 255.0), fixed)
            good = closed
    return fixed, good


def pitch_phase_offset(pitch_um: float) -> float:
    return 0.5 * max(0.0, min(1.0, (float(pitch_um) - 8.64) / 0.722))


def refine_heights_crest_lock(
    score_zyx: torch.Tensor,
    R: torch.Tensor,
    heights: torch.Tensor,
    *,
    radius: int = 3,
    n_iters: int = 2,
    max_shift: float = 2.5,
    temp: float = 0.08,
    quad_pen: float = 0.08,
    min_peak: float = 0.12,
) -> torch.Tensor:
    """Full-resolution `(W, W)` iterative M7 crest-locking onto `+-2.5 vx` papyrus dimples/wrinkles.

    `extend_sheet_surfaces` fits a coarse stride-3 spline with `+-0.5 vx` crest clamp, which bridges
    over `1.5-3.5 vx` local papyrus undulations (`w058` dimples), causing BOTH out-of-focus slabs
    AND `d_perp > 2.1 vx` black holes punched through inked strokes. This full-res local mean-shift
    locks each sheet onto its true M7 surface crest inside `+-radius` (`radius=3` << inter-sheet
    spacing) while keeping true air cracks smoothly bridged (`conf=0` when local peak < `min_peak`).
    """
    if len(heights) == 0 or n_iters <= 0 or max_shift <= 0.0:
        return heights
    dev = heights.device
    side = len(score_zyx)
    w_sz = heights.shape[-1]
    uv = torch.arange(w_sz, device=dev, dtype=torch.float32) - (w_sz - 1) / 2.0
    yy, xx = torch.meshgrid(uv, uv, indexing="ij")
    xy_base = (side - 1) / 2.0 + xx[..., None] * R[0] + yy[..., None] * R[1]  # (W, W, 3)
    taps = torch.arange(-int(radius), int(radius) + 1, device=dev, dtype=torch.float32)
    taps_pen = float(quad_pen) * taps.square().view(1, -1, 1, 1)
    taps_v = taps.view(1, -1, 1, 1)
    scale = 2.0 / max(side - 1, 1)
    vol5 = score_zyx[None, None].float()

    delta = torch.zeros_like(heights)
    for _ in range(int(n_iters)):
        step_chunks: list[torch.Tensor] = []
        for j in range(0, len(heights), 4):
            h_cur = heights[j : j + 4] + delta[j : j + 4]
            b_sz = len(h_cur)
            pts = xy_base[None] + h_cur[..., None] * R[2]  # (B, W, W, 3)
            coords = pts[:, None] + taps[None, :, None, None, None] * R[2]  # (B, T, W, W, 3)
            grid = coords.mul_(scale).sub_(1.0)
            inside = grid.abs().amax(-1) <= 1.0
            vals = F.grid_sample(
                vol5,
                grid.flatten(0, 1)[None],
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0, 0].reshape(b_sz, len(taps), w_sz, w_sz)
            vals = vals.masked_fill(~inside, 0.0)
            peak = vals.amax(dim=1)
            conf = ((peak - float(min_peak)) / 0.20).clamp(0.0, 1.0)
            # Zero out shift when peak sits at invalid boundary
            w_soft = (vals / float(temp) - taps_pen).softmax(dim=1)
            dz = (w_soft * taps_v).sum(dim=1) * conf
            # Two 3x3 box passes ≈ sigma=1.1 px Gaussian smoothing -> smooth analytic normals!
            dz = _avg2d(_avg2d(dz, 3), 3)
            step_chunks.append(dz)
        delta = (delta + 0.85 * torch.cat(step_chunks, dim=0)).clamp(-float(max_shift), float(max_shift))
    return heights + delta


def bridge_interior_sheet_holes(
    heights: torch.Tensor,
    trust: torch.Tensor,
    ct_zyx: torch.Tensor,
    R: torch.Tensor,
    *,
    trust_lo: float = 0.08,
    trust_hi: float = 0.15,
    max_radius_px: int = 10,
    min_clearance_vx: float = 5.0,
    min_ct: float = 35.0,
    harmonic_iters: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """3-Guard interior harmonic hole-bridging for thick-ink M7 dropouts.

    Recovers small strictly-interior M7 sheet support dropouts (`trust < trust_lo`) surrounded
    by finite valid sheet support (`strong = (trust >= trust_hi) & isfinite(heights)`) without
    expanding open sheet borders, merging tight adjacent wraps (`PHerc1545`), or bridging
    across real air cracks (`PHerc0211`):
      1. **True Interior Firewall (Border Flood-Fill Exclusion):** 8-connected connected-component
         exclusion on `~strong` from the 2D chart border, intersected with morphological closing
         of radius `max_radius_px`. ANY pixel reachable from the border via 4- or 8-connected
         (diagonal/zig-zag) `~strong` paths is strictly forbidden -> 0% open-border leakage!
      2. **Conservative Inter-Sheet Clearance Lock:** True Dirichlet-pinned harmonic hole height
         `h_harm` must stay at least `min_clearance_vx` (default `5.0 vx`) conservative perpendicular
         distance `|h_harm - h_j| * min(cos_k, cos_j)` (NO `.clamp_min(0.55)` inflation!) from EVERY
         other sheet `j != k` with `trust[j] > 0` -> zero wrap-merge even on tilted wraps!
      3. **CT Papyrus Gate:** 3-tap normal CT mean (`[-1, 0, +1]` along analytic normal) at
         `h_harm` must exceed `min_ct` (default `35.0`) -> real air cracks stay strictly black!
    """
    k_sh = int(len(heights))
    r = int(max_radius_px)
    if k_sh == 0 or r < 1:
        return heights, trust, 0

    from scipy import ndimage as ndi

    dev = heights.device
    side = int(len(ct_zyx))
    finite_h = torch.isfinite(heights)
    strong_pin = (trust >= float(trust_hi)) & finite_h  # (K, W, W)

    # Guard 1: Exact 8-connected border flood-fill exclusion on `~strong_pin` + radius-r closing.
    strong_np = strong_pin.detach().cpu().numpy()
    struct8 = np.ones((3, 3), dtype=bool)
    interior_np = np.zeros_like(strong_np, dtype=bool)
    for k_i in range(k_sh):
        bg = ~strong_np[k_i]
        if not bg.any():
            continue
        lbl, n_cc = ndi.label(bg, structure=struct8)
        if n_cc == 0:
            continue
        border_lbls = np.unique(
            np.concatenate((lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]))
        )
        is_border = np.zeros(n_cc + 1, dtype=bool)
        is_border[border_lbls] = True
        is_border[0] = True  # strong_pin pixels themselves
        interior_np[k_i] = ~is_border[lbl]
    true_interior = torch.from_numpy(interior_np).to(dev)

    ker = 2 * r + 1
    strong_f = strong_pin.float().unsqueeze(1)
    dil = F.max_pool2d(strong_f, kernel_size=ker, stride=1, padding=r)
    inv_pad = F.pad(1.0 - dil, (r, r, r, r), mode="constant", value=1.0)
    closed = (1.0 - F.max_pool2d(inv_pad, kernel_size=ker, stride=1, padding=0)).squeeze(1) > 0.5

    cand_hole = true_interior & closed & (trust < float(trust_lo))
    if not bool(cand_hole.any().item()):
        return heights, trust, 0

    # Stage A: Masked 4-neighbor wavefront seed strictly to initialize finite starting values inside `cand_hole`
    # (NEVER promotes intermediate pixels into Dirichlet pins!).
    h_work = torch.where(strong_pin, heights.float(), torch.zeros_like(heights, dtype=torch.float32))
    filled = strong_pin.clone()
    for _ in range(2 * r + 4):
        if not bool((cand_hole & ~filled).any().item()):
            break
        mf = filled.float()
        hp = F.pad(h_work * mf, (1, 1, 1, 1), mode="constant", value=0.0)
        mp = F.pad(mf, (1, 1, 1, 1), mode="constant", value=0.0)
        nb_sum = hp[:, :-2, 1:-1] + hp[:, 2:, 1:-1] + hp[:, 1:-1, :-2] + hp[:, 1:-1, 2:]
        nb_cnt = mp[:, :-2, 1:-1] + mp[:, 2:, 1:-1] + mp[:, 1:-1, :-2] + mp[:, 1:-1, 2:]
        front = cand_hole & (~filled) & (nb_cnt > 0.0)
        if not bool(front.any().item()):
            break
        h_work = torch.where(front, nb_sum / nb_cnt.clamp_min(1.0), h_work)
        filled = filled | front

    solve_mask = cand_hole & filled
    if not bool(solve_mask.any().item()):
        return heights, trust, 0

    # Stage B: True Dirichlet-pinned 4-neighbor discrete Laplace relaxation (`nabla^2 h = 0`).
    # ONLY original finite `strong_pin` pixels remain pinned across all Jacobi iterations!
    valid_dom_f = (strong_pin | solve_mask).float()
    n_iters = int(harmonic_iters) if harmonic_iters is not None else max(32, 3 * r)
    for _ in range(n_iters):
        hp = F.pad(h_work * valid_dom_f, (1, 1, 1, 1), mode="constant", value=0.0)
        mp = F.pad(valid_dom_f, (1, 1, 1, 1), mode="constant", value=0.0)
        nb_sum = hp[:, :-2, 1:-1] + hp[:, 2:, 1:-1] + hp[:, 1:-1, :-2] + hp[:, 1:-1, 2:]
        nb_cnt = mp[:, :-2, 1:-1] + mp[:, 2:, 1:-1] + mp[:, 1:-1, :-2] + mp[:, 1:-1, 2:]
        h_next = nb_sum / nb_cnt.clamp_min(1.0)
        h_work = torch.where(solve_mask & (nb_cnt > 0.0), h_next, h_work)

    heights_clean = torch.where(finite_h, heights.float(), torch.zeros_like(heights, dtype=torch.float32))
    h_harm = torch.where(solve_mask, h_work, heights_clean).to(heights.dtype)

    # Guard 2: Conservative inter-sheet perpendicular clearance (`|h_cand - h_j| * min(cos_k, cos_j) >= min_clearance_vx`)
    # against EVERY other sheet j != k with `trust[j] > 0` (NO `.clamp_min(0.55)` inflation!).
    pts_harm, nrm_harm = sheet_positions_and_normals(R, h_harm, side)
    cos_harm = (nrm_harm * R[2]).sum(-1).abs()
    if k_sh > 1 and float(min_clearance_vx) > 0.0:
        _, nrm_orig = sheet_positions_and_normals(R, heights_clean, side)
        cos_orig = (nrm_orig * R[2]).sum(-1).abs()
        other_present = (trust > 0.0) & finite_h
        idx_k = torch.arange(k_sh, device=dev)[None, :]
        min_clear = torch.full_like(h_harm, 1.0e4)
        for lo in range(0, k_sh, 8):
            hi = min(lo + 8, k_sh)
            sl = slice(lo, hi)
            cos_min = torch.minimum(cos_harm[sl, None], cos_orig[None])
            d_perp = (h_harm[sl, None] - heights_clean[None]).abs() * cos_min
            idx_b = torch.arange(lo, hi, device=dev)[:, None]
            valid_other = other_present[None] & (idx_b != idx_k)[:, :, None, None]
            d_perp = d_perp.masked_fill(~valid_other, 1.0e4)
            min_clear[sl] = d_perp.amin(dim=1)
        clear_ok = min_clear >= float(min_clearance_vx)
    else:
        clear_ok = torch.ones_like(solve_mask)

    # Guard 3: 3-tap normal CT papyrus gate (`mean_ct > min_ct`, keeps air cracks strictly black).
    scale = 2.0 / max(side - 1, 1)
    ct_5d = ct_zyx[None, None].float()
    taps = torch.tensor([-1.0, 0.0, 1.0], device=dev, dtype=torch.float32)
    ct_ok_chunks: list[torch.Tensor] = []
    for lo in range(0, k_sh, 4):
        hi = min(lo + 4, k_sh)
        pts_b = pts_harm[lo:hi]  # (B, W, W, 3)
        nrm_b = nrm_harm[lo:hi]  # (B, W, W, 3)
        b_sz, w_h, w_w, _ = pts_b.shape
        coords = pts_b[:, None] + taps[None, :, None, None, None] * nrm_b[:, None]  # (B, 3, W, W, 3)
        grid = coords.mul(scale).sub(1.0)
        in_bounds = (grid.abs().amax(dim=-1) <= 1.0).all(dim=1)  # (B, W, W)
        samp = F.grid_sample(
            ct_5d,
            grid.flatten(0, 1)[None],
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0, 0].reshape(b_sz, 3, w_h, w_w)
        mean_ct = samp.mean(dim=1)
        ct_ok_chunks.append(in_bounds & (mean_ct > float(min_ct)))
    ct_ok = torch.cat(ct_ok_chunks, dim=0)

    bridged = solve_mask & clear_ok & ct_ok
    n_bridged = int(bridged.sum().item())
    if n_bridged == 0:
        return heights, trust, 0
    heights_out = torch.where(bridged, h_harm, heights)
    trust_fill = torch.full_like(trust, float(trust_lo) + 0.02)
    trust_out = torch.where(bridged, torch.maximum(trust, trust_fill), trust)
    return heights_out, trust_out, n_bridged


def extract_sheet_pass(
    ct_zyx: torch.Tensor,
    score_zyx: torch.Tensor,
    R: torch.Tensor,
    *,
    inward_xyz: np.ndarray | Sequence[float] | None = None,
    pitch_um: float = 9.0,
    atlas: tuple[torch.Tensor, torch.Tensor] | None = None,
    width: int = DEFAULT_CHART_WIDTH,
    core: int = DEFAULT_CORE_SIZE,
    apply_pitch_phase: bool = True,
    exclude_axis_xyz: torch.Tensor | None = None,
    exclude_abs_cos: float = 0.62,
    crest_lock: bool = False,
    crest_lock_max_shift: float = 2.5,
    soft_crack_support: bool = False,
    bridge_crack_px: int = 0,
    bridge_interior_holes: bool = False,
    bridge_max_radius_px: int = 10,
    bridge_min_clearance_vx: float = 5.0,
    bridge_min_ct: float = 35.0,
    gate_meanshift: bool = False,
    extrap_clamp_vx: float = 0.0,
    height_smooth_passes: int = 0,
    peak_radius: int | None = None,
    min_area_frac: float | None = None,
    min_cov_frac: float | None = None,
    peel_mode: PeelMode = "standard",
) -> SheetChartPass:
    """Extract discrete physical sheets + 25-layer CT profiles in frame `R`."""
    if peel_mode not in PEEL_MODES:
        raise ValueError(f"Unsupported peel_mode={peel_mode!r}; expected one of {PEEL_MODES}")
    if peel_mode == "high_recall":
        peak_min_eff = 0.055
        prom_min_eff = 0.012
        trust_min_eff = 0.05
        cos_min_eff = 0.45
        default_area_frac = 0.012 if width <= DEFAULT_CHART_WIDTH else 0.009
        default_cov_frac = 0.025 if width <= DEFAULT_CHART_WIDTH else 0.018
    else:
        peak_min_eff = 0.075
        prom_min_eff = 0.018
        trust_min_eff = 0.08
        cos_min_eff = 0.55
        default_area_frac = 0.018 if width <= DEFAULT_CHART_WIDTH else 0.013
        default_cov_frac = 0.04 if width <= DEFAULT_CHART_WIDTH else 0.027
    area_frac_eff = float(min_area_frac) if min_area_frac is not None else default_area_frac
    dev = ct_zyx.device
    scan = sample_field_profiles(score_zyx, R, width=width, core=core)
    table_np, diag = group_profile_sheets(
        scan.cpu().numpy(),
        R.cpu().numpy(),
        core=core,
        width=width,
        peak_radius=peak_radius,
        min_area_frac=area_frac_eff,
        peak_min=peak_min_eff,
        prom_min=prom_min_eff,
    )

    def _empty() -> SheetChartPass:
        z = score_zyx.new_empty((0, width, width))
        d_out = dict(diag)
        d_out["inward_abs_cos"] = None
        return SheetChartPass(
            R=R,
            heights=z,
            ok=z.bool(),
            cos_w=z,
            sign=z.new_empty(0),
            raw_25=z.new_empty((0, 25, width, width)),
            diag=d_out,
        )

    if len(table_np) == 0:
        return _empty()

    heights, trust = extend_sheet_surfaces(
        torch.from_numpy(table_np).to(dev),
        scan,
        width=width,
        gate_meanshift=gate_meanshift,
        extrap_clamp_vx=extrap_clamp_vx,
        height_smooth_passes=height_smooth_passes,
    )
    if crest_lock:
        heights = refine_heights_crest_lock(
            score_zyx,
            R,
            heights,
            radius=3,
            n_iters=2,
            max_shift=float(crest_lock_max_shift),
        )
    if bridge_interior_holes:
        heights, trust, n_bridged = bridge_interior_sheet_holes(
            heights,
            trust,
            ct_zyx,
            R,
            max_radius_px=int(bridge_max_radius_px),
            min_clearance_vx=float(bridge_min_clearance_vx),
            min_ct=float(bridge_min_ct),
        )
        diag["interior_hole_px_bridged"] = int(n_bridged)
    shift = pitch_phase_offset(pitch_um) if apply_pitch_phase else 0.0
    inw_t = (
        torch.tensor(np.asarray(inward_xyz, dtype=np.float32), device=dev, dtype=torch.float32)
        if inward_xyz is not None
        else None
    )

    h_list, ok_list, cos_list, sign_list, raw_list = [], [], [], [], []
    inw_abs_list: list[torch.Tensor] = []
    cov_frac = float(min_cov_frac) if min_cov_frac is not None else default_cov_frac
    min_cov = cov_frac * (width * width)
    for j in range(0, len(heights), 4):
        h_b = heights[j : j + 4]
        pts, nrm = sheet_positions_and_normals(R, h_b, len(ct_zyx))
        n_g = guide_normals_with_atlas(pts, nrm, atlas)
        cos_b = (n_g * R[2]).sum(-1)
        sup_b = trust[j : j + 4] >= trust_min_eff
        geom_ok = cos_b > cos_min_eff
        if exclude_axis_xyz is not None:
            geom_ok = geom_ok & ((n_g * exclude_axis_xyz).sum(-1).abs() < float(exclude_abs_cos))
        elig = geom_ok & sup_b
        raw_b, ok_b = sample_extended_ct_profiles(
            ct_zyx,
            pts,
            n_g,
            eligible=elig,
            radius=12,
            soft_crack_support=soft_crack_support,
            bridge_crack_px=bridge_crack_px,
        )
        ok_b = ok_b & (geom_ok if int(bridge_crack_px) > 0 else elig)

        def _m(arr: torch.Tensor, m: torch.Tensor = ok_b) -> torch.Tensor:
            return (arr * m.float()).sum((1, 2)) / m.float().sum((1, 2)).clamp_min(1.0)

        contrast = _m(raw_b[:, 9:12].mean(1) - raw_b[:, 13:16].mean(1))
        direction = (contrast / 10.0).clamp(-2.25, 2.25)
        if inw_t is not None:
            direction = direction + 6.0 * _m((n_g * inw_t).sum(-1))
        sign_b = torch.where(direction < 0.0, -1.0, 1.0)

        h_reg = h_b - shift * sign_b[:, None, None] / cos_b.clamp_min(cos_min_eff)
        if shift > 0.0:
            pts_r, nrm_r = sheet_positions_and_normals(R, h_reg, len(ct_zyx))
            n_g = guide_normals_with_atlas(pts_r, nrm_r, atlas)
            cos_b = (n_g * R[2]).sum(-1)
            geom_ok = cos_b > cos_min_eff
            if exclude_axis_xyz is not None:
                geom_ok = geom_ok & ((n_g * exclude_axis_xyz).sum(-1).abs() < float(exclude_abs_cos))
            elig = geom_ok & sup_b
            raw_b, ok_b = sample_extended_ct_profiles(
                ct_zyx,
                pts_r,
                n_g,
                eligible=elig,
                radius=12,
                soft_crack_support=soft_crack_support,
                bridge_crack_px=bridge_crack_px,
            )
            ok_b = ok_b & (geom_ok if int(bridge_crack_px) > 0 else elig)

        keep = ok_b.sum((1, 2)) >= min_cov
        if keep.any():
            h_list.append(h_reg[keep])
            ok_list.append(ok_b[keep])
            cos_list.append(cos_b[keep])
            sign_list.append(sign_b[keep])
            raw_list.append(raw_b[keep])
            if inw_t is not None:
                mean_inw_abs = _m((n_g * inw_t).sum(-1), ok_b).abs().float()
                inw_abs_list.append(mean_inw_abs[keep])

    if not h_list:
        return _empty()
    d_out = dict(diag)
    d_out["inward_abs_cos"] = torch.cat(inw_abs_list, dim=0).float() if inw_abs_list else None
    return SheetChartPass(
        R=R,
        heights=torch.cat(h_list, dim=0),
        ok=torch.cat(ok_list, dim=0),
        cos_w=torch.cat(cos_list, dim=0),
        sign=torch.cat(sign_list, dim=0),
        raw_25=torch.cat(raw_list, dim=0),
        diag=d_out,
    )


def crop_chart_pass(ch: SheetChartPass, margin: int = 16) -> SheetChartPass:
    """Crop a wider auxiliary chart pass (e.g. `256 -> 224`) symmetrically and drop empty sheets."""
    if len(ch.heights) == 0 or margin <= 0:
        return ch
    sl = slice(margin, -margin)
    h = ch.heights[..., sl, sl].contiguous()
    ok = ch.ok[..., sl, sl].contiguous()
    cos_w = ch.cos_w[..., sl, sl].contiguous()
    raw_25 = ch.raw_25[..., sl, sl].contiguous()
    keep = ok.any(dim=(1, 2))
    diag_new = dict(ch.diag)
    iac = diag_new.get("inward_abs_cos")
    if isinstance(iac, torch.Tensor) and len(iac) == len(keep):
        diag_new["inward_abs_cos"] = iac[keep.to(iac.device)].contiguous()
    return SheetChartPass(
        R=ch.R,
        heights=h[keep],
        ok=ok[keep],
        cos_w=cos_w[keep],
        sign=ch.sign[keep],
        raw_25=raw_25[keep],
        diag=diag_new,
    )


def merge_and_dedup_sheet_passes(
    primary: SheetChartPass,
    extra: SheetChartPass | None = None,
    *,
    merge_dist_vx: float = 1.8,
    dedup_dist_vx: float = 2.6,
    min_merge_ov: int = 60,
    min_keep_px: int = 1200,
) -> SheetChartPass:
    """Priority-ordered coplanar fragment re-stitching + duplicate-sheet pixel trimming in shared frame `R`.

    Orders `primary` sheets first (by descending valid pixel area), followed by `extra` sheets
    (e.g. `Clean-Aff18-Open` rescue pass in the identical orthonormal frame `R`). For each candidate:
      1. If it shares the same `sign` and closely overlaps an accepted sheet (`d_perp < merge_dist_vx`
         on `>= min_merge_ov` pixels and `>= 60%` of shared overlap), merges its non-overlapping pixels
         that clear all accepted sheets by `>= dedup_dist_vx` directly into that accepted sheet
         (re-stitching shattered fragments while keeping `raw_25` aligned along `+n_g`!).
      2. Otherwise, trims pixels shadowed within `dedup_dist_vx` of any already-accepted sheet and
         retains the sheet only if at least `min_keep_px` unique valid pixels remain.
    """
    if extra is not None:
        if not torch.allclose(primary.R, extra.R, atol=1.0e-4):
            raise ValueError("merge_and_dedup_sheet_passes requires primary and extra passes to share frame R")
        if primary.heights.shape[-2:] != extra.heights.shape[-2:]:
            raise ValueError(
                f"merge_and_dedup_sheet_passes chart size mismatch: "
                f"{tuple(primary.heights.shape[-2:])} vs {tuple(extra.heights.shape[-2:])}"
            )
    n_prim = int(len(primary.heights))
    n_ext = int(len(extra.heights)) if extra is not None else 0
    if n_prim + n_ext == 0:
        return primary

    def _get_iac(ch: SheetChartPass) -> torch.Tensor | None:
        iac = ch.diag.get("inward_abs_cos")
        if isinstance(iac, torch.Tensor) and len(iac) == len(ch.heights):
            return iac.to(device=ch.heights.device, dtype=torch.float32)
        return None

    if extra is not None and n_ext > 0:
        h_in = torch.cat((primary.heights, extra.heights), dim=0)
        ok_in = torch.cat((primary.ok, extra.ok), dim=0)
        cos_in = torch.cat((primary.cos_w, extra.cos_w), dim=0)
        sign_in = torch.cat((primary.sign, extra.sign), dim=0)
        raw_in = torch.cat((primary.raw_25, extra.raw_25), dim=0)
        iac_p = _get_iac(primary)
        iac_e = _get_iac(extra)
        if iac_p is not None and iac_e is not None:
            iac_in: torch.Tensor | None = torch.cat((iac_p, iac_e), dim=0)
        elif iac_p is not None and n_prim > 0:
            # Conservative 0.0 for unknown alignment metadata (never fabricate 1.0 which hides grazing sheets)
            iac_in = torch.cat((iac_p, torch.zeros(n_ext, device=h_in.device, dtype=torch.float32)), dim=0)
        elif iac_e is not None and n_ext > 0:
            iac_in = torch.cat((torch.zeros(n_prim, device=h_in.device, dtype=torch.float32), iac_e), dim=0)
        else:
            iac_in = None
    else:
        h_in = primary.heights
        ok_in = primary.ok
        cos_in = primary.cos_w
        sign_in = primary.sign
        raw_in = primary.raw_25
        iac_in = _get_iac(primary)

    k_tot = int(len(h_in))
    if k_tot <= 1:
        return SheetChartPass(
            R=primary.R,
            heights=h_in,
            ok=ok_in,
            cos_w=cos_in,
            sign=sign_in,
            raw_25=raw_in,
            diag={**primary.diag, "inward_abs_cos": iac_in},
        )

    areas = ok_in.sum(dim=(1, 2))
    if n_prim > 0 and n_ext > 0:
        p1 = torch.arange(n_prim, device=h_in.device)
        p1 = p1[torch.argsort(-areas[p1], stable=True)]
        p2 = torch.arange(n_prim, k_tot, device=h_in.device)
        p2 = p2[torch.argsort(-areas[p2], stable=True)]
        order = torch.cat((p1, p2), dim=0)
    else:
        order = torch.argsort(-areas, stable=True)

    m_dist = float(merge_dist_vx)
    d_dist = float(dedup_dist_vx)
    min_ov = max(1, int(min_merge_ov))
    min_px = max(1, int(min_keep_px))

    # Preallocate contiguous buffers once (avoids O(K^2 W^2) per-iteration torch.stack copies).
    h_sz, w_sz = int(h_in.shape[-2]), int(h_in.shape[-1])
    H_buf = torch.empty((k_tot, h_sz, w_sz), device=h_in.device, dtype=h_in.dtype)
    OK_buf = torch.empty((k_tot, h_sz, w_sz), device=h_in.device, dtype=torch.bool)
    C_buf = torch.empty((k_tot, h_sz, w_sz), device=h_in.device, dtype=cos_in.dtype)
    S_buf = torch.empty((k_tot,), device=h_in.device, dtype=sign_in.dtype)
    R_buf = torch.empty((k_tot, raw_in.shape[1], h_sz, w_sz), device=h_in.device, dtype=raw_in.dtype)
    IAC_buf = torch.empty((k_tot,), device=h_in.device, dtype=torch.float32) if iac_in is not None else None
    area_buf: list[int] = []
    n_acc = 0
    n_merged = 0
    n_dropped = 0
    areas_cpu = areas.detach().cpu().tolist()

    for idx in order.tolist():
        if int(areas_cpu[idx]) < min_px:
            n_dropped += 1
            continue
        hj = h_in[idx]
        okj = ok_in[idx]
        cosj = cos_in[idx]
        sj = sign_in[idx]
        rawj = raw_in[idx]
        if n_acc == 0:
            H_buf[0].copy_(hj)
            OK_buf[0].copy_(okj)
            C_buf[0].copy_(cosj)
            S_buf[0] = sj
            R_buf[0].copy_(rawj)
            if IAC_buf is not None and iac_in is not None:
                IAC_buf[0] = iac_in[idx]
            area_buf.append(int(areas_cpu[idx]))
            n_acc = 1
            continue

        H_acc = H_buf[:n_acc]
        OK_acc = OK_buf[:n_acc]
        C_acc = C_buf[:n_acc]
        S_acc = S_buf[:n_acc]

        d_perp = (H_acc - hj[None]).abs() * (0.5 * (C_acc + cosj[None]))
        both = OK_acc & okj[None]
        same_sign = (S_acc * sj) > 0.0
        close_merge = both & same_sign[:, None, None] & (d_perp < m_dist)
        ov_counts = close_merge.sum(dim=(1, 2))
        best_i = int(torch.argmax(ov_counts).item())
        best_ov = int(ov_counts[best_i].item())

        merged = False
        if best_ov >= min_ov:
            tot_both = int(both[best_i].sum().item())
            if best_ov >= int(0.60 * tot_both):
                d_all = torch.where(OK_acc, d_perp, torch.full_like(d_perp, 1.0e4))
                free_px = okj & (~OK_acc[best_i]) & (d_all.amin(dim=0) >= d_dist)
                n_new = int(free_px.sum().item())
                if n_new > 0:
                    H_buf[best_i] = torch.where(free_px, hj, H_buf[best_i])
                    OK_buf[best_i] = OK_buf[best_i] | free_px
                    C_buf[best_i] = torch.where(free_px, cosj, C_buf[best_i])
                    R_buf[best_i] = torch.where(free_px[None], rawj, R_buf[best_i])
                    n_old = area_buf[best_i]
                    if IAC_buf is not None and iac_in is not None:
                        IAC_buf[best_i] = (IAC_buf[best_i] * float(n_old) + iac_in[idx] * float(n_new)) / float(
                            n_old + n_new
                        )
                    area_buf[best_i] = n_old + n_new
                    n_merged += 1
                else:
                    n_dropped += 1
                merged = True
        if merged:
            continue

        d_all = torch.where(OK_acc, d_perp, torch.full_like(d_perp, 1.0e4))
        ok_trim = okj & (d_all.amin(dim=0) >= d_dist)
        n_trim = int(ok_trim.sum().item())
        if n_trim >= min_px:
            H_buf[n_acc].copy_(hj)
            OK_buf[n_acc].copy_(ok_trim)
            C_buf[n_acc].copy_(cosj)
            S_buf[n_acc] = sj
            R_buf[n_acc].copy_(rawj)
            if IAC_buf is not None and iac_in is not None:
                IAC_buf[n_acc] = iac_in[idx]
            area_buf.append(n_trim)
            n_acc += 1
        else:
            n_dropped += 1

    diag_out = dict(primary.diag)
    diag_out["dedup_in_sheets"] = k_tot
    diag_out["dedup_out_sheets"] = n_acc
    diag_out["dedup_merged"] = n_merged
    diag_out["dedup_dropped"] = n_dropped
    if n_acc == 0:
        diag_out["inward_abs_cos"] = None
        z = h_in.new_empty((0, h_sz, w_sz))
        return SheetChartPass(
            R=primary.R,
            heights=z,
            ok=z.bool(),
            cos_w=z,
            sign=z.new_empty(0),
            raw_25=z.new_empty((0, raw_in.shape[1], h_sz, w_sz)),
            diag=diag_out,
        )
    diag_out["inward_abs_cos"] = IAC_buf[:n_acc].clone().float() if IAC_buf is not None else None
    return SheetChartPass(
        R=primary.R,
        heights=H_buf[:n_acc].clone().contiguous(),
        ok=OK_buf[:n_acc].clone().contiguous(),
        cos_w=C_buf[:n_acc].clone().contiguous(),
        sign=S_buf[:n_acc].clone().contiguous(),
        raw_25=R_buf[:n_acc].clone().contiguous(),
        diag=diag_out,
    )


def slab_profile_kernel(dist: torch.Tensor, *, flat_vx: float = 0.50, zero_vx: float = 2.10) -> torch.Tensor:
    """Flat-top raised-cosine kernel matching exact `~22.5-24.3 um` FWHM sheet localization."""
    span = max(float(zero_vx) - float(flat_vx), 1.0e-4)
    t = ((dist.abs() - float(flat_vx)) / span).clamp(0.0, 1.0)
    return 0.5 + 0.5 * torch.cos(math.pi * t)


def voronoi_rival_gate(
    d1: torch.Tensor,
    d_rival: torch.Tensor,
    sep: torch.Tensor,
    *,
    margin_vx: float = 0.0,
    ramp_vx: float = 0.0,
    sep_lo_vx: float = 2.5,
    sep_hi_vx: float = 3.5,
) -> torch.Tensor:
    """C^1-smooth Voronoi mid-plane barrier between winning sheet (`d1`) and a rival sheet (`d_rival`).

    Uses the exact parallel-plane bisector clearance `c = (d_rival^2 - d1^2) / (2 * sep)`:
      - Between sheets (`d1 + d_rival = sep`): `c = 0.5 * (d_rival - d1)` -> `0` at bisector, `sep/2` at center.
      - Outer flank (`d_rival - d1 = sep`): `c = 0.5 * sep + d1 > sep/2` -> exact `1.0` (never dims outer flanks!).
    Ramps smoothly in over physical sheet separation `[sep_lo_vx, sep_hi_vx]` (ignoring coincident
    duplicate fragments with `sep <= sep_lo_vx` without any hard seam) and caps effective ramp at
    `0.5 * sep - margin_vx` so sheet centers (`d1 = 0`) remain strictly `1.0` whenever `margin_vx < 0.5 * sep_lo_vx`.
    """
    m = float(margin_vx)
    r = float(ramp_vx)
    if m <= 0.0 and r <= 0.0:
        return torch.ones_like(d1)
    s_lo = float(sep_lo_vx)
    s_hi = float(sep_hi_vx)
    valid_rival = (d_rival < 1.0e3) & (d1 < 1.0e3) & (sep > s_lo)
    sep_safe = sep.clamp_min(1.0e-4)
    # Exact signed clearance to Voronoi bisector plane, clamped >= 0
    clearance = ((d_rival.square() - d1.square()) / (2.0 * sep_safe)).clamp_min(0.0)
    max_ramp = (0.5 * sep_safe - m).clamp_min(1.0e-4)
    eff_ramp = max_ramp if r <= 0.0 else torch.minimum(max_ramp, torch.full_like(max_ramp, r))
    if r <= 1.0e-6:
        raw_gate = (clearance > m).to(d1.dtype)
    else:
        t_c = ((clearance - m) / eff_ramp).clamp(0.0, 1.0)
        raw_gate = 0.5 - 0.5 * torch.cos(math.pi * t_c)
    if s_hi <= s_lo + 1.0e-6:
        rival_strength = (sep >= s_hi).to(d1.dtype)
    else:
        t_s = ((sep - s_lo) / (s_hi - s_lo)).clamp(0.0, 1.0)
        rival_strength = 0.5 - 0.5 * torch.cos(math.pi * t_s)
    gate = 1.0 - rival_strength * (1.0 - raw_gate)
    return torch.where(valid_rival, gate, torch.ones_like(gate))


def voronoi_gap_gate(
    d1: torch.Tensor,
    d2: torch.Tensor,
    *,
    margin_vx: float = 0.0,
    ramp_vx: float = 0.0,
) -> torch.Tensor:
    """Backward-compatible wrapper computing bisector gate for symmetric parallel sheets (`sep = d1 + d2`)."""
    sep = (d1 + d2).clamp_min(1.0e-4)
    return voronoi_rival_gate(d1, d2, sep, margin_vx=margin_vx, ramp_vx=ramp_vx, sep_lo_vx=0.0, sep_hi_vx=0.0)


def _nearest_sheet_query(
    R: torch.Tensor,
    heights: torch.Tensor,
    ok: torch.Tensor,
    cos_w: torch.Tensor,
    xyz: torch.Tensor,
    values: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Sample nearest discrete physical sheet at centered XYZ coordinates."""
    k_sh = len(heights)
    if k_sh == 0:
        out = xyz.new_zeros((1 + len(values), len(xyz)))
        out[0].fill_(12.0)
        return out
    fields = [ok.float(), heights * ok.float(), cos_w * ok.float()]
    fields.extend(v * ok.float() for v in values)
    data = torch.cat(fields, dim=0)[None]  # (1, (3+V)*K, W, W)
    mu = (heights.shape[-1] - 1) * 0.5
    chunk = min(200_000, max(16_384, 4_000_000 // k_sh))
    rows: list[torch.Tensor] = []
    for pts in xyz.split(chunk):
        uvw = pts @ R.T
        uv = uvw[:, :2] / mu
        samp = F.grid_sample(data, uv[None, None], align_corners=True)[0, :, 0]
        chunks = samp.chunk(len(fields), dim=0)
        q_w, h_w, c_w = chunks[0], chunks[1], chunks[2]
        val_w = chunks[3:]
        inv = q_w.clamp_min(0.5).reciprocal()
        d_perp = (h_w * inv - uvw[:, 2]).abs() * (c_w * inv)
        d_perp.masked_fill_((q_w < 0.5) | (uv.abs().amax(-1) > 1.0), 1.0e4)
        dist, idx = d_perp.min(dim=0)
        gathered = [(vw * inv).gather(0, idx[None]) for vw in val_w]
        rows.append(torch.cat([dist[None], *gathered], dim=0))
    return torch.cat(rows, dim=1)


def _nearest_sheet_query_voronoi(
    R: torch.Tensor,
    heights: torch.Tensor,
    ok: torch.Tensor,
    cos_w: torch.Tensor,
    nrm_xyz: torch.Tensor,
    xyz: torch.Tensor,
    value: torch.Tensor,
    *,
    margin_vx: float,
    ramp_vx: float,
    sep_lo_vx: float,
    sep_hi_vx: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample winning sheet + intra-family Voronoi gate + 3D tangent-plane feet for cross-family competition.

    Returns `(d1, val1, v_intra, foot1_xyz, d2, foot2_xyz)` where `foot_xyz` is the exact closest
    3D point on the sheet's local tangent plane (`pts + ((h - w) * cos_w) * nrm_xyz`), so
    `||foot_a - foot_b||` equals exact perpendicular separation across both same-frame and orthogonal frames.
    """
    k_sh = len(heights)
    n_pts = len(xyz)
    if k_sh == 0:
        d_empty = xyz.new_full((n_pts,), 12.0)
        d2_empty = xyz.new_full((n_pts,), 1.0e4)
        v_empty = xyz.new_zeros((n_pts,))
        g_empty = xyz.new_ones((n_pts,))
        f_empty = xyz.new_zeros((n_pts, 3))
        return d_empty, v_empty, g_empty, f_empty, d2_empty, f_empty

    ok_f = ok.float()
    fields = [
        ok_f,
        heights * ok_f,
        cos_w * ok_f,
        nrm_xyz[..., 0] * ok_f,
        nrm_xyz[..., 1] * ok_f,
        nrm_xyz[..., 2] * ok_f,
        value * ok_f,
    ]
    data = torch.cat(fields, dim=0)[None]  # (1, 7*K, W, W)
    mu = (heights.shape[-1] - 1) * 0.5
    chunk = min(131_072, max(16_384, 2_500_000 // k_sh))
    k_arange = torch.arange(k_sh, device=xyz.device)[:, None]

    d1_rows, val_rows, gate_rows, f1_rows, d2_rows, f2_rows = [], [], [], [], [], []
    for pts in xyz.split(chunk):
        uvw = pts @ R.T
        uv = uvw[:, :2] / mu
        samp = F.grid_sample(data, uv[None, None], align_corners=True)[0, :, 0]
        q_w, h_w, c_w, nx_w, ny_w, nz_w, val_w = samp.chunk(7, dim=0)
        inv = q_w.clamp_min(0.5).reciprocal()
        h_n = h_w * inv
        c_n = c_w * inv
        n_vec = F.normalize(torch.stack((nx_w * inv, ny_w * inv, nz_w * inv), dim=-1), dim=-1, eps=1.0e-6)  # (K, P, 3)
        signed_d = (h_n - uvw[:, 2]) * c_n  # (K, P)
        oob = (q_w < 0.5) | (uv.abs().amax(-1) > 1.0)
        d_perp = signed_d.abs().masked_fill(oob, 1.0e4)

        dist, idx = d_perp.min(dim=0)  # (P,)
        val1 = (val_w * inv).gather(0, idx[None])[0]
        # Exact closest 3D foot on each sheet's tangent plane: pts + signed_d * n_vec
        feet = pts[None] + signed_d[..., None] * n_vec  # (K, P, 3)
        idx3 = idx.view(1, -1, 1).expand(1, -1, 3)
        foot1 = feet.gather(0, idx3)[0]  # (P, 3)

        if k_sh >= 2:
            sep = (feet - foot1[None]).norm(dim=-1)  # (K, P) exact 3D separation
            is_self = k_arange == idx[None]
            d_other = d_perp.masked_fill(is_self, 1.0e4)
            g_all = voronoi_rival_gate(
                dist[None].expand_as(d_other),
                d_other,
                sep,
                margin_vx=margin_vx,
                ramp_vx=ramp_vx,
                sep_lo_vx=sep_lo_vx,
                sep_hi_vx=sep_hi_vx,
            )
            v_intra = g_all.amin(dim=0)
            # Closest genuinely distinct rival (sep > sep_lo_vx) exposed for cross-family competition
            not_distinct = is_self | (sep <= float(sep_lo_vx))
            d2, idx2 = d_perp.masked_fill(not_distinct, 1.0e4).min(dim=0)
            idx2_3 = idx2.view(1, -1, 1).expand(1, -1, 3)
            foot2 = feet.gather(0, idx2_3)[0]
        else:
            v_intra = torch.ones_like(dist)
            d2 = torch.full_like(dist, 1.0e4)
            foot2 = torch.zeros_like(foot1)

        d1_rows.append(dist)
        val_rows.append(val1)
        gate_rows.append(v_intra)
        f1_rows.append(foot1)
        d2_rows.append(d2)
        f2_rows.append(foot2)
    return (
        torch.cat(d1_rows, dim=0),
        torch.cat(val_rows, dim=0),
        torch.cat(gate_rows, dim=0),
        torch.cat(f1_rows, dim=0),
        torch.cat(d2_rows, dim=0),
        torch.cat(f2_rows, dim=0),
    )


def _nearest_sheet_query_3d(
    R: torch.Tensor,
    heights: torch.Tensor,
    ok: torch.Tensor,
    cos_w: torch.Tensor,
    sign: torch.Tensor,
    ink_3d: torch.Tensor,
    xyz: torch.Tensor,
    *,
    ink_2d: torch.Tensor | None = None,
    mode: str = "direct3d",
    flat_vx: float = 0.50,
    zero_vx: float = 2.10,
    z_lo: float = -7.5,
    z_hi: float = 7.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a 3D depth-resolved on-sheet ink volume `(K, D, W, W)` at exact signed sheet offset `d_signed`.

    Sign proof (matching `_snap_heights` & `extract_sheet_pass`):
      - `pts(h) = u*R[0] + v*R[1] + h*R[2]` with `cos_w = (n_g · R[2]) > 0.55`.
      - Moving in `+verso->recto` (`+sign * n_g`) increases `w` by `+sign / cos_w`, so at voxel `w`:
        `d_signed = sign * (w - h) * cos_w` (`> 0` on recto side, `< 0` on verso side).
      - Modes:
          * `"direct3d"`: directly evaluates `ink_3d(idx, d_signed, u, v)` (smoothly tapered to 0 at `[z_hi-1, z_hi]`).
          * `"profile_mod"`: multiplies multi-family 2D `ink_2d(idx, u, v)` by the ink-anchored normalized
            3D axial profile `ink_3d(d_signed) / max_d(ink_3d)` where `max_d(ink_3d)` is active, smoothly
            falling back to `slab_profile_kernel(d_signed)` on blank regions (zero `0/0` noise!).
    Returns `(dist_abs (N,), val_out (N,))`.
    """
    k_sh, d_len, h_w, w_w = ink_3d.shape
    if k_sh == 0:
        return xyz.new_full((len(xyz),), 12.0), xyz.new_zeros((len(xyz),))
    if d_len < 2:
        raise ValueError(f"ink_3d requires D >= 2 depth slices, got {tuple(ink_3d.shape)}")
    if not (math.isfinite(float(z_lo)) and math.isfinite(float(z_hi)) and float(z_hi) > float(z_lo)):
        raise ValueError(f"Invalid depth bounds z_lo={z_lo!r}, z_hi={z_hi!r}; expected finite z_hi > z_lo")
    if mode not in ("direct3d", "profile_mod"):
        raise ValueError(f"Unsupported 3D projection mode={mode!r}; expected 'direct3d' or 'profile_mod'")
    if mode == "profile_mod" and ink_2d is None:
        raise ValueError("profile_mod 3D projection requires ink_2d (K, W, W)")

    ok_f = ok.float()
    sign_map = sign.to(device=heights.device, dtype=torch.float32).view(k_sh, 1, 1).expand_as(heights)
    meta_fields = [ok_f, heights * ok_f, cos_w * ok_f, sign_map * ok_f]
    if ink_2d is not None:
        meta_fields.append(ink_2d.float() * ok_f)
    meta_data = torch.cat(meta_fields, dim=0)[None]  # (1, M*K, W, W)
    vol_data = (ink_3d.float() * ok_f[:, None]).reshape(1, k_sh * d_len, h_w, w_w)

    mu = (w_w - 1) * 0.5
    z_step = (float(z_hi) - float(z_lo)) / float(d_len - 1)
    chunk = min(65_536, max(8_192, 2_000_000 // max(k_sh * d_len, 1)))
    dist_rows: list[torch.Tensor] = []
    val_rows: list[torch.Tensor] = []
    for pts in xyz.split(chunk):
        uvw = pts @ R.T
        uv = uvw[:, :2] / mu
        uv_grid = uv[None, None]
        samp_m = F.grid_sample(meta_data, uv_grid, align_corners=True)[0, :, 0]
        m_chunks = samp_m.chunk(len(meta_fields), dim=0)
        q_w, h_s, c_s, sg_s = m_chunks[0], m_chunks[1], m_chunks[2], m_chunks[3]
        inv = q_w.clamp_min(0.5).reciprocal()
        h_n = h_s * inv
        c_n = c_s * inv
        sg_n = torch.where((sg_s * inv) < 0.0, -1.0, 1.0)
        d_signed_all = sg_n * (uvw[:, 2][None] - h_n) * c_n
        d_abs_all = d_signed_all.abs()
        oob = (q_w < 0.5) | (uv.abs().amax(-1)[None] > 1.0)
        d_abs_all = d_abs_all.masked_fill(oob, 1.0e4)
        dist_min, idx = d_abs_all.min(dim=0)  # (P,)
        d_sig = d_signed_all.gather(0, idx[None])[0]  # (P,)
        inv_min = inv.gather(0, idx[None])[0]  # (P,)
        valid_pt = dist_min < 1.0e3

        samp_v = F.grid_sample(vol_data, uv_grid, align_corners=True)[0, :, 0]  # (K*D, P)
        samp_v = samp_v.view(k_sh, d_len, -1)
        # Gather nearest sheet's D-slice profile: (D, P)
        idx_exp = idx.view(1, 1, -1).expand(1, d_len, -1)
        prof_dp = (samp_v.gather(0, idx_exp)[0] * inv_min[None]).clamp(0.0, 1.0)

        # Linearly interpolate along depth at exact d_signed in [z_lo, z_hi]
        pos_f = (d_sig - float(z_lo)) / z_step
        in_z = valid_pt & (pos_f >= 0.0) & (pos_f <= float(d_len - 1))
        i0 = pos_f.floor().long().clamp(0, d_len - 2)
        i1 = i0 + 1
        frac = (pos_f - i0.float()).clamp(0.0, 1.0)
        v0 = prof_dp.gather(0, i0[None])[0]
        v1 = prof_dp.gather(0, i1[None])[0]
        val_3d_raw = (1.0 - frac) * v0 + frac * v1
        # Smooth 1.0-vx taper at BOTH outer edges [z_lo, z_lo+1] and [z_hi-1, z_hi] prevents hard slab-box steps
        edge_taper = torch.minimum(d_sig - float(z_lo), float(z_hi) - d_sig).clamp(0.0, 1.0)
        val_3d = (val_3d_raw * in_z.float() * edge_taper).clamp(0.0, 1.0)

        if mode == "direct3d":
            val_final = val_3d
        else:
            assert ink_2d is not None
            v2d = (m_chunks[4].gather(0, idx[None])[0] * inv_min).clamp(0.0, 1.0) * valid_pt.float()
            peak_3d = prof_dp.amax(dim=0)  # (P,)
            floor_3d = prof_dp.amin(dim=0)  # (P,)
            prom_3d = (peak_3d - floor_3d).clamp_min(0.0)
            # Excess axial prominence above profile floor: exact 0 off-recto leak & 0 thickening on uniform noise!
            prof_norm = (
                ((val_3d_raw - floor_3d).clamp_min(0.0) / prom_3d.clamp_min(0.05)).clamp(0.0, 1.0)
                * in_z.float()
                * edge_taper
            )
            conf_3d = ((prom_3d - 0.03) / 0.07).clamp(0.0, 1.0)
            k_std = slab_profile_kernel(dist_min, flat_vx=flat_vx, zero_vx=zero_vx) * valid_pt.float()
            eff_prof = conf_3d * prof_norm + (1.0 - conf_3d) * k_std
            val_final = (v2d * eff_prof).clamp(0.0, 1.0)

        dist_rows.append(dist_min)
        val_rows.append(val_final)
    return torch.cat(dist_rows, dim=0), torch.cat(val_rows, dim=0)


@torch.inference_mode()
def project_charts_to_core_192(
    main_R: torch.Tensor,
    main_h: torch.Tensor,
    main_ok: torch.Tensor,
    main_cos: torch.Tensor,
    main_ink: torch.Tensor,
    *,
    main_ink_3d: torch.Tensor | None = None,
    main_sign: torch.Tensor | None = None,
    direct3d_mode: str = "direct3d",
    direct3d_z_bounds: tuple[float, float] = (-7.5, 7.5),
    aux_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    fold_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    flat_vx: float = 0.50,
    zero_vx: float = 2.10,
    voronoi_margin_vx: float = 0.0,
    voronoi_ramp_vx: float = 0.0,
    voronoi_sep_lo_vx: float = 2.5,
    voronoi_sep_hi_vx: float = 3.5,
    aux_amp: float = 0.49,
    aux_radius: float = 1.20,
    adaptive_aux_amp: bool = False,
    dropout_aux_amp: float | None = None,
) -> torch.Tensor:
    """Direct integer-voxel projection onto central `[32:224]^3` (`192^3`) core (ZERO rotation blur!).

    Supports optional `main_ink_3d (K, D=16, W, W)` + `main_sign (K,)` for true Direct-3D on-sheet
    projection (`direct3d_mode='direct3d'` or `'profile_mod'`), optional `aux_tuple` (secondary
    Atlas-ridge pass in `main_R`), optional `fold_tuple` (orthogonal 2nd-frame pass `R_2`), AND
    opt-in cross-family Voronoi mid-plane guarding (`voronoi_margin_vx`, `voronoi_ramp_vx`,
    `voronoi_sep_lo_vx`, `voronoi_sep_hi_vx`) for thicker `zero_vx` kernels without cross-sheet
    merging on tight wraps (`PHerc1545`).
    """
    vm_f = float(voronoi_margin_vx)
    vr_f = float(voronoi_ramp_vx)
    vslo_f = float(voronoi_sep_lo_vx)
    vshi_f = float(voronoi_sep_hi_vx)
    if not math.isfinite(vm_f) or vm_f < 0.0:
        raise ValueError(f"voronoi_margin_vx must be finite and >= 0.0, got {voronoi_margin_vx!r}")
    if not math.isfinite(vr_f) or vr_f < 0.0:
        raise ValueError(f"voronoi_ramp_vx must be finite and >= 0.0, got {voronoi_ramp_vx!r}")
    if not math.isfinite(vslo_f) or vslo_f <= 0.0:
        raise ValueError(f"voronoi_sep_lo_vx must be finite and > 0.0, got {voronoi_sep_lo_vx!r}")
    if not math.isfinite(vshi_f) or vshi_f < vslo_f:
        raise ValueError(
            f"voronoi_sep_hi_vx must be finite and >= voronoi_sep_lo_vx ({vslo_f}), got {voronoi_sep_hi_vx!r}"
        )
    use_voronoi = (vm_f > 0.0) or (vr_f > 0.0)
    if use_voronoi and vm_f >= 0.5 * vslo_f:
        raise ValueError(
            f"voronoi_margin_vx ({vm_f}) must be < 0.5 * voronoi_sep_lo_vx ({0.5 * vslo_f:.3f}) "
            "so sheet centers are never attenuated."
        )
    if dropout_aux_amp is not None:
        da_val = float(dropout_aux_amp)
        if not math.isfinite(da_val) or da_val < 0.0 or da_val > 1.0:
            raise ValueError(f"dropout_aux_amp must be finite in [0.0, 1.0], got {dropout_aux_amp!r}")
    use_3d = main_ink_3d is not None
    if use_3d and use_voronoi:
        raise ValueError(
            "voronoi_margin_vx/voronoi_ramp_vx cannot be combined with Direct-3D projection (main_ink_3d != None)"
        )
    if use_3d and main_sign is None:
        raise ValueError("project_charts_to_core_192 requires main_sign when main_ink_3d is provided")
    dev = main_h.device
    out = torch.zeros((192, 192, 192), device=dev, dtype=torch.float32)
    has_aux = aux_tuple is not None and len(aux_tuple[1]) > 0
    has_fold = fold_tuple is not None and len(fold_tuple[1]) > 0
    if len(main_h) == 0 and not has_aux and not has_fold:
        return out

    # Precompute analytic unit normals once per active family when cross-family Voronoi guarding is active
    main_nrm: torch.Tensor | None = None
    aux_nrm: torch.Tensor | None = None
    fold_nrm: torch.Tensor | None = None
    if use_voronoi:
        if len(main_h) > 0:
            _, main_nrm = sheet_positions_and_normals(main_R, main_h, side=192)
        if has_aux:
            assert aux_tuple is not None
            _, aux_nrm = sheet_positions_and_normals(aux_tuple[0], aux_tuple[1], side=192)
        if has_fold:
            assert fold_tuple is not None
            _, fold_nrm = sheet_positions_and_normals(fold_tuple[0], fold_tuple[1], side=192)

    lin = torch.arange(192, device=dev, dtype=torch.float32) - 95.5
    for z0 in range(0, 192, 8):
        zz, yy, xx = torch.meshgrid(lin[z0 : z0 + 8], lin, lin, indexing="ij")
        pts = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)
        if use_3d:
            assert main_ink_3d is not None and main_sign is not None
            dp_flat, mp_flat = _nearest_sheet_query_3d(
                main_R,
                main_h,
                main_ok,
                main_cos,
                main_sign,
                main_ink_3d,
                pts,
                ink_2d=main_ink,
                mode=direct3d_mode,
                flat_vx=flat_vx,
                zero_vx=zero_vx,
                z_lo=float(direct3d_z_bounds[0]),
                z_hi=float(direct3d_z_bounds[1]),
            )
            dp = dp_flat.reshape(*xx.shape)
            main_val = mp_flat.reshape(*xx.shape)
            kp = slab_profile_kernel(dp, flat_vx=flat_vx, zero_vx=zero_vx)
            if has_aux:
                assert aux_tuple is not None
                aR, ah, aok, acos, aink = aux_tuple
                da, af = _nearest_sheet_query(aR, ah, aok, acos, pts, (aink,)).reshape(2, *xx.shape)
                fade = ((dp.abs() - float(aux_radius)) / 0.9).clamp(0.0, 1.0)
                if dropout_aux_amp is not None:
                    target_amp = max(float(aux_amp), float(dropout_aux_amp))
                    dropout_boost = ((dp.abs() - 4.0) / 0.5).clamp(0.0, 1.0)
                    eff_aux_amp = float(aux_amp) + (target_amp - float(aux_amp)) * dropout_boost
                elif adaptive_aux_amp:
                    dropout_boost = ((dp.abs() - 2.5) / 1.0).clamp(0.0, 1.0)
                    eff_aux_amp = float(aux_amp) + (1.0 - float(aux_amp)) * dropout_boost
                else:
                    eff_aux_amp = float(aux_amp)
                aux_val = af * slab_profile_kernel(da, flat_vx=flat_vx, zero_vx=zero_vx) * eff_aux_amp * fade
                cur_val = torch.maximum(main_val, aux_val)
            else:
                cur_val = main_val
            if has_fold:
                assert fold_tuple is not None
                fR, fh, fok, fcos, fink = fold_tuple
                df, ff = _nearest_sheet_query(fR, fh, fok, fcos, pts, (fink,)).reshape(2, *xx.shape)
                fold_val = ff * slab_profile_kernel(df, flat_vx=flat_vx, zero_vx=zero_vx)
                cur_val = torch.maximum(cur_val, fold_val)
            out[z0 : z0 + 8] = cur_val.clamp(0.0, 1.0)
            continue

        if use_voronoi:
            if len(main_h) > 0:
                assert main_nrm is not None
                dp_f, mf_f, vm_gate, fp1, dp2_f, fp2 = _nearest_sheet_query_voronoi(
                    main_R, main_h, main_ok, main_cos, main_nrm, pts, main_ink,
                    margin_vx=vm_f, ramp_vx=vr_f, sep_lo_vx=vslo_f, sep_hi_vx=vshi_f,
                )
            else:
                dp_f = pts.new_full((len(pts),), 12.0)
                mf_f = pts.new_zeros((len(pts),))
                vm_gate = pts.new_ones((len(pts),))
                fp1 = pts.new_zeros((len(pts), 3))
                dp2_f = pts.new_full((len(pts),), 1.0e4)
                fp2 = fp1

            aux_q: tuple[torch.Tensor, ...] | None = None
            if has_aux:
                assert aux_tuple is not None and aux_nrm is not None
                aR, ah, aok, acos, aink = aux_tuple
                aux_q = _nearest_sheet_query_voronoi(
                    aR, ah, aok, acos, aux_nrm, pts, aink,
                    margin_vx=vm_f, ramp_vx=vr_f, sep_lo_vx=vslo_f, sep_hi_vx=vshi_f,
                )
            fold_q: tuple[torch.Tensor, ...] | None = None
            if has_fold:
                assert fold_tuple is not None and fold_nrm is not None
                fR, fh, fok, fcos, fink = fold_tuple
                fold_q = _nearest_sheet_query_voronoi(
                    fR, fh, fok, fcos, fold_nrm, pts, fink,
                    margin_vx=vm_f, ramp_vx=vr_f, sep_lo_vx=vslo_f, sep_hi_vx=vshi_f,
                )

            # Cross-family Voronoi competition across ALL active families (main, aux, fold) so
            # neither missed rivals nor refilled inter-sheet gaps can ever occur!
            def _apply_cross_rivals(
                d_self: torch.Tensor,
                f_self: torch.Tensor,
                g_cur: torch.Tensor,
                other_qs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            ) -> torch.Tensor:
                g_out = g_cur
                for d_o1, f_o1, d_o2, f_o2 in other_qs:
                    g_o1 = voronoi_rival_gate(
                        d_self, d_o1, (f_o1 - f_self).norm(dim=-1),
                        margin_vx=vm_f, ramp_vx=vr_f, sep_lo_vx=vslo_f, sep_hi_vx=vshi_f,
                    )
                    g_out = torch.minimum(g_out, g_o1)
                    g_o2 = voronoi_rival_gate(
                        d_self, d_o2, (f_o2 - f_self).norm(dim=-1),
                        margin_vx=vm_f, ramp_vx=vr_f, sep_lo_vx=vslo_f, sep_hi_vx=vshi_f,
                    )
                    g_out = torch.minimum(g_out, g_o2)
                return g_out

            m_cands = (dp_f, fp1, dp2_f, fp2) if len(main_h) > 0 else None
            a_cands = (aux_q[0], aux_q[3], aux_q[4], aux_q[5]) if aux_q is not None else None
            f_cands = (fold_q[0], fold_q[3], fold_q[4], fold_q[5]) if fold_q is not None else None

            if len(main_h) > 0:
                others_m = [c for c in (a_cands, f_cands) if c is not None]
                if others_m:
                    vm_gate = _apply_cross_rivals(dp_f, fp1, vm_gate, others_m)
            dp = dp_f.reshape(*xx.shape)
            mf = mf_f.reshape(*xx.shape)
            kp = slab_profile_kernel(dp, flat_vx=flat_vx, zero_vx=zero_vx) * vm_gate.reshape(*xx.shape)

            if aux_q is not None:
                da_f, af_f, va_gate, fa1, _, _ = aux_q
                others_a = [c for c in (m_cands, f_cands) if c is not None]
                if others_a:
                    va_gate = _apply_cross_rivals(da_f, fa1, va_gate, others_a)
                da = da_f.reshape(*xx.shape)
                af = af_f.reshape(*xx.shape)
                ka_base = slab_profile_kernel(da, flat_vx=flat_vx, zero_vx=zero_vx) * va_gate.reshape(*xx.shape)
                fade = ((dp.abs() - float(aux_radius)) / 0.9).clamp(0.0, 1.0)
                if dropout_aux_amp is not None:
                    target_amp = max(float(aux_amp), float(dropout_aux_amp))
                    dropout_boost = ((dp.abs() - 4.0) / 0.5).clamp(0.0, 1.0)
                    eff_aux_amp = float(aux_amp) + (target_amp - float(aux_amp)) * dropout_boost
                elif adaptive_aux_amp:
                    dropout_boost = ((dp.abs() - 2.5) / 1.0).clamp(0.0, 1.0)
                    eff_aux_amp = float(aux_amp) + (1.0 - float(aux_amp)) * dropout_boost
                else:
                    eff_aux_amp = float(aux_amp)
                ka = ka_base * eff_aux_amp * fade
                choose_aux = ka > kp
                band = torch.maximum(kp, ka)
                val = torch.where(choose_aux, af, mf)
                best_d = torch.where(choose_aux, da, dp)
            else:
                band = kp
                val = mf
                best_d = dp

            if fold_q is not None:
                df_f, ff_f, vf_gate, ff1, _, _ = fold_q
                others_f = [c for c in (m_cands, a_cands) if c is not None]
                if others_f:
                    vf_gate = _apply_cross_rivals(df_f, ff1, vf_gate, others_f)
                df = df_f.reshape(*xx.shape)
                ff = ff_f.reshape(*xx.shape)
                kf = slab_profile_kernel(df, flat_vx=flat_vx, zero_vx=zero_vx) * vf_gate.reshape(*xx.shape)
                choose_fold = (kf > band) | ((kf > 0.0) & (df < best_d))
                band = torch.maximum(band, kf)
                val = torch.where(choose_fold, ff, val)
            out[z0 : z0 + 8] = (val * band).clamp(0.0, 1.0)
            continue

        dp, mf = _nearest_sheet_query(main_R, main_h, main_ok, main_cos, pts, (main_ink,)).reshape(2, *xx.shape)
        if has_aux:
            assert aux_tuple is not None
            aR, ah, aok, acos, aink = aux_tuple
            da, af = _nearest_sheet_query(aR, ah, aok, acos, pts, (aink,)).reshape(2, *xx.shape)
            kp = slab_profile_kernel(dp, flat_vx=flat_vx, zero_vx=zero_vx)
            fade = ((dp.abs() - float(aux_radius)) / 0.9).clamp(0.0, 1.0)
            if dropout_aux_amp is not None:
                # Raise aux_amp ONLY where NO primary M7 sheet exists within +-4.0 vx (full rescue on
                # M7 geometry dropouts while keeping intact tight-wrap sheets strictly at `aux_amp`!).
                target_amp = max(float(aux_amp), float(dropout_aux_amp))
                dropout_boost = ((dp.abs() - 4.0) / 0.5).clamp(0.0, 1.0)
                eff_aux_amp = float(aux_amp) + (target_amp - float(aux_amp)) * dropout_boost
            elif adaptive_aux_amp:
                # Keep conservative aux_amp near primary sheets (zero FWHM cost), but restore
                # full 1.0 brightness strictly where primary dropped out (dp > 2.5 vx)!
                dropout_boost = ((dp.abs() - 2.5) / 1.0).clamp(0.0, 1.0)
                eff_aux_amp = float(aux_amp) + (1.0 - float(aux_amp)) * dropout_boost
            else:
                eff_aux_amp = float(aux_amp)
            ka = slab_profile_kernel(da, flat_vx=flat_vx, zero_vx=zero_vx) * eff_aux_amp * fade
            choose_aux = ka > kp
            band = torch.maximum(kp, ka)
            val = torch.where(choose_aux, af, mf)
            best_d = torch.where(choose_aux, da, dp)
        else:
            band = slab_profile_kernel(dp, flat_vx=flat_vx, zero_vx=zero_vx)
            val = mf
            best_d = dp
        if has_fold:
            assert fold_tuple is not None
            fR, fh, fok, fcos, fink = fold_tuple
            df, ff = _nearest_sheet_query(fR, fh, fok, fcos, pts, (fink,)).reshape(2, *xx.shape)
            kf = slab_profile_kernel(df, flat_vx=flat_vx, zero_vx=zero_vx)
            choose_fold = (kf > band) | ((kf > 0.0) & (df < best_d))
            band = torch.maximum(band, kf)
            val = torch.where(choose_fold, ff, val)
        out[z0 : z0 + 8] = (val * band).clamp(0.0, 1.0)
    return out


__all__ = [
    "DEFAULT_CHART_WIDTH",
    "DEFAULT_CORE_SIZE",
    "PEEL_MODES",
    "PeelMode",
    "SheetChartPass",
    "bridge_interior_sheet_holes",
    "crop_chart_pass",
    "dominant_frame_pair_xyz",
    "dominant_frame_xyz",
    "extend_sheet_surfaces",
    "extract_sheet_pass",
    "group_profile_sheets",
    "guide_normals_with_atlas",
    "merge_and_dedup_sheet_passes",
    "pitch_phase_offset",
    "project_charts_to_core_192",
    "refine_heights_crest_lock",
    "sample_extended_ct_profiles",
    "sample_field_profiles",
    "sheet_positions_and_normals",
    "slab_profile_kernel",
    "voronoi_gap_gate",
    "voronoi_rival_gate",
]
