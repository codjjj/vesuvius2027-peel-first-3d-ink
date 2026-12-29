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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multiscale local-tangent regression + bounded mean-shift refit + crest residual correction."""
    h, p, q, w = sparse.unbind(1)
    n = h.shape[-1]
    t = torch.arange(n, device=h.device, dtype=torch.float32) - (n - 1) / 2.0
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    moments = torch.stack(((h - p * xx - q * yy) * w, p * w, q * w, w, (w > 0).float()), dim=1)
    small, med, large = (_avg2d(moments, k) for k in (3, 9, 17))
    b = small + 0.28 * med + 0.075 * large
    z = (b[:, 0] + xx * b[:, 1] + yy * b[:, 2]) / b[:, 3].clamp_min(1.0e-6)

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
    return z_full + z_corr, trust_full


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
        torch.from_numpy(table_np).to(dev), scan, width=width, gate_meanshift=gate_meanshift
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


def slab_profile_kernel(dist: torch.Tensor, *, flat_vx: float = 0.50, zero_vx: float = 2.10) -> torch.Tensor:
    """Flat-top raised-cosine kernel matching exact `~22.5-24.3 um` FWHM sheet localization."""
    span = max(float(zero_vx) - float(flat_vx), 1.0e-4)
    t = ((dist.abs() - float(flat_vx)) / span).clamp(0.0, 1.0)
    return 0.5 + 0.5 * torch.cos(math.pi * t)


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


@torch.inference_mode()
def project_charts_to_core_192(
    main_R: torch.Tensor,
    main_h: torch.Tensor,
    main_ok: torch.Tensor,
    main_cos: torch.Tensor,
    main_ink: torch.Tensor,
    *,
    aux_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    fold_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    flat_vx: float = 0.50,
    zero_vx: float = 2.10,
    aux_amp: float = 0.49,
    aux_radius: float = 1.20,
    adaptive_aux_amp: bool = False,
    dropout_aux_amp: float | None = None,
) -> torch.Tensor:
    """Direct integer-voxel projection onto central `[32:224]^3` (`192^3`) core (ZERO rotation blur!).

    Supports optional `aux_tuple` (secondary Atlas-ridge pass in `main_R`) AND optional
    `fold_tuple` (orthogonal 2nd-frame pass `R_2` for `>52°` hairpin folds / `90°` corner hinges!).
    """
    if dropout_aux_amp is not None:
        da_val = float(dropout_aux_amp)
        if not math.isfinite(da_val) or da_val < 0.0 or da_val > 1.0:
            raise ValueError(f"dropout_aux_amp must be finite in [0.0, 1.0], got {dropout_aux_amp!r}")
    dev = main_h.device
    out = torch.zeros((192, 192, 192), device=dev, dtype=torch.float32)
    has_aux = aux_tuple is not None and len(aux_tuple[1]) > 0
    has_fold = fold_tuple is not None and len(fold_tuple[1]) > 0
    if len(main_h) == 0 and not has_aux and not has_fold:
        return out

    lin = torch.arange(192, device=dev, dtype=torch.float32) - 95.5
    for z0 in range(0, 192, 8):
        zz, yy, xx = torch.meshgrid(lin[z0 : z0 + 8], lin, lin, indexing="ij")
        pts = torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)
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
    "pitch_phase_offset",
    "project_charts_to_core_192",
    "refine_heights_crest_lock",
    "sample_extended_ct_profiles",
    "sample_field_profiles",
    "sheet_positions_and_normals",
    "slab_profile_kernel",
]
