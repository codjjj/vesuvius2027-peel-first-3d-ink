"""Vectorized GPU/CPU 4-fold FFT Papyrus Weave-Axis Canonicalizer (`Q4_FFT`).

Estimates the dominant in-plane papyrus fiber-weave orientation directly on
peeled `(K, D, H, W)` (or `(K, 1, D, H, W)`) sheet CT stacks using the
bandpassed 2D FFT 4-fold circular moment (`Q4_FFT`) alongside the 2-fold
recto-side fiber tangent moment (`Q2_FFT`):

  - Papyrus has orthogonal recto (`theta`) and verso (`theta + 90 deg`) fibers.
    In 2D frequency space, orthogonal wavevectors at `phi = theta +- 90 deg`
    satisfy `4 * phi == 4 * theta (mod 2*pi)`, so BOTH plies add strictly
    constructively in `Q4 = sum_{f in band} P(f) * exp(i * 4 * atan2(fy, fx))`
    with zero spatial cross-term cancellation!
  - `theta4 = 0.25 * atan2(Im(Q4), Re(Q4))` lies in `[-pi/4, +pi/4]`, the
    minimum in-plane rotation needed to snap diagonal weave axes onto `(0, 90)`
    pixel coordinates before scoring with 2.5D/3D ink readers.
  - Because `rfft2` power spectra are averaged across central slices `d in [-3..+3]`,
    the estimator is invariant to sub-voxel lateral drift across depth and to any
    affine CT intensity rescaling (`a * x + b`, `a > 0`), and uses a strictly
    isotropic radial Tukey window + smooth interior `ok` mask taper so neither
    square borders nor irregular sheet boundaries introduce `0/90 deg` spectral
    leakage.
  - Low-confidence (`confidence < conf_thr`) or tiny (`valid_frac < min_valid_frac`)
    sheets are cleanly gated to `theta = 0.0` (exact zero-blur no-op).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class WeaveEstimate:
    """Per-sheet 4-fold weave & 2-fold recto-fiber FFT orientation estimates."""

    theta_rad: torch.Tensor     # (K,) gated canonical angle in [-pi/4, +pi/4] (or [-pi/2, +pi/2] if align_recto_90)
    confidence: torch.Tensor    # (K,) 4-fold weave coherence |Q4| / sum(P) in [0, 1] (0 on tiny sheets)
    theta4_raw: torch.Tensor    # (K,) ungated Q4 angle in [-pi/4, +pi/4]
    theta2_recto: torch.Tensor  # (K,) 2-fold recto-side fiber tangent angle in (-pi/2, +pi/2]
    coherence2: torch.Tensor    # (K,) 2-fold recto-side fiber coherence |Q2| / sum(P_recto) in [0, 1]
    valid_frac: torch.Tensor    # (K,) fraction of observed valid (`ok`) pixels per sheet
    active_mask: torch.Tensor   # (K,) bool mask of sheets passing confidence & valid_frac gates


def _radial_tukey_window(
    h: int,
    w: int,
    *,
    flat_radius: float = 0.65,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Strictly SO(2)-isotropic radial Tukey window `(1, H, W)` (zero 0/90 deg border bias)."""
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, w)
    r = torch.sqrt(xx.square() + yy.square())
    rf = float(min(max(flat_radius, 0.0), 0.99))
    span = max(1.0 - rf, 1.0e-6)
    t = ((r - rf) / span).clamp(0.0, 1.0)
    win = 0.5 * (1.0 + torch.cos(math.pi * t))
    win = torch.where(r >= 1.0, torch.zeros_like(win), win)
    return win.unsqueeze(0)


def _normalize_stack_input(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Normalize `(K, D, H, W)` or `(K, 1, D, H, W)` to `(K, D, H, W)`."""
    if x.ndim == 4:
        return x, False
    if x.ndim == 5:
        if x.shape[1] != 1:
            raise ValueError(f"Expected channel dim == 1 for 5D stack, got shape {tuple(x.shape)}")
        return x[:, 0], True
    raise ValueError(f"Expected 4D (K,D,H,W) or 5D (K,1,D,H,W) stack, got shape {tuple(x.shape)}")


def _normalize_ok_mask(
    ok: torch.Tensor | None,
    k: int,
    h: int,
    w: int,
    device: torch.device,
) -> torch.Tensor:
    if ok is None:
        return torch.ones((k, h, w), device=device, dtype=torch.bool)
    if ok.ndim == 4 and ok.shape[1] == 1:
        ok = ok[:, 0]
    if ok.ndim != 3 or tuple(ok.shape) != (k, h, w):
        raise ValueError(f"Expected ok mask of shape {(k, h, w)}, got {tuple(ok.shape)}")
    return ok.to(device=device, dtype=torch.bool)


def _normalize_theta(theta: torch.Tensor | float, k: int, device: torch.device) -> torch.Tensor:
    if isinstance(theta, torch.Tensor):
        t = theta.to(device=device, dtype=torch.float32).reshape(-1)
        if t.numel() == 1 and k != 1:
            t = t.expand(k)
        if t.numel() != k:
            raise ValueError(f"Expected theta with {k} elements (or scalar), got shape {tuple(theta.shape)}")
        return t
    return torch.full((k,), float(theta), device=device, dtype=torch.float32)


@torch.no_grad()
def estimate_weave_moments_fft(
    x: torch.Tensor,
    ok: torch.Tensor | None = None,
    *,
    voxel_um: float = 9.0,
    pitch_min_px: float = 6.0,
    pitch_max_px: float = 24.0,
    f_min: float | None = None,
    f_max: float | None = None,
    half_depth: int = 3,
    conf_thr: float = 0.15,
    min_valid_frac: float = 0.03,
    align_recto_90: bool = False,
    recto_conf2_thr: float = 0.20,
    min_angle_deg: float = 0.0,
) -> WeaveEstimate:
    """Compute per-sheet `Q4_FFT` weave angle, `Q2_FFT` recto-fiber angle, and coherence on GPU/CPU.

    Args:
        x: Peeled CT stack `(K, D, H, W)` or `(K, 1, D, H, W)` ordered `verso -> recto` along `D`.
        ok: Optional `(K, H, W)` bool valid observation mask. Defaults to all-valid.
        voxel_um: Scan voxel pitch in micrometers (scales default pixel pitch band proportionally).
        pitch_min_px, pitch_max_px: Fiber wavelength band in pixels at `9.0 um` (`[6, 24]` px = `54..216 um`).
        f_min, f_max: Optional explicit radial frequency bounds in cycles/pixel (overrides pitch bounds).
        half_depth: Half-width around center slice `z0 = D // 2` (`3` -> `d in [-3..+3]`, 7 slices).
        conf_thr: Minimum 4-fold weave coherence to emit a non-zero rotation angle.
        min_valid_frac: Minimum fraction of `ok` pixels; tinier sheets stay strictly at `theta = 0`.
        align_recto_90: If True and `coherence2 >= recto_conf2_thr`, shift `theta` by `+-pi/2` when
            needed so the recto fiber axis aligns horizontally (`0 deg`) rather than vertically (`90 deg`).
        recto_conf2_thr: Coherence threshold for the optional 90-degree recto-axis disambiguation.

    Returns:
        `WeaveEstimate` containing `(theta_rad, confidence, theta4_raw, theta2_recto, coherence2, ...)`.
    """
    x4, _ = _normalize_stack_input(x)
    k, d, h, w = x4.shape
    dev = x4.device

    if k == 0:
        z_f = torch.empty((0,), device=dev, dtype=torch.float32)
        z_b = torch.empty((0,), device=dev, dtype=torch.bool)
        return WeaveEstimate(z_f, z_f, z_f, z_f, z_f, z_f, z_b)

    ok_b = _normalize_ok_mask(ok, k, h, w, dev)
    valid_frac = ok_b.float().mean(dim=(-2, -1))

    z0 = d // 2
    hd = max(0, int(half_depth))
    z_lo = max(0, z0 - hd)
    z_hi = min(d, z0 + hd + 1)
    xc = x4[:, z_lo:z_hi].to(torch.float32)  # (K, D_sub, H, W)

    w_rad = _radial_tukey_window(h, w, flat_radius=0.65, device=dev, dtype=torch.float32)  # (1, H, W)
    if ok is not None and not bool(ok_b.all().item()):
        k_taper = min(9, max(3, (min(h, w) // 16) | 1))
        pad_t = k_taper // 2
        ok_f = ok_b.float()
        ok_avg = F.avg_pool2d(ok_f.unsqueeze(1), kernel_size=k_taper, stride=1, padding=pad_t).squeeze(1)
        t = ((ok_avg - 0.5) * 2.0).clamp(0.0, 1.0)
        w_ok = (t * t * (3.0 - 2.0 * t)) * ok_f
        w_win = w_ok * w_rad
        # Graceful fallback for narrow strip masks where interior erosion trims too tightly
        too_thin = w_win.sum(dim=(-2, -1)) < 16.0
        if bool(too_thin.any().item()):
            w_win = torch.where(too_thin[:, None, None], ok_f * w_rad, w_win)
    else:
        w_win = w_rad.expand(k, h, w)

    w_win_f64 = w_win.to(torch.float64)
    w_sum_f64 = w_win_f64.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0e-6)  # (K, 1, 1)
    mu_f64 = (xc.to(torch.float64) * w_win_f64[:, None]).sum(dim=(-2, -1), keepdim=True) / w_sum_f64[:, None]
    xc_diff = (xc.to(torch.float64) - mu_f64).to(torch.float32)
    var_weighted = (xc_diff.square() * w_win[:, None]).sum(dim=(-2, -1)).mean(dim=1) / w_sum_f64.squeeze(-1).squeeze(-1).to(torch.float32)
    mu_sq_mean = mu_f64.square().mean(dim=(1, 2, 3)).to(torch.float32)
    has_variance = var_weighted > (1.0e-10 * (mu_sq_mean + 1.0))
    xc_win = xc_diff * w_win[:, None]

    # Per-slice 2D real FFT power spectra: shift-invariant across depth `d`!
    spec = torch.fft.rfft2(xc_win, dim=(-2, -1))
    power_slices = spec.real.square() + spec.imag.square()  # (K, D_sub, H, W//2+1)
    power_all = power_slices.mean(dim=1)
    recto_start = z0 - z_lo
    power_recto = power_slices[:, recto_start:].mean(dim=1)

    fy = torch.fft.fftfreq(h, d=1.0, device=dev, dtype=torch.float32).view(h, 1)
    fx = torch.fft.rfftfreq(w, d=1.0, device=dev, dtype=torch.float32).view(1, w // 2 + 1)
    fr = torch.sqrt(fx.square() + fy.square())

    scale = 9.0 / max(float(voxel_um), 1.0)
    f_lo = float(f_min) if f_min is not None else (1.0 / max(float(pitch_max_px) * scale, 2.5))
    f_hi = float(f_max) if f_max is not None else (1.0 / max(float(pitch_min_px) * scale, 2.2))
    f_hi = min(f_hi, 0.48)
    f_lo = min(max(f_lo, 1.0e-4), f_hi * 0.95)

    band = ((fr >= f_lo) & (fr <= f_hi)).to(torch.float32)
    mult = torch.where((fx > 0.0) & (fx < 0.5 - 1.0e-6), 2.0, 1.0)
    w_freq = (band * mult).unsqueeze(0)  # (1, H, W//2+1)

    phi = torch.atan2(fy, fx)
    cos4 = torch.cos(4.0 * phi).unsqueeze(0)
    sin4 = torch.sin(4.0 * phi).unsqueeze(0)
    # Fiber tangent angle `theta_fiber = phi - pi/2` => `exp(i 2 theta_fiber) = -exp(i 2 phi)`
    cos2_fib = (-torch.cos(2.0 * phi)).unsqueeze(0)
    sin2_fib = (-torch.sin(2.0 * phi)).unsqueeze(0)

    pw4 = power_all * w_freq
    q4_re = (pw4 * cos4).sum(dim=(-2, -1))
    q4_im = (pw4 * sin4).sum(dim=(-2, -1))
    q4_den = pw4.sum(dim=(-2, -1))

    has_energy = has_variance & (q4_den > 1.0e-12) & (valid_frac >= float(min_valid_frac))
    coherence4 = torch.where(
        has_energy,
        (torch.hypot(q4_re, q4_im) / q4_den.clamp_min(1.0e-12)).clamp(0.0, 1.0),
        torch.zeros_like(q4_den),
    )
    theta4_raw = torch.where(
        has_energy,
        0.25 * torch.atan2(q4_im, q4_re),
        torch.zeros_like(q4_den),
    )

    pw2 = power_recto * w_freq
    q2_re = (pw2 * cos2_fib).sum(dim=(-2, -1))
    q2_im = (pw2 * sin2_fib).sum(dim=(-2, -1))
    q2_den = pw2.sum(dim=(-2, -1))

    has_e2 = has_variance & (q2_den > 1.0e-12) & (valid_frac >= float(min_valid_frac))
    coherence2 = torch.where(
        has_e2,
        (torch.hypot(q2_re, q2_im) / q2_den.clamp_min(1.0e-12)).clamp(0.0, 1.0),
        torch.zeros_like(q2_den),
    )
    theta2_recto = torch.where(
        has_e2,
        0.5 * torch.atan2(q2_im, q2_re),
        torch.zeros_like(q2_den),
    )

    theta_sel = theta4_raw
    if align_recto_90:
        # Shortest signed angular difference mod pi in (-pi/2, +pi/2]
        diff = torch.remainder(theta2_recto - theta4_raw + 0.5 * math.pi, math.pi) - 0.5 * math.pi
        need_90 = has_e2 & (coherence2 >= float(recto_conf2_thr)) & (diff.abs() > 0.25 * math.pi)
        shift_90 = torch.where(diff >= 0.0, 0.5 * math.pi, -0.5 * math.pi)
        theta_sel = torch.where(need_90, theta4_raw + shift_90, theta4_raw)

    min_angle_f = float(min_angle_deg)
    if not math.isfinite(min_angle_f) or min_angle_f < 0.0:
        raise ValueError(f"min_angle_deg must be finite and >= 0.0, got {min_angle_deg!r}")
    active = has_energy & (coherence4 >= float(conf_thr))
    if min_angle_f > 0.0:
        min_rad = math.radians(min_angle_f)
        active = active & (theta_sel.abs() >= min_rad)
    theta_rad = torch.where(active, theta_sel, torch.zeros_like(theta_sel))

    return WeaveEstimate(
        theta_rad=theta_rad,
        confidence=coherence4,
        theta4_raw=theta4_raw,
        theta2_recto=theta2_recto,
        coherence2=coherence2,
        valid_frac=valid_frac,
        active_mask=active,
    )


@torch.no_grad()
def estimate_weave_angle_fft(
    x: torch.Tensor,
    ok: torch.Tensor | None = None,
    *,
    voxel_um: float = 9.0,
    pitch_min_px: float = 6.0,
    pitch_max_px: float = 24.0,
    f_min: float | None = None,
    f_max: float | None = None,
    half_depth: int = 3,
    conf_thr: float = 0.15,
    min_valid_frac: float = 0.03,
    align_recto_90: bool = False,
    recto_conf2_thr: float = 0.20,
    min_angle_deg: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate per-sheet `(theta_rad, confidence)` via radial-bandpassed `Q4_FFT`."""
    est = estimate_weave_moments_fft(
        x,
        ok=ok,
        voxel_um=voxel_um,
        pitch_min_px=pitch_min_px,
        pitch_max_px=pitch_max_px,
        f_min=f_min,
        f_max=f_max,
        half_depth=half_depth,
        conf_thr=conf_thr,
        min_valid_frac=min_valid_frac,
        align_recto_90=align_recto_90,
        recto_conf2_thr=recto_conf2_thr,
        min_angle_deg=min_angle_deg,
    )
    return est.theta_rad, est.confidence


def _build_rotation_grid(
    theta: torch.Tensor,
    *,
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
    inverse: bool,
    align_corners: bool = True,
) -> torch.Tensor:
    """Build exact `(K, H_dst, W_dst, 2)` PyTorch sampling grid mapping `dst -> src`.

    Forward (`inverse=False`): canonicalizes fibers at angle `+theta` onto horizontal `0 deg`
    by sampling `p_src = R(+theta) p_dst`.
    Inverse (`inverse=True`): maps canonicalized predictions back to native sheet coordinates
    by sampling `p_src = R(-theta) p_dst`.
    """
    k = int(theta.shape[0])
    h_s, w_s = int(src_hw[0]), int(src_hw[1])
    h_o, w_o = int(dst_hw[0]), int(dst_hw[1])

    ang = -theta if inverse else theta
    c = torch.cos(ang)
    s = torch.sin(ang)

    if align_corners:
        rx_s = float(max(w_s - 1, 1))
        ry_s = float(max(h_s - 1, 1))
        rx_o = float(max(w_o - 1, 1))
        ry_o = float(max(h_o - 1, 1))
    else:
        rx_s = float(max(w_s, 1))
        ry_s = float(max(h_s, 1))
        rx_o = float(max(w_o, 1))
        ry_o = float(max(h_o, 1))

    aff = torch.zeros((k, 2, 3), device=theta.device, dtype=torch.float32)
    aff[:, 0, 0] = c * (rx_o / rx_s)
    aff[:, 0, 1] = -s * (ry_o / rx_s)
    aff[:, 1, 0] = s * (rx_o / ry_s)
    aff[:, 1, 1] = c * (ry_o / ry_s)
    return F.affine_grid(aff, size=(k, 1, h_o, w_o), align_corners=align_corners)


@torch.no_grad()
def rotate_mask_inplane(
    ok: torch.Tensor,
    theta: torch.Tensor | float,
    *,
    pad_px: int = 0,
    align_corners: bool = True,
) -> torch.Tensor:
    """Rotate `(K, H, W)` bool valid mask into the canonicalized frame (strict zero-padding)."""
    if ok.ndim != 3:
        raise ValueError(f"Expected 3D ok mask (K, H, W), got shape {tuple(ok.shape)}")
    k, h, w = ok.shape
    p = int(pad_px)
    if p < 0:
        raise ValueError(f"pad_px must be >= 0, got {p}")
    ok_b = ok.bool()
    if k == 0:
        return torch.empty((0, h + 2 * p, w + 2 * p), device=ok.device, dtype=torch.bool)

    th = _normalize_theta(theta, k, ok.device)
    ok_f = ok_b.float().unsqueeze(1)  # (K, 1, H, W)
    if p > 0:
        ok_f = F.pad(ok_f, (p, p, p, p), mode="constant", value=0.0)
    hp, wp = ok_f.shape[-2], ok_f.shape[-1]

    noop = th.abs() <= 1.0e-6
    if bool(noop.all().item()):
        return (ok_f[:, 0] >= 0.5).contiguous()

    grid = _build_rotation_grid(th, src_hw=(hp, wp), dst_hw=(hp, wp), inverse=False, align_corners=align_corners)
    rot = F.grid_sample(ok_f, grid, mode="bilinear", padding_mode="zeros", align_corners=align_corners)
    if bool(noop.any().item()):
        rot = torch.where(noop[:, None, None, None], ok_f, rot)
    return (rot[:, 0] >= 0.5).contiguous()


@torch.no_grad()
def rotate_stack_inplane(
    x: torch.Tensor,
    theta: torch.Tensor | float,
    ok: torch.Tensor | None = None,
    *,
    pad_px: int = 0,
    pad_mode: str = "reflect",
    padding_mode: str = "zeros",
    mode: str = "bilinear",
    interp_mode: str | None = None,
    align_corners: bool = True,
    zero_outside_ok: bool = True,
) -> torch.Tensor:
    """Rotate `(K, D, H, W)` or `(K, 1, D, H, W)` stack by `-theta` to align weave axes to `(0, 90)`.

    Uses `F.grid_sample(..., mode=eff_mode, align_corners=True)` (`"bilinear"` or `"bicubic"`).
    Zero-angle sheets (`|theta_i| <= 1e-6`) bypass resampling identically so low-confidence or
    near-aligned sheets incur zero interpolation blur. When `ok` is provided and
    `zero_outside_ok=True`, voxels outside the rotated valid `ok` mask are strictly zeroed.
    """
    eff_mode = str(interp_mode if interp_mode is not None else mode).lower()
    if eff_mode not in ("bilinear", "bicubic", "nearest"):
        raise ValueError(f"Unsupported interp_mode/mode: {eff_mode!r}; expected 'bilinear', 'bicubic', or 'nearest'")
    x4, was_5d = _normalize_stack_input(x)
    k, d, h, w = x4.shape
    p = int(pad_px)
    if p < 0:
        raise ValueError(f"pad_px must be >= 0, got {p}")
    in_dtype = x4.dtype
    if k == 0:
        out = torch.empty((0, d, h + 2 * p, w + 2 * p), device=x4.device, dtype=in_dtype)
        return out.unsqueeze(1) if was_5d else out

    th = _normalize_theta(theta, k, x4.device)
    xf = x4.to(torch.float32)
    if p > 0:
        xf = F.pad(xf, (p, p, p, p), mode=pad_mode)
    hp, wp = xf.shape[-2], xf.shape[-1]

    noop = th.abs() <= 1.0e-6
    if bool(noop.all().item()):
        out_f = xf
    else:
        grid = _build_rotation_grid(th, src_hw=(hp, wp), dst_hw=(hp, wp), inverse=False, align_corners=align_corners)
        out_f = F.grid_sample(xf, grid, mode=eff_mode, padding_mode=padding_mode, align_corners=align_corners)
        if eff_mode == "bicubic":
            # Clamp bicubic overshoot strictly to per-slice valid source dynamic range!
            src_min = xf.amin(dim=(-2, -1), keepdim=True)
            src_max = xf.amax(dim=(-2, -1), keepdim=True)
            out_f = torch.minimum(torch.maximum(out_f, src_min), src_max)
        if bool(noop.any().item()):
            out_f = torch.where(noop[:, None, None, None], xf, out_f)

    if ok is not None and zero_outside_ok:
        ok_rot = rotate_mask_inplane(ok, th, pad_px=p, align_corners=align_corners)
        out_f = out_f * ok_rot[:, None].to(out_f.dtype)

    out = out_f.to(dtype=in_dtype).contiguous()
    return out.unsqueeze(1) if was_5d else out


@torch.no_grad()
def unrotate_map_inplane(
    m: torch.Tensor,
    theta: torch.Tensor | float,
    ok: torch.Tensor | None = None,
    *,
    out_hw: tuple[int, int] | None = None,
    padding_mode: str = "zeros",
    mode: str = "bilinear",
    interp_mode: str | None = None,
    align_corners: bool = True,
) -> torch.Tensor:
    """Exact inverse of `rotate_stack_inplane`: map `(K, H, W)` or `(K, C, H, W)` back to native chart.

    Supports direct centered un-cropping to `out_hw = (H_orig, W_orig)` when the forward
    rotation used `pad_px > 0` — zero extra resampling pass, zero corner clipping!
    Supports `interp_mode="bilinear"` or `"bicubic"` (keeping binary masks strictly bilinear/nearest).
    Zero-angle sheets (`|theta_i| <= 1e-6`) return exact unblurred center crops.
    """
    eff_mode = str(interp_mode if interp_mode is not None else mode).lower()
    if eff_mode not in ("bilinear", "bicubic", "nearest"):
        raise ValueError(f"Unsupported interp_mode/mode: {eff_mode!r}; expected 'bilinear', 'bicubic', or 'nearest'")
    if m.ndim == 3:
        m4 = m.unsqueeze(1)
        was_3d = True
    elif m.ndim == 4:
        m4 = m
        was_3d = False
    else:
        raise ValueError(f"Expected 3D (K,H,W) or 4D (K,C,H,W) map, got shape {tuple(m.shape)}")

    k, c, h_s, w_s = m4.shape
    h_o, w_o = (h_s, w_s) if out_hw is None else (int(out_hw[0]), int(out_hw[1]))
    in_dtype = m4.dtype
    if k == 0:
        out = torch.empty((0, c, h_o, w_o), device=m4.device, dtype=in_dtype)
        return out[:, 0] if was_3d else out

    th = _normalize_theta(theta, k, m4.device)
    mf = m4.to(torch.float32)

    noop = th.abs() <= 1.0e-6
    can_exact_crop = (h_s >= h_o) and (w_s >= w_o) and ((h_s - h_o) % 2 == 0) and ((w_s - w_o) % 2 == 0)
    if can_exact_crop:
        ph = (h_s - h_o) // 2
        pw = (w_s - w_o) // 2
        exact_crop = mf[:, :, ph : ph + h_o, pw : pw + w_o]
    else:
        exact_crop = None

    if bool(noop.all().item()) and exact_crop is not None:
        out_f = exact_crop
    else:
        grid = _build_rotation_grid(th, src_hw=(h_s, w_s), dst_hw=(h_o, w_o), inverse=True, align_corners=align_corners)
        out_f = F.grid_sample(mf, grid, mode=eff_mode, padding_mode=padding_mode, align_corners=align_corners)
        if eff_mode == "bicubic":
            # Clamp bicubic overshoot strictly to per-channel source range (e.g. [0, 1] probs / [0, 255] CT)!
            src_min = mf.amin(dim=(-2, -1), keepdim=True)
            src_max = mf.amax(dim=(-2, -1), keepdim=True)
            out_f = torch.minimum(torch.maximum(out_f, src_min), src_max)
        if exact_crop is not None and bool(noop.any().item()):
            out_f = torch.where(noop[:, None, None, None], exact_crop, out_f)

    if ok is not None:
        ok_b = _normalize_ok_mask(ok, k, h_o, w_o, m4.device)
        out_f = out_f * ok_b[:, None].to(out_f.dtype)

    out = out_f.to(dtype=in_dtype).contiguous()
    return out[:, 0] if was_3d else out


__all__ = [
    "WeaveEstimate",
    "estimate_weave_angle_fft",
    "estimate_weave_moments_fft",
    "rotate_mask_inplane",
    "rotate_stack_inplane",
    "unrotate_map_inplane",
]
