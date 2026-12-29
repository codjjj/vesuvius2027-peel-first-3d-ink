"""Triple-Cue Recto/Verso Polarity Engine (100% Prize-Compliant, MIT).

Combines three complementary crop-local + optional-umbilicus polarity signals so
recto-vs-verso orientation never collapses on compressed, grazing, or hairpin-folded wraps:

1. `SignedFiberHead` (~0.68M params at `hidden_ch=64`):
   Compact stride-4 3D U-Net taking `AtlasMiniH` features (`feat_ch=32`) + `ct_std` +
   unsigned `normal_zyx` + `band_prob` + 3 odd-symmetric CT polarity probes
   (`dct_15`, `dct_30`, `lap_15`) + 3 cross-layer tangential fiber-anisotropy probes
   (`daniso_15`, `daniso_rv`, `aniso_hv`), predicting per-voxel `signed_normal`,
   `sign_logit`, and a 4D unit `fiber_embed`. Trainable strictly on non-reserved
   `ATLAS-15k@fabd0c5` + `HARMOS`-aligned `vctomo` volumes.

2. `fibre_side_dir` (zero-cost physical cue inspired by `yuichi916`):
   Measures `log(E_v / E_u)` tangential gradient energy 1 voxel beneath both faces
   of a sheet (recto horizontal fibers yield larger vertical gradients `E_v > E_u`
   than verso vertical fibers `E_u > E_v`).

3. `UmbilicusCurve` & CT-only fallback `estimate_umbilicus_from_crop` +
   smooth `|cos(n, r_umb)|` Bayes gate (`fuse_triple_cue_polarity`):
   - `|cos(n, r_umb)| >= 0.40`: trust umbilicus (`w_umb = 1.0`, zero false flips on round wraps).
   - `|cos(n, r_umb)| <= 0.28`: full hand-off (`w_umb = 0.0`) to `SignedFiberHead` +
     `fibre_side_dir` + optional `AutoFocus.pol_head` (rescues compressed/folded scrolls).
   - Smooth cubic Hermite ramp across `(0.28, 0.40)`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PolarityProbes:
    """Explicit directional CT and tangential fiber-anisotropy polarity probes."""

    dct_15: torch.Tensor     # (B, 1, D, H, W) odd under n -> -n: CT(-1.5n) - CT(+1.5n)
    dct_30: torch.Tensor     # (B, 1, D, H, W) odd under n -> -n: CT(-3.0n) - CT(+3.0n)
    lap_15: torch.Tensor     # (B, 1, D, H, W) even under n -> -n: 0.5*(CT(-1.5n)+CT(+1.5n)) - CT(0)
    daniso_15: torch.Tensor  # (B, 1, D, H, W) odd under n -> -n: aniso(-1.5n) - aniso(+1.5n)
    daniso_rv: torch.Tensor  # (B, 1, D, H, W) odd under n -> -n: (a(-1.5)-a(-4.5)) - (a(+1.5)-a(+4.5))
    aniso_hv: torch.Tensor   # (B, 1, D, H, W) even under n -> -n: (J_z - J_h) / (J_z + J_h + eps)


@dataclass
class SignedFiberOutput:
    """Outputs of `SignedFiberHead`."""

    signed_normal: torch.Tensor  # (B, 3, D, H, W) unit signed normal in ZYX order (papyrus -> recto air)
    sign_logit: torch.Tensor     # (B, 1, D, H, W) logit that input `normal_zyx` already points recto-ward
    fiber_embed: torch.Tensor    # (B, C_f, D, H, W) L2-normalized fiber-continuity embedding


@dataclass(frozen=True)
class FibreSideResult:
    """Zero-cost `log(E_v / E_u)` recto-vs-verso fiber polarity estimate."""

    t6: float           # Size-normalized recto preference score (+ => +normal side is recto, - => -normal side)
    recto_sign: float   # +1.0 or -1.0
    aniso_pos: float    # Mean log(E_v/E_u) at +offset*n
    aniso_neg: float    # Mean log(E_v/E_u) at -offset*n
    confident: bool     # True when |t6| >= confidence_threshold
    n_voxels: int


@dataclass(frozen=True)
class PolarityFusionOutput:
    """Output of `fuse_triple_cue_polarity`."""

    oriented_normal_zyx: torch.Tensor  # (..., 3) or (3, D, H, W) oriented unit normal in ZYX
    recto_logit: torch.Tensor          # Positive => original normal points recto-ward; negative => flip
    flip_mask: torch.Tensor            # Bool tensor where normal was flipped
    umb_weight: torch.Tensor           # Smooth Bayes gate weight in [0, 1]


def _sample_field_offset_3d(field: torch.Tensor, normal_zyx: torch.Tensor, offset_vox: float) -> torch.Tensor:
    """Trilinearly sample `field` `(B, 1, D, H, W)` at `p + offset_vox * normal_zyx` `(B, 3, D, H, W)`."""
    _, _, d, h, w = field.shape
    dev = field.device
    zz = torch.arange(d, device=dev, dtype=torch.float32)
    yy = torch.arange(h, device=dev, dtype=torch.float32)
    xx = torch.arange(w, device=dev, dtype=torch.float32)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    pz = gz[None] + float(offset_vox) * normal_zyx[:, 0]
    py = gy[None] + float(offset_vox) * normal_zyx[:, 1]
    px = gx[None] + float(offset_vox) * normal_zyx[:, 2]
    nx = 2.0 * px / max(w - 1, 1) - 1.0
    ny = 2.0 * py / max(h - 1, 1) - 1.0
    nz = 2.0 * pz / max(d - 1, 1) - 1.0
    grid = torch.stack((nx, ny, nz), dim=-1)  # (B, D, H, W, 3) in (x, y, z) order for grid_sample
    return F.grid_sample(field.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)


def compute_hv_fiber_aniso_3d(ct_std: torch.Tensor, normal_zyx: torch.Tensor) -> torch.Tensor:
    """3D tangential horizontal-vs-vertical fiber anisotropy `(B, 1, D, H, W)` in `[-1, 1]`.

    Positive values indicate horizontal (recto) fibers running perpendicular to scroll `Z`
    (`|grad_Z_tang|^2 > |grad_H_tang|^2`); negative values indicate vertical (verso) fibers.
    Strictly even under `normal_zyx -> -normal_zyx`.
    """
    ct_s = F.avg_pool3d(ct_std.float(), kernel_size=3, stride=1, padding=1)
    gz = F.pad(0.5 * (ct_s[:, :, 2:, :, :] - ct_s[:, :, :-2, :, :]), (0, 0, 0, 0, 1, 1))
    gy = F.pad(0.5 * (ct_s[:, :, :, 2:, :] - ct_s[:, :, :, :-2, :]), (0, 0, 1, 1, 0, 0))
    gx = F.pad(0.5 * (ct_s[:, :, :, :, 2:] - ct_s[:, :, :, :, :-2]), (1, 1, 0, 0, 0, 0))

    nrm = F.normalize(normal_zyx.float(), dim=1, eps=1e-6)
    nz = nrm[:, 0:1]
    ny = nrm[:, 1:2]
    nx = nrm[:, 2:3]
    # Horizontal unit tangent perpendicular to Z=(1,0,0) and nrm: cross(Z, nrm) = (0, -nx, ny)
    h_norm = torch.sqrt((nx * nx + ny * ny).clamp(min=1e-6))
    th_y = -nx / h_norm
    th_x = ny / h_norm
    # Remove normal component of gz so sheet boundaries do not bias fiber anisotropy
    g_n = gz * nz + gy * ny + gx * nx
    gz_t = gz - g_n * nz
    gh_t = gy * th_y + gx * th_x
    jz = F.avg_pool3d(gz_t * gz_t, kernel_size=5, stride=1, padding=2)
    jh = F.avg_pool3d(gh_t * gh_t, kernel_size=5, stride=1, padding=2)
    return (jz - jh) / (jz + jh + 1e-3)


def compute_polarity_probes(ct_std: torch.Tensor, normal_zyx: torch.Tensor) -> PolarityProbes:
    """Compute the 3 directional CT probes and 3 cross-layer fiber-anisotropy probes."""
    if ct_std.ndim == 4:
        ct_std = ct_std[:, None]
    nrm = F.normalize(normal_zyx.float(), dim=1, eps=1e-6)

    ct_m15 = _sample_field_offset_3d(ct_std, nrm, -1.5)
    ct_p15 = _sample_field_offset_3d(ct_std, nrm, +1.5)
    ct_m30 = _sample_field_offset_3d(ct_std, nrm, -3.0)
    ct_p30 = _sample_field_offset_3d(ct_std, nrm, +3.0)
    dct_15 = ct_m15 - ct_p15
    dct_30 = ct_m30 - ct_p30
    lap_15 = 0.5 * (ct_m15 + ct_p15) - ct_std.float()

    aniso_hv = compute_hv_fiber_aniso_3d(ct_std, nrm)
    a_m15 = _sample_field_offset_3d(aniso_hv, nrm, -1.5)
    a_p15 = _sample_field_offset_3d(aniso_hv, nrm, +1.5)
    a_m45 = _sample_field_offset_3d(aniso_hv, nrm, -4.5)
    a_p45 = _sample_field_offset_3d(aniso_hv, nrm, +4.5)
    daniso_15 = a_m15 - a_p15
    daniso_rv = (a_m15 - a_m45) - (a_p15 - a_p45)

    return PolarityProbes(
        dct_15=dct_15,
        dct_30=dct_30,
        lap_15=lap_15,
        daniso_15=daniso_15,
        daniso_rv=daniso_rv,
        aniso_hv=aniso_hv,
    )


class _ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(8, out_ch)
        self.c2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.g1(self.c1(x)))
        y = self.g2(self.c2(y)) + self.skip(x)
        return F.silu(y)


class SignedFiberHead(nn.Module):
    """Compact stride-4 3D U-Net (~0.68M params at hidden_ch=48)
    for per-voxel recto polarity and tangential fiber-continuity embeddings.

    Inputs:
      - `feat`: `(B, feat_ch=32, D, H, W)` from `AtlasMiniH-3DINKOK`
      - `ct_raw`: `(B, 1, D, H, W)` or `(B, D, H, W)` raw CT
      - `normal_zyx`: `(B, 3, D, H, W)` unsigned surface normal in ZYX order
      - `band_prob`: `(B, 1, D, H, W)` recto band probability
    Total concatenated input channels = `feat_ch(32) + ct_std(1) + normal_zyx(3) + band_prob(1)
    + dct_15/dct_30/lap_15(3) + daniso_15/daniso_rv/aniso_hv(3) = 43` (or `40` if `use_fiber_aniso_probes=False`).
    """

    def __init__(
        self,
        *,
        feat_ch: int = 32,
        hidden_ch: int = 48,
        fiber_dim: int = 4,
        use_fiber_aniso_probes: bool = True,
    ) -> None:
        super().__init__()
        if hidden_ch % 8 != 0:
            raise ValueError(f"hidden_ch must be divisible by 8 for GroupNorm, got {hidden_ch}")
        self.feat_ch = int(feat_ch)
        self.hidden_ch = int(hidden_ch)
        self.fiber_dim = int(fiber_dim)
        self.use_fiber_aniso_probes = bool(use_fiber_aniso_probes)

        in_ch = self.feat_ch + 1 + 3 + 1 + 3 + (3 if self.use_fiber_aniso_probes else 0)
        self.in_channels = in_ch

        self.stem = _ResBlock3D(in_ch, hidden_ch)
        self.down1 = nn.Sequential(
            nn.Conv3d(hidden_ch, hidden_ch, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
            _ResBlock3D(hidden_ch, hidden_ch),
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(hidden_ch, hidden_ch, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
            _ResBlock3D(hidden_ch, hidden_ch),
        )
        self.fuse = _ResBlock3D(hidden_ch * 2, hidden_ch)

        self.signed_normal_head = nn.Conv3d(hidden_ch, 3, 1)
        self.sign_logit_head = nn.Conv3d(hidden_ch, 1, 1)
        self.fiber_head = nn.Conv3d(hidden_ch, self.fiber_dim, 1)

    def forward(
        self,
        feat: torch.Tensor,
        ct_raw: torch.Tensor,
        normal_zyx: torch.Tensor,
        band_prob: torch.Tensor,
    ) -> SignedFiberOutput:
        raw = ct_raw.float()
        if raw.ndim == 4:
            raw = raw[:, None]
        if band_prob.ndim == 4:
            band_prob = band_prob[:, None]
        # Match AtlasMiniH `standardise_ct` identically whether passed raw uint8 CT [0..255] or pre-standardized ct_std
        if float(raw.abs().max().item()) > 10.0:
            fg = raw > 0.0
            cnt = fg.float().sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
            mean = (raw * fg.float()).sum(dim=(2, 3, 4), keepdim=True) / cnt
            var = (((raw - mean) ** 2) * fg.float()).sum(dim=(2, 3, 4), keepdim=True) / cnt
            ct_std = torch.where(fg, (raw - mean) / torch.sqrt(var).clamp(min=1e-4), torch.zeros_like(raw))
        else:
            ct_std = raw
        nrm = F.normalize(normal_zyx.float(), dim=1, eps=1e-6)

        probes = compute_polarity_probes(ct_std, nrm)
        feats_in = [
            feat.to(ct_std.dtype),
            ct_std,
            nrm,
            band_prob.to(ct_std.dtype),
            probes.dct_15,
            probes.dct_30,
            probes.lap_15,
        ]
        if self.use_fiber_aniso_probes:
            feats_in.extend([probes.daniso_15, probes.daniso_rv, probes.aniso_hv])

        x = torch.cat(feats_in, dim=1)
        h0 = self.stem(x)
        h1 = self.down1(h0)
        h2 = self.down2(h1)
        # Global context residual aggregates polarity across the tile while preserving local hairpins
        h2 = h2 + 0.5 * h2.mean(dim=(2, 3, 4), keepdim=True)
        u1 = h1 + F.interpolate(h2, size=h1.shape[2:], mode="trilinear", align_corners=False)
        u0 = F.interpolate(u1, size=h0.shape[2:], mode="trilinear", align_corners=False)
        fused = self.fuse(torch.cat((h0, u0), dim=1))

        signed_normal = F.normalize(self.signed_normal_head(fused).float(), dim=1, eps=1e-6)
        sign_logit = self.sign_logit_head(fused).float()
        fiber_embed = F.normalize(self.fiber_head(fused).float(), dim=1, eps=1e-6)
        return SignedFiberOutput(
            signed_normal=signed_normal,
            sign_logit=sign_logit,
            fiber_embed=fiber_embed,
        )

    @torch.inference_mode()
    def orient_normals(
        self,
        normal_zyx: torch.Tensor,
        out: SignedFiberOutput,
        *,
        smooth_kernel: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Orient crisp unsigned normals per-voxel using `out`, returning `(oriented_normal_zyx, score)`."""
        nrm = F.normalize(normal_zyx.float(), dim=1, eps=1e-6)
        dot_n = (nrm * out.signed_normal.float()).sum(dim=1, keepdim=True)
        score = dot_n + 0.5 * torch.tanh(out.sign_logit.float())
        if smooth_kernel > 1:
            pad = smooth_kernel // 2
            score = F.avg_pool3d(score, kernel_size=smooth_kernel, stride=1, padding=pad)
        sgn = torch.where(score >= 0.0, 1.0, -1.0)
        return F.normalize(nrm * sgn, dim=1, eps=1e-6), score


def compute_signed_fiber_losses(
    out: SignedFiberOutput,
    *,
    ct_raw: torch.Tensor,
    normal_zyx: torch.Tensor,
    band_prob: torch.Tensor,
    gt_normal_zyx: torch.Tensor,
    sheet_mask: torch.Tensor,
    w_sign_bce: float = 0.5,
    w_ct_pol: float = 0.15,
    w_fiber_contrast: float = 0.25,
    n_contrast_pts: int = 1024,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Supervision loss for `SignedFiberHead` strictly on non-reserved `ATLAS-15k@fabd0c5` + `vctomo` cubes."""
    mask = (sheet_mask > 0.5).float()
    if mask.ndim == 4:
        mask = mask[:, None]
    if band_prob.ndim == 4:
        band_prob = band_prob[:, None]

    gt_n = F.normalize(gt_normal_zyx.float(), dim=1, eps=1e-6)
    gt_ok = (gt_normal_zyx.float().norm(dim=1, keepdim=True) > 0.25).float()
    m_n = mask * gt_ok
    m_sum = m_n.sum().clamp(min=1.0)

    cos_sim = (out.signed_normal * gt_n).sum(dim=1, keepdim=True)
    loss_cos = ((1.0 - cos_sim) * m_n).sum() / m_sum

    dot_q = (F.normalize(normal_zyx.float(), dim=1, eps=1e-6) * gt_n).sum(dim=1, keepdim=True)
    m_q = m_n * (dot_q.abs() > 0.15).float()
    if float(m_q.sum().item()) > 0.0:
        sign_tgt = (dot_q > 0.0).float()
        bce = F.binary_cross_entropy_with_logits(out.sign_logit, sign_tgt, reduction="none")
        loss_sign_bce = (bce * m_q).sum() / m_q.sum().clamp(min=1.0)
    else:
        loss_sign_bce = out.sign_logit.new_zeros(())

    raw = ct_raw.float()
    if raw.ndim == 4:
        raw = raw[:, None]
    if float(raw.abs().max().item()) > 10.0:
        fg = raw > 0.0
        cnt = fg.float().sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
        mean = (raw * fg.float()).sum(dim=(2, 3, 4), keepdim=True) / cnt
        var = (((raw - mean) ** 2) * fg.float()).sum(dim=(2, 3, 4), keepdim=True) / cnt
        ct_std = torch.where(fg, (raw - mean) / torch.sqrt(var).clamp(min=1e-4), torch.zeros_like(raw))
    else:
        ct_std = raw
    b_mask = (band_prob.detach() > 0.45).float()
    if float(b_mask.sum().item()) > 0.0 and w_ct_pol > 0.0:
        ct_pap = _sample_field_offset_3d(ct_std, out.signed_normal, -2.0)
        ct_air = _sample_field_offset_3d(ct_std, out.signed_normal, +2.0)
        loss_ct_pol = (F.softplus(0.25 - (ct_pap - ct_air)) * b_mask).sum() / b_mask.sum().clamp(min=1.0)
    else:
        loss_ct_pol = out.signed_normal.new_zeros(())

    loss_fiber = out.fiber_embed.new_zeros(())
    if w_fiber_contrast > 0.0:
        _, _, d, h, w = out.fiber_embed.shape
        dev = out.fiber_embed.device
        band_idx = torch.nonzero(band_prob[:, 0] > 0.45, as_tuple=False)
        if band_idx.shape[0] >= 16:
            if band_idx.shape[0] > n_contrast_pts:
                perm = torch.randperm(band_idx.shape[0], device=dev)[:n_contrast_pts]
                band_idx = band_idx[perm]
            ib, iz, iy, ix = band_idx[:, 0], band_idx[:, 1], band_idx[:, 2], band_idx[:, 3]
            f_anchor = out.fiber_embed[ib, :, iz, iy, ix]
            n_anchor = F.normalize(normal_zyx[ib, :, iz, iy, ix].detach().float(), dim=1, eps=1e-6)
            rand_v = torch.randn_like(n_anchor)
            tan_v = F.normalize(rand_v - (rand_v * n_anchor).sum(dim=1, keepdim=True) * n_anchor, dim=1, eps=1e-6)
            pz = (iz.float() + 3.0 * tan_v[:, 0]).round().long().clamp(0, d - 1)
            py = (iy.float() + 3.0 * tan_v[:, 1]).round().long().clamp(0, h - 1)
            px = (ix.float() + 3.0 * tan_v[:, 2]).round().long().clamp(0, w - 1)
            f_pos = out.fiber_embed[ib, :, pz, py, px]
            ok_pos = band_prob[ib, 0, pz, py, px] > 0.35

            sgn_r = torch.where(torch.rand(band_idx.shape[0], device=dev) > 0.5, 1.0, -1.0)
            nz_i = (iz.float() + 9.0 * sgn_r * n_anchor[:, 0]).round().long().clamp(0, d - 1)
            ny_i = (iy.float() + 9.0 * sgn_r * n_anchor[:, 1]).round().long().clamp(0, h - 1)
            nx_i = (ix.float() + 9.0 * sgn_r * n_anchor[:, 2]).round().long().clamp(0, w - 1)
            f_neg = out.fiber_embed[ib, :, nz_i, ny_i, nx_i]
            ok_neg = band_prob[ib, 0, nz_i, ny_i, nx_i] > 0.35

            terms = []
            if bool(ok_pos.any().item()):
                terms.append((1.0 - (f_anchor[ok_pos] * f_pos[ok_pos]).sum(dim=1)).mean())
            if bool(ok_neg.any().item()):
                terms.append(F.relu((f_anchor[ok_neg] * f_neg[ok_neg]).sum(dim=1) - 0.15).mean())
            if terms:
                loss_fiber = sum(terms) / float(len(terms))

    total = loss_cos + w_sign_bce * loss_sign_bce + w_ct_pol * loss_ct_pol + w_fiber_contrast * loss_fiber
    stats = {
        "loss": float(total.item()),
        "loss_cos": float(loss_cos.item()),
        "loss_sign_bce": float(loss_sign_bce.item()),
        "loss_ct_pol": float(loss_ct_pol.item()),
        "loss_fiber": float(loss_fiber.item()),
        "signed_cos": float((cos_sim * m_n).sum().item() / m_sum.item()),
    }
    return total, stats


@torch.inference_mode()
def fibre_side_dir(
    ct_u8: Union[np.ndarray, torch.Tensor],
    normal_zyx: torch.Tensor,
    band_mask: torch.Tensor,
    *,
    sample_offset_vox: float = 1.5,
    confidence_threshold: float = 1.0,
) -> FibreSideResult:
    """Zero-cost `log(E_v / E_u)` recto-vs-verso fiber orientation cue (inspired by `yuichi916`).

    Evaluates tangential `log((E_v + eps) / (E_u + eps))` at `+sample_offset_vox * n` vs
    `-sample_offset_vox * n` on active sheet voxels. On papyrus, horizontal recto fibers
    produce higher vertical gradient energy (`E_v > E_u`, positive `log(E_v/E_u)`) while
    vertical verso fibers produce higher horizontal gradient energy (`E_u > E_v`, negative).

    Returns a positive `t6` if the `+normal_zyx` side exhibits stronger recto horizontal fibers.
    """
    ct = torch.as_tensor(ct_u8, dtype=torch.float32, device=normal_zyx.device)
    if ct.ndim == 3:
        ct = ct[None, None]
    elif ct.ndim == 4:
        ct = ct[:, None]
    nrm = normal_zyx.float()
    if nrm.ndim == 4:
        nrm = nrm[None]
    nrm = F.normalize(nrm, dim=1, eps=1e-6)
    mask = band_mask.bool()
    if mask.ndim == 3:
        mask = mask[None, None]
    elif mask.ndim == 4:
        mask = mask[:, None]

    # Tangential gradient energy E_v (along Z, across horizontal fibers) vs E_u (horizontal, across vertical fibers)
    ct_s = F.avg_pool3d(ct, kernel_size=3, stride=1, padding=1)
    gz = F.pad(0.5 * (ct_s[:, :, 2:, :, :] - ct_s[:, :, :-2, :, :]), (0, 0, 0, 0, 1, 1))
    gy = F.pad(0.5 * (ct_s[:, :, :, 2:, :] - ct_s[:, :, :, :-2, :]), (0, 0, 1, 1, 0, 0))
    gx = F.pad(0.5 * (ct_s[:, :, :, :, 2:] - ct_s[:, :, :, :, :-2]), (1, 1, 0, 0, 0, 0))

    nz, ny, nx = nrm[:, 0:1], nrm[:, 1:2], nrm[:, 2:3]
    h_norm = torch.sqrt((nx * nx + ny * ny).clamp(min=1e-6))
    th_y, th_x = -nx / h_norm, ny / h_norm
    g_n = gz * nz + gy * ny + gx * nx
    gz_t = gz - g_n * nz
    gh_t = gy * th_y + gx * th_x

    e_v = F.avg_pool3d(gz_t * gz_t, kernel_size=5, stride=1, padding=2)
    e_u = F.avg_pool3d(gh_t * gh_t, kernel_size=5, stride=1, padding=2)
    log_aniso = torch.log((e_v + 1e-4) / (e_u + 1e-4))

    an_pos = _sample_field_offset_3d(log_aniso, nrm, +sample_offset_vox)
    an_neg = _sample_field_offset_3d(log_aniso, nrm, -sample_offset_vox)

    n_vox = int(mask.sum().item())
    if n_vox < 16:
        return FibreSideResult(
            t6=0.0,
            recto_sign=1.0,
            aniso_pos=0.0,
            aniso_neg=0.0,
            confident=False,
            n_voxels=n_vox,
        )

    diff = (an_pos - an_neg)[mask]
    mean_pos = float(an_pos[mask].mean().item())
    mean_neg = float(an_neg[mask].mean().item())
    mean_diff = float(diff.mean().item())
    std_diff = float(diff.std().item())
    # Size-normalized t-like statistic (effective independent patches ~ n_vox / 64)
    n_eff = max(1.0, float(n_vox) / 64.0)
    t6 = mean_diff / (max(std_diff, 1e-3) / math.sqrt(n_eff))
    recto_sign = 1.0 if t6 >= 0.0 else -1.0
    return FibreSideResult(
        t6=float(t6),
        recto_sign=recto_sign,
        aniso_pos=mean_pos,
        aniso_neg=mean_neg,
        confident=abs(t6) >= float(confidence_threshold),
        n_voxels=n_vox,
    )


class UmbilicusCurve:
    """Piecewise-linear scroll umbilicus curve `z -> (y, x)` (Exception 1 under prize rules)."""

    def __init__(self, z_coords: Sequence[float], y_coords: Sequence[float], x_coords: Sequence[float]) -> None:
        z = np.asarray(z_coords, dtype=np.float64)
        y = np.asarray(y_coords, dtype=np.float64)
        x = np.asarray(x_coords, dtype=np.float64)
        if z.ndim != 1 or len(z) == 0 or not (len(z) == len(y) == len(x)):
            raise ValueError("Umbilicus coordinates must be non-empty 1D sequences of equal length")
        order = np.argsort(z)
        self.z = z[order]
        self.y = y[order]
        self.x = x[order]

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "UmbilicusCurve":
        """Load umbilicus curve from `.txt` (`x,y,z` CSV lines) or `.json`."""
        p = Path(path)
        text = p.read_text(encoding="utf-8").strip()
        if p.suffix.lower() == ".json":
            obj = json.loads(text)
            if isinstance(obj, dict) and "control_points" in obj:
                # Official Vesuvius umbilicus JSON: control_points in [x, y, z]
                pts = np.asarray(obj["control_points"], dtype=np.float64)
                return cls(pts[:, 2], pts[:, 1], pts[:, 0])
            if isinstance(obj, dict) and "zyx" in obj:
                pts = np.asarray(obj["zyx"], dtype=np.float64)
                return cls(pts[:, 0], pts[:, 1], pts[:, 2])
            if isinstance(obj, dict) and "points" in obj:
                pts = np.asarray(obj["points"], dtype=np.float64)
                # ToukoUrsin JSON marks coordinate_order="zyx" or monotonic column 0; detect explicitly!
                order = str(obj.get("coordinate_order", obj.get("order", ""))).lower()
                if order == "zyx" or (
                    order == ""
                    and len(pts) >= 2
                    and np.all(np.diff(pts[:, 0]) >= 0)
                    and not np.all(np.diff(pts[:, 2]) >= 0)
                ):
                    return cls(pts[:, 0], pts[:, 1], pts[:, 2])
                return cls(pts[:, 2], pts[:, 1], pts[:, 0])
            if isinstance(obj, dict) and all(k in obj for k in ("z", "y", "x")):
                return cls(obj["z"], obj["y"], obj["x"])
            if isinstance(obj, list):
                pts = np.asarray(obj, dtype=np.float64)
                return cls(pts[:, 2], pts[:, 1], pts[:, 0])
            raise ValueError(f"Unsupported umbilicus JSON structure in {p}")
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [float(tok) for tok in line.replace(",", " ").split()]
            if len(parts) >= 3:
                rows.append(parts[:3])
        pts = np.asarray(rows, dtype=np.float64)
        # Standard Vesuvius umbilicus.txt stores (x, y, z)
        return cls(pts[:, 2], pts[:, 1], pts[:, 0])

    def center_yx(self, z: Union[float, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        zf = np.asarray(z, dtype=np.float64)
        uy = np.interp(zf, self.z, self.y)
        ux = np.interp(zf, self.z, self.x)
        return uy, ux

    def inward_radial_zyx(self, z: float, y: float, x: float) -> np.ndarray:
        """Unit vector in `(z, y, x)` pointing INWARD from `(z, y, x)` toward the umbilicus."""
        uy, ux = self.center_yx(z)
        dy = float(uy) - float(y)
        dx = float(ux) - float(x)
        norm = math.hypot(dy, dx)
        if norm < 1e-6:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, dy / norm, dx / norm], dtype=np.float32)

    def outward_radial_zyx(self, z: float, y: float, x: float) -> np.ndarray:
        """Unit vector in `(z, y, x)` pointing OUTWARD away from the umbilicus."""
        return -self.inward_radial_zyx(z, y, x)


@torch.inference_mode()
def estimate_umbilicus_from_crop(
    ct_u8: Union[np.ndarray, torch.Tensor],
    *,
    normal_zyx: Optional[torch.Tensor] = None,
    conf_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """CT-only crop-local umbilicus center `(y_center, x_center)` estimator.

    Solves the weighted least-squares intersection of sheet normal lines in the XY plane:
        min_c sum_i w_i * || (I - n_i n_i^T) (p_i - c) ||^2
    where `n_i = (ny, nx) / hypot(ny, nx)` are local sheet normals (orthogonal to wraps,
    so their lines converge near the scroll umbilicus!).
    """
    ct = torch.as_tensor(ct_u8, dtype=torch.float32)
    d, h, w = ct.shape
    if normal_zyx is None:
        ct_s = F.avg_pool3d(ct[None, None], kernel_size=3, stride=2, padding=1)
        gy = F.pad(0.5 * (ct_s[:, :, :, 2:, :] - ct_s[:, :, :, :-2, :]), (0, 0, 1, 1, 0, 0))[0, 0]
        gx = F.pad(0.5 * (ct_s[:, :, :, :, 2:] - ct_s[:, :, :, :, :-2]), (1, 1, 0, 0, 0, 0))[0, 0]
        mag = torch.sqrt(gy * gy + gx * gx + 1e-8)
        ny = gy / mag
        nx = gx / mag
        weights = mag * (ct_s[0, 0] > 0).float()
        scale_y = h / float(ny.shape[1])
        scale_x = w / float(nx.shape[2])
    else:
        nrm = normal_zyx.float().cpu()
        if nrm.ndim == 5:
            nrm = nrm[0]
        ny_raw, nx_raw = nrm[1], nrm[2]
        mag = torch.sqrt(ny_raw * ny_raw + nx_raw * nx_raw + 1e-8)
        ny = ny_raw / mag
        nx = nx_raw / mag
        weights = (conf_mask.float().cpu() if conf_mask is not None else torch.ones_like(mag)) * (mag > 0.25).float()
        scale_y = h / float(ny.shape[1])
        scale_x = w / float(nx.shape[2])

    # Project onto orthogonal tangent t = (-nx, ny) so t . (c - p) = 0
    ty = -nx
    tx = ny
    dd, hh, ww = ny.shape
    yy = (torch.arange(hh, dtype=torch.float32) + 0.5) * scale_y
    xx = (torch.arange(ww, dtype=torch.float32) + 0.5) * scale_x
    gy_grid, gx_grid = torch.meshgrid(yy, xx, indexing="ij")
    py = gy_grid[None].expand(dd, hh, ww)
    px = gx_grid[None].expand(dd, hh, ww)

    # Normal equations for A * [cy, cx]^T = b where each row is sqrt(w_i) * [ty, tx] . c = sqrt(w_i) * (ty*py + tx*px)
    w_flat = weights.reshape(-1).double()
    ty_f = ty.reshape(-1).double()
    tx_f = tx.reshape(-1).double()
    rhs_f = ty_f * py.reshape(-1).double() + tx_f * px.reshape(-1).double()

    a00 = float((w_flat * ty_f * ty_f).sum().item())
    a01 = float((w_flat * ty_f * tx_f).sum().item())
    a11 = float((w_flat * tx_f * tx_f).sum().item())
    b0 = float((w_flat * ty_f * rhs_f).sum().item())
    b1 = float((w_flat * tx_f * rhs_f).sum().item())

    # Weak Tikhonov regularization toward crop center for degenerate flat crops
    reg = 1e-4 * (a00 + a11 + 1.0)
    a00 += reg
    a11 += reg
    b0 += reg * (h * 0.5)
    b1 += reg * (w * 0.5)

    det = a00 * a11 - a01 * a01
    if abs(det) < 1e-12:
        return (h * 0.5, w * 0.5)
    cy = (a11 * b0 - a01 * b1) / det
    cx = (-a01 * b0 + a00 * b1) / det
    return (float(cy), float(cx))


def _smooth_hermite_gate(abs_cos: torch.Tensor, low: float = 0.28, high: float = 0.40) -> torch.Tensor:
    """Smooth C^1 Hermite gate: 0 for |cos| <= low, 1 for |cos| >= high."""
    if high <= low:
        raise ValueError(f"Expected high > low, got low={low}, high={high}")
    t = ((abs_cos - low) / (high - low)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fuse_triple_cue_polarity(
    normal_zyx: torch.Tensor,
    *,
    inward_umb_zyx: Optional[torch.Tensor] = None,
    signed_fiber_logit: Optional[torch.Tensor] = None,
    fibre_t6: Optional[Union[float, torch.Tensor]] = None,
    autofocus_pol_logit: Optional[Union[float, torch.Tensor]] = None,
    umb_low: float = 0.28,
    umb_high: float = 0.40,
    umb_gain: float = 6.0,
    fiber_head_gain: float = 1.5,
    fibre_cue_gain: float = 1.2,
    autofocus_gain: float = 1.5,
) -> PolarityFusionOutput:
    """Fuse umbilicus, `SignedFiberHead`, `fibre_side_dir`, and optional `AutoFocus.pol_head`
    via a smooth `|cos(n, r_umb)|` Bayes gate.

    Convention: `normal_zyx` has shape `(3, ...)` in ZYX order. Positive fused `recto_logit`
    means `normal_zyx` already points recto-ward (inward toward the scroll center); negative
    flips `normal_zyx -> -normal_zyx`.

    Gating behavior:
    - `|cos(n, r_umb)| >= umb_high (0.40)`: `w_umb = 1.0` -> trusts umbilicus completely.
    - `|cos(n, r_umb)| <= umb_low (0.28)`: `w_umb = 0.0` -> hands off completely to local
      cues (`SignedFiberHead` + `fibre_side_dir` + `AutoFocus.pol_head`).
    - Between `0.28` and `0.40`: smooth cubic Hermite interpolation of log-odds.
    """
    if normal_zyx.shape[0] != 3:
        raise ValueError(f"Expected normal_zyx with leading channel dim 3, got {tuple(normal_zyx.shape)}")
    nrm = F.normalize(normal_zyx.float(), dim=0, eps=1e-6)
    spatial = nrm.shape[1:]
    dev = nrm.device

    # 1. Local non-umbilicus log-odds
    local_logit = torch.zeros(spatial, device=dev, dtype=torch.float32)
    if signed_fiber_logit is not None:
        sf = signed_fiber_logit.float().to(dev)
        if sf.ndim == len(spatial) + 1 and sf.shape[0] == 1:
            sf = sf[0]
        local_logit = local_logit + float(fiber_head_gain) * sf
    if fibre_t6 is not None:
        t6_t = torch.as_tensor(fibre_t6, device=dev, dtype=torch.float32)
        local_logit = local_logit + float(fibre_cue_gain) * torch.tanh(t6_t / 3.0)
    if autofocus_pol_logit is not None:
        af_t = torch.as_tensor(autofocus_pol_logit, device=dev, dtype=torch.float32)
        local_logit = local_logit + float(autofocus_gain) * af_t

    # 2. Umbilicus cue + smooth Bayes gate
    if inward_umb_zyx is not None:
        r_umb = torch.as_tensor(inward_umb_zyx, device=dev, dtype=torch.float32)
        if r_umb.ndim == 1:
            r_umb = r_umb.view(3, *([1] * len(spatial)))
        r_norm = r_umb.norm(dim=0, keepdim=True)
        valid_umb = (r_norm[0] > 1e-5).float()
        r_unit = r_umb / r_norm.clamp_min(1e-6)
        cos_umb = (nrm * r_unit).sum(dim=0)
        w_umb = _smooth_hermite_gate(cos_umb.abs(), low=umb_low, high=umb_high) * valid_umb
        umb_logit = float(umb_gain) * cos_umb
        recto_logit = w_umb * umb_logit + (1.0 - w_umb) * local_logit
    else:
        w_umb = torch.zeros(spatial, device=dev, dtype=torch.float32)
        recto_logit = local_logit

    flip_mask = recto_logit < 0.0
    sgn = torch.where(flip_mask, -1.0, 1.0)
    oriented = F.normalize(nrm * sgn[None], dim=0, eps=1e-6)
    return PolarityFusionOutput(
        oriented_normal_zyx=oriented,
        recto_logit=recto_logit,
        flip_mask=flip_mask,
        umb_weight=w_umb,
    )
