"""Cleanroom MIT 223.4M-parameter 16-plane 3D ResUNet (`ParankeResUNet3D`, Family #4).

Architecture matches `DeepResidualUNet(deeper=False)` from MIT-licensed
`priyankaranke/vesuvius-studio-multiscroll-cpt` (`paranke/vesuvius-studio-multiscroll-cpt-20261023`
& `paranke/vesuvius-expanded9-resunet`, CC BY-NC 4.0 weights):
  - Pure 3D GroupNorm + SiLU residual U-Net (`widths=(48, 96, 192, 384, 640)`),
    4 down/up stages (first stage preserves depth `16 -> 16`, stages 1..3 halve depth `16 -> 8 -> 4 -> 2`),
    trilinear upsampling + 1x1 channel fusion, and learned global 16-plane softmax depth pooling.
  - Input contract (empirically verified against upstream `inference.py` and held-out `PHerc1447`):
      * Shape `(B, 1, 16, H, W)` in physical `verso -> recto` (`ASC`) depth order (slicing `[:16]`,
        i.e., offsets `-8..+7`, from `PeelFirst`'s 17-slice stack).
      * Normalization: raw uint8 CT `[0, 255]` -> `.float().clamp(0.0, 200.0).div(255.0)` (NOT `fast_mad`!).
      * Native single-pass inference works cleanly at `128x128`, `224x224`, and `256x256` (zero sub-tiling!).
  - Provenance compliance: zero GP2027 scrolls, zero `PHerc1447`, zero lockbox (`PHerc0841` in-dist disclosed).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from vesuvius3d.readers.koine_planar import _strip_key_prefixes, read_safetensors_metadata


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(32, channels), channels)


class MaskedGroupNorm3d(nn.GroupNorm):
    """State-dict-compatible `nn.GroupNorm` subclass supporting pure-functional branchless valid-pixel masking.

    When `base_mask` is `None` (default), delegates directly to `nn.GroupNorm.forward` with zero overhead
    and bit-exact parity. When active (a `(B, 1, H_in, W_in)` float32 valid mask tensor), computes
    per-group `(mean, var)` strictly over valid papyrus pixels with ZERO CPU-GPU `.item()` syncs,
    ZERO mutable state (100% `torch.compile` and gradient-checkpoint safe), and ZERO branch divergence
    (batch items with `< 16` valid pixels branchlessly use an all-ones mask = exact standard GroupNorm).
    """

    def __init__(self, num_groups: int, num_channels: int) -> None:
        super().__init__(num_groups, num_channels)

    def forward(self, x: torch.Tensor, base_mask: torch.Tensor | None = None) -> torch.Tensor:
        if base_mask is None or x.ndim != 5:
            return super().forward(x)
        b, c, d, h, w = x.shape
        if int(base_mask.shape[0]) != b:
            return super().forward(x)
        if int(base_mask.shape[-2]) == h and int(base_mask.shape[-1]) == w:
            m_hw = base_mask
        else:
            m_hw = (F.interpolate(base_mask, size=(h, w), mode="area") > 0.25).to(dtype=torch.float32)

        px_cnt = m_hw.sum(dim=(-2, -1), keepdim=True)  # (B, 1, 1, 1)
        m_eff = torch.where(px_cnt >= 16.0, m_hw, torch.ones_like(m_hw))
        g = self.num_groups
        cg = c // g
        xf = x.float().view(b, g, cg, d, h, w)
        mg = m_eff.view(b, 1, 1, 1, h, w)
        denom = (m_eff.sum(dim=(-2, -1), keepdim=True).view(b, 1, 1, 1, 1, 1) * float(cg * d)).clamp_min(1.0)
        mu = (xf * mg).sum(dim=(2, 3, 4, 5), keepdim=True) / denom
        var = ((xf - mu).square() * mg).sum(dim=(2, 3, 4, 5), keepdim=True) / denom
        yn = ((xf - mu) * torch.rsqrt(var + float(self.eps))).view(b, c, d, h, w)
        if self.affine:
            yn = yn * self.weight.float().view(1, c, 1, 1, 1) + self.bias.float().view(1, c, 1, 1, 1)
        return yn.to(dtype=x.dtype)


def _run_seq_masked(seq: nn.Sequential, x: torch.Tensor, base_mask: torch.Tensor | None) -> torch.Tensor:
    if base_mask is None:
        return seq(x)
    for mod in seq:
        if isinstance(mod, MaskedGroupNorm3d):
            x = mod(x, base_mask=base_mask)
        else:
            x = mod(x)
    return x


def _make_norm3d(
    channels: int,
    *,
    norm_type: str = "group",
    use_masked_gn: bool = False,
) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm3d(channels)
    if norm_type != "group":
        raise ValueError(f"Unsupported norm_type={norm_type!r}; expected 'group' or 'batch'")
    if use_masked_gn:
        return MaskedGroupNorm3d(math.gcd(32, channels), channels)
    return _group_norm(channels)


class ParankeResBlock3D(nn.Module):
    """Pre-activation 3D Norm + SiLU residual block matching `DeepResidualUNet` state-dict keys."""

    def __init__(
        self,
        channels: int,
        dropout: float,
        *,
        use_checkpoint: bool = False,
        norm_type: str = "group",
        use_masked_gn: bool = False,
    ) -> None:
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.branch = nn.Sequential(
            _make_norm3d(channels, norm_type=norm_type, use_masked_gn=use_masked_gn),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            _make_norm3d(channels, norm_type=norm_type, use_masked_gn=use_masked_gn),
            nn.SiLU(),
            nn.Dropout3d(dropout),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def _run_branch_masked(self, x: torch.Tensor, base_mask: torch.Tensor) -> torch.Tensor:
        return _run_seq_masked(self.branch, x, base_mask)

    def forward(self, x: torch.Tensor, base_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            if base_mask is not None:
                return x + _grad_checkpoint(self._run_branch_masked, x, base_mask, use_reentrant=False)
            return x + _grad_checkpoint(self.branch, x, use_reentrant=False)
        return x + _run_seq_masked(self.branch, x, base_mask)


class ParankeDepthFieldHead(nn.Module):
    """Zero-init-residual spatial 3D depth-field, sub-voxel `dz_recto`, and polarity head.

    Preserves exact step-0 equivalence (`atol < 1e-6`) with legacy global `depth_logits`
    pooling on `ParankeResUNet3D` while unlocking per-voxel 3D ink logits `(B, 1, 16, H, W)`,
    spatially varying depth attention `w_d(d, u, v)`, sub-voxel recto localization
    `dz_recto(u, v) in [-7.5, +7.5]`, and spatial recto-vs-verso polarity `pol_logit(u, v)`.
    """

    def __init__(
        self,
        in_ch: int = 48,
        mid_ch: int = 48,
        *,
        slice_mode: str = "interp_minus05",
        aux_trunk_grad_scale: float = 0.15,
        preserve_base_ink2d: bool = False,
        depth_pyramid: bool = False,
        in_raw_ch: int = 2,
        mil_pool_tau: float = 0.0,
        mil_anchor_2d: bool = False,
        ink3d_dilated: bool = False,
        norm_type: str = "group",
        mgn_min_ok_frac: float = 0.0,
        mgn_encoder_only: bool = False,
    ) -> None:
        super().__init__()
        if slice_mode not in ("first16", "interp_minus05"):
            raise ValueError(f"Unsupported slice_mode={slice_mode!r}; expected 'first16' or 'interp_minus05'")
        if norm_type != "group":
            raise ValueError(f"ParankeDepthFieldHead currently supports only norm_type='group' (got {norm_type!r})")
        c = int(in_ch)
        m = int(mid_ch)
        self.in_ch = c
        self.mid_ch = m
        self.slice_mode = str(slice_mode)
        self.aux_trunk_grad_scale = float(aux_trunk_grad_scale)
        self.preserve_base_ink2d = bool(preserve_base_ink2d)
        self.depth_pyramid = bool(depth_pyramid)
        self.in_raw_ch = int(in_raw_ch)
        self.mil_pool_tau = float(mil_pool_tau)
        self.mil_anchor_2d = bool(mil_anchor_2d)
        self.ink3d_dilated = bool(ink3d_dilated)

        # 1. Dedicated 3D ink residual head (replicate depth padding reduces Z-edge bias; zero-init -> exact step-0 parity)
        if self.ink3d_dilated:
            # Multi-scale dilated axial stack (dilation 1 -> 2 -> 4 => 15-slice depth RF, replicate depth padding, zero z_norm!)
            self.ink3d_delta = nn.Sequential(
                _group_norm(c),
                nn.SiLU(),
                nn.Conv3d(c, m, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv3d(m, m, kernel_size=3, padding=(2, 1, 1), dilation=(2, 1, 1), padding_mode="replicate", bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv3d(m, m, kernel_size=3, padding=(4, 1, 1), dilation=(4, 1, 1), padding_mode="replicate", bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv3d(m, 1, kernel_size=1),
            )
        else:
            self.ink3d_delta = nn.Sequential(
                _group_norm(c),
                nn.SiLU(),
                nn.Conv3d(c, m, kernel_size=3, padding=1, bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv3d(m, 1, kernel_size=1),
            )
        # 2. Dedicated ink pooling attention delta (DECOUPLED from dz_recto so sharp depth KL NEVER crushes ink_2d!)
        self.ink_attn_delta = nn.Sequential(
            _group_norm(c + 2),
            nn.SiLU(),
            nn.Conv3d(c + 2, m, kernel_size=3, padding=1, bias=False),
            _group_norm(m),
            nn.SiLU(),
            nn.Conv3d(m, 1, kernel_size=1),
        )
        if self.depth_pyramid:
            # 3b. Multi-scale stride-8 3D pyramid over [raw_ct, h_aux] (~1.0 mm spatial RF x full 16-slice depth RF!)
            pc = 64
            self.pyramid_stem = nn.Sequential(
                nn.Conv3d(self.in_raw_ch + c, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
                _group_norm(32),
                nn.SiLU(),
                nn.Conv3d(32, 48, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
                _group_norm(48),
                nn.SiLU(),
                nn.Conv3d(48, pc, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
                _group_norm(pc),
                nn.SiLU(),
            )
            self.pyramid_pos = nn.Conv3d(pc + 2, pc, kernel_size=1, bias=False)
            self.pyramid_b1 = nn.Sequential(
                nn.Conv3d(pc, pc, kernel_size=(5, 3, 3), padding=(2, 1, 1), bias=False),
                _group_norm(pc),
                nn.SiLU(),
                nn.Conv3d(pc, pc, kernel_size=(5, 3, 3), padding=(2, 1, 1), bias=False),
                _group_norm(pc),
            )
            self.pyramid_b2 = nn.Sequential(
                nn.Conv3d(pc, pc, kernel_size=(5, 3, 3), padding=(2, 2, 2), dilation=(1, 2, 2), bias=False),
                _group_norm(pc),
                nn.SiLU(),
                nn.Conv3d(pc, pc, kernel_size=3, padding=1, bias=False),
                _group_norm(pc),
            )
            self.pyramid_act = nn.SiLU()
            self.depth_attn_head = nn.Sequential(
                nn.Conv3d(pc, m, kernel_size=3, padding=1, bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv3d(m, 1, kernel_size=1),
            )
            self.pyramid_pol_conv = nn.Sequential(
                nn.Conv3d(pc, 32, kernel_size=3, stride=(2, 1, 1), padding=1, bias=False),
                _group_norm(32),
                nn.SiLU(),
            )
            self.pol_head = nn.Sequential(
                nn.Conv2d(32 * 4, m, kernel_size=3, padding=1, bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv2d(m, 1, kernel_size=1),
            )
        else:
            # 3. Dedicated multi-scale 3D recto depth-field head (axial RF=7 slices via dilation=(2,1,1))
            self.depth_attn_head = nn.Sequential(
                _group_norm(c + 2),
                nn.SiLU(),
                nn.Conv3d(c + 2, m, kernel_size=3, padding=1, bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv3d(m, m, kernel_size=3, padding=(2, 1, 1), dilation=(2, 1, 1), bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv3d(m, 1, kernel_size=1),
            )
            # 4. Dedicated spatial recto-vs-verso polarity head
            self.pol_head = nn.Sequential(
                nn.Conv2d(c * 2, m, kernel_size=3, padding=1, bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv2d(m, m, kernel_size=3, padding=1, bias=False),
                _group_norm(m),
                nn.SiLU(),
                nn.Conv2d(m, 1, kernel_size=1),
            )
        # Exact physical slice centers matching slice_mode:
        # - interp_minus05: symmetric [-7.5, -6.5, ..., +7.5]
        # - first16: legacy [:16] slice centers [-8.0, -7.0, ..., +7.0]
        z_lo, z_hi = (-7.5, 7.5) if self.slice_mode == "interp_minus05" else (-8.0, 7.0)
        self.register_buffer("z_coords_16", torch.linspace(z_lo, z_hi, 16, dtype=torch.float32), persistent=False)
        self.register_buffer("z_norm_16", torch.linspace(-1.0, 1.0, 16, dtype=torch.float32), persistent=False)

        # Strict zero-init on final 1x1 projections -> exact step-0 parity with pretrained ParankeResUNet3D
        # while keeping full Kaiming weights in hidden 3D conv layers for immediate step-1 gradients!
        nn.init.zeros_(self.ink3d_delta[-1].weight)
        nn.init.zeros_(self.ink3d_delta[-1].bias)
        nn.init.zeros_(self.ink_attn_delta[-1].weight)
        nn.init.zeros_(self.ink_attn_delta[-1].bias)
        nn.init.zeros_(self.depth_attn_head[-1].weight)
        nn.init.zeros_(self.depth_attn_head[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        base_logits_3d: torch.Tensor,
        base_depth_logits: torch.Tensor,
        x_16: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, _, d, hh, ww = h.shape
        if d != 16:
            raise ValueError(f"ParankeDepthFieldHead expects D=16, got D={d}")
        delta_3d = self.ink3d_delta(h)
        base_anchor: torch.Tensor | None = None
        if self.mil_anchor_2d:
            # Anchor all 16 planes to the pretrained depth_logits-pooled 2D ink logit so unconstrained
            # low-weight boundary slices of base_logits_3d NEVER poison Boltzmann MIL at step 0!
            w_base = base_depth_logits.view(1, 1, 16, 1, 1).float().softmax(dim=2)
            base_anchor = (base_logits_3d.float() * w_base).sum(dim=2, keepdim=True).to(dtype=base_logits_3d.dtype)
            ink_logits_3d = base_anchor + delta_3d
        else:
            ink_logits_3d = base_logits_3d + delta_3d

        zn = self.z_norm_16.to(device=h.device, dtype=h.dtype).view(1, 1, 16, 1, 1)
        z_feat = torch.cat((zn, zn * zn), dim=1).expand(b, 2, 16, hh, ww)

        # Decoupled ink pooling weights (supervised purely by ink losses -> never collapsed by sharp depth KL!)
        if self.preserve_base_ink2d:
            # Bit-exact locked pretrained 2D ink prediction (ZERO degradation possible from 3D/depth heads!)
            w_ink = base_depth_logits.view(1, 1, 16, 1, 1).float().softmax(dim=2)
            ink_logit_2d = (base_logits_3d.float() * w_ink).sum(dim=2).to(dtype=base_logits_3d.dtype)
        elif self.mil_pool_tau > 0.0:
            # Self-attentive Boltzmann MIL pooling over ink_logits_3d:
            # exact zero bias on uniform background (`f(c,...,c) == c`), zero dilution from 14/16 off-recto neg planes!
            w_mil = (ink_logits_3d.float() / float(self.mil_pool_tau)).softmax(dim=2)
            ink_logit_2d = (ink_logits_3d.float() * w_mil).sum(dim=2).to(dtype=ink_logits_3d.dtype)
        else:
            ink_attn_logits_3d = (
                base_depth_logits.view(1, 1, 16, 1, 1).to(dtype=h.dtype)
                + self.ink_attn_delta(torch.cat((h, z_feat), dim=1))
            )
            w_ink = ink_attn_logits_3d.float().softmax(dim=2)
            ink_logit_2d = (ink_logits_3d.float() * w_ink).sum(dim=2).to(dtype=ink_logits_3d.dtype)

        # Gentle trunk gradient scaling for auxiliary depth & polarity heads protects pretrained ink features!
        gs = self.aux_trunk_grad_scale
        h_aux = (h * gs + h.detach() * (1.0 - gs)) if (0.0 <= gs < 1.0) else h

        if self.depth_pyramid:
            if x_16 is None:
                raise ValueError("ParankeDepthFieldHead(depth_pyramid=True) requires raw input x_16")
            f_in = torch.cat((x_16.to(dtype=h_aux.dtype), h_aux), dim=1)
            fp = self.pyramid_stem(f_in)
            _, _, dp, hp, wp = fp.shape
            z_p = torch.cat((zn, zn * zn), dim=1).expand(b, 2, dp, hp, wp)
            fp = self.pyramid_pos(torch.cat((fp, z_p), dim=1))
            fp = self.pyramid_act(fp + self.pyramid_b1(fp))
            fp = self.pyramid_act(fp + self.pyramid_b2(fp))
            attn_low = self.depth_attn_head(fp)  # (B, 1, 16, hp, wp)
            recto_attn_logits_3d = F.interpolate(
                attn_low.float(), size=(16, hh, ww), mode="trilinear", align_corners=False
            ).to(dtype=h.dtype)
            w_d = recto_attn_logits_3d.float().softmax(dim=2)
            z_coords = self.z_coords_16.to(device=h.device, dtype=torch.float32).view(1, 1, 16, 1, 1)
            dz_recto = (w_d * z_coords).sum(dim=2)

            pf = self.pyramid_pol_conv(fp)
            pf4 = F.adaptive_avg_pool3d(pf, (4, hp, wp)).reshape(b, 32 * 4, hp, wp)
            pol_low = self.pol_head(pf4)
            pol_logit = F.interpolate(pol_low.float(), size=(hh, ww), mode="bilinear", align_corners=False).to(
                dtype=h.dtype
            )
        else:
            recto_attn_logits_3d = self.depth_attn_head(torch.cat((h_aux, z_feat), dim=1))
            w_d = recto_attn_logits_3d.float().softmax(dim=2)
            z_coords = self.z_coords_16.to(device=h.device, dtype=torch.float32).view(1, 1, 16, 1, 1)
            dz_recto = (w_d * z_coords).sum(dim=2)

            h_recto = (h_aux.float() * w_d.detach()).sum(dim=2).to(dtype=h.dtype)
            h_grad = (h_aux[:, :, 8:].float().mean(dim=2) - h_aux[:, :, :8].float().mean(dim=2)).to(dtype=h.dtype)
            pol_logit = self.pol_head(torch.cat((h_recto, h_grad), dim=1))

        out_dict = {
            "ink_logit_2d": ink_logit_2d,
            "ink_logits_3d": ink_logits_3d,
            "ink3d_delta": delta_3d,
            "recto_attn_logits_3d": recto_attn_logits_3d,
            "depth_weights_3d": w_d,
            "dz_recto": dz_recto,
            "pol_logit": pol_logit,
        }
        if base_anchor is not None:
            out_dict["base_anchor"] = base_anchor
        return out_dict


class ParankeResUNet3D(nn.Module):
    """16-plane 3D GroupNorm Residual U-Net (`223,355,921` params for `deeper=False, in_ch=1`).

    Expects `raw_ct200` (`in_ch=1`) or `dual_mad_raw200` (`in_ch=2`, `[fast_mad, raw_ct200]`) input `x`
    of shape `(B, in_ch, 16, H, W)` (or `(B, in_ch, 17, H, W)`, sliced via `slice_mode`)
    and returns `(B, 1, H, W)` raw ink logits (or full 3D depth-field dict via `forward_depth_field`).
    """

    def __init__(
        self,
        *,
        deeper: bool = False,
        widths: tuple[int, ...] = (48, 96, 192, 384, 640),
        counts: tuple[int, ...] | None = None,
        decoder_counts: tuple[int, ...] | None = None,
        in_ch: int = 1,
        use_checkpoint: bool = False,
        depth_field: bool = False,
        depth_field_mid_ch: int = 48,
        slice_mode: str = "first16",
        preserve_base_ink2d: bool = False,
        depth_pyramid: bool = False,
        freeze_trunk: bool = False,
        mil_pool_tau: float = 0.0,
        mil_anchor_2d: bool = False,
        ink3d_dilated: bool = False,
        norm_type: str = "group",
        mgn_min_ok_frac: float = 0.0,
        mgn_encoder_only: bool = False,
    ) -> None:
        super().__init__()
        if len(widths) != 5:
            raise ValueError(f"Expected 5 stage widths, got {widths}")
        widths_t = tuple(int(w) for w in widths)
        if any(w < 1 for w in widths_t):
            raise ValueError(f"Expected positive stage widths, got {widths_t}")
        in_ch_i = int(in_ch)
        if in_ch_i not in (1, 2):
            raise ValueError(f"ParankeResUNet3D supports in_ch in (1, 2), got {in_ch!r}")
        if slice_mode not in ("first16", "interp_minus05"):
            raise ValueError(f"Unsupported slice_mode={slice_mode!r}; expected 'first16' or 'interp_minus05'")
        self.deeper = bool(deeper)
        self.widths = widths_t
        self.in_ch = in_ch_i
        self.use_checkpoint = bool(use_checkpoint)
        self.depth_field = bool(depth_field)
        self.depth_field_mid_ch = int(depth_field_mid_ch)
        self.slice_mode = str(slice_mode)
        self.preserve_base_ink2d = bool(preserve_base_ink2d)
        self.depth_pyramid = bool(depth_pyramid)
        self.freeze_trunk = bool(freeze_trunk)
        self.mil_pool_tau = float(mil_pool_tau)
        self.mil_anchor_2d = bool(mil_anchor_2d)
        self.ink3d_dilated = bool(ink3d_dilated)
        if norm_type not in ("group", "batch"):
            raise ValueError(f"Unsupported norm_type={norm_type!r}; expected 'group' or 'batch'")
        self.norm_type = str(norm_type)
        self.mgn_min_ok_frac = float(mgn_min_ok_frac)
        self.mgn_encoder_only = bool(mgn_encoder_only)
        use_mgn = self.norm_type == "group"
        if counts is None:
            counts = (3, 4, 6, 8, 10) if deeper else (2, 3, 4, 5, 6)
        counts_t = tuple(int(n) for n in counts)
        if len(counts_t) != 5 or any(n < 1 for n in counts_t):
            raise ValueError(f"Expected 5 positive encoder block counts, got {counts_t}")
        drops = (0.05, 0.10, 0.15, 0.20, 0.30) if deeper else (0.02, 0.05, 0.10, 0.15, 0.20)
        if decoder_counts is None:
            decoder_counts = (4, 4, 3, 3) if deeper else (3, 3, 2, 2)
        dec_counts_t = tuple(int(n) for n in decoder_counts)
        if len(dec_counts_t) != 4 or any(n < 1 for n in dec_counts_t):
            raise ValueError(f"Expected 4 positive decoder block counts, got {dec_counts_t}")
        self.counts = counts_t
        self.decoder_counts = dec_counts_t
        counts = counts_t
        decoder_counts = dec_counts_t

        self.stem = nn.Conv3d(self.in_ch, self.widths[0], kernel_size=3, padding=1, bias=False)
        self.enc = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        ParankeResBlock3D(
                            c, p, use_checkpoint=self.use_checkpoint, norm_type=self.norm_type, use_masked_gn=use_mgn
                        )
                        for _ in range(n)
                    ]
                )
                for c, n, p in zip(self.widths, counts, drops)
            ]
        )
        self.down = nn.ModuleList(
            [
                nn.Sequential(
                    _make_norm3d(self.widths[i], norm_type=self.norm_type, use_masked_gn=use_mgn),
                    nn.SiLU(),
                    nn.Conv3d(
                        self.widths[i],
                        self.widths[i + 1],
                        kernel_size=3,
                        stride=(1 if i == 0 else 2, 2, 2),
                        padding=1,
                        bias=False,
                    ),
                )
                for i in range(4)
            ]
        )
        self.up = nn.ModuleList(
            [nn.Conv3d(self.widths[i + 1], self.widths[i], kernel_size=1, bias=False) for i in range(3, -1, -1)]
        )
        self.fuse = nn.ModuleList(
            [
                nn.Sequential(
                    _make_norm3d(self.widths[i] * 2, norm_type=self.norm_type, use_masked_gn=use_mgn),
                    nn.SiLU(),
                    nn.Conv3d(self.widths[i] * 2, self.widths[i], kernel_size=1, bias=False),
                )
                for i in range(3, -1, -1)
            ]
        )
        self.dec = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        ParankeResBlock3D(
                            self.widths[i], drops[i], use_checkpoint=self.use_checkpoint, norm_type=self.norm_type, use_masked_gn=use_mgn
                        )
                        for _ in range(n)
                    ]
                )
                for i, n in zip(range(3, -1, -1), decoder_counts)
            ]
        )
        self.head = nn.Sequential(
            _make_norm3d(self.widths[0], norm_type=self.norm_type, use_masked_gn=use_mgn),
            nn.SiLU(),
            nn.Conv3d(self.widths[0], 1, kernel_size=1),
        )
        self.depth_logits = nn.Parameter(torch.zeros(16))
        self.depth_field_head: ParankeDepthFieldHead | None = (
            ParankeDepthFieldHead(
                in_ch=self.widths[0],
                mid_ch=self.depth_field_mid_ch,
                slice_mode=self.slice_mode,
                preserve_base_ink2d=self.preserve_base_ink2d,
                depth_pyramid=self.depth_pyramid,
                in_raw_ch=self.in_ch,
                mil_pool_tau=self.mil_pool_tau,
                mil_anchor_2d=self.mil_anchor_2d,
                ink3d_dilated=self.ink3d_dilated,
                norm_type=self.norm_type,
            )
            if self.depth_field
            else None
        )

    def set_grad_checkpoint(self, enabled: bool) -> int:
        """Toggle gradient checkpointing on all `ParankeResBlock3D` modules; returns block count."""
        flag = bool(enabled)
        self.use_checkpoint = flag
        n_blocks = 0
        for m in self.modules():
            if isinstance(m, ParankeResBlock3D):
                m.use_checkpoint = flag
                n_blocks += 1
        return n_blocks

    def _forward_trunk(
        self, x: torch.Tensor, *, ok_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5 or int(x.shape[1]) != self.in_ch:
            raise ValueError(
                f"ParankeResUNet3D(in_ch={self.in_ch}) expects (B, {self.in_ch}, 16|17, H, W), got {tuple(x.shape)}"
            )
        if x.shape[2] == 17:
            if self.slice_mode == "interp_minus05":
                x = 0.5 * (x[:, :, :16] + x[:, :, 1:17])
            else:
                x = x[:, :, :16]
        elif x.shape[2] != 16:
            raise ValueError(f"ParankeResUNet3D expects 16 (or 17->16) depth slices, got shape {tuple(x.shape)}")

        h0, w0 = int(x.shape[-2]), int(x.shape[-1])
        pad_h = (16 - h0 % 16) % 16
        pad_w = (16 - w0 % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0), mode="reflect")

        m2: torch.Tensor | None = None
        if ok_mask is not None and self.norm_type == "group":
            m2 = ok_mask.to(device=x.device, dtype=torch.float32)
            if m2.ndim == 3:
                m2 = m2.unsqueeze(1)
            if self.mgn_min_ok_frac > 0.0:
                cov = m2.mean(dim=(-2, -1), keepdim=True)
                m2 = torch.where(cov >= float(self.mgn_min_ok_frac), m2, torch.ones_like(m2))
            if pad_h or pad_w:
                m2 = F.pad(m2, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        m2_dec = None if self.mgn_encoder_only else m2

        h = self.stem(x)
        skips: list[torch.Tensor] = []
        for i, stage in enumerate(self.enc):
            if m2 is None:
                h = stage(h)
            else:
                for blk in stage:
                    h = blk(h, base_mask=m2)
            if i < 4:
                skips.append(h)
                h = _run_seq_masked(self.down[i], h, m2)
        for up, fuse, stage, skip in zip(self.up, self.fuse, self.dec, reversed(skips)):
            h = up(F.interpolate(h, size=skip.shape[-3:], mode="trilinear", align_corners=False))
            h = _run_seq_masked(fuse, torch.cat((h, skip), dim=1), m2_dec)
            if m2_dec is None:
                h = stage(h)
            else:
                for blk in stage:
                    h = blk(h, base_mask=m2_dec)
        base_logits_3d = _run_seq_masked(self.head, h, m2_dec)
        return x, h, base_logits_3d, h0, w0

    def forward_depth_field(self, x: torch.Tensor, *, ok_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Return full 3D depth-resolved ink logits, sub-voxel `dz_recto`, and spatial `pol_logit`."""
        if self.depth_field_head is None:
            raise RuntimeError("forward_depth_field requires ParankeResUNet3D(depth_field=True)")
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_trunk):
            x_16, h, base_logits_3d, h0, w0 = self._forward_trunk(x, ok_mask=ok_mask)
        out = self.depth_field_head(h, base_logits_3d, self.depth_logits, x_16=x_16)
        if out["ink_logit_2d"].shape[-2] != h0 or out["ink_logit_2d"].shape[-1] != w0:
            out = {k: v[..., :h0, :w0] for k, v in out.items()}
        return out

    def forward(self, x: torch.Tensor, *, ok_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.depth_field_head is not None:
            return self.forward_depth_field(x, ok_mask=ok_mask)["ink_logit_2d"]
        _, _, base_logits_3d, h0, w0 = self._forward_trunk(x, ok_mask=ok_mask)
        w_d = self.depth_logits.softmax(0)[None, None, :, None, None].to(dtype=base_logits_3d.dtype)
        logits = (base_logits_3d * w_d).sum(dim=2)
        if logits.shape[-2] != h0 or logits.shape[-1] != w0:
            logits = logits[..., :h0, :w0]
        return logits


def is_paranke_resunet3d_sd(sd: dict[str, torch.Tensor]) -> bool:
    """Return True iff `sd` matches a `ParankeResUNet3D` (`DeepResidualUNet`) state dict."""
    return "stem.weight" in sd and "depth_logits" in sd and "enc.0.0.branch.0.weight" in sd


def _infer_paranke_layout(
    sd: dict[str, torch.Tensor],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Infer all 5 encoder widths, 5 encoder block counts, and 4 decoder block counts from tensor keys.

    Keeps custom slim ParankeResUNet3D checkpoints completely self-describing without relying on
    optional metadata while remaining 100% compatible with legacy 223M checkpoints.
    """
    widths: list[int] = []
    counts: list[int] = []
    for stage in range(5):
        pat = f"enc.{stage}."
        rx = re.compile(rf"enc\.{stage}\.(\d+)\.branch\.0\.weight$")
        indices = {int(m.group(1)) for key in sd if key.startswith(pat) and (m := rx.match(key)) is not None}
        if not indices or indices != set(range(max(indices) + 1)):
            raise ValueError(f"Cannot infer complete Paranke encoder stage {stage} from checkpoint keys")
        counts.append(max(indices) + 1)
        w_key = f"enc.{stage}.0.branch.0.weight"
        if w_key not in sd or sd[w_key].ndim != 1:
            raise ValueError(f"Cannot infer Paranke width for encoder stage {stage}")
        widths.append(int(sd[w_key].shape[0]))
    decoder_counts: list[int] = []
    for dec in range(4):
        pat = f"dec.{dec}."
        rx = re.compile(rf"dec\.{dec}\.(\d+)\.branch\.0\.weight$")
        indices = {int(m.group(1)) for key in sd if key.startswith(pat) and (m := rx.match(key)) is not None}
        if not indices or indices != set(range(max(indices) + 1)):
            raise ValueError(f"Cannot infer complete Paranke decoder stage {dec} from checkpoint keys")
        decoder_counts.append(max(indices) + 1)
    return tuple(widths), tuple(counts), tuple(decoder_counts)


def load_paranke_resunet3d(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    in_ch: int | None = None,
    use_checkpoint: bool = False,
    depth_field: bool | None = None,
    depth_field_mid_ch: int = 48,
    slice_mode: str | None = None,
    preserve_base_ink2d: bool | None = None,
    depth_pyramid: bool | None = None,
    freeze_trunk: bool = False,
    mil_pool_tau: float | None = None,
    mil_anchor_2d: bool | None = None,
    ink3d_dilated: bool | None = None,
    strict: bool = True,
) -> tuple[ParankeResUNet3D, dict[str, Any]]:
    """Load 1-ch (`raw_ct200`) or 2-ch (`dual_mad_raw200`) `ParankeResUNet3D` cleanly.

    CRITICAL 1->2 EXPANSION CONVENTION:
    Pretrained 1-ch `ParankeResUNet3D` was trained on `raw_ct200` (which is channel 1 of
    `[fast_mad, raw_ct200]`). When `ckpt_in_ch == 1` and `target_in_ch == 2`, pretrained weights
    are copied into `new_w[:, 1:2]` while `new_w[:, 0:1]` (`fast_mad`) is zero-initialized,
    guaranteeing exact step-0 output equivalence (`atol < 1e-6`) with 1-ch `ParankeResUNet3D(raw_ct200)`.
    """
    path = Path(ckpt_path)
    st_meta: dict[str, str] = {}
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file as load_safetensors

        sd = _strip_key_prefixes(load_safetensors(str(path), device="cpu"))
        st_meta = read_safetensors_metadata(path)
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            if "in_ch" in raw:
                st_meta["in_ch"] = str(raw["in_ch"])
            if "input_norm" in raw:
                st_meta["input_norm"] = str(raw["input_norm"])
            sd = None
            for k in ("ema_state_dict", "ema_model", "state_dict", "model_state_dict", "model"):
                if isinstance(raw.get(k), dict) and raw[k]:
                    sd = _strip_key_prefixes(raw[k])
                    break
            if sd is None:
                sd = _strip_key_prefixes(raw)
        else:
            raise ValueError(f"Unsupported checkpoint payload in {path}")

    if not is_paranke_resunet3d_sd(sd) and "backbone.stem.weight" in sd and "backbone.depth_logits" in sd:
        sd = {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}

    if not is_paranke_resunet3d_sd(sd):
        raise ValueError(f"Checkpoint {path} does not match ParankeResUNet3D state-dict schema")

    ckpt_in_ch = int(sd["stem.weight"].shape[1])
    if ckpt_in_ch not in (1, 2):
        raise ValueError(f"Unsupported ParankeResUNet3D checkpoint stem in_ch={ckpt_in_ch} in {path}")
    target_in_ch = ckpt_in_ch if in_ch is None else int(in_ch)
    if target_in_ch not in (1, 2):
        raise ValueError(f"Unsupported target in_ch={target_in_ch}; expected 1 or 2")
    if ckpt_in_ch == 2 and target_in_ch == 1:
        raise ValueError(f"Cannot shrink 2-ch ParankeResUNet3D checkpoint {path} to in_ch=1")

    zero_expanded = False
    sd_use = dict(sd)
    if ckpt_in_ch == 1 and target_in_ch == 2:
        w = sd_use["stem.weight"]
        new_w = torch.zeros((w.shape[0], 2, *w.shape[2:]), dtype=w.dtype, device=w.device)
        new_w[:, 1:2] = w
        sd_use["stem.weight"] = new_w
        zero_expanded = True

    widths, inferred_counts, inferred_decoder_counts = _infer_paranke_layout(sd_use)
    deeper = inferred_counts == (3, 4, 6, 8, 10)
    ckpt_has_df = any(k.startswith("depth_field_head.") for k in sd_use)
    use_df = ckpt_has_df if depth_field is None else bool(depth_field)
    mid_ch = (
        int(sd_use["depth_field_head.ink3d_delta.2.weight"].shape[0])
        if "depth_field_head.ink3d_delta.2.weight" in sd_use
        else int(depth_field_mid_ch)
    )
    # Preserve legacy `first16` preprocessing unless caller explicitly overrides OR loading a saved depth-field ckpt
    if slice_mode is not None:
        eff_slice_mode = str(slice_mode)
    elif ckpt_has_df and st_meta.get("slice_mode") in ("first16", "interp_minus05"):
        eff_slice_mode = str(st_meta["slice_mode"])
    else:
        eff_slice_mode = "first16"

    ckpt_has_pyr = any(k.startswith("depth_field_head.pyramid_") for k in sd_use)
    eff_depth_pyramid = (
        bool(depth_pyramid)
        if depth_pyramid is not None
        else (ckpt_has_pyr or st_meta.get("depth_pyramid", "").lower() == "true")
    )
    eff_preserve_base_ink2d = (
        bool(preserve_base_ink2d)
        if preserve_base_ink2d is not None
        else (st_meta.get("preserve_base_ink2d", "").lower() == "true")
    )
    eff_mil_pool_tau = (
        float(mil_pool_tau)
        if mil_pool_tau is not None
        else float(st_meta.get("mil_pool_tau", "0.0") or "0.0")
    )
    ckpt_has_dilated = "depth_field_head.ink3d_delta.8.weight" in sd_use
    if ckpt_has_dilated and (mil_anchor_2d is None) and ("mil_anchor_2d" not in st_meta):
        raise ValueError(
            f"Checkpoint {path} contains dilated Direct-3D weights (`ink3d_delta.8.weight`) but is missing "
            "required safetensors metadata (`mil_anchor_2d`, `mil_pool_tau`, `slice_mode`). "
            "Refusing silent legacy fallback (copy metadata when souping!)."
        )
    eff_mil_anchor_2d = (
        bool(mil_anchor_2d)
        if mil_anchor_2d is not None
        else (st_meta.get("mil_anchor_2d", "").lower() == "true")
    )
    eff_ink3d_dilated = (
        bool(ink3d_dilated)
        if ink3d_dilated is not None
        else (ckpt_has_dilated or st_meta.get("ink3d_dilated", "").lower() == "true")
    )
    meta_ls_raw = st_meta.get("label_smoothing", "")
    meta_ls: float | None = float(meta_ls_raw) if meta_ls_raw not in ("", None) else None

    inferred_norm_type = "batch" if "enc.0.0.branch.0.running_mean" in sd_use else "group"
    model = ParankeResUNet3D(
        deeper=deeper,
        widths=widths,
        counts=inferred_counts,
        decoder_counts=inferred_decoder_counts,
        in_ch=target_in_ch,
        use_checkpoint=use_checkpoint,
        depth_field=use_df,
        depth_field_mid_ch=mid_ch,
        slice_mode=eff_slice_mode,
        preserve_base_ink2d=eff_preserve_base_ink2d,
        depth_pyramid=eff_depth_pyramid,
        freeze_trunk=freeze_trunk,
        mil_pool_tau=eff_mil_pool_tau,
        mil_anchor_2d=eff_mil_anchor_2d,
        ink3d_dilated=eff_ink3d_dilated,
        norm_type=inferred_norm_type,
    )
    if use_df and not ckpt_has_df:
        # Warm-starting depth-field model from legacy 2D-pooled ParankeResUNet3D checkpoint:
        # verify every trunk key matches strictly while keeping zero-init depth_field_head!
        missing, unexpected = model.load_state_dict(sd_use, strict=False)
        non_df_missing = [k for k in missing if not k.startswith("depth_field_head.")]
        if non_df_missing or unexpected:
            raise RuntimeError(
                f"Trunk mismatch warm-starting ParankeDepthField from {path}: "
                f"missing={non_df_missing[:5]}, unexpected={unexpected[:5]}"
            )
    else:
        model.load_state_dict(sd_use, strict=strict)
    model.to(device).eval()
    eff_norm = "dual_mad_raw200" if target_in_ch == 2 else "raw_ct200"
    new_ch_idx = 0 if target_in_ch == 2 else 1
    meta_out: dict[str, Any] = {
        "arch": "paranke_resunet3d_depthfield" if use_df else "paranke_resunet3d",
        "deeper": deeper,
        "widths": widths,
        "counts": inferred_counts,
        "decoder_counts": inferred_decoder_counts,
        "in_ch": target_in_ch,
        "norm_type": inferred_norm_type,
        "input_norm": eff_norm,
        "input_depth": 16,
        "depth_field": use_df,
        "depth_field_mid_ch": mid_ch if use_df else 0,
        "slice_mode": eff_slice_mode,
        "preserve_base_ink2d": eff_preserve_base_ink2d if use_df else False,
        "depth_pyramid": eff_depth_pyramid if use_df else False,
        "mil_pool_tau": eff_mil_pool_tau if use_df else 0.0,
        "mil_anchor_2d": eff_mil_anchor_2d if use_df else False,
        "ink3d_dilated": eff_ink3d_dilated if use_df else False,
        **({"label_smoothing": meta_ls} if meta_ls is not None else {}),
        "zero_init_expanded": zero_expanded,
        "new_ch_idx": new_ch_idx,
        "use_witness": False,
        "path": str(path),
    }
    if st_meta:
        meta_out["safetensors_metadata"] = st_meta
    return model, meta_out


__all__ = [
    "MaskedGroupNorm3d",
    "ParankeDepthFieldHead",
    "ParankeResBlock3D",
    "ParankeResUNet3D",
    "is_paranke_resunet3d_sd",
    "load_paranke_resunet3d",
]
