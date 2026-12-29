"""Cleanroom MIT LocalizedReaderV5: 21-layer Dual-Physics 3D Auto-Focus + Depth-Selective Ink Reader.

Random-init cleanroom MIT architecture combining:
  1. `DualPhysicsStem3D`: supports `in_ch=1` (Native CT) or `in_ch=2`
     (`[Native CT, Restored CT]`) via learnable per-voxel softmax channel fusion.
  2. `AutoFocus3D`: anisotropic stride-(1,2,2) 3D stem predicting smooth sub-voxel
     depth offset `dz in [-5.5, +5.5]` layers AND dual-scale recto-verso polarity
     (`recto_logit` + spatial `pol_map`).
  3. `VolumetricReader`: 21->16-layer full 3D ResNet encoder + 4-scale 4-head
     `DepthPool` (with 16-ch depth-geometry statistics) + ConvNeXt 7x7 bottleneck.
  4. `DepthSelectiveInkHead3D`: lightweight multi-scale 3D FPN skip decoder from
     `f1..f4` directly predicting `ink_3d_logit (B, D_out, H, W)` (default
     `D_out = 11`, offsets `d in [-5..+5]`) for razor-sharp single-sheet axial
     localization (`sigma_z = 1.0 vx`) alongside 2D `ink_logit`, `dz_layers`, and
     `recto_logit`.

Sign convention (strictly consistent with `GaussianDepthLoss` and `AutoFocus3D`):
  - Input `x` has `LAYERS = 21` slices ordered `verso -> recto`, centered on the
    candidate surface (`z_in = [-10, ..., 0, ..., +10]`).
  - If the candidate surface lies at `+d_off` relative to the true recto sheet,
    then the true recto sheet sits at `-d_off` inside `x`, so both `dz` and the
    3D depth head's peak align to `target_depth = -d_off`.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius3d.contracts import ReaderSpec, SlabOutput
from vesuvius3d.readers.koine_planar import fast_mad

LAYERS: int = 21


def _gn(c: int, groups: int = 16) -> nn.GroupNorm:
    g = min(groups, c)
    while c % g != 0:
        g -= 1
    return nn.GroupNorm(g, c)


class DualPhysicsStem3D(nn.Module):
    """Per-voxel 3D stem supporting 1-ch Native CT or 2-ch `[Native, Restored]` softmax fusion."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        if in_ch not in (1, 2):
            raise ValueError(f"DualPhysicsStem3D supports in_ch in (1, 2), got {in_ch}")
        self.in_ch = int(in_ch)
        if self.in_ch == 2:
            self.gate = nn.Sequential(
                nn.Conv3d(2, 16, kernel_size=3, padding=1, bias=False),
                _gn(16, 4),
                nn.SiLU(inplace=True),
                nn.Conv3d(16, 2, kernel_size=1),
            )
            self.conv = nn.Sequential(
                nn.Conv3d(4, out_ch, kernel_size=3, padding=1, bias=False),
                _gn(out_ch),
                nn.SiLU(inplace=True),
            )
        else:
            self.gate = None
            self.conv = nn.Sequential(
                nn.Conv3d(1, out_ch, kernel_size=3, padding=1, bias=False),
                _gn(out_ch),
                nn.SiLU(inplace=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.in_ch == 2 and self.gate is not None:
            weights = torch.softmax(self.gate(x).float(), dim=1).to(x.dtype)
            fused = weights[:, 0:1] * x[:, 0:1] + weights[:, 1:2] * x[:, 1:2]
            diff = x[:, 1:2] - x[:, 0:1]
            return self.conv(torch.cat([x, fused, diff], dim=1))
        return self.conv(x)


class AutoFocus3D(nn.Module):
    """Multi-stride (`16`, `8`, or `4`) sub-voxel depth refocusing (`dz in [-5.5, 5.5]`) + recto-verso polarity head."""

    _STEM_STRIDES: dict[int, tuple[tuple[int, int, int], ...]] = {
        16: ((1, 2, 2), (1, 2, 2), (1, 2, 2), (1, 2, 2)),
        8: ((1, 2, 2), (1, 2, 2), (1, 2, 2), (1, 1, 1)),
        4: ((1, 2, 2), (1, 2, 2), (1, 1, 1), (1, 1, 1)),
    }

    def __init__(
        self,
        in_ch: int = 1,
        d_out: int = 16,
        max_shift: float = 5.5,
        reach: int = 6,
        read_depth_shift: float = 0.0,
        spatial_stride: int = 16,
    ) -> None:
        super().__init__()
        if int(in_ch) not in (1, 2):
            raise ValueError(f"AutoFocus3D supports in_ch in (1, 2), got {in_ch!r}")
        if int(spatial_stride) not in self._STEM_STRIDES:
            raise ValueError(f"AutoFocus3D supports spatial_stride in (4, 8, 16), got {spatial_stride!r}")
        self.in_ch = int(in_ch)
        self.d_out = int(d_out)
        self.max_shift = float(max_shift)
        self.reach = int(reach)
        self.read_depth_shift = float(read_depth_shift)
        self.spatial_stride = int(spatial_stride)

        s0, s1, s2, s3 = self._STEM_STRIDES[self.spatial_stride]
        c0 = 16
        self.stem = nn.Sequential(
            nn.Conv3d(self.in_ch, c0, (3, 5, 5), s0, (1, 2, 2), bias=False),
            nn.GroupNorm(4, c0),
            nn.SiLU(inplace=True),
            nn.Conv3d(c0, 32, 3, s1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv3d(32, 48, 3, s2, 1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv3d(48, 64, 3, s3, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        c = 64
        self.pos_proj = nn.Conv3d(c + 2, c, 1, bias=False)
        self.block1 = nn.Sequential(
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 1, 1), bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 1, 1), bias=False),
            nn.GroupNorm(8, c),
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(c, c, (5, 3, 3), padding=(2, 2, 2), dilation=(1, 2, 2), bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False),
            nn.GroupNorm(8, c),
        )
        self.act = nn.SiLU(inplace=True)
        self.depth_logits = nn.Conv3d(c, 1, 3, padding=1)
        self.log_prior_sigma = nn.Parameter(torch.tensor(1.5))
        self.dz_refine = nn.Sequential(
            nn.Conv2d(c + 1, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )
        self.pol_conv = nn.Sequential(
            nn.Conv3d(c, 32, 3, (2, 1, 1), 1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
        )
        self.pol_spatial = nn.Conv2d(32 * 5, 1, 1)
        self.pol_head = nn.Sequential(
            nn.Linear(32 * 5, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        half = LAYERS // 2
        self.register_buffer("z_in", torch.linspace(-half, half, LAYERS), persistent=False)
        # Align focused output center strictly to index (d_out // 2) (index 8 for d_out=16),
        # matching the plain branch slice x[:, :, 2:18] (where z=0 sits at index 8)!
        z_start = -(d_out // 2)
        self.register_buffer(
            "z_out", torch.arange(z_start, z_start + d_out, dtype=torch.float32), persistent=False
        )

    def offset_and_side(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(dz (B,1,H,W), recto_logit (B,), pol_map (B,1,h,w))`."""
        f = self.stem(x)
        b, _, d, h, w = f.shape
        z = (self.z_in.to(f.dtype) / (LAYERS // 2)).view(1, 1, d, 1, 1)
        f = self.pos_proj(torch.cat([f, torch.cat([z, z * z], dim=1).expand(b, 2, d, h, w)], dim=1))
        f = self.act(f + self.block1(f))
        f = self.act(f + self.block2(f))

        mid, r = d // 2, self.reach
        near = f[:, :, mid - r : mid + r + 1]
        score = self.depth_logits(near).squeeze(1)
        zr = self.z_in[mid - r : mid + r + 1].to(score.dtype).view(1, -1, 1, 1)
        sigma = torch.exp(self.log_prior_sigma).clamp(1.5, 14.0).to(score.dtype)
        p = F.softmax(score - 0.5 * (zr / sigma) ** 2, dim=1)
        soft = (p * zr).sum(dim=1, keepdim=True)
        low = soft + 2.5 * torch.tanh(
            self.dz_refine(torch.cat([(near * p.unsqueeze(1)).sum(dim=2), soft], dim=1))
        )
        low = self.max_shift * torch.tanh(low / self.max_shift)
        dz = F.interpolate(low.float(), size=x.shape[-2:], mode="bicubic", align_corners=False)

        pf = self.pol_conv(f)
        pf5 = F.adaptive_avg_pool3d(pf, (5, h, w)).reshape(b, 32 * 5, h, w)
        pol_map = self.pol_spatial(pf5)
        recto_logit = self.pol_head(pf5.mean(dim=(-2, -1))).squeeze(-1)
        return dz.clamp(-self.max_shift, self.max_shift).to(x.dtype), recto_logit, pol_map

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dz, recto_logit, pol_map = self.offset_and_side(x)
        b, _, d, h, w = x.shape
        gx = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, 1, 1, w).expand(b, self.d_out, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=x.device).view(1, 1, h, 1).expand(b, self.d_out, h, w)
        gz = ((self.z_out.view(1, -1, 1, 1) + dz.float() + self.read_depth_shift) / (0.5 * (d - 1))).clamp(-1.0, 1.0)
        y = F.grid_sample(
            x.float(),
            torch.stack([gx, gy, gz], dim=-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return y.to(x.dtype), dz, recto_logit, pol_map


class _Res3D(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _gn(c),
            nn.SiLU(inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False),
            _gn(c),
            nn.SiLU(inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _Res2D(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _gn(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            _gn(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _Wide2D(nn.Module):
    """ConvNeXt-style 7x7 depthwise block for wide lateral papyrus context."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = _gn(c)
        self.pw1 = nn.Conv2d(c, 3 * c, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(3 * c, c, 1)
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class DepthPool(nn.Module):
    """4-head learned depth attention + max pool + 16-ch surface-relief depth statistics."""

    def __init__(self, c: int, heads: int = 4) -> None:
        super().__init__()
        if c % heads != 0:
            raise ValueError(f"Channel width {c} must be divisible by heads={heads}")
        self.heads = int(heads)
        mid = max(16, c // 2)
        t = 4 * self.heads
        self.attn_conv = nn.Sequential(
            nn.Conv3d(c + 2, mid, (3, 1, 1), padding=(1, 0, 0), bias=False),
            _gn(mid),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid, self.heads, 1),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(2 * c, c, 1, bias=False),
            _gn(c),
            nn.SiLU(inplace=True),
        )
        self.stats = nn.Sequential(
            nn.Conv2d(t, t, 3, padding=1, bias=False),
            _gn(t, 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(t, c, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        z = torch.linspace(-1.0, 1.0, d, device=x.device, dtype=torch.float32).view(1, 1, d, 1, 1)
        zc = z.to(x.dtype).expand(b, 1, d, h, w)
        a = torch.softmax(self.attn_conv(torch.cat([x, zc, zc * zc], dim=1)).float(), dim=2)
        picked = (
            x.view(b, self.heads, c // self.heads, d, h, w) * a.to(x.dtype).unsqueeze(2)
        ).sum(dim=3).reshape(b, c, h, w)
        out = self.proj(torch.cat([picked, x.max(dim=2).values], dim=1))

        # 4 heads x 4 depth geometry statistics = 16 channels
        m = (a * z).sum(dim=2)
        v = (a * (z - m.unsqueeze(2)) ** 2).sum(dim=2)
        r = (m - F.avg_pool2d(m, 5, 1, 2)).abs()
        dx = F.pad(m[..., 1:] - m[..., :-1], (0, 1, 0, 0))
        dy = F.pad(m[:, :, 1:] - m[:, :, :-1], (0, 0, 0, 1))
        grad = torch.sqrt(dx * dx + dy * dy + 1e-6)
        stats_16 = torch.cat([m, v, r, grad], dim=1).to(x.dtype)
        return out + self.stats(stats_16)


class _Up2D(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int, blocks: int = 2, wide: bool = False) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(c_in + c_skip, c_out, 1, bias=False),
            _gn(c_out),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[(_Wide2D if wide else _Res2D)(c_out) for _ in range(blocks)])

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.blocks(self.fuse(torch.cat([x, skip], dim=1)))


class DepthSelectiveInkHead3D(nn.Module):
    """Lightweight multi-scale 3D FPN skip head outputting `(B, D_out, H, W)` depth-selective logits.

    Fuses 3D encoder features `(f1, f2, f3, f4)` while preserving axial depth, then
    interpolates axially onto the `D_out` output planes (default `11`, `d in [-5..+5]`).
    """

    def __init__(
        self,
        enc_widths: tuple[int, int, int, int],
        fpn_ch: int = 24,
        d_out: int = 11,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = enc_widths
        self.fpn_ch = int(fpn_ch)
        self.d_out = int(d_out)

        self.lat4 = nn.Conv3d(c4, self.fpn_ch, 1, bias=False)
        self.lat3 = nn.Conv3d(c3, self.fpn_ch, 1, bias=False)
        self.lat2 = nn.Conv3d(c2, self.fpn_ch, 1, bias=False)
        self.lat1 = nn.Conv3d(c1, self.fpn_ch, 1, bias=False)

        self.refine = nn.Sequential(
            _gn(self.fpn_ch, 8),
            nn.SiLU(inplace=True),
            nn.Conv3d(self.fpn_ch, self.fpn_ch, 3, padding=1, groups=self.fpn_ch, bias=False),
            nn.Conv3d(self.fpn_ch, self.fpn_ch, 1, bias=False),
            _gn(self.fpn_ch, 8),
            nn.SiLU(inplace=True),
        )
        # Depth-aware axial projection: encodes relative z so head can localize sharp single-sheet peaks
        self.out_conv = nn.Sequential(
            nn.Conv3d(self.fpn_ch + 2, self.fpn_ch, (3, 1, 1), padding=(1, 0, 0), bias=False),
            _gn(self.fpn_ch, 8),
            nn.SiLU(inplace=True),
            nn.Conv3d(self.fpn_ch, 1, 1),
        )

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
    ) -> torch.Tensor:
        p = self.lat4(f4)
        p = self.lat3(f3) + F.interpolate(p, size=f3.shape[-3:], mode="trilinear", align_corners=False)
        p = self.lat2(f2) + F.interpolate(p, size=f2.shape[-3:], mode="trilinear", align_corners=False)
        p = self.lat1(f1) + F.interpolate(p, size=f1.shape[-3:], mode="trilinear", align_corners=False)
        p = p + self.refine(p)

        # Extract exact central `d_out` slices (e.g. `[-5..+5]` -> indices `3..13` of `x[:, :, 2:18]`,
        # where index `8` corresponds strictly to center slice `10` of the 21-layer input stack).
        b, _, d_in, h, w = p.shape
        if self.d_out != d_in:
            half_out = 0.5 * float(self.d_out - 1)
            z_coords = torch.linspace(-half_out, half_out, self.d_out, device=p.device, dtype=torch.float32)
            # In `x[:, :, 2:18]`, slice j is at input offset `j - 8` (center z=0 sits at j=8).
            center_idx = 8.0 if d_in == 16 else 0.5 * float(d_in - 1)
            idx_f = (z_coords + center_idx).clamp(0.0, float(d_in - 1))
            i0 = idx_f.floor().long().clamp(0, d_in - 1)
            i1 = (i0 + 1).clamp(0, d_in - 1)
            frac = (idx_f - i0.float()).to(p.dtype).view(1, 1, self.d_out, 1)
            p_flat = p.reshape(b * self.fpn_ch, 1, d_in, h * w)
            p_sub = (1.0 - frac) * p_flat[:, :, i0, :] + frac * p_flat[:, :, i1, :]
            p = p_sub.view(b, self.fpn_ch, self.d_out, h, w)

        z_pos = torch.linspace(-1.0, 1.0, self.d_out, device=p.device, dtype=p.dtype).view(
            1, 1, self.d_out, 1, 1
        )
        z_feat = torch.cat([z_pos, z_pos * z_pos], dim=1).expand(b, 2, self.d_out, h, w)
        return self.out_conv(torch.cat([p, z_feat], dim=1)).squeeze(1)


class VolumetricReader(nn.Module):
    """Full 3D ResNet encoder + 4-scale DepthPool + ConvNeXt 7x7 bottleneck + 3D Depth Head."""

    def __init__(
        self,
        in_ch: int = 1,
        widths: tuple[int, int, int, int, int, int] = (16, 48, 96, 256, 384, 512),
        depth_out_slices: int = 11,
        fpn_3d_ch: int = 24,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5, c6 = widths
        self.stem3d = DualPhysicsStem3D(in_ch, c1)
        self.down2 = nn.Conv3d(c1, c2, 3, 2, 1, bias=False)
        self.enc2 = nn.Sequential(*[_Res3D(c2) for _ in range(3)])
        self.down3 = nn.Sequential(_gn(c2), nn.SiLU(inplace=True), nn.Conv3d(c2, c3, 3, 2, 1, bias=False))
        self.enc3 = nn.Sequential(*[_Res3D(c3) for _ in range(4)])
        self.down4 = nn.Sequential(_gn(c3), nn.SiLU(inplace=True), nn.Conv3d(c3, c4, 3, 2, 1, bias=False))
        self.enc4 = nn.Sequential(*[_Res3D(c4) for _ in range(4)])
        self.down5 = nn.Sequential(
            _gn(c4), nn.SiLU(inplace=True), nn.Conv3d(c4, c5, (2, 3, 3), 2, (0, 1, 1), bias=False)
        )
        self.zpool1, self.zpool2, self.zpool3, self.zpool4 = (DepthPool(c) for c in (c1, c2, c3, c4))
        self.enc5_2d = nn.Sequential(_Wide2D(c5), _Wide2D(c5))
        self.down6 = nn.Sequential(
            nn.Conv2d(c5, c6, 3, 2, 1, bias=False), _gn(c6), nn.SiLU(inplace=True)
        )
        self.dec5 = _Up2D(c6, c5, c5, wide=True)
        self.dec4 = _Up2D(c5, c4, c4)
        self.dec3 = _Up2D(c4, c3, c3)
        self.dec2 = _Up2D(c3, c2, c2)
        out = max(24, c1)
        self.dec1 = _Up2D(c2, c1, out, blocks=1)
        self.head = nn.Sequential(_gn(out), nn.SiLU(inplace=True), nn.Conv2d(out, 1, 1))
        self.depth_head_3d = DepthSelectiveInkHead3D(
            enc_widths=(c1, c2, c3, c4),
            fpn_ch=fpn_3d_ch,
            d_out=depth_out_slices,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_3d: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        f1 = self.stem3d(x)
        f2 = self.enc2(self.down2(f1))
        f3 = self.enc3(self.down3(f2))
        f4 = self.enc4(self.down4(f3))
        s5 = self.enc5_2d(self.down5(f4).squeeze(2))
        y = self.dec5(self.down6(s5), s5)
        y = self.dec4(y, self.zpool4(f4))
        y = self.dec3(y, self.zpool3(f3))
        y = self.dec2(y, self.zpool2(f2))
        ink_2d = self.head(self.dec1(y, self.zpool1(f1)))
        if return_3d:
            ink_3d = self.depth_head_3d(f1, f2, f3, f4)
            return ink_2d, ink_3d
        return ink_2d


class LocalizedReaderV5(nn.Module):
    """Cleanroom MIT Dual-Physics 21-layer Volumetric Auto-Focus + 3D Depth-Selective Reader."""

    def __init__(
        self,
        in_ch: int = 1,
        widths: tuple[int, int, int, int, int, int] = (16, 48, 96, 256, 384, 512),
        w_plain: float = 0.45,
        depth_out_slices: int = 11,
        fpn_3d_ch: int = 24,
        max_shift: float = 5.5,
        single_pass_focused: bool = True,
        read_depth_shift: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.widths = tuple(widths)
        self.w_plain = float(w_plain)
        self.depth_out_slices = int(depth_out_slices)
        self.single_pass_focused = bool(single_pass_focused)
        self.read_depth_shift = float(read_depth_shift)
        self.focus = AutoFocus3D(
            in_ch=self.in_ch,
            d_out=16,
            max_shift=max_shift,
            read_depth_shift=self.read_depth_shift,
        )
        self.volumetric = VolumetricReader(
            in_ch=self.in_ch,
            widths=self.widths,
            depth_out_slices=self.depth_out_slices,
            fpn_3d_ch=fpn_3d_ch,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_3d: bool = False,
        w_plain_override: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run AutoFocus + 3D volumetric reading (+ optional legacy dual-pass & 3D depth head).

        When `single_pass_focused=True` (default, Co-PI Neon Turn-3 speedup), runs `self.volumetric`
        ONCE on the AutoFocus-centered 16-layer slab (2× faster training & inference, zero gradient
        conflict between unshifted and focused branches!). Pass `single_pass_focused=False` or
        `w_plain_override > 0` for legacy dual-pass behavior, or `return_3d=True` when `ink_3d_logit`
        is actively supervised or splatted.
        """
        if x.ndim == 4 and self.in_ch == 1:
            x = x.unsqueeze(1)
        if x.ndim != 5 or x.shape[1] != self.in_ch or x.shape[2] != LAYERS:
            raise ValueError(
                f"Expected input (B, {self.in_ch}, {LAYERS}, H, W), got {tuple(x.shape)}"
            )
        if any(p.requires_grad for p in self.focus.parameters()):
            focused, dz, recto_logit, pol_map = self.focus(x)
        else:
            with torch.no_grad():
                focused, dz, recto_logit, pol_map = self.focus(x)
        eff_w_plain = 0.0 if self.single_pass_focused else self.w_plain
        if w_plain_override is not None:
            eff_w_plain = float(w_plain_override)

        if eff_w_plain <= 0.0:
            if return_3d:
                logit_focused, ink_3d_logit = self.volumetric(focused, return_3d=True)
            else:
                logit_focused = self.volumetric(focused, return_3d=False)
                ink_3d_logit = None
            out: dict[str, torch.Tensor] = {
                "ink_logit": logit_focused,
                "ink_logit_plain": logit_focused,
                "ink_logit_focused": logit_focused,
                "dz_layers": dz,
                "recto_logit": recto_logit,
                "pol_map": pol_map,
            }
            if ink_3d_logit is not None:
                out["ink_3d_logit"] = ink_3d_logit
            return out

        # Legacy dual-pass path: central 16 layers [2:18] + focused 16 layers
        logit_plain, ink_3d_logit = self.volumetric(x[:, :, 2:18], return_3d=True)
        logit_focused = self.volumetric(focused, return_3d=False)
        ink_logit = eff_w_plain * logit_plain + (1.0 - eff_w_plain) * logit_focused
        return {
            "ink_logit": ink_logit,
            "ink_logit_plain": logit_plain,
            "ink_logit_focused": logit_focused,
            "ink_3d_logit": ink_3d_logit,
            "dz_layers": dz,
            "recto_logit": recto_logit,
            "pol_map": pol_map,
        }

    def predict_polarity_logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4 and self.in_ch == 1:
            x = x.unsqueeze(1)
        _, recto_logit, _ = self.focus.offset_and_side(x)
        return recto_logit


def build_localized_v5_spec(in_ch: int = 1, default_tile: int = 256) -> ReaderSpec:
    return ReaderSpec(
        arch="localized_v5",
        input_layers=LAYERS,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=int(default_tile),
        tile_divisibility=32,
        outputs_dz=True,
        outputs_polarity=True,
        label_smoothing=0.0,
        in_channels=int(in_ch),
        outputs_3d_depth=True,
    )


class LocalizedReaderV5Adapter:
    """Wraps `LocalizedReaderV5` under the unified `SurfaceSlabReader` protocol."""

    def __init__(
        self,
        model: LocalizedReaderV5,
        spec: ReaderSpec | None = None,
        *,
        mad_bins: int = 2048,
        min_valid: int = 2000,
        return_3d: bool = False,
    ) -> None:
        self.model = model
        self.return_3d = bool(return_3d)
        self.spec = spec or build_localized_v5_spec(in_ch=model.in_ch)
        self.mad_bins = int(mad_bins)
        self.min_valid = int(min_valid)

    def _prepare_input(
        self,
        raw_layers: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if raw_layers.ndim == 4:
            if self.model.in_ch != 1:
                raise ValueError(f"Expected 5D (B, {self.model.in_ch}, K, H, W) input")
            raw_5d = raw_layers.unsqueeze(1)
        elif raw_layers.ndim == 5:
            raw_5d = raw_layers
        else:
            raise ValueError(f"Expected 4D or 5D raw_layers, got shape {tuple(raw_layers.shape)}")
        v_5d = valid_mask.unsqueeze(1) if valid_mask.ndim == 4 else valid_mask
        return fast_mad(raw_5d, v_5d, nb=self.mad_bins, min_valid=self.min_valid)

    @torch.inference_mode()
    def predict_slab(
        self,
        raw_layers: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> SlabOutput:
        x = self._prepare_input(raw_layers, valid_mask)
        use_bf16 = x.device.type == "cuda"
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out: dict[str, Any] = self.model(x, return_3d=self.return_3d)
        logit = out["ink_logit"].squeeze(1).float()
        return SlabOutput(
            ink_prob=torch.sigmoid(logit),
            ink_logit=logit,
            dz_layers=out["dz_layers"].squeeze(1).float(),
            recto_logit=out["recto_logit"].float(),
            ink_3d_logit=out["ink_3d_logit"].float() if "ink_3d_logit" in out else None,
        )

    @torch.inference_mode()
    def predict_polarity(
        self,
        raw_layers: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        x = self._prepare_input(raw_layers, valid_mask)
        return self.model.predict_polarity_logits(x).float()


class VolumetricReader17To16Adapter(nn.Module):
    """Drop-in 17-slice -> 16-slice wrapper exposing `VolumetricReader` to `PeelFirstAutoFocus3DPredictor`.

    Slice alignment contract:
      - `PeelFirstAutoFocus3DPredictor._refocus_21_to_17` emits `foc_17` with `z_out_17 = [-8..+8]`
        (center `0` at index `8`, shifted by `read_depth_shift`, e.g. `+0.5` -> `[-7.5..+8.5]`).
      - `slice_mode="first16"` (default) extracts `x[:, :, :16]` (`indices 0..15`), matching
        `AutoFocus3D(d_out=16).z_out = [-8..+7]` (center `0` at index `8`; with `read_depth_shift=+0.5`,
        exact symmetric `[-7.5..+7.5]` centered around `0.0`!).
      - `slice_mode="interp_minus05"` linearly averages adjacent pairs `0.5 * (x[:, :, :16] + x[:, :, 1:17])`
        (`[-7.5..+7.5]` when `read_depth_shift=0.0`).
      - Automatically replicate-pads non-32-divisible spatial `(H, W)` and crops back (no-op at `224`/`256`).
    """

    def __init__(
        self,
        volumetric: VolumetricReader,
        *,
        slice_mode: str = "first16",
    ) -> None:
        super().__init__()
        if slice_mode not in ("first16", "interp_minus05"):
            raise ValueError(f"Unsupported slice_mode={slice_mode!r}; expected 'first16' or 'interp_minus05'")
        self.volumetric = volumetric
        self.slice_mode = str(slice_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5:
            raise ValueError(f"Expected 5D (B, C, D, H, W) input, got {tuple(x.shape)}")
        d = x.shape[2]
        if d == 17:
            if self.slice_mode == "first16":
                x16 = x[:, :, :16]
            else:
                x16 = 0.5 * (x[:, :, :16] + x[:, :, 1:17])
        elif d == 16:
            x16 = x
        else:
            raise ValueError(f"VolumetricReader17To16Adapter expects D=17 or D=16, got D={d}")

        _, _, _, h, w = x16.shape
        pad_h = (32 - (h % 32)) % 32
        pad_w = (32 - (w % 32)) % 32
        if pad_h > 0 or pad_w > 0:
            x16 = F.pad(x16, (0, pad_w, 0, pad_h, 0, 0), mode="replicate")
        logit = self.volumetric(x16, return_3d=False)
        assert isinstance(logit, torch.Tensor)
        if pad_h > 0 or pad_w > 0:
            logit = logit[:, :, :h, :w]
        return logit


def load_volumetric_v5_reader(
    ckpt_path: str | Any,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
    slice_mode: str = "first16",
) -> tuple[VolumetricReader17To16Adapter, dict[str, Any]]:
    """Load `VolumetricReader` weights from a `train_localized_v5` checkpoint (`best.pt` / `latest.pt`)."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd_raw = (ck.get("ema_state_dict") if use_ema else None) or ck.get("state_dict") or ck
    if not isinstance(sd_raw, dict):
        raise ValueError(f"Invalid LocalizedReaderV5 checkpoint format at {ckpt_path}")

    vol_sd: dict[str, torch.Tensor] = {}
    for k, v in sd_raw.items():
        if k.startswith("volumetric."):
            vol_sd[k[len("volumetric.") :]] = v
        elif not k.startswith("focus.") and any(
            k.startswith(pref) for pref in ("stem3d.", "down2.", "enc2.", "zpool1.", "head.", "depth_head_3d.")
        ):
            vol_sd[k] = v
    if not vol_sd:
        raise ValueError(f"No `volumetric.*` weights found in {ckpt_path}")

    in_ch = int(ck.get("in_ch", 1))
    widths_raw = ck.get("widths", (16, 48, 96, 256, 384, 512))
    widths = tuple(int(w) for w in widths_raw)
    if len(widths) != 6:
        raise ValueError(f"Expected 6 widths in checkpoint, got {widths}")
    depth_out_slices = int(ck.get("depth_out_slices", 11))
    fpn_3d_ch = int(ck.get("fpn_3d_ch", 24))

    vol = VolumetricReader(
        in_ch=in_ch,
        widths=widths,  # type: ignore[arg-type]
        depth_out_slices=depth_out_slices,
        fpn_3d_ch=fpn_3d_ch,
    )
    vol.load_state_dict(vol_sd, strict=True)
    adapter = VolumetricReader17To16Adapter(vol, slice_mode=slice_mode).to(device).eval()
    for p in adapter.parameters():
        p.requires_grad_(False)
    meta = {
        "arch": "volumetric_v5",
        "family": "volumetric",
        "in_ch": in_ch,
        "widths": widths,
        "label_smoothing": 0.0,
        "slice_mode": slice_mode,
        "read_depth_shift": float(ck.get("read_depth_shift", ck.get("config", {}).get("read_depth_shift", 0.0))),
        "step": int(ck.get("step", -1)),
        "best_val_auc": float(ck.get("best_val_auc", float("nan"))),
        "used_ema": bool(use_ema and ck.get("ema_state_dict") is not None),
    }
    return adapter, meta
