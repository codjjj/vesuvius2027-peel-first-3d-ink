"""Standalone MIT UNet3DRestorer matching `JasonW25/Scroll-Super-Resolution` (`v2e_lite16_hybrid.pt`).

Implements bit-exact state-dict compatibility (`strict=True`) with all shipped
MIT Scroll-Super-Resolution checkpoints (`v2e_lite16_hybrid.pt`, `v2e_lite16.pt`,
`v2e_lite16_vctomo.pt`, `r7_lite16.pt`, `r7_lite32.pt`, `r7_clean.pt`):
  - Fixed 5-term separable 3D DoG inverse-filter stem (`DOG_SIGMAS`, `DOG_COEFS`)
    cancelling the 1.2 m Fresnel phase-contrast mid-band halo while boosting edges.
  - 3-level 3D U-Net (`ConvBlock3D` with `GroupNorm(<=8) + SiLU`, `avg_pool3d(2)`,
    trilinear upsampling, `up2` 2x refinement, zero-init `1x1x1` residual head).
  - Seamless 3D Hann-windowed tiled inference (`128^3` tiles on `256^3` crops)
    returning either native-scale deconvolved CT (`avg_pool3d(2)`) or full `2x` SR.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DOG_SIGMAS: tuple[float, ...] = (0.6, 1.2, 2.5, 5.0)
DOG_COEFS: tuple[float, ...] = (2.981, -3.092, 0.928, 0.153, 0.174)


def _dog_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    r = int(-(-3.5 * sigma // 1))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur3d_single(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 1e-4:
        return vol.float()
    k = _dog_kernel_1d(sigma, vol.device)
    r = k.numel() // 2
    v = vol.float()[None, None]
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = k.numel()
        pad = [0] * 6
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(shape))
    return v[0, 0]


def dog_sharpen(
    vol: torch.Tensor,
    *,
    preserve_scale: bool = True,
    normalize: bool = True,
    sigmas: tuple[float, ...] = DOG_SIGMAS,
    coefs: tuple[float, ...] = DOG_COEFS,
) -> torch.Tensor:
    """5-term separable 3D Difference-of-Gaussians inverse filter calibrated for 1.2 m ~9 um CT."""
    v = vol.float()
    if normalize:
        mu = v.mean()
        sd = v.std().clamp(min=1e-6)
        vz = (v - mu) / sd
    else:
        vz = v
    out = coefs[0] * vz
    for c, s in zip(coefs[1:], sigmas):
        out = out + c * _blur3d_single(vz, s)
    if not normalize:
        return out
    out = (out - out.mean()) / out.std().clamp(min=1e-6)
    return out * sd + mu if preserve_scale else out


class DoGSharpen(nn.Module):
    """Batched 5-term DoG filter module on `(B, 1, D, H, W)` tensors."""

    SIGMAS = DOG_SIGMAS
    COEFS = DOG_COEFS

    def __init__(self) -> None:
        super().__init__()
        for i, sg in enumerate(self.SIGMAS):
            r = int(-(-3.5 * sg // 1))
            x = torch.arange(-r, r + 1, dtype=torch.float32)
            k = torch.exp(-0.5 * (x / sg) ** 2)
            self.register_buffer(f"k{i}", k / k.sum(), persistent=False)

    def _blur(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        r = k.numel() // 2
        for ax in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[2 + ax] = k.numel()
            pad = [0] * 6
            pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
            v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(shape))
        return v

    def forward(self, ct: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=ct.device.type, enabled=False):
            y = ct.float()
            out = self.COEFS[0] * y
            for i, c in enumerate(self.COEFS[1:]):
                out = out + c * self._blur(y, getattr(self, f"k{i}"))
        return out.to(ct.dtype)


def build_restorer_input(z_vol: torch.Tensor, use_dog: bool = True) -> torch.Tensor:
    """Build `(C, D, H, W)` restorer input `[z, DoG(z)]` from a z-scored `(D, H, W)` tensor."""
    if not use_dog:
        return z_vol[None]
    return torch.stack([z_vol, dog_sharpen(z_vol, normalize=False)], dim=0)


class ConvBlock3D(nn.Module):
    """Exact Scroll-Super-Resolution 2-layer 3x3x3 Conv + GroupNorm(<=8) + SiLU block."""

    def __init__(self, c_in: int, c_out: int, res: bool = False) -> None:
        super().__init__()
        self.res = bool(res)
        g = next(g for g in range(min(8, c_out), 0, -1) if c_out % g == 0)
        self.block = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
            nn.Conv3d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
        )
        if self.res:
            self.skip: nn.Module = nn.Identity() if c_in == c_out else nn.Conv3d(c_in, c_out, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return y + self.skip(x) if self.res else y


class UNet3DRestorer(nn.Module):
    """3-level 3D U-Net matching `JasonW25/Scroll-Super-Resolution` state-dict keys strictly.

    Default `base_ch=16, in_ch=2, scale=2, head='tri'` matches `v2e_lite16_hybrid.pt`
    (`0.368M` params, `~41 ms` per `128^3` tile in `ufsm fp16`).
    """

    def __init__(
        self,
        in_ch: int = 2,
        base_ch: int = 16,
        scale: int = 2,
        head: str = "tri",
        res_block: bool = False,
        up2_blocks: int = 1,
        up2_skip: bool = False,
    ) -> None:
        super().__init__()
        self.head = str(head)
        self.in_ch = int(in_ch)
        self.base_ch = int(base_ch)
        self.scale = int(scale)
        self.res_block = bool(res_block)
        self.up2_blocks = int(up2_blocks)
        self.up2_skip = bool(up2_skip)

        c = self.base_ch
        self.e1 = ConvBlock3D(self.in_ch, c, res=self.res_block)
        self.e2 = ConvBlock3D(c, c * 2, res=self.res_block)
        self.e3 = ConvBlock3D(c * 2, c * 4, res=self.res_block)
        self.d2 = ConvBlock3D(c * 4 + c * 2, c * 2, res=self.res_block)
        self.d1 = ConvBlock3D(c * 2 + c, c, res=self.res_block)
        if self.scale == 2:
            up2_in = c + self.in_ch if self.up2_skip else c
            self.up2 = ConvBlock3D(up2_in, c, res=self.res_block)
            if self.up2_blocks > 1:
                self.up2_extra = nn.Sequential(
                    *[ConvBlock3D(c, c, res=True) for _ in range(self.up2_blocks - 1)]
                )
            if self.head == "shuffle":
                self.expand = nn.Conv3d(c, 8 * c, 3, padding=1)
        self.out = nn.Conv3d(c, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward_trunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base = x[:, :1]
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool3d(s1, 2))
        b = self.e3(F.avg_pool3d(s2, 2))
        u2 = self.d2(
            torch.cat([F.interpolate(b, scale_factor=2, mode="trilinear", align_corners=False), s2], dim=1)
        )
        u1 = self.d1(
            torch.cat([F.interpolate(u2, scale_factor=2, mode="trilinear", align_corners=False), s1], dim=1)
        )
        if self.scale == 2:
            base = F.interpolate(base, scale_factor=2, mode="trilinear", align_corners=False)
        return base, u1

    def forward_head(
        self,
        base: torch.Tensor,
        u1: torch.Tensor,
        x: torch.Tensor,
        return_feat: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.scale == 2:
            if self.head == "shuffle":
                e = self.expand(u1)
                bs, c8, d, h, w = e.shape
                e = (
                    e.view(bs, c8 // 8, 2, 2, 2, d, h, w)
                    .permute(0, 1, 5, 2, 6, 3, 7, 4)
                    .reshape(bs, c8 // 8, 2 * d, 2 * h, 2 * w)
                )
                if self.up2_skip:
                    e = torch.cat(
                        [e, F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)], dim=1
                    )
                u1 = self.up2(e)
            else:
                u1_up = F.interpolate(u1, scale_factor=2, mode="trilinear", align_corners=False)
                if self.up2_skip:
                    u1_up = torch.cat(
                        [u1_up, F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)],
                        dim=1,
                    )
                u1 = self.up2(u1_up)
            if self.up2_blocks > 1:
                u1 = self.up2_extra(u1)
        out = base + self.out(u1)
        return (out, u1) if return_feat else out

    def forward(
        self,
        x: torch.Tensor,
        return_feat: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        base, u1 = self.forward_trunk(x)
        return self.forward_head(base, u1, x, return_feat=return_feat)


def load_restorer(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    compile_model: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load any Scroll-Super-Resolution checkpoint (`v2e_lite16_hybrid.pt`, `r7_clean.pt`, etc.) strictly."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    in_ch = int(cfg.get("in_ch", 2 if cfg.get("use_dog", True) else 1))
    model = UNet3DRestorer(
        in_ch=in_ch,
        base_ch=int(cfg["base_ch"]),
        scale=int(cfg.get("scale", 2)),
        head=str(cfg.get("head", "tri")),
        res_block=bool(cfg.get("res_block", False)),
        up2_blocks=int(cfg.get("up2_blocks", 1)),
        up2_skip=bool(cfg.get("up2_skip", False)),
    )
    sd = ckpt["state_dict"]
    clean_sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model = model.to(device).eval()
    if compile_model:
        model = torch.compile(model)
    return model, cfg


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, tile - overlap)
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _hann_window_3d(shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    # Floor at 0.05 (matching upstream JasonW25) so 3D corners stay 1.25e-4 >> 1e-6 clamp
    ws = [
        torch.hann_window(n, periodic=False, device=device, dtype=torch.float32).clamp_min(0.05)
        for n in shape
    ]
    return ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]


@torch.inference_mode()
def restore_crop_tiled(
    crop_zyx: np.ndarray | torch.Tensor,
    model: UNet3DRestorer,
    *,
    tile: int = 128,
    overlap: int = 16,
    return_2x: bool = False,
    preserve_scale: bool = True,
    use_dog: bool | None = None,
    amp_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Run tiled 3D Fresnel-deconvolution / 2x restoration on an arbitrary `(D, H, W)` CT crop.

    Computes crop-level z-score + 5-term DoG once to avoid tile-edge DoG halos,
    runs `UNet3DRestorer` on Hann-blended `tile^3` sub-blocks (default `128^3`),
    and returns either:
      - `return_2x=False`: native-scale `(D, H, W)` deconvolved CT via `avg_pool3d(2)`
      - `return_2x=True`: super-resolved `(2D, 2H, 2W)` CT.
    """
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    vol = torch.as_tensor(crop_zyx, device=dev, dtype=torch.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) crop, got shape {tuple(vol.shape)}")

    d_in, h_in, w_in = vol.shape
    mu = vol.mean()
    sd = vol.std().clamp_min(1e-6)
    z_vol = (vol - mu) / sd

    dog_flag = (model.in_ch == 2) if use_dog is None else bool(use_dog)
    full_inp = build_restorer_input(z_vol, use_dog=dog_flag)  # (C, D, H, W)

    out_scale = int(model.scale) if return_2x else 1
    out_shape = (d_in * out_scale, h_in * out_scale, w_in * out_scale)
    acc = torch.zeros(out_shape, device=dev, dtype=torch.float32)
    wsum = torch.zeros(out_shape, device=dev, dtype=torch.float32)

    t_d, t_h, t_w = min(tile, d_in), min(tile, h_in), min(tile, w_in)
    # Ensure tile dimensions are multiples of 4 (for two avg_pool3d(2) levels) when possible
    zs = _tile_starts(d_in, t_d, overlap)
    ys = _tile_starts(h_in, t_h, overlap)
    xs = _tile_starts(w_in, t_w, overlap)
    win = _hann_window_3d((t_d * out_scale, t_h * out_scale, t_w * out_scale), dev)

    use_amp = dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    for z0 in zs:
        for y0 in ys:
            for x0 in xs:
                patch = full_inp[:, z0 : z0 + t_d, y0 : y0 + t_h, x0 : x0 + t_w].unsqueeze(0)
                pd = (4 - t_d % 4) % 4
                ph = (4 - t_h % 4) % 4
                pw = (4 - t_w % 4) % 4
                if pd or ph or pw:
                    patch = F.pad(patch, (0, pw, 0, ph, 0, pd), mode="replicate")
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    pred_2x = model(patch)
                pred_f = pred_2x.float()
                if not return_2x and int(model.scale) == 2:
                    pred_out = F.avg_pool3d(pred_f, kernel_size=2, stride=2)[0, 0]
                else:
                    pred_out = pred_f[0, 0]
                if pd or ph or pw:
                    pred_out = pred_out[: t_d * out_scale, : t_h * out_scale, : t_w * out_scale]

                oz0, oy0, ox0 = z0 * out_scale, y0 * out_scale, x0 * out_scale
                acc[oz0 : oz0 + pred_out.shape[0], oy0 : oy0 + pred_out.shape[1], ox0 : ox0 + pred_out.shape[2]] += (
                    pred_out * win
                )
                wsum[oz0 : oz0 + pred_out.shape[0], oy0 : oy0 + pred_out.shape[1], ox0 : ox0 + pred_out.shape[2]] += win

    out = acc / wsum.clamp_min(1e-6)
    if preserve_scale:
        out = out * sd + mu
    return out
