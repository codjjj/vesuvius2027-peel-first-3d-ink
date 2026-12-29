"""Standalone MIT Hybrid 3D-Swin Depth Stem + Mid-Stage 2D Shifted-Window U-Net (`Swin3DStem2DUNet`).

Bit-exact `strict=True` (622-key) loader for MIT-licensed `ille255/vesuvius-swin3d-ink-9um`
(`ScrollPrize/villa#3047`, `vesuvius_swin_3d_stem_2d`), trained strictly on the official 4-scroll
non-GP `scrollprize/ink_9um` corpus (`0139, 1667, 0814, Paris4` — ZERO GP scrolls, ZERO `0841`,
ZERO `1447`!).

Serves as our genuine **Architecture Family #3** (3D + 2D Shifted-Window Self-Attention Transformer
alongside Family #1 `Koine 2D-UNet` and Family #2 `Nestor ResNet3D-50`), reusing our standalone
`_UNet2DMultiTaskBody` with zero external dependency on `ScrollPrize/villa`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius3d.readers.koine_planar import (
    KOINE_STATE_DICT_CANDIDATES,
    _UNet2DMultiTaskBody,
    expand_conv3d_in_ch_zero_init,
    read_safetensors_metadata,
)


def _strip_prefix(sd: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sd.items():
        nk = k
        for pref in ("module.", "_orig_mod."):
            while nk.startswith(pref):
                nk = nk[len(pref) :]
        out[nk] = v
    return out


class _DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = (keep + torch.rand(shape, dtype=x.dtype, device=x.device)).floor_()
        return x.div(keep) * mask


def _build_rel_pos_index_3d(wz: int, wy: int, wx: int) -> torch.Tensor:
    coords = torch.stack(
        torch.meshgrid(torch.arange(wz), torch.arange(wy), torch.arange(wx), indexing="ij")
    )
    flat = coords.flatten(1)
    rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
    rel[:, :, 0] += wz - 1
    rel[:, :, 1] += wy - 1
    rel[:, :, 2] += wx - 1
    rel[:, :, 0] *= (2 * wy - 1) * (2 * wx - 1)
    rel[:, :, 1] *= 2 * wx - 1
    return rel.sum(-1)


def _build_rel_pos_index_2d(wh: int, ww: int) -> torch.Tensor:
    coords = torch.stack(torch.meshgrid(torch.arange(wh), torch.arange(ww), indexing="ij"))
    flat = coords.flatten(1)
    rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
    rel[:, :, 0] += wh - 1
    rel[:, :, 1] += ww - 1
    rel[:, :, 0] *= 2 * ww - 1
    return rel.sum(-1)


def _window_partition_3d(x: torch.Tensor, ws: tuple[int, int, int]) -> torch.Tensor:
    b, z, h, w, c = x.shape
    wz, wy, wx = ws
    x = x.view(b, z // wz, wz, h // wy, wy, w // wx, wx, c)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wz * wy * wx, c)


def _window_reverse_3d(windows: torch.Tensor, ws: tuple[int, int, int], z: int, h: int, w: int) -> torch.Tensor:
    wz, wy, wx = ws
    c = windows.shape[-1]
    nz, nh, nw = z // wz, h // wy, w // wx
    b = windows.shape[0] // (nz * nh * nw)
    x = windows.view(b, nz, nh, nw, wz, wy, wx, c)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, z, h, w, c)


def _window_partition_2d(x: torch.Tensor, ws: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // ws, ws, w // ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, c)


def _window_reverse_2d(windows: torch.Tensor, ws: int, h: int, w: int) -> torch.Tensor:
    c = windows.shape[-1]
    nh, nw = h // ws, w // ws
    b = windows.shape[0] // (nh * nw)
    x = windows.view(b, nh, nw, ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, c)


class Swin3DWindowBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        window_size: tuple[int, int, int] = (5, 4, 4),
        shift_size: tuple[int, int, int] = (0, 0, 0),
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.05,
        layer_scale: float = 1e-2,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.window_size = tuple(int(v) for v in window_size)
        self.shift_size = tuple(int(v) for v in shift_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        wz, wy, wx = self.window_size
        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.rel_pos_table = nn.Parameter(
            torch.zeros((2 * wz - 1) * (2 * wy - 1) * (2 * wx - 1), self.num_heads)
        )
        nn.init.trunc_normal_(self.rel_pos_table, std=0.02)
        self.register_buffer("rel_pos_index", _build_rel_pos_index_3d(wz, wy, wx), persistent=False)

        self.gamma1 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path1 = _DropPath(drop_path)

        hidden_dim = int(self.dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, self.dim, bias=True),
        )
        self.gamma2 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path2 = _DropPath(drop_path)
        self._mask_cache: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}

    def _get_shift_mask(self, z: int, h: int, w: int, device: torch.device) -> torch.Tensor | None:
        if all(s == 0 for s in self.shift_size):
            return None
        key = (z, h, w, device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        wz, wy, wx = self.window_size
        sz, sy, sx = self.shift_size
        img_mask = torch.zeros((1, z, h, w, 1), device=device, dtype=torch.float32)
        z_slices = (slice(0, -wz), slice(-wz, -sz), slice(-sz, None)) if sz > 0 else (slice(None),)
        y_slices = (slice(0, -wy), slice(-wy, -sy), slice(-sy, None)) if sy > 0 else (slice(None),)
        x_slices = (slice(0, -wx), slice(-wx, -sx), slice(-sx, None)) if sx > 0 else (slice(None),)
        cnt = 0
        for zs in z_slices:
            for ys in y_slices:
                for xs in x_slices:
                    img_mask[:, zs, ys, xs, :] = cnt
                    cnt += 1
        mw = _window_partition_3d(img_mask, self.window_size).squeeze(-1)
        am = mw.unsqueeze(1) - mw.unsqueeze(2)
        am = am.masked_fill(am != 0, -100.0).masked_fill(am == 0, 0.0).unsqueeze(1)
        self._mask_cache[key] = am
        return am

    def forward(self, x_bzyxc: torch.Tensor) -> torch.Tensor:
        b, z, h, w, c = x_bzyxc.shape
        shortcut = x_bzyxc
        x = self.norm1(x_bzyxc)
        if any(s > 0 for s in self.shift_size):
            sz, sy, sx = self.shift_size
            x = torch.roll(x, shifts=(-sz, -sy, -sx), dims=(1, 2, 3))
        windows = _window_partition_3d(x, self.window_size)
        nw_total, n_tok, _ = windows.shape
        qkv = self.qkv(windows).view(nw_total, n_tok, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        rel_bias = (
            self.rel_pos_table[self.rel_pos_index.view(-1)]
            .view(n_tok, n_tok, self.num_heads)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=q.dtype)
        )
        shift_mask = self._get_shift_mask(z, h, w, x.device)
        if shift_mask is not None:
            num_win = shift_mask.shape[0]
            attn_mask = rel_bias.repeat(b * num_win, 1, 1, 1) + shift_mask.repeat(b, 1, 1, 1).to(dtype=q.dtype)
        else:
            attn_mask = rel_bias
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = self.proj(attn_out.transpose(1, 2).contiguous().view(nw_total, n_tok, c))
        x = _window_reverse_3d(attn_out, self.window_size, z, h, w)
        if any(s > 0 for s in self.shift_size):
            sz, sy, sx = self.shift_size
            x = torch.roll(x, shifts=(sz, sy, sx), dims=(1, 2, 3))
        x = shortcut + self.drop_path1(self.gamma1.to(x.dtype) * x)
        x = x + self.drop_path2(self.gamma2.to(x.dtype) * self.mlp(self.norm2(x)))
        return x


class Swin2DWindowBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        window_size: int = 8,
        shift_size: int = 0,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.10,
        layer_scale: float = 1e-2,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        ws = self.window_size
        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.rel_pos_table = nn.Parameter(torch.zeros((2 * ws - 1) * (2 * ws - 1), self.num_heads))
        nn.init.trunc_normal_(self.rel_pos_table, std=0.02)
        self.register_buffer("rel_pos_index", _build_rel_pos_index_2d(ws, ws), persistent=False)

        self.gamma1 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path1 = _DropPath(drop_path)

        hidden_dim = int(self.dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, self.dim, bias=True),
        )
        self.gamma2 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path2 = _DropPath(drop_path)
        self._mask_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _get_shift_mask(self, h: int, w: int, device: torch.device) -> torch.Tensor | None:
        if self.shift_size <= 0:
            return None
        key = (h, w, device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        ws, ss = self.window_size, self.shift_size
        img_mask = torch.zeros((1, h, w, 1), device=device, dtype=torch.float32)
        h_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        w_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        cnt = 0
        for hs in h_slices:
            for ws_s in w_slices:
                img_mask[:, hs, ws_s, :] = cnt
                cnt += 1
        mw = _window_partition_2d(img_mask, ws).squeeze(-1)
        am = mw.unsqueeze(1) - mw.unsqueeze(2)
        am = am.masked_fill(am != 0, -100.0).masked_fill(am == 0, 0.0).unsqueeze(1)
        self._mask_cache[key] = am
        return am

    def forward(self, x_bchw: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_bchw.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x_pad = F.pad(x_bchw, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h > 0 or pad_w > 0) else x_bchw
        hp, wp = x_pad.shape[-2], x_pad.shape[-1]
        x_bhwc = x_pad.permute(0, 2, 3, 1).contiguous()
        shortcut = x_bhwc
        x = self.norm1(x_bhwc)
        eff_shift = self.shift_size if (hp > ws or wp > ws) else 0
        if eff_shift > 0:
            x = torch.roll(x, shifts=(-eff_shift, -eff_shift), dims=(1, 2))
        windows = _window_partition_2d(x, ws)
        nw_total, n_tok, _ = windows.shape
        qkv = self.qkv(windows).view(nw_total, n_tok, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        rel_bias = (
            self.rel_pos_table[self.rel_pos_index.view(-1)]
            .view(n_tok, n_tok, self.num_heads)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=q.dtype)
        )
        shift_mask = self._get_shift_mask(hp, wp, x.device) if eff_shift > 0 else None
        if shift_mask is not None:
            num_win = shift_mask.shape[0]
            attn_mask = rel_bias.repeat(b * num_win, 1, 1, 1) + shift_mask.repeat(b, 1, 1, 1).to(dtype=q.dtype)
        else:
            attn_mask = rel_bias
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = self.proj(attn_out.transpose(1, 2).contiguous().view(nw_total, n_tok, c))
        x = _window_reverse_2d(attn_out, ws, hp, wp)
        if eff_shift > 0:
            x = torch.roll(x, shifts=(eff_shift, eff_shift), dims=(1, 2))
        x = shortcut + self.drop_path1(self.gamma1.to(x.dtype) * x)
        x = x + self.drop_path2(self.gamma2.to(x.dtype) * self.mlp(self.norm2(x)))
        out = x.permute(0, 3, 1, 2).contiguous()
        if pad_h > 0 or pad_w > 0:
            out = out[..., :h, :w]
        return out


class Swin3DDepthStem(nn.Module):
    def __init__(
        self,
        *,
        channels: int = 16,
        swin_dim: int = 48,
        window_size: tuple[int, int, int] = (5, 4, 4),
        in_ch: int = 1,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.swin_dim = int(swin_dim)
        self.window_size = tuple(int(v) for v in window_size)
        self.in_ch = int(in_ch)

        self.features = nn.Sequential(
            nn.Conv3d(self.in_ch, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(self.channels, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.local_attn_logits = nn.Conv3d(self.channels, 1, kernel_size=1)
        nn.init.zeros_(self.local_attn_logits.weight)
        nn.init.zeros_(self.local_attn_logits.bias)

        self.patchify_4x = nn.Conv3d(
            self.channels, self.swin_dim, kernel_size=(1, 4, 4), stride=(1, 4, 4), bias=True
        )
        self.patch_norm = nn.GroupNorm(8, self.swin_dim)
        self.swin_w = Swin3DWindowBlock(
            self.swin_dim, window_size=self.window_size, shift_size=(0, 0, 0), num_heads=4, drop_path=0.05
        )
        self.swin_sw = Swin3DWindowBlock(
            self.swin_dim, window_size=self.window_size, shift_size=(2, 2, 2), num_heads=4, drop_path=0.05
        )
        self.swin_attn_logits = nn.Conv3d(self.swin_dim, 1, kernel_size=1)
        self.swin_2d_proj = nn.Conv2d(self.swin_dim, 2 * self.channels, kernel_size=1)
        self.swin_out_scale = nn.Parameter(torch.full((1, 2 * self.channels, 1, 1), 1e-2))

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        conv_3d = self.features(image_bczyx)
        bsz, _, z_len, h, w = conv_3d.shape
        pad_h4 = (4 - h % 4) % 4
        pad_w4 = (4 - w % 4) % 4
        conv_for_patch = (
            F.pad(conv_3d, (0, pad_w4, 0, pad_h4, 0, 0), mode="replicate")
            if (pad_h4 > 0 or pad_w4 > 0)
            else conv_3d
        )
        swin_3d = self.patch_norm(self.patchify_4x(conv_for_patch))
        _, _, _, h4, w4 = swin_3d.shape
        wz, wy, wx = self.window_size
        pz = (wz - z_len % wz) % wz
        py = (wy - h4 % wy) % wy
        px = (wx - w4 % wx) % wx
        swin_pad = (
            F.pad(swin_3d, (0, px, 0, py, 0, pz), mode="replicate")
            if (pz > 0 or py > 0 or px > 0)
            else swin_3d
        )
        tokens = self.swin_sw(self.swin_w(swin_pad.permute(0, 2, 3, 4, 1).contiguous()))
        swin_out = tokens.permute(0, 4, 1, 2, 3).contiguous()[..., :z_len, :h4, :w4]

        swin_logits_low = self.swin_attn_logits(swin_out)
        swin_logits_full = (
            F.interpolate(
                swin_logits_low.permute(0, 2, 1, 3, 4).reshape(bsz * z_len, 1, h4, w4).float(),
                size=(h + pad_h4, w + pad_w4),
                mode="bilinear",
                align_corners=False,
            )
            .reshape(bsz, z_len, 1, h + pad_h4, w + pad_w4)
            .permute(0, 2, 1, 3, 4)[..., :h, :w]
        )
        local_logits = self.local_attn_logits(conv_3d).float()
        weights = torch.softmax(local_logits + swin_logits_full, dim=2)
        attn_pool = (conv_3d * weights.to(conv_3d.dtype)).sum(dim=2)
        max_pool = conv_3d.amax(dim=2)
        conv_2d = torch.cat([attn_pool, max_pool], dim=1)

        weights_low = F.adaptive_avg_pool3d(weights, (z_len, h4, w4)).to(swin_out.dtype)
        swin_2d_low = self.swin_2d_proj((swin_out * weights_low).sum(dim=2))
        swin_2d = F.interpolate(
            swin_2d_low.float(), size=(h + pad_h4, w + pad_w4), mode="bilinear", align_corners=False
        )[..., :h, :w].to(conv_2d.dtype)
        return conv_2d + self.swin_out_scale.to(conv_2d.dtype) * swin_2d


class Swin2DSkipRefiner(nn.Module):
    def __init__(self, stage_channels: tuple[int, ...] = (32, 64, 128, 256, 320, 320)) -> None:
        super().__init__()
        self.stage_blocks = nn.ModuleDict()
        for idx, ch in enumerate(stage_channels):
            if idx < 2:
                continue
            ch_i = int(ch)
            heads = 8 if (ch_i >= 256 and ch_i % 8 == 0) else (4 if ch_i % 4 == 0 else (2 if ch_i % 2 == 0 else 1))
            if idx == 2:
                self.stage_blocks[str(idx)] = nn.Sequential(
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=0, num_heads=heads, drop_path=0.05),
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=4, num_heads=heads, drop_path=0.10),
                )
            elif idx == 3:
                self.stage_blocks[str(idx)] = nn.Sequential(
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=0, num_heads=heads, drop_path=0.10),
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=4, num_heads=heads, drop_path=0.10),
                )
            elif idx == 4:
                self.stage_blocks[str(idx)] = nn.Sequential(
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=0, num_heads=heads, drop_path=0.10),
                )

    def forward(self, skips: list[torch.Tensor]) -> list[torch.Tensor]:
        out = list(skips)
        for key, mod in self.stage_blocks.items():
            idx = int(key)
            if idx < len(out):
                out[idx] = mod(out[idx])
        return out


class Swin3DStem2DUNet(nn.Module):
    """Standalone MIT `Swin3DStem2DUNet` (622 keys, 36.76M params): `(B,in_ch,17,H,W) -> (B,1,H,W)` logits."""

    def __init__(
        self,
        input_depth: int = 17,
        stem_channels: int = 16,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder: tuple[int, ...] = (1, 1, 1, 1, 1),
        in_ch: int = 1,
    ) -> None:
        super().__init__()
        self.input_depth = int(input_depth)
        self.stem_channels = int(stem_channels)
        self.in_ch = int(in_ch)
        self.depth_fusion = Swin3DDepthStem(
            channels=stem_channels, swin_dim=48, window_size=(5, 4, 4), in_ch=self.in_ch
        )
        self.network = _UNet2DMultiTaskBody(
            in_channels=2 * stem_channels,
            features_per_stage=features_per_stage,
            n_blocks_per_stage=n_blocks_per_stage,
            strides=strides,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
        )
        self.swin_skip_refiner = Swin2DSkipRefiner(stage_channels=features_per_stage)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5 or x.shape[1] != self.in_ch:
            raise ValueError(f"Expected (B, {self.in_ch}, {self.input_depth}, H, W), got {tuple(x.shape)}")
        h, w = int(x.shape[-2]), int(x.shape[-1])
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0), mode="replicate")
        f_2d = self.depth_fusion(x)
        skips = list(self.network.shared_encoder(f_2d))
        skips = self.swin_skip_refiner(skips)
        feats = self.network.shared_decoder(skips)
        logits = self.network.task_heads["ink"](feats)
        if pad_h > 0 or pad_w > 0:
            logits = logits[..., :h, :w]
        return logits


def is_swin3d_state_dict(sd: dict[str, Any]) -> bool:
    return any(k.startswith("swin_skip_refiner.") or k.startswith("depth_fusion.swin_w.") for k in sd)


def load_swin3d_slab_ink(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    in_ch: int | None = None,
    strict: bool = True,
) -> tuple[Swin3DStem2DUNet, dict[str, Any]]:
    """Load MIT `ille255/vesuvius-swin3d-ink-9um` or adapted `.pt`/`.safetensors` checkpoint (`strict=True`).

    Auto-detects 1-ch (`fast_mad`) and 2-ch (`dual_mad_raw200`) checkpoints. Passing `in_ch=2` on a
    1-ch pretrained checkpoint zero-initializes channel 1 for exact `0.000` step-0 equivalence.
    """
    p = Path(ckpt_path)
    meta: dict[str, Any] = {"arch": "swin3d_stem_2d_unet", "path": str(p), "label_smoothing": 0.5}
    st_meta: dict[str, str] = {}
    if p.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        sd_raw = load_file(str(p), device="cpu")
        sd = _strip_prefix(sd_raw)
        st_meta = read_safetensors_metadata(p)
    else:
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            sd_raw = None
            for k in KOINE_STATE_DICT_CANDIDATES:
                if isinstance(obj.get(k), dict):
                    sd_raw = obj[k]
                    meta["state_dict_key"] = k
                    break
            if sd_raw is None:
                sd_raw = obj
            if "step" in obj:
                meta["step"] = obj["step"]
            if "input_norm" in obj:
                st_meta["input_norm"] = str(obj["input_norm"])
        else:
            raise ValueError(f"Unsupported checkpoint object type: {type(obj)}")
        sd = _strip_prefix(sd_raw)

    # Restore shared all_modules aliases if stripped in safetensors export
    if any(k.startswith("network.shared_encoder.") for k in sd) and not any(".all_modules." in k for k in sd):
        expanded = dict(sd)
        for k, v in sd.items():
            if ".conv." in k:
                expanded[k.replace(".conv.", ".all_modules.0.")] = v
            elif ".norm." in k:
                expanded[k.replace(".norm.", ".all_modules.1.")] = v
        sd = expanded

    stem_key = "depth_fusion.features.0.weight"
    ckpt_in_ch = int(sd[stem_key].shape[1]) if stem_key in sd else 1
    target_in_ch = ckpt_in_ch if in_ch is None else int(in_ch)
    if target_in_ch not in (1, 2):
        raise ValueError(f"Unsupported in_ch={target_in_ch}; expected 1 or 2")
    zero_expanded = False
    if target_in_ch != ckpt_in_ch:
        if stem_key not in sd:
            raise KeyError(f"Cannot expand input channels: missing {stem_key!r} in {p}")
        sd = dict(sd)
        sd[stem_key] = expand_conv3d_in_ch_zero_init(sd[stem_key], target_in_ch)
        zero_expanded = True

    model = Swin3DStem2DUNet(input_depth=17, stem_channels=16, in_ch=target_in_ch)
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    meta["missing"] = list(missing)
    meta["unexpected"] = list(unexpected)
    meta["in_ch"] = target_in_ch
    meta["zero_init_expanded"] = zero_expanded
    st_norm = st_meta.get("input_norm")
    if target_in_ch == 2:
        meta["input_norm"] = (
            "dual_mad_raw200" if (zero_expanded or not st_norm or st_norm == "fast_mad") else str(st_norm)
        )
    else:
        meta["input_norm"] = str(st_norm or "fast_mad")
    if st_meta:
        meta["safetensors_metadata"] = st_meta
    model.to(device).eval()
    return model, meta


__all__ = [
    "Swin3DStem2DUNet",
    "is_swin3d_state_dict",
    "load_swin3d_slab_ink",
]
