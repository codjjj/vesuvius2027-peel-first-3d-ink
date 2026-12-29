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
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from vesuvius3d.readers.koine_planar import _strip_key_prefixes, read_safetensors_metadata


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(32, channels), channels)


class ParankeResBlock3D(nn.Module):
    """Pre-activation 3D GroupNorm + SiLU residual block matching `DeepResidualUNet` state-dict keys."""

    def __init__(self, channels: int, dropout: float, *, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.branch = nn.Sequential(
            _group_norm(channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            _group_norm(channels),
            nn.SiLU(),
            nn.Dropout3d(dropout),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return x + _grad_checkpoint(self.branch, x, use_reentrant=False)
        return x + self.branch(x)


class ParankeResUNet3D(nn.Module):
    """16-plane 3D GroupNorm Residual U-Net (`223,355,921` params for `deeper=False, in_ch=1`).

    Expects `raw_ct200` (`in_ch=1`) or `dual_mad_raw200` (`in_ch=2`, `[fast_mad, raw_ct200]`) input `x`
    of shape `(B, in_ch, 16, H, W)` (or `(B, in_ch, 17, H, W)`, which slices `[:, :, :16]` cleanly)
    and returns `(B, 1, H, W)` raw ink logits.
    """

    def __init__(
        self,
        *,
        deeper: bool = False,
        widths: tuple[int, ...] = (48, 96, 192, 384, 640),
        in_ch: int = 1,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if len(widths) != 5:
            raise ValueError(f"Expected 5 stage widths, got {widths}")
        in_ch_i = int(in_ch)
        if in_ch_i not in (1, 2):
            raise ValueError(f"ParankeResUNet3D supports in_ch in (1, 2), got {in_ch!r}")
        self.deeper = bool(deeper)
        self.widths = tuple(int(w) for w in widths)
        self.in_ch = in_ch_i
        self.use_checkpoint = bool(use_checkpoint)
        counts = (3, 4, 6, 8, 10) if deeper else (2, 3, 4, 5, 6)
        drops = (0.05, 0.10, 0.15, 0.20, 0.30) if deeper else (0.02, 0.05, 0.10, 0.15, 0.20)
        decoder_counts = (4, 4, 3, 3) if deeper else (3, 3, 2, 2)

        self.stem = nn.Conv3d(self.in_ch, self.widths[0], kernel_size=3, padding=1, bias=False)
        self.enc = nn.ModuleList(
            [
                nn.Sequential(*[ParankeResBlock3D(c, p, use_checkpoint=self.use_checkpoint) for _ in range(n)])
                for c, n, p in zip(self.widths, counts, drops)
            ]
        )
        self.down = nn.ModuleList(
            [
                nn.Sequential(
                    _group_norm(self.widths[i]),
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
                    _group_norm(self.widths[i] * 2),
                    nn.SiLU(),
                    nn.Conv3d(self.widths[i] * 2, self.widths[i], kernel_size=1, bias=False),
                )
                for i in range(3, -1, -1)
            ]
        )
        self.dec = nn.ModuleList(
            [
                nn.Sequential(
                    *[ParankeResBlock3D(self.widths[i], drops[i], use_checkpoint=self.use_checkpoint) for _ in range(n)]
                )
                for i, n in zip(range(3, -1, -1), decoder_counts)
            ]
        )
        self.head = nn.Sequential(
            _group_norm(self.widths[0]),
            nn.SiLU(),
            nn.Conv3d(self.widths[0], 1, kernel_size=1),
        )
        self.depth_logits = nn.Parameter(torch.zeros(16))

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5 or int(x.shape[1]) != self.in_ch:
            raise ValueError(
                f"ParankeResUNet3D(in_ch={self.in_ch}) expects (B, {self.in_ch}, 16|17, H, W), got {tuple(x.shape)}"
            )
        if x.shape[2] == 17:
            x = x[:, :, :16]
        elif x.shape[2] != 16:
            raise ValueError(f"ParankeResUNet3D expects 16 (or 17->[:16]) depth slices, got shape {tuple(x.shape)}")

        h0, w0 = int(x.shape[-2]), int(x.shape[-1])
        pad_h = (16 - h0 % 16) % 16
        pad_w = (16 - w0 % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0), mode="reflect")

        h = self.stem(x)
        skips: list[torch.Tensor] = []
        for i, stage in enumerate(self.enc):
            h = stage(h)
            if i < 4:
                skips.append(h)
                h = self.down[i](h)
        for up, fuse, stage, skip in zip(self.up, self.fuse, self.dec, reversed(skips)):
            h = up(F.interpolate(h, size=skip.shape[-3:], mode="trilinear", align_corners=False))
            h = stage(fuse(torch.cat((h, skip), dim=1)))
        w_d = self.depth_logits.softmax(0)[None, None, :, None, None].to(dtype=h.dtype)
        logits = (self.head(h) * w_d).sum(dim=2)
        if pad_h or pad_w:
            logits = logits[..., :h0, :w0]
        return logits


def is_paranke_resunet3d_sd(sd: dict[str, torch.Tensor]) -> bool:
    """Return True iff `sd` matches a `ParankeResUNet3D` (`DeepResidualUNet`) state dict."""
    return "stem.weight" in sd and "depth_logits" in sd and "enc.0.0.branch.0.weight" in sd


def load_paranke_resunet3d(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    in_ch: int | None = None,
    use_checkpoint: bool = False,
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

    deeper = "enc.0.2.branch.0.weight" in sd_use
    w0 = int(sd_use["stem.weight"].shape[0])
    widths = (w0, w0 * 2, w0 * 4, w0 * 8, int(sd_use["enc.4.0.branch.0.weight"].shape[0]))
    model = ParankeResUNet3D(
        deeper=deeper,
        widths=widths,
        in_ch=target_in_ch,
        use_checkpoint=use_checkpoint,
    )
    model.load_state_dict(sd_use, strict=strict)
    model.to(device).eval()
    eff_norm = "dual_mad_raw200" if target_in_ch == 2 else "raw_ct200"
    new_ch_idx = 0 if target_in_ch == 2 else 1
    meta_out: dict[str, Any] = {
        "arch": "paranke_resunet3d",
        "deeper": deeper,
        "widths": widths,
        "in_ch": target_in_ch,
        "input_norm": eff_norm,
        "input_depth": 16,
        "zero_init_expanded": zero_expanded,
        "new_ch_idx": new_ch_idx,
        "use_witness": False,
        "path": str(path),
    }
    if st_meta:
        meta_out["safetensors_metadata"] = st_meta
    return model, meta_out


__all__ = [
    "ParankeResBlock3D",
    "ParankeResUNet3D",
    "is_paranke_resunet3d_sd",
    "load_paranke_resunet3d",
]
