"""Cleanroom MIT 3D-ViT Ink Reader (`DINOvolSlabInkModel`): Exempt `DINOvol 781k` Backbone + Chiral Depth-Collapse FPN.

True 3rd Architecture Family for Vesuvius Challenge 2027 (orthogonal to BOTH 2.5D `Koine` CNNs
and 3D-ResNet50 `Nestor` CNNs):
  - **Backbone:** Explicitly exempt `scrollprize/g256_compassrope_qknorm_step_781000.pt`
    (781k-step Herculaneum CT 3D Vision Transformer with Compass RoPE & multi-scale 3D CNN stem).
    Processes `(B, 1, 16, H, W)` `AutoFocus3D`-centered slabs natively (`2 x (H/8) x (W/8)` 3D tokens =
    `1,568` tokens at `224^2`, global 3D self-attention across the entire `2.0 mm` sheet window!).
  - **Chiral Depth-Collapse FPN Decoder:** Unlike depth-invariant `amax(dim=2)` pooling, every
    multi-scale 3D skip (`D = 16, 8, 4`) and global ViT token grid (`D = 2`: explicit verso-half vs
    recto-half!) is collapsed via a signed depth-specific `Conv3d(..., kernel=(D, 1, 1))` + `amax`
    residual, preserving 100% of verso->recto depth chirality at every spatial scale!
  - **Drop-In Compatibility:** Accepts `(B, 1, 17, H, W)` (or `D=16`) robust-MAD normalized stacks
    and outputs `(B, 1, H, W)` raw ink logits — drops directly into `PeelFirstAutoFocus3DPredictor`
    and exports a compact `~95 MB` delta `.safetensors` (decoder + last 4 ViT blocks + norm).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius3d.geometry.atlas_minih import _load_dinovol_backbone


class _ResBlock2D(nn.Module):
    """GroupNorm + SiLU 2D residual block (batch-size invariant under DDP)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return F.silu(y + self.skip(x))


class ChiralDepthCollapse(nn.Module):
    """Depth-order-preserving 3D -> 2D projection (`Conv3d(D, 1, 1)` + `amax` peak residual)."""

    def __init__(self, in_ch: int, out_ch: int, depth: int) -> None:
        super().__init__()
        self.depth = int(depth)
        self.depth_conv = nn.Conv3d(in_ch, out_ch, kernel_size=(self.depth, 1, 1), bias=False)
        self.max_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, out_ch)

    def forward(self, x_3d: torch.Tensor) -> torch.Tensor:
        # x_3d: (B, C, D, H, W)
        d_feat = self.depth_conv(x_3d).squeeze(2)
        m_feat = self.max_proj(x_3d.amax(dim=2))
        return F.silu(self.norm(d_feat + m_feat))


class DINOvolSlabInkDecoder(nn.Module):
    """Multi-scale chiral 2D FPN ink decoder on top of `DINOvol 781k` 3D tokens + skips."""

    def __init__(
        self,
        *,
        token_dim: int = 480,
        widths: tuple[int, int, int, int] = (256, 160, 96, 48),
        init_prior_prob: float = 0.25,
    ) -> None:
        super().__init__()
        c3, c2, c1, c0 = (int(w) for w in widths)
        # Global ViT tokens have depth=2 (verso half d=0, recto half d=1) -> 2*token_dim = 960 ch!
        self.token_reduce = nn.Sequential(
            nn.Conv2d(token_dim * 2, c3, kernel_size=1, bias=False),
            nn.GroupNorm(8, c3),
            nn.SiLU(),
        )
        self.bottom = _ResBlock2D(c3, c3)

        self.skip2 = ChiralDepthCollapse(128, 128, depth=4)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.block2 = _ResBlock2D(c2 + 128, c2)

        self.skip1 = ChiralDepthCollapse(64, 96, depth=8)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.block1 = _ResBlock2D(c1 + 96, c1)

        self.skip0 = ChiralDepthCollapse(32, 48, depth=16)
        self.up0 = nn.ConvTranspose2d(c1, c0, kernel_size=2, stride=2)
        self.block0 = _ResBlock2D(c0 + 48, c0)

        self.refine = _ResBlock2D(c0, c0)
        self.head = nn.Conv2d(c0, 1, kernel_size=1, bias=True)
        # Initialize head bias at logit(init_prior_prob) (-1.0986 for 0.25) so step 0 starts calibrated!
        p_init = min(max(float(init_prior_prob), 1e-3), 1.0 - 1e-3)
        nn.init.constant_(self.head.bias, float(torch.logit(torch.tensor(p_init)).item()))

    def forward(
        self,
        tokens_3d: torch.Tensor,
        skips_3d: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        # tokens_3d: (B, 480, 2, H/8, W/8) -> concat verso (d=0) & recto (d=1)
        b, c, d, h8, w8 = tokens_3d.shape
        if d != 2:
            raise ValueError(f"Expected DINOvol token depth=2 for 16-slice slab, got {d}")
        tok_2d = tokens_3d.reshape(b, c * 2, h8, w8)
        x = self.bottom(self.token_reduce(tok_2d))
        x = self.block2(torch.cat((self.up2(x), self.skip2(skips_3d[2])), dim=1))
        x = self.block1(torch.cat((self.up1(x), self.skip1(skips_3d[1])), dim=1))
        x = self.block0(torch.cat((self.up0(x), self.skip0(skips_3d[0])), dim=1))
        x = self.refine(x)
        return self.head(x).float()


def _build_symmetric_depth_matrix(d_in: int = 17, d_out: int = 16) -> torch.Tensor:
    """Build exact palindromic linear resampling matrix `W (d_out, d_in)` with `W[::-1, ::-1] == W`.

    Guarantees exact bit-for-bit chiral symmetry (`resample(x.flip(2)) == resample(x).flip(2)`)
    across the full `[-8..+8]` 17-slice support without dropping an asymmetric endpoint slice!
    """
    pos = torch.linspace(0.0, float(d_in - 1), int(d_out), dtype=torch.float64)
    w = torch.zeros((int(d_out), int(d_in)), dtype=torch.float64)
    for k in range(int(d_out)):
        p = float(pos[k].item())
        lo = int(torch.floor(pos[k]).item())
        hi = min(lo + 1, int(d_in) - 1)
        frac = p - lo
        w[k, lo] += 1.0 - frac
        w[k, hi] += frac
    # Symmetrize floating-point rounding to machine precision
    w = 0.5 * (w + w.flip(0, 1))
    return w.to(torch.float32)


class DINOvolSlabInkModel(nn.Module):
    """Drop-in 17-slice `(B, 1, 17, H, W)` -> `(B, 1, H, W)` 3D-ViT Ink Reader on `DINOvol 781k`."""

    def __init__(
        self,
        *,
        backbone: nn.Module | None = None,
        backbone_path: str | Path | None = None,
        trainable_blocks: int = 4,
        grad_checkpointing: bool = False,
        attention_backend: str | None = None,
        widths: tuple[int, int, int, int] = (256, 160, 96, 48),
        init_prior_prob: float = 0.25,
    ) -> None:
        super().__init__()
        self.trainable_blocks = int(trainable_blocks)
        self.register_buffer("_w_17_to_16", _build_symmetric_depth_matrix(17, 16), persistent=False)
        self.backbone = (
            backbone
            if backbone is not None
            else _load_dinovol_backbone(
                backbone_path=backbone_path,
                grad_checkpointing=grad_checkpointing,
                attention_backend=attention_backend,
            )
        )
        self.decoder = DINOvolSlabInkDecoder(widths=widths, init_prior_prob=init_prior_prob)
        if hasattr(self.backbone, "blocks"):
            self.set_trainable_blocks(self.trainable_blocks)

    def set_trainable_blocks(self, count: int) -> None:
        """Freeze early stem + blocks; unfreeze only the last `count` ViT blocks + final norm."""
        self.trainable_blocks = int(count)
        self.backbone.requires_grad_(False)
        blocks = list(self.backbone.blocks)
        for blk in blocks[len(blocks) - self.trainable_blocks :] if self.trainable_blocks > 0 else []:
            blk.requires_grad_(True)
        if self.trainable_blocks > 0 and hasattr(self.backbone, "norm"):
            self.backbone.norm.requires_grad_(True)

    def train(self, mode: bool = True) -> "DINOvolSlabInkModel":
        super().train(mode)
        # Keep DINOvol RoPE jitter & drop_path disabled (identical to AtlasMiniH fine-tuning hygiene!)
        self.backbone.eval()
        return self

    def delta_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract compact delta weights (decoder + last `trainable_blocks` ViT blocks + norm).

        Selects ViT blocks structurally by index (NOT by `p.requires_grad`), so exporting from
        a frozen `ModelEMA` copy ALWAYS preserves all fine-tuned ViT blocks and final norm!
        """
        out: dict[str, torch.Tensor] = {}
        for k, v in self.decoder.state_dict().items():
            out[f"decoder.{k}"] = v.detach().cpu().contiguous()
        if self.trainable_blocks > 0 and hasattr(self.backbone, "blocks"):
            n_blk = len(self.backbone.blocks)
            start_idx = max(0, n_blk - self.trainable_blocks)
            for idx in range(start_idx, n_blk):
                for k, v in self.backbone.blocks[idx].state_dict().items():
                    out[f"backbone.blocks.{idx}.{k}"] = v.detach().cpu().contiguous()
            if hasattr(self.backbone, "norm"):
                for k, v in self.backbone.norm.state_dict().items():
                    out[f"backbone.norm.{k}"] = v.detach().cpu().contiguous()
        return out

    def load_delta_state_dict(self, delta: Mapping[str, torch.Tensor], *, strict: bool = True) -> None:
        missing, unexpected = self.load_state_dict(delta, strict=False)
        bad_missing = [k for k in missing if k.startswith("decoder.")]
        if strict and (unexpected or bad_missing):
            raise RuntimeError(
                f"DINOvolSlabInk delta mismatch: unexpected={unexpected[:8]}, missing_decoder={bad_missing[:8]}"
            )

    @classmethod
    def from_pretrained_delta(
        cls,
        delta_path: str | Path,
        *,
        backbone_path: str | Path,
        device: str | torch.device = "cuda",
        attention_backend: str | None = None,
    ) -> "DINOvolSlabInkModel":
        path = Path(delta_path)
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            delta = load_file(str(path), device="cpu")
        else:
            raw = torch.load(str(path), map_location="cpu", weights_only=False)
            delta = raw.get("delta_state_dict") or raw.get("ema_state_dict") or raw.get("state_dict") or raw
        model = cls(
            backbone_path=backbone_path,
            trainable_blocks=0,
            grad_checkpointing=False,
            attention_backend=attention_backend,
        )
        model.load_delta_state_dict(delta, strict=True)
        return model.to(device).eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts `(B, 1, 17, H, W)` (or `D=16`) normalized slab, returns `(B, 1, H, W)` raw ink logits."""
        if x.ndim == 4:
            x = x.unsqueeze(1)
        b, c, d, h0, w0 = x.shape
        if c != 1:
            raise ValueError(f"Expected 1 input channel, got {c}")
        if d == 17:
            # Exact palindromic 17->16 resampling (`W[::-1, ::-1] == W`): bit-exact chiral symmetry!
            w_mat = self._w_17_to_16.to(device=x.device, dtype=x.dtype)
            x16 = torch.einsum("kd,bcdhw->bckhw", w_mat, x).contiguous()
        elif d == 16:
            x16 = x
        else:
            raise ValueError(f"Expected depth 16 or 17, got {d}")

        pad_h = (8 - h0 % 8) % 8
        pad_w = (8 - w0 % 8) % 8
        if pad_h or pad_w:
            x16 = F.pad(x16, (0, pad_w, 0, pad_h, 0, 0), mode="reflect")
        _, _, _, h_p, w_p = x16.shape

        tuned = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(tuned and torch.is_grad_enabled()):
            feats = self.backbone.forward_features(x16)
        tokens_3d = feats["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, 2, h_p // 8, w_p // 8)
        logits = self.decoder(tokens_3d, feats["embed_skips"][:3])
        if pad_h or pad_w:
            logits = logits[..., :h0, :w0]
        return logits


__all__ = [
    "ChiralDepthCollapse",
    "DINOvolSlabInkDecoder",
    "DINOvolSlabInkModel",
]
