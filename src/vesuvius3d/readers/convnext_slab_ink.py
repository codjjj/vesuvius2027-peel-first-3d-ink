"""Cleanroom MIT Family #3 Ink Reader (`ConvNeXtSlabInkModel`): ImageNet-22k `ConvNeXt-Base` + Chiral 3D Stem + 2D FPN.

True 3rd Architecture Family for Vesuvius Challenge 2027 — genuinely orthogonal to BOTH:
  - Family #1 (`Koine` 2.5D U-Net: 3x3 conv + InstanceNorm + LeakyReLU)
  - Family #2 (`Nestor` 3D-ResNet50-FPN / 7-stage U-Net: 3x3 conv + BatchNorm + ReLU)

Architectural highlights:
  1. **Pretrained ImageNet-22k Backbone (Apache-2.0, ZERO scroll leakage):** Uses `timm`
     `convnext_base.fb_in22k_ft_in1k_384` (`7x7` large-kernel depthwise convolutions + `LayerNorm`
     + `GELU` + inverted bottlenecks at strides `[4, 8, 16, 32]`, channels `[128, 256, 512, 1024]`).
  2. **Dual-Path Pretrained-Compatible Chiral 3D Stem (Preserves `2-4 vx` Fine Ink Crackle!):**
     - **Path A (Pretrained RGB-Aligned Stem):** Feeds 3 physical depth summary bands
       `[verso(1:7), recto(7:11), above(11:16)]` directly into the UNMODIFIED ImageNet-22k
       `convnext.stem` (`Conv2d(3, 128, k=4, s=4) + LayerNorm2d`), giving zero representation shock
       at step 0!
     - **Path B (Full 17-Slice Chiral 3D Stem):** Order-preserving `Conv3d` pyramid generating
       full-resolution `1x` (`48 ch`) and `2x` (`96 ch`) chiral crackle skips (`s0`, `s1`) PLUS a
       learnable residual `stem_gamma * stem_3d` (init `0.1`) summed into `stem_a` at stride 4.
     Unlike 3D-ViT patchification (`8x8x8`), full `1x` & `2x` skips keep crisp `2-4 vx` crackle!
  3. **Clean Multi-Scale 2D FPN Decoder (`GroupNorm + GELU`):**
     `1024(32x) -> 512(16x) -> 256(8x) -> 128(4x) -> 96(2x) -> 48(1x) -> 1` raw ink logit
     (initialized at `logit(0.25) = -1.0986` for calibrated `[0.25, 0.75]` BCE+Dice training).
  4. **Drop-In Compatibility:** Accepts `(B, 1, 17, H, W)` robust-MAD normalized stacks (any `H, W`,
     reflect-padded to multiples of 32), outputs `(B, 1, H, W)` raw ink logits, and loads offline
     into `PeelFirstAutoFocus3DPredictor` via `load_any_compliant_backbone` with `strict=True`!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CONVNEXT_MODEL_NAME = "convnext_base.fb_in22k_ft_in1k_384"


class _LayerNorm2d(nn.Module):
    """Channels-first LayerNorm over channel dim (matching ConvNeXt convention)."""

    def __init__(self, num_channels: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _ChiralCollapse3D(nn.Module):
    """Depth-order-preserving `Conv3d(D, 1, 1)` + peak-residual projection `(B, C, D, H, W) -> (B, O, H, W)`."""

    def __init__(self, in_ch: int, out_ch: int, depth: int) -> None:
        super().__init__()
        self.depth = int(depth)
        self.depth_conv = nn.Conv3d(in_ch, out_ch, kernel_size=(self.depth, 1, 1), bias=False)
        self.max_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.depth_conv(x).squeeze(2) + self.max_proj(x.amax(dim=2))
        return F.gelu(self.norm(y))


class _FPNResBlock(nn.Module):
    """GroupNorm + GELU 2D residual block (batch-size invariant under DDP)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return F.gelu(y + self.skip(x))


class _FallbackConvNeXtStage(nn.Module):
    """Pure-PyTorch ConvNeXt-like fallback stage used ONLY in lightweight CPU tests when `timm` is absent."""

    def __init__(self, in_ch: int, out_ch: int, downsample: bool) -> None:
        super().__init__()
        self.down = (
            nn.Sequential(_LayerNorm2d(in_ch), nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2))
            if downsample
            else nn.Identity()
        )
        self.dw = nn.Conv2d(out_ch, out_ch, kernel_size=7, padding=3, groups=out_ch)
        self.norm = _LayerNorm2d(out_ch)
        self.pw1 = nn.Conv2d(out_ch, out_ch * 2, kernel_size=1)
        self.pw2 = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        y = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + y


class _FallbackConvNeXtBackbone(nn.Module):
    """Tiny ConvNeXt-shaped backbone for offline unit tests without `timm`."""

    def __init__(self, dims: tuple[int, int, int, int] = (32, 64, 128, 256)) -> None:
        super().__init__()
        c0, c1, c2, c3 = dims
        self.dims = dims
        self.stem = nn.Sequential(nn.Conv2d(3, c0, kernel_size=4, stride=4), _LayerNorm2d(c0))
        self.stages = nn.ModuleList(
            [
                _FallbackConvNeXtStage(c0, c0, downsample=False),
                _FallbackConvNeXtStage(c0, c1, downsample=True),
                _FallbackConvNeXtStage(c1, c2, downsample=True),
                _FallbackConvNeXtStage(c2, c3, downsample=True),
            ]
        )


def _build_convnext_encoder(
    model_name: str = DEFAULT_CONVNEXT_MODEL_NAME,
    pretrained_path: str | Path | None = None,
    drop_path_rate: float = 0.15,
    use_fallback_tiny: bool = False,
) -> tuple[nn.Module, tuple[int, int, int, int]]:
    """Build `ConvNeXt` encoder offline (loads local `.safetensors`/`.pt` weights if supplied)."""
    if use_fallback_tiny:
        bb = _FallbackConvNeXtBackbone()
        return bb, bb.dims

    import timm

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=0,
        drop_path_rate=float(drop_path_rate),
    )
    if pretrained_path is not None:
        p = Path(pretrained_path)
        if not p.is_file():
            raise FileNotFoundError(f"Pretrained ConvNeXt weights not found: {p}")
        if p.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            raw_sd = load_file(str(p), device="cpu")
        else:
            obj = torch.load(str(p), map_location="cpu", weights_only=False)
            raw_sd = obj.get("state_dict") or obj.get("model") or obj
        # Filter out classification head keys (num_classes=0) while keeping 100% of stem & stages!
        filtered = {k: v for k, v in raw_sd.items() if k.startswith("stem.") or k.startswith("stages.")}
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        bad_missing = [k for k in missing if k.startswith("stem.") or k.startswith("stages.")]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"Pretrained ConvNeXt load mismatch for {model_name}: "
                f"unexpected={unexpected[:8]}, missing={bad_missing[:8]}"
            )

    # Extract exact stage output channels from timm feature_info
    chs = tuple(int(fi["num_chs"]) for fi in model.feature_info)
    if len(chs) != 4:
        raise ValueError(f"Expected 4 ConvNeXt stages, got {chs}")
    # Strip unused classifier/global-pool heads to keep checkpoints compact and clean!
    if hasattr(model, "head"):
        model.head = nn.Identity()
    if hasattr(model, "norm_pre"):
        model.norm_pre = nn.Identity()
    return model, chs  # type: ignore[return-value]


class ConvNeXtSlabInkModel(nn.Module):
    """Drop-in 17-slice `(B, 1, 17, H, W)` -> `(B, 1, H, W)` ImageNet-22k `ConvNeXt` Chiral FPN Ink Reader."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_CONVNEXT_MODEL_NAME,
        pretrained_path: str | Path | None = None,
        input_depth: int = 17,
        drop_path_rate: float = 0.15,
        init_prior_prob: float = 0.25,
        use_fallback_tiny: bool = False,
    ) -> None:
        super().__init__()
        if int(input_depth) != 17:
            raise ValueError(f"ConvNeXtSlabInkModel expects input_depth=17, got {input_depth}")
        self.model_name = str(model_name)
        self.input_depth = int(input_depth)
        self.use_fallback_tiny = bool(use_fallback_tiny)

        encoder, dims = _build_convnext_encoder(
            model_name=self.model_name,
            pretrained_path=pretrained_path,
            drop_path_rate=drop_path_rate,
            use_fallback_tiny=self.use_fallback_tiny,
        )
        c4, c8, c16, c32 = dims
        self.dims = dims
        self.encoder = encoder

        # Path B: Full 17-slice Chiral 3D Stem preserving 1x & 2x crackle skips + 4x residual into ConvNeXt stem!
        self.stem3d_0 = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.skip0_collapse = _ChiralCollapse3D(32, 48, depth=17)

        self.stem3d_1 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.skip1_collapse = _ChiralCollapse3D(64, 96, depth=17)

        self.stem3d_2 = nn.Sequential(
            nn.Conv3d(64, c4, kernel_size=3, stride=(2, 2, 2), padding=1, bias=False),
            nn.GroupNorm(8, c4),
            nn.GELU(),
        )
        # Depth goes 17 -> ceil(17/2) = 9 under stride=2, padding=1, kernel=3!
        self.stem3d_collapse = _ChiralCollapse3D(c4, c4, depth=9)
        self.stem3d_ln = _LayerNorm2d(c4)
        self.stem_gamma = nn.Parameter(torch.full((1, c4, 1, 1), 0.10))

        # Clean multi-scale 2D FPN decoder (32x -> 16x -> 8x -> 4x -> 2x -> 1x)
        d32, d16, d8, d4, d2, d1 = (256, 256, 160, 128, 96, 48)
        self.dec32 = _FPNResBlock(c32, d32)
        self.lat16 = nn.Conv2d(c16, d16, kernel_size=1, bias=False)
        self.dec16 = _FPNResBlock(d32 + d16, d16)

        self.lat8 = nn.Conv2d(c8, d8, kernel_size=1, bias=False)
        self.dec8 = _FPNResBlock(d16 + d8, d8)

        self.lat4 = nn.Conv2d(c4, d4, kernel_size=1, bias=False)
        self.dec4 = _FPNResBlock(d8 + d4, d4)

        self.dec2 = _FPNResBlock(d4 + 96, d2)
        self.dec1 = _FPNResBlock(d2 + 48, d1)
        self.refine = _FPNResBlock(d1, d1)
        self.head = nn.Conv2d(d1, 1, kernel_size=1, bias=True)

        p_init = min(max(float(init_prior_prob), 1.0e-3), 1.0 - 1.0e-3)
        nn.init.constant_(self.head.bias, float(torch.logit(torch.tensor(p_init)).item()))

    def _encode_3band_rgb(self, x: torch.Tensor) -> torch.Tensor:
        """Build 3 physical depth-summary channels `[verso, recto, above]` from `(B, 1, 17, H, W)`."""
        # Exact chiral partition: verso=[1..6], recto_core=[7..10], above=[11..15]
        c_verso = x[:, 0, 1:7].mean(dim=1)
        c_recto = x[:, 0, 7:11].mean(dim=1)
        c_above = x[:, 0, 11:16].mean(dim=1)
        return torch.stack((c_verso, c_recto, c_above), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts `(B, 1, 17, H, W)` (or `(B, 17, H, W)`), returns `(B, 1, H, W)` raw ink logits."""
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5 or x.shape[1] != 1 or x.shape[2] != 17:
            raise ValueError(f"Expected (B, 1, 17, H, W), got {tuple(x.shape)}")

        h0, w0 = int(x.shape[-2]), int(x.shape[-1])
        pad_h = (32 - h0 % 32) % 32
        pad_w = (32 - w0 % 32) % 32
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0), mode="reflect")

        # Full-resolution & 2x chiral crackle skips + 4x chiral residual
        h3_0 = self.stem3d_0(x)            # (B, 32, 17, H, W)
        s0 = self.skip0_collapse(h3_0)     # (B, 48, H, W)
        h3_1 = self.stem3d_1(h3_0)         # (B, 64, 17, H/2, W/2)
        s1 = self.skip1_collapse(h3_1)     # (B, 96, H/2, W/2)
        h3_2 = self.stem3d_2(h3_1)         # (B, c4, 9, H/4, W/4)
        stem_3d = self.stem3d_ln(self.stem3d_collapse(h3_2))

        # Pretrained ConvNeXt stem on 3 physical depth bands + learned chiral residual
        stem_rgb = self.encoder.stem(self._encode_3band_rgb(x))
        x4 = stem_rgb + self.stem_gamma * stem_3d

        f4 = self.encoder.stages[0](x4)
        f8 = self.encoder.stages[1](f4)
        f16 = self.encoder.stages[2](f8)
        f32 = self.encoder.stages[3](f16)

        y = self.dec32(f32)
        y = self.dec16(torch.cat((F.interpolate(y, size=f16.shape[-2:], mode="bilinear", align_corners=False), self.lat16(f16)), dim=1))
        y = self.dec8(torch.cat((F.interpolate(y, size=f8.shape[-2:], mode="bilinear", align_corners=False), self.lat8(f8)), dim=1))
        y = self.dec4(torch.cat((F.interpolate(y, size=f4.shape[-2:], mode="bilinear", align_corners=False), self.lat4(f4)), dim=1))
        y = self.dec2(torch.cat((F.interpolate(y, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1), dim=1))
        y = self.dec1(torch.cat((F.interpolate(y, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0), dim=1))
        logits = self.head(self.refine(y)).float()
        if pad_h > 0 or pad_w > 0:
            logits = logits[..., :h0, :w0]
        return logits

    def export_metadata(self) -> dict[str, str]:
        return {
            "arch": "convnext_slab_ink",
            "model_name": self.model_name,
            "input_depth": str(self.input_depth),
            "use_fallback_tiny": "1" if self.use_fallback_tiny else "0",
        }


def is_convnext_slab_ink_sd(sd: Mapping[str, torch.Tensor]) -> bool:
    return "stem_gamma" in sd and "encoder.stem.0.weight" in sd and "head.weight" in sd


def load_convnext_slab_ink(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    model_name: str = DEFAULT_CONVNEXT_MODEL_NAME,
    strict: bool = True,
) -> tuple[ConvNeXtSlabInkModel, dict[str, Any]]:
    path = Path(ckpt_path)
    meta: dict[str, Any] = {"arch": "convnext_slab_ink", "path": str(path)}
    use_fallback_tiny = False
    if path.suffix.lower() == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(str(path), framework="pt", device="cpu") as f:
            file_meta = f.metadata() or {}
        model_name = file_meta.get("model_name", model_name)
        use_fallback_tiny = file_meta.get("use_fallback_tiny", "0") == "1"
        sd = load_file(str(path), device="cpu")
        meta.update(file_meta)
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
        model_name = str(raw.get("model_name", model_name))
        use_fallback_tiny = bool(raw.get("use_fallback_tiny", False))
        sd = raw.get("ema_state_dict") or raw.get("state_dict") or raw
        meta["model_name"] = model_name

    # Strip any wrapper prefixes (`module.`, `convnext_ink.`)
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        for pref in ("module.", "convnext_ink.", "model."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        cleaned[nk] = v

    model = ConvNeXtSlabInkModel(
        model_name=model_name,
        pretrained_path=None,
        drop_path_rate=0.0,
        use_fallback_tiny=use_fallback_tiny,
    )
    model.load_state_dict(cleaned, strict=strict)
    return model.to(device).eval(), meta


__all__ = [
    "DEFAULT_CONVNEXT_MODEL_NAME",
    "ConvNeXtSlabInkModel",
    "is_convnext_slab_ink_sd",
    "load_convnext_slab_ink",
]
