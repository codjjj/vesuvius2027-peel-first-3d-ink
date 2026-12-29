"""Cross-architecture compliant readers (`NestorResNet3DFPN` + `NestorHybrid7UNet`) & unified loader.

Provenance & Compliance (verified against `nestorvfx/Five-Ink-Detection-Models-plus-Extras` @ `a9e23748`):
  - Weights license: CC BY-NC 4.0 (explicitly allowed by 3D Ink Prize rules); code: MIT.
  - `nestor_d`, `nestor_d1`: 3D-ResNet50 (Kinetics MIT init) + 2D FPN decoder (282 keys, BatchNorm).
  - `nestor_a`: 7-stage deep `Local3DStem2DUNet` (318 keys -> expanded to 7-stage `Local3DStem2DUNet`).
  - Zero overlap with all 13 Grand-Prize upper-Z reserved thirds and zero overlap with
    `PHerc1447`, `PHerc0211`, `PHerc0306B`, `PHerc0846A`, `PHerc0846B`.
    (`PHerc0841` IS in-distribution for `nestor_*` and MUST be disclosed whenever evaluated!)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius3d.readers.koine_planar import (
    Local3DStem2DUNet,
    _expand_all_modules_aliases,
    _strip_key_prefixes,
    expand_conv3d_in_ch_zero_init,
    load_koine_planar,
    read_safetensors_metadata,
)


class _Bottleneck3D(nn.Module):
    """Exact ResNet3D-50 bottleneck matching `nestor_d` / `nestor_d1` state-dict keys."""

    def __init__(self, in_ch: int, mid_ch: int, stride: int = 1, downsample: bool = False) -> None:
        super().__init__()
        out_ch = mid_ch * 4
        self.conv1 = nn.Conv3d(in_ch, mid_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm3d(mid_ch)
        self.conv2 = nn.Conv3d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(mid_ch)
        self.conv3 = nn.Conv3d(mid_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm3d(out_ch)
        self.downsample: nn.Sequential | None = None
        if downsample:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm3d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        return F.relu(out + residual, inplace=True)


class _ResNet3D50Backbone(nn.Module):
    def __init__(self, in_ch: int = 1) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.conv1 = nn.Conv3d(self.in_ch, 64, kernel_size=7, stride=(1, 2, 2), padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.layer1 = self._make_layer(64, 64, 3, stride=1)
        self.layer2 = self._make_layer(256, 128, 4, stride=2)
        self.layer3 = self._make_layer(512, 256, 6, stride=2)
        self.layer4 = self._make_layer(1024, 512, 3, stride=2)

    @staticmethod
    def _make_layer(in_ch: int, mid_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_Bottleneck3D(in_ch, mid_ch, stride=stride, downsample=True)]
        out_ch = mid_ch * 4
        for _ in range(1, blocks):
            layers.append(_Bottleneck3D(out_ch, mid_ch, stride=1, downsample=False))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.max_pool3d(x, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        s1 = self.layer1(x)
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return [s1.amax(2), s2.amax(2), s3.amax(2), s4.amax(2)]


class _FPNDecoder2D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Note indexing: convs[2] handles 3072->1024, convs[1] 1536->512, convs[0] 768->256!
        self.convs = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(768, 256, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(256)),
                nn.Sequential(nn.Conv2d(1536, 512, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(512)),
                nn.Sequential(nn.Conv2d(3072, 1024, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(1024)),
            ]
        )
        self.logit = nn.Conv2d(256, 1, kernel_size=1, bias=True)

    def forward(self, skips: list[torch.Tensor], out_hw: tuple[int, int]) -> torch.Tensor:
        x = skips[3]
        for i in (2, 1, 0):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = torch.cat([skips[i], x], dim=1)
            x = F.relu(self.convs[i](x), inplace=True)
        logits = self.logit(x).float()
        return F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)


class NestorResNet3DFPN(nn.Module):
    """Cross-architecture ResNet3D-50 + 2D FPN ink reader (`nestor_d`, `nestor_d1`; exact 282 keys).

    Accepts `(B, in_ch, 17, H, W)` (`in_ch=1` robust-MAD CT or `in_ch=2` `[fast_mad, raw_ct200]`,
    `verso -> recto`) and returns `(B, 1, H, W)` raw ink logits. Automatically reflects borders by
    `pad_xy` (default 16 -> 288 is divisible by 32) and crops back cleanly.
    """

    def __init__(self, *, pad_xy: int = 16, in_ch: int = 1) -> None:
        super().__init__()
        self.pad_xy = int(pad_xy)
        self.in_ch = int(in_ch)
        self.backbone = _ResNet3D50Backbone(in_ch=self.in_ch)
        self.decoder = _FPNDecoder2D()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5 or x.shape[1] != self.in_ch:
            raise ValueError(
                f"NestorResNet3DFPN(in_ch={self.in_ch}) expected (B, {self.in_ch}, 17, H, W), got {tuple(x.shape)}"
            )
        h0, w0 = x.shape[-2], x.shape[-1]
        p = self.pad_xy
        # Ensure padded H, W are multiples of 32 for ResNet3D-50 + FPN
        pad_h_extra = (32 - (h0 + 2 * p) % 32) % 32
        pad_w_extra = (32 - (w0 + 2 * p) % 32) % 32
        p_l, p_r = p, p + pad_w_extra
        p_t, p_b = p, p + pad_h_extra
        if p_l or p_r or p_t or p_b:
            x_in = F.pad(x, (p_l, p_r, p_t, p_b, 0, 0), mode="reflect")
        else:
            x_in = x
        skips = self.backbone(x_in)
        logits = self.decoder(skips, out_hw=(x_in.shape[-2], x_in.shape[-1]))
        if p_l or p_r or p_t or p_b:
            logits = logits[..., p_t : p_t + h0, p_l : p_l + w0]
        return logits


class PaddedLocal3DStem2DUNet(nn.Module):
    """Wraps 7-stage `nestor_a` (`Local3DStem2DUNet`, stride 64) with reflect-padding to multiple of 64."""

    def __init__(self, inner: Local3DStem2DUNet, *, pad_xy: int = 32, divisibility: int = 64) -> None:
        super().__init__()
        self.inner = inner
        self.in_ch = int(inner.in_ch)
        self.pad_xy = int(pad_xy)
        self.divisibility = int(divisibility)

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5 or x.shape[1] != self.in_ch:
            raise ValueError(
                f"PaddedLocal3DStem2DUNet(in_ch={self.in_ch}) expected (B, {self.in_ch}, 17, H, W), got {tuple(x.shape)}"
            )
        h0, w0 = x.shape[-2], x.shape[-1]
        p = self.pad_xy
        d = self.divisibility
        pe_h = (d - (h0 + 2 * p) % d) % d
        pe_w = (d - (w0 + 2 * p) % d) % d
        p_l, p_r, p_t, p_b = p, p + pe_w, p, p + pe_h
        if p_l or p_r or p_t or p_b:
            return F.pad(x, (p_l, p_r, p_t, p_b, 0, 0), mode="reflect"), (p_t, p_t + h0, p_l, p_l + w0)
        return x, (0, h0, 0, w0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in, (y0, y1, x0, x1) = self._pad(x)
        return self.inner(x_in)[..., y0:y1, x0:x1]

    def forward_with_witness(self, x: torch.Tensor, z_lo: int = 5, z_hi: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
        x_in, (y0, y1, x0, x1) = self._pad(x)
        lf, lc = self.inner.forward_with_witness(x_in, z_lo=z_lo, z_hi=z_hi)
        return lf[..., y0:y1, x0:x1], lc[..., y0:y1, x0:x1]


def _load_raw_tensors_and_meta(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file as load_safetensors

        return _strip_key_prefixes(load_safetensors(str(path), device="cpu")), read_safetensors_metadata(path)
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        st_meta: dict[str, str] = {}
        if "in_ch" in raw:
            st_meta["in_ch"] = str(raw["in_ch"])
        if "input_norm" in raw:
            st_meta["input_norm"] = str(raw["input_norm"])
        for k in ("ema_state_dict", "ema_model", "state_dict", "model_state_dict", "model"):
            if isinstance(raw.get(k), dict) and raw[k]:
                return _strip_key_prefixes(raw[k]), st_meta
        if all(isinstance(v, torch.Tensor) for v in raw.values()):
            return _strip_key_prefixes(raw), st_meta
    raise ValueError(f"Unsupported checkpoint payload in {path}")


def _load_raw_tensors(path: Path) -> dict[str, torch.Tensor]:
    sd, _ = _load_raw_tensors_and_meta(path)
    return sd


def is_nestor_resnet_sd(sd: dict[str, torch.Tensor]) -> bool:
    return "backbone.conv1.weight" in sd and "decoder.logit.weight" in sd


def is_nestor_hybrid7_sd(sd: dict[str, torch.Tensor]) -> bool:
    return any(k.startswith("network.shared_encoder.stages.6.") for k in sd)


def is_dinovol_slab_ink_sd(sd: dict[str, torch.Tensor]) -> bool:
    return "decoder.token_reduce.0.weight" in sd and "decoder.head.weight" in sd


def is_convnext_slab_ink_sd(sd: dict[str, torch.Tensor]) -> bool:
    return "stem_gamma" in sd and "encoder.stem.0.weight" in sd and "head.weight" in sd


def load_any_compliant_backbone(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    pad_xy_resnet: int = 16,
    pad_xy_hybrid7: int = 32,
    dinovol_backbone_path: str | Path | None = None,
    in_ch: int | None = None,
    strict: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Unified loader for ALL compliant 17-slice ink backbones (both 1-ch and 2-ch `dual_mad_raw200`):
    - 6-stage `Local3DStem2DUNet` (`kalamos_s_a/b`, Stage-2 `Koine-AF best.pt`, `rectina_m6`,
      `rectina_m4`, `reader_v4`, `reader_v3`, `scribble_pu_bhand`, `argus_v3`);
    - 7-stage `NestorHybrid7UNet` (`nestor_a.safetensors`, 318 keys);
    - 3D-ResNet50-FPN `NestorResNet3DFPN` (`nestor_d.safetensors`, `nestor_d1.safetensors`, 282 keys);
    - Hybrid 3D-Swin `Swin3DStem2DUNet` (`swin3d_*`, 622 keys);
    - 2.5D ImageNet-22k `ConvNeXtSlabInkModel` (`best_convnext_ink.safetensors` / `.pt`);
    - 3D-ViT `DINOvolSlabInkModel` (`best_dinovol_ink.safetensors` delta + exempt `DINOvol 781k` base).

    Auto-detects `in_ch` (`1` or `2`) from stem weights & checkpoint metadata; passing `in_ch=2`
    on a 1-ch pretrained Koine / Nestor / Swin3D checkpoint zero-initializes channel 1 for exact
    `0.000` step-0 output equivalence.
    """
    path = Path(ckpt_path)
    sd, st_meta = _load_raw_tensors_and_meta(path)

    # 0a. Family #3: ImageNet-22k 2.5D ConvNeXt + Chiral 3D Stem + 2D FPN
    if is_convnext_slab_ink_sd(sd):
        if in_ch is not None and int(in_ch) != 1:
            raise ValueError(f"ConvNeXtSlabInkModel only supports in_ch=1, got {in_ch}")
        from vesuvius3d.readers.convnext_slab_ink import load_convnext_slab_ink

        mdl, meta = load_convnext_slab_ink(path, device=device, strict=strict)
        meta.setdefault("in_ch", 1)
        meta.setdefault("input_norm", "fast_mad")
        return mdl, meta

    # 0b. DINOvol 781k 3D ViT + Chiral Depth-Collapse FPN delta
    if is_dinovol_slab_ink_sd(sd):
        if in_ch is not None and int(in_ch) != 1:
            raise ValueError(f"DINOvolSlabInkModel only supports in_ch=1, got {in_ch}")
        if dinovol_backbone_path is None:
            raise ValueError(
                f"Loading DINOvolSlabInkModel delta {path} requires `dinovol_backbone_path` "
                "(g256_compass_qknorm_checkpoint_step_781000.pt)."
            )
        from vesuvius3d.readers.dinovol_slab_ink import DINOvolSlabInkModel

        mdl = DINOvolSlabInkModel.from_pretrained_delta(
            path, backbone_path=dinovol_backbone_path, device=device
        )
        return mdl, {"arch": "dinovol_3dvit_ink", "path": str(path), "in_ch": 1, "input_norm": "fast_mad"}

    # 0c. Hybrid 3D-Swin Depth Stem + Mid-Stage 2D Shifted-Window U-Net (MIT Family #3!)
    from vesuvius3d.readers.swin3d_slab_ink import is_swin3d_state_dict, load_swin3d_slab_ink

    if is_swin3d_state_dict(sd):
        return load_swin3d_slab_ink(path, device=device, in_ch=in_ch, strict=strict)

    # 0d. Family #4: 16-plane 223.4M 3D GroupNorm Residual U-Net (`paranke/vesuvius-studio-multiscroll-cpt`)
    from vesuvius3d.readers.paranke_resunet3d import is_paranke_resunet3d_sd, load_paranke_resunet3d

    if is_paranke_resunet3d_sd(sd) or ("backbone.stem.weight" in sd and "backbone.depth_logits" in sd):
        return load_paranke_resunet3d(path, device=device, in_ch=in_ch, strict=strict)

    # 1. Stage-2 KoineAutoFocusReader wrapper (`backbone.*` prefix on 6-stage U-Net)
    if any(k.startswith("backbone.network.") or k.startswith("backbone.depth_fusion.") for k in sd):
        bb_sd = _expand_all_modules_aliases(
            {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
        )
        stem_key = "depth_fusion.features.0.weight"
        ckpt_in_ch = int(bb_sd[stem_key].shape[1]) if stem_key in bb_sd else 1
        target_in_ch = ckpt_in_ch if in_ch is None else int(in_ch)
        if target_in_ch not in (1, 2):
            raise ValueError(f"Unsupported in_ch={target_in_ch}; expected 1 or 2")
        zero_expanded = False
        if target_in_ch != ckpt_in_ch:
            bb_sd = dict(bb_sd)
            bb_sd[stem_key] = expand_conv3d_in_ch_zero_init(bb_sd[stem_key], target_in_ch)
            zero_expanded = True
        mdl = Local3DStem2DUNet(input_depth=17, stem_channels=16, in_ch=target_in_ch)
        mdl.load_state_dict(bb_sd, strict=strict)
        mdl.to(device).eval()
        st_norm = st_meta.get("input_norm")
        eff_norm = (
            "dual_mad_raw200"
            if (target_in_ch == 2 and (zero_expanded or not st_norm or st_norm == "fast_mad"))
            else str(st_norm or ("dual_mad_raw200" if target_in_ch == 2 else "fast_mad"))
        )
        return mdl, {
            "arch": "koine_6stage_s2_ema",
            "path": str(path),
            "in_ch": target_in_ch,
            "zero_init_expanded": zero_expanded,
            "input_norm": eff_norm,
        }

    # 2. Nestor ResNet3D-50 + FPN (`nestor_d`, `nestor_d1`)
    if is_nestor_resnet_sd(sd):
        stem_key = "backbone.conv1.weight"
        ckpt_in_ch = int(sd[stem_key].shape[1])
        target_in_ch = ckpt_in_ch if in_ch is None else int(in_ch)
        if target_in_ch not in (1, 2):
            raise ValueError(f"Unsupported in_ch={target_in_ch}; expected 1 or 2")
        zero_expanded = False
        sd_full = dict(sd)
        if target_in_ch != ckpt_in_ch:
            sd_full[stem_key] = expand_conv3d_in_ch_zero_init(sd_full[stem_key], target_in_ch)
            zero_expanded = True
        mdl = NestorResNet3DFPN(pad_xy=pad_xy_resnet, in_ch=target_in_ch)
        # Safetensors omits PyTorch's non-inference `num_batches_tracked` counters (56 BN layers).
        for k, v in mdl.state_dict().items():
            if k.endswith(".num_batches_tracked") and k not in sd_full:
                sd_full[k] = torch.zeros_like(v)
        mdl.load_state_dict(sd_full, strict=strict)
        mdl.to(device).eval()
        st_norm = st_meta.get("input_norm")
        eff_norm = (
            "dual_mad_raw200"
            if (target_in_ch == 2 and (zero_expanded or not st_norm or st_norm == "fast_mad"))
            else str(st_norm or ("dual_mad_raw200" if target_in_ch == 2 else "fast_mad"))
        )
        meta_out: dict[str, Any] = {
            "arch": "nestor_resnet3d50_fpn",
            "path": str(path),
            "in_ch": target_in_ch,
            "zero_init_expanded": zero_expanded,
            "input_norm": eff_norm,
        }
        if st_meta:
            meta_out["safetensors_metadata"] = st_meta
        return mdl, meta_out

    # 3. Nestor 7-stage deep hybrid U-Net (`nestor_a`)
    if is_nestor_hybrid7_sd(sd):
        stem_key = "depth_fusion.features.0.weight"
        ckpt_in_ch = int(sd[stem_key].shape[1]) if stem_key in sd else 1
        target_in_ch = ckpt_in_ch if in_ch is None else int(in_ch)
        if target_in_ch not in (1, 2):
            raise ValueError(f"Unsupported in_ch={target_in_ch}; expected 1 or 2")
        zero_expanded = False
        sd_use = _expand_all_modules_aliases(sd)
        if target_in_ch != ckpt_in_ch:
            sd_use = dict(sd_use)
            sd_use[stem_key] = expand_conv3d_in_ch_zero_init(sd_use[stem_key], target_in_ch)
            zero_expanded = True
        inner = Local3DStem2DUNet(
            input_depth=17,
            stem_channels=16,
            features_per_stage=(32, 64, 128, 256, 320, 320, 320),
            n_blocks_per_stage=(1, 3, 4, 6, 6, 6, 6),
            strides=(1, 2, 2, 2, 2, 2, 2),
            in_ch=target_in_ch,
        )
        inner.load_state_dict(sd_use, strict=strict)
        mdl = PaddedLocal3DStem2DUNet(inner, pad_xy=pad_xy_hybrid7, divisibility=64)
        mdl.to(device).eval()
        st_norm = st_meta.get("input_norm")
        eff_norm = (
            "dual_mad_raw200"
            if (target_in_ch == 2 and (zero_expanded or not st_norm or st_norm == "fast_mad"))
            else str(st_norm or ("dual_mad_raw200" if target_in_ch == 2 else "fast_mad"))
        )
        meta_out = {
            "arch": "nestor_hybrid7_unet",
            "path": str(path),
            "in_ch": target_in_ch,
            "zero_init_expanded": zero_expanded,
            "input_norm": eff_norm,
        }
        if st_meta:
            meta_out["safetensors_metadata"] = st_meta
        return mdl, meta_out

    # 4. Standard 6-stage MIT `Local3DStem2DUNet` (including KALAMOS S 264-key remap)
    mdl, meta = load_koine_planar(path, device=device, input_depth=17, in_ch=in_ch, strict=strict)
    mdl.eval()
    meta_out = dict(meta)
    meta_out.setdefault("arch", "koine_6stage_unet")
    meta_out.setdefault("path", str(path))
    return mdl, meta_out


__all__ = [
    "NestorResNet3DFPN",
    "PaddedLocal3DStem2DUNet",
    "is_nestor_hybrid7_sd",
    "is_nestor_resnet_sd",
    "load_any_compliant_backbone",
]
