"""Standalone MIT Local3DStem2DUNet (508-key Koine architecture) & unified loader.

Zero dependency on `ScrollPrize/villa` or `dynamic_network_architectures`.
Bit-exact state-dict compatibility (`strict=True`, 508 keys, 34,546,498 unique
parameters) with MIT-licensed public checkpoints:
  - `ruiconte/argus-v3` (`argus-v3.pth`)
  - `domenicor046/reader-v3` (`reader-v3.pth`)
  - `domenicor046/reader-v4` (`reader-v4.pth` — auto-strips `config["loss"]["terms"]`)
  - `evilaliv3/rectina` (`m4/ckpt_020000.pth`, `m5/ckpt_040000.pth`, `m6/ckpt_020000.pth`)
  - `domenicor046/scribble-pu` (`reader-pu-bhand.pth`)
  - `scrollprize/ink_9um` (`step-075000.pth`)
  - `AndreasHad04/kalamos` KALAMOS S (`kalamos_s_a.safetensors`, `kalamos_s_b.safetensors`)
    via deterministic 264 -> 508 key remapping.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from vesuvius3d.contracts import ReaderSpec, SlabOutput

KOINE_STATE_DICT_CANDIDATES: tuple[str, ...] = (
    "ema_model",
    "ema_state_dict",
    "state_dict",
    "model_state_dict",
    "model",
)

KOINE_PRESET_SPECS: dict[str, ReaderSpec] = {
    "argus-v3": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
    "reader-v3": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
    "reader-v4": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
    "rectina-m6": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
    "rectina-m4": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
    "scribble-pu-bhand": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
    "scribble-pu-deconly": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
    "kalamos-s": ReaderSpec(
        arch="koine_3d_stem_2d",
        input_layers=17,
        # Empirically verified on held-out PHerc1447 w058/w060 (reader-bakeoff-v0):
        # 1. verso_to_recto achieves 0.8324 mean AUC (vs 0.4947 random noise for recto_to_verso).
        # 2. Raw background probability sits at ~0.25 (soup of ls=0.5 argus-v3 + rectina-m6),
        #    so label_smoothing=0.5 recalibration is REQUIRED before cross-reader ensembling!
        layer_order="verso_to_recto",
        norm_mode="robust_mad_valid",
        default_tile=384,
        tile_divisibility=32,
        outputs_dz=False,
        outputs_polarity=False,
        label_smoothing=0.5,
    ),
}


# --------------------------------------------------------------------------- Architecture (508 keys)


class _ConvDropoutNormReLU2d(nn.Module):
    """Matches dynamic_network_architectures ConvDropoutNormReLU (including all_modules aliases)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        conv_bias: bool = True,
        use_norm: bool = True,
        use_nonlin: bool = True,
    ) -> None:
        super().__init__()
        ops: list[nn.Module] = []
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            dilation=1,
            bias=conv_bias,
        )
        ops.append(self.conv)
        if use_norm:
            self.norm = nn.InstanceNorm2d(out_channels, eps=1e-5, affine=True)
            ops.append(self.norm)
        if use_nonlin:
            self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)


class _StackedConvBlocks2d(nn.Module):
    def __init__(
        self,
        num_convs: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        initial_stride: int = 1,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        convs = [
            _ConvDropoutNormReLU2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=initial_stride,
                conv_bias=conv_bias,
                use_norm=True,
                use_nonlin=True,
            )
        ]
        for _ in range(1, num_convs):
            convs.append(
                _ConvDropoutNormReLU2d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    conv_bias=conv_bias,
                    use_norm=True,
                    use_nonlin=True,
                )
            )
        self.convs = nn.Sequential(*convs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _BasicBlockD2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = _ConvDropoutNormReLU2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            conv_bias=conv_bias,
            use_norm=True,
            use_nonlin=True,
        )
        self.conv2 = _ConvDropoutNormReLU2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            conv_bias=conv_bias,
            use_norm=True,
            use_nonlin=False,
        )
        self.nonlin2 = nn.LeakyReLU(negative_slope=1e-2, inplace=True)

        has_stride = stride != 1
        requires_proj = in_channels != out_channels
        if has_stride or requires_proj:
            ops: list[nn.Module] = []
            if has_stride:
                ops.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            if requires_proj:
                ops.append(
                    _ConvDropoutNormReLU2d(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        stride=1,
                        conv_bias=False,
                        use_norm=True,
                        use_nonlin=False,
                    )
                )
            self.skip: nn.Module | None = nn.Sequential(*ops)
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.skip is None else self.skip(x)
        return self.nonlin2(self.conv2(self.conv1(x)) + residual)


class _StackedResidualBlocks2d(nn.Module):
    def __init__(
        self,
        n_blocks: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        initial_stride: int = 1,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        blocks = [
            _BasicBlockD2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=initial_stride,
                conv_bias=conv_bias,
            )
        ]
        for _ in range(1, n_blocks):
            blocks.append(
                _BasicBlockD2d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    conv_bias=conv_bias,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _ResEncoder2d(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        kernel_size: int = 3,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.stem = _StackedConvBlocks2d(
            num_convs=1,
            in_channels=in_channels,
            out_channels=features_per_stage[0],
            kernel_size=kernel_size,
            initial_stride=1,
            conv_bias=conv_bias,
        )
        cur_ch = features_per_stage[0]
        stages = []
        for f, nb, st in zip(features_per_stage, n_blocks_per_stage, strides):
            stages.append(
                _StackedResidualBlocks2d(
                    n_blocks=nb,
                    in_channels=cur_ch,
                    out_channels=f,
                    kernel_size=kernel_size,
                    initial_stride=st,
                    conv_bias=conv_bias,
                )
            )
            cur_ch = f
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class _ConvDecoder2d(nn.Module):
    def __init__(
        self,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage: tuple[int, ...] = (1, 1, 1, 1, 1),
        kernel_size: int = 3,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        n_stages_enc = len(features_per_stage)
        stages = []
        transpconvs = []
        for s in range(1, n_stages_enc):
            in_below = features_per_stage[-s]
            out_skip = features_per_stage[-(s + 1)]
            st = strides[-s]
            transpconvs.append(
                nn.ConvTranspose2d(
                    in_below, out_skip, kernel_size=st, stride=st, bias=conv_bias
                )
            )
            stages.append(
                _StackedConvBlocks2d(
                    num_convs=n_conv_per_stage[s - 1],
                    in_channels=2 * out_skip,
                    out_channels=out_skip,
                    kernel_size=kernel_size,
                    initial_stride=1,
                    conv_bias=conv_bias,
                )
            )
        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)

    def forward(self, skips: list[torch.Tensor]) -> torch.Tensor:
        x = skips[-1]
        for s in range(len(self.stages)):
            x = self.transpconvs[s](x)
            x = torch.cat((x, skips[-(s + 2)]), dim=1)
            x = self.stages[s](x)
        return x


class _UNet2DMultiTaskBody(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder: tuple[int, ...] = (1, 1, 1, 1, 1),
    ) -> None:
        super().__init__()
        self.shared_encoder = _ResEncoder2d(
            in_channels=in_channels,
            features_per_stage=features_per_stage,
            n_blocks_per_stage=n_blocks_per_stage,
            strides=strides,
        )
        self.shared_decoder = _ConvDecoder2d(
            features_per_stage=features_per_stage,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage_decoder,
        )
        self.task_heads = nn.ModuleDict(
            {"ink": nn.Conv2d(features_per_stage[0], 1, kernel_size=1, bias=True)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self.shared_encoder(x)
        feats = self.shared_decoder(skips)
        return self.task_heads["ink"](feats)


class _LocalDepthFusionStem(nn.Module):
    def __init__(self, channels: int = 16, in_ch: int = 1) -> None:
        super().__init__()
        self.channels = int(channels)
        self.in_ch = int(in_ch)
        self.features = nn.Sequential(
            nn.Conv3d(self.in_ch, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, eps=1e-5, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(self.channels, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, eps=1e-5, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.attention_logits = nn.Conv3d(self.channels, 1, kernel_size=1)

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        feats = self.features(image_bczyx)
        weights = torch.softmax(self.attention_logits(feats).float(), dim=2)
        attn_pooled = (feats * weights.to(feats.dtype)).sum(dim=2)
        max_pooled = feats.amax(dim=2)
        return torch.cat([attn_pooled, max_pooled], dim=1)


class Local3DStem2DUNet(nn.Module):
    """Standalone MIT Local3DStem2DUNet (508 state-dict keys, 34.55M unique params).

    Input: `(B, in_ch, K, H, W)` normalized CT layers (`in_ch=1` `fast_mad` or `in_ch=2`
    `[fast_mad, raw_ct200]`; default `K = 17`, `H, W` multiples of 32).
    Output: `(B, 1, H, W)` raw ink logits.
    """

    def __init__(
        self,
        input_depth: int = 17,
        stem_channels: int = 16,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder: tuple[int, ...] | None = None,
        in_ch: int = 1,
    ) -> None:
        super().__init__()
        self.input_depth = int(input_depth)
        self.stem_channels = int(stem_channels)
        self.in_ch = int(in_ch)
        if n_conv_per_stage_decoder is None:
            n_conv_per_stage_decoder = tuple(1 for _ in range(len(features_per_stage) - 1))
        self.network = _UNet2DMultiTaskBody(
            in_channels=2 * int(stem_channels),
            features_per_stage=features_per_stage,
            n_blocks_per_stage=n_blocks_per_stage,
            strides=strides,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
        )
        self.depth_fusion = _LocalDepthFusionStem(channels=int(stem_channels), in_ch=self.in_ch)

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        if image_bczyx.ndim == 4:
            image_bczyx = image_bczyx.unsqueeze(1)
        if image_bczyx.ndim != 5 or image_bczyx.shape[1] != self.in_ch:
            raise ValueError(
                f"Local3DStem2DUNet(in_ch={self.in_ch}) expected (B, {self.in_ch}, K, H, W), got {tuple(image_bczyx.shape)}"
            )
        fused = self.depth_fusion(image_bczyx)
        return self.network(fused)

    def forward_with_witness(
        self,
        image_bczyx: torch.Tensor,
        z_lo: int = 5,
        z_hi: int = 12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full 17-slice read + central-7-slice (`+-27 um`) single-sheet witness reusing 3D stem features."""
        if image_bczyx.ndim == 4:
            image_bczyx = image_bczyx.unsqueeze(1)
        if image_bczyx.ndim != 5 or image_bczyx.shape[1] != self.in_ch:
            raise ValueError(
                f"Local3DStem2DUNet(in_ch={self.in_ch}) expected (B, {self.in_ch}, K, H, W), got {tuple(image_bczyx.shape)}"
            )
        feats = self.depth_fusion.features(image_bczyx)
        att = self.depth_fusion.attention_logits(feats)
        w_full = torch.softmax(att.float(), dim=2).to(feats.dtype)
        fused_full = torch.cat([(feats * w_full).sum(dim=2), feats.amax(dim=2)], dim=1)
        fc = feats[:, :, int(z_lo) : int(z_hi)]
        ac = att[:, :, int(z_lo) : int(z_hi)]
        w_cen = torch.softmax(ac.float(), dim=2).to(feats.dtype)
        fused_cen = torch.cat([(fc * w_cen).sum(dim=2), fc.amax(dim=2)], dim=1)
        out = self.network(torch.cat([fused_full, fused_cen], dim=0))
        logit_full, logit_cen = out.chunk(2, dim=0)
        return logit_full, logit_cen


def count_unique_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Count unique parameters, deduplicating shared `all_modules` aliases."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if trainable_only and not p.requires_grad:
            continue
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total += p.numel()
    return total


# --------------------------------------------------------------------------- Checkpoint utilities


def sanitize_koine_config(ckpt_or_cfg: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip Reader V4's training-only `config['loss']['terms']` entry cleanly."""
    if not isinstance(ckpt_or_cfg, dict):
        return None
    cfg = copy.deepcopy(ckpt_or_cfg.get("config", ckpt_or_cfg))
    if isinstance(cfg, dict) and isinstance(cfg.get("loss"), dict) and "terms" in cfg["loss"]:
        cfg["loss"] = {"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0}
    return cfg


def _strip_key_prefixes(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix) :]
                    changed = True
        out[nk] = v
    return out


def _expand_all_modules_aliases(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Synthesize dynamic_network_architectures `all_modules.{0,1}` alias keys if absent."""
    out = dict(sd)
    for k, v in list(sd.items()):
        if ".conv." in k:
            alias = k.replace(".conv.", ".all_modules.0.")
            out.setdefault(alias, v)
        elif ".norm." in k:
            alias = k.replace(".norm.", ".all_modules.1.")
            out.setdefault(alias, v)
    return out


def remap_kalamos_planar_state_dict(
    sd: dict[str, torch.Tensor],
    features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
    n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
    strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
) -> dict[str, torch.Tensor]:
    """Remap KALAMOS S `PlanarNet` (264 keys) into exact 508-key `Local3DStem2DUNet` state dict."""
    mapped: dict[str, torch.Tensor] = {}

    def _put_conv_norm(dst_prefix: str, src_conv: str, src_norm: str, has_bias: bool = True) -> None:
        w = sd[f"{src_conv}.weight"]
        nw = sd[f"{src_norm}.weight"]
        nb = sd[f"{src_norm}.bias"]
        mapped[f"{dst_prefix}.conv.weight"] = w
        mapped[f"{dst_prefix}.all_modules.0.weight"] = w
        if has_bias and f"{src_conv}.bias" in sd:
            b = sd[f"{src_conv}.bias"]
            mapped[f"{dst_prefix}.conv.bias"] = b
            mapped[f"{dst_prefix}.all_modules.0.bias"] = b
        mapped[f"{dst_prefix}.norm.weight"] = nw
        mapped[f"{dst_prefix}.norm.bias"] = nb
        mapped[f"{dst_prefix}.all_modules.1.weight"] = nw
        mapped[f"{dst_prefix}.all_modules.1.bias"] = nb

    # 3D depth-fusion stem
    mapped["depth_fusion.features.0.weight"] = sd["entry.0.weight"]
    mapped["depth_fusion.features.1.weight"] = sd["entry.1.weight"]
    mapped["depth_fusion.features.1.bias"] = sd["entry.1.bias"]
    mapped["depth_fusion.features.3.weight"] = sd["entry.3.weight"]
    mapped["depth_fusion.features.4.weight"] = sd["entry.4.weight"]
    mapped["depth_fusion.features.4.bias"] = sd["entry.4.bias"]
    mapped["depth_fusion.attention_logits.weight"] = sd["depth.weight"]
    mapped["depth_fusion.attention_logits.bias"] = sd["depth.bias"]

    # 2D encoder stem
    _put_conv_norm("network.shared_encoder.stem.convs.0", "stem.0", "stem.1", has_bias=True)

    # 2D encoder residual stages
    prev_ch = features_per_stage[0]
    for s_idx, (f, nb, st) in enumerate(zip(features_per_stage, n_blocks_per_stage, strides)):
        for b_idx in range(nb):
            src_b = f"enc.{s_idx}.{b_idx}"
            dst_b = f"network.shared_encoder.stages.{s_idx}.blocks.{b_idx}"
            _put_conv_norm(f"{dst_b}.conv1", f"{src_b}.body.0.0", f"{src_b}.body.0.1", has_bias=True)
            _put_conv_norm(f"{dst_b}.conv2", f"{src_b}.body.1.0", f"{src_b}.body.1.1", has_bias=True)
            in_ch = prev_ch if b_idx == 0 else f
            stride_b = st if b_idx == 0 else 1
            if in_ch != f:
                # KALAMOS skip: [AvgPool2d] + Conv2d(1x1, bias=False) + InstanceNorm2d
                idx_conv = 1 if stride_b != 1 else 0
                idx_norm = idx_conv + 1
                dst_skip_idx = 1 if stride_b != 1 else 0
                _put_conv_norm(
                    f"{dst_b}.skip.{dst_skip_idx}",
                    f"{src_b}.skip.{idx_conv}",
                    f"{src_b}.skip.{idx_norm}",
                    has_bias=False,
                )
        prev_ch = f

    # 2D decoder stages
    for s_idx in range(len(features_per_stage) - 1):
        mapped[f"network.shared_decoder.transpconvs.{s_idx}.weight"] = sd[f"up.{s_idx}.weight"]
        mapped[f"network.shared_decoder.transpconvs.{s_idx}.bias"] = sd[f"up.{s_idx}.bias"]
        _put_conv_norm(
            f"network.shared_decoder.stages.{s_idx}.convs.0",
            f"dec.{s_idx}.0",
            f"dec.{s_idx}.1",
            has_bias=True,
        )

    # Task head
    mapped["network.task_heads.ink.weight"] = sd["head.weight"]
    mapped["network.task_heads.ink.bias"] = sd["head.bias"]
    return mapped


def _extract_raw_state_dict(raw_obj: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    meta: dict[str, Any] = {}
    if isinstance(raw_obj, dict):
        if "config" in raw_obj:
            meta["config"] = sanitize_koine_config(raw_obj)
        for key in KOINE_STATE_DICT_CANDIDATES:
            cand = raw_obj.get(key)
            if isinstance(cand, dict) and cand and all(isinstance(v, torch.Tensor) for v in cand.values()):
                meta["selected_weight_key"] = key
                return _strip_key_prefixes(cand), meta
        if raw_obj and all(isinstance(v, torch.Tensor) for v in raw_obj.values()):
            meta["selected_weight_key"] = "root"
            return _strip_key_prefixes(raw_obj), meta
    raise ValueError("Could not extract a valid tensor state_dict from checkpoint")


def expand_conv3d_in_ch_zero_init(weight: torch.Tensor, target_in_ch: int) -> torch.Tensor:
    """Zero-init expand a Conv3d weight `(C_out, C_in, kD, kH, kW)` to `target_in_ch` channels.

    Guarantees exact `0.000` step-0 output equivalence vs the pretrained 1-ch checkpoint for ANY
    auxiliary channel values while allowing clean non-zero gradients on channel 1 from step 1.
    """
    if weight.ndim != 5:
        raise ValueError(f"Expected 5D Conv3d weight, got shape {tuple(weight.shape)}")
    src_in_ch = int(weight.shape[1])
    dst_in_ch = int(target_in_ch)
    if dst_in_ch == src_in_ch:
        return weight
    if dst_in_ch < src_in_ch:
        raise ValueError(
            f"Refusing to shrink Conv3d input channels from {src_in_ch} to {dst_in_ch} (would drop trained weights)"
        )
    out = torch.zeros(
        (weight.shape[0], dst_in_ch, weight.shape[2], weight.shape[3], weight.shape[4]),
        dtype=weight.dtype,
        device=weight.device,
    )
    out[:, :src_in_ch].copy_(weight)
    return out


def read_safetensors_metadata(path: Path) -> dict[str, str]:
    """Read optional string header `__metadata__` from a `.safetensors` file."""
    try:
        from safetensors import safe_open
    except ImportError:
        return {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        md = f.metadata()
        return dict(md) if md else {}


def load_koine_planar(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    input_depth: int = 17,
    stem_channels: int = 16,
    in_ch: int | None = None,
    strict: bool = True,
) -> tuple[Local3DStem2DUNet, dict[str, Any]]:
    """Unified loader for Argus V3, Reader V3/V4, Rectina M4/M5/M6, ScribblePU, ink_9um & KALAMOS S.

    Auto-detects 1-ch (`fast_mad`) and 2-ch (`dual_mad_raw200`) checkpoints from both tensor shapes
    and safetensors metadata. Passing `in_ch=2` on a 1-ch pretrained checkpoint zero-initializes
    channel 1 for exact `0.000` step-0 output equivalence.
    """
    path = Path(ckpt_path)
    st_meta: dict[str, str] = {}
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading `.safetensors` checkpoints (e.g. KALAMOS S) requires `safetensors`."
            ) from exc
        raw_obj: Any = load_file(str(path), device="cpu")
        st_meta = read_safetensors_metadata(path)
    else:
        raw_obj = torch.load(str(path), map_location="cpu", weights_only=False)

    sd, meta = _extract_raw_state_dict(raw_obj)
    if "entry.0.weight" in sd and "head.weight" in sd:
        sd = remap_kalamos_planar_state_dict(sd)
        meta["format"] = "kalamos_s_remapped"
    else:
        sd = _expand_all_modules_aliases(sd)
        meta["format"] = "koine_508"

    stem_key = "depth_fusion.features.0.weight"
    ckpt_in_ch = int(sd[stem_key].shape[1]) if stem_key in sd else 1
    target_in_ch = ckpt_in_ch if in_ch is None else int(in_ch)
    if target_in_ch not in (1, 2):
        raise ValueError(f"Unsupported in_ch={target_in_ch}; expected 1 or 2")
    zero_expanded = False
    if target_in_ch != ckpt_in_ch:
        if stem_key not in sd:
            raise KeyError(f"Cannot expand input channels: missing {stem_key!r} in {path}")
        sd = dict(sd)
        sd[stem_key] = expand_conv3d_in_ch_zero_init(sd[stem_key], target_in_ch)
        zero_expanded = True

    model = Local3DStem2DUNet(input_depth=input_depth, stem_channels=stem_channels, in_ch=target_in_ch)
    model.load_state_dict(sd, strict=strict)
    model.to(device).eval()

    meta["in_ch"] = target_in_ch
    meta["zero_init_expanded"] = zero_expanded
    if target_in_ch == 2:
        st_norm = st_meta.get("input_norm")
        meta["input_norm"] = (
            "dual_mad_raw200" if (zero_expanded or not st_norm or st_norm == "fast_mad") else str(st_norm)
        )
    else:
        meta["input_norm"] = str(st_meta.get("input_norm") or "fast_mad")
    if st_meta:
        meta["safetensors_metadata"] = st_meta
    return model, meta


# --------------------------------------------------------------------------- Normalization & Calibration


def fast_mad(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    nb: int = 2048,
    min_valid: int = 2000,
    zero_invalid: bool = True,
) -> torch.Tensor:
    """Batched GPU/CPU histogram robust-MAD normalization matching `villa` & `yupengtang`.

    Computes per-sample `[p1, p99]` clamp, median, and `1.4826 * MAD` strictly
    over `valid` voxels (`valid` defaults to `x > 0`), optionally setting invalid voxels
    to `0.0` (when `zero_invalid=True`; pass `zero_invalid=False` to preserve inpainted
    boundary values while still computing statistics strictly from observed valid voxels!)
    and zeroing out tiles with fewer than `min_valid` valid voxels.

    Args:
        x: `(N, K, H, W)` or `(N, C, K, H, W)` float tensor in `[0, 255]`.
        valid: Optional bool mask broadcastable to `x`. Defaults to `x > 0`.
        nb: Histogram bin count across `[0, 256)` (2048 = 1/8 grey level; 256 for exact uint8).
        min_valid: Minimum valid voxels per batch item to avoid noisy scaling.
    """
    orig_shape = x.shape
    if x.ndim == 5:
        n_b, c_ch = x.shape[0], x.shape[1]
        x_flat = x.reshape(n_b * c_ch, -1)
        if valid is None:
            v_flat = x_flat > 0
        else:
            v_b = valid.expand_as(x) if valid.shape != x.shape else valid
            v_flat = v_b.bool().reshape(n_b * c_ch, -1)
    elif x.ndim == 4:
        x_flat = x.reshape(x.shape[0], -1)
        if valid is None:
            v_flat = x_flat > 0
        else:
            v_b = valid.expand_as(x) if valid.shape != x.shape else valid
            v_flat = v_b.bool().reshape(x.shape[0], -1)
    else:
        raise ValueError(f"fast_mad expects 4D or 5D tensor, got shape {tuple(x.shape)}")

    xf = x_flat.float()
    n_items = xf.shape[0]
    bw = 256.0 / float(nb)
    dev = xf.device

    bin_idx = (xf / bw).long().clamp(0, nb - 1)
    row_offsets = (nb * torch.arange(n_items, device=dev, dtype=torch.long)).unsqueeze(1)
    flat_bins = (bin_idx + row_offsets)[v_flat]
    hist = torch.bincount(flat_bins, minlength=n_items * nb).view(n_items, nb).to(torch.float64)
    counts = hist.sum(dim=1, keepdim=True)
    cdf = hist.cumsum(dim=1)

    def _quantile(frac: float) -> torch.Tensor:
        target = frac * counts
        idx = torch.searchsorted(cdf, target).clamp(max=nb - 1)
        prev = cdf.gather(1, idx) - hist.gather(1, idx)
        step = ((target - prev) / hist.gather(1, idx).clamp_min(1.0)).clamp(0.0, 1.0)
        return (idx.to(torch.float64) + step) * bw

    lo = _quantile(0.01)
    hi = _quantile(0.99)
    med = _quantile(0.50)

    centers = (torch.arange(nb, device=dev, dtype=torch.float64) + 0.5) * bw
    dists = (centers.unsqueeze(0) - med).abs()
    order = dists.argsort(dim=1)
    sorted_cdf = hist.gather(1, order).cumsum(dim=1)
    mad_idx = torch.searchsorted(sorted_cdf, 0.50 * counts).clamp(max=nb - 1)
    mad = 1.4826 * dists.gather(1, order).gather(1, mad_idx)

    lo_f = lo.float()
    hi_f = hi.float()
    med_f = med.float()
    mad_f = mad.float()

    clipped = torch.minimum(torch.maximum(xf, lo_f), hi_f)
    # Fallback to valid-voxel std when MAD collapses on near-constant tiles (fp16 safety)
    valid_f = v_flat.float()
    cnt_f = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_c = (clipped * valid_f).sum(dim=1, keepdim=True) / cnt_f
    var_c = (((clipped - mean_c) ** 2) * valid_f).sum(dim=1, keepdim=True) / cnt_f
    std_f = var_c.sqrt().clamp_min(1.0)
    scale_f = torch.where(mad_f >= 1e-2, mad_f, std_f)

    scaled = ((clipped - med_f) / scale_f).clamp(-20.0, 20.0)
    normed = torch.where(v_flat, scaled, torch.zeros_like(xf)) if zero_invalid else scaled
    enough = (counts.squeeze(1) >= float(min_valid)).float().unsqueeze(1)
    return (normed * enough).view(orig_shape).to(x.dtype)


def build_dual_mad_raw200_tensor(
    raw_ct: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    nb: int = 2048,
    min_valid: int = 500,
    inpaint_iters: int = 6,
    return_inpainted: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Canonical single-source-of-truth `[fast_mad, raw_ct200]` float32 input builder.

    Guarantees bit-exact normalization parity across training (`train_nestor_af_lpai.py`),
    offline GT-mesh oracle (`eval_w18_reader_oracle_lpai.py`), and production `PeelFirst`
    (`peel_first_3d.py:701-702,1447`):
      1. `inpainted = inpaint_invalid_slab_gpu(raw_ct, valid_mask, iters=6)`
      2. `ch0 = fast_mad(inpainted, valid_mask, nb=2048, min_valid=500, zero_invalid=False)`
      3. `ch1 = inpainted.float().clamp(0.0, 200.0) / 255.0`

    Args:
        raw_ct: `(D, H, W)`, `(B, D, H, W)`, or `(B, 1, D, H, W)` raw `[0, 255]` CT tensor.
        valid_mask: Optional bool mask broadcastable to `raw_ct`. Defaults to `raw_ct > 0`.
        nb: Histogram bins for `fast_mad` (2048 matches `PeelFirst`).
        min_valid: Minimum observed valid voxels for `fast_mad` (500 matches `PeelFirst`).
        inpaint_iters: Iterative invalid-border inpainting passes (6 matches `PeelFirst`).
        return_inpainted: If True, also return the float32 inpainted raw `[0, 255]` CT tensor.

    Returns:
        `(2, D, H, W)` float32 tensor if input was 3D, else `(B, 2, D, H, W)` float32 tensor
        (or `(dual, inpainted)` when `return_inpainted=True`).
    """
    from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu

    was_3d = raw_ct.ndim == 3
    if was_3d:
        raw_4d = raw_ct.float().unsqueeze(0)
        if valid_mask is None:
            val_4d = raw_4d > 0.0
        else:
            v = valid_mask.bool()
            if v.ndim == 2:
                v = v.unsqueeze(0).expand_as(raw_ct)
            val_4d = v.unsqueeze(0)
    elif raw_ct.ndim == 4:
        raw_4d = raw_ct.float()
        if valid_mask is None:
            val_4d = raw_4d > 0.0
        else:
            v = valid_mask.bool()
            val_4d = v[:, None].expand_as(raw_4d) if v.ndim == 3 else v
    elif raw_ct.ndim == 5 and raw_ct.shape[1] == 1:
        raw_4d = raw_ct[:, 0].float()
        if valid_mask is None:
            val_4d = raw_4d > 0.0
        else:
            v = valid_mask.bool()
            if v.ndim == 5:
                v = v[:, 0]
            val_4d = v[:, None].expand_as(raw_4d) if v.ndim == 3 else v
    else:
        raise ValueError(f"build_dual_mad_raw200_tensor expects 3D/4D/(B,1,D,H,W), got {tuple(raw_ct.shape)}")

    inpainted = inpaint_invalid_slab_gpu(raw_4d, val_4d, iters=int(inpaint_iters)).float()
    ch0 = fast_mad(inpainted, val_4d, nb=int(nb), min_valid=int(min_valid), zero_invalid=False).float()
    ch1 = inpainted.clamp(0.0, 200.0).div(255.0)
    dual_5d = torch.stack((ch0, ch1), dim=1)  # (B, 2, D, H, W)
    if was_3d:
        dual_out = dual_5d[0]
        inp_out = inpainted[0]
    else:
        dual_out = dual_5d
        inp_out = inpainted
    if return_inpainted:
        return dual_out, inp_out
    return dual_out


def build_raw_ct200_tensor(
    raw_ct: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    inpaint_iters: int = 6,
) -> torch.Tensor:
    """Canonical single-source-of-truth `raw_ct200` (`in_ch=1`) float32 input builder.

    Matches `peel_first_3d.py`, `eval_w18_reader_oracle_lpai.py`, and channel 1 of
    `build_dual_mad_raw200_tensor` bit-for-bit:
      `inpaint_invalid_slab_gpu(raw_ct, valid_mask, iters=6).float().clamp(0.0, 200.0) / 255.0`

    Args:
        raw_ct: `(D, H, W)`, `(B, D, H, W)`, or `(B, 1, D, H, W)` raw `[0, 255]` CT tensor.
        valid_mask: Optional bool mask broadcastable to `raw_ct`. Defaults to `raw_ct > 0`.
        inpaint_iters: Iterative invalid-border inpainting passes (6 matches `PeelFirst`).

    Returns:
        `(1, D, H, W)` float32 tensor if input was 3D, else `(B, 1, D, H, W)` float32 tensor.
    """
    from vesuvius3d.readers.koine_autofocus import inpaint_invalid_slab_gpu

    was_3d = raw_ct.ndim == 3
    if was_3d:
        raw_4d = raw_ct.float().unsqueeze(0)
        if valid_mask is None:
            val_4d = raw_4d > 0.0
        else:
            v = valid_mask.bool()
            if v.ndim == 2:
                v = v.unsqueeze(0).expand_as(raw_ct)
            val_4d = v.unsqueeze(0)
    elif raw_ct.ndim == 4:
        raw_4d = raw_ct.float()
        if valid_mask is None:
            val_4d = raw_4d > 0.0
        else:
            v = valid_mask.bool()
            val_4d = v[:, None].expand_as(raw_4d) if v.ndim == 3 else v
    elif raw_ct.ndim == 5 and raw_ct.shape[1] == 1:
        raw_4d = raw_ct[:, 0].float()
        if valid_mask is None:
            val_4d = raw_4d > 0.0
        else:
            v = valid_mask.bool()
            if v.ndim == 5:
                v = v[:, 0]
            val_4d = v[:, None].expand_as(raw_4d) if v.ndim == 3 else v
    else:
        raise ValueError(f"build_raw_ct200_tensor expects 3D/4D/(B,1,D,H,W), got {tuple(raw_ct.shape)}")

    inpainted = inpaint_invalid_slab_gpu(raw_4d, val_4d, iters=int(inpaint_iters)).float()
    raw200 = inpainted.clamp(0.0, 200.0).div(255.0).unsqueeze(1)  # (B, 1, D, H, W)
    return raw200[0] if was_3d else raw200


def recalibrate_label_smoothed_prob(
    prob: torch.Tensor,
    label_smoothing: float = 0.5,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Undo BCE label smoothing (`ls=0.5` maps `[0,1] -> [0.25, 0.75]`) WITHOUT destroying ranking!

    IMPORTANT EMPIRICAL FINDING (Track R1 `bakeoff-r1-calibrated` on `PHerc1447`):
    Hard clamping `(prob - 0.25) / 0.5` to `eps` collapses EVERY pixel with `prob <= 0.25`
    (the entire lower 35% of the ROC curve on `KALAMOS S`!) to a single constant `eps`,
    costing `-0.0157` AUC on `w060` (`0.8022 -> 0.7865`) and `-0.0086` on `w058` (`0.8627 -> 0.8541`)!

    Fix: exact strictly-monotonic piecewise linear rescaling on `(0, 1)`:
      - `[0, floor]`       -> `[eps, floor_out]`   (tiny positive tail `floor_out = 2*eps`, strictly increasing -> ZERO AUC tie-collapse!)
      - `[floor, 1-floor]` -> `[floor_out, 1-floor_out]` (exact linear `ls=0.5` recalibration onto `[0, 1]`!)
      - `[1-floor, 1]`     -> `[1-floor_out, 1-eps]` (strictly increasing upper tail -> ZERO saturation tie-collapse!)
    """
    ls = float(label_smoothing)
    if ls <= 0.0:
        return prob.clamp(eps, 1.0 - eps)
    if ls >= 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {ls}")
    floor = 0.5 * ls
    ceil = 1.0 - floor
    span = 1.0 - ls
    p = prob.float().clamp(0.0, 1.0)
    # Keep tiny strictly-monotonic tail slopes below `floor` and above `ceil` (width `tail = 5*eps`,
    # matching exact `~eps` floor while preserving 100% of fp32 ranking order across `[0, 1]`!).
    tail = min(5.0 * eps, 0.02)
    y_lo = eps + tail
    y_hi = 1.0 - eps - tail
    mid = y_lo + ((p - floor) / span) * (y_hi - y_lo)
    low = eps + (p / max(floor, 1e-6)) * tail
    high = y_hi + ((p - ceil) / max(floor, 1e-6)) * tail
    out = torch.where(p < floor, low, torch.where(p > ceil, high, mid))
    return out.clamp(eps, 1.0 - eps).to(prob.dtype)


def recalibrate_label_smoothed_logit(
    logit: torch.Tensor,
    label_smoothing: float = 0.5,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Convert a label-smoothed model's raw logits to calibrated logits on `[0, 1]`.

    Uses a smooth exact inverse (`clamp_min/clamp_max` ONLY inside `logit` at `eps=1e-2`
    or soft temperature scaling `s * (logit - b)`? No — exact affine rescaling of probability
    with `eps=1e-3` avoids `hard_neg = 9.185` saturation spikes during training!).
    """
    p_cal = recalibrate_label_smoothed_prob(
        torch.sigmoid(logit.float()),
        label_smoothing=label_smoothing,
        eps=eps,
    )
    return torch.logit(p_cal, eps=eps).to(logit.dtype)


# --------------------------------------------------------------------------- SurfaceSlabReader Adapter


class KoinePlanarAdapter:
    """Wraps `Local3DStem2DUNet` under the unified `SurfaceSlabReader` protocol."""

    def __init__(
        self,
        model: Local3DStem2DUNet,
        spec: ReaderSpec | None = None,
        *,
        recalibrate_prob: bool = False,
        mad_bins: int = 2048,
        min_valid: int = 2000,
    ) -> None:
        self.model = model
        self.spec = spec or KOINE_PRESET_SPECS["rectina-m6"]
        self.recalibrate_prob = bool(recalibrate_prob)
        self.mad_bins = int(mad_bins)
        self.min_valid = int(min_valid)

    @torch.inference_mode()
    def predict_slab(
        self,
        raw_layers: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> SlabOutput:
        if raw_layers.ndim == 5:
            if raw_layers.shape[1] != 1:
                raise ValueError(f"KoinePlanarAdapter expects 1 channel, got {raw_layers.shape[1]}")
            raw_layers = raw_layers[:, 0]
        if raw_layers.shape[1] != self.spec.input_layers:
            raise ValueError(
                f"Expected {self.spec.input_layers} depth layers, got {raw_layers.shape[1]}"
            )
        normed = fast_mad(raw_layers, valid_mask, nb=self.mad_bins, min_valid=self.min_valid)
        use_bf16 = normed.device.type == "cuda"
        with torch.amp.autocast(device_type=normed.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logit = self.model(normed.unsqueeze(1)).squeeze(1).float()
        if self.recalibrate_prob and self.spec.label_smoothing > 0.0:
            prob = recalibrate_label_smoothed_prob(
                torch.sigmoid(logit), label_smoothing=self.spec.label_smoothing
            )
            logit = torch.logit(prob, eps=1e-4)
        else:
            prob = torch.sigmoid(logit)
        return SlabOutput(ink_prob=prob, ink_logit=logit, dz_layers=None, recto_logit=None)

    @torch.inference_mode()
    def predict_polarity(
        self,
        raw_layers: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        return None
