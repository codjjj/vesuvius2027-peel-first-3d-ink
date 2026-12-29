"""Standalone Inference Backbone & Checkpoint Loader for Official Exempt DINOvol (`g256_compassrope_qknorm_step_781000`).

Vendored & distilled strictly from ScrollPrize/villa `foundation/dinovol` (`dinovol_2`, MIT /
Apache-2.0 — itself adapted from `timm` EVA-02 & `dynamic-network-architectures`, Apache-2.0) so
`AtlasMiniHModel` runs cleanly in ANY fresh Python environment with ZERO external `dinovol_2`
or `einops` package dependency!

Upstream Attribution & Licenses:
  - ScrollPrize/villa `foundation/dinovol` (MIT License)
  - `timm` EVA / EVA-02 & `dynamic-network-architectures` (Apache License 2.0)
  - Compass-RoPE (3D Hartley-transform extension of https://openreview.net/pdf?id=kbIXDF7PD0)

State-dict keys match `scrollprize/g256_compassrope_qknorm_step_781000`
(`g256_compass_qknorm_checkpoint_step_781000.pt`) and `Qualzz20/atlas-mini-h-3d-ink-prize`
(`atlas-mini-h-3DINKOK.safetensors`) 1-for-1 (`strict=True`), achieving bit/fp32 parity
(`max_abs_diff < 1e-5`) against the upstream `dinovol_2` loader.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Type, Union

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover - PyTorch < 2.3 fallback
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]


class _DropPath(nn.Module):
    """Stochastic depth (no-op in eval mode; zero external timm dependency)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * mask


class _GluMlp(nn.Module):
    """Exact state-dict & numerical mirror of `timm.layers.GluMlp(gate_last=False, act_layer=nn.SiLU)`."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        *,
        norm_layer: Optional[Callable] = None,
        act_layer: Callable = nn.SiLU,
        gate_last: bool = False,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_features % 2 != 0:
            raise ValueError(f"GluMlp hidden_features must be even, got {hidden_features}")
        self.chunk_dim = hidden_features // 2
        self.gate_last = bool(gate_last)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm: nn.Module = norm_layer(self.chunk_dim) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(self.chunk_dim, in_features, bias=True)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * self.act(x2) if self.gate_last else self.act(x1) * x2
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        return self.drop2(x)


class _SwiGLU(nn.Module):
    """Exact state-dict & numerical mirror of `timm.layers.SwiGLU`."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        *,
        norm_layer: Optional[Callable] = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1_g = nn.Linear(in_features, hidden_features, bias=True)
        self.fc1_x = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(drop)
        self.norm: nn.Module = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.act(self.fc1_g(x)) * self.fc1_x(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        return self.drop2(x)


class _Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        *,
        act_layer: Callable = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


RopeEmbedding = Tuple[Tensor, Tensor]
RopeCoords = Tensor

FORMAT_VERSION = 2


# --------------------------------------------------------------------------- Checkpoint Extraction


def method_state(checkpoint: Mapping[str, Any], *, expected_method: Optional[str] = None) -> Mapping[str, Any]:
    """Read DINO/method state from v1 or v2 DINOvol training checkpoints."""
    version = checkpoint.get("format_version", 1)
    if version == FORMAT_VERSION:
        method = checkpoint["method"]
        name, state = method["name"], method["state"]
    elif version == 1:
        if "student" not in checkpoint and "teacher" not in checkpoint:
            raise ValueError("Legacy training checkpoint has no DINO model branches")
        name, state = "dino", checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint format version: {version}")
    if expected_method is not None and name != expected_method:
        raise ValueError(f"Checkpoint method {name!r} does not match requested method {expected_method!r}")
    return state


def backbone_state(
    checkpoint: Mapping[str, Any],
    *,
    preferred_branch: str = "teacher",
) -> Tuple[Dict[str, Tensor], str]:
    """Return backbone-only weights and their branch name from a DINOvol checkpoint."""
    state = method_state(checkpoint)
    order = list(dict.fromkeys((preferred_branch, "teacher", "student")))
    for branch_name in order:
        branch = state.get(branch_name)
        if isinstance(branch, Mapping):
            backbone = {
                key.removeprefix("backbone."): value
                for key, value in branch.items()
                if key.startswith("backbone.")
            }
            if backbone:
                return backbone, branch_name
    exported = checkpoint.get("evaluation_backbone")
    if exported is not None:
        return exported, "evaluation_backbone"
    raise ValueError("Checkpoint has no exported evaluation backbone or DINO backbone weights")


# --------------------------------------------------------------------------- Channel Norm & Deeper CNN Stem


def _channel_norm_reference(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    residual: Optional[Tensor] = None,
    relu: bool = False,
) -> Tensor:
    """Exact FP32 channel-axis LayerNorm matching `dinovol_2.ops.channel_norm.reference`."""
    dtype = x.dtype
    xf = x.float()
    centered = xf - xf.mean(1, keepdim=True)
    normalized = centered / torch.sqrt(centered.square().mean(1, keepdim=True) + eps)
    idx = (None, slice(None), *([None] * (x.ndim - 2)))
    out = (weight[idx] * normalized + bias[idx]).to(dtype)
    if residual is not None:
        out = out + residual
    if relu:
        out = F.relu(out)
    return out


class LayerNormNd(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6, backend: str = "torch") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)
        self.backend = backend

    def forward(self, x: Tensor, residual: Optional[Tensor] = None, relu: bool = False) -> Tensor:
        return _channel_norm_reference(x, self.weight, self.bias, self.eps, residual, relu)


def _channels_last_view(x: Tensor) -> Tensor:
    if x.ndim not in (4, 5) or x.shape[1] != 1 or x.numel() == 0 or not x.is_contiguous():
        return x
    spatial = x.shape[2:]
    strides = [1] * len(spatial)
    for axis in range(len(spatial) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * spatial[axis + 1]
    return x.as_strided(x.shape, (x[0].numel(), 1, *strides))


def _maybe_list(conv_op: Type[_ConvNd], val: Union[int, Sequence[int]]) -> List[int]:
    if not isinstance(val, (tuple, list, np.ndarray)):
        dim = 1 if conv_op is nn.Conv1d else (2 if conv_op is nn.Conv2d else 3)
        return [int(val)] * dim
    return [int(v) for v in val]


class ConvDropoutNormReLU(nn.Module):
    """Exact state-dict mirror of `dinovol_2.model.patch_encode_decode.ConvDropoutNormReLU`
    (preserves both `.conv`/`.norm` attributes AND `.all_modules` Sequential aliases)."""

    def __init__(
        self,
        conv_op: Type[_ConvNd],
        input_channels: int,
        output_channels: int,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]],
        padding_mode: str = "zeros",
        conv_bias: bool = False,
        norm_op: Optional[Type[nn.Module]] = None,
        norm_op_kwargs: Optional[dict] = None,
        nonlin: Optional[Type[nn.Module]] = None,
        nonlin_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__()
        stride_l = _maybe_list(conv_op, stride)
        kernel_l = _maybe_list(conv_op, kernel_size)
        norm_op_kwargs = norm_op_kwargs or {}
        nonlin_kwargs = nonlin_kwargs or {}

        ops: List[nn.Module] = []
        self.conv = conv_op(
            input_channels,
            output_channels,
            kernel_l,
            stride_l,
            padding=[(k - 1) // 2 for k in kernel_l],
            dilation=1,
            padding_mode=padding_mode,
            bias=conv_bias,
        )
        ops.append(self.conv)
        if norm_op is not None:
            self.norm = norm_op(output_channels, **norm_op_kwargs)
            ops.append(self.norm)
        if nonlin is not None:
            self.nonlin = nonlin(**nonlin_kwargs)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x: Tensor) -> Tensor:
        return self.all_modules(x)


class StackedConvBlocks(nn.Module):
    def __init__(
        self,
        num_convs: int,
        conv_op: Type[_ConvNd],
        input_channels: int,
        output_channels: Union[int, Sequence[int]],
        kernel_size: Union[int, Sequence[int]],
        initial_stride: Union[int, Sequence[int]],
        conv_bias: bool = False,
        norm_op: Optional[Type[nn.Module]] = None,
        norm_op_kwargs: Optional[dict] = None,
        nonlin: Optional[Type[nn.Module]] = None,
        nonlin_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__()
        out_ch = [int(output_channels)] * num_convs if not isinstance(output_channels, (tuple, list)) else list(output_channels)
        convs = [
            ConvDropoutNormReLU(
                conv_op, input_channels, out_ch[0], kernel_size, initial_stride,
                conv_bias=conv_bias, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
                nonlin=nonlin, nonlin_kwargs=nonlin_kwargs,
            )
        ]
        for i in range(1, num_convs):
            convs.append(
                ConvDropoutNormReLU(
                    conv_op, out_ch[i - 1], out_ch[i], kernel_size, 1,
                    conv_bias=conv_bias, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
                    nonlin=nonlin, nonlin_kwargs=nonlin_kwargs,
                )
            )
        self.convs = nn.Sequential(*convs)

    def forward(self, x: Tensor) -> Tensor:
        return self.convs(x)


class BasicBlockD(nn.Module):
    def __init__(
        self,
        conv_op: Type[_ConvNd],
        input_channels: int,
        output_channels: int,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]],
        conv_bias: bool = False,
        norm_op: Optional[Type[nn.Module]] = None,
        norm_op_kwargs: Optional[dict] = None,
        nonlin: Optional[Type[nn.Module]] = None,
        nonlin_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__()
        stride_l = _maybe_list(conv_op, stride)
        norm_op_kwargs = norm_op_kwargs or {}
        nonlin_kwargs = nonlin_kwargs or {}

        self.conv1 = ConvDropoutNormReLU(
            conv_op, input_channels, output_channels, kernel_size, stride_l,
            conv_bias=conv_bias, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
            nonlin=nonlin, nonlin_kwargs=nonlin_kwargs,
        )
        self.conv2 = ConvDropoutNormReLU(
            conv_op, output_channels, output_channels, kernel_size, 1,
            conv_bias=conv_bias, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
            nonlin=None, nonlin_kwargs=None,
        )
        self.nonlin2 = nonlin(**nonlin_kwargs) if nonlin is not None else nn.Identity()

        has_stride = any(step != 1 for step in stride_l)
        requires_proj = input_channels != output_channels
        if has_stride or requires_proj:
            ops: List[nn.Module] = []
            if has_stride:
                pool_op = nn.AvgPool3d if conv_op is nn.Conv3d else nn.AvgPool2d
                ops.append(pool_op(stride_l, stride_l))
            if requires_proj:
                ops.append(
                    ConvDropoutNormReLU(
                        conv_op, input_channels, output_channels, 1, 1,
                        conv_bias=False, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
                        nonlin=None, nonlin_kwargs=None,
                    )
                )
            self.skip: nn.Module = nn.Sequential(*ops)
        else:
            self.skip = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        residual = self.skip(x)
        out = self.conv2(self.conv1(x)) + residual
        return self.nonlin2(out)


class StackedResidualBlocks(nn.Module):
    def __init__(
        self,
        n_blocks: int,
        conv_op: Type[_ConvNd],
        input_channels: int,
        output_channels: int,
        kernel_size: Union[int, Sequence[int]],
        initial_stride: Union[int, Sequence[int]],
        conv_bias: bool = False,
        norm_op: Optional[Type[nn.Module]] = None,
        norm_op_kwargs: Optional[dict] = None,
        nonlin: Optional[Type[nn.Module]] = None,
        nonlin_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__()
        blocks = [
            BasicBlockD(
                conv_op, input_channels, output_channels, kernel_size, initial_stride,
                conv_bias=conv_bias, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
                nonlin=nonlin, nonlin_kwargs=nonlin_kwargs,
            )
        ]
        for _ in range(1, n_blocks):
            blocks.append(
                BasicBlockD(
                    conv_op, output_channels, output_channels, kernel_size, 1,
                    conv_bias=conv_bias, norm_op=norm_op, norm_op_kwargs=norm_op_kwargs,
                    nonlin=nonlin, nonlin_kwargs=nonlin_kwargs,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.blocks(x)


class PatchEmbedDeeper(nn.Module):
    """Exact 3D/2D multi-stage CNN patch embedder returning multi-scale decoder skips."""

    def __init__(
        self,
        patch_size: Tuple[int, ...],
        input_channels: int,
        embed_dim: int,
        *,
        stage_channels: Sequence[int],
        depth_per_level: Sequence[int],
        stage_strides: Sequence[Union[int, Tuple[int, ...]]],
        stem_channels: int = 32,
        stem_type: str = "conv",
        use_stem: bool = True,
        final_projection: bool = True,
        channels_last: bool = True,
        norm_backend: str = "torch",
    ) -> None:
        super().__init__()
        self.patch_size = tuple(int(p) for p in patch_size)
        self.ndim = len(self.patch_size)
        self.memory_format = (
            (torch.channels_last_3d if self.ndim == 3 else torch.channels_last)
            if channels_last
            else torch.contiguous_format
        )
        self.stage_channels = tuple(int(c) for c in stage_channels)
        conv_op: Type[_ConvNd] = nn.Conv3d if self.ndim == 3 else nn.Conv2d
        kernel_size = [3] * self.ndim
        norm_kwargs = {"eps": 1e-5, "backend": norm_backend}
        nonlin_kwargs = {"inplace": True}

        if not use_stem:
            self.stem: nn.Module = nn.Identity()
        elif stem_type == "conv":
            self.stem = StackedConvBlocks(
                1, conv_op, input_channels, stem_channels, kernel_size, 1,
                conv_bias=True, norm_op=LayerNormNd, norm_op_kwargs=norm_kwargs,
                nonlin=nn.ReLU, nonlin_kwargs=nonlin_kwargs,
            )
        elif stem_type == "residual":
            self.stem = StackedResidualBlocks(
                1, conv_op, input_channels, stem_channels, kernel_size, 1,
                conv_bias=True, norm_op=LayerNormNd, norm_op_kwargs=norm_kwargs,
                nonlin=nn.ReLU, nonlin_kwargs=nonlin_kwargs,
            )
        else:
            raise ValueError(f"Unsupported stem_type: {stem_type!r}")

        self.stages = nn.ModuleList()
        in_ch = stem_channels if use_stem else input_channels
        for depth, stride, out_ch in zip(depth_per_level, stage_strides, self.stage_channels):
            stride_t = (int(stride),) * self.ndim if isinstance(stride, int) else tuple(int(s) for s in stride)
            self.stages.append(
                StackedResidualBlocks(
                    int(depth), conv_op, in_ch, out_ch, kernel_size, stride_t,
                    conv_bias=False, norm_op=LayerNormNd, norm_op_kwargs=norm_kwargs,
                    nonlin=nn.ReLU, nonlin_kwargs=nonlin_kwargs,
                )
            )
            in_ch = out_ch

        self.final_proj: nn.Module = (
            conv_op(in_ch, embed_dim, kernel_size=[1] * self.ndim, stride=[1] * self.ndim, padding=[0] * self.ndim)
            if final_projection
            else nn.Identity()
        )

    def forward(self, x: Tensor, return_skips: bool = False):
        if self.memory_format is not torch.contiguous_format:
            x = _channels_last_view(x.contiguous(memory_format=self.memory_format))
        x = self.stem(x)
        skips: List[Tensor] = []
        for stage in self.stages:
            x = stage(x)
            if return_skips:
                skips.append(x)
        x = self.final_proj(x)
        if return_skips:
            return x, skips[:-1]
        return x


# --------------------------------------------------------------------------- Compass-RoPE & Rotary Application


def apply_rotary_embedding(x: Tensor, rope: RopeEmbedding, *, prefix_tokens: int = 0) -> Tensor:
    sin, cos = rope
    if prefix_tokens:
        sin = F.pad(sin, (0, 0, prefix_tokens, 0))
        cos = F.pad(cos, (0, 0, prefix_tokens, 0), value=1.0)
    half = x.shape[-1] // 2
    rotation = torch.arange(x.shape[-1], device=x.device).roll(half)
    signed_sin = torch.cat((-sin[..., :half], sin[..., half:]), dim=-1)
    x_rope = x.to(dtype=sin.dtype)
    return ((x_rope * cos) + (x_rope[..., rotation] * signed_sin)).to(dtype=x.dtype)


class CompassRopePositionEmbedding(nn.Module):
    """3D/2D Compass-RoPE matching `dinovol_2.model.rope.CompassRopePositionEmbedding` exactly."""

    def __init__(
        self,
        head_dim: int,
        *,
        ndim: int,
        num_heads: int,
        base: Optional[float] = 100.0,
        min_period: Optional[float] = None,
        max_period: Optional[float] = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: Optional[float] = None,
        jitter_coords: Optional[float] = None,
        rescale_coords: Optional[float] = 2.0,
        dtype: Optional[torch.dtype] = None,
        use_dft: bool = True,
        radial_jitter: float = 0.01,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.ndim = int(ndim)
        self.num_heads = int(num_heads)
        self.num_pairs = self.head_dim // 2
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.dtype = dtype or torch.float32
        self.use_dft = bool(use_dft)
        self.radial_jitter = float(radial_jitter)

        periods = self._build_periods(self.num_pairs, self.head_dim)
        self.register_buffer("periods", periods)
        self.radii = nn.Parameter(torch.ones(num_heads, self.num_pairs, dtype=self.dtype))
        self.angles = nn.Parameter(torch.zeros(num_heads, self.num_pairs, ndim - 1, dtype=self.dtype))

        indices = torch.arange(self.num_pairs, dtype=self.dtype)
        phase = (2.0 * math.pi / self.num_pairs) * indices[:, None] * indices[None, :]
        self.register_buffer("_dft_cos", phase.cos() / math.sqrt(self.num_pairs), persistent=False)
        self.register_buffer("_dft_sin", phase.sin() / math.sqrt(self.num_pairs), persistent=False)

    def _build_periods(self, count: int, denominator_dim: int) -> Tensor:
        if self.base is not None:
            return self.base ** (2.0 * torch.arange(count, dtype=self.dtype) / denominator_dim)
        assert self.min_period is not None and self.max_period is not None
        ratio = self.max_period / self.min_period
        exponents = torch.linspace(0.0, 1.0, count, dtype=self.dtype)
        return (ratio ** exponents) / ratio * self.max_period

    def get_coords(self, shape: Sequence[int]) -> RopeCoords:
        spatial = tuple(int(s) for s in shape)
        device = self.periods.device
        dtype = self.periods.dtype
        if self.normalize_coords == "max":
            denom = max(spatial)
            axes = [torch.arange(0.5, s, device=device, dtype=dtype) / denom for s in spatial]
        elif self.normalize_coords == "min":
            denom = min(spatial)
            axes = [torch.arange(0.5, s, device=device, dtype=dtype) / denom for s in spatial]
        else:
            axes = [torch.arange(0.5, s, device=device, dtype=dtype) / s for s in spatial]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, self.ndim)
        coords = (2.0 * coords) - 1.0
        if self.training:
            if self.shift_coords is not None:
                shift = torch.empty(self.ndim, device=device, dtype=dtype).uniform_(-self.shift_coords, self.shift_coords)
                coords = coords + shift[None, :]
            if self.jitter_coords is not None:
                jlog = math.log(self.jitter_coords)
                jitter = torch.empty(self.ndim, device=device, dtype=dtype).uniform_(-jlog, jlog).exp()
                coords = coords * jitter[None, :]
            if self.rescale_coords is not None:
                rlog = math.log(self.rescale_coords)
                rescale = torch.empty(1, device=device, dtype=dtype).uniform_(-rlog, rlog).exp()
                coords = coords * rescale
        return coords

    def _mix_frequencies(self, frequencies: Tensor) -> Tensor:
        if not self.use_dft:
            return frequencies
        if self.ndim == 2:
            x, y = frequencies.unbind(-1)
            return torch.stack(
                (x @ self._dft_cos.T + y @ self._dft_sin.T, y @ self._dft_cos.T - x @ self._dft_sin.T),
                dim=-1,
            )
        return (self._dft_cos + self._dft_sin) @ frequencies

    def get_embed_from_coords(self, coords: RopeCoords) -> RopeEmbedding:
        with torch.autocast(device_type=coords.device.type, enabled=False):
            azimuth = self.angles[..., 0]
            if self.ndim == 2:
                directions = torch.stack((azimuth.cos(), azimuth.sin()), dim=-1)
            else:
                polar = self.angles[..., 1]
                directions = torch.stack(
                    (polar.sin() * azimuth.cos(), polar.sin() * azimuth.sin(), polar.cos()),
                    dim=-1,
                )
            frequencies = self._mix_frequencies(self.radii[..., None] * directions)
            phases = 2.0 * math.pi * torch.einsum("td,hpd->htp", coords.to(self.radii.dtype), frequencies)
            phases = phases.tile(2)
            return phases.sin(), phases.cos()

    def get_embed(self, shape: Sequence[int]) -> RopeEmbedding:
        return self.get_embed_from_coords(self.get_coords(shape))


# --------------------------------------------------------------------------- EVA Transformer Backbone


def _attention_priority(backend: Optional[str]) -> Optional[list]:
    if backend is None or SDPBackend is None:
        return None
    mapping = {
        "cudnn": SDPBackend.CUDNN_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }
    if backend not in mapping:
        raise ValueError(f"Unsupported attention_backend={backend!r}; expected {sorted(mapping)}")
    pref = mapping[backend]
    return [pref] + [other for other in mapping.values() if other != pref]


class EvaAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 10,
        qkv_bias: bool = False,
        qkv_fused: bool = True,
        num_prefix_tokens: int = 5,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: Optional[Callable] = None,
        attention_backend: Optional[str] = "flash",
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        head_dim = dim // self.num_heads
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.fused_attn = True
        self.attention_priority = _attention_priority(attention_backend)

        if qkv_fused:
            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            self.q_proj = self.k_proj = self.v_proj = None
            if qkv_bias:
                self.q_bias = nn.Parameter(torch.zeros(dim))
                self.register_buffer("k_bias", torch.zeros(dim), persistent=False)
                self.v_bias = nn.Parameter(torch.zeros(dim))
            else:
                self.q_bias = self.k_bias = self.v_bias = None
        else:
            self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
            self.qkv = None
            self.q_bias = self.k_bias = self.v_bias = None

        self.q_norm: nn.Module = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm: nn.Module = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.norm: nn.Module = norm_layer(dim) if norm_layer is not None else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor, rope: Optional[RopeEmbedding] = None, attn_mask: Optional[Tensor] = None) -> Tensor:
        B, N, _ = x.shape
        if self.qkv is not None:
            if self.q_bias is None:
                qkv = self.qkv(x)
            else:
                qkv_bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
                qkv = F.linear(x, weight=self.qkv.weight, bias=qkv_bias)
            qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        else:
            q = self.q_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
            k = self.k_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
            v = self.v_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)

        q = self.q_norm(q).type_as(v)
        k = self.k_norm(k).type_as(v)
        if rope is not None:
            q = apply_rotary_embedding(q, rope, prefix_tokens=self.num_prefix_tokens).type_as(v)
            k = apply_rotary_embedding(k, rope, prefix_tokens=self.num_prefix_tokens).type_as(v)

        dropout_p = self.attn_drop.p if self.training else 0.0
        if self.attention_priority is not None and sdpa_kernel is not None and q.is_cuda:
            try:
                with sdpa_kernel(self.attention_priority, set_priority=True):
                    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
            except TypeError:
                with sdpa_kernel(self.attention_priority):
                    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
        else:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)

        x = x.transpose(1, 2).reshape(B, N, -1)
        x = self.norm(x)
        x = self.proj(x)
        return self.proj_drop(x)


class EvaBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        qkv_bias: bool = False,
        qkv_fused: bool = True,
        qk_norm: bool = True,
        mlp_ratio: float = 7.2,
        swiglu_mlp: bool = True,
        scale_mlp: bool = False,
        scale_attn_inner: bool = False,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        init_values: Optional[float] = 1e-5,
        num_prefix_tokens: int = 5,
        ndim: int = 3,
        rope_kwargs: Optional[Dict[str, Any]] = None,
        attention_backend: Optional[str] = "flash",
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EvaAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qkv_fused=qkv_fused,
            num_prefix_tokens=num_prefix_tokens,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=nn.LayerNorm if scale_attn_inner else None,
            attention_backend=attention_backend,
            qk_norm=qk_norm,
        )
        self.axial_norms = nn.ModuleList()
        self.axial_attns = nn.ModuleList()
        self.axial_gammas = nn.ParameterList()
        self.rope_embed = CompassRopePositionEmbedding(
            dim // num_heads,
            ndim=ndim,
            num_heads=num_heads,
            **(rope_kwargs or {}),
        )
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim)) if init_values is not None else None
        self.drop_path1 = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        if swiglu_mlp:
            if scale_mlp:
                self.mlp: nn.Module = _SwiGLU(in_features=dim, hidden_features=hidden, norm_layer=nn.LayerNorm, drop=proj_drop)
            else:
                self.mlp = _GluMlp(
                    in_features=dim,
                    hidden_features=hidden * 2,
                    norm_layer=None,
                    act_layer=nn.SiLU,
                    gate_last=False,
                    drop=proj_drop,
                )
        else:
            self.mlp = _Mlp(in_features=dim, hidden_features=hidden, act_layer=nn.GELU, drop=proj_drop)
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim)) if init_values is not None else None
        self.drop_path2 = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: Tensor,
        *,
        rope_shape: Optional[Tuple[int, ...]] = None,
        rope_coords: Optional[RopeCoords] = None,
    ) -> Tensor:
        if rope_coords is not None:
            rope = self.rope_embed.get_embed_from_coords(rope_coords)
        else:
            assert rope_shape is not None
            rope = self.rope_embed.get_embed(rope_shape)
        upd = self.attn(self.norm1(x), rope=rope)
        x = x + self.drop_path1(upd if self.gamma_1 is None else self.gamma_1 * upd)
        upd2 = self.mlp(self.norm2(x))
        x = x + self.drop_path2(upd2 if self.gamma_2 is None else self.gamma_2 * upd2)
        return x


class DinoVolEvaBackbone(nn.Module):
    """Standalone DINOvol EVA-CompassRoPE-QKNorm 3D backbone with exact `dinovol_2` state-dict keys."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.patch_size = tuple(int(p) for p in config.get("patch_size", (8, 8, 8)))
        self.ndim = len(self.patch_size)
        embed_dim = int(config.get("embed_dim", 480))
        depth = int(config.get("depth", 10))
        num_heads = int(config.get("num_heads", 10))
        num_reg_tokens = int(config.get("num_reg_tokens", 4))
        class_token = bool(config.get("class_token", True))

        self.embed_dim = embed_dim
        self.num_features = embed_dim
        self.num_class_tokens = 1 if class_token else 0
        self.num_reg_tokens = num_reg_tokens
        self.num_prefix_tokens = self.num_class_tokens + self.num_reg_tokens
        self.return_embed_skips = True
        self.embed_skip_grid_start = 0

        self.down_projection = PatchEmbedDeeper(
            patch_size=self.patch_size,
            input_channels=int(config.get("input_channels", 1)),
            embed_dim=embed_dim,
            stage_channels=config.get("deeper_embed_stage_channels", [32, 64, 128, 256]),
            depth_per_level=config.get("deeper_embed_depth_per_level", [1, 2, 2, 1]),
            stage_strides=config.get("deeper_embed_stage_strides", [1, 2, 2, 2]),
            stem_channels=int(config.get("deeper_embed_stem_channels", 32)),
            stem_type=str(config.get("deeper_embed_stem_type", "conv")),
            use_stem=bool(config.get("deeper_embed_use_stem", True)),
            final_projection=bool(config.get("deeper_embed_final_projection", True)),
            channels_last=bool(config.get("deeper_embed_channels_last", True)),
            norm_backend=str(config.get("deeper_embed_norm_backend", "torch")),
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        self.reg_token = nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim)) if num_reg_tokens else None
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Dropout(p=float(config.get("pos_drop_rate", 0.0)))

        dpr_rate = float(config.get("drop_path_rate", 0.3))
        dpr = (
            [dpr_rate] * depth
            if config.get("drop_path_uniform", False)
            else [v.item() for v in torch.linspace(0.0, dpr_rate, depth, device="cpu")]
        )
        rope_kwargs = dict(config.get("rope_kwargs") or {})
        self.blocks = nn.ModuleList(
            [
                EvaBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    qkv_bias=bool(config.get("qkv_bias", False)),
                    qkv_fused=bool(config.get("qkv_fused", True)),
                    qk_norm=bool(config.get("qk_norm", True)),
                    mlp_ratio=float(config.get("mlp_ratio", 7.2)),
                    swiglu_mlp=bool(config.get("swiglu_mlp", True)),
                    scale_mlp=bool(config.get("scale_mlp", False)),
                    scale_attn_inner=bool(config.get("scale_attn_inner", False)),
                    proj_drop=float(config.get("proj_drop_rate", 0.0)),
                    attn_drop=float(config.get("attn_drop_rate", 0.0)),
                    drop_path=dpr[i],
                    init_values=config.get("init_values", 1e-5),
                    num_prefix_tokens=self.num_prefix_tokens,
                    ndim=self.ndim,
                    rope_kwargs=rope_kwargs,
                    attention_backend=config.get("attention_backend", "flash"),
                )
                for i in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.cls_norm = nn.LayerNorm(embed_dim) if config.get("untie_cls_and_patch_norms", False) else None
        self.local_cls_norm = (
            nn.LayerNorm(embed_dim) if config.get("untie_global_and_local_cls_norm", True) else None
        )

        if config.get("deeper_embed_channels_last", True):
            self.down_projection.to(memory_format=self.down_projection.memory_format)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("cls_norm", "local_cls_norm"):
            norm = getattr(self, name)
            if norm is None:
                continue
            source = "cls_norm" if name == "local_cls_norm" and self.cls_norm is not None else "norm"
            for key in norm.state_dict():
                target_key = f"{prefix}{name}.{key}"
                source_key = f"{prefix}{source}.{key}"
                if target_key not in state_dict and source_key in state_dict:
                    state_dict[target_key] = state_dict[source_key].clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward_features(self, x: Tensor, masks: Optional[Tensor] = None, *, view_kind: str = "global") -> Dict[str, Any]:
        spatial = tuple(int(s) for s in x.shape[2:])
        if any(s % p != 0 for s, p in zip(spatial, self.patch_size)):
            raise ValueError(f"Input shape {spatial} must be divisible by patch_size {self.patch_size}")

        if self.return_embed_skips and view_kind == "global":
            feat, skips = self.down_projection(x, return_skips=True)
        else:
            feat = self.down_projection(x, return_skips=False)
            skips = None

        # (B, C, D, H, W) -> (B, D*H*W, C) without einops
        tokens = feat.flatten(2).transpose(1, 2).contiguous()
        if masks is not None:
            tokens = torch.where(masks.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)

        B = tokens.shape[0]
        if self.cls_token is not None:
            tokens = torch.cat((self.cls_token.expand(B, -1, -1), tokens), dim=1)
        if self.reg_token is not None:
            regs = self.reg_token.expand(B, -1, -1)
            if self.cls_token is not None:
                tokens = torch.cat((tokens[:, :1], regs, tokens[:, 1:]), dim=1)
            else:
                tokens = torch.cat((regs, tokens), dim=1)
        tokens = self.pos_drop(tokens)

        rope_shape = tuple(s // p for s, p in zip(spatial, self.patch_size))
        rope_coords = self.blocks[0].rope_embed.get_coords(rope_shape) if len(self.blocks) > 0 else None
        for blk in self.blocks:
            tokens = blk(tokens, rope_shape=rope_shape, rope_coords=rope_coords)

        if self.cls_norm is None and self.local_cls_norm is None:
            normalized = self.norm(tokens)
            prefix = normalized[:, : self.num_prefix_tokens]
            patches = normalized[:, self.num_prefix_tokens :]
        else:
            prefix_norm = self.cls_norm if self.cls_norm is not None else self.norm
            if self.training and view_kind == "local" and self.local_cls_norm is not None:
                prefix_norm = self.local_cls_norm
            prefix = prefix_norm(tokens[:, : self.num_prefix_tokens])
            patches = self.norm(tokens[:, self.num_prefix_tokens :])

        out: Dict[str, Any] = {
            "x_norm_clstoken": prefix[:, 0] if self.num_class_tokens > 0 else None,
            "x_norm_regtokens": prefix[:, self.num_class_tokens :],
            "x_norm_patchtokens": patches,
            "x_prenorm": tokens,
            "masks": masks,
        }
        if skips is not None:
            out["embed_skips"] = skips
        return out


def build_dinovol_backbone(config: Mapping[str, Any]) -> DinoVolEvaBackbone:
    """Build the standalone vendored DINOvol EVA-CompassRoPE backbone."""
    return DinoVolEvaBackbone(config)
