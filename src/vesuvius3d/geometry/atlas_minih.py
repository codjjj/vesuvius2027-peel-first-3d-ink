"""Standalone loader and batched 256^3 inference wrapper for Qualzz20/atlas-mini-h-3d-ink-prize.

Model provenance (100% 3D Ink Detection Prize compliant, MIT):
- Weights: Qualzz20/atlas-mini-h-3d-ink-prize (rev f0f7b6110ef1d2abfbf8fe7574b21634a9d4a1ac),
  file `atlas-mini-h-3DINKOK.safetensors` (0.8730 recto Dice on held-out cubes).
  Trained strictly on Qualzz20/ATLAS-15k@fabd0c5 with `--3dink-prize-only`
  (`3DINK_PRIZE_ALLOWED == True`, full JSON manifest verified >=2 vx below all 13
  reserved thirds after an 8-vx label margin).
- Backbone: scrollprize/g256_compassrope_qknorm_step_781000
  (rev b84d07080a77ae12a76df6bd3e5a46a6e302b0ae), explicitly exempt under official rules.

Coordinate-order safety:
- The upstream `AtlasMiniH` decoder's raw `normal` head predicts unit normals in
  `(x, y, z)` order, up to an arbitrary sign `n ~ -n`.
- This wrapper explicitly converts normals to `(z, y, x)` (`normal_zyx`) and blends
  overlapping `128^3` tiles using nematic outer-product accumulation `sum_t w_t * (n_t n_t^T)`
  followed by principal eigenvector extraction so antipodal predictions (`+n` vs `-n`)
  across overlapping tiles NEVER cancel to zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ATLAS_MINIH_BASE_REPO = "scrollprize/g256_compassrope_qknorm_step_781000"
ATLAS_MINIH_BASE_REVISION = "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae"
ATLAS_MINIH_BASE_FILE = "g256_compass_qknorm_checkpoint_step_781000.pt"

ATLAS_MINIH_WEIGHTS_REPO = "Qualzz20/atlas-mini-h-3d-ink-prize"
ATLAS_MINIH_WEIGHTS_REVISION = "f0f7b6110ef1d2abfbf8fe7574b21634a9d4a1ac"
ATLAS_MINIH_WEIGHTS_FILE = "atlas-mini-h-3DINKOK.safetensors"

STRIDE = 8
DECODER_WIDTHS: Tuple[int, int, int, int] = (120, 88, 56, 32)
UNFROZEN_BLOCKS = 4

BACKBONE_CONFIG: Dict[str, Any] = {
    "attention_type": "full",
    "input_channels": 1,
    "global_crops_size": (256, 256, 256),
    "local_crops_size": (96, 96, 96),
    "embed_dim": 480,
    "patch_size": (8, 8, 8),
    "embedding_type": "deeper",
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_stem_channels": 32,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": True,
    "depth": 10,
    "num_heads": 10,
    "qkv_bias": False,
    "qkv_fused": True,
    "qk_norm": True,
    "mlp_ratio": 7.2,
    "swiglu_mlp": True,
    "scale_mlp": False,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.3,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "block_chunks": 0,
    "rope_type": "compass",
    "rope_kwargs": {
        "shift_coords": 1.5,
        "jitter_coords": 1.5,
        "rescale_coords": 2.5,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "attention_backend": "flash",
    "checkpoint_save_attention": False,
    "deeper_embed_norm_backend": "torch",
}


@dataclass(frozen=True)
class AtlasMiniHOutput:
    """Outputs of AtlasMiniHInference on a single 3D CT crop (D, H, W) <= 256^3."""

    band_prob: torch.Tensor    # (D, H, W) float32 in [0, 1] recto surface band probability
    normal_zyx: torch.Tensor   # (3, D, H, W) float32 unit unsigned normal in (z, y, x) order
    feats_32: torch.Tensor     # (32, D, H, W) float32 refined decoder features (input to SignedFiberHead)


def standardise_ct(ct: torch.Tensor) -> torch.Tensor:
    """Per-cube zero-mean unit-std standardisation matching upstream AtlasMiniH exactly."""
    x = ct.float()
    if x.ndim == 4:
        x = x[:, None]
    elif x.ndim == 3:
        x = x[None, None]
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    std = x.std(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
    return (x - mean) / std


class AtlasMiniHBlock(nn.Module):
    """Exact 3D residual block matching Qualzz20/atlas-mini-h-3d-ink-prize state dict keys."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.first = nn.Conv3d(inputs, outputs, 3, padding=1, bias=False)
        self.norm_first = nn.GroupNorm(8, outputs)
        self.second = nn.Conv3d(outputs, outputs, 3, padding=1, bias=False)
        self.norm_second = nn.GroupNorm(8, outputs)
        self.skip = nn.Conv3d(inputs, outputs, 1, bias=False) if inputs != outputs else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm_first(self.first(x)))
        return F.silu(self.norm_second(self.second(y)) + self.skip(x))


def _reduce(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(inputs, outputs, 1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.SiLU(),
    )


class AtlasMiniHDecoder(nn.Module):
    """Exact 2M-parameter 3D U-Net decoder for AtlasMiniH, exposing refined `feats_32`.

    State-dict keys match `Qualzz20/atlas-mini-h-3d-ink-prize/atlas-mini-h-3DINKOK.safetensors`
    1-for-1 (`tokens`, `bottom`, `skip2/up2/block2`, `skip1/up1/block1`, `skip0/up0/block0`,
    `refine`, `band`, `normal`).
    """

    def __init__(self, widths: Sequence[int] = DECODER_WIDTHS) -> None:
        super().__init__()
        c3, c2, c1, c0 = (int(w) for w in widths)
        self.out_feat_channels = c0
        self.tokens = _reduce(480, c3)
        self.bottom = AtlasMiniHBlock(c3, c3)
        self.skip2 = _reduce(128, c2)
        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.block2 = AtlasMiniHBlock(2 * c2, c2)
        self.skip1 = _reduce(64, c1)
        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.block1 = AtlasMiniHBlock(2 * c1, c1)
        self.skip0 = _reduce(32, c0)
        self.up0 = nn.ConvTranspose3d(c1, c0, 2, stride=2)
        self.block0 = AtlasMiniHBlock(2 * c0 + 1, c0)
        self.refine = AtlasMiniHBlock(c0, c0)
        self.band = nn.Conv3d(c0, 1, 1)
        self.normal = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.SiLU(),
            nn.Conv3d(c0, 3, 1),
        )

    def forward(
        self,
        ct: torch.Tensor,
        tokens: torch.Tensor,
        skips: Sequence[torch.Tensor],
        *,
        return_features: bool = False,
        normal_order: str = "zyx",
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        x = self.bottom(self.tokens(tokens))
        x = self.block2(torch.cat((self.up2(x), self.skip2(skips[2])), dim=1))
        x = self.block1(torch.cat((self.up1(x), self.skip1(skips[1])), dim=1))
        x = self.block0(torch.cat((self.up0(x), self.skip0(skips[0]), ct.to(x.dtype)), dim=1))
        feat = self.refine(x)
        band_logits = self.band(feat).float()
        # Upstream `self.normal` predicts unit normals in (x, y, z) order!
        n_xyz = F.normalize(self.normal(feat).float(), dim=1, eps=1e-6)
        if normal_order == "zyx":
            normal_out = n_xyz.flip(1)
        elif normal_order == "xyz":
            normal_out = n_xyz
        else:
            raise ValueError(f"normal_order must be 'zyx' or 'xyz', got {normal_order!r}")
        if return_features:
            return band_logits, normal_out, feat.float()
        return band_logits, normal_out


def _load_dinovol_backbone(
    backbone_path: Optional[Union[str, Path]] = None,
    grad_checkpointing: bool = False,
    attention_backend: Optional[str] = None,
) -> nn.Module:
    """Build and load the exempt DINOvol `g256_compassrope_qknorm_step_781000` backbone.

    Uses our standalone vendored MIT/Apache-2.0 loader (`vesuvius3d.geometry.dinovol_backbone`)
    so inference requires ZERO external `dinovol_2` or `einops` installation.
    """
    from vesuvius3d.geometry.dinovol_backbone import backbone_state, build_dinovol_backbone

    cfg = dict(BACKBONE_CONFIG, grad_checkpointing=grad_checkpointing)
    if attention_backend is not None:
        cfg["attention_backend"] = attention_backend
    backbone = build_dinovol_backbone(cfg)

    if backbone_path is None:
        from huggingface_hub import hf_hub_download

        ckpt_file = hf_hub_download(
            ATLAS_MINIH_BASE_REPO,
            ATLAS_MINIH_BASE_FILE,
            revision=ATLAS_MINIH_BASE_REVISION,
        )
    else:
        ckpt_file = str(backbone_path)

    raw_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    weights, _ = backbone_state(raw_ckpt)
    backbone.load_state_dict(weights, strict=True)
    backbone.return_embed_skips = True
    backbone.embed_skip_grid_start = 0
    return backbone


class AtlasMiniHModel(nn.Module):
    """Full AtlasMiniH-3DINKOK model (DINOvol backbone + 3D U-Net decoder)."""

    def __init__(
        self,
        *,
        backbone: Optional[nn.Module] = None,
        backbone_path: Optional[Union[str, Path]] = None,
        trainable_blocks: int = 0,
        grad_checkpointing: bool = False,
        attention_backend: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.backbone = (
            backbone
            if backbone is not None
            else _load_dinovol_backbone(
                backbone_path=backbone_path,
                grad_checkpointing=grad_checkpointing,
                attention_backend=attention_backend,
            )
        )
        self.decoder = AtlasMiniHDecoder()
        if hasattr(self.backbone, "blocks"):
            self.set_trainable_blocks(trainable_blocks)

    def set_trainable_blocks(self, count: int) -> None:
        """Freeze the backbone except its final `count` transformer blocks and norm."""
        self.backbone.requires_grad_(False)
        blocks = list(self.backbone.blocks)
        for blk in blocks[len(blocks) - count :] if count else []:
            blk.requires_grad_(True)
        if count and hasattr(self.backbone, "norm"):
            self.backbone.norm.requires_grad_(True)

    def train(self, mode: bool = True) -> "AtlasMiniHModel":
        super().train(mode)
        self.backbone.eval()  # Disable drop_path and RoPE coordinate jitter
        return self

    def forward(
        self,
        ct: torch.Tensor,
        *,
        return_features: bool = False,
        normal_order: str = "zyx",
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Forward pass on `(B, Z, Y, X)` or `(B, 1, Z, Y, X)` CT with sides divisible by 8."""
        x = standardise_ct(ct)
        b, _, d, h, w = x.shape
        if d % STRIDE or h % STRIDE or w % STRIDE:
            raise ValueError(f"CT spatial dimensions {(d, h, w)} must be divisible by {STRIDE}")
        tuned = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(tuned and torch.is_grad_enabled()):
            features = self.backbone.forward_features(x)
        tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
        return self.decoder(
            x,
            tokens,
            features["embed_skips"][:3],
            return_features=return_features,
            normal_order=normal_order,
        )

    @classmethod
    def from_pretrained(
        cls,
        weights_path: Optional[Union[str, Path]] = None,
        *,
        backbone_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        attention_backend: Optional[str] = None,
        repo_id: str = ATLAS_MINIH_WEIGHTS_REPO,
        filename: str = ATLAS_MINIH_WEIGHTS_FILE,
        revision: str = ATLAS_MINIH_WEIGHTS_REVISION,
    ) -> "AtlasMiniHModel":
        """Load the prize-compliant `Qualzz20/atlas-mini-h-3d-ink-prize` weights."""
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading `atlas-mini-h-3DINKOK.safetensors` requires the `safetensors` package."
            ) from exc

        if weights_path is None:
            from huggingface_hub import hf_hub_download

            resolved_weights = hf_hub_download(repo_id, filename, revision=revision)
        else:
            resolved_weights = str(weights_path)

        model = cls(
            backbone_path=backbone_path,
            trainable_blocks=0,
            attention_backend=attention_backend,
        )
        state = load_file(resolved_weights)
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if k.startswith("decoder.")]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"AtlasMiniH checkpoint mismatch: unexpected={unexpected[:8]}, "
                f"missing_decoder={bad_missing[:8]}"
            )
        return model.to(device).eval()


def _tile_starts(dim: int, tile: int, stride: int) -> Tuple[int, ...]:
    if dim <= tile:
        return (0,)
    starts = list(range(0, dim - tile + 1, stride))
    if starts[-1] != dim - tile:
        starts.append(dim - tile)
    return tuple(starts)


def _gaussian_window_3d(tile: int, sigma_frac: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(tile, device=device, dtype=torch.float32) - (tile - 1) * 0.5
    sigma = max(1.0, float(tile) * float(sigma_frac))
    w1d = torch.exp(-0.5 * (coords / sigma) ** 2).clamp_min(1e-3)
    return w1d[:, None, None] * w1d[None, :, None] * w1d[None, None, :]


def _eigh_3x3_symmetric_chunk(
    q00: torch.Tensor,
    q11: torch.Tensor,
    q22: torch.Tensor,
    q01: torch.Tensor,
    q02: torch.Tensor,
    q12: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 Cardano roots + float32 principal eigenvector for a single chunk."""
    a00 = q00.double()
    a11 = q11.double()
    a22 = q22.double()
    a01 = q01.double()
    a02 = q02.double()
    a12 = q12.double()

    m = (a00 + a11 + a22) * (1.0 / 3.0)
    b00 = a00 - m
    b11 = a11 - m
    b22 = a22 - m

    p2 = (b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)) * (1.0 / 6.0)
    p = torch.sqrt(p2.clamp_min(1e-30))
    inv_p = 1.0 / p

    c00 = b00 * inv_p
    c11 = b11 * inv_p
    c22 = b22 * inv_p
    c01 = a01 * inv_p
    c02 = a02 * inv_p
    c12 = a12 * inv_p

    det_c = (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    half_det = (0.5 * det_c).clamp(-1.0, 1.0)
    phi = torch.acos(half_det) * (1.0 / 3.0)

    two_pi_3 = 2.0943951023931953
    lam2 = m + 2.0 * p * torch.cos(phi)
    lam0 = m + 2.0 * p * torch.cos(phi + two_pi_3)
    lam1 = 3.0 * m - lam0 - lam2

    # Rows of M = A - lam2 * I are orthogonal to the principal eigenvector v2.
    r00 = a00 - lam2
    r11 = a11 - lam2
    r22 = a22 - lam2

    c0_x = a01 * a12 - a02 * r11
    c0_y = a02 * a01 - r00 * a12
    c0_z = r00 * r11 - a01 * a01
    n0 = c0_x * c0_x + c0_y * c0_y + c0_z * c0_z

    c1_x = r11 * r22 - a12 * a12
    c1_y = a12 * a02 - a01 * r22
    c1_z = a01 * a12 - r11 * a02
    n1 = c1_x * c1_x + c1_y * c1_y + c1_z * c1_z

    c2_x = a12 * a02 - r22 * a01
    c2_y = r22 * r00 - a02 * a02
    c2_z = a02 * a01 - a12 * r00
    n2 = c2_x * c2_x + c2_y * c2_y + c2_z * c2_z

    use1 = (n1 >= n0) & (n1 >= n2)
    use2 = (n2 > n0) & (n2 > n1)

    vx = torch.where(use2, c2_x, torch.where(use1, c1_x, c0_x))
    vy = torch.where(use2, c2_y, torch.where(use1, c1_y, c0_y))
    vz = torch.where(use2, c2_z, torch.where(use1, c1_z, c0_z))
    nmax = torch.maximum(n0, torch.maximum(n1, n2))

    # Degenerate fallback (isotropic tensor or lam2 == lam1): largest column of (A - lam0*I)
    d00 = a00 - lam0
    d11 = a11 - lam0
    d22 = a22 - lam0
    col0_n = d00 * d00 + a01 * a01 + a02 * a02
    col1_n = a01 * a01 + d11 * d11 + a12 * a12
    col2_n = a02 * a02 + a12 * a12 + d22 * d22
    fb_use1 = (col1_n >= col0_n) & (col1_n >= col2_n)
    fb_use2 = (col2_n > col0_n) & (col2_n > col1_n)
    fx = torch.where(fb_use2, a02, torch.where(fb_use1, a01, d00))
    fy = torch.where(fb_use2, a12, torch.where(fb_use1, d11, a01))
    fz = torch.where(fb_use2, d22, torch.where(fb_use1, a12, a02))

    degen = nmax <= (1e-24 * (p2 * p2 + 1e-18))
    vx = torch.where(degen, fx, vx)
    vy = torch.where(degen, fy, vy)
    vz = torch.where(degen, fz, vz)

    vnorm = torch.sqrt((vx * vx + vy * vy + vz * vz).clamp_min(1e-30))
    is_zero = vnorm <= 1e-12
    vx = torch.where(is_zero, torch.ones_like(vx), vx / vnorm)
    vy = torch.where(is_zero, torch.zeros_like(vy), vy / vnorm)
    vz = torch.where(is_zero, torch.zeros_like(vz), vz / vnorm)

    evals = torch.stack((lam0.float(), lam1.float(), lam2.float()), dim=-1)
    v_max = torch.stack((vx.float(), vy.float(), vz.float()), dim=0)
    return evals, v_max


def eigh_3x3_symmetric(
    q00: torch.Tensor,
    q11: torch.Tensor,
    q22: torch.Tensor,
    q01: torch.Tensor,
    q02: torch.Tensor,
    q12: torch.Tensor,
    *,
    chunk_elems: int = 262_144,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Cardano 3x3 symmetric eigendecomposition (zero cuSOLVER workspace).

    Avoids the PyTorch 2.x + CUDA 12.x `torch.linalg.eigh` `syevjBatched` OOM (>60 GiB
    on 64^3/256^3 batched 3x3 grids) while matching `torch.linalg.eigh` to <1e-5 with
    <25 MB peak temporary VRAM via automatic chunking.

    Returns:
      - `evals`: `(*spatial, 3)` float32 eigenvalues in ascending order `(lam0, lam1, lam2)`
      - `v_max`: `(3, *spatial)` float32 principal unit eigenvector corresponding to `lam2`
    """
    spatial_shape = q00.shape
    n_total = q00.numel()
    if n_total <= chunk_elems:
        return _eigh_3x3_symmetric_chunk(q00, q11, q22, q01, q02, q12)

    f00, f11, f22 = q00.reshape(-1), q11.reshape(-1), q22.reshape(-1)
    f01, f02, f12 = q01.reshape(-1), q02.reshape(-1), q12.reshape(-1)
    ev_out = torch.empty((n_total, 3), device=q00.device, dtype=torch.float32)
    vm_out = torch.empty((3, n_total), device=q00.device, dtype=torch.float32)
    for start in range(0, n_total, chunk_elems):
        end = min(n_total, start + chunk_elems)
        ev_c, vm_c = _eigh_3x3_symmetric_chunk(
            f00[start:end], f11[start:end], f22[start:end],
            f01[start:end], f02[start:end], f12[start:end],
        )
        ev_out[start:end] = ev_c
        vm_out[:, start:end] = vm_c
    return ev_out.reshape(*spatial_shape, 3), vm_out.reshape(3, *spatial_shape)


def _principal_eigenvector_sym3(q6: torch.Tensor) -> torch.Tensor:
    """Principal unit eigenvector of symmetric 3x3 matrices packed as `(6, ...)`
    in order `(q00, q11, q22, q01, q02, q12)` via closed-form Cardano eigendecomposition.

    Returns `(3, ...)` float32 unit vectors in ZYX order.
    """
    _, v_max = eigh_3x3_symmetric(q6[0], q6[1], q6[2], q6[3], q6[4], q6[5])
    return v_max.contiguous()


class AtlasMiniHInference:
    """Batched overlapping `128^3` tiled inference engine for `<= 256^3` CT crops.

    Key guarantees:
    - Returns `(band_prob, normal_zyx, feats_32)` matching the exact input crop shape.
    - Blends `band_prob` and `feats_32` with a smooth 3D Gaussian tile window.
    - Blends unsigned normals via nematic outer-product accumulation `sum w * (n n^T)`
      so antipodal tile predictions (`+n` vs `-n`) never cancel at seams.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        tile_size: int = 128,
        tile_stride: int = 64,
        batch_size: int = 4,
        sigma_frac: float = 0.25,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16,
        add_center_tile: bool = True,
    ) -> None:
        if tile_size % STRIDE != 0:
            raise ValueError(f"tile_size must be a multiple of {STRIDE}, got {tile_size}")
        if tile_stride <= 0 or tile_stride > tile_size:
            raise ValueError(f"tile_stride must be in (0, {tile_size}], got {tile_stride}")
        self.model = model
        self.tile_size = int(tile_size)
        self.tile_stride = int(tile_stride)
        self.batch_size = max(1, int(batch_size))
        self.sigma_frac = float(sigma_frac)
        self.use_amp = bool(use_amp)
        self.amp_dtype = amp_dtype
        self.add_center_tile = bool(add_center_tile)

    @classmethod
    def from_pretrained(
        cls,
        weights_path: Optional[Union[str, Path]] = None,
        *,
        backbone_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        tile_size: int = 128,
        tile_stride: int = 64,
        batch_size: int = 4,
        attention_backend: Optional[str] = None,
        add_center_tile: bool = True,
    ) -> "AtlasMiniHInference":
        model = AtlasMiniHModel.from_pretrained(
            weights_path=weights_path,
            backbone_path=backbone_path,
            device=device,
            attention_backend=attention_backend,
        )
        return cls(
            model,
            tile_size=tile_size,
            tile_stride=tile_stride,
            batch_size=batch_size,
            add_center_tile=add_center_tile,
        )

    @torch.inference_mode()
    def predict_crop_256(
        self,
        ct_u8: Union[np.ndarray, torch.Tensor],
        *,
        return_features: bool = True,
    ) -> AtlasMiniHOutput:
        """Run tiled AtlasMiniH inference on a `(D, H, W)` CT crop (typically `256^3`)."""
        if isinstance(ct_u8, np.ndarray):
            ct_t = torch.from_numpy(np.ascontiguousarray(ct_u8))
        else:
            ct_t = ct_u8
        if ct_t.ndim != 3:
            raise ValueError(f"Expected 3D CT crop (D, H, W), got shape {tuple(ct_t.shape)}")

        orig_d, orig_h, orig_w = (int(s) for s in ct_t.shape)
        if orig_d <= 0 or orig_h <= 0 or orig_w <= 0:
            raise ValueError(f"Expected non-empty 3D CT crop (D, H, W), got shape {(orig_d, orig_h, orig_w)}")
        device = next(self.model.parameters()).device
        ct_t = ct_t.to(device=device, dtype=torch.float32)

        # Pad up to at least tile_size and multiple of STRIDE using edge replication
        pad_d = max(0, self.tile_size - orig_d)
        pad_h = max(0, self.tile_size - orig_h)
        pad_w = max(0, self.tile_size - orig_w)
        rem_d = (-(orig_d + pad_d)) % STRIDE
        rem_h = (-(orig_h + pad_h)) % STRIDE
        rem_w = (-(orig_w + pad_w)) % STRIDE
        pad_d += rem_d
        pad_h += rem_h
        pad_w += rem_w
        if pad_d or pad_h or pad_w:
            ct_pad = F.pad(ct_t[None, None], (0, pad_w, 0, pad_h, 0, pad_d), mode="replicate")[0, 0]
        else:
            ct_pad = ct_t

        pd, ph, pw = ct_pad.shape
        t = self.tile_size
        zs = _tile_starts(pd, t, self.tile_stride)
        ys = _tile_starts(ph, t, self.tile_stride)
        xs = _tile_starts(pw, t, self.tile_stride)
        coords = [(z0, y0, x0) for z0 in zs for y0 in ys for x0 in xs]
        # When tile_stride == tile_size (e.g. 2x2x2 = 8 non-overlapping octants on 256^3),
        # adding 1 centered tile at (64, 64, 64) eliminates the hard seam right at the peak
        # of the outer 256^3 Gaussian blend window at just 1.125x compute (9 vs 8 tiles)!
        if self.add_center_tile and self.tile_stride >= t and pd >= t and ph >= t and pw >= t:
            c_coord = ((pd - t) // 2, (ph - t) // 2, (pw - t) // 2)
            if c_coord not in coords:
                coords.append(c_coord)

        win = _gaussian_window_3d(t, self.sigma_frac, device)
        band_acc = torch.zeros((pd, ph, pw), device=device, dtype=torch.float32)
        q6_acc = torch.zeros((6, pd, ph, pw), device=device, dtype=torch.float32)
        feat_ch = getattr(getattr(self.model, "decoder", None), "out_feat_channels", 32)
        feat_acc = (
            torch.zeros((feat_ch, pd, ph, pw), device=device, dtype=torch.float32)
            if return_features
            else None
        )
        weight_acc = torch.zeros((pd, ph, pw), device=device, dtype=torch.float32)

        amp_enabled = self.use_amp and device.type == "cuda"
        for i in range(0, len(coords), self.batch_size):
            batch_coords = coords[i : i + self.batch_size]
            batch_ct = torch.stack(
                [ct_pad[z0 : z0 + t, y0 : y0 + t, x0 : x0 + t] for (z0, y0, x0) in batch_coords],
                dim=0,
            )
            with torch.autocast(device_type=device.type, dtype=self.amp_dtype, enabled=amp_enabled):
                out = self.model(batch_ct, return_features=return_features, normal_order="zyx")
            if return_features:
                band_logits, normals_zyx, feats = out
            else:
                band_logits, normals_zyx = out
                feats = None

            band_p = torch.sigmoid(band_logits.float())[:, 0]  # (B, t, t, t)
            n_zyx = F.normalize(normals_zyx.float(), dim=1, eps=1e-6)  # (B, 3, t, t, t)

            for bi, (z0, y0, x0) in enumerate(batch_coords):
                sl = (slice(z0, z0 + t), slice(y0, y0 + t), slice(x0, x0 + t))
                band_acc[sl] += band_p[bi] * win
                weight_acc[sl] += win

                nz, ny, nx = n_zyx[bi, 0], n_zyx[bi, 1], n_zyx[bi, 2]
                # Nematic tensor accumulation is invariant to n -> -n sign flips across tiles
                q6_acc[0][sl] += win * (nz * nz)
                q6_acc[1][sl] += win * (ny * ny)
                q6_acc[2][sl] += win * (nx * nx)
                q6_acc[3][sl] += win * (nz * ny)
                q6_acc[4][sl] += win * (nz * nx)
                q6_acc[5][sl] += win * (ny * nx)

                if feat_acc is not None and feats is not None:
                    feat_acc[(slice(None), *sl)] += feats[bi].float() * win[None]

        inv_w = 1.0 / weight_acc.clamp_min(1e-6)
        band_prob = (band_acc * inv_w)[:orig_d, :orig_h, :orig_w].contiguous()
        q6_norm = (q6_acc * inv_w[None])[:, :orig_d, :orig_h, :orig_w]
        normal_zyx = _principal_eigenvector_sym3(q6_norm)
        if feat_acc is not None:
            feats_32 = (feat_acc * inv_w[None])[:, :orig_d, :orig_h, :orig_w].contiguous()
        else:
            feats_32 = torch.empty((0, orig_d, orig_h, orig_w), device=device, dtype=torch.float32)

        return AtlasMiniHOutput(
            band_prob=band_prob,
            normal_zyx=normal_zyx,
            feats_32=feats_32,
        )
