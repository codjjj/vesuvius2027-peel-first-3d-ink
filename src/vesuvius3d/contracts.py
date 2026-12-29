"""Unified 256^3 3D crop predictor and pluggable surface-slab reader contracts.

Enforces the hard Vesuvius Challenge 2027 3D Ink Detection Prize inference
constraints:
  - Input crop physical extent strictly <= 2500.0 um (2.5 mm) along every axis.
  - Optional Exception-1 umbilicus prior only (no segmentation/mesh dependency).
  - Unified prediction and slab-reader interfaces across 17-layer planar readers
    (Argus V3, Reader V3/V4, Rectina M6, KALAMOS S) and 21-layer volumetric
    auto-focus readers (LocalizedReaderV5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import torch

MAX_CROP_EXTENT_UM: float = 2500.0


@dataclass(frozen=True)
class CropInput:
    """Strict PR #2912 single-crop input contract (max physical extent <= 2500 um)."""

    ct_u8: np.ndarray  # (D, H, W) uint8, max(shape) * voxel_um <= 2500.0
    voxel_um: float  # Physical voxel pitch in micrometers (e.g. 9.362, 9.366, 8.640)
    outward_zyx: np.ndarray | None = None  # Optional unit vector (dz, dy, dx) from umbilicus -> crop center
    umbilicus_local_yx: tuple[float, float] | None = None  # Optional crop-local (y, x) umbilicus coords

    def __post_init__(self) -> None:
        if not isinstance(self.ct_u8, np.ndarray):
            raise TypeError(f"ct_u8 must be a numpy.ndarray, got {type(self.ct_u8).__name__}")
        if self.ct_u8.ndim != 3:
            raise ValueError(f"ct_u8 must be 3D (D, H, W), got shape {self.ct_u8.shape}")
        if self.ct_u8.dtype != np.uint8:
            raise TypeError(f"ct_u8 must have dtype uint8, got {self.ct_u8.dtype}")
        if min(self.ct_u8.shape) <= 0:
            raise ValueError(f"ct_u8 must be non-empty, got shape {self.ct_u8.shape}")
        voxel_um = float(self.voxel_um)
        if not np.isfinite(voxel_um) or voxel_um <= 0.0:
            raise ValueError(f"voxel_um must be finite and positive, got {self.voxel_um}")

        max_extent_um = max(self.ct_u8.shape) * voxel_um
        if max_extent_um > MAX_CROP_EXTENT_UM:
            raise AssertionError(
                f"3D Ink Prize crop limit violated: max(shape)={max(self.ct_u8.shape)} * "
                f"voxel_um={voxel_um:.4f} = {max_extent_um:.2f} um > {MAX_CROP_EXTENT_UM:.1f} um"
            )

        if self.outward_zyx is not None:
            vec = np.asarray(self.outward_zyx, dtype=np.float64)
            if vec.shape != (3,) or not np.isfinite(vec).all():
                raise ValueError(f"outward_zyx must be finite shape (3,), got {vec}")
            norm = float(np.linalg.norm(vec))
            if norm < 1e-6:
                raise ValueError("outward_zyx must be non-zero")

        if self.umbilicus_local_yx is not None:
            if len(self.umbilicus_local_yx) != 2 or not all(
                np.isfinite(float(v)) for v in self.umbilicus_local_yx
            ):
                raise ValueError(
                    f"umbilicus_local_yx must be a finite 2-tuple (y, x), got {self.umbilicus_local_yx}"
                )

    @property
    def shape(self) -> tuple[int, int, int]:
        d, h, w = self.ct_u8.shape
        return (int(d), int(h), int(w))

    @property
    def extent_um(self) -> tuple[float, float, float]:
        d, h, w = self.ct_u8.shape
        v = float(self.voxel_um)
        return (d * v, h * v, w * v)


@dataclass(frozen=True)
class CropPrediction:
    """Output of any <=256^3 3D ink predictor, consumed by overlap blenders & evaluators."""

    prob_dhw: torch.Tensor  # (D, H, W) float32 in [0, 1], masked to 0 where ct_u8 == 0
    valid_dhw: torch.Tensor  # (D, H, W) float32 in [0, 1] coverage/validity weight
    aux: dict[str, torch.Tensor] | None = None  # Optional diagnostics (dz_dhw, conf_dhw, pol_logit, ...)

    def __post_init__(self) -> None:
        if self.prob_dhw.ndim != 3 or self.valid_dhw.ndim != 3:
            raise ValueError(
                f"prob_dhw and valid_dhw must be 3D (D, H, W), got "
                f"{tuple(self.prob_dhw.shape)} and {tuple(self.valid_dhw.shape)}"
            )
        if self.prob_dhw.shape != self.valid_dhw.shape:
            raise ValueError(
                f"Shape mismatch: prob_dhw={tuple(self.prob_dhw.shape)} vs "
                f"valid_dhw={tuple(self.valid_dhw.shape)}"
            )


@runtime_checkable
class CropPredictor3D(Protocol):
    """Top-level 3D crop inference & benchmark contract."""

    name: str
    preferred_slab_offsets: tuple[int, ...]

    def predict_crop(self, inp: CropInput) -> CropPrediction: ...


@dataclass(frozen=True)
class ReaderSpec:
    """Unified metadata describing any pluggable 2.5D / 3D-slab ink reader."""

    arch: Literal["koine_3d_stem_2d", "reader_v5", "localized_v5", "custom_3d_slab"]
    input_layers: int  # 17 for Koine/Rectina/KALAMOS S; 21 for V5 / LocalizedReaderV5
    layer_order: Literal["verso_to_recto", "recto_to_verso"]  # Dec 2026 SOTA standard: verso_to_recto
    norm_mode: Literal["robust_mad_valid", "robust_mad_all", "zscore_nonzero"]
    default_tile: int  # 256 or 384
    tile_divisibility: int  # 32 for 5-downsample U-Nets
    outputs_dz: bool  # True for AutoFocus models -> enables dz-guided depth splatting
    outputs_polarity: bool  # True for AutoFocus models -> enables recto-verso polarity check
    label_smoothing: float  # 0.5 for Argus V3 / Reader V3 / Rectina M6; 0.0 for unsmoothed/calibrated
    in_channels: int = 1  # 1 for single-physics; 2 for DualPhysics [Native, Restored]
    outputs_3d_depth: bool = False  # True for LocalizedReaderV5 with 3D depth-selective head


@dataclass(frozen=True)
class SlabOutput:
    """Unified output of SurfaceSlabReader.predict_slab()."""

    ink_prob: torch.Tensor  # (B, H, W) float32 in [0, 1]
    ink_logit: torch.Tensor  # (B, H, W) float32 raw ink logits
    dz_layers: torch.Tensor | None = None  # (B, H, W) float32 AutoFocus depth shift in layers
    recto_logit: torch.Tensor | None = None  # (B,) float32 logit for 'layer order is verso->recto'
    ink_3d_logit: torch.Tensor | None = None  # (B, D_out, H, W) float32 optional depth-selective logits
    witness_prob: torch.Tensor | None = None  # (B, H, W) float32 optional central-7-slice single-sheet witness prob


@runtime_checkable
class SurfaceSlabReader(Protocol):
    """Unified adapter contract wrapping planar 17-layer and volumetric 21-layer readers."""

    spec: ReaderSpec

    @torch.inference_mode()
    def predict_slab(
        self,
        raw_layers: torch.Tensor,  # (B, K, H, W) or (B, C, K, H, W) float32 raw CT [0..255], verso->recto
        valid_mask: torch.Tensor,  # (B, K, H, W) bool (in-crop & ct > 0)
    ) -> SlabOutput: ...

    @torch.inference_mode()
    def predict_polarity(
        self,
        raw_layers: torch.Tensor,  # (B, K, H, W) or (B, C, K, H, W) float32
        valid_mask: torch.Tensor,  # (B, K, H, W) bool
    ) -> torch.Tensor | None: ...  # (B,) float32 logit or None if unsupported
