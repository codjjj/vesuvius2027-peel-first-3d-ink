"""Unified 256^3 crop-based 3D ink predictor contract (Vesuvius 2027 3D Ink Prize)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
import torch


class CropPredictor(ABC):
    """Contract enforced for every 3D ink predictor evaluated by the harness.

    Strictly complies with the 3D Ink Detection Prize inference rules:
    - Input is ONLY a single <= 2.5 mm 3D crop (e.g., 256^3 uint8 voxels at 8-9.4 um)
      plus an optional unit outward vector (z, y, x) from the umbilicus to the crop center.
    - ZERO mesh/segmentation dependency and ZERO per-scroll fine-tuning.
    """

    name: str = "unnamed"

    @abstractmethod
    def predict_crop(
        self,
        crop_u8: np.ndarray,
        outward_zyx: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict dense 3D ink probability map for a single (D, H, W) uint8 CT crop.

        Returns:
            pred: float32 torch.Tensor of shape (D, H, W) on GPU or CPU, values in [0, 1].
            valid: optional float32 torch.Tensor of shape (D, H, W) indicating valid prediction
                support (used as denominator weight during Gaussian overlap blending), or None
                for uniform validity = 1.
        """

    def reset_stats(self) -> None:
        """Optional hook called before starting a benchmark run."""

    def close(self) -> None:
        """Optional hook to free GPU memory after finishing a benchmark run."""
