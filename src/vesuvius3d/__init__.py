"""Vesuvius Challenge 2027 3D Ink Detection toolkit."""

from .contracts import (
    CropInput,
    CropPrediction,
    CropPredictor3D,
    ReaderSpec,
    SlabOutput,
    SurfaceSlabReader,
)
from .reserved_guard import (
    DEFAULT_CONFIG_PATH,
    ReservedRegionViolationError,
    ReservedZGuard,
    TrainingRegionLogger,
    assert_crop_allowed,
    get_reserved_z_start,
    is_crop_allowed,
    is_eligible_scroll,
    load_eligible_scrolls,
    normalize_scroll_id,
    normalize_volume_id,
)

__all__ = [
    "CropInput",
    "CropPrediction",
    "CropPredictor3D",
    "DEFAULT_CONFIG_PATH",
    "ReaderSpec",
    "ReservedRegionViolationError",
    "ReservedZGuard",
    "SlabOutput",
    "SurfaceSlabReader",
    "TrainingRegionLogger",
    "assert_crop_allowed",
    "get_reserved_z_start",
    "is_crop_allowed",
    "is_eligible_scroll",
    "load_eligible_scrolls",
    "normalize_scroll_id",
    "normalize_volume_id",
]
