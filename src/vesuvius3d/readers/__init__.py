"""Pluggable 2.5D and 3D volumetric slab ink readers."""

from .koine_planar import (
    KOINE_PRESET_SPECS,
    KoinePlanarAdapter,
    Local3DStem2DUNet,
    count_unique_params,
    fast_mad,
    load_koine_planar,
    recalibrate_label_smoothed_logit,
    recalibrate_label_smoothed_prob,
    remap_kalamos_planar_state_dict,
    sanitize_koine_config,
)
from .volumetric_v5 import (
    AutoFocus3D,
    DepthPool,
    DepthSelectiveInkHead3D,
    DualPhysicsStem3D,
    LocalizedReaderV5,
    LocalizedReaderV5Adapter,
    VolumetricReader,
    build_localized_v5_spec,
)

__all__ = [
    "KOINE_PRESET_SPECS",
    "KoinePlanarAdapter",
    "Local3DStem2DUNet",
    "count_unique_params",
    "fast_mad",
    "load_koine_planar",
    "recalibrate_label_smoothed_logit",
    "recalibrate_label_smoothed_prob",
    "remap_kalamos_planar_state_dict",
    "sanitize_koine_config",
    "AutoFocus3D",
    "DepthPool",
    "DepthSelectiveInkHead3D",
    "DualPhysicsStem3D",
    "LocalizedReaderV5",
    "LocalizedReaderV5Adapter",
    "VolumetricReader",
    "build_localized_v5_spec",
]
