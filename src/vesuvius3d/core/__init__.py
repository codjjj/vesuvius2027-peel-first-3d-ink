"""Core 3D CT restoration, sheet bridging, face competition, and sharp 3D splatting."""

from .restorer import (
    DOG_COEFS,
    DOG_SIGMAS,
    ConvBlock3D,
    DoGSharpen,
    UNet3DRestorer,
    build_restorer_input,
    dog_sharpen,
    load_restorer,
    restore_crop_tiled,
)
from .splat import (
    apply_rev_penalty_and_face_competition,
    harmonic_bridge_sheets,
    raised_cosine_kernel,
    splat_autofocus_raised_cosine,
    splat_tapered_voronoi,
)

__all__ = [
    "DOG_COEFS",
    "DOG_SIGMAS",
    "ConvBlock3D",
    "DoGSharpen",
    "UNet3DRestorer",
    "build_restorer_input",
    "dog_sharpen",
    "load_restorer",
    "restore_crop_tiled",
    "apply_rev_penalty_and_face_competition",
    "harmonic_bridge_sheets",
    "raised_cosine_kernel",
    "splat_autofocus_raised_cosine",
    "splat_tapered_voronoi",
]
