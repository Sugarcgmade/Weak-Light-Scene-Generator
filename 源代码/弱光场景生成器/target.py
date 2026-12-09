"""Single-target rendering for the research scene generator."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import ImageConfig, TargetConfig
from .kernel import spot_kernel


def render_single_target(
    image: ImageConfig, target: TargetConfig
) -> NDArray[np.float32]:
    """Render one fixed emitter as a [T, H, W] float32 array."""
    profile = spot_kernel(image.height, image.width, *target.position, target.kernel)
    if target.intensity == 0:
        return np.zeros((1, image.height, image.width), dtype=np.float32)
    if target.intensity_mode == "flux":
        scale = np.sum(profile, dtype=np.float64)
    elif target.intensity_mode == "peak":
        # The original Gaussian uses the continuous peak, including at subpixel centers.
        scale = 1.0 if target.kernel.type == "gaussian" else profile.max()
    else:
        raise ValueError(f"Unsupported intensity mode: {target.intensity_mode}")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The target has no representable sampled profile. Increase its size.")
    if target.intensity_mode == "peak" and target.kernel.type == "gaussian":
        frame = np.float32(target.intensity) * profile
    else:
        frame = (profile.astype(np.float64, copy=False) / scale) * target.intensity
    if not np.isfinite(frame).all() or frame.max() > np.finfo(np.float32).max:
        raise ValueError("Target exceeds float32 range. Reduce its intensity.")
    return frame.astype(np.float32, copy=False)[np.newaxis, :, :]
