"""Single-target rendering for the stage-1 MVP."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import ImageConfig, TargetConfig
from .kernel import gaussian_kernel


def render_single_target(
    image: ImageConfig, target: TargetConfig
) -> NDArray[np.float32]:
    """Render one fixed Gaussian target as a [T, H, W] float32 array."""

    center_x, center_y = target.position
    spatial_kernel = gaussian_kernel(
        height=image.height,
        width=image.width,
        center_x=center_x,
        center_y=center_y,
        sigma_x=target.kernel.sigma_x,
        sigma_y=target.kernel.sigma_y,
    )
    frame = np.float32(target.intensity) * spatial_kernel
    return frame[np.newaxis, :, :]
