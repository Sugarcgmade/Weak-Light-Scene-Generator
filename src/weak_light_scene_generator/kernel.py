"""Spatial target kernels for the stage-1 MVP."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def gaussian_kernel(
    height: int,
    width: int,
    center_x: float,
    center_y: float,
    sigma_x: float,
    sigma_y: float,
) -> NDArray[np.float32]:
    """Return a peak-normalized 2-D Gaussian sampled at pixel centers."""

    y_grid, x_grid = np.indices((height, width), dtype=np.float32)
    exponent = -0.5 * (
        ((x_grid - center_x) / sigma_x) ** 2
        + ((y_grid - center_y) / sigma_y) ** 2
    )
    return np.exp(exponent).astype(np.float32, copy=False)
