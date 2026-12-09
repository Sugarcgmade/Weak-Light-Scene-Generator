"""Spatial target kernels for the research scene generator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .config import SpotKernelConfig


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


def spot_kernel(
    height: int, width: int, center_x: float, center_y: float, kernel: SpotKernelConfig
) -> NDArray:
    """Sample a possibly rotated emitter profile on the pixel-center grid."""
    if kernel.type == "gaussian" and kernel.angle_deg % 360 == 0:
        return gaussian_kernel(height, width, center_x, center_y, kernel.sigma_x, kernel.sigma_y)

    dx = np.arange(width, dtype=np.float64)[None, :] - center_x
    dy = np.arange(height, dtype=np.float64)[:, None] - center_y
    angle = np.deg2rad(kernel.angle_deg % 360)
    cosine, sine = np.cos(angle), np.sin(angle)
    u = (cosine * dx + sine * dy) / kernel.sigma_x
    v = (-sine * dx + cosine * dy) / kernel.sigma_y
    with np.errstate(over="ignore", under="ignore"):
        q = u**2 + v**2
        if kernel.type == "gaussian":
            return np.exp(-0.5 * q)
        if kernel.type == "flat_top":
            return np.exp(-0.5 * q**4)
        if kernel.type == "ring":
            return np.exp(-0.5 * ((np.sqrt(q) - 1.0) / 0.22)**2)
        if kernel.type == "double_lobe":
            return sum(np.exp(-0.5 * (((u - center) / 0.45)**2 + v**2)) for center in (-1, 1))
        if kernel.type == "comet":
            spread = np.where(u >= 0, 2.4, 0.65)
            return np.exp(-0.5 * ((u / spread)**2 + v**2))
        if kernel.type == "moffat":
            return (1 + q)**-2.5
    raise ValueError(f"Unknown spot shape: {kernel.type}")
