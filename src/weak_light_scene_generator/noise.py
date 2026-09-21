"""Gaussian and Poisson noise for the research MVP."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import NoiseConfig


def apply_noise(
    clean: NDArray[np.float32],
    config: NoiseConfig,
    seed: int,
) -> NDArray[np.float32]:
    """Return a noisy copy of clean using Poisson then Gaussian noise."""

    observed = clean.copy()
    rng = np.random.default_rng(seed)

    if config.poisson.enabled:
        if np.any(observed < 0.0):
            raise ValueError("Poisson noise requires non-negative clean values")
        rate = observed.astype(np.float64) * config.poisson.photon_scale
        counts = rng.poisson(rate)
        observed = (
            counts.astype(np.float32) / np.float32(config.poisson.photon_scale)
        )

    if config.gaussian.enabled:
        gaussian = rng.normal(
            loc=config.gaussian.mean,
            scale=config.gaussian.sigma,
            size=observed.shape,
        ).astype(np.float32)
        observed = observed + gaussian

    return observed.astype(np.float32, copy=False)
