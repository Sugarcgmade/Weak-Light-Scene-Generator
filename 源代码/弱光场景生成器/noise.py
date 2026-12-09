"""Independent normalized-domain noise and fixed sensor artifacts."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .config import NoiseConfig
from .rng import RandomStream, make_rng


def apply_noise(
    clean: NDArray[np.float32],
    config: NoiseConfig,
    seed: int,
) -> NDArray[np.float32]:
    """Return a noisy copy using independent component random streams."""

    observed = clean.copy()

    if config.prnu.enabled:
        gain_map = _generate_prnu_gain(
            clean.shape[-2:], config.prnu.relative_sigma, seed
        )
        observed = observed * gain_map[np.newaxis, :, :]

    if config.poisson.enabled:
        if np.any(observed < 0.0):
            raise ValueError("Poisson noise requires non-negative clean values")
        rng = make_rng(seed, RandomStream.PHOTO_POISSON)
        rate = observed.astype(np.float64) * config.poisson.photon_scale
        counts = rng.poisson(rate)
        observed = (
            counts.astype(np.float32) / np.float32(config.poisson.photon_scale)
        )

    if config.dark_current.enabled:
        rng = make_rng(seed, RandomStream.DARK_CURRENT)
        rate = config.dark_current.level * config.dark_current.photon_scale
        counts = rng.poisson(rate, size=observed.shape)
        dark_current = (
            counts.astype(np.float32)
            / np.float32(config.dark_current.photon_scale)
        )
        observed = observed + dark_current

    if config.hot_pixels.enabled:
        hot_pixel_map = _generate_hot_pixel_map(
            clean.shape[-2:],
            config.hot_pixels.fraction,
            config.hot_pixels.intensity,
            seed,
        )
        observed = observed + hot_pixel_map[np.newaxis, :, :]

    if config.gaussian.enabled:
        rng = make_rng(seed, RandomStream.GAUSSIAN)
        gaussian = rng.normal(
            loc=config.gaussian.mean,
            scale=config.gaussian.sigma,
            size=observed.shape,
        ).astype(np.float32)
        observed = observed + gaussian

    return observed.astype(np.float32, copy=False)


def _generate_prnu_gain(
    spatial_shape: tuple[int, int],
    relative_sigma: float,
    seed: int,
) -> NDArray[np.float32]:
    if relative_sigma == 0.0:
        return np.ones(spatial_shape, dtype=np.float32)

    rng = make_rng(seed, RandomStream.PRNU)
    deviations = rng.normal(0.0, relative_sigma, size=spatial_shape)
    deviations -= deviations.mean()
    gain_map = np.clip(1.0 + deviations, 0.0, None)
    gain_map /= gain_map.mean()
    return gain_map.astype(np.float32)


def _generate_hot_pixel_map(
    spatial_shape: tuple[int, int],
    fraction: float,
    intensity: float,
    seed: int,
) -> NDArray[np.float32]:
    pixel_count = spatial_shape[0] * spatial_shape[1]
    hot_pixel_count = min(pixel_count, math.ceil(fraction * pixel_count))
    hot_pixel_map = np.zeros(spatial_shape, dtype=np.float32)
    if hot_pixel_count == 0 or intensity == 0.0:
        return hot_pixel_map

    rng = make_rng(seed, RandomStream.HOT_PIXELS)
    flat_indices = rng.choice(pixel_count, size=hot_pixel_count, replace=False)
    hot_pixel_map.flat[flat_indices] = np.float32(intensity)
    return hot_pixel_map
