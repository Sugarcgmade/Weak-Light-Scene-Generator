"""Simple background models for the research MVP."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import BackgroundConfig, ImageConfig


def generate_background(
    image: ImageConfig, config: BackgroundConfig
) -> NDArray[np.float32]:
    """Generate a black, constant, or linear-gradient [T, H, W] background."""

    shape = (image.num_frames, image.height, image.width)

    if config.type == "black":
        return np.zeros(shape, dtype=np.float32)

    if config.type == "constant":
        return np.full(shape, config.value, dtype=np.float32)

    if config.type == "gradient":
        if config.direction == "horizontal":
            profile = np.linspace(
                config.start,
                config.end,
                image.width,
                dtype=np.float32,
            )
            frame = np.broadcast_to(profile[np.newaxis, :], (image.height, image.width))
        elif config.direction == "vertical":
            profile = np.linspace(
                config.start,
                config.end,
                image.height,
                dtype=np.float32,
            )
            frame = np.broadcast_to(profile[:, np.newaxis], (image.height, image.width))
        else:
            raise ValueError(f"Unsupported gradient direction: {config.direction}")

        return np.broadcast_to(frame, shape).copy()

    raise ValueError(f"Unsupported background type: {config.type}")
