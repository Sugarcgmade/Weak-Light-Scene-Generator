"""Scene generation orchestration for the research MVP."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .background import generate_background
from .config import SceneConfig
from .noise import apply_noise
from .target import render_single_target


def generate_scene(config: SceneConfig) -> dict[str, NDArray[np.float32]]:
    """Generate one configured scene entirely in memory."""

    target = config.targets.items[0]
    signal = render_single_target(config.image, target)
    background = generate_background(config.image, config.background)
    clean = signal + background
    observed = apply_noise(clean, config.noise, config.experiment.seed)
    return {
        "observed": observed,
        "clean": clean,
        "signal": signal,
        "background": background,
    }
