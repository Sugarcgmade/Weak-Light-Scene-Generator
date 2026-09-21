"""Scene generation orchestration for the research MVP."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .background import generate_background
from .config import SceneConfig
from .target import render_single_target


def generate_scene(config: SceneConfig) -> dict[str, NDArray[np.float32]]:
    """Generate a stage-2 scene entirely in memory.

    Stage 2 has no noise, so observed and clean contain equal values but are
    returned as independent arrays.
    """

    target = config.targets.items[0]
    signal = render_single_target(config.image, target)
    background = generate_background(config.image, config.background)
    clean = signal + background
    observed = clean.copy()
    return {
        "observed": observed,
        "clean": clean,
        "signal": signal,
        "background": background,
    }
