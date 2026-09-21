"""Stage-1 scene generation orchestration."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import SceneConfig
from .target import render_single_target


def generate_scene(config: SceneConfig) -> dict[str, NDArray[np.float32]]:
    """Generate a stage-1 scene entirely in memory.

    Stage 1 has an implicit black background and no noise, so observed, clean,
    and signal contain equal values but are returned as independent arrays.
    """

    target = config.targets.items[0]
    signal = render_single_target(config.image, target)
    clean = signal.copy()
    observed = clean.copy()
    return {"observed": observed, "clean": clean, "signal": signal}
