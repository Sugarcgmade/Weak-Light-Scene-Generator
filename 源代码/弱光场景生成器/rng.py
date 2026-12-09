"""Stable, independent random streams for stochastic scene components."""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class RandomStream(IntEnum):
    """Permanent stream identifiers; existing values must never be changed."""

    PHOTO_POISSON = 1
    GAUSSIAN = 2
    DARK_CURRENT = 3
    PRNU = 4
    HOT_PIXELS = 5


def make_rng(master_seed: int, stream: RandomStream) -> np.random.Generator:
    """Derive one deterministic component RNG from the experiment seed."""

    seed_sequence = np.random.SeedSequence([master_seed, int(stream)])
    return np.random.default_rng(seed_sequence)
