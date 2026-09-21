"""Generate and validate a stage-3 single-target example in memory."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from weak_light_scene_generator import generate_scene, load_config


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python examples/generate_example.py CONFIG.yaml")

    config_path = Path(sys.argv[1])
    config = load_config(config_path)
    arrays = generate_scene(config)

    expected_shape = (
        config.image.num_frames,
        config.image.height,
        config.image.width,
    )
    for name, array in arrays.items():
        assert array.shape == expected_shape, (name, array.shape, expected_shape)
        assert array.dtype == np.float32, (name, array.dtype)

    assert np.array_equal(
        arrays["clean"], arrays["signal"] + arrays["background"]
    )
    if not config.noise.poisson.enabled and not config.noise.gaussian.enabled:
        assert np.array_equal(arrays["observed"], arrays["clean"])

    x, y = config.targets.items[0].position
    peak = arrays["signal"][0, int(y), int(x)]
    expected_peak = config.targets.items[0].intensity
    assert np.isclose(peak, expected_peak)

    print(f"experiment: {config.experiment.name}")
    print(f"shape: {arrays['observed'].shape}")
    print(f"dtype: {arrays['observed'].dtype}")
    print(f"target position: ({x}, {y})")
    print(f"target peak: {float(peak):.6f}")
    print(
        "background range: "
        f"[{float(arrays['background'].min()):.6f}, "
        f"{float(arrays['background'].max()):.6f}]"
    )
    residual = arrays["observed"] - arrays["clean"]
    print(f"noise residual mean: {float(residual.mean()):.6f}")
    print(f"noise residual std: {float(residual.std()):.6f}")
    print("clean == signal + background: PASS")
    print("stage 3 validation: PASS")


if __name__ == "__main__":
    main()
