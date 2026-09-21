"""Generate and validate a stage-3 single-target example in memory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from weak_light_scene_generator import generate_scene, load_config, save_experiment


def main() -> None:
    if len(sys.argv) not in {2, 3}:
        raise SystemExit(
            "Usage: python examples/generate_example.py CONFIG.yaml [OUTPUT_ROOT]"
        )

    config_path = Path(sys.argv[1])
    output_root = Path(sys.argv[2]) if len(sys.argv) == 3 else Path("outputs")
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

    experiment_dir = save_experiment(config, arrays, output_root)
    for name, array in arrays.items():
        saved = np.load(experiment_dir / "arrays" / f"{name}.npy")
        assert np.array_equal(saved, array)

    annotations = json.loads(
        (experiment_dir / "annotations" / "targets.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(annotations["targets"]) == 1
    assert (experiment_dir / "config.yaml").is_file()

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
    print(f"saved experiment: {experiment_dir}")
    print("saved arrays match in-memory arrays: PASS")
    print("stage 4 validation: PASS")


if __name__ == "__main__":
    main()
