"""Save generated scenes as self-contained experiment directories."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from .config import SceneConfig


ARRAY_NAMES = ("observed", "clean", "signal", "background")


def save_experiment(
    config: SceneConfig,
    arrays: Mapping[str, NDArray[np.float32]],
    output_root: str | Path = "outputs",
) -> Path:
    """Save one generated scene and return its new experiment directory."""

    _validate_arrays(config, arrays)
    experiment_dir = _create_experiment_dir(
        Path(output_root), config.experiment.name
    )
    arrays_dir = experiment_dir / "arrays"
    frames_dir = experiment_dir / "frames"
    annotations_dir = experiment_dir / "annotations"
    arrays_dir.mkdir()
    frames_dir.mkdir()
    annotations_dir.mkdir()

    resolved_config = _resolved_config(config)
    config_path = experiment_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            resolved_config,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    for name in ARRAY_NAMES:
        array = arrays[name]
        np.save(arrays_dir / f"{name}.npy", array, allow_pickle=False)
        for frame_index, frame in enumerate(array):
            preview = _to_preview_image(frame)
            preview.save(frames_dir / f"{name}_{frame_index:04d}.png")

    annotations = _build_annotations(config)
    annotations_path = annotations_dir / "targets.json"
    annotations_path.write_text(
        json.dumps(annotations, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return experiment_dir


def _validate_arrays(
    config: SceneConfig,
    arrays: Mapping[str, NDArray[np.float32]],
) -> None:
    expected_shape = (
        config.image.num_frames,
        config.image.height,
        config.image.width,
    )
    for name in ARRAY_NAMES:
        if name not in arrays:
            raise ValueError(f"Missing generated array: {name}")
        array = arrays[name]
        if array.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}; got {array.shape}"
            )
        if array.dtype != np.float32:
            raise ValueError(f"{name} must have dtype float32; got {array.dtype}")


def _create_experiment_dir(output_root: Path, experiment_name: str) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_directory_name(experiment_name)

    suffix = 0
    while True:
        directory_name = safe_name if suffix == 0 else f"{safe_name}_{suffix:03d}"
        candidate = output_root / directory_name
        try:
            candidate.mkdir()
        except FileExistsError:
            suffix += 1
            continue
        return candidate


def _safe_directory_name(name: str) -> str:
    safe_name = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("._")
    return safe_name or "experiment"


def _to_preview_image(frame: NDArray[np.float32]) -> Image.Image:
    clipped = np.clip(frame, 0.0, 1.0)
    pixels = np.rint(clipped * 255.0).astype(np.uint8)
    return Image.fromarray(pixels)


def _build_annotations(config: SceneConfig) -> dict[str, Any]:
    target = config.targets.items[0]
    x, y = target.position
    return {
        "num_frames": config.image.num_frames,
        "coordinate_system": {
            "origin": "top-left",
            "x_direction": "right",
            "y_direction": "down",
        },
        "targets": [
            {
                "target_id": 0,
                "frame": 0,
                "position": {"x": x, "y": y},
                "intensity": target.intensity,
                "kernel": {
                    "type": target.kernel.type,
                    "sigma_x": target.kernel.sigma_x,
                    "sigma_y": target.kernel.sigma_y,
                },
            }
        ],
    }


def _resolved_config(config: SceneConfig) -> dict[str, Any]:
    resolved = _to_serializable(asdict(config))
    background = resolved["background"]
    if config.background.type == "black":
        resolved["background"] = {"type": background["type"]}
    elif config.background.type == "constant":
        resolved["background"] = {
            "type": background["type"],
            "value": background["value"],
        }
    else:
        resolved["background"] = {
            "type": background["type"],
            "start": background["start"],
            "end": background["end"],
            "direction": background["direction"],
        }
    return resolved


def _to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_serializable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_serializable(item) for item in value]
    if isinstance(value, list):
        return [_to_serializable(item) for item in value]
    return value
