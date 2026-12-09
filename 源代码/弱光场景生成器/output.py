"""Save generated scenes as self-contained experiment directories."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from platform import python_version
from typing import Any, Mapping

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from .config import SceneConfig
from .generator import generate_scene
from .rng import RandomStream


ARRAY_NAMES = ("observed", "clean", "signal", "background")
WEAKLIGHTLAB_FILES = {
    "D": "D_混合图像.tif",
    "B": "B_背景真值.tif",
    "T": "T_光斑真值.tif",
    "N": "N_噪声真值.tif",
}
MASK_NAME = "D_混合图像_目标掩膜.png"
ROI_NAME = "D_混合图像.weaklight.json"
MASK_PEAK_FRACTION = 0.01
ANNOTATION_VERSION = "synthetic-peak-mask-v1.0"
COORDINATE_SYSTEM = {
    "origin": "top-left",
    "x_direction": "right",
    "y_direction": "down",
}
NOISE_STEPS = (
    ("prnu", RandomStream.PRNU, "multiply by gain clipped at zero then mean-normalized"),
    ("poisson", RandomStream.PHOTO_POISSON, "replace intensity with scaled Poisson counts"),
    ("dark_current", RandomStream.DARK_CURRENT, "add scaled dark-current Poisson counts"),
    ("hot_pixels", RandomStream.HOT_PIXELS, "add fixed hot-pixel offsets"),
    ("gaussian", RandomStream.GAUSSIAN, "add Gaussian noise"),
)


def save_experiment(
    config: SceneConfig,
    arrays: Mapping[str, NDArray[np.float32]],
    output_root: str | Path = "输出",
) -> Path:
    """Save one generated scene and return its new experiment directory."""

    _validate_arrays(config, arrays)
    experiment_dir = _create_experiment_dir(
        Path(output_root), config.experiment.name
    )
    arrays_dir = experiment_dir / "数组"
    frames_dir = experiment_dir / "预览图"
    annotations_dir = experiment_dir / "标注"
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

    mask, region = _target_region(arrays["signal"][0], config)
    Image.fromarray(mask).save(annotations_dir / "目标掩膜.png")
    annotations = _build_annotations(config)
    annotations["target_region"] = region
    annotations_path = annotations_dir / "targets.json"
    annotations_path.write_text(
        json.dumps(annotations, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return experiment_dir


def save_weaklightlab_dataset(
    dataset_name: str,
    configs: Sequence[SceneConfig],
    output_root: str | Path = "输出",
) -> Path:
    """Generate one sample per config and save a new WeakLightLab dataset."""

    _validate_dataset_name(dataset_name)
    if not configs:
        raise ValueError("数据集至少需要一份场景配置。")

    generator = _generator_info()
    with ExitStack() as cleanup:
        dataset_dir = _create_available_dir(Path(output_root), dataset_name)
        cleanup.callback(dataset_dir.rmdir)

        for index, config in enumerate(configs, start=1):
            image_id = f"{index:03d}"
            arrays = generate_scene(config)
            _validate_arrays(config, arrays)
            frames = {
                "D": arrays["observed"][0],
                "B": arrays["background"][0],
                "T": arrays["signal"][0],
                "N": arrays["observed"][0] - arrays["clean"][0],
            }
            sample_dir = dataset_dir / image_id
            sample_dir.mkdir()
            cleanup.callback(sample_dir.rmdir)
            for component, frame in frames.items():
                if not np.isfinite(frame).all():
                    raise ValueError(
                        f"样本 {image_id} 的 {component} 含非有限值，请检查生成参数。"
                    )
                path = sample_dir / WEAKLIGHTLAB_FILES[component]
                cleanup.callback(path.unlink, missing_ok=True)
                Image.fromarray(frame).save(path, format="TIFF")

            mask, region = _target_region(frames["T"], config)
            mask_path = sample_dir / MASK_NAME
            cleanup.callback(mask_path.unlink, missing_ok=True)
            Image.fromarray(mask).save(mask_path)
            roi_path = sample_dir / ROI_NAME
            cleanup.callback(roi_path.unlink, missing_ok=True)
            annotation = {
                "image_id": Path(WEAKLIGHTLAB_FILES["D"]).stem,
                "image_width": config.image.width,
                "image_height": config.image.height,
                "rois": [region["roi"]] if region["roi"] is not None else [],
                "target_region": region,
            }
            roi_path.write_text(json.dumps(annotation, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

            metadata = _weaklightlab_metadata(config, dataset_dir.name, image_id, generator)
            metadata["files"] = {**metadata["files"], "target_mask": MASK_NAME, "target_rois": ROI_NAME}
            metadata["target_annotation"] = region
            path = sample_dir / "metadata.json"
            cleanup.callback(path.unlink, missing_ok=True)
            path.write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        cleanup.pop_all()
    return dataset_dir


def _validate_dataset_name(name: str) -> None:
    device_name = name.split(".", 1)[0].rstrip().upper()
    if (
        not name
        or name.endswith((".", " "))
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        or re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", device_name)
    ):
        raise ValueError("请使用有效的 Windows 文件夹名称作为数据集名称。")


def _weaklightlab_metadata(
    config: SceneConfig,
    dataset_name: str,
    image_id: str,
    generator: dict[str, str],
) -> dict[str, Any]:
    noise_steps = [
        {"type": name, "operation": operation, "stream_id": int(stream)}
        for name, stream, operation in NOISE_STEPS
        if getattr(config.noise, name).enabled
    ]
    return {
        "dataset_name": dataset_name,
        "image_id": image_id,
        "image": {
            "width": config.image.width,
            "height": config.image.height,
            "format": "TIFF",
            "dtype": "float32",
            "channels": 1,
        },
        "files": WEAKLIGHTLAB_FILES,
        "sources": {"background": "procedural", "target": "procedural"},
        "coordinate_system": COORDINATE_SYSTEM,
        "noise": {
            "enabled": bool(noise_steps),
            "background_contains_noise": False,
            "definition": "N = float32(D - clean), where clean = float32(B + T)",
            "steps_after_clean": noise_steps,
            "seed_derivation": "numpy.random.default_rng(SeedSequence([config.experiment.seed, stream_id]))",
        },
        "postprocessing": [],
        "generator": generator,
        "config": _resolved_config(config),
    }


def _generator_info() -> dict[str, str]:
    # Hash the running generation sources, including any uncommitted changes.
    digest = sha256()
    for name in ("background", "config", "generator", "kernel", "noise", "rng", "target"):
        source = Path(__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
        digest.update(f"{name}\0{source}\0".encode("utf-8"))
    return {
        "name": "Weak-Light-Scene-Generator",
        "version": f"sha256:{digest.hexdigest()}",
        "python": python_version(),
        "numpy": np.__version__,
    }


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
    safe_name = _safe_directory_name(experiment_name)
    dated_name = f"{safe_name}_{date.today():%Y%m%d}"
    return _create_available_dir(output_root, dated_name)


def _create_available_dir(output_root: Path, base_name: str) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        directory_name = base_name if suffix == 0 else f"{base_name}_{suffix:03d}"
        candidate = output_root / directory_name
        try:
            candidate.mkdir()
        except FileExistsError:
            suffix += 1
            continue
        return candidate


def _safe_directory_name(name: str) -> str:
    safe_name = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("._")
    return safe_name or "实验"


def _to_preview_image(frame: NDArray[np.float32]) -> Image.Image:
    clipped = np.clip(frame, 0.0, 1.0)
    pixels = np.rint(clipped * 255.0).astype(np.uint8)
    return Image.fromarray(pixels)


def _target_region(signal: NDArray[np.float32], config: SceneConfig) -> tuple[NDArray[np.uint8], dict[str, Any]]:
    """Compute the 1% peak mask and half-open bounding box from target truth."""
    return _target_region_at(signal, config.targets.items[0].position)


def _target_region_at(signal: NDArray[np.float32], center: tuple[float, float]) -> tuple[NDArray[np.uint8], dict[str, Any]]:
    """Compute the same annotation for one target and its recorded center."""
    if signal.ndim != 2 or not np.isfinite(signal).all() or np.any(signal < 0):
        raise ValueError("目标真值须为有限、非负的二维数组。")
    peak = float(signal.max())
    selected = signal.astype(np.float64) >= peak * MASK_PEAK_FRACTION if peak > 0 else np.zeros(signal.shape, dtype=bool)
    mask = selected.astype(np.uint8) * 255
    ys, xs = np.nonzero(selected)
    roi = None
    if xs.size:
        x, y = int(xs.min()), int(ys.min())
        roi = {"x": x, "y": y, "w": int(xs.max()) - x + 1, "h": int(ys.max()) - y + 1}
    center_x, center_y = center
    region = {
        "version": ANNOTATION_VERSION,
        "threshold": {"method": "frame_sampled_peak_fraction", "fraction": MASK_PEAK_FRACTION,
                      "peak": peak, "value": peak * MASK_PEAK_FRACTION, "comparison": ">="},
        "mask_values": {"background": 0, "target": 255},
        "roi": roi,
        "center_xy_pixel_indices": [center_x, center_y],
        "touches_image_edge": bool(xs.size and (xs.min() == 0 or ys.min() == 0 or
                                        xs.max() == signal.shape[1] - 1 or ys.max() == signal.shape[0] - 1)),
    }
    return mask, region


def _build_annotations(config: SceneConfig) -> dict[str, Any]:
    target = config.targets.items[0]
    x, y = target.position
    return {
        "num_frames": config.image.num_frames,
        "coordinate_system": COORDINATE_SYSTEM,
        "targets": [
            {
                "target_id": 0,
                "frame": 0,
                "position": {"x": x, "y": y},
                "intensity": target.intensity,
                "intensity_mode": target.intensity_mode,
                "kernel": asdict(target.kernel),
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
