"""YAML configuration loading and validation for the research MVP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


class ConfigError(ValueError):
    """Raised when a scene configuration is invalid."""


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "实验"
    seed: int = 0


@dataclass(frozen=True)
class ImageConfig:
    height: int
    width: int
    num_frames: int = 1


@dataclass(frozen=True)
class BackgroundConfig:
    type: str = "black"
    value: float = 0.0
    start: float = 0.0
    end: float = 0.0
    direction: str = "horizontal"


@dataclass(frozen=True)
class GaussianNoiseConfig:
    enabled: bool = False
    mean: float = 0.0
    sigma: float = 0.0


@dataclass(frozen=True)
class PoissonNoiseConfig:
    enabled: bool = False
    photon_scale: float = 1.0


@dataclass(frozen=True)
class DarkCurrentNoiseConfig:
    enabled: bool = False
    level: float = 0.0
    photon_scale: float = 1.0


@dataclass(frozen=True)
class PrnuNoiseConfig:
    enabled: bool = False
    relative_sigma: float = 0.0


@dataclass(frozen=True)
class HotPixelsNoiseConfig:
    enabled: bool = False
    fraction: float = 0.0
    intensity: float = 0.0


@dataclass(frozen=True)
class NoiseConfig:
    gaussian: GaussianNoiseConfig
    poisson: PoissonNoiseConfig
    dark_current: DarkCurrentNoiseConfig
    prnu: PrnuNoiseConfig
    hot_pixels: HotPixelsNoiseConfig


@dataclass(frozen=True)
class SpotKernelConfig:
    type: str = "gaussian"
    sigma_x: float = 2.0
    sigma_y: float = 2.0
    angle_deg: float = 0.0


# Existing notebooks construct this class by its original name.
GaussianKernelConfig = SpotKernelConfig
SPOT_SHAPES = ("gaussian", "flat_top", "ring", "double_lobe", "comet", "moffat")


@dataclass(frozen=True)
class TargetConfig:
    position: tuple[float, float]
    intensity: float
    kernel: SpotKernelConfig
    intensity_mode: str = "peak"


@dataclass(frozen=True)
class TargetsConfig:
    count: int
    items: tuple[TargetConfig, ...]


@dataclass(frozen=True)
class SceneConfig:
    experiment: ExperimentConfig
    image: ImageConfig
    background: BackgroundConfig
    noise: NoiseConfig
    targets: TargetsConfig


def load_config(path: str | Path) -> SceneConfig:
    """Load a scene configuration from YAML."""

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file does not exist: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    root = _as_mapping(raw, "root")
    _reject_unknown(
        root,
        {"experiment", "image", "background", "noise", "targets"},
        "root",
    )

    experiment = _parse_experiment(root.get("experiment", {}))
    image = _parse_image(_required(root, "image", "root"))
    background = _parse_background(root.get("background", {}))
    noise = _parse_noise(root.get("noise", {}))
    targets = _parse_targets(_required(root, "targets", "root"), image)
    return SceneConfig(
        experiment=experiment,
        image=image,
        background=background,
        noise=noise,
        targets=targets,
    )


def _parse_experiment(value: Any) -> ExperimentConfig:
    data = _as_mapping(value, "experiment")
    _reject_unknown(data, {"name", "seed"}, "experiment")

    name = data.get("name", "实验")
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("experiment.name must be a non-empty string")

    seed = _as_nonnegative_int(data.get("seed", 0), "experiment.seed")
    return ExperimentConfig(name=name.strip(), seed=seed)


def _parse_image(value: Any) -> ImageConfig:
    data = _as_mapping(value, "image")
    _reject_unknown(data, {"height", "width", "num_frames"}, "image")

    height = _as_positive_int(_required(data, "height", "image"), "image.height")
    width = _as_positive_int(_required(data, "width", "image"), "image.width")
    num_frames = _as_positive_int(data.get("num_frames", 1), "image.num_frames")
    if num_frames != 1:
        raise ConfigError("current MVP only supports image.num_frames = 1")

    return ImageConfig(height=height, width=width, num_frames=num_frames)


def _parse_background(value: Any) -> BackgroundConfig:
    data = _as_mapping(value, "background")
    background_type = data.get("type", "black")

    if background_type == "black":
        _reject_unknown(data, {"type"}, "background")
        return BackgroundConfig(type="black")

    if background_type == "constant":
        _reject_unknown(data, {"type", "value"}, "background")
        background_value = _as_unit_float(
            _required(data, "value", "background"), "background.value"
        )
        return BackgroundConfig(type="constant", value=background_value)

    if background_type == "gradient":
        _reject_unknown(
            data,
            {"type", "start", "end", "direction"},
            "background",
        )
        start = _as_unit_float(
            _required(data, "start", "background"), "background.start"
        )
        end = _as_unit_float(
            _required(data, "end", "background"), "background.end"
        )
        direction = data.get("direction", "horizontal")
        if direction not in {"horizontal", "vertical"}:
            raise ConfigError(
                "background.direction must be 'horizontal' or 'vertical'"
            )
        return BackgroundConfig(
            type="gradient",
            start=start,
            end=end,
            direction=direction,
        )

    raise ConfigError("background.type must be 'black', 'constant', or 'gradient'")


def _parse_noise(value: Any) -> NoiseConfig:
    data = _as_mapping(value, "noise")
    _reject_unknown(
        data,
        {"gaussian", "poisson", "dark_current", "prnu", "hot_pixels"},
        "noise",
    )

    gaussian_data = _as_mapping(data.get("gaussian", {}), "noise.gaussian")
    _reject_unknown(
        gaussian_data,
        {"enabled", "mean", "sigma"},
        "noise.gaussian",
    )
    gaussian_enabled = _as_bool(
        gaussian_data.get("enabled", False), "noise.gaussian.enabled"
    )
    gaussian_mean = _as_float(
        gaussian_data.get("mean", 0.0), "noise.gaussian.mean"
    )
    if gaussian_enabled and "sigma" not in gaussian_data:
        raise ConfigError("missing required field: noise.gaussian.sigma")
    gaussian_sigma = _as_nonnegative_float(
        gaussian_data.get("sigma", 0.0), "noise.gaussian.sigma"
    )

    poisson_data = _as_mapping(data.get("poisson", {}), "noise.poisson")
    _reject_unknown(
        poisson_data,
        {"enabled", "photon_scale"},
        "noise.poisson",
    )
    poisson_enabled = _as_bool(
        poisson_data.get("enabled", False), "noise.poisson.enabled"
    )
    if poisson_enabled and "photon_scale" not in poisson_data:
        raise ConfigError("missing required field: noise.poisson.photon_scale")
    photon_scale = _as_positive_float(
        poisson_data.get("photon_scale", 1.0),
        "noise.poisson.photon_scale",
    )

    dark_current_data = _as_mapping(
        data.get("dark_current", {}), "noise.dark_current"
    )
    _reject_unknown(
        dark_current_data,
        {"enabled", "level", "photon_scale"},
        "noise.dark_current",
    )
    dark_current_enabled = _as_bool(
        dark_current_data.get("enabled", False),
        "noise.dark_current.enabled",
    )
    if dark_current_enabled and "level" not in dark_current_data:
        raise ConfigError("missing required field: noise.dark_current.level")
    if dark_current_enabled and "photon_scale" not in dark_current_data:
        raise ConfigError(
            "missing required field: noise.dark_current.photon_scale"
        )
    dark_current_level = _as_unit_float(
        dark_current_data.get("level", 0.0),
        "noise.dark_current.level",
    )
    dark_current_photon_scale = _as_positive_float(
        dark_current_data.get("photon_scale", 1.0),
        "noise.dark_current.photon_scale",
    )

    prnu_data = _as_mapping(data.get("prnu", {}), "noise.prnu")
    _reject_unknown(
        prnu_data,
        {"enabled", "relative_sigma"},
        "noise.prnu",
    )
    prnu_enabled = _as_bool(
        prnu_data.get("enabled", False), "noise.prnu.enabled"
    )
    if prnu_enabled and "relative_sigma" not in prnu_data:
        raise ConfigError("missing required field: noise.prnu.relative_sigma")
    prnu_relative_sigma = _as_unit_float(
        prnu_data.get("relative_sigma", 0.0),
        "noise.prnu.relative_sigma",
    )

    hot_pixels_data = _as_mapping(
        data.get("hot_pixels", {}), "noise.hot_pixels"
    )
    _reject_unknown(
        hot_pixels_data,
        {"enabled", "fraction", "intensity"},
        "noise.hot_pixels",
    )
    hot_pixels_enabled = _as_bool(
        hot_pixels_data.get("enabled", False),
        "noise.hot_pixels.enabled",
    )
    if hot_pixels_enabled and "fraction" not in hot_pixels_data:
        raise ConfigError("missing required field: noise.hot_pixels.fraction")
    if hot_pixels_enabled and "intensity" not in hot_pixels_data:
        raise ConfigError("missing required field: noise.hot_pixels.intensity")
    hot_pixels_fraction = _as_unit_float(
        hot_pixels_data.get("fraction", 0.0),
        "noise.hot_pixels.fraction",
    )
    hot_pixels_intensity = _as_unit_float(
        hot_pixels_data.get("intensity", 0.0),
        "noise.hot_pixels.intensity",
    )

    return NoiseConfig(
        gaussian=GaussianNoiseConfig(
            enabled=gaussian_enabled,
            mean=gaussian_mean,
            sigma=gaussian_sigma,
        ),
        poisson=PoissonNoiseConfig(
            enabled=poisson_enabled,
            photon_scale=photon_scale,
        ),
        dark_current=DarkCurrentNoiseConfig(
            enabled=dark_current_enabled,
            level=dark_current_level,
            photon_scale=dark_current_photon_scale,
        ),
        prnu=PrnuNoiseConfig(
            enabled=prnu_enabled,
            relative_sigma=prnu_relative_sigma,
        ),
        hot_pixels=HotPixelsNoiseConfig(
            enabled=hot_pixels_enabled,
            fraction=hot_pixels_fraction,
            intensity=hot_pixels_intensity,
        ),
    )


def _parse_targets(value: Any, image: ImageConfig) -> TargetsConfig:
    data = _as_mapping(value, "targets")
    _reject_unknown(data, {"count", "defaults", "items"}, "targets")

    count = _as_positive_int(data.get("count", 1), "targets.count")
    if count != 1:
        raise ConfigError("current MVP only supports targets.count = 1")

    defaults = _as_mapping(data.get("defaults", {}), "targets.defaults")
    _reject_unknown(defaults, {"intensity", "intensity_mode", "kernel"}, "targets.defaults")

    items = data.get("items")
    if not isinstance(items, list):
        raise ConfigError("targets.items must be a list")
    if len(items) != count:
        raise ConfigError(
            f"targets.items must contain exactly {count} item; got {len(items)}"
        )

    item = _as_mapping(items[0], "targets.items[0]")
    _reject_unknown(item, {"position", "intensity", "intensity_mode", "kernel"}, "targets.items[0]")

    position = _parse_position(
        _required(item, "position", "targets.items[0]"), image
    )
    mode = item.get("intensity_mode", defaults.get("intensity_mode", "peak"))
    if mode not in ("peak", "flux"):
        raise ConfigError("target.intensity_mode must be 'peak' or 'flux'")
    read_intensity = _as_nonnegative_float if mode == "flux" else _as_unit_float
    intensity = read_intensity(
        item.get("intensity", defaults.get("intensity", 0.05)),
        "targets.items[0].intensity",
    )

    default_kernel = _as_mapping(defaults.get("kernel", {}), "targets.defaults.kernel")
    item_kernel = _as_mapping(item.get("kernel", {}), "targets.items[0].kernel")
    merged_kernel = dict(default_kernel)
    merged_kernel.update(item_kernel)
    kernel = _parse_kernel(merged_kernel)

    target = TargetConfig(position=position, intensity=intensity, kernel=kernel, intensity_mode=mode)
    return TargetsConfig(count=count, items=(target,))


def _parse_kernel(value: Any) -> SpotKernelConfig:
    data = _as_mapping(value, "target.kernel")
    _reject_unknown(data, {"type", "sigma_x", "sigma_y", "angle_deg"}, "target.kernel")

    kernel_type = data.get("type", "gaussian")
    if kernel_type not in SPOT_SHAPES:
        raise ConfigError(f"target.kernel.type must be one of {SPOT_SHAPES}")

    sigma_x = _as_positive_float(data.get("sigma_x", 2.0), "target.kernel.sigma_x")
    sigma_y = _as_positive_float(data.get("sigma_y", 2.0), "target.kernel.sigma_y")
    angle_deg = _as_float(data.get("angle_deg", 0.0), "target.kernel.angle_deg")
    return SpotKernelConfig(type=kernel_type, sigma_x=sigma_x, sigma_y=sigma_y, angle_deg=angle_deg)


def _parse_position(value: Any, image: ImageConfig) -> tuple[float, float]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise ConfigError("target position must be [x, y]")

    x = _as_float(value[0], "target.position[0]")
    y = _as_float(value[1], "target.position[1]")
    if not 0.0 <= x <= image.width - 1:
        raise ConfigError(f"target x position must be in [0, {image.width - 1}]")
    if not 0.0 <= y <= image.height - 1:
        raise ConfigError(f"target y position must be in [0, {image.height - 1}]")
    return x, y


def _as_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path} must be a mapping")
    return value


def _reject_unknown(data: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"unknown field(s) in {path}: {', '.join(unknown)}")


def _required(data: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in data:
        raise ConfigError(f"missing required field: {path}.{key}")
    return data[key]


def _as_positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{path} must be a positive integer")
    return value


def _as_nonnegative_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{path} must be a non-negative integer")
    return value


def _as_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path} must be a boolean")
    return value


def _as_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path} must be a number")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ConfigError(f"{path} must be finite")
    return result


def _as_positive_float(value: Any, path: str) -> float:
    result = _as_float(value, path)
    if result <= 0.0:
        raise ConfigError(f"{path} must be greater than zero")
    return result


def _as_nonnegative_float(value: Any, path: str) -> float:
    result = _as_float(value, path)
    if result < 0.0:
        raise ConfigError(f"{path} must be non-negative")
    return result


def _as_unit_float(value: Any, path: str) -> float:
    result = _as_float(value, path)
    if not 0.0 <= result <= 1.0:
        raise ConfigError(f"{path} must be in [0, 1]")
    return result
