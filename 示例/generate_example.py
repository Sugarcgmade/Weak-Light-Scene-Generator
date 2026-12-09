"""Generate, save, and validate a configured single-target experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from 弱光场景生成器 import (
    generate_scene,
    load_config,
    save_experiment,
    save_weaklightlab_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成场景并保存实验或 WeakLightLab 数据集。")
    parser.add_argument("config", type=Path, help="第一张图像的 YAML 配置")
    parser.add_argument(
        "output_root", nargs="?", type=Path, default=Path("输出"),
        help="保存位置，默认 输出/",
    )
    parser.add_argument("--dataset-name", help="以此名称导出 WeakLightLab 数据集")
    parser.add_argument(
        "--sample-config", action="append", type=Path, default=[],
        help="新增一张图像的 YAML 配置，可重复指定",
    )
    args = parser.parse_args()

    if args.dataset_name is not None:
        try:
            configs = [load_config(path) for path in (args.config, *args.sample_config)]
            dataset_dir = save_weaklightlab_dataset(args.dataset_name, configs, args.output_root)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"导出失败：{exc}\n")
        print(f"已保存 WeakLightLab 数据集（{len(configs)} 张） {dataset_dir.resolve()}")
        return
    if args.sample_config:
        parser.error("--sample-config 需与 --dataset-name 一起使用。")

    config = load_config(args.config)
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
    noise_enabled = any(
        (
            config.noise.poisson.enabled,
            config.noise.gaussian.enabled,
            config.noise.dark_current.enabled,
            config.noise.prnu.enabled,
            config.noise.hot_pixels.enabled,
        )
    )
    if not noise_enabled:
        assert np.array_equal(arrays["observed"], arrays["clean"])

    experiment_dir = save_experiment(config, arrays, args.output_root)
    for name, array in arrays.items():
        saved = np.load(experiment_dir / "数组" / f"{name}.npy")
        assert np.array_equal(saved, array)

    annotations = json.loads(
        (experiment_dir / "标注" / "targets.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(annotations["targets"]) == 1
    assert (experiment_dir / "config.yaml").is_file()

    target = config.targets.items[0]
    x, y = target.position
    sample_x, sample_y = int(x), int(y)
    sampled_value = arrays["signal"][0, sample_y, sample_x]
    if target.intensity_mode == "flux":
        assert np.isclose(arrays["signal"].sum(dtype=np.float64), target.intensity, rtol=1e-6, atol=1e-12)
    elif target.kernel.type == "gaussian" and target.kernel.angle_deg % 360 == 0:
        expected_value = target.intensity * np.exp(
            -0.5 * (((sample_x - x) / target.kernel.sigma_x) ** 2
                    + ((sample_y - y) / target.kernel.sigma_y) ** 2)
        )
        assert np.isclose(sampled_value, expected_value)
    elif target.kernel.type != "gaussian":
        assert np.isclose(arrays["signal"].max(), target.intensity)

    print(f"experiment: {config.experiment.name}")
    print(f"shape: {arrays['observed'].shape}")
    print(f"dtype: {arrays['observed'].dtype}")
    print(f"target position: ({x}, {y})")
    print(f"target sampled value: {float(sampled_value):.6f}")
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
    print("experiment validation: PASS")


if __name__ == "__main__":
    main()
