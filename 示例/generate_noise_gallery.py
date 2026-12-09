"""Export isolated sensor residuals and compare their sparsity and rank with Matplotlib."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter
from numpy.typing import NDArray
from PIL import Image

from 弱光场景生成器 import load_config
from 弱光场景生成器.config import SceneConfig
from 弱光场景生成器.noise import apply_noise
from 弱光场景生成器.output import _create_experiment_dir


CONFIG_PATH = Path("配置/sensor_noise_test.yaml")
SHAPE = (1, 128, 128)
MECHANISMS = {
    "poisson": "光子散粒",
    "gaussian": "高斯读出",
    "dark_current": "暗电流",
    "prnu": "光响应不均匀 (PRNU)",
    "hot_pixels": "热像素",
}
Z_SCALE = 1000.0
Z_UNIT_LABEL = r"高度单位 $10^{-3}$"
DPI = 300
FigureAudit = Callable[[Figure, Path], None]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
    "font.size": 10,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "legend.frameon": False,
})


@dataclass(frozen=True)
class NoiseStats:
    nonzero_count: int
    rank: int
    cumulative_energy: NDArray[np.float64]

    @property
    def first_five_energy(self) -> float:
        return float(self.cumulative_energy[5])


def isolate_noise(config: SceneConfig) -> dict[str, NDArray[np.float32]]:
    clean = np.full(SHAPE, config.background.value, dtype=np.float32)
    quiet = replace(config.noise, **{
        field.name: replace(getattr(config.noise, field.name), enabled=False)
        for field in fields(config.noise)
    })
    residuals = {}
    for name in MECHANISMS:
        active = replace(quiet, **{name: replace(getattr(quiet, name), enabled=True)})
        observed = apply_noise(clean, active, config.experiment.seed)
        residuals[name] = observed - clean
    return residuals


def measure_noise(frame: NDArray[np.float32] | NDArray[np.float64]) -> NoiseStats:
    singular_values = np.linalg.svd(frame.astype(np.float64), compute_uv=False)
    energy = np.concatenate(([0.0], np.cumsum(singular_values**2)))
    if energy[-1] > 0.0:
        energy /= energy[-1]
    tolerance = singular_values[0] * max(frame.shape) * np.finfo(np.float32).eps
    return NoiseStats(
        int(np.count_nonzero(frame)),
        int(np.count_nonzero(singular_values > tolerance)),
        energy,
    )


def display_limit(frame: NDArray[np.float32]) -> float:
    return float(np.max(np.abs(frame))) or 1.0


def save_grayscale(frame: NDArray[np.float32], path: Path) -> None:
    pixels = np.rint((1.0 + frame / display_limit(frame)) * 127.5).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def draw_surface(
    axis, frame: NDArray[np.float32], *, compact: bool = False, mark_nonzero: bool = False,
) -> None:
    height, width = frame.shape
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    z = frame * Z_SCALE
    ceiling = display_limit(frame) * Z_SCALE
    floor = -ceiling if np.min(frame) < 0.0 else 0.0
    axis.plot_surface(
        x, y, z, rstride=1, cstride=1, cmap="gray",
        norm=Normalize(-ceiling, ceiling), linewidth=0.12,
        antialiased=True, edgecolors=(0.15, 0.15, 0.15, 0.15),
        rasterized=True,
    )
    if mark_nonzero:
        rows, columns = np.nonzero(frame)
        axis.scatter(columns, rows, z[rows, columns], color="0.14", s=5, depthshade=False)
    axis.set_proj_type("ortho")
    axis.view_init(elev=33, azim=-57)
    axis.set_box_aspect((1, 1, 0.69), zoom=1.07)
    axis.set(xlim=(0, width - 1), ylim=(height - 1, 0))
    margin = (ceiling - floor) * 0.055
    axis.set_zlim(floor - margin, ceiling + margin)
    axis.set_xticks([0, width // 2, width - 1])
    axis.set_yticks([0, height // 2])
    axis.set_zticks([floor, (floor + ceiling) / 2, ceiling])
    axis.zaxis.set_major_formatter(FuncFormatter(
        lambda value, _: np.format_float_positional(value, precision=3, fractional=False, trim="-")
    ))
    axis.tick_params(pad=5, labelsize=9 if compact else 11)
    for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
        coordinate.pane.set_facecolor("0.97")
        coordinate.pane.set_edgecolor("0.83")
    if compact:
        axis.set_xticklabels([])
        axis.set_yticklabels([])
    else:
        axis.set_xlabel("x / px", labelpad=14)
        axis.set_ylabel("y / px", labelpad=14)


def build_overview(
    residuals: dict[str, NDArray[np.float32]], metrics: dict[str, NoiseStats],
    config: SceneConfig, dark_fluctuations: NoiseStats,
) -> Figure:
    fig = plt.figure(figsize=(14.2, 6.7))
    grid = fig.add_gridspec(
        2, len(MECHANISMS), left=0.039, right=0.961, bottom=0.166, top=0.774,
        wspace=0.11, hspace=0.045,
    )
    fig.text(0.04, 0.941, "五种单机制噪声", fontsize=23, weight="bold", va="top")
    fig.text(
        0.041, 0.866,
        f"128 × 128 像素   ·   平场 {config.background.value:g}   ·   "
        f"随机种子 {config.experiment.seed}   ·   中灰为零   ·   "
        f"各列独立灰度和高度范围   ·   {Z_UNIT_LABEL}",
        fontsize=11, color="0.28", va="top",
    )
    for col, (name, title) in enumerate(MECHANISMS.items()):
        frame = residuals[name][0]
        limit = display_limit(frame)
        image = fig.add_subplot(grid[0, col])
        image.imshow(frame, cmap="gray", vmin=-limit, vmax=limit, interpolation="nearest")
        image.set_title(title, fontsize=13, pad=10, weight="bold")
        image.set_axis_off()
        surface = fig.add_subplot(grid[1, col], projection="3d")
        draw_surface(surface, frame, compact=True, mark_nonzero=name == "hot_pixels")

        stats = metrics[name]
        position = grid[1, col].get_position(fig)
        center = (position.x0 + position.x1) / 2
        density = stats.nonzero_count / frame.size
        density_label = f"{density:.3%}" if name == "hot_pixels" else f"{density:.2%}"
        fig.text(
            center, 0.128,
            f"非零 {density_label}   ·   秩 {stats.rank}/{min(frame.shape)}",
            ha="center", fontsize=11,
        )
        fig.text(
            center, 0.090, f"前 5 阶能量 {stats.first_five_energy:.1%}",
            ha="center", fontsize=10, color="0.30",
        )
    fig.text(
        0.041, 0.035,
        f"暗电流扣除平均偏置 {config.noise.dark_current.level:g} 后，"
        f"前 5 阶能量为 {dark_fluctuations.first_five_energy:.1%}。"
        "能量按奇异值的平方计算。",
        color="0.28", fontsize=10, va="bottom",
    )
    return fig


def build_energy_plot(metrics: dict[str, NoiseStats], dark_fluctuations: NoiseStats) -> Figure:
    fig, axis = plt.subplots(figsize=(9.2, 4.3))
    fig.subplots_adjust(left=0.105, right=0.684, top=0.76, bottom=0.165)
    fig.text(0.105, 0.94, "奇异值累积能量", fontsize=20, weight="bold", va="top")
    fig.text(
        0.106, 0.837, "曲线越早接近 100%，少量奇异值保留的能量越多。",
        fontsize=11, color="0.30", va="top",
    )
    for name in ("poisson", "gaussian", "prnu"):
        axis.plot(metrics[name].cumulative_energy, color="0.65", linewidth=1.2)
    axis.plot(dark_fluctuations.cumulative_energy, "--", color="0.31", linewidth=1.4,
              label="暗电流 · 扣除偏置")
    axis.plot(metrics["dark_current"].cumulative_energy, color="0.38", linewidth=2,
              label="暗电流 · 原始残差")
    axis.plot(metrics["hot_pixels"].cumulative_energy, color="0.05", linewidth=2.4,
              label="热像素")
    axis.plot([], [], color="0.65", linewidth=1.2, label="光子散粒 / 高斯读出 / PRNU")
    axis.set(xlim=(0, min(SHAPE[-2:])), ylim=(0, 1.04), xlabel="保留的奇异值个数",
             ylabel="累积能量占比")
    axis.set_xticks([0, 9, 32, 64, 96, 128])
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="0.88", linewidth=0.7)
    axis.set_axisbelow(True)
    handles, labels = axis.get_legend_handles_labels()
    order = [2, 1, 0, 3]
    axis.legend([handles[i] for i in order], [labels[i] for i in order],
                loc="upper left", bbox_to_anchor=(1.015, 0.98), fontsize=10)
    return fig


def export_figure(
    fig: Figure, path: Path, audit: FigureAudit | None = None, *, vector: bool = False,
) -> None:
    if audit is not None:
        audit(fig, path)
    fig.savefig(path, dpi=DPI)
    if vector:
        for suffix in (".pdf", ".svg"):
            fig.savefig(path.with_suffix(suffix), dpi=DPI)
    plt.close(fig)


def run_experiment(output_root: Path, audit: FigureAudit | None = None) -> Path:
    config = load_config(CONFIG_PATH)
    residuals = isolate_noise(config)
    metrics = {name: measure_noise(noise[0]) for name, noise in residuals.items()}
    dark_offset = config.noise.dark_current.level
    dark_fluctuations = measure_noise(residuals["dark_current"][0].astype(np.float64) - dark_offset)
    output = _create_experiment_dir(output_root, "单机制噪声图谱")
    for directory in ("数组", "预览图", "三维图"):
        (output / directory).mkdir()

    metadata = {
        "source_config": CONFIG_PATH.as_posix(),
        "shape": SHAPE,
        "seed": config.experiment.seed,
        "flat_field_level": config.background.value,
        "residual": "float32(observed - clean)",
        "display": {"zero_grayscale": 128, "surface_height_unit": 1 / Z_SCALE},
        "mechanisms": {},
        "dark_current_after_bias_removal": {
            "removed_offset": dark_offset,
            "rank": dark_fluctuations.rank,
            "first_five_energy": dark_fluctuations.first_five_energy,
        },
    }
    for name, noise in residuals.items():
        frame = noise[0]
        stats = metrics[name]
        np.save(output / "数组" / f"{name}.npy", noise, allow_pickle=False)
        save_grayscale(frame, output / "预览图" / f"{name}.png")
        fig, surface = plt.subplots(figsize=(5.45, 5.0), subplot_kw={"projection": "3d"})
        fig.subplots_adjust(left=0.06, right=0.94, top=0.81, bottom=0.075)
        fig.text(0.085, 0.93, MECHANISMS[name], fontsize=20, weight="bold", va="top")
        fig.text(0.087, 0.843, f"灰度残差表面   ·   {Z_UNIT_LABEL}", color="0.28", va="top")
        draw_surface(surface, frame, mark_nonzero=name == "hot_pixels")
        export_figure(fig, output / "三维图" / f"{name}.png", audit)

        limit = display_limit(frame)
        metadata["mechanisms"][name] = {
            "label": MECHANISMS[name],
            "parameters": dict(asdict(getattr(config.noise, name)), enabled=True),
            "min": float(frame.min()),
            "max": float(frame.max()),
            "grayscale_range": [-limit, limit],
            "nonzero_count": stats.nonzero_count,
            "nonzero_fraction": stats.nonzero_count / frame.size,
            "rank": stats.rank,
            "first_five_energy": stats.first_five_energy,
            "singular_values_for_90_percent_energy": (
                int(np.searchsorted(stats.cumulative_energy, 0.9)) if stats.nonzero_count else None
            ),
        }

    (output / "指标.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    overview = build_overview(residuals, metrics, config, dark_fluctuations)
    export_figure(overview, output / "总览.png", audit, vector=True)
    export_figure(build_energy_plot(metrics, dark_fluctuations), output / "奇异值能量.png", audit)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", nargs="?", type=Path, default=Path("输出"))
    args = parser.parse_args()
    print(run_experiment(args.output_root).resolve())


if __name__ == "__main__":
    main()
