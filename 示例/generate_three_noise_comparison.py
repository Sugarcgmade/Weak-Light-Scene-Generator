"""Generate a three-panel low-light comparison requested by the user."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "源代码"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from 弱光场景生成器.config import (  # noqa: E402
    DarkCurrentNoiseConfig,
    GaussianNoiseConfig,
    HotPixelsNoiseConfig,
    NoiseConfig,
    PoissonNoiseConfig,
    PrnuNoiseConfig,
)
from 弱光场景生成器.kernel import gaussian_kernel  # noqa: E402
from 弱光场景生成器.noise import apply_noise  # noqa: E402


HEIGHT = 128
WIDTH = 128
SEED = 20260923
DISPLAY_MIN = 0.0
DISPLAY_MAX = 0.08
OUTPUT_DIR = PROJECT_ROOT / "输出" / "三种噪声对比"

TARGETS = (
    # (x, y, intensity, sigma_x, sigma_y)
    (29.0, 31.0, 0.02, 2.8, 2.8),
    (94.0, 43.0, 0.04, 3.2, 3.2),
    (65.0, 94.0, 0.06, 2.5, 2.5),
)


def noise_config(*, complex_noise: bool) -> NoiseConfig:
    """Return ordinary or complex noise with identical shared components."""

    return NoiseConfig(
        poisson=PoissonNoiseConfig(enabled=True, photon_scale=2500.0),
        gaussian=GaussianNoiseConfig(enabled=True, mean=0.0, sigma=0.0015),
        dark_current=DarkCurrentNoiseConfig(
            enabled=complex_noise,
            level=0.002,
            photon_scale=2500.0,
        ),
        prnu=PrnuNoiseConfig(enabled=complex_noise, relative_sigma=0.06),
        hot_pixels=HotPixelsNoiseConfig(
            enabled=complex_noise,
            fraction=0.001,
            intensity=0.04,
        ),
    )


def make_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signal = np.zeros((1, HEIGHT, WIDTH), dtype=np.float32)
    for x, y, intensity, sigma_x, sigma_y in TARGETS:
        spot = gaussian_kernel(HEIGHT, WIDTH, x, y, sigma_x, sigma_y)
        signal[0] += np.float32(intensity) * spot

    background = np.full((1, HEIGHT, WIDTH), 0.01, dtype=np.float32)
    clean = (signal + background).astype(np.float32, copy=False)
    ordinary = apply_noise(clean, noise_config(complex_noise=False), SEED)
    complex_observed = apply_noise(clean, noise_config(complex_noise=True), SEED)
    return clean, ordinary, complex_observed


def preview(frame: np.ndarray) -> Image.Image:
    scaled = np.clip(
        (frame - DISPLAY_MIN) / (DISPLAY_MAX - DISPLAY_MIN), 0.0, 1.0
    )
    pixels = np.rint(scaled * 255.0).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


def load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    filename = "arialbd.ttf" if bold else "arial.ttf"
    font_path = Path("C:/Windows/Fonts") / filename
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except OSError:
        return ImageFont.load_default()


def save_comparison(frames: tuple[np.ndarray, np.ndarray, np.ndarray]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = (
        "Clean",
        "Poisson + Gaussian",
        "Complex sensor noise",
    )
    details = (
        "no noise",
        "photo shot + read noise",
        "+ PRNU / dark current / hot pixels",
    )

    scale = 3
    panel_size = WIDTH * scale
    gap = 20
    left = 28
    top = 66
    bottom = 62
    canvas_width = left * 2 + panel_size * 3 + gap * 2
    canvas_height = top + panel_size + bottom
    canvas = Image.new("RGB", (canvas_width, canvas_height), (15, 18, 23))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(22, bold=True)
    label_font = load_font(18, bold=True)
    detail_font = load_font(14)

    title = "128 x 128 weak-light scene | shared display range: 0.00-0.08"
    draw.text((left, 18), title, fill=(236, 240, 246), font=title_font)

    for index, (frame, label, detail) in enumerate(zip(frames, labels, details)):
        x0 = left + index * (panel_size + gap)
        image = preview(frame[0]).resize(
            (panel_size, panel_size), resample=Image.Resampling.NEAREST
        )
        canvas.paste(image.convert("RGB"), (x0, top))
        draw.rectangle(
            (x0 - 1, top - 1, x0 + panel_size, top + panel_size),
            outline=(103, 113, 128),
            width=1,
        )
        draw.text(
            (x0, top + panel_size + 12),
            label,
            fill=(245, 247, 250),
            font=label_font,
        )
        draw.text(
            (x0, top + panel_size + 36),
            detail,
            fill=(160, 170, 184),
            font=detail_font,
        )

    output_path = OUTPUT_DIR / "comparison.png"
    canvas.save(output_path)
    return output_path


def main() -> None:
    frames = make_scene()
    names = ("clean", "ordinary_noise", "complex_noise")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(names, frames):
        assert frame.shape == (1, HEIGHT, WIDTH)
        assert frame.dtype == np.float32
        np.save(OUTPUT_DIR / f"{name}.npy", frame, allow_pickle=False)
        preview(frame[0]).save(OUTPUT_DIR / f"{name}.png")

    comparison_path = save_comparison(frames)
    clean, ordinary, complex_observed = frames
    print(comparison_path)
    print(f"clean range: {clean.min():.6f} .. {clean.max():.6f}")
    print(f"ordinary range: {ordinary.min():.6f} .. {ordinary.max():.6f}")
    print(
        "complex range: "
        f"{complex_observed.min():.6f} .. {complex_observed.max():.6f}"
    )


if __name__ == "__main__":
    main()
