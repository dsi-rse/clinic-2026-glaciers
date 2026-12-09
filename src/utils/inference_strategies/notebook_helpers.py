"""Shared helpers for image enhancement walkthrough notebooks."""

import os
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils.inference_strategies.black_tophat import apply_black_tophat
from utils.inference_strategies.nisar_preprocessing import load_nisar_tile


def get_frame_path(frame_name: str) -> Path:
    """Locate a Pine Island NISAR frame in the configured data directory."""
    data_root = Path(os.environ.get("DATA_DIR", "/data"))
    file_path = data_root / "nisar_data" / "nisar_gcov_pig" / frame_name

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required NISAR frame not found: {file_path}\n"
            "Download the frame and check your DATA_DIR setting."
        )

    return file_path


def prepare_tile(
    file_path: Path,
    row: int,
    col: int,
    tile_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Load a tile, fill invalid pixels, and calculate display limits."""
    image, valid = load_nisar_tile(
        file_path=file_path, row=row, col=col, tile_size=tile_size
    )
    clean = np.where(valid, image, np.nanmedian(image))
    vmin, vmax = np.percentile(image[valid], [1, 99])
    return image, valid, clean, float(vmin), float(vmax)


def plot_comparison(
    tile: tuple[np.ndarray, np.ndarray, np.ndarray, float, float],
    settings: list[tuple[str, dict[str, int | float]]],
    enhance: Callable[..., np.ndarray],
    title: str,
) -> None:
    """Compare five enhancements using the original tile's display limits."""
    image, valid, clean, vmin, vmax = tile
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    axes[0].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Original")
    axes[0].axis("off")

    for ax, (label, kwargs) in zip(axes[1:], settings, strict=True):
        enhanced = enhance(clean, **kwargs)
        enhanced[~valid] = np.nan
        ax.imshow(enhanced, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(label)
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def enhance_black_tophat(image: np.ndarray, radius: int) -> np.ndarray:
    """Subtract the black top-hat response to emphasize dark features."""
    return image - apply_black_tophat(image, radius=radius)
