"""Shared helpers for image enhancement walkthrough notebooks."""

import os
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils.inference_strategies.black_tophat import apply_black_tophat
from utils.inference_strategies.nisar_preprocessing import load_nisar_tile


def get_frame_path(frame_name: str) -> Path:
    """Locate a Pine Island NISAR frame in the configured data directory.

    Args:
        frame_name: Filename of the NISAR HDF5 frame.

    Returns:
        Path to the requested frame.

    Raises:
        FileNotFoundError: If the frame is not available in the data directory.
    """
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
    """Load a tile, fill invalid pixels, and calculate display limits.

    Args:
        file_path: Path to the NISAR HDF5 frame.
        row: Zero-based tile row index.
        col: Zero-based tile column index.
        tile_size: Width and height of the square tile in pixels.

    Returns:
        A tuple containing:
            image: Original 2D preprocessed radar image.
            valid: Boolean mask where True indicates a valid pixel.
            clean: Image with invalid pixels replaced by the image median.
            vmin: First percentile of valid pixel intensities.
            vmax: Ninety-ninth percentile of valid pixel intensities.

        Display limits use the same intensity units as the preprocessed
        image returned by load_nisar_tile.

    Notes:
        The tile must contain at least one valid pixel. The filled image
        is used for enhancement, while the original mask is retained
        to exclude invalid pixels from the final visualization.
    """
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
    """Compare five enhancements using the original tile's display limits.

    Args:
        tile: Tuple returned by prepare_tile, containing the original
            image, valid-pixel mask, filled image, and display limits
            (image, valid, clean, vmin, vmax).
        settings: Exactly five (label, kwargs) pairs. Each label is used
            as a subplot title, and each kwargs dictionary contains
            parameters passed to the enhancement function.
        enhance: Enhancement function that accepts a 2D image and
            keyword arguments and returns a writable floating-point
            array with the same shape as the input image.
        title: Overall title of the comparison figure.

    Notes:
        Invalid pixels are masked after enhancement. All six panels
        share the original image's display limits to allow consistent
        visual comparison across parameter settings.

        The figure is displayed and closed without being saved.
    """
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
    """Subtract the black top-hat response to emphasize dark features.

    Args:
        image: Two-dimensional grayscale image with invalid pixels filled.
        radius: Radius of the morphological structuring element in pixels.

    Returns:
        Enhanced image with the same shape as the input image.
    """
    return image - apply_black_tophat(image, radius=radius)
