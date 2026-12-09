"""Load and preprocess NISAR GCOV image tiles."""

from pathlib import Path

import h5py
import numpy as np

GRID_PATH = "science/LSAR/GCOV/grids/frequencyA"
DATASET_PATH = f"{GRID_PATH}/HHHH"
MASK_PATH = f"{GRID_PATH}/inputDataExceptionMask"

TILE_SIZE = 4096


def load_nisar_tile(
    file_path: Path,
    row: int,
    col: int,
    tile_size: int = TILE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a NISAR tile and convert valid backscatter values to dB.

    Args:
        file_path: NISAR HDF5 frame with the HHHH layer of frequency A (and, optionally, its
            inputDataExceptionMask).
        row: Tile row index, counted from the top. The tile starts at pixel row row * tile_size.
        col: Tile column index, counted from the left. The tile starts at pixel column
            col * tile_size.
        tile_size: Pixels per tile side; a positive integer. Tiles at the bottom or right
            edge of the frame are smaller.

    Returns:
        The tile in dB as float32 (NaN where invalid) and a boolean array of the same shape
        that is True for valid pixels: positive, finite and not flagged in the exception mask.

    Raises:
        ValueError: If row or col is negative, tile_size is not positive, or the tile starts
            outside the image.
    """
    if row < 0 or col < 0:
        raise ValueError("Tile coordinates must be non-negative.")

    if tile_size < 1:
        raise ValueError("Tile size must be positive.")

    row_start = row * tile_size
    col_start = col * tile_size

    with h5py.File(file_path, "r") as f:
        dataset = f[DATASET_PATH]
        height, width = dataset.shape

        if row_start >= height or col_start >= width:
            raise ValueError(f"Tile ({row}, {col}) is outside image bounds.")

        row_end = min(row_start + tile_size, height)
        col_end = min(col_start + tile_size, width)

        image = dataset[row_start:row_end, col_start:col_end]

        valid = np.isfinite(image) & (image > 0)

        if MASK_PATH in f:
            exception = f[MASK_PATH][
                row_start:row_end,
                col_start:col_end,
            ]
            valid &= exception == 0

    image_db = np.full(image.shape, np.nan, dtype=np.float32)

    if np.any(valid):
        image_db[valid] = 10 * np.log10(image[valid])

    return image_db, valid
