"""Tests for the high-pass and CLAHE methods and for full-frame enhancement with each method."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from utils.inference_strategies.clahe import apply_clahe
from utils.inference_strategies.full_frame_enhancement import (
    GRID,
    METHODS,
    enhance_frame,
)
from utils.inference_strategies.high_pass import apply_high_pass

X_SPACING = 10.0
Y_SPACING = -10.0
EPSG_CODE = 3031
HEIGHT = 600
WIDTH = 650
IMAGE_SIZE = 64
SIGMA = 5
LOW = 0.0
HIGH = 1.0


def make_frame(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Write a small NISAR-like HDF5 frame with dark lines and invalid pixels.

    Args:
        path: Where to write the HDF5 file.

    Returns:
        The HHHH values and a boolean array that is True for valid pixels.
    """
    rng = np.random.default_rng(42)
    values = rng.uniform(0.1, 1.0, size=(HEIGHT, WIDTH)).astype(np.float32)

    # Dark lines crossing the chunk borders.
    values[510:514, 100:550] = 0.02
    values[100:550, 510:514] = 0.02

    # Invalid pixels, including some across a chunk border.
    values[20, 30] = np.nan
    values[40, 50] = 0.0
    values[60, 70] = -1.0
    values[80, 90] = np.inf
    values[510:514, 300:304] = np.nan

    exception_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    exception_mask[511:514, 511:514] = 1
    valid = np.isfinite(values) & (values > 0) & (exception_mask == 0)

    with h5py.File(path, "w") as source:
        grid = source.require_group(GRID)
        grid.create_dataset("HHHH", data=values)
        grid.create_dataset("inputDataExceptionMask", data=exception_mask)
        grid.create_dataset(
            "xCoordinates", data=2_000_000 + np.arange(WIDTH) * X_SPACING
        )
        grid.create_dataset(
            "yCoordinates", data=700_000 + np.arange(HEIGHT) * Y_SPACING
        )
        grid.create_dataset("xCoordinateSpacing", data=X_SPACING)
        grid.create_dataset("yCoordinateSpacing", data=Y_SPACING)
        projection = grid.create_dataset("projection", data=EPSG_CODE)
        projection.attrs["epsg_code"] = EPSG_CODE
    return values, valid


@pytest.mark.parametrize("method", METHODS)
def test_full_frame_enhancement_with_each_method(tmp_path: Path, method: str) -> None:
    """Chunked output matches single-chunk output and the metadata is kept."""
    input_path = tmp_path / "input.h5"
    values, valid = make_frame(input_path)

    # chunk_size 512 gives four chunks; 1024 processes the frame as one chunk.
    enhance_frame(input_path, tmp_path / "chunked.h5", method, chunk_size=512)
    enhance_frame(input_path, tmp_path / "reference.h5", method, chunk_size=1024)

    with (
        h5py.File(tmp_path / "chunked.h5", "r") as chunked,
        h5py.File(tmp_path / "reference.h5", "r") as reference,
    ):
        result = chunked[GRID]["HHHH"][:]
        expected = reference[GRID]["HHHH"][:]

        assert result.shape == values.shape
        np.testing.assert_array_equal(np.isnan(result), ~valid)
        assert np.all(result[valid] > 0)
        np.testing.assert_allclose(
            result, expected, rtol=1e-5, atol=1e-7, equal_nan=True
        )
        assert not np.allclose(result[valid], values[valid])

        assert chunked[GRID]["projection"].attrs["epsg_code"] == EPSG_CODE
        assert chunked.attrs["enhancement"] == method
        assert bool(chunked.attrs["complete"])
        assert chunked.attrs["valid_pixels"] == valid.sum()


def test_full_frame_enhancement_rejects_unknown_method(tmp_path: Path) -> None:
    """An unknown method name raises a ValueError listing the valid methods."""
    input_path = tmp_path / "input.h5"
    make_frame(input_path)
    with pytest.raises(ValueError, match="method must be one of"):
        enhance_frame(input_path, tmp_path / "out.h5", "not-a-method")


def test_apply_high_pass_removes_constant_background() -> None:
    """A constant image has no local detail, so the result is zero."""
    image = np.full((IMAGE_SIZE, IMAGE_SIZE), 3.0)
    np.testing.assert_allclose(apply_high_pass(image, sigma=SIGMA), 0.0, atol=1e-9)


def test_apply_high_pass_rejects_bad_input() -> None:
    """Non-2D images and non-positive sigma raise a ValueError."""
    with pytest.raises(ValueError, match="2D"):
        apply_high_pass(np.zeros(IMAGE_SIZE), sigma=SIGMA)
    with pytest.raises(ValueError, match="positive|larger"):
        apply_high_pass(np.zeros((IMAGE_SIZE, IMAGE_SIZE)), sigma=0)


def test_apply_clahe_keeps_range_and_shape() -> None:
    """The output has the input shape and stays between low and high."""
    rng = np.random.default_rng(0)
    image = rng.uniform(LOW, HIGH, size=(IMAGE_SIZE, IMAGE_SIZE))
    result = apply_clahe(image, LOW, HIGH, kernel_size=IMAGE_SIZE // 4)
    assert result.shape == image.shape
    assert result.min() >= LOW
    assert result.max() <= HIGH


def test_apply_clahe_rejects_bad_input() -> None:
    """Non-2D images, high <= low and kernel_size < 1 raise a ValueError."""
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE))
    with pytest.raises(ValueError, match="2D"):
        apply_clahe(np.zeros(IMAGE_SIZE), LOW, HIGH)
    with pytest.raises(ValueError, match="larger than low"):
        apply_clahe(image, HIGH, LOW)
    with pytest.raises(ValueError, match="positive"):
        apply_clahe(image, LOW, HIGH, kernel_size=0)
