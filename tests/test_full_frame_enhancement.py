"""Regression tests for chunked full-frame NISAR enhancement."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from utils.inference_strategies.full_frame_enhancement import (
    GRID,
    enhance_frame,
)


@pytest.mark.parametrize("method", ["black-tophat", "unsharp"])
def test_full_frame_enhancement(tmp_path: Path, method: str) -> None:
    """Chunked filtering should match single-chunk filtering and preserve metadata."""
    input_path = tmp_path / "input.h5"
    chunked_path = tmp_path / "chunked.h5"
    reference_path = tmp_path / "reference.h5"

    # Both dimensions exceed 512, creating four processing chunks.
    height, width = 600, 650

    # Generate reproducible, nonuniform backscatter values.
    rng = np.random.default_rng(42)
    values = rng.uniform(
        0.1, 1.0, size=(height, width)
    ).astype(np.float32)

    # Add dark features crossing horizontal and vertical chunk boundaries.
    values[510:514, 100:550] = 0.02
    values[100:550, 510:514] = 0.02

    # Include different types of invalid pixels.
    values[20, 30] = np.nan
    values[40, 50] = 0.0
    values[60, 70] = -1.0
    values[80, 90] = np.inf

    # Include invalid pixels across a chunk boundary.
    values[510:514, 300:304] = np.nan

    exception_mask = np.zeros(
        (height, width), dtype=np.uint8
    )
    exception_mask[511:514, 511:514] = 1

    valid = (
        np.isfinite(values)
        & (values > 0)
        & (exception_mask == 0)
    )

    # Synthetic spatial coordinates in metres.
    x_coords = 2_000_000 + np.arange(width) * 10.0
    y_coords = 700_000 - np.arange(height) * 10.0

    # Create a minimal NISAR-like HDF5 file.
    with h5py.File(input_path, "w") as source:
        grid = source.require_group(GRID)

        grid.create_dataset("HHHH", data=values)
        grid.create_dataset(
            "inputDataExceptionMask", data=exception_mask
        )
        grid.create_dataset("xCoordinates", data=x_coords)
        grid.create_dataset("yCoordinates", data=y_coords)
        grid.create_dataset("xCoordinateSpacing", data=10.0)
        grid.create_dataset("yCoordinateSpacing", data=-10.0)

        projection = grid.create_dataset(
            "projection", data=3031
        )
        projection.attrs["epsg_code"] = 3031

    # Process the same image using multiple chunks and one chunk.
    enhance_frame(
        input_path, chunked_path, method, chunk_size=512
    )
    enhance_frame(
        input_path, reference_path, method, chunk_size=1024
    )

    with (
        h5py.File(chunked_path, "r") as chunked,
        h5py.File(reference_path, "r") as reference,
    ):
        result = chunked[GRID]["HHHH"][:]
        expected = reference[GRID]["HHHH"][:]

        # Output dimensions must match the input.
        assert result.shape == values.shape

        # Invalid pixels must remain invalid.
        np.testing.assert_array_equal(
            np.isnan(result), ~valid
        )

        # Valid pixels must remain finite and positive.
        assert np.all(np.isfinite(result[valid]))
        assert np.all(result[valid] > 0)

        # Filtering must agree regardless of chunk size.
        np.testing.assert_allclose(
            result,
            expected,
            rtol=1e-5,
            atol=1e-7,
            equal_nan=True,
        )

        # Ensure the enhancement actually changes valid pixels.
        assert not np.allclose(
            result[valid], values[valid]
        )

        # Spatial coordinates and spacing must be preserved.
        np.testing.assert_array_equal(
            chunked[GRID]["xCoordinates"][:], x_coords
        )
        np.testing.assert_array_equal(
            chunked[GRID]["yCoordinates"][:], y_coords
        )

        assert chunked[GRID]["xCoordinateSpacing"][()] == 10.0
        assert chunked[GRID]["yCoordinateSpacing"][()] == -10.0

        # Projection and coordinate scale attachments must be preserved.
        assert chunked[GRID]["projection"][()] == 3031
        assert (
            chunked[GRID]["projection"].attrs["epsg_code"]
            == 3031
        )

        image = chunked[GRID]["HHHH"]
        assert image.dims[0][0].name == f"/{GRID}/yCoordinates"
        assert image.dims[1][0].name == f"/{GRID}/xCoordinates"

        # Verify successful completion and validity count.
        assert bool(chunked.attrs["complete"])
        assert chunked.attrs["valid_pixels"] == valid.sum()
