"""Enhance full NISAR frequency A HHHH frames in memory-bounded chunks."""

import time
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np

from utils.inference_strategies.black_tophat import apply_black_tophat
from utils.inference_strategies.clahe import apply_clahe
from utils.inference_strategies.high_pass import apply_high_pass
from utils.inference_strategies.unsharp_mask import apply_unsharp_mask

GRID = "science/LSAR/GCOV/grids/frequencyA"
STORAGE_CHUNK_SIZE = 512
PROGRESS_INTERVAL = 10
EXPECTED_NDIM = 2

BASE_HALO = 32
HIGH_PASS_SIGMA = 50
CLAHE_KERNEL_SIZE = 256
CLAHE_CLIP_LIMIT = 0.01
CLAHE_LOW_PERCENT = 1
CLAHE_HIGH_PERCENT = 99

# Pixels read around each chunk, so the filter does not show the chunk borders. A filter needs
# at least its own reach: 4 sigma for the Gaussian blur of the high-pass, and one region for CLAHE.
HALO = {
    "black-tophat": BASE_HALO,
    "unsharp": BASE_HALO,
    "high-pass": 4 * HIGH_PASS_SIGMA,
    "clahe": CLAHE_KERNEL_SIZE,
}
METHODS = tuple(HALO)
# Settings of each method, saved in the output file.
PARAMETERS = {
    "black-tophat": {"radius": 4, "amount": 1.0},
    "unsharp": {"radius": 4, "amount": 1.0},
    "high-pass": {"sigma": HIGH_PASS_SIGMA},
    "clahe": {"kernel_size": CLAHE_KERNEL_SIZE, "clip_limit": CLAHE_CLIP_LIMIT},
}


def windows(shape: tuple[int, int], size: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield row and column bounds for each chunk, including edge chunks.

    Args:
        shape: Height and width of the image in pixels.
        size: Pixels per chunk side; a positive integer.

    Yields:
        (row_start, row_stop, col_start, col_stop) for each chunk, with the stop values
        exclusive (so they can be used directly in slices). Chunks are listed row by row, and
        the last chunk in a row or column is smaller when the size does not divide the shape.
    """
    for y in range(0, shape[0], size):
        for x in range(0, shape[1], size):
            yield y, min(y + size, shape[0]), x, min(x + size, shape[1])


def read_db(
    grid: h5py.Group, rows: slice, cols: slice
) -> tuple[np.ndarray, np.ndarray]:
    """Read positive, finite, unflagged backscatter and convert it to dB.

    Args:
        grid: The HDF5 group frequencyA of a NISAR frame. It needs the dataset HHHH and, if
            present, inputDataExceptionMask, where 0 means the pixel is fine.
        rows: Row slice of the window to read.
        cols: Column slice of the window to read.

    Returns:
        The window in dB as float32 (NaN where invalid) and a boolean array of the same shape
        that is True for valid pixels.
    """
    values = grid["HHHH"][rows, cols]
    valid = np.isfinite(values) & (values > 0)
    if "inputDataExceptionMask" in grid:
        valid &= grid["inputDataExceptionMask"][rows, cols] == 0
    db = np.full(values.shape, np.nan, dtype=np.float32)
    db[valid] = 10 * np.log10(values[valid])
    return db, valid


def get_percentile_db(
    histogram: np.ndarray, edges: np.ndarray, valid_count: int, percent: float
) -> float:
    """Return the dB value below which the given percent of the valid pixels fall.

    Args:
        histogram: Number of valid pixels in each dB bin.
        edges: Bin edges in dB. It has one more value than histogram.
        valid_count: Total number of valid pixels; it should equal the sum of histogram.
        percent: Percentile to find, from 0 to 100.

    Returns:
        The middle of the bin where the cumulative count first reaches the percentile. The
        precision is one bin width.
    """
    index = np.searchsorted(np.cumsum(histogram), valid_count * percent / 100)
    return float((edges[index] + edges[index + 1]) / 2)


def enhance_frame(
    input_path: Path,
    output_path: Path,
    method: str = "black-tophat",
    chunk_size: int = 2048,
) -> None:
    """Write a derived enhanced HDF5 frame, preserving coordinates and invalid pixels.

    Uses a global approximate median to fill invalid pixels during filtering and
    an overlap between chunks (see HALO) to avoid artificial chunk boundaries. Existing
    outputs and partial files are never intentionally overwritten.

    Args:
        input_path: NISAR GCOV frame to enhance.
        output_path: New HDF5 file to write.
        method: One of METHODS: black-tophat, unsharp, high-pass or clahe.
        chunk_size: Pixels per chunk side; a positive multiple of 512.

    Raises:
        ValueError: If the method or the chunk size is not valid, or the frame has no valid
            pixels.
        FileExistsError: If the output or its partial file already exists.
    """
    if method not in HALO:
        raise ValueError(f"method must be one of: {', '.join(METHODS)}")
    if chunk_size < STORAGE_CHUNK_SIZE or chunk_size % STORAGE_CHUNK_SIZE:
        raise ValueError("chunk-size must be a positive multiple of 512")
    if output_path.exists():
        raise FileExistsError("Output already exists; choose a new output path")
    halo = HALO[method]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(".partial")
    if partial.exists():
        raise FileExistsError("Partial output exists; inspect it before retrying")
    started = time.monotonic()
    with h5py.File(input_path, "r") as source:
        grid = source[GRID]
        shape = grid["HHHH"].shape
        if len(shape) != EXPECTED_NDIM or min(shape) == 0:
            raise ValueError("HHHH must be a nonempty 2D image")
        # A bounded 0.01 dB histogram; validate coverage rather than clip values.
        edges = np.linspace(-500, 500, 100001)
        histogram = np.zeros(100000, dtype=np.int64)
        valid_count = 0
        for y0, y1, x0, x1 in windows(shape, chunk_size):
            db, valid = read_db(grid, slice(y0, y1), slice(x0, x1))
            samples = db[valid]
            histogram += np.histogram(samples, bins=edges)[0]
            valid_count += int(valid.sum())
        if valid_count == 0 or histogram.sum() != valid_count:
            raise ValueError(
                "No valid pixels or histogram does not cover source values"
            )
        index = np.searchsorted(np.cumsum(histogram), (valid_count + 1) / 2)
        median = float((edges[index] + edges[index + 1]) / 2)
        # CLAHE needs one scale for the whole frame: its 1st and 99th percentile in dB.
        if method == "clahe":
            low = get_percentile_db(histogram, edges, valid_count, CLAHE_LOW_PERCENT)
            high = get_percentile_db(histogram, edges, valid_count, CLAHE_HIGH_PERCENT)
        else:
            low = high = median
        print(
            f"Shape={shape}; valid={valid_count}; fill median={median:.3f} dB",
            flush=True,
        )
        with h5py.File(partial, "x") as output:
            dest = output.require_group(GRID)
            for name in [
                "xCoordinates",
                "yCoordinates",
                "xCoordinateSpacing",
                "yCoordinateSpacing",
                "projection",
            ]:
                source.copy(grid[name], dest, name=name, without_attrs=True)
                for key, value in grid[name].attrs.items():
                    if key not in {"DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME"}:
                        dest[name].attrs[key] = value
            for name in ["xCoordinates", "yCoordinates"]:
                dest[name].make_scale(name)
            image = dest.create_dataset(
                "HHHH",
                shape=shape,
                dtype="f4",
                chunks=tuple(min(STORAGE_CHUNK_SIZE, length) for length in shape),
                compression="gzip",
                compression_opts=4,
                shuffle=True,
                fillvalue=np.nan,
            )
            image.dims[0].attach_scale(dest["yCoordinates"])
            image.dims[1].attach_scale(dest["xCoordinates"])
            image.attrs["units"] = "1"
            image.attrs["grid_mapping"] = "projection"
            image.attrs["_FillValue"] = np.float32(np.nan)
            image.attrs["description"] = (
                "Derived enhanced image; linear encoding of enhanced dB, not calibrated original backscatter"
            )
            output.attrs.update(
                source_file=str(input_path.resolve()),
                enhancement=method,
                **PARAMETERS[method],
                halo=halo,
                invalid_fill_db=median,
                median_histogram_bin_db=0.01,
                valid_pixels=valid_count,
            )
            total = ((shape[0] + chunk_size - 1) // chunk_size) * (
                (shape[1] + chunk_size - 1) // chunk_size
            )
            written_valid = 0
            for i, (y0, y1, x0, x1) in enumerate(windows(shape, chunk_size), 1):
                ay, by = max(0, y0 - halo), min(shape[0], y1 + halo)
                ax, bx = max(0, x0 - halo), min(shape[1], x1 + halo)
                db, valid = read_db(grid, slice(ay, by), slice(ax, bx))
                core = (slice(y0 - ay, y1 - ay), slice(x0 - ax, x1 - ax))
                core_valid = valid[core]
                if core_valid.any():
                    clean = np.where(valid, db, np.float32(median))
                    if method == "black-tophat":
                        enhanced = clean - apply_black_tophat(clean, radius=4)
                    elif method == "unsharp":
                        enhanced = apply_unsharp_mask(clean, radius=4, amount=1.0)
                    elif method == "high-pass":
                        enhanced = apply_high_pass(clean, sigma=HIGH_PASS_SIGMA)
                    else:
                        enhanced = apply_clahe(
                            clean, low, high, CLAHE_KERNEL_SIZE, CLAHE_CLIP_LIMIT
                        )
                    result = np.full(core_valid.shape, np.nan, dtype=np.float32)
                    with np.errstate(over="raise", under="raise", invalid="raise"):
                        result[core_valid] = np.power(
                            np.float32(10), enhanced[core][core_valid] / np.float32(10)
                        )
                    if not np.all(
                        np.isfinite(result[core_valid]) & (result[core_valid] > 0)
                    ):
                        raise ValueError(
                            "Enhanced values cannot be encoded as positive float32"
                        )
                    image[y0:y1, x0:x1] = result
                written_valid += int(core_valid.sum())
                if i % PROGRESS_INTERVAL == 0 or i == total:
                    print(
                        f"{i}/{total} chunks; elapsed {time.monotonic() - started:.0f}s",
                        flush=True,
                    )
            if written_valid != valid_count:
                raise ValueError("Validity count changed")
            output.attrs["complete"] = True
    partial.rename(output_path)
    print(f"Completed: {output_path}", flush=True)
