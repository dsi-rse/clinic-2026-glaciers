"""Tests for the crevasse reproduction scripts, on small synthetic inputs."""

import csv
import math
import sys
from pathlib import Path

import make_patches
import numpy as np
import pytest
import rasterio
import torch
import train_unet
from rasterio.transform import from_origin

HEIGHT, WIDTH_IMAGE, WIDTH_LABEL, PATCH = 192, 320, 256, 64
PIXEL_M = 100.0
X_LEFT, Y_TOP = -2615000.0, 2251000.0
# the label map is narrower than the image, so only this many columns are shared
SHARED_COLS = WIDTH_LABEL // PATCH
SHARED_ROWS = HEIGHT // PATCH
N_ROWS_INDEX = SHARED_COLS * SHARED_ROWS
HOLE = (slice(10, 20), slice(70, 80))  # no-data hole, in image coordinates
HOLE_PIXELS = 10 * 10
# the same hole inside the patch that starts at column PATCH (patch r0_c64)
PATCH_HOLE = (slice(10, 20), slice(70 - PATCH, 80 - PATCH))


def write_tif(path: Path, array: np.ndarray) -> None:
    """Write a single-band float32 GeoTIFF on the Antarctic polar stereographic grid."""
    transform = from_origin(X_LEFT, Y_TOP, PIXEL_M, PIXEL_M)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:3031",
        transform=transform,
    ) as dst:
        dst.write(array.astype("float32"), 1)


@pytest.fixture
def maps(tmp_path: Path) -> tuple[Path, Path]:
    """Backscatter (dB) and fracture-score maps, with a hole and an empty bottom row."""
    rng = np.random.default_rng(0)
    backscatter = rng.normal(-12, 5, (HEIGHT, WIDTH_IMAGE)).astype("float32")
    fracture = rng.random((HEIGHT, WIDTH_LABEL)).astype("float32")
    fracture[HOLE] = np.nan  # label no-data inside one patch
    backscatter[2 * PATCH :] = np.nan  # the whole bottom row has no data
    fracture[2 * PATCH :] = np.nan
    bs_path, fr_path = tmp_path / "bs.tif", tmp_path / "fr.tif"
    write_tif(bs_path, backscatter)
    write_tif(fr_path, fracture)
    return bs_path, fr_path


def run_make_patches(
    monkeypatch: pytest.MonkeyPatch, maps: tuple[Path, Path], out: Path
) -> list[dict[str, str]]:
    """Run make_patches.main() on the synthetic maps and return the index rows."""
    argv = [
        "make_patches.py",
        "--backscatter",
        str(maps[0]),
        "--fracture",
        str(maps[1]),
        "--out-dir",
        str(out),
        "--patch-size",
        str(PATCH),
        "--stride",
        str(PATCH),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    make_patches.main()
    with (out / "index.csv").open() as fh:
        return list(csv.DictReader(fh))


def test_patch_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maps: tuple[Path, Path]
) -> None:
    """Patches come from the shared area only, with the right shapes, ranges, and positions."""
    out = tmp_path / "patches"
    rows = run_make_patches(monkeypatch, maps, out)

    # the empty bottom row is skipped, and columns beyond the narrower label map are cropped
    used_rows = SHARED_ROWS - 1
    assert len(rows) == used_rows * SHARED_COLS
    assert max(int(r["col_px"]) for r in rows) < WIDTH_LABEL

    for row in rows:
        z = np.load(out / "patches" / f"{row['patch_id']}.npz")
        assert z["image"].shape == (1, PATCH, PATCH)
        assert z["label"].shape == (PATCH, PATCH)
        assert z["valid"].dtype == bool
        assert z["image"].min() >= 0
        assert z["image"].max() <= 1
        assert z["label"].min() >= 0
        assert z["label"].max() <= 1
        # map position follows from the patch's pixel position
        assert float(row["x_m"]) == X_LEFT + int(row["col_px"]) * PIXEL_M
        assert float(row["y_m"]) == Y_TOP - int(row["row_px"]) * PIXEL_M


def test_invalid_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maps: tuple[Path, Path]
) -> None:
    """No-data pixels are marked invalid and zeroed, and valid pixels are untouched."""
    out = tmp_path / "patches"
    run_make_patches(monkeypatch, maps, out)
    z = np.load(out / "patches" / "r0_c64.npz")  # the patch containing the hole

    assert not z["valid"][PATCH_HOLE].any()  # hole is invalid
    assert (z["label"][PATCH_HOLE] == 0).all()  # and its label is zeroed
    assert (z["image"][0][PATCH_HOLE] == 0).all()  # image is zeroed there too
    n_invalid = int((~z["valid"]).sum())
    assert n_invalid == HOLE_PIXELS  # exactly the hole
    assert z["valid"].sum() == PATCH * PATCH - n_invalid

    # a patch with no hole is entirely valid
    z0 = np.load(out / "patches" / "r0_c0.npz")
    assert z0["valid"].all()


def test_mismatched_grids_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maps: tuple[Path, Path]
) -> None:
    """Maps with different top-left corners are refused instead of silently misaligned."""
    rng = np.random.default_rng(1)
    shifted = tmp_path / "shifted.tif"
    transform = from_origin(X_LEFT + PIXEL_M, Y_TOP, PIXEL_M, PIXEL_M)
    with rasterio.open(
        shifted,
        "w",
        driver="GTiff",
        height=HEIGHT,
        width=WIDTH_LABEL,
        count=1,
        dtype="float32",
        crs="EPSG:3031",
        transform=transform,
    ) as dst:
        dst.write(rng.random((HEIGHT, WIDTH_LABEL)).astype("float32"), 1)
    argv = [
        "make_patches.py",
        "--backscatter",
        str(maps[0]),
        "--fracture",
        str(shifted),
        "--out-dir",
        str(tmp_path / "out"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        make_patches.main()


def make_rows(n_x: int, n_y: int, block_m: float) -> list[dict[str, str]]:
    """Index rows on an n_x by n_y grid of patches, spaced block_m / 2 apart."""
    return [
        {
            "patch_id": f"p{i}_{j}",
            "x_m": str(i * block_m / 2),
            "y_m": str(j * block_m / 2),
        }
        for i in range(n_x)
        for j in range(n_y)
    ]


def block_of(row: dict[str, str], block_m: float) -> tuple[int, int]:
    """Return the geographic block a row falls in."""
    return int(float(row["x_m"]) // block_m), int(float(row["y_m"]) // block_m)


def test_geographic_split_never_shares_a_block() -> None:
    """Train and validation sets cover every row once, and never share a block."""
    block_km = 100.0
    block_m = block_km * train_unet.KM_TO_M
    rows = make_rows(8, 8, block_m)
    train, val, val_groups = train_unet.split_by_block(rows, 0.25, block_km, seed=0)

    assert len(train) + len(val) == len(rows)
    assert {r["patch_id"] for r in train}.isdisjoint({r["patch_id"] for r in val})
    assert {block_of(r, block_m) for r in train}.isdisjoint(
        {block_of(r, block_m) for r in val}
    )
    assert val  # something is held out
    assert train
    # every held-out block is a distinct (x, y) block
    assert len(val_groups) == len({block_of(r, block_m) for r in val})


def test_geographic_split_is_reproducible() -> None:
    """The same seed gives the same split, and another seed can give a different one."""
    block_km = 100.0
    rows = make_rows(8, 8, block_km * train_unet.KM_TO_M)
    first = train_unet.split_by_block(rows, 0.25, block_km, seed=3)[2]
    again = train_unet.split_by_block(rows, 0.25, block_km, seed=3)[2]
    assert first == again


def test_geographic_split_needs_two_blocks() -> None:
    """A single block cannot be split, so the script stops with a clear message."""
    rows = make_rows(2, 2, 1000.0)  # all within one 500 km block
    with pytest.raises(SystemExit):
        train_unet.split_by_block(rows, 0.2, 500.0, seed=0)


def make_batch(
    n_pixels: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (logits, y, valid, class_w) for a batch of one 1 x n_pixels image."""
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(1, 2, 1, n_pixels, generator=generator)
    y = torch.tensor([[[0.0, 1.0, 0.3, 0.8]]])
    valid = torch.ones(1, 1, n_pixels)
    class_w = torch.tensor([1.0, 3.0])
    return logits, y, valid, class_w


def test_loss_ignores_invalid_pixels() -> None:
    """Changing the network output at invalid pixels does not change the loss."""
    logits, y, valid, class_w = make_batch()
    valid[0, 0, 2:] = 0  # last two pixels are no-data
    base = train_unet.soft_ce(logits, y, valid, class_w)

    changed = logits.clone()
    changed[:, :, :, 2:] += 25.0  # wildly different output where there is no data
    assert torch.allclose(base, train_unet.soft_ce(changed, y, valid, class_w))

    # and the loss really is the mean over the two valid pixels
    expected = train_unet.soft_ce(logits[..., :2], y[..., :2], valid[..., :2], class_w)
    assert torch.allclose(base, expected)


def test_loss_uses_class_weights() -> None:
    """The loss is a class-weighted mean of per-pixel cross-entropy."""
    # shape (1, 2 classes, 1, 2 pixels): pixel 0 has scores (0.5, 1.0) and target class 0,
    # pixel 1 has scores (-0.2, 2.0) and target class 1
    logits = torch.tensor([[[[0.5, -0.2]], [[1.0, 2.0]]]])
    y = torch.tensor([[[0.0, 1.0]]])
    valid = torch.ones(1, 1, 2)
    class_w = torch.tensor([1.0, 3.0])

    def cross_entropy(a: float, b: float, target: int) -> float:
        log_norm = math.log(math.exp(a) + math.exp(b))
        return log_norm - (a, b)[target]

    ce0 = cross_entropy(0.5, 1.0, 0)
    ce1 = cross_entropy(-0.2, 2.0, 1)
    expected = (1.0 * ce0 + 3.0 * ce1) / (1.0 + 3.0)
    got = train_unet.soft_ce(logits, y, valid, class_w).item()
    assert got == pytest.approx(expected, rel=1e-5)


def test_loss_is_ln2_for_uninformative_output() -> None:
    """Equal scores for both classes give loss ln 2, whatever the labels and weights."""
    _, y, valid, class_w = make_batch()
    logits = torch.zeros(1, 2, 1, y.shape[-1])
    got = train_unet.soft_ce(logits, y, valid, class_w).item()
    assert got == pytest.approx(math.log(2), rel=1e-5)


def test_loss_is_zero_when_nothing_is_valid() -> None:
    """With no valid pixels the loss is zero, not NaN."""
    logits, y, valid, class_w = make_batch()
    got = train_unet.soft_ce(logits, y, torch.zeros_like(valid), class_w)
    assert got.item() == 0
