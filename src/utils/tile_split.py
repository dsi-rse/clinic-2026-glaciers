"""Split NISAR tiles into train and test with a checkerboard of square blocks.

The frames overlap a lot (they all cover the same ice), so splitting by frame or by tile
number would still put the same ground in train and in test. Instead we split the ground,
following spatial block cross-validation (Kattenborn et al. 2022, Stock 2025):

1. Find the tiles of every frame and the position of each tile center on the map (metres).
2. Cover the map with a grid of square blocks. Blocks next to each other have opposite
   colors, like a checkerboard: one color is train, the other is test.
3. A tile goes to the block that holds its center, whatever frame it comes from, so
   overlapping frames of the same place land on the same side.
4. Drop the tiles near the block edges (a gap), so train and test tiles never touch.
5. Check that no train tile is closer than the gap to a test tile.

All NISAR frames use the same map projection (EPSG:3031, metres), so positions from
different frames can be compared directly.
"""

import importlib.util
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO_DIR = Path(__file__).resolve().parent.parent.parent
TILESERVER_FILE = REPO_DIR / "labelstudio" / "tileserver" / "tileserver.py"
EXPECTED_EPSG = 3031
METRES_PER_KM = 1000
# macOS file flag set on files that Box keeps online-only (not downloaded to this computer)
DATALESS_FLAG = 0x40000000
DEFAULT_TILE_SIZE = 4096  # pixels, the same as the Label Studio tiles
# Augmented frames are saved next to the originals as <original name>_<method>.h5
AUGMENTATION_METHODS = ("high_pass", "black_tophat", "clahe", "unsharp_mask")
START_DATE_PART = 11  # position of the start date in a NISAR file name split by "_"


def load_tileserver(image_dir: Path, cache_dir: Path) -> object:
    """Import tileserver.py without changing it.

    It reads its folders from environment variables when imported, so we set them first.

    Args:
        image_dir: Folder with the frames.
        cache_dir: Folder for the tile cache.

    Returns:
        The tileserver module.
    """
    os.environ["IMAGE_DIR"] = str(image_dir)
    os.environ["CACHE_DIR"] = str(cache_dir)
    spec = importlib.util.spec_from_file_location("tileserver", TILESERVER_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tileserver"] = module
    spec.loader.exec_module(module)
    return module


def find_frames(image_dir: Path) -> list[Path]:
    """Return all .h5 frames in image_dir (and its subfolders), sorted by path.

    Args:
        image_dir: Folder with the frames.

    Returns:
        The paths of the frames.

    Raises:
        FileNotFoundError: If there is no .h5 frame in the folder.
    """
    frames = sorted(
        path for path in image_dir.rglob("*") if path.suffix.lower() in (".h5", ".hdf5")
    )
    if not frames:
        msg = f"No .h5 files found in {image_dir}"
        raise FileNotFoundError(msg)
    return frames


def is_dataless(flags: int) -> bool:
    """True if these macOS file flags mark the file as online-only.

    Args:
        flags: The macOS file flags.

    Returns:
        True if the flags mark the file as online-only.
    """
    return bool(flags & DATALESS_FLAG)


def is_online_only(path: Path) -> bool:
    """True if the file is online-only (Box has not downloaded it), so reading it would wait.

    Only macOS marks files this way. On other systems every file counts as downloaded.

    Args:
        path: Path of the file.

    Returns:
        True if the file is online-only.
    """
    return is_dataless(getattr(path.stat(), "st_flags", 0))


def get_frame_tiles(
    frame: Path, tileserver: object, tile_size: int
) -> tuple[list[dict], float]:
    """Find the tiles with data in one frame and where each tile center is on the map.

    Args:
        frame: Path of the frame.
        tileserver: The tileserver module.
        tile_size: Tile size in pixels.

    Returns:
        The tiles (frame, row, col, x_m, y_m) and the tile width in metres.

    Raises:
        ValueError: If the frame is not in the expected map system (EPSG:3031).
    """
    # The same tiles that Label Studio offers: tiles with enough valid data
    stats = tileserver.get_stats(frame)  # slow the first time, then cached
    tiles = tileserver.list_tiles(stats, tile_size)

    with h5py.File(frame, "r") as handle:
        grid = handle[tileserver.GRID]
        epsg = int(grid["projection"].attrs["epsg_code"])
        if epsg != EXPECTED_EPSG:
            msg = f"{frame.name} uses EPSG:{epsg}, expected {EXPECTED_EPSG}"
            raise ValueError(msg)
        x_coordinates = grid["xCoordinates"][:]  # one value per pixel column, metres
        y_coordinates = grid["yCoordinates"][:]  # one value per pixel row, metres
        pixel_m = float(grid["xCoordinateSpacing"][()])

    rows = []
    for tile in tiles:
        # Position of the tile's middle pixel
        middle_col = tile["x0"] + tile["width"] // 2
        middle_row = tile["y0"] + tile["height"] // 2
        rows.append(
            {
                "frame": frame.name,
                "row": tile["row"],
                "col": tile["col"],
                "x_m": float(x_coordinates[middle_col]),
                "y_m": float(y_coordinates[middle_row]),
            }
        )
    return rows, tile_size * abs(pixel_m)


def get_all_tiles(
    frames: list[Path], tileserver: object, tile_size: int
) -> tuple[pd.DataFrame, float]:
    """Tiles of every frame in one table, and the tile width in metres.

    Args:
        frames: Paths of the frames.
        tileserver: The tileserver module.
        tile_size: Tile size in pixels.

    Returns:
        The table of tiles and the tile width in metres.

    Raises:
        ValueError: If the frames have different pixel sizes.
    """
    all_rows = []
    tile_m = None
    for frame in frames:
        rows, frame_tile_m = get_frame_tiles(frame, tileserver, tile_size)
        if tile_m is not None and frame_tile_m != tile_m:
            msg = f"{frame.name} has a different pixel size from the other frames"
            raise ValueError(msg)
        tile_m = frame_tile_m
        all_rows.extend(rows)
    return pd.DataFrame(all_rows), tile_m


def check_no_leakage(
    tiles: pd.DataFrame, labels: pd.Series, tile_m: float, gap_km: float
) -> None:
    """Raise an error if a train tile is closer than the gap to a test tile.

    Two tiles are too close if both their x and y centers are less than
    (tile width + gap) apart: then the squares overlap or are inside the gap.

    Args:
        tiles: The tiles: one row each, with x_m and y_m (the tile center).
        labels: "train", "test" or "gap" for each tile.
        tile_m: Tile width in metres.
        gap_km: Gap between train and test, in km.

    Raises:
        ValueError: If a train tile is closer than the gap to a test tile.
    """
    min_distance = tile_m + gap_km * METRES_PER_KM
    train_centers = tiles.loc[labels == "train", ["x_m", "y_m"]].to_numpy()
    test_centers = tiles.loc[labels == "test", ["x_m", "y_m"]].to_numpy()

    # Distance from each test tile to its nearest train tile. p=inf means "the larger of
    # the x and y distances", which is the right distance for squares.
    nearest, _ = cKDTree(train_centers).query(test_centers, p=np.inf)
    n_too_close = int((nearest < min_distance).sum())
    if n_too_close > 0:
        msg = f"Leakage: {n_too_close} test tiles are too close to a train tile"
        raise ValueError(msg)


def get_tile_corner(tiles: pd.DataFrame, tile_m: float) -> tuple[float, float]:
    """Lower left corner (x, y in metres) of the area covered by the tiles.

    Tile positions are centers, so the corner is half a tile below the lowest center.

    Args:
        tiles: The tiles: one row each, with x_m and y_m (the tile center).
        tile_m: Tile width in metres.

    Returns:
        The corner, as (x, y) in metres.
    """
    half = tile_m / 2
    return float(tiles["x_m"].min() - half), float(tiles["y_m"].min() - half)


def get_grid_start(
    tiles: pd.DataFrame, origin: tuple[float, float] | None
) -> tuple[float, float]:
    """Where the grid of blocks starts (x, y in metres): origin, or the corner of the tiles.

    Args:
        tiles: The tiles: one row each, with x_m and y_m (the tile center).
        origin: (x, y) in metres where the grid starts, or None.

    Returns:
        The start of the grid, as (x, y) in metres.
    """
    if origin is not None:
        return origin
    return float(tiles["x_m"].min()), float(tiles["y_m"].min())


def filter_region(
    tiles: pd.DataFrame, tile_m: float, region_km: tuple[float, float, float, float]
) -> pd.DataFrame:
    """Keep the tiles that lie completely inside a rectangle.

    Every tile is treated as a full-size square, so a smaller tile on the edge of a frame is
    only kept when a full-size square would fit.

    Args:
        tiles: The tiles: one row each, with x_m and y_m (the tile center).
        tile_m: Tile width in metres.
        region_km: Bounding box in km: (x_min, y_min, x_max, y_max).

    Returns:
        The tiles inside the box.
    """
    x_min, y_min, x_max, y_max = (value * METRES_PER_KM for value in region_km)
    half = tile_m / 2
    inside = (
        (tiles["x_m"] - half >= x_min)
        & (tiles["x_m"] + half <= x_max)
        & (tiles["y_m"] - half >= y_min)
        & (tiles["y_m"] + half <= y_max)
    )
    return tiles[inside].reset_index(drop=True)


def locate_blocks(
    tiles: pd.DataFrame,
    block_km: float,
    swap: bool = False,
    origin: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Find the block of each tile and the color of that block (train or test).

    The grid of square blocks starts at origin, or at the lower left corner of the tile
    centers when origin is None. block_x and block_y are the column and row of the block.
    Blocks that share an edge always have opposite colors, like a checkerboard.

    Args:
        tiles: The tiles: one row each, with x_m and y_m (the tile center).
        block_km: Block size in km.
        swap: True to swap train and test.
        origin: (x, y) in metres where the grid starts, or None.

    Returns:
        The tiles with three more columns: block_x, block_y and block_color ("train" or "test").
    """
    block_m = block_km * METRES_PER_KM
    x_start, y_start = get_grid_start(tiles, origin)
    block_x = ((tiles["x_m"] - x_start) // block_m).astype(int)
    block_y = ((tiles["y_m"] - y_start) // block_m).astype(int)

    # The color is the parity of the block's column plus its row
    is_first_color = (block_x + block_y) % 2 == 0
    is_train_color = ~is_first_color if swap else is_first_color
    block_color = pd.Series("test", index=tiles.index)
    block_color[is_train_color] = "train"
    return pd.DataFrame(
        {"block_x": block_x, "block_y": block_y, "block_color": block_color}
    )


def assign_blocks(
    tiles: pd.DataFrame,
    tile_m: float,
    block_km: float,
    gap_km: float = 0.0,
    swap: bool = False,
    origin: tuple[float, float] | None = None,
) -> pd.Series:
    """Label each tile "train", "test" or "gap" using square blocks in a checkerboard.

    A grid of square blocks (block_km on each side) covers the map. Blocks next to each
    other always have opposite colors, like a checkerboard: one color is train, the other
    is test. A tile belongs to the block that holds its center, whatever frame it comes
    from. Tiles whose center is closer to a block edge than half a tile (plus half of
    gap_km) are dropped ("gap"), so no train tile touches a test tile.

    Args:
        tiles: The tiles: one row each, with x_m and y_m (the tile center).
        tile_m: Tile width in metres.
        block_km: Block size in km.
        gap_km: Gap between train and test, in km.
        swap: True to swap train and test.
        origin: (x, y) in metres where the grid starts, or None.

    Returns:
        "train", "test" or "gap" for each tile.

    Raises:
        ValueError: If the block is too small for the tiles and the gap, or if no train or test tile is left.
    """
    block_m = block_km * METRES_PER_KM
    margin = tile_m / 2 + gap_km * METRES_PER_KM / 2
    if block_m <= 2 * margin:
        msg = (
            f"A {block_km:g} km block is too small for {tile_m / METRES_PER_KM:.1f} km "
            f"tiles with a {gap_km:g} km gap: every tile would be dropped"
        )
        raise ValueError(msg)

    block_color = locate_blocks(tiles, block_km, swap, origin)["block_color"]
    is_train_color = block_color == "train"

    # Position of each tile center in the grid
    x_start, y_start = get_grid_start(tiles, origin)
    x_in_grid = tiles["x_m"] - x_start
    y_in_grid = tiles["y_m"] - y_start

    # Distance from each tile center to the nearest block edge, along x and along y
    x_left = x_in_grid % block_m
    y_below = y_in_grid % block_m
    x_to_edge = np.minimum(x_left, block_m - x_left)
    y_to_edge = np.minimum(y_below, block_m - y_below)
    near_edge = (x_to_edge < margin) | (y_to_edge < margin)

    labels = pd.Series("gap", index=tiles.index)
    labels[is_train_color & ~near_edge] = "train"
    labels[~is_train_color & ~near_edge] = "test"

    for name in ("train", "test"):
        if not (labels == name).any():
            msg = f"No {name} tiles with {block_km:g} km blocks: try a smaller gap"
            raise ValueError(msg)
    return labels


def is_augmented(frame: Path) -> bool:
    """True if the file is an augmented copy of a frame, for example ..._001_black_tophat.h5.

    The original NISAR names never contain a method name, so any file that does is an
    augmented one (also with an extra part, like ..._black_tophat_r4.h5).

    Args:
        frame: Path of the file.

    Returns:
        True if the file is an augmented copy.
    """
    methods = "|".join(AUGMENTATION_METHODS)
    return re.search(rf"_({methods})(_|$)", frame.stem) is not None


def get_start_date(frame: Path) -> str:
    """Return the start date and time of a NISAR frame, for example "20260723T015731".

    The start time is the 12th part of the name: ..._A_20260723T015731_20260723T015807_...

    Args:
        frame: Path of the frame.

    Returns:
        The start date and time.

    Raises:
        ValueError: If the file name does not look like a NISAR frame name.
    """
    parts = frame.name.split("_")
    if len(parts) > START_DATE_PART and re.fullmatch(
        r"\d{8}T\d{6}", parts[START_DATE_PART]
    ):
        return parts[START_DATE_PART]
    msg = (
        f"Cannot read the start date of {frame.name}: expected a NISAR file name like "
        "NISAR_L2_PR_GCOV_026_041_A_142_4005_SHSH_A_20260723T015731_..., so the file "
        "cannot be used with --date-prefix. Move or rename it, or run without --date-prefix."
    )
    raise ValueError(msg)


def filter_frames_by_date(
    frames: list[Path], date_prefix: str, image_dir: Path
) -> list[Path]:
    """Keep the frames whose start date begins with date_prefix (all frames if it is empty).

    For example "202607" keeps the frames that start in July 2026.

    Args:
        frames: Paths of the frames.
        date_prefix: Start of the frame dates, for example "202607" (empty for all).
        image_dir: Folder with the frames, used in the error message.

    Returns:
        The frames of those dates.

    Raises:
        FileNotFoundError: If no frame starts with the date.
    """
    if not date_prefix:
        return frames
    kept = [frame for frame in frames if get_start_date(frame).startswith(date_prefix)]
    if not kept:
        msg = f"No frames start with the date {date_prefix} in {image_dir}"
        raise FileNotFoundError(msg)
    return kept


def load_tiles(
    image_dir: Path,
    cache_dir: Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    include_online_only: bool = False,
    date_prefix: str = "",
) -> tuple[pd.DataFrame, float]:
    """Find the tiles of every frame in image_dir.

    The table has one row per tile: frame, row, col, x_m and y_m (the tile center).
    Frames that Box keeps online-only are skipped unless include_online_only is True,
    because reading them means waiting for a large download.
    If date_prefix is given (for example "202607"), only the frames whose start date
    begins with it are used. Augmented copies of the frames (..._black_tophat.h5) are never
    used, so the split is the same with or without augmentation.

    Args:
        image_dir: Folder with the frames.
        cache_dir: Folder for the tile cache.
        tile_size: Tile size in pixels.
        include_online_only: True to also read online-only frames.
        date_prefix: Start of the frame dates, for example "202607" (empty for all).

    Returns:
        The table of tiles and the tile width in metres.

    Raises:
        FileNotFoundError: If there is no usable frame (only augmented frames, none of those dates, or none downloaded).
    """
    tileserver = load_tileserver(image_dir, cache_dir)
    # All frames
    frames = find_frames(image_dir)

    # The split always uses the original frames, so it is the same for every augmentation
    originals = [frame for frame in frames if not is_augmented(frame)]
    if len(originals) < len(frames):
        print(
            f"Ignoring {len(frames) - len(originals)} augmented frames (split uses the originals)"
        )
    if not originals:
        msg = f"Only augmented frames found in {image_dir}: the original frames are needed"
        raise FileNotFoundError(msg)
    frames = originals

    frames = filter_frames_by_date(frames, date_prefix, image_dir)

    if not include_online_only:
        online_only = [frame for frame in frames if is_online_only(frame)]
        frames = [frame for frame in frames if frame not in online_only]
        if online_only:
            print(f"Skipping {len(online_only)} online-only frames (not downloaded):")
            for frame in online_only:
                print(f"  {frame.name}")
        if not frames:
            msg = "No downloaded frames: make them available offline, or use --include-online-only"
            raise FileNotFoundError(msg)
    return get_all_tiles(frames, tileserver, tile_size)


def split_by_blocks(
    tiles: pd.DataFrame,
    tile_m: float,
    block_km: float,
    gap_km: float = 0.0,
    swap: bool = False,
    origin: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Add a split column (train, test or gap) with square blocks in a checkerboard.

    Unless origin is given, the grid starts at the lower left corner of the tiles, so the
    blocks cover all the tiles that are left (for example after the bounding box).

    Args:
        tiles: The tiles: one row each, with x_m and y_m (the tile center).
        tile_m: Tile width in metres.
        block_km: Block size in km.
        gap_km: Gap between train and test, in km.
        swap: True to swap train and test.
        origin: (x, y) in metres where the grid starts, or None.

    Returns:
        The tiles with a split column.
    """
    if origin is None:
        origin = get_tile_corner(tiles, tile_m)
    labels = assign_blocks(tiles, tile_m, block_km, gap_km, swap, origin)
    check_no_leakage(tiles, labels, tile_m, gap_km)
    blocks = locate_blocks(tiles, block_km, swap, origin)
    return tiles.assign(split=labels, **blocks)
