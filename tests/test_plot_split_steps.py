"""Tests for scripts/plot_split_steps.py (made-up tiles and a fake tile server, no real data)."""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils.tile_split import split_by_blocks

os.environ.setdefault("DATA_DIR", "/tmp/glaciers-data")  # noqa: S108 (only read, never written)
SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "plot_split_steps.py"
spec = importlib.util.spec_from_file_location("plot_split_steps", SCRIPT)
plot_split_steps = importlib.util.module_from_spec(spec)
sys.modules["plot_split_steps"] = plot_split_steps
spec.loader.exec_module(plot_split_steps)

TILE_M = 1000.0
TILE_KM = 1.0
BLOCK_KM = 2.0
TILES_IN_FRAME_A1 = 16


def frame_name(stack: str, day: str) -> str:
    """A frame name for the given stack (like 062_D_123) and day (like 20260724)."""
    track, direction, frame = stack.split("_")
    return (
        f"NISAR_L2_PR_GCOV_026_{track}_{direction}_{frame}_4005_SHSH_A_"
        f"{day}T135211_{day}T135247_P05023_N_F_J_001.h5"
    )


FRAME_A1 = frame_name("062_D_123", "20260724")
FRAME_A2 = frame_name("062_D_123", "20260816")
FRAME_B = frame_name("041_A_143", "20260723")


def make_table() -> pd.DataFrame:
    """Tiles of three frames on a 4 x 4 grid (frame A1 has 16 tiles, A2 has 4, B has 2)."""
    rows = []
    for frame, n_columns, n_rows in [
        (FRAME_A1, 4, 4),
        (FRAME_A2, 2, 2),
        (FRAME_B, 2, 1),
    ]:
        for row in range(n_rows):
            for col in range(n_columns):
                rows.append(
                    (frame, row, col, 500.0 + col * TILE_M, 500.0 + row * TILE_M)
                )
    tiles = pd.DataFrame(rows, columns=["frame", "row", "col", "x_m", "y_m"])
    return split_by_blocks(tiles, TILE_M, BLOCK_KM)


def test_choose_sample_takes_the_stacks_with_most_frames() -> None:
    """Without stack ids, the stack with the most frames comes first."""
    sample = plot_split_steps.choose_sample(make_table(), n_stacks=1, max_dates=3)
    assert list(sample) == ["062_D_123"]


def test_choose_sample_lists_the_oldest_dates_first() -> None:
    """The frames of a stack are sorted by date, and only max_dates are kept."""
    table = make_table()
    both = plot_split_steps.choose_sample(table, n_stacks=1, max_dates=3)
    assert both["062_D_123"] == [FRAME_A1, FRAME_A2]
    one = plot_split_steps.choose_sample(table, n_stacks=1, max_dates=1)
    assert one["062_D_123"] == [FRAME_A1]


def test_choose_sample_with_stack_ids() -> None:
    """Given stack ids are used, in the given order, instead of the largest stacks."""
    sample = plot_split_steps.choose_sample(
        make_table(), n_stacks=1, max_dates=1, stack_ids=["041_A_143", "062_D_123"]
    )
    assert list(sample) == ["041_A_143", "062_D_123"]


def test_choose_sample_unknown_stack_stops_with_a_message() -> None:
    """A stack with no tiles left gives a clear message and stops."""
    with pytest.raises(SystemExit, match="No tiles of stack 999_A_999"):
        plot_split_steps.choose_sample(
            make_table(), n_stacks=1, max_dates=1, stack_ids=["999_A_999"]
        )


def test_the_first_three_pictures_are_written(tmp_path: Path) -> None:
    """The study area, the blocks and the sample tiles are saved as PNG files."""
    table = make_table()
    sample = plot_split_steps.choose_sample(table, n_stacks=1, max_dates=1)
    region = (0.0, 0.0, 4000.0 / 1000, 4000.0 / 1000)  # km: x_min, y_min, x_max, y_max
    study_area = tmp_path / "1.png"
    blocks = tmp_path / "2.png"
    sample_tiles = tmp_path / "3.png"
    plot_split_steps.plot_study_area(table, TILE_KM, region, study_area)
    plot_split_steps.plot_blocks(table, TILE_KM, BLOCK_KM, region, blocks)
    plot_split_steps.plot_sample_tiles(
        table, sample, TILE_KM, BLOCK_KM, region, sample_tiles
    )
    for picture in (study_area, blocks, sample_tiles):
        assert picture.stat().st_size > 0


class FakeTileServer:
    """A tile server that returns a flat gray tile for every tile."""

    def get_stats(self, frame: Path) -> dict:
        """No statistics are needed for flat tiles."""
        return {}

    def render_tile(
        self, frame: Path, stats: dict, tile_size: int, row: int, col: int
    ) -> np.ndarray:
        """A 16 x 16 gray tile."""
        return np.full((16, 16), 120, dtype=np.uint8)


def test_the_split_picture_counts_train_test_and_dropped_tiles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Picture 4 is written, one panel per stack, and it prints the tiles of each split."""
    table = make_table()
    sample = plot_split_steps.choose_sample(
        table, n_stacks=2, max_dates=1, stack_ids=["062_D_123", "041_A_143"]
    )

    def fake_tile_boxes(frame: Path, tileserver: object, tile_size: int) -> list[dict]:
        """Stand-in for the tile server: one box in metres for each table row of the frame."""
        tiles = table[table["frame"] == frame.name]
        return [
            {
                "row": t.row,
                "col": t.col,
                "left": t.x_m - TILE_M / 2,
                "right": t.x_m + TILE_M / 2,
                "bottom": t.y_m - TILE_M / 2,
                "top": t.y_m + TILE_M / 2,
            }
            for t in tiles.itertuples()
        ]

    monkeypatch.setattr(
        plot_split_steps, "load_tileserver", lambda *_: FakeTileServer()
    )
    monkeypatch.setattr(
        plot_split_steps,
        "find_frames",
        lambda _: [Path(name) for name in table["frame"].unique()],
    )
    monkeypatch.setattr(plot_split_steps, "get_tile_boxes", fake_tile_boxes)
    args = argparse.Namespace(
        image_dir=tmp_path,
        cache_dir=tmp_path,
        tile_size=2048,
        block_km=BLOCK_KM,
        gap_km=0.0,
    )
    output = tmp_path / "4.png"
    plot_split_steps.plot_sample_split(table, sample, args, TILE_KM, None, output)

    assert output.stat().st_size > 0
    printed = capsys.readouterr().out
    assert "062_D_123 2026-07-24" in printed
    assert "041_A_143 2026-07-23" in printed
    # Frame A1 has 16 tiles: all of them are train, test or dropped.
    counts = table[table["frame"] == FRAME_A1]["split"].value_counts().to_dict()
    assert sum(counts.values()) == TILES_IN_FRAME_A1
    assert f"'train': {counts.get('train', 0)}" in printed
