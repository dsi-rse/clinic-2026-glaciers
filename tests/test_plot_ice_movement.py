"""Tests for scripts/plot_ice_movement.py (made-up frames, the picture is not drawn)."""

import importlib.util
import os
import sys
from datetime import date
from pathlib import Path

import pytest

from utils.stack_plot import get_date

os.environ.setdefault("DATA_DIR", "/tmp/glaciers-data")  # noqa: S108 (only read, never written)
SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "plot_ice_movement.py"
spec = importlib.util.spec_from_file_location("plot_ice_movement", SCRIPT)
plot_ice_movement = importlib.util.module_from_spec(spec)
sys.modules["plot_ice_movement"] = plot_ice_movement
spec.loader.exec_module(plot_ice_movement)

STACK = "077_A_140"


def make_frame(directory: Path, day: str) -> Path:
    """Create an empty file named like a frame of the stack 077_A_140 on the given day."""
    path = directory / (
        f"NISAR_L2_PR_GCOV_024_077_A_140_4005_SHSH_A_{day}T135211_{day}T135247_"
        "P05023_N_F_J_001.h5"
    )
    path.write_text("x")
    return path


def run_script(monkeypatch: pytest.MonkeyPatch, *options: str) -> None:
    """Run main() as if the options were typed on the command line."""
    monkeypatch.setattr(sys, "argv", ["plot_ice_movement.py", *options])
    plot_ice_movement.main()


def test_the_defaults_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the stack id is needed: the other options have defaults."""
    monkeypatch.setattr(sys, "argv", ["plot_ice_movement.py", "--stack-id", STACK])
    args = plot_ice_movement.parse_args()
    assert args.stack_id == STACK
    assert args.zoom_km == plot_ice_movement.DEFAULT_ZOOM_KM
    assert args.include_online_only is False


def test_the_stack_id_is_required(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Without a stack id the script stops and says so."""
    monkeypatch.setattr(sys, "argv", ["plot_ice_movement.py"])
    with pytest.raises(SystemExit):
        plot_ice_movement.parse_args()
    assert "--stack-id" in capsys.readouterr().err


def test_a_bad_stack_id_stops_with_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Text that is not a stack id gives a clear message and no picture."""
    with pytest.raises(SystemExit, match="Cannot plot"):
        run_script(
            monkeypatch, "--stack-id", "not a stack", "--image-dir", str(tmp_path)
        )


def test_a_folder_without_frames_stops_with_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An empty folder gives a clear message and no picture."""
    with pytest.raises(SystemExit, match="No .h5 files found"):
        run_script(monkeypatch, "--stack-id", STACK, "--image-dir", str(tmp_path))


def test_a_stack_without_frames_stops_with_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A folder that only has frames of other stacks gives a clear message and no picture."""
    make_frame(tmp_path, "20260701")
    with pytest.raises(
        SystemExit, match="No downloaded frames found for stack 001_D_001"
    ):
        run_script(monkeypatch, "--stack-id", "001_D_001", "--image-dir", str(tmp_path))


def test_the_frames_of_the_stack_are_plotted_oldest_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The picture is asked for all the frames of the stack, and named after the stack."""
    make_frame(tmp_path, "20260713")
    make_frame(tmp_path, "20260701")
    drawn = {}

    def fake_plot_stack(
        stack_id: str,
        frames: list[Path],
        tileserver: object,
        tile_size: int,
        output: Path,
        zoom_km: float,
    ) -> None:
        """Stand-in for plot_stack: record what it was asked to draw instead of drawing."""
        drawn.update(stack_id=stack_id, frames=frames, output=output, zoom_km=zoom_km)

    monkeypatch.setattr(plot_ice_movement, "load_tileserver", lambda *_: object())
    monkeypatch.setattr(plot_ice_movement, "plot_stack", fake_plot_stack)
    out = tmp_path / "out"
    run_script(
        monkeypatch,
        "--stack-id",
        STACK,
        "--image-dir",
        str(tmp_path),
        "--output-dir",
        str(out),
        "--tile-size",
        "1024",
        "--zoom-km",
        "20",
    )

    assert drawn["stack_id"] == STACK
    assert [get_date(frame.name) for frame in drawn["frames"]] == [
        date(2026, 7, 1),
        date(2026, 7, 13),
    ]
    assert drawn["output"] == out / f"stack_{STACK}_1024px.png"
    assert drawn["zoom_km"] == 20  # noqa: PLR2004
    assert "Stack 077_A_140: 2 frames" in capsys.readouterr().out
