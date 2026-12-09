"""Tests for boundary_box/pine_island/get_pine_island_box.py (made-up outlines, small files)."""

import csv
import importlib.util
import os
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

os.environ.setdefault("DATA_DIR", "/tmp/glaciers-data")  # noqa: S108 (only read, never written)
SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "boundary_box"
    / "pine_island"
    / "get_pine_island_box.py"
)
spec = importlib.util.spec_from_file_location("get_pine_island_box", SCRIPT)
get_pine_island_box = importlib.util.module_from_spec(spec)
sys.modules["get_pine_island_box"] = get_pine_island_box
spec.loader.exec_module(get_pine_island_box)

PIPELINE_REGION = (
    "-1686.068 -362.187 -1561.229 -255.680"  # the --region used for Pine Island
)


def write_outline(path: Path, *shapes: object, crs: int = 3031) -> Path:
    """Write the shapes as a shapefile and return its path."""
    gpd.GeoDataFrame(
        {"surface": ["ice shelf"] * len(shapes)}, geometry=list(shapes), crs=crs
    ).to_file(path)
    return path


def test_the_box_holds_all_the_polygons(tmp_path: Path) -> None:
    """The box goes from the smallest to the largest x and y of every polygon."""
    shapefile = write_outline(
        tmp_path / "outline.shp", box(0, 0, 1000, 2000), box(3000, -500, 4000, 100)
    )
    outline = get_pine_island_box.read_outline(shapefile)
    assert get_pine_island_box.get_box(outline) == (0.0, -500.0, 4000.0, 2000.0)


def test_an_outline_in_latitude_and_longitude_is_moved_to_epsg_3031(
    tmp_path: Path,
) -> None:
    """An outline saved in latitude and longitude is read in metres, in EPSG:3031."""
    shapefile = write_outline(
        tmp_path / "outline.shp", box(-100, -75, -99, -74), crs=4326
    )
    outline = get_pine_island_box.read_outline(shapefile)
    assert outline.crs.to_epsg() == get_pine_island_box.EPSG_POLAR
    x_min, y_min, x_max, y_max = get_pine_island_box.get_box(outline)
    assert x_max - x_min > 1000  # noqa: PLR2004 (metres, not degrees)
    assert y_max - y_min > 1000  # noqa: PLR2004


def test_a_missing_shapefile_gives_a_clear_error(tmp_path: Path) -> None:
    """A path with no file gives a FileNotFoundError that names the path."""
    with pytest.raises(FileNotFoundError, match="No shapefile"):
        get_pine_island_box.read_outline(tmp_path / "nothing.shp")


def test_an_empty_outline_gives_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A shapefile with no polygons gives a ValueError."""
    (tmp_path / "empty.shp").write_text("x")
    monkeypatch.setattr(
        get_pine_island_box.gpd,
        "read_file",
        lambda _: gpd.GeoDataFrame(geometry=[], crs=3031),
    )
    with pytest.raises(ValueError, match="no polygons"):
        get_pine_island_box.read_outline(tmp_path / "empty.shp")


def test_the_region_text_is_in_km_with_three_decimals() -> None:
    """The box in metres becomes the four km values of the pipeline option --region."""
    box_m = (-1686067.5, -362186.76, -1561228.8488, -255680.0561)
    assert get_pine_island_box.get_region_text(box_m) == PIPELINE_REGION


def test_the_corners_go_south_west_south_east_north_east_north_west() -> None:
    """The four corners are in a fixed order and share x or y with their neighbors."""
    corners = get_pine_island_box.get_corners((-100.0, -200.0, 300.0, 400.0))
    assert [corner["corner"] for corner in corners] == ["SW", "SE", "NE", "NW"]
    assert (corners[0]["x_m"], corners[0]["y_m"]) == (-100.0, -200.0)
    assert (corners[2]["x_m"], corners[2]["y_m"]) == (300.0, 400.0)
    assert corners[0]["y_m"] == corners[1]["y_m"]
    assert corners[1]["x_m"] == corners[2]["x_m"]
    assert corners[0]["lat"] < 0  # south of the equator


def test_the_shapefile_in_the_repo_gives_the_box_used_by_the_pipeline() -> None:
    """The committed Pine Island outline gives the --region used in the Makefile and README."""
    outline = get_pine_island_box.read_outline(get_pine_island_box.DEFAULT_SHAPEFILE)
    box_m = get_pine_island_box.get_box(outline)
    assert get_pine_island_box.get_region_text(box_m) == PIPELINE_REGION


def test_the_script_saves_the_corners_and_the_picture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Running the script prints the --region line and writes the CSV and the PNG."""
    shapefile = write_outline(tmp_path / "outline.shp", box(0, 0, 1000, 2000))
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "get_pine_island_box.py",
            "--shapefile",
            str(shapefile),
            "--output-dir",
            str(out),
        ],
    )
    get_pine_island_box.main()

    assert "--region 0.000 0.000 1.000 2.000" in capsys.readouterr().out
    assert (out / get_pine_island_box.PNG_NAME).stat().st_size > 0
    with (out / get_pine_island_box.CSV_NAME).open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["corner"] for row in rows] == ["SW", "SE", "NE", "NW"]


def test_a_missing_shapefile_stops_the_script_with_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The script stops with a message, not a traceback, when the outline is missing."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["get_pine_island_box.py", "--shapefile", str(tmp_path / "nothing.shp")],
    )
    with pytest.raises(SystemExit, match="Cannot get the box"):
        get_pine_island_box.main()
