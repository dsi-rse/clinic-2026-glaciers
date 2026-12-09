"""Get the bounding box of the Pine Island ice shelf from its outline.

The outline is pine_island.shp, drawn in QGIS (see boundary_box/pine_island/README.md). The
bounding box is the smallest rectangle that holds the outline, in EPSG:3031 (Antarctic polar
stereographic). The pipeline takes it as `--region X_MIN Y_MIN X_MAX Y_MAX` in km.

The script prints the four corners and the `--region` line, and saves two files in the
output folder: pine_island_box.csv (the corners) and pine_island_bbox.png (the outline with
its box).

Example:
    uv run python boundary_box/pine_island/get_pine_island_box.py
"""

import argparse
import csv
import sys
from pathlib import Path

import geopandas as gpd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from pyproj import Transformer

from utils.settings import DATA_DIR

EPSG_POLAR = 3031  # Antarctic polar stereographic, in metres
EPSG_LAT_LON = 4326
METRES_PER_KM = 1000
DEFAULT_SHAPEFILE = Path(__file__).parent / "pine_island.shp"
DEFAULT_OUTPUT_DIR = DATA_DIR / "boundary_box" / "pine_island"
BOX_COLOR = "#e34948"
OUTLINE_COLOR = "#2a78d6"
CSV_NAME = "pine_island_box.csv"
PNG_NAME = "pine_island_bbox.png"
CORNER_NAMES = ["SW", "SE", "NE", "NW"]


def parse_args() -> argparse.Namespace:
    """Read the command line options.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--shapefile",
        type=Path,
        default=DEFAULT_SHAPEFILE,
        help="Outline of the ice shelf. Default: pine_island.shp, next to this script.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder for the CSV and the picture. Default: DATA_DIR/boundary_box/pine_island.",
    )
    return parser.parse_args()


def read_outline(shapefile: Path) -> gpd.GeoDataFrame:
    """Read the outline of the ice shelf, in EPSG:3031.

    Args:
        shapefile: Path of the .shp file.

    Returns:
        The outline, with one row per polygon.

    Raises:
        FileNotFoundError: If the shapefile does not exist.
        ValueError: If the shapefile has no polygons.
    """
    if not shapefile.exists():
        msg = f"No shapefile at {shapefile}"
        raise FileNotFoundError(msg)
    outline = gpd.read_file(shapefile)
    if outline.empty:
        msg = f"The shapefile has no polygons: {shapefile}"
        raise ValueError(msg)
    return outline.to_crs(EPSG_POLAR)


def get_box(outline: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    """Get the smallest rectangle that holds the outline.

    Args:
        outline: Outline in EPSG:3031.

    Returns:
        The box (x_min, y_min, x_max, y_max), in metres.
    """
    x_min, y_min, x_max, y_max = outline.total_bounds
    return float(x_min), float(y_min), float(x_max), float(y_max)


def get_corners(
    box: tuple[float, float, float, float],
) -> list[dict[str, float | str]]:
    """Get the four corners of the box, in metres and in latitude and longitude.

    Args:
        box: The box (x_min, y_min, x_max, y_max), in metres.

    Returns:
        One dict per corner (SW, SE, NE, NW), with x_m, y_m, lat and lon.
    """
    x_min, y_min, x_max, y_max = box
    to_lat_lon = Transformer.from_crs(EPSG_POLAR, EPSG_LAT_LON, always_xy=True)
    positions = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
    corners = []
    for name, (x, y) in zip(CORNER_NAMES, positions, strict=True):
        lon, lat = to_lat_lon.transform(x, y)
        corners.append({"corner": name, "x_m": x, "y_m": y, "lat": lat, "lon": lon})
    return corners


def get_region_text(box: tuple[float, float, float, float]) -> str:
    """Write the box as the values of the pipeline option `--region`, in km.

    Args:
        box: The box (x_min, y_min, x_max, y_max), in metres.

    Returns:
        The four values in km, with three decimals, separated by spaces.
    """
    return " ".join(f"{value / METRES_PER_KM:.3f}" for value in box)


def save_corners(corners: list[dict[str, float | str]], output: Path) -> None:
    """Save the corners of the box as a CSV file.

    Args:
        corners: Corners from get_corners.
        output: Path of the CSV file to write.
    """
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["corner", "x_m", "y_m", "lat", "lon"]
        )
        writer.writeheader()
        for corner in corners:
            writer.writerow(
                {
                    "corner": corner["corner"],
                    "x_m": f"{corner['x_m']:.2f}",
                    "y_m": f"{corner['y_m']:.2f}",
                    "lat": f"{corner['lat']:.4f}",
                    "lon": f"{corner['lon']:.4f}",
                }
            )


def plot_box(
    outline: gpd.GeoDataFrame,
    box: tuple[float, float, float, float],
    output: Path,
) -> None:
    """Save a picture of the outline with its bounding box, in km.

    Args:
        outline: Outline in EPSG:3031.
        box: The box (x_min, y_min, x_max, y_max), in metres.
        output: Path of the PNG file to write.
    """
    x_min, y_min, x_max, y_max = (value / METRES_PER_KM for value in box)
    fig = Figure(figsize=(8, 8))
    ax = fig.subplots()
    for shape in outline.geometry:
        for part in getattr(shape, "geoms", [shape]):
            x_edge, y_edge = part.exterior.xy
            ax.fill(
                [x / METRES_PER_KM for x in x_edge],
                [y / METRES_PER_KM for y in y_edge],
                facecolor=OUTLINE_COLOR,
                alpha=0.25,
                edgecolor=OUTLINE_COLOR,
                linewidth=1,
            )
    ax.add_patch(
        Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            facecolor="none",
            edgecolor=BOX_COLOR,
            linewidth=2.5,
            linestyle="--",
        )
    )
    margin = 0.08 * max(x_max - x_min, y_max - y_min)
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km)", fontsize=14)
    ax.set_ylabel("y (km)", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.set_title("Pine Island ice shelf and its bounding box", fontsize=16)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")


def main() -> None:
    """Get the box of the outline, print it and save the CSV and the picture.

    Raises:
        SystemExit: If the shapefile is missing or empty.
    """
    args = parse_args()
    try:
        outline = read_outline(args.shapefile)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Cannot get the box: {error}")

    box = get_box(outline)
    corners = get_corners(box)
    for corner in corners:
        print(
            f"{corner['corner']}: x {corner['x_m']:,.2f} m, y {corner['y_m']:,.2f} m "
            f"(lat {corner['lat']:.4f}, lon {corner['lon']:.4f})"
        )
    print(f"Outline area: {outline.area.sum() / METRES_PER_KM**2:,.0f} km2")
    print(f"--region {get_region_text(box)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_corners(corners, args.output_dir / CSV_NAME)
    plot_box(outline, box, args.output_dir / PNG_NAME)
    print(f"Saved {CSV_NAME} and {PNG_NAME} in {args.output_dir}")


if __name__ == "__main__":
    main()
