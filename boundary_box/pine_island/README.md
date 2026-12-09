# `boundary_box/pine_island/`: the bounding box of the Pine Island Ice Shelf

The pipeline only looks at the tiles inside a rectangle, the **bounding box**, which it takes as the
option `--region X_MIN Y_MIN X_MAX Y_MAX` in km. This folder explains how the box for the Pine Island
Ice Shelf was obtained, and the script that reproduces it from the outline of the ice shelf.

## Why a bounding box

Pine Island is a small region of all the images in the data folder. The box was defined from the
geographic position of the ice shelf, so the pipeline discards every frame and tile that lies outside
it. This matters because it reduces the time people spend on the images: only tiles of the study area
are split and offered for labeling.

The box is an approximation. It was made while the dataset was not final, and it can be improved.

## The process in three steps

1. **Outline of the ice shelf (done by hand in QGIS).** A shapefile that marks the ice shelves of
   Antarctica was downloaded (the layer is called `add_coastline_high_res_polygon_v7_8`, a coastline file
   of the Antarctic Digital Database, version 7.8). In QGIS the ice shelf polygons were separated from it
   (`ice_shelves.shp`), and Pine Island was found by eye on the map: its two polygons were selected and
   saved as [`pine_island.shp`](pine_island.shp) in EPSG:3031 (about 5,024 km²). The exact QGIS steps
   were not recorded, and the QGIS project is not in this repo, so this step is not scripted.
2. **Bounding box (scripted).** [`get_pine_island_box.py`](get_pine_island_box.py) reads the outline and
   takes the smallest rectangle that holds it. It prints the four corners and the `--region` line, and
   saves a table of the corners and a picture.
3. **Use in the pipeline.** The box is given to the pipeline in km (meters divided by 1,000):

   ```bash
   make run-pipeline ARGS="--region -1686.068 -362.187 -1561.229 -255.680 --block-km 40.96 --tile-size 1024"
   ```

   The same `--region` works for `scripts/split_tiles.py` and `scripts/plot_split_steps.py`. Point
   `LABELSTUDIO_IMAGE_SUBDIR` in `.env` at `nisar_data/nisar_gcov_pig`, the folder with the Pine Island
   frames (see [`scripts/README.md`](../../scripts/README.md)).

## Run the script

```bash
uv run python boundary_box/pine_island/get_pine_island_box.py
```

| Option | Default | What it does |
| --- | --- | --- |
| `--shapefile` | `pine_island.shp` in this folder | Outline of the ice shelf. |
| `--output-dir` | `DATA_DIR/boundary_box/pine_island` | Folder for the corner table and the picture. |

It needs no download and no internet. Run it with another outline (`--shapefile`) to get the box of
another ice shelf. The outline can be in any projection: it is converted to EPSG:3031 first.

## Result

![Pine Island outline and its bounding box](pine_island_bbox.png)

| Corner | x (m) | y (m) | Latitude | Longitude |
| --- | --- | --- | --- | --- |
| SW | -1,686,067.50 | -362,186.76 | -74.2244 | -102.1236 |
| SE | -1,561,228.85 | -362,186.76 | -75.3269 | -103.0609 |
| NE | -1,561,228.85 | -255,680.06 | -75.5141 | -99.3007 |
| NW | -1,686,067.50 | -255,680.06 | -74.3978 | -98.6228 |

The box is about 124.8 km wide and 106.5 km high. As `--region`, in km: `-1686.068 -362.187 -1561.229
-255.680`. The coordinates are EPSG:3031 (WGS 84 / Antarctic polar stereographic), in meters.

The box is the exact extent of the outline, so it also holds open sea and land between the two parts
of the ice shelf (the white area in the picture). A tighter or a better-fitted box could keep fewer
empty tiles. The pipeline does not need to change for that: only the `--region` values do.

## Data source and license

The outline comes from the SCAR Antarctic Digital Database (ADD), the dataset "High resolution vector
polygons of the Antarctic coastline", published by the British Antarctic Survey for the Scientific
Committee on Antarctic Research (SCAR). Its polygons are marked as land, ice shelf, ice tongue or rumple.

- The file used is version 7.8 (the layer name `add_coastline_high_res_polygon_v7_8`).
- The BAS catalogue page for this dataset is
  <https://data.bas.ac.uk/items/e6cf8946-e493-4c36-b4f5-58f7a2ee2a74/>. It describes edition 7.6, an
  earlier edition than the one used here, so check the edition on the ADD site if it matters.
- License: Creative Commons Attribution 4.0 (CC BY 4.0), copyright SCAR. The data may be shared and
  adapted with credit.
- Citation given by the data provider: Gerrish, L., Fretwell, P., & Cooper, P. (2022). *High resolution
  vector polygons of the Antarctic coastline* (7.6) [Data set]. UK Polar Data Centre, Natural Environment
  Research Council, UK Research & Innovation. <https://doi.org/10.5285/e6cf8946-e493-4c36-b4f5-58f7a2ee2a74>

`pine_island.shp` is only a small piece of this dataset: the two Pine Island polygons.

## Files in this folder

| File | What it is |
| --- | --- |
| [`get_pine_island_box.py`](get_pine_island_box.py) | Script: outline to bounding box (corners, `--region` line, picture). Tested in [`tests/test_get_pine_island_box.py`](../../tests/test_get_pine_island_box.py). |
| [`pine_island.shp`](pine_island.shp) | The outline of the Pine Island Ice Shelf: 2 polygons, with the attribute `surface` (ice shelf). Made in QGIS from the SCAR Antarctic Digital Database coastline (CC BY 4.0, see above). |
| `pine_island.shx`, `pine_island.dbf` | Parts of the shapefile: the index of the shapes and their attribute table. The shapefile does not open without them. |
| `pine_island.prj` | The projection of the outline (Antarctic polar stereographic, EPSG:3031). |
| `pine_island.cpg` | The text encoding of the attribute table. |
| [`pine_island_bbox.png`](pine_island_bbox.png) | The picture the script makes: the outline and its box. |
