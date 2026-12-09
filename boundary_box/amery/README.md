# `boundary_box/amery/`: the bounding box of the Amery Ice Shelf

The pipeline only looks at the tiles inside a rectangle, the **bounding box**, which it takes as the
option `--region X_MIN Y_MIN X_MAX Y_MAX` in km. This folder explains how the box for the Amery Ice
Shelf was obtained: it was drawn by eye in QGIS on a mosaic of the July 2026 frames.

## Why a bounding box

The Amery frames cover far more than the area we want to label: open water, swath edges with no data,
and ice outside the study area. The box keeps only the tiles of the study area, so the pipeline splits
and offers for labeling only those, and people spend less time on tiles that are not needed.

The box is an approximation. It was chosen by eye on the July 2026 frames, and it can be improved.

## The process in three steps

1. **Mosaic of the frames (scripted).** The July 2026 frames are stitched into one GeoTIFF of HHHH
   backscatter (dB) at 200 m pixels with [`scripts/make_mosaic.py`](../../scripts/make_mosaic.py) (see
   [its section](../../scripts/README.md#make_mosaicpy)). Use either the original frames or their black
   top-hat copies (`..._black_tophat.h5`), not both. The current Amery box was drawn on the original
   frames.
2. **Bounding box (done by hand in QGIS).** The mosaic is opened in QGIS and the box is drawn by eye
   with **Clip Raster by Extent** (see [Draw the box in QGIS](#draw-the-box-in-qgis)). The QGIS project
   is not in this repo, so this step is not scripted, but the steps below are enough to repeat it.
3. **Use in the pipeline.** The box is given to the pipeline in km (meters divided by 1,000). It is the
   default `--region` of `scripts/run_pipeline.py`, so `make run-pipeline` already uses it:

   ```bash
   make run-pipeline ARGS="--region 1989.355 644.7 2218.703 771.01 --tile-size 2048 --block-km 163.84"
   ```

   The same `--region` works for `scripts/split_tiles.py` and `scripts/plot_split_steps.py`. Point
   `LABELSTUDIO_IMAGE_SUBDIR` in `.env` at `nisar_data/nisar_gcov_amery`, the folder with the Amery
   frames (see [`scripts/README.md`](../../scripts/README.md)).

## Make the mosaic

The folder holds each original frame next to its black top-hat copy. List them first:

```bash
docker compose run --rm clinic-2026-glaciers \
  python scripts/make_mosaic.py /data/nisar_data/nisar_gcov_amery --month 202607 --list
```

Then build the mosaic from **one** of the two sets:

```bash
# Black top-hat copies only
docker compose run --rm clinic-2026-glaciers sh -c '
  python scripts/make_mosaic.py \
    $(find /data/nisar_data/nisar_gcov_amery -name "*_202607*_black_tophat.h5" | sort) \
    --month 202607 --resolution 200 --out-dir data/mosaic_out --name july_black_tophat_mosaic'

# Original frames only
docker compose run --rm clinic-2026-glaciers sh -c '
  python scripts/make_mosaic.py \
    $(find /data/nisar_data/nisar_gcov_amery -name "*_202607*.h5" ! -name "*_black_tophat*" | sort) \
    --month 202607 --resolution 200 --out-dir data/mosaic_out --name july_mosaic'
```

| Option | Value used | What it does |
| --- | --- | --- |
| `--month` | `202607` | Only frames acquired in July 2026, from the date in the file name. |
| `--resolution` | 200 | Output pixel size in meters (10 m native). |
| `--out-dir` | `data/mosaic_out` | In the repo, ignored by git. It holds the mosaic, a GeoTIFF per frame in `frames/`, and `frames.csv`. |
| `--name` | `july_black_tophat_mosaic` or `july_mosaic` | The mosaic file name, without `.tif`. It is also the layer name in QGIS. |

When it finishes, the script prints where the mosaic is (`Mosaic: ...`) and its bounds. In Docker the
path starts with `/project`, which is the repo folder on your computer, so `/project/data/mosaic_out`
is `data/mosaic_out/` in your clone. On macOS, make the Box frames available offline first (right-click
the folder in Finder): the container cannot read online-only files.

The frames used:

| Frames | Date | Track | Direction |
| --- | --- | --- | --- |
| 142, 143 | 2026-07-23 | 041 | ascending |
| 123, 124, 125 | 2026-07-24 | 062 | descending |

The mosaic is 3960 x 2786 pixels in EPSG:3031, with bounds 1,495,440 to 2,287,440 m in x and 470,960
to 1,028,160 m in y. At 10 m it would be about 4.4 billion pixels, more than the script allows, and
200 m is fine enough to draw a box this size.

## Draw the box in QGIS

1. **Add the mosaic.** With QGIS open, drag and drop the mosaic GeoTIFF (for example
   `data/mosaic_out/july_black_tophat_mosaic.tif`) onto the map. It appears in the **Layers** panel
   under its file name.
2. **Check the contrast.** Double-click the layer (or right-click → **Properties**), then go to
   **Symbology → Min / Max Value Settings**. It should be **Cumulative count cut, 2.0% - 98.0%**, the
   QGIS default. Without a stretch the image looks flat, because the values are in dB.
3. **Draw the box.** Go to **Raster → Extraction → Clip Raster by Extent**. Next to **Clipping extent**,
   click the dropdown menu (it may be next to a pointer icon), then **double-click** **Draw on Canvas**. A single click does nothing, so the drawing
   tool never starts. The dialog may hide or stay open; either way, drag a rectangle over the area you
   want on the map. The field fills in as
   `xmin,xmax,ymin,ymax [EPSG:3031]`: copy it, these are the box coordinates. Click **Run**. A new layer,
   **Clipped (extent)**, is added. It is nearly transparent, so it is hard to see.
4. **Make the box visible.** Go to **Processing → Toolbox** and search for **Extract layer extent**.
   Set the input layer to **Clipped (extent)** and click **Run**. This adds an **Extent** layer: a
   colored rectangle the same size as the box.
5. **Show it as a frame.** Double-click the **Extent** layer in the **Layers** panel → **Symbology**, and
   choose an outline-only style (for example **outline red**, or a **Simple Line**). The result is the
   area you selected, framed over the mosaic.

QGIS gives the extent as `xmin, xmax, ymin, ymax` in meters. Reorder it to `X_MIN Y_MIN X_MAX Y_MAX`
and divide by 1,000 for `--region`. For the Amery box, QGIS gave:

```
1989355.2627,2218702.5413,644699.7782,771010.2498 [EPSG:3031]
```

## Result

![Amery mosaic and its bounding box](amery_bbox.png)
| Corner | x (m) | y (m) | Latitude | Longitude |

| Corner | x (m) | y (m) | Latitude | Longitude |

| --- | --- | --- | --- | --- |
| SW | 1,989,355.26 | 644,699.78 | -70.9242 | 72.0438 |
| SE | 2,218,702.54 | 644,699.78 | -68.9651 | 73.7974 |
| NE | 2,218,702.54 | 771,010.25 | -68.6234 | 70.8374 |
| NW | 1,989,355.26 | 771,010.25 | -70.5452 | 68.8153 |

The box is about 229.3 km wide and 126.3 km high. As `--region`, in km: `1989.355 644.7 2218.703
771.01`. The coordinates are EPSG:3031 (WGS 84 / Antarctic polar stereographic), in meters. The
corner names follow x and y, like the Pine Island table.

The box overlaps frames 142, 143, 123 and 124, so it holds both passes. Frame 125 lies entirely west
of it. For July 2026, with 2048 px tiles and 163.84 km blocks, the pipeline keeps 97 tiles to label
(83 train, 14 test), with 8 dropped at the block edges. An earlier, larger box was
`1681.978 609.405 2246.848 840.133` (km).

## Good to know

- **Black top-hat or original.** The black top-hat copies make narrow dark features such as crevasses
  stand out, which helps to see where the crevassed ice is. At 200 m most single crevasses are averaged
  away, so for a closer look build the mosaic at a finer `--resolution` (50 m is about 176 million
  pixels). The enhanced values are not calibrated backscatter: use them only to look.
- **The frames look tilted in the mosaic.** Each frame is an upright rectangle in EPSG:3031, but the
  strip the satellite imaged is slanted inside it, with empty corners. A rectangle always holds some of
  those corners.
- **There is a seam between the two passes.** The ascending (07-23) and descending (07-24) frames see
  the slopes from opposite sides a day apart, so their brightness differs. Features continue across the
  seam, so it is not a georeferencing error.
- **Watch the order of the numbers.** QGIS gives `xmin, xmax, ymin, ymax` in meters. The pipeline wants
  `X_MIN Y_MIN X_MAX Y_MAX` in km. The map scale is not part of the box.
- **The tile server can also take the box.** `TILESERVER_BBOX` in `.env` (in meters) restricts the tasks
  Label Studio offers to tiles that overlap the box, without an assignment. The pipeline keeps only
  tiles completely inside. See `labelstudio/README.md`.

## Data source

The box was drawn on the NISAR L2 GCOV frames of the Amery Ice Shelf in
`DATA_DIR/nisar_data/nisar_gcov_amery`, July 2026, frequency A, HHHH. The black top-hat copies are made
from them with [`scripts/enhance.py`](../../scripts/enhance.py). See
[`DataPolicy.md`](../../DataPolicy.md) for how the data may be used.

## Files in this folder

| File | What it is |
| --- | --- |
| `README.md` | This page. The mosaic and the QGIS project are not stored here: the mosaic can be remade with the commands above. |
| `amery_bbox.png` | A QGIS screenshot of the mosaic with the bounding box drawn on it. |
