# Scripts

| Script | What it does | Quick start (Docker) |
| --- | --- | --- |
| [`run_black_tophat.py`](#run_black_tophatpy) | Applies black top-hat enhancement to selected NISAR tiles for visual comparison | `docker compose run --rm clinic-2026-glaciers python scripts/run_black_tophat.py` |
| [`enhance.py`](#enhancepy) | Applies black top-hat, unsharp masking, high-pass or CLAHE enhancement to an entire NISAR frame | See instructions below |
| [`split_tiles.py`](#split_tilespy) | Splits tiles into train and test with a checkerboard | `make split-tiles` |
| [`plot_split_steps.py`](#plot_split_stepspy) | Draws the split in four pictures: study area, blocks, sample tiles, tiles after the split | `make plot-split-steps ARGS="--tile-size 1024 --block-km 40.96"` |
| [`run_pipeline.py`](#run_pipelinepy) | Prepares the tiles for labeling in order: box, split, tiles to label, assignment | `make run-pipeline` |
| [`plot_ice_movement.py`](#plot_ice_movementpy) | Plots all the dates of one stack to see how the ice moves | `make plot-ice-movement ARGS="--stack-id 077_A_140"` |
| [`make_mosaic.py`](#make_mosaicpy) | Stitches one month's frames into a GeoTIFF mosaic to check coverage in QGIS | `docker compose run --rm clinic-2026-glaciers python scripts/make_mosaic.py --help` |
| [`run_black_tophat.py`](#tile-level-enhancement) | Applies black top-hat enhancement to individual tiles | `docker compose run --rm clinic-2026-glaciers python scripts/run_black_tophat.py` |
| [`run_unsharp_mask.py`](#tile-level-enhancement) | Applies unsharp masking to individual tiles | `docker compose run --rm clinic-2026-glaciers python scripts/run_unsharp_mask.py` |
| [`enhance.py`](#full-frame-enhancement-enhancepy) | Enhances an entire NISAR HDF5 frame | See instructions below |

## Figures of the final presentation

| Slide | Figure | How to make it |
| --- | --- | --- |
| Building a fair test set | Two radar images with their tiles kept for training, test or left out (Amery Ice Shelf, July 2026) | `make plot-split-steps ARGS="--region 1989.355 644.7 2218.703 771.01 --tile-size 2048 --block-km 163.84 --gap-km 0 --date-prefix 202607 --stack-ids 062_D_123 041_A_143 --n-stacks 2 --max-dates 1"`. The figure is `4_sample_split.png` in `DATA_DIR/split_steps`. |
| Enhancing crevasse visibility | Original and enhanced image (black top-hat) | `enhance.py --method black-tophat` (see [its section](#enhancepy)). |
| Our data, Defining the study area | The Amery radar image with the red study-area box | Not scripted yet: it will come with the `bounding_boxes/` folder. |

## Setup

You can run the scripts with **Docker + Make** or with **`uv`**.

| | Docker | `uv` |
| --- | --- | --- |
| Run a script | `make split-tiles` | `make split-tiles-local` |
| Add options | `make split-tiles ARGS="--plot"` | `make split-tiles-local ARGS="--plot"` |
| See all options | `docker compose run --rm clinic-2026-glaciers python scripts/<script>.py --help` | `uv run python scripts/<script>.py --help` |

(Same pattern for `split-tiles-custom`, `split-tiles-pine-island` and `plot-split-steps`, each with a `-local` version.)

Amery or Pine Island: the frames of each region are in their own folder inside `DATA_DIR`:

| Region | Frames folder | `--region` (km) |
| --- | --- | --- |
| Amery Ice Shelf | `nisar_data/nisar_gcov_amery` | `1989.355 644.7 2218.703 771.01` |
| Pine Island | `nisar_data/nisar_gcov_pig` | `-1686.068 -362.187 -1561.229 -255.680` |

The scripts read the folder in `LABELSTUDIO_IMAGE_SUBDIR` (in `.env`), so set it to the region you want
(for example `LABELSTUDIO_IMAGE_SUBDIR=nisar_data/nisar_gcov_pig`). Or pass the folder for one run with
`--image-dir`: with `uv` it is `$DATA_DIR/nisar_data/nisar_gcov_pig`, and in Docker the data is mounted at `/data`,
so it is `/data/nisar_data/nisar_gcov_pig`. The region and the folder must match, or no tile falls inside the box.

Before you start:

- Docker: Docker must be running, and `.env` must have `DATA_DIR` (see the main README).
- `uv`: run `uv sync` once.

Docker and Box on macOS: the container cannot read or overwrite Box files that are
online-only (error `Resource deadlock avoided`). Make the frames available offline, and send
the output to a local folder outside Box. `data/` in the repo is mounted in the container and
ignored by git:

```bash
make split-tiles ARGS="--output /project/data/test_out/split.csv"
```

---

## `run_black_tophat.py`

### What it does

Applies morphological black top-hat enhancement to selected NISAR tiles
to improve the visibility of narrow, dark features such as glacier
crevasses.

The black top-hat response is calculated as the difference between the
morphologically closed image and the original image. This response is
subtracted from the original image to enhance dark features relative
to their surroundings.

This script is intended for visual inspection and comparison.
To generate enhanced HDF5 frames for the labeling pipeline, use
[`enhance.py`](#enhancepy) instead.

### Configuration

Before running the script, adjust the following variables in
`scripts/run_black_tophat.py` as needed:

| Variable | Default | What it does |
| --- | --- | --- |
| `DATA_DIR` | `DATA_ROOT/nisar_data/nisar_gcov_pig` | Folder containing the input NISAR frames. |
| `FRAME_NAME` | A selected Pine Island NISAR frame | Name of the input HDF5 file. |
| `TILES` | `[(4, 2), (5, 3)]` | Tiles to process, specified as `(row, col)` pairs. |
| `RADIUS` | 4 | Radius of the morphological structuring element in pixels. |
| `OUTPUT_DIR` | `DATA_ROOT/black_tophat_augmentation` | Folder where the results are saved. |

`DATA_ROOT` is read from the `DATA_DIR` environment variable and
defaults to `/data` if the variable is not set.

### Run it

Run from the repository root.

With Docker:

```bash
docker compose run --rm clinic-2026-glaciers \
    python scripts/run_black_tophat.py
```

With `uv`:

```bash
uv run python scripts/run_black_tophat.py
```

For local execution, make sure the `DATA_DIR` environment variable
points to your local data folder.

### Output

Results are saved in `DATA_ROOT/black_tophat_augmentation/`, with a
separate folder for each processed tile.

For example:

```text
black_tophat_augmentation/
    tile_4_2/
        original.png
        black_tophat_enhanced.png
        black_tophat_response.png
        comparison.png
    tile_5_3/
        ...
```

| File | What it shows |
| --- | --- |
| `original.png` | Original NISAR tile in dB. |
| `black_tophat_enhanced.png` | Tile with enhanced dark features. |
| `black_tophat_response.png` | Dark features identified by the morphological filter. |
| `comparison.png` | Original and enhanced tiles side by side. |

The original and enhanced images use the same display contrast range
to allow consistent visual comparisons.

### Good to know

- A larger radius changes the scale of the features being enhanced.
- Invalid pixels are temporarily filled during filtering and restored
  afterward.
- Tiles with no valid pixels are skipped.
- Black top-hat may also enhance dark features unrelated to crevasses.
- This script generates PNG images, not enhanced HDF5 frames.

---

## `enhance.py`

### What it does

Applies image enhancement to an entire NISAR GCOV HDF5 frame.
Unlike the tile-level scripts, this script generates a new HDF5 file
that can be used directly in the data preparation and labeling pipeline.

Four enhancement methods are supported:

| Method | Effect |
| --- | --- |
| Black top-hat | Enhances narrow, dark features such as crevasses. |
| Unsharp masking | Sharpens local features and edges. |
| High-pass | Removes the smooth background (Gaussian sigma 50 px) and keeps local detail. |
| CLAHE | Local contrast equalization (256 px windows, clip limit 0.01). |

The frame is processed in chunks with overlapping boundaries to
reduce memory usage and maintain consistent filtering across chunk
boundaries.

The output preserves the original image dimensions, spatial coordinates,
projection, and invalid pixel locations. The original HDF5 file is
not modified.

### Run it

Run from the repository root after completing the setup above.

With `uv`:

```bash
# Black top-hat
uv run python scripts/enhance.py \
    /path/to/frame.h5 \
    /path/to/frame_black_tophat.h5 \
    --method black-tophat

# Unsharp masking
uv run python scripts/enhance.py \
    /path/to/frame.h5 \
    /path/to/frame_unsharp_mask.h5 \
    --method unsharp
```

With Docker (`/data` corresponds to `DATA_DIR` in `.env`):

```bash
# Black top-hat
docker compose run --rm clinic-2026-glaciers \
    python scripts/enhance.py \
    /data/frame.h5 \
    /data/frame_black_tophat.h5 \
    --method black-tophat

# Unsharp masking
docker compose run --rm clinic-2026-glaciers \
    python scripts/enhance.py \
    /data/frame.h5 \
    /data/frame_unsharp_mask.h5 \
    --method unsharp
```

Replace the example paths with the actual paths to the NISAR frames.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `input` | required | Path to the original NISAR HDF5 file. |
| `output` | required | Path to the new enhanced HDF5 file. |
| `--method` | `black-tophat` | Enhancement method: `black-tophat`, `unsharp`, `high-pass` or `clahe`. |
| `--chunk-size` | 2048 | Pixels per chunk side. Must be a positive multiple of 512. |

Run the script with `--help` for the available options:

```bash
uv run python scripts/enhance.py --help
```

### Output filenames

For compatibility with the labeling pipeline, save enhanced frames
alongside the original frames using the following naming convention:

| Method | Filename |
| --- | --- |
| Original | `<name>.h5` |
| Black top-hat | `<name>_black_tophat.h5` |
| Unsharp masking | `<name>_unsharp_mask.h5` |
| High-pass | `<name>_high_pass.h5` |
| CLAHE | `<name>_clahe.h5` |

Note that the command-line method is `black-tophat`, but the output
filename must end in `_black_tophat.h5`.

Similarly, `unsharp` corresponds to the suffix `_unsharp_mask.h5`
and `high-pass` to `_high_pass.h5`.

All four methods give the same result for any `--chunk-size`.

### Use enhanced frames in the labeling pipeline

After generating enhanced copies of the required frames, run:

```bash
# Black top-hat
make run-pipeline-local ARGS="--augmentation black_tophat"

# Unsharp masking
make run-pipeline-local ARGS="--augmentation unsharp_mask"
```

With Docker:

```bash
make run-pipeline ARGS="--augmentation black_tophat"
```

The spatial train-test split is calculated using the original frames
and remains unchanged across enhancement methods. The tile assignments
reference the enhanced frames instead.

See the [augmentation instructions](#augmentation) for more details.

### Supporting code

The enhancement scripts use the following modules in
`src/utils/inference_strategies/`:

| File | What it does |
| --- | --- |
| `black_tophat.py` | Implements morphological black top-hat enhancement. |
| `unsharp_mask.py` | Implements unsharp masking. |
| `nisar_preprocessing.py` | Loads NISAR tiles and handles backscatter conversion and invalid pixels. |
| `full_frame_enhancement.py` | Applies enhancement to full HDF5 frames using chunked processing. |

### Good to know

- Only the frequency A HHHH backscatter layer is enhanced.
- Full-frame enhancement may take several minutes and requires
  additional disk space.
- Make sure Box files are available offline before processing.
- Use the exact output filename suffixes expected by the labeling
  pipeline.
- Enhanced backscatter values should not be treated as original
  calibrated radar measurements.
- Enhancement improves feature visibility but does not automatically
  identify or segment crevasses.

---
## Tile-level enhancement

### What it does

Applies black top-hat enhancement or unsharp masking to individual
NISAR tiles for visual inspection and comparison.

| Method | Effect |
| --- | --- |
| Black top-hat | Enhances thin, dark features such as crevasses. |
| Unsharp masking | Sharpens local features and edges. |

### Run it

Run from the repository root after completing the setup above.

With Docker:

```bash
docker compose run --rm clinic-2026-glaciers \
  python scripts/run_black_tophat.py

docker compose run --rm clinic-2026-glaciers \
  python scripts/run_unsharp_mask.py
```

With `uv`:

```bash
uv run python scripts/run_black_tophat.py

uv run python scripts/run_unsharp_mask.py
```

These scripts generate tile-level PNG outputs for visual comparison.
To generate enhanced HDF5 frames for the labeling pipeline, use
the full-frame enhancement script below.

---

## Full-frame enhancement (`enhance.py`)

### What it does

Applies black top-hat enhancement or unsharp masking to an entire
NISAR GCOV frequency A HHHH frame.

The frame is processed in chunks with overlapping boundaries to
reduce memory usage while maintaining consistent filtering across
chunk boundaries.

The output preserves the original image dimensions, spatial
coordinates, projection, and invalid pixel locations. The original
HDF5 file is not modified.

### Run it

With `uv`:

```bash
# Black top-hat
uv run python scripts/enhance.py \
  /path/to/frame.h5 \
  /path/to/frame_black_tophat.h5 \
  --method black-tophat

# Unsharp masking
uv run python scripts/enhance.py \
  /path/to/frame.h5 \
  /path/to/frame_unsharp_mask.h5 \
  --method unsharp
```

With Docker (`/data` corresponds to `DATA_DIR` in `.env`):

```bash
# Black top-hat
docker compose run --rm clinic-2026-glaciers \
  python scripts/enhance.py \
  /data/frame.h5 /data/frame_black_tophat.h5 \
  --method black-tophat

# Unsharp masking
docker compose run --rm clinic-2026-glaciers \
  python scripts/enhance.py \
  /data/frame.h5 /data/frame_unsharp_mask.h5 \
  --method unsharp
```

Replace the example paths with the actual frame paths.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--method` | `black-tophat` | Enhancement method: `black-tophat` or `unsharp`. |
| `--chunk-size` | 2048 | Pixels per chunk side. Must be a positive multiple of 512. |

### Output filenames

For compatibility with the tile assignment and labeling pipeline,
save the enhanced frames alongside the original frames using
the following naming convention:

| Method | Filename |
| --- | --- |
| Original | `<name>.h5` |
| Black top-hat | `<name>_black_tophat.h5` |
| Unsharp masking | `<name>_unsharp_mask.h5` |

Note that the command-line method is `unsharp`, but the output
filename must end in `_unsharp_mask.h5`.

### Use enhanced frames in the labeling pipeline

After generating the enhanced copies of the required frames, run:

```bash
make pipeline-local ARGS="--augmentation black_tophat"

# Or use unsharp masking
make pipeline-local ARGS="--augmentation unsharp_mask"
```

For Docker, use `make pipeline` with the same arguments.

The spatial split remains unchanged. See the
[augmentation instructions](#augmentation) for more details.

### Good to know

- Only the frequency A HHHH backscatter layer is enhanced.
- Full-frame enhancement may take several minutes and requires
  additional disk space.
- Make sure Box files are available offline before processing.
- Use the exact output filename suffixes expected by the labeling
  pipeline.

---

## `split_tiles.py`

### What it does

Splits the NISAR tiles into **train** and **test** with a checkerboard of square blocks. The
test score then reflects new places, not near-copies of the training data. This is spatial
block cross-validation (Kattenborn et al. 2022; Stock 2025). Code: `src/utils/tile_split.py`.

**Why split by position?** Our frames overlap a lot (they all cover the same ice). Splitting
by frame or by tile number would still put the same ground in both train and test.

### How it works

1. **Find tiles.** Takes the tiles with data in every frame (the same ones Label Studio
   offers) and the map position of each tile center in metres. Positions come from
   `xCoordinates` and `yCoordinates` in each `.h5` frame (EPSG:3031). The script stops if a
   frame uses another projection or pixel size.
2. **Bounding box (optional).** With `--region`, only the tiles that lie completely inside the
   box are kept (the area of analysis). Tiles that only partly overlap it are dropped.
3. **Make blocks.** Covers the tiles that are left with square blocks (`--block-km` per side),
   starting at their lower left corner. Neighbors have opposite colors, like a checkerboard:
   one color is train, the other test (`--swap` exchanges them).
4. **Assign tiles.** A tile goes to the block that holds its center, whatever frame it comes
   from. Overlapping frames of the same place land on the same side.
5. **Drop border tiles.** Tiles whose center is closer to a block edge than half a tile (plus
   half of `--gap-km`) are labeled `gap`. No train tile then touches a test tile.
6. **Check.** Stops with an error if any train tile is closer than one tile width (plus the
   gap) to a test tile.

### Run it

```bash
# Default: 1024 px tiles (10 km) with 30, 60, 120 km blocks,
# and 4096 px tiles (41 km) with 100, 150, 200 km blocks, with maps
make split-tiles

# Your own options
make split-tiles-custom ARGS="--block-km 60 --swap --gap-km 5 --plot"

# Pine Island comparison: original box, 1024 and 2048 px tiles, 4 block sizes, gap 0 km
make split-tiles-pine-island
```

Same with `uv`: add `-local` to the target (`make split-tiles-local`), or
`uv run python scripts/split_tiles.py --block-km 60 --swap --gap-km 5 --plot`.

With a bounding box, one run compares several tile sizes and block sizes and writes a
summary table:

```bash
uv run python scripts/split_tiles.py \
  --region -1686.068 -362.187 -1561.229 -255.680 \
  --tile-size 1024 2048 --block-km 30.72 40.96 53.33 61.44 --gap-km 0 --plot \
  --output "$DATA_DIR/splits/block_size_comparison/tile_split.csv"
```

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--block-km` | required | Block sizes in km. Several sizes make one CSV (and map) each. |
| `--tile-size` | 4096 | Tile size in pixels (a multiple of 512). 1024 px is about 10 km. Several sizes run one after the other. |
| `--region` | off | Bounding box `X_MIN Y_MIN X_MAX Y_MAX` in **km** (map x and y, EPSG:3031: not metres, not latitude and longitude). Only tiles completely inside are used. |
| `--gap-km` | 0 | Extra distance kept free between train and test tiles. |
| `--swap` | off | Swap train and test colors. |
| `--plot` | off | Also save a map (PNG) next to each CSV. |
| `--date-prefix` | all frames | Only use frames whose start date begins with this, e.g. `202607` for July 2026 or `20260723` for one day. |
| `--include-online-only` | off | Also read frames that Box keeps online-only (skipped and listed by default, because each one has to be downloaded). |
| `--image-dir` | `DATA_DIR/$LABELSTUDIO_IMAGE_SUBDIR` | Folder with the `.h5` frames (subfolders are searched too). |
| `--cache-dir` | `DATA_DIR/tile_cache` | Tile server cache. Shared with `split_tiles.py`. |
| `--output` | `DATA_DIR/splits/tile_split.csv` | The settings of the run are added to the name, e.g. `tile_split_1024px_blocks_60km_gap_5km_swap.csv` (see Output). |

### Output

**CSV:** one per block size, one row per tile. The name holds the settings of the run, so runs
with other settings (another gap, `--swap`, another box) write other files and never overwrite
each other: `tile_split[_region_<code>]_<tile>px_blocks_<block>km_gap_<gap>km[_swap][_date_<prefix>].csv`.
The code after `_region_` comes from the box coordinates (the exact values are in the `.json`).
Running the same settings again overwrites the same files with the same result.

**Settings (`.json`):** saved next to each CSV with the same name. It has the tile size, block
size, gap, swap, box, image folder, when it ran, the number of tiles and the name of the map.
Use it to know how a CSV was made.

| Column | Meaning |
| --- | --- |
| `frame`, `row`, `col` | The tile. `row` and `col` match `split_tiles.py` and Label Studio. |
| `x_m`, `y_m` | Tile center on the map. |
| `split` | `train`, `test` or `gap`. **Ignore `gap` rows when training.** |
| `block_x`, `block_y` | The tile's block. |
| `block_color` | Whether that block is train or test. |

**Map** (`--plot`): same name as the CSV, ending in `.png`, so a CSV and its map always match.
If you run again without `--plot`, an old map with the same name is removed, so a map never
shows something different from its CSV.

**Summary:** `<output name>[_region_<code>]_<tile sizes>px_blocks_<block sizes>km_gap_<gap>km[_swap][_date_<prefix>]_summary.csv`,
one row per tile size and block size: `tiles_found`, `outside_region`, `in_region`, `train`, `test`, `dropped` and
`dropped_pct` (the share of the tiles inside the box). Combinations where the block is too
small for the tile are skipped with a message.

**Map contents:** one PNG per block size, three panels side by side. Legends are below the
plots. With `--region`, the blocks are cut at the box.

| Panel | Shows |
| --- | --- |
| A. Blocks over the area | Blocks colored train (violet) or test (green), with the area covered by tiles outlined and shaded. |
| B. Where the tiles land | Same blocks, lightly tinted, with every tile as a plain outline. |
| C. Tiles colored by split | Only block borders drawn. Tiles colored by split (dropped tiles in light gray). |

Tiles from different frames overlap, so squares in B and C are semi-transparent.

### Choosing the block size

- **Try several sizes and compare model scores.** If small blocks score much higher than
  large ones, they probably still leak. Stock (2025) found block size to be the most
  important choice; block shape and assignment matter little.
- **Blocks must be bigger than a tile plus the gap**, or the script stops. Small blocks lose
  more tiles to the gap:
  - 10 km tiles, 30 km blocks: only the central 20 x 20 km of each block is kept.
  - 41 km tiles (`--tile-size 4096`): blocks must be larger than 82 km. Use 100, 150 or
    200 km. 100 km blocks keep only about a third of the tiles.
- **Sizes in the papers (e.g. 30 to 200 km) fit their data, not ours.** Pick sizes for our
  data, ideally from how quickly similarity between tiles falls with distance.

### Good to know

- The first run reads every frame once and is slow. Later runs use the cache.
- Online-only Box frames are skipped (and listed), so a run never waits for a download. To
  include them, make them available offline in Finder, or use `--include-online-only`.
  Skipped frames mean fewer tiles, so check that the map still covers the whole area.
  Detecting online-only files works on macOS only.
- The grid starts at the lower left corner of the tiles that are left (inside the box, if
  `--region` is given). A box that is a whole number of blocks wastes fewer tiles.
- Counts include every date of every place, so the same ground is counted several times.
- Many kept tiles at the edge of a radar frame are mostly black (the tile server keeps a tile
  with at least 5% valid pixels). There is no filter for this yet.
- All tiles come from one area, so the test score measures performance in this area, not on
  other glaciers. Data from other places is needed to test that.
- There is no validation set yet, only train and test.

## `plot_split_steps.py`

### What it does

Shows how the split looks on the data, in four pictures. It runs the same steps as
`split_tiles.py` (same options), for **one tile size and one block size** per run. Tiles are
never cropped: a tile is kept whole or dropped. Code: `scripts/plot_split_steps.py`, with
helpers in `src/utils/plot_split.py`.

| Picture | Shows |
| --- | --- |
| `1_study_area.png` | The border of the study area (all frames) and the bounding box, if `--region` is given. |
| `2_blocks.png` | The area left after the box, with the checkerboard of train and test blocks. |
| `3_sample_tiles.png` | The tiles of a few sample stacks as outlines over the blocks. |
| `4_sample_split.png` | The same tiles with their radar image: violet edge = train, green = test, faded gray = dropped. One panel per stack and date. With one date per stack, the panels are side by side. |

A stack id is the track, the direction and the frame (for example `077_A_140`): the same
place on different dates.

### Run it

For the Amery Ice Shelf (the figure of the final presentation):

```bash
make plot-split-steps ARGS="--region 1989.355 644.7 2218.703 771.01 --tile-size 2048 --block-km 163.84 --gap-km 0 --date-prefix 202607 --stack-ids 062_D_123 041_A_143 --n-stacks 2 --max-dates 1"
```

For Pine Island:

```bash
make plot-split-steps ARGS="--region -1686.068 -362.187 -1561.229 -255.680 --tile-size 1024 --block-km 40.96 --gap-km 0 --stack-ids 077_A_140 019_A_141 091_A_140"
```

Same with `uv`: `make plot-split-steps-local ARGS="..."`. For several tile and block sizes,
run it in a loop (each run reads the images again, so it takes a few minutes):

```bash
for size in 1024 2048; do
  for block in 30.72 40.96 53.33 61.44; do
    uv run python scripts/plot_split_steps.py \
      --region -1686.068 -362.187 -1561.229 -255.680 \
      --tile-size $size --block-km $block --gap-km 0 \
      --output-dir "$DATA_DIR/split_steps/block_size_comparison/${size}px/blocks_${block}km"
  done
done
```

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--block-km` | required | Block size in km (one value). |
| `--tile-size` | 4096 | Tile size in pixels (one value). |
| `--region` | off | Bounding box in km, like in `split_tiles.py`. |
| `--gap-km` | 0 | Extra distance kept free between train and test tiles. |
| `--swap` | off | Swap train and test colors. |
| `--date-prefix` | all frames | Only use frames whose start date begins with this, e.g. `202607` for July 2026. Same as in `split_tiles.py`. |
| `--stack-ids` | the stacks with most frames | Sample stacks to draw in pictures 3 and 4. They need tiles inside the box. |
| `--n-stacks` | 2 | How many sample stacks when `--stack-ids` is not given. |
| `--max-dates` | 3 | Most dates drawn per stack. |
| `--image-dir`, `--cache-dir` | as in `split_tiles.py` | Frames and tile server cache. |
| `--output-dir` | `DATA_DIR/split_steps` | Folder for the four pictures and a `settings.json` with the options of the run. A new run overwrites them, so use another folder for another set of options. |

### Good to know

- Pictures 3 and 4 read the images of the sample stacks, so a run takes a few minutes.
- In a small box, a stack that covers one corner falls in one block, so it can be all train
  or all test.
- Each radar image covers only part of the box, so a sample stack may show only a slice of it.
  Pick `--stack-ids` whose frames cover most of the box (the default picks the stacks with the
  most frames, not the most tiles in the box).

## `plot_ice_movement.py`

### What it does

Plots all the frames of one **stack** (the same place on different dates, 12 days apart) to see
how the ice moves. A stack id is the track, the direction and the frame, for example `077_A_140`.
You can also give the name of any frame of the stack.

For every date the script cuts the frame into tiles (4096 px, about 41 km, by default), draws the
tiles at their position on the map, and shows one panel per date with the same map limits. A last
panel zooms in on the most textured spot covered by the first and the last date and overlays
them: **red is the first date, cyan is the last date**. Where the ice did not move the overlay
looks gray. Where it moved, red and cyan fringes appear. The code is in `src/utils/stack_plot.py`.

### Run it

```bash
make plot-ice-movement ARGS="--stack-id 077_A_140"           # Docker
make plot-ice-movement-local ARGS="--stack-id 077_A_140"     # uv

uv run python scripts/plot_ice_movement.py --stack-id 077_A_140 --zoom-km 20
```

| Option | Default | What it does |
| --- | --- | --- |
| `--stack-id` | required | Stack id like `077_A_140`, or the name of a frame of the stack. |
| `--tile-size` | 4096 | Tile size in pixels (a multiple of 512). |
| `--zoom-km` | 30 | Side of the zoomed overlay in km. |
| `--include-online-only` | off | Also read frames that Box keeps online-only (slow). By default they are skipped and listed. |
| `--image-dir` | `DATA_DIR/$LABELSTUDIO_IMAGE_SUBDIR` | Folder with the `.h5` frames. |
| `--cache-dir` | `DATA_DIR/tile_cache` | Shared with the other scripts. |
| `--output-dir` | `DATA_DIR/stack_plots` | Where the PNG is written. |

Output: one PNG per stack id, `stack_<stack id>_<tile size>px.png`.

### Good to know

- Only the dates that are downloaded are used. Online-only frames are skipped and listed, so a
  stack may have fewer dates than it has frames. With one date there is nothing to compare.
- The zoom goes to the most textured spot, which can be sea ice or icebergs at the ice front.
  They move with the ocean and the wind, so their movement is not the speed of the glacier.
- The picture only shows the movement. It does not measure it.

## Assigning the split tiles to labelers

The tiles to label come from a split CSV (`split_tiles.py`) and are given to people with
`labelstudio/assign_tiles.py` (Jeanne's script, PR #26). Steps for the team, in order:

1. **Split** (once): `split_tiles.py --date-prefix 202607 --tile-size 2048 --block-km 163.84 ...` (see above).
2. **Assign** (once, one person): `python3 labelstudio/assign_tiles.py --split-csv <split csv> --tile-size 2048
   --image-dir <frames folder> --people ... --seed ... --tiers ... --out <path>.json`. Gap tiles are left out.
   `--image-dir` is the folder the tile server reads, so file paths match Label Studio, also in subfolders.
   It writes the JSON, a CSV with the two reviewers per tile, and `*_by_person.csv` with each person's order.
3. **Share the JSON.** Each person sets `LABELSTUDIO_ASSIGNEE`, `LABELSTUDIO_ASSIGNMENTS` (the **JSON**, not the
   CSV), `LABELSTUDIO_MAX_TIER` and `TILESERVER_TILE_SIZE=2048` in `.env`, then runs `make labelstudio`.
4. **Label** with "Label All Tasks": tiles come in the assigned order, and titles end with `[small #n]`.

Full instructions for labelers: `labelstudio/ASSIGNMENTS.md`.

```

## `make_mosaic.py`

### What it does

Stitches the frames from one month into one reduced-resolution GeoTIFF of HHHH backscatter (dB),
to open in QGIS and check coverage or choose a bounding box. Each frame is averaged down to
`--resolution` metres. NaN, non-positive and flagged pixels (`inputDataExceptionMask`) are left
out, as in the tile server. Code: `scripts/make_mosaic.py`.

### Run it

List the frames it would use (nothing is built):

```bash
docker compose run --rm clinic-2026-glaciers \
  python scripts/make_mosaic.py /data/nisar_data/nisar_gcov_amery --month 202607 --list
```

Build the mosaic:

```bash
docker compose run --rm clinic-2026-glaciers \
  python scripts/make_mosaic.py /data/nisar_data/nisar_gcov_amery --month 202607 \
  --resolution 200 --out-dir data/mosaic_out --name july_mosaic
```

| | Where | What |
| --- | --- | --- |
| Input | `/data/...` | `/data` is `DATA_DIR` from `.env`. Point it at the folder with the frames. Subfolders are searched. |
| Output | `data/mosaic_out/` in the repository (ignored by git) | `july_mosaic.tif`, the per-frame GeoTIFFs in `frames/`, and `frames.csv` (each frame's file, date, CRS and bounds). |

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--month` | all frames | Only frames acquired in this month, `YYYYMM`, from the date in the file name. |
| `--list` | off | Only list the matching frames and exit. |
| `--resolution` | 200 | Output pixel size in metres. Larger values give smaller, faster files. |
| `--method` | `first` | Which frame wins where frames overlap: `first`, `last`, `min` or `max`. |
| `--crs` | most common | Output projection, for example `EPSG:3031`. Other frames are reprojected to it. |
| `--polarization`, `--frequency` | `HHHH`, `frequencyA` | The layer to read. |
| `--linear` | off | Keep linear power instead of dB. |
| `--out-dir`, `--name` | `mosaic_out`, `mosaic` | Output folder and mosaic file name (without `.tif`). |

Run the script with `--help` for the full list.

### Good to know

- Augmented copies in the same folder (for example `..._black_tophat.h5`) are included if their
  names match the month. Move them out first, or point the command at a folder with only the
  original frames. Check with `--list` before building.
- At the end the script prints the mosaic's bounds in its own projection and in longitude and
  latitude, a starting point for a bounding box.
- On macOS, the container cannot read Box files that are online-only. Make the frames available
  offline first.

## `run_pipeline.py`

### What it does

Prepares the tiles for labeling in one command, in this order. Each step uses a script that
already exists, so nothing is done twice and no logic is copied.

| Step | What happens | Script |
| --- | --- | --- |
| 1. `box` | The bounding box (the area of analysis) is checked and saved. | |
| 2. `split` | Train and test split of the tiles inside the box, for the chosen dates. | `split_tiles.py` |
| 3. `tiles` | The tiles to label: the train and test tiles of the split CSV (the dropped `gap` tiles are left out). | |
| 4. `assign` | Each tile goes to 2 people, with batches and a random order. Makes the JSON, a CSV and a CSV by person. | `labelstudio/assign_tiles.py` |

**Label Studio is not a step.** Each person loads their own tiles by hand (see below), because it
needs Docker, a personal name and changes their own project.

Everything one run makes goes in one folder of the repo, `data/pipeline/<run name>`, with a
`pipeline_settings.json` that says how it was made. The folder is the same with Docker and with `uv` (in
Docker the repo is `/project`), and git ignores it, so the files are not committed. The frames are still read
from `DATA_DIR`.

The run name is `run_` and a short code made from the settings (dates, box, tile size, block size, gap, swap,
people, seed, batches), for example `run_a3f9c2`. The same settings give the same folder, and other settings
give another one, so runs never overwrite each other. To choose the name yourself, use `--name amery_july`.
If a folder already holds a run with other settings, the pipeline stops and says which settings differ.

### Before you run it: set the frames folder in `.env`

Set `LABELSTUDIO_IMAGE_SUBDIR` in your `.env` **before** you run the pipeline, not after. It is the folder
of the frames inside `DATA_DIR`, and the pipeline reads it when it starts:

```
LABELSTUDIO_IMAGE_SUBDIR=nisar_data/nisar_gcov_amery
```

The pipeline and Label Studio (`make labelstudio`) **must use the same image folder**. The assignment
stores each frame as a path below that folder, so with another folder Label Studio finds no tile that matches
the assignment. If you start from `.env.example`, the line is commented out and empty: uncomment it and
fill it in first. The run prints the folder it uses (`Image folder`) and saves it in `pipeline_settings.json`.

### How to run it

```bash
# All the steps with the defaults (July 2026, 2048 px tiles, 163.84 km blocks, seed 42)
make run-pipeline-local

# Only see how many tiles a box leaves (steps 1 to 3)
make run-pipeline-local ARGS="--region 1700 620 2200 800 --until tiles"

# Your own box and block size
make run-pipeline-local ARGS="--region 1700 620 2200 800 --block-km 122.88"
```

`make run-pipeline` is the same with Docker. When it finishes it prints the lines each person adds to `.env`.

### Augmentation

The pipeline supports the use of enhanced NISAR frames for manual
labeling while maintaining the same spatial train-test split.

#### Step 1: Generate enhanced frames

Enhanced frames are generated outside the pipeline using
[`enhance.py`](#enhancepy).

For example, to apply black top-hat enhancement:

```bash
uv run python scripts/enhance.py \
    /path/to/frame.h5 \
    /path/to/frame_black_tophat.h5 \
    --method black-tophat
```

Generate enhanced copies of all frames required for the pipeline.

Save the enhanced frames **in the same folder as the original frames**,
using the following naming convention:

```text
nisar_gcov_amery/
    <frame_name>.h5
    <frame_name>_black_tophat.h5
    <frame_name>_unsharp_mask.h5
```

#### Step 2: Run the pipeline with augmentation

With `uv`:

```bash
# Original frames (no augmentation)
make run-pipeline-local

# Black top-hat
make run-pipeline-local ARGS="--augmentation black_tophat"

# Unsharp masking
make run-pipeline-local ARGS="--augmentation unsharp_mask"
```

With Docker:

```bash
make run-pipeline ARGS="--augmentation black_tophat"
```

Other pipeline options can be specified in the same command:

```bash
make run-pipeline-local ARGS="--augmentation black_tophat --tile-size 2048 --block-km 163.84"
```

#### Step 3: Load enhanced tiles in Label Studio

Follow the instructions printed by the pipeline to update your `.env`
file. Use the assignment JSON generated for the selected enhancement
method.

The `LABELSTUDIO_IMAGE_SUBDIR` remains the same as for the original
frames. Only the assignment JSON changes.

Start Label Studio:

```bash
make labelstudio
```

#### Supported augmentation options

| `--augmentation` | Expected filename suffix |
| --- | --- |
| `none` | `.h5` (original frame) |
| `black_tophat` | `_black_tophat.h5` |
| `unsharp_mask` | `_unsharp_mask.h5` |
| `clahe` | `_clahe.h5` |
| `high_pass` | `_high_pass.h5` |

Note that `enhance.py` currently generates full-frame black top-hat
and unsharp masking outputs. The pipeline also accepts CLAHE and
high-pass frames if compatible enhanced HDF5 files have already
been generated.

#### How augmentation works in the pipeline

- The **split uses the original frames**. Enhanced files are ignored
  during spatial splitting, so train and test remain the same across
  enhancement methods when the other split settings are unchanged.
- The **assignment uses the enhanced frames**. The assignment JSON
  references the corresponding enhanced HDF5 files so that Label
  Studio displays enhanced tiles.
- The pipeline stops if a required frame has no enhanced copy.
- Each enhancement method has its own run folder and assignment JSON.
  For example, a black top-hat assignment filename ends in
  `_seed42_black_tophat.json`.
- Enhanced frames are also ignored by `split_tiles.py` and
  `plot_split_steps.py`.

This allows different enhancement methods to be compared using the
same spatial train-test split, without introducing spatial data leakage
through augmentation.

Without `--augmentation`, the pipeline uses the original frames.

### After the pipeline: load your tiles (by hand)

Add these lines to your `.env` (the pipeline prints them with your real file path), then run `make labelstudio`:

```
LABELSTUDIO_ASSIGNEE=<your name>
LABELSTUDIO_ASSIGNMENTS=<full path on your computer to the tile_assignments_..._seed42.json of the run>
LABELSTUDIO_MAX_TIER=small
TILESERVER_TILE_SIZE=2048
```

Use the **JSON**, not the CSVs: only the JSON has your order. Details: `labelstudio/ASSIGNMENTS.md`.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--until` | `assign` | Last step to run: `box`, `split`, `tiles` or `assign`. It always starts at step 1. |
| `--region` | the Amery box | Bounding box `X_MIN Y_MIN X_MAX Y_MAX` in **km** (EPSG:3031). Default: the smaller box the team chose, `1989.355 644.700 2218.703 771.010`. The first, larger box was `1681.978 609.405 2246.848 840.133`. |
| `--date-prefix` | `202607` | Only frames whose start date begins with this (July 2026). Empty uses all frames. |
| `--tile-size` | 2048 | Tile size in pixels. |
| `--block-km` | 163.84 | Block size in km. |
| `--gap-km`, `--swap` | 0, off | As in `split_tiles.py`. |
| `--image-dir` | `DATA_DIR/$LABELSTUDIO_IMAGE_SUBDIR` | Folder with the `.h5` frames. |
| `--people` | Jeanne Bailey Sophie Alexandra | Names, spelled as in `LABELSTUDIO_ASSIGNEE`. |
| `--seed` | 42 | The same seed gives the same assignment. Do not change it after people start labeling. |
| `--tiers` | `10% 30% 100%` | Sizes of the small, medium and large batches. They are percentages, so they follow the number of tiles in the box. Counts (for example `50 150 400`) also work, but the number of tiles depends on the box. |
| `--augmentation` | `none` | `high_pass`, `black_tophat`, `clahe` or `unsharp_mask`: the assignment and Label Studio use the augmented frames `<name>_<method>.h5` (see below). The split is not changed. |
| `--name` | `run_<code>` | Name of the folder in `data/pipeline`. |
| `--run-dir` | `data/pipeline/<run name>` | Full folder of this run, instead of `--name` (to write somewhere else). |
