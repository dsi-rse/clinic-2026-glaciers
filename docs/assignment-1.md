# First assignment: set up, reproduce the labeling pipeline, and look at the labels

The first assignment has 6 parts: be sure to do all of them!

**Returning students:** parts 1–3 will be quick for you, but do them with a fresh clone or a `git pull`, because `main` changed a lot in the final cleanup (#42). Parts 4–6 are new for everyone.

Some background: the goal is a model that finds crevasses in NISAR radar images of Antarctic ice shelves. Last quarter's team built the steps that come before training: they chose a bounding box on the Amery Ice Shelf, split the radar images into tiles, split the tiles into train and test sets by position on the map, assigned each tile to two labelers, and labeled them in Label Studio. The labels are in the shared Box folder. The main [`README.md`](../README.md), section "Data", has the whole chain in one table. Read it before you start.

## 1. Get access

You need:

- the GitHub repository, https://github.com/dsi-rse/clinic-2026-glaciers
- the Box folder `2026-glaciers`, which has the radar images (`nisar_data/`) and the labels (`labels/`). Ask the TA if you can't see it. Read [`DataPolicy.md`](../DataPolicy.md), and never commit any data
- [Box Drive](https://www.box.com/drive), so that the Box folder shows up as a folder on your computer;
- Docker, VS Code, git, and [`uv`](https://docs.astral.sh/uv/), as in the [clinic computer setup guide](https://github.com/dsi-clinic/the-clinic/blob/main/tutorials/clinic-computer-setup.md).

The radar images are large, and Box Drive doesn't download a file until something reads it. For this assignment you need the July 2026 Amery images. In Box Drive, right-click `2026-glaciers/nisar_data/nisar_gcov_amery/` and choose Make Available Offline, then wait for it to finish. That folder has 5 July images (names containing `_202607`) and a `_black_tophat` copy of each. The `_black_tophat` copies are the enhanced versions the team labeled on.

## 2. Clone the repository and set up `.env`

```bash
git clone https://github.com/dsi-rse/clinic-2026-glaciers.git
cd clinic-2026-glaciers
cp .env.example .env
uv sync
```

Edit `.env`:

- set `DATA_DIR` to the full path of the Box folder `2026-glaciers` on your computer. The default, `${HOME}/Box/2026-glaciers/`, is right on most Macs. Don't use `~`;
- uncomment `LABELSTUDIO_IMAGE_SUBDIR` and set it to the folder of the Amery images:

  ```
  LABELSTUDIO_IMAGE_SUBDIR=nisar_data/nisar_gcov_amery
  ```

## 3. Run the tests

```bash
uv run pytest
```

They should all pass. They use small made-up images, not the data in Box, so this checks your Python environment, not your `.env`.

## 4. Reproduce the previous team's pipeline run

[`scripts/run_pipeline.py`](../scripts/run_pipeline.py) does everything from the bounding box to the labeling assignment in one command. Read its section in [`scripts/README.md`](../scripts/README.md#run_pipelinepy) first.

The team ran it with the default settings and the black top-hat images:

```bash
make run-pipeline-local ARGS="--augmentation black_tophat"
```

It needs all 10 July images (5 original, 5 black top-hat), which is why you made them available offline in part 1. The pipeline names its output folder with a code made from its settings, so the same settings always give the same name. Check these things in what it prints:

- the output folder is `data/pipeline/run_6b1bf4`, the same name as the previous team's run. If you get a different name, you used different settings;
- step 3 says "97 tiles to label (83 train, 14 test); 8 dropped at block edges", as in [`boundary_box/amery/README.md`](../boundary_box/amery/README.md).

Then compare your files with the previous team's. Their run is in the Box folder as `run_6b1bf4` (ask the TA where, if you can't find it). Every file in it should be the same as yours, except `pipeline_settings.json`, which records the path of the images on your computer. For example, on Mac or Linux:

```bash
diff -r data/pipeline/run_6b1bf4 <path to their run_6b1bf4 in Box>
```

If something differs, write down what. Don't change the code to make it match.

## 5. Look at a labeled tile

The labels are exported from Label Studio as JSON files, one per labeler, in `$DATA_DIR/labels/`. Each labeled tile has one or more painted regions, and each region has a confidence: `low`, `medium` or `high`. Read "What to label" and "What the confidence means" in [`labelstudio/README.md`](../labelstudio/README.md), then "What the export looks like" in the same file, which explains the JSON format.

The script below is based on the code in that section. It opens one export, turns one tile's painted regions into a mask, and draws the mask over the radar image. Make a file named `look_at_labels.py` at the top level of your copy of the repo, and put this in it:

```python
"""Show one labeled tile from a Label Studio export, with its labels drawn over the radar image.

Usage:
    uv run --with label-studio-sdk python look_at_labels.py EXPORT.json FRAMES_DIR [TILE_NUMBER]
"""

import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from label_studio_sdk.converter.brush import decode_rle
from matplotlib.colors import ListedColormap

LEVEL = {"low": 1, "medium": 2, "high": 3}

export_file = Path(sys.argv[1])
frames_dir = Path(sys.argv[2])
tile_number = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def painted_regions(task: dict) -> list[dict]:
    """Return the painted regions of a tile's first annotation (empty if none)."""
    if not task["annotations"]:
        return []
    return [r for r in task["annotations"][0]["result"] if r["type"] == "brushlabels"]


tasks = json.loads(export_file.read_text())
labeled = [task for task in tasks if painted_regions(task)]
print(f"{len(tasks)} tiles in this export, {len(labeled)} with at least one painted region")

# Make one mask for the tile: 0 = not a crevasse, 1 = low, 2 = medium, 3 = high.
task = labeled[tile_number]
regions = painted_regions(task)
height = regions[0]["original_height"]
width = regions[0]["original_width"]
mask = np.zeros((height, width), dtype=np.uint8)
for region in regions:
    rgba = np.array(decode_rle(region["value"]["rle"]), dtype=np.uint8)
    painted = rgba.reshape(height, width, 4)[:, :, 3] > 0
    level = LEVEL[region["value"]["brushlabels"][0]]
    mask = np.maximum(mask, np.where(painted, level, 0).astype(np.uint8))

for name, level in LEVEL.items():
    print(f"{name:>6} confidence: {np.sum(mask == level):,} pixels")

# Read the same part of the radar image that the labeler saw.
data = task["data"]
x0, y0 = data["x0"], data["y0"]
with h5py.File(frames_dir / data["source_file"]) as frame:
    hhhh = frame["science/LSAR/GCOV/grids/frequencyA/HHHH"][
        y0 : y0 + height, x0 : x0 + width
    ]

# Show it in decibels, stretched from the 1st to the 99th percentile, as Label Studio does.
values = hhhh.astype(float)
good = np.isfinite(values) & (values > 0)
db = np.full(values.shape, np.nan)
db[good] = 10 * np.log10(values[good])
low, high = np.nanpercentile(db, [1, 99])

fig, (left, right) = plt.subplots(1, 2, figsize=(16, 8))
for ax in (left, right):
    ax.imshow(db, cmap="gray", vmin=low, vmax=high)
    ax.axis("off")
right.imshow(
    np.ma.masked_equal(mask, 0),
    cmap=ListedColormap(["yellow", "orange", "red"]),
    vmin=1,
    vmax=3,
    interpolation="nearest",
)
left.set_title(f"{data['source_file']}\nx0 = {x0}, y0 = {y0}")
right.set_title("labels: yellow = low, orange = medium, red = high")
fig.savefig("labeled_tile.png", dpi=200, bbox_inches="tight")
print("saved labeled_tile.png")
```

Run it on one of the exports, with the folder of the Amery images (use your own paths):

```bash
uv run --with label-studio-sdk python look_at_labels.py \
    "$HOME/Box/2026-glaciers/labels/<one of the exports>.json" \
    "$HOME/Box/2026-glaciers/nisar_data/nisar_gcov_amery"
```

`--with label-studio-sdk` installs the package that decodes the painted regions, for this command only. Open `labeled_tile.png` and zoom in: the painted lines are thin. Try a few more tiles by adding a tile number at the end of the command (`1`, `2`, ...).

## 6. Write down what you see

Pick one tile you looked at and post a comment on your Assignment 1 issue on GitHub with:

- the result of part 4: your run folder's name, the tile counts, and whether your files matched the previous team's;
- your `labeled_tile.png` for that tile, the name of the export file, and the tile number;
- how many pixels were painted at each confidence level;
- a few sentences on what you see: do the painted lines follow features that look like crevasses to you? Is anything painted that you would have left out, or left out that you would have painted?

Each tile was labeled by two people, so the next step for the project is to combine their labels into one mask for training. Keep that in mind while you look; it's coming soon.

Don't commit `look_at_labels.py`, `labeled_tile.png`, or anything in `data/pipeline/`.

Once you've done all that, you're done!
