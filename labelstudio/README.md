# Hand-labeling glacier images with Label Studio

This directory runs a local [Label Studio](https://labelstud.io) instance for drawing
segmentation masks of crevasses. The mask itself records your confidence: you paint in one of
three shades of orange (light = low, medium = medium, dark = high), and anything left
unpainted means "not a crevasse". The masks you produce here are the training data for the
image-recognition model.

The project is preconfigured by the setup command. Follow the steps below to label your assigned tiles and save your annotations.

**Quick workflow:** Start Label Studio → sign in → filter assigned tiles → label and submit → export JSON to Box.

## What is in this folder

| File | What it is | Where it came from | How it is used |
| --- | --- | --- | --- |
| [`setup.sh`](setup.sh) | Bash script that reads `.env` and then runs `load_tasks.py`. | Clinic starting point (Jim Pivarski), extended by the team for per-person assignments (#26). | `make labelstudio` runs it on every start. |
| [`load_tasks.py`](load_tasks.py) | Python program (standard library only) that creates the Label Studio project and loads the tiles as tasks, only your assigned tiles if `LABELSTUDIO_ASSIGNEE` is set. It is safe to re-run. | Moved out of `setup.sh`, where it was an embedded Python program, so it can be tested directly (with Jim Pivarski's okay). | Run by `setup.sh`; tested by [`tests/test_setup_assignments.py`](../tests/test_setup_assignments.py). |
| [`export.sh`](export.sh) | Bash script that exports your annotations to `$DATA_DIR/labels/`, in a file named with your username and a timestamp. | Clinic starting point (Jim Pivarski). | `make labelstudio-export`. |
| [`label_config.xml`](label_config.xml) | The labeling interface: three orange brush shades for low, medium and high confidence, plus the fields of each task (frame, tile). | Clinic starting point (Jim Pivarski). | Read by `load_tasks.py` when it creates or updates the project. Edit it to change the label classes (see section 5). |
| [`tileserver/tileserver.py`](tileserver/tileserver.py) | Small web server that turns the HDF5 frames into PNG tiles when Label Studio asks for them. It can limit the tiles to a bounding box. | Clinic starting point (Jim Pivarski); bounding box option by the team (#32). | Runs in Docker as the `tileserver` service; `load_tasks.py` reads its list of tiles. |
| [`tileserver/Dockerfile`](tileserver/Dockerfile) | Builds the image of the tile server. | Clinic starting point (Jim Pivarski). | Used by [`docker-compose.yaml`](../docker-compose.yaml) at the repo root. |
| [`tileserver/test_tileserver.py`](tileserver/test_tileserver.py) | Tests of the tile server on small synthetic frames. | Clinic starting point (Jim Pivarski), extended for the bounding box (#32). | `uv run pytest` (see [`tests/README.md`](../tests/README.md)). |
| [`assign_tiles.py`](assign_tiles.py) | Gives every tile to different labelers, in tiers, and writes the assignment file (JSON) and two CSVs. Same seed, same assignment. | Written by the team (#26). | Run once for the team, by hand or as step 4 of `make run-pipeline`. |
| [`ASSIGNMENTS.md`](ASSIGNMENTS.md) | Guide for labelers: how to load only your assigned tiles, plus how the Amery July assignment was made. | Written by the team (#26). | Read it before you label. |

The assignment files that `assign_tiles.py` writes (`tile_assignments_*.json` and the CSVs) are not committed:
they are made for each run in `data/pipeline/<run name>/`, which git ignores.


---

## 1. Prepare the data and environment

The images are NISAR L2 GCOV radar frames, as HDF5 (`.h5`) files. By default, every `.h5`
file in your `DATA_DIR` is used, including ones in subdirectories:

```
$DATA_DIR/
├── frame.h5         <- .h5 files here
└── nisar_data/      <- and in here
```

`DATA_DIR` is set in your `.env` file (copy `.env.example` to `.env` if you haven't yet). To
use only the frames in one subdirectory, set `LABELSTUDIO_IMAGE_SUBDIR` in `.env` (for example,
`LABELSTUDIO_IMAGE_SUBDIR=nisar_data`).

Make sure `DATA_DIR` points to the shared `2026-glaciers` folder if you want terminal exports to land directly in its `labels/` subfolder. If using Box Drive, make the required HDF5 files available offline.

## 2. Start Label Studio

You need Docker running, `make`, and `python3` on your machine. From the repository root:

```bash
make labelstudio
```

This starts the Label Studio and tile server containers, creates the project, and adds one
task per tile. It is safe to re-run at any time — re-running is how you pick up new `.h5`
files or changes to `label_config.xml`. (Label Studio's own "Sync Storage" button does not
apply here; re-run `make labelstudio` instead.)

The first run after you add a frame is slow: the tile server reads the whole frame once to
find its display range and which tiles have data. Expect roughly 10 seconds for a 1.4 GB frame
on a fast machine, and a few minutes for a 4 GB frame on a laptop. The result is remembered,
so later runs are quick.

## 3. Sign in and find your assigned tiles

1. Open **<http://localhost:8080>** if the browser does not open automatically.
2. Sign in with your own email address, or register if this is your first time using Label Studio.
3. Open the **Glacier crevasse segmentation** project.
4. In the task list, open **Filters** and filter the assignment field for your name. Check [ASSIGNMENTS.md](ASSIGNMENTS.md) for the assignment details.
5. Confirm that the displayed tiles are assigned to you, then open the first unfinished tile.

Only label your assigned tiles. The heading above each tile identifies its source frame and location. If your assigned tasks are missing, check the assignment configuration before labeling other tiles.

The local setup also has a default account (`labeler@example.com`, password `glaciers2026`). These are public local-only defaults; use your own account for labeling so your work can be distinguished from other labelers. The setup credentials can be overridden using `LABELSTUDIO_USERNAME` and `LABELSTUDIO_PASSWORD` in `.env`.

## 4. Label crevasses

**Select a confidence label first** — click one of the orange chips above the image, or press
`1` (low), `2` (medium), or `3` (high). Until a label is selected the brush silently does
nothing, which looks exactly like a broken tool.

| Label | Key | Color |
|---|---|---|
| `low` | `1` | light orange |
| `medium` | `2` | medium orange |
| `high` | `3` | dark orange |

For each assigned tile:

1. **Raise the contrast** with the slider above the image. Do this before anything else. Faint
   crevasses are close to invisible at native contrast, and no amount of careful drawing fixes
   a feature you can't see. Adjust brightness too if it helps.
2. **Zoom to 200–400%.** At 100% a crevasse can be one or two pixels wide, which is too small
   to trace accurately.
3. **Set a small brush** (`[` and `]`) — roughly 4–8 pixels.
4. **Paint one color at a time.** Press `1` and drag along every crevasse you'd call `low`,
   following its curve. Release between crevasses, but don't press anything else: each new
   drag joins the same `low` region. Then **press `U`, then `2`**, and paint all the `medium`
   ones; then **`U`, then `3`** for `high`. You never need to Submit to change colors.
5. **Submit** (`Ctrl`/`⌘` + `Enter`). Label Studio moves to the next tile. Submit tiles with
   no crevasses too, with nothing painted: "no crevasses here" is a label. Confirm the next tile is assigned to you before continuing.

Painting by color keeps a tile to about three regions, which matters: Submit takes time per
region (roughly half a second per region on a 4096 tile on a fast computer, more on a
laptop). It doesn't matter how many strokes are in a region. If you forget something, go
back to a color by clicking that color's region in the **Regions** panel and painting more
(the label key would relabel the region, so don't press it in that case). Then press `U` when
you're done.

The contrast and brightness sliders only change what you see. They never alter your mask or
the image file.

### Hotkeys

| Action | Key |
|---|---|
| Select label: low / medium / high | `1` / `2` / `3` |
| Brush tool | `B` |
| Eraser (erases from the selected region) | `E` |
| Smaller / bigger brush | `[` / `]` |
| Magic wand | `W` |
| Pan the image | `H`, then drag |
| Zoom in / out | `Ctrl`/`⌘` + `+` / `-`, or `Ctrl`/`⌘` + scroll |
| Fit whole image / actual size | `Shift`+`1` / `Shift`+`2` |
| Undo / redo | `Ctrl`/`⌘` + `Z` / `Ctrl`/`⌘` + `Shift` + `Z` |
| Delete selected region | `Backspace` |
| Deselect region (press before switching colors) | `U` |
| Show/hide all masks | `Ctrl`/`⌘` + `H` |
| Submit | `Ctrl`/`⌘` + `Enter` |

Behaviors worth knowing:

- **Picking a label while a region is selected relabels that region.** If you just painted
  `low` strokes (the region stays selected) and press `3`, they all turn dark orange — it does
  *not* start a new `high` region. Painting while a region is selected extends that region in
  its own color. So **always press `U` (deselect) before switching colors.** If you relabel
  something by accident, `Ctrl`/`⌘` + `Z` undoes it. (This also means you can fix a region's
  confidence on purpose: click it, then press the right number.) There is no setting to turn
  this off; "Select region after creating it" in the labeling settings doesn't affect
  brushes.
- **The eraser (`E`) erases from the selected region.** Click the region you want to trim (or
  pick it in the Regions panel), then erase. Erased pixels go back to "not a crevasse".
  `Backspace` deletes the whole selected region — if you painted by color, that is *every*
  stroke of that color on the tile, so to remove one stroke, erase it or undo it instead.
- **The magic wand (`W`)** grows a selection from pixels of similar brightness. On
  high-contrast images it can fill a whole crevasse from one click; on noisy ones it bleeds.
  Try it, keep it if it helps.

### What to label

Trace **along** the crevasses. The goal is lines on the features, not filled polygons around a
whole crevasse field.

Do not label the black no-data areas, or open water. Refer to the overall glacier map when uncertain about a feature; surrounding patterns can help with identification.

If you think something might be a crevasse but can't tell even at high contrast, paint it
`low` rather than leaving it out.

### What the confidence means

Confidence is per crevasse, not per tile: it says how sure you are that *these pixels* are a
crevasse. Use the same standard as everyone else on the team, so the ratings are comparable:

| Label | Use it when |
|---|---|
| `high` | The crevasse is unambiguous. |
| `medium` | Mostly clear, but a judgment call, or a faint feature. |
| `low` | The image quality is poor here, or you are genuinely unsure whether it is a crevasse. |

A `low` label is useful information, not an admission of failure — it tells us which pixels to
weight less or revisit. Paint what you see and mark it `low`.

## 5. Export and save annotations to Box

### Export through the website (recommended)

1. Return to the project task list and check that all your assigned tiles have been submitted, including tiles with no crevasses.
2. Click **Export** and choose **JSON** (the full JSON format, not JSON-MIN or an image-only format).
3. Download the file. If the export dialog offers a task selection option, select your assigned tasks. Otherwise, check the downloaded export for your submitted annotations; a task-list filter may not restrict the export.
4. Rename the file using your name and the export date, for example `labels_firstname_lastname_YYYY-MM-DD.json`. Add a time or version suffix if exporting more than once on the same day.
5. Save the JSON file in the shared Box folder:

   ```text
   Box/
   └── 2026-glaciers/
       └── labels/
           └── labels_firstname_lastname_YYYY-MM-DD.json
   ```

6. Confirm the file has synced to Box and is visible in the shared folder.

Keep the original JSON contents intact, including tile metadata, annotation information and confidence labels. Do not overwrite another labeler's export. Export regularly, even before you finish all assigned tiles, to back up your progress.

### Alternative: export from the terminal

From the repository root:

```bash
make labelstudio-export
```

This writes a timestamped file to `$DATA_DIR/labels/`, named with the configured username. If `DATA_DIR` is not the shared Box folder, copy the export to `Box/2026-glaciers/labels/`. Check that the export includes your submitted annotations, especially if you signed in with a different account from the configured username.

## 6. Stop Label Studio

After exporting and confirming your backup, run:

```bash
make labelstudio-stop
```

This removes the two containers but keeps your annotations in a Docker volume. Running `make labelstudio` again restores your local work.

**Do not run `docker compose down -v` unless you intend to reset Label Studio.** It deletes the volume and all locally stored annotations. Export first.

## 7. Advanced configuration and technical reference

### How a frame becomes something you can label

A frame is about 30000 × 30000 pixels, far too big for a browser. A small tile server
(`tileserver/`, run as its own container) cuts it into 4096 × 4096 **tiles** (41 km on a
side), and each tile is one labeling task. The tiles are rendered to PNG as your browser asks
for them, so there is no second copy of the data on disk. Tiles that are almost all empty
(outside the radar swath) are skipped.

What you see is the `HHHH` backscatter from `/science/LSAR/GCOV/grids/frequencyA`, in
decibels (`10·log10`), stretched so that the frame's 1st to 99th percentile runs from dark to
bright. The stretch is per frame, not per tile, so the same surface looks the same in every
tile of a frame. Pixels with no data — outside the swath, or flagged in
`inputDataExceptionMask` — are pure black.

### What the export looks like

One JSON object per labeled tile. `data` says which frame the tile came from and where its
top-left corner is in that frame. Each `annotations[].result` array holds one `brushlabels`
entry per region, and each region's label is its confidence:

```json
{
  "data": { "image": "http://localhost:8081/tile/NISAR_L2_PR_GCOV_....h5/4096/1/6.png",
            "source_file": "NISAR_L2_PR_GCOV_....h5", "tile_size": 4096,
            "tile_row": 1, "tile_col": 6, "x0": 24576, "y0": 4096 },
  "annotations": [{
    "result": [
      { "type": "brushlabels", "from_name": "mask",
        "original_width": 4096, "original_height": 4096,
        "value": { "format": "rle", "rle": [ ... ], "brushlabels": ["high"] } },
      { "type": "brushlabels", "from_name": "mask",
        "original_width": 4096, "original_height": 4096,
        "value": { "format": "rle", "rle": [ ... ], "brushlabels": ["low"] } }
    ]
  }]
}
```

Masks are run-length encoded. To get one numpy array per tile, with 0 = not a crevasse,
1 = low, 2 = medium, 3 = high:

```python
import json
import numpy as np
from label_studio_sdk.converter.brush import decode_rle

LEVEL = {"low": 1, "medium": 2, "high": 3}

task = json.load(open("labels-....json"))[0]
regions = [r for r in task["annotations"][0]["result"] if r["type"] == "brushlabels"]
h, w = regions[0]["original_height"], regions[0]["original_width"]
mask = np.zeros((h, w), dtype=np.uint8)
for region in regions:
    alpha = np.array(decode_rle(region["value"]["rle"]), dtype=np.uint8).reshape(h, w, 4)[:, :, 3]
    level = LEVEL[region["value"]["brushlabels"][0]]
    mask = np.maximum(mask, np.where(alpha > 0, level, 0).astype(np.uint8))
```

The example above assumes a submitted tile with at least one brush region. For an empty submitted annotation, use the actual tile dimensions (including smaller edge tiles) to create an all-zero mask instead.

Each region arrives as a separate `brushlabels` entry, and there may be more than one region
per color. Where regions of different confidence overlap, `np.maximum` keeps the higher one.

The mask is in the tile's own pixel coordinates. Its pixel `[i, j]` is pixel
`[y0 + i, x0 + j]` of `HHHH` in `source_file`, so to line it up with the original data:

```python
import h5py

d = task["data"]
with h5py.File(f"{DATA_DIR}/{d['source_file']}") as f:
    hhhh = f["science/LSAR/GCOV/grids/frequencyA/HHHH"][d["y0"] : d["y0"] + h, d["x0"] : d["x0"] + w]
# hhhh.shape == mask.shape
```

Tiles on the right and bottom edges of a frame are smaller than `tile_size`;
`original_width` and `original_height` always give the true size.

### Changing the tile size

Set `TILESERVER_TILE_SIZE` in `.env` (a multiple of 512, up to 8192; default 4096) and run
`make labelstudio`. Smaller tiles mean more tasks, but each one loads and submits faster,
which helps on slow laptops. Tiles that nobody has started are replaced by tiles of the new
size. Tiles with labels or drafts are kept as they are, and so are their exports: every task
records its own `tile_size`, `x0`, and `y0`.

### Changing the label classes

Edit `label_config.xml` (the `<Label>` list) and run `make labelstudio` again to push the
change.

Adding a class does not invalidate existing annotations, but it does not backfill them either:
images already submitted come back without the new class. Settle the class list before a
labeling push, not during one.

### Restricting tiles to a bounding box

Set these in `.env` to have the tile server offer only tiles that overlap a box, then run
`make labelstudio`:

```
TILESERVER_BBOX=1989355,644700,2218703,771010   # xmin,ymin,xmax,ymax in metres
TILESERVER_BBOX_CRS=EPSG:3031                   # default
```

- Leave `TILESERVER_BBOX` empty or unset to offer every tile with data.
- The box is in **metres** (EPSG:3031), not km like `--region` in `scripts/`. A tile is kept if
  it overlaps the box at all. The split in `scripts/split_tiles.py` keeps only tiles completely
  inside its box.
- Restriction is per tile, so edge tiles also show data outside the box (up to about 20 km of it
  at `TILESERVER_TILE_SIZE=2048`). Only the task list is restricted; tile image URLs still work.
- Frames in a different projection than `TILESERVER_BBOX_CRS` get no tiles.
- After changing the box, run `make labelstudio` again. It removes unlabeled tasks for tiles
  outside the box, adds tiles that are newly inside it, and keeps any task with a label, skip or
  draft.
- With an assignment (`LABELSTUDIO_ASSIGNEE`), you usually don't need this, because the
  assignment already covers only the pipeline's box. If the box leaves out assigned tiles, they
  are skipped with `WARNING: N assigned tile(s) are not in the tile server's index`.

---


## 8. Troubleshooting

**The brush doesn't draw anything.** No label is selected. Press `1`, `2`, or `3`.

**A whole region changed color.** You picked a label while that region was selected, which
relabels it. Undo with `Ctrl`/`⌘` + `Z`, press `U`, then pick the label.

**Submit takes a long time.** The tile has many regions; Submit costs time per region. Paint
one color at a time (Section 4) so that a tile has about three regions, or use a smaller
`TILESERVER_TILE_SIZE`.

**The eraser doesn't erase.** No region is selected. Click the region first, then erase.

**`make labelstudio` fails with an error about annotations being incompatible with the
labeling config.** You have annotations from an older version of `label_config.xml` (for
example the earlier single-`crevasse` label with a separate confidence rating). Export them if
you want them (`make labelstudio-export`), then `docker compose down -v` and
`make labelstudio` again.

**The project is empty.** Your `.h5` files aren't where the tile server is looking. They
must be in `$DATA_DIR` (or in `$DATA_DIR/$LABELSTUDIO_IMAGE_SUBDIR`, if you set that). Fix the
location, then re-run `make labelstudio`. `docker compose logs tileserver` lists any file it
skipped, and why (for example, a file without `frequencyA/HHHH`).

**Tiles show as broken images.** The tile server isn't running, or isn't on port 8081. Check
with `docker compose ps` and `docker compose logs tileserver`, and start it with
`make labelstudio`. Opening <http://localhost:8081/health> in your browser should show
`{"status": "ok"}`.

**`make labelstudio` sits at "Indexing HDF5 frames" for a long time.** It is reading each new
frame once (see Section 2). `docker compose logs -f tileserver` shows which frame it is on.

**`make labelstudio` fails on the `DATA_DIR` mount.** Docker Compose does not expand a leading
`~` in `.env`, even though the Python code in `src/utils/settings.py` does. Use a full absolute
path (`/Users/you/...`), one that starts with `${HOME}` (`${HOME}/Box/...`), or a `./relative/` one.

**Port 8080 or 8081 is already in use.** Something else is on that port. Stop it, or change
the published port in `docker-compose.yaml` and set `LABELSTUDIO_URL` (8080) or
`TILESERVER_URL` (8081) in `.env` to match. Changing `TILESERVER_URL` after tiles are loaded
leaves the old tasks pointing at the old address; reset as below.

**`python3 is required`.** The two scripts in this directory use `python3` (standard library
only) to talk to the Label Studio API. Install it, or run the equivalent steps through the
Label Studio web UI.

**Nothing works and you want to start over.** `docker compose down -v` resets Label Studio
completely — new database, no projects, **no annotations**. Export first. (It also clears the
tile server's remembered display ranges, which are recomputed on the next run. Your `.h5` files
are never touched.)

**My assigned tiles are missing.** Check the task filter, the assignment instructions in `ASSIGNMENTS.md`, and the configured `LABELSTUDIO_ASSIGNEE` if applicable. Re-run `make labelstudio` after correcting the setup.
