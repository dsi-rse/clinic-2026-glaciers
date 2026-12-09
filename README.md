# clinic-2026-glaciers

Detecting crevasses in NISAR radar images of Antarctic ice shelves. Data Science Clinic 2026,
University of Chicago.

## Project Background

Glacier crevasses are fractures that form when ice is under stress. These fractures can weaken ice shelves and accelerate ice flow into the ocean, contributing to ice loss and sea-level rise. Mapping crevasses is therefore important for understanding glacier dynamics, monitoring ice shelf stability, and improving sea-level projections.

However, manually identifying crevasses in satellite imagery is time-consuming and challenging, particularly in radar images where crevasses may be difficult to distinguish from their surroundings.

This project explores machine learning approaches to automated crevasse detection using high-resolution radar imagery from the NASA-ISRO Synthetic Aperture Radar (NISAR) mission, with an initial focus on the Pine Island and Amery Ice Shelves in Antarctica.

## Project Goals

The primary goal of this project is to develop a machine learning model that can automatically identify and map crevasses in NISAR radar imagery.

To achieve this goal, we aim to:

- **Image Enhancement:** Explore image enhancement techniques to improve crevasse visibility.
- **Data Preparation:** Develop a reusable data preparation pipeline for image tiling, geographic filtering, and spatial train-test splitting.
- **Image Labeling:** Build a labeled dataset through manual annotations and confidence-based consensus labeling.
- **Model Selection:** Explore and evaluate existing glacier detection and image segmentation models.
- **Model Optimization:** Optimize model performance through hyperparameter tuning and training dataset expansion.
- **Model Generalizability:** Assess model performance across different glacier regions and satellite images.

Ultimately, this project aims to provide a scalable approach to glacier crevasse mapping that supports future research on glacier damage and ice shelf stability.

### Full-frame NISAR enhancement

Use `uv run python scripts/enhance.py INPUT.h5 OUTPUT.h5` to enhance a GCOV
frequency A HHHH frame. See [the enhancement instructions](scripts/README.md#full-frame-enhancement-enhancepy)
for setup, filter options, required input datasets, and output limitations.

### Docker

### Docker & Make

We use `docker` and `make` to run our code. The built-in `make` commands are:

* `make build-only`: This will build the image only. It is useful for testing and making changes to the Dockerfile.
* `make run-notebooks`: This will run a jupyter server which also mounts the current directory into `\program`.
* `make run-interactive`: This will create a container (with the current directory mounted as `\program`) and loads an interactive session. 
* `make labelstudio`, `make labelstudio-export`, `make labelstudio-stop`: Start, export from, and stop the Label Studio instance for hand-labeling crevasses in the NISAR images. See [`labelstudio/README.md`](labelstudio/README.md).

The file `Makefile` contains information about about the specific commands that are run using when calling each `make` statement.

### Developing inside a container with VS Code

If you prefer to develop inside a container with VS Code then do the following steps. Note that this works with both regular scripts as well as jupyter notebooks.

1. Open the repository in VS Code
2. At the bottom right a window may appear that says `Folder contains a Dev Container configuration file...`. If it does, select, `Reopen in Container` and you are done. Otherwise proceed to next step. 
3. Click the blue or green rectangle in the bottom left of VS code (should say something like `><` or `>< WSL`). Options should appear in the top center of your screen. Select `Reopen in Container`.





## Working with This Project

The project is built around two ideas:

- **Inference strategies** — different approaches to solving the problem. You will spend most of your time adding and improving these.
- **Evaluators** — code that scores how well a strategy did. You may also add or improve these.

The key files are:

| File/Folder | What it's for |
|---|---|
| `src/utils/inference_strategies/` | **Add your strategies here** |
| `src/utils/evaluators/` | Add or improve evaluators here |
| `src/utils/io.py` | How data is loaded and saved (fill this in for your project) |

---

### How to add an inference strategy

1. Create a new `.py` file in `src/utils/inference_strategies/`. Name it something descriptive, e.g. `my_strategy.py`.
2. Copy this template into the file and fill in your logic:

## Team

| Person | Work |
| --- | --- |
| Alexandra Marcos Quispe | Data preparation pipeline, tile assignment, figures, Pine Island bounding box |
| Sophie Feng | Full-frame image enhancement, biomedical model exploration |
| Jeanne Patterson | Amery data, randomization and assignments |

## Data

All data lives in `DATA_DIR` (a shared Box folder, set in `.env`). No data is committed to git.

**Source:** NISAR GCOV frames, downloaded from NASA Earthdata
See [`DataPolicy.md`](DataPolicy.md) for the Clinic rules on data.

**From source to result:**

| Step | What happens | Where it is described | Result in `DATA_DIR` |
| --- | --- | --- | --- |
| 1. Download | NISAR GCOV `.h5` frames of one region, from NASA Earthdata | Source above | `nisar_data/nisar_gcov_amery/`, `nisar_data/nisar_gcov_pig/` |
| 2. Bounding box | The study area of the Amery Ice Shelf, in km, given to the pipeline as `--region`. It was drawn by eye in QGIS on a mosaic of the July 2026 frames | [`boundary_box/amery/README.md`](boundary_box/amery/README.md) | `1989.355 644.7 2218.703 771.01` (the default of the pipeline) |
| 3. Enhancement (optional) | A new frame for each method, saved next to the original | [`scripts/README.md`](scripts/README.md#enhancepy) | `<frame>_black_tophat.h5`, `_unsharp_mask.h5`, `_high_pass.h5`, `_clahe.h5` |
| 4. Split and assignment | Tiles inside the box, checkerboard train/test split, tiles to label given to two people each | [`scripts/README.md`](scripts/README.md#run_pipelinepy) | `pipeline/run_<id>/` |
| 5. Labeling | Masks drawn in Label Studio | [`labelstudio/README.md`](labelstudio/README.md) | `labels/` (JSON exports) |

Folders the scripts write inside `DATA_DIR`:

| Folder | What it holds |
| --- | --- |
| `pipeline/` | One folder per pipeline run, with the split, the tiles to label and the assignment |
| `splits/` | CSVs and maps from `split_tiles.py` |
| `split_steps/` | Step pictures from `plot_split_steps.py` |
| `stack_plots/` | Ice-movement pictures from `plot_ice_movement.py` |
| `labels/` | Annotations exported from Label Studio |

## How to run it

We use Docker and Make, so everyone gets the same environment. You need Docker and `make`.

```bash
cp .env.example .env     # then set DATA_DIR to the full path of the data folder
make build-only          # builds the image (Python 3.12, dependencies from pyproject.toml)
```

Run any script in the container with:

```bash
docker compose run --rm clinic-2026-glaciers python scripts/<script>.py --help
```

Inside the container, `DATA_DIR` is `/data` and the repository is `/project`. The `make` targets
below do the same with the usual options:

| Command | What it does |
| --- | --- |
| `make build-only` | Builds the image. |
| `make run-interactive` | Opens a shell in the container. |
| `make run-pipeline` | Runs the data preparation pipeline for the Amery box (July 2026, 2048 px tiles, 163.84 km blocks). Change any option with `ARGS`. |
| `make split-tiles-custom ARGS="--region 1989.355 644.7 2218.703 771.01 --tile-size 2048 --block-km 163.84 --plot"` | Splits the Amery tiles into train and test, with a map. |
| `make plot-split-steps`, `make plot-ice-movement` | Draw the figures of the final presentation. |
| `make labelstudio`, `make labelstudio-export`, `make labelstudio-stop` | Start, export from and stop Label Studio. |

Every target for a script has a `-local` version that uses `uv` instead of Docker (for example
`make run-pipeline-local`), after running `uv sync` once. The options of every script are in
[`scripts/README.md`](scripts/README.md).

To develop inside the container with VS Code, open the repository and choose `Reopen in Container`
(it uses `.devcontainer/devcontainer.json`).

### Enhance a full NISAR frame

```bash
uv run python scripts/enhance.py /path/to/frame.h5 /path/to/frame_black_tophat.h5 --method black-tophat
```

| `--method` | Effect |
| --- | --- |
| `black-tophat` | Enhances thin, dark features such as crevasses. |
| `unsharp` | Sharpens local edges and fine features. |
| `high-pass` | Removes the smooth background and keeps local detail. |
| `clahe` | Local contrast equalization. |

Save the result next to the original frame, then use it in the pipeline with
`make run-pipeline-local ARGS="--augmentation black_tophat"` (the other values are `unsharp_mask`,
`high_pass` and `clahe`). The split stays the same for every method, so original and enhanced images
can be compared fairly. Details are in [`scripts/README.md`](scripts/README.md#enhancepy).

## Scripts

All scripts are documented, with their options and examples, in [`scripts/README.md`](scripts/README.md).

| Script | What it does |
| --- | --- |
| `run_pipeline.py` | Prepares the tiles for labeling: box, split, tiles to label, assignment |
| `split_tiles.py` | Splits the tiles into train and test with a checkerboard |
| `enhance.py` | Enhances a whole NISAR frame (black top-hat, unsharp, high-pass or CLAHE) |
| `run_black_tophat.py` | Black top-hat on a few tiles, to compare with the originals |
| `make_mosaic.py` | Stitches one month of frames into a GeoTIFF, to draw the bounding box in QGIS |
| `plot_split_steps.py`, `plot_ice_movement.py` | Figures of the final presentation |

## What is in this repository

| Folder | What it holds |
| --- | --- |
| [`src/utils/`](src/utils/README.md) | The code shared by the scripts: tile split, plots, settings and the enhancement methods |
| [`scripts/`](scripts/README.md) | The runnable scripts, each documented with its options |
| [`labelstudio/`](labelstudio/README.md) | Label Studio setup, the tile server and the tile assignment |
| [`boundary_box/`](boundary_box/README.md) | How the bounding box of the Amery Ice Shelf was obtained (and the Pine Island one, in its own folder) |
| [`tests/`](tests/README.md) | The tests, and what each one checks |
| `docs/` | The Python guidelines of the Clinic |

Files at the top level that are not code:

| File | What it is |
| --- | --- |
| `.env.example` | Template of the local settings (`DATA_DIR`, Label Studio options). Copy it to `.env`. |
| `Dockerfile`, `docker-compose.yaml` | The image of the project, and the services (project, Label Studio, tile server). |
| `Makefile` | Short commands for Docker and for the scripts. |
| `pyproject.toml`, `uv.lock` | The dependencies with their versions, and their exact resolved versions. |
| `.pre-commit-config.yaml` | Runs `ruff` before every commit. |
| `.github/workflows/main.workflow.yml` | The checks that run on pull requests. |
| `.github/ISSUE_TEMPLATE/clinic-task.md` | Template for the tasks of the team. |
| `.devcontainer/devcontainer.json` | Settings for VS Code inside the container. |
| `.gitignore`, `.gitattributes` | Which files git ignores, and how it treats the others. |
| `DataPolicy.md` | The data and privacy rules of the Clinic. |
| `AGENTS.md`, `CLAUDE.md` | Instructions for coding agents. |
| `LICENSE` | The license of the repository. |

## Dependencies

| Library | Why we use it |
| --- | --- |
| `numpy`, `pandas`, `matplotlib` | Arrays, the tile tables, and the figures. |
| `h5py` | Reads and writes the NISAR HDF5 frames. |
| `pillow` | Writes the PNG tiles shown in Label Studio. |
| `rasterio` | Writes GeoTIFF mosaics (`scripts/make_mosaic.py`). |
| `scikit-image`, `scipy` | The enhancement methods (black top-hat, unsharp, CLAHE, high-pass) and image resizing. |
| `shapely`, `geopandas` | Ice-shelf outlines and bounding boxes. |
| `python-dotenv` | Reads `DATA_DIR` and the other settings from `.env`. |
| `earthaccess`, `requests`, `tqdm` | Used to search and download the Amery frames from NASA Earthdata while choosing the Amery bounding box. No script in this repository imports them. |
| `pytest`, `coverage`, `ruff`, `pre-commit` (dev) | Tests, coverage, and code style checks. |

## Code quality

We use [`ruff`](https://docs.astral.sh/ruff/) (rules in `pyproject.toml`) and `pytest`. `ruff` runs
before each commit through [`pre-commit`](https://pre-commit.com/):

```bash
uv run pre-commit install            # once
uv run pre-commit run --all-files    # check everything
uv run pytest                        # run the tests
```
