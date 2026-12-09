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

This repository holds the image enhancement, the data preparation pipeline and the labeling setup.
Two model experiments, a U-Net reproduction of a published method and an nnU-Net test, are in
`reproduction/` and `models/nnunet/`.

## Team

| Person | Work |
| --- | --- |
| Alexandra Marcos Quispe | Data preparation pipeline, tile assignment, figures, Pine Island bounding box |
| Sophie Feng | Full-frame image enhancement, biomedical model exploration |
| Jeanne Patterson | Amery data, randomization and assignments |
| Bailey (internal mentor) | Labeler; mentoring of the team |
| Jim Pivarski and Emman Liu (mentors) | External mentors |

## Data

The NISAR frames and everything generated from them live in `DATA_DIR` (a shared Box folder, set in
`.env`) and are not committed to git. The only data in the repository is small: the Pine Island ice-shelf
outline in `boundary_box/pine_island/` (about 212 KB, public SCAR coastline, CC BY 4.0) and two figures.

**Source:** NISAR GCOV (geocoded polarimetric covariance) frames, from the NASA-ISRO NISAR mission.
They are distributed through NASA Earthdata (see the [NISAR mission page on Earthdata](https://www.earthdata.nasa.gov/data/platforms/space-based-platforms/nisar)), and a free Earthdata account is needed to download them. The [NISAR Data User Guide](https://nisar-docs.asf.alaska.edu/gcov/) describes the GCOV product, and [Finding NISAR data with Earthdata Search](https://nisar-docs.asf.alaska.edu/earthdata-search/) explains how to search for it (search for `NISAR_L2_GCOV`). We use the `HHHH` layer of frequency A (`science/LSAR/GCOV/grids/frequencyA`),
on the EPSG:3031 grid. Our team downloaded the July 2026 frames of the Amery Ice Shelf and the Pine Island
frames into the shared Box folder (`nisar_data/nisar_gcov_amery/` and `nisar_data/nisar_gcov_pig/`).
To work with the data, get access to that Box folder and set `DATA_DIR` in `.env` (see below).
See [`DataPolicy.md`](DataPolicy.md) for the Clinic rules on data.

**From source to result:**

| Step | What happens | Where it is described | Result in `DATA_DIR` |
| --- | --- | --- | --- |
| 1. Download | NISAR GCOV `.h5` frames of one region, from NASA Earthdata | Source above | `nisar_data/nisar_gcov_amery/`, `nisar_data/nisar_gcov_pig/` |
| 2. Bounding box | The study area of the Amery Ice Shelf, in km, given to the pipeline as `--region`. It was drawn by eye in QGIS on a mosaic of the July 2026 frames | [`boundary_box/amery/README.md`](boundary_box/amery/README.md) | `1989.355 644.7 2218.703 771.01` (the default of the pipeline) |
| 3. Enhancement (optional) | A new frame for each method, saved next to the original | [`scripts/README.md`](scripts/README.md#enhancepy) | `<frame>_black_tophat.h5`, `_unsharp_mask.h5`, `_high_pass.h5`, `_clahe.h5` |
| 4. Split and assignment | Tiles inside the box, checkerboard train/test split, tiles to label given to two people each | [`scripts/README.md`](scripts/README.md#run_pipelinepy) | `data/pipeline/run_<id>/` in the repository (ignored by git) |
| 5. Labeling | Masks drawn in Label Studio | [`labelstudio/README.md`](labelstudio/README.md) | `labels/` (JSON exports) |

Folders the scripts write inside `DATA_DIR` (the pipeline writes to `data/pipeline/` in the repository instead):

| Folder | What it holds |
| --- | --- |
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

`make run-interactive` opens a shell in the container, and `make run-notebooks` starts a Jupyter server
there. In both, the repository is mounted at `/project`.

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
| [`notebooks/`](notebooks/README.md) | Two short notebooks that show the black top-hat and unsharp-mask enhancements |
| [`reproduction/`](reproduction/README.md) | A small-scale reproduction of a published crevasse-mapping U-Net (Surawy-Stepney et al. 2023) |
| [`models/nnunet/`](models/nnunet/README.md) | An nnU-Net test on a road dataset, run on the Clinic cluster |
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
| `torch` | Trains the U-Net of the reproduction experiment (`reproduction/`). |
| `pytest`, `coverage`, `ruff`, `pre-commit` (dev) | Tests, coverage, and code style checks. |
| `jupyterlab`, `ipykernel` (dev) | Run the notebooks in `notebooks/` (`make run-notebooks`). |

## Code quality

We use [`ruff`](https://docs.astral.sh/ruff/) (rules in `pyproject.toml`) and `pytest`. `ruff` runs
before each commit through [`pre-commit`](https://pre-commit.com/):

```bash
uv run pre-commit install            # once
uv run pre-commit run --all-files    # check everything
uv run pytest                        # run the tests
```

## Development process

We worked in weekly steps, each in its own branch, and merged them into `main` through pull requests:

- `train_test_split` and `pipeline`: the spatial split and the data preparation pipeline.
- `randomization-amery`: the random assignment of Amery tiles to labelers.
- `image-augmentation-clahe-highpass` and the branches of Sophie Feng: the image enhancement methods and the model experiments.
- `jeannepatterson` and the weekly branches (`jp_week_5` to `jp_week_7`): data and assignment work.
- `delivery`: the final cleanup (documentation, tests, style checks, Docker) before submitting.

Tasks were tracked as GitHub issues, and the team met weekly with the mentor to choose the next step.

## References

- NASA Earthdata, [NISAR (NASA-ISRO Synthetic Aperture Radar) mission](https://www.earthdata.nasa.gov/data/platforms/space-based-platforms/nisar): where the NISAR frames come from.
- NISAR Data User Guide, [Geocoded Polarimetric Covariance (GCOV)](https://nisar-docs.asf.alaska.edu/gcov/) and [Finding NISAR data with Earthdata Search](https://nisar-docs.asf.alaska.edu/earthdata-search/): the product we use and how to download it.
- Kattenborn, T., Schiefer, F., Frey, J., Feilhauer, H., Mahecha, M. D., and Dormann, C. F. (2022). [Spatially autocorrelated training and validation samples inflate performance assessment of convolutional neural networks](https://doi.org/10.1016/j.ophoto.2022.100018). *ISPRS Open Journal of Photogrammetry and Remote Sensing* 5, 100018. Why we split train and test by blocks.
- Stock, A. (2025). [Choosing blocks for spatial cross-validation: lessons from a marine remote sensing case study](https://doi.org/10.3389/frsen.2025.1531097). *Frontiers in Remote Sensing* 6, 1531097. How we think about block size.
- Surawy-Stepney, T., et al. (2023). [Mapping Antarctic crevasses and their evolution with deep learning applied to satellite radar imagery](https://doi.org/10.5194/tc-17-4421-2023). *The Cryosphere* 17, 4421-4445. The method our `reproduction/` experiment follows.
