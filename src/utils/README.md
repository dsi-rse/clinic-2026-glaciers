# `src/utils/`: the shared Python code

The scripts in [`scripts/`](../../scripts/README.md) and [`labelstudio/`](../../labelstudio/README.md) only read
options and print messages. The code that does the work lives here, so that scripts and tests share it.
Scripts import it as `from utils.<module> import ...`.

| File | What it does | Used by |
| --- | --- | --- |
| [`settings.py`](settings.py) | Reads `.env` and gives the data folder `DATA_DIR`. Every script reads and writes inside `DATA_DIR` or the repo, never in a hard-coded path. | all scripts |
| [`tile_split.py`](tile_split.py) | Finds the frames, cuts them into tiles, and splits the tiles into train and test with a checkerboard of square blocks (spatial split). Also filters by bounding box and by date. | `run_pipeline.py`, `split_tiles.py`, `plot_split_steps.py`, `plot_ice_movement.py` |
| [`plot_split.py`](plot_split.py) | Draws the split on a map: the blocks, where the tiles land, and the tiles colored by train or test. | `split_tiles.py`, `plot_split_steps.py` |
| [`stack_plot.py`](stack_plot.py) | Plots all the dates of one stack (same place, different dates) to see how the ice moves. | `plot_ice_movement.py`, `plot_split_steps.py` |
| [`__init__.py`](__init__.py) | Marks `utils` as a Python package, so `from utils.<module> import ...` works. It has no code. | all scripts |
| [`inference_strategies/__init__.py`](inference_strategies/__init__.py) | Marks `inference_strategies` as a package. It has no code. | the enhancement scripts |
| [`inference_strategies/black_tophat.py`](inference_strategies/black_tophat.py) | Black top-hat: makes thin, dark features such as crevasses stand out. | `enhance.py`, `run_black_tophat.py` |
| [`inference_strategies/unsharp_mask.py`](inference_strategies/unsharp_mask.py) | Unsharp masking: sharpens edges and fine features. | `enhance.py`, `run_unsharp_mask.py` |
| [`inference_strategies/high_pass.py`](inference_strategies/high_pass.py) | High-pass: subtracts a Gaussian blur, which removes the smooth background and keeps local detail. | `enhance.py` |
| [`inference_strategies/clahe.py`](inference_strategies/clahe.py) | CLAHE: boosts local contrast with a fixed intensity scale, so chunked and whole-frame results agree. | `enhance.py` |
| [`inference_strategies/nisar_preprocessing.py`](inference_strategies/nisar_preprocessing.py) | Loads one tile of a NISAR HDF5 frame in dB and marks the invalid pixels. | `run_black_tophat.py`, `run_unsharp_mask.py` |
| [`inference_strategies/notebook_helpers.py`](inference_strategies/notebook_helpers.py) | Shared helpers for locating NISAR frames, preparing tiles, and plotting enhancement comparisons. | `black_tophat_walkthrough.ipynb`, `unsharp_mask_walkthrough.ipynb` |
| [`inference_strategies/full_frame_enhancement.py`](inference_strategies/full_frame_enhancement.py) | Applies one of the four methods to a whole frame in chunks and writes a new HDF5 file. | `enhance.py` |

## Tests

Each module has its tests in [`tests/`](../../tests/README.md): `test_tile_split.py`, `test_stack_plot.py` and, for the enhancement code, `test_image_enhancement.py`, `test_nisar_preprocessing.py`, `test_enhancement_methods.py` and `test_full_frame_enhancement.py`. `plot_split.py` is tested through `test_plot_split_steps.py`.

## What was removed

The course template included a framework for inference strategies and evaluators (`cli.py`, `pipeline.py`,
`io.py`, `inference.py`, `evaluation.py`, `register.py`, `evaluators/`). Nothing in this project uses it, so it is
not part of the delivery. The folder `inference_strategies/` keeps its name from that template, but it now only
holds the image enhancement code described above.
