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
| [`augmentation.py`](augmentation.py) | Image enhancements that make crevasses easier to see: `clahe` and `high_pass`. | `enhance_contrast.py` |

## Tests

Each module has its tests in [`tests/`](../../tests/README.md): `test_tile_split.py`, `test_stack_plot.py` and
`test_augmentation.py`. `plot_split.py` has no test of its own yet (it is added in the figure scripts step).

## Where the old template code went

The course template included a framework for inference strategies and evaluators (`cli.py`, `pipeline.py`,
`io.py`, `inference.py`, `evaluation.py`, `register.py`, `evaluators/`, `inference_strategies/`). Nothing in
this project's pipeline uses it, so it is not part of the delivery.
