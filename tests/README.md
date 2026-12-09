# `tests/`: the automated tests

The tests use made-up data (small synthetic frames, positions and files). They need no real NISAR frames, no
Box folder, no Docker and no internet, so they run on any computer in about 20 seconds.

## How to run them

```bash
uv run pytest                                   # all the tests of the repo
uv run pytest tests/test_tile_split.py          # one file
uv run pytest -k "augmentation" -q              # only the tests with this word in their name
```

With Docker, start a container with `make run-interactive` and run `pytest` inside it.

`pytest` also collects two test files that sit next to the code they test, outside this folder (see the last two
rows of the table).

## What each file tests

| Test file | It tests | Area |
| --- | --- | --- |
| [`test_run_pipeline.py`](test_run_pipeline.py) | [`scripts/run_pipeline.py`](../scripts/run_pipeline.py): the settings, the run folder name, the options given to each step, and that the pipeline stops with a clear message when a step fails. | Pipeline |
| [`test_tile_split.py`](test_tile_split.py) | [`src/utils/tile_split.py`](../src/utils/tile_split.py): the checkerboard of blocks, the gap between train and test, the bounding box and the date filter. | Pipeline |
| [`test_augmentation.py`](test_augmentation.py) | [`src/utils/augmentation.py`](../src/utils/augmentation.py): the image enhancements (no-data pixels and constant tiles). | Augmentation |
| [`test_enhancement_methods.py`](test_enhancement_methods.py) | [`scripts/enhance.py`](../scripts/enhance.py) through `enhance_frame`: each of the four methods on a small made-up frame gives the same result with several chunks as with one, invalid pixels stay empty and the metadata is kept. Also the high-pass and CLAHE functions and the error for an unknown method. | Augmentation |
| [`test_assign_tiles.py`](test_assign_tiles.py) | [`labelstudio/assign_tiles.py`](../labelstudio/assign_tiles.py): the same seed gives the same assignment, every tile goes to different people, workloads are balanced, tiers are nested. | Label Studio |
| [`test_assign_tiles_split_csv.py`](test_assign_tiles_split_csv.py) | The `--split-csv` and `--augmentation` options of `assign_tiles.py`: which tiles are read from the split and from the augmented frames. | Label Studio |
| [`test_setup_assignments.py`](test_setup_assignments.py) | [`labelstudio/setup.sh`](../labelstudio/setup.sh): which tasks are loaded for each person and tier, re-runs without duplicates, and work already done is never deleted. It runs the real script (through bash) against small fakes of the Label Studio and tile server APIs, so it uses `subprocess`. | Label Studio |
| [`test_stack_plot.py`](test_stack_plot.py) | [`src/utils/stack_plot.py`](../src/utils/stack_plot.py): the helpers of the ice movement plot (stack ids, dates). | Figure scripts |
| [`test_plot_split_steps.py`](test_plot_split_steps.py) | [`scripts/plot_split_steps.py`](../scripts/plot_split_steps.py): which stacks are chosen for the sample, the four pictures are written, and the tiles of each split are counted. It uses a fake tile server, and also exercises [`src/utils/plot_split.py`](../src/utils/plot_split.py). | Figure scripts |
| [`test_plot_ice_movement.py`](test_plot_ice_movement.py) | [`scripts/plot_ice_movement.py`](../scripts/plot_ice_movement.py): the options, the clear messages when the stack or the frames are missing, and that the frames are plotted oldest first. | Figure scripts |
| [`test_get_pine_island_box.py`](test_get_pine_island_box.py) | [`boundary_box/pine_island/get_pine_island_box.py`](../boundary_box/pine_island/get_pine_island_box.py): the box holds every polygon, the km values for `--region`, the corner order, clear errors, and that the committed outline gives the box used by the pipeline. | Bounding boxes |
| [`../labelstudio/tileserver/test_tileserver.py`](../labelstudio/tileserver/test_tileserver.py) | The tile server that turns HDF5 frames into PNG tiles. | Label Studio |
| [`../scripts/test_make_mosaic.py`](../scripts/test_make_mosaic.py) | [`scripts/make_mosaic.py`](../scripts/make_mosaic.py). | Figure scripts |

[`../conftest.py`](../conftest.py) is the pytest configuration: it makes an empty test run count as a pass.

## Not tested yet

`scripts/split_tiles.py` and `scripts/enhance_contrast.py` have no test of their own. They read real frames,
so we check them by running them (see [`scripts/README.md`](../scripts/README.md)).
`split_tiles.py` is also run as the second step of the pipeline.
