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

`pytest` also collects three test files that sit next to the code they test, outside this folder (see the last
rows of the table).

## What each file tests

| Test file | It tests | Area |
| --- | --- | --- |
| [`test_run_pipeline.py`](test_run_pipeline.py) | [`scripts/run_pipeline.py`](../scripts/run_pipeline.py): the settings, the run folder name, the options given to each step, and that the pipeline stops with a clear message when a step fails. | Pipeline |
| [`test_tile_split.py`](test_tile_split.py) | [`src/utils/tile_split.py`](../src/utils/tile_split.py): the checkerboard of blocks, the gap between train and test, the bounding box and the date filter. | Pipeline |
| [`test_enhancement_methods.py`](test_enhancement_methods.py) | [`scripts/enhance.py`](../scripts/enhance.py) through `enhance_frame`: each of the four methods on a small made-up frame gives the same result with several chunks as with one, invalid pixels stay empty and the metadata is kept. Also the high-pass and CLAHE functions and the error for an unknown method. | Augmentation |
| [`test_image_enhancement.py`](test_image_enhancement.py) | [`black_tophat.py`](../src/utils/inference_strategies/black_tophat.py) and [`unsharp_mask.py`](../src/utils/inference_strategies/unsharp_mask.py): the output keeps the image size, and invalid radius, negative amount and non-2D images are rejected. | Augmentation |
| [`test_nisar_preprocessing.py`](test_nisar_preprocessing.py) | [`nisar_preprocessing.py`](../src/utils/inference_strategies/nisar_preprocessing.py) on a small made-up HDF5 file: backscatter becomes dB, invalid and masked pixels become NaN, and bad tile coordinates or sizes are rejected. | Augmentation |
| [`test_nisar_integration.py`](test_nisar_integration.py) | The tile-level scripts [`run_black_tophat.py`](../scripts/run_black_tophat.py) and [`run_unsharp_mask.py`](../scripts/run_unsharp_mask.py): the expected PNG files are saved, all-invalid tiles are skipped and invalid pixels stay NaN. | Augmentation |
| [`test_full_frame_enhancement.py`](test_full_frame_enhancement.py) | [`full_frame_enhancement.py`](../src/utils/inference_strategies/full_frame_enhancement.py) with black top-hat and unsharp: chunked output equals single-chunk output and the metadata is kept. | Augmentation |
| [`test_assign_tiles.py`](test_assign_tiles.py) | [`labelstudio/assign_tiles.py`](../labelstudio/assign_tiles.py): the same seed gives the same assignment, every tile goes to different people, workloads are balanced, tiers are nested. | Label Studio |
| [`test_assign_tiles_split_csv.py`](test_assign_tiles_split_csv.py) | The `--split-csv` and `--augmentation` options of `assign_tiles.py`: which tiles are read from the split and from the augmented frames. | Label Studio |
| [`test_setup_assignments.py`](test_setup_assignments.py) | [`labelstudio/load_tasks.py`](../labelstudio/load_tasks.py) (run by `setup.sh`): which tasks are loaded for each person and tier, re-runs without duplicates, and work already done is never deleted. It calls `load_tasks.main()` directly against small fakes of the Label Studio and tile server APIs. | Label Studio |
| [`test_stack_plot.py`](test_stack_plot.py) | [`src/utils/stack_plot.py`](../src/utils/stack_plot.py): the helpers of the ice movement plot (stack ids, dates). | Figure scripts |
| [`test_plot_split_steps.py`](test_plot_split_steps.py) | [`scripts/plot_split_steps.py`](../scripts/plot_split_steps.py): which stacks are chosen for the sample, the four pictures are written, and the tiles of each split are counted. It uses a fake tile server, and also exercises [`src/utils/plot_split.py`](../src/utils/plot_split.py). | Figure scripts |
| [`test_plot_ice_movement.py`](test_plot_ice_movement.py) | [`scripts/plot_ice_movement.py`](../scripts/plot_ice_movement.py): the options, the clear messages when the stack or the frames are missing, and that the frames are plotted oldest first. | Figure scripts |
| [`test_get_pine_island_box.py`](test_get_pine_island_box.py) | [`boundary_box/pine_island/get_pine_island_box.py`](../boundary_box/pine_island/get_pine_island_box.py): the box holds every polygon, the km values for `--region`, the corner order, clear errors, and that the committed outline gives the box used by the pipeline. | Bounding boxes |
| [`../labelstudio/tileserver/test_tileserver.py`](../labelstudio/tileserver/test_tileserver.py) | The tile server that turns HDF5 frames into PNG tiles. | Label Studio |
| [`../scripts/test_make_mosaic.py`](../scripts/test_make_mosaic.py) | [`scripts/make_mosaic.py`](../scripts/make_mosaic.py). | Figure scripts |
| [`../reproduction/test_pipeline.py`](../reproduction/test_pipeline.py) | The patch cutting and U-Net training code of [`reproduction/`](../reproduction/README.md), on small synthetic inputs (see its README). | Model experiments |

[`../conftest.py`](../conftest.py) is the pytest configuration: when pytest finds no tests (exit status 5), it reports success (exit status 0) instead.

## Not tested yet

`scripts/split_tiles.py` has no test of its own. It reads real frames,
so we check it by running it (see [`scripts/README.md`](../scripts/README.md)).
It is also run as the second step of the pipeline.
