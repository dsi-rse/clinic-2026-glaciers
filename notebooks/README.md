
# Notebooks

Two walkthrough notebooks demonstrate how image enhancement methods behave on NISAR tiles. They import the filters from [`src/utils/inference_strategies/`](../src/utils/README.md) rather than implementing the methods separately. Both notebooks also import shared frame lookup, tile preparation, and plotting helpers from [`notebook_helpers.py`](../src/utils/inference_strategies/notebook_helpers.py).

| Notebook | Purpose |
| --- | --- |
| [`black_tophat_walkthrough.ipynb`](black_tophat_walkthrough.ipynb) | Demonstrates morphological black top-hat enhancement on two tiles and compares radii of 2, 4, 8, 16, and 32. |
| [`unsharp_mask_walkthrough.ipynb`](unsharp_mask_walkthrough.ipynb) | Demonstrates unsharp masking on two tiles and compares different radii and amounts. |

## Data Requirements

Both notebooks read a NISAR HDF5 frame from `DATA_DIR`.

**The required NISAR files must be available offline before running the notebooks.** Files that are only available online through Box may cause file access errors or timeouts.

1. Locate the required NISAR `.h5` file in your local Box folder. The filename is specified in the notebook's configuration cell.
2. Right-click the file and select **Make Available Offline**.
3. Wait for Box to finish downloading the file.
4. Ensure that `DATA_DIR` points to the correct data directory.

NISAR frames can be several gigabytes in size. Ensure sufficient local disk space before downloading. Only the files referenced in the notebooks need to be downloaded, not the entire NISAR dataset.

## Running the Notebooks

From the repository root, run:

```bash
make run-notebooks
```

The repository is mounted at `/project` in the Docker environment.

Alternatively, to run the notebooks locally using VS Code or Jupyter, install the project dependencies:

```bash
uv sync
uv pip install ipykernel
```

Select the repository's `.venv` Python environment as the notebook kernel and run the cells in order. Verify that the data path in the configuration cell matches your local setup.

## Troubleshooting

- **`TimeoutError` or HDF5 file access errors:** Verify that the required NISAR file has been fully downloaded from Box and is available offline.
- **`ModuleNotFoundError`:** Ensure that the notebook is using the correct Python environment with the project dependencies installed.
- **`FileNotFoundError`:** Check `DATA_DIR` and the filename specified in the notebook's configuration cell.

## Full-Frame Enhancement

These notebooks are intended for visual exploration and parameter comparison on individual tiles. To apply the same enhancement methods to entire NISAR frames, use [`scripts/enhance.py`](../scripts/README.md#enhancepy).
