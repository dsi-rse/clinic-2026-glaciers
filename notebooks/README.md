# Notebooks

Two short notebooks that show how the image enhancement methods behave on NISAR tiles. They import the filters
from [`src/utils/inference_strategies/`](../src/utils/README.md) and do not define their own. Start them with
`make run-notebooks` (the repository is mounted at `/project`).

| Notebook | Purpose |
| --- | --- |
| [`black_tophat_walkthrough.ipynb`](black_tophat_walkthrough.ipynb) | Shows the morphological black top-hat on two tiles and compares the radii 2, 4, 8, 16 and 32 to choose one. |
| [`unsharp_mask_walkthrough.ipynb`](unsharp_mask_walkthrough.ipynb) | Shows unsharp masking on two tiles and compares several radii and amounts to choose them. |

Both read one NISAR frame from `DATA_DIR`. The frame must be available offline in Box (right-click, Make
Available Offline) before you run them. To run the same methods on whole frames, use
[`scripts/enhance.py`](../scripts/README.md#enhancepy).
