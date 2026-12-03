# Surawy-Stepney crevasse mapping: small-scale reproduction

An early experiment following Surawy-Stepney et al. (2023), "Mapping Antarctic crevasses and their evolution with deep learning applied to satellite radar imagery," *The Cryosphere* 17, 4421–4445, https://doi.org/10.5194/tc-17-4421-2023.

The goal was to learn how the method works before our NISAR data is available. A small U-Net is trained to predict the authors' released fracture map from the released radar backscatter image.

## What this does

1. `make_patches.py` cuts the two continent-sized GeoTIFFs into matching 256×256 patches (radar image plus the authors' fracture score for the same pixels) and records each patch's map position in `index.csv`.
2. `train_unet.py` trains the paper's shallow U-Net on those patches from random weights, with a train/validation split by 500 km geographic block.
3. `plot_predictions.py` saves side-by-side pictures (input, authors' map, prediction) for validation patches, plus a few numbers on how well the prediction separates crevasse pixels from background.
4. `evaluate_roc.py` scores a checkpoint without a fixed cut-off (pooled and within-patch ROC AUC, precision/recall/IoU at several cut-offs) and plots the ROC curve and the loss curves.
5. `test_pipeline.py` has tests on small synthetic inputs (see "Tests").

## Setup

The dependencies (`numpy`, `matplotlib`, `rasterio`, `torch`, and `pytest` in the dev group) are declared in `pyproject.toml`, so the project's normal setup installs everything:

```bash
make run-interactive        # Docker; opens a shell with the environment installed
# or, without Docker:
uv sync
```

Note that on Linux, `torch` from PyPI pulls in the CUDA libraries, so the first install downloads several GB.

### `unet.py` (not in this repository)

`train_unet.py`, `plot_predictions.py`, and `evaluate_roc.py` import the paper's `UNet`. It is the authors' file, so it is not copied here (it is listed in `.gitignore`). To get it:

1. Download the code archive from the paper's Zenodo record, https://doi.org/10.5281/zenodo.8410599, and unzip it. The file is `pub_modules/unet.py` inside the archive. Check the record's license before redistributing it.
2. Remove its two unused imports, `import torchvision.transforms.functional as tf` and `from random import randrange`. Nothing in the file uses them, and without this change it fails unless `torchvision` is installed. From the unzipped folder:

```bash
grep -vE '^(import torchvision|from random import randrange)' pub_modules/unet.py > <path-to-this-repo>/reproduction/unet.py
```

No other change was made. (If you install `torchvision` instead, you can copy the file unchanged.)

## Data

- `202106_backscatter_map.tiff`: Sentinel-1 backscatter in dB, 100 m pixels (about 45,000 × 56,000), a composite for June 2021.
- `202106_fracture_map.tiff`: the authors' fracture score from 0 to 1 on the same grid. It is narrower than the backscatter image, so the scripts crop to the shared area.
- Source: Surawy-Stepney, T. and Hogg, A. E., "Data accompanying the article 'Mapping Antarctic Crevasses and their Evolution with Deep Learning Applied to Satellite Radar Imagery'," Zenodo, https://doi.org/10.5281/zenodo.8296992 (Creative Commons Attribution license). The record describes the fracture and backscatter maps as June 2021 at 100 m, matching the file names. (The paper's data-availability statement says June 2022, which appears to be a typo.)

Everything large lives in the project data directory, `$DATA_DIR`, not in the repository (`/data` inside Docker, where it is already set; otherwise set it as in `.env`). Put the two TIFFs in `$DATA_DIR/reproduction/`. The commands below write the patches, checkpoints, and plots there too.

## Run order

Run these from the `reproduction/` folder:

```bash
D="$DATA_DIR/reproduction"

python make_patches.py \
    --backscatter "$D/202106_backscatter_map.tiff" \
    --fracture    "$D/202106_fracture_map.tiff" \
    --out-dir "$D/patches_2021"

python train_unet.py --patch-dir "$D/patches_2021" --out-dir "$D/run1" \
    --epochs 4 --batch-size 4 --pos-weight 1

python plot_predictions.py --run-dir "$D/run1" --patch-dir "$D/patches_2021"
python evaluate_roc.py     --run-dir "$D/run1" --patch-dir "$D/patches_2021"
```

`plot_predictions.py` saves its pictures in `<run-dir>_plots/` and `evaluate_roc.py` saves `<run-dir>_eval.png`, both next to the run folder. The small files that are kept in the repository (`results/log.csv` and `results/run_gpu100_eval.png`) come from the 100-epoch GPU run described below. If you write outputs inside this folder instead, the `.gitignore` rules keep them out of Git.

## Tests

```bash
pytest reproduction/test_pipeline.py
```

They run in seconds on small synthetic inputs and cover patch generation (shapes, ranges, map positions, cropping to the shared area), invalid-pixel handling (no-data pixels are marked invalid and zeroed, and a patch with no data is skipped), the geographic train/validation split (no shared blocks, reproducible, and refuses a single block), and the masked loss (invalid pixels are ignored, class weights are applied, and the value is correct for simple cases). They do not repeat a training run or test the paper's U-Net.

## What I found

- On CPU, one epoch took roughly 20 to 35 minutes with batch size 4.
- With `--pos-weight 3`, the loss stayed flat over 3 epochs and the mean error rose.
- With `--pos-weight 1`, validation loss fell every epoch over 4 epochs (0.253 to 0.230) and mean error fell (0.117 to 0.086). Recall at the 0.5 threshold stayed at zero, because no predicted probability reached 0.5.
- In the prediction plots (8 validation patches, judged by eye), the network traced some visible cracks and stayed near zero on crevasse-free patches. It also responded to non-crevasse features such as sea ice and bright blocks, and missed fine crevasse fields.
- On a GPU (about 10 seconds per epoch), a 100-epoch run reached its best validation loss at epoch 6 and did not improve afterwards (`results/log.csv`). On the validation patches, the pooled ROC AUC was 0.78 and the mean within-patch AUC was 0.71, both above the 0.5 of random guessing (`results/run_gpu100_eval.png`). At the best cut-off (0.2), precision was 0.18 against 0.05 for random guessing, with recall 0.42 and IoU 0.14. Nothing was predicted at or above 0.4, which is why recall at 0.5 is zero.

## Limitations

- The labels are the authors' model output, not hand-drawn ground truth. A good score would mean "imitates their pipeline," not "finds real crevasses."
- This does not use the paper's bootstrapping, its separate type-A and type-B networks, or 50 m individual acquisitions. It uses one network on a 100 m composite.
- The results come from one mosaic of one month, so the held-out test is for new regions only. Whether it generalizes to other months is untested; the public record only has June 2021, so that check would need more data from the authors.
- Next steps: apply the same evaluation to labeled NISAR tiles.
