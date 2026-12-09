# nnU-Net Image Segmentation

## Overview

We are exploring nnU-Net v2 as a potential image segmentation model for automated glacier crevasse detection. For initial testing, we used a road segmentation dataset, as roads and glacier crevasses share similar thin, elongated structures.

nnU-Net automatically configures its preprocessing, network architecture, and training settings based on the characteristics of the input dataset.

## Project Location

The training script, datasets, Python environment, and trained model checkpoints are located in the project's shared directory on the UChicago Data Science cluster:

```text
/net/spaces/clinic/schmidt-ai-science/biomedical-models/nnunet-project
```

The project directory is organized as follows:

```text
nnunet-project/
├── .venv/
├── nnUNet_raw/
├── nnUNet_preprocessed/
├── nnUNet_results/
├── presentation_results/
├── pip-cache/
├── train_nnunet.sh
└── nnunet-<job_id>.log
```

Access to the shared directory requires membership in the
`__schmidt-ai-science` group.

## Dataset

For initial model testing, we used a subset of the [Massachusetts Roads Dataset](https://www.kaggle.com/datasets/insaff/massachusetts-roads-dataset).

Our experiment used 20 image-mask pairs, divided into:

- 16 training images
- 4 validation images

The dataset was converted to the nnU-Net format and assigned dataset ID `121`. The experiment uses fold 0 of nnU-Net's cross-validation configuration.

### Prepared Dataset

The prepared dataset is available on the cluster at:

```text
/net/spaces/clinic/schmidt-ai-science/biomedical-models/nnunet-project/nnUNet_raw/Dataset121_RoadSegmentationSmall
```

Teammates with access to the shared project directory can use this dataset directly without downloading or converting the original images.

The dataset follows the nnU-Net directory structure:

```text
Dataset121_RoadSegmentationSmall/
├── dataset.json
├── imagesTr/
│   ├── img-1000_0000.png
│   └── ...
└── labelsTr/
    ├── img-1000.png
    └── ...
```

### Selected Images

The following 20 image IDs and their corresponding segmentation masks were used:

```text
100, 101, 1000, 1002, 1003,
1004, 1005, 1006, 1007, 1008,
1009, 1014, 1015, 1016, 1017,
1019, 1020, 1021, 1022, 1025
```

The training and validation assignments are stored in:

```text
nnUNet_preprocessed/Dataset121_RoadSegmentationSmall/splits_final.json
```

### Recreating the Dataset

If the prepared dataset is unavailable, download the original Massachusetts Roads Dataset and recreate the nnU-Net dataset using the following format:

1. Select the 20 images listed above and their corresponding road segmentation masks.
2. Create a directory named `Dataset121_RoadSegmentationSmall` inside `nnUNet_raw/`, with two subdirectories: `imagesTr/` and `labelsTr/`.
3. Convert the input images to RGB PNG files and save them in `imagesTr/`.
4. Convert the segmentation masks to single-channel PNG files with binary pixel values:
   - `0`: Background
   - `1`: Road
5. Ensure that each input image and its corresponding mask have matching spatial dimensions.
6. Rename the files according to the nnU-Net naming convention:
   - Input image: `img-<ID>_0000.png`
   - Segmentation mask: `img-<ID>.png`
7. Create a `dataset.json` file in the dataset directory with the following configuration:

```json
{
  "channel_names": {
    "0": "R",
    "1": "G",
    "2": "B"
  },
  "labels": {
    "background": 0,
    "road": 1
  },
  "numTraining": 20,
  "file_ending": ".png"
}
```

All 20 image-mask pairs are stored in `imagesTr/` and `labelsTr/`.
The training and validation split is handled separately by nnU-Net.

To reproduce the original split, reuse the existing `splits_final.json`
file when available.

## 1. Connect to the Cluster

Connect to the UChicago Data Science cluster:

```bash
ssh <CNetID>@login.ds.uchicago.edu
```

Navigate to the shared project directory:

```bash
cd /net/spaces/clinic/schmidt-ai-science/biomedical-models/nnunet-project
```

If you encounter a permission error, verify your group membership:

```bash
groups
```

You should see `__schmidt-ai-science` in the output. If you do not have
access, contact the DSI cluster administrators.

## 2. Environment Setup

The existing Python virtual environment is available in the shared
project directory.

The environment used for this experiment is:

| Dependency | Version |
| --- | --- |
| Python | 3.12.3 |
| nnU-Net | 2.8.1 |

### Dependencies

The `requirements.txt` file in `models/nnunet/` records the pinned
Python dependencies from the original nnU-Net training environment,
including nnU-Net v2, PyTorch, image processing libraries, and
CUDA-related packages.

Install these dependencies when recreating the training environment
from scratch. Users working with the existing shared virtual
environment do not need to reinstall them.

The dependencies are intended for a Linux-based NVIDIA GPU
environment and may not be compatible with macOS or CPU-only machines.

### Using the Shared Environment

From the project directory, activate the existing environment:

```bash
source .venv/bin/activate
```

### Using a Personal Virtual Environment

If the shared environment is unavailable, create a personal virtual
environment in your home directory:

```bash
python3 -m venv "$HOME/nnunet-venv"
source "$HOME/nnunet-venv/bin/activate"
pip install -r /path/to/clinic-2026-glaciers/models/nnunet/requirements.txt
```
Replace /path/to/clinic-2026-glaciers with the location of your cloned repository. Use Python 3.12 to match the original training environment.

By default, `train_nnunet.sh` activates the shared virtual environment.
To use your personal environment, create a copy of the training script
from the shared project directory:

```bash
cp train_nnunet.sh "$HOME/train_nnunet.sh"
```

In your personal copy, replace:

```bash
source .venv/bin/activate
```

with:

```bash
source "$HOME/nnunet-venv/bin/activate"
```

Submit the modified script from the project directory:

```bash
sbatch "$HOME/train_nnunet.sh"
```

Do not modify the original shared training script. The personal copy
still uses the shared dataset and results directories. Follow the
checkpoint precautions in Section 4 before submitting a job.

### Using Conda

Alternatively, users can recreate the training environment using
the provided `environment.yml` and `requirements.txt` files.

From the repository root:

```bash
cd models/nnunet
conda env create -f environment.yml
conda activate nnunet
```

This configuration targets the Python version and pinned dependencies
used in the original Linux-based GPU training environment.

### Environment Variables

Set the environment variables required by nnU-Net from the project
directory:

```bash
export nnUNet_raw="$PWD/nnUNet_raw"
export nnUNet_preprocessed="$PWD/nnUNet_preprocessed"
export nnUNet_results="$PWD/nnUNet_results"
```

These variables are automatically configured by the training script.
They must be set manually when running preprocessing or inference
commands directly.

## 3. Data Preprocessing

Dataset 121 has already been preprocessed. The preprocessed data is
available at:

```text
/net/spaces/clinic/schmidt-ai-science/biomedical-models/nnunet-project/nnUNet_preprocessed/Dataset121_RoadSegmentationSmall
```

This directory contains the dataset fingerprint, preprocessing plans,
preprocessed images, ground-truth segmentations, and cross-validation
splits.

Before training on a newly prepared dataset, run:

```bash
nnUNetv2_plan_and_preprocess -d 121 --verify_dataset_integrity
```

This command analyzes the dataset, verifies its integrity, and
automatically determines the appropriate preprocessing and model
configuration settings.

If using the existing preprocessed Dataset 121, this step can be skipped.

## 4. Model Training

The SLURM training script is available at:

```text
/net/spaces/clinic/schmidt-ai-science/biomedical-models/nnunet-project/train_nnunet.sh
```

The current training configuration is:

| Parameter | Configuration |
| --- | --- |
| Dataset ID | 121 |
| Model configuration | 2D |
| Cross-validation fold | 0 |
| Partition | general |
| GPU | 1 NVIDIA A40 |
| CPUs | 4 |
| Memory | 24 GB |
| Time limit | 4 hours |

### Submit the Training Job

Run the following commands on the cluster:

```bash
cd /net/spaces/clinic/schmidt-ai-science/biomedical-models/nnunet-project

sbatch train_nnunet.sh
```

The script automatically activates the existing virtual environment,
configures the required environment variables, checks GPU availability,
and runs the following training command:

```bash
nnUNetv2_train 121 2d 0 -device cuda --c
```

### Resume Training or Train from Scratch

The `--c` flag allows nnU-Net to continue training from an existing
checkpoint. The current script is configured to resume training.

If the existing model has already completed training, submitting the
script again may not perform additional training.

To reproduce the experiment from scratch:

1. Create a separate copy of `train_nnunet.sh`.
2. Update the `nnUNet_results` environment variable inside the copied
   script to point to a new results directory.
3. Remove the `--c` flag so that the training command becomes:

   ```bash
   nnUNetv2_train 121 2d 0 -device cuda
   ```

4. Submit the modified script using `sbatch`.

Using a separate results directory prevents the existing shared model
checkpoints from being overwritten.

## 5. Monitor Training

Check the status of submitted jobs:

```bash
squeue -u "$USER"
```

Monitor the training log:

```bash
tail -f nnunet-<job_id>.log
```

Replace `<job_id>` with the job ID returned by `sbatch`.

Cancel a job if needed:

```bash
scancel <job_id>
```

### Training Results and Checkpoints

Model checkpoints, training logs, and validation results are saved in
the nnU-Net results directory.

The trained model for Dataset 121, fold 0, is available at:

```text
/net/spaces/clinic/schmidt-ai-science/biomedical-models/nnunet-project/nnUNet_results/Dataset121_RoadSegmentationSmall/nnUNetTrainer__nnUNetPlans__2d/fold_0/
```

The available model checkpoints are:

- `checkpoint_best.pth`: Best model checkpoint selected during training.
- `checkpoint_final.pth`: Final model checkpoint saved at the end of
  training.

These checkpoints can be used for inference without retraining the model.

## 6. Model Inference

Once training is complete, the trained model can be used to generate
segmentation masks for unseen images.

Prepare the input images as RGB PNG files following the nnU-Net naming
convention:

```text
img-<ID>_0000.png
```

Activate the virtual environment and set the nnU-Net environment
variables as described in Section 2.

Run the following command within a GPU allocation:

```bash
nnUNetv2_predict \
    -i <input_directory> \
    -o <output_directory> \
    -d 121 \
    -c 2d \
    -f 0 \
    -chk checkpoint_final.pth \
    -device cuda
```

Replace the input and output directories with the appropriate paths.

To use the best model checkpoint instead of the final checkpoint,
replace `checkpoint_final.pth` with `checkpoint_best.pth`.

## 7. Applying nnU-Net to Glacier Images

The existing environment and scripts can be reused for future glacier
segmentation experiments.

To train nnU-Net on our glacier dataset:

1. Convert the NISAR image tiles and corresponding annotation masks into
   the nnU-Net dataset format.
2. Assign a new dataset ID and create the corresponding `dataset.json`
   with the appropriate input channels and segmentation labels.
3. Configure spatially separated training, validation, and test sets to
   prevent data leakage.
4. Run data preprocessing using the new dataset ID.
5. Create a copy of the training script and update the dataset ID and
   training configuration as needed.
6. Submit the training job.
7. Evaluate model performance on held-out glacier images.

The road segmentation experiment serves as an initial test of the
nnU-Net training and inference pipeline before applying it to glacier
crevasse detection.

## References

- [nnU-Net GitHub Repository](https://github.com/MIC-DKFZ/nnUNet)
- [nnU-Net Documentation](https://github.com/MIC-DKFZ/nnUNet/tree/master/documentation)
- [nnU-Net Dataset Format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md)
- [Massachusetts Roads Dataset](https://www.kaggle.com/datasets/insaff/massachusetts-roads-dataset)
