# nnU-Net Image Segmentation

## Overview

We are exploring nnU-Net v2 as a potential image segmentation model for automated glacier crevasse detection. For initial testing, we used a road segmentation dataset, as roads and glacier crevasses share similar thin, elongated structures.

nnU-Net automatically configures its preprocessing, network architecture, and training settings based on the characteristics of the input dataset.

## Project Location

The scripts for running nnU-Net, the datasets, and the Python environment are located in the project's directory on the UChicago Data Science cluster.

## Dataset

For initial model testing, we used a subset of the [Massachusetts Roads Dataset](https://www.kaggle.com/datasets/insaff/massachusetts-roads-dataset).

Our experiment used 20 images:

- 16 training images
- 4 evaluation images

The dataset was converted to the nnU-Net format and assigned dataset ID `121`.

## 1. Connect to the Cluster

Connect to the UChicago Data Science cluster:

```bash
ssh <CNetID>@login.ds.uchicago.edu
```

Navigate to the project directory.

## 2. Environment Setup

If the Python virtual environment already exists, activate it:

```bash
source .venv/bin/activate
```

Otherwise, create a new virtual environment and install the required
dependencies using the requirements file provided with the project:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set the environment variables required by nnU-Net:

```bash
export nnUNet_raw="$PWD/nnUNet_raw"
export nnUNet_preprocessed="$PWD/nnUNet_preprocessed"
export nnUNet_results="$PWD/nnUNet_results"
```

## 3. Data Preprocessing

Before training on a new dataset, run:

```bash
nnUNetv2_plan_and_preprocess -d 121 --verify_dataset_integrity
```

This command analyzes the dataset, verifies its integrity, and automatically determines the appropriate preprocessing and model configuration settings.

If the dataset has already been preprocessed, this step can be skipped.

## 4. Model Training

The SLURM scripts for running the model are available in the project folder on the cluster.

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

The main training command is:

```bash
nnUNetv2_train 121 2d 0 -device cuda
```

Submit the corresponding SLURM script.

The script automatically activates the virtual environment, configures the required environment variables, checks GPU availability, and starts model training.

## 5. Monitor Training

Check the status of submitted jobs:

```bash
squeue -u $USER
```

Monitor the training log:

```bash
tail -f nnunet-<job_id>.log
```

Cancel a job if needed:

```bash
scancel <job_id>
```

Model checkpoints, training logs, and validation results are saved in the nnU-Net results directory.

## 6. Model Inference

Once training is complete, the trained model can be used to generate segmentation masks for unseen images.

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

## 7. Applying nnU-Net to Glacier Images

The existing environment and scripts can be reused for future glacier segmentation experiments.

To train nnU-Net on our glacier dataset:

1. Convert the NISAR image tiles and corresponding annotation masks into the nnU-Net dataset format.
2. Assign a new dataset ID and create the corresponding `dataset.json`.
3. Configure spatially separated training, validation, and test sets to prevent data leakage.
4. Run data preprocessing.
5. Update the dataset ID in the training script.
6. Submit the training job.
7. Evaluate model performance on held-out glacier images.

## References

- [nnU-Net GitHub Repository](https://github.com/MIC-DKFZ/nnUNet)
- [nnU-Net Documentation](https://github.com/MIC-DKFZ/nnUNet/tree/master/documentation)
- [Massachusetts Roads Dataset](https://www.kaggle.com/datasets/insaff/massachusetts-roads-dataset)
