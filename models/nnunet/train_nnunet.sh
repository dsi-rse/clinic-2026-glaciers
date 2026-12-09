#!/bin/bash
#SBATCH --job-name=nnunet-test
#SBATCH --partition=general
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=nnunet-%j.log

set -e

# Project directory containing the nnUNet data and environment.
PROJECT_DIR="${NNUNET_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_DIR"

# Use an active Conda environment or the existing virtual environment.
if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" != "base" ]]; then
    echo "Using Conda environment: $CONDA_DEFAULT_ENV"
else
    source .venv/bin/activate
fi

# Configure plotting and logging.
export MPLCONFIGDIR="/tmp/${USER}-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

# Configure nnUNet directories.
export nnUNet_raw="$PWD/nnUNet_raw"
export nnUNet_preprocessed="$PWD/nnUNet_preprocessed"
export nnUNet_results="${nnUNet_results:-$PWD/nnUNet_results}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

# Verify GPU availability.
echo "Running on $(hostname)"
echo "Project directory: $PWD"
nvidia-smi
python -c 'import torch; print("CUDA available:", torch.cuda.is_available())'

# Train the model. Pass --c when submitting to resume training.
nnUNetv2_train 121 2d 0 -device cuda "$@"
