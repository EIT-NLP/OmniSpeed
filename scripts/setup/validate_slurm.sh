#!/usr/bin/env bash
# Submit from the checkout root; select partition/account in the sbatch command.
#SBATCH --job-name=omnispeed-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=outputs/environment/slurm-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the checkout root}"
eval "$("${CONDA_EXE:-conda}" shell.bash hook)"
conda activate "${1:-OmniSpeed}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
hostname
python -m pip check
# Retain the CUDA_VISIBLE_DEVICES set by Slurm.
python scripts/diagnostics/validate_environment.py --cuda
