#!/bin/bash
#SBATCH --job-name=fovea
#SBATCH --gres=gpu:1
#SBATCH --output=fovea-%j.log
set -eu
cd "${SLURM_SUBMIT_DIR}"
python -m fovea.experiment "${STAGE:-all}" --config "${CONFIG:-configs/cub.json}"
