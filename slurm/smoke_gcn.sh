#!/bin/bash
#SBATCH --job-name=team42-gcn-smoke
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source /data/teams/team19/venv/bin/activate

nvidia-smi

python -m scripts.train \
    --model gcn \
    --features local \
    --seed 42 \
    --epochs 5 \
    --patience 20 \
    --output "outputs/gcn-smoke-${SLURM_JOB_ID}"
