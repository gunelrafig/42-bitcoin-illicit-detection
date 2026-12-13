#!/bin/bash
#SBATCH --job-name=team42-comparison
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source /data/teams/team19/venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -m pytest tests -q
python -m scripts.complete_experiments
echo "Validation complete. Review every seed before submitting slurm/final_comparison.sh."
