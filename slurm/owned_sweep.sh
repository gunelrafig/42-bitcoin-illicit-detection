#!/bin/bash
#SBATCH --job-name=team42-owned
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source /data/teams/team19/venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Owned training is validation-only; final scoring uses the complete team matrix.
if [[ "${FINAL_TEST:-0}" == "1" ]]; then
    echo "Use slurm/final_comparison.sh after reviewing the complete validation matrix." >&2
    exit 2
fi
python -m scripts.run_suite --suite neural --models mlp gcn \
    --root "${DATA_ROOT:-data/elliptic}" --runs "${RUNS:-runs}" --device cuda
python -m src.plots --runs "${RUNS:-runs}" --output report/figures
