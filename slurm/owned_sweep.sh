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

# Opt in explicitly with sbatch --export=ALL,FINAL_TEST=1 ... for the final frozen suite.
extra=()
if [[ "${FINAL_TEST:-0}" == "1" ]]; then extra+=(--final-test); fi
python -m scripts.run_suite --suite neural --models mlp gcn \
    --root "${DATA_ROOT:-data/elliptic}" --runs "${RUNS:-runs}" --device cuda "${extra[@]}"
python -m src.plots --runs "${RUNS:-runs}" --output report/figures
