#!/bin/bash
#SBATCH --job-name=team42-rolling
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
python -m scripts.run_suite --suite rolling --runs final_runs --final-test
python -m src.shift --runs final_runs --output final_runs/shift_summary.csv
python -m src.plots --runs final_runs --output report/figures
python -m scripts.pack_results --runs final_runs --output "outputs/team42-rolling-${SLURM_JOB_ID}.zip" --checkpoints
