#!/bin/bash
# Graph study, part 2 of 2: the one test evaluation, after the validation results
# are reviewed and study/selected.json is frozen. Retrains every frozen
# configuration with the same seeds, scores test steps 35-49 once, then runs the
# rolling retrain for the headline models. Resumable like part 1.
#SBATCH --job-name=team42-graph-study-final
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
source /data/teams/team19/venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
test -f study/selected.json || { echo "Run slurm/graph_study_validation.sh first"; exit 1; }
nvidia-smi -L
python -m scripts.graph_study --phase final rolling
python -m scripts.graph_study_report --out study
echo "Done: study/RESULTS.md now has test and rolling sections."
