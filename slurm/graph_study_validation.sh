#!/bin/bash
# Graph study, part 1 of 2: validation only (test labels are never read).
# Phases recipe -> edges -> features, then the report. Resumable: if the job hits
# its time limit, submit it again and finished runs are skipped.
#SBATCH --job-name=team42-graph-study-val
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
nvidia-smi -L
python -m pytest tests/test_graph_study.py -q
python -m scripts.graph_study --phase recipe edges features
python -m scripts.graph_study_report --out study
echo "Validation phases done. Read study/RESULTS.md before submitting slurm/graph_study_final.sh."
