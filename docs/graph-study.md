# Graph study: does the transaction graph add anything?

Owner: Nazrin Burziyeva. Code: `src/graph_features.py`, `src/study.py`, `scripts/graph_study.py`,
`scripts/graph_study_report.py`, `tests/test_graph_study.py`, `slurm/graph_study_*.sh`.

## Why this study

The regularisation runs (dropout 0.5, weight decay 1e-4/1e-3) changed almost nothing. The run logs show why:
most neural runs had their best epoch at 196–200 of 200 (still improving: **underfitting**), and the runs that
early-stopped did so at epochs 11–29, before they had learned (patience 20 fired on a noisy start).
Learning rate 1e-3 for 200 full-batch epochs is only 200 weight updates. Regularisation cannot fix a model
that has not fit yet. The drop after step 43 is a separate effect (the dark-market shutdown), not overfitting.

## What it runs

| Phase | What | Runs (3 seeds) | Reads test? |
|---|---|---|---|
| `recipe` | MLP, GCN, GraphSAGE, GAT × local/all × 5 training recipes | 120 | no |
| `edges` | GCN, GraphSAGE, GAT × local/all × 6 edge views (+ MLP) with each model's selected recipe | 114 | no |
| `features` | LR, RF, MLP × local/all × 8 feature variants (graph columns, GNN embeddings, controls) | 144 | no |
| `final` | Retrains every frozen configuration and scores test steps 35–49 once | 282 | **yes** |
| `rolling` | Rolling retrain (train 1..t−6, validate t−5..t−1, score t) for 5 headline models | 225 | **yes** |

**Time.** Measured on an RTX 4060 laptop GPU, one full-length run takes 8–27 s with early stopping
(GCN 27 s, GAT 14 s, both-directions GraphSAGE 8 s). Estimated totals: part 1 (recipe, edges, features)
about 2–2.5 h, part 2 (final, rolling) about 2.5–3 h. A 2g.20gb slice is 2/7 of an A100 and should be
of the same order; queue waiting time comes on top and cannot be predicted. Each part fits the 8 h job limit
and resumes if stopped. Together they use about 5–6 of the team's 145 GPU hours.

Recipes, edge views and feature variants are defined in `RESULTS.md` (generated) and in the code docstrings.
Selections are fixed rules on **validation PR-AUC** and are written to `study/selected.json` before any test run:

- one recipe per neural model: best mean over local/all and the three seeds;
- one embedding GNN per feature set: best GNN and true-graph edge view (real, directed, reversed, bidir).

Every run writes `config.json` (every setting, in words and numbers), `metrics.json` (train, validation and,
in `final`/`rolling`, test: F1, precision, recall, PR-AUC, P@50/100/200/500, Brier, ECE, threshold, best epoch,
epochs run), `per_timestep.csv` and, for neural models, `curve.csv.gz` (train and validation loss, PR-AUC, F1
per epoch). `scripts/graph_study_report.py` turns them into `study/tables/*.csv`, `study/figures/*.png` and
`study/RESULTS.md`, so no number is typed by hand.

## Running on the AI Academy server

Access details (VPN config, workspace link with token) are in `team19/`, which Git ignores. Do not paste the
token anywhere else.

1. **VPN:** WireGuard → *Import tunnel from file* → `team19/team19.conf` → *Activate*.
2. **Workspace:** open the link in `team19/README-team19.md` in a browser; then *File → New → Terminal*.
3. **Code:**
   ```bash
   cd /data/teams/team19/42-bitcoin-illicit-detection
   git fetch origin && git switch nazrin/graph-study && git pull
   source /data/teams/team19/venv/bin/activate
   python -c "import torch, torch_geometric; print(torch.__version__, torch_geometric.__version__)"
   ```
   The data must already be in `data/elliptic` (it is, if `make data` or an earlier run used this folder).
4. **15-minute check on the debug slice** (few epochs; uses stand-in splits, so it never reads test labels):
   ```bash
   srun --gres=gpu:1g.20gb:1 --time=00:15:00 python -m scripts.graph_study --smoke --seeds 42 --phase recipe
   ```
5. **Tell the team** you are taking the fast slice, then submit part 1 (validation only):
   ```bash
   sbatch slurm/graph_study_validation.sh
   squeue --me
   tail -f logs/team42-graph-study-val-<JOBID>.out
   ```
   If the job reaches its 8-hour limit, submit the same command again: finished runs are skipped.
   To stop it: `scancel <JOBID>`. Never `scancel -u $USER` (cancels the whole team's jobs).
6. **Review** `study/RESULTS.md` and the figures. Only then submit part 2 (the one test evaluation):
   ```bash
   sbatch slurm/graph_study_final.sh
   ```
7. **Save the results:** the server folder is not backed up. Commit `study/` (configs, metrics, per-step files,
   curves, tables, figures; no checkpoints are written) and push the branch.

## Running locally

```bash
python -m pytest tests/test_graph_study.py -q
python -m scripts.graph_study --smoke --seeds 42 --phase recipe edges features final rolling   # pipeline check
python -m scripts.graph_study --phase recipe edges features      # validation only
python -m scripts.graph_study_report --out study
python -m scripts.graph_study --phase final rolling              # after review: the one test evaluation
python -m scripts.graph_study_report --out study
```

## Reproducibility notes

- Seeds 42, 43, 44 for everything (model initialisation, edge shuffling, Random Forest, logistic regression).
- Graph message passing on a GPU uses atomic additions, so two runs with the same seed can differ in the last
  digits. The `final` phase retrains each configuration; its validation numbers are stored next to the test
  numbers, so any difference from the `edges`/`features` phase is visible.
- Out-of-fold embeddings: train steps 1–29 are split into 5 contiguous groups; each group is embedded by a GNN
  trained without it. No edge crosses time steps, so a held-out group is fully unseen.
- Graph columns (structure, 2-hop chain means) use edges only, never labels, so they exist at test time too.
