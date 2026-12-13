# CLAUDE.md — Team 42 (Team 19, section M503)

Project context and rules for anyone (human or AI assistant) working in this repository.
Read this before writing code. If something here conflicts with the course brief, the brief wins.

## 1. Project in one paragraph

**Does the Network Matter? Detecting Illicit Bitcoin Transactions with Graph Neural Networks under Temporal Shift.**
Track 2 (Applied / domain research, anti-money laundering). On the Elliptic Bitcoin dataset we test whether the
transaction graph actually helps detect illicit transactions. We compare non-graph baselines (LR, RF, MLP) with GNNs
(GCN, GraphSAGE, GAT) and a hybrid (GNN embeddings + RF) under a strict temporal split, run ablations that separate
the graph's effect from hand-crafted neighbour features, and study the performance collapse after the dark-market
shutdown at time step 43. Evaluation uses domain metrics: illicit F1, Precision@100, PR-AUC, calibration, per-step F1.

## 2. Research questions

1. **Main:** Do GNNs beat feature-only models on illicit-transaction detection under a temporal split?
2. **Feature ablation:** Does the graph still help when we remove the 72 neighbour-aggregate features (local 93 vs all 165)?
3. **Graph ablation:** Real edges vs randomly shuffled edges vs no edges. If shuffled ≈ real, the model is not using the structure.
4. **Hybrid:** Does adding GNN embeddings to Random Forest help (Weber et al. 2019 "AF + NE")?
5. **Regime shift:** How much does every model drop after step 43, and does rolling retraining recover it?
6. **Domain evaluation:** Precision@100 (analyst review budget), calibration (Brier, ECE), per-step performance.

A negative answer ("the graph does not help") is a valid, reportable result. Never tune toward a desired conclusion.

## 3. Dataset facts

- **Elliptic Data Set** (Weber et al., 2019). Source: Kaggle `ellipticco/elliptic-data-set`; loader: `torch_geometric.datasets.EllipticBitcoinDataset`.
- 203,769 nodes (transactions), 234,355 directed edges (BTC flow: output of tx A spent as input of tx B), 49 time steps (~2 weeks each).
- Labels: 4,545 illicit (≈2%), 42,019 licit (≈21%), rest unknown. Unknown nodes stay in the graph but add no loss.
- Raw features CSV has 167 columns: `txId`, time step, then 165 features = **93 local** (0-based columns 2–94) +
  **72 aggregate** (columns 95–166, one-hop neighbour summaries). Feature names are anonymised.
  Weber et al. call the first 94 columns after `txId` "local" because they count the time step; we never use the
  time step as a feature (test steps are never seen in training), so our local set is 93 (`src.data.N_LOCAL_FEATURES`).
- **No edge features.** Edges only say that money moved; amounts are inside node features.
- No edges cross time steps.
- **Licence: CC BY-NC-ND 4.0.** Never commit raw or processed data to Git. `data/` is in `.gitignore`; README explains the download.

## 4. Experimental protocol (do not break these)

- **Split (temporal, fixed):** train = steps 1–29, validation = 30–34, test = 35–49. Report split sizes.
- **Test set is touched once**, in the final sweep, after configs are frozen. No tuning, threshold choice or model
  selection on test. If you need a number during development, use validation.
- **Inductive setting:** train on the subgraph of train steps; evaluate on later steps.
- **Edges:** `load_graphs()` returns raw directed edges; every script calls `src.data.prepare_edges(graph, mode, seed)`.
  `real` and `shuffled` edges are made undirected (shuffling happens first, on directed edges), `none` removes them.
- **F1 threshold:** chosen to maximise F1 on validation (`src.metrics.select_threshold`), then applied unchanged to
  test. Same rule for every model.
- **Class imbalance:** class-weighted loss (GNN/MLP) or `class_weight="balanced"` (RF/LR). Both are the script defaults.
- **Seeds:** every reported number is mean ± std over 3 seeds: 42, 43, 44 (`src.reproducibility.DEFAULT_SEEDS`).
- **Precision@k:** rank labelled test nodes only (unknowns have no ground truth); report k = 50, 100, 200, 500 and the
  random baseline (illicit share among labelled test nodes). Per-step version uses P@20 (`src.metrics.PER_STEP_K`).
- **Rolling retrain** (Nazrin's module, `src/shift.py`) is a separate, clearly labelled protocol. To score test step t
  (35–49): train on steps 1…t−6; early-stop and choose the threshold (`select_threshold`) on the window t−5…t−1;
  score step t once. At t = 35 this is exactly the static split, so the first rolling run uses the same split and settings as the static run.
  Seed control alone does not guarantee bitwise equality in GPU graph training;
  record observed numerical differences rather than promising exact equality.
  A step is never trained, early-stopped or thresholded on its own labels. Report PR-AUC and P@k next to F1 (few
  illicit cases after step 43 make the threshold noisy). New labels reach training 5 steps late: state this as a
  limitation. Report it in its own table, never mixed with the static result. Only `src/shift.py` uses this rule.
- **Hybrid model:** GNN is trained, early-stopped and frozen first; RF is then trained on `[x_v ; h_v]`. Beware
  overfit train-node embeddings; prefer out-of-fold embeddings if time allows; always compare against RF on `x_v` alone.

## 5. Ownership

Every member owns at least one model and one experiment/evaluation module, and must be able to explain the whole system.

| Member | Models | Experiment / evaluation | Main files |
| --- | --- | --- | --- |
| Gerayzade, Gunel | GCN, MLP baseline | Data pipeline, shared training loop, reproducibility, demo | `src/data.py`, `src/training.py`, `src/checkpoint.py`, `scripts/train.py`, `MLP`/`GCN` in `src/models.py`, `Makefile`, `app/` |
| Gorchuyeva, Xeyransa | GraphSAGE, LR and RF baselines | Edge-shuffle ablation, clean-checkout reproduction test | `SAGE` in `src/models.py`, `scripts/train_baselines.py`, `prepare_edges` in `src/data.py` |
| Afandiyeva, Jale | GAT | Feature ablation (local vs all), calibration | `GAT` in `src/models.py`, calibration parts of `src/metrics.py` (Brier, ECE, reliability diagram) |
| Burziyeva, Nazrin (contact) | Hybrid (GNN embeddings + RF) | Regime shift at t = 43, rolling retrain, Precision@k, per-step evaluation | `src/hybrid.py`, `src/shift.py`, ranking and per-step parts of `src/metrics.py`, `notebooks/01_eda.ipynb` |

Name spellings in the course team sheet differ slightly (Gereyzade, Efendiyeva). Use the official spelling
in the report and contribution report.

## 6. Repository structure

Target layout for `v1.0-final`; some of these files do not exist yet.

```
team-42/
|-- CLAUDE.md
|-- README.md              # setup, data download, `make reproduce`
|-- requirements-server.txt # pinned server environment (pip freeze); a requirements.txt is still due (§12)
|-- Makefile               # make data | baselines | sweep | shift | plots | reproduce
|-- .gitignore             # data/, checkpoints/, outputs/, logs/; must also ignore *.pt and *.joblib (§7)
|-- src/
|   |-- data.py            # load Elliptic, temporal split, feature subset (local/all), prepare_edges (real/shuffled/none)
|   |-- models.py          # MLP, GCN, SAGE, GAT; forward(x, edge_index, return_emb=False)
|   |-- training.py        # shared full-batch training loop, early stopping, predict_labelled
|   |-- checkpoint.py      # resumable checkpoints
|   |-- reproducibility.py # seeds
|   |-- metrics.py         # F1, PR-AUC, P@k, Brier, ECE, val-threshold selection, per-step metrics
|   |-- hybrid.py          # GNN embeddings + RF
|   |-- shift.py           # pre/post step-43 analysis, rolling retrain
|   `-- plots.py           # all report figures, built only from runs/
|-- scripts/
|   |-- train.py           # single entry point for all neural models
|   |-- train_baselines.py # LR, RF (sklearn)
|   `-- check_*.py         # data and training sanity checks
|-- slurm/                 # smoke_*.sh now; sweep.sh, baselines.sh, shift.sh planned
|-- runs/                  # one folder per run: config.json, metrics.json, per_timestep.csv (committed)
|-- app/                   # demo: risk score + transaction neighbourhood (Gradio + pyvis)
|-- notebooks/             # exploration only; never the source of a model result
|-- report/                # IEEE .tex + report.pdf
|-- presentation/          # presentation.pdf, figures/ (slide images)
`-- contribution_report.pdf
```

## 7. Shared interfaces

These are the agreed interfaces. The shared training path supports `N_LOCAL_FEATURES`,
`prepare_edges`, `predict_labelled`, `return_emb`, class weights by default, `--final-test`
and `config.json`. GAT, hybrid, rolling-retrain and calibration modules are available.
`app/` provides the validation-only checkpoint demo. `make` targets and pinned
core/demo/development requirements are provided for reproducible execution.

- Training command (neural models):
  `python -m scripts.train --model {mlp,gcn,sage,gat} --features {local,all} --edges {real,shuffled,none} --seed N --output runs/<name>`
- Baselines: `python -m scripts.train_baselines --model {lr,rf} --features {local,all} --seed N --output runs/<name>`
- `--final-test` adds test metrics. Use it only in the final, frozen sweep.
- Every run writes to `runs/<model>_<features>_<edges>_s<seed>/` (baselines have no edges: `runs/<model>_<features>_s<seed>/`):
  - `config.json` (all hyperparameters; JSON so no extra dependency is needed)
  - `metrics.json` (val and, in the final sweep, test: F1, PR-AUC, P@k, Brier, ECE, chosen threshold)
  - `per_timestep.csv` (split, step, n_labelled, n_illicit, illicit_f1, precision_at_20)
- Commit those three files; checkpoints (`*.pt`, `*.joblib`) stay out of Git (see `.gitignore`).
- All model results (tables and figures in the report and slides) are generated from `runs/` by `src/plots.py`.
  No hand-typed numbers. Descriptive dataset figures (EDA) may come from `notebooks/01_eda.ipynb`.
- Models expose `forward(x, edge_index, return_emb=False)`; `return_emb=True` returns the last hidden layer (used by hybrid).
- `src.training.predict_labelled(model, graph)` returns labels, illicit probabilities and time steps of labelled nodes;
  every script passes these to `src.metrics` so all models are scored by the same code.

## 8. Commands (owner: Gunel)

```
make data        # download/prepare Elliptic into data/ (not committed)
make baselines   # LR + RF, all feature sets, 3 seeds
make sweep       # all neural models x features x edges x 3 seeds (includes both ablations: RQ2 features, RQ3 edges)
make shift       # rolling retrain experiment
make plots       # rebuild every figure and table from runs/
make reproduce   # headline table from a clean checkout (must work for any team member)
```

## 9. Server (AI Academy GPU environment)

- JupyterLab is for writing code only: 6 GB RAM, 1 CPU, **no GPU**. All training goes through Slurm.
- Install once: `pip install torch --index-url https://download.pytorch.org/whl/cu128`, then
  `pip install torch_geometric scikit-learn pandas`. The default torch build fails ("driver too old").
- Fast slice: `#SBATCH --gres=gpu:2g.20gb:1`. Debug slice (tests < 30 min): `--gres=gpu:1g.20gb:1`.
- The team may run **one fast-slice job at a time** and have at most 8 jobs queued. Bundle many small runs into one
  `sbatch` sweep job. Tell the team before submitting.
- One shared Slurm account: **never run `scancel -u $USER`** (cancels everyone's jobs). Use `scancel JOBID`.
- RF jobs: `--cpus-per-task=8 --mem=32G`.
- Max job length 8 h; GPU budget 145 h. Our full plan needs only a few hours; the real constraint is the queue.
- `/data/teams/team19` is shared and **not backed up**: push code to GitHub and copy `runs/` off the server.

## 10. Git workflow

- One branch per module; merge to `main` only through a Pull Request reviewed by another member.
- Commit under your own name, small and often. Contributions are checked against Git history.
- No last-minute code dumps. Code committed hours before the freeze without integration or review does not count.
- Never commit data, checkpoints or secrets (tokens, VPN configs).

## 11. Coding conventions

- Python 3, PyTorch + PyTorch Geometric, scikit-learn. Type hints and short docstrings on public functions.
- Set all seeds (`random`, `numpy`, `torch`, `torch.cuda`) at the start of each run.
- Full-batch training (the graph fits in memory). Early stopping on validation F1. Save the best checkpoint.
- Log metrics to files, not only to the terminal.
- Prototype on a tiny subset first and check the model can overfit it before launching full runs.
- Keep model files small; shared logic (data, metrics, training loop) lives in one place only.

## 12. Deliverables and deadlines

| Date | What |
| --- | --- |
| 7 Dec | All experiments done, results frozen, tag `v0.9-results` |
| 8–16 Dec | Report (IEEE two-column, course template) and slides |
| 17 Dec | Internal deadline: tag `v1.0-final`, PDFs ready |
| **18 Dec, 23:59** | **Code freeze.** Upload exactly `report/report.pdf` and `presentation/presentation.pdf` to Moodle |
| 20 Dec | Defence: 15-minute talk + 10 minutes of individual questions |

Before tagging `v1.0-final`:

- [ ] README with setup, data download and one-command reproduction; pinned `requirements.txt`
- [ ] Tracked runs in `runs/`; seeds fixed; logs and checkpoints saved (checkpoints off the server, not in Git)
- [ ] Baselines present; fixed split; no test leakage; split sizes reported
- [ ] Domain metrics, practical implications and limitations discussed (Track 2)
- [ ] Report: authors as "Surname, Given name" sorted by surname; repo link at the end of the Abstract;
      dataset licence stated; AI assistance disclosed in Tools & Acknowledgements; no template leftovers
- [ ] Slides for a 15-minute, figure-driven talk
- [ ] `contribution_report.pdf` in repo root (Member Name, Module owned, Code, Report Sections, Experiments,
      Slides, Other + a statement from each member), consistent with Git history

## 13. Key references

- Weber et al. 2019, Elliptic dataset and RF vs GCN — arXiv:1908.02591
- Pareja et al. 2020, EvolveGCN (dark-market shutdown at step 43) — arXiv:1902.10191
- Label-GCN — arXiv:2104.02153
- GuiltyWalker — arXiv:2102.05373
- Critical re-evaluation of GNNs on Elliptic under temporal shift (2026) — arXiv:2604.19514
- Elliptic++ (stretch: wallet-level data) — arXiv:2306.06108
- Kipf & Welling 2017 (GCN) — arXiv:1609.02907; Hamilton et al. 2017 (GraphSAGE) — arXiv:1706.02216;
  Veličković et al. 2018 (GAT) — arXiv:1710.10903; Guo et al. 2017 (calibration) — arXiv:1706.04599
