# 42-bitcoin-illicit-detection
Team 42 — Does the Network Matter? Detecting illicit Bitcoin transactions with graph neural networks under temporal shift.

## Data pipeline

Run commands from the repository root.

```python
from src.data import load_graphs, shuffle_edges
from src.reproducibility import DEFAULT_SEEDS, set_seed

set_seed(DEFAULT_SEEDS[0])
graphs = load_graphs(feature_set="local")

train_graph = graphs["train"]
validation_graph = graphs["validation"]
test_graph = graphs["test"]

shuffled_train = shuffle_edges(train_graph, seed=DEFAULT_SEEDS[0])

```

Use `feature_set="local"` for 93 local features or `"all"` for
all 165 features, including 72 neighborhood aggregates.

### Temporal protocol

- Training: time steps 1–29.
- Validation: time steps 30–34.
- Test: time steps 35–49.

Each period is returned as a separate graph with local node indices.
Original transaction IDs are stored in `graph.tx_id`.
Time steps are stored in `graph.time_step`.

Labels are `0` for licit, `1` for illicit, and `-1` for unknown.
Use `graph.labeled_mask` for supervised loss and metrics.
Unknown nodes may participate in message passing within their period.

Fit preprocessing on training data only.
Select hyperparameters and decision thresholds using validation data.
Reserve test labels for final evaluation.

### Graph ablation

`shuffle_edges(graph, seed)` returns a copy with destinations shuffled
within each time step. It preserves directed in-degree, out-degree
and total edge count.

Shuffling may introduce self-loops and parallel edges.
Document model-specific edge processing and apply it consistently
to the real and shuffled graphs.

Default experimental seeds are `42`, `43`, and `44`.

### Verification

```bash
python -m scripts.check_data
```

### Environment

The Academy server requires the CUDA 12.8 PyTorch build.
Install PyTorch using the server manual before installing
the remaining project dependencies.

Data is downloaded to `data/elliptic/` on first use.
Keep datasets, credentials and generated checkpoints out of Git.

## Team responsibilities

- Gunel — GCN and MLP baseline; shared data pipeline;
  reproducibility setup, including seeds, environment and
  `make reproduce`.
- Xeyransa — GraphSAGE; Logistic Regression and Random Forest;
  edge-shuffle ablation.
- Jale — GAT; feature ablation across all models;
  calibration using Brier score and ECE.
- Nazrin — hybrid model; regime-shift and periodic retraining
  study; Precision@100 and per-time-step evaluation.
- All members: model ownership and interpretation; the completed comparison uses shared fixed defaults;
  report, slides and mutual code review.

The shared pipeline already provides `shuffle_edges()`.
Xeyransa will use it for the graph ablation experiments.

## Initial GPU checks

Both models completed short training runs on an Academy
A100 MIG 2g.20gb allocation using the earlier 94-column local
selection, directed edges and seed 42. These historical smoke
results do not describe the corrected 93-feature, undirected protocol.

| Model | Epochs | Best validation illicit F1 | Peak allocated GiB |
|---|---:|---:|---:|
| MLP | 10 | 0.4696 | 0.168 |
| GCN | 10 | 0.4048 | 0.258 |

These are initial checks, before hyperparameter selection and
multi-seed experiments. Test metrics have not been computed.

The GCN run resumed from epoch 5 and completed epochs 6–10.
CPU checks also confirmed identical histories and weights
between uninterrupted and resumed training.

PyTorch allocated-memory measurements exclude some GPU overhead.

Training verification:

    python -m scripts.check_training

Checkpoint files contain Python and NumPy random states.
Only resume checkpoints from trusted sources.

## Neural training and final evaluation

Run neural training through Slurm on the Academy server. For example,
inside a GPU allocation:

```bash
python -m scripts.train --model gcn --features local --edges real --seed 42 --output runs/gcn_local_real_s42
```

Training loads train and validation graphs only by default. The script
restores the best validation checkpoint, selects a threshold on validation,
and writes `config.json`, `metrics.json` and `per_timestep.csv`.
`predict_labelled` excludes unknown labels from evaluation. All neural
models expose `return_emb=True` for pre-dropout hidden embeddings.

Use `make final` after validation review to score the frozen checkpoints without
refitting. Do not add `--final-test` to static training commands in this workflow.
Use synthetic checks during development rather than scoring real test labels.

Start corrected local-feature experiments in new output directories.
Earlier 94-feature checkpoints and embeddings are incompatible with the
93-feature protocol. `--resume` requires the same saved run configuration,
including the final-test setting.

Synthetic interface and CLI verification (no Elliptic download or test scoring):

```bash
python -m scripts.check_interfaces
```

## Regime shift, rolling retrain and hybrid

Rolling retrain (separate protocol, own table): to score test step t, train on
steps 1..t-6, early-stop and choose the threshold on t-5..t-1, score step t.
At t = 35 this is the static split. Steps from 35 on need `--final-test`;
`--steps 30-34` is a development run that never reads test labels.

```bash
python -m scripts.check_shift
python -m scripts.rolling_retrain --model rf --final-test --output runs/rolling_rf_local_s42
python -m scripts.rolling_retrain --model gcn --final-test --output runs/rolling_gcn_local_real_s42
```

Hybrid (GNN embeddings + Random Forest): train the GNN first with
`scripts.train`, then reuse its run folder. Compare with RF on features alone.

```bash
python -m scripts.train_hybrid --gnn-run runs/gcn_local_real_s42 --output runs/hybrid_gcn_local_real_s42
```

Before/after the step-43 shutdown for every run with test rows:

```bash
python -m src.shift --runs runs --output runs/shift_summary.csv
```

## Figures and results table

All report figures and the results table (mean ± std over seeds) are built only from run folders.
Figures whose runs are missing are skipped, so it also works on a partial sweep:

```bash
python -m src.plots --runs runs --output report/figures
```

## Reproduction and owned training suite

Install the Academy CUDA build before the lean core requirements:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
make check
make data
```

The pinned versions come from the recorded server environment. Optional UI
dependencies are separate: `python -m pip install -r requirements-demo.txt`.
No GPU training should run directly inside the Jupyter container.

The Makefile exposes `data`, `baselines`, `sweep`, `hybrid`, `final`, `shift`,
`plots` and `reproduce`. Default reproduction is validation-only, in a separate
`outputs/reproduction-validation/` directory. Review all seeds before final scoring.
`make shift` uses development steps 30-34 by default.

Gunel's owned matrix is six MLP runs (two feature sets, three seeds) and
18 GCN runs (two feature sets, three edge modes, three seeds). Inspect it
without training:

```bash
python -m scripts.run_suite --suite neural --models mlp gcn --plan-only
mkdir -p logs
squeue --me
sbatch slurm/owned_sweep.sh
```

The owned batch script runs validation only. Complete the full team matrix
and use `slurm/final_comparison.sh` for final scoring after review.
One job bundles the owned matrix, keeping to the team's
single-fast-slice rule. Coordinate shared GPU use before submitting.
The runner saves an immutable plan manifest, reuses complete matching runs,
and resumes interrupted neural runs from `latest.pt`. It rejects incompatible
folders instead of overwriting them. Existing test results are not recomputed.

Run metadata can be backed up without checkpoints or raw data:

```bash
python -m scripts.pack_results --runs runs --output outputs/results-metadata.zip
```

Add `--checkpoints` for an off-server model backup. Keep that archive out of Git.
Commit only run configs, metrics, per-time-step CSVs and plan manifests.

## Transaction review demo

```bash
python -m pip install -r requirements-demo.txt
python -m app.main --runs runs --root data/elliptic --host 127.0.0.1 --port 7860
```

The UI starts even without artifacts, showing an explicit empty state.
Finished static neural/LR/RF run folders must contain config.json,
metrics.json with a validation threshold, and best.pt or model.joblib.
Only trusted project checkpoints are accepted; joblib uses pickle.
The demo loads validation steps 30-34 only and never downloads data itself.
It scores the full prepared validation graph, then displays a limited local
neighbourhood. Ground-truth labels are revealed separately after prediction.
First inference and reused prediction caches are labelled separately.

Mobile-payment and cash-terminal controls illustrate intake into a local
SQLite ledger. They do not transmit a payment. Their illustrative amount
and channel never enter the Bitcoin model, and the score is not presented
as a calibrated probability of criminal activity. This is a research demo,
not a live bank or Bitcoin integration. Do not expose it publicly.

## Frozen comparison without repeated fitting

`scripts.run_suite` now covers neural, baseline, hybrid and rolling suites.
The hybrid suite uses the real-edge GCN/SAGE/GAT checkpoints for both feature
sets and all three seeds. Matching completed validation runs are reused.

Use `make final` to evaluate existing static checkpoints on test, keeping their
validation thresholds unchanged. This writes to `final_runs/` and does not call
fit. It fingerprints the source artifacts before test scoring, reuses matching
completed results, and refuses to repeat an interrupted final attempt silently.

`make reproduce` runs validation only in `outputs/reproduction-validation/`,
preserving committed metadata and existing evidence. A final scoring job is a
separate deliberate action after reviewing every seed, including weak runs.

## Staged comparison workflow

```bash
mkdir -p logs
sbatch slurm/full_comparison.sh  # validation only: 90 runs, including GAT
# Review per-seed validation results; freeze all choices before test.
sbatch slurm/final_comparison.sh  # score existing checkpoints; no fitting
# Optional, separate predeclared temporal protocol:
sbatch slurm/rolling_comparison.sh
```

Submit these stages separately, waiting for each preceding stage to complete.
`make baselines sweep hybrid` is the equivalent validation sequence inside a
Slurm allocation. `make final` requires the exact complete 90-run matrix; missing,
incomplete or stray run directories are refused before final scoring. The final
manifest cannot be extended after test has been opened. Run artifacts must include
checkpoints; metadata alone is insufficient.

The comparison plan fingerprints training/scoring sources, not plot/table/demo
files. Stage flags and final output destination do not change that plan. Changes
to models, data, training, metrics, hybrid or scoring code still require inspection
and a new evidence location; never overwrite a previously frozen experiment.
Completed identical final results are reused without re-reading test. Interrupted
final attempts require inspection; do not delete evidence blindly to bypass this.

## Completed fixed-default experiment — 13 December 2026

Slurm job 135 completed in 22m06s with exit 0:0: 90 static final evaluations and
12 separate rolling experiments. This was a fixed-default comparison, not a
completed per-model hyperparameter search. The original job combined the stages;
the staged scripts above are the corrected workflow for future experiments.
All seeds, including weak ones, remain part of the reported results.

The 490-file checkpoint/result archive was downloaded and CRC/SHA-256 verified
locally (`artifacts/team42-final-135.zip`, excluded from Git). Earlier 24-run
validation evidence is independently backed up. Updated workflow tests do not
change existing model predictions, thresholds or metric arithmetic. No retraining
is justified solely by these workflow/documentation changes. A discovered numerical,
training or evaluation bug must instead be corrected and affected evidence reissued.
The live demo with final checkpoints remains to be verified.


## Transaction Intelligence workspace

Run `python -m app.main --runs final_runs --root data/elliptic` after installing
`requirements-demo.txt`. Open http://127.0.0.1:7860. Enter an existing validation
transaction ID, compare actual checkpoint scores, inspect connections and record
human review. Amount/channel fields are not required. Dataset labels are revealed
only on request. The workspace is historical analysis, not a live payment service.
See `docs/panel-verification-2026-12-13.md` for tested behavior and visual-review limits.


`make shift` writes development rolling runs to `$(RUNS)_rolling_validation`
(`runs_rolling_validation` by default), keeping the static validation root clean.
`make shift FINAL_TEST=1` writes the separate final rolling protocol to `final_runs`.
Neither command adds rolling folders to the static `RUNS` root used by `make final`.

## Graph study (longer training, edge direction, graph features)

Does the graph help once the neural models are trained long enough? Five phases:
- training recipe;
- six edge views (none, real, shuffled, directed, reversed, both directions with separate weights);
- LR, RF and MLP with label-free graph columns and out-of-fold GNN embeddings, with shuffled-graph and no-edge controls;
- the one test evaluation;
- rolling retrain.

Every seed and configuration is reported, with learning curves. Details and the server steps are in
[docs/graph-study.md](docs/graph-study.md).

```bash
sbatch slurm/graph_study_validation.sh   # validation only; resubmit to resume
sbatch slurm/graph_study_final.sh        # after review: test once + rolling retrain
```
