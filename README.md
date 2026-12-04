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

Use `feature_set="local"` for 94 local features or `"all"` for
all 165 features, including 71 neighborhood aggregates.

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
- All members — validation-based tuning of their own models,
  report, slides and mutual code review.

The shared pipeline already provides `shuffle_edges()`.
Xeyransa will use it for the graph ablation experiments.

## Initial GPU checks

Both models completed short training runs on an Academy
A100 MIG 2g.20gb allocation using local features and seed 42.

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
