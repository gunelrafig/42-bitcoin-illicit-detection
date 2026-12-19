# Report figures (graph study)

Every figure comes in two versions:

- **`.pdf`**: vector. Use this one in LaTeX; it stays sharp at any zoom.
- **`.png`**: 300 dpi, for Word, Google Docs or slides.

All figures are already sized for the IEEE two-column template:

- **Full width (7.16 in):** use `figure*`, which spans both columns.
- **One column (3.5 in):** use `figure`.

The text inside each figure is printed at about 7–9 pt. Do not scale these figures up or down.

**Numbers:**
- Test steps 35–49, mean over seeds 42, 43 and 44, unless a caption says validation.
- Configurations were chosen on validation only. The test set was scored once.

**Redraw command:**
- Run from the repo root: `python -m scripts.graph_study_report_figures --out study`
- Code: `scripts/graph_study_report_figures.py`
- Data: `study/runs/`, `study/tables/summary.csv`

## Main paper

| File | Research question | Width |
|---|---|---|
| `rq1_main_comparison` | RQ1: do GNNs beat feature-only models? | full (`figure*`) |
| `rq2_rq4_features_test_illicit_f1` | RQ2 + RQ4: graph columns and GNN embeddings added to LR / RF / MLP | full (`figure*`) |
| `rq3_edges_test_illicit_f1` | RQ3: real vs shuffled vs no edges, and edge direction | full (`figure*`) |
| `rq5_static_vs_rolling` | RQ5: collapse after step 43, rolling retrain | full (`figure*`) |
| `rq6_calibration_reliability` | RQ6: calibration, reliability diagram | one column (`figure`) |
| `rq6_calibration_brier_ece` | RQ6: Brier score and ECE (could be a table instead) | full (`figure*`) |

## Appendix (optional)

| File | What it shows | Width |
|---|---|---|
| `data_per_step` | Data: transactions by label, illicit cases and illicit share per time step | full (`figure*`) |
| `training_curves_all` | Train vs validation loss and PR-AUC per epoch, final neural models (overfitting check) | full (`figure*`) |

## LaTeX example

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/rq1_main_comparison.pdf}
  \caption{...}
  \label{fig:main}
\end{figure*}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/rq6_calibration_reliability.pdf}
  \caption{...}
  \label{fig:reliability}
\end{figure}
```

## Suggested captions

These are suggestions only; edit them freely. The numbers in them come from the figures.

**rq1_main_comparison**: Test illicit F1 and PR-AUC (steps 35–49) for each model, using local (93) or all (165) features. Values are the mean ± std over seeds 42, 43 and 44.
- For each model and feature set, the variant was chosen on validation PR-AUC.
- The GNN edge views chosen were:
  - GCN: reversed (local) and bidirectional (all);
  - GraphSAGE: reversed (local) and real (all);
  - GAT: reversed (both).
- Dotted line: PR-AUC of a random ranking (0.065, the illicit share among labelled test transactions).

**rq2_rq4_features_test_illicit_f1**: Test illicit F1 of the same model with and without graph information.
- *Structure*: 5 label-free columns (log in-degree and out-degree, component size, two-hop neighbourhood size, PageRank).
- *Chain*: the mean local features of payers and payees, one and two hops away.
- *GNN emb.*: 64 GraphSAGE embedding columns, out-of-fold for training nodes.
- Grey rows are controls: shuffled edges, and embeddings learned without edges.
- Dotted line: the model without graph columns.
- Bar: mean over seeds 42, 43 and 44 (value printed). Whisker: ± std. Column counts in brackets.

**rq3_edges_test_illicit_f1**: Test illicit F1 of GCN, GraphSAGE and GAT under each edge view.
- *Real* is undirected.
- *Directed*: each transaction receives messages from its payers (the money direction).
- *Reversed*: each transaction receives messages from its payees.
- *Bidir*: both directions, with separate weights.
- *Shuffled* (randomly rewired edges) and *none* are controls (grey).
- Dotted line: the same model without edges.
- Bar: mean over seeds 42, 43 and 44 (value printed). Whisker: ± std.

**rq5_static_vs_rolling**: Per-step test illicit F1 of a model trained once (grey) vs rolling retraining (blue), averaged over seeds 42, 43 and 44.
- Rolling retraining scores step *t* with a model trained on steps 1…*t*−6. Early stopping and the threshold use steps *t*−5…*t*−1.
- Dotted line: the dark-market shutdown at step 43.
- Bottom right: illicit transactions per test step.

**rq6_calibration_reliability**: Reliability diagram on test steps 35–49, with bins pooled over seeds 42, 43 and 44 and all features.
- Dashed line: perfect calibration.
- Bottom panel: labelled test transactions per bin (log scale).
- Raw model scores, no recalibration.

**rq6_calibration_brier_ece**: Brier score and expected calibration error (10 equal-width bins) on test steps 35–49, all features, mean ± std over seeds 42, 43 and 44. Lower is better. Raw model scores, no recalibration.

**training_curves_all**: Training curves of the final neural models with all features (seed 42): MLP, GCN (both directions), GraphSAGE (real, undirected), GAT (reversed).
- Top: unweighted cross-entropy loss; bottom: PR-AUC.
- Blue = train (steps 1-29), orange = validation (steps 30-34).
- Dotted line: the epoch whose weights are kept (best validation PR-AUC).

**data_per_step**: The Elliptic data per time step (from `scripts/data_drift_report.py`).
- Top: transactions by label (unknown, licit, illicit). Middle: illicit transactions. Bottom: illicit share of the labelled transactions.
- Shading: validation (light) and test (dark). Dotted line: dark-market shutdown at step 43.
