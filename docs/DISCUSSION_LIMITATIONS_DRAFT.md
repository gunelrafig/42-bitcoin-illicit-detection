# Discussion & Limitations: skeleton for Jale (report writing window 8-11 Dec)

Skeleton only. Every number must come from `runs/` (via `src/plots.py` / `src/ablation.py`); write what the data
says, even if the graph does not help.

## Discussion
1. **Does the graph help? (RQ1-3).** State the headline comparison (RF/LR/MLP vs GCN/SAGE/GAT, test, mean +- std,
   3 seeds). Then the two controls: local vs all features (RQ2) and real vs shuffled vs none edges (RQ3).
   Reading guide: shuffled ~ real means the model does not use structure; all >> local with a feature-only model
   means the 72 aggregates already carry the neighbourhood signal (they are a precomputed one-hop "hidden GNN").
2. **Hybrid and regime shift (RQ4-5)**, written from Nazrin's tables: how much every model drops after step 43,
   and what rolling retraining recovers (separate protocol, labels arrive 5 steps late).
3. **Calibration (RQ6).** Brier / ECE per model and the reliability diagram. Expected: class-weighted losses push
   scores up, so minority-class probabilities are over-confident. Say what you measured.
   Ranking metrics (P@k, PR-AUC) are unaffected by calibration; the F1 threshold is.
4. **Practical implications for an analyst.** P@100 as a review budget; scores should be compared as ranks, not
   as probabilities, unless recalibrated; performance varies by time step, so monitor per-step precision.

## Limitations (each one sentence + why it matters)
- One dataset, one time period; the dark-market shutdown at step 43 is a single regime event.
- Labels cover ~23% of nodes (4,545 illicit, 42,019 licit); unknown nodes are not evaluated, so reported
  precision does not describe the whole graph.
- Aggregate features are computed by the dataset authors on the whole graph per time step; the DFRWS 2026 paper
  raises a leakage concern. Our mitigation: temporal split, no edges across steps, ablation with local only (93).
- Anonymised features: no interpretation of what the model learns. No edge features (amounts live in node features).
- Only 3 seeds; std is a rough indication, not a significance test.
- No hyper-parameter tuning: all models use the same default settings (hidden 64, dropout 0.3, lr 0.001), so a tuned model might score higher. Test-set variance after step 43 is high because
  few illicit cases remain (thresholds noisy).
- Rolling-retrain labels arrive 5 steps late (an optimistic simplification of real analyst feedback).
- Calibration bins: ECE depends on the number of bins (10, equal width) and few illicit nodes per bin.
- Temperature scaling (if used) is fit on validation steps 30-34, which precede a shifted test period.

## Individual statement (contribution report)
Draft yours after the work is done: GAT implementation, feature ablation, calibration module, tests, slurm sweeps,
Method (GAT, calibration) and Discussion & Limitations sections; reviewed Xeyransa's PR. Must match your Git history.
