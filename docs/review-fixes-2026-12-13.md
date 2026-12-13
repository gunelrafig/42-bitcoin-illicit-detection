# Review corrections � 13 December 2026

The original combined Slurm job 135 completed before these review corrections.
It ran for 22m06s with exit 0:0. Its 490-file archive is preserved independently
on the server and in a CRC-verified local backup. No historical evidence was edited.

## Corrections

- Add tiny real-estimator LR/RF and GCN-embedding+RF tests alongside MLP scoring.
  They prohibit fitting during scoring, compare metrics to direct predictions,
  verify identical saved estimator outputs, preserve thresholds, exclude unknown
  labels and verify completed results do not read test again.
- Fingerprint only training/scoring dependencies. Plot/table edits and stage flags
  no longer invalidate the experiment definition; model changes still do.
- Default Slurm and reproduction commands now run validation only. Final scoring
  and rolling have separate explicitly submitted jobs. Final scoring requires the
  exact complete 90-run matrix, including GAT, and rejects stray directories.
- Correct README/PR claims: fixed shared defaults were used, not per-model tuning;
  final test evaluation already completed. Weak seeds remain reported.

## Validation and impact

22 local pytest tests passed. The downloaded archive contains 90 static and 12
rolling metric sets, with 15 windows in every rolling experiment. Static F1 agrees
with precision/recall arithmetic; every static result has 16,670 labelled test
nodes and 1,083 illicit labels, with its frozen validation threshold preserved.

These corrections do not alter model training, predictions, thresholds or metric
arithmetic. No numerical bug was exposed by these checks, so no training or test
rescoring was performed. This is evidence from the stated checks, not a guarantee
that all possible issues are absent. A future confirmed numerical/training bug
requires correction and explicit replacement of affected results, preserving the old
artifacts. Test scores must not guide hyperparameter changes.

The revised staged Slurm scripts have not been submitted as new full experiments;
this avoids duplicating completed final tests. Live demo integration remains pending.

