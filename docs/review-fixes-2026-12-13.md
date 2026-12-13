# Review corrections — 13 December 2026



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



24 local pytest tests passed; the same 24 tests passed in an isolated server copy (4.94s). The downloaded archive contains 90 static and 12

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



## End-to-end verification follow-up

The complete synthetic CSV workflow passed in 411.41 seconds: 90 validation fits,
90 frozen final scores, idempotent reuse, 12 rolling runs (15 windows each), 13 PNG
figures, 8 report tables and a CRC-verified 490-file ZIP. Real loaders and model
computation ran; runpy dispatch replaces OS process launching only. Local Torch is
2.15.0+cpu; isolated server tests use its recorded 2.11 CUDA build. Synthetic scores
are not project performance results. See end-to-end-verification-2026-12-13.json.

Additional fixes propagate --device to all stages and check a consistent requested
data root. Static Make/owned-Slurm shortcuts no longer enable test during training.
Seven shell scripts passed Linux bash syntax checks; Make targets passed a GNU make
dry run. All 90 real validation checkpoint hashes, final provenance, thresholds and
launch source hashes match. All 102 result sets have test steps 35-49, 16,670 known
labels and 1,083 illicit labels; rolling windows follow the declared time bounds.

A numerical reproducibility limitation was found: static versus freshly retrained
rolling step-35 local GCN F1 differs for seed 42 (0.713615 versus 0.715294) and seed
43 (0.730392 versus 0.728606). The first loss differences are about 5.96e-8 at epochs
4 and 5; seed 43 later selects a different best epoch. Thresholds match. The exact
kernel-level cause was not isolated. Seed control alone does not prove bitwise GPU
determinism; the unconditional exact-match documentation claim was removed.
Existing evidence was preserved without test-guided tuning or real rescoring.

Revised Slurm stages were not submitted as another real-data sweep. Numerical
end-to-end execution used synthetic data; shell and Make checks ran on the server.
Live panel integration remains outside this verification. Initial local synthetic
attempts were interrupted by a missing local dependency path and C-drive exhaustion;
the successful isolated run is on D:. Neither attempt modified real results.
