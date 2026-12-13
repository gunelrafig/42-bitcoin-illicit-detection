# MLP and GCN validation suite — 13 December 2026

Source model/data code: main revision `b2be0b29d2b7f2b90058961449969ff926ed80de`.
Execution: Academy Slurm job **129**, A100 MIG 2g.20gb, **COMPLETED**, elapsed **00:03:58**, exit **0:0**.

All 24 runs completed: seeds 42, 43, 44; local 93 or all 165 features; MLP feature-only, and GCN real/shuffled/none edge modes. Fixed settings: hidden width 64, dropout 0.3, Adam learning rate 0.001, maximum 200 epochs, patience 20, inverse-frequency training class weights. Best checkpoint uses validation F1 with validation loss as tie-breaker; the decision threshold is selected on validation.

Training steps: 1–29. Validation steps: 30–34. **No test metrics were computed.** These results do not establish which model generalizes best to the held-out future period.

## Validation illicit F1

Mean and sample standard deviation across three seeds, rounded to four decimals. Values were calculated on the server from each run's actual `metrics.json` (`validation.illicit_f1`), rather than the historical smoke-run numbers.

| Model | Features | Edges | Mean F1 | Std |
|---|---|---|---:|---:|
| MLP | local (93) | feature-only | 0.5938 | 0.2255 |
| MLP | all (165) | feature-only | 0.6339 | 0.0950 |
| GCN | local (93) | real | 0.7401 | 0.0020 |
| GCN | local (93) | shuffled | 0.4514 | 0.0053 |
| GCN | local (93) | none | 0.8493 | 0.0037 |
| GCN | all (165) | real | 0.6250 | 0.1045 |
| GCN | all (165) | shuffled | 0.4043 | 0.0587 |
| GCN | all (165) | none | 0.7149 | 0.0652 |

The edge-free GCN control outperformed the real-edge GCN on this validation period. This supports retaining the ablations; it is not evidence that graph information is universally unhelpful. MLP seed variability is substantial and must be disclosed.

Maximum PyTorch allocated GPU memory across these runs: **0.3651 GiB**. This excludes CUDA/framework overhead and is not total device memory usage.

## Artifacts

Server repository: `/data/teams/team19/42-bitcoin-illicit-detection`.

- `runs/<run>/`: configuration, best/latest checkpoints, metrics with training history, and per-time-step CSV.
- `runs/manifests/neural-ac6b257c7f13.json`: pre-execution 24-run plan.
- `report/figures/training_curves.png`: generated training curves. The plotting code correctly skipped test-only figures because test results do not exist.
- `logs/team42-owned-129.out`: execution log.
- `outputs/team42-owned-validation.zip`: 97 packaged artifacts, including best checkpoints and metadata. Raw data are excluded. An independent local copy in `artifacts/team42-owned-validation.zip` was downloaded and passed ZIP integrity validation; its SHA-256 is saved alongside it. Checkpoint archives are excluded from Git.

## Verification and next step

Server: compilation, data/shuffle preparation, model interfaces, uninterrupted/resumed training, shift-window checks, and three suite regression checks passed. Local: 11 pytest checks passed (two dependency deprecation warnings).

The demo implementation is saved on the GitHub branch and locally; successful end-to-end scoring with the newly trained server checkpoints has not yet been verified. Earlier browser transfers failed; the independent validation checkpoint backup was subsequently completed through the authenticated server API. Do not describe the live demo as verified yet.

Agree the final comparison protocol with the team, preserve these validation runs, and perform frozen test evaluation separately. Do not select settings from test performance or mix validation and final-test output directories.
