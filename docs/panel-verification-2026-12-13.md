# Transaction Intelligence application

The Gradio application is an ID-based historical transaction review workspace.
It loads actual checkpoint inference on validation steps 30-34; no test labels are
queried by the demo. It does not transmit payments or infer from entered amounts.
No retraining was performed for this UI work.

## Interaction

- Enter or select an existing transaction ID.
- Compare feature-only RF with real-edge GraphSAGE, matched on local features and seed 42 by default.
- Read model scores and their saved validation thresholds, with neutral human-review decisions.
- Inspect the transaction neighbourhood and processing events.
- Reveal the dataset label separately; unknown remains unknown.
- Mark a recorded case as reviewed; SQLite preserves the human review status without altering predictions.

## Run

After installing core dependencies and requirements-demo.txt, use:

    python -m app.main --runs final_runs --root data/elliptic --db outputs/demo-review.sqlite

The server binds localhost:7860 by default, share=False. Raw data, model weights
and the SQLite database remain excluded from Git. The application deliberately
exposes validation nodes only, even when final checkpoint folders are selected.
Local preview uses two verified archive checkpoints and an original-value subset
of validation CSVs (15,461 nodes, 16,620 edges), with no training or test-period CSVs.

## Verified behavior

Real HTTP Gradio calls passed for first-source-order licit, illicit and unknown
examples: IDs 299192802, 299044844 and 299090855. Actual RF and SAGE outputs were
rendered, a graph iframe returned, ground truth stayed hidden until requested,
and mark-reviewed returned persisted queue status. Cache behavior, metadata
independence, invalid IDs, review idempotence and database reopening are checked
by tests/test_demo_service.py. Scores are model outputs, not guaranteed calibrated
criminality probabilities. Example filters do not select by model correctness.

The UI uses local Segoe UI/system fonts, navy/ivory chrome, restrained emerald and
amber decisions, responsive styling, and receipt-derived counts. Failed attempts
are included under Recorded cases, not presented as successful analyses.

## Verification boundary

Application startup and HTTP callbacks were exercised. An independent evaluator
accepted the functional correction but could not approve visual rendering.
CUA failed to initialize its kernel assets; automated approval review rejected a
headless Chrome launch under execution policy. No bypass was attempted. Desktop
and mobile screenshot acceptance therefore remains unverified. This is not a
production deployment, bank connection, authentication system or customer-history
behavior model. The existing trained artifacts are unchanged.
