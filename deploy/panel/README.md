# Team 42 hosted demonstration

This directory is an isolated, self-contained Docker deployment snapshot. The project owner explicitly approved including the demonstration model files and validation-only CSV files here as a hosting exception. Research artifacts elsewhere remain governed by the repository ignore rules. No credentials, prior review ledger, training data or test data are included.

## Model provenance

RF93 and GraphSAGE93, seed42; validation steps30–34 only. These are demonstration models, not the slide's hybrid165+64 model. Stored validation thresholds are reused unchanged. Startup performs no training, threshold selection or held-out test evaluation.

## Deployment

Build from this directory: `docker build -t team42-panel .`

Run: `docker run --rm -p 7860:7860 team42-panel`

Render: Docker runtime, branch `gunel/public-panel`, root `deploy/panel`, Dockerfile `./Dockerfile`, context `.`, health path `/config`, environment `PORT=7860`, free plan. Automatic deploys are disabled; deploy reviewed commits manually.

The container listens on 0.0.0.0:7860 and uses CPU inference. The image includes the models and validation data, so the host PC is not needed after deployment.

## Review records

The demonstration review ledger is shared by visitors and starts empty. On Render's free service it is ephemeral and may reset on sleep, restart or redeployment. Do not enter personal or confidential information. Free instances sleep after inactivity, so the next request may need time to wake the service.

## Verification

Docker build and Render deployment passed. The service is live at https://team42-transaction-panel.onrender.com/ and works independently of the host PC. Hosted HTTP200, RF/GraphSAGE inference, fixed-threshold decisions, unknown-label handling and the shared review queue passed. First page reload loaded the sample and enabled analysis. See `deployment-verification.json`; full callback evidence is retained locally. Click “İş sahəsini yenilə” to refresh the current shared review counts after opening the page.

## Prioritized worklist

The main screen ranks all validation transactions by either RF or GraphSAGE and displays the top50 unique IDs. Sorting never consults labels and never averages the two model scores. Ties use the numeric transaction ID. Selecting a row opens both model results, a next-step recommendation and optional connections. Human review state is separate from model flags. Ranking itself creates no review receipts. Technical provenance and labels are collapsed secondary details; the old sensitivity view is removed from this streamlined interface.

Checks: `python tests/test_ranking.py` (from this directory) and actual local RF/SAGE inference, label lookup and review persistence.
