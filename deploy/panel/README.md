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

Source compilation and the local public panel's two-model inference passed before deployment. Docker build, Render readiness and hosted inference must be verified remotely before claiming the hosted service is working.
