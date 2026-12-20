"""Calibration tools (Jale). Pure numpy; no torch needed.

y = labels in {0,1} of LABELLED nodes only, p = P(illicit). Same inputs as src.metrics.summarize.
Reliability bins and ECE live in src.metrics (single source); this file keeps temperature scaling.
"""
from __future__ import annotations

import numpy as np


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_temperature(y_val, p_val, grid=np.exp(np.linspace(np.log(0.05), np.log(20), 400))) -> float:
    """Temperature T minimising log-loss of sigmoid(logit(p)/T) on VALIDATION. T>1 softens
    over-confident scores. Binary logit(p) equals the logit gap of a 2-class softmax, so this is
    standard temperature scaling. Ranking is unchanged (P@k, PR-AUC identical); the F1 threshold
    must be re-selected with select_threshold on the rescaled validation scores."""
    y = np.asarray(y_val).astype(float); z = _logit(p_val)
    best, best_T = np.inf, 1.0
    for T in grid:
        q = np.clip(1 / (1 + np.exp(-z / T)), 1e-12, 1 - 1e-12)
        nll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        if nll < best:
            best, best_T = nll, float(T)
    return best_T


def apply_temperature(p, T: float):
    return 1 / (1 + np.exp(-_logit(p) / T))
