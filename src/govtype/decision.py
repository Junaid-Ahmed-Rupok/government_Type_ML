"""Turning probabilities into a single label.

``argmax`` maximises accuracy, which here means ignoring rare regimes. The
balanced rule multiplies each probability by a class weight, learned from
out-of-fold predictions, to maximise macro F1 instead.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def decide(proba: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Pick one class per row, optionally after re-weighting."""
    return (proba if weights is None else proba * weights).argmax(axis=1)


def fit_weights(
    proba: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray | None = None,
    sweeps: int = 3,
) -> np.ndarray:
    """Coordinate ascent on macro F1. Deterministic, and never worse than argmax."""
    grid = np.geomspace(0.5, 6, 30) if grid is None else grid
    weights = np.ones(proba.shape[1])
    best = f1_score(y, decide(proba), average="macro")
    for _ in range(sweeps):
        improved = False
        for c in range(len(weights)):
            for candidate in grid:
                trial = weights.copy()
                trial[c] = candidate
                score = f1_score(y, decide(proba, trial), average="macro")
                if score > best + 1e-6:
                    best, weights, improved = score, trial, True
        if not improved:
            break
    return weights
