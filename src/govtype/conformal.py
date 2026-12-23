"""Split conformal prediction with optional per-class calibration.

A plain classifier must name one regime even when the evidence fits three.
Conformal prediction returns a *set* of regimes that contains the true one with
a chosen probability, assuming only that calibration and future rows are
exchangeable. Calibrating each class separately (the "Mondrian" variant) makes
that guarantee hold for rare regimes too, not just on average.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected ``1 - alpha`` quantile of conformity scores."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if rank > n:
        return 1.0  # Too few points for the guarantee: always include the class.
    return float(np.sort(scores)[rank - 1])


@dataclass(frozen=True)
class ConformalClassifier:
    """Per-class thresholds on ``1 - p(class)``."""

    thresholds: np.ndarray
    alpha: float

    @classmethod
    def fit(
        cls, proba: np.ndarray, y: np.ndarray, alpha: float, per_class: bool = True
    ) -> ConformalClassifier:
        """Calibrate thresholds from held-out probabilities and true labels."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        scores = 1 - proba[np.arange(len(y)), y]
        k = proba.shape[1]
        if per_class:
            thresholds = np.array([_quantile(scores[y == c], alpha) for c in range(k)])
        else:
            thresholds = np.full(k, _quantile(scores, alpha))
        return cls(thresholds, alpha)

    def predict_set(self, proba: np.ndarray) -> np.ndarray:
        """Boolean matrix, one row per sample: which classes are in the set.

        The most likely class is always included, so a set is never empty.
        """
        included = (1 - proba) <= self.thresholds
        included[np.arange(len(proba)), proba.argmax(axis=1)] = True
        return included
