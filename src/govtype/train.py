"""Fit, calibrate, test and save the final model."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from govtype import __version__, config, data, models
from govtype.conformal import ConformalClassifier
from govtype.decision import decide, fit_weights
from govtype.schema import CLASSES

log = logging.getLogger(__name__)


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Average gap between stated confidence and actual accuracy."""
    conf, hit = proba.max(axis=1), proba.argmax(axis=1) == y
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    gaps = [
        abs(hit[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
        for b in range(bins)
        if (idx == b).any()
    ]
    return float(sum(gaps))


def bootstrap_ci(
    y: np.ndarray, pred: np.ndarray, metric: Any, n: int = 1000, seed: int = config.SEED
) -> list[float]:
    """95% percentile interval over resampled test rows."""
    rng = np.random.default_rng(seed)
    draws = (rng.integers(0, len(y), len(y)) for _ in range(n))
    return [float(v) for v in np.percentile([metric(y[i], pred[i]) for i in draws], [2.5, 97.5])]


def _macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def summarise(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Headline scores, intervals, per-class scores and confusion matrix."""
    labels = range(len(CLASSES))
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "accuracy_ci": bootstrap_ci(y, pred, accuracy_score),
        "macro_f1": _macro_f1(y, pred),
        "macro_f1_ci": bootstrap_ci(y, pred, _macro_f1),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(n[i]),
            }
            for i, c in enumerate(CLASSES)
        },
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def summarise_sets(sets: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Coverage and size of prediction sets, overall and per true class."""
    hit, size = sets[np.arange(len(y)), y], sets.sum(axis=1)
    return {
        "coverage": float(hit.mean()),
        "mean_size": float(size.mean()),
        "singleton_rate": float((size == 1).mean()),
        "per_class": {
            c: {"coverage": float(hit[y == i].mean()), "mean_size": float(size[y == i].mean())}
            for i, c in enumerate(CLASSES)
        },
    }


def run() -> dict[str, Any]:
    """Train on 60%, calibrate on 20%, report once on the last 20%."""
    chosen = json.loads((config.REPORT_DIR / "experiments.json").read_text())
    features, params = chosen["selected_features"], chosen["xgb_params"]
    s = data.split(*data.load())
    X_train, X_calib, X_test = (x[features] for x in (s.X_train, s.X_calib, s.X_test))

    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    oof = cross_val_predict(
        models.xgboost(**params), X_train, s.y_train, cv=folds, method="predict_proba"
    )
    weights = fit_weights(oof, s.y_train)

    model = models.xgboost(**params).fit(X_train, s.y_train)
    calib, proba = model.predict_proba(X_calib), model.predict_proba(X_test)
    conformal = ConformalClassifier.fit(calib, s.y_calib, config.ALPHA)
    marginal = ConformalClassifier.fit(calib, s.y_calib, config.ALPHA, per_class=False)

    v1 = models.CANDIDATES["XGBoost (v1 settings)"]().fit(s.X_train, s.y_train)
    metrics: dict[str, Any] = {
        "n_train": len(s.y_train),
        "n_calibration": len(s.y_calib),
        "n_test": len(s.y_test),
        "log_loss": float(log_loss(s.y_test, proba)),
        "calibration_error": expected_calibration_error(proba, s.y_test),
        "argmax": summarise(s.y_test, decide(proba)),
        "balanced": summarise(s.y_test, decide(proba, weights)),
        "v1_settings": summarise(s.y_test, v1.predict(s.X_test)),
        "conformal_per_class": summarise_sets(conformal.predict_set(proba), s.y_test),
        "conformal_marginal": summarise_sets(marginal.predict_set(proba), s.y_test),
    }

    config.MODEL_DIR.mkdir(exist_ok=True)
    model.get_booster().save_model(config.MODEL_DIR / "model.json")
    card = {
        "version": __version__,
        "features": features,
        "classes": list(CLASSES),
        "xgb_params": params,
        "class_weights": [round(float(w), 6) for w in weights],
        "conformal": {"alpha": config.ALPHA, "thresholds": conformal.thresholds.tolist()},
        "ranges": {f: [float(X_train[f].min()), float(X_train[f].max())] for f in features},
        "profiles": {
            c: {f: float(v) for f, v in X_train[s.y_train == i].median().items()}
            for i, c in enumerate(CLASSES)
        },
    }
    (config.MODEL_DIR / "metadata.json").write_text(json.dumps(card, indent=2) + "\n")
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log.info(
        "test accuracy %.3f, macro F1 %.3f -> %.3f balanced, set coverage %.3f",
        metrics["argmax"]["accuracy"],
        metrics["argmax"]["macro_f1"],
        metrics["balanced"]["macro_f1"],
        metrics["conformal_per_class"]["coverage"],
    )
    return metrics
