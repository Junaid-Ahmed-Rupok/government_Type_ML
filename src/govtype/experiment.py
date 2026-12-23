"""Model selection. Sees the training split only, never calibration or test."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold

from govtype import config, data, models
from govtype.schema import CLASSES, GROUPS, features_in_group

log = logging.getLogger(__name__)

FEATURE_COUNTS = (1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 38)
Ranker = Callable[[pd.DataFrame, np.ndarray], list[str]]


def cross_validate(
    factory: Callable[[], Any],
    X: pd.DataFrame,
    y: np.ndarray,
    choose: Callable[[int, pd.DataFrame, np.ndarray], list[str]] | None = None,
) -> dict[str, Any]:
    """Stratified CV. ``choose`` picks columns *inside* each fold, so feature
    selection never sees the rows it is judged on."""
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    rows: list[dict[str, float]] = []
    labels = list(range(len(CLASSES)))
    for i, (tr, va) in enumerate(folds.split(X, y)):
        cols = choose(i, X.iloc[tr], y[tr]) if choose else list(X.columns)
        proba = factory().fit(X.iloc[tr][cols], y[tr]).predict_proba(X.iloc[va][cols])
        pred = proba.argmax(axis=1)
        rows.append(
            {
                "accuracy": accuracy_score(y[va], pred),
                "macro_f1": f1_score(y[va], pred, average="macro"),
                "log_loss": log_loss(y[va], proba, labels=labels),
            }
        )
    frame = pd.DataFrame(rows)
    return {
        m: {"mean": float(frame[m].mean()), "se": float(frame[m].std(ddof=1) / len(frame) ** 0.5)}
        for m in frame
    }


def rank_features(X: pd.DataFrame, y: np.ndarray, params: dict[str, Any]) -> list[str]:
    """Order features by mean absolute SHAP contribution of a full model."""
    import xgboost as xgb

    model = models.xgboost(**params).fit(X, y)
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    importance = np.abs(contrib[:, :, :-1]).mean(axis=(0, 1))
    return [X.columns[i] for i in np.argsort(-importance)]


def smallest_within_one_se(curve: list[dict[str, Any]]) -> int:
    """Fewest features whose log loss is within one standard error of the best."""
    best = min(curve, key=lambda r: r["log_loss"]["mean"])
    limit = best["log_loss"]["mean"] + best["log_loss"]["se"]
    return min(r["k"] for r in curve if r["log_loss"]["mean"] <= limit)


def run() -> dict[str, Any]:
    """Tune, benchmark, ablate and choose features. Writes ``experiments.json``."""
    s = data.split(*data.load())
    X, y = s.X_train, s.y_train

    tuning = []
    for params in models.XGB_GRID:
        tuning.append({"params": params, **cross_validate(partial(models.xgboost, **params), X, y)})
        log.info("tuning %s log loss %.4f", params, tuning[-1]["log_loss"]["mean"])
    best_params = min(tuning, key=lambda r: r["log_loss"]["mean"])["params"]

    def shipped() -> Any:
        return models.xgboost(**best_params)

    benchmark = {}
    for name, factory in (models.CANDIDATES | {"XGBoost (tuned)": shipped}).items():
        benchmark[name] = cross_validate(factory, X, y)
        log.info("%-24s macro F1 %.3f", name, benchmark[name]["macro_f1"]["mean"])

    ablation = []
    for group in GROUPS:
        only = features_in_group(group)
        rest = [c for c in X.columns if c not in only]
        ablation.append(
            {
                "group": group,
                "n_features": len(only),
                "only": cross_validate(shipped, X[only], y),
                "without": cross_validate(shipped, X[rest], y),
            }
        )
        log.info("ablation: %s", group)

    rankings: dict[int, list[str]] = {}
    curve = []
    for k in FEATURE_COUNTS:

        def choose(fold: int, Xf: pd.DataFrame, yf: np.ndarray, k: int = k) -> list[str]:
            if fold not in rankings:
                rankings[fold] = rank_features(Xf, yf, best_params)
            return rankings[fold][:k]

        curve.append({"k": k, **cross_validate(shipped, X, y, choose)})
        log.info("top %d features: log loss %.4f", k, curve[-1]["log_loss"]["mean"])

    k = smallest_within_one_se(curve)
    result = {
        "xgb_params": best_params,
        "selected_features": rank_features(X, y, best_params)[:k],
        "tuning": tuning,
        "benchmark": benchmark,
        "ablation": ablation,
        "feature_curve": curve,
    }
    config.REPORT_DIR.mkdir(exist_ok=True)
    (config.REPORT_DIR / "experiments.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
