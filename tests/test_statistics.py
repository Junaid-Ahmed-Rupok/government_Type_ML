import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from govtype import config, data
from govtype.conformal import ConformalClassifier
from govtype.decision import decide, fit_weights
from govtype.experiment import smallest_within_one_se
from govtype.train import expected_calibration_error


def simulate(n, rng):
    """Labels drawn from the stated probabilities, with a rare third class."""
    proba = rng.dirichlet([6, 3, 0.6], size=n)
    y = (rng.random((n, 1)) > proba.cumsum(axis=1)).sum(axis=1)
    return proba, y


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_every_class_reaches_its_target_coverage(alpha):
    rng = np.random.default_rng(0)
    model = ConformalClassifier.fit(*simulate(20_000, rng), alpha)
    proba, y = simulate(20_000, rng)
    hit = model.predict_set(proba)[np.arange(len(y)), y]
    for c in range(3):
        assert hit[y == c].mean() >= 1 - alpha - 0.03


def test_sets_are_never_empty():
    model = ConformalClassifier(np.zeros(3), 0.1)
    assert model.predict_set(np.array([[0.4, 0.35, 0.25]])).tolist() == [[True, False, False]]


def test_class_with_too_few_points_is_always_included():
    proba = np.tile([0.9, 0.1], (30, 1))
    y = np.array([0] * 28 + [1] * 2)
    model = ConformalClassifier.fit(proba, y, 0.1)
    assert model.predict_set(np.array([[0.99, 0.01]]))[0, 1]


def test_alpha_must_be_a_probability():
    with pytest.raises(ValueError, match="alpha"):
        ConformalClassifier.fit(np.eye(2), np.array([0, 1]), 1.5)


def test_balanced_weights_never_reduce_macro_f1_on_fitting_data():
    proba, y = simulate(1500, np.random.default_rng(1))
    weights = fit_weights(proba, y, grid=np.array([0.5, 1, 2, 4]))
    before, after = (f1_score(y, decide(proba, w), average="macro") for w in (None, weights))
    assert after >= before


def test_calibration_error_extremes():
    y = np.array([0, 0, 0, 0])
    assert expected_calibration_error(np.tile([1.0, 0.0], (4, 1)), y) == 0
    assert expected_calibration_error(np.tile([0.0, 1.0], (4, 1)), y) == 1


def test_one_standard_error_rule():
    curve = [
        {"k": k, "log_loss": {"mean": m, "se": 0.02}} for k, m in [(2, 0.5), (8, 0.41), (30, 0.40)]
    ]
    assert smallest_within_one_se(curve) == 8


def test_saved_model_reproduces_the_reported_accuracy(predictor):
    """Guards against a model file and a report drifting apart."""
    import xgboost as xgb

    s = data.split(*data.load())
    names = [f.name for f in predictor.features]
    booster = xgb.Booster(model_file=config.MODEL_DIR / "model.json")
    pred = booster.predict(xgb.DMatrix(s.X_test[names])).argmax(axis=1)
    reported = json.loads((config.REPORT_DIR / "metrics.json").read_text())["argmax"]["accuracy"]
    assert (pred == s.y_test).mean() == pytest.approx(reported, abs=0.002)
