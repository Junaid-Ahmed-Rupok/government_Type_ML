"""The model zoo used in the benchmark, and the model that ships."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from govtype.config import SEED

XGB_GRID: tuple[dict[str, Any], ...] = tuple(
    {"max_depth": depth, "n_estimators": trees} for depth in (2, 3, 4) for trees in (200, 400)
)


def xgboost(**overrides: Any) -> XGBClassifier:
    """Regularised gradient boosting, the family that ships."""
    params: dict[str, Any] = {
        "n_estimators": 400,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "min_child_weight": 5,
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": SEED,
    }
    return XGBClassifier(**(params | overrides))


#: Name -> factory. Factories keep every fit independent of earlier ones.
CANDIDATES: dict[str, Callable[[], Any]] = {
    "Majority class": lambda: DummyClassifier(strategy="prior"),
    "Decision tree": lambda: DecisionTreeClassifier(random_state=SEED),
    "AdaBoost": lambda: AdaBoostClassifier(n_estimators=200, learning_rate=0.2, random_state=SEED),
    "Gaussian naive Bayes": lambda: GaussianNB(),
    "Random forest": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=SEED),
    "Linear discriminant": lambda: LinearDiscriminantAnalysis(),
    "Logistic regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)
    ),
    "XGBoost (v1 settings)": lambda: XGBClassifier(
        n_estimators=200, learning_rate=0.2, n_jobs=-1, random_state=SEED
    ),
}
