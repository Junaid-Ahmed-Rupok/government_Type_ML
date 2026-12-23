"""Inference: one validated country profile in, one explained prediction out."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from govtype import config
from govtype.conformal import ConformalClassifier
from govtype.decision import decide
from govtype.schema import BY_NAME, Feature


class InvalidProfile(ValueError):
    """The input cannot be scored. ``errors`` maps each bad field to a reason."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))


@dataclass(frozen=True)
class Driver:
    """How far one input pushed the leading class up (+) or down (-), in log-odds."""

    feature: str
    label: str
    contribution: float


@dataclass(frozen=True)
class Prediction:
    """Everything the model can say about one profile."""

    most_likely: str
    balanced_choice: str
    plausible: list[str]
    coverage: float
    probabilities: dict[str, float]
    drivers: list[Driver]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse(feature: Feature, value: Any) -> float:
    """Convert one raw value to a number, or raise ``ValueError`` with a reason."""
    if feature.is_categorical:
        if value not in feature.choices:
            raise ValueError(f"must be one of {', '.join(feature.choices)}")
        return float(feature.choices.index(value))
    if isinstance(value, bool):
        raise ValueError("must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("must be a number") from None
    if not math.isfinite(number) or not feature.low <= number <= feature.high:
        raise ValueError(f"must be between {feature.low:g} and {feature.high:g}")
    return number


class Predictor:
    """The trained booster with its calibration. Safe to share between requests."""

    def __init__(self, booster: xgb.Booster, card: Mapping[str, Any]) -> None:
        self._booster = booster
        self.version: str = card["version"]
        self.classes: list[str] = card["classes"]
        self.features: list[Feature] = [BY_NAME[name] for name in card["features"]]
        self.ranges: dict[str, list[float]] = card["ranges"]
        self.profiles: dict[str, dict[str, float]] = card["profiles"]
        self._weights = np.array(card["class_weights"])
        self._conformal = ConformalClassifier(
            np.array(card["conformal"]["thresholds"]), card["conformal"]["alpha"]
        )

    @classmethod
    def load(cls, directory: Path = config.MODEL_DIR) -> Predictor:
        """Load from JSON. No pickle, so loading a model never executes code."""
        booster = xgb.Booster(model_file=directory / "model.json")
        return cls(booster, json.loads((directory / "metadata.json").read_text()))

    def _vectorise(self, profile: Mapping[str, Any]) -> np.ndarray:
        if not isinstance(profile, Mapping):
            raise InvalidProfile({"profile": "must be a JSON object"})
        errors: dict[str, str] = {}
        row: list[float] = []
        for feature in self.features:
            if profile.get(feature.name) in (None, ""):
                errors[feature.name] = "is required"
                continue
            try:
                row.append(_parse(feature, profile[feature.name]))
            except ValueError as exc:
                errors[feature.name] = str(exc)
        known = {f.name for f in self.features}
        errors |= {str(k): "is not a model input" for k in profile if k not in known}
        if errors:
            raise InvalidProfile(errors)
        return np.array([row])

    def predict(self, profile: Mapping[str, Any], top: int = 6) -> Prediction:
        """Score one profile and explain the leading class."""
        matrix = xgb.DMatrix(
            self._vectorise(profile), feature_names=[f.name for f in self.features]
        )
        proba = self._booster.predict(matrix)
        contributions = self._booster.predict(matrix, pred_contribs=True)
        lead = int(proba[0].argmax())
        pushes = contributions[0, lead, :-1]
        included = self._conformal.predict_set(proba)[0]
        order = np.argsort(-proba[0])
        return Prediction(
            most_likely=self.classes[lead],
            balanced_choice=self.classes[int(decide(proba, self._weights)[0])],
            plausible=[self.classes[i] for i in order if included[i]],
            coverage=round(1 - self._conformal.alpha, 4),
            probabilities={self.classes[i]: round(float(proba[0, i]), 4) for i in order},
            drivers=[
                Driver(self.features[i].name, self.features[i].label, round(float(pushes[i]), 4))
                for i in np.argsort(-np.abs(pushes))[:top]
            ],
        )

    def typical_profile(self, regime: str) -> dict[str, float | str]:
        """Median training profile of one class, in the form ``predict`` accepts."""
        return {
            f.name: f.choices[round(self.profiles[regime][f.name])]
            if f.is_categorical
            else round(self.profiles[regime][f.name], 3)
            for f in self.features
        }
