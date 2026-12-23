"""Loading, cleaning, validating and splitting the dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from govtype import config
from govtype.schema import CLASSES, FEATURE_NAMES, FEATURES, FREEDOM_LEVELS, TARGET


class DataValidationError(ValueError):
    """Raised when a table breaks the contract in :mod:`govtype.schema`."""


@dataclass(frozen=True)
class Splits:
    """Three disjoint partitions, each with exactly one job."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_calib: pd.DataFrame
    y_calib: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray


def clean_raw(raw: pd.DataFrame, max_missing: float = 0.6) -> pd.DataFrame:
    """Turn the raw export into the validated table stored in ``data/``.

    Columns that are mostly empty are dropped, exact duplicates are removed and
    rows without a label are discarded. Remaining gaps are left as gaps:
    imputing before the train/test split would leak test statistics, and the
    validator reports them instead of hiding them.
    """
    df = raw.loc[:, raw.isna().mean() < max_missing].drop_duplicates()
    if TARGET not in df:
        raise DataValidationError(f"missing target column {TARGET!r}")
    return df.dropna(subset=[TARGET]).reset_index(drop=True)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check columns, labels, completeness and ranges. Return ``df`` unchanged."""
    problems: list[str] = []
    missing = [c for c in (*FEATURE_NAMES, TARGET) if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")

    unknown = sorted(set(df[TARGET].dropna()) - set(CLASSES))
    if unknown:
        problems.append(f"unknown labels: {unknown}")
    nulls = df[[*FEATURE_NAMES, TARGET]].isna().sum()
    if nulls.any():
        problems.append(f"missing values: {nulls[nulls > 0].to_dict()}")
    for f in FEATURES:
        if f.is_categorical:
            bad = sorted(set(df[f.name].dropna()) - set(f.choices))
            if bad:
                problems.append(f"{f.name}: unknown categories {bad}")
        elif not df[f.name].dropna().between(f.low, f.high).all():
            problems.append(f"{f.name}: values outside [{f.low}, {f.high}]")
    if problems:
        raise DataValidationError("; ".join(problems))
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a purely numeric copy; ``freedom_status`` becomes 0, 1 or 2."""
    out = df.copy()
    if "freedom_status" in out:
        codes = {level: i for i, level in enumerate(FREEDOM_LEVELS)}
        out["freedom_status"] = out["freedom_status"].map(codes)
    return out.astype(float)


def encode_target(labels: pd.Series) -> np.ndarray:
    """Map class names to their index in :data:`govtype.schema.CLASSES`."""
    return labels.map({name: i for i, name in enumerate(CLASSES)}).to_numpy(dtype=int)


def load(path: Path = config.DATA_PATH) -> tuple[pd.DataFrame, np.ndarray]:
    """Read and validate the dataset, returning encoded features and target."""
    df = validate(pd.read_csv(path))
    return encode_features(df[list(FEATURE_NAMES)]), encode_target(df[TARGET])


def split(X: pd.DataFrame, y: np.ndarray, seed: int = config.SEED) -> Splits:
    """Stratified train / calibration / test split (60 / 20 / 20 by default)."""
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed
    )
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_rest,
        y_rest,
        test_size=config.CALIBRATION_SIZE / (1 - config.TEST_SIZE),
        stratify=y_rest,
        random_state=seed,
    )
    return Splits(X_train, y_train, X_calib, y_calib, X_test, y_test)
