import numpy as np
import pytest

from govtype import data
from govtype.schema import CLASSES, FEATURE_NAMES, TARGET


def test_shipped_dataset_meets_the_contract(table):
    assert data.validate(table).shape == (15_000, len(FEATURE_NAMES) + 1)


def test_unknown_label_is_rejected_not_relabelled(table):
    """v1 silently turned any unrecognised label into Theocracy."""
    bad = table.head(50).copy()
    bad.loc[0, TARGET] = "Anarchy"
    with pytest.raises(data.DataValidationError, match="Anarchy"):
        data.validate(bad)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("literacy_rate", 140.0, "outside"),
        ("literacy_rate", None, "missing values"),
        ("freedom_status", "Mostly Free", "unknown categories"),
    ],
)
def test_bad_values_are_reported(table, column, value, message):
    bad = table.head(50).copy()
    bad.loc[0, column] = value
    with pytest.raises(data.DataValidationError, match=message):
        data.validate(bad)


def test_missing_column_is_reported(table):
    with pytest.raises(data.DataValidationError, match="literacy_rate"):
        data.validate(table.drop(columns="literacy_rate"))


def test_clean_raw_drops_noise_but_never_imputes(table):
    raw = table.head(20).copy()
    raw["mostly_empty"] = np.nan
    raw.loc[0, "literacy_rate"] = np.nan
    raw.loc[1, TARGET] = np.nan
    raw = raw.loc[[*range(20), 5]]
    out = data.clean_raw(raw)
    assert "mostly_empty" not in out
    assert len(out) == 19
    assert out["literacy_rate"].isna().sum() == 1


def test_splits_are_disjoint_stratified_and_repeatable():
    X, y = data.load()
    a, b = data.split(X, y), data.split(X, y)
    parts = [set(p.index) for p in (a.X_train, a.X_calib, a.X_test)]
    assert sum(map(len, parts)) == len(set.union(*parts)) == len(X)
    assert a.X_test.index.equals(b.X_test.index)
    for part in (a.y_train, a.y_calib, a.y_test):
        share = np.bincount(part, minlength=len(CLASSES)) / len(part)
        np.testing.assert_allclose(share, np.bincount(y) / len(y), atol=0.002)
