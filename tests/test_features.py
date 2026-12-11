"""Regression tests for train/serve-consistent feature engineering."""
import pandas as pd
import pytest

from src.features import add_custom_features


def _frame(visibility: list[float]) -> pd.DataFrame:
    n = len(visibility)
    return pd.DataFrame({
        "visibility": visibility,
        "humidity": [50.0] * n,
        "cloudcover": [10.0] * n,
        "tempmax": [35.0] * n,
        "tempmin": [25.0] * n,
        "preciptype": [None] * n,
    })


def test_dust_haze_index_uses_given_max_not_split_max() -> None:
    # Same visibility (6.0 km) in a "train" split with max 10.2 and a "test"
    # split whose own max is 6.0 must map to the same index value.
    train = add_custom_features(_frame([6.0, 10.2]), visibility_max=10.2)
    test = add_custom_features(_frame([6.0, 3.0]), visibility_max=10.2)
    assert train["dust_haze_index"].iloc[0] == pytest.approx(test["dust_haze_index"].iloc[0])
    assert test["dust_haze_index"].iloc[0] == pytest.approx(6.0 / 10.2 * 0.5)


def test_rejects_non_positive_max() -> None:
    with pytest.raises(ValueError):
        add_custom_features(_frame([5.0]), visibility_max=0)
