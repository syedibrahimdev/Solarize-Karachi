import pandas as pd
import numpy as np


def load_raw(path: str) -> pd.DataFrame:
    """Load raw CSV and parse datetime column."""
    df = pd.read_csv(path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    return df


def temporal_split(df: pd.DataFrame):
    """
    Split into train/val/test using strict year boundaries.
    Train: 2011-2018 | Val: 2019-2020 | Test: 2021
    Returns (train, val, test) — no Year column in outputs.
    """
    df = df.copy()
    df['Year'] = df['datetime'].dt.year

    train = df[df['Year'] <= 2018].copy()
    val   = df[(df['Year'] >= 2019) & (df['Year'] <= 2020)].copy()
    test  = df[df['Year'] == 2021].copy()

    for split in [train, val, test]:
        split.drop(columns=['Year'], inplace=True)

    assert len(set(train['datetime']) & set(val['datetime'])) == 0, "Train/Val date overlap!"
    assert len(set(val['datetime'])   & set(test['datetime'])) == 0, "Val/Test date overlap!"

    return train, val, test


def clean_sealevelpressure(train: pd.DataFrame,
                            val: pd.DataFrame,
                            test: pd.DataFrame):
    """
    Impute sealevelpressure with no leakage:
    - Train: town-wise linear interpolation + ffill/bfill
    - Val/Test: town-wise linear interpolation, fallback to train town means
    Returns cleaned (train, val, test).
    """
    # Fit town means on train only
    historical_means = train.groupby('name')['sealevelpressure'].mean()

    def _clean_train(df):
        df = df.copy()
        df['sealevelpressure'] = (
            df.groupby('name')['sealevelpressure']
            .transform(lambda x: x.interpolate(method='linear').ffill().bfill())
        )
        return df

    def _clean_val_test(df, fallback):
        df = df.copy()
        df['sealevelpressure'] = (
            df.groupby('name')['sealevelpressure']
            .transform(lambda x: x.interpolate(method='linear'))
        )
        df['sealevelpressure'] = df['sealevelpressure'].fillna(
            df['name'].map(fallback)
        )
        return df

    train = _clean_train(train)
    val   = _clean_val_test(val,  historical_means)
    test  = _clean_val_test(test, historical_means)

    assert train['sealevelpressure'].isnull().sum() == 0, "Train sealevelpressure has NaNs!"
    assert val['sealevelpressure'].isnull().sum()   == 0, "Val sealevelpressure has NaNs!"
    assert test['sealevelpressure'].isnull().sum()  == 0, "Test sealevelpressure has NaNs!"

    return train, val, test