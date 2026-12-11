import pandas as pd
import numpy as np


# Columns that cause target leakage or are redundant — never use as model inputs
LEAKAGE_COLS = [
    'solarradiation',   # r=1.0 with target, same physical quantity
    'uvindex',          # r=0.93, derived from solarradiation
    'feelslike',        # r>0.96 with temp
    'feelslikemax',
    'feelslikemin',
    'windspeed',        # r=1.0 with windspeedmean
    'windspeedmax',
    'windspeedmin',
    'stations',         # identifier, no predictive value
    'Year',             # leaks split membership
]

SEASON_MAP = {12: 0, 1: 0, 2: 0,    # Winter
              3: 1,  4: 1, 5: 1,    # Spring
              6: 2,  7: 2, 8: 2, 9: 2,  # Monsoon
              10: 3, 11: 3}          # Post-monsoon

CONDITIONS_MAP = {
    'Clear':                  0,
    'Partially cloudy':       1,
    'Rain, Partially cloudy': 2,
    'Rain, Overcast':         2,
    'Rain':                   2,
    'Overcast':               3,
}


def drop_leakage_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Drop leakage and redundant columns."""
    existing = [c for c in LEAKAGE_COLS if c in df.columns]
    return df.drop(columns=existing)


def add_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add month, day_of_year, season, is_monsoon from datetime column."""
    df = df.copy()
    df['month']       = df['datetime'].dt.month
    df['day_of_year'] = df['datetime'].dt.dayofyear
    df['season']      = df['month'].map(SEASON_MAP)
    df['is_monsoon']  = (df['season'] == 2).astype(int)
    return df


def add_custom_features(df: pd.DataFrame, visibility_max: float) -> pd.DataFrame:
    """
    Add domain-specific features:
    - dust_haze_index: proxy for atmospheric attenuation
    - efficiency_factor: clear + dry conditions = better output
    - temp_range: proxy for clear sky days
    - is_rain: binary from preciptype

    visibility_max must come from the TRAIN split. Normalising each split by
    its own max (train 10.2 km, val 6.6 km, test 6.1 km) scales the same
    visibility to different index values in train and test.
    """
    if visibility_max <= 0:
        raise ValueError(f"visibility_max must be positive, got {visibility_max}")
    df = df.copy()
    df['dust_haze_index']   = (df['visibility'] / visibility_max) * \
                               (1 - df['humidity'] / 100)
    df['efficiency_factor'] = (1 - df['cloudcover'] / 100) * \
                               (1 - df['humidity'] / 100)
    df['temp_range']        = df['tempmax'] - df['tempmin']
    df['is_rain']           = (df['preciptype'] == 'rain').astype(int)
    return df


def encode_categoricals(train: pd.DataFrame,
                         val: pd.DataFrame,
                         test: pd.DataFrame):
    """
    Encode town name and weather conditions.
    Mapping is ALWAYS fit on train only.
    Returns (train, val, test, town_map).
    """
    # Town ordinal encoding
    town_order = sorted(train['name'].unique())
    town_map   = {town: i for i, town in enumerate(town_order)}

    for df in [train, val, test]:
        df['town_encoded']      = df['name'].map(town_map)
        df['conditions_encoded'] = df['conditions'].map(CONDITIONS_MAP).fillna(1).astype(int)
        df.drop(columns=['name', 'preciptype', 'conditions'], inplace=True)

    return train, val, test, town_map


def fix_zero_energy(train: pd.DataFrame,
                    val: pd.DataFrame,
                    test: pd.DataFrame):
    """
    Replace solarenergy=0 rows with town-month median.
    Median computed from non-zero train rows only — no leakage.
    Returns (train, val, test, town_month_median).
    """
    non_zero_mask = train['solarenergy'] != 0
    town_month_median = (
        train[non_zero_mask]
        .groupby(['town_encoded', 'month'])['solarenergy']
        .median()
    )

    def _fix(df):
        df = df.copy()
        zero_mask = df['solarenergy'] == 0
        for idx in df[zero_mask].index:
            key = (df.at[idx, 'town_encoded'], df.at[idx, 'month'])
            if key in town_month_median:
                df.at[idx, 'solarenergy'] = town_month_median[key]
        return df

    train = _fix(train)
    val   = _fix(val)
    test  = _fix(test)

    return train, val, test, town_month_median


def build_features(train: pd.DataFrame,
                   val: pd.DataFrame,
                   test: pd.DataFrame,
                   target: str = 'solarenergy'):
    """
    Full feature engineering pipeline in correct order.
    Call after clean_sealevelpressure().
    Returns X_train, X_val, X_test, y_train, y_val, y_test, artifacts dict.
    """
    # 1. Drop leakage
    train, val, test = [drop_leakage_cols(df) for df in [train, val, test]]

    # 2. Datetime features
    train, val, test = [add_datetime_features(df) for df in [train, val, test]]

    # 3. Custom features (normalisation constant fit on train only)
    visibility_max = float(train['visibility'].max())
    train, val, test = [add_custom_features(df, visibility_max) for df in [train, val, test]]

    # 4. Encode categoricals (fit on train only)
    train, val, test, town_map = encode_categoricals(train, val, test)

    # 5. Fix zero energy (fit on train only)
    train, val, test, town_month_median = fix_zero_energy(train, val, test)

    # 6. Drop datetime — info already extracted
    for df in [train, val, test]:
        df.drop(columns=['datetime'], inplace=True, errors='ignore')

    # 7. Split X/y
    X_train, y_train = train.drop(columns=[target]), train[target]
    X_val,   y_val   = val.drop(columns=[target]),   val[target]
    X_test,  y_test  = test.drop(columns=[target]),  test[target]

    artifacts = {
        'town_map':          town_map,
        'town_month_median': town_month_median,
        'feature_cols':      X_train.columns.tolist(),
        'visibility_max':    visibility_max,
    }

    return X_train, X_val, X_test, y_train, y_val, y_test, artifacts

def add_days_since_rain(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute days since last rain, per town, in chronological order.
    Resets to 0 on any day with precip > 0.
    """
    df = df.copy().sort_values(['name', 'datetime'])

    def _days_since(group):
        group = group.sort_values('datetime')
        rained = group['precip'] > 0
        days_since = np.zeros(len(group))
        counter = 999
        for i, r in enumerate(rained):
            counter = 0 if r else counter + 1
            days_since[i] = min(counter, 999)
        return pd.Series(days_since, index=group.index)

    df['days_since_rain'] = df.groupby('name', group_keys=False).apply(_days_since)
    return df


def add_soiling_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Soiling risk score (0-3): counts how many soiling-promoting
    conditions are present on a given day.
      - high_wind: windspeedmean > 75th percentile (dust-carrying wind)
      - high_humidity: humidity > 65 (particle adhesion to panel surface)
      - dry_period: days_since_rain > 7 (no natural rain-cleaning recently)
    """
    df = df.copy()
    wind_threshold = df['windspeedmean'].quantile(0.75)

    high_wind     = df['windspeedmean'] > wind_threshold
    high_humidity = df['humidity'] > 65
    dry_period    = df['days_since_rain'] > 7

    df['soiling_risk_score'] = (
        high_wind.astype(int) + high_humidity.astype(int) + dry_period.astype(int)
    )
    return df


def add_cleaning_trigger(df: pd.DataFrame,
                          risk_threshold: int = 2,
                          dry_days_threshold: int = 14) -> pd.DataFrame:
    """
    Flags days where panel cleaning is recommended:
    soiling_risk_score >= risk_threshold AND days_since_rain >= dry_days_threshold
    (i.e. high soiling conditions persisted with no natural rain-cleaning).
    """
    df = df.copy()
    df['needs_cleaning'] = (
        (df['soiling_risk_score'] >= risk_threshold) &
        (df['days_since_rain'] >= dry_days_threshold)
    )
    return df


def count_cleaning_events(df: pd.DataFrame) -> pd.Series:
    """
    Count cleaning EVENTS per town (consecutive flagged days = 1 event,
    not 1 per day — you wouldn't clean every single day of a dry spell).
    Returns a Series indexed by town name.
    """
    def _count(group):
        flags = group.sort_values('datetime')['needs_cleaning'].values
        events, prev = 0, False
        for f in flags:
            if f and not prev:
                events += 1
            prev = f
        return events

    return df.groupby('name').apply(_count)


def soiling_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full soiling analysis pipeline on a dataframe with datetime parsed."""
    df = add_days_since_rain(df)
    df = add_soiling_risk_score(df)
    df = add_cleaning_trigger(df)
    return df