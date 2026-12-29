"""Unit tests for Feature Engineering and Festival Modeling."""

import pandas as pd
from src.feature_engineering import (
    add_calendar_and_festival_features,
    add_lag_and_rolling_features,
)


def test_calendar_features():
    df = pd.DataFrame({
        "stock_code": ["SKU1", "SKU1", "SKU1"],
        "date": ["2011-12-05", "2011-12-25", "2011-11-25"],
        "daily_quantity": [10.0, 5.0, 50.0],
    })
    enriched = add_calendar_and_festival_features(df)
    
    # 2011-12-05 is within Christmas rush
    assert enriched.loc[0, "is_christmas_rush"] == 1
    assert enriched.loc[0, "days_to_christmas"] == 20
    
    # 2011-11-25 is Black Friday season
    assert enriched.loc[2, "is_black_friday_season"] == 1
    assert enriched.loc[2, "is_q4_peak"] == 1


def test_lag_features():
    df = pd.DataFrame({
        "stock_code": ["SKU1"] * 10,
        "date": pd.date_range("2011-01-01", periods=10, freq="D"),
        "daily_quantity": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    })
    lagged = add_lag_and_rolling_features(df, lags=[1, 7], windows=[3])
    
    assert "lag_1" in lagged.columns
    assert "lag_7" in lagged.columns
    assert "rolling_mean_3" in lagged.columns
    
    # On day index 1 (value 20), lag_1 should be 10
    assert lagged.loc[1, "lag_1"] == 10.0

