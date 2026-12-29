"""Feature Engineering Module for Smart Demand Forecasting AI.

Generates temporal aggregations, autoregressive lags, rolling statistics,
and retail calendar/festival seasonality indicators.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional


def aggregate_daily_demand(df: pd.DataFrame, top_n_skus: Optional[int] = None) -> pd.DataFrame:
    """Aggregates transactional sales into daily SKU-level demand."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["invoice_date"]).dt.floor("D")

    if top_n_skus is not None:
        top_skus = df.groupby("stock_code")["quantity"].sum().nlargest(top_n_skus).index
        df = df[df["stock_code"].isin(top_skus)]

    daily = df.groupby(["stock_code", "date"]).agg(
        daily_quantity=("quantity", "sum"),
        avg_unit_price=("unit_price", "mean"),
        total_revenue=("total_amount", "sum"),
        transaction_count=("invoice_no", "nunique"),
    ).reset_index()

    # Reindex over full date range per SKU to account for intermittent zero-sales days
    all_dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    skus = daily["stock_code"].unique()
    grid = pd.MultiIndex.from_product([skus, all_dates], names=["stock_code", "date"]).to_frame().reset_index(drop=True)

    merged = pd.merge(grid, daily, on=["stock_code", "date"], how="left")
    merged["daily_quantity"] = merged["daily_quantity"].fillna(0.0)
    merged["avg_unit_price"] = merged.groupby("stock_code")["avg_unit_price"].ffill().bfill()
    merged["total_revenue"] = merged["total_revenue"].fillna(0.0)
    merged["transaction_count"] = merged["transaction_count"].fillna(0.0)

    return merged.sort_values(by=["stock_code", "date"]).reset_index(drop=True)


def add_calendar_and_festival_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies vectorized calendar dynamics and holiday/festival impact flags."""
    df = df.copy()
    dates = pd.to_datetime(df["date"])

    # Calendar features (vectorized)
    df["day_of_week"] = dates.dt.day_of_week
    df["day_of_month"] = dates.dt.day
    df["month"] = dates.dt.month
    df["quarter"] = dates.dt.quarter
    df["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    # Festival & Holiday dynamics (vectorized, O(1) in C)
    years = dates.dt.year.astype(str)
    xmas_dates = pd.to_datetime(years + "-12-25")
    xmas_diff = (xmas_dates - dates).dt.days
    df["days_to_christmas"] = np.where(xmas_diff < 0, xmas_diff + 365, xmas_diff)

    df["is_christmas_rush"] = ((df["month"] == 12) & (df["day_of_month"].between(1, 23))).astype(int)
    df["is_boxing_week"] = ((df["month"] == 12) & (df["day_of_month"] >= 26)).astype(int)
    df["is_black_friday_season"] = ((df["month"] == 11) & (df["day_of_month"] >= 20)).astype(int)
    df["is_valentines_rush"] = ((df["month"] == 2) & (df["day_of_month"].between(1, 14))).astype(int)
    df["is_q4_peak"] = (df["quarter"] == 4).astype(int)

    return df


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    target_col: str = "daily_quantity",
    lags: List[int] = [1, 7, 14, 21, 28],
    windows: List[int] = [7, 14, 30]
) -> pd.DataFrame:
    """Computes autoregressive lags and rolling statistics per SKU."""
    df = df.copy()
    grouped = df.groupby("stock_code")[target_col]

    for lag in lags:
        df[f"lag_{lag}"] = grouped.shift(lag)

    shifted = grouped.shift(1)
    for w in windows:
        rolling = shifted.rolling(window=w, min_periods=1)
        df[f"rolling_mean_{w}"] = rolling.mean()
        df[f"rolling_std_{w}"] = rolling.std().fillna(0.0)

    feature_cols = [f"lag_{l}" for l in lags] + [f"rolling_{s}_{w}" for w in windows for s in ["mean", "std"]]
    df[feature_cols] = df[feature_cols].fillna(0.0)

    return df


def build_feature_pipeline(df: pd.DataFrame, top_n_skus: Optional[int] = 50) -> Tuple[pd.DataFrame, List[str]]:
    """End-to-end feature pipeline execution."""
    daily_df = aggregate_daily_demand(df, top_n_skus=top_n_skus)
    daily_df = add_calendar_and_festival_features(daily_df)
    daily_df = add_lag_and_rolling_features(daily_df)

    excluded = {"stock_code", "date", "daily_quantity", "total_revenue"}
    feature_cols = [c for c in daily_df.columns if c not in excluded]

    return daily_df, feature_cols
