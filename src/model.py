"""Demand Forecasting Model Training, Evaluation, and Serialization Module.

Uses LightGBM with log1p target stabilization, L1/L2 regularization,
and retail-standard metrics (WAPE, MAE, RMSE) to prevent overfitting.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any, Tuple, List, Optional
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes industry-standard retail demand metrics (WAPE, MAE, RMSE, Bias)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), a_min=0.0, a_max=None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    
    total_actual = float(np.sum(y_true))
    total_abs_error = float(np.sum(np.abs(y_true - y_pred)))
    
    wape = (total_abs_error / total_actual) if total_actual > 0 else 0.0
    bias = float(np.sum(y_pred - y_true) / total_actual) if total_actual > 0 else 0.0

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "WAPE": round(wape, 4),
        "Bias": round(bias, 4),
    }


def temporal_train_test_split(
    df: pd.DataFrame,
    date_col: str = "date",
    test_days: int = 60,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Splits time series data strictly chronologically to prevent lookahead leakage."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    split_date = df[date_col].max() - pd.Timedelta(days=test_days)

    train_df = df[df[date_col] <= split_date].copy()
    test_df = df[df[date_col] > split_date].copy()

    return train_df, test_df


class DemandForecaster:
    """Robust Gradient Boosted Demand Forecaster with Anti-Overfitting Safeguards."""

    def __init__(self, model_type: str = "lightgbm", use_log_transform: bool = True):
        self.model_type = model_type
        self.use_log_transform = use_log_transform
        self.model = None
        self.feature_names: List[str] = []
        self.metrics: Dict[str, float] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        feature_names: Optional[List[str]] = None,
    ):
        """Fits the regularized LightGBM model."""
        self.feature_names = feature_names if feature_names is not None else list(X_train.columns)
        X_tr = X_train[self.feature_names]

        # Target transform to handle positive skewness & prevent extreme outlier overfitting
        y_tr_fit = np.log1p(np.clip(y_train, a_min=0, a_max=None)) if self.use_log_transform else y_train

        # Conservative tree architecture designed to prevent overfitting
        self.model = lgb.LGBMRegressor(
            objective="regression_l1",  # Optimizes MAE directly (outlier-resistant)
            n_estimators=120,
            learning_rate=0.04,
            max_depth=4,                # Shallow depth avoids memorizing sparse dates
            num_leaves=15,              # Restricts complex leaf partitions
            min_child_samples=25,       # Demands minimum support per leaf
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,              # L1 Regularization (feature sparsity)
            reg_lambda=1.0,             # L2 Regularization (weight penalty)
            random_state=42,
            verbose=-1,
        )
        self.model.fit(X_tr, y_tr_fit)

        if X_val is not None and y_val is not None:
            val_preds = self.predict(X_val)
            self.metrics = calculate_metrics(y_val, val_preds)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Infers SKU demand and inverts log transform."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        raw_pred = self.model.predict(X[self.feature_names])
        preds = np.expm1(raw_pred) if self.use_log_transform else raw_pred
        return np.clip(preds, a_min=0.0, a_max=None)

    def save(self, model_dir: str):
        """Persists model artifact and metadata."""
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.model, os.path.join(model_dir, "demand_model.joblib"))
        metadata = {
            "model_type": self.model_type,
            "use_log_transform": self.use_log_transform,
            "feature_names": self.feature_names,
            "metrics": self.metrics,
        }
        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

    @classmethod
    def load(cls, model_dir: str) -> "DemandForecaster":
        """Loads serialized model artifact."""
        meta_path = os.path.join(model_dir, "model_metadata.json")
        model_path = os.path.join(model_dir, "demand_model.joblib")

        with open(meta_path, "r") as f:
            meta = json.load(f)

        instance = cls(
            model_type=meta.get("model_type", "lightgbm"),
            use_log_transform=meta.get("use_log_transform", True),
        )
        instance.model = joblib.load(model_path)
        instance.feature_names = meta.get("feature_names", [])
        instance.metrics = meta.get("metrics", {})
        return instance
