"""End-to-End Execution Pipeline for Smart Demand Forecasting AI.

Executes:
1. Data loading and cleansing from Online Retail dataset.
2. Temporal aggregation and holiday/festival feature engineering.
3. Temporal train/test splitting.
4. Model training (LightGBM) with anti-overfitting regularizers.
5. Model serialization to models/ directory.
6. Sample inventory optimization & stockout check.
"""

import os
import sys
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_loader import load_raw_data, clean_retail_data, save_clean_data
from src.feature_engineering import build_feature_pipeline
from src.model import temporal_train_test_split, DemandForecaster
from src.inventory import evaluate_stockout_risk


def main():
    print("=" * 65)
    print("  SMART DEMAND FORECASTING AI - END-TO-END PIPELINE")
    print("=" * 65)

    data_dir = os.path.join(ROOT_DIR, "data")
    clean_csv_path = os.path.join(data_dir, "clean_transactions.csv")
    model_dir = os.path.join(ROOT_DIR, "models")

    # Step 1: Data Ingestion & Cleansing
    print("\n--- [Step 1/5] Ingesting & Cleansing Retail Transactions ---")
    if os.path.exists(clean_csv_path):
        print(f"Loading existing curated dataset: {clean_csv_path}")
        clean_df = pd.read_csv(
            clean_csv_path,
            parse_dates=["invoice_date"],
            dtype={"invoice_no": str, "stock_code": str},
            low_memory=False,
        )
    else:
        raw_df = load_raw_data()
        clean_df = clean_retail_data(raw_df)
        save_clean_data(clean_df, clean_csv_path)

    # Step 2: Feature Engineering & Festival Seasonality
    print("\n--- [Step 2/5] Engineering Temporal & Festival Features ---")
    feature_matrix, feature_cols = build_feature_pipeline(clean_df, top_n_skus=30)
    print(f"Engineered {len(feature_cols)} features for {feature_matrix['stock_code'].nunique()} SKUs.")

    # Step 3: Temporal Train / Test Split
    print("\n--- [Step 3/5] Temporal Splitting (60-day test horizon) ---")
    train_df, test_df = temporal_train_test_split(feature_matrix, date_col="date", test_days=60)
    print(f"Train samples: {len(train_df):,} | Test samples: {len(test_df):,}")

    X_train = train_df[feature_cols]
    y_train = train_df["daily_quantity"]
    X_test = test_df[feature_cols]
    y_test = test_df["daily_quantity"]

    # Step 4: Model Training & Evaluation (Anti-Overfitting LightGBM)
    print("\n--- [Step 4/5] Training Regularized Demand Forecaster ---")
    forecaster = DemandForecaster(model_type="lightgbm", use_log_transform=True)
    forecaster.fit(X_train, y_train, X_val=X_test, y_val=y_test, feature_names=feature_cols)

    print("Model Test Evaluation Metrics:")
    for metric_name, val in forecaster.metrics.items():
        print(f"  {metric_name}: {val}")

    forecaster.save(model_dir)

    # Step 5: Inventory Optimization & Stockout Risk Demo
    print("\n--- [Step 5/5] Inventory Stockout & Reorder Point Demo ---")
    sample_sku = feature_matrix["stock_code"].iloc[0]
    sku_data = test_df[test_df["stock_code"] == sample_sku]
    
    actual_mean = float(sku_data["daily_quantity"].mean()) if len(sku_data) > 0 else 25.0
    actual_std = float(sku_data["daily_quantity"].std()) if len(sku_data) > 0 else 6.0

    print(f"Target SKU: {sample_sku} (Mean Daily: {actual_mean:.1f} | StdDev: {actual_std:.1f})")

    # Simulation Scenario: Current on-hand stock is low
    simulated_stock = 40.0
    risk = evaluate_stockout_risk(
        current_stock=simulated_stock,
        daily_demand_mean=actual_mean,
        daily_demand_std=actual_std,
        lead_time_days=7.0,
        service_level=0.95,
    )

    print("\nStockout Risk Assessment:")
    print(f"  Current On-Hand Stock : {risk['current_stock']} units")
    print(f"  Dynamic Safety Stock  : {risk['safety_stock']} units")
    print(f"  Reorder Point (ROP)   : {risk['reorder_point']} units")
    print(f"  Days of Supply        : {risk['days_of_supply']} days")
    print(f"  Severity Status       : {risk['severity']}")
    print(f"  Action Recommendation : {risk['action_recommendation']}")
    print(f"  Suggested Order Qty   : {risk['suggested_order_quantity']} units")

    print("\n" + "=" * 65)
    print("  PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    main()

