"""Data Ingestion and Preprocessing Module for E-Commerce Retail Dataset.

Processes transaction records from Excel or CSV formats, cleans anomalies,
removes cancellations and administrative lines, and outputs a curated dataset.
"""

import os
import pandas as pd
from typing import Optional, Tuple


def get_default_data_paths() -> Tuple[str, str, str]:
    """Returns paths for raw excel, raw zip, and cleaned CSV."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    excel_path = os.path.join(data_dir, "Online Retail.xlsx")
    zip_path = os.path.join(data_dir, "online_retail.zip")
    clean_csv_path = os.path.join(data_dir, "clean_transactions.csv")
    return excel_path, zip_path, clean_csv_path


def load_raw_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """Loads raw transactions from Excel (.xlsx) or CSV format.
    
    Args:
        file_path: Optional path to data file. If omitted, uses default data dir.
        
    Returns:
        pd.DataFrame containing raw transactional records.
    """
    if file_path is None:
        excel_path, _, clean_path = get_default_data_paths()
        if os.path.exists(clean_path):
            print(f"Loading pre-cleaned dataset from {clean_path}...")
            return pd.read_csv(
                clean_path,
                parse_dates=["invoice_date"],
                dtype={"invoice_no": str, "stock_code": str},
                low_memory=False,
            )
        file_path = excel_path

    print(f"Reading dataset from {file_path}...")
    if file_path.endswith(".xlsx"):
        df = pd.read_excel(file_path, engine="openpyxl")
    elif file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

    print(f"Loaded {len(df):,} raw records across {df.shape[1]} columns.")
    return df


def clean_retail_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans raw retail transaction records.
    
    1. Normalizes column names.
    2. Filters cancellations (InvoiceNo containing 'C').
    3. Excludes non-positive quantities (returns/adjustments).
    4. Excludes non-positive unit prices (free gifts/errors).
    5. Filters non-product admin codes (POST, D, BANK CHARGES, etc.).
    6. Converts InvoiceDate to datetime and trims whitespace.

    Args:
        df: Raw DataFrame.

    Returns:
        Curated pd.DataFrame ready for time-series aggregation.
    """
    df = df.copy()

    # 1. Normalize column names
    column_mapping = {
        "InvoiceNo": "invoice_no",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "UnitPrice": "unit_price",
        "CustomerID": "customer_id",
        "Country": "country",
    }
    df = df.rename(columns=lambda c: column_mapping.get(c, c.lower().replace(" ", "_")))

    # 2. String conversion & strip whitespace
    df["invoice_no"] = df["invoice_no"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].fillna("UNKNOWN").astype(str).str.strip()

    # 3. Filter cancellations (InvoiceNo starting with 'C')
    initial_len = len(df)
    is_cancellation = df["invoice_no"].str.startswith("C", na=False)
    df = df[~is_cancellation]

    # 4. Filter positive quantities and unit prices
    df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]

    # 5. Filter out non-merchandise administrative codes
    admin_codes = {"POST", "D", "DOT", "M", "BANK CHARGES", "PADS", "CRUK", "C2", "AMAZONFEE"}
    df = df[~df["stock_code"].isin(admin_codes)]

    # 6. Parse timestamps
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["date"] = df["invoice_date"].dt.date
    df["total_amount"] = df["quantity"] * df["unit_price"]

    cleaned_len = len(df)
    print(f"Data cleaning complete: {cleaned_len:,} valid records retained "
          f"({initial_len - cleaned_len:,} dropped / {((initial_len - cleaned_len)/initial_len)*100:.1f}% filtered).")

    return df


def save_clean_data(df: pd.DataFrame, output_path: Optional[str] = None) -> str:
    """Saves cleaned DataFrame to CSV for fast access."""
    if output_path is None:
        _, _, output_path = get_default_data_paths()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved clean curated transactions to {output_path}")
    return output_path


if __name__ == "__main__":
    raw_df = load_raw_data()
    cleaned_df = clean_retail_data(raw_df)
    save_clean_data(cleaned_df)
