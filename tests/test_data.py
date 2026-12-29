"""Unit tests for Data Cleaning and Ingestion."""

import pandas as pd
from src.data_loader import clean_retail_data


def test_clean_retail_data():
    raw_data = {
        "InvoiceNo": ["536365", "C536379", "536366", "536367", "536368"],
        "StockCode": ["85123A", "D", "71053", "POST", "84406B"],
        "Description": ["WHITE HANGING HEART", "Discount", "WHITE METAL LANTERN", "POSTAGE", "CREAM CUPID"],
        "Quantity": [6, -1, 0, 10, 8],
        "InvoiceDate": ["2010-12-01 08:26:00"] * 5,
        "UnitPrice": [2.55, 27.50, 3.39, 18.0, -1.0],
        "CustomerID": [17850, 14527, 17850, 12345, 17850],
        "Country": ["United Kingdom"] * 5,
    }
    df = pd.DataFrame(raw_data)
    cleaned = clean_retail_data(df)

    # Invoices:
    # 536365: valid (qty 6, price 2.55, valid code) -> KEPT
    # C536379: cancellation -> DROPPED
    # 536366: quantity 0 -> DROPPED
    # 536367: stock_code POST -> DROPPED (admin code)
    # 536368: price -1.0 -> DROPPED
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["invoice_no"] == "536365"
    assert cleaned.iloc[0]["stock_code"] == "85123A"
    assert cleaned.iloc[0]["quantity"] == 6

