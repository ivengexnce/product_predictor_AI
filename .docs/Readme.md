# Smart Demand Forecasting AI (Retail / E-Commerce)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Predict future product demand to reduce stockouts and eliminate costly excess inventory.**

---

## 📌 Executive Summary & Business Value

In retail and e-commerce supply chains, inventory miscalculations directly harm the bottom line:
* **Stockouts**: Cause lost sales, customer churn, and depressed search rankings.
* **Overstocking**: Traps working capital, accrues warehousing fees, and leads to inventory markdowns.

**Smart Demand Forecasting AI** combines transactional history, temporal lag dynamics, calendar seasonality, and festive shopping surges (Black Friday, Cyber Monday, Christmas) with Machine Learning (LightGBM with anti-overfitting regularizers) to deliver **SKU-level demand forecasts**, automated **Safety Stock**, and actionable **Reorder Point (ROP)** recommendations.

```mermaid
flowchart TD
    A["Raw Transaction Logs (540K+ records)"] --> B["Data Sanitizer & Return Filter"]
    B --> C["Daily SKU Aggregation & Calendar Matrix"]
    C --> D["Feature Store: Lags, Rolling Stats, Holiday Surges"]
    D --> E["Forecasting Engine: LightGBM Regressor (log1p stabilized)"]
    E --> F["Predicted SKU Demand (Next 1-14 Days)"]
    F --> G["Inventory Optimizer: Safety Stock & ROP"]
    G --> H["FastAPI Inference Engine & Alerting"]
    H --> I["Supply Chain Action: Reorder / Prevent Stockout"]
```

---

## 🚀 Key Features

* **Multi-Granular Time-Series Modeling**: Daily and weekly SKU demand forecasts.
* **Holiday & Festival Modeling**: Built-in calendar features capturing peak shopping days (Black Friday, Cyber Monday, Christmas peak, Easter).
* **Inventory Optimization Engine**: Automatic derivation of:
  * **Safety Stock ($SS$)**: Accounts for demand volatility and supplier lead-time uncertainty.
  * **Reorder Point ($ROP$)**: Direct operational threshold to prevent out-of-stock events.
  * **Stockout Risk Severity Matrix**: Highlights critical items requiring urgent reorders.
* **Production-Grade FastAPI REST Service**: Interactive Swagger documentation, Pydantic data validation, and sub-200ms inference.
* **Comprehensive Documentation Suite**: Complete system design, architecture diagrams, threat modeling, and workflows.

---

## 📐 System Architecture

```mermaid
flowchart LR
    subgraph Data Pipeline
        D1["UCI / Kaggle Retail Dataset"] --> D2["Data Cleanser"]
        D2 --> D3["Feature Generator"]
    end

    subgraph Machine Learning
        D3 --> M1["Purged Temporal Split"]
        M1 --> M2["LightGBM Regressor (L1/L2 Regularized)"]
        M2 --> M3["Backtesting & Evaluation (WAPE, RMSE, MAE)"]
    end

    subgraph Operational Serving
        M2 --> S1["FastAPI Prediction Service"]
        S1 --> S2["Safety Stock & ROP Calculator"]
        S2 --> S3["ERP / Inventory Dashboard Alert"]
    end
```

---

## 📂 Project Structure

```
product_predictor_AI/
│
├── .docs/                         # Complete Documentation Suite
│   ├── PR.md                      # Product Requirements Document
│   ├── Architecture.md            # System Architecture & Technical Design
│   ├── Secrutiy.md                # Security, Threat Modeling & Governance
│   ├── workflow.md                # Operational & Engineering Workflows
│   ├── projectreview.md           # Interview Master Guide & Technical Concepts
│   └── Readme.md                  # Detailed Project Readme
│
├── data/                          # Dataset directory
│   ├── online_retail.zip          # Raw compressed archive
│   ├── Online Retail.xlsx         # Extracted Excel dataset
│   └── clean_transactions.csv     # Cleaned curated dataset (generated)
│
├── models/                        # Serialized Model Artifacts
│   ├── demand_model.joblib        # Trained LightGBM weights
│   └── model_metadata.json        # Training metadata & evaluation metrics
│
├── src/                           # Core source code
│   ├── __init__.py
│   ├── data_loader.py             # Data ingestion, cleaning, and preprocessing
│   ├── feature_engineering.py     # Vectorized lag, rolling, and festival features
│   ├── model.py                   # Regularized LightGBM training & evaluation
│   ├── inventory.py               # Safety stock, ROP, and stockout risk logic
│   └── api.py                     # FastAPI REST service
│
├── scripts/                       # Operational utility scripts
│   ├── download_dataset.py        # Automated dataset downloader
│   └── run_pipeline.py            # End-to-end pipeline execution runner
│
├── tests/                         # Unit and integration test suite
│   ├── __init__.py
│   ├── test_data.py               # Ingestion and cleaning tests
│   ├── test_features.py           # Feature engineering tests
│   ├── test_inventory.py          # Inventory formula and ROP tests
│   └── test_api.py                # FastAPI contract tests
│
├── requirements.txt               # Pinned project dependencies
└── README.md                      # Project root entry point
```

---

## 🛠️ Quickstart Guide

### 1. Set Up Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download and Clean Dataset
```bash
python scripts/download_dataset.py
```

### 3. Run End-to-End Pipeline
Execute data cleaning, feature generation, model training, and evaluation:
```bash
python scripts/run_pipeline.py
```

### 4. Start the Prediction API
```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```
Open interactive Swagger API documentation at: `http://localhost:8000/docs`

---

## 📊 Core Mathematical Formulations

### 1. Safety Stock ($SS$)
$$SS = Z \times \sqrt{L \cdot \sigma_D^2 + D^2 \cdot \sigma_L^2}$$
* $Z$: Service level factor ($Z = 1.65$ for 95%, $Z = 2.33$ for 99%)
* $L$: Supplier lead time (days)
* $\sigma_D$: Standard deviation of daily demand
* $D$: Average daily demand
* $\sigma_L$: Standard deviation of supplier lead time

### 2. Reorder Point ($ROP$)
$$ROP = (D \times L) + SS$$

### 3. Weighted Absolute Percentage Error (WAPE)
$$\text{WAPE} = \frac{\sum_{t=1}^N |y_t - \hat{y}_t|}{\sum_{t=1}^N y_t}$$

---

## 📚 Technical Documentation Index (in `.docs/`)
* [Product Requirements Document (PR.md)](file:///d:/github_repos/product_predictor_AI/.docs/PR.md)
* [System Architecture (Architecture.md)](file:///d:/github_repos/product_predictor_AI/.docs/Architecture.md)
* [Security & Governance (Secrutiy.md)](file:///d:/github_repos/product_predictor_AI/.docs/Secrutiy.md)
* [Engineering Workflows (workflow.md)](file:///d:/github_repos/product_predictor_AI/.docs/workflow.md)
* [Project Review & Interview Guide (projectreview.md)](file:///d:/github_repos/product_predictor_AI/.docs/projectreview.md)
