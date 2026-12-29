# Operational & Engineering Workflows: Smart Demand Forecasting AI

## 1. End-to-End System Workflow

The Smart Demand Forecasting platform coordinates data acquisition, temporal preprocessing, machine learning training, and inventory optimization into a unified, reproducible lifecycle.

```mermaid
flowchart TD
    subgraph WF1["1. Data Ingestion & Cleansing Workflow"]
        A1["Download Raw Online Retail Data"] --> A2["Extract & Validate Schema"]
        A2 --> A3["Filter Cancellations (InvoiceNo ~ C) & Bad Rows"]
        A3 --> A4["Save Clean Curated Dataset (Parquet / CSV)"]
    end

    subgraph WF2["2. Feature Engineering Workflow"]
        B1["Temporal Resampling (Daily SKU Sales)"]
        B2["Compute Autoregressive Lags (t-1 to t-28)"]
        B3["Compute Rolling Averages & Volatility (7d, 14d, 30d)"]
        B4["Enrich with UK Holidays & Calendar Trends"]
        B1 --> B2 & B3 & B4 --> B5["Compile Model Feature Matrix"]
    end

    subgraph WF3["3. Model Training & Evaluation Workflow"]
        C1["Purged Temporal Train/Val Split"]
        C2["Train Baseline Models (Moving Average)"]
        C3["Train Gradient Boosters (LightGBM & XGBoost)"]
        C4["Calculate WAPE, MAE, RMSE"]
        C5["Serialize Champion Model Artifacts (.joblib)"]
        C1 --> C2 & C3 --> C4 --> C5
    end

    subgraph WF4["4. Inventory Decision & Reorder Workflow"]
        D1["Generate Demand Forecast (Horizon 1-14 Days)"]
        D2["Calculate Safety Stock (SS) with Lead Time"]
        D3["Compute Reorder Point: ROP = (Demand * L) + SS"]
        D4["Stockout Risk Assessment & Alert Generation"]
        D1 --> D2 --> D3 --> D4
    end

    subgraph WF5["5. Serving & Integration Workflow"]
        E1["FastAPI Inference Service"]
        E2["Batch Forecasting Cron Runner"]
        E3["Supply Chain Dashboard & Webhook Dispatch"]
        E1 & E2 --> E3
    end

    WF1 --> WF2 --> WF3 --> WF4 --> WF5
```

---

## 2. Data Ingestion & Transformation Workflow

```mermaid
sequenceDiagram
    autonumber
    participant Source as UCI / Kaggle Source
    participant Loader as Data Ingestion Script
    participant Validator as Data Sanitizer
    participant Storage as Processed Data Store

    Loader->>Source: Fetch Compressed Dataset (online_retail.zip)
    Source-->>Loader: Archive Downloaded
    Loader->>Loader: Unzip & Parse (.xlsx / .csv)
    Loader->>Validator: Stream Raw Transactions
    Validator->>Validator: Remove Invoices with 'C' (Cancellations)
    Validator->>Validator: Filter Quantity <= 0 & UnitPrice <= 0
    Validator->>Validator: Standardize Column Names & Date Format
    Validator-->>Storage: Write Curated `clean_transactions.csv`
```

---

## 3. Feature Generation & Windowing Workflow

```mermaid
flowchart LR
    Clean["Clean Transactions"] --> Agg["Resample by SKU & Day"]
    
    subgraph Feature Extractors
        Agg --> Lag["Lag Generator: [1, 7, 14, 28, 365]"]
        Agg --> Roll["Rolling Stats: 7d, 14d, 30d Mean & Std"]
        Agg --> Cal["Calendar: DayOfWeek, Month, IsWeekend"]
        Agg --> Fest["Holiday Flags: Black Friday, Christmas, Easter"]
    end

    Lag & Roll & Cal & Fest --> Merge["Feature Union & Missing Value Imputation"]
    Merge --> Out["Feature Store / Training Matrix"]
```

---

## 4. Model Training & Champion-Challenger Workflow

```mermaid
flowchart TD
    Data["Feature Matrix"] --> Split["Temporal Split: Train (2010-12 to 2011-09) | Test (2011-10 to 2011-12)"]
    Split --> M1["Candidate 1: Moving Average Baseline"]
    Split --> M2["Candidate 2: LightGBM Regressor"]
    Split --> M3["Candidate 3: XGBoost Regressor"]

    M1 & M2 & M3 --> Eval["Backtesting & Metric Calculation (WAPE, MAE, RMSE)"]
    Eval --> Comp{"Does Candidate beat Baseline WAPE by >= 15%?"}
    Comp -- Yes --> Reg["Promote to Champion in Model Registry"]
    Comp -- No --> Reject["Reject Model & Flag Warning"]
    Reg --> Save["Save Model Artifacts (model.joblib, metadata.json)"]
```

---

## 5. Stockout Prevention & Reorder Alert Workflow

```mermaid
flowchart TD
    Start["Daily Reorder Evaluation Trigger"] --> Fetch["Fetch Forecast D and Current Stock I for SKU"]
    Fetch --> Param["Retrieve Lead Time L and Service Level Z"]
    Param --> Calc["Calculate ROP = (D * L) + Z * sqrt(L * σ_D² + D² * σ_L²)"]
    Calc --> Check{"Is Current Stock I <= ROP?"}
    
    Check -- Yes --> Crit{"Is Stock I <= 0.5 * Safety Stock?"}
    Crit -- Yes --> Urgent["CRITICAL STOCKOUT RISK: Expedite Order Immediately"]
    Crit -- No --> Warning["WARNING: Standard Reorder Point Reached"]
    Check -- No --> Healthy["HEALTHY: Stock Adequate for Lead Time Horizon"]

    Urgent & Warning --> Notify["Dispatch Notification (ERP API / Webhook / Log)"]
```

---

## 6. Continuous Integration & Deployment (CI/CD) Workflow

```mermaid
flowchart LR
    Push["Git Commit & Push"] --> Lint["Lint & Syntax Check (Flake8 / Ruff)"]
    Lint --> Test["Run Unit & Integration Tests (pytest)"]
    Test --> Gate{"Tests & Coverage Passed?"}
    Gate -- No --> Fail["Fail Build & Alert Developer"]
    Gate -- Yes --> Build["Build Docker Container Image"]
    Build --> Deploy["Deploy to Production / Container Service"]
    Deploy --> HealthCheck["Run /health Smoke Test"]
```
