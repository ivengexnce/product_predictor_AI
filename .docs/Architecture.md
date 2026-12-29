# System Architecture: Smart Demand Forecasting AI

## 1. Architectural Overview & Design Philosophy

The **Smart Demand Forecasting AI** platform is engineered as a modular, decoupled, and event-ready predictive analytics system for retail and e-commerce supply chains. 

The architecture balances **batch training accuracy** with **low-latency serving**, addressing high transaction volatility, seasonal spikes (e.g., Black Friday, Christmas), intermittent demand for long-tail products, and stockout mitigation.

```mermaid
flowchart TD
    subgraph Data Layer
        A1["Raw Ingestion: UK Online Retail Data (.xlsx / .csv)"]
        A2["Data Cleaning & Validation Layer"]
        A3["Parquet Analytical Data Store / Lakehouse"]
    end

    subgraph Feature Engineering & Time-Series Pipeline
        B1["Temporal Aggregation (Daily / Weekly per SKU)"]
        B2["Lag Generators (t-1, t-7, t-14, t-28, t-365)"]
        B3["Rolling Statistics (Mean, Std, Min, Max over 7/14/30d)"]
        B4["Calendar & Festival Features (UK Holidays, Q4 Peak)"]
        B5["Customer & Pricing Dynamics (RFM & Unit Price Trends)"]
    end

    subgraph Machine Learning & Modeling Engine
        C1["Baseline Models (Moving Avg, Holt-Winters, ARIMA)"]
        C2["Gradient Boosting Engine (LightGBM / XGBoost Regressor)"]
        C3["Ensemble & Forecast Stacking"]
        C4["Time-Series Split Cross-Validation (Purged & Blocked)"]
        C5["Evaluation & Backtesting (WAPE, MAE, RMSE)"]
    end

    subgraph Decision & Inventory Engine
        D1["Forecast Distribution & Variance"]
        D2["Safety Stock (SS) Calculation"]
        D3["Reorder Point (ROP) Calculation"]
        D4["Stockout Risk Classifier & Urgency Matrix"]
    end

    subgraph Serving & Integration Layer
        E1["FastAPI REST Inference Service"]
        E2["Batch Forecasting Job Runner"]
        E3["Alerting System (Webhook / Slack / Email)"]
        E4["Interactive Web Dashboard / BI Export"]
    end

    A1 --> A2 --> A3
    A3 --> B1
    B1 --> B2 & B3 & B4 & B5
    B2 & B3 & B4 & B5 --> C4 --> C2 & C1
    C2 & C1 --> C3 --> C5
    C3 --> D1
    D1 --> D2 --> D3 --> D4
    D3 & D4 --> E1 & E2
    E2 --> E3 & E4
```

---

## 2. Ingestion & Data Cleansing Layer

### 2.1 Raw Data Schema
The system consumes raw transaction records containing:
* `InvoiceNo`: Unique 6-digit transaction identifier. Invoices starting with `'C'` indicate cancellations/returns.
* `StockCode`: 5-digit product code or alphanumeric service identifier.
* `Description`: Nominal product name.
* `Quantity`: Quantity of units purchased per transaction (negative for returns/refunds).
* `InvoiceDate`: Timestamp of transaction (`YYYY-MM-DD HH:MM:SS`).
* `UnitPrice`: Product unit price in GBP Sterling (£).
* `CustomerID`: 5-digit customer identifier (nullable for guest checkouts).
* `Country`: Country of purchase.

### 2.2 Data Cleaning Flowchart

```mermaid
flowchart LR
    In["Raw Record Stream"] --> FilterC["Filter Cancellations (InvoiceNo starts with 'C')"]
    FilterC --> FilterQ["Filter Non-Positive Quantities & Price <= 0"]
    FilterQ --> FilterNonItem["Exclude Admin Codes (POST, D, BANK CHARGES)"]
    FilterNonItem --> Impute["Handle Missing Descriptions / Fill Nulls"]
    Impute --> TimeParse["Cast & Localize Timestamps (UTC)"]
    TimeParse --> OutClean["Clean Curated Transactions"]
```

---

## 3. Feature Pipeline & Store Architecture

Demand forecasting requires rich temporal signals to distinguish between organic trend, day-of-week shopping habits, and macro festival surges.

```mermaid
flowchart TD
    subgraph Raw Granularity
        TX["Clean Transaction Records"]
    end

    subgraph Aggregation Matrix
        AGG["Resample to Daily Frequency per SKU & Country"]
    end

    subgraph Feature Extractors
        F1["Lag Features: lag_1, lag_7, lag_14, lag_28, lag_365"]
        F2["Rolling Windows: 7d_mean, 14d_mean, 30d_std, 30d_max"]
        F3["Calendar Dynamics: dayofweek, dayofmonth, month, quarter, is_weekend"]
        F4["Special Event Flags: Black Friday, Cyber Monday, Christmas Rush, Easter"]
        F5["Price Elasticity: rolling_avg_price, price_diff_pct"]
    end

    subgraph Feature Vector
        FV["Model-Ready ML Feature Matrix"]
    end

    TX --> AGG
    AGG --> F1 & F2 & F3 & F4 & F5
    F1 & F2 & F3 & F4 & F5 --> FV
```

### Feature Definitions:
1. **Target ($y_t$)**: Total aggregated units sold on day $t$ for SKU $i$.
2. **Autoregressive Lags**: Captures immediate inertia and weekly periodicity.
3. **Rolling Moving Windows**: Stabilizes sparse, sporadic demand for intermittent products.
4. **Festival & Calendar Indicators**: Captures the dramatic non-linear surge during November-December peak season.

---

## 4. Machine Learning & Forecasting Engine

### 4.1 Temporal Validation Strategy
Traditional random train-test splitting leaks future information into past predictions. We utilize a **Rolling Purged Expanding-Window Time-Series Cross-Validation**.

```mermaid
gantt
    title Time-Series Expanding Window Cross Validation
    dateFormat  YYYY-MM
    section Fold 1
    Train Fold 1       :done,    train1, 2010-12, 2011-06
    Validation Fold 1  :active,  val1,   2011-07, 2011-08
    section Fold 2
    Train Fold 2       :done,    train2, 2010-12, 2011-08
    Validation Fold 2  :active,  val2,   2011-09, 2011-10
    section Fold 3 (Holiday Peak)
    Train Fold 3       :done,    train3, 2010-12, 2011-10
    Validation Fold 3  :crit,    val3,   2011-11, 2011-12
```

### 4.2 Model Selection Matrix

```mermaid
flowchart TD
    A["Model Pool"] --> B["Statistical Baselines"]
    A --> C["Gradient Boosted Decision Trees"]
    A --> D["Neural / Deep Learning (Optional Horizon)"]

    B --> B1["7-Day Moving Average"]
    B --> B2["Holt-Winters Exponential Smoothing"]

    C --> C1["LightGBM Regressor (High efficiency & categorical support)"]
    C --> C2["XGBoost Regressor (Robust regularization against overfitting)"]

    D --> D1["Temporal Fusion Transformer (TFT) / LSTM"]

    C1 & C2 --> E["Ensemble Stacking / Dynamic Weighting"]
```

---

## 5. Inventory Optimization & Stockout Prevention Engine

The ultimate objective of demand forecasting in retail is **preventing stockouts** while avoiding costly overstocking.

```mermaid
flowchart TD
    subgraph Forecasting
        FC["Forecasted Demand (Units/Day: D)"]
        STD["Demand Standard Deviation: σ_D"]
    end

    subgraph Supplier Parameters
        LT["Supplier Lead Time (Days: L)"]
        SL["Service Level Target (e.g., 95% -> Z = 1.65, 99% -> Z = 2.33)"]
    end

    subgraph Computation
        SS["Safety Stock: SS = Z * sqrt(L * σ_D² + D² * σ_L²)"]
        ROP["Reorder Point: ROP = (D * L) + SS"]
    end

    subgraph Inventory Status
        CS["Current Warehouse On-Hand Stock (I)"]
    end

    subgraph Action Matrix
        DEC{"Is Current Stock (I) <= ROP?"}
        ALERT["URGENT: Trigger Reorder Warning to Supply Chain"]
        OK["Status NORMAL: Stock Healthy"]
    end

    FC & STD & LT & SL --> SS
    FC & LT & SS --> ROP
    ROP & CS --> DEC
    DEC -- Yes --> ALERT
    DEC -- No --> OK
```

---

## 6. API & Service Architecture

The system exposes a high-throughput REST API using **FastAPI** with Pydantic contracts.

```mermaid
flowchart LR
    Client["Client / ERP / Frontend"] -->|HTTP / JSON| Gateway["FastAPI Gateway"]
    Gateway --> Auth["API Key / JWT Validator"]
    Auth --> Router{"Route"}

    Router -->|POST /predict/sku| Single["Single SKU Forecast Engine"]
    Router -->|POST /predict/batch| Batch["Batch Forecast Worker"]
    Router -->|GET /inventory/status| Inv["Inventory Health & ROP Evaluator"]
    Router -->|GET /metrics| Met["Model Performance & Drift Metrics"]

    Single & Batch --> ModelCache["Pre-loaded Model Artifacts (.joblib)"]
    Inv --> DB[(Inventory & Warehouse Store)]
```

### Key API Endpoints
* `POST /api/v1/forecast/sku`: Returns point predictions and prediction intervals for a given SKU and horizon.
* `POST /api/v1/forecast/batch`: Runs parallel predictions across multiple SKUs.
* `POST /api/v1/inventory/reorder-check`: Evaluates stockout probability and calculates safety stock and ROP based on lead time and current inventory.
* `GET /api/v1/health`: Liveness and model readiness probe.
