# Product Requirements Document (PRD): Smart Demand Forecasting AI

## 1. Executive Summary
In e-commerce and retail operations, inventory miscalculations create massive operational losses: **stockouts** result in lost revenue, broken customer trust, and decreased search ranking, while **excess stock** causes liquidity lock-up, warehousing surcharges, and eventual markdowns. 

The **Smart Demand Forecasting AI** platform solves this challenge by leveraging historical transaction logs, temporal patterns, seasonality, and promotional/festival spikes to forecast future SKU-level product demand with statistical precision. The platform integrates with supply chain workflows to deliver automated **Safety Stock** and **Reorder Point (ROP)** recommendations.

```mermaid
flowchart TD
    A["Historical Sales & Transaction Data (500k+ Rows)"] --> B["Data Validation & Cleaning Engine"]
    B --> C["Feature Store & Temporal Enrichment"]
    C --> D["Multi-Model Forecasting Engine (LightGBM / XGBoost / ARIMA)"]
    D --> E["Demand Predictions (Daily / Weekly Horizon)"]
    E --> F["Inventory Optimization Engine"]
    F --> G["Safety Stock & Reorder Points (ROP)"]
    F --> H["Stockout Risk Alerting & Analytics Dashboard"]
    G --> I["Procurement / ERP Integration"]
    H --> J["Supply Chain Operations Team"]
```

---

## 2. Problem Statement & Market Opportunity
* **Stockout Penalty**: Unfulfilled orders directly cause customer churn to competitors. In retail, an estimated 8-12% of demand is lost due to out-of-stock items.
* **Overstock Costs**: Capital tied down in stagnant stock increases storage overhead by up to 25% annually.
* **Volatility & Seasonality**: Traditional moving-average spreadsheets fail during festive spikes (e.g., Q4 holiday rush, Black Friday, Cyber Monday) and irregular purchasing behaviors.

---

## 3. Product Vision & Value Proposition
* **Core Goal**: Provide accurate, automated, and explainable product demand predictions across short-term (1–14 days) and medium-term (30–90 days) horizons.
* **Direct Value**:
  * Reduce out-of-stock events by **30% – 45%**.
  * Lower working capital locked in excess inventory by **15% – 25%**.
  * Deliver operational recommendations for reorder dates and quantities.

---

## 4. User Personas & Core Journeys

| Persona | Role | Key Pain Point | Product Solution |
| :--- | :--- | :--- | :--- |
| **Inventory Manager** | Controls warehouse stock levels | Struggles to determine reorder timing before holiday surges | Automated ROP and safety stock alerts with lead-time adjustment |
| **Supply Chain Director** | Oversees procurement budgets | Unforeseen demand swings inflate expedited shipping costs | 30-day aggregate category forecasts to negotiate supplier bulk rates |
| **E-Commerce Merchandiser**| Manages catalogue & promotions | Stock running out during marketing campaigns | Forecast simulator modeling promo-lift and holiday boosts |
| **Data Engineer / MLOps** | Maintains data pipelines | Model drift and irregular transactional outliers (cancellations) | Clean ingestion schema, drift monitoring, automated retraining |

```mermaid
sequenceDiagram
    autonumber
    actor User as Inventory Planner
    participant API as Demand API Gateway
    participant Engine as Forecasting Engine
    participant Inv as Inventory Optimizer
    participant DB as System Database

    User->>API: Request Forecast (SKU_ID, Horizon: 14 Days)
    API->>DB: Fetch Recent Transaction Log & Lead Times
    DB-->>API: Historical Data
    API->>Engine: Run Inference (Ensemble Model)
    Engine-->>API: Predicted Quantities with Confidence Intervals
    API->>Inv: Calculate Safety Stock & Reorder Point (ROP)
    Inv-->>API: Recommendations (Reorder by Date, Quantity)
    API-->>User: Structured Forecast & Stockout Risk Alert
```

---

## 5. Functional Requirements

### FR-1: Data Ingestion & Transformation
* **FR-1.1**: Ingest tabular transaction data (e.g., UK Online Retail dataset: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).
* **FR-1.2**: Filter and handle cancellations (Invoice numbers prefixed with `C`), returns, and non-merchandise charges (POST, D, BANK CHARGES).
* **FR-1.3**: Resample and aggregate intermittent transaction data into fixed temporal intervals (daily, weekly) per SKU.

### FR-2: Feature Engineering & Contextual Modeling
* **FR-2.1**: **Lag Features**: Lags at $t-1$, $t-7$, $t-14$, $t-28$, and $t-365$ days.
* **FR-2.2**: **Rolling Windows**: Rolling mean, standard deviation, min, max over 7, 14, 30, and 60-day windows.
* **FR-2.3**: **Calendar & Seasonality**: Day of week, day of month, week of year, month, quarter, is_weekend.
* **FR-2.4**: **Festival & Holiday Features**: Explicit modeling of UK & International holiday seasons (Black Friday, Cyber Monday, Christmas peak, New Year).

### FR-3: Multi-Model Machine Learning Engine
* **FR-3.1**: Implement baseline models (Naïve, Moving Average, Exponential Smoothing).
* **FR-3.2**: Implement advanced Gradient Boosted Trees (`LightGBM`, `XGBoost`, `RandomForest`).
* **FR-3.3**: Provide evaluation metrics: **MAE** (Mean Absolute Error), **RMSE** (Root Mean Squared Error), and **WAPE** (Weighted Absolute Percentage Error).

### FR-4: Inventory Optimization Logic
* **FR-4.1**: Compute **Safety Stock** ($SS = Z \times \sigma_L$, where $\sigma_L = \sqrt{L \cdot \sigma_D^2 + D^2 \cdot \sigma_L^2}$).
* **FR-4.2**: Compute **Reorder Point (ROP)** ($ROP = (D \times L) + SS$).
* **FR-4.3**: Flag urgent **Stockout Warning** if $\text{Current Stock} \le ROP$.

### FR-5: Serving & API Interface
* **FR-5.1**: High-performance RESTful API powered by FastAPI with OpenAPI documentation.
* **FR-5.2**: Endpoints for batch prediction, single SKU forecast, and inventory health metrics.

---

## 6. Non-Functional Requirements (NFRs)

```mermaid
flowchart LR
    A["NFR Categories"] --> B["Latency: API P95 < 200ms"]
    A --> C["Scalability: Supports 10,000+ SKUs"]
    A --> D["Reliability: 99.9% Pipeline Uptime"]
    A --> E["Security: Strict Schema Validation & No Hardcoded Secrets"]
    A --> F["Portability: Cross-platform Dockerized runtime"]
```

* **Latency**: Single-SKU inference response within $< 200\text{ms}$ (P95). Batch forecast of 1,000 SKUs within $< 10\text{ seconds}$.
* **Scalability**: Ability to horizontally scale feature engineering and model training across partitioned product categories.
* **Reproducibility**: Seed pinning, deterministic splits (temporal cross-validation), and versioned model artifact storage.

---

## 7. Metrics & KPIs

```mermaid
flowchart TD
    subgraph Model Performance
        M1["WAPE <= 15%"]
        M2["R2 Score >= 0.80"]
        M3["Low Forecast Bias (+- 3%)"]
    end
    subgraph Business Impact
        B1["Stockout Reduction: 35%"]
        B2["Holding Cost Reduction: 20%"]
        B3["Order Fill Rate: > 98%"]
    end
    Model Performance --> Business Impact
```

---

## 8. Product Release Roadmap

```mermaid
flowchart LR
    M1["Milestone 1: Data Ingestion & EDA"] --> M2["Milestone 2: Feature Pipeline & Baselining"]
    M2 --> M3["Milestone 3: Advanced ML & Holiday Tuning"]
    M3 --> M4["Milestone 4: Inventory Engine & API Serving"]
    M4 --> M5["Milestone 5: Production Deployment & Monitoring"]
```
