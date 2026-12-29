# Security & Governance Architecture: Smart Demand Forecasting AI

## 1. Security Overview & Threat Model

The **Smart Demand Forecasting AI** engine processes commercial transaction records, customer order identifiers, SKU volume data, and supplier lead times. Compromising the integrity, confidentiality, or availability of this system could cause:
1. **Financial Disruption**: Manipulated demand forecasts triggering catastrophic stockouts or multimillion-dollar excess inventory orders.
2. **Customer Privacy Breaches**: Unintended leakage of Customer IDs and purchasing history.
3. **Model Poisoning**: Injection of malicious or corrupted historical transaction rows to bias inventory reordering.

```mermaid
flowchart TD
    subgraph Threat Attack Surfaces
        T1["Adversarial Data Poisoning (Forged Invoices / Outliers)"]
        T2["Unauthorized API Access & SKU Scraping"]
        T3["PII Leakage (Customer Identifiers in Logs/Reports)"]
        T4["Dependency Vulnerabilities & Supply Chain Infiltration"]
        T5["Denial of Service (DoS) on Batch Inference API"]
    end

    subgraph Defense & Mitigation Engine
        D1["Strict Data Sanitization & Statistical Anomaly Filtering"]
        D2["Role-Based Access Control (RBAC) & API Key Rate Limiting"]
        D3["PII Tokenization & Customer De-identification Pipeline"]
        D4["Automated Pip Audit, SBOM, and Sandboxed Execution"]
        D5["Asynchronous Worker Pools & Request Throttling"]
    end

    T1 --> D1
    T2 --> D2
    T3 --> D3
    T4 --> D4
    T5 --> D5
```

---

## 2. Data Governance & Privacy Architecture

### 2.1 PII Minimization & De-Identification
In the raw e-commerce transaction dataset, the primary sensitive element is `CustomerID`.

```mermaid
flowchart LR
    RawRecord["Incoming Transaction: {InvoiceNo, CustomerID, StockCode, Quantity...}"] --> HashGate["De-identification & Hashing (SHA-256 with Secret Salt)"]
    HashGate --> CleanRecord["Curated Record: {InvoiceNo, AnonymizedCustID, StockCode, Quantity...}"]
    CleanRecord --> Aggregator["SKU Temporal Aggregation (Customer dimension stripped)"]
    Aggregator --> FeatureMatrix["Model Training Dataset (Zero Customer PII)"]
```

* **No Direct Customer Identifiers in Features**: The machine learning model strictly trains on aggregated time-series vectors ($y_{i,t}$, lags, rolling averages, seasonality flags). Individual buyer profiles are completely removed prior to feature compilation.
* **Log Scrubbing**: Loggers are configured with interceptors that mask invoice numbers and customer addresses.

---

## 3. Data Integrity & Input Validation

```mermaid
flowchart TD
    RawCSV["Raw Data Ingest Stream"] --> SchemaCheck{"Pydantic Schema Validation"}
    SchemaCheck -- Invalid Types / Missing Keys --> Reject["Reject & Log to Dead-Letter Queue (DLQ)"]
    SchemaCheck -- Valid Schema --> AnomalyCheck{"Statistical Anomaly & Range Check"}
    AnomalyCheck -- Quantity > 50,000 or Price < 0 --> Flag["Quarantine Suspicious Record for Manual Review"]
    AnomalyCheck -- Within Bounds --> CleanStage["Pass to Feature Pipeline"]
```

* **Negative Quantity Filtering**: Explicit segregation between cancellations (valid business events prefixed with `C`) and corrupted inputs.
* **Range Validation**: Extreme outliers (e.g. quantity > 50,000 units in a single retail transaction or unit price <= 0) are isolated into a quarantine log to avoid skewing gradient boost loss functions.
* **Schema Enforcement**: All API input payloads undergo strict runtime validation via Pydantic models.

---

## 4. API Security & Access Control

```mermaid
sequenceDiagram
    autonumber
    actor Client as External Client / ERP
    participant GW as API Gateway / Rate Limiter
    participant Auth as Auth & RBAC Interceptor
    participant Svc as Demand Forecasting Service

    Client->>GW: POST /api/v1/forecast (Header: X-API-Key)
    GW->>GW: Check Token Bucket Rate Limit (100 req/min)
    alt Rate Limit Exceeded
        GW-->>Client: 429 Too Many Requests
    else Within Limits
        GW->>Auth: Validate API Key & Scopes
        alt Invalid Key
            Auth-->>Client: 401 Unauthorized
        else Valid Key
            Auth->>Svc: Forward Authenticated Request
            Svc-->>Client: 200 OK (Forecast Payload)
        end
    end
```

### Access Control Scopes:
* `forecast:read`: Query predictions for inventory reorder planning.
* `forecast:write`: Trigger batch inference jobs or submit manual overrides.
* `admin`: Update model weights, inspect system metrics, trigger retraining pipelines.

---

## 5. Model Security & Poisoning Defense

```mermaid
flowchart LR
    A["Raw Transaction Updates"] --> B["Statistical Drift Detector (KS-Test / PSI)"]
    B --> C{"Drift Threshold Exceeded (>0.25)?"}
    C -- Yes --> D["Alert Data Science Team & Freeze Retraining"]
    C -- No --> E["Ingest into Verified Feature Store"]
    E --> F["Shadow Model Training & Evaluation"]
    F --> G{"Does Challenger Model Beat Champion WAPE?"}
    G -- Yes --> H["Automated Blue/Green Model Swap"]
    G -- No --> I["Discard Challenger & Keep Existing Model"]
```

* **Model Serialization Safety**: All model artifacts (`.joblib` / `.ubj`) are stored in restricted access directories with SHA-256 integrity checksums. Loading untrusted pickle files is strictly prohibited.
* **Adversarial Drift Monitoring**: Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests verify that incoming transaction volumes do not suffer sudden structural corruption.

---

## 6. Infrastructure & Deployment Hardening

```mermaid
flowchart TD
    subgraph Container & Host Isolation
        C1["Non-Root Container User (UID 10001)"]
        C2["Read-Only Root Filesystem with /tmp Scratch"]
        C3["No Hardcoded Secrets (Injected via Environment / Secret Manager)"]
        C4["Strict Outbound Network Policies"]
    end
    C1 --> C2 --> C3 --> C4
```

* **Least Privilege**: Application processes run under non-root users.
* **Secrets Management**: Database connection URIs, API keys, and cloud bucket tokens are never committed to version control; they are loaded via `.env` or cloud secret managers.
* **Dependency Auditing**: Automated security vulnerability scanning (`pip audit` / `safety`) in CI/CD pipeline.
