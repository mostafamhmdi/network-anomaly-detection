# Candidate Task Specification: ML Pipeline for Network Anomaly Detection

## Overview

This document specifies the complete requirements for the **ML Engineer (Mid/Senior)** Task-home assignment. You are expected to build an end-to-end ML pipeline that detects network anomalies using the provided network logs dataset, with emphasis on production-ready MLOps practices.

---

## 1. Project Goal

Build a **production-grade ML pipeline** for network anomaly detection that demonstrates:

- **Feature Engineering** from raw network logs
- **Model Training & Evaluation** with proper validation
- **Model Registry & Versioning**
- **Inference Service** (batch + real-time)
- **Monitoring & Drift Detection**
- **Automated Retraining Trigger**
- **CI/CD for ML** (GitHub Actions or equivalent)

**Time Budget:** Mid-level **8–10 hours**; Senior **10–12 hours**  
**Deadline:** 3–5 business days  
**Primary Language:** Python (PyTorch/TensorFlow/scikit-learn, MLflow, FastAPI)  
**Delivery:** Git Repository

**Levels:** Parts 1, 2, 4, and 8 define the **Mid-level minimum** (feature pipeline, training/tracking, inference, tests). Senior candidates must complete the full specification — registry stages/rollback (Part 3), monitoring & drift (Part 5), automated retraining (Part 6), CI/CD (Part 7), and `DESIGN.md`.

---

## 2. Dataset

**Files Provided:**
- `network_logs_dirty.csv` — 10,300 raw network logs with quality issues
- `DATA_DICTIONARY.md` — Schema and cleaning rules

**Target Variable:** `label` column (`benign` vs `malicious`)  
**Anomaly Types:** `port_scan`, `ddos`, `brute_force`, `data_exfil` (in `anomaly_type`)

**Challenge:** The dataset has data quality issues (duplicates, invalid timestamps, missing values, etc.) — you must handle these as part of your pipeline.

**Data Quality Issues (Injected):**
- ~2.8% duplicate records (by timestamp + src_ip + dst_ip + port)
- ~1.8% invalid timestamps
- ~1.0% out-of-range timestamps (outside 2024)
- ~1.6% invalid IPs
- ~1.2% invalid ports
- ~0.5% negative bytes
- ~2.3% NULL status
- ~4.4% missing values across columns

---

## 3. Implementation Requirements

### Part 1: Data Preparation & Feature Engineering

**Requirements:**
- Implement data cleaning logic in `data/cleaning.py` (the starter file is a stub)
- Create **features** from raw logs for anomaly detection:
  - Time-based: hour, day of week, time since last connection per IP
  - Connection-based: bytes stats (mean, std, max) per src_ip/dst_ip/port
  - Protocol/status encoding
  - Rolling window features (5min, 1hr windows per src_ip)
  - Target encoding for categorical features
- Handle class imbalance (malicious ~5-10%)
- Split: **Temporal split** (train on first 70% of time range, validate on next 15%, test on final 15%)
- Save feature store (Parquet) with schema versioning

**Deliverables:**
- `features/train.parquet`, `features/val.parquet`, `features/test.parquet`
- Feature schema documentation (`FEATURE_SCHEMA.md`)

### Part 2: Model Training & Experiment Tracking

**Requirements:**
- Train **at least 2 model types** (e.g., Gradient Boosting + Neural Network, or Isolation Forest + Supervised)
- Use **MLflow** for experiment tracking:
  - Log parameters, metrics, artifacts
  - Track: ROC-AUC, PR-AUC, F1, Precision@K, Recall@K
  - Log confusion matrix, ROC/PR curves as artifacts
- Hyperparameter tuning (Optuna or MLflow tracking)
- **Baseline:** Rule-based or Isolation Forest (unsupervised)
- **Primary:** Supervised classifier (XGBoost/LightGBM/CatBoost or PyTorch)
- Compare models on **validation set** — select best for production

**Deliverables:**
- MLflow tracking server (local file-based OK)
- `models/` directory with serialized best model + preprocessor
- `MODEL_CARD.md` with model description, metrics, limitations

### Part 3: Model Registry & Versioning

**Requirements:**
- Implement model registry (MLflow Model Registry or custom)
- Register best model with:
  - Version number
  - Stage: `Staging` → `Production` promotion flow
  - Metadata: training data hash, feature schema version, metrics
- **Rollback capability**: ability to revert to previous version
- Store model signature (input/output schema) using MLflow `ModelSignature`

### Part 4: Inference Service

**Requirements:**
- **Batch Inference**: CLI/script to score Parquet files → output predictions
- **Real-time API**: FastAPI service with endpoints:
  - `POST /predict` — single record inference (<50ms p99)
  - `POST /predict/batch` — batch inference
  - `GET /health` — health check
  - `GET /model/info` — current model version, metadata
- Input validation (Pydantic schemas matching feature schema)
- **Model loading**: Load from registry by stage (`Production`)
- Graceful handling of unseen categorical values
- Logging: request/response, latency, prediction distribution

**Deliverables:**
- `inference/api/` — FastAPI app
- `inference/batch.py` — Batch scoring script
- `Dockerfile` for API service

### Part 5: Monitoring & Drift Detection

**Requirements:**
- **Data Drift**: Monitor feature distributions (PSI, KS-test) vs training baseline
- **Concept Drift**: Monitor prediction distribution & performance metrics (if labels available)
- **Operational Metrics**: Latency, throughput, error rate, prediction entropy
- **Alerting**: Configurable thresholds (e.g., PSI > 0.2, latency p99 > 200ms)
- **Dashboard**: Simple monitoring UI (Streamlit/Plotly Dash) or Prometheus/Grafana export

**Implementation:**
- Background job (APScheduler/cron) that runs drift checks daily
- Store drift metrics in SQLite/PostgreSQL
- Log alerts when thresholds breached

### Part 6: Automated Retraining Pipeline

**Requirements:**
- **Trigger Conditions** (any):
  - Concept drift detected (performance drop > 5%)
  - Data drift detected (PSI > 0.2 on key features)
  - Scheduled (weekly)
  - Manual API trigger
- **Retraining Flow:**
  1. Pull latest cleaned data (incremental since last train)
  2. Recompute features with same schema
  3. Retrain candidate models
  4. Evaluate on holdout + validation
  5. If new model beats production by > 1% on primary metric → promote to `Staging`
  6. Manual approval → `Production`
- **Idempotency**: Re-running same trigger produces same result

### Part 7: CI/CD for ML

**Requirements:**
- GitHub Actions (or GitLab CI) workflow:
  - **On PR**: Lint, type-check, unit tests, train quick model (subset data), validate metrics > threshold
  - **On merge to main**: Full training pipeline, register model to `Staging`
  - **On tag `v*`**: Promote `Staging` → `Production`, build/push Docker image
- **Artifacts**: Model, Docker image, evaluation reports
- **Secrets**: MLflow tracking URI, registry credentials (use GitHub secrets)

### Part 8: Testing

**Minimum Tests:**
1. **Data Tests**: Feature schema validation, no NaN in critical features, temporal split correctness
2. **Model Tests**: Inference output shape, probability range [0,1], deterministic predictions (fixed seed)
3. **API Tests**: `/predict` returns valid schema, latency < 50ms, handles invalid input gracefully
4. **Drift Tests**: PSI calculation correctness, alert triggers on synthetic drift
5. **Integration Test**: Full pipeline run (ingest → train → register → infer) on sample data

---

## 4. Required Deliverables

Your Git repository must contain:

### 1. Source Code Structure
```
ml-anomaly-pipeline/
├── data/
│   ├── cleaning.py          # Starter stub (implement)
│   └── feature_engineering.py
├── features/
│   └── FEATURE_SCHEMA.md
├── models/
│   ├── train.py
│   ├── evaluate.py
│   ├── registry.py
│   └── MODEL_CARD.md
├── inference/
│   ├── api/                 # FastAPI app
│   ├── batch.py
│   └── Dockerfile
├── monitoring/
│   ├── drift.py
│   ├── metrics.py
│   └── dashboard/           # Streamlit/Dash or Prometheus exporter
├── retraining/
│   ├── trigger.py
│   └── pipeline.py
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_api.py
│   ├── test_drift.py
│   └── test_integration.py
├── ci/
│   └── github-actions.yml
├── mlflow/                  # MLflow project (MLproject, conda.yaml)
├── requirements.txt
├── requirements-dev.txt
├── docker-compose.yml       # For local dev (MLflow, API, DB)
├── README.md
└── DESIGN.md
```

### 2. README.md
Must include:
- Project overview & architecture diagram
- Prerequisites (Python 3.10+, Docker, MLflow)
- Quickstart: `make setup && make train && make serve`
- How to run batch inference
- How to trigger retraining
- Model promotion flow (Staging → Production)
- Monitoring dashboard access
- CI/CD pipeline explanation
- Assumptions & trade-offs

### 3. MODEL_CARD.md
- Model type, version, training date
- Training data description (time range, size, class balance)
- Features used (with schema version)
- Metrics on train/val/test (ROC-AUC, PR-AUC, F1, Precision@K, Recall@K)
- Known limitations & bias considerations
- Intended use cases & out-of-scope

### 4. FEATURE_SCHEMA.md
- Feature name, type, description, transformation logic
- Missing value handling
- Categorical encoding details
- Schema version (semver)

### 5. DESIGN.md (Max 2 pages)
Answer:
1. **Scaling to 1B+ events/day**: Architecture changes for feature computation, training, inference?
2. **Real-time streaming inference**: Changes needed for sub-10ms latency at 100K req/s?
3. **Model governance**: How to handle regulatory/compliance requirements (audit trail, explainability)?
4. **Multi-tenancy**: Supporting multiple customers with isolated models/data?

### 6. Tests
- All tests passing in CI

### 7. Docker & Deployment
- `docker-compose.yml` for local stack (MLflow, API, PostgreSQL, Prometheus)
- `Dockerfile` for inference API
- Kubernetes manifests (optional bonus)

---

## 5. Acceptance Criteria

- [ ] **Data prep** produces clean, versioned features with temporal splits
- [ ] **Training** logs experiments to MLflow with metrics & artifacts
- [ ] **Model registry** supports versioning, staging, promotion, rollback
- [ ] **Batch inference** scores Parquet files correctly
- [ ] **Real-time API** serves predictions < 50ms p99 with valid schema
- [ ] **Monitoring** detects data/concept drift with alerts
- [ ] **Retraining** triggers automatically and promotes better models
- [ ] **CI/CD** runs tests, trains on PR, promotes on tag
- [ ] **Documentation** enables setup, execution, and model understanding
- [ ] **Tests** cover data, model, API, drift, integration

---

## 6. Evaluation Rubric (100 Points)

| Criterion | Points |
|-----------|--------|
| Feature Engineering Quality | 15 |
| Model Training & Experiment Tracking | 15 |
| Model Registry & Versioning | 10 |
| Inference Service (API + Batch) | 15 |
| Monitoring & Drift Detection | 15 |
| Automated Retraining Pipeline | 10 |
| CI/CD for ML | 10 |
| Testing & Documentation | 5 |
| Technical Explanation & Design | 5 |

**Minimum Thresholds (≥50% each):**
- Feature Engineering
- Model Training & Tracking
- Inference Service
- Monitoring & Drift

**Level calibration:**

| Level | Requirement |
|---|---|
| **Mid-level** | Overall ≥60; ≥50% on Feature Engineering, Model Training & Tracking, and Inference Service; registry/monitoring/retraining/CI may be partial. |
| **Senior** | Overall ≥75; ≥50% on all criteria; working registry promotion/rollback, monitoring/drift, automated retraining, and CI/CD; defensible design trade-offs. |

---

## 7. Technical Session (Post-Submission)

45-minute review:
- 10 min: Architecture & pipeline walkthrough
- 10 min: Code review (features → training → inference)
- 10 min: MLOps (registry, monitoring, retraining, CI/CD)
- 10 min: Scenario discussion
- 5 min: Q&A

**Scenarios:**
- Sudden traffic pattern change (new protocol, port)
- Model performance degradation in production
- Need to deploy model to edge devices
- Regulatory audit: explain a specific prediction

---

## 8. Important Notes

- Implement the cleaning rules in `data/cleaning.py` (the starter file is a stub)
- **MLflow** is required for tracking/registry (local file store OK)
- **FastAPI** for inference API (async, Pydantic validation)
- **Production practices**: logging, error handling, graceful degradation
- **Mid-level:** complete the core pipeline (features, training/tracking, inference, tests); partial registry/monitoring/retraining/CI is acceptable.
- **Senior:** complete the full MLOps loop (registry promotion/rollback, monitoring/drift, automated retraining, CI/CD) and defend the design trade-offs.
- **Not expected**: Full Kubernetes deployment, but Docker + compose required
- **AI assistance allowed** but must understand and explain all code
- **Document trade-offs** for every major decision

---

## 9. Submission

- Submit Git repository URL
- At least **1 business day before** technical session
- The CSV is included in this package for local use; do **not** commit it to your submission repository.
- Include `docker-compose.yml` for one-command local setup

---

**Good Luck!** 🚀