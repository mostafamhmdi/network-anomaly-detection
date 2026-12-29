# Network Anomaly Detection — Production MLOps Pipeline

An end-to-end, production-grade MLOps pipeline for detecting anomalous network traffic logs. It covers deterministic data cleaning with quarantine, leakage-free temporal feature engineering (`v1.0.0`), MLflow 3.x experiment tracking and model registry (`@staging` / `@production` + rollback), sub-10ms FastAPI inference, statistical drift monitoring (PSI & KS-test), automated idempotent retraining, a 5-tab Streamlit MLOps console, automated testing, and 3-stage GitHub Actions CI/CD.

---

## Key Engineering Highlights

| Component | Implementation & Verified Result |
|---|---|
| **Data Cleaning & Quarantine** | `10,300` raw rows → `9,382` clean records (`4.86%` malicious) + `918` quarantined (composite-key deduplication, 2024 UTC bounds, IPv4/port/bytes contracts, >5% bad-timestamp stop guard). |
| **Feature Store (`v1.0.0`)** | **36 leakage-free features** across raw, contextual, frequency, smoothed target-encoding, and backward-only rolling windows (`5min` / `1H`) with strict chronological `70 / 15 / 15` splits. |
| **Model Selection & Rigor** | 9 baseline/supervised MLflow runs + 40-config RandomForest hyperparameter search + 1,000-iteration Paired Bootstrap (`p = 0.9760`). Retained **`XGBoost v1`** (`4×` lower overfitting, `50×` faster single-row scoring). |
| **Low-Latency Serving** | FastAPI with pure-Python fast-path preprocessing and `booster.inplace_predict`, reducing single-record latency from `129 ms` to **`8.28 ms` p99** (`< 50 ms` SLA). |
| **Monitoring & Console** | SQLite-backed `DriftDetector` (PSI, KS-test) + `ConceptDriftMonitor` (async FastAPI `BackgroundTasks`), Prometheus `/metrics`, APScheduler, and a 5-tab Streamlit MLOps console. |
| **Automated Retraining** | Multi-trigger (`Data Drift`, `Concept Drift`, weekly schedule, manual `POST /retrain`), Champion vs. Challenger (`> 1%` PR-AUC gate → `@staging` only), strict SQLite `idempotency_key`. |
| **Quality & CI/CD** | **13/13** isolated `pytest` tests passing + 3-stage GitHub Actions (`PR` gate → `main` staging train → `v*` tag promotion & GHCR Docker build/push). |

---

## System Architecture

```mermaid
flowchart LR
    RAW[Raw Network Logs CSV] --> CLEAN[Cleaning & Quarantine<br/>data/cleaning.py]
    CLEAN --> FE[Temporal Feature Pipeline<br/>36 Features, v1.0.0]
    FE --> FS[(Feature Store<br/>Parquet + Encoders)]

    FS --> TRAIN[Training & Evaluation<br/>models/train.py]
    TRAIN --> MLF[(MLflow Tracking &<br/>Model Registry)]
    MLF -->|@production| API[FastAPI Inference<br/>p99 = 8.28ms]
    MLF -->|@production| BATCH[Batch Scoring<br/>inference/batch.py]

    API -->|/metrics| PROM[Prometheus]
    API -->|Async BackgroundTasks| DB[(monitoring/metrics.db<br/>SQLite)]
    BATCH --> DB
    FS --> DRIFT[Drift Detector<br/>PSI & KS-test]
    DRIFT --> DB

    DB --> UI[Streamlit MLOps Console<br/>5 Tabs :8501]
    DB --> TRIG[Retraining Trigger<br/>Drift / Concept / Weekly]
    TRIG -->|POST /retrain or CLI| RETRAIN[Champion vs. Challenger<br/>retraining/pipeline.py]
    RETRAIN -->|"> 1% PR-AUC → @staging"| MLF
    MLF -.->|Manual Approval / Tag v*| API
```

---

## Prerequisites

- **Python:** `3.11+` (tested on `3.11.8`; compatible with `3.10+`)
- **Docker & Docker Compose:** Docker Engine + Compose v2 (`docker compose`)
- **MLflow:** `3.x` (installed via `requirements.txt`)
- **Dataset:** Place `network_logs_dirty.csv` in the repository root for full training (intentionally excluded from Git via `.gitignore`). For CI or quick demos without the raw file, run `python ci/make_fixture.py` to generate a synthetic 505-row fixture.

---

## Quickstart

### Option A: Local Quickstart (`make setup && make train && make serve`)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install dependencies
make setup

# 3. Start MLflow Tracking Server (keep running in Terminal 1)
make mlflow-ui

# 4. Build versioned features (Parquet + encoders) and run full training (Terminal 2)
make features
make train

# 5. Promote the best registered version to @production (e.g., Version 1)
make promote-prod VERSION=1

# 6. Start the FastAPI inference service (:8000)
make serve
```

> **Windows Note:** If `make` is not installed, run the equivalent Python commands directly inside `.venv`: `pip install -r requirements.txt -r requirements-dev.txt` → `mlflow server --host 127.0.0.1 --port 5000` → `python -m data.feature_engineering` → `python -m models.train` → `uvicorn inference.api.main:app --host 0.0.0.0 --port 8000`.

### Option B: Docker Compose (One-Command Local Stack)

```bash
make docker-up
# Inspect logs:  make docker-logs
# Shut down:     make docker-down
```

| Service | URL | Purpose |
|---|---|---|
| **FastAPI Inference API** | http://localhost:8000/docs | Swagger UI, `/predict`, `/predict/batch`, `/health`, `/model/info`, `/metrics`, `/retrain` |
| **MLflow UI** | http://localhost:5000 | Experiment runs, artifacts, Model Registry & Aliases |
| **Streamlit MLOps Console** | http://localhost:8501 | Alerts, PSI/KS drift overlays, Threshold simulator, Retraining & Playground |
| **Prometheus** | http://localhost:9090 | Scraped operational latency histograms & request counters |

---

## Operational Workflows

### 1. Real-Time & Batch Inference

Single-record real-time prediction (`POST /predict`):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2024-12-28 14:20:00",
    "src_ip": "192.168.1.42",
    "dst_ip": "8.8.8.8",
    "port": 443,
    "bytes": 1850,
    "protocol": "HTTPS",
    "status": "SUCCESS"
  }'
```

Batch inference on Parquet files:

```bash
make batch
# Or directly:
python -m inference.batch
```

Loads `models:/network-anomaly-detector@production`, scores `features/test.parquet`, writes predictions to Parquet, and logs scored outputs to `monitoring/metrics.db` for concept drift analysis.

### 2. Model Promotion Flow (Staging → Production) & Rollback

Models are managed via MLflow 3.x Aliases (`@staging`, `@production`) under the unified registered model `network-anomaly-detector`:

- Automated training or retraining registers new candidates and promotes winners **only to `@staging`** (never auto-promoting directly to production).
- After reviewing validation PR-AUC, drift checks, and single-row latency, an operator explicitly promotes `@staging` → `@production`:

```bash
make promote-prod VERSION=1
```

*(Or via MLflow UI: Models → `network-anomaly-detector` → Select Version → Aliases → Add `production`.)*

Zero-retraining instant rollback to any prior stable version:

```bash
make rollback VERSION=1
```

### 3. Monitoring Dashboard & Drift Detection

Launch the Streamlit MLOps Console:

```bash
make dashboard
# Access at http://localhost:8501
```

To run a standalone drift check against the training baseline:

```bash
make monitor
```

The console provides 5 operational views:

- **Alerts:** Active (latest per metric) vs. full historical alert log filtered by category (Data Drift PSI, Data Drift KS, Concept Drift).
- **Data Drift (PSI & KS):** Top drifted features, historical `max_psi` trend, CSV export, and interactive Train vs. Current distribution overlays for all 36 features.
- **Predictions & Threshold Simulator:** Score distribution, rolling score trend, and an interactive What-If Decision Threshold simulator (`0.05–0.95`) computing live Precision, Recall, F1, PR-AUC, Confusion Matrix, and `~5%` alert-budget threshold suggestions.
- **Retraining & Lifecycle:** Live status of all 3 triggers (Data Drift, Concept Drift, Weekly Schedule), Champion vs. Challenger PR-AUC chart, `retraining_runs` audit table, and one-click `POST /retrain`.
- **Live Inference Playground:** Interactive `POST /predict` tester with built-in Normal HTTPS and Suspicious Port Scan presets and real-time latency measurement.

### 4. Automated Retraining Pipeline

Retraining (`retraining/pipeline.py`) is governed by `RetrainingTrigger` and fires when any of the following conditions hold:

- **Data Drift:** `max_psi > 0.20` on monitored features.
- **Concept Drift:** `> 5%` relative drop in PR-AUC on labeled feedback.
- **Schedule:** Weekly cadence (`>= 7` days since last successful run).
- **Manual Trigger:** Via CLI (`make retrain`), Streamlit dashboard button, or FastAPI:

```bash
curl -X POST http://127.0.0.1:8000/retrain \
  -H "Content-Type: application/json" \
  -d '{"trigger_reason": "manual_api", "force": true}'
```

Safety guarantees:

- **Champion vs. Challenger Gate:** Candidates must beat `@production` by `> 1%` on validation PR-AUC to be promoted to `@staging`.
- **Idempotency:** Each trigger computes a deterministic `idempotency_key` recorded in SQLite (`retraining_runs`); re-running the same trigger returns the cached outcome without duplicate training or registry versions.

---

## CI/CD Pipeline (GitHub Actions)

Defined in `.github/workflows/ml-cicd.yml` (mirrored in `ci/github-actions.yml`) and powered by `scripts/ci_tasks.py`:

| Trigger Event | Job | Automated Steps & Artifacts |
|---|---|---|
| **Pull Request → `main`** | `pr-checks` | Generates CI fixture via `ci/make_fixture.py` (when raw CSV absent) → `ruff` lint → `mypy --explicit-package-bases` → full `pytest` suite (13 tests) → fast subset training (`pr-validate` PR-AUC gate) → uploads `pr-evaluation-report` artifact. |
| **Merge / Push → `main`** | `train-and-stage` | Runs after `pr-checks` passes → full training pipeline (`train-staging`) → registers & promotes candidate to `@staging` → uploads `staging_model.json` & evaluation report artifacts. |
| **Release Tag (`v*`)** | `release-production` | Human-approved release trigger → promotes `@staging` → `@production` (`promote-prod`) → builds & pushes `inference/Dockerfile` to GitHub Container Registry (`ghcr.io`). |

Required GitHub Repository Secrets (for remote MLflow promotion):

- `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (when omitted, CI falls back gracefully to an isolated SQLite tracking store under `artifacts/`)
- `GITHUB_TOKEN` (automatically provided by GitHub Actions for GHCR push)

---

## Testing & Verification

Run the full isolated test suite (uses `tmp_path` fixtures so local SQLite and MLflow state remain untouched):

```bash
make test
make lint
```

| Test Module | Coverage |
|---|---|
| `tests/test_data.py` | Quarantine rules for malformed records, 36-feature schema, zero NaN/Inf, strict temporal split ordering |
| `tests/test_model.py` | Output shape, `[0, 1]` probability bounds, deterministic inference with fixed seeds |
| `tests/test_api.py` | `/health`, `/model/info`, `/predict` schema, unseen categorical handling, fast-path vs. batch parity, `p99 < 50ms`, `422` invalid input handling |
| `tests/test_drift.py` | Low PSI on identical distributions, synthetic drift triggering PSI/KS & SQLite alerts, `ConceptDriftMonitor` entropy/precision/recall |
| `tests/test_integration.py` | End-to-end pipeline (ingest → clean → features → train → register → infer → drift) on isolated SQLite MLflow |

---

## Repository Structure

```text
network-anomaly-detection/
├── .github/workflows/ml-cicd.yml   # Active 3-stage GitHub Actions CI/CD workflow
├── ci/
│   ├── github-actions.yml          # Mirror of CI/CD workflow
│   └── make_fixture.py             # Synthetic 505-row CI dataset generator
├── data/
│   ├── cleaning.py                 # Data contract enforcement & quarantine logic
│   └── feature_engineering.py      # 36 leakage-free features & temporal splits
├── features/
│   └── FEATURE_SCHEMA.md           # Full feature catalog (semver v1.0.0)
├── models/
│   ├── train.py                    # 9-experiment MLflow training suite
│   ├── evaluate.py                 # Metrics (PR/ROC-AUC, F1, P@K, R@K) & plots
│   ├── registry.py                 # MLflow 3.x register, promote, rollback, load
│   ├── MODEL_CARD.md               # Model card, ablation results & statistical proof
│   └── figures/                    # Exported diagnostic plots
├── inference/
│   ├── api/main.py                 # Low-latency FastAPI app + Prometheus + /retrain
│   ├── batch.py                    # Batch Parquet scoring CLI
│   └── Dockerfile                  # Container image for Inference API
├── monitoring/
│   ├── drift.py                    # DriftDetector (PSI, KS), ConceptDriftMonitor, scheduler
│   ├── dashboard/app.py            # 5-tab Streamlit MLOps console
│   ├── prometheus.yml              # Prometheus scrape configuration
│   └── Dockerfile                  # Container image for Monitoring Dashboard
├── retraining/
│   └── pipeline.py                 # RetrainingTrigger & idempotent retraining pipeline
├── scripts/
│   └── ci_tasks.py                 # CLI entrypoints invoked by GitHub Actions
├── tests/                          # 13 unit & end-to-end integration tests
├── mlflow/                         # MLflow Project packaging (MLproject, conda.yaml)
├── notebooks/eda.ipynb             # Exploratory analysis & statistical independence tests
├── docker-compose.yml              # Multi-service local stack
├── Makefile                        # Standardized developer & operator commands
├── pytest.ini                      # Pytest rootpath & discovery configuration
├── DESIGN.md                       # Production architecture at scale (1B+ events/day)
├── DATA_DICTIONARY.md              # Raw input schema & cleaning rules
└── README.md                       # Project documentation
```

---

## Key Assumptions & Engineering Trade-offs

- **Synthetic Dataset Signal vs. Production Pipeline Rigor:** 15 univariate statistical tests (min `p = 0.1006`), a 3-fold permutation test (`p = 0.1935`), and `label` vs. `anomaly_type` cross-tabulation (`p = 0.4663`) prove the provided dataset's labels were generated independently of features. Rather than fabricating signal or leaking future data, all leakage controls were strictly preserved and documented transparently in `models/MODEL_CARD.md`.
- **Retaining XGBoost v1 Over Tuned RandomForest:** Although a regularized RandomForest (`max_depth=6`, `min_samples_leaf=40`, `n_estimators=300`) showed a `+0.0010` validation PR-AUC edge, a 1,000-iteration Paired Bootstrap confirmed zero statistical significance (`p = 0.9760`, 95% CI `[-0.0427, +0.0553]`). `XGBoost v1` was retained in `@production` because it exhibits `4×` lower overfitting (Train−Val gap `0.0543` vs. `0.2346`) and `50×` faster single-row inference (`0.55 ms` vs. `27.60 ms` model p99), preserving wide headroom under the `50 ms` API SLA.
- **Class Imbalance & Probability Shift:** Using `scale_pos_weight ≈ 19.6` prioritizes recall on rare malicious flows (`~4.86%`) but shifts raw probabilities toward `0.48–0.52`, yielding a `~36%` alert rate at the default `0.50` threshold. Rather than hardcoding an arbitrary cutoff, the Streamlit Threshold What-If Simulator exposes live alert-budget calibration (e.g., `~5%` alert volume), and calibration (isotonic/Platt) is deferred until signal-bearing production traffic is available.
- **Unseen-Entity Frequency Shift on High-Cardinality IPs:** Under strict chronological splitting, new `src_ip`/`dst_ip` entities appearing in test map to zero/low train-fitted frequency, causing high PSI/KS alerts on `src_ip_freq` and `dst_ip_freq`. This is surfaced explicitly in the dashboard (with a scale toggle) rather than silently suppressed, illustrating why high-cardinality entity counts require rolling/online feature stores in high-churn networks.
- **Human-in-the-Loop Promotion Gate:** Automated retraining promotes winning challengers only to `@staging`, requiring explicit operator approval (or a `v*` Git release tag) for `@production` promotion to prevent automated drift feedback loops or noisy validation wins from degrading live traffic.
- **Lightweight Local Storage (SQLite + Parquet) vs. Distributed Infra:** SQLite (`monitoring/metrics.db`, MLflow backend) and local Parquet files keep single-machine setup reproducible and zero-config; scaling migrations to Kafka/Flink, Feast/Redis, PostgreSQL/TimescaleDB, and Kubernetes are detailed in `DESIGN.md`.

---

## Additional Documentation

- `models/MODEL_CARD.md` — Model specifications, 9-run ablation table, RandomForest bootstrap benchmark, and statistical proofs.
- `features/FEATURE_SCHEMA.md` — Complete 36-feature definitions, transformations, encoding, and `v1.0.0` contract.
- `DESIGN.md` — Architectural blueprint for 1B+ events/day, `<10ms` @ 100K req/s streaming, governance/explainability, and multi-tenancy.
- `DATA_DICTIONARY.md` — Raw dataset schema, quality issues, and cleaning policies.