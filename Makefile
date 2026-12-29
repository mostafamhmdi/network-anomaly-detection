# ML Pipeline Makefile — Network Anomaly Detection

.PHONY: help setup fixture features train serve dashboard batch monitor retrain \
        promote-prod rollback test lint quick-test mlflow-ui \
        docker-up docker-down docker-logs clean

# Overridable variables
PYTHON ?= python3
PIP ?= pip3
DOCKER_COMPOSE ?= docker compose
MLFLOW_URI ?= http://127.0.0.1:5000
MODEL_NAME ?= network-anomaly-detector
VERSION ?= 1

help:
	@echo "Network Anomaly Detection — MLOps Pipeline"
	@echo ""
	@echo "Core Workflow:"
	@echo "  make setup         - Install core and dev dependencies"
	@echo "  make fixture       - Generate synthetic CI CSV if network_logs_dirty.csv is absent"
	@echo "  make features      - Run data cleaning and feature engineering (36 features, v1.0.0)"
	@echo "  make train         - Train & track all models in MLflow (requires MLflow server)"
	@echo "  make serve         - Start FastAPI inference server on :8000"
	@echo "  make dashboard     - Launch Streamlit MLOps console on :8501"
	@echo "  make batch         - Run batch inference on features/test.parquet"
	@echo "  make monitor       - Run PSI & KS drift detection against training baseline"
	@echo "  make retrain       - Run manual Champion vs. Challenger retraining pipeline"
	@echo ""
	@echo "Registry Lifecycle:"
	@echo "  make promote-prod VERSION=1 - Promote a registered version to @production"
	@echo "  make rollback VERSION=1     - Roll back @production alias to a prior version"
	@echo ""
	@echo "Quality & Docker:"
	@echo "  make test          - Run full pytest suite (13 unit + integration tests)"
	@echo "  make lint          - Run Ruff and Mypy checks (matches GitHub Actions CI)"
	@echo "  make quick-test    - Run fast PR validation gate (subset training)"
	@echo "  make mlflow-ui     - Start local MLflow tracking server on :5000"
	@echo "  make docker-up     - Start full Docker Compose stack"
	@echo "  make docker-down   - Stop Docker Compose stack"
	@echo "  make docker-logs   - Tail Docker Compose service logs"
	@echo "  make clean         - Remove generated caches and temporary artifacts"

# --- Setup & Data ---
setup:
	$(PIP) install --upgrade pip$(PIP) install -r requirements.txt -r requirements-dev.txt
	@echo "Environment setup complete."

fixture:
	@if [ ! -f network_logs_dirty.csv ]; then \
		$(PYTHON) ci/make_fixture.py; \
	else \
		echo "network_logs_dirty.csv already exists; skipping fixture generation."; \
	fi

features:
	$(PYTHON) -m data.feature_engineering

# --- MLflow & Training ---
mlflow-ui:
	mlflow server --host 0.0.0.0 --port 5000

train:
	MLFLOW_TRACKING_URI=$(MLFLOW_URI)$(PYTHON) -m models.train

# --- Registry Promotion & Rollback ---
promote-prod:
	MLFLOW_TRACKING_URI=$(MLFLOW_URI)$(PYTHON) -c "from models.registry import promote_model; promote_model(version='$(VERSION)', stage='Production', model_name='$(MODEL_NAME)'); print('Promoted $(MODEL_NAME) v$(VERSION) -> @production')"

rollback:
	MLFLOW_TRACKING_URI=$(MLFLOW_URI)$(PYTHON) -c "from models.registry import rollback_model; rollback_model(target_version='$(VERSION)', model_name='$(MODEL_NAME)'); print('Rolled back $(MODEL_NAME) @production -> v$(VERSION)')"

# --- Serving, Batch & Monitoring ---
serve:
	MLFLOW_TRACKING_URI=$(MLFLOW_URI)$(PYTHON) -m uvicorn inference.api.main:app --host 0.0.0.0 --port 8000

dashboard:
	streamlit run monitoring/dashboard/app.py --server.port 8501

batch:
	MLFLOW_TRACKING_URI=$(MLFLOW_URI)$(PYTHON) -m inference.batch

monitor:
	$(PYTHON) -m monitoring.drift

retrain:
	MLFLOW_TRACKING_URI=$(MLFLOW_URI)$(PYTHON) -c "import json; from retraining.pipeline import full_retraining_pipeline; print(json.dumps(full_retraining_pipeline(trigger_reason='manual', force=True), indent=2, default=str))"

# --- Testing & Code Quality (mirrors .github/workflows/ml-cicd.yml) ---
test:
	$(PYTHON) -m pytest -v

test-data:
	$(PYTHON) -m pytest tests/test_data.py -v

test-model:
	$(PYTHON) -m pytest tests/test_model.py -v

test-api:
	$(PYTHON) -m pytest tests/test_api.py -v

test-drift:
	$(PYTHON) -m pytest tests/test_drift.py -v

test-integration:
	$(PYTHON) -m pytest tests/test_integration.py -v

lint:
	ruff check data models inference monitoring retraining scripts tests --select E9,F63,F7,F82
	mypy --explicit-package-bases --ignore-missing-imports monitoring/drift.py retraining/pipeline.py scripts/ci_tasks.py

quick-test:
	$(PYTHON) -m scripts.ci_tasks pr-validate --min-pr-auc 0.02 --subset-rows 1500

# --- Docker Stack ---
docker-up:
	$(DOCKER_COMPOSE) up -d --build
	@echo "Stack started:"
	@echo "  MLflow UI:   http://localhost:5000"
	@echo "  FastAPI:     http://localhost:8000/docs"
	@echo "  Prometheus:  http://localhost:9090"
	@echo "  Dashboard:   http://localhost:8501"

docker-down:
	$(DOCKER_COMPOSE) down

docker-logs:
	$(DOCKER_COMPOSE) logs -f

# --- Cleanup ---
clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf artifacts/ predictions.parquet
	rm -rf features/*.parquet features/*.joblib features/*.json
	rm -rf monitoring/metrics.db