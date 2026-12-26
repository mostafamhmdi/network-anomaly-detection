# ML Pipeline Makefile

.PHONY: setup train serve batch monitor retrain test lint clean help

# Default target
help:
	@echo "ML Anomaly Detection Pipeline"
	@echo ""
	@echo "Usage:"
	@echo "  make setup       - Install dependencies and generate test data"
	@echo "  make train       - Run full training pipeline with MLflow"
	@echo "  make serve       - Start inference API (requires model in registry)"
	@echo "  make batch       - Run batch inference on test data"
	@echo "  make monitor     - Run drift detection"
	@echo "  make retrain     - Trigger retraining pipeline"
	@echo "  make test        - Run all tests"
	@echo "  make lint        - Run linting (ruff, black, mypy)"
	@echo "  make clean       - Clean artifacts"
	@echo "  make docker-up   - Start Docker Compose stack"
	@echo "  make docker-down - Stop Docker Compose stack"

# Variables
PYTHON := python3
PIP := pip3
MLFLOW_URI := http://localhost:5000
MODEL_NAME := network-anomaly-detector

# Setup
setup:
	@echo "Setting up environment..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt -r requirements-dev.txt
	@echo "Setup complete!"

# Docker
docker-up:
	docker-compose up -d
	@echo "Waiting for services..."
	@sleep 15
	@echo "Services ready:"
	@echo "  MLflow: http://localhost:5000"
	@echo "  MinIO: http://localhost:9001 (minio/minio123)"
	@echo "  API: http://localhost:8000/health"
	@echo "  Dashboard: http://localhost:8501"

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

# Training
train: docker-up
	@echo "Running training pipeline..."
	MLFLOW_TRACKING_URI=$(MLFLOW_URI) \
	$(PYTHON) -m models.train
	@echo "Training complete. Check MLflow at $(MLFLOW_URI)"

# Inference API
serve: docker-up
	@echo "Starting inference API..."
	@echo "API will be available at http://localhost:8000"
	$(PYTHON) -m inference.api.main

# Batch Inference
batch:
	@echo "Running batch inference..."
	$(PYTHON) -m inference.batch \
		features/test.parquet \
		predictions.parquet \
		--model $(MODEL_NAME) \
		--stage Production \
		--tracking-uri $(MLFLOW_URI)
	@echo "Batch inference complete. Results in predictions.parquet"

# Monitoring
monitor:
	@echo "Running drift detection..."
	$(PYTHON) -m monitoring.drift
	@echo "Drift check complete. Check monitoring/metrics.db"

# Retraining
retrain:
	@echo "Triggering retraining pipeline..."
	$(PYTHON) -m retraining.pipeline --reason manual
	@echo "Retraining triggered. Check MLflow for progress."

# Testing
test:
	@echo "Running tests..."
	$(PYTHON) -m pytest tests/ -v --tb=short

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

# Linting
lint:
	@echo "Running linters..."
	ruff check .
	black --check .
	isort --check-only .
	mypy --ignore-missing-imports .

lint-fix:
	ruff check --fix .
	black .
	isort .

# Cleaning
clean:
	@echo "Cleaning artifacts..."
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf mlruns
	rm -rf features/*.parquet features/*.joblib features/*.json
	rm -rf predictions.parquet
	rm -rf monitoring/metrics.db
	rm -rf last_training.json
	@echo "Clean complete!"

# Development
dev-install:
	$(PIP) install -e ".[dev]"

pre-commit:
	pre-commit install
	pre-commit run --all-files

# MLflow
mlflow-ui:
	@echo "Starting MLflow UI..."
	mlflow server --host 0.0.0.0 --port 5000

# Quick pipeline test (subset data)
quick-test:
	@echo "Running quick pipeline test..."
	$(PYTHON) -c "
	import pandas as pd
	from data.cleaning import clean_network_logs, compute_file_hash
	from pathlib import Path
	df = pd.read_csv('network_logs_dirty.csv')
	batch_id = compute_file_hash(Path('network_logs_dirty.csv'))
	clean, quarantine = clean_network_logs(df, batch_id)
	print(f'Clean: {len(clean)}, Quarantine: {len(quarantine)}')
	assert len(clean) > len(df) * 0.5, 'Clean ratio too low'
	print('Quick test passed!')
	"