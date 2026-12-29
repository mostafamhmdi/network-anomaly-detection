FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (curl for healthcheck, libgomp1 for XGBoost/LightGBM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gcc \
    libgomp1 \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (+ matplotlib for /retrain evaluation plots)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt matplotlib>=3.8.0

# Copy application code (no gitignored artifacts in COPY so fresh clones build cleanly)
COPY data ./data
COPY models ./models
COPY inference ./inference
COPY monitoring ./monitoring
COPY retraining ./retraining
COPY scripts ./scripts
COPY ci/make_fixture.py ./ci/make_fixture.py

RUN mkdir -p features artifacts && \
    useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "inference.api.main:app", "--host", "0.0.0.0", "--port", "8000"]