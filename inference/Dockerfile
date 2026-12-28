FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY inference/api ./inference/api
COPY models ./models
COPY data/feature_engineering.py ./data/
COPY features/encoders.joblib ./features/
COPY features/feature_artifacts.joblib ./features/

COPY monitoring ./monitoring
COPY retraining ./retraining

# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "inference.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
