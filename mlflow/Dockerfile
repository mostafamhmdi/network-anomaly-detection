FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir uv && \
    uv pip install --system --no-cache "mlflow>=3.0.0" "psycopg2-binary>=2.9.9" && \
    mkdir -p /mlflow/artifacts

EXPOSE 5000