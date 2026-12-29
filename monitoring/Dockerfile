FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gcc \
    libgomp1 \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt streamlit>=1.35.0 matplotlib>=3.8.0

COPY monitoring ./monitoring
COPY retraining ./retraining
COPY models ./models
COPY data ./data

RUN mkdir -p features && \
    useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

CMD ["streamlit", "run", "monitoring/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]