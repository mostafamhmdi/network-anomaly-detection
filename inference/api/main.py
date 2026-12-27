"""Inference API for Network Anomaly Detection."""

from __future__ import annotations

import ipaddress
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
import logging
import os
from typing import Any, List, Optional

from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field
import time

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from models.registry import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI, load_production_model
from data.feature_engineering import build_feature_pipeline

logger = logging.getLogger("uvicorn.error")

MODEL_NAME = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)

FEATURES_DIR = Path(os.getenv("FEATURES_DIR", "features"))
ANOMALY_THRESHOLD = float(os.getenv("ANOMALY_THRESHOLD", "0.5"))

PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Total number of prediction requests",
    ["endpoint", "status"],
)
ANOMALIES_DETECTED = Counter(
    "anomalies_detected_total",
    "Total number of records flagged as anomaly",
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Latency of prediction endpoints in seconds",
    ["endpoint"],
)
MODEL_LOADED_GAUGE = Gauge(
    "model_loaded",
    "1 if the production model is loaded in memory, else 0",
)

def _extract_feature_names(model: Any) -> list[str]:
    """استخراج نام و ترتیب دقیق ویژگی‌ها از خود مدل (جلوگیری از باگ mismatch)."""
    if hasattr(model, "get_booster"):
        return list(model.get_booster().feature_names or [])
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: لود یک‌باره مدل @production در رم | Shutdown: آزادسازی."""
    app.state.model = None
    app.state.model_version = None
    app.state.run_id = None
    app.state.feature_names = []
    app.state.encoders = None
    app.state.artifacts = None

    try:
        model = load_production_model(
            model_name=MODEL_NAME,
            stage=MODEL_STAGE,
            tracking_uri=TRACKING_URI,
        )
        client = MlflowClient(tracking_uri=TRACKING_URI)
        mv = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=MODEL_STAGE.strip().lower(),
        )

        app.state.model = model
        app.state.model_version = str(mv.version)
        app.state.run_id = mv.run_id
        app.state.feature_names = _extract_feature_names(model)
        app.state.encoders = joblib.load(FEATURES_DIR / "encoders.joblib")
        app.state.artifacts = joblib.load(FEATURES_DIR / "feature_artifacts.joblib")
        MODEL_LOADED_GAUGE.set(1)
        logger.info(
            "Loaded %s v%s (@%s) | type=%s | features=%d",
            MODEL_NAME,
            app.state.model_version,
            MODEL_STAGE.lower(),
            type(model).__name__,
            len(app.state.feature_names),
        )
    except Exception as exc:
        logger.warning("Could not load model on startup: %s", exc)
        MODEL_LOADED_GAUGE.set(0)

    yield
    
    MODEL_LOADED_GAUGE.set(0)
    app.state.model = None


app = FastAPI(
    title="Network Anomaly Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


class NetworkLogInput(BaseModel):
    timestamp: str
    src_ip: str
    dst_ip: str
    port: int = Field(..., ge=1, le=65535)
    bytes: Optional[int] = Field(None, ge=0)
    protocol: str
    status: str


class PredictionOutput(BaseModel):
    anomaly_score: float = Field(..., ge=0, le=1)
    is_anomaly: bool
    model_version: str

def _preprocess_records(records: List[NetworkLogInput]) -> pd.DataFrame:
    """تبدیل لاگ‌های خام JSON به DataFrame شامل ۳۶ ویژگی دقیقاً مطابق پایپ‌لاین فاز ۱."""
    bytes_median = float((app.state.artifacts or {}).get("bytes_median", 0.0))
    rows = []

    for idx, rec in enumerate(records):
        # اعتبارسنجی IP و Timestamp قبل از ساخت ویژگی
        try:
            ipaddress.ip_address(rec.src_ip.strip())
            ipaddress.ip_address(rec.dst_ip.strip())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Record {idx}: invalid IP address ({exc})")

        ts = pd.to_datetime(rec.timestamp, utc=True, errors="coerce")
        if pd.isna(ts):
            raise HTTPException(status_code=422, detail=f"Record {idx}: invalid timestamp '{rec.timestamp}'")

        rows.append({
            "event_timestamp": ts,
            "src_ip": rec.src_ip.strip(),
            "dst_ip": rec.dst_ip.strip(),
            "port": int(rec.port),
            "bytes_clean": bytes_median if rec.bytes is None else float(rec.bytes),
            "protocol": rec.protocol.strip().upper() or "UNKNOWN",
            "status": rec.status.strip().upper() or "UNKNOWN",
        })

    raw_df = pd.DataFrame(rows)
    result = build_feature_pipeline(
        raw_df,
        fit_encoders=False,
        encoders=app.state.encoders,
        artifacts=app.state.artifacts,
        split=False,
    )
    feat_df = result["features"]

    # مرتب‌سازی دقیق ستون‌ها بر اساس ترتیب مورد انتظار مدلِ لودشده
    cols = app.state.feature_names or result["feature_cols"]
    return feat_df[cols].astype("float64")


def _predict_scores(X: pd.DataFrame) -> np.ndarray:
    """محاسبه امتیاز ناهنجاری در بازه [0, 1] برای هر نوع مدل (XGBoost یا sklearn)."""
    model = app.state.model
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    elif hasattr(model, "decision_function"):
        raw = -np.asarray(model.decision_function(X), dtype=float)
        scores = 1.0 / (1.0 + np.exp(-raw))  # نگاشت به بازه (0, 1) برای IsolationForest
    else:
        scores = np.asarray(model.predict(X), dtype=float)
    return np.clip(scores, 0.0, 1.0)

@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": app.state.model is not None,
    }


@app.get("/model/info")
def model_info() -> dict:
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {
        "model_name": MODEL_NAME,
        "model_stage": MODEL_STAGE,
        "model_version": app.state.model_version,
        "run_id": app.state.run_id,
        "model_type": type(app.state.model).__name__,
        "n_features": len(app.state.feature_names),
        "feature_names": app.state.feature_names,
    }

@app.post("/predict", response_model=PredictionOutput)
def predict(record: NetworkLogInput) -> PredictionOutput:
    if app.state.model is None or app.state.encoders is None:
        PREDICTION_REQUESTS.labels(endpoint="predict", status="error").inc()
        raise HTTPException(status_code=503, detail="Model or feature artifacts are not loaded")

    start = time.perf_counter()
    try:
        X = _preprocess_records([record])
        score = float(_predict_scores(X)[0])
        is_anom = score >= ANOMALY_THRESHOLD

        PREDICTION_REQUESTS.labels(endpoint="predict", status="success").inc()
        if is_anom:
            ANOMALIES_DETECTED.inc()

        return PredictionOutput(
            anomaly_score=round(score, 6),
            is_anomaly=is_anom,
            model_version=str(app.state.model_version),
        )
    except HTTPException:
        PREDICTION_REQUESTS.labels(endpoint="predict", status="error").inc()
        raise
    finally:
        PREDICTION_LATENCY.labels(endpoint="predict").observe(time.perf_counter() - start)


@app.post("/predict/batch")
def predict_batch(records: List[NetworkLogInput]) -> dict:
    if app.state.model is None or app.state.encoders is None:
        PREDICTION_REQUESTS.labels(endpoint="predict_batch", status="error").inc()
        raise HTTPException(status_code=503, detail="Model or feature artifacts are not loaded")
    if not records:
        return {"predictions": [], "count": 0, "anomaly_count": 0, "model_version": str(app.state.model_version)}

    start = time.perf_counter()
    try:
        X = _preprocess_records(records)
        scores = _predict_scores(X)
        predictions = [
            PredictionOutput(
                anomaly_score=round(float(s), 6),
                is_anomaly=bool(s >= ANOMALY_THRESHOLD),
                model_version=str(app.state.model_version),
            ).model_dump()
            for s in scores
        ]
        anom_count = sum(1 for p in predictions if p["is_anomaly"])

        PREDICTION_REQUESTS.labels(endpoint="predict_batch", status="success").inc()
        if anom_count > 0:
            ANOMALIES_DETECTED.inc(anom_count)

        return {
            "predictions": predictions,
            "count": len(predictions),
            "anomaly_count": anom_count,
            "model_version": str(app.state.model_version),
        }
    except HTTPException:
        PREDICTION_REQUESTS.labels(endpoint="predict_batch", status="error").inc()
        raise
    finally:
        PREDICTION_LATENCY.labels(endpoint="predict_batch").observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)