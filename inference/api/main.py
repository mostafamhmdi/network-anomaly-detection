"""Inference API for Network Anomaly Detection."""

from __future__ import annotations

import ipaddress
from pathlib import Path

from datetime import datetime, timezone
import math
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
from data.feature_engineering import build_feature_pipeline,STANDARD_PROTOCOL_PORTS
from fastapi import BackgroundTasks, FastAPI, HTTPException, Response
from monitoring.drift import ConceptDriftMonitor
from retraining.pipeline import RetrainingTrigger, full_retraining_pipeline


logger = logging.getLogger("uvicorn.error")

MODEL_NAME = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)

FEATURES_DIR = Path(os.getenv("FEATURES_DIR", "features"))
ANOMALY_THRESHOLD = float(os.getenv("ANOMALY_THRESHOLD", "0.5"))
MONITORING_DB_PATH = os.getenv("MONITORING_DB_PATH", "monitoring/metrics.db")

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
PREDICTION_SCORE_DIST = Histogram(
    "prediction_score_distribution",
    "Distribution of predicted anomaly scores",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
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
    app.state.encoder_maps = {}
    app.state.encoder_fallbacks = {}
    app.state.drift_monitor = ConceptDriftMonitor(db_path=MONITORING_DB_PATH)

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
        app.state.encoder_maps = {
            col: {str(cls): int(i) for i, cls in enumerate(le.classes_)}
            for col, le in app.state.encoders.items()
        }
        app.state.encoder_fallbacks = {
            col: mapping.get("UNKNOWN", 0)
            for col, mapping in app.state.encoder_maps.items()
        }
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


class RetrainRequest(BaseModel):
    trigger_reason: str = Field(default="manual_api", description="Reason label for this retrain run")
    force: bool = Field(default=True, description="If False, run only when RetrainingTrigger conditions fire")
    new_data_path: Optional[str] = Field(default=None, description="Optional incremental CSV/Parquet path")
    
    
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

def _parse_utc_timestamp(ts_str: str) -> datetime:
    s = ts_str.strip()
    try:
        dt = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        ts = pd.to_datetime(s, utc=True, errors="coerce")
        if pd.isna(ts):
            raise ValueError(f"invalid timestamp '{ts_str}'")
        return ts.to_pydatetime()


def _preprocess_single_fast(rec: NetworkLogInput) -> np.ndarray:
    """ساخت بردار ۳۶ ویژگی برای تک‌رکورد با پایتون خالص (بدون سربار Pandas) با parity کامل."""
    src_str = rec.src_ip.strip()
    dst_str = rec.dst_ip.strip()
    try:
        src_ip_obj = ipaddress.ip_address(src_str)
        dst_ip_obj = ipaddress.ip_address(dst_str)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Record 0: invalid IP address ({exc})")

    try:
        ts = _parse_utc_timestamp(rec.timestamp)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Record 0: {exc}")

    art = app.state.artifacts or {}
    port = int(rec.port)
    bytes_val = float(art.get("bytes_median", 0.0)) if rec.bytes is None else float(rec.bytes)
    proto = rec.protocol.strip().upper() or "UNKNOWN"
    status = rec.status.strip().upper() or "UNKNOWN"

    hour = ts.hour
    dow = ts.weekday()
    src_priv = int(src_ip_obj.is_private)
    dst_priv = int(dst_ip_obj.is_private)
    port_cat = "well_known" if port <= 1023 else ("registered" if port <= 49151 else "dynamic")

    src_parts = src_str.split(".")
    dst_parts = dst_str.split(".")
    src_sub = ".".join(src_parts[:2]) if len(src_parts) >= 2 else "UNKNOWN"
    dst_sub = ".".join(dst_parts[:2]) if len(dst_parts) >= 2 else "UNKNOWN"

    freq_maps = art.get("freq_maps", {})
    tenc_maps = art.get("target_enc_maps", {})
    g_mean = float(art.get("global_target_mean", 0.05))
    enc_maps = app.state.encoder_maps
    enc_fb = app.state.encoder_fallbacks

    feats = {
        "port": port,
        "bytes_clean": bytes_val,
        "log_bytes": math.log1p(max(bytes_val, 0.0)),
        "is_error_event": 1 if status in ("TIMEOUT", "RESET") else 0,
        "hour": hour,
        "day_of_week": dow,
        "is_weekend": 1 if dow in (5, 6) else 0,
        "is_night": 1 if 0 <= hour <= 6 else 0,
        "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
        "time_since_last_conn": -1.0,
        "bytes_mean_5min": bytes_val,
        "bytes_std_5min": 0.0,
        "bytes_max_5min": bytes_val,
        "bytes_sum_5min": bytes_val,
        "conn_count_5min": 1.0,
        "bytes_mean_1H": bytes_val,
        "bytes_std_1H": 0.0,
        "bytes_max_1H": bytes_val,
        "bytes_sum_1H": bytes_val,
        "conn_count_1H": 1.0,
        "src_is_private": src_priv,
        "dst_is_private": dst_priv,
        "is_internal_traffic": 1 if (src_priv == 1 and dst_priv == 1) else 0,
        "proto_port_mismatch": int(port not in STANDARD_PROTOCOL_PORTS[proto]) if proto in STANDARD_PROTOCOL_PORTS else 0,
        "src_ip_freq": freq_maps.get("src_ip", {}).get(src_str, 0),
        "dst_ip_freq": freq_maps.get("dst_ip", {}).get(dst_str, 0),
        "port_freq": freq_maps.get("port", {}).get(port, 0),
        "src_subnet_16_freq": freq_maps.get("src_subnet_16", {}).get(src_sub, 0),
        "dst_subnet_16_freq": freq_maps.get("dst_subnet_16", {}).get(dst_sub, 0),
        "protocol_target_enc": tenc_maps.get("protocol", {}).get(proto, g_mean),
        "status_target_enc": tenc_maps.get("status", {}).get(status, g_mean),
        "port_category_target_enc": tenc_maps.get("port_category", {}).get(port_cat, g_mean),
        "protocol_encoded": enc_maps["protocol"].get(proto, enc_fb["protocol"]),
        "status_encoded": enc_maps["status"].get(status, enc_fb["status"]),
        "port_category_encoded": enc_maps["port_category"].get(port_cat, enc_fb["port_category"]),
    }

    cols = app.state.feature_names
    return np.array([[feats[c] for c in cols]], dtype=np.float32)


def _predict_single_fast(X_np: np.ndarray) -> float:
    """استنتاج فوق‌سریع روی آرایه NumPy بدون سربار DataFrame."""
    model = app.state.model
    if hasattr(model, "get_booster"):
        booster = model.get_booster()
        try:
            best_iter = model.best_iteration
            it_range = (0, best_iter + 1)
        except AttributeError:
            it_range = (0, 0)
        score = float(booster.inplace_predict(X_np, iteration_range=it_range)[0])
    elif hasattr(model, "predict_proba"):
        score = float(model.predict_proba(X_np)[0, 1])
    elif hasattr(model, "decision_function"):
        raw = -float(model.decision_function(X_np)[0])
        score = 1.0 / (1.0 + math.exp(-raw))
    else:
        score = float(model.predict(X_np)[0])
    return min(max(score, 0.0), 1.0)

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
def predict(record: NetworkLogInput, background_tasks: BackgroundTasks) -> PredictionOutput:
    if app.state.model is None or app.state.encoders is None:
        PREDICTION_REQUESTS.labels(endpoint="predict", status="error").inc()
        raise HTTPException(status_code=503, detail="Model or feature artifacts are not loaded")

    start = time.perf_counter()
    try:
        X_np = _preprocess_single_fast(record)
        score = _predict_single_fast(X_np)
        is_anom = score >= ANOMALY_THRESHOLD
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        PREDICTION_REQUESTS.labels(endpoint="predict", status="success").inc()
        PREDICTION_SCORE_DIST.observe(score)
        if is_anom:
            ANOMALIES_DETECTED.inc()

        logger.info(
            "predict | src=%s dst=%s port=%d proto=%s -> score=%.4f anomaly=%s latency=%.2fms v=%s",
            record.src_ip, record.dst_ip, record.port, record.protocol,
            score, is_anom, elapsed_ms, app.state.model_version,
        )
        background_tasks.add_task(
        app.state.drift_monitor.log_prediction,
        str(app.state.model_version),
        score,
        int(is_anom),
    )
        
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
def predict_batch(records: List[NetworkLogInput], background_tasks: BackgroundTasks) -> dict:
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
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        PREDICTION_REQUESTS.labels(endpoint="predict_batch", status="success").inc()
        for s in scores:
            PREDICTION_SCORE_DIST.observe(float(s))
        if anom_count > 0:
            ANOMALIES_DETECTED.inc(anom_count)

        logger.info(
            "predict_batch | count=%d anomalies=%d mean_score=%.4f latency=%.2fms v=%s",
            len(predictions),
            anom_count,
            float(np.mean(scores)),
            elapsed_ms,
            app.state.model_version,
        )
        background_tasks.add_task(
        app.state.drift_monitor.log_predictions_batch,
        str(app.state.model_version),
        scores.tolist(),
        [int(p["is_anomaly"]) for p in predictions],
    )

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

@app.post("/retrain")
def trigger_retraining(req: RetrainRequest) -> dict:
    """ماشه دستی بازآموزی از طریق API (با پشتیبانی از بررسی شرط Trigger و Idempotency)."""
    prod_ver = str(app.state.model_version or "1")
    reason = req.trigger_reason

    if not req.force:
        eval_res = RetrainingTrigger(db_path=MONITORING_DB_PATH).should_retrain(model_version=prod_ver)
        if not eval_res["should_retrain"]:
            return {"status": "skipped", "trigger_evaluation": eval_res}
        reason = "+".join(eval_res["reasons"])

    try:
        return full_retraining_pipeline(
            trigger_reason=reason,
            model_version=prod_ver,
            new_data_path=req.new_data_path,
            db_path=MONITORING_DB_PATH,
            model_name=MODEL_NAME,
            tracking_uri=TRACKING_URI,
        )
    except Exception as exc:
        logger.exception("Retraining failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Retraining failed: {exc}")