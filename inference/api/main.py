"""Inference API (starter).

Implement model loading, preprocessing, prediction, validation, and metrics.
No implementation is provided intentionally.
"""

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Network Anomaly Detection API (starter)", version="0.1.0")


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


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": False}


@app.get("/model/info")
def model_info() -> dict:
    raise HTTPException(status_code=501, detail="Implement model info")


@app.post("/predict", response_model=PredictionOutput)
def predict(record: NetworkLogInput) -> PredictionOutput:
    raise HTTPException(status_code=501, detail="Implement single-record inference")


@app.post("/predict/batch")
def predict_batch(records: List[NetworkLogInput]) -> dict:
    raise HTTPException(status_code=501, detail="Implement batch inference")


@app.get("/metrics")
def metrics() -> str:
    raise HTTPException(status_code=501, detail="Implement Prometheus metrics")
