"""API tests using FastAPI TestClient (no external MLflow server required)."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient
import numpy as np
import pytest
from xgboost import XGBClassifier

from data.cleaning import clean_network_logs
from data.feature_engineering import build_feature_pipeline
import inference.api.main as api_main
from monitoring.drift import ConceptDriftMonitor
from tests.test_data import _load_sample_raw_logs


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    raw = _load_sample_raw_logs(350)
    clean_df, _ = clean_network_logs(raw, batch_id="api_fixture")
    bundle = build_feature_pipeline(clean_df, fit_encoders=True, split=True)

    train_df = bundle["train"]
    feature_cols = bundle["feature_cols"]
    X_train = train_df[feature_cols].astype("float64")
    y_train = train_df["target"].astype(int).to_numpy()
    if len(np.unique(y_train)) < 2:
        y_train[:5] = 1

    model = XGBClassifier(n_estimators=20, max_depth=3, random_state=42, eval_metric="logloss", n_jobs=1)
    model.fit(X_train, y_train)

    encoders = bundle["encoders"]
    encoder_maps = {col: {str(cls): int(i) for i, cls in enumerate(le.classes_)} for col, le in encoders.items()}
    encoder_fallbacks = {col: m.get("UNKNOWN", 0) for col, m in encoder_maps.items()}
    tmp_db = tmp_path_factory.mktemp("api_mon") / "api_metrics.db"

    with TestClient(api_main.app) as c:
        api_main.app.state.model = model
        api_main.app.state.model_version = "test-1"
        api_main.app.state.run_id = "unit-test-run"
        api_main.app.state.feature_names = list(feature_cols)
        api_main.app.state.encoders = encoders
        api_main.app.state.artifacts = bundle["artifacts"]
        api_main.app.state.encoder_maps = encoder_maps
        api_main.app.state.encoder_fallbacks = encoder_fallbacks
        api_main.app.state.drift_monitor = ConceptDriftMonitor(db_path=str(tmp_db))
        api_main.MODEL_LOADED_GAUGE.set(1)
        yield c


VALID_PAYLOAD = {
    "timestamp": "2024-12-01 03:15:00",
    "src_ip": "192.168.1.50",
    "dst_ip": "8.8.8.8",
    "port": 443,
    "bytes": 2400,
    "protocol": "HTTPS",
    "status": "SUCCESS",
}


def test_health_and_model_info(client):
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["model_loaded"] is True

    info = client.get("/model/info")
    assert info.status_code == 200
    assert info.json()["model_version"] == "test-1"
    assert info.json()["n_features"] == 36


def test_predict_valid_schema_and_unseen_categoricals(client):
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == {"anomaly_score", "is_anomaly", "model_version"}
    assert 0.0 <= body["anomaly_score"] <= 1.0
    assert isinstance(body["is_anomaly"], bool)

    # دسته جدید که در آموزش دیده نشده باید بدون خطا مدیریت شود
    unseen_payload = {**VALID_PAYLOAD, "protocol": "BRAND_NEW_PROTO", "status": "MYSTERY_STATUS"}
    r_unseen = client.post("/predict", json=unseen_payload)
    assert r_unseen.status_code == 200
    assert 0.0 <= r_unseen.json()["anomaly_score"] <= 1.0


def test_predict_fast_path_matches_batch_parity(client):
    r_single = client.post("/predict", json=VALID_PAYLOAD).json()
    r_batch = client.post("/predict/batch", json=[VALID_PAYLOAD]).json()["predictions"][0]
    assert r_single["anomaly_score"] == pytest.approx(r_batch["anomaly_score"], abs=1e-5)
    assert r_single["is_anomaly"] == r_batch["is_anomaly"]


def test_predict_latency_under_50ms_p99(client):
    for _ in range(5):
        client.post("/predict", json=VALID_PAYLOAD)

    latencies_ms = []
    for _ in range(40):
        t0 = time.perf_counter()
        resp = client.post("/predict", json=VALID_PAYLOAD)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert resp.status_code == 200

    p99 = float(np.percentile(latencies_ms, 99))
    assert p99 < 50.0, f"Expected p99 < 50ms, got {p99:.2f}ms"


def test_predict_handles_invalid_inputs_gracefully(client):
    bad_ip = {**VALID_PAYLOAD, "src_ip": "192.168.1"}
    assert client.post("/predict", json=bad_ip).status_code == 422

    bad_port = {**VALID_PAYLOAD, "port": 99999}
    assert client.post("/predict", json=bad_port).status_code == 422

    bad_ts = {**VALID_PAYLOAD, "timestamp": "not-a-date"}
    assert client.post("/predict", json=bad_ts).status_code == 422