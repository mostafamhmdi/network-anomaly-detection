"""Unit tests for Data Drift (PSI, KS-test) and Concept Drift monitoring."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from monitoring.drift import ConceptDriftMonitor, DriftDetector, run_drift_check


def _make_reference_and_current(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ref = pd.DataFrame(
        {
            "bytes_clean": rng.lognormal(mean=8.0, sigma=1.2, size=2000),
            "port": rng.choice([80, 443, 22, 53, 8080], size=2000),
            "is_night": (rng.random(2000) < 0.25).astype(int),
        }
    )
    cur = pd.DataFrame(
        {
            "bytes_clean": rng.lognormal(mean=8.0, sigma=1.2, size=800),
            "port": rng.choice([80, 443, 22, 53, 8080], size=800),
            "is_night": (rng.random(800) < 0.25).astype(int),
        }
    )
    return ref, cur


def test_psi_low_on_same_distribution():
    ref, cur = _make_reference_and_current()
    cols = ["bytes_clean", "port", "is_night"]
    detector = DriftDetector(reference_data=ref, feature_cols=cols)

    psi = detector.calculate_psi(cur)
    ks = detector.calculate_ks_test(cur)

    assert set(psi.keys()) == set(cols)
    for col in cols:
        assert 0.0 <= psi[col] < 0.1, f"Expected low PSI for {col}, got {psi[col]}"
        assert 0.0 <= ks[col]["statistic"] <= 1.0
        assert 0.0 <= ks[col]["p_value"] <= 1.0


def test_synthetic_drift_triggers_psi_and_sqlite_alert(tmp_path):
    ref, cur = _make_reference_and_current()
    cols = ["bytes_clean", "port", "is_night"]

    drifted = cur.copy()
    drifted["bytes_clean"] = drifted["bytes_clean"] * 15.0
    drifted["is_night"] = 1

    db_file = tmp_path / "test_metrics.db"
    report = run_drift_check(
        current_data=drifted,
        reference_data=ref,
        feature_cols=cols,
        db_path=str(db_file),
        psi_threshold=0.2,
    )

    assert report["drift_detected"] is True
    assert "bytes_clean" in report["drifted_features"]
    assert "is_night" in report["drifted_features"]
    assert report["psi"]["bytes_clean"] > 0.2
    assert report["psi"]["is_night"] > 0.2
    assert report["ks_test"]["bytes_clean"]["p_value"] < 0.05

    with sqlite3.connect(str(db_file)) as conn:
        alert_names = {row[0] for row in conn.execute("SELECT metric_name FROM alerts").fetchall()}
    assert "psi_bytes_clean" in alert_names
    assert "psi_is_night" in alert_names


def test_concept_drift_monitor_summary_and_entropy(tmp_path):
    db_file = tmp_path / "concept.db"
    monitor = ConceptDriftMonitor(db_path=str(db_file))

    monitor.log_predictions_batch(
        model_version="1",
        scores=[0.1, 0.2, 0.85, 0.9],
        is_anomalies=[0, 0, 1, 1],
        true_labels=[0, 0, 1, 0],
    )
    summary = monitor.get_prediction_summary()

    assert summary["count"] == 4
    assert summary["anomaly_rate"] == 0.5
    assert 0.0 < summary["mean_entropy"] < 1.0
    assert summary["labeled_count"] == 4
    assert summary["precision"] == 0.5
    assert summary["recall"] == 1.0