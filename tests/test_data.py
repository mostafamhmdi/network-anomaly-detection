"""Data pipeline tests: cleaning, quarantine, feature schema, NaN check, and temporal split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.cleaning import clean_network_logs
from data.feature_engineering import build_feature_pipeline


def _load_sample_raw_logs(n_rows: int = 400) -> pd.DataFrame:
    csv_path = Path("network_logs_dirty.csv")
    if csv_path.exists():
        return pd.read_csv(csv_path, dtype=str, keep_default_na=False).head(n_rows)

    rng = np.random.default_rng(42)
    base_ts = pd.date_range("2024-12-01", periods=n_rows, freq="2min", tz="UTC")
    labels = np.where(rng.random(n_rows) < 0.1, "1", "0")
    return pd.DataFrame(
        {
            "timestamp": [t.strftime("%Y-%m-%d %H:%M:%S") for t in base_ts],
            "src_ip": [f"192.168.1.{int(i)}" for i in rng.integers(1, 50, size=n_rows)],
            "dst_ip": [f"10.0.0.{int(i)}" for i in rng.integers(1, 50, size=n_rows)],
            "port": rng.choice(["80", "443", "22", "53", "8080"], size=n_rows),
            "bytes": rng.integers(100, 50000, size=n_rows).astype(str),
            "protocol": rng.choice(["HTTP", "HTTPS", "SSH", "DNS"], size=n_rows),
            "status": rng.choice(["SUCCESS", "TIMEOUT", "RESET"], size=n_rows),
            "label": labels,
            "anomaly_type": np.where(labels == "1", "port_scan", "normal"),
        }
    )


def test_cleaning_quarantines_invalid_records():
    raw = _load_sample_raw_logs(100).copy()
    bad_row = raw.iloc[[0]].copy()
    bad_row["src_ip"] = "999.999.1"
    bad_row["timestamp"] = "not-a-timestamp"
    combined = pd.concat([raw, bad_row], ignore_index=True)

    clean_df, quarantine_df = clean_network_logs(combined, batch_id="test_batch_1")

    assert len(clean_df) > 0
    assert len(quarantine_df) >= 1


def test_feature_schema_no_nan_and_temporal_split():
    raw = _load_sample_raw_logs(400)
    clean_df, _ = clean_network_logs(raw, batch_id="test_batch_2")
    bundle = build_feature_pipeline(clean_df, fit_encoders=True, split=True)

    feature_cols = bundle["feature_cols"]
    train_df, val_df, test_df = bundle["train"], bundle["val"], bundle["test"]

    assert bundle["schema_version"] == "1.0.0"
    assert len(feature_cols) == 36
    assert len(train_df) > len(val_df) > 0
    assert len(test_df) > 0

    for split_name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        assert set(feature_cols).issubset(df.columns), f"Missing features in {split_name}"
        arr = df[feature_cols].to_numpy(dtype=float)
        assert not np.isnan(arr).any(), f"Found NaN in {split_name} features"
        assert np.isfinite(arr).all(), f"Found Inf in {split_name} features"

    ts_col = "event_timestamp" if "event_timestamp" in train_df.columns else "timestamp"
    assert train_df[ts_col].max() <= val_df[ts_col].min()
    assert val_df[ts_col].max() <= test_df[ts_col].min()