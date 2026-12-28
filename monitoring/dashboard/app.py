"""Streamlit monitoring dashboard for Network Anomaly Detection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monitoring.drift import ConceptDriftMonitor, run_drift_check

st.set_page_config(page_title="Network Anomaly Detection — Monitoring", layout="wide")

DEFAULT_DB = os.getenv("MONITORING_DB_PATH", "monitoring/metrics.db")
DEFAULT_API_URL = os.getenv("INFERENCE_API_URL", "http://127.0.0.1:8000")


def _load_table(db_path: str, query: str) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def _fetch_api_operational_metrics(api_url: str) -> dict:
    """خواندن وضعیت سلامت و متریک‌های عملیاتی زنده از سرویس FastAPI."""
    info = {"online": False, "model_loaded": False, "total_requests": 0, "avg_latency_ms": None}
    try:
        health = requests.get(f"{api_url}/health", timeout=1.5).json()
        info["online"] = health.get("status") == "ok"
        info["model_loaded"] = bool(health.get("model_loaded", False))

        metrics_text = requests.get(f"{api_url}/metrics", timeout=1.5).text
        req_matches = re.findall(r'^prediction_requests_total\{[^}]+\}\s+([0-9.eE+-]+)', metrics_text, re.M)
        info["total_requests"] = int(sum(float(v) for v in req_matches))

        lat_sum = sum(
            float(v) for v in re.findall(r'^prediction_latency_seconds_sum\{[^}]+\}\s+([0-9.eE+-]+)', metrics_text, re.M)
        )
        lat_cnt = sum(
            float(v) for v in re.findall(r'^prediction_latency_seconds_count\{[^}]+\}\s+([0-9.eE+-]+)', metrics_text, re.M)
        )
        if lat_cnt > 0:
            info["avg_latency_ms"] = round((lat_sum / lat_cnt) * 1000.0, 2)
    except Exception:
        pass
    return info


# --- Sidebar Controls ---
st.sidebar.header("Configuration")
db_path = st.sidebar.text_input("SQLite Metrics DB", value=DEFAULT_DB)
api_url = st.sidebar.text_input("FastAPI Service URL", value=DEFAULT_API_URL)
psi_threshold = st.sidebar.slider("PSI Alert Threshold", 0.05, 0.50, 0.20, 0.05)

if st.sidebar.button("Refresh Dashboard"):
    st.rerun()

st.sidebar.divider()
if st.sidebar.button("Run Drift Check Now (train vs test)"):
    meta_path = Path("features/feature_metadata.json")
    if meta_path.exists() and Path("features/train.parquet").exists() and Path("features/test.parquet").exists():
        cols = json.loads(meta_path.read_text(encoding="utf-8"))["feature_cols"]
        ref_df = pd.read_parquet("features/train.parquet")
        cur_df = pd.read_parquet("features/test.parquet")
        report = run_drift_check(cur_df, ref_df, cols, db_path=db_path, psi_threshold=psi_threshold)
        st.sidebar.success(f"Done! max_psi={report['max_psi']:.4f} | alerts={len(report['drifted_features'])}")
        st.rerun()
    else:
        st.sidebar.error("Feature parquet files not found in features/.")

# --- Header ---
st.title("Network Anomaly Detection — Monitoring")

if not Path(db_path).exists():
    st.warning(
        f"Database `{db_path}` not found yet. Run `python -m inference.batch` and `python -m monitoring.drift` first."
    )
    st.stop()

monitor = ConceptDriftMonitor(db_path=db_path)
pred_summary = monitor.get_prediction_summary(limit=10000)
api_status = _fetch_api_operational_metrics(api_url)

alerts_df = _load_table(db_path, "SELECT timestamp, metric_name, value, threshold, message FROM alerts ORDER BY id DESC LIMIT 100")
latest_drift_df = _load_table(
    db_path,
    """
    SELECT metric_name, value, threshold, is_alert, timestamp
    FROM drift_metrics
    WHERE id IN (SELECT MAX(id) FROM drift_metrics GROUP BY metric_name)
    ORDER BY value DESC
    """,
)
preds_df = _load_table(
    db_path,
    "SELECT id, timestamp, model_version, anomaly_score, is_anomaly, true_label FROM predictions ORDER BY id DESC LIMIT 5000",
)

# --- Top KPI Row ---
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("API Status", "Online" if api_status["online"] else "Offline", "Model OK" if api_status["model_loaded"] else "No Model")
c2.metric("API Avg Latency", f"{api_status['avg_latency_ms']} ms" if api_status["avg_latency_ms"] is not None else "N/A", f"{api_status['total_requests']} live reqs")
c3.metric("Logged Predictions", f"{pred_summary['count']:,}")
c4.metric("Anomaly Rate", f"{pred_summary['anomaly_rate'] * 100:.2f}%")
c5.metric("Prediction Entropy", f"{pred_summary['mean_entropy']:.4f}")
c6.metric("Total Alerts", f"{len(alerts_df)}")

st.divider()

tab_alerts, tab_drift, tab_preds = st.tabs(["Alerts", "Data Drift (PSI & KS)", "Predictions & Concept Drift"])

# --- Tab 1: Alerts ---
with tab_alerts:
    st.subheader("Triggered Threshold Alerts")
    if alerts_df.empty:
        st.success("No alerts triggered. All monitored metrics are within thresholds.")
    else:
        st.error(f"{len(alerts_df)} alert event(s) logged in `{db_path}`.")
        st.dataframe(alerts_df, use_container_width=True, hide_index=True)

# --- Tab 2: Data Drift ---
with tab_drift:
    st.subheader("Feature Distribution Drift vs. Training Baseline")
    if latest_drift_df.empty:
        st.info("No drift metrics logged yet. Click 'Run Drift Check Now' in the sidebar.")
    else:
        psi_df = latest_drift_df[latest_drift_df["metric_name"].str.startswith("psi_")].copy()
        psi_df["feature"] = psi_df["metric_name"].str.removeprefix("psi_")
        ks_df = latest_drift_df[latest_drift_df["metric_name"].str.startswith("ks_")].copy()
        ks_df["feature"] = ks_df["metric_name"].str.removeprefix("ks_")

        merged = psi_df[["feature", "value"]].rename(columns={"value": "psi"}).merge(
            ks_df[["feature", "value"]].rename(columns={"value": "ks_stat"}),
            on="feature",
            how="outer",
        ).sort_values("psi", ascending=False)

        merged["status"] = np.where(
            merged["psi"] >= psi_threshold,
            "ALERT",
            np.where(merged["psi"] >= psi_threshold / 2.0, "WARNING", "OK"),
        )

        hide_high_card = st.checkbox("Hide unseen-entity frequency features (`src_ip_freq`, `dst_ip_freq`) for clearer scale", value=False)
        plot_df = merged[~merged["feature"].isin(["src_ip_freq", "dst_ip_freq"])] if hide_high_card else merged
        top_plot = plot_df.head(15).sort_values("psi", ascending=True)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        colors = ["#d9534f" if v >= psi_threshold else ("#f0ad4e" if v >= psi_threshold / 2.0 else "#2e86ab") for v in top_plot["psi"]]
        ax.barh(top_plot["feature"], top_plot["psi"], color=colors)
        ax.axvline(psi_threshold, color="#b22222", linestyle="--", linewidth=1.5, label=f"Alert Threshold ({psi_threshold:.2f})")
        ax.set_xlabel("Population Stability Index (PSI)")
        ax.set_title("Top Features by PSI")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(merged.reset_index(drop=True), use_container_width=True, hide_index=True)

# --- Tab 3: Predictions & Concept Drift ---
with tab_preds:
    st.subheader("Prediction Distribution & Concept Drift")
    if preds_df.empty:
        st.info("No predictions logged yet. Run `python -m inference.batch` or send requests to `/predict`.")
    else:
        col_left, col_right = st.columns(2)
        with col_left:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.hist(preds_df["anomaly_score"], bins=25, color="#2e86ab", edgecolor="white", alpha=0.85)
            ax.axvline(0.5, color="#d9534f", linestyle="--", linewidth=1.5, label="Decision Threshold (0.50)")
            ax.set_xlabel("Anomaly Score")
            ax.set_ylabel("Count")
            ax.set_title("Anomaly Score Distribution")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_right:
            ordered = preds_df.sort_values("id").reset_index(drop=True)
            ordered["rolling_score"] = ordered["anomaly_score"].rolling(window=50, min_periods=1).mean()
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.plot(ordered.index, ordered["rolling_score"], color="#1b4965", linewidth=1.5)
            ax.set_xlabel("Prediction Sequence")
            ax.set_ylabel("Rolling Mean Score (w=50)")
            ax.set_title("Score Trend Over Time")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if "labeled_count" in pred_summary:
            st.markdown("#### Labeled Feedback Performance")
            l1, l2, l3 = st.columns(3)
            l1.metric("Labeled Records", f"{pred_summary['labeled_count']:,}")
            l2.metric("Precision", f"{pred_summary['precision']:.4f}")
            l3.metric("Recall", f"{pred_summary['recall']:.4f}")

        st.markdown("#### Latest Logged Predictions")
        st.dataframe(preds_df.head(20), use_container_width=True, hide_index=True)