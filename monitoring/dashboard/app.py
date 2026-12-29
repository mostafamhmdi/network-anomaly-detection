"""Streamlit MLOps monitoring & lifecycle dashboard for Network Anomaly Detection."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monitoring.drift import ConceptDriftMonitor, run_drift_check
from retraining.pipeline import RetrainingTrigger

st.set_page_config(
    page_title="Network Anomaly Detection — MLOps Console",
    layout="wide",
)

DEFAULT_DB = os.getenv("MONITORING_DB_PATH", "monitoring/metrics.db")
DEFAULT_API_URL = os.getenv("INFERENCE_API_URL", "http://127.0.0.1:8000")

BUCKET_PATTERN = re.compile(
    r'^prediction_latency_seconds_bucket\{[^}]*le="([^"]+)"[^}]*\}\s+([0-9.eE+-]+)',
    re.M,
)


def _table_exists(db_path: str, table_name: str) -> bool:
    if not Path(db_path).exists():
        return False
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
    return row is not None


def _load_table(db_path: str, query: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(db_path) as conn:
            return pd.read_sql_query(query, conn, params=params)
    except Exception:
        return pd.DataFrame()


def _scalar_query(db_path: str, query: str, default: int = 0) -> int:
    if not Path(db_path).exists():
        return default
    try:
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(query).fetchone()
        return int(row[0]) if row and row[0] is not None else default
    except Exception:
        return default


@st.cache_data(ttl=300, show_spinner=False)
def _load_feature_datasets() -> tuple[pd.DataFrame | None, pd.DataFrame | None, list[str]]:
    meta_path = Path("features/feature_metadata.json")
    train_path = Path("features/train.parquet")
    test_path = Path("features/test.parquet")
    if not (meta_path.exists() and train_path.exists() and test_path.exists()):
        return None, None, []
    cols = json.loads(meta_path.read_text(encoding="utf-8")).get("feature_cols", [])
    return pd.read_parquet(train_path), pd.read_parquet(test_path), list(cols)


def _histogram_quantile_ms(buckets: dict[float, float], quantile: float) -> float | None:
    """Prometheus-compatible linear interpolation on cumulative histogram buckets."""
    if not buckets or float("inf") not in buckets:
        return None
    total = buckets[float("inf")]
    if total <= 0:
        return None

    sorted_items = sorted(buckets.items(), key=lambda kv: kv[0])
    target = quantile * total
    prev_le = 0.0
    prev_count = 0.0

    for le, count in sorted_items:
        if count >= target:
            if np.isinf(le):
                return round(prev_le * 1000.0, 2) if prev_le > 0 else None
            bucket_count = count - prev_count
            if bucket_count <= 0:
                return round(le * 1000.0, 2)
            ratio = (target - prev_count) / bucket_count
            val_sec = prev_le + (le - prev_le) * ratio
            return round(val_sec * 1000.0, 2)
        if not np.isinf(le):
            prev_le = le
        prev_count = count
    return None


def _fetch_api_operational_metrics(api_url: str) -> dict[str, Any]:
    """Read live health, active model metadata, and Prometheus latency percentiles from FastAPI."""
    info: dict[str, Any] = {
        "online": False,
        "model_loaded": False,
        "model_version": None,
        "run_id": None,
        "n_features": None,
        "total_requests": 0,
        "avg_latency_ms": None,
        "p95_latency_ms": None,
        "p99_latency_ms": None,
    }
    try:
        health = requests.get(f"{api_url}/health", timeout=1.5).json()
        info["online"] = health.get("status") == "ok"
        info["model_loaded"] = bool(health.get("model_loaded", False))

        info_resp = requests.get(f"{api_url}/model/info", timeout=1.5)
        if info_resp.status_code == 200:
            m_info = info_resp.json()
            info["model_version"] = m_info.get("model_version")
            info["run_id"] = m_info.get("run_id")
            info["n_features"] = m_info.get("n_features")

        metrics_text = requests.get(f"{api_url}/metrics", timeout=1.5).text
        req_matches = re.findall(
            r"^prediction_requests_total\{[^}]+\}\s+([0-9.eE+-]+)",
            metrics_text,
            re.M,
        )
        info["total_requests"] = int(sum(float(v) for v in req_matches))

        lat_sum = sum(
            float(v)
            for v in re.findall(
                r"^prediction_latency_seconds_sum\{[^}]+\}\s+([0-9.eE+-]+)",
                metrics_text,
                re.M,
            )
        )
        lat_cnt = sum(
            float(v)
            for v in re.findall(
                r"^prediction_latency_seconds_count\{[^}]+\}\s+([0-9.eE+-]+)",
                metrics_text,
                re.M,
            )
        )
        if lat_cnt > 0:
            info["avg_latency_ms"] = round((lat_sum / lat_cnt) * 1000.0, 2)

        buckets: dict[float, float] = {}
        for le_str, val_str in BUCKET_PATTERN.findall(metrics_text):
            le = float("inf") if le_str == "+Inf" else float(le_str)
            buckets[le] = buckets.get(le, 0.0) + float(val_str)

        info["p95_latency_ms"] = _histogram_quantile_ms(buckets, 0.95)
        info["p99_latency_ms"] = _histogram_quantile_ms(buckets, 0.99)
    except Exception:
        pass
    return info


def _compute_prediction_stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"count": 0, "anomaly_rate": 0.0, "mean_entropy": 0.0}
    scores = df["anomaly_score"].astype(float).to_numpy()
    clipped = np.clip(scores, 1e-7, 1.0 - 1e-7)
    entropy = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
    return {
        "count": int(len(df)),
        "anomaly_rate": float(df["is_anomaly"].astype(int).mean()),
        "mean_entropy": float(np.mean(entropy)),
    }


def _classify_alert(metric_name: str) -> str:
    if metric_name.startswith("psi_") or metric_name == "max_psi":
        return "Data Drift (PSI)"
    if metric_name.startswith("ks_"):
        return "Data Drift (KS)"
    return "Concept Drift"


def _compute_threshold_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> dict[str, Any]:
    y_pred = (y_score >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pred_rate": float(y_pred.mean()),
    }


# --- Sidebar Controls ---
st.sidebar.header("Configuration")
db_path = st.sidebar.text_input("SQLite Metrics DB", value=DEFAULT_DB)
api_url = st.sidebar.text_input("FastAPI Service URL", value=DEFAULT_API_URL)
psi_threshold = st.sidebar.slider("PSI Alert Threshold", 0.05, 0.50, 0.20, 0.05)

available_versions_df = _load_table(
    db_path,
    "SELECT DISTINCT model_version FROM predictions ORDER BY model_version DESC",
)
version_options = ["All"] + (
    available_versions_df["model_version"].astype(str).tolist()
    if not available_versions_df.empty
    else []
)
selected_version = st.sidebar.selectbox("Filter Predictions by Model Version", options=version_options)

if st.sidebar.button("Refresh Dashboard", use_container_width=True):
    st.rerun()

st.sidebar.divider()
if st.sidebar.button("Run Drift Check Now (train vs test)", use_container_width=True):
    ref_df, cur_df, cols = _load_feature_datasets()
    if ref_df is not None and cur_df is not None and cols:
        report = run_drift_check(cur_df, ref_df, cols, db_path=db_path, psi_threshold=psi_threshold)
        st.sidebar.success(
            f"Done! max_psi={report['max_psi']:.4f} | drifted={len(report['drifted_features'])}"
        )
        st.rerun()
    else:
        st.sidebar.error("Feature parquet files not found in features/.")

# --- Header ---
st.title("Network Anomaly Detection — MLOps Console")

if not Path(db_path).exists():
    st.warning(
        f"Database `{db_path}` not found yet. Run `python -m inference.batch` and `python -m monitoring.drift` first."
    )
    st.stop()

ConceptDriftMonitor(db_path=db_path)
api_status = _fetch_api_operational_metrics(api_url)

# Load tables
total_alerts_history = _scalar_query(db_path, "SELECT COUNT(*) FROM alerts")
alerts_df = _load_table(
    db_path,
    "SELECT id, timestamp, metric_name, value, threshold, message FROM alerts ORDER BY id DESC LIMIT 500",
)
if not alerts_df.empty:
    alerts_df["category"] = alerts_df["metric_name"].apply(_classify_alert)
    active_alerts_df = (
        alerts_df.sort_values("id", ascending=False)
        .drop_duplicates(subset=["metric_name"], keep="first")
        .reset_index(drop=True)
    )
else:
    active_alerts_df = pd.DataFrame()

latest_drift_df = _load_table(
    db_path,
    """
    SELECT metric_name, value, threshold, is_alert, timestamp
    FROM drift_metrics
    WHERE id IN (SELECT MAX(id) FROM drift_metrics GROUP BY metric_name)
    ORDER BY value DESC
    """,
)
drift_history_df = _load_table(
    db_path,
    """
    SELECT id, timestamp, metric_name, value
    FROM drift_metrics
    WHERE metric_name = 'max_psi' OR metric_name LIKE 'psi_%'
    ORDER BY id ASC
    """,
)

if selected_version == "All":
    preds_df = _load_table(
        db_path,
        "SELECT id, timestamp, model_version, anomaly_score, is_anomaly, true_label FROM predictions ORDER BY id DESC LIMIT 20000",
    )
    total_preds_count = _scalar_query(db_path, "SELECT COUNT(*) FROM predictions")
else:
    preds_df = _load_table(
        db_path,
        "SELECT id, timestamp, model_version, anomaly_score, is_anomaly, true_label FROM predictions WHERE model_version = ? ORDER BY id DESC LIMIT 20000",
        params=(selected_version,),
    )
    total_preds_count = len(preds_df)

pred_stats = _compute_prediction_stats(preds_df)

# --- Top KPI Row ---
c1, c2, c3, c4, c5, c6 = st.columns(6)

active_ver_str = f"v{api_status['model_version']}" if api_status["model_version"] else "No Model"
run_short = f" ({str(api_status['run_id'])[:7]})" if api_status["run_id"] else ""
c1.metric(
    "API & Active Model",
    "Online" if api_status["online"] else "Offline",
    f"{active_ver_str}{run_short}" if api_status["model_loaded"] else "Model not loaded",
)

if api_status["p99_latency_ms"] is not None:
    lat_primary = f"p99: {api_status['p99_latency_ms']} ms"
    lat_sub = f"p95: {api_status['p95_latency_ms']} ms | avg: {api_status['avg_latency_ms']} ms ({api_status['total_requests']} reqs)"
elif api_status["avg_latency_ms"] is not None:
    lat_primary = f"{api_status['avg_latency_ms']} ms"
    lat_sub = f"{api_status['total_requests']} live reqs"
else:
    lat_primary = "N/A"
    lat_sub = f"{api_status['total_requests']} live reqs"
c2.metric("API Latency (SLA <50ms)", lat_primary, lat_sub)

c3.metric(
    "Logged Predictions",
    f"{total_preds_count:,}",
    f"version: {selected_version}",
)
c4.metric("Anomaly Rate (@0.50)", f"{pred_stats['anomaly_rate'] * 100:.2f}%")
c5.metric(
    "Prediction Entropy",
    f"{pred_stats['mean_entropy']:.4f}",
    "High uncertainty" if pred_stats["mean_entropy"] > 0.65 else "Normal",
    delta_color="inverse" if pred_stats["mean_entropy"] > 0.65 else "normal",
)
c6.metric(
    "Active Alert Metrics",
    f"{len(active_alerts_df)}",
    f"{total_alerts_history} total events",
    delta_color="off",
)

st.divider()

tab_alerts, tab_drift, tab_preds, tab_retrain, tab_playground = st.tabs(
    [
        "Alerts",
        "Data Drift (PSI & KS)",
        "Predictions & Threshold Simulator",
        "Retraining & Lifecycle",
        "Live Inference Playground",
    ]
)

# =============================================================================
# Tab 1: Alerts
# =============================================================================
with tab_alerts:
    st.subheader("Threshold Alerts")
    if alerts_df.empty:
        st.success("No alerts triggered. All monitored metrics are within thresholds.")
    else:
        col_f1, col_f2 = st.columns([1.2, 2.0])
        with col_f1:
            view_mode = st.radio(
                "View Mode",
                ["Active (Latest per Metric)", "Full History"],
                horizontal=True,
            )
        with col_f2:
            categories = sorted(alerts_df["category"].unique().tolist())
            selected_cats = st.multiselect(
                "Filter by Alert Category",
                options=categories,
                default=categories,
            )

        base_alerts = active_alerts_df if view_mode.startswith("Active") else alerts_df
        filtered_alerts = base_alerts[base_alerts["category"].isin(selected_cats)].copy()

        m1, m2, m3 = st.columns(3)
        m1.metric("Unique Alerted Metrics", len(active_alerts_df))
        m2.metric("Total Historical Events", total_alerts_history)
        m3.metric("Showing Rows", len(filtered_alerts))

        st.dataframe(
            filtered_alerts[["timestamp", "category", "metric_name", "value", "threshold", "message"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "timestamp": st.column_config.TextColumn("Timestamp"),
                "category": st.column_config.TextColumn("Category"),
                "metric_name": st.column_config.TextColumn("Metric"),
                "value": st.column_config.NumberColumn("Observed", format="%.4f"),
                "threshold": st.column_config.NumberColumn("Threshold", format="%.4f"),
                "message": st.column_config.TextColumn("Details", width="large"),
            },
        )

# =============================================================================
# Tab 2: Data Drift (PSI, KS, Train vs. Current Overlay & History)
# =============================================================================
with tab_drift:
    st.subheader("Feature Distribution Drift vs. Training Baseline")
    if latest_drift_df.empty:
        st.info("No drift metrics logged yet. Click 'Run Drift Check Now' in the sidebar.")
    else:
        psi_df = latest_drift_df[latest_drift_df["metric_name"].str.startswith("psi_")].copy()
        psi_df["feature"] = psi_df["metric_name"].str.removeprefix("psi_")
        ks_df = latest_drift_df[latest_drift_df["metric_name"].str.startswith("ks_")].copy()
        ks_df["feature"] = ks_df["metric_name"].str.removeprefix("ks_")

        merged = (
            psi_df[["feature", "value"]]
            .rename(columns={"value": "psi"})
            .merge(
                ks_df[["feature", "value"]].rename(columns={"value": "ks_stat"}),
                on="feature",
                how="outer",
            )
            .sort_values("psi", ascending=False)
            .reset_index(drop=True)
        )
        merged["status"] = np.where(
            merged["psi"] >= psi_threshold,
            "ALERT",
            np.where(merged["psi"] >= psi_threshold / 2.0, "WARNING", "OK"),
        )

        col_ctrl, col_dl = st.columns([3, 1])
        with col_ctrl:
            hide_high_card = st.checkbox(
                "Hide unseen-entity frequency features (`src_ip_freq`, `dst_ip_freq`) for clearer scale",
                value=False,
            )
        with col_dl:
            st.download_button(
                "Download Drift CSV",
                data=merged.to_csv(index=False).encode("utf-8"),
                file_name="drift_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

        plot_df = (
            merged[~merged["feature"].isin(["src_ip_freq", "dst_ip_freq"])]
            if hide_high_card
            else merged
        )
        top_plot = plot_df.head(15).sort_values("psi", ascending=True)

        col_psi_bar, col_psi_hist = st.columns([1.4, 1.0])
        with col_psi_bar:
            fig, ax = plt.subplots(figsize=(7.5, 4.4))
            colors = [
                "#d9534f" if v >= psi_threshold else ("#f0ad4e" if v >= psi_threshold / 2.0 else "#2e86ab")
                for v in top_plot["psi"]
            ]
            ax.barh(top_plot["feature"], top_plot["psi"], color=colors)
            ax.axvline(
                psi_threshold,
                color="#b22222",
                linestyle="--",
                linewidth=1.5,
                label=f"Alert Threshold ({psi_threshold:.2f})",
            )
            ax.set_xlabel("Population Stability Index (PSI)")
            ax.set_title("Top 15 Features by PSI")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_psi_hist:
            st.markdown("##### Max PSI History Across Runs")
            if not drift_history_df.empty:
                max_psi_rows = drift_history_df[drift_history_df["metric_name"] == "max_psi"].copy()
                if max_psi_rows.empty:
                    tmp = drift_history_df[drift_history_df["metric_name"].str.startswith("psi_")].copy()
                    tmp["run_ts"] = tmp["timestamp"].str.slice(0, 19)
                    hist_series = tmp.groupby("run_ts", as_index=False)["value"].max()
                else:
                    max_psi_rows["run_ts"] = max_psi_rows["timestamp"].str.slice(0, 19)
                    hist_series = max_psi_rows[["run_ts", "value"]]

                fig, ax = plt.subplots(figsize=(5.5, 4.0))
                ax.plot(range(len(hist_series)), hist_series["value"], marker="o", color="#1b4965", linewidth=1.8)
                ax.axhline(psi_threshold, color="#b22222", linestyle="--", linewidth=1.2, label="Threshold")
                ax.set_xlabel("Drift Check Run #")
                ax.set_ylabel("Max PSI")
                ax.set_title("Max PSI Trend")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Not enough drift check history yet.")

        # Feature Distribution Overlay (Train vs Current)
        st.divider()
        st.markdown("#### Feature Distribution Overlay (Train vs. Current)")
        ref_df, cur_df, feature_cols = _load_feature_datasets()
        if ref_df is not None and cur_df is not None and feature_cols:
            ordered_features = [f for f in merged["feature"].tolist() if f in ref_df.columns]
            selected_feat = st.selectbox(
                "Select a feature to inspect Train vs. Test distribution",
                options=ordered_features or feature_cols,
            )
            ov_c1, ov_c2, _ = st.columns([1, 1, 2])
            clip_outliers = ov_c1.checkbox("Clip at 99th percentile", value=True)
            log_y = ov_c2.checkbox("Log Y-axis", value=False)

            ref_vals = ref_df[selected_feat].dropna().astype(float)
            cur_vals = cur_df[selected_feat].dropna().astype(float)
            feat_row = merged[merged["feature"] == selected_feat].iloc[0]

            fig, ax = plt.subplots(figsize=(9, 3.6))
            unique_combined = np.unique(np.concatenate([ref_vals.to_numpy(), cur_vals.to_numpy()]))

            if len(unique_combined) <= 12:
                cats = sorted(unique_combined.tolist())
                ref_freq = ref_vals.value_counts(normalize=True).reindex(cats, fill_value=0.0)
                cur_freq = cur_vals.value_counts(normalize=True).reindex(cats, fill_value=0.0)
                x = np.arange(len(cats))
                w = 0.38
                ax.bar(x - w / 2, ref_freq.values, width=w, label="Train (Reference)", color="#2e86ab", alpha=0.85)
                ax.bar(x + w / 2, cur_freq.values, width=w, label="Current (Test)", color="#e76f51", alpha=0.85)
                ax.set_xticks(x)
                ax.set_xticklabels([f"{v:g}" for v in cats])
                ax.set_ylabel("Proportion")
            else:
                r_plot, c_plot = ref_vals.to_numpy(), cur_vals.to_numpy()
                if clip_outliers:
                    hi = float(np.percentile(np.concatenate([r_plot, c_plot]), 99))
                    lo = float(np.percentile(np.concatenate([r_plot, c_plot]), 1))
                    r_plot = np.clip(r_plot, lo, hi)
                    c_plot = np.clip(c_plot, lo, hi)
                bins = np.linspace(
                    float(min(r_plot.min(), c_plot.min())),
                    float(max(r_plot.max(), c_plot.max())) + 1e-9,
                    30,
                )
                ax.hist(r_plot, bins=bins, density=True, alpha=0.55, color="#2e86ab", label="Train (Reference)")
                ax.hist(c_plot, bins=bins, density=True, alpha=0.55, color="#e76f51", label="Current (Test)")
                ax.set_ylabel("Density")

            if log_y:
                ax.set_yscale("log")
            ax.set_xlabel(selected_feat)
            ax.set_title(
                f"{selected_feat} — PSI={feat_row['psi']:.4f} | KS={feat_row['ks_stat']:.4f} | Status={feat_row['status']}"
            )
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Parquet files (`features/train.parquet`, `features/test.parquet`) are required for overlays.")

        st.markdown("#### Full Feature Drift Table")
        st.dataframe(
            merged,
            use_container_width=True,
            hide_index=True,
            column_config={
                "feature": st.column_config.TextColumn("Feature"),
                "psi": st.column_config.ProgressColumn(
                    "PSI",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
                "ks_stat": st.column_config.ProgressColumn(
                    "KS Statistic",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
                "status": st.column_config.TextColumn("Status"),
            },
        )

# =============================================================================
# Tab 3: Predictions & Interactive Threshold What-If Simulator
# =============================================================================
with tab_preds:
    st.subheader("Prediction Distribution & Interactive Threshold Simulator")
    if preds_df.empty:
        st.info("No predictions logged yet. Run `python -m inference.batch` or test in Live Inference Playground.")
    else:
        sim_threshold = st.slider(
            "Decision Threshold (What-If Simulator)",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.01,
            help="Simulate how tuning the probability threshold impacts Anomaly Rate, Precision, Recall, and F1.",
        )

        sim_anomaly_rate = float((preds_df["anomaly_score"] >= sim_threshold).mean())
        labeled_df = preds_df.dropna(subset=["true_label"]).copy()

        # Charts row
        col_left, col_right = st.columns(2)
        with col_left:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.hist(preds_df["anomaly_score"], bins=30, color="#2e86ab", edgecolor="white", alpha=0.85)
            ax.axvline(
                sim_threshold,
                color="#d9534f",
                linestyle="--",
                linewidth=1.8,
                label=f"Simulated Threshold ({sim_threshold:.2f})",
            )
            ax.set_xlabel("Anomaly Score")
            ax.set_ylabel("Count")
            ax.set_title(f"Anomaly Score Distribution (Flagged: {sim_anomaly_rate * 100:.2f}%)")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_right:
            ordered = preds_df.sort_values("id").reset_index(drop=True)
            ordered["rolling_score"] = ordered["anomaly_score"].rolling(window=50, min_periods=1).mean()
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.plot(ordered.index, ordered["rolling_score"], color="#1b4965", linewidth=1.6)
            ax.axhline(sim_threshold, color="#d9534f", linestyle=":", linewidth=1.3, label="Threshold")
            ax.set_xlabel("Prediction Sequence")
            ax.set_ylabel("Rolling Mean Score (w=50)")
            ax.set_title("Score Trend Over Time")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # What-if evaluation on labeled subset
        if not labeled_df.empty and labeled_df["true_label"].nunique() >= 2:
            y_true = labeled_df["true_label"].astype(int).to_numpy()
            y_score = labeled_df["anomaly_score"].astype(float).to_numpy()

            tm = _compute_threshold_metrics(y_true, y_score, sim_threshold)
            pr_auc = float(average_precision_score(y_true, y_score))

            grid = np.linspace(0.05, 0.95, 91)
            curve_rows = [_compute_threshold_metrics(y_true, y_score, float(t)) for t in grid]
            best_f1_idx = int(np.argmax([r["f1"] for r in curve_rows]))
            best_f1_thresh = float(grid[best_f1_idx])
            best_f1_val = float(curve_rows[best_f1_idx]["f1"])
            target_5pct_thresh = float(np.quantile(preds_df["anomaly_score"], 0.95))

            st.markdown("#### What-If Performance on Labeled Records")
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Simulated Alert Rate", f"{sim_anomaly_rate * 100:.2f}%")
            k2.metric("Precision", f"{tm['precision']:.4f}")
            k3.metric("Recall", f"{tm['recall']:.4f}")
            k4.metric("F1 Score", f"{tm['f1']:.4f}")
            k5.metric("PR-AUC (Threshold-free)", f"{pr_auc:.4f}")
            k6.metric("Labeled Records", f"{len(labeled_df):,}")

            st.info(
                f"Suggested thresholds — **Best F1:** `{best_f1_thresh:.2f}` (F1={best_f1_val:.4f}) | "
                f"**~5% Alert Volume Budget:** `{target_5pct_thresh:.2f}`"
            )

            cm_col, curve_col = st.columns([1.0, 1.5])
            with cm_col:
                st.markdown("##### Confusion Matrix")
                cm_df = pd.DataFrame(
                    [[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]],
                    index=["Actual Benign (0)", "Actual Malicious (1)"],
                    columns=["Pred Benign (0)", "Pred Malicious (1)"],
                )
                st.dataframe(cm_df, use_container_width=True)

            with curve_col:
                fig, ax = plt.subplots(figsize=(6.5, 3.0))
                ax.plot(grid, [r["precision"] for r in curve_rows], label="Precision", color="#2e86ab")
                ax.plot(grid, [r["recall"] for r in curve_rows], label="Recall", color="#e76f51")
                ax.plot(grid, [r["f1"] for r in curve_rows], label="F1", color="#2a9d8f", linewidth=2.0)
                ax.axvline(sim_threshold, color="#333333", linestyle="--", linewidth=1.2)
                ax.set_xlabel("Threshold")
                ax.set_ylabel("Score")
                ax.set_title("Precision / Recall / F1 vs. Threshold")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        st.markdown("#### Latest Logged Predictions")
        st.dataframe(
            preds_df.head(50),
            use_container_width=True,
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", format="%d"),
                "timestamp": st.column_config.TextColumn("Timestamp"),
                "model_version": st.column_config.TextColumn("Version"),
                "anomaly_score": st.column_config.ProgressColumn(
                    "Anomaly Score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
                "is_anomaly": st.column_config.CheckboxColumn("Flagged (@0.5)"),
                "true_label": st.column_config.NumberColumn("True Label", format="%d"),
            },
        )

# =============================================================================
# Tab 4: Retraining & Lifecycle (Phase 6 Integration)
# =============================================================================
with tab_retrain:
    st.subheader("Automated Retraining Triggers & Champion vs. Challenger History")

    eval_version = str(api_status["model_version"] or "1")
    trigger_eval = RetrainingTrigger(
        db_path=db_path,
        psi_threshold=psi_threshold,
    ).should_retrain(model_version=eval_version)

    checks = trigger_eval.get("checks", {})
    dd = checks.get("data_drift", {})
    cd = checks.get("concept_drift", {})
    sc = checks.get("schedule", {})

    if trigger_eval["should_retrain"]:
        st.warning(
            f"Retraining recommended for **v{eval_version}** — Active reasons: `{', '.join(trigger_eval['reasons'])}`"
        )
    else:
        st.success(f"No retraining trigger active for **v{eval_version}**.")

    t1, t2, t3 = st.columns(3)
    t1.metric(
        "1. Data Drift Trigger",
        "TRIGGERED" if dd.get("triggered") else "OK",
        f"max_psi={dd.get('max_psi', 0.0):.4f} (thr={dd.get('threshold', psi_threshold):.2f})",
        delta_color="inverse" if dd.get("triggered") else "normal",
    )
    t2.metric(
        "2. Concept Drift Trigger",
        "TRIGGERED" if cd.get("triggered") else "OK",
        f"drop={cd.get('relative_drop', 0.0) * 100:.1f}% (n={cd.get('labeled_count', 0)})",
        delta_color="inverse" if cd.get("triggered") else "normal",
    )
    days_val = sc.get("days_since_last")
    t3.metric(
        "3. Weekly Schedule Trigger",
        "TRIGGERED" if sc.get("triggered") else "OK",
        "Never retrained" if days_val is None else f"{days_val:.2f} days since last run",
        delta_color="inverse" if sc.get("triggered") else "normal",
    )

    st.divider()
    st.markdown("#### Manual Retraining Trigger (via FastAPI `POST /retrain`)")
    rc1, rc2, rc3 = st.columns([2, 1.2, 1.3])
    retrain_reason = rc1.text_input("Trigger Reason Label", value="dashboard_manual")
    force_retrain = rc2.checkbox("Force (bypass trigger check)", value=True)
    run_retrain_btn = rc3.button(
        "Trigger Retraining Now",
        type="primary",
        use_container_width=True,
        disabled=not api_status["online"],
    )
    if not api_status["online"]:
        st.caption("Start the FastAPI service to trigger retraining directly from the dashboard.")

    if run_retrain_btn:
        with st.spinner("Running Champion vs. Challenger retraining pipeline..."):
            try:
                resp = requests.post(
                    f"{api_url}/retrain",
                    json={"trigger_reason": retrain_reason, "force": force_retrain},
                    timeout=180,
                )
                if resp.status_code == 200:
                    st.session_state["last_retrain_result"] = resp.json()
                    st.rerun()
                else:
                    st.error(f"API error {resp.status_code}: {resp.text}")
            except Exception as exc:
                st.error(f"Failed to contact `{api_url}/retrain`: {exc}")

    if "last_retrain_result" in st.session_state:
        res = st.session_state["last_retrain_result"]
        st.success(
            f"Last API Retrain — status: `{res.get('status')}` | "
            f"idempotent_hit: `{res.get('idempotent_hit')}` | "
            f"candidate: `{res.get('best_candidate')}` | "
            f"staging_version: `{res.get('candidate_version')}`"
        )

    st.divider()
    st.markdown("#### Retraining Runs History (`retraining_runs`)")
    if _table_exists(db_path, "retraining_runs"):
        retrain_df = _load_table(
            db_path,
            """
            SELECT id, timestamp, trigger_reason, baseline_version, candidate_version,
                   prod_pr_auc, candidate_pr_auc, promoted_to_staging, status
            FROM retraining_runs
            ORDER BY id DESC
            LIMIT 50
            """,
        )
        if retrain_df.empty:
            st.info("No retraining runs recorded yet.")
        else:
            retrain_df["promoted_to_staging"] = retrain_df["promoted_to_staging"].astype(bool)
            retrain_df["gain_pct"] = np.where(
                retrain_df["prod_pr_auc"] > 0,
                ((retrain_df["candidate_pr_auc"] - retrain_df["prod_pr_auc"]) / retrain_df["prod_pr_auc"]) * 100.0,
                0.0,
            )

            hist_ordered = retrain_df.sort_values("id")
            fig, ax = plt.subplots(figsize=(8.5, 3.2))
            x = np.arange(len(hist_ordered))
            w = 0.35
            ax.bar(x - w / 2, hist_ordered["prod_pr_auc"], width=w, label="Champion (@production)", color="#2e86ab")
            ax.bar(x + w / 2, hist_ordered["candidate_pr_auc"], width=w, label="Challenger (Retrained)", color="#2a9d8f")
            ax.set_xticks(x)
            ax.set_xticklabels([f"Run #{i}" for i in hist_ordered["id"]])
            ax.set_ylabel("Validation PR-AUC")
            ax.set_title("Champion vs. Challenger PR-AUC Across Retraining Runs")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.dataframe(
                retrain_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "prod_pr_auc": st.column_config.NumberColumn("Champion PR-AUC", format="%.5f"),
                    "candidate_pr_auc": st.column_config.NumberColumn("Challenger PR-AUC", format="%.5f"),
                    "gain_pct": st.column_config.NumberColumn("Gain (%)", format="%+.2f%%"),
                    "promoted_to_staging": st.column_config.CheckboxColumn("Promoted @staging"),
                },
            )
    else:
        st.info("`retraining_runs` table will be created after the first retraining run.")

# =============================================================================
# Tab 5: Live Inference Playground
# =============================================================================
with tab_playground:
    st.subheader("Live Inference Playground (`POST /predict`)")
    if not api_status["online"]:
        st.error(f"FastAPI service at `{api_url}` is offline. Start uvicorn to test live predictions.")

    # Presets initialize session_state before widgets
    defaults = {
        "pg_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pg_src_ip": "192.168.1.42",
        "pg_dst_ip": "8.8.8.8",
        "pg_port": 443,
        "pg_bytes": 1850,
        "pg_protocol": "HTTPS",
        "pg_status": "SUCCESS",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    p_col1, p_col2, _ = st.columns([1.2, 1.4, 2.4])
    if p_col1.button("Preset: Normal HTTPS", use_container_width=True):
        st.session_state.update(
            {
                "pg_timestamp": "2024-12-28 14:20:00",
                "pg_src_ip": "192.168.1.42",
                "pg_dst_ip": "8.8.8.8",
                "pg_port": 443,
                "pg_bytes": 1850,
                "pg_protocol": "HTTPS",
                "pg_status": "SUCCESS",
            }
        )
        st.rerun()

    if p_col2.button("Preset: Suspicious Port Scan", use_container_width=True):
        st.session_state.update(
            {
                "pg_timestamp": "2024-12-28 02:30:00",
                "pg_src_ip": "10.0.0.99",
                "pg_dst_ip": "185.220.101.4",
                "pg_port": 4444,
                "pg_bytes": 9500000,
                "pg_protocol": "HTTP",
                "pg_status": "TIMEOUT",
            }
        )
        st.rerun()

    with st.form("live_predict_form"):
        f1, f2, f3 = st.columns(3)
        ts_in = f1.text_input("Timestamp (UTC)", key="pg_timestamp")
        src_ip_in = f2.text_input("Source IP", key="pg_src_ip")
        dst_ip_in = f3.text_input("Destination IP", key="pg_dst_ip")

        f4, f5, f6, f7 = st.columns(4)
        port_in = f4.number_input("Port", min_value=1, max_value=65535, step=1, key="pg_port")
        bytes_in = f5.number_input("Bytes", min_value=0, step=100, key="pg_bytes")
        proto_in = f6.selectbox("Protocol", ["HTTPS", "HTTP", "TCP", "UDP", "SSH", "DNS", "ICMP"], key="pg_protocol")
        status_in = f7.selectbox("Status", ["SUCCESS", "TIMEOUT", "RESET", "REFUSED", "FAILED"], key="pg_status")

        submitted = st.form_submit_button("Send to /predict", type="primary", disabled=not api_status["online"])

    if submitted:
        payload = {
            "timestamp": ts_in,
            "src_ip": src_ip_in,
            "dst_ip": dst_ip_in,
            "port": int(port_in),
            "bytes": int(bytes_in),
            "protocol": proto_in,
            "status": status_in,
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(f"{api_url}/predict", json=payload, timeout=5.0)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 200:
                body = resp.json()
                st.session_state["last_live_pred"] = {
                    "response": body,
                    "payload": payload,
                    "client_latency_ms": elapsed_ms,
                }
                # اجازه ثبت رکورد BackgroundTasks در SQLite قبل از رفرش KPIها
                time.sleep(0.1)
                st.rerun()
            else:
                st.error(f"Validation/API Error ({resp.status_code}): {resp.text}")
        except Exception as exc:
            st.error(f"Request failed: {exc}")

    if "last_live_pred" in st.session_state:
        lp = st.session_state["last_live_pred"]
        res_body = lp["response"]
        score = float(res_body["anomaly_score"])
        is_anom = bool(res_body["is_anomaly"])

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Anomaly Score", f"{score:.4f}")
        r2.metric("Decision (@0.50)", "ANOMALY" if is_anom else "BENIGN")
        r3.metric("Model Version", f"v{res_body['model_version']}")
        r4.metric("Round-Trip Latency", f"{lp['client_latency_ms']} ms")

        with st.expander("Last Request & Response Payload"):
            st.json({"request": lp["payload"], "response": res_body})