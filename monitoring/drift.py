"""Drift detection and monitoring utilities (PSI, KS-test, concept drift)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3

logger = logging.getLogger(__name__)


class DriftDetector:
    """مقایسه توزیع ویژگی‌های داده فعلی با داده مرجع آموزش (PSI و KS-Test)."""

    def __init__(self, reference_data: pd.DataFrame, feature_cols: list[str]):
        self.reference_data = reference_data.copy()
        self.feature_cols = [c for c in feature_cols if c in reference_data.columns]

    @staticmethod
    def _feature_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
        if len(ref) == 0 or len(cur) == 0:
            return 0.0

        unique_ref = np.unique(ref)
        # ۱) ویژگی کاملاً ثابت در داده مرجع
        if len(unique_ref) == 1:
            return 0.0 if np.all(cur == unique_ref[0]) else 1.0

        # ۲) ویژگی گسسته / دودویی (مثل is_night، day_of_week، protocol_encoded)
        if len(unique_ref) <= bins:
            all_vals = np.union1d(unique_ref, np.unique(cur))
            ref_pct = np.array([(ref == v).mean() for v in all_vals], dtype=float)
            cur_pct = np.array([(cur == v).mean() for v in all_vals], dtype=float)
        else:
            # ۳) ویژگی پیوسته: ساخت سطل‌های چارکی (Quantile) فقط از روی داده مرجع
            quantiles = np.linspace(0.0, 1.0, bins + 1)
            edges = np.unique(np.quantile(ref, quantiles))
            if len(edges) <= 2:
                mid = (edges[0] + edges[-1]) / 2.0
                edges = np.array([-np.inf, mid, np.inf])
            else:
                edges[0] = -np.inf
                edges[-1] = np.inf

            ref_counts, _ = np.histogram(ref, bins=edges)
            cur_counts, _ = np.histogram(cur, bins=edges)
            ref_pct = ref_counts / len(ref)
            cur_pct = cur_counts / len(cur)

        ref_pct = np.clip(ref_pct, eps, None)
        cur_pct = np.clip(cur_pct, eps, None)
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return round(max(psi, 0.0), 6)

    def calculate_psi(self, current_data: pd.DataFrame, bins: int = 10) -> dict[str, float]:
        """محاسبه PSI برای هر ویژگی (PSI >= 0.2 یعنی Drift جدی)."""
        psi_scores: dict[str, float] = {}
        for col in self.feature_cols:
            if col not in current_data.columns:
                continue
            ref = pd.to_numeric(self.reference_data[col], errors="coerce").dropna().to_numpy(dtype=float)
            cur = pd.to_numeric(current_data[col], errors="coerce").dropna().to_numpy(dtype=float)
            psi_scores[col] = self._feature_psi(ref, cur, bins=bins)
        return psi_scores

    def calculate_ks_test(self, current_data: pd.DataFrame) -> dict[str, dict[str, float]]:
        """اجرای آزمون دو-نمونه‌ای کولموگروف-اسمیرنوف برای هر ویژگی."""
        ks_results: dict[str, dict[str, float]] = {}
        for col in self.feature_cols:
            if col not in current_data.columns:
                continue
            ref = pd.to_numeric(self.reference_data[col], errors="coerce").dropna().to_numpy(dtype=float)
            cur = pd.to_numeric(current_data[col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(ref) == 0 or len(cur) == 0:
                ks_results[col] = {"statistic": 0.0, "p_value": 1.0}
                continue
            stat, p_val = stats.ks_2samp(ref, cur)
            ks_results[col] = {
                "statistic": round(float(stat), 6),
                "p_value": round(float(p_val), 6),
            }
        return ks_results



class ConceptDriftMonitor:
    """ثبت پیش‌بینی‌ها، متریک‌های Drift و هشدارها در SQLite + محاسبه آنتروپی و آمار Concept Drift."""

    def __init__(self, db_path: str = "monitoring/metrics.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL,
                    true_label INTEGER
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS drift_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    threshold REAL NOT NULL,
                    is_alert INTEGER NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    threshold REAL NOT NULL,
                    message TEXT NOT NULL
                )
            """)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def log_prediction(
        self,
        model_version: str,
        anomaly_score: float,
        is_anomaly: int,
        true_label: int | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions (timestamp, model_version, anomaly_score, is_anomaly, true_label)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    self._now(),
                    str(model_version),
                    float(anomaly_score),
                    int(bool(is_anomaly)),
                    None if true_label is None else int(true_label),
                ),
            )
    def log_predictions_batch(
        self,
        model_version: str,
        scores: list[float] | np.ndarray,
        is_anomalies: list[int] | np.ndarray,
        true_labels: list[int | None] | None = None,
    ) -> None:
        ts = self._now()
        ver = str(model_version)
        labels = true_labels if true_labels is not None else [None] * len(scores)
        rows = [
            (ts, ver, float(s), int(bool(a)), None if y is None else int(y))
            for s, a, y in zip(scores, is_anomalies, labels)
        ]
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO predictions (timestamp, model_version, anomaly_score, is_anomaly, true_label)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )

    def log_drift_metric(self, metric_name: str, value: float, threshold: float) -> bool:
        val = float(value)
        thr = float(threshold)
        is_alert = int(val > thr)
        ts = self._now()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO drift_metrics (timestamp, metric_name, value, threshold, is_alert)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, metric_name, val, thr, is_alert),
            )
            if is_alert:
                msg = f"ALERT: {metric_name}={val:.4f} exceeded threshold {thr:.4f}"
                conn.execute(
                    """
                    INSERT INTO alerts (timestamp, metric_name, value, threshold, message)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (ts, metric_name, val, thr, msg),
                )
                logger.warning(msg)
        return bool(is_alert)

    def get_prediction_summary(self, limit: int = 5000) -> dict:
        """محاسبه نرخ ناهنجاری، میانگین امتیاز، آنتروپی پیش‌بینی و (در صورت وجود برچسب) Precision/Recall."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT anomaly_score, is_anomaly, true_label FROM predictions ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,),
            )
        if df.empty:
            return {"count": 0, "anomaly_rate": 0.0, "mean_score": 0.0, "mean_entropy": 0.0}

        p = np.clip(df["anomaly_score"].to_numpy(dtype=float), 1e-7, 1.0 - 1e-7)
        entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

        summary: dict = {
            "count": int(len(df)),
            "anomaly_rate": round(float(df["is_anomaly"].mean()), 4),
            "mean_score": round(float(p.mean()), 4),
            "mean_entropy": round(float(entropy.mean()), 4),
        }

        labeled = df.dropna(subset=["true_label"])
        if len(labeled) > 0:
            y_true = labeled["true_label"].astype(int).to_numpy()
            y_pred = labeled["is_anomaly"].astype(int).to_numpy()
            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            summary["labeled_count"] = int(len(labeled))
            summary["precision"] = round(tp / max(tp + fp, 1), 4)
            summary["recall"] = round(tp / max(tp + fn, 1), 4)
        return summary


def run_drift_check(
    current_data: pd.DataFrame,
    reference_data: pd.DataFrame,
    feature_cols: list[str],
    db_path: str = "monitoring/metrics.db",
    psi_threshold: float | None = None,
    ks_threshold: float | None = None,
) -> dict:
    """اجرای کامل بررسی Drift، ذخیره در SQLite و تولید گزارش هشدارها."""
    psi_thr = float(os.getenv("DRIFT_PSI_THRESHOLD", "0.2")) if psi_threshold is None else float(psi_threshold)
    ks_thr = float(os.getenv("DRIFT_KS_THRESHOLD", "0.1")) if ks_threshold is None else float(ks_threshold)

    detector = DriftDetector(reference_data=reference_data, feature_cols=feature_cols)
    monitor = ConceptDriftMonitor(db_path=db_path)

    psi_scores = detector.calculate_psi(current_data)
    ks_results = detector.calculate_ks_test(current_data)

    alerts: list[str] = []
    for col, psi_val in psi_scores.items():
        if monitor.log_drift_metric(f"psi_{col}", psi_val, threshold=psi_thr):
            alerts.append(col)

    for col, res in ks_results.items():
        monitor.log_drift_metric(f"ks_{col}", res["statistic"], threshold=ks_thr)

    max_psi = max(psi_scores.values(), default=0.0)
    monitor.log_drift_metric("max_psi", max_psi, threshold=psi_thr)

    # ثبت آنتروپی پیش‌بینی‌ها به عنوان شاخص Concept Drift (در صورت وجود لاگ پیش‌بینی)
    pred_summary = monitor.get_prediction_summary()
    if pred_summary["count"] > 0:
        entropy_thr = float(os.getenv("ENTROPY_ALERT_THRESHOLD", "0.65"))
        monitor.log_drift_metric("prediction_entropy", pred_summary["mean_entropy"], threshold=entropy_thr)

    return {
        "psi": psi_scores,
        "ks_test": ks_results,
        "psi_threshold": psi_thr,
        "ks_threshold": ks_thr,
        "max_psi": round(float(max_psi), 6),
        "drifted_features": alerts,
        "drift_detected": len(alerts) > 0,
        "prediction_summary": pred_summary,
    }


def _run_scheduled_job(reference_path: str, current_path: str, metadata_path: str, db_path: str) -> None:
    cols = json.loads(Path(metadata_path).read_text(encoding="utf-8"))["feature_cols"]
    ref_df = pd.read_parquet(reference_path)
    cur_df = pd.read_parquet(current_path)
    report = run_drift_check(cur_df, ref_df, cols, db_path=db_path)
    print(
        f"[Drift Check] max_psi={report['max_psi']:.4f} | "
        f"drifted_features={len(report['drifted_features'])} | "
        f"drift_detected={report['drift_detected']}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run data/concept drift check (one-shot or daily scheduler).")
    parser.add_argument("--reference", default="features/train.parquet")
    parser.add_argument("--current", default="features/test.parquet")
    parser.add_argument("--metadata", default="features/feature_metadata.json")
    parser.add_argument("--db", default="monitoring/metrics.db")
    parser.add_argument("--schedule", action="store_true", help="Run daily background scheduler via APScheduler")
    args = parser.parse_args()

    if args.schedule:
        from apscheduler.schedulers.blocking import BlockingScheduler

        scheduler = BlockingScheduler()
        scheduler.add_job(
            _run_scheduled_job,
            trigger="interval",
            hours=24,
            args=[args.reference, args.current, args.metadata, args.db],
            next_run_time=datetime.now(timezone.utc),
        )
        print("Daily drift-check scheduler started (runs immediately, then every 24h). Press Ctrl+C to stop.")
        scheduler.start()
    else:
        _run_scheduled_job(args.reference, args.current, args.metadata, args.db)
        
