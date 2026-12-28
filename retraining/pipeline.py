"""Automated retraining pipeline: triggers, champion-challenger evaluation, and idempotency."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import hashlib
import json
import argparse
import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient


from data.cleaning import clean_network_logs, compute_file_hash
from data.feature_engineering import build_feature_pipeline
from models.registry import (
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    load_production_model,
    promote_model,
    register_model,
)

from monitoring.drift import ConceptDriftMonitor

logger = logging.getLogger(__name__)


def _ensure_retraining_table(db_path: Path) -> None:
    """ایجاد جدول تاریخچه بازآموزی‌ها (برای زمان‌بندی هفتگی و Idempotency)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS retraining_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                idempotency_key TEXT UNIQUE NOT NULL,
                trigger_reason TEXT NOT NULL,
                data_hash TEXT NOT NULL,
                baseline_version TEXT,
                candidate_version TEXT,
                prod_pr_auc REAL,
                candidate_pr_auc REAL,
                promoted_to_staging INTEGER NOT NULL,
                status TEXT NOT NULL,
                details_json TEXT
            )
        """)
        
        
def _extract_feature_names(model: Any) -> list[str]:
    if hasattr(model, "get_booster"):
        return list(model.get_booster().feature_names or [])
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return []


def _predict_proba_pos(model: Any, df: pd.DataFrame, fallback_cols: list[str]) -> np.ndarray:
    cols = _extract_feature_names(model) or fallback_cols
    X = df[cols].astype("float64")
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def _compute_data_hash(base_path: Path, new_data_path: Path | None) -> str:
    h = hashlib.sha256()
    h.update(compute_file_hash(base_path).encode("utf-8"))
    if new_data_path is not None:
        h.update(compute_file_hash(new_data_path).encode("utf-8"))
    return h.hexdigest()


def _load_incremental_clean_data(base_path: Path, new_data_path: Path | None) -> tuple[pd.DataFrame, int]:
    """خواندن داده پایه + الحاق افزایشی داده جدید (در صورت وجود) و پاکسازی استاندارد."""
    frames = [pd.read_csv(base_path, dtype=str, keep_default_na=False)]
    if new_data_path is not None:
        if new_data_path.suffix.lower() == ".parquet":
            frames.append(pd.read_parquet(new_data_path).astype(str))
        else:
            frames.append(pd.read_csv(new_data_path, dtype=str, keep_default_na=False))

    combined_raw = pd.concat(frames, ignore_index=True)
    batch_id = _compute_data_hash(base_path, new_data_path)
    clean_df, quarantine_df = clean_network_logs(combined_raw, batch_id)
    return clean_df, len(quarantine_df)


class RetrainingTrigger:
    """ارزیابی شرایط شروع بازآموزی خودکار: Data Drift، Concept Drift و زمان‌بندی هفتگی."""

    def __init__(
        self,
        db_path: str = "monitoring/metrics.db",
        psi_threshold: float | None = None,
        perf_drop_threshold: float = 0.05,
        schedule_days: int = 7,
        baseline_pr_auc: float = 0.0568,
        key_features: list[str] | None = None,
    ):
        self.db_path = Path(db_path)
        self.psi_threshold = (
            float(os.getenv("DRIFT_PSI_THRESHOLD", "0.2"))
            if psi_threshold is None
            else float(psi_threshold)
        )
        self.perf_drop_threshold = float(perf_drop_threshold)
        self.schedule_days = int(schedule_days)
        self.baseline_pr_auc = float(baseline_pr_auc)
        self.key_features = key_features

        # اطمینان از وجود جداول monitoring و retraining_runs در SQLite
        ConceptDriftMonitor(db_path=str(self.db_path))
        _ensure_retraining_table(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _check_data_drift(self) -> dict[str, Any]:
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT metric_name, value
                FROM drift_metrics
                WHERE id IN (
                    SELECT MAX(id) FROM drift_metrics
                    WHERE metric_name LIKE 'psi_%'
                    GROUP BY metric_name
                )
                """,
                conn,
            )
        if df.empty:
            return {"triggered": False, "max_psi": 0.0, "drifted_features": []}

        df["feature"] = df["metric_name"].str.removeprefix("psi_")
        if self.key_features is not None:
            df = df[df["feature"].isin(self.key_features)]

        if df.empty:
            return {"triggered": False, "max_psi": 0.0, "drifted_features": []}

        drifted = df[df["value"] > self.psi_threshold]["feature"].tolist()
        max_psi = float(df["value"].max())
        return {
            "triggered": len(drifted) > 0,
            "max_psi": round(max_psi, 6),
            "threshold": self.psi_threshold,
            "drifted_features": drifted,
        }

    def _check_concept_drift(self, model_version: str) -> dict[str, Any]:
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT anomaly_score, true_label
                FROM predictions
                WHERE model_version = ? AND true_label IS NOT NULL
                ORDER BY id DESC
                LIMIT 5000
                """,
                conn,
                params=(str(model_version),),
            )
        if len(df) < 20 or df["true_label"].nunique() < 2:
            return {
                "triggered": False,
                "labeled_count": int(len(df)),
                "current_pr_auc": None,
                "baseline_pr_auc": self.baseline_pr_auc,
                "relative_drop": 0.0,
            }

        y_true = df["true_label"].astype(int).to_numpy()
        y_score = df["anomaly_score"].astype(float).to_numpy()
        current_pr_auc = float(average_precision_score(y_true, y_score))

        # افت نسبی عملکرد نسبت به پایه (مثلاً > 5%)
        relative_drop = (
            (self.baseline_pr_auc - current_pr_auc) / self.baseline_pr_auc
            if self.baseline_pr_auc > 0
            else 0.0
        )
        return {
            "triggered": relative_drop > self.perf_drop_threshold,
            "labeled_count": int(len(df)),
            "current_pr_auc": round(current_pr_auc, 6),
            "baseline_pr_auc": round(self.baseline_pr_auc, 6),
            "relative_drop": round(float(relative_drop), 6),
            "threshold": self.perf_drop_threshold,
        }

    def _check_schedule(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT timestamp FROM retraining_runs WHERE status = 'completed' ORDER BY id DESC LIMIT 1"
            ).fetchone()

        if row is None:
            return {"triggered": True, "last_retrain_at": None, "days_since_last": None}

        last_dt = datetime.fromisoformat(row[0])
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        elapsed = datetime.now(timezone.utc) - last_dt
        days_since = elapsed.total_seconds() / 86400.0
        return {
            "triggered": elapsed >= timedelta(days=self.schedule_days),
            "last_retrain_at": row[0],
            "days_since_last": round(days_since, 2),
            "schedule_days": self.schedule_days,
        }

    def should_retrain(
        self,
        model_version: str,
        check_drift: bool = True,
        check_performance: bool = True,
        check_schedule: bool = True,
    ) -> dict[str, Any]:
        """بررسی همه شرط‌های فعال و بازگرداندن تصمیم نهایی + دلایل."""
        reasons: list[str] = []
        checks: dict[str, Any] = {}

        if check_drift:
            drift_res = self._check_data_drift()
            checks["data_drift"] = drift_res
            if drift_res["triggered"]:
                reasons.append(f"data_drift(max_psi={drift_res['max_psi']:.4f})")

        if check_performance:
            perf_res = self._check_concept_drift(model_version)
            checks["concept_drift"] = perf_res
            if perf_res["triggered"]:
                reasons.append(f"concept_drift(drop={perf_res['relative_drop']*100:.1f}%)")

        if check_schedule:
            sched_res = self._check_schedule()
            checks["schedule"] = sched_res
            if sched_res["triggered"]:
                reasons.append("scheduled_weekly")

        return {
            "should_retrain": len(reasons) > 0,
            "model_version": str(model_version),
            "reasons": reasons,
            "checks": checks,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }



def full_retraining_pipeline(
    trigger_reason: str = "manual",
    model_version: str | None = None,
    base_data_path: str = "network_logs_dirty.csv",
    new_data_path: str | None = None,
    db_path: str = "monitoring/metrics.db",
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str | None = None,
    min_relative_improvement: float = 0.01,
    random_state: int = 42,
) -> dict[str, Any]:
    """اجرای پایپ‌لاین کامل بازآموزی با پشتیبانی از Idempotency و Champion vs. Challenger."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    db = Path(db_path)
    _ensure_retraining_table(db)

    base_p = Path(base_data_path)
    new_p = Path(new_data_path) if new_data_path else None
    data_hash = _compute_data_hash(base_p, new_p)

    # تعیین نسخه فعلی @production برای مقایسه و ساخت کلید Idempotency
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    prod_model = None
    baseline_version = str(model_version) if model_version is not None else "none"
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias="production")
        baseline_version = str(mv.version)
        prod_model = load_production_model(model_name=model_name, stage="Production", tracking_uri=uri)
    except Exception as exc:
        logger.warning("No @production model found for comparison (%s); candidate will be baseline.", exc)

    # ۱) بررسی Idempotency: آیا دقیقاً همین Trigger روی همین داده و نسخه قبلاً اجرا شده؟
    raw_key = f"{data_hash}:{trigger_reason}:{baseline_version}"
    idempotency_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    with sqlite3.connect(str(db)) as conn:
        existing = conn.execute(
            "SELECT details_json FROM retraining_runs WHERE idempotency_key = ? AND status = 'completed'",
            (idempotency_key,),
        ).fetchone()
    if existing and existing[0]:
        cached = json.loads(existing[0])
        cached["idempotent_hit"] = True
        logger.info("Idempotency hit for key=%s; returning previous result.", idempotency_key[:12])
        return cached

    # ۲) خواندن و پاکسازی افزایشی داده + بازسازی ۳۶ ویژگی با همان اسکیما
    clean_df, quarantined_count = _load_incremental_clean_data(base_p, new_p)
    feat_bundle = build_feature_pipeline(clean_df, fit_encoders=True, split=True)
    train_df, val_df, test_df = feat_bundle["train"], feat_bundle["val"], feat_bundle["test"]
    feature_cols = feat_bundle["feature_cols"]

    X_train = train_df[feature_cols].astype("float64")
    y_train = train_df["target"].astype(int).to_numpy()
    X_val = val_df[feature_cols].astype("float64")
    y_val = val_df["target"].astype(int).to_numpy()
    X_test = test_df[feature_cols].astype("float64")
    y_test = test_df["target"].astype(int).to_numpy()

    # ۳) آموزش مدل‌های کاندیدا (Challengers) با Seed ثابت
    neg = int((y_train == 0).sum())
    pos = max(int((y_train == 1).sum()), 1)
    scale_pos = neg / pos

    candidates = {
        "xgb_retrain": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            early_stopping_rounds=25,
            random_state=random_state,
            n_jobs=-1,
        ),
        "rf_retrain": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    best_name = ""
    best_model = None
    best_val_pr_auc = -1.0
    best_test_pr_auc = 0.0
    best_val_roc_auc = 0.0
    candidate_metrics: dict[str, dict[str, float]] = {}

    for name, clf in candidates.items():
        if isinstance(clf, XGBClassifier):
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            clf.fit(X_train, y_train)

        val_scores = clf.predict_proba(X_val)[:, 1]
        test_scores = clf.predict_proba(X_test)[:, 1]
        val_pr = float(average_precision_score(y_val, val_scores))
        test_pr = float(average_precision_score(y_test, test_scores))
        val_roc = float(roc_auc_score(y_val, val_scores))

        candidate_metrics[name] = {
            "val_pr_auc": round(val_pr, 6),
            "test_pr_auc": round(test_pr, 6),
            "val_roc_auc": round(val_roc, 6),
        }
        if val_pr > best_val_pr_auc:
            best_name = name
            best_model = clf
            best_val_pr_auc = val_pr
            best_test_pr_auc = test_pr
            best_val_roc_auc = val_roc
    assert best_model is not None, "No candidate model was trained."
    # ۴) ارزیابی مدل فعلی @production (Champion) روی دقیقاً همین val و test
    if prod_model is not None:
        prod_val_scores = _predict_proba_pos(prod_model, val_df, feature_cols)
        prod_test_scores = _predict_proba_pos(prod_model, test_df, feature_cols)
        prod_val_pr_auc = float(average_precision_score(y_val, prod_val_scores))
        prod_test_pr_auc = float(average_precision_score(y_test, prod_test_scores))
    else:
        prod_val_pr_auc = 0.0
        prod_test_pr_auc = 0.0

    relative_gain = (
        (best_val_pr_auc - prod_val_pr_auc) / prod_val_pr_auc
        if prod_val_pr_auc > 0
        else 1.0
    )
    should_promote = prod_model is None or (relative_gain > min_relative_improvement)

    # ۵) ثبت بهترین کاندیدا در MLflow و پروموت شرطی به @staging (نه @production!)
    mlflow.set_experiment("network-anomaly-retraining")
    run_name = f"retrain_{best_name}_{data_hash[:8]}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "trigger_reason": trigger_reason,
            "best_candidate": best_name,
            "data_hash": data_hash[:16],
            "schema_version": feat_bundle["schema_version"],
            "n_clean_rows": len(clean_df),
            "n_quarantined_rows": quarantined_count,
            "baseline_version": baseline_version,
        })
        mlflow.log_metrics({
            "val_pr_auc": best_val_pr_auc,
            "test_pr_auc": best_test_pr_auc,
            "val_roc_auc": best_val_roc_auc,
            "prod_val_pr_auc": prod_val_pr_auc,
            "prod_test_pr_auc": prod_test_pr_auc,
            "relative_pr_auc_gain": relative_gain,
        })

        sig = infer_signature(X_val.head(5), best_model.predict_proba(X_val.head(5))[:, 1])
        if isinstance(best_model, XGBClassifier):
            mlflow.xgboost.log_model(best_model, name="model", signature=sig)
        else:
            mlflow.sklearn.log_model(
                best_model,
                name="model",
                signature=sig,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
        run_id = run.info.run_id

    candidate_version = None
    promoted_to_staging = False
    if should_promote:
        candidate_version = str(register_model(run_id=run_id, model_name=model_name, tracking_uri=uri))
        promote_model(version=candidate_version, stage="Staging", model_name=model_name, tracking_uri=uri)
        promoted_to_staging = True
        logger.info(
            "Promoted %s v%s to @staging (val_pr_auc=%.4f vs prod=%.4f, gain=+%.2f%%)",
            model_name, candidate_version, best_val_pr_auc, prod_val_pr_auc, relative_gain * 100,
        )
    else:
        logger.info(
            "Candidate %s did NOT beat @production by > %.1f%% (%.4f vs %.4f); kept @production v%s.",
            best_name, min_relative_improvement * 100, best_val_pr_auc, prod_val_pr_auc, baseline_version,
        )

    result = {
        "status": "completed",
        "idempotent_hit": False,
        "idempotency_key": idempotency_key,
        "trigger_reason": trigger_reason,
        "data_hash": data_hash[:16],
        "schema_version": feat_bundle["schema_version"],
        "rows": {"clean": len(clean_df), "quarantined": quarantined_count},
        "baseline_version": baseline_version,
        "best_candidate": best_name,
        "candidate_run_id": run_id,
        "candidate_version": candidate_version,
        "metrics": {
            "prod_val_pr_auc": round(prod_val_pr_auc, 6),
            "prod_test_pr_auc": round(prod_test_pr_auc, 6),
            "candidate_val_pr_auc": round(best_val_pr_auc, 6),
            "candidate_test_pr_auc": round(best_test_pr_auc, 6),
            "relative_gain": round(relative_gain, 6),
            "all_candidates": candidate_metrics,
        },
        "promoted_to_staging": promoted_to_staging,
        "requires_manual_prod_approval": promoted_to_staging,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }

    # ۶) ذخیره رکورد اجرا در SQLite برای زمان‌بندی هفتگی و Idempotency آینده
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO retraining_runs (
                timestamp, idempotency_key, trigger_reason, data_hash,
                baseline_version, candidate_version, prod_pr_auc, candidate_pr_auc,
                promoted_to_staging, status, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["completed_at"],
                idempotency_key,
                trigger_reason,
                data_hash[:16],
                baseline_version,
                candidate_version,
                prod_val_pr_auc,
                best_val_pr_auc,
                int(promoted_to_staging),
                "completed",
                json.dumps(result),
            ),
        )

    return result

def _resolve_prod_version(model_name: str, tracking_uri: str) -> str:
    try:
        mv = MlflowClient(tracking_uri=tracking_uri).get_model_version_by_alias(
            name=model_name, alias="production"
        )
        return str(mv.version)
    except Exception:
        return "1"


def _run_scheduled_retraining(
    db_path: str,
    base_data: str,
    new_data: str | None,
    force: bool = False,
) -> dict[str, Any]:
    uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    prod_ver = _resolve_prod_version(DEFAULT_MODEL_NAME, uri)

    if force:
        reason = "manual_cli"
    else:
        eval_res = RetrainingTrigger(db_path=db_path).should_retrain(model_version=prod_ver)
        if not eval_res["should_retrain"]:
            print(f"[Retrain] Skipped — no trigger active for v{prod_ver}.")
            return {"status": "skipped", "trigger_evaluation": eval_res}
        reason = "+".join(eval_res["reasons"])

    result = full_retraining_pipeline(
        trigger_reason=reason,
        model_version=prod_ver,
        base_data_path=base_data,
        new_data_path=new_data,
        db_path=db_path,
        tracking_uri=uri,
    )
    print(
        f"[Retrain] status={result['status']} | idempotent_hit={result['idempotent_hit']} | "
        f"candidate={result['best_candidate']} | promoted_to_staging={result['promoted_to_staging']}"
    )
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run automated retraining (one-shot or weekly schedule).")
    parser.add_argument("--base-data", default="network_logs_dirty.csv")
    parser.add_argument("--new-data", default=None, help="Optional incremental CSV/Parquet file")
    parser.add_argument("--db", default="monitoring/metrics.db")
    parser.add_argument("--force", action="store_true", help="Bypass trigger checks and force retraining")
    parser.add_argument("--schedule", action="store_true", help="Run weekly scheduler via APScheduler")
    args = parser.parse_args()

    if args.schedule:
        from apscheduler.schedulers.blocking import BlockingScheduler

        scheduler = BlockingScheduler()
        scheduler.add_job(
            _run_scheduled_retraining,
            trigger="interval",
            weeks=1,
            args=[args.db, args.base_data, args.new_data, False],
            next_run_time=datetime.now(timezone.utc),
        )
        print("Weekly retraining scheduler started (runs immediately, then every 7 days). Press Ctrl+C to stop.")
        scheduler.start()
    else:
        _run_scheduled_retraining(
            db_path=args.db,
            base_data=args.base_data,
            new_data=args.new_data,
            force=args.force,
        )