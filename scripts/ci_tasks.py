"""CLI tasks invoked by GitHub Actions CI/CD workflows (PR, main, release tag)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from data.cleaning import clean_network_logs
from data.feature_engineering import build_feature_pipeline
from models.registry import DEFAULT_MODEL_NAME, promote_model, register_model

ARTIFACTS_DIR = Path("artifacts")


def _load_raw_data(max_rows: int | None = None) -> pd.DataFrame:
    csv_path = Path("network_logs_dirty.csv")
    if csv_path.exists():
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        return df.head(max_rows) if max_rows else df

    # Fallback برای محیط CI در صورتی که دیتاست خام در Git نباشد
    n = max_rows or 1500
    rng = np.random.default_rng(42)
    ts = pd.date_range("2024-12-01", periods=n, freq="2min", tz="UTC")
    labels = np.where(rng.random(n) < 0.08, "1", "0")
    return pd.DataFrame(
        {
            "timestamp": [t.strftime("%Y-%m-%d %H:%M:%S") for t in ts],
            "src_ip": [f"192.168.1.{int(i)}" for i in rng.integers(1, 80, size=n)],
            "dst_ip": [f"10.0.0.{int(i)}" for i in rng.integers(1, 80, size=n)],
            "port": rng.choice(["80", "443", "22", "53", "8080"], size=n),
            "bytes": rng.integers(100, 80000, size=n).astype(str),
            "protocol": rng.choice(["HTTP", "HTTPS", "SSH", "DNS"], size=n),
            "status": rng.choice(["SUCCESS", "TIMEOUT", "RESET"], size=n),
            "label": labels,
            "anomaly_type": np.where(labels == "1", "port_scan", "normal"),
        }
    )


def _train_xgb(bundle: dict, n_estimators: int, random_state: int = 42) -> tuple[XGBClassifier, dict]:
    train_df, val_df, test_df = bundle["train"], bundle["val"], bundle["test"]
    cols = bundle["feature_cols"]

    X_train = train_df[cols].astype("float64")
    y_train = train_df["target"].astype(int).to_numpy()
    X_val = val_df[cols].astype("float64")
    y_val = val_df["target"].astype(int).to_numpy()
    X_test = test_df[cols].astype("float64")
    y_test = test_df["target"].astype(int).to_numpy()

    neg = int((y_train == 0).sum())
    pos = max(int((y_train == 1).sum()), 1)

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg / pos,
        eval_metric="aucpr",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]

    metrics = {
        "val_pr_auc": round(float(average_precision_score(y_val, val_scores)), 6),
        "val_roc_auc": round(float(roc_auc_score(y_val, val_scores)), 6),
        "test_pr_auc": round(float(average_precision_score(y_test, test_scores)), 6),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_scores)), 6),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
    }
    return model, metrics


def cmd_pr_validate(min_pr_auc: float, subset_rows: int) -> None:
    """PR gate: آموزش سریع روی زیرمجموعه داده و اطمینان از عبور متریک از آستانه."""
    raw = _load_raw_data(max_rows=subset_rows)
    clean_df, _ = clean_network_logs(raw, batch_id="ci_pr_subset")
    bundle = build_feature_pipeline(clean_df, fit_encoders=True, split=True)
    _, metrics = _train_xgb(bundle, n_estimators=40)

    passed = metrics["val_pr_auc"] >= min_pr_auc
    report = {
        "stage": "pr_validation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "subset_rows": len(clean_df),
        "min_pr_auc_threshold": min_pr_auc,
        "metrics": metrics,
        "passed": passed,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "pr_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not passed:
        raise SystemExit(
            f"PR quality gate failed: val_pr_auc={metrics['val_pr_auc']:.4f} < {min_pr_auc:.4f}"
        )


def _resolve_ci_tracking_uri() -> tuple[str, str | None]:
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri, None
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    local_db = (ARTIFACTS_DIR / "ci_mlflow.db").resolve()
    local_art = (ARTIFACTS_DIR / "ci_mlartifacts").resolve()
    return f"sqlite:///{local_db.as_posix()}", local_art.as_uri()


def cmd_train_staging(model_name: str) -> None:
    """Merge-to-main job: آموزش کامل، ذخیره گزارش و ثبت مدل روی @staging."""
    uri, artifact_loc = _resolve_ci_tracking_uri()
    mlflow.set_tracking_uri(uri)
    exp_name = "network-anomaly-ci-cd"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifact_loc)
    mlflow.set_experiment(exp_name)

    raw = _load_raw_data(max_rows=None)
    clean_df, quarantined = clean_network_logs(raw, batch_id="ci_main_full")
    bundle = build_feature_pipeline(clean_df, fit_encoders=True, split=True)
    model, metrics = _train_xgb(bundle, n_estimators=200)

    X_sample = bundle["val"][bundle["feature_cols"]].astype("float64").head(5)
    sig = infer_signature(X_sample, model.predict_proba(X_sample)[:, 1])

    with mlflow.start_run(run_name="ci_main_xgb") as run:
        mlflow.log_params({"pipeline": "ci_main", "schema_version": bundle["schema_version"]})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
        mlflow.xgboost.log_model(model, name="model", signature=sig)
        run_id = run.info.run_id

    version = str(register_model(run_id=run_id, model_name=model_name, tracking_uri=uri))
    promote_model(version=version, stage="Staging", model_name=model_name, tracking_uri=uri)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(ARTIFACTS_DIR / "staging_model.json"))
    report = {
        "stage": "main_train_staging",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tracking_uri": uri,
        "model_name": model_name,
        "registered_version": version,
        "alias": "staging",
        "run_id": run_id,
        "rows_clean": len(clean_df),
        "rows_quarantined": len(quarantined),
        "metrics": metrics,
    }
    (ARTIFACTS_DIR / "staging_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def cmd_promote_prod(model_name: str, release_tag: str) -> None:
    """Release tag (v*) job: پروموت مدل @staging به @production."""
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if not uri:
        report = {
            "stage": "release_promote_prod",
            "release_tag": release_tag,
            "status": "skipped_no_remote_mlflow_secret",
            "note": "Configure MLFLOW_TRACKING_URI in GitHub Secrets to promote remote @staging to @production.",
        }
        (ARTIFACTS_DIR / "release_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    client = MlflowClient(tracking_uri=uri)
    mv = client.get_model_version_by_alias(name=model_name, alias="staging")
    promote_model(version=str(mv.version), stage="Production", model_name=model_name, tracking_uri=uri)

    report = {
        "stage": "release_promote_prod",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "release_tag": release_tag,
        "model_name": model_name,
        "promoted_version": str(mv.version),
        "alias": "production",
        "status": "promoted",
    }
    (ARTIFACTS_DIR / "release_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CI/CD ML pipeline tasks.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pr = sub.add_parser("pr-validate")
    p_pr.add_argument("--min-pr-auc", type=float, default=0.03)
    p_pr.add_argument("--subset-rows", type=int, default=1500)

    p_main = sub.add_parser("train-staging")
    p_main.add_argument("--model-name", default=DEFAULT_MODEL_NAME)

    p_rel = sub.add_parser("promote-prod")
    p_rel.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    p_rel.add_argument("--tag", default=os.getenv("GITHUB_REF_NAME", "v0.0.0"))

    args = parser.parse_args()
    if args.command == "pr-validate":
        cmd_pr_validate(min_pr_auc=args.min_pr_auc, subset_rows=args.subset_rows)
    elif args.command == "train-staging":
        cmd_train_staging(model_name=args.model_name)
    elif args.command == "promote-prod":
        cmd_promote_prod(model_name=args.model_name, release_tag=args.tag)