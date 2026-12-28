"""End-to-end integration test: ingest -> clean -> features -> train -> register -> infer -> drift."""

from __future__ import annotations

import mlflow
from mlflow.models import infer_signature
import numpy as np
from xgboost import XGBClassifier

from data.cleaning import clean_network_logs
from data.feature_engineering import build_feature_pipeline
from inference.batch import _predict_scores
from models.registry import load_production_model, promote_model, register_model
from monitoring.drift import run_drift_check
from tests.test_data import _load_sample_raw_logs


def test_full_mlops_pipeline_end_to_end(tmp_path):
    prev_uri = mlflow.get_tracking_uri()
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = (tmp_path / "mlartifacts").as_uri()
    model_name = "integration-test-anomaly-detector"

    try:
        # 1) Ingest & Clean
        raw_df = _load_sample_raw_logs(400)
        clean_df, _ = clean_network_logs(raw_df, batch_id="integration_batch")
        assert len(clean_df) > 100

        # 2) Feature Engineering
        bundle = build_feature_pipeline(clean_df, fit_encoders=True, split=True)
        train_df, test_df = bundle["train"], bundle["test"]
        feature_cols = bundle["feature_cols"]

        X_train = train_df[feature_cols].astype("float64")
        y_train = train_df["target"].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2:
            y_train[:5] = 1
        X_test = test_df[feature_cols].astype("float64")

        # 3) Train & Log to isolated SQLite MLflow
        mlflow.set_tracking_uri(tracking_uri)
        exp_id = mlflow.create_experiment("integration-exp", artifact_location=artifact_root)
        mlflow.set_experiment(experiment_id=exp_id)

        model = XGBClassifier(n_estimators=20, max_depth=3, random_state=42, eval_metric="logloss", n_jobs=1)
        model.fit(X_train, y_train)

        with mlflow.start_run(run_name="integration_xgb") as run:
            sig = infer_signature(X_train.head(5), model.predict_proba(X_train.head(5))[:, 1])
            mlflow.xgboost.log_model(model, name="model", signature=sig)
            run_id = run.info.run_id

        # 4) Register & Promote to Production
        version = register_model(run_id=run_id, model_name=model_name, tracking_uri=tracking_uri)
        promote_model(version=version, stage="Production", model_name=model_name, tracking_uri=tracking_uri)

        # 5) Load from Registry & Infer
        loaded_model = load_production_model(model_name=model_name, stage="Production", tracking_uri=tracking_uri)
        scores = _predict_scores(loaded_model, X_test)

        assert scores.shape == (len(X_test),)
        assert np.all((scores >= 0.0) & (scores <= 1.0))

        # 6) Drift Check on isolated SQLite DB
        drift_report = run_drift_check(
            current_data=test_df,
            reference_data=train_df,
            feature_cols=feature_cols[:5],
            db_path=str(tmp_path / "integration_metrics.db"),
        )
        assert "psi" in drift_report
        assert "ks_test" in drift_report
    finally:
        mlflow.set_tracking_uri(prev_uri)