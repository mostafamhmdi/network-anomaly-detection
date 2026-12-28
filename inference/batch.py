"""Batch inference: score a Parquet file with the @production model and persist results."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

from data.feature_engineering import build_feature_pipeline
from models.registry import load_production_model
from monitoring.drift import ConceptDriftMonitor

def _extract_feature_names(model: Any) -> list[str]:
    if hasattr(model, "get_booster"):
        return list(model.get_booster().feature_names or [])
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return []


def _predict_scores(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    elif hasattr(model, "decision_function"):
        raw = -np.asarray(model.decision_function(X), dtype=float)
        scores = 1.0 / (1.0 + np.exp(-raw))
    else:
        scores = np.asarray(model.predict(X), dtype=float)
    return np.clip(scores, 0.0, 1.0)


def run_batch_inference(
    input_path: str,
    output_path: str,
    model_name: str = "network-anomaly-detector",
    stage: str = "Production",
    tracking_uri: str = "http://localhost:5000",
    threshold: float = 0.5,
    features_dir: str = "features",
) -> pd.DataFrame:
    """خواندن Parquet ورودی، امتیازدهی با مدل Registry و ذخیره Parquet خروجی."""
    df = pd.read_parquet(input_path)
    model = load_production_model(
        model_name=model_name,
        stage=stage,
        tracking_uri=tracking_uri,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    mv = client.get_model_version_by_alias(name=model_name, alias=stage.strip().lower())
    model_version = str(mv.version)

    feature_cols = _extract_feature_names(model)


    if not set(feature_cols).issubset(df.columns):
        fdir = Path(features_dir)
        encoders = joblib.load(fdir / "encoders.joblib")
        artifacts = joblib.load(fdir / "feature_artifacts.joblib")
        built = build_feature_pipeline(
            df,
            fit_encoders=False,
            encoders=encoders,
            artifacts=artifacts,
            split=False,
        )
        feat_df = built["features"]
        if not feature_cols:
            feature_cols = built["feature_cols"]
    else:
        feat_df = df

    X = feat_df[feature_cols].astype("float64")
    scores = _predict_scores(model, X)

    result = df.copy()
    result["anomaly_score"] = np.round(scores, 6)
    result["is_anomaly"] = scores >= threshold
    result["model_version"] = model_version

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path, index=False)
    true_labels = df["target"].astype(int).tolist() if "target" in df.columns else None
    monitor = ConceptDriftMonitor()
    monitor.log_predictions_batch(
        model_version=model_version,
        scores=scores,
        is_anomalies=(scores >= threshold).astype(int),
        true_labels=true_labels,
    )

    print(
        f"Batch inference complete: rows={len(result)} | "
        f"anomalies={int(result['is_anomaly'].sum())} | "
        f"model={model_name} v{model_version} | saved={out_path}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run batch anomaly scoring on a Parquet file.")
    parser.add_argument("--input", default="features/test.parquet")
    parser.add_argument("--output", default="features/test_predictions.parquet")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    run_batch_inference(
        input_path=args.input,
        output_path=args.output,
        tracking_uri=args.tracking_uri,
        threshold=args.threshold,
    )