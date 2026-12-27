"""Model registry utilities for MLflow (register, promote, rollback)."""

from __future__ import annotations

import os

import mlflow
from mlflow.tracking import MlflowClient
import mlflow.pyfunc
import mlflow.sklearn
import mlflow.xgboost

DEFAULT_MODEL_NAME = "network-anomaly-detector"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"


def _set_tracking(tracking_uri: str | None = None) -> None:
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)


def register_model(
    run_id: str,
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str | None = None,
) -> str:
    _set_tracking(tracking_uri)
    model_uri = f"runs:/{run_id}/model"
    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    return str(result.version)

VALID_STAGES = {"staging", "production"}

def promote_model(
    version: str,
    stage: str = "Staging",
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str | None = None,
) -> None:
    alias = stage.strip().lower()
    if alias not in VALID_STAGES:
        raise ValueError(f"Invalid stage '{stage}'. Must be one of: Staging, Production")

    _set_tracking(tracking_uri)
    client = MlflowClient()
    client.set_registered_model_alias(name=model_name, alias=alias, version=str(version))
    client.set_model_version_tag(name=model_name, version=str(version), key="stage", value=alias)


def rollback_model(
    target_version: str,
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str | None = None,
) -> None:
    _set_tracking(tracking_uri)
    client = MlflowClient()
    client.set_registered_model_alias(name=model_name, alias="production", version=str(target_version))
    client.set_model_version_tag(
        name=model_name,
        version=str(target_version),
        key="rollback_event",
        value="restored_to_production",
    )
    
    
def load_production_model(
    model_name: str = DEFAULT_MODEL_NAME,
    stage: str = "Production",
    tracking_uri: str | None = None,
):
    alias = stage.strip().lower()
    if alias not in VALID_STAGES:
        raise ValueError(f"Invalid stage '{stage}'. Must be one of: Staging, Production")

    _set_tracking(tracking_uri)
    model_uri = f"models:/{model_name}@{alias}"

    flavors = mlflow.models.get_model_info(model_uri).flavors
    if "xgboost" in flavors:
        return mlflow.xgboost.load_model(model_uri)
    if "sklearn" in flavors:
        return mlflow.sklearn.load_model(model_uri)
    return mlflow.pyfunc.load_model(model_uri)