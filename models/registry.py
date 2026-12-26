"""Model registry operations (starter).

Implement registration, stage transitions, and rollback for the MLflow registry.
"""

MODEL_NAME = "network-anomaly-detector"


def register_model(run_id: str, model_name: str = MODEL_NAME) -> str:
    raise NotImplementedError("Register the model and return its version")


def promote_model(version: str, stage: str = "Staging", model_name: str = MODEL_NAME) -> None:
    raise NotImplementedError("Transition the model version to the requested stage")


def rollback_model(version: str, model_name: str = MODEL_NAME) -> None:
    raise NotImplementedError("Restore a previous model version to Production")
