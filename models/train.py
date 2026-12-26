"""Model training and tracking (starter).

Implement experiment tracking, training, comparison, and registration.
No implementation is provided intentionally.
"""

import pandas as pd


def setup_mlflow(tracking_uri: str = "http://localhost:5000") -> None:
    raise NotImplementedError("Implement MLflow configuration")


def train_baseline_isolation_forest(X_train: pd.DataFrame, contamination: float = 0.05):
    raise NotImplementedError("Implement the unsupervised baseline")


def train_xgboost(X_train, y_train, X_val, y_val, params=None):
    raise NotImplementedError("Implement the primary classifier")


def evaluate_model(model, X, y, prefix: str = "") -> dict:
    raise NotImplementedError("Implement evaluation metrics and artifacts")


def train_with_mlflow(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols, run_name=None):
    """Return ``(best_model, run_id)``."""
    raise NotImplementedError("Implement the tracked training pipeline")


def register_model(run_id: str, model_name: str = "network-anomaly-detector") -> str:
    raise NotImplementedError("Implement model registration")


def promote_model(model_name: str, version: str, stage: str = "Staging") -> None:
    raise NotImplementedError("Implement stage promotion")


def load_production_model(model_name: str = "network-anomaly-detector", stage: str = "Production"):
    raise NotImplementedError("Implement production model loading")
