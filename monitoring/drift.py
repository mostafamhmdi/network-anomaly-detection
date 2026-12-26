"""Drift detection (starter). Implement PSI/KS and concept drift monitoring."""

import pandas as pd


class DriftDetector:
    def __init__(self, reference_data: pd.DataFrame, feature_cols: list):
        raise NotImplementedError("Implement the drift detector")

    def calculate_psi(self, current_data: pd.DataFrame, bins: int = 10) -> dict:
        raise NotImplementedError("Implement PSI")

    def calculate_ks_test(self, current_data: pd.DataFrame) -> dict:
        raise NotImplementedError("Implement KS tests")


class ConceptDriftMonitor:
    def __init__(self, db_path: str = "monitoring/metrics.db"):
        raise NotImplementedError("Implement concept-drift monitoring")

    def log_prediction(self, model_version: str, anomaly_score: float, is_anomaly: int, true_label=None):
        raise NotImplementedError("Implement prediction logging")

    def log_drift_metric(self, metric_name: str, value: float, threshold: float):
        raise NotImplementedError("Implement drift metric logging")


def run_drift_check(current_data, reference_data, feature_cols, db_path="monitoring/metrics.db") -> dict:
    raise NotImplementedError("Implement the drift-check pipeline")
