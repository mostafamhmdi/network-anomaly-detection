"""Model evaluation utilities: metrics and MLflow plot artifacts."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _get_scores(model: Any, X) -> np.ndarray:
    """Return continuous anomaly scores where higher means more anomalous."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return -np.asarray(model.decision_function(X), dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def _save_eval_plots(
    y_true: np.ndarray,
    scores: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
    tag: str,
) -> list[Path]:
    """ذخیره نمودارهای ROC، PR و ماتریس درهم‌ریختگی در پوشه موقت."""
    paths: list[Path] = []

    if len(np.unique(y_true)) > 1:
        for name, display_cls, title in [
            ("roc_curve", RocCurveDisplay, f"ROC Curve ({tag})"),
            ("pr_curve", PrecisionRecallDisplay, f"Precision-Recall Curve ({tag})"),
        ]:
            fig, ax = plt.subplots(figsize=(6, 4))
            display_cls.from_predictions(y_true, scores, ax=ax)
            ax.set_title(title)
            out_path = output_dir / f"{tag}_{name}.png"
            fig.tight_layout()
            fig.savefig(out_path, dpi=120)
            plt.close(fig)
            paths.append(out_path)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["benign", "malicious"], ax=ax
    )
    ax.set_title(f"Confusion Matrix ({tag})")
    cm_path = output_dir / f"{tag}_confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(cm_path, dpi=120)
    plt.close(fig)
    paths.append(cm_path)

    return paths


def evaluate_model(
    model: Any,
    X,
    y,
    prefix: str = "",
    top_k: int = 50,
    log_artifacts: bool = False,
) -> dict:
    """محاسبه ۷ متریک استاندارد و ثبت اختیاری نمودارها در MLflow."""
    y_true = np.asarray(y, dtype=int)
    scores = _get_scores(model, X)

    threshold = 0.5 if hasattr(model, "predict_proba") else 0.0
    y_pred = (scores >= threshold).astype(int)

    k = min(top_k, len(y_true))
    top_idx = np.argsort(scores)[::-1][:k]

    metrics = {
        f"{prefix}roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0,
        f"{prefix}pr_auc": float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else 0.0,
        f"{prefix}f1": float(f1_score(y_true, y_pred, zero_division=0)),
        f"{prefix}precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}precision_at_{k}": float(y_true[top_idx].mean()) if k > 0 else 0.0,
        f"{prefix}recall_at_{k}": float(y_true[top_idx].sum() / max(int(y_true.sum()), 1)),
    }

    if log_artifacts and mlflow.active_run() is not None:
        tag = prefix.rstrip("_") or "eval"
        with tempfile.TemporaryDirectory() as tmp_dir:
            for plot_path in _save_eval_plots(y_true, scores, y_pred, Path(tmp_dir), tag=tag):
                mlflow.log_artifact(str(plot_path), artifact_path="plots")

    return metrics