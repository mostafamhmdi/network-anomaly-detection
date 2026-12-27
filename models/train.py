# """Model training and tracking (starter).

# Implement experiment tracking, training, comparison, and registration.
# No implementation is provided intentionally.
# """

# import pandas as pd


# def setup_mlflow(tracking_uri: str = "http://localhost:5000") -> None:
#     raise NotImplementedError("Implement MLflow configuration")


# def train_baseline_isolation_forest(X_train: pd.DataFrame, contamination: float = 0.05):
#     raise NotImplementedError("Implement the unsupervised baseline")


# def train_xgboost(X_train, y_train, X_val, y_val, params=None):
#     raise NotImplementedError("Implement the primary classifier")


# def evaluate_model(model, X, y, prefix: str = "") -> dict:
#     raise NotImplementedError("Implement evaluation metrics and artifacts")


# def train_with_mlflow(X_train, y_train, X_val, y_val, X_test, y_test, feature_cols, run_name=None):
#     """Return ``(best_model, run_id)``."""
#     raise NotImplementedError("Implement the tracked training pipeline")


# def register_model(run_id: str, model_name: str = "network-anomaly-detector") -> str:
#     raise NotImplementedError("Implement model registration")


# def promote_model(model_name: str, version: str, stage: str = "Staging") -> None:
#     raise NotImplementedError("Implement stage promotion")


# def load_production_model(model_name: str = "network-anomaly-detector", stage: str = "Production"):
#     raise NotImplementedError("Implement production model loading")

"""Model training and MLflow experiment tracking."""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow.models import infer_signature
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

from models.evaluate import evaluate_model as _evaluate_model


F1_RAW = [
    "port",
    "bytes_clean",
    "log_bytes",
    "protocol_encoded",
    "status_encoded",
    "port_category_encoded",
]

F2_CONTEXT = F1_RAW + [
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "hour_sin",
    "hour_cos",
    "src_is_private",
    "dst_is_private",
    "is_internal_traffic",
    "src_ip_freq",
    "dst_ip_freq",
    "port_freq",
    "src_subnet_16_freq",
    "dst_subnet_16_freq",
    "protocol_target_enc",
    "status_target_enc",
    "port_category_target_enc",
]

F3_BEHAVIOR_ONLY = [
    "proto_port_mismatch",
    "is_error_event",
    "time_since_last_conn",
    "bytes_mean_5min",
    "bytes_std_5min",
    "bytes_max_5min",
    "bytes_sum_5min",
    "conn_count_5min",
    "bytes_mean_1H",
    "bytes_std_1H",
    "bytes_max_1H",
    "bytes_sum_1H",
    "conn_count_1H",
]

F_ALL = F2_CONTEXT + F3_BEHAVIOR_ONLY 

FEATURE_SETS = {
    "F1_raw": F1_RAW,
    "F2_context": F2_CONTEXT,
    "F3_behavior_only": F3_BEHAVIOR_ONLY,
    "F_all": F_ALL,
}


def setup_mlflow(tracking_uri: str | None = None) -> None:
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("network-anomaly-detection")



def evaluate_model(model, X, y, prefix: str = "", log_artifacts: bool = False) -> dict:
    return _evaluate_model(model, X, y, prefix=prefix, log_artifacts=log_artifacts)

# ---------------------------------------------------------------------------
# ۳. توابع آموزش مدل‌ها (از مدل ساختگی تا XGBoost)
# ---------------------------------------------------------------------------
def train_dummy_model(X_train: pd.DataFrame, y_train: pd.Series, constant: int):

    model = DummyClassifier(strategy="constant", constant=constant)
    model.fit(X_train, y_train)
    return model


def train_baseline_isolation_forest(X_train: pd.DataFrame, contamination: float = 0.05):
    """مدل پایه بدون نظارت (Unsupervised)."""
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series):
    """مدل خطی با نرمال‌سازی (StandardScaler داخل Pipeline تا در استنتاج هم خودکار اجرا شود)."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series):
    """مدل جنگل تصادفی با متعادل‌سازی وزن کلاس‌ها."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, X_val, y_val, params=None):
    """مدل اصلی Gradient Boosting با وزن‌دهی کلاس اقلیت و Early Stopping."""
    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = int((y_train == 0).sum())

    cfg = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(neg_count / pos_count, 4),
        "eval_metric": "aucpr",
        "early_stopping_rounds": 25,
        "random_state": 42,
        "n_jobs": -1,
    }
    if params:
        cfg.update(params)

    model = XGBClassifier(**cfg)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model

def forward_feature_selection(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    candidate_cols: list[str],
    max_features: int = 12,
    patience: int = 2,
    min_delta: float = 0.001,
) -> tuple[list[str], list[dict]]:
    """افزودن ویژگی‌ها یکی‌یکی تا رسیدن به سقف val_pr_auc (توقف پس از patience گام بدون بهبود)."""
    selected: list[str] = []
    remaining = list(candidate_cols)
    history: list[dict] = []

    best_overall = -1.0
    no_improve = 0
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos = round(int((y_train == 0).sum()) / pos_count, 4)

    for step in range(1, min(max_features, len(candidate_cols)) + 1):
        step_best_score = -1.0
        step_best_feat = None

        for feat in remaining:
            cols = selected + [feat]
            probe = XGBClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.08,
                subsample=0.8,
                scale_pos_weight=scale_pos,
                tree_method="hist",
                eval_metric="aucpr",
                random_state=42,
                n_jobs=-1,
            )
            probe.fit(X_train[cols], y_train)
            score = float(average_precision_score(y_val, probe.predict_proba(X_val[cols])[:, 1]))
            if score > step_best_score:
                step_best_score = score
                step_best_feat = feat

        selected.append(step_best_feat)
        remaining.remove(step_best_feat)
        history.append({"step": step, "added_feature": step_best_feat, "val_pr_auc": step_best_score})

        if step_best_score > best_overall + min_delta:
            best_overall = step_best_score
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                selected = selected[:-patience]
                break

    if not selected and history:
        selected = [history[0]["added_feature"]]

    return selected, history

def _log_model_run(
    run_name: str,
    model,
    model_type: str,
    feature_set_name: str,
    feature_cols: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict | None = None,
    selection_history: list[dict] | None = None,
) -> tuple[str, dict]:
    """ثبت کامل یک مدل (Params، Metrics، Signature و فایل مدل) در MLflow."""
    X_tr = X_train[feature_cols].astype("float64")
    X_va = X_val[feature_cols].astype("float64")
    X_te = X_test[feature_cols].astype("float64")

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({
            "model_type": model_type,
            "feature_set": feature_set_name,
        })

        run_params = {
            "model_type": model_type,
            "feature_set": feature_set_name,
            "n_features": len(feature_cols),
        }
        if params:
            run_params.update(params)
        mlflow.log_params(run_params)

        metrics = {}
        # داخل _log_model_run جایگزین خطوط val و test:
        metrics.update(evaluate_model(model, X_tr, y_train, prefix="train_"))
        metrics.update(evaluate_model(model, X_va, y_val, prefix="val_", log_artifacts=True))
        metrics.update(evaluate_model(model, X_te, y_test, prefix="test_", log_artifacts=True))
        mlflow.log_metrics(metrics)

        # ذخیره لیست ویژگی‌های همین مدل (و منحنی سقف در صورت وجود Forward Selection)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            feat_file = tmp_path / "used_features.json"
            feat_file.write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(feat_file), artifact_path="metadata")

            if selection_history:
                steps = [h["step"] for h in selection_history]
                scores = [h["val_pr_auc"] for h in selection_history]
                labels = [h["added_feature"] for h in selection_history]

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.plot(steps, scores, marker="o", linewidth=2, color="#4c72b0")
                ax.axvline(len(feature_cols), color="#2ca02c", linestyle="--", label=f"Stopped at {len(feature_cols)} features")
                for x, y_val_s, lbl in zip(steps, scores, labels):
                    ax.annotate(lbl, (x, y_val_s), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, rotation=20)
                ax.set_xlabel("Forward Selection Step (# Features)")
                ax.set_ylabel("Validation PR-AUC")
                ax.set_title("Forward Feature Selection Ceiling Curve")
                ax.legend()
                curve_path = tmp_path / "forward_selection_curve.png"
                fig.tight_layout()
                fig.savefig(curve_path, dpi=120)
                plt.close(fig)
                mlflow.log_artifact(str(curve_path), artifact_path="plots")

        sample_x = X_tr.head(5)
        if isinstance(model, XGBClassifier):
            sig = infer_signature(sample_x, model.predict_proba(sample_x)[:, 1])
            mlflow.xgboost.log_model(model, name="model", signature=sig)
        else:
            sample_out = (
                model.predict_proba(sample_x)[:, 1]
                if hasattr(model, "predict_proba")
                else -model.decision_function(sample_x)
            )
            sig = infer_signature(sample_x, sample_out)
            mlflow.sklearn.log_model(
                model,
                name="model",
                signature=sig,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

        return run.info.run_id, metrics

def _resolve_cols(df: pd.DataFrame, desired: list[str], fallback: list[str]) -> list[str]:
    """اگر ستون‌های دسته مورد نظر در دیتافریم بود همان را برگردان، وگرنه fallback."""
    return desired if set(desired).issubset(df.columns) else list(fallback)


def train_with_mlflow(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    feature_cols,
    run_name=None,
):
    """اجرای هر ۶ مدل، ثبت در MLflow، چاپ جدول مقایسه و برگرداندن (best_model, best_run_id)."""
    prefix = run_name or "exp"
    f1_cols = _resolve_cols(X_train, FEATURE_SETS["F1_raw"], feature_cols)
    f2_cols = _resolve_cols(X_train, FEATURE_SETS["F2_context"], feature_cols)
    f3_cols = _resolve_cols(X_train, FEATURE_SETS["F3_behavior_only"], feature_cols)
    all_cols = _resolve_cols(X_train, FEATURE_SETS["F_all"], feature_cols)

    # اجرای Forward Feature Selection روی کل ۳۶ ویژگی برای یافتن سقف
    selected_cols, sel_history = forward_feature_selection(
        X_train[all_cols].astype("float64"),
        y_train,
        X_val[all_cols].astype("float64"),
        y_val,
        candidate_cols=all_cols,
        max_features=12,
        patience=2,
    )
    print(f"Forward Selection chose {len(selected_cols)} features: {selected_cols}")
    # تعریف ۶ آزمایش دقیقاً مطابق جدول طراحی‌شده
    experiments = [
        ("always_0", "dummy_always_0", "F1_raw", f1_cols, False, lambda tr_x, va_x: train_dummy_model(tr_x, y_train, constant=0), {"constant": 0}),
        ("always_1", "dummy_always_1", "F1_raw", f1_cols, False, lambda tr_x, va_x: train_dummy_model(tr_x, y_train, constant=1), {"constant": 1}),
        ("isoforest_F2", "isolation_forest", "F2_context", f2_cols, True, lambda tr_x, va_x: train_baseline_isolation_forest(tr_x, contamination=0.05), {"contamination": 0.05, "n_estimators": 200}),
        ("logreg_F1", "logistic_regression", "F1_raw", f1_cols, True, lambda tr_x, va_x: train_logistic_regression(tr_x, y_train), {"class_weight": "balanced"}),
        ("rf_F2", "random_forest", "F2_context", f2_cols, True, lambda tr_x, va_x: train_random_forest(tr_x, y_train), {"n_estimators": 200, "max_depth": 6}),
        ("xgb_F2", "xgboost", "F2_context", f2_cols, True, lambda tr_x, va_x: train_xgboost(tr_x, y_train, va_x, y_val), {"max_depth": 4, "learning_rate": 0.05}),
        ("xgb_F3_only", "xgboost", "F3_behavior_only", f3_cols, True, lambda tr_x, va_x: train_xgboost(tr_x, y_train, va_x, y_val), {"max_depth": 4, "learning_rate": 0.05}),
        ("xgb_all_36", "xgboost", "F_all", all_cols, True, lambda tr_x, va_x: train_xgboost(tr_x, y_train, va_x, y_val), {"max_depth": 4, "learning_rate": 0.05}),
        ("xgb_forward_sel", "xgboost", "F_selected", selected_cols, True, lambda tr_x, va_x: train_xgboost(tr_x, y_train, va_x, y_val), {"max_depth": 4, "learning_rate": 0.05, "selection": "forward_greedy"}),
    ]

    summary_rows = []
    best_model = None
    best_run_id = None
    best_score = -1.0
    best_name = ""

    for short_name, model_type, fset_name, cols, eligible, trainer, params in experiments:
        tr_x = X_train[cols].astype("float64")
        va_x = X_val[cols].astype("float64")

        model = trainer(tr_x, va_x)
        run_id, metrics = _log_model_run(
            run_name=f"{prefix}_{short_name}",
            model=model,
            model_type=model_type,
            feature_set_name=fset_name,
            feature_cols=cols,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            params=params,
            selection_history=sel_history if short_name == "xgb_forward_sel" else None,
        )

        summary_rows.append({
            "model": short_name,
            "features": fset_name,
            "val_roc_auc": round(metrics["val_roc_auc"], 4),
            "val_pr_auc": round(metrics["val_pr_auc"], 4),
            "val_f1": round(metrics["val_f1"], 4),
            "val_recall": round(metrics["val_recall"], 4),
            "test_pr_auc": round(metrics["test_pr_auc"], 4),
        })

        # انتخاب برنده فقط از بین ۴ مدل واقعی بر اساس متریک اصلی (val_pr_auc)
        if eligible and metrics["val_pr_auc"] > best_score:
            best_score = metrics["val_pr_auc"]
            best_model = model
            best_run_id = run_id
            best_name = short_name

    print("\n=== Experiment Summary ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nBest Model: {best_name} | val_pr_auc={best_score:.4f} | run_id={best_run_id}")
    return best_model, best_run_id


# ۳ تابع مربوط به فاز ۳ (در گام بعدی به models/registry.py وصل می‌شوند)
def register_model(run_id: str, model_name: str = "network-anomaly-detector") -> str:
    raise NotImplementedError("Phase 3: connect to models.registry")


def promote_model(model_name: str, version: str, stage: str = "Staging") -> None:
    raise NotImplementedError("Phase 3: connect to models.registry")


def load_production_model(model_name: str = "network-anomaly-detector", stage: str = "Production"):
    raise NotImplementedError("Phase 3: connect to models.registry")


if __name__ == "__main__":
    features_dir = Path("features")
    meta = json.loads((features_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    feature_cols = meta["feature_cols"]

    train_df = pd.read_parquet(features_dir / "train.parquet")
    val_df = pd.read_parquet(features_dir / "val.parquet")
    test_df = pd.read_parquet(features_dir / "test.parquet")

    setup_mlflow()
    train_with_mlflow(
        train_df, train_df["target"],
        val_df, val_df["target"],
        test_df, test_df["target"],
        feature_cols,
        run_name="v1",
    )
    
    
