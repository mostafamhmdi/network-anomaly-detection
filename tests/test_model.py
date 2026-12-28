"""Unit tests for model inference shape, probability bounds, and determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from inference.batch import _predict_scores


def _make_synthetic_training_data(n_samples: int = 300, n_features: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n_samples, n_features)),
        columns=[f"f_{i}" for i in range(n_features)],
    )
    logits = 1.5 * X["f_0"] - 1.2 * X["f_1"] + rng.normal(scale=0.5, size=n_samples)
    y = (logits > np.quantile(logits, 0.85)).astype(int).to_numpy()
    return X, y


def test_model_output_shape_and_probability_range():
    X, y = _make_synthetic_training_data()
    X_train, y_train = X.iloc[:240], y[:240]
    X_test = X.iloc[240:]

    xgb = XGBClassifier(n_estimators=25, max_depth=3, random_state=42, eval_metric="logloss")
    xgb.fit(X_train, y_train)

    proba = xgb.predict_proba(X_test)
    scores = _predict_scores(xgb, X_test)

    assert proba.shape == (len(X_test), 2)
    assert scores.shape == (len(X_test),)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_deterministic_predictions_with_fixed_seed():
    X, y = _make_synthetic_training_data()
    X_train, y_train = X.iloc[:240], y[:240]
    X_test = X.iloc[240:]

    params = dict(n_estimators=30, max_depth=3, learning_rate=0.1, random_state=42, eval_metric="logloss", n_jobs=1)
    model_a = XGBClassifier(**params).fit(X_train, y_train)
    model_b = XGBClassifier(**params).fit(X_train, y_train)

    scores_a = _predict_scores(model_a, X_test)
    scores_b = _predict_scores(model_b, X_test)
    np.testing.assert_allclose(scores_a, scores_b, rtol=0.0, atol=1e-7)

    rf_a = RandomForestClassifier(n_estimators=25, max_depth=5, random_state=42, n_jobs=1).fit(X_train, y_train)
    rf_b = RandomForestClassifier(n_estimators=25, max_depth=5, random_state=42, n_jobs=1).fit(X_train, y_train)
    np.testing.assert_allclose(_predict_scores(rf_a, X_test), _predict_scores(rf_b, X_test), rtol=0.0, atol=1e-7)