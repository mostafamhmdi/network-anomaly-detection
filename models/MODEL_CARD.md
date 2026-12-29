# Model Card: Network Anomaly Detector 

## 1. Model Details
* **Model Name:** `network-anomaly-detector`
* **Registry Version / Production Alias:** Version `1` (`@production`)
* **Training Date:** December 2026
* **MLflow Run ID:** `1340fc9decc242b5a7b40fe600ee1a42` (`v1_xgb_all_36`)
* **Model Family:** Gradient Boosted Decision Trees (`XGBClassifier`)
* **Feature Schema:** `F_all` — 36 leakage-free numeric features (`schema_version = 1.0.0`: `F1_raw` + `F2_context` + `F3_behavior_only`)
* **Key Hyperparameters:** `n_estimators=300` (with `early_stopping_rounds=25` on `aucpr`), `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, auto-computed `scale_pos_weight ≈ 19.6`, `random_state=42`
* **Tracking & Registry:** MLflow 3.x (SQLite backend + `mlflow.xgboost` flavor with enforced `ModelSignature`)
* **Serving Performance (FastAPI):** End-to-end single-record inference `p99 = 8.28 ms` (well below the `50 ms` SLA) using pure-Python fast-path preprocessing and `booster.inplace_predict`

## 2. Intended Use & Out-of-Scope Applications
* **Primary Intended Use:** End-to-end MLOps reference system demonstrating leakage-free feature engineering, experiment tracking, model registry lifecycle (`Staging` → `Production` / `Rollback`), low-latency online & batch scoring, drift monitoring, automated retraining, and CI/CD on network traffic logs.
* **Operational Role:** Risk scoring and alert prioritization (ranking suspicious flows via continuous anomaly probability scores in `[0, 1]`).
* **Out-of-Scope / Prohibited Use:** **Must not be used for automated firewall blocking or live security enforcement** while trained on the provided synthetic dataset, as statistical validation proves the dataset lacks real predictive signal (see Section 6).

## 3. Training & Evaluation Data
* **Source Dataset:** `network_logs_dirty.csv` — `10,300` raw records across `9` columns spanning **2024-01-01 to 2024-12-31 (UTC)**.
* **Data Quality & Quarantine (`data/cleaning.py`):**
  * **Clean Records:** `9,382` (`456` malicious, `4.86%` positive rate)
  * **Quarantined Records:** `918` (malformed/out-of-2024 timestamps, invalid IPv4/ports, negative bytes, composite-key duplicates)
* **Temporal Splits (Zero Leakage):** Chronologically ordered 70% / 15% / 15% split to prevent future data leakage; all frequency tables, target encodings, medians, and label encoders are fitted strictly on `train`:
  * **Train:** `6,567` rows (`319` malicious — `4.86%`)
  * **Validation:** `1,407` rows (`64` malicious — `4.55%`)
  * **Test:** `1,408` rows (`73` malicious — `5.18%`)
* **Feature Groups (`v1.0.0`, 36 features total):**
  * `F1_raw` (6): port, byte volume (`bytes_clean`, `log_bytes`), encoded protocol, status, IANA port category.
  * `F2_context` (23): `F1_raw` + cyclical/calendar time features, IP privacy/direction flags, train-fitted IP/port/subnet frequencies, smoothed target encodings.
  * `F3_behavior_only` (13): protocol-port mismatch, error flags, time since last connection, backward-only rolling aggregations (`5min` and `1H`).

## 4. Experiment Tracking & Ablation Study (9 Baseline & Supervised Runs)
Because the target is heavily imbalanced (~4.86% malicious), **PR-AUC** is used as the primary selection metric alongside ROC-AUC, F1, Recall, and top-K ranking metrics (`Precision@50`, `Recall@50`, logged per run via `models/evaluate.py`). Nine experiments were logged in MLflow covering constant baselines (`always_0`, `always_1`), an unsupervised baseline (`Isolation Forest`), linear/tree supervised models, and greedy forward feature selection:

| Model Run | Feature Set | # Features | Val ROC-AUC | Val PR-AUC | Val F1 | Val Recall | Test PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `always_0` | `F1_raw` | 6 | 0.5000 | 0.0455 | 0.0000 | 0.0000 | 0.0518 |
| `always_1` | `F1_raw` | 6 | 0.5000 | 0.0455 | 0.0870 | 1.0000 | 0.0518 |
| `isoforest_F2` | `F2_context` | 23 | 0.4796 | 0.0511 | 0.0310 | 0.0312 | 0.0448 |
| `logreg_F1` | `F1_raw` | 6 | 0.4902 | 0.0439 | 0.0786 | 0.4844 | 0.0477 |
| `rf_F2` | `F2_context` | 23 | 0.5531 | 0.0546 | 0.1006 | 0.4062 | 0.0507 |
| `xgb_F2` | `F2_context` | 23 | 0.5633 | 0.0546 | 0.1073 | 0.4688 | 0.0486 |
| `xgb_F3_only` | `F3_behavior_only` | 13 | 0.5462 | 0.0526 | 0.0921 | 0.4844 | 0.0570 |
| **`xgb_all_36` (`@production`)** | **`F_all`** | **36** | **0.5401** | **0.0568** | **0.0928** | **0.3750** | **0.0516** |
| `xgb_forward_sel` | `F_selected` | ≤12 | 0.5734 | 0.0650 | 0.0942 | 0.4688 | 0.0509 |

### Phase 2 Ablation Findings
* Although `xgb_forward_sel` achieved the highest `val_pr_auc` (`0.0650`), its score dropped back to baseline on the unseen test set (`0.0509`), confirming **validation selection bias**.
* `xgb_all_36` (`Version 1`) outperformed all non-selected baselines on `val_pr_auc` while preserving full 36-feature schema compatibility across the feature store, API, and drift monitor.

## 5. Final Challenger Investigation: RandomForest Tuning & Production Selection Decision
During automated retraining (Phase 6), a RandomForest challenger (`rf_retrain`) achieved a slight apparent gain on validation PR-AUC over `XGBoost v1`. Before considering any promotion to `@production`, we conducted a dedicated **40-configuration hyperparameter search** for `RandomForestClassifier` on the temporal `train → val` split (zero test-set peeking), followed by a **1,000-iteration Paired Bootstrap significance test** and single-row latency benchmark.

### Hyperparameter Search & Overfitting Analysis (RandomForest on `F_all`)
* Deeper trees (`max_depth=10–12`, `min_samples_leaf=3–5`) severely memorized training noise, pushing `train_pr_auc` up to **`0.9971`** while validation stayed flat (`0.0597–0.0717`) and `val_f1` collapsed as low as **`0.0000`**.
* Even the top validation row (`max_depth=8`, `min_samples_leaf=3`, `val_pr_auc=0.0785`) exhibited heavy overfitting (`train_pr_auc=0.6355`) driven by high variance across only 64 positive validation rows.
* The strongest regularized RandomForest candidate selected for head-to-head testing was:
  `n_estimators=300`, `max_depth=6`, `min_samples_split=5`, `min_samples_leaf=40`, `max_features="log2"`, `class_weight="balanced_subsample"`, `n_jobs=1` (for single-row serving).

### Controlled Head-to-Head Benchmark (`XGBoost` vs. Tuned `RandomForest`)

| Model | Train PR-AUC | Val PR-AUC | Overfit Gap (`Train − Val`) | Single-Row Model `p99` Latency |
|---|---:|---:|---:|---:|
| **`XGBoost` (`v1`, `@production`)** | **0.1190** | 0.0647 | **0.0543** | **0.55 ms** (`inplace_predict`) |
| `RandomForest` (Tuned Regularized) | 0.3002 | 0.0656 | 0.2346 | 27.60 ms (`n_jobs=1`) |

* **Statistical Significance (1,000-Iteration Paired Bootstrap on `val`):**
  * Observed Delta (`RF − XGB`): **`+0.0010`**
  * 95% Bootstrap Confidence Interval: **`[-0.0427, +0.0553]`** (spans zero)
  * Two-sided Bootstrap `p-value`: **`0.9760`** (no statistically significant difference)

### Why `XGBoost v1` (`xgb_all_36`) Was Retained as the Final `@production` Model
1. **No Statistically Significant Accuracy Gain:** The `+0.0010` validation edge of RandomForest is indistinguishable from random noise (`p = 0.9760`), confirming that replacing the production champion is not justified by predictive performance.
2. **4× Lower Overfitting:** Early stopping (`early_stopping_rounds=25`) keeps XGBoost's train–validation gap at `0.0543`, compared to `0.2346` for even the most regularized RandomForest.
3. **50× Faster Single-Row Inference (SLA Safety):** XGBoost executes single-row scoring in `0.55 ms` (`p99`), yielding an end-to-end FastAPI `p99` of **`8.28 ms`**. RandomForest alone consumes `27.60 ms` (`p99`), leaving minimal headroom under the `<50 ms` API SLA once HTTP, Pydantic validation, and feature transformation overhead are added.
4. **Simpler Serving & Governance:** Native `mlflow.xgboost` serialization loads cleanly without `skops_trusted_types` constraints, while retaining full 36-feature schema consistency and proven `@staging` promotion / `rollback_model` workflows.

### Diagnostic Figures
*(Exported from EDA notebook and MLflow Artifacts into `models/figures/`)*

![Statistical Independence Tests](figures/statistical_pvalues.png)
![Forward Selection Ceiling Curve](figures/forward_selection_curve.png)
![Validation PR Curve](figures/val_pr_curve.png)
![Test PR Curve](figures/test_pr_curve.png)

## 6. Limitations, Statistical Evidence & Bias Analysis
Rigorous statistical testing was conducted on the `9,382` clean records to verify why all model families converge to baseline random performance (`PR-AUC ≈ 0.05`, `ROC-AUC ≈ 0.50`):

1. **Univariate Independence (15 Tests):** Two-sample KS tests and Mann-Whitney U tests on continuous variables (`bytes_clean`, `port`, `hour`) and Chi-Square tests on categorical variables (`protocol`, `status`, `port_category`, `traffic_direction`, `day_of_week`, `month`, `src_first_octet`) yielded **zero significant features** (`min p = 0.1006`; all Bonferroni-adjusted `p = 1.0000`).
2. **No Non-Linear / Multivariate Signal:** A 3-fold `StratifiedKFold` permutation test (`HistGradientBoostingClassifier`) produced an observed ROC-AUC of **`0.5145`** vs. shuffled-label null **`0.4960 ± 0.0170`** (`p = 0.1935`), confirming no hidden non-linear interactions exist.
3. **Not Caused by Temporal Drift:** Lag-1 and Lag-2 target autocorrelations are `-0.0050`. A randomized split sanity check on XGBoost yielded `Train AUC = 0.7095`, `Val AUC = 0.4908`, `Test AUC = 0.5546` — proving the train-to-val drop is pure memorization of noise rather than concept drift.
4. **Synthetic Label Generation Artifact:** Cross-tabulating `label` against `anomaly_type` (`Chi-Square p = 0.4663`) shows `443 / 456` malicious rows have an empty `anomaly_type`, whereas `352` benign rows carry attack labels (`brute_force`, `ddos`, `port_scan`, `data_exfil`), demonstrating independent random sampling of labels in the synthetic data generator.
5. **Class-Imbalance Probability Shift:** Because `scale_pos_weight ≈ 19.6` shifts raw probabilities upward around `0.48–0.52`, the default `0.50` cutoff produces a high alert rate (`~36%`) and elevated prediction entropy (`~0.68`). In production operation, the decision threshold must be tuned to the alert-volume budget (e.g., ~5% via the Streamlit Threshold What-If Simulator) or calibrated via isotonic/Platt scaling once trained on real signal-bearing traffic.
6. **High Variance on Small Splits:** With only `64` malicious events in `val` and `73` in `test`, the 95% confidence interval for a purely random classifier's ROC-AUC spans `[0.428, 0.572]`.

## 7. Operational Considerations & Maintenance
* **Feature Order Contract:** `XGBClassifier` strictly validates column ordering. The serving layer dynamically aligns incoming feature vectors using the loaded model's `booster.feature_names` (or `feature_names_in_` for scikit-learn models).
* **Monitoring & Drift Detection:** Feature distributions are tracked with PSI and KS-test against the training baseline (`monitoring/drift.py`), alongside live operational latency (`p95`/`p99`) via Prometheus and prediction entropy in SQLite. High-cardinality frequency features (`src_ip_freq`, `dst_ip_freq`) exhibit expected unseen-entity frequency shift across chronological windows.
* **Retraining & Promotion Policy:** Automated retraining (`retraining/pipeline.py`) evaluates candidates against `@production` on validation PR-AUC with an idempotent SQLite ledger (`idempotency_key`). Candidates beating `@production` by `> 1%` are promoted **only to `@staging`**; promotion to `@production` requires explicit human approval (or a `v*` release tag in GitHub Actions) and statistical/latency verification.
* **Rollback Strategy:** Immediate zero-retraining rollback is supported via `models.registry.rollback_model(target_version)` by reassigning the `@production` alias in MLflow.