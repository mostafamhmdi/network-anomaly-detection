# Model Card: Network Anomaly Detector (`network-anomaly-detector`)

## 1. Model Details
* **Model Name:** `network-anomaly-detector`
* **Registry Version / Alias:** Version `1` (`@production`, `@staging`)
* **MLflow Run ID:** `1340fc9decc242b5a7b40fe600ee1a42` (`v1_xgb_all_36`)
* **Model Family:** Gradient Boosted Decision Trees (`XGBClassifier`)
* **Feature Schema:** `F_all` — 36 leakage-free numeric features (`F1_raw` + `F2_context` + `F3_behavior_only`)
* **Key Hyperparameters:** `n_estimators=300` (with `early_stopping_rounds=25` on `aucpr`), `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, auto-computed `scale_pos_weight ≈ 19.6`
* **Tracking & Registry:** MLflow 3.x (SQLite backend + `mlflow.xgboost` flavor with enforced input/output signature)

## 2. Intended Use & Out-of-Scope Applications
* **Primary Intended Use:** End-to-end MLOps reference system demonstrating leakage-free feature engineering, experiment tracking, model registry lifecycle (`Staging` → `Production` / `Rollback`), low-latency scoring, and drift monitoring on network traffic logs.
* **Operational Role:** Risk scoring and alert prioritization (ranking suspicious flows via continuous anomaly probability scores).
* **Out-of-Scope / Prohibited Use:** **Must not be used for automated firewall blocking or live security enforcement** while trained on the provided synthetic dataset, as statistical validation proves the dataset lacks real predictive signal (see Section 5).

## 3. Training & Evaluation Data
* **Source Dataset:** `network_logs_dirty.csv` — `10,300` raw records across `9` columns.
* **Data Quality & Quarantine (`data/cleaning.py`):**
  * **Clean Records:** `9,382` (`456` malicious, `4.86%` positive rate)
  * **Quarantined Records:** `918` (malformed/out-of-2024 timestamps, invalid IPv4/ports, negative bytes, composite-key duplicates)
* **Temporal Splits (Zero Leakage):** Chronologically ordered split to prevent future data leakage; all frequency tables, target encodings, medians, and label encoders are fitted strictly on `train`:
  * **Train:** `6,567` rows (`319` malicious — `4.86%`)
  * **Validation:** `1,407` rows (`64` malicious — `4.55%`)
  * **Test:** `1,408` rows (`73` malicious — `5.18%`)
* **Feature Groups (36 features total):**
  * `F1_raw` (6): port, byte volume (`bytes_clean`, `log_bytes`), encoded protocol, status, IANA port category.
  * `F2_context` (23): `F1_raw` + cyclical/calendar time features, IP privacy/direction flags, train-fitted IP/port/subnet frequencies, smoothed target encodings.
  * `F3_behavior_only` (13): protocol-port mismatch, error flags, time since last connection, backward-only rolling aggregations (`5min` and `1H`).

## 4. Evaluation Results & Ablation Study
Because the target is heavily imbalanced (~4.86% malicious), **PR-AUC** is used as the primary selection metric alongside ROC-AUC, F1, and Recall. Nine runs were logged in MLflow, including constant baseline rules (`always_0`, `always_1`), an unsupervised baseline (`Isolation Forest`), linear/tree supervised models, and greedy forward feature selection:

| Model Run | Feature Set | # Features | Val ROC-AUC | Val PR-AUC | Val F1 | Val Recall | Test PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `always_0` | `F1_raw` | 6 | 0.5000 | 0.0455 | 0.0000 | 0.0000 | 0.0518 |
| `always_1` | `F1_raw` | 6 | 0.5000 | 0.0455 | 0.0870 | 1.0000 | 0.0518 |
| `isoforest_F2` | `F2_context` | 23 | 0.4796 | 0.0511 | 0.0310 | 0.0312 | 0.0448 |
| `logreg_F1` | `F1_raw` | 6 | 0.4902 | 0.0439 | 0.0786 | 0.4844 | 0.0477 |
| `rf_F2` | `F2_context` | 23 | 0.5531 | 0.0546 | 0.1006 | 0.4062 | 0.0507 |
| `xgb_F2` | `F2_context` | 23 | 0.5633 | 0.0546 | 0.1073 | 0.4688 | 0.0486 |
| `xgb_F3_only` | `F3_behavior_only` | 13 | 0.5462 | 0.0526 | 0.0921 | 0.4844 | 0.0570 |
| **`xgb_all_36` (Promoted)** | **`F_all`** | **36** | **0.5401** | **0.0568** | **0.0928** | **0.3750** | **0.0516** |
| `xgb_forward_sel` | `F_selected` | ≤12 | 0.5734 | 0.0650 | 0.0942 | 0.4688 | 0.0509 |

### Selection Rationale
* Although `xgb_forward_sel` achieved the highest `val_pr_auc` (`0.0650`), its performance dropped to baseline on the unseen test set (`0.0509`), confirming **validation selection bias**.
* `xgb_all_36` (`Version 1`) was promoted to `@production` as the cleanest engineering candidate: it avoids greedy selection overfitting while maintaining full 36-feature schema compatibility with the feature store, inference API, and drift monitor.

### Diagnostic Figures
*(Exported from EDA notebook and MLflow Artifacts into `models/figures/`)*

![Statistical Independence Tests](figures/statistical_pvalues.png)
![Forward Selection Ceiling Curve](figures/forward_selection_curve.png)
![Validation PR Curve](figures/val_pr_curve.png)
![Test PR Curve](figures/test_pr_curve.png)

## 5. Limitations, Statistical Evidence & Bias Analysis
Rigorous statistical testing was conducted on the `9,382` clean records to verify why all model families converge to baseline random performance (`PR-AUC ≈ 0.05`, `ROC-AUC ≈ 0.50`):

1. **Univariate Independence (15 Tests):** Two-sample KS tests and Mann-Whitney U tests on continuous variables (`bytes_clean`, `port`, `hour`) and Chi-Square tests on categorical variables (`protocol`, `status`, `port_category`, `traffic_direction`, `day_of_week`, `month`, `src_first_octet`) yielded **zero significant features** (`min p = 0.1006`; all Bonferroni-adjusted `p = 1.0000`).
2. **No Non-Linear / Multivariate Signal:** A 3-fold `StratifiedKFold` permutation test (`HistGradientBoostingClassifier`) produced an observed ROC-AUC of **`0.5145`** vs. shuffled-label null **`0.4960 ± 0.0170`** (`p = 0.1935`), confirming no hidden non-linear interactions exist.
3. **Not Caused by Temporal Drift:** Lag-1 and Lag-2 target autocorrelations are `-0.0050`. A randomized split sanity check on XGBoost yielded `Train AUC = 0.7095`, `Val AUC = 0.4908`, `Test AUC = 0.5546` — proving the train-to-val drop is pure memorization of noise rather than concept drift.
4. **Synthetic Label Generation Artifact:** Cross-tabulating `label` against `anomaly_type` (`Chi-Square p = 0.4663`) shows `443 / 456` malicious rows have an empty `anomaly_type`, whereas `352` benign rows carry attack labels (`brute_force`, `ddos`, `port_scan`, `data_exfil`), demonstrating independent random sampling of labels in the synthetic data generator.
5. **High Variance on Small Splits:** With only `64` malicious events in `val` and `73` in `test`, the 95% confidence interval for a purely random classifier's ROC-AUC spans `[0.428, 0.572]`.

## 6. Operational Considerations & Maintenance
* **Feature Order Contract:** `XGBClassifier` strictly validates column ordering. The serving layer must align incoming feature DataFrames dynamically using the loaded model's `booster.feature_names` (or `feature_names_in_` for scikit-learn models).
* **Retraining & Promotion Policy:** New candidate models trained on updated traffic batches must first be registered and tagged `@staging`, evaluated against `@production` on validation PR-AUC and latency checks, and only promoted if improvement thresholds are met.
* **Rollback Strategy:** Immediate zero-retraining rollback is supported via `models.registry.rollback_model(target_version)` by reassigning the `@production` alias in MLflow.