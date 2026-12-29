# System Design: Network Anomaly Detection at Scale

The current repository runs on a single host using Parquet files, SQLite (`monitoring/metrics.db`), MLflow, and one FastAPI service (`8.28 ms` end-to-end p99 on ~9.4K cleaned records). Scaling this to production network traffic requires replacing local file/SQLite bottlenecks while keeping the same leakage, quarantine, and promotion guarantees.

---

## 1. Scaling to 1B+ Events/Day

At 1B events/day, average throughput is ~11.6K events/sec, with spikes easily reaching 50K-100K events/sec during scans or DDoS bursts (~300-500 GB/day raw). Pandas and single-node Parquet stop scaling well before 10M rows.

* **Ingestion & Cleaning:** Replace batch CSV reads with **Kafka** partitioned by `src_ip` so per-IP state stays local to each consumer. Port `data/cleaning.py` into a stateless **Apache Flink** job that routes valid logs to `network-logs-clean` and malformed records to a dead-letter topic (`network-logs-quarantine`). Keep the >5% invalid-timestamp circuit breaker using a sliding windowed counter that alerts and pauses downstream promotion.
* **Feature Computation:** Split the 36 features into stateless vs. stateful paths. Stateless transforms (`port`, `log_bytes`, `proto_port_mismatch`, cyclical time) run inline. Rolling windows (`5min` and `1H` per `src_ip`) run in Flink with RocksDB state backends, writing dual outputs: latest counters to **Redis Cluster** (online store) and partitioned **Iceberg/Delta** tables on S3 (offline training store). Our local drift tests showed that static train-fitted IP frequency maps (`src_ip_freq`, `dst_ip_freq`) drift immediately on new IPs; at scale, replace static maps with sliding 24h **Count-Min Sketches** or rolling frequency counters.
* **Training:** Keep 100% of labeled malicious events and downsample benign traffic (e.g., 5-10% stratified by hour) so training fits in memory, then correct predicted probabilities with prior-shift calibration. Run distributed **XGBoost on Ray** (or Spark) directly on partitioned Iceberg tables.
* **Inference:** Move from a single FastAPI container to stateless horizontally autoscaled scoring pods backed by Kafka/gRPC, with prediction logging decoupled onto an async `predictions` topic instead of SQLite.

---

## 2. Real-Time Streaming Inference & Latency Budget

Our local FastAPI path hits `8.28 ms` p99 on one request (`0.55 ms` inside `booster.inplace_predict`, the rest in Python/JSON/HTTP). Reaching `<10 ms` p99 at 100K req/s requires removing Python from the hot path:

* **Model Runtime:** Compile the XGBoost model with **Treelite** (or **ONNX Runtime**) and serve behind a **C++/Rust gRPC service** or NVIDIA Triton (FIL backend).
* **Online Feature Reads:** Co-locate scoring pods with a sharded **Redis** cluster using pipelined `HMGET` with a strict timeout (2.5 ms). If Redis times out, fall back to cached medians/`UNKNOWN` defaults rather than returning 5xx errors.
* **Async Observability:** Emit prediction logs and telemetry non-blocking to Kafka so storage latency never touches the scoring path.

**Target 10 ms p99 Latency Budget (Single Event):**

| Stage | Budget | Notes |
|---|---:|---|
| Load balancer + gRPC transport | 1.5 ms | Persistent HTTP/2 connections, protobuf payload |
| Auth & schema validation | 0.5 ms | Zero-copy protobuf validation |
| Online feature lookup (`5min`/`1H` state) | 2.5 ms | Pipelined Redis `HMGET` in same AZ (fallback on timeout) |
| Stateless feature assembly | 0.5 ms | Inline bit/numeric ops in C++/Rust |
| Model scoring (XGBoost via Treelite/FIL) | 0.8 ms | Matches our `0.55 ms` raw model benchmark |
| Async Kafka emit + response serialization | 1.2 ms | Fire-and-forget producer buffer |
| **Tail / GC / jitter headroom** | **3.0 ms** | Absorbs network spikes |
| **Total p99** | **10.0 ms** | |

---

## 3. Late-Arriving Data

Network collectors and edge firewalls frequently buffer logs during brief outages, causing events to arrive minutes or hours after their `event_time`.

* **Watermarks:** Configure Flink with **event-time processing** and bounded-out-of-orderness watermarks (e.g., 2-5 minutes grace period). Events arriving within the watermark update open `5min`/`1H` windows normally before results are emitted.
* **Handling Very Late Events:** Route events arriving past the watermark (up to a 24-hour cutoff) to a **side-output topic** (`network-logs-late`) instead of dropping them silently. They still pass through cleaning/quarantine and land in the raw/staging Iceberg partition matching their original `event_date`.
* **Backfill & Replay:** When late volume crosses a threshold (or on a scheduled nightly pass), trigger an idempotent replay job over only the affected hourly partitions. Deduplication relies on the same composite key (`timestamp + src_ip + dst_ip + port`), so replaying a partition never creates duplicate clean rows or inflated rolling counts.
* **Publishing Corrected Results:** Never mutate historical real-time alerts in place. Instead:
  1. Offline daily aggregates (`mart_daily_network_stats`) are updated via deterministic upsert on `(event_date, src_ip)`.
  2. Re-scored late alerts are published as new append-only events carrying a `correction_of_event_id` and `scoring_run_id` so downstream SIEM tools and auditors see both the original real-time decision and the revised score.

---

## 4. Trade-Offs, Failure Modes & Future Work

### Key Trade-Offs Made
* **XGBoost v1 vs. Tuned RandomForest:** A 40-config RF search gave `+0.0010` higher validation PR-AUC, but a 1,000-iteration Paired Bootstrap showed no real difference (`p = 0.9760`). Keeping `XGBoost v1` traded a negligible noise delta for **4x lower overfitting** (`0.0543` vs. `0.2346` train-val gap) and **50x faster single-row scoring** (`0.55 ms` vs. `27.60 ms`).
* **Local Simplicity vs. Production Stack:** Using SQLite + Parquet kept the repo reproducible on one machine with zero cloud dependencies, at the cost of single-writer concurrency and no true streaming state.
* **Human-in-the-Loop Promotion:** Automated retraining promotes winners only to `@staging` (`>1%` PR-AUC gate). This slows deployment slightly, but prevents noisy validation gains or drift feedback loops from pushing bad models into `@production`.
* **Class Imbalance (`scale_pos_weight`):** Weighting the minority class (~4.86%) preserves recall but shifts raw scores around `0.50` (~36% alert rate at default cutoff), requiring operational threshold tuning (exposed in the Streamlit simulator).

### Main Failure Modes & Mitigations
* **Feature Store / Redis Timeout:** Degrade gracefully to median/`UNKNOWN` values, tag the prediction as `degraded=true`, and fire a Prometheus alert rather than blocking traffic.
* **Schema or Protocol Changes:** New protocols/ports map safely to `UNKNOWN` in inference while PSI/KS drift checks alert operators to retrain encoders.
* **Training-Serving Skew on Rolling Features:** Currently online single-row API calls lack live historical `5min`/`1H` state unless synced with a streaming store; mitigated in production by sharing Flink-computed features across both online Redis and offline Iceberg.
* **Model Degradation in Production:** Detected via concept drift (PR-AUC drop or entropy spike) and mitigated immediately with zero-retraining alias rollback (`models.registry.rollback_model`).

### What I Would Change With More Time
1. **Probability Calibration:** Fit isotonic/Platt calibration on a dedicated calibration split once trained on signal-bearing production traffic so scores map directly to true incident probabilities.
2. **Real Online Feature Store:** Wire Feast + Redis for `5min`/`1H` aggregations to eliminate online/offline feature skew completely.
3. **Shadow / Canary Deployments:** Score live traffic in shadow mode with `@staging` before flipping `@production`, verifying real latency and score distribution before cutover.

---

## 5. Governance & Multi-Tenancy Notes

* **Audit Trail & Explainability:** Log `request_id`, `model_version`, `feature_schema_version`, and a snapshot/hash of input features to append-only storage (S3 Object Lock + ClickHouse), linked to MLflow's Git SHA and `training_data_hash` for full reproducibility. Run **TreeSHAP asynchronously** only on high-risk alerts (top 1-5%) to explain detections for SOC analysts/auditors without adding latency to benign traffic.
* **Multi-Tenancy:** Isolate data with per-tenant Kafka keys, Redis key prefixes (`{tenant_id}:{src_ip}`), S3 prefixes with tenant KMS keys, and tenant-fitted encoders. Use a two-tier model setup: a shared anonymized behavioral base model (with per-tenant thresholds) for cold-start customers, and dedicated MLflow models (`anomaly-detector-{tenant_id}`) with per-tenant rate limits and namespaces for enterprise customers.