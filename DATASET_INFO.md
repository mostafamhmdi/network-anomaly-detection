# ML Engineer Assignment - Dataset Info

## File: `network_logs_dirty.csv`
- **Records**: 10,300 (including ~288 duplicates)
- **Columns**: 9 (timestamp, src_ip, dst_ip, port, bytes, protocol, status, label, anomaly_type)
- **Target**: `label` (benign vs malicious ~5-10% malicious)
- **Anomaly types**: port_scan, ddos, brute_force, data_exfil

## Data Quality Issues (must handle)
- ~2.8% duplicate records (by timestamp + src_ip + dst_ip + port)
- ~1.8% invalid timestamps
- ~1.0% out-of-range timestamps (outside 2024)
- ~1.6% invalid IPs
- ~1.2% invalid ports
- ~0.5% negative bytes
- ~2.3% NULL status
- ~4.4% missing values across columns

## Provided Files
- `network_logs_dirty.csv` — raw data (included in this package; do not commit it to the submission repo)
- `DATA_DICTIONARY.md` — schema, cleaning rules, allowed ranges

## Recommended Approach
1. Implement the cleaning rules in `data/cleaning.py` (the starter file is a stub)
2. Apply cleaning rules (quarantine invalid, impute bytes with median, etc.)
3. Use cleaned data for feature engineering
4. Temporal split: train on Jan-Aug 2024, validate on Sep-Oct, test on Nov-Dec