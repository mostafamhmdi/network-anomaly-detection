"""Cleaning and quarantine utilities for raw network logs."""


from datetime import datetime, timezone
import hashlib
import ipaddress
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REJECTION_REASONS = (
    "INVALID_TIMESTAMP",
    "TIMESTAMP_OUT_OF_RANGE",
    "MISSING_REQUIRED_FIELD",
    "INVALID_IP",
    "INVALID_PORT",
    "NEGATIVE_BYTES",
    "DUPLICATE_RECORD",
)

MIN_VALID_TIMESTAMP = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
MAX_VALID_TIMESTAMP = pd.Timestamp("2024-12-31 23:59:59", tz="UTC")
DEFAULT_MAX_INVALID_TS_RATE = 0.05


def compute_file_hash(path: Path) -> str:
    """Return a stable SHA-256 batch identity for the input file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_timestamp(value: Any) -> pd.Timestamp:
    """Parse a strict UTC timestamp (YYYY-MM-DD HH:MM:SS); return pd.NaT if invalid."""
    if value is None or pd.isna(value):
        return pd.NaT
    if isinstance(value, (pd.Timestamp, datetime)):
        ts = pd.Timestamp(value)
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

    text = str(value).strip()
    if not text:
        return pd.NaT
    try:
        dt = datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return pd.Timestamp(dt)
    except ValueError:
        return pd.NaT


def validate_ip(value: Any) -> bool:
    """Return True if value is a valid IPv4 address."""
    if value is None or pd.isna(value):
        return False
    text = str(value).strip()
    if not text:
        return False
    try:
        ipaddress.IPv4Address(text)
        return True
    except ValueError:
        return False


def validate_port(value: Any) -> bool:
    """Return True if value is an integer port in [1, 65535]."""
    if value is None or isinstance(value, bool) or pd.isna(value):
        return False
    text = str(value).strip()
    if not text:
        return False
    try:
        num = float(text)
        if not np.isfinite(num) or not num.is_integer():
            return False
        port = int(num)
        return 1 <= port <= 65535
    except (ValueError, OverflowError):
        return False


def clean_network_logs(
    df: pd.DataFrame,
    batch_id: str,
    max_invalid_ts_rate: float | None = DEFAULT_MAX_INVALID_TS_RATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(clean_df, quarantine_df)`` after applying the cleaning policy.

    Raises:
        ValueError: If ``max_invalid_ts_rate`` is set and the invalid/out-of-range
            timestamp rate exceeds it (data contract pipeline stop condition).
    """
    work = df.copy()
    work["source_record_id"] = np.arange(len(work), dtype=np.int64)
    work["batch_id"] = str(batch_id)

    str_cols = ("timestamp", "src_ip", "dst_ip", "protocol", "status", "label", "anomaly_type")
    for col in str_cols:
        if col in work.columns:
            work[col] = work[col].where(work[col].notna(), "").astype(str).str.strip()

    # 1. Strict UTC timestamp parsing and range validation (2024 inclusive)
    work["event_timestamp"] = work["timestamp"].map(parse_timestamp)
    invalid_ts = work["event_timestamp"].isna()
    oor_ts = (~invalid_ts) & (
        (work["event_timestamp"] < MIN_VALID_TIMESTAMP)
        | (work["event_timestamp"] > MAX_VALID_TIMESTAMP)
    )

    if max_invalid_ts_rate is not None and len(work) > 0:
        bad_ts_rate = float((invalid_ts | oor_ts).mean())
        if bad_ts_rate > max_invalid_ts_rate:
            raise ValueError(
                f"Pipeline stopped: invalid/out-of-range timestamp rate {bad_ts_rate:.2%} "
                f"exceeds threshold {max_invalid_ts_rate:.0%}."
            )

    reasons = pd.Series(pd.NA, index=work.index, dtype="object")
    reasons = reasons.mask(reasons.isna() & invalid_ts, "INVALID_TIMESTAMP")
    reasons = reasons.mask(reasons.isna() & oor_ts, "TIMESTAMP_OUT_OF_RANGE")

    # 2. Required IP fields presence and IPv4 validation
    missing_ip = (work["src_ip"] == "") | (work["dst_ip"] == "")
    reasons = reasons.mask(reasons.isna() & missing_ip, "MISSING_REQUIRED_FIELD")

    invalid_ip = (~work["src_ip"].map(validate_ip)) | (~work["dst_ip"].map(validate_ip))
    reasons = reasons.mask(reasons.isna() & invalid_ip, "INVALID_IP")

    # 3. Port validation (1..65535; ICMP numeric ports preserved per dataset contract)
    invalid_port = ~work["port"].map(validate_port)
    reasons = reasons.mask(reasons.isna() & invalid_port, "INVALID_PORT")

    # 4. Bytes validation (negative -> quarantine; missing -> batch median imputation)
    bytes_raw = work["bytes"].where(work["bytes"].notna(), "").astype(str).str.strip()
    bytes_num = pd.to_numeric(bytes_raw.replace("", np.nan), errors="coerce")
    neg_bytes = bytes_num < 0
    reasons = reasons.mask(reasons.isna() & neg_bytes, "NEGATIVE_BYTES")

    # 5. Deterministic deduplication on composite key: timestamp + src_ip + dst_ip + port
    valid_mask = reasons.isna()
    if valid_mask.any():
        dedup_keys = pd.DataFrame(
            {
                "event_timestamp": work.loc[valid_mask, "event_timestamp"],
                "src_ip": work.loc[valid_mask, "src_ip"],
                "dst_ip": work.loc[valid_mask, "dst_ip"],
                "port_int": work.loc[valid_mask, "port"].astype(float).astype(int),
            },
            index=work.index[valid_mask],
        )
        dup_indices = dedup_keys.index[
            dedup_keys.duplicated(
                subset=["event_timestamp", "src_ip", "dst_ip", "port_int"],
                keep="first",
            )
        ]
        reasons.loc[dup_indices] = "DUPLICATE_RECORD"

    # 6. Split clean and quarantine frames
    clean_df = work.loc[reasons.isna()].copy()
    quarantine_df = work.loc[reasons.notna()].copy()
    quarantine_df["rejection_reason"] = reasons.loc[reasons.notna()]

    # 7. Type normalization and allowed imputations on clean_df
    if len(clean_df) > 0:
        clean_df["port"] = clean_df["port"].astype(float).astype(int)
        clean_bytes_raw = (
            clean_df["bytes"].where(clean_df["bytes"].notna(), "").astype(str).str.strip()
        )
        clean_bytes = pd.to_numeric(clean_bytes_raw.replace("", np.nan), errors="coerce")
        batch_median = float(clean_bytes.median()) if clean_bytes.notna().any() else 0.0
        clean_df["bytes_clean"] = clean_bytes.fillna(batch_median).astype(float)
    else:
        clean_df["port"] = pd.Series(dtype="int64")
        clean_df["bytes_clean"] = pd.Series(dtype="float64")

    if "status" in clean_df.columns:
        clean_df["status"] = clean_df["status"].replace("", "UNKNOWN")
    if "protocol" in clean_df.columns:
        clean_df["protocol"] = clean_df["protocol"].replace("", "UNKNOWN")

    return clean_df.reset_index(drop=True), quarantine_df.reset_index(drop=True)