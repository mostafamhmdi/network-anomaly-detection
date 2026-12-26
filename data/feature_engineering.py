"""Feature engineering utilities for network anomaly detection."""

import ipaddress
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

FEATURE_SCHEMA_VERSION = "1.0.0"

STANDARD_PROTOCOL_PORTS: dict[str, set[int]] = {
    "HTTP": {80, 8080, 8000},
    "HTTPS": {443, 8443},
    "SSH": {22},
    "FTP": {20, 21},
    "DNS": {53},
}

DEFAULT_ROLLING_WINDOWS = ("5min", "1H")
DEFAULT_CATEGORICAL_COLS = ("protocol", "status", "port_category")
DEFAULT_FREQ_COLS = ("src_ip", "dst_ip", "port", "src_subnet_16", "dst_subnet_16")
DEFAULT_TARGET_ENC_COLS = ("protocol", "status", "port_category")

FEATURE_COLUMNS: list[str] = [
    "port",
    "bytes_clean",
    "log_bytes",
    "is_error_event",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "hour_sin",
    "hour_cos",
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
    "src_is_private",
    "dst_is_private",
    "is_internal_traffic",
    "proto_port_mismatch",
    "src_ip_freq",
    "dst_ip_freq",
    "port_freq",
    "src_subnet_16_freq",
    "dst_subnet_16_freq",
    "protocol_target_enc",
    "status_target_enc",
    "port_category_target_enc",
    "protocol_encoded",
    "status_encoded",
    "port_category_encoded",
]


def _is_private_ip(ip_str: Any) -> int:
    try:
        return int(ipaddress.ip_address(str(ip_str).strip()).is_private)
    except ValueError:
        return -1


def _extract_subnet_16(ip_str: Any) -> str:
    parts = str(ip_str).strip().split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else "UNKNOWN"


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract UTC temporal and cyclical hour features."""
    out = df.copy()
    ts = pd.to_datetime(out["event_timestamp"], utc=True)
    out["hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["is_night"] = out["hour"].between(0, 6).astype(int)
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    return out


def create_frequency_features(
    df: pd.DataFrame,
    freq_maps: dict[str, dict[Any, int]] | None = None,
    cols: tuple[str, ...] = DEFAULT_FREQ_COLS,
) -> pd.DataFrame:
    """Create occurrence frequency features (supports pre-fitted train maps)."""
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            continue
        feat_name = f"{col}_freq"
        if freq_maps is not None and col in freq_maps:
            out[feat_name] = out[col].map(freq_maps[col]).fillna(0).astype(int)
        else:
            counts = out[col].value_counts()
            out[feat_name] = out[col].map(counts).fillna(0).astype(int)
    return out


def create_rolling_features(
    df: pd.DataFrame,
    windows: list[str] | tuple[str, ...] | None = None,
    groupby_col: str = "src_ip",
    value_col: str = "bytes_clean",
    time_col: str = "event_timestamp",
) -> pd.DataFrame:
    """Create leakage-free backward rolling window features per entity.

    Preserves exact input row alignment by tracking original row positions.
    """
    if windows is None:
        windows = list(DEFAULT_ROLLING_WINDOWS)

    out = df.copy()
    if len(out) == 0:
        for window in windows:
            out[f"bytes_mean_{window}"] = pd.Series(dtype="float64")
            out[f"bytes_std_{window}"] = pd.Series(dtype="float64")
            out[f"bytes_max_{window}"] = pd.Series(dtype="float64")
            out[f"bytes_sum_{window}"] = pd.Series(dtype="float64")
            out[f"conn_count_{window}"] = pd.Series(dtype="float64")
        return out

    out["_orig_idx"] = np.arange(len(out))
    out[time_col] = pd.to_datetime(out[time_col], utc=True)
    out = out.sort_values([groupby_col, time_col, "_orig_idx"]).reset_index(drop=True)

    for window in windows:
        pandas_window = window.replace("H", "h")
        rolled = (
            out.set_index(time_col)
            .groupby(groupby_col, sort=False)[value_col]
            .rolling(pandas_window)
        )
        out[f"bytes_mean_{window}"] = rolled.mean().to_numpy(dtype=float)
        out[f"bytes_std_{window}"] = rolled.std().fillna(0.0).to_numpy(dtype=float)
        out[f"bytes_max_{window}"] = rolled.max().to_numpy(dtype=float)
        out[f"bytes_sum_{window}"] = rolled.sum().to_numpy(dtype=float)
        out[f"conn_count_{window}"] = rolled.count().to_numpy(dtype=float)

    return out.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)


def create_connection_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create behavioral, network-topology, port-category, and error features."""
    out = df.copy()
    out["_orig_idx"] = np.arange(len(out))
    out["event_timestamp"] = pd.to_datetime(out["event_timestamp"], utc=True)
    out = out.sort_values(["src_ip", "event_timestamp", "_orig_idx"]).reset_index(drop=True)

    # Time since last connection per src_ip (-1.0 for first occurrence)
    time_diff = out.groupby("src_ip")["event_timestamp"].diff().dt.total_seconds()
    out["time_since_last_conn"] = time_diff.fillna(-1.0).astype(float)

    # Volume and error flags (per contract: only TIMEOUT and RESET are error events)
    out["log_bytes"] = np.log1p(out["bytes_clean"].astype(float).clip(lower=0.0))
    status_clean = (
        out["status"].fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
    )
    out["is_error_event"] = status_clean.isin(["TIMEOUT", "RESET"]).astype(int)

    # IP topology & /16 subnet
    out["src_is_private"] = out["src_ip"].map(_is_private_ip).astype(int)
    out["dst_is_private"] = out["dst_ip"].map(_is_private_ip).astype(int)
    out["is_internal_traffic"] = (
        (out["src_is_private"] == 1) & (out["dst_is_private"] == 1)
    ).astype(int)
    out["src_subnet_16"] = out["src_ip"].map(_extract_subnet_16)
    out["dst_subnet_16"] = out["dst_ip"].map(_extract_subnet_16)

    # IANA port category
    out["port_category"] = (
        pd.cut(
            out["port"].astype(int),
            bins=[0, 1023, 49151, 65535],
            labels=["well_known", "registered", "dynamic"],
        )
        .astype(str)
        .replace("nan", "UNKNOWN")
    )

    # Protocol-port mismatch flag
    protocols = out["protocol"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    ports = out["port"].astype(int)
    out["proto_port_mismatch"] = [
        int(port not in STANDARD_PROTOCOL_PORTS[proto])
        if proto in STANDARD_PROTOCOL_PORTS
        else 0
        for proto, port in zip(protocols, ports)
    ]

    return out.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)


def encode_categorical(
    df: pd.DataFrame,
    cols: list[str] | tuple[str, ...] | None = None,
    encoders: dict[str, LabelEncoder] | None = None,
    fit: bool = False,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode categorical columns with graceful UNKNOWN fallback."""
    if cols is None:
        cols = [c for c in DEFAULT_CATEGORICAL_COLS if c in df.columns]

    out = df.copy()
    fitted: dict[str, LabelEncoder] = {} if encoders is None else dict(encoders)

    for col in cols:
        series = out[col].fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
        if fit:
            le = LabelEncoder()
            classes = sorted(set(series.unique()) | {"UNKNOWN"})
            le.fit(classes)
            fitted[col] = le
        else:
            if col not in fitted:
                raise ValueError(f"Encoder for column '{col}' is missing.")
            le = fitted[col]

        known = set(le.classes_)
        fallback = "UNKNOWN" if "UNKNOWN" in known else le.classes_[0]
        safe_series = series.where(series.isin(known), fallback)
        out[f"{col}_encoded"] = le.transform(safe_series).astype(int)

    return out, fitted


def apply_target_encoding(
    df: pd.DataFrame,
    cols: tuple[str, ...] = DEFAULT_TARGET_ENC_COLS,
    target_enc_maps: dict[str, dict[str, float]] | None = None,
    global_mean: float = 0.05,
    fit: bool = False,
    target_col: str = "target",
    smoothing: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]], float]:
    """Apply smoothed target encoding on low-cardinality categorical columns."""
    out = df.copy()
    maps: dict[str, dict[str, float]] = {} if target_enc_maps is None else dict(target_enc_maps)

    if fit:
        global_mean = float(out[target_col].mean()) if len(out) > 0 else global_mean
        for col in cols:
            if col not in out.columns:
                continue
            stats = out.groupby(col)[target_col].agg(["count", "mean"])
            smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (
                stats["count"] + smoothing
            )
            maps[col] = smoothed.to_dict()

    for col in cols:
        if col not in out.columns:
            continue
        col_map = maps.get(col, {})
        out[f"{col}_target_enc"] = out[col].map(col_map).fillna(global_mean).astype(float)

    return out, maps, global_mean


def prepare_target(df: pd.DataFrame, target_col: str = "label") -> pd.DataFrame:
    """Map string labels (benign=0, malicious=1) into integer column 'target'."""
    out = df.copy()
    mapping = {"benign": 0, "malicious": 1}
    normalized = out[target_col].astype(str).str.strip().str.lower()
    out["target"] = normalized.map(mapping)
    if out["target"].isna().any():
        bad = out.loc[out["target"].isna(), target_col].unique().tolist()
        raise ValueError(f"Unexpected values in '{target_col}': {bad}")
    out["target"] = out["target"].astype(int)
    return out


def temporal_split(
    df: pd.DataFrame,
    time_col: str = "event_timestamp",
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically split dataframe into train, val, and test without leakage."""
    if not (0.0 < train_frac < 1.0 and 0.0 <= val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("Invalid split fractions: require train_frac + val_frac < 1.0.")

    ordered = df.sort_values(time_col).reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        ordered.iloc[:train_end].copy().reset_index(drop=True),
        ordered.iloc[train_end:val_end].copy().reset_index(drop=True),
        ordered.iloc[val_end:].copy().reset_index(drop=True),
    )


def build_feature_pipeline(
    clean_df: pd.DataFrame,
    fit_encoders: bool = True,
    encoders: dict[str, LabelEncoder] | None = None,
    artifacts: dict[str, Any] | None = None,
    split: bool = True,
) -> dict[str, Any]:
    """Run the end-to-end leakage-free feature engineering pipeline.

    - Pre-split: temporal, backward rolling, and connection/network features.
    - Post-split (fitted strictly on train): frequency maps, low-cardinality
      smoothed target encoding, and LabelEncoders with UNKNOWN fallback.
    """
    df = create_temporal_features(clean_df)
    df = create_rolling_features(df)
    df = create_connection_features(df)

    has_label = "label" in df.columns and df["label"].astype(str).str.strip().ne("").all()
    if has_label:
        df = prepare_target(df, target_col="label")

    if not split:
        art = artifacts or {}
        freq_maps = art.get("freq_maps")
        target_enc_maps = art.get("target_enc_maps")
        global_mean = float(art.get("global_target_mean", 0.05))

        df = create_frequency_features(df, freq_maps=freq_maps)
        df, _, _ = apply_target_encoding(
            df, target_enc_maps=target_enc_maps, global_mean=global_mean, fit=False
        )
        df, used_encoders = encode_categorical(df, encoders=encoders, fit=fit_encoders)
        return {
            "features": df,
            "encoders": used_encoders,
            "feature_cols": list(FEATURE_COLUMNS),
            "schema_version": FEATURE_SCHEMA_VERSION,
        }

    train_df, val_df, test_df = temporal_split(df)

    # Fit frequency maps strictly on train_df
    if fit_encoders or not artifacts or "freq_maps" not in artifacts:
        freq_maps = {
            col: train_df[col].value_counts().to_dict()
            for col in DEFAULT_FREQ_COLS
            if col in train_df.columns
        }
    else:
        freq_maps = artifacts["freq_maps"]

    train_df = create_frequency_features(train_df, freq_maps=freq_maps)
    val_df = create_frequency_features(val_df, freq_maps=freq_maps)
    test_df = create_frequency_features(test_df, freq_maps=freq_maps)

    # Fit smoothed target encoding strictly on train_df (low-cardinality cols only)
    if fit_encoders and has_label:
        train_df, target_enc_maps, global_mean = apply_target_encoding(
            train_df, fit=True, target_col="target"
        )
    else:
        art = artifacts or {}
        target_enc_maps = art.get("target_enc_maps", {})
        global_mean = float(art.get("global_target_mean", 0.05))
        train_df, _, _ = apply_target_encoding(
            train_df, target_enc_maps=target_enc_maps, global_mean=global_mean, fit=False
        )

    val_df, _, _ = apply_target_encoding(
        val_df, target_enc_maps=target_enc_maps, global_mean=global_mean, fit=False
    )
    test_df, _, _ = apply_target_encoding(
        test_df, target_enc_maps=target_enc_maps, global_mean=global_mean, fit=False
    )

    # Fit LabelEncoders strictly on train_df
    train_df, fitted_encoders = encode_categorical(
        train_df, encoders=encoders, fit=fit_encoders
    )
    val_df, _ = encode_categorical(val_df, encoders=fitted_encoders, fit=False)
    test_df, _ = encode_categorical(test_df, encoders=fitted_encoders, fit=False)

    bytes_median = (
        float(train_df["bytes_clean"].median()) if len(train_df) > 0 else 0.0
    )

    return {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "encoders": fitted_encoders,
        "artifacts": {
            "freq_maps": freq_maps,
            "target_enc_maps": target_enc_maps,
            "global_target_mean": global_mean,
            "bytes_median": bytes_median,
            "feature_cols": list(FEATURE_COLUMNS),
            "schema_version": FEATURE_SCHEMA_VERSION,
        },
        "feature_cols": list(FEATURE_COLUMNS),
        "schema_version": FEATURE_SCHEMA_VERSION,
    }


def save_features(output_dir: str | Path, feature_data: dict[str, Any]) -> None:
    """Persist train/val/test parquets, encoders, artifacts, and schema metadata."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for split_name in ("train", "val", "test"):
        if split_name in feature_data:
            feature_data[split_name].to_parquet(
                out_path / f"{split_name}.parquet", index=False
            )

    if "encoders" in feature_data:
        joblib.dump(feature_data["encoders"], out_path / "encoders.joblib")

    if "artifacts" in feature_data:
        joblib.dump(feature_data["artifacts"], out_path / "feature_artifacts.joblib")

    metadata = {
        "schema_version": feature_data.get("schema_version", FEATURE_SCHEMA_VERSION),
        "feature_cols": feature_data.get("feature_cols", list(FEATURE_COLUMNS)),
        "splits": {
            split_name: int(len(feature_data[split_name]))
            for split_name in ("train", "val", "test")
            if split_name in feature_data
        },
    }
    (out_path / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    from data.cleaning import clean_network_logs, compute_file_hash

    raw_path = Path("network_logs_dirty.csv")
    raw_df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    batch_id = compute_file_hash(raw_path)
    clean_df, quarantine_df = clean_network_logs(raw_df, batch_id)
    feature_data = build_feature_pipeline(clean_df)
    save_features(Path("features"), feature_data)
    print(
        f"Saved features v{FEATURE_SCHEMA_VERSION}: "
        f"clean={len(clean_df)}, quarantine={len(quarantine_df)}, "
        f"train={len(feature_data['train'])}, val={len(feature_data['val'])}, "
        f"test={len(feature_data['test'])}"
    )