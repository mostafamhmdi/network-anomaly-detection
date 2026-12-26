"""Feature engineering utilities (starter).

Implement the features, encoders, temporal split, and feature persistence.
No implementation is provided intentionally.
"""

import pandas as pd

FEATURE_SCHEMA_VERSION = "1.0.0"


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError("Implement temporal features")


def create_frequency_features(df: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError("Implement frequency features")


def create_rolling_features(df: pd.DataFrame, windows=None, groupby_col="src_ip",
                            value_col="bytes_clean", time_col="event_timestamp") -> pd.DataFrame:
    raise NotImplementedError("Implement rolling-window features")


def create_connection_features(df: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError("Implement behavioral features")


def encode_categorical(df: pd.DataFrame, cols=None, encoders=None, fit=False):
    raise NotImplementedError("Implement categorical encoding")


def prepare_target(df: pd.DataFrame, target_col: str = "label") -> pd.DataFrame:
    raise NotImplementedError("Implement target preparation")


def temporal_split(df: pd.DataFrame, time_col: str = "event_timestamp",
                   train_frac: float = 0.7, val_frac: float = 0.15):
    raise NotImplementedError("Implement a leakage-free temporal split")


def build_feature_pipeline(clean_df: pd.DataFrame, fit_encoders: bool = True, encoders=None) -> dict:
    raise NotImplementedError("Implement the end-to-end feature pipeline")


def save_features(output_dir, feature_data: dict) -> None:
    raise NotImplementedError("Implement feature persistence")
