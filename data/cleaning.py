"""Cleaning utilities (starter).

Implement the cleaning and quarantine rules required by the task.
No implementation is provided intentionally.
"""

from pathlib import Path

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


def compute_file_hash(path: Path) -> str:
    """Return a stable batch identity for the input file."""
    raise NotImplementedError("Implement batch identity")


def parse_timestamp(value: str):
    """Parse a timestamp as UTC; return a missing marker for invalid input."""
    raise NotImplementedError("Implement strict UTC timestamp parsing")


def validate_ip(value: str) -> bool:
    raise NotImplementedError("Implement IPv4 validation")


def validate_port(value) -> bool:
    raise NotImplementedError("Implement port validation")


def clean_network_logs(df: pd.DataFrame, batch_id: str):
    """Return ``(clean_df, quarantine_df)`` after applying the cleaning policy."""
    raise NotImplementedError("Implement cleaning and quarantine")
