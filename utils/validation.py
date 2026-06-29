"""
utils/validation.py
DataFrame and input validation helpers for the InsightPilot AI platform.
"""

import pandas as pd
from typing import List, Tuple


def is_empty_dataframe(df) -> bool:
    """Return True if df is None, not a DataFrame, or has no rows."""
    if df is None:
        return True
    if not isinstance(df, pd.DataFrame):
        return True
    return df.empty


def validate_dataframe(df, required_columns: List[str] = None) -> Tuple[bool, str]:
    """
    Check that:
      1. df is a non-empty DataFrame.
      2. All required columns are present.

    Returns (is_valid: bool, message: str).
    """
    if is_empty_dataframe(df):
        return False, "DataFrame is empty or None."

    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            return False, f"Missing required columns: {missing}"

    return True, "OK"


def ensure_required_columns(df: pd.DataFrame, required_columns: List[str]) -> pd.DataFrame:
    """
    Add any missing required columns with NaN values so downstream
    code doesn't crash on KeyError.
    """
    for col in required_columns:
        if col not in df.columns:
            df[col] = None
    return df


def safe_get_column(df: pd.DataFrame, column: str, default=None):
    """
    Safely retrieve a column from a DataFrame.
    Returns a Series or the default value if the column is missing.
    """
    if is_empty_dataframe(df):
        return default
    if column not in df.columns:
        return default
    return df[column]


def coerce_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Convert listed columns to numeric, coercing errors to NaN,
    then fill NaN with 0.
    """
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df
