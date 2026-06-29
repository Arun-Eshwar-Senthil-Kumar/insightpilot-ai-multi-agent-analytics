"""
utils/database_utils.py
Low-level SQLite helper functions used by SQL Agent and other components.
"""

import sqlite3
import os
import pandas as pd


def get_connection(db_path: str) -> sqlite3.Connection:
    """
    Open and return a SQLite connection.
    Raises FileNotFoundError if the database does not exist.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Database not found at '{db_path}'. "
            "Please run: python create_database.py"
        )
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # allows column-name access
    return conn


def check_database_exists(db_path: str) -> bool:
    """Return True if the SQLite database file exists and is non-empty."""
    return os.path.exists(db_path) and os.path.getsize(db_path) > 0


def get_table_row_count(db_path: str, table_name: str) -> int:
    """
    Return the number of rows in the given table.
    Returns 0 on any error.
    """
    try:
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")   # noqa: S608 – internal use only
        count = cursor.fetchone()[0]
        conn.close()
        return count
    except Exception:
        return 0


def get_unique_values(db_path: str, table_name: str, column_name: str) -> list:
    """
    Return a sorted list of distinct non-null values for a given column.
    Returns [] on any error.
    """
    try:
        conn = get_connection(db_path)
        query = f"SELECT DISTINCT {column_name} FROM {table_name} WHERE {column_name} IS NOT NULL ORDER BY {column_name}"  # noqa: S608
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df[column_name].tolist()
    except Exception:
        return []


def run_query(db_path: str, query: str, params: tuple = ()) -> pd.DataFrame:
    """
    Execute a parameterised SELECT query and return results as a DataFrame.
    Returns an empty DataFrame on error.
    """
    try:
        conn = get_connection(db_path)
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
    except Exception as exc:
        print(f"[database_utils] run_query error: {exc}")
        return pd.DataFrame()
