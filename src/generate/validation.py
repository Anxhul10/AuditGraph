"""Input checks shared by the generator modules. Each raises a clear exception."""

from collections.abc import Iterable

import numpy as np
import pandas as pd


def require_generator(rng: object) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")


def require_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def require_table(
    frame: pd.DataFrame,
    table_name: str,
    id_column: str,
    required_columns: Iterable[str],
    *,
    min_rows: int = 0,
) -> None:
    """Check that ``frame`` has the columns, row count and unique non-null IDs expected."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{table_name} must be a pandas DataFrame, got {type(frame).__name__}")

    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")
    if len(frame) < min_rows:
        raise ValueError(f"{table_name} must contain at least {min_rows} rows, got {len(frame)}")

    required_values = frame[list(required_columns)]
    columns_with_nulls = required_values.columns[required_values.isna().any()].tolist()
    if columns_with_nulls:
        raise ValueError(f"{table_name} has missing values in columns: {columns_with_nulls}")
    if frame[id_column].duplicated().any():
        raise ValueError(f"{table_name} contains duplicate {id_column} values")
