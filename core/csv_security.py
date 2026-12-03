"""CSV Formula Injection (Spreadsheet CWE-1236) neutralization utilities.

Untrusted string cells exported to CSV are sanitized by prepending a single
apostrophe (``'``) whenever the string, after stripping leading Unicode
whitespace and ASCII/C1 control characters, begins with ``=``, ``+``, ``-``,
or ``@``.

Design properties:
  - Numeric columns and non-string numeric scalars (including negative numbers)
    are never modified or converted to strings.
  - Original in-memory DataFrames are never mutated.
  - Escaping is idempotent (already prefixed values are not double-prefixed).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

_DANGEROUS_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@")


def _strip_leading_ws_and_control(text: str) -> str:
    """Strip leading whitespace and C0/C1 control characters before prefix inspection."""
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        code = ord(ch)
        if ch.isspace() or code < 32 or code == 127 or (0x80 <= code <= 0x9F):
            idx += 1
        else:
            break
    return text[idx:]


def is_formula_injection_risk(value: Any) -> bool:
    """Return True if ``value`` is a string starting with an unsafe formula prefix.

    Checks for leading ``=``, ``+``, ``-``, or ``@`` after bypassing any leading
    whitespace or control characters. Non-string values (ints, floats, booleans,
    ``None``) always return False.
    """
    if not isinstance(value, str):
        return False
    stripped = _strip_leading_ws_and_control(value)
    return bool(stripped) and stripped[0] in _DANGEROUS_PREFIXES


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize formula-injection payloads in untrusted string cells idempotently.

    Non-string values (including negative ints/floats, NaNs, and None) are
    returned unchanged. Already-prefixed values starting with ``'`` do not match
    dangerous prefixes after stripping and therefore are not double-sanitized.
    """
    if not isinstance(value, str):
        return value
    if is_formula_injection_risk(value):
        return f"'{value}"
    return value


def sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sanitized copy of ``df`` safe for CSV export without mutating input.

    Only untrusted string values (and string column headers) are inspected and
    prefixed with ``'`` when dangerous. Numeric, boolean, and datetime columns
    preserve their exact dtypes and values, including negative numbers.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    safe_df = df.copy(deep=True)
    if len(safe_df.columns) == 0:
        return safe_df

    sanitized_columns: list[Any] = [
        sanitize_csv_cell(col) if isinstance(col, str) else col
        for col in safe_df.columns
    ]
    safe_df.columns = sanitized_columns

    for idx in range(len(safe_df.columns)):
        col_series = safe_df.iloc[:, idx]
        dtype = col_series.dtype
        if (
            pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_datetime64_any_dtype(dtype)
        ):
            continue

        if isinstance(dtype, pd.CategoricalDtype):
            sanitized_categories = [
                sanitize_csv_cell(cat) if isinstance(cat, str) else cat
                for cat in col_series.cat.categories
            ]
            # Avoid duplicate category error if e.g. both "=1" and "'=1" exist
            if len(set(sanitized_categories)) == len(sanitized_categories):
                safe_df.iloc[:, idx] = col_series.cat.rename_categories(sanitized_categories)
            else:
                safe_df.iloc[:, idx] = col_series.astype(object).map(sanitize_csv_cell)
        else:
            safe_df.iloc[:, idx] = col_series.map(sanitize_csv_cell)

    return safe_df


def dataframe_to_safe_csv_bytes(
    df: pd.DataFrame,
    *,
    index: bool = False,
    encoding: str = "utf-8",
) -> bytes:
    """Serialize ``df`` to UTF-8 CSV bytes with spreadsheet formula injection protection."""
    safe_df = sanitize_csv_dataframe(df)
    return safe_df.to_csv(index=index).encode(encoding)
