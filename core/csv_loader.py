"""Safe, bounded, dataset-agnostic CSV loader for FraudGuard.

Handles UTF-8 and common fallback encodings, automatic delimiter detection,
empty or malformed files, blank or duplicate headers (without silent Pandas
renaming), mixed data types, missing values, and explicit byte/row resource
limits without mutating or silently truncating user-supplied data.
"""

from __future__ import annotations

import codecs
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MAX_CSV_BYTES: int = 200 * 1024 * 1024  # 200 MB aligned with .streamlit/config.toml
DEFAULT_MAX_CSV_ROWS: int = 500_000
DEFAULT_CHUNK_SIZE: int = 50_000
CANDIDATE_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")
FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class CsvLoadError(ValueError):
    """Raised when safe CSV loading fails in strict raise mode."""


def _compute_bytes_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def _detect_encoding_and_decode(raw_bytes: bytes) -> tuple[str | None, str | None, str | None]:
    """Decode raw CSV bytes cleanly while guarding against binary/corrupted payloads."""
    if not raw_bytes:
        return None, None, "empty_file"

    has_utf16_bom = raw_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    if not has_utf16_bom and b"\x00" in raw_bytes[:8192]:
        return None, None, "binary_or_corrupted_bytes"

    encodings_to_try = ("utf-16",) if has_utf16_bom else FALLBACK_ENCODINGS
    for enc in encodings_to_try:
        try:
            text = raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue

        # Reject heavily corrupted control payloads (ignoring tab, CR, LF)
        sample = text[:4096]
        disallowed_ctrl = sum(
            1 for ch in sample if ord(ch) < 32 and ch not in ("\t", "\n", "\r")
        )
        if disallowed_ctrl > 0:
            return None, None, "binary_or_corrupted_bytes"
        return text, enc, None

    return None, None, "unsupported_encoding"


def _detect_delimiter(text: str) -> str:
    """Detect the most consistent delimiter across non-empty CSV lines, defaulting to ','."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:25]
    if not lines:
        return ","

    sample_block = "\n".join(lines)
    sniffer_choice: str | None = None
    try:
        dialect = csv.Sniffer().sniff(sample_block, delimiters="".join(CANDIDATE_DELIMITERS))
        if dialect.delimiter in CANDIDATE_DELIMITERS:
            sniffer_choice = dialect.delimiter
    except csv.Error:
        sniffer_choice = None

    # Score candidate delimiters by consistency & column width on sample lines.
    candidates = list(CANDIDATE_DELIMITERS)
    if sniffer_choice in candidates:
        candidates.remove(sniffer_choice)
        candidates.insert(0, sniffer_choice)

    best_delim = ","
    best_score = (-1, -1, -1)
    for delim in candidates:
        try:
            rows = list(csv.reader(lines[:15], delimiter=delim))
        except csv.Error:
            continue
        if not rows:
            continue
        header_len = len(rows[0])
        if header_len <= 1:
            consistent = all(len(r) == 1 for r in rows)
            score = (0, 1 if consistent else 0, 1 if delim == "," else 0)
        else:
            matches = sum(1 for r in rows[1:] if len(r) == header_len)
            consistent = 1 if matches == max(0, len(rows) - 1) else 0
            score = (consistent, header_len, 1 if delim == sniffer_choice else 0)
        if score > best_score:
            best_score = score
            best_delim = delim

    return best_delim


def _inspect_raw_headers(text: str, delimiter: str) -> tuple[list[str] | None, str | None, str | None]:
    """Read raw header cells using csv.reader before Pandas sees them so nothing is silently renamed."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    try:
        raw_header = next(reader)
    except StopIteration:
        return None, "empty_file", "The uploaded file contains no header row or data."
    except csv.Error as exc:
        return None, "malformed_csv", f"Malformed CSV header structure: {exc}"

    if len(raw_header) == 0:
        return None, "empty_file", "The uploaded CSV contains zero columns."

    blank_positions = [idx + 1 for idx, col in enumerate(raw_header) if str(col).strip() == ""]
    if blank_positions:
        pos_str = ", ".join(str(p) for p in blank_positions[:8])
        suffix = f" (+{len(blank_positions) - 8} more)" if len(blank_positions) > 8 else ""
        return (
            raw_header,
            "invalid_headers",
            f"Blank column header(s) found at column position(s): {pos_str}{suffix}. Name every column explicitly before uploading.",
        )

    cleaned = [str(col) for col in raw_header]
    counts = Counter(cleaned)
    dupes = [name for name, cnt in counts.items() if cnt > 1]
    if dupes:
        dupe_str = ", ".join(dupes[:8])
        suffix = f" (+{len(dupes) - 8} more)" if len(dupes) > 8 else ""
        return (
            raw_header,
            "invalid_headers",
            f"Duplicate column header(s) detected: {dupe_str}{suffix}. Rename duplicate columns so each field has a unique name.",
        )

    return cleaned, None, None


def _summarize_dataframe_diagnostics(df: pd.DataFrame) -> tuple[dict[str, Any], list[str]]:
    """Collect structural diagnostics cleanly without mutating ``df``."""
    warnings_list: list[str] = []
    missing_per_col = {str(col): int(df[col].isna().sum()) for col in df.columns}
    missing_cells = int(sum(missing_per_col.values()))
    mixed_type_columns: list[dict[str, Any]] = []

    if not df.empty:
        for col in df.columns:
            series = df[col]
            if not (pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype)):
                continue
            non_null = series.dropna()
            if non_null.empty:
                continue
            sample_vals = non_null.iloc[:5000] if len(non_null) > 5000 else non_null
            coerced = pd.to_numeric(sample_vals, errors="coerce")
            num_count = int(np.isfinite(coerced).sum())
            non_num_count = int(len(sample_vals) - num_count)
            if num_count > 0 and non_num_count > 0:
                mixed_type_columns.append(
                    {
                        "column": str(col),
                        "numeric_like_count": num_count,
                        "non_numeric_count": non_num_count,
                    }
                )

    if df.empty:
        warnings_list.append("Dataset contains valid headers but 0 data rows.")
    if missing_cells > 0:
        warnings_list.append(
            f"Dataset contains {missing_cells:,} missing value(s) across "
            f"{sum(1 for v in missing_per_col.values() if v > 0)} column(s)."
        )
    if mixed_type_columns:
        mixed_names = ", ".join(item["column"] for item in mixed_type_columns[:6])
        if len(mixed_type_columns) > 6:
            mixed_names += f" (+{len(mixed_type_columns) - 6} more)"
        warnings_list.append(
            f"Mixed numeric/text values detected in column(s): {mixed_names}."
        )

    return (
        {
            "missing_cells": missing_cells,
            "missing_per_column": missing_per_col,
            "mixed_type_columns": mixed_type_columns,
        },
        warnings_list,
    )


def load_csv_safely(
    source: bytes | bytearray | memoryview | str | Path,
    *,
    filename: str | None = None,
    max_bytes: int = DEFAULT_MAX_CSV_BYTES,
    max_rows: int = DEFAULT_MAX_CSV_ROWS,
    chunksize: int = DEFAULT_CHUNK_SIZE,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Load a CSV from bytes or path safely with bounded resources and zero silent truncation.

    Original input bytes are preserved untouched. Returns a structured dictionary
    with ``success``, ``status``, ``message``, ``dataframe``, metadata, and
    ``diagnostics``; raises ``CsvLoadError`` only if ``raise_on_error=True``.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")
    if max_rows <= 0:
        raise ValueError("max_rows must be positive.")
    if chunksize <= 0:
        raise ValueError("chunksize must be positive.")

    limits_meta = {
        "max_bytes": int(max_bytes),
        "max_rows": int(max_rows),
        "chunksize": int(chunksize),
    }

    def _fail(
        status: str,
        message: str,
        *,
        size_bytes: int = 0,
        raw_sha256: str | None = None,
        encoding: str | None = None,
        delimiter: str | None = None,
    ) -> dict[str, Any]:
        if raise_on_error:
            raise CsvLoadError(message)
        return {
            "success": False,
            "status": status,
            "message": message,
            "dataframe": None,
            "filename": resolved_name,
            "size_bytes": int(size_bytes),
            "raw_sha256": raw_sha256,
            "encoding": encoding,
            "delimiter": delimiter,
            "row_count": 0,
            "column_count": 0,
            "warnings": [],
            "errors": [message],
            "diagnostics": {},
            "limits": limits_meta,
            "limit_notice": (
                f"Configured CSV limits: up to {max_bytes / (1024 * 1024):.1f} MB "
                f"and {max_rows:,} rows per upload."
            ),
        }

    # Check source size BEFORE loading raw bytes into memory for file paths.
    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = filename or path.name
        if not path.is_file():
            return _fail("file_not_found", f"CSV file not found: '{resolved_name}'.")
        size_bytes = int(path.stat().st_size)
        if size_bytes > max_bytes:
            return _fail(
                "file_too_large",
                f"'{resolved_name}' ({size_bytes / (1024 * 1024):.2f} MB) exceeds the configured "
                f"maximum size limit of {max_bytes / (1024 * 1024):.2f} MB. Split or sample the dataset before uploading.",
                size_bytes=size_bytes,
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        resolved_name = filename or "uploaded_dataset.csv"
        raw_bytes = bytes(source)
        size_bytes = len(raw_bytes)
        if size_bytes > max_bytes:
            return _fail(
                "file_too_large",
                f"'{resolved_name}' ({size_bytes / (1024 * 1024):.2f} MB) exceeds the configured "
                f"maximum size limit of {max_bytes / (1024 * 1024):.2f} MB. Split or sample the dataset before uploading.",
                size_bytes=size_bytes,
            )
    else:
        raise TypeError(f"Unsupported CSV source type: {type(source).__name__}.")

    raw_sha256 = _compute_bytes_sha256(raw_bytes)
    if size_bytes == 0 or not raw_bytes.strip():
        return _fail(
            "empty_file",
            f"'{resolved_name}' is empty and contains no CSV headers or records.",
            size_bytes=size_bytes,
            raw_sha256=raw_sha256,
        )

    text, encoding, dec_err = _detect_encoding_and_decode(raw_bytes)
    if dec_err is not None or text is None:
        msg = (
            f"'{resolved_name}' appears to contain binary or corrupted content rather than plain CSV text."
            if dec_err == "binary_or_corrupted_bytes"
            else f"Could not decode '{resolved_name}' as UTF-8, UTF-16, Windows-1252, or Latin-1 text."
        )
        return _fail(
            dec_err or "unsupported_encoding",
            msg,
            size_bytes=size_bytes,
            raw_sha256=raw_sha256,
        )

    delimiter = _detect_delimiter(text)
    raw_headers, hdr_err_status, hdr_err_msg = _inspect_raw_headers(text, delimiter)
    if hdr_err_status is not None or raw_headers is None:
        return _fail(
            hdr_err_status or "invalid_headers",
            hdr_err_msg or f"Invalid CSV headers detected in '{resolved_name}'.",
            size_bytes=size_bytes,
            raw_sha256=raw_sha256,
            encoding=encoding,
            delimiter=delimiter,
        )

    # Validate row widths, quoting, and row limit cleanly via csv.reader before allocating DataFrames.
    expected_width = len(raw_headers)
    try:
        row_validator = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        next(row_validator)  # Skip already-validated header row
        validated_rows = 0
        for line_idx, row_cells in enumerate(row_validator, start=2):
            if not row_cells:
                # Skip blank lines consistently with pd.read_csv(skip_blank_lines=True)
                continue
            validated_rows += 1
            if validated_rows > max_rows:
                return _fail(
                    "row_limit_exceeded",
                    f"'{resolved_name}' exceeds the configured safe processing limit of {max_rows:,} rows "
                    "and was not truncated. Sample or split the CSV before uploading.",
                    size_bytes=size_bytes,
                    raw_sha256=raw_sha256,
                    encoding=encoding,
                    delimiter=delimiter,
                )
            if len(row_cells) != expected_width:
                return _fail(
                    "malformed_csv",
                    f"Could not parse '{resolved_name}' cleanly (row {line_idx} has {len(row_cells)} column(s), "
                    f"expected {expected_width}).",
                    size_bytes=size_bytes,
                    raw_sha256=raw_sha256,
                    encoding=encoding,
                    delimiter=delimiter,
                )
    except csv.Error as exc:
        return _fail(
            "malformed_csv",
            f"Could not parse '{resolved_name}' cleanly (malformed quoting or CSV syntax: {exc}).",
            size_bytes=size_bytes,
            raw_sha256=raw_sha256,
            encoding=encoding,
            delimiter=delimiter,
        )

    # Stream in chunks to enforce max_rows cleanly without full in-memory exhaustion or silent truncation.
    chunks: list[pd.DataFrame] = []
    running_rows = 0
    try:
        effective_chunk = max(1, min(chunksize, max_rows))
        reader = pd.read_csv(
            io.StringIO(text, newline=""),
            sep=delimiter,
            chunksize=effective_chunk,
            on_bad_lines="error",
            low_memory=False,
        )
        for chunk in reader:
            running_rows += int(len(chunk))
            if running_rows > max_rows:
                chunks.clear()
                return _fail(
                    "row_limit_exceeded",
                    f"'{resolved_name}' exceeds the configured safe processing limit of {max_rows:,} rows "
                    "and was not truncated. Sample or split the CSV before uploading.",
                    size_bytes=size_bytes,
                    raw_sha256=raw_sha256,
                    encoding=encoding,
                    delimiter=delimiter,
                )
            chunks.append(chunk)
    except pd.errors.EmptyDataError:
        return _fail(
            "empty_file",
            f"'{resolved_name}' contains no parseable CSV header or rows.",
            size_bytes=size_bytes,
            raw_sha256=raw_sha256,
            encoding=encoding,
            delimiter=delimiter,
        )
    except (pd.errors.ParserError, csv.Error, ValueError) as exc:
        return _fail(
            "malformed_csv",
            f"Could not parse '{resolved_name}' cleanly (malformed delimiter, quoting, or mismatched column count: {exc}).",
            size_bytes=size_bytes,
            raw_sha256=raw_sha256,
            encoding=encoding,
            delimiter=delimiter,
        )

    if chunks:
        df = chunks[0] if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)
    else:
        # Header-only CSV (0 data rows): preserve exact raw headers
        df = pd.DataFrame(columns=raw_headers)

    diagnostics, warnings_list = _summarize_dataframe_diagnostics(df)
    status = "header_only" if df.empty else "loaded"
    message = (
        f"Loaded '{resolved_name}' headers ({len(df.columns):,} columns, 0 data rows)."
        if df.empty
        else f"Loaded '{resolved_name}' successfully ({len(df):,} rows × {len(df.columns):,} columns)."
    )

    return {
        "success": True,
        "status": status,
        "message": message,
        "dataframe": df,
        "filename": resolved_name,
        "size_bytes": int(size_bytes),
        "raw_sha256": raw_sha256,
        "encoding": encoding,
        "delimiter": delimiter,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "warnings": warnings_list,
        "errors": [],
        "diagnostics": diagnostics,
        "limits": limits_meta,
        "limit_notice": (
            f"Configured CSV limits: up to {max_bytes / (1024 * 1024):.1f} MB "
            f"and {max_rows:,} rows per upload."
        ),
    }
