"""Schema inspection and ML compatibility checks for universal CSV uploads."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import pandas as pd


def build_upload_signature(filename: str, raw_bytes: bytes) -> str:
    """Return a content-addressed upload signature so new CSVs never reuse stale state."""
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return f"{filename}|{len(raw_bytes)}|{digest}"


def _classify_dtype_family(series: pd.Series) -> str:
    """Map a pandas column dtype to a concise human-readable type category."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text / categorical"


def _summarize_dtype_counts(df: pd.DataFrame) -> dict[str, int]:
    """Count columns across broad structural dtype families."""
    counts = {
        "numeric": 0,
        "text / categorical": 0,
        "datetime": 0,
        "boolean": 0,
    }
    for col in df.columns:
        family = _classify_dtype_family(df[col])
        counts[family] = counts.get(family, 0) + 1
    return counts


def format_feature_list(columns: Sequence[str]) -> str:
    """Format feature names compactly (collapsing contiguous V1..V28 runs for readability)."""
    cols = [str(c) for c in columns]
    if not cols:
        return "None"

    v_nums = []
    other_cols = []
    v_set = {f"V{i}" for i in range(1, 29)}
    for col in cols:
        if col in v_set:
            v_nums.append(int(col[1:]))
        else:
            other_cols.append(col)

    v_nums_sorted = sorted(v_nums)
    parts: list[str] = []
    if v_nums_sorted == list(range(1, 29)):
        if "Time" in other_cols:
            parts.append("Time")
        parts.append("V1–V28 (all 28 PCA features)")
        for col in other_cols:
            if col != "Time":
                parts.append(col)
    else:
        parts.extend(cols)

    return ", ".join(parts)


def inspect_uploaded_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    expected_features: Sequence[str],
    *,
    categorical_features: Sequence[str] = (),
    pipeline_id: str = "creditcard",
    pipeline_label: str = "Credit Card Fraud",
    schema_summary: str | None = None,
) -> dict[str, Any]:
    """Inspect any DataFrame for structural metadata and ML schema compatibility.

    Never mutates ``df`` and never passes incompatible schemas to the model.
    """
    expected = [str(col) for col in expected_features]
    cat_set = {str(col) for col in categorical_features}
    columns = [str(col) for col in df.columns]
    total_rows = int(df.shape[0])
    total_columns = int(df.shape[1])
    is_empty = bool(total_rows == 0 or total_columns == 0)

    expected_set = set(expected)
    column_set = set(columns)

    present_features = [col for col in expected if col in column_set]
    missing_features = [col for col in expected if col not in column_set]
    extra_columns = [col for col in columns if col not in expected_set]

    dtype_counts = _summarize_dtype_counts(df)
    column_profile: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        col_str = str(col)
        missing_count = int(series.isna().sum())
        non_null_count = int(total_rows - missing_count)
        column_profile.append(
            {
                "Column": col_str,
                "Detected Data Type": str(series.dtype),
                "Type Category": _classify_dtype_family(series),
                "Non-Null Count": non_null_count,
                "Missing Count": missing_count,
                "Model Role": (
                    "Required Model Feature"
                    if col_str in expected_set
                    else "Additional / Context Column"
                ),
            }
        )

    schema_compatible = bool(total_columns > 0 and len(missing_features) == 0)
    invalid_numeric_columns: list[dict[str, Any]] = []

    if schema_compatible and not is_empty:
        for col in expected:
            if col in cat_set:
                invalid_mask = df[col].isna() | (df[col].astype(str).str.strip() == "")
            else:
                numeric_series = pd.to_numeric(df[col], errors="coerce")
                invalid_mask = numeric_series.isna() | ~np.isfinite(numeric_series)
            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                invalid_numeric_columns.append(
                    {
                        "Column": col,
                        "Invalid / Missing Count": invalid_count,
                        "Detected Data Type": str(df[col].dtype),
                    }
                )

    schema_desc = schema_summary or format_feature_list(expected)

    if total_columns == 0 or is_empty:
        status = "empty_dataset"
        ml_ready = False
        status_label = "Empty Dataset — Prediction Unavailable"
        if missing_features:
            explanation = (
                f"'{dataset_name}' contains {total_rows} rows and {total_columns} columns, and is also "
                f"missing {len(missing_features)} of {len(expected)} required model features ({pipeline_label}). "
                f"Add transaction records matching the {pipeline_label} schema ({schema_desc}) to run ML scoring."
            )
        else:
            explanation = (
                f"'{dataset_name}' contains 0 rows. All {len(expected)} schema columns exist, "
                "but at least 1 transaction row is required to run ML fraud prediction."
            )
    elif not schema_compatible:
        status = "incompatible_schema"
        ml_ready = False
        status_label = "Incompatible Schema — Universal Analysis Only"
        explanation = (
            f"'{dataset_name}' was uploaded successfully ({total_rows:,} rows × {total_columns:,} columns) "
            f"and is ready for Universal Data Quality inspection. However, the active {pipeline_label} pipeline "
            f"requires {len(expected)} input columns ({schema_desc}), and {len(missing_features)} required columns "
            "are absent. Fraud prediction, SHAP explainability, and model-driven alerts are disabled for this "
            "combination so no predictions are fabricated."
        )
    elif invalid_numeric_columns:
        status = "invalid_values"
        ml_ready = False
        status_label = "Schema Matched, Invalid Values — Prediction Blocked"
        bad_cols = ", ".join(item["Column"] for item in invalid_numeric_columns[:8])
        if len(invalid_numeric_columns) > 8:
            bad_cols += f" (+{len(invalid_numeric_columns) - 8} more)"
        explanation = (
            f"'{dataset_name}' contains all {len(expected)} required {pipeline_label} columns, but invalid, "
            f"missing (NaN), or non-finite values were found in: {bad_cols}. Clean or impute these columns "
            "before running ML inference. Universal Data Quality inspection remains available."
        )
    else:
        status = "compatible"
        ml_ready = True
        status_label = f"Compatible ({pipeline_label}) — Ready for ML Fraud Prediction"
        explanation = (
            f"All {len(expected)} required {pipeline_label} input columns ({schema_desc}) are present and valid in "
            f"'{dataset_name}'. You can run ML fraud prediction and explore full Universal Data Quality diagnostics."
        )

    return {
        "pipeline_id": pipeline_id,
        "pipeline_label": pipeline_label,
        "dataset_name": dataset_name,
        "total_rows": total_rows,
        "total_columns": total_columns,
        "is_empty": is_empty,
        "dtype_counts": dtype_counts,
        "column_profile": column_profile,
        "expected_feature_count": len(expected),
        "present_features": present_features,
        "missing_features": missing_features,
        "missing_features_summary": format_feature_list(missing_features),
        "extra_columns": extra_columns,
        "invalid_numeric_columns": invalid_numeric_columns,
        "schema_compatible": schema_compatible,
        "ml_ready": ml_ready,
        "status": status,
        "status_label": status_label,
        "explanation": explanation,
    }
