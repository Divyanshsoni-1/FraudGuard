"""Reusable dataset quality analyzer for FraudGuard.

Evaluates structural and statistical health of an arbitrary pandas DataFrame
without modifying the input DataFrame or loading any external CSV files.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Priority-ordered target column candidates (case-insensitive).
# Fraud candidates are explicitly separated from general classification candidates
# so general business/domain targets (e.g. Churn, Exited, Survived) are never
# misclassified as fraud indicators.
FRAUD_TARGET_CANDIDATES = ("class", "isfraud", "fraud", "is_fraud", "fraud_bool")
GENERAL_TARGET_CANDIDATES = ("churn", "target", "label", "outcome", "exited", "survived")
_TARGET_CANDIDATES = (*FRAUD_TARGET_CANDIDATES, *GENERAL_TARGET_CANDIDATES)
_FRAUD_TARGET_SET = frozenset(FRAUD_TARGET_CANDIDATES)

HIGH_CARDINALITY_THRESHOLD = 20
MAX_TARGET_CHART_CLASSES = 12
MAX_TARGET_TABLE_CLASSES = 50
_AUTO_TARGET = object()


def _safe_duplicate_count(df: pd.DataFrame) -> int:
    """Count duplicate rows safely, handling unhashable object cells if present."""
    if df.empty:
        return 0
    try:
        return int(df.duplicated().sum())
    except TypeError:
        safe_df = df.copy()
        for col in safe_df.columns:
            if safe_df[col].dtype == object:
                safe_df[col] = safe_df[col].map(
                    lambda v: str(v) if isinstance(v, (list, dict, set)) else v
                )
        return int(safe_df.duplicated().sum())


def _safe_nunique(series: pd.Series) -> int:
    """Return count of distinct non-null values without mutating the source series."""
    non_null = series.dropna()
    if non_null.empty:
        return 0
    try:
        return int(non_null.nunique())
    except TypeError:
        return int(non_null.astype(str).nunique())


def _is_true_numeric(series: pd.Series) -> bool:
    """Return True for numeric dtypes excluding booleans (which fail quantile arithmetic)."""
    return bool(
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    )


def _analyze_missing(df: pd.DataFrame, total_rows: int) -> tuple[dict[str, dict[str, float | int]], int, float]:
    """Compute per-column and overall missing value counts and percentages."""
    missing_per_column: dict[str, dict[str, float | int]] = {}
    total_missing = 0

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        total_missing += missing_count
        missing_pct = round((missing_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        missing_per_column[str(col)] = {
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
        }

    total_cells = total_rows * len(df.columns)
    overall_missing_pct = round((total_missing / total_cells) * 100.0, 2) if total_cells > 0 else 0.0
    return missing_per_column, total_missing, overall_missing_pct


def _analyze_numeric_and_outliers(
    df: pd.DataFrame,
) -> tuple[dict[str, dict[str, float | int]], dict[str, dict[str, float | int]]]:
    """Identify negative-value columns and IQR outliers for numeric columns."""
    negative_columns: dict[str, dict[str, float | int]] = {}
    iqr_outliers: dict[str, dict[str, float | int]] = {}

    for col in df.columns:
        series = df[col]
        if not _is_true_numeric(series):
            continue

        clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if clean.empty:
            continue

        neg_mask = clean < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            negative_columns[str(col)] = {
                "negative_count": neg_count,
                "negative_percentage": round((neg_count / len(clean)) * 100.0, 2),
                "min_value": float(clean.min()),
            }

        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (clean < lower_bound) | (clean > upper_bound)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round((outlier_count / len(clean)) * 100.0, 2)

        iqr_outliers[str(col)] = {
            "q1": round(q1, 6),
            "q3": round(q3, 6),
            "iqr": round(iqr, 6),
            "lower_bound": round(lower_bound, 6),
            "upper_bound": round(upper_bound, 6),
            "outlier_count": outlier_count,
            "outlier_percentage": outlier_pct,
        }

    return negative_columns, iqr_outliers


def classify_target_analysis_type(column_name: str | None) -> tuple[str, str]:
    """Classify a target column as fraud-specific, general classification, or none.

    Never assumes general classification columns (e.g., Churn, Exited, Survived)
    represent fraud.
    """
    if column_name is None or not str(column_name).strip():
        return "none", "No Target Selected"
    normalized = str(column_name).strip().lower()
    if normalized in _FRAUD_TARGET_SET:
        return "fraud", "Fraud Target Analysis"
    return "general", "General Classification Target Analysis"


def detect_target_column(df: pd.DataFrame) -> dict[str, Any]:
    """Auto-detect a known fraud or general classification target column."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    lower_lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in FRAUD_TARGET_CANDIDATES:
        if candidate in lower_lookup:
            col_name = str(lower_lookup[candidate])
            return {
                "detected": True,
                "target_column": col_name,
                "analysis_type": "fraud",
                "analysis_label": "Fraud Target Analysis",
            }
    for candidate in GENERAL_TARGET_CANDIDATES:
        if candidate in lower_lookup:
            col_name = str(lower_lookup[candidate])
            return {
                "detected": True,
                "target_column": col_name,
                "analysis_type": "general",
                "analysis_label": "General Classification Target Analysis",
            }
    return {
        "detected": False,
        "target_column": None,
        "analysis_type": "none",
        "analysis_label": "No Target Selected",
    }


def analyze_target_distribution(
    df: pd.DataFrame,
    target_column: Any = _AUTO_TARGET,
    selection_source: str | None = None,
) -> dict[str, Any]:
    """Analyze class distribution and imbalance for an auto-detected or selected target column.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect. Never mutated in place.
    target_column : str | None | _AUTO_TARGET
        Column name to inspect, ``None`` to skip target analysis cleanly, or
        the internal ``_AUTO_TARGET`` sentinel to auto-detect common target names.
    selection_source : str | None
        Optional provenance label (``"auto_detected"``, ``"manual"``, or ``"none"``).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    col_lookup = {str(col): col for col in df.columns}
    if target_column is _AUTO_TARGET:
        detected = detect_target_column(df)
        matched_col = col_lookup.get(detected["target_column"]) if detected["detected"] else None
        resolved_source = selection_source or ("auto_detected" if matched_col is not None else "none")
    elif target_column is None or not str(target_column).strip():
        matched_col = None
        resolved_source = "none"
    else:
        matched_col = col_lookup.get(str(target_column))
        resolved_source = selection_source or ("manual" if matched_col is not None else "none")

    if matched_col is None:
        return {
            "detected": False,
            "target_column": None,
            "analysis_type": "none",
            "analysis_label": "No Target Selected",
            "selection_source": "none",
            "unique_class_count": 0,
            "non_null_count": 0,
            "missing_count": 0,
            "high_cardinality": False,
            "classes_truncated": False,
            "imbalance_status": "Skipped (No Target Selected)",
            "class_distribution": {},
            "chart_distribution": {},
            "majority_class": None,
            "minority_class": None,
            "minority_percentage": None,
            "imbalance_ratio": None,
            "is_imbalanced": None,
        }

    target_name = str(matched_col)
    analysis_type, analysis_label = classify_target_analysis_type(target_name)
    series = df[matched_col]
    missing_count = int(series.isna().sum())
    non_null = series.dropna()

    if non_null.empty:
        return {
            "detected": True,
            "target_column": target_name,
            "analysis_type": analysis_type,
            "analysis_label": analysis_label,
            "selection_source": resolved_source,
            "unique_class_count": 0,
            "non_null_count": 0,
            "missing_count": missing_count,
            "high_cardinality": False,
            "classes_truncated": False,
            "imbalance_status": "No Non-Null Values",
            "class_distribution": {},
            "chart_distribution": {},
            "majority_class": None,
            "minority_class": None,
            "minority_percentage": None,
            "imbalance_ratio": None,
            "is_imbalanced": None,
        }

    try:
        raw_counts = non_null.value_counts()
    except TypeError:
        raw_counts = non_null.astype(str).value_counts()

    merged_counts: dict[str, int] = {}
    for cls, cnt in raw_counts.items():
        cls_key = str(cls)
        merged_counts[cls_key] = merged_counts.get(cls_key, 0) + int(cnt)

    sorted_items = sorted(merged_counts.items(), key=lambda kv: kv[1], reverse=True)
    total_valid = int(sum(cnt for _, cnt in sorted_items))
    unique_class_count = len(sorted_items)
    high_cardinality = unique_class_count > HIGH_CARDINALITY_THRESHOLD
    classes_truncated = unique_class_count > MAX_TARGET_TABLE_CLASSES

    table_items = sorted_items[:MAX_TARGET_TABLE_CLASSES] if classes_truncated else sorted_items
    distribution = {
        cls_key: {
            "count": int(cnt),
            "percentage": round((int(cnt) / total_valid) * 100.0, 2),
        }
        for cls_key, cnt in table_items
    }

    if unique_class_count > MAX_TARGET_CHART_CLASSES:
        top_chart = sorted_items[: MAX_TARGET_CHART_CLASSES - 1]
        other_cnt = sum(cnt for _, cnt in sorted_items[MAX_TARGET_CHART_CLASSES - 1 :])
        chart_distribution = {
            cls_key: {
                "count": int(cnt),
                "percentage": round((int(cnt) / total_valid) * 100.0, 2),
            }
            for cls_key, cnt in top_chart
        }
        if other_cnt > 0:
            remaining_classes = unique_class_count - (MAX_TARGET_CHART_CLASSES - 1)
            chart_distribution[f"Other ({remaining_classes:,} classes)"] = {
                "count": int(other_cnt),
                "percentage": round((int(other_cnt) / total_valid) * 100.0, 2),
            }
    else:
        chart_distribution = dict(distribution)

    majority_cls, majority_cnt = sorted_items[0]
    minority_cls, minority_cnt = sorted_items[-1]
    minority_pct = round((minority_cnt / total_valid) * 100.0, 2)
    imbalance_ratio = round(majority_cnt / minority_cnt, 2) if minority_cnt > 0 else None

    # Flag imbalance when >1 class exists and minority class is under 20% (or >=4:1 ratio).
    is_imbalanced = bool(unique_class_count > 1 and minority_pct < 20.0)

    if high_cardinality:
        imbalance_status = f"High Cardinality ({unique_class_count:,} Unique Values)"
    elif unique_class_count == 1:
        imbalance_status = "Single Class Only"
    elif minority_pct < 5.0:
        imbalance_status = "Severely Imbalanced"
    elif is_imbalanced:
        imbalance_status = "Imbalanced"
    else:
        imbalance_status = "Balanced / Moderate"

    return {
        "detected": True,
        "target_column": target_name,
        "analysis_type": analysis_type,
        "analysis_label": analysis_label,
        "selection_source": resolved_source,
        "unique_class_count": unique_class_count,
        "non_null_count": total_valid,
        "missing_count": missing_count,
        "high_cardinality": high_cardinality,
        "classes_truncated": classes_truncated,
        "imbalance_status": imbalance_status,
        "class_distribution": distribution,
        "chart_distribution": chart_distribution,
        "majority_class": majority_cls,
        "minority_class": minority_cls,
        "minority_percentage": minority_pct,
        "imbalance_ratio": imbalance_ratio,
        "is_imbalanced": is_imbalanced,
    }


def _analyze_target_imbalance(df: pd.DataFrame) -> dict[str, Any]:
    """Backward-compatible wrapper for auto-detected target imbalance evaluation."""
    return analyze_target_distribution(df, target_column=_AUTO_TARGET)


def _compute_quality_score(
    total_rows: int,
    total_columns: int,
    overall_missing_pct: float,
    duplicate_pct: float,
    empty_col_count: int,
    constant_col_count: int,
    iqr_outliers: dict[str, dict[str, float | int]],
) -> tuple[float, dict[str, float]]:
    """Compute a transparent 0-100 structural Data Quality Score.

    Scoring Methodology (maximum 100 points; structural health only, does NOT
    measure ML model accuracy or fraud detection performance):
      - Empty dataset (0 rows or 0 columns): returns 0.0 immediately.
      - Starting baseline: 100.0 points.
      - Missingness penalty (max 35.0 pts): min(35.0, overall_missing_pct * 0.70).
      - Duplicate rows penalty (max 20.0 pts): min(20.0, duplicate_pct * 0.50).
      - Empty columns penalty (max 20.0 pts): min(20.0, (empty_cols / total_cols) * 40.0).
      - Constant columns penalty (max 15.0 pts): min(15.0, (constant_cols / total_cols) * 30.0).
      - IQR outlier burden penalty (max 10.0 pts): min(10.0, avg_outlier_pct * 0.50)
        averaged across analyzed numeric columns.
    Final score is clamped to [0.0, 100.0] and rounded to 2 decimal places.
    """
    if total_rows == 0 or total_columns == 0:
        return 0.0, {
            "missing_penalty": 0.0,
            "duplicate_penalty": 0.0,
            "empty_columns_penalty": 0.0,
            "constant_columns_penalty": 0.0,
            "outlier_penalty": 0.0,
        }

    missing_penalty = min(35.0, overall_missing_pct * 0.70)
    duplicate_penalty = min(20.0, duplicate_pct * 0.50)
    empty_columns_penalty = min(20.0, (empty_col_count / total_columns) * 40.0)
    constant_columns_penalty = min(15.0, (constant_col_count / total_columns) * 30.0)

    if iqr_outliers:
        avg_outlier_pct = sum(v["outlier_percentage"] for v in iqr_outliers.values()) / len(
            iqr_outliers
        )
        outlier_penalty = min(10.0, float(avg_outlier_pct) * 0.50)
    else:
        outlier_penalty = 0.0

    total_penalty = (
        missing_penalty
        + duplicate_penalty
        + empty_columns_penalty
        + constant_columns_penalty
        + outlier_penalty
    )
    score = round(max(0.0, min(100.0, 100.0 - total_penalty)), 2)

    breakdown = {
        "missing_penalty": round(missing_penalty, 2),
        "duplicate_penalty": round(duplicate_penalty, 2),
        "empty_columns_penalty": round(empty_columns_penalty, 2),
        "constant_columns_penalty": round(constant_columns_penalty, 2),
        "outlier_penalty": round(outlier_penalty, 2),
    }
    return score, breakdown


def analyze_data_quality(
    df: pd.DataFrame,
    target_column: Any = _AUTO_TARGET,
    selection_source: str | None = None,
) -> dict[str, Any]:
    """Analyze structural and statistical data quality of a pandas DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset to inspect. Never mutated in place.
    target_column : str | None | _AUTO_TARGET
        Optional column name to evaluate for target distribution, ``None`` to
        skip target imbalance analysis, or default auto-detection.
    selection_source : str | None
        Optional provenance label (``"auto_detected"``, ``"manual"``, ``"none"``).

    Returns
    -------
    dict[str, Any]
        Structured quality diagnostics including shape, missingness, duplicates,
        column dtypes, negative-value columns, IQR outliers, constant/empty columns,
        target class imbalance (if present), and a transparent 0-100 structural
        Data Quality Score (which does not measure ML model performance).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    total_rows = int(len(df))
    total_columns = int(len(df.columns))
    is_empty = total_rows == 0 or total_columns == 0

    column_dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    missing_per_column, total_missing_cells, overall_missing_pct = _analyze_missing(
        df, total_rows
    )

    duplicate_rows = _safe_duplicate_count(df)
    duplicate_pct = round((duplicate_rows / total_rows) * 100.0, 2) if total_rows > 0 else 0.0

    empty_columns: list[str] = []
    constant_columns: list[str] = []
    if total_rows > 0:
        for col in df.columns:
            col_name = str(col)
            if int(df[col].isna().sum()) == total_rows:
                empty_columns.append(col_name)
            elif _safe_nunique(df[col]) == 1:
                constant_columns.append(col_name)

    negative_value_columns, iqr_outliers = _analyze_numeric_and_outliers(df)
    target_imbalance = analyze_target_distribution(
        df, target_column=target_column, selection_source=selection_source
    )

    quality_score, score_breakdown = _compute_quality_score(
        total_rows=total_rows,
        total_columns=total_columns,
        overall_missing_pct=overall_missing_pct,
        duplicate_pct=duplicate_pct,
        empty_col_count=len(empty_columns),
        constant_col_count=len(constant_columns),
        iqr_outliers=iqr_outliers,
    )

    return {
        "is_empty": is_empty,
        "total_rows": total_rows,
        "total_columns": total_columns,
        "column_dtypes": column_dtypes,
        "total_missing_cells": total_missing_cells,
        "overall_missing_percentage": overall_missing_pct,
        "missing_values": missing_per_column,
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": duplicate_pct,
        "empty_columns": empty_columns,
        "constant_columns": constant_columns,
        "negative_value_columns": negative_value_columns,
        "iqr_outliers": iqr_outliers,
        "target_imbalance": target_imbalance,
        "data_quality_score": quality_score,
        "quality_score_breakdown": score_breakdown,
        "score_disclaimer": (
            "Measures structural and statistical data quality only; "
            "does not measure ML model accuracy or fraud detection performance."
        ),
    }
