"""Leakage-free split construction, threshold validation, and ML evaluation utilities.

This module enforces strict separation between:
1. Training data (used only for estimator & StandardScaler fitting),
2. Validation data (used exclusively for threshold comparison and selection), and
3. Final test data (untouched until single-pass final evaluation).

It also provides a dedicated held-out Validation/Test partition for auditing
the frozen production artifact ``models/fraudguard_model.pkl`` without retraining
or overwriting the saved model.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_RANDOM_STATE = 42
FROZEN_HOLDOUT_RATIO = 0.20
DEFAULT_THRESHOLDS = (0.30, 0.50)
SCALE_COLUMNS = ("Time", "Amount")


def file_sha256(path: str) -> str:
    """Compute SHA-256 hex digest of a binary file (e.g., saved model bundle)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_exact_feature_duplicates_across_splits(
    reference_X: pd.DataFrame,
    candidate_X: pd.DataFrame,
) -> int:
    """Count rows in candidate_X whose 30-feature values appear identically in reference_X."""
    if reference_X.empty or candidate_X.empty:
        return 0
    ref_hashes = set(pd.util.hash_pandas_object(reference_X, index=False).tolist())
    cand_hashes = pd.util.hash_pandas_object(candidate_X, index=False)
    return int(cand_hashes.isin(ref_hashes).sum())


def build_stratified_splits(
    df: pd.DataFrame,
    target_col: str = "Class",
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    random_state: int = DEFAULT_RANDOM_STATE,
    deduplicate_exact: bool = False,
) -> dict[str, Any]:
    """Create reproducible 3-way stratified Train / Validation / Test splits.

    Fits ``StandardScaler`` strictly on ``X_train[['Time', 'Amount']]`` and transforms
    validation and final test splits using training statistics only.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")

    working = df.drop_duplicates().copy() if deduplicate_exact else df.copy()
    X = working.drop(columns=[target_col])
    y = working[target_col]

    # Step 1: Isolate the untouched Final Test split first.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=y,
    )

    # Step 2: Partition the remaining pool into Train and Validation splits.
    val_share_of_remaining = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_share_of_remaining,
        random_state=random_state,
        stratify=y_train_val,
    )

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    X_train.loc[:, list(SCALE_COLUMNS)] = scaler.fit_transform(X_train[list(SCALE_COLUMNS)])
    X_val.loc[:, list(SCALE_COLUMNS)] = scaler.transform(X_val[list(SCALE_COLUMNS)])
    X_test.loc[:, list(SCALE_COLUMNS)] = scaler.transform(X_test[list(SCALE_COLUMNS)])

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "features": X.columns.tolist(),
        "random_state": random_state,
        "deduplicated": deduplicate_exact,
        "ratios": {
            "train": train_ratio,
            "validation": val_ratio,
            "test": test_ratio,
        },
        "overlap_checks": {
            "train_val_index_overlap": len(set(X_train.index) & set(X_val.index)),
            "train_test_index_overlap": len(set(X_train.index) & set(X_test.index)),
            "val_test_index_overlap": len(set(X_val.index) & set(X_test.index)),
        },
    }


def build_frozen_model_holdout_splits(
    df: pd.DataFrame,
    scaler: StandardScaler,
    features: Sequence[str],
    target_col: str = "Class",
    holdout_ratio: float = FROZEN_HOLDOUT_RATIO,
    val_fraction_of_holdout: float = 0.50,
    random_state: int = DEFAULT_RANDOM_STATE,
    exclude_train_duplicates: bool = False,
) -> dict[str, Any]:
    """Partition the exact unseen holdout of ``models/fraudguard_model.pkl`` into Val and Test.

    Because the frozen production model was trained on the 80% partition defined by
    ``train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)``, any row
    in that 80% pool cannot serve as an unseen validation split. Instead, this helper
    subdivides ONLY the unseen 20% holdout into disjoint stratified Validation (50% of
    holdout = 10% total) and untouched Final Test (50% of holdout = 10% total) splits.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    expected_features = list(features)
    X_all = df[expected_features].copy()
    y_all = df[target_col].copy()

    X_train_80, X_holdout_raw, y_train_80, y_holdout_raw = train_test_split(
        X_all,
        y_all,
        test_size=holdout_ratio,
        random_state=random_state,
        stratify=y_all,
    )

    train_hashes = set(pd.util.hash_pandas_object(X_train_80, index=False).tolist())
    holdout_hashes = pd.util.hash_pandas_object(X_holdout_raw, index=False)
    dup_mask = holdout_hashes.isin(train_hashes)
    dup_count = int(dup_mask.sum())

    if exclude_train_duplicates:
        X_holdout = X_holdout_raw.loc[~dup_mask].copy()
        y_holdout = y_holdout_raw.loc[~dup_mask].copy()
    else:
        X_holdout = X_holdout_raw.copy()
        y_holdout = y_holdout_raw.copy()

    X_val, X_test, y_val, y_test = train_test_split(
        X_holdout,
        y_holdout,
        test_size=(1.0 - val_fraction_of_holdout),
        random_state=random_state,
        stratify=y_holdout,
    )

    X_val_raw = X_val.copy()
    X_test_raw = X_test.copy()

    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()
    X_val_scaled.loc[:, list(SCALE_COLUMNS)] = scaler.transform(X_val_scaled[list(SCALE_COLUMNS)])
    X_test_scaled.loc[:, list(SCALE_COLUMNS)] = scaler.transform(X_test_scaled[list(SCALE_COLUMNS)])

    scaler_matches_train_80 = bool(
        hasattr(scaler, "mean_")
        and np.allclose(scaler.mean_, X_train_80[list(SCALE_COLUMNS)].mean().to_numpy())
    )

    return {
        "train_indices": X_train_80.index,
        "X_train_raw": X_train_80,
        "y_train": y_train_80,
        "X_val_raw": X_val_raw,
        "X_val_scaled": X_val_scaled,
        "y_val": y_val,
        "X_test_raw": X_test_raw,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
        "scaler_matches_train_80": scaler_matches_train_80,
        "exclude_train_duplicates": exclude_train_duplicates,
        "holdout_duplicate_overlap_count": dup_count,
        "overlap_checks": {
            "train_val_index_overlap": len(set(X_train_80.index) & set(X_val.index)),
            "train_test_index_overlap": len(set(X_train_80.index) & set(X_test.index)),
            "val_test_index_overlap": len(set(X_val.index) & set(X_test.index)),
            "val_train_exact_row_duplicates": count_exact_feature_duplicates_across_splits(
                X_train_80, X_val_raw
            ),
            "test_train_exact_row_duplicates": count_exact_feature_duplicates_across_splits(
                X_train_80, X_test_raw
            ),
        },
    }


def evaluate_predictions_at_threshold(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute complete binary classification metrics at a given probability threshold."""
    y_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if len(y_arr) != len(probs):
        raise ValueError("y_true and probabilities must have the same length.")
    if len(y_arr) == 0:
        raise ValueError("Cannot evaluate on empty arrays.")

    preds = (probs >= float(threshold)).astype(int)
    cm = confusion_matrix(y_arr, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    has_two_classes = len(np.unique(y_arr)) >= 2
    roc_auc = float(roc_auc_score(y_arr, probs)) if has_two_classes else None
    pr_auc = float(average_precision_score(y_arr, probs)) if has_two_classes else None

    return {
        "threshold": round(float(threshold), 4),
        "sample_count": int(len(y_arr)),
        "positive_count": int((y_arr == 1).sum()),
        "negative_count": int((y_arr == 0).sum()),
        "accuracy": float(accuracy_score(y_arr, preds)),
        "precision": float(precision_score(y_arr, preds, zero_division=0)),
        "recall": float(recall_score(y_arr, preds, zero_division=0)),
        "f1_score": float(f1_score(y_arr, preds, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def select_threshold_on_validation(
    y_val: Sequence[int] | np.ndarray | pd.Series,
    val_probabilities: Sequence[float] | np.ndarray,
    candidate_thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    criterion: str = "f1_score",
) -> dict[str, Any]:
    """Evaluate candidate thresholds strictly on validation data and select the best one.

    Test labels and test probabilities are intentionally excluded from this signature
    so final test data cannot influence threshold selection.
    """
    if criterion not in {"f1_score", "precision", "recall", "accuracy"}:
        raise ValueError(f"Unsupported threshold selection criterion: {criterion}")
    if not candidate_thresholds:
        raise ValueError("candidate_thresholds must be non-empty.")

    evaluations = [
        evaluate_predictions_at_threshold(y_val, val_probabilities, thr)
        for thr in candidate_thresholds
    ]
    selected = max(
        evaluations,
        key=lambda row: (float(row[criterion]), float(row["recall"]), -float(row["fp"])),
    )

    return {
        "criterion": criterion,
        "selected_threshold": float(selected["threshold"]),
        "selected_metrics": selected,
        "all_candidates": evaluations,
        "comparison_030_vs_050": {
            "threshold_0.30": next((e for e in evaluations if np.isclose(e["threshold"], 0.30)), None),
            "threshold_0.50": next((e for e in evaluations if np.isclose(e["threshold"], 0.50)), None),
        },
    }


def evaluate_final_test_once(
    y_test: Sequence[int] | np.ndarray | pd.Series,
    test_probabilities: Sequence[float] | np.ndarray,
    selected_threshold: float,
    reference_thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Perform final single-pass evaluation on the untouched test set."""
    ordered_thresholds: list[float] = []
    for thr in [selected_threshold, *reference_thresholds]:
        val = round(float(thr), 4)
        if val not in ordered_thresholds:
            ordered_thresholds.append(val)

    by_threshold = {
        thr: evaluate_predictions_at_threshold(y_test, test_probabilities, thr)
        for thr in ordered_thresholds
    }
    return {
        "selected_threshold": round(float(selected_threshold), 4),
        "selected_test_metrics": by_threshold[round(float(selected_threshold), 4)],
        "threshold_comparisons": by_threshold,
    }


def audit_demo_overlap(
    demo_df: pd.DataFrame,
    train_X: pd.DataFrame,
    features: Sequence[str],
    holdout_X: pd.DataFrame | None = None,
    check_index: bool = False,
) -> dict[str, int]:
    """Measure exact feature-row overlap between a demo CSV and training/holdout splits.

    Set ``check_index=True`` only when ``demo_df`` retains original source DataFrame indices;
    CSV files saved with ``index=False`` reset to ``0..N-1`` on reload, so feature-row
    hashing is the authoritative provenance check.
    """
    feat_list = list(features)
    demo_X = demo_df[feat_list].copy()
    exact_feature_overlap = count_exact_feature_duplicates_across_splits(train_X[feat_list], demo_X)
    result = {
        "demo_rows": int(len(demo_X)),
        "exact_feature_overlap_with_train": exact_feature_overlap,
    }
    if check_index:
        result["index_overlap_with_train"] = int(demo_X.index.isin(train_X.index).sum())
    if holdout_X is not None:
        result["matched_in_holdout_pool"] = count_exact_feature_duplicates_across_splits(
            holdout_X[feat_list], demo_X
        )
    return result
