"""Reproducible 3-way stratified preprocessing script for FraudGuard.

Split Strategy:
  - 60% Training / 20% Validation / 20% Final Test (stratified on 'Class', seed=42)
  - Final Test split is isolated first and never used during scaling or tuning.
  - StandardScaler is fit strictly on training ['Time', 'Amount'] columns.
"""

from __future__ import annotations

import pandas as pd

from core.model_evaluation import (
    DEFAULT_RANDOM_STATE,
    build_stratified_splits,
    count_exact_feature_duplicates_across_splits,
)


def main() -> None:
    """Run leakage-free 60/20/20 preprocessing verification on dataset/creditcard.csv."""
    data = pd.read_csv("dataset/creditcard.csv")
    splits = build_stratified_splits(
        data,
        target_col="Class",
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
        random_state=DEFAULT_RANDOM_STATE,
    )

    print("===== FRAUDGUARD STRATIFIED PREPROCESSING (60 / 20 / 20) =====")
    print(f"Random State      : {splits['random_state']}")
    print(f"Training Shape    : {splits['X_train'].shape} (frauds: {int((splits['y_train'] == 1).sum())})")
    print(f"Validation Shape  : {splits['X_val'].shape} (frauds: {int((splits['y_val'] == 1).sum())})")
    print(f"Final Test Shape  : {splits['X_test'].shape} (frauds: {int((splits['y_test'] == 1).sum())})")
    print(f"Index Overlaps    : {splits['overlap_checks']}")
    print(
        "Cross-Split Exact Feature Duplicates — "
        f"Val∩Train: {count_exact_feature_duplicates_across_splits(splits['X_train'], splits['X_val'])}, "
        f"Test∩Train: {count_exact_feature_duplicates_across_splits(splits['X_train'], splits['X_test'])}"
    )


if __name__ == "__main__":
    main()
