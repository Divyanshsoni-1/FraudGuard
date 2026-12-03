"""Generate test_transactions.csv strictly from the unseen final-test partition.

Fixes the prior 96% training-data leakage in test_transactions.csv by sampling
exclusively from the held-out Final Test split (disjoint from the 80% training
pool and excluding any exact 30-feature duplicates of training rows).
"""

from __future__ import annotations

import joblib
import pandas as pd

from core.model_evaluation import (
    DEFAULT_RANDOM_STATE,
    audit_demo_overlap,
    build_frozen_model_holdout_splits,
)


def main() -> None:
    """Create a 100-row unlabeled demo CSV (80 normal, 20 fraud) with zero training leakage."""
    data = pd.read_csv("dataset/creditcard.csv")
    bundle = joblib.load("models/fraudguard_model.pkl")

    splits = build_frozen_model_holdout_splits(
        data,
        scaler=bundle["scaler"],
        features=bundle["features"],
        target_col="Class",
        random_state=DEFAULT_RANDOM_STATE,
        exclude_train_duplicates=True,
    )

    test_pool = splits["X_test_raw"].copy()
    test_pool["Class"] = splits["y_test"].to_numpy()

    normal = test_pool[test_pool["Class"] == 0].sample(n=80, random_state=DEFAULT_RANDOM_STATE)
    fraud = test_pool[test_pool["Class"] == 1].sample(n=20, random_state=DEFAULT_RANDOM_STATE)

    test_data = pd.concat([normal, fraud]).drop(columns=["Class"])
    overlap = audit_demo_overlap(
        test_data,
        splits["X_train_raw"],
        bundle["features"],
        holdout_X=splits["X_test_raw"],
        check_index=True,
    )

    if (
        overlap["index_overlap_with_train"] != 0
        or overlap["exact_feature_overlap_with_train"] != 0
        or overlap["matched_in_holdout_pool"] != len(test_data)
    ):
        raise RuntimeError(f"Unexpected training overlap detected: {overlap}")

    test_data.to_csv("test_transactions.csv", index=False)

    print("Leakage-free test_transactions.csv created successfully!")
    print("Total transactions:", len(test_data))
    print("Sampling pool (unseen duplicate-free final test):", len(test_pool))
    print("Training overlap check:", overlap)


if __name__ == "__main__":
    main()
