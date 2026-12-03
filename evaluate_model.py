"""Leakage-audited evaluation report for the frozen FraudGuard Random Forest model.

Evaluates models/fraudguard_model.pkl strictly on unseen holdout partitions:
  - Validation (50% of 20% holdout = 10% total): threshold selection (0.30 vs 0.50)
  - Final Test (50% of 20% holdout = 10% total): single-pass final evaluation

Reports both raw holdout partitions and exact-duplicate-excluded holdout partitions
to document the 344 cross-split exact duplicate feature vectors present in creditcard.csv.
"""

from __future__ import annotations

import json
import joblib
import pandas as pd

from core.model_evaluation import (
    DEFAULT_RANDOM_STATE,
    audit_demo_overlap,
    build_frozen_model_holdout_splits,
    evaluate_final_test_once,
    file_sha256,
    select_threshold_on_validation,
)

MODEL_PATH = "models/fraudguard_model.pkl"


def _evaluate_partition(
    data: pd.DataFrame,
    model,
    scaler,
    features: list[str],
    exclude_train_duplicates: bool,
) -> dict:
    splits = build_frozen_model_holdout_splits(
        data,
        scaler=scaler,
        features=features,
        target_col="Class",
        random_state=DEFAULT_RANDOM_STATE,
        exclude_train_duplicates=exclude_train_duplicates,
    )

    val_probs = model.predict_proba(splits["X_val_scaled"])[:, 1]
    val_sel = select_threshold_on_validation(
        splits["y_val"],
        val_probs,
        candidate_thresholds=(0.30, 0.50),
        criterion="f1_score",
    )

    test_probs = model.predict_proba(splits["X_test_scaled"])[:, 1]
    final_eval = evaluate_final_test_once(
        splits["y_test"],
        test_probs,
        selected_threshold=val_sel["selected_threshold"],
        reference_thresholds=(0.30, 0.50),
    )

    return {
        "exclude_train_duplicates": exclude_train_duplicates,
        "scaler_matches_train_80": splits["scaler_matches_train_80"],
        "holdout_duplicate_overlap_count": splits["holdout_duplicate_overlap_count"],
        "overlap_checks": splits["overlap_checks"],
        "val_size": len(splits["y_val"]),
        "val_frauds": int((splits["y_val"] == 1).sum()),
        "test_size": len(splits["y_test"]),
        "test_frauds": int((splits["y_test"] == 1).sum()),
        "validation": val_sel,
        "final_test": final_eval,
    }


def main() -> None:
    """Run complete audit & evaluation without modifying models/fraudguard_model.pkl."""
    model_sha = file_sha256(MODEL_PATH)
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = list(bundle["features"])

    data = pd.read_csv("dataset/creditcard.csv")

    raw_holdout_eval = _evaluate_partition(
        data, model, scaler, features, exclude_train_duplicates=False
    )
    clean_holdout_eval = _evaluate_partition(
        data, model, scaler, features, exclude_train_duplicates=True
    )

    demo_df = pd.read_csv("test_transactions.csv")
    ref_splits = build_frozen_model_holdout_splits(
        data, scaler=scaler, features=features, exclude_train_duplicates=True
    )
    demo_overlap = audit_demo_overlap(
        demo_df,
        ref_splits["X_train_raw"],
        features,
        holdout_X=ref_splits["X_test_raw"],
        check_index=False,
    )

    report = {
        "model_path": MODEL_PATH,
        "model_sha256": model_sha,
        "feature_count": len(features),
        "raw_holdout_evaluation": raw_holdout_eval,
        "duplicate_free_holdout_evaluation": clean_holdout_eval,
        "demo_csv_overlap": demo_overlap,
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
