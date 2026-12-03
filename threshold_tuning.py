"""Validation-only threshold analysis for the frozen FraudGuard Random Forest model.

Fixes prior test-set threshold leakage by partitioning ONLY the unseen 20% holdout
of models/fraudguard_model.pkl into disjoint Validation (10% total) and untouched
Final Test (10% total) splits. Threshold selection touches Validation data exclusively.
"""

from __future__ import annotations

import sys

import joblib
import pandas as pd

from core.model_evaluation import (
    DEFAULT_RANDOM_STATE,
    build_frozen_model_holdout_splits,
    evaluate_predictions_at_threshold,
    select_threshold_on_validation,
)


def main() -> None:
    """Sweep thresholds exclusively on the held-out Validation split."""
    bundle = joblib.load("models/fraudguard_model.pkl")
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    data = pd.read_csv("dataset/creditcard.csv")
    splits = build_frozen_model_holdout_splits(
        data,
        scaler=scaler,
        features=features,
        target_col="Class",
        random_state=DEFAULT_RANDOM_STATE,
        exclude_train_duplicates=False,
    )

    val_probs = model.predict_proba(splits["X_val_scaled"])[:, 1]
    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    selection = select_threshold_on_validation(
        splits["y_val"],
        val_probs,
        candidate_thresholds=thresholds,
        criterion="f1_score",
    )

    print("\n===== FRAUDGUARD VALIDATION-ONLY THRESHOLD ANALYSIS =====")
    print(
        f"Validation Samples: {len(splits['y_val']):,} "
        f"(Frauds: {int((splits['y_val'] == 1).sum())}) | "
        f"Train∩Val Index Overlap: {splits['overlap_checks']['train_val_index_overlap']}"
    )

    for row in selection["all_candidates"]:
        print(
            f"\nThreshold: {row['threshold']:.2f} | "
            f"Precision: {row['precision']:.4f} | Recall: {row['recall']:.4f} | "
            f"F1: {row['f1_score']:.4f} | Acc: {row['accuracy']:.4f} | "
            f"ROC-AUC: {row['roc_auc']:.4f} | PR-AUC: {row['pr_auc']:.4f} | "
            f"FP: {row['fp']} | FN: {row['fn']}"
        )
        print(f"Confusion Matrix: {row['confusion_matrix']}")

    cmp_030 = evaluate_predictions_at_threshold(splits["y_val"], val_probs, 0.30)
    cmp_050 = evaluate_predictions_at_threshold(splits["y_val"], val_probs, 0.50)
    print("\nFocused Validation Comparison (0.30 vs 0.50):")
    print(f"  0.30 -> Precision={cmp_030['precision']:.4f}, Recall={cmp_030['recall']:.4f}, F1={cmp_030['f1_score']:.4f}, FP={cmp_030['fp']}, FN={cmp_030['fn']}")
    print(f"  0.50 -> Precision={cmp_050['precision']:.4f}, Recall={cmp_050['recall']:.4f}, F1={cmp_050['f1_score']:.4f}, FP={cmp_050['fp']}, FN={cmp_050['fn']}")
    print(f"Validation-Selected Best Threshold (by F1): {selection['selected_threshold']:.2f}")

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(9, 5))
        plt.plot([r["threshold"] for r in selection["all_candidates"]], [r["precision"] for r in selection["all_candidates"]], marker="o", label="Precision")
        plt.plot([r["threshold"] for r in selection["all_candidates"]], [r["recall"] for r in selection["all_candidates"]], marker="o", label="Recall")
        plt.plot([r["threshold"] for r in selection["all_candidates"]], [r["f1_score"] for r in selection["all_candidates"]], marker="o", label="F1 Score")
        plt.xlabel("Threshold")
        plt.ylabel("Validation Score")
        plt.title("FraudGuard Validation-Only Threshold Comparison")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
