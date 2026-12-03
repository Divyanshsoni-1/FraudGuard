"""Leakage-free model benchmark script using 60/20/20 Train/Validation/Test splits.

Trains baseline estimators strictly on the 60% training split, compares decision
thresholds (0.30 vs 0.50) exclusively on the 20% validation split, and performs a
single final evaluation pass on the untouched 20% test split.

Note: Never overwrites models/fraudguard_model.pkl.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from core.model_evaluation import (
    DEFAULT_RANDOM_STATE,
    build_stratified_splits,
    evaluate_final_test_once,
    select_threshold_on_validation,
)


def _format_metrics(label: str, metrics: dict) -> str:
    return (
        f"{label} (thr={metrics['threshold']:.2f}): "
        f"Acc={metrics['accuracy']:.4f}, Prec={metrics['precision']:.4f}, "
        f"Rec={metrics['recall']:.4f}, F1={metrics['f1_score']:.4f}, "
        f"ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, "
        f"FP={metrics['fp']}, FN={metrics['fn']}"
    )


def main() -> None:
    """Benchmark models using validation-only threshold selection and untouched final test."""
    data = pd.read_csv("dataset/creditcard.csv")
    splits = build_stratified_splits(
        data,
        target_col="Class",
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
        random_state=DEFAULT_RANDOM_STATE,
    )

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=DEFAULT_RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=DEFAULT_RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    for name, clf in models.items():
        print(f"\n============================== {name} ==============================")
        clf.fit(splits["X_train"], splits["y_train"])

        # Step 1: Validation-only threshold selection (0.30 vs 0.50)
        val_probs = clf.predict_proba(splits["X_val"])[:, 1]
        val_sel = select_threshold_on_validation(
            splits["y_val"],
            val_probs,
            candidate_thresholds=(0.30, 0.50),
            criterion="f1_score",
        )
        print("Validation Threshold Comparison (Used Exclusively for Selection):")
        for cand in val_sel["all_candidates"]:
            print("  " + _format_metrics("Val", cand))
        chosen_thr = val_sel["selected_threshold"]
        print(f"Selected Threshold (Validation F1): {chosen_thr:.2f}")

        # Step 2: Single-pass evaluation on untouched Final Test split
        test_probs = clf.predict_proba(splits["X_test"])[:, 1]
        final_res = evaluate_final_test_once(
            splits["y_test"],
            test_probs,
            selected_threshold=chosen_thr,
            reference_thresholds=(0.30, 0.50),
        )
        print("Final Untouched Test Evaluation:")
        for thr_metrics in final_res["threshold_comparisons"].values():
            print("  " + _format_metrics("Test", thr_metrics))
            print(f"    Confusion Matrix: {thr_metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
