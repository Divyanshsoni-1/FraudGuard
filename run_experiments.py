"""CLI runner for FraudGuard Phase 3 controlled model experimentation.

Runs 5-fold Stratified CV on Dev Train, threshold/model selection on Dev Validation,
and single-pass evaluation on the untouched Chronological Final Holdout.
Never modifies models/fraudguard_model.pkl or app.py.
"""

from __future__ import annotations

import pandas as pd

from core.experiments import run_controlled_experiments
from core.model_evaluation import file_sha256

PROD_MODEL_PATH = "models/fraudguard_model.pkl"


def main() -> None:
    """Execute Phase 3 experiments and print compact audit summary."""
    sha_before = file_sha256(PROD_MODEL_PATH)
    df = pd.read_csv("dataset/creditcard.csv")

    report = run_controlled_experiments(
        df,
        n_cv_splits=5,
        progress_callback=lambda msg: print(msg, flush=True),
    )
    sha_after = file_sha256(PROD_MODEL_PATH)

    print("===== PHASE 3 CONTROLLED EXPERIMENTATION SUMMARY =====")
    print(f"Production Model SHA256 Unchanged: {sha_before == sha_after} ({sha_after})")
    print("Split Audit:", report["split_strategy"]["leakage_audit"])

    print("\n--- 1. Stratified 5-Fold CV Results (Dev Train Only) ---")
    for row in report["cv_results_on_dev_train"]:
        oof = row["oof_summary_at_050"]
        print(
            f"  {row['config_name']:32s} | folds={row['completed_folds']}/{row['n_splits']} (failed={row['failed_folds']}, "
            f"min_pos={row['min_fold_positives']}, fit={row['cv_fit_time_seconds']:.2f}s, warn={len(row['warnings_captured'])}) | "
            f"CV PR-AUC={row['mean_fold_pr_auc']:.4f}±{row['std_fold_pr_auc']:.4f} | ROC-AUC={row['mean_fold_roc_auc']:.4f} | "
            f"OOF@0.50 Rec={oof['recall']:.4f}, Prec={oof['precision']:.4f}, F1={oof['f1_score']:.4f}, FP={oof['fp']}, FN={oof['fn']}"
        )
        for fm in row["fold_metrics"]:
            print(
                f"      Fold {fm['fold']}: n={fm['sample_count']:,} (pos={fm['positive_count']}), "
                f"fit={fm['fit_time_seconds']:.2f}s, PR-AUC={fm['pr_auc']:.4f}, ROC-AUC={fm['roc_auc']:.4f}, "
                f"Rec={fm['recall']:.4f}, Prec={fm['precision']:.4f}, F1={fm['f1_score']:.4f}, FP={fm['fp']}, FN={fm['fn']}"
            )

    print("\n--- 2. Dev Validation Selection Results ---")
    for label, v in report["validation_selection_results"].items():
        m = v["selected_validation_metrics"]
        print(
            f"  {label:26s} | refit={v['refit_time_seconds']:.2f}s (warn={len(v['refit_warnings'])}) | "
            f"thr={v['selected_threshold']:.2f} ({v['selection_rule']}) | "
            f"PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
            f"Rec={m['recall']:.4f}, Prec={m['precision']:.4f}, F1={m['f1_score']:.4f}, "
            f"FP={m['fp']}, FN={m['fn']}"
        )

    win = report["winning_candidate"]
    print(f"\nValidation-Selected Winner: {win['label']} ({win['config_name']}) @ threshold={win['selected_threshold']:.2f}")

    print("\n--- 3. Untouched Chronological Final Holdout Evaluation ---")
    for label, t in report["chronological_final_test_results"].items():
        m = t["selected_test_metrics"]
        print(
            f"  {label:26s} @ thr={m['threshold']:.2f} | "
            f"PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
            f"Acc={m['accuracy']:.4f}, Rec={m['recall']:.4f}, Prec={m['precision']:.4f}, F1={m['f1_score']:.4f}, "
            f"FP={m['fp']}, FN={m['fn']}, CM={m['confusion_matrix']}"
        )

    print(f"\nTotal Runtime: {report['total_runtime_seconds']:.2f}s")
    print("Saved Experimental Artifacts:", report.get("saved_artifacts"))


if __name__ == "__main__":
    main()
