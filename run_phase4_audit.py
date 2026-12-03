"""CLI runner for FraudGuard Phase 4 Temporal Robustness, Calibration & Reliability Audit.

Saves all outputs under models/experiments/phase4/ without modifying
models/fraudguard_model.pkl or app.py.
"""

from __future__ import annotations

import pandas as pd

from core.phase4_audit import run_phase4_audit


def main() -> None:
    """Run Phase 4 diagnostic audit and print concise summary."""
    raw_df = pd.read_csv("dataset/creditcard.csv")
    report = run_phase4_audit(raw_df)

    print("===== PHASE 4 RELIABILITY AUDIT COMPLETE =====")
    print("Production Model SHA-256:", report["audit_metadata"]["production_model_sha256"])

    print("\n--- 1. Split Prevalence & Summary ---")
    for k, v in report["temporal_distribution_analysis"]["split_summaries"].items():
        print(
            f"  {k:15s}: rows={v['rows']:,}, frauds={v['fraud_count']}, "
            f"prevalence={v['fraud_prevalence_pct']:.4f}%, "
            f"Time=[{v['time_min']:.0f}, {v['time_max']:.0f}], "
            f"Amount mean={v['amount_mean']:.2f} (p99={v['amount_p99']:.2f})"
        )

    print("\n--- 2. Calibration Comparison (Brier Score / ECE) ---")
    for key in (
        "frozen_production_rf_unseen_holdout_val",
        "frozen_production_rf_unseen_holdout_test",
        "rf_dev_uncalibrated_val",
        "rf_dev_uncalibrated_chrono",
        "hgb_uncalibrated_val",
        "hgb_uncalibrated_chrono",
    ):
        c = report["probability_calibration"][key]
        print(
            f"  {key:44s} | Brier={c['brier_score']:.6f}, ECE={c['ece_10bin_uniform']:.6f}, "
            f"mean_pred={c['mean_predicted_prob']:.5f}, obs={c['observed_fraud_rate']:.5f}, "
            f"ratio={c['predicted_to_observed_ratio']}"
        )

    for key in (
        "rf_dev_sigmoid_cal_on_val_evaluated_chrono",
        "rf_dev_isotonic_cal_on_val_evaluated_chrono",
        "hgb_sigmoid_cal_on_val_evaluated_chrono",
        "hgb_isotonic_cal_on_val_evaluated_chrono",
    ):
        cal = report["probability_calibration"][key]["calibration"]
        m50 = report["probability_calibration"][key]["metrics_by_threshold"]["0.50"]
        print(
            f"  {key:44s} | Brier={cal['brier_score']:.6f}, ECE={cal['ece_10bin_uniform']:.6f}, "
            f"@0.50 Prec={m50['precision']:.4f}, Rec={m50['recall']:.4f}, F1={m50['f1_score']:.4f}, FP={m50['fp']}, FN={m50['fn']}"
        )

    print("\n--- 3. Production Recommendation ---")
    print(" ", report["production_recommendation"])
    print("Saved Artifacts:", report.get("saved_artifacts"))


if __name__ == "__main__":
    main()
