"""Unit tests for configurable target-column detection across diverse CSV datasets."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from core.data_quality import (
    analyze_data_quality,
    analyze_target_distribution,
    classify_target_analysis_type,
    detect_target_column,
)


BASE_DIR = Path(__file__).resolve().parent.parent


class TestConfigurableTargetDetection(unittest.TestCase):
    def test_auto_detects_fraud_targets_creditcard_and_paysim(self) -> None:
        cc_df = pd.read_csv(BASE_DIR / "dataset" / "creditcard.csv", nrows=500)
        cc_target = analyze_target_distribution(cc_df)
        self.assertTrue(cc_target["detected"])
        self.assertEqual(cc_target["target_column"], "Class")
        self.assertEqual(cc_target["analysis_type"], "fraud")
        self.assertEqual(cc_target["analysis_label"], "Fraud Target Analysis")
        self.assertEqual(cc_target["non_null_count"], 500)

        paysim_df = pd.read_csv(BASE_DIR / "dataset" / "paysim.csv", nrows=500)
        paysim_target = analyze_target_distribution(paysim_df)
        self.assertTrue(paysim_target["detected"])
        self.assertEqual(paysim_target["target_column"], "isFraud")
        self.assertEqual(paysim_target["analysis_type"], "fraud")
        self.assertEqual(paysim_target["analysis_label"], "Fraud Target Analysis")
        self.assertGreaterEqual(paysim_target["unique_class_count"], 1)

    def test_auto_detects_general_classification_targets_without_fraud_assumption(self) -> None:
        telco_df = pd.DataFrame(
            {
                "customerID": ["C1", "C2", "C3", "C4", "C5"],
                "MonthlyCharges": [29.85, 56.95, 53.85, 42.30, 70.70],
                "Churn": ["No", "No", "Yes", "No", "Yes"],
            }
        )
        telco_target = analyze_target_distribution(telco_df)
        self.assertTrue(telco_target["detected"])
        self.assertEqual(telco_target["target_column"], "Churn")
        self.assertEqual(telco_target["analysis_type"], "general")
        self.assertEqual(telco_target["analysis_label"], "General Classification Target Analysis")
        self.assertNotIn("Fraud", telco_target["analysis_label"])
        self.assertEqual(telco_target["unique_class_count"], 2)
        self.assertEqual(telco_target["class_distribution"]["No"]["count"], 3)
        self.assertEqual(telco_target["class_distribution"]["Yes"]["count"], 2)
        self.assertEqual(telco_target["class_distribution"]["No"]["percentage"], 60.0)
        self.assertEqual(telco_target["class_distribution"]["Yes"]["percentage"], 40.0)
        self.assertEqual(telco_target["imbalance_status"], "Balanced / Moderate")

        for col_name in ("target", "label", "outcome", "Exited", "Survived"):
            kind, label = classify_target_analysis_type(col_name)
            self.assertEqual(kind, "general")
            self.assertEqual(label, "General Classification Target Analysis")

        for fraud_col in ("Class", "isFraud", "fraud", "is_fraud", "fraud_bool", "FRAUD_BOOL", "Fraud_Bool"):
            kind, label = classify_target_analysis_type(fraud_col)
            self.assertEqual(kind, "fraud")
            self.assertEqual(label, "Fraud Target Analysis")

    def test_fraud_candidate_takes_priority_and_no_target_skips_cleanly(self) -> None:
        mixed_df = pd.DataFrame({"label": ["A", "B"], "is_fraud": [0, 1]})
        detected = detect_target_column(mixed_df)
        self.assertTrue(detected["detected"])
        self.assertEqual(detected["target_column"], "is_fraud")
        self.assertEqual(detected["analysis_type"], "fraud")

        no_target_df = pd.DataFrame(
            {
                "product_id": ["P1", "P2", "P3"],
                "price": [10.0, 20.0, 30.0],
                "region": ["North", "South", "East"],
            }
        )
        dq = analyze_data_quality(no_target_df)
        target = dq["target_imbalance"]
        self.assertFalse(target["detected"])
        self.assertIsNone(target["target_column"])
        self.assertEqual(target["analysis_type"], "none")
        self.assertEqual(target["analysis_label"], "No Target Selected")
        self.assertEqual(target["imbalance_status"], "Skipped (No Target Selected)")
        self.assertEqual(target["class_distribution"], {})

    def test_manual_selection_skip_missing_and_high_cardinality_safeguards(self) -> None:
        df = pd.DataFrame(
            {
                "feature_a": [1, 2, 3, 4, 5, 6],
                "Segment": ["Retail", "SMB", "Retail", np.nan, "Enterprise", "Retail"],
                "RowID": [f"ID_{i}" for i in range(6)],
            }
        )
        # Auto-detection skips because no recognized target name exists
        self.assertFalse(analyze_target_distribution(df)["detected"])

        # Manual target selection analyzes non-null counts accurately and marks general type
        manual_seg = analyze_target_distribution(df, target_column="Segment")
        self.assertTrue(manual_seg["detected"])
        self.assertEqual(manual_seg["analysis_type"], "general")
        self.assertEqual(manual_seg["selection_source"], "manual")
        self.assertEqual(manual_seg["unique_class_count"], 3)
        self.assertEqual(manual_seg["non_null_count"], 5)
        self.assertEqual(manual_seg["missing_count"], 1)

        # Explicit None skips target analysis even when auto-detectable column exists
        df_with_churn = df.assign(Churn=["No", "Yes", "No", "No", "Yes", "No"])
        skipped = analyze_target_distribution(df_with_churn, target_column=None)
        self.assertFalse(skipped["detected"])
        self.assertEqual(skipped["analysis_type"], "none")
        self.assertEqual(skipped["imbalance_status"], "Skipped (No Target Selected)")

        # High-cardinality safeguard (e.g., selecting ID/continuous column manually)
        hi_df = pd.DataFrame({"UserKey": [f"U_{i}" for i in range(120)]})
        hi_target = analyze_target_distribution(hi_df, target_column="UserKey")
        self.assertTrue(hi_target["detected"])
        self.assertTrue(hi_target["high_cardinality"])
        self.assertTrue(hi_target["classes_truncated"])
        self.assertEqual(hi_target["unique_class_count"], 120)
        self.assertLessEqual(len(hi_target["class_distribution"]), 50)
        self.assertLessEqual(len(hi_target["chart_distribution"]), 12)

    def test_detects_fraud_bool_case_insensitively_and_preserves_priorities(self) -> None:
        for col_variant in ("fraud_bool", "FRAUD_BOOL", "Fraud_Bool"):
            df_fb = pd.DataFrame(
                {
                    "income": [0.1, 0.5, 0.9, 0.2],
                    col_variant: [0, 0, 1, 0],
                    "target": ["A", "B", "A", "B"],
                }
            )
            res = analyze_target_distribution(df_fb)
            self.assertTrue(res["detected"])
            self.assertEqual(res["target_column"], col_variant)
            self.assertEqual(res["analysis_type"], "fraud")
            self.assertEqual(res["analysis_label"], "Fraud Target Analysis")
            self.assertEqual(res["unique_class_count"], 2)

        # Higher-priority fraud targets retain precedence over fraud_bool
        df_priority = pd.DataFrame({"fraud_bool": [0, 1], "Class": [0, 1], "Churn": ["No", "Yes"]})
        det = detect_target_column(df_priority)
        self.assertEqual(det["target_column"], "Class")
        self.assertEqual(det["analysis_type"], "fraud")

        # General targets are still never misclassified as fraud
        df_general = pd.DataFrame({"Exited": [0, 1, 0], "income": [10, 20, 30]})
        gen_res = analyze_target_distribution(df_general)
        self.assertEqual(gen_res["target_column"], "Exited")
        self.assertEqual(gen_res["analysis_type"], "general")
        self.assertEqual(gen_res["analysis_label"], "General Classification Target Analysis")


if __name__ == "__main__":
    unittest.main()
