"""Unit tests for FraudGuard ML evaluation integrity, splits, thresholds, and demo isolation."""

import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.model_evaluation import (
    DEFAULT_RANDOM_STATE,
    audit_demo_overlap,
    build_frozen_model_holdout_splits,
    build_stratified_splits,
    evaluate_final_test_once,
    evaluate_predictions_at_threshold,
    file_sha256,
    select_threshold_on_validation,
)
import save_model


BASE_DIR = Path(__file__).resolve().parent.parent
EXPECTED_MODEL_SHA256 = "e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547"


class TestModelEvaluationIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model_path = BASE_DIR / "models" / "fraudguard_model.pkl"
        cls.bundle = joblib.load(cls.model_path)
        cls.df = pd.read_csv(BASE_DIR / "dataset" / "creditcard.csv")

    def test_production_model_artifact_unmodified(self) -> None:
        self.assertEqual(file_sha256(str(self.model_path)), EXPECTED_MODEL_SHA256)
        self.assertEqual(len(self.bundle["features"]), 30)
        self.assertEqual(self.bundle["model"].n_features_in_, 30)
        with self.assertRaises(RuntimeError):
            save_model.main()

    def test_three_way_stratified_split_and_scaler_isolation(self) -> None:
        splits = build_stratified_splits(
            self.df,
            target_col="Class",
            train_ratio=0.60,
            val_ratio=0.20,
            test_ratio=0.20,
            random_state=DEFAULT_RANDOM_STATE,
        )
        self.assertEqual(splits["overlap_checks"]["train_val_index_overlap"], 0)
        self.assertEqual(splits["overlap_checks"]["train_test_index_overlap"], 0)
        self.assertEqual(splits["overlap_checks"]["val_test_index_overlap"], 0)

        n_total = len(self.df)
        self.assertAlmostEqual(len(splits["X_train"]) / n_total, 0.60, places=3)
        self.assertAlmostEqual(len(splits["X_val"]) / n_total, 0.20, places=3)
        self.assertAlmostEqual(len(splits["X_test"]) / n_total, 0.20, places=3)

        # Scaler was fit strictly on X_train (scaled train Time/Amount mean == 0, != full dataset mean)
        self.assertTrue(np.allclose(splits["X_train"][["Time", "Amount"]].mean().to_numpy(), 0.0, atol=1e-9))
        full_means = self.df[["Time", "Amount"]].mean().to_numpy()
        self.assertFalse(np.allclose(splits["scaler"].mean_, full_means, atol=1.0))

    def test_frozen_holdout_splits_disjoint_from_training(self) -> None:
        splits = build_frozen_model_holdout_splits(
            self.df,
            scaler=self.bundle["scaler"],
            features=self.bundle["features"],
            exclude_train_duplicates=True,
        )
        self.assertTrue(splits["scaler_matches_train_80"])
        self.assertGreater(splits["holdout_duplicate_overlap_count"], 0)
        self.assertEqual(splits["overlap_checks"]["train_val_index_overlap"], 0)
        self.assertEqual(splits["overlap_checks"]["train_test_index_overlap"], 0)
        self.assertEqual(splits["overlap_checks"]["val_test_index_overlap"], 0)
        self.assertEqual(splits["overlap_checks"]["val_train_exact_row_duplicates"], 0)
        self.assertEqual(splits["overlap_checks"]["test_train_exact_row_duplicates"], 0)

    def test_demo_csv_has_zero_training_overlap_and_exact_schema(self) -> None:
        demo_df = pd.read_csv(BASE_DIR / "test_transactions.csv")
        self.assertEqual(demo_df.shape, (100, 30))
        self.assertEqual(list(demo_df.columns), list(self.bundle["features"]))

        splits = build_frozen_model_holdout_splits(
            self.df,
            scaler=self.bundle["scaler"],
            features=self.bundle["features"],
            exclude_train_duplicates=True,
        )
        overlap = audit_demo_overlap(
            demo_df,
            splits["X_train_raw"],
            self.bundle["features"],
            holdout_X=splits["X_test_raw"],
            check_index=False,
        )
        self.assertEqual(overlap["exact_feature_overlap_with_train"], 0)
        self.assertEqual(overlap["matched_in_holdout_pool"], 100)

    def test_metrics_pr_auc_and_validation_threshold_selection(self) -> None:
        y_val = np.array([0, 0, 0, 0, 1, 1, 0, 1])
        val_probs = np.array([0.05, 0.20, 0.35, 0.45, 0.32, 0.90, 0.10, 0.80])

        m30 = evaluate_predictions_at_threshold(y_val, val_probs, 0.30)
        m50 = evaluate_predictions_at_threshold(y_val, val_probs, 0.50)

        self.assertEqual(m30["fp"], 2)
        self.assertEqual(m30["fn"], 0)
        self.assertEqual(m50["fp"], 0)
        self.assertEqual(m50["fn"], 1)
        self.assertIsNotNone(m30["pr_auc"])
        self.assertIsNotNone(m30["roc_auc"])
        self.assertEqual(sum(sum(r) for r in m30["confusion_matrix"]), len(y_val))

        sel = select_threshold_on_validation(y_val, val_probs, candidate_thresholds=(0.30, 0.50))
        self.assertEqual(sel["selected_threshold"], 0.50)

        final_eval = evaluate_final_test_once(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.4, 0.4, 0.8]),
            selected_threshold=sel["selected_threshold"],
            reference_thresholds=(0.30, 0.50),
        )
        self.assertEqual(final_eval["threshold_comparisons"][0.30]["fp"], 1)
        self.assertEqual(final_eval["threshold_comparisons"][0.50]["fn"], 1)


if __name__ == "__main__":
    unittest.main()
