"""Unit tests for FraudGuard Phase 3 controlled experiments and chronological holdout."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.experiments import (
    build_candidate_catalog,
    build_chronological_experiment_splits,
    run_controlled_experiments,
    select_validation_threshold_recall_priority,
)
from core.model_evaluation import file_sha256


BASE_DIR = Path(__file__).resolve().parent.parent
EXPECTED_PROD_SHA256 = "e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547"


def _make_synthetic_fraud_df(n_rows: int = 360, seed: int = 42) -> pd.DataFrame:
    """Create a 31-column synthetic transaction DataFrame preserving the exact schema."""
    rng = np.random.default_rng(seed)
    data = {
        "Time": np.sort(rng.uniform(0.0, 172800.0, size=n_rows)),
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=n_rows)
    data["Amount"] = rng.exponential(scale=80.0, size=n_rows)

    y = np.zeros(n_rows, dtype=int)
    fraud_positions = rng.choice(n_rows, size=24, replace=False)
    y[fraud_positions] = 1
    # Inject modest signal on V1/V2 so models beat random guessing cleanly
    data["V1"][y == 1] -= 2.5
    data["V2"][y == 1] += 2.0
    data["Class"] = y

    df = pd.DataFrame(data)
    # Inject 2 exact duplicates to verify deduplication before chronological split
    return pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)


class TestControlledExperiments(unittest.TestCase):
    def test_chronological_splits_strict_ordering_and_zero_leakage(self) -> None:
        df = _make_synthetic_fraud_df()
        splits = build_chronological_experiment_splits(df, deduplicate_exact=True)

        self.assertEqual(len(splits["features"]), 30)
        self.assertEqual(splits["raw_row_count"], 362)
        self.assertEqual(splits["unique_row_count"], 360)

        dev_max_time = max(
            float(splits["X_dev_train_raw"]["Time"].max()),
            float(splits["X_dev_val_raw"]["Time"].max()),
        )
        test_min_time = float(splits["X_chrono_test_raw"]["Time"].min())
        self.assertLess(dev_max_time, test_min_time)

        audit = splits["leakage_audit"]
        self.assertEqual(audit["dev_train_val_overlap"], 0)
        self.assertEqual(audit["dev_chrono_test_overlap"], 0)
        self.assertEqual(audit["dev_vs_chrono_exact_feature_duplicates"], 0)

    def test_validation_threshold_prioritizes_recall_with_precision_guard(self) -> None:
        y_val = np.array([0] * 90 + [1] * 10)
        probs = np.array([0.05] * 88 + [0.25, 0.35] + [0.22] * 3 + [0.35] * 3 + [0.75] * 4)

        sel = select_validation_threshold_recall_priority(
            y_val,
            probs,
            candidate_thresholds=(0.20, 0.30, 0.50),
            min_precision_guard=0.80,
        )
        # At 0.20: TP=10, FP=2 -> Precision=10/12=0.8333 >= 0.80, Recall=1.0
        # At 0.30: TP=7, FP=1 -> Precision=7/8=0.875 >= 0.80, Recall=0.7
        self.assertEqual(sel["selected_threshold"], 0.20)
        self.assertGreaterEqual(sel["selected_validation_metrics"]["precision"], 0.80)

    def test_candidate_catalog_covers_all_four_families(self) -> None:
        families = {spec.family for spec in build_candidate_catalog()}
        self.assertEqual(
            families,
            {"Random Forest", "Extra Trees", "HistGradientBoosting", "Logistic Regression"},
        )

    def test_full_controlled_experiment_pipeline_and_artifact_isolation(self) -> None:
        df = _make_synthetic_fraud_df(n_rows=320, seed=7)
        prod_path = BASE_DIR / "models" / "fraudguard_model.pkl"
        sha_before = file_sha256(str(prod_path))

        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_controlled_experiments(
                df,
                n_cv_splits=3,
                random_state=42,
                save_experiment_dir=tmpdir,
            )

            self.assertIn("winning_candidate", report)
            self.assertIn("chronological_final_test_results", report)
            self.assertIn("total_runtime_seconds", report)
            for row in report["cv_results_on_dev_train"]:
                self.assertEqual(row["completed_folds"], 3)
                self.assertEqual(row["failed_folds"], 0)
                self.assertEqual(len(row["fold_metrics"]), 3)
                self.assertGreaterEqual(row["cv_fit_time_seconds"], 0.0)
            exp_model_path = Path(report["saved_artifacts"]["experimental_model"])
            self.assertTrue(exp_model_path.exists())

            exp_bundle = joblib.load(exp_model_path)
            self.assertEqual(len(exp_bundle["features"]), 30)
            self.assertEqual(exp_bundle["model"].n_features_in_, 30)

        sha_after = file_sha256(str(prod_path))
        self.assertEqual(sha_before, EXPECTED_PROD_SHA256)
        self.assertEqual(sha_after, EXPECTED_PROD_SHA256)


if __name__ == "__main__":
    unittest.main()
