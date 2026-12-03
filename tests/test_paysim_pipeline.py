"""Unit tests for PaySim preprocessing, leakage controls, artifact integrity, and scoring."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from core.dataset_registry import load_pipeline_artifacts, score_batch_with_pipeline, verify_pipeline_artifact
from core.drift_monitoring import analyze_runtime_drift
from core.explainability import compute_global_shap, explain_transaction_shap, is_shap_available
from core.paysim_pipeline import (
    PAYSIM_ENGINEERED_FEATURES,
    PAYSIM_EXCLUDED_COLUMNS,
    PAYSIM_MONITORED_DRIFT_FEATURES,
    PAYSIM_RAW_REQUIRED_COLUMNS,
    engineer_paysim_features,
    predict_paysim_probabilities,
)
from core.risk_scoring import score_transactions


class TestPaySimPipeline(unittest.TestCase):
    def _sample_paysim_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "step": 600,
                    "type": "TRANSFER",
                    "amount": 150000.0,
                    "oldbalanceOrg": 150000.0,
                    "newbalanceOrig": 0.0,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 0.0,
                    "nameOrig": "C100",
                    "nameDest": "C200",
                    "isFlaggedFraud": 0,
                    "isFraud": 1,
                },
                {
                    "step": 605,
                    "type": "CASH_OUT",
                    "amount": 150000.0,
                    "oldbalanceOrg": 150000.0,
                    "newbalanceOrig": 0.0,
                    "oldbalanceDest": 10000.0,
                    "newbalanceDest": 160000.0,
                    "nameOrig": "C101",
                    "nameDest": "C201",
                    "isFlaggedFraud": 0,
                    "isFraud": 1,
                },
                {
                    "step": 610,
                    "type": "PAYMENT",
                    "amount": 1200.0,
                    "oldbalanceOrg": 25000.0,
                    "newbalanceOrig": 23800.0,
                    "oldbalanceDest": 5000.0,
                    "newbalanceDest": 6200.0,
                    "nameOrig": "C102",
                    "nameDest": "M300",
                    "isFlaggedFraud": 0,
                    "isFraud": 0,
                },
            ]
        )

    def test_engineer_features_is_deterministic_and_excludes_leakage(self) -> None:
        raw_df = self._sample_paysim_df()
        original_snapshot = raw_df.copy(deep=True)

        engineered = engineer_paysim_features(raw_df)
        self.assertEqual(list(engineered.columns), list(PAYSIM_ENGINEERED_FEATURES))
        self.assertEqual(len(engineered.columns), 18)
        for col in PAYSIM_EXCLUDED_COLUMNS:
            self.assertNotIn(col, engineered.columns)

        # Input DataFrame must remain untouched.
        pd.testing.assert_frame_equal(raw_df, original_snapshot)

        # Row 0: orig emptied (150k -> 0), dest did not change (error = +150k)
        self.assertAlmostEqual(float(engineered.loc[0, "orig_balance_diff"]), 150000.0)
        self.assertAlmostEqual(float(engineered.loc[0, "dest_balance_diff"]), 0.0)
        self.assertAlmostEqual(float(engineered.loc[0, "orig_error_balance"]), 0.0)
        self.assertAlmostEqual(float(engineered.loc[0, "dest_error_balance"]), 150000.0)
        self.assertEqual(float(engineered.loc[0, "orig_emptied_flag"]), 1.0)
        self.assertEqual(float(engineered.loc[0, "type_TRANSFER"]), 1.0)
        self.assertEqual(float(engineered.loc[0, "type_PAYMENT"]), 0.0)

        # Changing excluded leakage/ID columns must yield identical engineered matrix.
        perturbed = raw_df.copy()
        perturbed["nameOrig"] = ["X1", "X2", "X3"]
        perturbed["isFlaggedFraud"] = [1, 1, 1]
        perturbed["isFraud"] = [0, 0, 1]
        engineered_perturbed = engineer_paysim_features(perturbed)
        pd.testing.assert_frame_equal(engineered, engineered_perturbed)

    def test_engineer_features_rejects_missing_columns_invalid_type_or_nan(self) -> None:
        raw_df = self._sample_paysim_df()[list(PAYSIM_RAW_REQUIRED_COLUMNS)]

        with self.assertRaises(ValueError):
            engineer_paysim_features(raw_df.drop(columns=["type"]))

        blank_type = raw_df.copy()
        blank_type.loc[0, "type"] = "   "
        with self.assertRaises(ValueError):
            engineer_paysim_features(blank_type)

        unseen_type = raw_df.copy()
        unseen_type.loc[0, "type"] = "WIRE_TRANSFER"
        unseen_eng = engineer_paysim_features(unseen_type)
        self.assertEqual(
            float(
                unseen_eng.loc[
                    0,
                    ["type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"],
                ].sum()
            ),
            0.0,
        )

        bad_num = raw_df.copy()
        bad_num.loc[1, "amount"] = np.nan
        with self.assertRaises(ValueError):
            engineer_paysim_features(bad_num)

    def test_paysim_model_artifact_verification_and_independent_scoring(self) -> None:
        verif = verify_pipeline_artifact("paysim")
        self.assertTrue(verif["verified"], msg=str(verif["errors"]))

        bundle, manifest_verif, spec = load_pipeline_artifacts("paysim")
        self.assertEqual(spec.pipeline_id, "paysim")
        self.assertEqual(list(bundle["features"]), list(PAYSIM_ENGINEERED_FEATURES))

        raw_df = self._sample_paysim_df()
        direct_probs, _ = predict_paysim_probabilities(raw_df, bundle)
        probs, X_eng = score_batch_with_pipeline(raw_df, bundle, spec)
        np.testing.assert_allclose(direct_probs, probs)
        self.assertEqual(len(probs), len(raw_df))
        self.assertEqual(list(X_eng.columns), list(PAYSIM_ENGINEERED_FEATURES))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

        # Fraud-like transfer row should score strongly higher than small PAYMENT row.
        self.assertGreater(float(probs[0]), float(probs[2]))

        # Holdout test CSV created alongside PaySim training exists & scores cleanly
        holdout_csv = Path(__file__).resolve().parent.parent / "test_paysim_transactions.csv"
        self.assertTrue(holdout_csv.exists())
        sample_holdout = pd.read_csv(holdout_csv)
        self.assertEqual(list(sample_holdout.columns), list(PAYSIM_RAW_REQUIRED_COLUMNS))
        holdout_probs, _ = score_batch_with_pipeline(sample_holdout, bundle, spec)
        self.assertEqual(len(holdout_probs), len(sample_holdout))

        # Independent risk scoring, drift monitoring, and SHAP explainability
        risk_df = score_transactions(raw_df, probs, expected_features=spec.model_features)
        self.assertEqual(len(risk_df), len(raw_df))

        drift = analyze_runtime_drift(
            raw_df,
            manifest=manifest_verif["manifest"],
            monitored_features=PAYSIM_MONITORED_DRIFT_FEATURES,
        )
        self.assertEqual(drift["evaluated_feature_count"], len(PAYSIM_MONITORED_DRIFT_FEATURES))
        self.assertTrue(drift["time_extrapolation"]["evaluated"])

        if is_shap_available():
            global_shap = compute_global_shap(
                raw_df,
                bundle["model"],
                bundle.get("scaler"),
                spec.model_features,
                max_samples=10,
                feature_transform=spec.preprocess_fn,
            )
            self.assertEqual(global_shap["shap_matrix"].shape, (len(raw_df), 18))
            local_shap = explain_transaction_shap(
                raw_df.iloc[[0]],
                bundle["model"],
                bundle.get("scaler"),
                spec.model_features,
                feature_transform=spec.preprocess_fn,
            )
            self.assertEqual(len(local_shap["contributions_df"]), 18)


if __name__ == "__main__":
    unittest.main()
