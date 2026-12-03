"""Unit tests for multi-dataset registry isolation, detection, and SQLite dataset_type."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from core.dataset_registry import (
    DEFAULT_PIPELINE_ID,
    detect_matching_pipeline_ids,
    get_pipeline_spec,
    list_dataset_pipelines,
    load_pipeline_artifacts,
    verify_pipeline_artifact,
)
from core.model_governance import compute_file_sha256
from core.monitoring import sync_alerts_with_results
from core.repository import FraudGuardRepository
from core.risk_scoring import score_transactions
from core.schema_compatibility import inspect_uploaded_dataset


class TestDatasetRegistryAndIsolation(unittest.TestCase):
    def test_frozen_creditcard_artifact_sha256_preserved(self) -> None:
        root = Path(__file__).resolve().parent.parent
        cc_sha = compute_file_sha256(root / "models" / "fraudguard_model.pkl")
        self.assertEqual(
            cc_sha,
            "e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547",
        )
        cc_verif = verify_pipeline_artifact("creditcard")
        self.assertTrue(cc_verif["verified"], msg=str(cc_verif["errors"]))

    def test_registry_specs_are_independent(self) -> None:
        specs = list_dataset_pipelines()
        self.assertEqual([s.pipeline_id for s in specs], ["creditcard", "paysim"])

        cc = get_pipeline_spec(DEFAULT_PIPELINE_ID)
        ps = get_pipeline_spec("paysim")
        self.assertEqual(len(cc.model_features), 30)
        self.assertEqual(len(ps.model_features), 18)
        self.assertNotEqual(cc.model_path, ps.model_path)
        self.assertNotEqual(cc.manifest_path, ps.manifest_path)

    def test_schema_detection_prevents_cross_dataset_contamination(self) -> None:
        cc = get_pipeline_spec("creditcard")
        ps = get_pipeline_spec("paysim")

        cc_df = pd.DataFrame([{col: 0.1 for col in cc.required_raw_columns}])
        ps_df = pd.DataFrame(
            [
                {
                    "step": 600,
                    "type": "TRANSFER",
                    "amount": 5000.0,
                    "oldbalanceOrg": 5000.0,
                    "newbalanceOrig": 0.0,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 5000.0,
                }
            ]
        )
        telco_df = pd.DataFrame([{"customerID": "0001", "Churn": "No", "MonthlyCharges": 55.0}])

        self.assertEqual(detect_matching_pipeline_ids(cc_df), ["creditcard"])
        self.assertEqual(detect_matching_pipeline_ids(ps_df), ["paysim"])
        self.assertEqual(detect_matching_pipeline_ids(telco_df), [])

        # PaySim data checked against Credit Card pipeline must fail schema compatibility!
        cross_compat = inspect_uploaded_dataset(
            ps_df,
            "paysim.csv",
            cc.required_raw_columns,
            categorical_features=cc.categorical_columns,
            pipeline_id=cc.pipeline_id,
            pipeline_label=cc.display_name,
        )
        self.assertFalse(cross_compat["schema_compatible"])
        self.assertEqual(cross_compat["status"], "incompatible_schema")

        # PaySim data checked against PaySim pipeline must reject blank/missing categorical column cleanly.
        bad_ps = ps_df.copy()
        bad_ps.loc[0, "type"] = "   "
        cat_compat = inspect_uploaded_dataset(
            bad_ps,
            "bad_paysim.csv",
            ps.required_raw_columns,
            categorical_features=ps.categorical_columns,
            pipeline_id=ps.pipeline_id,
            pipeline_label=ps.display_name,
        )
        self.assertTrue(cat_compat["schema_compatible"])
        self.assertFalse(cat_compat["ml_ready"])
        self.assertEqual(cat_compat["status"], "invalid_values")

    def test_sqlite_repository_persists_independent_dataset_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = FraudGuardRepository(Path(tmpdir) / "multi.db")
            _, _, ps = load_pipeline_artifacts("paysim")

            raw = pd.DataFrame(
                [
                    {
                        "step": 610,
                        "type": "CASH_OUT",
                        "amount": 25000.0,
                        "oldbalanceOrg": 25000.0,
                        "newbalanceOrig": 0.0,
                        "oldbalanceDest": 0.0,
                        "newbalanceDest": 25000.0,
                    }
                ]
            )
            probs = pd.Series([0.92]).to_numpy()
            risk_df = score_transactions(raw, probs, expected_features=ps.model_features)
            results = pd.DataFrame(
                {
                    "Transaction ID": [1],
                    "Prediction": ["Fraud"],
                    "Fraud Probability (%)": [92.0],
                    "Risk Level": ["High"],
                    "Risk Score (0-100)": [float(risk_df.loc[0, "Risk Score (0-100)"])],
                    "Risk Category": [str(risk_df.loc[0, "Risk Category"])],
                    "Indicator Score": [float(risk_df.loc[0, "Indicator Score"])],
                    "Active Indicators": [str(risk_df.loc[0, "Active Indicators"])],
                    "Unavailable Indicators": [str(risk_df.loc[0, "Unavailable Indicators"])],
                    "Amount Baseline Source": [str(risk_df.loc[0, "Amount Baseline Source"])],
                    "Risk Factors": [str(risk_df.loc[0, "Risk Factors"])],
                    "Alert Status": ["New"],
                }
            )
            alerts = sync_alerts_with_results(results)

            saved = repo.save_analysis_batch(
                results_df=results,
                alerts_df=alerts,
                source_filename="test_paysim_transactions.csv",
                dataset_fingerprint="paysim_fp_1",
                active_threshold=0.30,
                model_id="FraudGuard PaySim Detector",
                model_version="1.0.0",
                model_artifact_hash="hash_ps",
                dataset_type="paysim",
            )
            loaded = repo.load_batch(saved["batch_id"])
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["batch"]["dataset_type"], "paysim")

            # Incompatible upload records dataset_type='incompatible' cleanly
            inc = repo.record_incompatible_batch(
                source_filename="telco.csv",
                row_count=7043,
                dataset_fingerprint="telco_fp",
            )
            self.assertTrue(inc["created"])


if __name__ == "__main__":
    unittest.main()
