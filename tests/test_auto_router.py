"""Unit tests for dataset-agnostic automatic model routing and isolation."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.auto_router import (
    inspect_and_route_dataset,
    prepare_routed_model_inputs,
    run_routed_inference,
)
from core.dataset_registry import get_pipeline_spec, load_pipeline_artifacts
from core.model_governance import compute_file_sha256

FORBIDDEN_PUBLIC_TERMS = (
    "credit card",
    "creditcard",
    "paysim",
    "random forest",
    "randomforest",
    "histgradientboosting",
    "fraudguard_model",
    "paysim_fraud_model",
)


class TestAutoRouter(unittest.TestCase):
    def _assert_neutral_public_messaging(self, route: dict) -> None:
        public_blob = " ".join(
            [
                str(route.get("public_status_label", "")),
                str(route.get("public_message", "")),
            ]
        ).lower()
        for term in FORBIDDEN_PUBLIC_TERMS:
            self.assertNotIn(
                term,
                public_blob,
                msg=f"Public message leaked internal identifier '{term}': {public_blob}",
            )

    def _sample_creditcard_df(self, rows: int = 4) -> pd.DataFrame:
        cc_spec = get_pipeline_spec("creditcard")
        rng = np.random.default_rng(7)
        data = {col: rng.normal(0.0, 1.0, size=rows) for col in cc_spec.required_raw_columns}
        data["Time"] = np.linspace(100.0, 500.0, rows)
        data["Amount"] = np.linspace(12.5, 450.0, rows)
        return pd.DataFrame(data)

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
                },
                {
                    "step": 605,
                    "type": "PAYMENT",
                    "amount": 420.0,
                    "oldbalanceOrg": 12000.0,
                    "newbalanceOrig": 11580.0,
                    "oldbalanceDest": 1000.0,
                    "newbalanceDest": 1420.0,
                },
            ]
        )

    def test_exact_creditcard_schema_and_shuffled_feature_ordering(self) -> None:
        df = self._sample_creditcard_df(rows=5)
        reversed_cols = list(reversed(df.columns.tolist()))
        df_shuffled = df[reversed_cols].copy()

        route = inspect_and_route_dataset(df_shuffled, dataset_name="batch_a.csv")
        self.assertTrue(route["compatible"])
        self.assertTrue(route["ml_ready"])
        self.assertEqual(route["route_status"], "compatible")
        self.assertEqual(route["internal"]["pipeline_id"], "creditcard")
        self.assertTrue(route["internal"]["model_verified"])
        self._assert_neutral_public_messaging(route)

        cc_spec = get_pipeline_spec("creditcard")
        ordered_df = prepare_routed_model_inputs(df_shuffled, cc_spec)
        self.assertEqual(list(ordered_df.columns), list(cc_spec.required_raw_columns))

        result = run_routed_inference(df_shuffled, dataset_name="batch_a.csv")
        self.assertTrue(result["scored"])
        self.assertEqual(len(result["probabilities"]), 5)
        self.assertEqual(list(result["model_inputs"].columns), list(cc_spec.model_features))

    def test_exact_paysim_schema_and_context_columns_isolation(self) -> None:
        df = self._sample_paysim_df()
        df["merchant_note"] = ["note_1", "note_2"]
        df["nameOrig"] = ["C_ORIG_1", "C_ORIG_2"]
        df["nameDest"] = ["C_DEST_1", "C_DEST_2"]
        df["isFlaggedFraud"] = [1, 0]
        df["isFraud"] = [0, 1]  # Inverted label to ensure zero leakage into model

        shuffled = df[list(reversed(df.columns.tolist()))].copy()
        snapshot = shuffled.copy(deep=True)

        route = inspect_and_route_dataset(shuffled, dataset_name="mobile_ledger.csv")
        self.assertTrue(route["compatible"])
        self.assertTrue(route["ml_ready"])
        self.assertEqual(route["internal"]["pipeline_id"], "paysim")
        self.assertEqual(
            set(route["context_columns"]),
            {"merchant_note", "nameOrig", "nameDest", "isFlaggedFraud", "isFraud"},
        )
        self._assert_neutral_public_messaging(route)

        res_with_context = run_routed_inference(shuffled, dataset_name="mobile_ledger.csv")
        res_clean = run_routed_inference(df[list(get_pipeline_spec("paysim").required_raw_columns)])
        self.assertTrue(res_with_context["scored"])
        np.testing.assert_allclose(res_with_context["probabilities"], res_clean["probabilities"])
        pd.testing.assert_frame_equal(shuffled, snapshot)

    def test_missing_required_columns_and_no_fuzzy_guessing(self) -> None:
        # Contains subset/similar column names ("amount", "Time", "V1", "step") -> must NOT guess
        partial_df = pd.DataFrame(
            [
                {"step": 1, "Time": 10.0, "Amount": 55.0, "amount": 55.0, "V1": 0.2, "V2": -0.3}
            ]
        )
        with patch("core.auto_router.load_pipeline_artifacts") as mock_load:
            route = inspect_and_route_dataset(partial_df, dataset_name="partial.csv")
            result = run_routed_inference(partial_df, dataset_name="partial.csv")
            mock_load.assert_not_called()

        self.assertFalse(route["compatible"])
        self.assertFalse(route["ml_ready"])
        self.assertEqual(route["route_status"], "universal_only")
        self.assertIsNone(route["internal"]["pipeline_id"])
        self.assertFalse(result["scored"])
        self.assertIsNone(result["probabilities"])
        self._assert_neutral_public_messaging(route)

    def test_arbitrary_csv_fallback_never_invokes_model(self) -> None:
        arbitrary_df = pd.DataFrame(
            [
                {"customer_id": "A1", "tenure": 12, "Churn": "No", "charges": 49.5},
                {"customer_id": "A2", "tenure": 3, "Churn": "Yes", "charges": 89.0},
            ]
        )
        with patch("core.auto_router.load_pipeline_artifacts") as mock_load:
            res = run_routed_inference(arbitrary_df, dataset_name="arbitrary.csv")
            mock_load.assert_not_called()

        self.assertFalse(res["scored"])
        self.assertIsNone(res["probabilities"])
        self.assertTrue(res["route"]["universal_dq_available"])
        self.assertEqual(res["route"]["route_status"], "universal_only")
        self.assertFalse(res["route"]["compatibility_details"]["ml_ready"])
        self.assertFalse(res["route"]["compatibility_details"]["schema_compatible"])
        self._assert_neutral_public_messaging(res["route"])

    def test_ambiguous_multi_schema_dataset_rejected(self) -> None:
        cc_df = self._sample_creditcard_df(rows=2)
        ps_df = self._sample_paysim_df()
        combined = pd.concat([cc_df, ps_df], axis=1)

        with patch("core.auto_router.load_pipeline_artifacts") as mock_load:
            res = run_routed_inference(combined, dataset_name="conflicting.csv")
            mock_load.assert_not_called()

        self.assertFalse(res["scored"])
        self.assertEqual(res["route"]["route_status"], "ambiguous_schema")
        self.assertFalse(res["route"]["ml_ready"])
        self.assertIsNone(res["route"]["internal"]["pipeline_id"])
        self.assertEqual(set(res["route"]["internal"]["matched_pipeline_ids"]), {"creditcard", "paysim"})
        self._assert_neutral_public_messaging(res["route"])

    def test_invalid_numeric_nan_and_infinity_rejected(self) -> None:
        cc_df = self._sample_creditcard_df(rows=3)

        bad_str = cc_df.copy()
        bad_str["Amount"] = bad_str["Amount"].astype(object)
        bad_str.loc[1, "Amount"] = "not_a_number"

        bad_nan = cc_df.copy()
        bad_nan.loc[0, "V1"] = np.nan

        bad_inf = cc_df.copy()
        bad_inf.loc[2, "V5"] = np.inf

        with patch("core.auto_router.load_pipeline_artifacts") as mock_load:
            for variant in (bad_str, bad_nan, bad_inf):
                res = run_routed_inference(variant, dataset_name="invalid.csv")
                self.assertFalse(res["scored"])
                self.assertFalse(res["route"]["ml_ready"])
                self.assertEqual(res["route"]["route_status"], "invalid_values")
                self._assert_neutral_public_messaging(res["route"])
            mock_load.assert_not_called()

    def test_both_models_independently_loadable_and_hashes_unchanged(self) -> None:
        root = Path(__file__).resolve().parent.parent
        self.assertEqual(
            compute_file_sha256(root / "models" / "fraudguard_model.pkl"),
            "e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547",
        )
        self.assertEqual(
            compute_file_sha256(root / "models" / "paysim_fraud_model.pkl"),
            "ea67fec834a3b2d9f61354b672bb7974b95a8b503ea3793bfe59433d963459ca",
        )
        cc_bundle, cc_verif, cc_spec = load_pipeline_artifacts("creditcard")
        ps_bundle, ps_verif, ps_spec = load_pipeline_artifacts("paysim")
        self.assertTrue(cc_verif["verified"])
        self.assertTrue(ps_verif["verified"])
        self.assertEqual(cc_spec.pipeline_id, "creditcard")
        self.assertEqual(ps_spec.pipeline_id, "paysim")
        self.assertEqual(len(cc_bundle["features"]), 30)
        self.assertEqual(len(ps_bundle["features"]), 18)


if __name__ == "__main__":
    unittest.main()
