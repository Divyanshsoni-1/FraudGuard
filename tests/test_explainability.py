"""Unit tests for FraudGuard Explainable AI (SHAP) module."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import core.explainability as xai
from core.explainability import (
    ShapUnavailableError,
    compute_global_shap,
    create_tree_explainer,
    explain_transaction_shap,
    prepare_model_inputs,
    resolve_fraud_class_index,
)
from core.risk_scoring import score_transactions


class _ListFormatExplainer:
    """Mock legacy SHAP explainer returning [class0_array, class1_array]."""

    def __init__(self, expected_value):
        self.expected_value = expected_value

    def shap_values(self, X):
        n, f = X.shape
        c0 = np.full((n, f), -0.01, dtype="float64")
        c1 = np.full((n, f), 0.02, dtype="float64")
        return [c0, c1]


class TestExplainability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bundle = joblib.load("models/fraudguard_model.pkl")
        cls.model = bundle["model"]
        cls.scaler = bundle["scaler"]
        cls.features = bundle["features"]
        cls.sample_df = pd.read_csv("test_transactions.csv").head(12)

    def test_fraud_class_index_resolution(self) -> None:
        self.assertEqual(resolve_fraud_class_index(self.model, positive_label=1), 1)
        reversed_model = SimpleNamespace(classes_=np.array([1, 0]))
        self.assertEqual(resolve_fraud_class_index(reversed_model, positive_label=1), 0)
        bad_model = SimpleNamespace(classes_=np.array([0, 2]))
        with self.assertRaises(ValueError):
            resolve_fraud_class_index(bad_model, positive_label=1)

    def test_legacy_list_shap_output_and_reversed_classes(self) -> None:
        reversed_model = SimpleNamespace(classes_=np.array([1, 0]))
        explainer = _ListFormatExplainer(expected_value=[0.6, 0.4])
        res = compute_global_shap(
            self.sample_df.head(3),
            reversed_model,
            self.scaler,
            self.features,
            explainer=explainer,
        )
        # Class 1 is at index 0 in reversed_model -> c0 (-0.01) & expected_value[0] (0.6)
        self.assertEqual(res["fraud_class_index"], 0)
        self.assertAlmostEqual(res["base_value"], 0.6)
        self.assertEqual(res["shap_matrix"].shape, (3, len(self.features)))
        self.assertTrue(np.allclose(res["shap_matrix"], -0.01))

    def test_real_tree_explainer_global_and_local_additivity(self) -> None:
        df_orig = self.sample_df.copy(deep=True)
        global_res = compute_global_shap(
            self.sample_df,
            self.model,
            self.scaler,
            self.features,
            max_samples=12,
        )
        self.assertTrue(self.sample_df.equals(df_orig))
        self.assertEqual(global_res["fraud_class_index"], 1)
        self.assertEqual(global_res["shap_matrix"].shape, (12, len(self.features)))
        self.assertEqual(len(global_res["importance_df"]), len(self.features))
        # Ranked descending by Mean |SHAP|
        vals = global_res["importance_df"]["Mean |SHAP|"].tolist()
        self.assertEqual(vals, sorted(vals, reverse=True))

        # Check individual transaction additivity against model.predict_proba
        X_scaled = prepare_model_inputs(self.sample_df, self.features, self.scaler)
        probs = self.model.predict_proba(X_scaled)[:, 1]
        for idx in [0, 5]:
            local = explain_transaction_shap(
                self.sample_df.iloc[[idx]],
                self.model,
                self.scaler,
                self.features,
            )
            self.assertAlmostEqual(local["shap_output_sum"], float(probs[idx]), places=5)
            self.assertEqual(len(local["contributions_df"]), len(self.features))
            # Ensure PCA features are never given fabricated real-world attributes
            summary_lower = local["summary_text"].lower()
            for forbidden in ["merchant", "location", "ip address", "cardholder", "device"]:
                self.assertNotIn(forbidden, summary_lower)

    def test_feature_alignment_with_permuted_columns(self) -> None:
        permuted_cols = list(reversed(self.features))
        df_permuted = self.sample_df[permuted_cols].head(2)
        res_ordered = explain_transaction_shap(
            self.sample_df.iloc[[0]], self.model, self.scaler, self.features
        )
        res_permuted = explain_transaction_shap(
            df_permuted.iloc[[0]], self.model, self.scaler, self.features
        )
        self.assertAlmostEqual(
            res_ordered["shap_output_sum"], res_permuted["shap_output_sum"], places=6
        )
        pd.testing.assert_frame_equal(
            res_ordered["contributions_df"], res_permuted["contributions_df"]
        )

    def test_missing_dependency_raises_gracefully(self) -> None:
        with patch.object(xai, "shap", None):
            self.assertFalse(xai.is_shap_available())
            with self.assertRaises(ShapUnavailableError):
                create_tree_explainer(self.model)

    def test_empty_and_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_global_shap(pd.DataFrame(columns=self.features), self.model, self.scaler, self.features)

        missing_col_df = self.sample_df.drop(columns=["V14"]).head(2)
        with self.assertRaises(ValueError):
            compute_global_shap(missing_col_df, self.model, self.scaler, self.features)

        bad_val_df = self.sample_df.head(2).copy()
        bad_val_df["Amount"] = ["not_a_number", "10.0"]
        with self.assertRaises(ValueError):
            prepare_model_inputs(bad_val_df, self.features, self.scaler)

        with self.assertRaises(ValueError):
            explain_transaction_shap(self.sample_df.head(2), self.model, self.scaler, self.features)

    def test_predictions_and_risk_score_unchanged(self) -> None:
        X_scaled = prepare_model_inputs(self.sample_df, self.features, self.scaler)
        probs_before = self.model.predict_proba(X_scaled)[:, 1]
        risk_before = score_transactions(
            self.sample_df,
            probs_before,
            expected_features=self.features,
            amount_baseline=(float(self.scaler.mean_[1]), float(self.scaler.scale_[1])),
        )

        _ = compute_global_shap(self.sample_df, self.model, self.scaler, self.features)

        probs_after = self.model.predict_proba(X_scaled)[:, 1]
        risk_after = score_transactions(
            self.sample_df,
            probs_after,
            expected_features=self.features,
            amount_baseline=(float(self.scaler.mean_[1]), float(self.scaler.scale_[1])),
        )
        self.assertTrue(np.allclose(probs_before, probs_after))
        pd.testing.assert_frame_equal(risk_before, risk_after)


if __name__ == "__main__":
    unittest.main()
