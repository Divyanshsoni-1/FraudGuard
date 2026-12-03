"""Unit tests for FraudGuard Advanced Transaction Risk Scoring."""

import math
import unittest

import numpy as np
import pandas as pd

from core.risk_scoring import (
    SUPPORTED_PCA_COLUMNS,
    classify_risk_category,
    explain_transaction_risk,
    score_transactions,
)


def _make_pca_frame(n_rows: int, base_val: float = 0.0) -> pd.DataFrame:
    data = {col: [base_val] * n_rows for col in SUPPORTED_PCA_COLUMNS}
    data["Time"] = [float(i * 100) for i in range(n_rows)]
    data["Amount"] = [50.0] * n_rows
    return pd.DataFrame(data)


class TestRiskScoring(unittest.TestCase):
    def test_category_boundaries(self) -> None:
        self.assertEqual(classify_risk_category(0.0), "Low")
        self.assertEqual(classify_risk_category(29.99), "Low")
        self.assertEqual(classify_risk_category(30.00), "Medium")
        self.assertEqual(classify_risk_category(64.99), "Medium")
        self.assertEqual(classify_risk_category(65.00), "High")
        self.assertEqual(classify_risk_category(84.99), "High")
        self.assertEqual(classify_risk_category(85.00), "Critical")
        self.assertEqual(classify_risk_category(100.00), "Critical")
        self.assertEqual(classify_risk_category(-5.0), "Low")
        self.assertEqual(classify_risk_category(150.0), "Critical")
        self.assertEqual(classify_risk_category(float("nan")), "Low")

    def test_residual_formula_bounds_and_high_prob_preservation(self) -> None:
        df = pd.DataFrame({"Amount": [10.0, 10.0, 10.0]})
        probs = [0.0, 0.96, 1.0]
        scored = score_transactions(df, probs, amount_baseline=(88.0, 250.0))

        self.assertEqual(scored.loc[0, "Risk Score (0-100)"], 0.0)
        self.assertEqual(scored.loc[0, "Risk Category"], "Low")
        # High ML probability on small amount must not drop below 96.0
        self.assertGreaterEqual(scored.loc[1, "Risk Score (0-100)"], 96.0)
        self.assertEqual(scored.loc[1, "Risk Category"], "Critical")
        self.assertEqual(scored.loc[2, "Risk Score (0-100)"], 100.0)
        self.assertEqual(scored.loc[2, "Risk Category"], "Critical")

    def test_no_indicators_falls_back_to_model_probability(self) -> None:
        df = pd.DataFrame({"MerchantNote": ["a", "b"]})
        scored = score_transactions(df, [0.1234, 0.72])
        self.assertEqual(scored.loc[0, "Risk Score (0-100)"], 12.34)
        self.assertEqual(scored.loc[0, "Risk Category"], "Low")
        self.assertEqual(scored.loc[0, "Active Indicators"], "None")
        self.assertEqual(scored.loc[1, "Risk Score (0-100)"], 72.0)
        self.assertEqual(scored.loc[1, "Risk Category"], "High")

    def test_per_transaction_availability_avoids_dilution(self) -> None:
        df = _make_pca_frame(3, base_val=0.0)
        # Row 0 has extreme PCA anomaly AND missing Amount; Row 1 has extreme PCA anomaly AND valid normal Amount
        df.loc[0, "V14"] = -12.0
        df.loc[0, "Amount"] = np.nan
        df.loc[1, "V14"] = -12.0
        df.loc[1, "Amount"] = 50.0

        scored = score_transactions(
            df,
            [0.40, 0.40, 0.40],
            amount_baseline=(88.0, 250.0),
        )
        # Row 0 has missing Amount, so Amount is excluded from denominator (not treated as 0-risk)
        self.assertNotIn("Amount", scored.loc[0, "Active Indicators"])
        self.assertIn("Amount", scored.loc[0, "Unavailable Indicators"])
        # Because valid Amount=50 (0 anomaly) is omitted on row 0, row 0's indicator ratio must be higher than row 1's
        self.assertGreater(
            scored.loc[0, "Indicator Score"],
            scored.loc[1, "Indicator Score"],
        )

    def test_pca_schema_rejects_arbitrary_v_columns(self) -> None:
        df = pd.DataFrame(
            {
                "VendorCode": [999.0, 888.0],
                "ValueMetric": [500.0, 600.0],
                "V1": [10.0, -10.0],
                "V29": [50.0, 50.0],
            }
        )
        scored = score_transactions(df, [0.20, 0.20])
        self.assertEqual(scored.loc[0, "Active Indicators"], "None")
        self.assertIn("PCA", scored.loc[0, "Unavailable Indicators"])
        self.assertEqual(scored.loc[0, "Risk Score (0-100)"], 20.0)

    def test_standard_scaler_baseline_preferred_over_batch_fallback(self) -> None:
        df = pd.DataFrame({"Amount": [10.0, 20.0, 30.0, 40.0, 1200.0]})
        s_scaler = score_transactions(df, [0.10] * 5, amount_baseline=(88.18, 250.72))
        s_batch = score_transactions(df, [0.10] * 5, amount_baseline=None)

        self.assertEqual(s_scaler.loc[0, "Amount Baseline Source"], "StandardScaler")
        self.assertEqual(s_batch.loc[0, "Amount Baseline Source"], "batch_iqr_fallback")
        # Ensure no currency symbol is fabricated in explanations
        for txt in s_scaler["Risk Factors"]:
            self.assertNotIn("$", txt)
            self.assertNotIn("USD", txt)

    def test_single_row_and_constant_time_safe(self) -> None:
        df_single = _make_pca_frame(1, base_val=0.1)
        s_single = score_transactions(df_single, [0.50], amount_baseline=(88.0, 250.0))
        self.assertIn("Temporal", s_single.loc[0, "Unavailable Indicators"])

        df_const_time = _make_pca_frame(4, base_val=0.1)
        df_const_time["Time"] = 1000.0
        s_const = score_transactions(df_const_time, [0.50] * 4, amount_baseline=(88.0, 250.0))
        self.assertIn("Temporal", s_const.loc[0, "Unavailable Indicators"])

    def test_empty_non_numeric_inf_and_immutability(self) -> None:
        # Empty DataFrame
        empty_df = pd.DataFrame(columns=["Time", "Amount"])
        empty_scored = score_transactions(empty_df, [])
        self.assertTrue(empty_scored.empty)
        self.assertIn("Risk Score (0-100)", empty_scored.columns)

        # Non-numeric, inf, NaN probabilities, and source immutability
        df = pd.DataFrame(
            {
                "Time": ["bad", 10.0, 10.0, 11.0],
                "Amount": ["oops", -25.0, np.inf, 9000.0],
            }
        )
        df_orig = df.copy(deep=True)
        scored = score_transactions(
            df,
            [np.nan, 1.4, -0.2, 0.55],
            amount_baseline=(88.0, 250.0),
        )
        self.assertTrue(df.equals(df_orig))
        self.assertEqual(len(scored), 4)
        self.assertTrue(all(0.0 <= v <= 100.0 and math.isfinite(v) for v in scored["Risk Score (0-100)"]))
        self.assertIn("Non-finite model probability", scored.loc[0, "Risk Factors"])
        self.assertIn("Negative Amount value", scored.loc[1, "Risk Factors"])

    def test_error_conditions_and_threshold_independence(self) -> None:
        df = pd.DataFrame({"Amount": [100.0, 500.0]})
        with self.assertRaises(TypeError):
            score_transactions([1, 2], [0.1, 0.2])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            score_transactions(df, [0.1])

        scored = score_transactions(df, [0.45, 0.80], amount_baseline=(88.0, 250.0))
        row = scored.iloc[0].to_dict()
        row["Fraud Probability (%)"] = 45.0
        row["Risk Level"] = "Medium"

        exp_low_t = explain_transaction_risk(row, threshold=0.20)
        exp_high_t = explain_transaction_risk(row, threshold=0.70)
        self.assertEqual(exp_low_t["risk_score"], exp_high_t["risk_score"])
        self.assertEqual(exp_low_t["risk_category"], exp_high_t["risk_category"])
        self.assertEqual(exp_low_t["decision_margin_pct"], 25.0)
        self.assertEqual(exp_high_t["decision_margin_pct"], -25.0)


if __name__ == "__main__":
    unittest.main()
