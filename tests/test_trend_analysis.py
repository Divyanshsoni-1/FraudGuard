"""Unit tests for FraudGuard Transaction Trend Analysis module."""

import ast
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from core.trend_analysis import (
    aggregate_time_trends,
    aggregate_type_trends,
    analyze_transaction_trends,
    compute_trend_kpis,
    detect_amount_column,
    detect_temporal_column,
    detect_transaction_type_column,
    extract_transaction_type_options,
    filter_trend_data,
    generate_trend_insights,
    get_temporal_range_bounds,
)


def _credit_card_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Time": [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0],
            "Amount": [10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0],
            "Prediction": ["Normal", "Normal", "Fraud", "Normal", "Fraud", "Fraud", "Normal", "Fraud"],
            "Risk Score (0-100)": [5.0, 15.0, 72.0, 12.0, 88.0, 92.0, 20.0, 96.0],
            "Risk Category": ["Low", "Low", "High", "Low", "Critical", "Critical", "Low", "Critical"],
        }
    )


def _paysim_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step": [1, 1, 2, 2, 3, 3, 4, 4],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "TRANSFER"],
            "amount": [50.0, 5000.0, 5000.0, 25.0, 12000.0, 12000.0, 300.0, 8000.0],
            "Prediction": ["Normal", "Fraud", "Fraud", "Normal", "Fraud", "Normal", "Normal", "Fraud"],
            "Risk Score (0-100)": [4.0, 90.0, 76.0, 6.0, 95.0, 40.0, 8.0, 86.0],
            "Risk Category": ["Low", "Critical", "High", "Low", "Critical", "Medium", "Low", "Critical"],
        }
    )


class TestTrendAnalysis(unittest.TestCase):
    def test_credit_card_time_detection_and_aggregation(self) -> None:
        df = _credit_card_sample()
        df_orig = df.copy(deep=True)
        spec = detect_temporal_column(df)
        self.assertEqual(spec.kind, "sequence_time")
        self.assertEqual(spec.column, "Time")
        self.assertTrue(spec.has_trend)

        trend_df = aggregate_time_trends(df, spec, num_bins=4)
        self.assertTrue(df.equals(df_orig))
        self.assertEqual(len(trend_df), 4)
        self.assertEqual(int(trend_df["Total Volume"].sum()), 8)
        self.assertEqual(int(trend_df["Predicted Fraud"].sum()), 4)
        # Check fraud rate math per bin
        for _, row in trend_df.iterrows():
            expected_rate = round((row["Predicted Fraud"] / row["Total Volume"]) * 100.0, 2)
            self.assertEqual(row["Fraud Rate (%)"], expected_rate)
        # Ensure integer Time never converted into calendar year like 1970
        for label in trend_df["Period"]:
            self.assertNotIn("1970", str(label))

    def test_paysim_step_and_transaction_type_analysis(self) -> None:
        df = _paysim_sample()
        spec = detect_temporal_column(df)
        self.assertEqual(spec.kind, "sequence_step")
        self.assertEqual(spec.column, "step")
        self.assertTrue(spec.has_trend)

        type_col = detect_transaction_type_column(df)
        self.assertEqual(type_col, "type")
        type_df = aggregate_type_trends(df, type_col)
        transfer_row = type_df[type_df["Transaction Type"] == "TRANSFER"].iloc[0]
        self.assertEqual(int(transfer_row["Total Volume"]), 3)
        self.assertEqual(int(transfer_row["Predicted Fraud"]), 3)
        self.assertEqual(float(transfer_row["Fraud Rate (%)"]), 100.0)

        trend_df = aggregate_time_trends(df, spec, num_bins=4)
        insights = generate_trend_insights(trend_df, type_df=type_df, kpis=compute_trend_kpis(df))
        joined = " ".join(insights).lower()
        self.assertIn("predicted fraud", joined)
        self.assertNotIn("confirmed fraud", joined)
        self.assertIn("transfer", joined)

    def test_datetime_detection(self) -> None:
        df_dt = pd.DataFrame(
            {
                "transaction_date": [
                    "2026-12-01 08:00:00",
                    "2026-12-01 12:00:00",
                    "2026-12-02 09:00:00",
                    "2026-12-02 18:00:00",
                ],
                "Amount": [10.0, 20.0, 30.0, 40.0],
                "Prediction": ["Normal", "Fraud", "Normal", "Fraud"],
                "Risk Score (0-100)": [5.0, 88.0, 10.0, 91.0],
                "Risk Category": ["Low", "Critical", "Low", "Critical"],
            }
        )
        spec = detect_temporal_column(df_dt)
        self.assertEqual(spec.kind, "datetime")
        self.assertEqual(spec.column, "transaction_date")
        self.assertTrue(spec.has_trend)

        trend_df = aggregate_time_trends(df_dt, spec, num_bins=2)
        self.assertEqual(len(trend_df), 2)
        self.assertEqual(int(trend_df["Predicted Fraud"].sum()), 2)

    def test_missing_constant_and_empty_temporal_handling(self) -> None:
        # Missing temporal field
        no_time = pd.DataFrame({"Amount": [10.0, 20.0], "Prediction": ["Normal", "Fraud"]})
        spec_none = detect_temporal_column(no_time)
        self.assertFalse(spec_none.has_trend)
        self.assertEqual(spec_none.kind, "none")
        self.assertTrue(aggregate_time_trends(no_time, spec_none).empty)
        self.assertIsNone(detect_transaction_type_column(no_time))

        # Constant Time field
        const_time = pd.DataFrame({"Time": [500.0, 500.0, 500.0], "Prediction": ["Normal", "Fraud", "Normal"]})
        spec_const = detect_temporal_column(const_time)
        self.assertFalse(spec_const.has_trend)
        self.assertTrue(spec_const.is_constant)

        # Empty DataFrame
        empty_df = pd.DataFrame(columns=["Time", "Amount", "Prediction", "Risk Score (0-100)", "Risk Category"])
        spec_empty = detect_temporal_column(empty_df)
        self.assertFalse(spec_empty.has_trend)
        kpis = compute_trend_kpis(empty_df)
        self.assertEqual(kpis["total_volume"], 0)
        self.assertEqual(kpis["fraud_percentage"], 0.0)
        self.assertIsNone(kpis["total_amount"])

    def test_invalid_numeric_values_and_filtering_consistency(self) -> None:
        df = pd.DataFrame(
            {
                "Time": ["bad", 10.0, np.inf, 30.0, 40.0],
                "Amount": ["oops", 50.0, np.nan, 150.0, -10.0],
                "Prediction": ["Normal", "Normal", "Fraud", "Fraud", "Normal"],
                "Risk Score (0-100)": [10.0, 12.0, 90.0, 88.0, 25.0],
                "Risk Category": ["Low", "Low", "Critical", "Critical", "Low"],
                "type": ["PAYMENT", "PAYMENT", "TRANSFER", "TRANSFER", "CASH_OUT"],
            }
        )
        df_orig = df.copy(deep=True)
        spec = detect_temporal_column(df)
        self.assertTrue(spec.has_trend)
        self.assertEqual(detect_amount_column(df), "Amount")

        filtered = filter_trend_data(
            df,
            temporal_spec=spec,
            temporal_range=(10.0, 40.0),
            prediction="Fraud",
            risk_category="Critical",
            transaction_type="TRANSFER",
            type_column="type",
        )
        self.assertTrue(df.equals(df_orig))
        self.assertEqual(len(filtered), 1)
        kpis = compute_trend_kpis(filtered)
        self.assertEqual(kpis["total_volume"], 1)
        self.assertEqual(kpis["fraud_count"], 1)
        self.assertEqual(kpis["fraud_percentage"], 100.0)
        self.assertEqual(kpis["total_amount"], 150.0)
        self.assertEqual(kpis["critical_risk_count"], 1)

    def test_trend_module_has_no_ui_dependencies_and_supports_decoupled_bundle(self) -> None:
        src_path = Path(__file__).resolve().parent.parent / "core" / "trend_analysis.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("streamlit", imported)
        self.assertNotIn("plotly", imported)

        df = _paysim_sample()
        bundle = analyze_transaction_trends(df, num_bins=4, prediction="Fraud")
        self.assertEqual(bundle["temporal_spec"].kind, "sequence_step")
        self.assertEqual(bundle["amount_column"], "amount")
        self.assertEqual(bundle["type_column"], "type")
        self.assertEqual(bundle["type_options"], ["CASH_IN", "CASH_OUT", "PAYMENT", "TRANSFER"])
        self.assertEqual(bundle["temporal_bounds"], (1.0, 4.0))
        self.assertEqual(bundle["kpis"]["total_volume"], 4)
        self.assertTrue(bundle["has_amount_trend"])
        self.assertEqual(extract_transaction_type_options(df), ["CASH_IN", "CASH_OUT", "PAYMENT", "TRANSFER"])
        self.assertEqual(get_temporal_range_bounds(bundle["temporal_spec"]), (1.0, 4.0))

    def test_case_insensitive_amount_and_ambiguous_columns(self) -> None:
        for variant in ("Amount", "amount", "AMOUNT", "aMoUnT"):
            df = pd.DataFrame(
                {
                    "Time": [10.0, 20.0, 30.0, 40.0],
                    variant: [100.0, 200.0, 300.0, 400.0],
                    "Prediction": ["Normal", "Fraud", "Normal", "Fraud"],
                }
            )
            detected = detect_amount_column(df)
            self.assertEqual(detected, variant)
            bundle = analyze_transaction_trends(df, num_bins=2)
            self.assertEqual(bundle["amount_column"], variant)
            self.assertEqual(bundle["kpis"]["total_amount"], 1000.0)
            self.assertTrue(bundle["has_amount_trend"])

        # Duplicate / ambiguous casing must resolve safely to None instead of guessing
        ambiguous_mixed = pd.DataFrame({"Amount": [10.0, 20.0], "AMOUNT": [30.0, 40.0]})
        self.assertIsNone(detect_amount_column(ambiguous_mixed))

        ambiguous_dup = pd.DataFrame([[10.0, 20.0]], columns=["Amount", "Amount"])
        self.assertIsNone(detect_amount_column(ambiguous_dup))


if __name__ == "__main__":
    unittest.main()
