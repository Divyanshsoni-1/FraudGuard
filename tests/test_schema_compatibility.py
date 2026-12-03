"""Unit tests for universal CSV upload inspection, ML compatibility, and state isolation."""

import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.data_quality import analyze_data_quality
from core.pdf_report import generate_pdf_report
from core.schema_compatibility import build_upload_signature, inspect_uploaded_dataset


BASE_DIR = Path(__file__).resolve().parent.parent


def _build_telco_sample_df() -> pd.DataFrame:
    """Create a representative Telco Customer Churn DataFrame (21 columns, blank TotalCharges)."""
    return pd.DataFrame(
        [
            {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": "29.85",
                "Churn": "No",
            },
            {
                "customerID": "5575-GNVDE",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 56.95,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "3668-QPYBK",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 53.85,
                "TotalCharges": "108.15",
                "Churn": "Yes",
            },
        ]
    )


class TestSchemaCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bundle = joblib.load(BASE_DIR / "models" / "fraudguard_model.pkl")
        cls.model = bundle["model"]
        cls.scaler = bundle["scaler"]
        cls.features = bundle["features"]

    def test_creditcard_schema_is_compatible_and_preserves_predictions(self) -> None:
        cc_path = BASE_DIR / "dataset" / "creditcard.csv"
        df = pd.read_csv(cc_path, nrows=50)
        original = df.copy(deep=True)

        report = inspect_uploaded_dataset(df, "creditcard.csv", self.features)

        self.assertTrue(df.equals(original))
        self.assertEqual(report["status"], "compatible")
        self.assertTrue(report["schema_compatible"])
        self.assertTrue(report["ml_ready"])
        self.assertEqual(report["total_rows"], 50)
        self.assertEqual(report["total_columns"], 31)
        self.assertEqual(report["missing_features"], [])
        self.assertEqual(report["extra_columns"], ["Class"])

        X = df[self.features].copy()
        for col in self.features:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        X[["Time", "Amount"]] = self.scaler.transform(X[["Time", "Amount"]])
        probs = self.model.predict_proba(X)[:, 1]
        self.assertEqual(len(probs), 50)
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_telco_churn_schema_is_retained_universally_and_marked_incompatible(self) -> None:
        telco_df = _build_telco_sample_df()
        report = inspect_uploaded_dataset(
            telco_df, "WA_Fn-UseC_-Telco-Customer-Churn.csv", self.features
        )

        self.assertEqual(report["status"], "incompatible_schema")
        self.assertFalse(report["schema_compatible"])
        self.assertFalse(report["ml_ready"])
        self.assertEqual(report["total_rows"], 3)
        self.assertEqual(report["total_columns"], 21)
        self.assertEqual(len(report["missing_features"]), 30)
        self.assertIn("V1–V28 (all 28 PCA features)", report["missing_features_summary"])

        # Universal Data Quality auto-detects Churn as a general classification target (not fraud)
        dq_report = analyze_data_quality(telco_df)
        self.assertEqual(dq_report["total_rows"], 3)
        self.assertEqual(dq_report["total_columns"], 21)
        self.assertTrue(dq_report["target_imbalance"]["detected"])
        self.assertEqual(dq_report["target_imbalance"]["target_column"], "Churn")
        self.assertEqual(dq_report["target_imbalance"]["analysis_type"], "general")

        pdf_bytes = generate_pdf_report(
            results_df=None,
            dq_report=dq_report,
            dataset_filename="WA_Fn-UseC_-Telco-Customer-Churn.csv",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1."))

    def test_paysim_schema_is_retained_universally_and_marked_incompatible(self) -> None:
        paysim_path = BASE_DIR / "dataset" / "paysim.csv"
        paysim_df = pd.read_csv(paysim_path, nrows=100)

        report = inspect_uploaded_dataset(paysim_df, "paysim.csv", self.features)

        self.assertEqual(report["status"], "incompatible_schema")
        self.assertFalse(report["schema_compatible"])
        self.assertFalse(report["ml_ready"])
        self.assertEqual(report["total_rows"], 100)
        self.assertEqual(report["total_columns"], 11)
        self.assertEqual(len(report["missing_features"]), 30)

        dq_report = analyze_data_quality(paysim_df)
        self.assertTrue(dq_report["target_imbalance"]["detected"])
        self.assertEqual(dq_report["target_imbalance"]["target_column"], "isFraud")

    def test_invalid_numeric_values_and_empty_datasets_blocked_safely(self) -> None:
        base_df = pd.read_csv(BASE_DIR / "dataset" / "creditcard.csv", nrows=5)

        bad_df = base_df.copy()
        bad_df["Amount"] = bad_df["Amount"].astype(object)
        bad_df.loc[0, "Amount"] = "not-a-number"
        bad_df.loc[1, "V10"] = np.inf
        invalid_report = inspect_uploaded_dataset(bad_df, "corrupt_cc.csv", self.features)
        self.assertEqual(invalid_report["status"], "invalid_values")
        self.assertTrue(invalid_report["schema_compatible"])
        self.assertFalse(invalid_report["ml_ready"])
        bad_cols = {item["Column"] for item in invalid_report["invalid_numeric_columns"]}
        self.assertEqual(bad_cols, {"Amount", "V10"})

        empty_schema_df = base_df.iloc[0:0].copy()
        empty_report = inspect_uploaded_dataset(empty_schema_df, "empty_cc.csv", self.features)
        self.assertEqual(empty_report["status"], "empty_dataset")
        self.assertFalse(empty_report["ml_ready"])

    def test_upload_signatures_differentiate_datasets(self) -> None:
        sig_a = build_upload_signature("creditcard.csv", b"Time,Amount\n1,10\n")
        sig_b = build_upload_signature("telco.csv", b"customerID,Churn\n1,No\n")
        sig_c = build_upload_signature("creditcard.csv", b"Time,Amount\n1,20\n")
        self.assertNotEqual(sig_a, sig_b)
        self.assertNotEqual(sig_a, sig_c)
        self.assertEqual(sig_a, build_upload_signature("creditcard.csv", b"Time,Amount\n1,10\n"))

    def test_single_centralized_csv_uploader_in_app(self) -> None:
        ui_files = [BASE_DIR / "app.py"]
        ui_files.extend(sorted((BASE_DIR / "views").glob("*.py")))
        ui_files.extend(sorted((BASE_DIR / "ui").glob("*.py")))
        combined_src = "\n".join(p.read_text(encoding="utf-8") for p in ui_files)
        self.assertEqual(combined_src.count("st.file_uploader("), 1)
        self.assertNotIn("dq_csv_uploader", combined_src)
        self.assertNotIn("pipeline_selector", combined_src)
        self.assertIn("get_active_dataset_context", combined_src)


if __name__ == "__main__":
    unittest.main()
