"""Unit tests for FraudGuard ReportLab PDF Reports & Analytics module."""

import unittest

import joblib
import pandas as pd

from core.data_quality import analyze_data_quality
from core.dataset_registry import load_pipeline_artifacts, score_batch_with_pipeline
from core.explainability import compute_global_shap, explain_transaction_shap
from core.monitoring import sync_alerts_with_results
from core.pdf_report import (
    REPORT_SECTIONS,
    build_report_preview_summary,
    compute_batch_model_evaluation,
    escape_pdf_text,
    generate_pdf_report,
    sanitize_pdf_filename,
)
from core.risk_scoring import score_transactions


class TestPdfReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bundle = joblib.load("models/fraudguard_model.pkl")
        cls.model = bundle["model"]
        cls.scaler = bundle["scaler"]
        cls.features = bundle["features"]
        cls.raw_df = pd.read_csv("test_transactions.csv").head(25)

        X = cls.raw_df[cls.features].copy()
        X[["Time", "Amount"]] = cls.scaler.transform(X[["Time", "Amount"]])
        cls.probs = cls.model.predict_proba(X)[:, 1]
        risk_df = score_transactions(
            cls.raw_df,
            cls.probs,
            expected_features=cls.features,
            amount_baseline=(float(cls.scaler.mean_[1]), float(cls.scaler.scale_[1])),
        )
        cls.results_df = cls.raw_df.copy()
        cls.results_df.insert(0, "Transaction ID", range(1, len(cls.raw_df) + 1))
        cls.results_df["Prediction"] = ["Fraud" if p >= 0.3 else "Normal" for p in cls.probs]
        cls.results_df["Fraud Probability (%)"] = (cls.probs * 100).round(2)
        cls.results_df["Risk Level"] = cls.results_df["Fraud Probability (%)"].apply(
            lambda x: "High" if x >= 75 else "Medium" if x >= 30 else "Low"
        )
        for col in risk_df.columns:
            cls.results_df[col] = risk_df[col].to_numpy()

        cls.dq_report = analyze_data_quality(cls.raw_df)
        cls.alerts_df = sync_alerts_with_results(cls.results_df)
        cls.global_shap = compute_global_shap(
            cls.raw_df, cls.model, cls.scaler, cls.features, max_samples=25
        )
        cls.local_shap = explain_transaction_shap(
            cls.raw_df.iloc[[0]],
            cls.model,
            cls.scaler,
            cls.features,
            precomputed_shap_vector=cls.global_shap["shap_matrix"][0],
            precomputed_transformed_row=cls.global_shap["transformed_inputs"].iloc[0],
            base_value=cls.global_shap["base_value"],
        )

    def test_filename_sanitization(self) -> None:
        self.assertEqual(sanitize_pdf_filename("../../etc/passwd"), "passwd.pdf")
        self.assertEqual(sanitize_pdf_filename(r"C:\evil\my report: 2026?.pdf"), "my_report_2026.pdf")
        self.assertEqual(sanitize_pdf_filename(""), "FraudGuard_Analytics_Report.pdf")
        self.assertEqual(sanitize_pdf_filename("..."), "FraudGuard_Analytics_Report.pdf")
        self.assertEqual(sanitize_pdf_filename("Executive_Summary"), "Executive_Summary.pdf")

    def test_empty_dataset_and_invalid_sections_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_pdf_report(results_df=None, dq_report=None)
        with self.assertRaises(ValueError):
            generate_pdf_report(results_df=pd.DataFrame(), dq_report=None)
        with self.assertRaises(ValueError):
            generate_pdf_report(
                results_df=self.results_df,
                selected_sections=[],
            )

    def test_complete_pdf_generation_and_immutability(self) -> None:
        res_orig = self.results_df.copy(deep=True)
        alerts_orig = self.alerts_df.copy(deep=True)
        raw_orig = self.raw_df.copy(deep=True)

        pdf_bytes = generate_pdf_report(
            results_df=self.results_df,
            dq_report=self.dq_report,
            alerts_df=self.alerts_df,
            global_shap=self.global_shap,
            local_shap=self.local_shap,
            selected_tx_id=1,
            model_info={"model_type": "RandomForestClassifier", "n_estimators": 100, "n_features": 30},
            model_eval=None,
            threshold=0.3,
            dataset_filename="test_transactions.csv",
            selected_sections=REPORT_SECTIONS,
        )

        self.assertTrue(pdf_bytes.startswith(b"%PDF-1."))
        self.assertIn(b"%%EOF", pdf_bytes[-256:])
        self.assertGreater(len(pdf_bytes), 5000)

        # Original DataFrames and predictions untouched
        self.assertTrue(self.results_df.equals(res_orig))
        self.assertTrue(self.alerts_df.equals(alerts_orig))
        self.assertTrue(self.raw_df.equals(raw_orig))

    def test_missing_optional_sections_handled_gracefully(self) -> None:
        pdf_bytes = generate_pdf_report(
            results_df=self.results_df,
            dq_report=None,
            alerts_df=None,
            global_shap=None,
            local_shap=None,
            model_eval=None,
            threshold=0.3,
            selected_sections=REPORT_SECTIONS,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1."))
        self.assertIn(b"%%EOF", pdf_bytes[-256:])

    def test_section_selection_and_preview_metrics(self) -> None:
        preview = build_report_preview_summary(
            results_df=self.results_df,
            dq_report=self.dq_report,
            alerts_df=self.alerts_df,
            threshold=0.3,
            dataset_filename="test_transactions.csv",
            global_shap=self.global_shap,
            model_eval=None,
        )
        self.assertEqual(preview["total_transactions"], 25)
        self.assertEqual(
            preview["fraud_count"] + preview["normal_count"],
            preview["total_transactions"],
        )
        self.assertEqual(preview["data_quality_score"], self.dq_report["data_quality_score"])
        self.assertFalse(preview["has_model_eval"])

        full_pdf = generate_pdf_report(
            results_df=self.results_df,
            dq_report=self.dq_report,
            alerts_df=self.alerts_df,
            global_shap=self.global_shap,
            selected_sections=REPORT_SECTIONS,
        )
        partial_pdf = generate_pdf_report(
            results_df=self.results_df,
            dq_report=self.dq_report,
            alerts_df=self.alerts_df,
            global_shap=self.global_shap,
            selected_sections=["Executive Summary"],
        )
        self.assertTrue(partial_pdf.startswith(b"%PDF-1."))
        self.assertLess(len(partial_pdf), len(full_pdf))

    def test_batch_model_evaluation_never_hardcodes_without_labels(self) -> None:
        # test_transactions.csv has no ground-truth label -> must return None
        self.assertIsNone(compute_batch_model_evaluation(self.raw_df, self.results_df, self.probs))

        # With valid binary ground-truth labels -> computes real evaluation metrics
        labeled = self.raw_df.copy()
        labeled["Class"] = [1 if p >= 0.3 else 0 for p in self.probs]
        if labeled["Class"].nunique() < 2:
            labeled.iloc[0, labeled.columns.get_loc("Class")] = 1
        eval_res = compute_batch_model_evaluation(labeled, self.results_df, self.probs)
        self.assertIsNotNone(eval_res)
        self.assertEqual(eval_res["target_column"], "Class")
        self.assertEqual(eval_res["sample_count"], 25)
        self.assertGreaterEqual(eval_res["accuracy_pct"], 0.0)
        self.assertLessEqual(eval_res["accuracy_pct"], 100.0)

    def test_xml_escaping_special_characters_in_dynamic_fields(self) -> None:
        self.assertEqual(
            escape_pdf_text('A&B <script>alert("x")</script> & \'test\''),
            "A&amp;B &lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; &apos;test&apos;",
        )
        self.assertEqual(escape_pdf_text(None), "")

        evil_results = self.results_df.copy(deep=True)
        evil_results["type"] = [
            "WIRE<TRANSFER>&1" if i % 2 == 0 else "CASH_OUT & <CHECK>"
            for i in range(len(evil_results))
        ]
        evil_results["Active Indicators"] = "Amount<High> & Velocity"
        evil_results["Risk Factors"] = "Unclosed <b>tag & amount > 500"
        evil_results = evil_results.rename(columns={"Amount": "AMOUNT"})

        evil_dq = dict(self.dq_report)
        evil_dq["empty_columns"] = ["empty<col>&1"]
        evil_dq["constant_columns"] = ["const&<col>"]
        evil_dq["iqr_outliers"] = {
            "feature<V1>&test": {"outlier_count": 3, "outlier_percentage": 12.0}
        }
        evil_dq["score_disclaimer"] = "Disclaimer with <tag> & unclosed <b>"

        pdf_bytes = generate_pdf_report(
            results_df=evil_results,
            dq_report=evil_dq,
            alerts_df=self.alerts_df,
            global_shap=self.global_shap,
            local_shap=self.local_shap,
            selected_tx_id=1,
            model_info={"model_type": "RandomForest<Prod>&v1", "n_estimators": 100, "n_features": 30},
            model_eval={
                "target_column": "fraud_bool<tag>&1",
                "sample_count": 25,
                "accuracy_pct": 96.0,
                "precision_pct": 80.0,
                "recall_pct": 75.0,
                "f1_pct": 77.4,
                "roc_auc_pct": 95.0,
                "confusion_matrix": [[20, 1], [1, 3]],
            },
            threshold=0.3,
            dataset_filename='evil_<batch>&"2026".csv',
            selected_sections=REPORT_SECTIONS,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1."))
        self.assertIn(b"%%EOF", pdf_bytes[-256:])
        self.assertGreater(len(pdf_bytes), 5000)

    def test_universal_only_pdf_without_fraud_predictions(self) -> None:
        universal_df = pd.DataFrame(
            {
                "customerID": [f"CUST-{i}" for i in range(1, 21)],
                "tenure": [i * 2 for i in range(1, 21)],
                "MonthlyCharges": [29.5 + i for i in range(20)],
                "Churn": ["Yes" if i % 4 == 0 else "No" for i in range(20)],
            }
        )
        dq = analyze_data_quality(universal_df)
        preview = build_report_preview_summary(
            results_df=None,
            dq_report=dq,
            alerts_df=None,
            threshold=0.30,
            dataset_filename="universal_churn.csv",
        )
        self.assertTrue(preview["is_universal_only"])
        self.assertEqual(preview["dataset_type_label"], "Universal Data Quality Inspection")
        self.assertFalse(preview["has_transactions"])
        self.assertEqual(preview["data_quality_score"], dq["data_quality_score"])

        pdf_bytes = generate_pdf_report(
            results_df=None,
            dq_report=dq,
            alerts_df=None,
            global_shap=None,
            local_shap=None,
            model_info={"dataset_pipeline": "Universal Data Quality Inspection"},
            model_eval=None,
            threshold=0.30,
            dataset_filename="universal_churn.csv",
            selected_sections=REPORT_SECTIONS,
            dataset_type_label="Universal Data Quality Inspection",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1."))
        self.assertIn(b"%%EOF", pdf_bytes[-256:])
        self.assertGreater(len(pdf_bytes), 3000)

    def test_second_pipeline_pdf_generation_and_neutral_metadata(self) -> None:
        ps_bundle, _, ps_spec = load_pipeline_artifacts("paysim")
        ps_df = pd.DataFrame(
            [
                {
                    "step": 10 + i,
                    "type": "TRANSFER" if i % 2 == 0 else "CASH_OUT",
                    "amount": 5000.0 + i * 250.0,
                    "oldbalanceOrg": 5000.0 + i * 250.0,
                    "newbalanceOrig": 0.0,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 5000.0 + i * 250.0,
                }
                for i in range(15)
            ]
        )
        probs, _ = score_batch_with_pipeline(ps_df, ps_bundle, ps_spec)
        risk_df = score_transactions(
            ps_df,
            probs,
            expected_features=list(ps_spec.model_features),
        )
        res_df = ps_df.copy()
        res_df.insert(0, "Transaction ID", range(1, len(ps_df) + 1))
        res_df["Prediction"] = ["Fraud" if p >= 0.30 else "Normal" for p in probs]
        res_df["Fraud Probability (%)"] = (probs * 100).round(2)
        res_df["Risk Level"] = res_df["Fraud Probability (%)"].apply(
            lambda x: "High" if x >= 75 else "Medium" if x >= 30 else "Low"
        )
        for col in risk_df.columns:
            res_df[col] = risk_df[col].to_numpy()

        dq = analyze_data_quality(ps_df)
        alerts = sync_alerts_with_results(res_df)
        g_shap = compute_global_shap(
            ps_df,
            ps_bundle["model"],
            ps_bundle.get("scaler"),
            ps_bundle["features"],
            max_samples=15,
            feature_transform=ps_spec.preprocess_fn,
        )
        l_shap = explain_transaction_shap(
            ps_df.iloc[[0]],
            ps_bundle["model"],
            ps_bundle.get("scaler"),
            ps_bundle["features"],
            precomputed_shap_vector=g_shap["shap_matrix"][0],
            precomputed_transformed_row=g_shap["transformed_inputs"].iloc[0],
            base_value=g_shap["base_value"],
            feature_transform=ps_spec.preprocess_fn,
        )

        pdf_bytes = generate_pdf_report(
            results_df=res_df,
            dq_report=dq,
            alerts_df=alerts,
            global_shap=g_shap,
            local_shap=l_shap,
            selected_tx_id=1,
            model_info={
                "model_type": "Verified Tree-Based Classifier",
                "n_estimators": getattr(ps_bundle["model"], "max_iter", "N/A"),
                "n_features": len(ps_bundle["features"]),
                "dataset_pipeline": "Automated Fraud Screening Pipeline",
            },
            model_eval=None,
            threshold=0.30,
            dataset_filename="transfer_batch.csv",
            selected_sections=REPORT_SECTIONS,
            dataset_type_label="Automated Fraud Screening Pipeline",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1."))
        self.assertIn(b"%%EOF", pdf_bytes[-256:])
        self.assertGreater(len(pdf_bytes), 5000)


if __name__ == "__main__":
    unittest.main()
