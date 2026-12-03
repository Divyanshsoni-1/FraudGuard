"""Unit tests for extracted UI shared state and reusable components (Phase 7B)."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from core.monitoring import sync_alerts_with_results
from core.repository import FraudGuardRepository
import ui
import ui.components as ui_components
import ui.runtime as ui_runtime
import ui.state as ui_state


class _SessionDict(dict):
    """Lightweight dict mimicking st.session_state for headless unit tests."""


class TestUiStateAndComponents(unittest.TestCase):
    def test_clean_imports_without_circular_dependencies(self) -> None:
        self.assertTrue(hasattr(ui, "init_session_state"))
        self.assertTrue(hasattr(ui, "render_navbar"))
        self.assertTrue(hasattr(ui_components, "render_sidebar_navigation"))
        self.assertTrue(hasattr(ui_state, "get_active_dataset_context"))
        self.assertEqual(
            ui_runtime.PAGE_TITLES,
            [
                "Dashboard",
                "Analyse Transactions",
                "Data Quality",
                "Analytics",
                "Transaction History",
                "Model Insights",
                "Reports",
                "Settings",
            ],
        )

        # Phase 10A: Default landing page is Dashboard and app.py uses sidebar navigation exclusively
        defaults = ui_state.build_session_defaults()
        self.assertEqual(defaults["active_page"], "Dashboard")
        root = Path(__file__).resolve().parent.parent
        app_src = (root / "app.py").read_text(encoding="utf-8")
        self.assertIn('default=(spec["title"] == "Dashboard")', app_src)
        self.assertIn('st.navigation(pages, position="sidebar")', app_src)
        self.assertNotIn("render_navbar(", app_src)

        # Phase 10B + 10C: Refined Dashboard hero/wordmark/overview/empty-state invariants
        dash_src = (root / "views" / "dashboard.py").read_text(encoding="utf-8")
        self.assertIn("fg-hero-wordmark", dash_src)
        self.assertNotIn("fg-hero-brand", dash_src)
        self.assertIn("FRAUDGUARD", dash_src)
        self.assertIn("Intelligent Fraud Detection", dash_src)
        self.assertIn("Smarter Detection. Safer Transactions.", dash_src)
        self.assertIn(
            "Analyze transaction data, uncover data quality issues and identify potential fraud risks through intelligent automated screening.",
            dash_src,
        )
        self.assertIn("Automated data diagnostics &middot; Intelligent fraud risk screening", dash_src)
        self.assertIn("Fraud prediction is available only for compatible transaction datasets.", dash_src)
        self.assertIn("DASHBOARD OVERVIEW", dash_src)
        self.assertIn("Ready to Screen Transactions", dash_src)
        self.assertNotIn("Real-time", dash_src)
        self.assertNotIn("hero_model_btn", dash_src)
        self.assertNotIn("hero_reports_btn", dash_src)
        self.assertNotIn("empty_goto_analyse", dash_src)
        self.assertNotIn("Decision Threshold:", dash_src)

    def test_public_ui_contains_no_dataset_or_model_selector_leaks(self) -> None:
        root = Path(__file__).resolve().parent.parent
        files_to_scan = [
            root / "app.py",
            root / "ui" / "components.py",
            root / "ui" / "state.py",
            root / "ui" / "charts.py",
            root / "core" / "pdf_report.py",
        ]
        files_to_scan.extend(sorted((root / "views").glob("*.py")))
        forbidden = (
            "paysim",
            "credit card",
            "randomforest",
            "random forest",
            "histgradientboosting",
            "pipeline_selector",
            "fraud detection pipeline",
        )
        for fpath in files_to_scan:
            text = fpath.read_text(encoding="utf-8").lower()
            for token in forbidden:
                self.assertNotIn(token, text, msg=f"Forbidden UI leak '{token}' in {fpath.name}")

    def test_session_defaults_and_non_destructive_initialization(self) -> None:
        fake_state = _SessionDict()
        restored_calls: list[str] = []

        with patch.object(ui_state, "st") as mock_st:
            mock_st.session_state = fake_state
            ui_state.init_session_state(
                default_pipeline_id="creditcard",
                default_threshold=0.30,
                default_page="Overview",
                restore_fn=lambda: restored_calls.append("called"),
            )
            self.assertEqual(len(restored_calls), 1)
            self.assertEqual(fake_state["active_page"], "Overview")
            self.assertEqual(fake_state["active_pipeline_id"], "creditcard")
            self.assertEqual(fake_state["threshold"], 0.30)

            # Subsequent init on rerun MUST NOT overwrite existing user state
            fake_state["active_page"] = "Data Quality"
            fake_state["threshold"] = 0.55
            ui_state.init_session_state(
                default_pipeline_id="creditcard",
                default_threshold=0.30,
                default_page="Overview",
            )
            self.assertEqual(fake_state["active_page"], "Data Quality")
            self.assertEqual(fake_state["threshold"], 0.55)

    def test_navigation_and_scroll_flag_lifecycle(self) -> None:
        fake_state = _SessionDict(ui_state.build_session_defaults())
        with patch.object(ui_state, "st") as mock_st:
            mock_st.session_state = fake_state
            ui_state.navigate_to("About FraudGuard", about_focus="Technology Stack")
            self.assertEqual(fake_state["active_page"], "About FraudGuard")
            self.assertEqual(fake_state["about_focus"], "Technology Stack")
            self.assertTrue(ui_state.consume_scroll_top_flag())
            self.assertFalse(ui_state.consume_scroll_top_flag())

    def test_dataset_context_target_selection_and_clearing_invariants(self) -> None:
        fake_state = _SessionDict(ui_state.build_session_defaults())
        df = pd.DataFrame(
            {
                "Time": [10.0, 20.0, 30.0, 40.0],
                "Amount": [100.0, 200.0, 50.0, 300.0],
                "Churn": ["No", "Yes", "No", "No"],
            }
        )
        with patch.object(ui_state, "st") as mock_st:
            mock_st.session_state = fake_state
            ctx_empty = ui_state.get_active_dataset_context()
            self.assertEqual(ctx_empty["mode"], "empty")

            report = ui_state.initialize_dq_state(df, "sample.csv", "sig_1")
            self.assertEqual(report["total_rows"], 4)
            self.assertEqual(fake_state["dq_target_column"], "Churn")
            self.assertEqual(fake_state["dq_target_source"], "auto_detected")

            ui_state.apply_target_selection(df, ui_state.NO_TARGET_OPTION)
            self.assertIsNone(fake_state["dq_target_column"])
            self.assertEqual(fake_state["dq_target_source"], "none")
            self.assertFalse(fake_state["dq_report"]["target_imbalance"]["detected"])

            fake_state["uploaded_df"] = df
            fake_state["uploaded_filename"] = "sample.csv"
            fake_state["uploaded_compatibility"] = {
                "dataset_name": "sample.csv",
                "total_rows": 4,
                "total_columns": 3,
                "schema_compatible": False,
                "ml_ready": False,
            }
            ctx_upload = ui_state.get_active_dataset_context()
            self.assertEqual(ctx_upload["mode"], "active_upload")
            self.assertEqual(ctx_upload["batch_id"], "Universal DQ Only")

            ui_state.reset_all_dataset_state()
            self.assertIsNone(fake_state["uploaded_df"])
            self.assertIsNone(fake_state["dq_report"])
            self.assertEqual(ui_state.get_active_dataset_context()["mode"], "empty")

    def test_restore_persisted_batch_into_state_preserves_pipeline_and_privacy_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = FraudGuardRepository(Path(tmpdir) / "state_restore.db")
            results = pd.DataFrame(
                [
                    {
                        "Transaction ID": 1,
                        "Prediction": "Fraud",
                        "Fraud Probability (%)": 91.5,
                        "Risk Level": "High",
                        "Risk Score (0-100)": 86.0,
                        "Risk Category": "Critical",
                        "Indicator Score": 75.0,
                        "Active Indicators": "High Probability",
                        "Unavailable Indicators": "None",
                        "Amount Baseline Source": "Manifest",
                        "Risk Factors": "Elevated probability",
                    }
                ]
            )
            alerts = sync_alerts_with_results(results)
            repo.save_analysis_batch(
                results_df=results,
                alerts_df=alerts,
                source_filename="mobile_test.csv",
                dataset_fingerprint="fp_mob_1",
                active_threshold=0.45,
                model_id="FraudGuard PaySim Detector",
                model_version="1.0.0",
                model_artifact_hash="hash_ps",
                dataset_type="paysim",
            )
            restored = repo.load_latest_compatible_batch()
            self.assertIsNotNone(restored)

            fake_state = _SessionDict(ui_state.build_session_defaults())
            with patch.object(ui_state, "st") as mock_st:
                mock_st.session_state = fake_state
                ui_state.restore_persisted_batch_into_state(restored)
                self.assertEqual(fake_state["active_pipeline_id"], "paysim")
                self.assertEqual(fake_state["threshold"], 0.45)
                self.assertEqual(fake_state["analyzed_filename"], "mobile_test.csv")
                ctx = ui_state.get_active_dataset_context()
                self.assertEqual(ctx["mode"], "restored_history")
                self.assertFalse(ctx["has_raw_features"])


if __name__ == "__main__":
    unittest.main()
