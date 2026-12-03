"""Unit tests for FraudGuard repository persistence, deduplication, privacy, and audit history."""

from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from core.database import connect_database
from core.monitoring import ALERT_STATUSES, sync_alerts_with_results
from core.repository import FraudGuardRepository, sanitize_source_filename


def _sample_results_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Transaction ID": [1, 2, 3, 4],
            "Time": [10.0, 20.0, 30.0, 40.0],
            "V1": [-5.2, 0.1, -3.4, 0.5],
            "Amount": [4500.0, 12.0, 620.0, 18.0],
            "CustomerEmail": ["alice@example.com", "bob@example.com", "carol@example.com", "dan@example.com"],
            "Prediction": ["Fraud", "Normal", "Normal", "Normal"],
            "Fraud Probability (%)": [88.5, 4.0, 21.0, 2.0],
            "Risk Level": ["High", "Low", "Low", "Low"],
            "Risk Score (0-100)": [91.2, 5.1, 68.4, 3.0],
            "Risk Category": ["Critical", "Low", "High", "Low"],
            "Indicator Score": [72.0, 4.0, 66.0, 2.0],
            "Active Indicators": ["Amount, PCA Anomaly", "Amount", "PCA Anomaly", "Amount"],
            "Unavailable Indicators": ["None", "None", "None", "None"],
            "Amount Baseline Source": ["Trained Scaler Baseline", "Trained Scaler Baseline", "Trained Scaler Baseline", "Trained Scaler Baseline"],
            "Risk Factors": ["High model fraud probability | High amount outlier", "Low risk", "PCA tail anomaly", "Normal"],
        }
    )


class TestFraudGuardRepository(unittest.TestCase):
    def test_batch_tx_alert_persistence_privacy_and_restart_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "fraudguard.db"
            repo = FraudGuardRepository(db_path)

            results_df = _sample_results_df()
            alerts_df = sync_alerts_with_results(results_df)
            self.assertEqual(len(alerts_df), 2)

            save_res = repo.save_analysis_batch(
                results_df=results_df,
                alerts_df=alerts_df,
                source_filename=r"C:\uploads\evil_path\batch_<1>.csv",
                dataset_fingerprint="fp_batch_001",
                active_threshold=0.30,
                model_id="FraudGuard Random Forest",
                model_version="1.0.0",
                model_artifact_hash="e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547",
            )
            self.assertTrue(save_res["created"])
            self.assertFalse(save_res["duplicate_skipped"])
            batch_id = save_res["batch_id"]

            # Filename sanitization strips directory path traversal
            self.assertEqual(sanitize_source_filename(r"C:\uploads\evil_path\batch_<1>.csv"), "batch_<1>.csv")

            # Duplicate rerun with identical payload must not duplicate records
            rerun_res = repo.save_analysis_batch(
                results_df=results_df,
                alerts_df=alerts_df,
                source_filename="batch_<1>.csv",
                dataset_fingerprint="fp_batch_001",
                active_threshold=0.30,
                model_id="FraudGuard Random Forest",
                model_version="1.0.0",
                model_artifact_hash="e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547",
            )
            self.assertFalse(rerun_res["created"])
            self.assertTrue(rerun_res["duplicate_skipped"])
            self.assertEqual(rerun_res["batch_id"], batch_id)

            # Privacy check: raw features & extra PII columns are NOT stored in SQLite
            conn = connect_database(db_path)
            try:
                tx_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(transaction_history);").fetchall()
                }
                self.assertNotIn("V1", tx_cols)
                self.assertNotIn("Amount", tx_cols)
                self.assertNotIn("CustomerEmail", tx_cols)
                tx_count = conn.execute("SELECT COUNT(*) FROM transaction_history WHERE batch_id = ?;", (batch_id,)).fetchone()[0]
                self.assertEqual(tx_count, 4)
            finally:
                conn.close()

            # Simulate fresh application restart using a new repository instance
            repo_restarted = FraudGuardRepository(db_path)
            restored = repo_restarted.load_latest_compatible_batch()
            self.assertIsNotNone(restored)
            self.assertEqual(restored["batch"]["batch_id"], batch_id)
            self.assertEqual(restored["batch"]["source_filename"], "batch_<1>.csv")
            self.assertEqual(len(restored["results_df"]), 4)
            self.assertEqual(len(restored["alerts_df"]), 2)
            self.assertEqual(set(restored["alerts_df"]["Alert Status"]), {"New"})

    def test_status_transitions_notes_and_append_only_audit_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "audit.db"
            repo = FraudGuardRepository(db_path)

            results_df = _sample_results_df()
            alerts_df = sync_alerts_with_results(results_df)
            saved = repo.save_analysis_batch(
                results_df=results_df,
                alerts_df=alerts_df,
                source_filename="test_transactions.csv",
                dataset_fingerprint="fp_audit_001",
                active_threshold=0.30,
                model_id="FraudGuard Random Forest",
                model_version="1.0.0",
                model_artifact_hash="hash123",
            )
            batch_id = saved["batch_id"]
            alert_id = str(alerts_df.iloc[0]["Alert ID"])

            # Walk through review -> escalate -> resolve_fraud -> reopen -> resolve_legitimate
            t1 = repo.transition_alert_status(batch_id=batch_id, alert_id=alert_id, action="review")
            self.assertEqual(t1["previous_status"], "New")
            self.assertEqual(t1["new_status"], "Under Review")
            self.assertTrue(t1["changed"])

            # Repeating identical target status creates no duplicate event
            t_dup = repo.transition_alert_status(batch_id=batch_id, alert_id=alert_id, action="review")
            self.assertFalse(t_dup["changed"])

            t2 = repo.transition_alert_status(batch_id=batch_id, alert_id=alert_id, action="escalate")
            self.assertEqual(t2["new_status"], "Escalated")

            t3 = repo.transition_alert_status(batch_id=batch_id, alert_id=alert_id, action="resolve_fraud")
            self.assertEqual(t3["new_status"], "Resolved – Confirmed Fraud")

            t4 = repo.transition_alert_status(batch_id=batch_id, alert_id=alert_id, action="reopen")
            self.assertEqual(t4["new_status"], "Under Review")

            t5 = repo.transition_alert_status(batch_id=batch_id, alert_id=alert_id, action="resolve_legitimate")
            self.assertEqual(t5["new_status"], "Resolved – Legitimate")

            # Verify note persistence
            self.assertTrue(
                repo.update_alert_note(
                    batch_id=batch_id,
                    alert_id=alert_id,
                    note="Customer verified travel purchase",
                )
            )

            # Restart repository and confirm final status, note, and complete append-only audit trail
            restarted = FraudGuardRepository(db_path)
            restored = restarted.load_latest_compatible_batch()
            self.assertIsNotNone(restored)
            restored_row = restored["alerts_df"][restored["alerts_df"]["Alert ID"] == alert_id].iloc[0]
            self.assertEqual(restored_row["Alert Status"], "Resolved – Legitimate")
            self.assertIn(restored_row["Alert Status"], ALERT_STATUSES)
            self.assertEqual(restored["analyst_notes"][alert_id], "Customer verified travel purchase")

            # Transaction history row mirrors current alert status
            tx1 = restored["results_df"][restored["results_df"]["Transaction ID"] == int(restored_row["Transaction ID"])].iloc[0]
            self.assertEqual(tx1["Alert Status"], "Resolved – Legitimate")

            events = restarted.list_audit_events(batch_id=batch_id, entity_id=alert_id)
            event_types = [e["event_type"] for e in events]
            self.assertIn("ALERT_CREATED", event_types)
            self.assertIn("STATUS_CHANGED", event_types)
            self.assertIn("ALERT_ESCALATED", event_types)
            self.assertIn("ALERT_RESOLVED", event_types)
            self.assertIn("ALERT_REOPENED", event_types)
            self.assertIn("ANALYST_NOTE_UPDATED", event_types)

    def test_incompatible_csv_does_not_create_fraud_transactions_or_overwrite_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "incompat.db"
            repo = FraudGuardRepository(db_path)

            res = repo.record_incompatible_batch(
                source_filename="WA_Fn-UseC_-Telco-Customer-Churn.csv",
                row_count=7043,
                dataset_fingerprint="fp_telco_001",
            )
            self.assertTrue(res["created"])

            # Duplicate rerun logged safely without duplicates
            res_dup = repo.record_incompatible_batch(
                source_filename="WA_Fn-UseC_-Telco-Customer-Churn.csv",
                row_count=7043,
                dataset_fingerprint="fp_telco_001",
            )
            self.assertTrue(res_dup["duplicate_skipped"])

            # Incompatible batch must create zero transaction_history and zero alerts
            conn = connect_database(db_path)
            try:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM transaction_history;").fetchone()[0], 0)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM alerts;").fetchone()[0], 0)
            finally:
                conn.close()

            self.assertIsNone(repo.load_latest_compatible_batch())


if __name__ == "__main__":
    unittest.main()
