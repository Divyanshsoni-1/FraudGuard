"""Unit tests for FraudGuard Fraud Monitoring Center alert engine."""

from datetime import datetime, timedelta
import unittest

import pandas as pd

from core.monitoring import (
    ALERT_COLUMNS,
    classify_alert_severity,
    compute_monitoring_kpis,
    filter_and_sort_alerts,
    sync_alerts_with_results,
    update_alert_status,
)


def _sample_results() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Transaction ID": 1,
                "Prediction": "Normal",
                "Fraud Probability (%)": 2.0,
                "Risk Score (0-100)": 4.5,
                "Risk Category": "Low",
            },
            {
                "Transaction ID": 2,
                "Prediction": "Normal",
                "Fraud Probability (%)": 25.0,
                "Risk Score (0-100)": 35.0,
                "Risk Category": "Medium",
            },
            {
                "Transaction ID": 3,
                "Prediction": "Normal",
                "Fraud Probability (%)": 28.0,
                "Risk Score (0-100)": 68.0,
                "Risk Category": "High",
            },
            {
                "Transaction ID": 4,
                "Prediction": "Fraud",
                "Fraud Probability (%)": 42.0,
                "Risk Score (0-100)": 46.0,
                "Risk Category": "Medium",
            },
            {
                "Transaction ID": 5,
                "Prediction": "Fraud",
                "Fraud Probability (%)": 93.0,
                "Risk Score (0-100)": 94.5,
                "Risk Category": "Critical",
            },
        ]
    )


class TestMonitoring(unittest.TestCase):
    def test_alert_generation_rules_and_severity_classification(self) -> None:
        self.assertEqual(classify_alert_severity("Fraud", "Critical"), "Critical")
        self.assertEqual(classify_alert_severity("Fraud", "High"), "High")
        self.assertEqual(classify_alert_severity("Fraud", "Low"), "High")
        self.assertEqual(classify_alert_severity("Normal", "High"), "High")
        self.assertEqual(classify_alert_severity("Normal", "Medium"), "Watch")
        self.assertIsNone(classify_alert_severity("Normal", "Low"))

        results = _sample_results()
        results_orig = results.copy(deep=True)
        alerts = sync_alerts_with_results(results)

        # Low-risk Normal Tx #1 must not generate an alert
        self.assertTrue(results.equals(results_orig))
        self.assertEqual(alerts["Transaction ID"].tolist(), [2, 3, 4, 5])
        sev_by_tx = dict(zip(alerts["Transaction ID"], alerts["Severity"]))
        self.assertEqual(sev_by_tx, {2: "Watch", 3: "High", 4: "High", 5: "Critical"})
        self.assertEqual(list(alerts.columns), ALERT_COLUMNS)
        self.assertTrue(all(alerts["Alert Status"] == "New"))
        self.assertEqual(alerts["Alert ID"].nunique(), 4)

    def test_duplicate_prevention_on_reruns_and_status_preservation(self) -> None:
        results = _sample_results()
        t0 = datetime(2026, 12, 3, 1, 0, 0)
        alerts_1 = sync_alerts_with_results(results, now_fn=lambda: t0)
        alerts_1 = update_alert_status(alerts_1, "ALT-0005", "review")

        # Simulated rerun at a later timestamp must not duplicate alerts or reset status/creation time
        t1 = t0 + timedelta(minutes=5)
        alerts_2 = sync_alerts_with_results(results, existing_alerts=alerts_1, now_fn=lambda: t1)
        self.assertEqual(len(alerts_2), len(alerts_1))
        self.assertEqual(alerts_2["Alert ID"].tolist(), alerts_1["Alert ID"].tolist())
        row5 = alerts_2[alerts_2["Transaction ID"] == 5].iloc[0]
        self.assertEqual(row5["Alert Status"], "Under Review")
        self.assertEqual(row5["Creation Time"], "2026-12-03 01:00:00")

    def test_alert_status_transitions_and_kpis(self) -> None:
        results = _sample_results()
        alerts = sync_alerts_with_results(results)

        alerts = update_alert_status(alerts, "ALT-0002", "review")
        alerts = update_alert_status(alerts, "ALT-0003", "escalate")
        alerts = update_alert_status(alerts, "ALT-0004", "resolve_legitimate")
        alerts = update_alert_status(alerts, "ALT-0005", "resolve_fraud")

        kpis = compute_monitoring_kpis(results, alerts)
        self.assertEqual(kpis["total_transactions_monitored"], 5)
        self.assertEqual(kpis["total_alerts"], 4)
        self.assertEqual(kpis["critical_alerts"], 1)
        self.assertEqual(kpis["high_alerts"], 2)
        self.assertEqual(kpis["under_review"], 1)
        self.assertEqual(kpis["resolved_alerts"], 2)

        # Reopen a resolved alert -> transitions back to Under Review
        alerts = update_alert_status(alerts, "ALT-0005", "reopen")
        self.assertEqual(
            alerts.loc[alerts["Alert ID"] == "ALT-0005", "Alert Status"].iloc[0],
            "Under Review",
        )
        # Cannot reopen an untouched 'New' alert
        alerts2 = sync_alerts_with_results(results)
        with self.assertRaises(ValueError):
            update_alert_status(alerts2, "ALT-0002", "reopen")
        with self.assertRaises(ValueError):
            update_alert_status(alerts2, "ALT-9999", "review")

    def test_multiple_filters_sorting_and_csv_export(self) -> None:
        results = _sample_results()
        tick = {"i": 0}
        base = datetime(2026, 12, 3, 2, 0, 0)

        def _seq_clock() -> datetime:
            tick["i"] += 1
            return base + timedelta(seconds=tick["i"])

        alerts = sync_alerts_with_results(results, now_fn=_seq_clock)
        alerts = update_alert_status(alerts, "ALT-0003", "escalate")
        alerts = update_alert_status(alerts, "ALT-0004", "escalate")

        # Combined filters: Severity=High AND Status=Escalated AND Prediction=Fraud AND Risk Category=Medium
        combined = filter_and_sort_alerts(
            alerts,
            severity="High",
            status="Escalated",
            prediction="Fraud",
            risk_category="Medium",
        )
        self.assertEqual(combined["Transaction ID"].tolist(), [4])

        # Search by Transaction ID
        searched = filter_and_sort_alerts(alerts, tx_query="5")
        self.assertEqual(searched["Alert ID"].tolist(), ["ALT-0005"])

        # Sort by Highest Risk Score
        by_score = filter_and_sort_alerts(alerts, sort_by="Highest Risk Score")
        scores = by_score["Risk Score (0-100)"].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))

        # Sort by Newest Alert
        by_newest = filter_and_sort_alerts(alerts, sort_by="Newest Alert")
        self.assertEqual(by_newest["Transaction ID"].tolist(), [5, 4, 3, 2])

        # CSV export round-trip
        csv_text = combined.to_csv(index=False)
        reloaded = pd.read_csv(pd.io.common.StringIO(csv_text))
        self.assertEqual(list(reloaded.columns), ALERT_COLUMNS)
        self.assertEqual(len(reloaded), 1)

    def test_empty_results_and_invariance(self) -> None:
        empty_alerts = sync_alerts_with_results(pd.DataFrame(columns=["Transaction ID"]))
        self.assertTrue(empty_alerts.empty)
        kpis = compute_monitoring_kpis(None, empty_alerts)
        self.assertEqual(kpis["total_transactions_monitored"], 0)
        self.assertEqual(kpis["total_alerts"], 0)

        empty_filtered = filter_and_sort_alerts(empty_alerts, severity="Critical")
        self.assertTrue(empty_filtered.empty)


if __name__ == "__main__":
    unittest.main()
