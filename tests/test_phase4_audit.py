"""Unit tests for FraudGuard Phase 4 Temporal Robustness, Calibration & Audit."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from core.model_evaluation import file_sha256
from core.phase4_audit import (
    compute_calibration_diagnostics,
    compute_psi,
    run_phase4_audit,
)


BASE_DIR = Path(__file__).resolve().parent.parent
EXPECTED_PROD_SHA256 = "e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547"


class TestPhase4Audit(unittest.TestCase):
    def test_psi_identity_and_temporal_shift_detection(self) -> None:
        ref = np.linspace(0.0, 100.0, 500)
        same = np.linspace(0.0, 100.0, 500)
        shifted = np.linspace(120.0, 200.0, 500)

        self.assertLess(compute_psi(ref, same), 0.01)
        self.assertGreater(compute_psi(ref, shifted), 1.0)

    def test_calibration_diagnostics_and_brier_score(self) -> None:
        y = np.array([0] * 90 + [1] * 10)
        perfect = np.array([0.0] * 90 + [1.0] * 10)
        overconf = np.array([0.50] * 90 + [0.90] * 10)

        perf_cal = compute_calibration_diagnostics(y, perfect)
        over_cal = compute_calibration_diagnostics(y, overconf)

        self.assertEqual(perf_cal["brier_score"], 0.0)
        self.assertEqual(perf_cal["ece_10bin_uniform"], 0.0)
        self.assertGreater(over_cal["brier_score"], 0.15)
        self.assertGreater(over_cal["ece_10bin_uniform"], 0.30)
        self.assertEqual(len(over_cal["threshold_region_bins"]), 7)

    def test_production_artifact_integrity_preserved(self) -> None:
        prod_path = BASE_DIR / "models" / "fraudguard_model.pkl"
        self.assertEqual(file_sha256(str(prod_path)), EXPECTED_PROD_SHA256)

    def test_phase4_report_structure_when_generated(self) -> None:
        report_path = BASE_DIR / "models" / "experiments" / "phase4" / "phase4_audit_report.json"
        if not report_path.exists():
            # Exercise full audit against a temporary output directory without touching repo files
            raw_df = pd.read_csv(BASE_DIR / "dataset" / "creditcard.csv")
            report = run_phase4_audit(raw_df, output_dir=None)
        else:
            import json
            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(
            report["audit_metadata"]["production_model_sha256"],
            EXPECTED_PROD_SHA256,
        )
        self.assertIn("temporal_distribution_analysis", report)
        self.assertIn("probability_calibration", report)
        self.assertIn("threshold_stability", report)
        self.assertIn("feature_and_imbalance_robustness", report)
        self.assertTrue(
            all(
                row["is_simulated"] is True
                for row in report["threshold_stability"]["simulated_prevalence_sensitivity"]
            )
        )


if __name__ == "__main__":
    unittest.main()
