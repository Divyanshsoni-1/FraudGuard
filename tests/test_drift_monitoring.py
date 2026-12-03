"""Unit tests for FraudGuard Phase 5B Runtime Data Drift & OOD Monitoring."""

import json
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd

from core.drift_monitoring import (
    MONITORED_DRIFT_FEATURES,
    analyze_runtime_drift,
    classify_psi_severity,
    validate_training_reference_profile,
)
from core.model_governance import compute_file_sha256, verify_model_artifact
from core.risk_scoring import score_transactions


BASE_DIR = Path(__file__).resolve().parent.parent
PROD_MODEL_PATH = BASE_DIR / "models" / "fraudguard_model.pkl"
PROD_MANIFEST_PATH = BASE_DIR / "models" / "model_manifest.json"
EXPECTED_PROD_SHA256 = "e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547"


def _sample_matching_reference(
    quantiles_map: dict[str, dict[str, float]],
    n_rows: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthesize a batch distributed according to stored quantile intervals."""
    rng = np.random.default_rng(seed)
    all_features = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]
    cols = {}
    probs = [0.01, 0.04, 0.20, 0.25, 0.25, 0.20, 0.04, 0.01]
    bounds_keys = [
        ("min", "q01"),
        ("q01", "q05"),
        ("q05", "q25"),
        ("q25", "q50"),
        ("q50", "q75"),
        ("q75", "q95"),
        ("q95", "q99"),
        ("q99", "max"),
    ]
    for feat in all_features:
        q = quantiles_map[feat]
        vals = []
        for (lo_k, hi_k), p in zip(bounds_keys, probs):
            cnt = int(round(n_rows * p))
            lo, hi = float(q[lo_k]), float(q[hi_k])
            vals.append(rng.uniform(lo, max(lo + 1e-6, hi), size=cnt))
        arr = np.concatenate(vals)[:n_rows]
        if len(arr) < n_rows:
            arr = np.pad(arr, (0, n_rows - len(arr)), mode="edge")
        rng.shuffle(arr)
        cols[feat] = arr
    return pd.DataFrame(cols)


class TestRuntimeDriftMonitoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(PROD_MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.quantiles = cls.manifest["training_reference_profile"]["feature_quantiles"]
        cls.bundle = joblib.load(PROD_MODEL_PATH)

    def test_1_stable_distribution_produces_low_psi(self) -> None:
        stable_df = _sample_matching_reference(self.quantiles, n_rows=1000, seed=42)
        report = analyze_runtime_drift(stable_df, manifest=self.manifest)

        self.assertEqual(report["overall_status"], "Healthy (Low Shift)")
        self.assertEqual(report["severity_level"], "healthy")
        self.assertEqual(report["evaluated_feature_count"], 6)
        self.assertEqual(report["shifted_feature_count"], 0)
        self.assertEqual(report["ood_transaction_count"], 0)
        for row in report["feature_diagnostics"]:
            self.assertLess(row["PSI"], 0.10)
            self.assertEqual(row["Severity"], "Low")

    def test_2_shifted_distribution_produces_elevated_psi(self) -> None:
        shifted_df = _sample_matching_reference(self.quantiles, n_rows=600, seed=9)
        # Shift Amount slightly upward into upper quantile bins (moderate/significant shift)
        shifted_df["Amount"] = np.clip(shifted_df["Amount"] * 3.0 + 40.0, 0.0, 20000.0)
        report = analyze_runtime_drift(shifted_df, manifest=self.manifest)

        amount_diag = next(r for r in report["feature_diagnostics"] if r["Feature"] == "Amount")
        self.assertGreaterEqual(amount_diag["PSI"], 0.10)
        self.assertIn(amount_diag["Severity"], ("Moderate", "Significant"))
        self.assertGreaterEqual(report["shifted_feature_count"], 1)
        self.assertIn(report["severity_level"], ("moderate", "significant"))

    def test_3_severe_feature_shift_detected(self) -> None:
        severe_df = _sample_matching_reference(self.quantiles, n_rows=500, seed=11)
        severe_df["V3"] = -5.5  # Deep below q01=-3.98 across 100% of rows
        report = analyze_runtime_drift(severe_df, manifest=self.manifest)

        v3_diag = next(r for r in report["feature_diagnostics"] if r["Feature"] == "V3")
        self.assertGreaterEqual(v3_diag["PSI"], 0.25)
        self.assertEqual(v3_diag["Severity"], "Significant")
        self.assertEqual(report["overall_status"], "Significant Drift")
        self.assertEqual(report["severity_level"], "significant")

    def test_4_values_outside_training_range_detected(self) -> None:
        ood_df = _sample_matching_reference(self.quantiles, n_rows=200, seed=15)
        ood_df.loc[0, "Amount"] = 50000.0  # > max 25691.16
        ood_df.loc[1, "Amount"] = -5.0     # < min 0.0
        ood_df.loc[2, "V1"] = 10.0         # > max 2.451888
        report = analyze_runtime_drift(ood_df, manifest=self.manifest)

        self.assertGreaterEqual(report["ood_transaction_count"], 3)
        amt_diag = next(r for r in report["feature_diagnostics"] if r["Feature"] == "Amount")
        v1_diag = next(r for r in report["feature_diagnostics"] if r["Feature"] == "V1")
        self.assertGreaterEqual(amt_diag["Below Ref Min"], 1)
        self.assertGreaterEqual(amt_diag["Above Ref Max"], 1)
        self.assertGreaterEqual(v1_diag["Above Ref Max"], 1)

    def test_5_time_extrapolation_detected(self) -> None:
        t_df = _sample_matching_reference(self.quantiles, n_rows=200, seed=21)
        t_df.loc[:39, "Time"] = 200000.0  # 20% strictly above max 172792.0
        report = analyze_runtime_drift(t_df, manifest=self.manifest)

        t_ext = report["time_extrapolation"]
        self.assertTrue(t_ext["evaluated"])
        self.assertTrue(t_ext["extrapolation_detected"])
        self.assertEqual(t_ext["above_ref_max_count"], 40)
        self.assertEqual(t_ext["outside_ref_range_count"], 40)
        self.assertAlmostEqual(t_ext["outside_ref_range_pct"], 20.0, places=2)
        self.assertEqual(t_ext["incoming_max"], 200000.0)

    def test_6_missing_and_malformed_reference_profiles_handled_safely(self) -> None:
        df = _sample_matching_reference(self.quantiles, n_rows=50, seed=3)

        missing_report = analyze_runtime_drift(df, manifest={"model_id": "test"})
        self.assertEqual(missing_report["overall_status"], "Unavailable")
        self.assertTrue(len(missing_report["missing_reference_warnings"]) > 0)

        unverified_manifest = {
            "training_reference_profile": {
                "status": "derived_from_test_set",
                "feature_quantiles": self.quantiles,
            }
        }
        val_res = validate_training_reference_profile(unverified_manifest)
        self.assertFalse(val_res["available"])

        bad_manifest_report = analyze_runtime_drift(
            df, manifest_path=BASE_DIR / "models" / "does_not_exist.json"
        )
        self.assertEqual(bad_manifest_report["overall_status"], "Unavailable")

    def test_7_empty_dataset_does_not_crash(self) -> None:
        empty_df = pd.DataFrame(columns=["Time", *(f"V{i}" for i in range(1, 29)), "Amount"])
        report = analyze_runtime_drift(empty_df, manifest=self.manifest)

        self.assertEqual(report["overall_status"], "Unavailable")
        self.assertEqual(report["batch_rows"], 0)
        self.assertEqual(report["ood_transaction_count"], 0)

    def test_8_small_batch_handled_safely_with_caveat(self) -> None:
        small_df = _sample_matching_reference(self.quantiles, n_rows=10, seed=5)
        report = analyze_runtime_drift(small_df, manifest=self.manifest)

        self.assertTrue(report["small_batch_caveat"])
        self.assertEqual(report["batch_rows"], 10)
        self.assertIn(report["overall_status"], ("Healthy (Low Shift)", "Moderate Shift", "Significant Drift"))
        self.assertTrue(any("Small batch" in rec for rec in report["recommendations"]))

    def test_9_nan_and_infinity_handled_safely(self) -> None:
        df = _sample_matching_reference(self.quantiles, n_rows=100, seed=6)
        df.loc[0, "Amount"] = np.nan
        df.loc[1, "Time"] = np.inf
        df.loc[2, "V25"] = -np.inf

        report = analyze_runtime_drift(df, manifest=self.manifest)
        amt_diag = next(r for r in report["feature_diagnostics"] if r["Feature"] == "Amount")
        t_diag = next(r for r in report["feature_diagnostics"] if r["Feature"] == "Time")
        self.assertEqual(amt_diag["Non-Finite"], 1)
        self.assertEqual(t_diag["Non-Finite"], 1)
        self.assertGreaterEqual(report["ood_transaction_count"], 3)
        for row in report["feature_diagnostics"]:
            self.assertTrue(np.isfinite(row["PSI"]))

    def test_10_feature_names_and_diagnostic_outputs_correct(self) -> None:
        df = pd.read_csv(BASE_DIR / "test_transactions.csv").head(50)
        report = analyze_runtime_drift(df, manifest=self.manifest)

        reported_names = [r["Feature"] for r in report["feature_diagnostics"]]
        self.assertEqual(tuple(reported_names), MONITORED_DRIFT_FEATURES)
        self.assertEqual(classify_psi_severity(0.05), "Low")
        self.assertEqual(classify_psi_severity(0.15), "Moderate")
        self.assertEqual(classify_psi_severity(0.30), "Significant")
        for row in report["feature_diagnostics"]:
            self.assertIn("PSI", row)
            self.assertIn("Severity", row)
            self.assertIn("Out of Ref Range", row)

    def test_11_existing_prediction_probabilities_unchanged(self) -> None:
        df = pd.read_csv(BASE_DIR / "test_transactions.csv")
        df_orig = df.copy(deep=True)
        feats = list(self.bundle["features"])
        scaler = self.bundle["scaler"]
        model = self.bundle["model"]

        X1 = df[feats].copy()
        X1[["Time", "Amount"]] = scaler.transform(X1[["Time", "Amount"]])
        probs_before = model.predict_proba(X1)[:, 1]

        _ = analyze_runtime_drift(df, manifest=self.manifest)

        self.assertTrue(df.equals(df_orig))
        X2 = df[feats].copy()
        X2[["Time", "Amount"]] = scaler.transform(X2[["Time", "Amount"]])
        probs_after = model.predict_proba(X2)[:, 1]
        self.assertTrue(np.array_equal(probs_before, probs_after))

        # Verify Risk Score & Risk Category invariance as well
        risk_before = score_transactions(df, probs_before, expected_features=feats)
        risk_after = score_transactions(df, probs_after, expected_features=feats)
        self.assertTrue(risk_before.equals(risk_after))

    def test_13_constant_feature_and_duplicate_quantiles_handled_safely(self) -> None:
        # 1. Constant-valued incoming feature against standard training quantiles -> high finite PSI, no crash
        const_in_df = _sample_matching_reference(self.quantiles, n_rows=200, seed=33)
        const_in_df["Amount"] = 22.0
        res_const_in = analyze_runtime_drift(const_in_df, manifest=self.manifest)
        amt_diag = next(r for r in res_const_in["feature_diagnostics"] if r["Feature"] == "Amount")
        self.assertTrue(np.isfinite(amt_diag["PSI"]))
        self.assertGreaterEqual(amt_diag["PSI"], 0.25)

        # 2. Constant reference profile (all quantiles == 0.0) & tied quantile edges (0-inflated profile)
        tied_manifest = {
            "training_reference_profile": {
                "status": "verified_training_only",
                "feature_quantiles": {
                    "Time": self.quantiles["Time"],
                    "Amount": {
                        "min": 0.0,
                        "q01": 0.0,
                        "q05": 0.0,
                        "q25": 0.0,
                        "q50": 5.0,
                        "q75": 20.0,
                        "q95": 100.0,
                        "q99": 300.0,
                        "max": 1000.0,
                        "mean": 15.0,
                    },
                    "V1": {
                        "min": 0.0,
                        "q01": 0.0,
                        "q05": 0.0,
                        "q25": 0.0,
                        "q50": 0.0,
                        "q75": 0.0,
                        "q95": 0.0,
                        "q99": 0.0,
                        "max": 0.0,
                        "mean": 0.0,
                    },
                    "V3": self.quantiles["V3"],
                    "V28": self.quantiles["V28"],
                    "V25": self.quantiles["V25"],
                },
            }
        }
        batch = _sample_matching_reference(self.quantiles, n_rows=200, seed=44)
        batch["V1"] = 0.0  # Matches constant 0.0 reference V1
        # Zero-inflated Amount matching 25% zeros
        batch["Amount"] = np.concatenate([np.zeros(50), np.linspace(1.0, 290.0, 150)])
        tied_res = analyze_runtime_drift(batch, manifest=tied_manifest)
        v1_tied = next(r for r in tied_res["feature_diagnostics"] if r["Feature"] == "V1")
        amt_tied = next(r for r in tied_res["feature_diagnostics"] if r["Feature"] == "Amount")
        self.assertAlmostEqual(v1_tied["PSI"], 0.0, places=5)
        self.assertTrue(np.isfinite(amt_tied["PSI"]))

        # Constant V1 deviating from constant 0.0 reference should flag drift & OOD
        batch_dev = batch.copy()
        batch_dev["V1"] = 3.5
        dev_res = analyze_runtime_drift(batch_dev, manifest=tied_manifest)
        v1_dev = next(r for r in dev_res["feature_diagnostics"] if r["Feature"] == "V1")
        self.assertGreater(v1_dev["PSI"], 0.25)
        self.assertEqual(v1_dev["Above Ref Max"], 200)

    def test_12_drift_monitoring_leaves_model_and_manifest_unmodified(self) -> None:
        manifest_before = compute_file_sha256(PROD_MANIFEST_PATH)
        model_before = compute_file_sha256(PROD_MODEL_PATH)

        df = pd.read_csv(BASE_DIR / "test_transactions.csv")
        _ = analyze_runtime_drift(df, manifest_path=PROD_MANIFEST_PATH)

        self.assertEqual(compute_file_sha256(PROD_MODEL_PATH), EXPECTED_PROD_SHA256)
        self.assertEqual(compute_file_sha256(PROD_MODEL_PATH), model_before)
        self.assertEqual(compute_file_sha256(PROD_MANIFEST_PATH), manifest_before)
        ver = verify_model_artifact(PROD_MODEL_PATH, PROD_MANIFEST_PATH, expected_features=self.bundle["features"])
        self.assertTrue(ver["verified"])


if __name__ == "__main__":
    unittest.main()
