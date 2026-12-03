"""Unit tests for FraudGuard Phase 5A model governance and safe deserialization."""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from core.explainability import compute_global_shap
from core.model_governance import (
    ModelVerificationError,
    check_sklearn_compatibility,
    compute_file_sha256,
    load_and_validate_manifest,
    load_verified_model_bundle,
    verify_model_artifact,
)
from core.risk_scoring import score_transactions


BASE_DIR = Path(__file__).resolve().parent.parent
PROD_MODEL_PATH = BASE_DIR / "models" / "fraudguard_model.pkl"
PROD_MANIFEST_PATH = BASE_DIR / "models" / "model_manifest.json"
EXPECTED_PROD_SHA256 = "e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547"
EXPECTED_FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


class TestModelGovernance(unittest.TestCase):
    def _stage_temp_artifacts(self, tmpdir: str) -> tuple[Path, Path, dict]:
        tmp = Path(tmpdir)
        tmp_model = tmp / "fraudguard_model.pkl"
        tmp_manifest = tmp / "model_manifest.json"
        shutil.copy2(PROD_MODEL_PATH, tmp_model)
        manifest_data = json.loads(PROD_MANIFEST_PATH.read_text(encoding="utf-8"))
        tmp_manifest.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
        return tmp_model, tmp_manifest, manifest_data

    def test_existing_production_manifest_verification_succeeds(self) -> None:
        self.assertEqual(compute_file_sha256(PROD_MODEL_PATH), EXPECTED_PROD_SHA256)

        verification = verify_model_artifact(
            PROD_MODEL_PATH,
            PROD_MANIFEST_PATH,
            expected_features=EXPECTED_FEATURES,
        )
        self.assertTrue(verification["verified"])
        self.assertTrue(all(verification["checks"].values()))
        self.assertEqual(verification["errors"], [])
        self.assertEqual(verification["actual_sha256"], EXPECTED_PROD_SHA256)

        manifest = verification["manifest"]
        self.assertEqual(manifest["model_id"], "FraudGuard Random Forest")
        self.assertEqual(manifest["default_threshold"], 0.30)
        self.assertEqual(manifest["training_reference_profile"]["sample_count"], 227845)

        bundle, loaded_ver = load_verified_model_bundle(
            PROD_MODEL_PATH,
            PROD_MANIFEST_PATH,
            expected_features=EXPECTED_FEATURES,
        )
        self.assertTrue(loaded_ver["verified"])
        self.assertEqual(list(bundle["features"]), EXPECTED_FEATURES)

        # Confirm prediction, risk scoring, and SHAP remain intact on verified bundle
        sample_df = pd.read_csv(BASE_DIR / "test_transactions.csv").head(8)
        X = sample_df[bundle["features"]].copy()
        X[["Time", "Amount"]] = bundle["scaler"].transform(X[["Time", "Amount"]])
        probs = bundle["model"].predict_proba(X)[:, 1]
        risk_df = score_transactions(sample_df, probs, expected_features=bundle["features"])
        shap_res = compute_global_shap(
            sample_df, bundle["model"], bundle["scaler"], bundle["features"], max_samples=8
        )
        self.assertEqual(len(probs), 8)
        self.assertEqual(len(risk_df), 8)
        self.assertEqual(shap_res["evaluated_rows"], 8)

    def test_incorrect_hash_rejected_without_deserialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model, tmp_manifest, manifest_data = self._stage_temp_artifacts(tmpdir)
            tampered_manifest = copy.deepcopy(manifest_data)
            tampered_manifest["sha256"] = "0" * 64
            tmp_manifest.write_text(json.dumps(tampered_manifest), encoding="utf-8")

            with patch("core.model_governance.joblib.load") as mock_load:
                with self.assertRaises(ModelVerificationError) as ctx:
                    load_verified_model_bundle(
                        tmp_model, tmp_manifest, expected_features=EXPECTED_FEATURES
                    )
                mock_load.assert_not_called()
            self.assertIn("SHA-256", str(ctx.exception))

    def test_tampered_artifact_bytes_rejected_without_deserialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model, tmp_manifest, _ = self._stage_temp_artifacts(tmpdir)
            raw = bytearray(tmp_model.read_bytes())
            raw[0] = (raw[0] + 1) % 256
            tmp_model.write_bytes(bytes(raw))

            with patch("core.model_governance.joblib.load") as mock_load:
                with self.assertRaises(ModelVerificationError):
                    load_verified_model_bundle(
                        tmp_model, tmp_manifest, expected_features=EXPECTED_FEATURES
                    )
                mock_load.assert_not_called()

    def test_missing_artifact_and_missing_manifest_rejected_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model, tmp_manifest, _ = self._stage_temp_artifacts(tmpdir)

            # Missing artifact
            tmp_model.unlink()
            with patch("core.model_governance.joblib.load") as mock_load:
                res = verify_model_artifact(tmp_model, tmp_manifest)
                self.assertFalse(res["verified"])
                self.assertFalse(res["checks"]["artifact_exists"])
                with self.assertRaises(ModelVerificationError):
                    load_verified_model_bundle(tmp_model, tmp_manifest)
                mock_load.assert_not_called()

            # Missing manifest
            shutil.copy2(PROD_MODEL_PATH, tmp_model)
            tmp_manifest.unlink()
            manifest_obj, errs = load_and_validate_manifest(tmp_manifest)
            self.assertIsNone(manifest_obj)
            self.assertTrue(len(errs) > 0)
            with patch("core.model_governance.joblib.load") as mock_load:
                with self.assertRaises(ModelVerificationError):
                    load_verified_model_bundle(tmp_model, tmp_manifest)
                mock_load.assert_not_called()

    def test_incorrect_artifact_size_rejected_without_deserialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model, tmp_manifest, manifest_data = self._stage_temp_artifacts(tmpdir)
            bad_manifest = copy.deepcopy(manifest_data)
            bad_manifest["artifact_size_bytes"] = int(manifest_data["artifact_size_bytes"]) + 128
            tmp_manifest.write_text(json.dumps(bad_manifest), encoding="utf-8")

            with patch("core.model_governance.joblib.load") as mock_load:
                res = verify_model_artifact(tmp_model, tmp_manifest)
                self.assertFalse(res["verified"])
                self.assertFalse(res["checks"]["size_match"])
                with self.assertRaises(ModelVerificationError) as ctx:
                    load_verified_model_bundle(tmp_model, tmp_manifest)
                mock_load.assert_not_called()
            self.assertIn("size mismatch", str(ctx.exception))

    def test_incorrect_feature_ordering_rejected_without_deserialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model, tmp_manifest, manifest_data = self._stage_temp_artifacts(tmpdir)
            bad_features = list(manifest_data["features"])
            bad_features[0], bad_features[-1] = bad_features[-1], bad_features[0]
            bad_manifest = copy.deepcopy(manifest_data)
            bad_manifest["features"] = bad_features
            tmp_manifest.write_text(json.dumps(bad_manifest), encoding="utf-8")

            with patch("core.model_governance.joblib.load") as mock_load:
                with self.assertRaises(ModelVerificationError) as ctx:
                    load_verified_model_bundle(
                        tmp_model, tmp_manifest, expected_features=EXPECTED_FEATURES
                    )
                mock_load.assert_not_called()
            self.assertIn("ordering mismatch", str(ctx.exception))

    def test_runtime_version_mismatch_reported_and_major_minor_blocked(self) -> None:
        exact = check_sklearn_compatibility("1.9.1", "1.9.1")
        self.assertTrue(exact["compatible"])
        self.assertEqual(exact["match_level"], "exact")

        patch_diff = check_sklearn_compatibility("1.9.1", "1.9.2", strict_exact=False)
        self.assertTrue(patch_diff["compatible"])
        self.assertEqual(patch_diff["match_level"], "patch_mismatch")

        patch_strict = check_sklearn_compatibility("1.9.1", "1.9.2", strict_exact=True)
        self.assertFalse(patch_strict["compatible"])

        major_diff = check_sklearn_compatibility("1.9.1", "2.0.0")
        self.assertFalse(major_diff["compatible"])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model, tmp_manifest, _ = self._stage_temp_artifacts(tmpdir)
            with patch("core.model_governance.joblib.load") as mock_load:
                with self.assertRaises(ModelVerificationError) as ctx:
                    load_verified_model_bundle(
                        tmp_model,
                        tmp_manifest,
                        expected_features=EXPECTED_FEATURES,
                        runtime_sklearn_version="1.5.2",
                    )
                mock_load.assert_not_called()
            self.assertIn("Incompatible scikit-learn", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
