"""Cryptographic verification and governance validation for FraudGuard model artifacts.

Verifies manifest schema, file existence, artifact byte size, SHA-256 digest,
exact feature ordering, and runtime scikit-learn compatibility BEFORE calling
``joblib.load()`` so unverified or tampered artifacts are never deserialized.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

import joblib
import sklearn


EXPECTED_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_MANIFEST_FIELDS: tuple[str, ...] = (
    "model_id",
    "model_version",
    "artifact_filename",
    "sha256",
    "artifact_size_bytes",
    "model_type",
    "scikit_learn_version",
    "features",
    "scaler",
    "default_threshold",
    "manifest_created_at",
)


class ModelVerificationError(RuntimeError):
    """Raised when pre-load governance checks fail and deserialization is blocked."""


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 64 KiB chunks."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_version_tuple(version_str: str) -> tuple[int, ...] | None:
    """Parse leading numeric major/minor/patch components from a PEP 440 version string."""
    parts = []
    for token in str(version_str).strip().split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if len(parts) >= 2 else None


def check_sklearn_compatibility(
    expected_version: str,
    runtime_version: str | None = None,
    *,
    strict_exact: bool = False,
) -> dict[str, Any]:
    """Validate runtime scikit-learn compatibility against manifest version."""
    actual = str(runtime_version or sklearn.__version__).strip()
    expected = str(expected_version).strip()

    exp_tuple = _parse_version_tuple(expected)
    act_tuple = _parse_version_tuple(actual)
    if exp_tuple is None or act_tuple is None:
        return {
            "compatible": False,
            "match_level": "invalid_version",
            "expected_version": expected,
            "runtime_version": actual,
            "message": f"Unparseable scikit-learn version (expected='{expected}', runtime='{actual}').",
        }

    if actual == expected:
        return {
            "compatible": True,
            "match_level": "exact",
            "expected_version": expected,
            "runtime_version": actual,
            "message": f"Exact scikit-learn version match ({actual}).",
        }

    if exp_tuple[:2] != act_tuple[:2]:
        return {
            "compatible": False,
            "match_level": "major_minor_mismatch",
            "expected_version": expected,
            "runtime_version": actual,
            "message": (
                f"Incompatible scikit-learn major.minor runtime: manifest expects '{expected}', "
                f"runtime is '{actual}'."
            ),
        }

    if strict_exact:
        return {
            "compatible": False,
            "match_level": "patch_mismatch_strict",
            "expected_version": expected,
            "runtime_version": actual,
            "message": (
                f"Strict scikit-learn version mismatch: manifest expects '{expected}', "
                f"runtime is '{actual}'."
            ),
        }

    return {
        "compatible": True,
        "match_level": "patch_mismatch",
        "expected_version": expected,
        "runtime_version": actual,
        "message": (
            f"Patch-level scikit-learn difference detected (manifest '{expected}', runtime '{actual}')."
        ),
    }


def load_and_validate_manifest(
    manifest_path: str | Path,
    *,
    expected_features: Sequence[str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Load governance manifest JSON cleanly and validate required fields & types."""
    path = Path(manifest_path)
    errors: list[str] = []

    if not path.is_file():
        return None, [f"Model manifest not found: {path}"]

    try:
        raw_text = path.read_text(encoding="utf-8")
        manifest = json.loads(raw_text)
    except Exception as exc:
        return None, [f"Failed to read or parse model manifest '{path}': {exc}"]

    if not isinstance(manifest, dict):
        return None, [f"Model manifest '{path}' must be a JSON object."]

    missing_fields = [field for field in REQUIRED_MANIFEST_FIELDS if field not in manifest]
    if missing_fields:
        errors.append("Manifest missing required fields: " + ", ".join(missing_fields))

    sha_val = str(manifest.get("sha256", "")).strip().lower()
    if not EXPECTED_HEX_SHA256_RE.match(sha_val):
        errors.append("Manifest 'sha256' must be a valid 64-character lowercase hexadecimal digest.")

    size_val = manifest.get("artifact_size_bytes")
    if not isinstance(size_val, int) or isinstance(size_val, bool) or size_val <= 0:
        errors.append("Manifest 'artifact_size_bytes' must be a positive integer.")

    features = manifest.get("features")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(col, str) and col for col in features)
        or len(set(features)) != len(features)
    ):
        errors.append("Manifest 'features' must be a non-empty list of unique non-empty strings.")
    elif expected_features is not None and list(features) != [str(c) for c in expected_features]:
        errors.append(
            f"Manifest feature schema or ordering mismatch (expected {len(expected_features)} ordered features)."
        )

    scaler_info = manifest.get("scaler")
    if not isinstance(scaler_info, dict) or not scaler_info.get("type"):
        errors.append("Manifest 'scaler' metadata must be a JSON object containing 'type'.")

    threshold = manifest.get("default_threshold")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not (0.0 < float(threshold) < 1.0)
    ):
        errors.append("Manifest 'default_threshold' must be a float in (0.0, 1.0).")

    if errors:
        return manifest, errors
    return manifest, []


def verify_model_artifact(
    model_path: str | Path,
    manifest_path: str | Path,
    *,
    expected_features: Sequence[str] | None = None,
    runtime_sklearn_version: str | None = None,
    strict_sklearn_version: bool = False,
) -> dict[str, Any]:
    """Verify manifest, file existence, byte size, SHA-256, feature order, and runtime before unpickling."""
    artifact = Path(model_path)
    manifest_p = Path(manifest_path)

    checks = {
        "manifest_valid": False,
        "artifact_exists": False,
        "size_match": False,
        "sha256_match": False,
        "feature_schema_valid": False,
        "sklearn_compatible": False,
    }
    errors: list[str] = []
    warnings_list: list[str] = []
    actual_size: int | None = None
    actual_sha256: str | None = None
    runtime_sk = str(runtime_sklearn_version or sklearn.__version__).strip()

    manifest, manifest_errors = load_and_validate_manifest(
        manifest_p, expected_features=expected_features
    )
    if manifest_errors or manifest is None:
        errors.extend(manifest_errors)
    else:
        checks["manifest_valid"] = True
        checks["feature_schema_valid"] = True
        if str(manifest["artifact_filename"]) != artifact.name:
            checks["manifest_valid"] = False
            errors.append(
                f"Artifact filename mismatch: manifest expects '{manifest['artifact_filename']}', "
                f"got '{artifact.name}'."
            )

    if not artifact.is_file():
        errors.append(f"Model artifact file missing: {artifact}")
    else:
        checks["artifact_exists"] = True
        actual_size = int(artifact.stat().st_size)
        if manifest is not None and checks["manifest_valid"]:
            expected_size = int(manifest["artifact_size_bytes"])
            if actual_size == expected_size:
                checks["size_match"] = True
            else:
                errors.append(
                    f"Model artifact size mismatch: expected {expected_size} bytes, got {actual_size} bytes."
                )

            actual_sha256 = compute_file_sha256(artifact)
            expected_sha = str(manifest["sha256"]).strip().lower()
            if actual_sha256 == expected_sha:
                checks["sha256_match"] = True
            else:
                errors.append(
                    f"Model SHA-256 verification failed: expected '{expected_sha}', got '{actual_sha256}'."
                )

    if manifest is not None and "scikit_learn_version" in manifest:
        sk_check = check_sklearn_compatibility(
            str(manifest["scikit_learn_version"]),
            runtime_version=runtime_sk,
            strict_exact=strict_sklearn_version,
        )
        checks["sklearn_compatible"] = bool(sk_check["compatible"])
        if not sk_check["compatible"]:
            errors.append(sk_check["message"])
        elif sk_check["match_level"] != "exact":
            warnings_list.append(sk_check["message"])

    verified = bool(all(checks.values()) and len(errors) == 0)
    return {
        "verified": verified,
        "checks": checks,
        "errors": errors,
        "warnings": warnings_list,
        "manifest": manifest,
        "artifact_path": str(artifact),
        "manifest_path": str(manifest_p),
        "actual_size_bytes": actual_size,
        "actual_sha256": actual_sha256,
        "runtime_sklearn_version": runtime_sk,
    }


def load_verified_model_bundle(
    model_path: str | Path,
    manifest_path: str | Path,
    *,
    expected_features: Sequence[str] | None = None,
    runtime_sklearn_version: str | None = None,
    strict_sklearn_version: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify artifact integrity BEFORE calling ``joblib.load()`` and return (bundle, verification)."""
    verification = verify_model_artifact(
        model_path,
        manifest_path,
        expected_features=expected_features,
        runtime_sklearn_version=runtime_sklearn_version,
        strict_sklearn_version=strict_sklearn_version,
    )
    if not verification["verified"]:
        raise ModelVerificationError("; ".join(verification["errors"]))

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict):
        raise ModelVerificationError("Deserialized model bundle is not a valid dictionary.")

    for required_key in ("model", "scaler", "features"):
        if required_key not in bundle:
            raise ModelVerificationError(f"Deserialized model bundle missing key '{required_key}'.")

    manifest = verification["manifest"]
    bundle_features = [str(col) for col in bundle["features"]]
    if bundle_features != list(manifest["features"]):
        raise ModelVerificationError(
            "Deserialized bundle features do not match governed manifest feature ordering."
        )

    return bundle, verification
