"""Dataset-agnostic automatic model routing engine for FraudGuard.

Silently matches an arbitrary uploaded DataFrame against verified internal
fraud-detection pipelines using strict exact-column validation, type/finite-value
checks, and cryptographic governance checks before allowing inference.

Public messages remain strictly dataset-agnostic and never expose internal
dataset names, model file identifiers, or pipeline IDs.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

import numpy as np
import pandas as pd

from core.dataset_registry import (
    DatasetPipelineSpec,
    list_dataset_pipelines,
    load_pipeline_artifacts,
    score_batch_with_pipeline,
    verify_pipeline_artifact,
)
from core.schema_compatibility import inspect_uploaded_dataset


def _detect_exact_pipeline_matches(df: pd.DataFrame) -> list[DatasetPipelineSpec]:
    """Return all registered internal pipelines whose exact required raw columns exist in ``df``."""
    cols = {str(c) for c in df.columns}
    matched: list[DatasetPipelineSpec] = []
    for spec in list_dataset_pipelines():
        if all(req in cols for req in spec.required_raw_columns):
            matched.append(spec)
    return matched


def _find_duplicate_columns(df: pd.DataFrame) -> list[str]:
    counts = Counter(str(c) for c in df.columns)
    return [name for name, cnt in counts.items() if cnt > 1]


def prepare_routed_model_inputs(
    df: pd.DataFrame,
    spec: DatasetPipelineSpec,
) -> pd.DataFrame:
    """Slice strictly the required input columns in exact pipeline order without mutating ``df``."""
    missing = [col for col in spec.required_raw_columns if col not in df.columns]
    if missing:
        raise ValueError("Missing required input columns for model execution: " + ", ".join(missing))
    # Preserve exact required input column order and strip extra context/leakage columns.
    return df.loc[:, list(spec.required_raw_columns)].copy()


def inspect_and_route_dataset(
    df: pd.DataFrame,
    *,
    dataset_name: str = "Uploaded Dataset",
    verify_model: bool = True,
) -> dict[str, Any]:
    """Validate an uploaded DataFrame and route strictly to at most one verified pipeline.

    Returns neutral public messaging suitable for UI display alongside separated
    ``internal`` diagnostics (containing internal pipeline IDs for backend calls).
    Never guesses on fuzzy column names, never routes ambiguous matches, and never
    passes incompatible schemas to any model.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    row_count = int(len(df))
    col_count = int(len(df.columns))
    base_response: dict[str, Any] = {
        "dataset_name": str(dataset_name or "Uploaded Dataset"),
        "row_count": row_count,
        "column_count": col_count,
        "compatible": False,
        "ml_ready": False,
        "universal_dq_available": bool(col_count > 0),
        "route_status": "universal_only",
        "public_status_label": "Universal Data Quality Analysis Available",
        "public_message": (
            "Fraud prediction is unavailable for this dataset. "
            "Universal data quality analysis is available and no predictions were generated."
        ),
        "public_capabilities": {
            "fraud_prediction": False,
            "universal_data_quality": bool(col_count > 0),
            "explainability": False,
            "drift_monitoring": False,
        },
        "context_columns": [str(c) for c in df.columns],
        "required_input_columns": [],
        "model_feature_count": 0,
        "default_threshold": None,
        "compatibility_details": None,
        "internal": {
            "pipeline_id": None,
            "model_verified": False,
            "matched_pipeline_ids": [],
            "verification_errors": [],
        },
    }

    if col_count == 0 or row_count == 0:
        base_response["route_status"] = "empty_dataset"
        base_response["public_status_label"] = "Empty Dataset — Prediction Unavailable"
        base_response["public_message"] = (
            "The uploaded dataset contains no transaction rows to score. "
            "Add at least one data record before running fraud screening."
        )
        return base_response

    duplicate_cols = _find_duplicate_columns(df)
    if duplicate_cols:
        base_response["route_status"] = "duplicate_columns"
        base_response["public_status_label"] = "Invalid Schema — Duplicate Column Headers"
        base_response["public_message"] = (
            f"Duplicate column headers were detected ({', '.join(duplicate_cols[:5])}). "
            "Rename duplicate columns uniquely before screening."
        )
        return base_response

    matched_specs = _detect_exact_pipeline_matches(df)
    matched_ids = [s.pipeline_id for s in matched_specs]
    base_response["internal"]["matched_pipeline_ids"] = matched_ids

    if len(matched_specs) == 0:
        # Arbitrary tabular CSV: perform universal structural inspection without forcing any ML schema
        compat_generic = inspect_uploaded_dataset(
            df,
            dataset_name,
            (),
            pipeline_id="universal",
            pipeline_label="Universal CSV Inspection",
        )
        compat_generic["schema_compatible"] = False
        compat_generic["ml_ready"] = False
        compat_generic["status"] = "universal_only"
        compat_generic["status_label"] = base_response["public_status_label"]
        compat_generic["explanation"] = base_response["public_message"]
        base_response["compatibility_details"] = compat_generic
        return base_response

    if len(matched_specs) > 1:
        base_response["route_status"] = "ambiguous_schema"
        base_response["public_status_label"] = "Ambiguous Dataset Schema — Screening Blocked"
        base_response["public_message"] = (
            "Dataset structure matches multiple conflicting screening schemas simultaneously. "
            "Automated fraud prediction is blocked to prevent model ambiguity; universal data quality analysis remains available."
        )
        return base_response

    spec = matched_specs[0]
    compat = inspect_uploaded_dataset(
        df,
        dataset_name,
        spec.required_raw_columns,
        categorical_features=spec.categorical_columns,
        pipeline_id=spec.pipeline_id,
        pipeline_label="Automated Screening Engine",
        schema_summary=f"{len(spec.required_raw_columns)} validated input columns",
    )

    # Enforce finite numeric verification explicitly across all non-categorical required columns
    cat_set = set(spec.categorical_columns)
    invalid_cols = list(compat.get("invalid_numeric_columns", []))
    if compat["schema_compatible"] and not invalid_cols:
        for col in spec.required_raw_columns:
            if col in cat_set:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")
            if not np.isfinite(vals).all():
                invalid_cols.append(
                    {
                        "Column": col,
                        "Invalid / Missing Count": int((~np.isfinite(vals)).sum()),
                        "Detected Data Type": str(df[col].dtype),
                    }
                )

    base_response["compatibility_details"] = compat
    base_response["required_input_columns"] = list(spec.required_raw_columns)
    base_response["context_columns"] = list(compat.get("extra_columns", []))
    base_response["model_feature_count"] = len(spec.model_features)
    base_response["internal"]["pipeline_id"] = spec.pipeline_id

    if not compat["ml_ready"] or invalid_cols:
        bad_names = ", ".join(item["Column"] for item in invalid_cols[:6])
        if len(invalid_cols) > 6:
            bad_names += f" (+{len(invalid_cols) - 6} more)"
        base_response["compatible"] = bool(compat["schema_compatible"])
        base_response["ml_ready"] = False
        base_response["route_status"] = "invalid_values"
        base_response["public_status_label"] = "Dataset Structure Matched — Invalid Feature Values"
        base_response["public_message"] = (
            f"Required columns match an internal screening engine, but missing, non-finite, or invalid values "
            f"were found in: {bad_names}. Clean those fields before running fraud screening; universal data quality analysis remains available."
        )
        return base_response

    # Verify governed artifact integrity BEFORE reporting ml_ready=True
    default_threshold = float(spec.default_threshold_fallback)
    verif_errors: list[str] = []
    model_verified = True
    if verify_model:
        verif = verify_pipeline_artifact(spec.pipeline_id)
        model_verified = bool(verif.get("verified", False))
        verif_errors = list(verif.get("errors", []))
        manifest = verif.get("manifest") or {}
        if "default_threshold" in manifest:
            default_threshold = float(manifest["default_threshold"])

    base_response["internal"]["model_verified"] = model_verified
    base_response["internal"]["verification_errors"] = verif_errors

    if not model_verified:
        base_response["compatible"] = True
        base_response["ml_ready"] = False
        base_response["route_status"] = "verification_failed"
        base_response["public_status_label"] = "Screening Model Integrity Check Failed"
        base_response["public_message"] = (
            "Dataset structure validated successfully, but the internal screening artifact failed integrity verification. "
            "Prediction is blocked."
        )
        return base_response

    base_response["compatible"] = True
    base_response["ml_ready"] = True
    base_response["route_status"] = "compatible"
    base_response["default_threshold"] = default_threshold
    base_response["public_status_label"] = "Compatible Fraud Detection Model Identified"
    base_response["public_message"] = (
        "Dataset structure validated successfully. Automated fraud risk screening, feature explainability, "
        "distribution monitoring, and universal data quality analysis are available."
    )
    base_response["public_capabilities"] = {
        "fraud_prediction": True,
        "universal_data_quality": True,
        "explainability": True,
        "drift_monitoring": True,
    }
    return base_response


def run_routed_inference(
    df: pd.DataFrame,
    *,
    dataset_name: str = "Uploaded Dataset",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Validate, automatically route, and score ``df`` strictly if compatible and verified.

    Incompatible or ambiguous datasets never load or invoke any ML model.
    """
    route = inspect_and_route_dataset(df, dataset_name=dataset_name, verify_model=True)
    if not route["ml_ready"]:
        return {
            "scored": False,
            "route": route,
            "probabilities": None,
            "predictions": None,
            "model_inputs": None,
            "threshold_used": None,
        }

    pid = route["internal"]["pipeline_id"]
    bundle, verif, spec = load_pipeline_artifacts(pid)
    ordered_raw = prepare_routed_model_inputs(df, spec)
    probs, X_model = score_batch_with_pipeline(ordered_raw, bundle, spec)

    active_thr = (
        float(threshold)
        if threshold is not None
        else float(verif["manifest"].get("default_threshold", spec.default_threshold_fallback))
    )
    preds = (probs >= active_thr).astype(int)

    return {
        "scored": True,
        "route": route,
        "probabilities": probs,
        "predictions": preds,
        "model_inputs": X_model,
        "threshold_used": active_thr,
    }
