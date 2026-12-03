"""Centralized multi-dataset pipeline registry and governance loader for FraudGuard.

Each registered dataset pipeline defines independent raw input validation,
feature preprocessing, governed model artifact paths, manifest paths,
training drift baselines, and benchmark metadata so feature spaces and
metrics never mix across datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from core.drift_monitoring import MONITORED_DRIFT_FEATURES
from core.model_governance import load_verified_model_bundle, verify_model_artifact
from core.paysim_pipeline import (
    PAYSIM_CATEGORICAL_INPUT_COLUMNS,
    PAYSIM_ENGINEERED_FEATURES,
    PAYSIM_MONITORED_DRIFT_FEATURES,
    PAYSIM_RAW_REQUIRED_COLUMNS,
    engineer_paysim_features,
)

BASE_DIR: Path = Path(__file__).resolve().parent.parent

CREDITCARD_FEATURES: tuple[str, ...] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
)


@dataclass(frozen=True)
class DatasetPipelineSpec:
    """Configuration contract for an independent FraudGuard fraud detection pipeline."""

    pipeline_id: str
    display_name: str
    short_label: str
    model_path: Path
    manifest_path: Path
    required_raw_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    model_features: tuple[str, ...]
    target_column: str
    monitored_drift_features: tuple[str, ...]
    temporal_field_label: str
    amount_field: str
    pca_enabled: bool
    default_threshold_fallback: float
    preprocessing_label: str
    preprocess_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None


DATASET_REGISTRY: dict[str, DatasetPipelineSpec] = {
    "creditcard": DatasetPipelineSpec(
        pipeline_id="creditcard",
        display_name="Credit Card Fraud (PCA 30-Feature)",
        short_label="Credit Card Fraud",
        model_path=BASE_DIR / "models" / "fraudguard_model.pkl",
        manifest_path=BASE_DIR / "models" / "model_manifest.json",
        required_raw_columns=CREDITCARD_FEATURES,
        categorical_columns=(),
        model_features=CREDITCARD_FEATURES,
        target_column="Class",
        monitored_drift_features=MONITORED_DRIFT_FEATURES,
        temporal_field_label="Time",
        amount_field="Amount",
        pca_enabled=True,
        default_threshold_fallback=0.30,
        preprocessing_label="StandardScaler",
        preprocess_fn=None,
    ),
    "paysim": DatasetPipelineSpec(
        pipeline_id="paysim",
        display_name="PaySim Mobile Money Fraud",
        short_label="PaySim Fraud",
        model_path=BASE_DIR / "models" / "paysim_fraud_model.pkl",
        manifest_path=BASE_DIR / "models" / "paysim_model_manifest.json",
        required_raw_columns=PAYSIM_RAW_REQUIRED_COLUMNS,
        categorical_columns=PAYSIM_CATEGORICAL_INPUT_COLUMNS,
        model_features=PAYSIM_ENGINEERED_FEATURES,
        target_column="isFraud",
        monitored_drift_features=PAYSIM_MONITORED_DRIFT_FEATURES,
        temporal_field_label="step",
        amount_field="amount",
        pca_enabled=False,
        default_threshold_fallback=0.50,
        preprocessing_label="PaySim Behavioral & Balance Feature Engineering (18 features)",
        preprocess_fn=engineer_paysim_features,
    ),
}

DEFAULT_PIPELINE_ID = "creditcard"


def list_dataset_pipelines() -> list[DatasetPipelineSpec]:
    """Return all registered FraudGuard fraud pipelines in display order."""
    return [DATASET_REGISTRY["creditcard"], DATASET_REGISTRY["paysim"]]


def get_pipeline_spec(pipeline_id: str | None) -> DatasetPipelineSpec:
    """Resolve a registered dataset pipeline specification safely."""
    key = str(pipeline_id or DEFAULT_PIPELINE_ID).strip().lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Unsupported dataset pipeline: {pipeline_id!r}")
    return DATASET_REGISTRY[key]


def verify_pipeline_artifact(pipeline_id: str) -> dict[str, Any]:
    """Verify artifact integrity and manifest schema for a registered pipeline."""
    spec = get_pipeline_spec(pipeline_id)
    return verify_model_artifact(
        spec.model_path,
        spec.manifest_path,
        expected_features=spec.model_features,
    )


def load_pipeline_artifacts(
    pipeline_id: str,
) -> tuple[dict[str, Any], dict[str, Any], DatasetPipelineSpec]:
    """Verify and load bundle + manifest + spec for the chosen pipeline."""
    spec = get_pipeline_spec(pipeline_id)
    bundle, verification = load_verified_model_bundle(
        spec.model_path,
        spec.manifest_path,
        expected_features=spec.model_features,
    )
    return bundle, verification, spec


def detect_matching_pipeline_ids(df: pd.DataFrame | None) -> list[str]:
    """Return registered pipeline IDs whose required raw input columns exist in ``df``."""
    if df is None or len(df.columns) == 0:
        return []
    cols = {str(c) for c in df.columns}
    matched: list[str] = []
    for spec in list_dataset_pipelines():
        if all(req in cols for req in spec.required_raw_columns):
            matched.append(spec.pipeline_id)
    return matched


def score_batch_with_pipeline(
    df: pd.DataFrame,
    bundle: Mapping[str, Any],
    spec: DatasetPipelineSpec,
) -> tuple[Any, pd.DataFrame]:
    """Transform raw dataset rows and predict class-1 fraud probabilities for ``spec``."""
    if spec.preprocess_fn is not None:
        X_model_df = spec.preprocess_fn(df)
    else:
        X_model_df = df[list(spec.model_features)].copy()
        for col in spec.model_features:
            X_model_df[col] = pd.to_numeric(X_model_df[col], errors="coerce")

    scaler = bundle.get("scaler")
    if scaler is not None:
        scaler_cols = list(getattr(scaler, "feature_names_in_", list(X_model_df.columns)))
        if scaler_cols and all(c in X_model_df.columns for c in scaler_cols):
            X_transformed = X_model_df.copy()
            X_transformed[scaler_cols] = scaler.transform(X_transformed[scaler_cols])
        else:
            X_transformed = scaler.transform(X_model_df)
    else:
        X_transformed = X_model_df

    probs = bundle["model"].predict_proba(X_transformed)[:, 1]
    return probs, X_model_df
