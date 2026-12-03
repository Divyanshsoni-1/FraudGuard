"""Model-level Explainable AI (XAI) module for FraudGuard using SHAP TreeExplainer.

Computes global and per-transaction SHAP contributions strictly against the
pre-trained Random Forest model and the exact StandardScaler-transformed
features consumed by predict_proba().
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from core.paysim_pipeline import PAYSIM_FEATURE_DESCRIPTIONS

try:
    import shap  # type: ignore
except ImportError:  # pragma: no cover - exercised via unit tests
    shap = None


class ShapUnavailableError(RuntimeError):
    """Raised when SHAP is not installed or TreeExplainer cannot be initialized."""


def is_shap_available() -> bool:
    """Return True when the shap library is importable."""
    return shap is not None


def _describe_feature_truthfully(feature_name: str) -> str:
    """Return an honest, non-fabricated, dataset-agnostic human label for model features."""
    if feature_name in PAYSIM_FEATURE_DESCRIPTIONS:
        return PAYSIM_FEATURE_DESCRIPTIONS[feature_name].replace("PaySim ", "")
    if feature_name.startswith("V") and feature_name[1:].isdigit():
        idx = int(feature_name[1:])
        if 1 <= idx <= 28:
            return f"anonymized PCA component {feature_name}"
    if feature_name == "Amount":
        return "Transaction Amount"
    if feature_name == "Time":
        return "Transaction Time"
    return f"feature {feature_name}"


def resolve_fraud_class_index(model: Any, positive_label: int = 1) -> int:
    """Resolve the column index corresponding to the Fraud class in model.classes_."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        return 1

    classes_list = list(classes)
    if positive_label in classes_list:
        return int(classes_list.index(positive_label))

    # Fall back to string matching only if labels were stored as strings (e.g., "1" or "Fraud").
    for idx, cls in enumerate(classes_list):
        if str(cls).strip().lower() in {str(positive_label).lower(), "fraud"}:
            return idx

    raise ValueError(
        f"Fraud class label {positive_label!r} not found in model.classes_={classes_list!r}."
    )


def prepare_model_inputs(
    df: pd.DataFrame,
    features: Sequence[str],
    scaler: Any,
    *,
    feature_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Validate and transform input rows identically to the active model pipeline."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Cannot compute SHAP explanations for an empty DataFrame.")

    feature_list = list(features)
    if feature_transform is not None:
        transformed_raw = feature_transform(df)
        missing = [col for col in feature_list if col not in transformed_raw.columns]
        if missing:
            raise ValueError("Missing transformed model feature columns: " + ", ".join(missing))
        X = transformed_raw[feature_list].copy()
    else:
        missing = [col for col in feature_list if col not in df.columns]
        if missing:
            raise ValueError("Missing required model feature columns: " + ", ".join(missing))
        X = df[feature_list].copy()

    for col in feature_list:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if X.isnull().any().any() or not np.isfinite(X.to_numpy(dtype="float64")).all():
        raise ValueError("Invalid, missing, or non-finite numeric values found in model features.")

    if scaler is not None:
        scaler_cols = list(getattr(scaler, "feature_names_in_", ["Time", "Amount"]))
        present_scaler_cols = [col for col in scaler_cols if col in X.columns]
        if present_scaler_cols:
            if len(present_scaler_cols) != len(scaler_cols):
                raise ValueError(
                    "Missing scaler feature columns: "
                    + ", ".join(c for c in scaler_cols if c not in present_scaler_cols)
                )
            X[scaler_cols] = scaler.transform(X[scaler_cols])

    return X


def _extract_fraud_shap_and_base(
    raw_shap: Any,
    expected_value: Any,
    fraud_idx: int,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP outputs across SHAP versions into (2D fraud SHAP array, float base_value)."""
    # Handle shap.Explanation wrapper if returned.
    if hasattr(raw_shap, "values") and not isinstance(raw_shap, (list, np.ndarray)):
        if getattr(raw_shap, "base_values", None) is not None:
            expected_value = raw_shap.base_values
        raw_shap = raw_shap.values

    if isinstance(raw_shap, list):
        if fraud_idx >= len(raw_shap):
            raise ValueError(
                f"Fraud class index {fraud_idx} out of range for SHAP list of length {len(raw_shap)}."
            )
        arr = np.asarray(raw_shap[fraud_idx], dtype="float64")
    else:
        arr = np.asarray(raw_shap, dtype="float64")
        if arr.ndim == 3:
            if fraud_idx >= arr.shape[2]:
                raise ValueError(
                    f"Fraud class index {fraud_idx} out of range for SHAP array shape {arr.shape}."
                )
            arr = arr[:, :, fraud_idx]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Unsupported SHAP output dimensions: shape {arr.shape}.")

    if arr.shape != (n_samples, n_features):
        raise ValueError(
            f"Unexpected SHAP shape {arr.shape}; expected ({n_samples}, {n_features})."
        )

    # Resolve scalar expected_value for the Fraud class.
    if expected_value is None:
        base_val = 0.0
    elif isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype="float64")
        if ev_arr.ndim == 0:
            base_val = float(ev_arr)
        elif ev_arr.ndim == 1:
            base_val = float(ev_arr[fraud_idx] if len(ev_arr) > fraud_idx else ev_arr[0])
        else:
            # Per-sample multi-class base_values (n_samples, n_classes)
            base_val = float(ev_arr[0, fraud_idx] if ev_arr.shape[1] > fraud_idx else ev_arr[0, 0])
    else:
        base_val = float(expected_value)

    if not math.isfinite(base_val):
        base_val = 0.0

    return arr, base_val


def create_tree_explainer(model: Any) -> Any:
    """Create a SHAP TreeExplainer for the pre-trained Random Forest model."""
    if shap is None:
        raise ShapUnavailableError(
            "The 'shap' package is not installed in the active Python environment."
        )
    try:
        return shap.TreeExplainer(model)
    except Exception as exc:
        raise ShapUnavailableError(f"Failed to initialize SHAP TreeExplainer: {exc}") from exc


def compute_global_shap(
    df: pd.DataFrame,
    model: Any,
    scaler: Any,
    features: Sequence[str],
    *,
    positive_label: int = 1,
    max_samples: int | None = 500,
    explainer: Any | None = None,
    feature_transform: Any | None = None,
) -> dict[str, Any]:
    """Compute global SHAP feature importance across analysed transactions."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("No transactions available for SHAP analysis.")

    total_rows = len(df)
    if max_samples is not None and max_samples > 0 and total_rows > max_samples:
        sample_df = df.iloc[:max_samples]
        sampled = True
    else:
        sample_df = df
        sampled = False

    X_transformed = prepare_model_inputs(
        sample_df,
        features,
        scaler,
        feature_transform=feature_transform,
    )
    fraud_idx = resolve_fraud_class_index(model, positive_label=positive_label)
    active_explainer = explainer if explainer is not None else create_tree_explainer(model)

    raw_shap = active_explainer.shap_values(X_transformed)
    shap_matrix, base_value = _extract_fraud_shap_and_base(
        raw_shap,
        getattr(active_explainer, "expected_value", None),
        fraud_idx,
        n_samples=len(X_transformed),
        n_features=len(features),
    )

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    mean_signed = np.mean(shap_matrix, axis=0)

    importance_df = pd.DataFrame(
        {
            "Feature": list(features),
            "Mean |SHAP|": np.round(mean_abs, 6),
            "Mean Signed SHAP": np.round(mean_signed, 6),
            "Average Direction": [
                "Towards Fraud" if val > 0 else "Towards Normal" if val < 0 else "Neutral"
                for val in mean_signed
            ],
        }
    ).sort_values("Mean |SHAP|", ascending=False, ignore_index=True)

    return {
        "fraud_class_index": fraud_idx,
        "base_value": base_value,
        "total_rows": total_rows,
        "evaluated_rows": len(X_transformed),
        "sampled": sampled,
        "features": list(features),
        "importance_df": importance_df,
        "shap_matrix": shap_matrix,
        "transformed_inputs": X_transformed,
        "sample_index": sample_df.index,
    }


def _build_local_summary_text(
    top_positive: pd.DataFrame,
    top_negative: pd.DataFrame,
    base_value: float,
    shap_sum: float,
) -> str:
    """Create a truthful plain-language explanation from local SHAP contributions."""
    parts: list[str] = []
    if not top_positive.empty:
        pos_desc = ", ".join(
            f"{_describe_feature_truthfully(row['Feature'])} ({row['SHAP Value']:+.4f})"
            for _, row in top_positive.head(3).iterrows()
        )
        parts.append(f"Strongest contributors pushing towards Fraud: {pos_desc}.")
    else:
        parts.append("No features pushed the model output towards Fraud.")

    if not top_negative.empty:
        neg_desc = ", ".join(
            f"{_describe_feature_truthfully(row['Feature'])} ({row['SHAP Value']:+.4f})"
            for _, row in top_negative.head(3).iterrows()
        )
        parts.append(f"Strongest contributors pushing towards Normal: {neg_desc}.")
    else:
        parts.append("No features pushed the model output towards Normal.")

    if 0.0 <= base_value <= 1.0 and 0.0 <= shap_sum <= 1.0:
        parts.append(
            f"Starting from the Fraud-class base value ({base_value:.4f}), combined feature "
            f"contributions shift the model output to {shap_sum:.4f} ({shap_sum * 100:.2f}%)."
        )
    else:
        parts.append(
            f"Starting from the Fraud-class base value ({base_value:.4f}), combined feature "
            f"contributions shift the model log-odds margin to {shap_sum:.4f}."
        )
    return " ".join(parts)


def explain_transaction_shap(
    raw_row_df: pd.DataFrame,
    model: Any,
    scaler: Any,
    features: Sequence[str],
    *,
    positive_label: int = 1,
    explainer: Any | None = None,
    precomputed_shap_vector: np.ndarray | None = None,
    precomputed_transformed_row: pd.Series | None = None,
    base_value: float | None = None,
    feature_transform: Any | None = None,
) -> dict[str, Any]:
    """Compute or format local SHAP explanations for a single transaction row."""
    if not isinstance(raw_row_df, pd.DataFrame):
        raise TypeError(f"Expected a 1-row pandas DataFrame, got {type(raw_row_df).__name__}.")
    if len(raw_row_df) != 1:
        raise ValueError(f"Expected exactly 1 transaction row, got {len(raw_row_df)}.")

    feature_list = list(features)
    fraud_idx = resolve_fraud_class_index(model, positive_label=positive_label)

    if precomputed_shap_vector is not None and precomputed_transformed_row is not None:
        shap_vec = np.asarray(precomputed_shap_vector, dtype="float64")
        if shap_vec.shape != (len(feature_list),):
            raise ValueError(
                f"Precomputed SHAP vector shape {shap_vec.shape} does not match {len(feature_list)} features."
            )
        X_row = precomputed_transformed_row
        resolved_base = float(base_value) if base_value is not None else 0.5
    else:
        X_transformed = prepare_model_inputs(
            raw_row_df,
            feature_list,
            scaler,
            feature_transform=feature_transform,
        )
        active_explainer = explainer if explainer is not None else create_tree_explainer(model)
        raw_shap = active_explainer.shap_values(X_transformed)
        shap_arr, resolved_base = _extract_fraud_shap_and_base(
            raw_shap,
            getattr(active_explainer, "expected_value", None),
            fraud_idx,
            n_samples=1,
            n_features=len(feature_list),
        )
        shap_vec = shap_arr[0]
        X_row = X_transformed.iloc[0]

    raw_series = raw_row_df.iloc[0]
    contributions_df = pd.DataFrame(
        {
            "Feature": feature_list,
            "Raw Value": [
                float(pd.to_numeric(raw_series[col], errors="coerce"))
                if col in raw_series.index
                else float(X_row[col])
                for col in feature_list
            ],
            "Model Input (Scaled)": [float(X_row[col]) for col in feature_list],
            "SHAP Value": np.round(shap_vec, 6),
            "Abs SHAP": np.round(np.abs(shap_vec), 6),
            "Direction": [
                "Towards Fraud" if val > 0 else "Towards Normal" if val < 0 else "Neutral"
                for val in shap_vec
            ],
        }
    ).sort_values("Abs SHAP", ascending=False, ignore_index=True)

    top_positive = contributions_df[contributions_df["SHAP Value"] > 0].sort_values(
        "SHAP Value", ascending=False, ignore_index=True
    )
    top_negative = contributions_df[contributions_df["SHAP Value"] < 0].sort_values(
        "SHAP Value", ascending=True, ignore_index=True
    )

    net_shap = float(np.sum(shap_vec))
    shap_sum = float(resolved_base + net_shap)
    summary_text = _build_local_summary_text(
        top_positive=top_positive,
        top_negative=top_negative,
        base_value=resolved_base,
        shap_sum=shap_sum,
    )

    return {
        "fraud_class_index": fraud_idx,
        "base_value": round(resolved_base, 6),
        "net_shap_shift": round(net_shap, 6),
        "shap_output_sum": round(shap_sum, 6),
        "contributions_df": contributions_df,
        "top_positive": top_positive,
        "top_negative": top_negative,
        "summary_text": summary_text,
    }
