"""Transparent transaction risk scoring and explainability for FraudGuard.

Scoring Methodology
-------------------
For each transaction row, the module separates:
  1. Model Fraud Probability percentage: p = clip(prob * 100, 0, 100)
  2. Classification Threshold: controlled externally by the UI/decision layer
  3. Advanced Transaction Risk Score (0-100):
         Risk Score = round(clip(p + (100 - p) * (0.25 * I), 0, 100), 2)
     where I in [0, 1] is the normalized weighted indicator score computed ONLY
     from indicators that are genuinely supported and finite for THAT transaction:
         I = sum(weight_k * score_k) / sum(weight_k)   for available indicators k
     (or I = 0.0 when no indicators are available for the transaction).

Indicator Weights (for available indicators):
  - Amount   : 40.0
  - PCA      : 40.0
  - Temporal : 20.0

Risk Categories (derived from rounded Risk Score):
  - Low      : 0.00 - 29.99
  - Medium   : 30.00 - 64.99
  - High     : 65.00 - 84.99
  - Critical : 85.00 - 100.00

Documented Heuristics & Limitations
-----------------------------------
1. Missing or invalid values are evaluated per transaction and excluded from that
   transaction's indicator denominator rather than treated as zero-risk signals.
2. PCA anomaly scoring activates ONLY when the canonical 28-feature PCA schema
   (V1 through V28) is established; arbitrary V-prefixed columns are ignored.
3. Amount anomaly scoring prefers the trained StandardScaler baseline when
   supplied, falling back to robust batch statistics (median + IQR/std) only
   when >= 5 valid numeric Amount values exist with positive dispersion. No
   currency unit is assumed.
4. Temporal spacing scoring activates ONLY when numeric Time is present across
   >= 3 valid transactions with positive variation, measuring relative sequence
   clustering (nearest-neighbor delta Time vs. batch median) without assuming
   wall-clock timestamps, time zones, or specific time units.
5. Contextual indicators adjust severity triage only; they do not retrain,
   override, or replace the Random Forest probability output.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

INDICATOR_WEIGHTS: dict[str, float] = {
    "amount": 40.0,
    "pca": 40.0,
    "temporal": 20.0,
}

SUPPORTED_PCA_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))


def classify_risk_category(risk_score: float) -> str:
    """Map a 0-100 Risk Score into Low, Medium, High, or Critical."""
    if not isinstance(risk_score, (int, float, np.number)) or not math.isfinite(float(risk_score)):
        return "Low"
    score = round(min(100.0, max(0.0, float(risk_score))), 2)
    if score >= 85.0:
        return "Critical"
    if score >= 65.0:
        return "High"
    if score >= 30.0:
        return "Medium"
    return "Low"


def _establish_pca_columns(
    df: pd.DataFrame, expected_features: Sequence[str] | None
) -> tuple[str, ...]:
    """Return canonical V1-V28 columns only when the full supported PCA schema exists."""
    df_cols = set(df.columns)
    if not all(col in df_cols for col in SUPPORTED_PCA_COLUMNS):
        return ()
    if expected_features is not None:
        expected_set = set(expected_features)
        if not all(col in expected_set for col in SUPPORTED_PCA_COLUMNS):
            return ()
    return SUPPORTED_PCA_COLUMNS


def _establish_time_column(
    df: pd.DataFrame, expected_features: Sequence[str] | None
) -> str | None:
    """Return 'Time' (Credit Card) or 'step' (PaySim) only when supported by the schema."""
    expected_set = set(expected_features) if expected_features is not None else None
    if "Time" in df.columns and (expected_set is None or "Time" in expected_set):
        return "Time"
    if "step" in df.columns and expected_set is not None and "step" in expected_set:
        return "step"
    return None


def _establish_amount_column(
    df: pd.DataFrame, expected_features: Sequence[str] | None
) -> str | None:
    """Return 'Amount' (Credit Card default) or 'amount' (when schema explicitly uses 'amount')."""
    if "Amount" in df.columns:
        return "Amount"
    expected_set = set(expected_features) if expected_features is not None else None
    if "amount" in df.columns and expected_set is not None and "amount" in expected_set:
        return "amount"
    return None


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    """Coerce a Series to float64 and convert inf/-inf to NaN without mutating source."""
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    return numeric.replace([np.inf, -np.inf], np.nan)


def _prepare_amount_baseline(
    amount_series: pd.Series | None,
    amount_baseline: tuple[float, float] | None,
) -> tuple[float, float, str] | None:
    """Resolve Amount baseline preferring StandardScaler, falling back to batch stats."""
    if amount_baseline is not None and len(amount_baseline) == 2:
        mean_val, scale_val = amount_baseline
        if (
            mean_val is not None
            and scale_val is not None
            and math.isfinite(float(mean_val))
            and math.isfinite(float(scale_val))
            and float(scale_val) > 0.0
        ):
            return float(mean_val), float(scale_val), "StandardScaler"

    if amount_series is None:
        return None

    valid = amount_series.dropna()
    if len(valid) < 5:
        return None

    median_val = float(valid.median())
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr_scale = (q3 - q1) / 1.349
    if math.isfinite(iqr_scale) and iqr_scale > 0.0:
        return median_val, iqr_scale, "batch_iqr_fallback"

    std_val = float(valid.std(ddof=1))
    if math.isfinite(std_val) and std_val > 0.0:
        return float(valid.mean()), std_val, "batch_std_fallback"

    return None


def _prepare_temporal_spacing(
    time_series: pd.Series | None,
) -> tuple[pd.Series | None, float | None]:
    """Compute nearest-neighbor relative Time delta per valid row and positive median delta."""
    if time_series is None:
        return None, None

    valid = time_series.dropna()
    if len(valid) < 3:
        return None, None

    if float(valid.max() - valid.min()) <= 0.0:
        return None, None

    sorted_vals = valid.sort_values(kind="mergesort")
    diffs_prev = sorted_vals.diff()
    diffs_next = sorted_vals.shift(-1) - sorted_vals
    nearest_delta = pd.concat([diffs_prev, diffs_next], axis=1).min(axis=1, skipna=True)

    positive_deltas = diffs_prev[diffs_prev > 0.0].dropna()
    if positive_deltas.empty:
        # All valid timestamps are identical or step size is degenerate; already guarded above,
        # but guard explicitly in case of precision underflow.
        return None, None

    median_delta = float(positive_deltas.median())
    if not math.isfinite(median_delta) or median_delta <= 0.0:
        return None, None

    aligned_deltas = pd.Series(np.nan, index=time_series.index, dtype="float64")
    aligned_deltas.loc[nearest_delta.index] = nearest_delta
    return aligned_deltas, median_delta


def _normalize_probabilities(probabilities: Sequence[float] | np.ndarray | pd.Series) -> tuple[np.ndarray, list[bool]]:
    """Convert probabilities to clipped [0, 1] floats and track non-finite entries."""
    arr = np.asarray(probabilities, dtype="float64")
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D probabilities array, got shape {arr.shape}.")

    non_finite_flags: list[bool] = []
    cleaned = np.empty(len(arr), dtype="float64")
    for idx, val in enumerate(arr):
        if math.isfinite(float(val)):
            cleaned[idx] = min(1.0, max(0.0, float(val)))
            non_finite_flags.append(False)
        else:
            cleaned[idx] = 0.0
            non_finite_flags.append(True)
    return cleaned, non_finite_flags


def _score_amount_row(
    amount_val: float,
    baseline: tuple[float, float, str] | None,
) -> tuple[float | None, str | None]:
    """Return normalized [0, 1] Amount anomaly score and optional explanation for one row."""
    if not math.isfinite(amount_val) or baseline is None:
        return None, None

    center, scale, source = baseline
    if amount_val < 0.0:
        return 0.5, f"Negative Amount value observed ({amount_val:.2f}; no currency assumed)"

    z_up = max(0.0, (amount_val - center) / scale)
    norm_score = min(1.0, z_up / 4.0)
    if z_up >= 2.0:
        return norm_score, (
            f"Elevated Amount ({amount_val:,.2f}, +{z_up:.2f}σ vs. {source} baseline)"
        )
    return norm_score, None


def _score_pca_row(
    pca_values: pd.Series,
    pca_weights: Mapping[str, float] | None,
) -> tuple[float | None, str | None]:
    """Return normalized [0, 1] PCA deviation score and top component note for one row."""
    valid = pca_values.dropna()
    if valid.empty:
        return None, None

    abs_vals = valid.abs()
    if pca_weights:
        weights = pd.Series(
            [max(0.0, float(pca_weights.get(col, 0.0))) for col in valid.index],
            index=valid.index,
            dtype="float64",
        )
        weight_sum = float(weights.sum())
        if weight_sum > 0.0:
            rms = math.sqrt(float(((valid ** 2) * (weights / weight_sum)).sum()))
        else:
            rms = math.sqrt(float((valid ** 2).mean()))
    else:
        rms = math.sqrt(float((valid ** 2).mean()))

    extreme = abs_vals[abs_vals > 3.0]
    extreme_count = int(len(extreme))
    norm_score = min(
        1.0,
        0.6 * min(1.0, rms / 4.0) + 0.4 * min(1.0, extreme_count / 6.0),
    )

    if extreme_count > 0:
        top_cols = extreme.sort_values(ascending=False).head(3).index.tolist()
        formatted = ", ".join(f"{c} ({float(valid[c]):+.2f})" for c in top_cols)
        return norm_score, f"Notable PCA component deviations: {formatted}"
    return norm_score, None


def _score_temporal_row(
    delta_val: float,
    median_delta: float | None,
) -> tuple[float | None, str | None]:
    """Return normalized [0, 1] relative Time clustering score for one row."""
    if not math.isfinite(delta_val) or median_delta is None or median_delta <= 0.0:
        return None, None

    cutoff = 0.25 * median_delta
    if delta_val >= cutoff:
        return 0.0, None

    norm_score = min(1.0, max(0.0, 1.0 - (delta_val / cutoff)))
    if norm_score >= 0.5:
        return norm_score, (
            f"Closely spaced Time record (Δ={delta_val:.2f} vs. batch median Δ={median_delta:.2f}; "
            "relative sequence only)"
        )
    return norm_score, None


def score_transactions(
    df: pd.DataFrame,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
    *,
    expected_features: Sequence[str] | None = None,
    feature_importances: Mapping[str, float] | None = None,
    amount_baseline: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Compute transparent 0-100 Risk Scores, 4-tier Risk Categories, and explanations.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction DataFrame. Never mutated in place.
    probabilities : 1D sequence of floats
        Model fraud probabilities in [0, 1] aligned by position with `df`.
    expected_features : Sequence[str] | None
        Optional model feature schema used to confirm canonical PCA and Time columns.
    feature_importances : Mapping[str, float] | None
        Optional model feature importances used to weight canonical PCA deviations.
    amount_baseline : tuple[float, float] | None
        Optional trained StandardScaler (mean, scale) for Amount.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed identically to `df` containing:
        - `Risk Score (0-100)`
        - `Risk Category` (`Low`, `Medium`, `High`, `Critical`)
        - `Indicator Score` (0.0-1.0)
        - `Active Indicators`
        - `Unavailable Indicators`
        - `Amount Baseline Source`
        - `Risk Factors`
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    probs_clean, non_finite_probs = _normalize_probabilities(probabilities)
    if len(probs_clean) != len(df):
        raise ValueError(
            f"Length mismatch: df has {len(df)} rows but probabilities has {len(probs_clean)} items."
        )

    output_columns = [
        "Risk Score (0-100)",
        "Risk Category",
        "Indicator Score",
        "Active Indicators",
        "Unavailable Indicators",
        "Amount Baseline Source",
        "Risk Factors",
    ]
    if df.empty:
        return pd.DataFrame(columns=output_columns, index=df.index)

    pca_cols = _establish_pca_columns(df, expected_features)
    time_col_name = _establish_time_column(df, expected_features)
    amount_col_name = _establish_amount_column(df, expected_features)

    amount_series = _coerce_numeric_series(df[amount_col_name]) if amount_col_name is not None else None
    resolved_amount_baseline = _prepare_amount_baseline(amount_series, amount_baseline)
    amount_source_label = (
        resolved_amount_baseline[2] if resolved_amount_baseline is not None else "Unavailable"
    )

    pca_df = (
        pd.DataFrame(
            {col: _coerce_numeric_series(df[col]) for col in pca_cols},
            index=df.index,
        )
        if pca_cols
        else None
    )

    time_series = _coerce_numeric_series(df[time_col_name]) if time_col_name is not None else None
    temporal_deltas, median_delta = _prepare_temporal_spacing(time_series)

    rows: list[dict[str, Any]] = []
    for pos, row_idx in enumerate(df.index):
        p_pct = probs_clean[pos] * 100.0
        weighted_sum = 0.0
        available_weight = 0.0
        active_indicators: list[str] = []
        unavailable_indicators: list[str] = []
        factors: list[str] = []

        if non_finite_probs[pos]:
            factors.append("Non-finite model probability coerced to 0.00%")
        else:
            factors.append(f"Model fraud probability: {p_pct:.2f}%")

        # 1. Amount indicator (per-row availability)
        amt_val = float(amount_series.iloc[pos]) if amount_series is not None else math.nan
        amt_score, amt_note = _score_amount_row(amt_val, resolved_amount_baseline)
        if amt_score is not None:
            w = INDICATOR_WEIGHTS["amount"]
            weighted_sum += w * amt_score
            available_weight += w
            active_indicators.append("Amount")
            if amt_note:
                factors.append(amt_note)
        else:
            unavailable_indicators.append("Amount")

        # 2. PCA indicator (canonical V1-V28 schema + per-row availability)
        if pca_df is not None:
            pca_score, pca_note = _score_pca_row(pca_df.iloc[pos], feature_importances)
        else:
            pca_score, pca_note = None, None
        if pca_score is not None:
            w = INDICATOR_WEIGHTS["pca"]
            weighted_sum += w * pca_score
            available_weight += w
            active_indicators.append("PCA")
            if pca_note:
                factors.append(pca_note)
        else:
            unavailable_indicators.append("PCA")

        # 3. Temporal spacing indicator (per-row availability)
        delta_val = float(temporal_deltas.iloc[pos]) if temporal_deltas is not None else math.nan
        temp_score, temp_note = _score_temporal_row(delta_val, median_delta)
        if temp_score is not None:
            w = INDICATOR_WEIGHTS["temporal"]
            weighted_sum += w * temp_score
            available_weight += w
            active_indicators.append("Temporal")
            if temp_note:
                factors.append(temp_note)
        else:
            unavailable_indicators.append("Temporal")

        indicator_ratio = (weighted_sum / available_weight) if available_weight > 0.0 else 0.0
        risk_score = round(min(100.0, max(0.0, p_pct + (100.0 - p_pct) * (0.25 * indicator_ratio))), 2)
        risk_category = classify_risk_category(risk_score)

        if not active_indicators:
            factors.append("No contextual indicators available; score reflects model probability only")
        elif len(factors) == 1:
            factors.append("No contextual feature anomalies triggered across active indicators")

        rows.append(
            {
                "Risk Score (0-100)": risk_score,
                "Risk Category": risk_category,
                "Indicator Score": round(indicator_ratio, 4),
                "Active Indicators": ", ".join(active_indicators) if active_indicators else "None",
                "Unavailable Indicators": (
                    ", ".join(unavailable_indicators) if unavailable_indicators else "None"
                ),
                "Amount Baseline Source": amount_source_label,
                "Risk Factors": " | ".join(factors),
            }
        )

    return pd.DataFrame(rows, columns=output_columns, index=df.index)


def explain_transaction_risk(
    row: Mapping[str, Any] | pd.Series,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Return structured, threshold-separated risk explanation for a single transaction row."""
    prob_pct = float(row.get("Fraud Probability (%)", 0.0))
    risk_score = float(row.get("Risk Score (0-100)", prob_pct))
    risk_category = str(row.get("Risk Category", classify_risk_category(risk_score)))
    risk_level = str(row.get("Risk Level", "High" if prob_pct >= 75 else "Medium" if prob_pct >= 30 else "Low"))

    threshold_pct = round(float(threshold) * 100.0, 2) if threshold is not None else None
    margin_pct = round(prob_pct - threshold_pct, 2) if threshold_pct is not None else None

    raw_factors = str(row.get("Risk Factors", "")).strip()
    factor_list = [f.strip() for f in raw_factors.split("|") if f.strip()] if raw_factors else []

    return {
        "model_probability_pct": round(prob_pct, 2),
        "classification_threshold_pct": threshold_pct,
        "decision_margin_pct": margin_pct,
        "risk_score": round(risk_score, 2),
        "risk_category": risk_category,
        "risk_level": risk_level,
        "indicator_score": float(row.get("Indicator Score", 0.0)),
        "active_indicators": str(row.get("Active Indicators", "None")),
        "unavailable_indicators": str(row.get("Unavailable Indicators", "None")),
        "amount_baseline_source": str(row.get("Amount Baseline Source", "Unavailable")),
        "risk_factors": factor_list,
    }
