"""Runtime Data Drift & Out-of-Distribution (OOD) monitoring for FraudGuard.

Compares compatible incoming transaction batches against the verified
training-only reference quantile profile stored in ``models/model_manifest.json``.

This module is strictly observational and non-blocking:
- It never modifies incoming DataFrames, model probabilities, Risk Scores,
  the 0.30 classification threshold, or SHAP explanations.
- Operational PSI/OOD thresholds indicate distribution shift only; they do not
  label transactions as fraud and are not guarantees of model performance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


MONITORED_DRIFT_FEATURES: tuple[str, ...] = ("Time", "Amount", "V1", "V3", "V28", "V25")

REQUIRED_QUANTILE_KEYS: tuple[str, ...] = (
    "min",
    "q01",
    "q05",
    "q25",
    "q50",
    "q75",
    "q95",
    "q99",
    "max",
)

# Interior quantile cutpoints define 8 training intervals with exact cumulative probability mass.
_INTERIOR_QUANTILES: tuple[str, ...] = ("q01", "q05", "q25", "q50", "q75", "q95", "q99")
_INTERIOR_BIN_PROBS: tuple[float, ...] = (0.01, 0.04, 0.20, 0.25, 0.25, 0.20, 0.04, 0.01)

PSI_LOW_MAX = 0.10
PSI_MODERATE_MAX = 0.25
PSI_SMOOTHING_EPS = 1e-4
SMALL_BATCH_THRESHOLD = 30


def _is_valid_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and np.isfinite(float(value))
    )


def load_reference_profile_from_manifest(
    manifest_path: str | Path,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Safely load a manifest JSON dictionary for runtime reference lookup."""
    path = Path(manifest_path)
    if not path.is_file():
        return None, [f"Model manifest not found for drift reference: {path}"]
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, [f"Failed to parse model manifest '{path}': {exc}"]
    if not isinstance(parsed, dict):
        return None, [f"Model manifest '{path}' is not a valid JSON object."]
    return parsed, []


def validate_training_reference_profile(
    manifest: Mapping[str, Any] | None,
    monitored_features: Sequence[str] = MONITORED_DRIFT_FEATURES,
) -> dict[str, Any]:
    """Validate training-only feature quantile profiles inside a manifest dictionary.

    Never substitutes validation or test statistics when training profiles are
    missing, unverified, or malformed.
    """
    warnings_list: list[str] = []
    valid_profiles: dict[str, dict[str, float]] = {}
    invalid_features: list[str] = []

    if not isinstance(manifest, Mapping):
        return {
            "available": False,
            "status": "unavailable",
            "valid_profiles": {},
            "invalid_features": list(monitored_features),
            "warnings": ["Manifest object unavailable; training-reference drift profile missing."],
        }

    ref = manifest.get("training_reference_profile")
    if not isinstance(ref, Mapping):
        return {
            "available": False,
            "status": "unavailable",
            "valid_profiles": {},
            "invalid_features": list(monitored_features),
            "warnings": ["Manifest lacks 'training_reference_profile'; drift baseline unavailable."],
        }

    ref_status = str(ref.get("status", "unknown"))
    if ref_status != "verified_training_only":
        warnings_list.append(
            f"Training reference status is '{ref_status}' (expected 'verified_training_only'); "
            "refusing unverified baseline."
        )
        return {
            "available": False,
            "status": ref_status,
            "valid_profiles": {},
            "invalid_features": list(monitored_features),
            "warnings": warnings_list,
        }

    quantiles_map = ref.get("feature_quantiles")
    if not isinstance(quantiles_map, Mapping):
        return {
            "available": False,
            "status": "malformed",
            "valid_profiles": {},
            "invalid_features": list(monitored_features),
            "warnings": ["Manifest 'training_reference_profile.feature_quantiles' is missing or malformed."],
        }

    for feat in monitored_features:
        raw_entry = quantiles_map.get(feat)
        if not isinstance(raw_entry, Mapping):
            invalid_features.append(feat)
            warnings_list.append(f"Missing reference quantile profile for '{feat}'.")
            continue

        missing_or_bad = [
            k for k in REQUIRED_QUANTILE_KEYS if not _is_valid_number(raw_entry.get(k))
        ]
        if missing_or_bad:
            invalid_features.append(feat)
            warnings_list.append(
                f"Malformed reference quantile values for '{feat}' ({', '.join(missing_or_bad)})."
            )
            continue

        ordered_vals = [float(raw_entry[k]) for k in REQUIRED_QUANTILE_KEYS]
        if any(ordered_vals[i] > ordered_vals[i + 1] for i in range(len(ordered_vals) - 1)):
            invalid_features.append(feat)
            warnings_list.append(
                f"Non-monotonic reference quantiles detected for '{feat}'; ignoring corrupted profile."
            )
            continue

        parsed_entry = {k: float(raw_entry[k]) for k in REQUIRED_QUANTILE_KEYS}
        if _is_valid_number(raw_entry.get("mean")):
            parsed_entry["mean"] = float(raw_entry["mean"])
        if _is_valid_number(raw_entry.get("std")):
            parsed_entry["std"] = float(raw_entry["std"])
        valid_profiles[feat] = parsed_entry

    return {
        "available": len(valid_profiles) > 0,
        "status": ref_status,
        "valid_profiles": valid_profiles,
        "invalid_features": invalid_features,
        "warnings": warnings_list,
    }


def _build_quantile_bins_and_expected_probs(
    ref_profile: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Construct monotonic quantile bin edges and exact expected probabilities.

    Merges adjacent probability masses cleanly when quantile boundaries tie, and
    aligns leading mass into ``[min, next)`` when ``q01 == min`` because ``np.histogram``
    uses half-open intervals and zero training samples fall strictly below ``min``.
    """
    interior = [float(ref_profile[k]) for k in _INTERIOR_QUANTILES]
    merged_edges: list[float] = [-np.inf]
    merged_probs: list[float] = [_INTERIOR_BIN_PROBS[0]]

    for edge, bin_prob in zip(interior, _INTERIOR_BIN_PROBS[1:]):
        if len(merged_edges) == 1 or edge > merged_edges[-1]:
            merged_edges.append(edge)
            merged_probs.append(bin_prob)
        else:
            # Collapse zero-width interval cleanly into preceding probability mass
            merged_probs[-1] += bin_prob

    merged_edges.append(np.inf)
    if len(merged_probs) >= 2 and merged_edges[1] <= float(ref_profile["min"]):
        merged_probs[1] += merged_probs[0]
        merged_probs[0] = 0.0

    return np.asarray(merged_edges, dtype=float), np.asarray(merged_probs, dtype=float)


def compute_quantile_psi(
    incoming_values: np.ndarray,
    ref_profile: Mapping[str, float],
    *,
    smoothing_eps: float = PSI_SMOOTHING_EPS,
) -> float:
    """Compute Population Stability Index (PSI) against stored training quantile bins.

    Handles constant reference profiles (``min == max``), duplicate quantile edges,
    and empty bins safely via Laplace-style probability smoothing (``smoothing_eps``).
    """
    if len(incoming_values) == 0:
        return 0.0

    if float(ref_profile["min"]) == float(ref_profile["max"]):
        const_val = float(ref_profile["min"])
        match_rate = float(np.mean(incoming_values == const_val))
        expected_raw = np.asarray([1.0, 0.0], dtype=float)
        actual_raw = np.asarray([match_rate, 1.0 - match_rate], dtype=float)
    else:
        edges, expected_raw = _build_quantile_bins_and_expected_probs(ref_profile)
        actual_counts, _ = np.histogram(incoming_values, bins=edges)
        actual_raw = actual_counts.astype(float) / float(len(incoming_values))

    expected_smooth = (expected_raw + smoothing_eps) / float(np.sum(expected_raw + smoothing_eps))
    actual_smooth = (actual_raw + smoothing_eps) / float(np.sum(actual_raw + smoothing_eps))

    psi = np.sum((actual_smooth - expected_smooth) * np.log(actual_smooth / expected_smooth))
    return round(float(max(0.0, psi)), 6)


def classify_psi_severity(psi_value: float) -> str:
    """Classify a numeric PSI score into operational monitoring severity labels."""
    if psi_value >= PSI_MODERATE_MAX:
        return "Significant"
    if psi_value >= PSI_LOW_MAX:
        return "Moderate"
    return "Low"


def _build_unavailable_report(
    batch_rows: int,
    monitored_features: Sequence[str],
    warnings_list: list[str],
    *,
    reason: str,
) -> dict[str, Any]:
    return {
        "overall_status": "Unavailable",
        "severity_level": "unavailable",
        "status_summary": reason,
        "batch_rows": batch_rows,
        "small_batch_caveat": 0 < batch_rows < SMALL_BATCH_THRESHOLD,
        "monitored_feature_count": len(monitored_features),
        "evaluated_feature_count": 0,
        "shifted_feature_count": 0,
        "moderate_feature_count": 0,
        "significant_feature_count": 0,
        "ood_transaction_count": 0,
        "ood_transaction_pct": 0.0,
        "extreme_tail_transaction_count": 0,
        "extreme_tail_transaction_pct": 0.0,
        "feature_diagnostics": [],
        "time_extrapolation": {
            "evaluated": False,
            "extrapolation_detected": False,
            "incoming_min": None,
            "incoming_max": None,
            "ref_min": None,
            "ref_max": None,
            "below_ref_min_count": 0,
            "above_ref_max_count": 0,
            "outside_ref_range_count": 0,
            "outside_ref_range_pct": 0.0,
            "above_ref_q99_count": 0,
            "above_ref_q99_pct": 0.0,
            "note": "Time extrapolation check skipped because batch is empty or Time profile is unavailable.",
        },
        "missing_reference_warnings": warnings_list,
        "recommendations": [
            "Ensure dataset is non-empty and verify 'models/model_manifest.json' contains training quantiles."
        ],
    }


def analyze_runtime_drift(
    df: pd.DataFrame,
    manifest: Mapping[str, Any] | None = None,
    *,
    manifest_path: str | Path | None = None,
    monitored_features: Sequence[str] = MONITORED_DRIFT_FEATURES,
) -> dict[str, Any]:
    """Compare incoming DataFrame feature distributions against training-reference quantiles.

    Never mutates ``df`` and never blocks or modifies ML model scoring.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    batch_rows = int(len(df))
    load_warnings: list[str] = []
    resolved_manifest = manifest
    if resolved_manifest is None and manifest_path is not None:
        resolved_manifest, load_warnings = load_reference_profile_from_manifest(manifest_path)

    ref_validation = validate_training_reference_profile(
        resolved_manifest, monitored_features=monitored_features
    )
    missing_warnings = [*load_warnings, *ref_validation["warnings"]]

    if batch_rows == 0:
        return _build_unavailable_report(
            0,
            monitored_features,
            missing_warnings,
            reason="Uploaded dataset contains 0 rows; runtime drift monitoring skipped.",
        )

    valid_profiles: dict[str, dict[str, float]] = ref_validation["valid_profiles"]
    if not valid_profiles:
        return _build_unavailable_report(
            batch_rows,
            monitored_features,
            missing_warnings,
            reason="Verified training reference quantiles unavailable; runtime drift monitoring skipped.",
        )

    ood_row_mask = np.zeros(batch_rows, dtype=bool)
    extreme_tail_row_mask = np.zeros(batch_rows, dtype=bool)
    feature_diagnostics: list[dict[str, Any]] = []

    moderate_count = 0
    significant_count = 0

    for feat in monitored_features:
        if feat not in valid_profiles:
            continue
        if feat not in df.columns:
            missing_warnings.append(f"Monitored feature '{feat}' absent from incoming DataFrame.")
            continue

        ref_p = valid_profiles[feat]
        coerced = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=float)
        finite_mask = np.isfinite(coerced)
        non_finite_count = int((~finite_mask).sum())
        finite_vals = coerced[finite_mask]

        psi_val = compute_quantile_psi(finite_vals, ref_p)
        psi_sev = classify_psi_severity(psi_val)
        if psi_sev == "Significant":
            significant_count += 1
        elif psi_sev == "Moderate":
            moderate_count += 1

        below_mask = finite_mask & (coerced < ref_p["min"])
        above_mask = finite_mask & (coerced > ref_p["max"])
        outside_mask = below_mask | above_mask
        tail_mask = finite_mask & ((coerced < ref_p["q01"]) | (coerced > ref_p["q99"]))

        ood_row_mask |= outside_mask | (~finite_mask)
        extreme_tail_row_mask |= tail_mask

        below_cnt = int(below_mask.sum())
        above_cnt = int(above_mask.sum())
        outside_cnt = int(outside_mask.sum())
        tail_cnt = int(tail_mask.sum())

        feature_diagnostics.append(
            {
                "Feature": feat,
                "PSI": psi_val,
                "Severity": psi_sev,
                "Incoming Mean": round(float(np.mean(finite_vals)), 4) if len(finite_vals) > 0 else None,
                "Ref Mean": round(float(ref_p["mean"]), 4) if "mean" in ref_p else round(float(ref_p["q50"]), 4),
                "Incoming Min": round(float(np.min(finite_vals)), 4) if len(finite_vals) > 0 else None,
                "Incoming Max": round(float(np.max(finite_vals)), 4) if len(finite_vals) > 0 else None,
                "Ref Min": round(float(ref_p["min"]), 4),
                "Ref Max": round(float(ref_p["max"]), 4),
                "Below Ref Min": below_cnt,
                "Above Ref Max": above_cnt,
                "Out of Ref Range": outside_cnt,
                "Out of Ref Range (%)": round((outside_cnt / batch_rows) * 100.0, 2),
                "Outside Q01–Q99": tail_cnt,
                "Outside Q01–Q99 (%)": round((tail_cnt / batch_rows) * 100.0, 2),
                "Non-Finite": non_finite_count,
            }
        )

    evaluated_count = len(feature_diagnostics)
    if evaluated_count == 0:
        return _build_unavailable_report(
            batch_rows,
            monitored_features,
            missing_warnings,
            reason="None of the monitored features could be evaluated against reference quantiles.",
        )

    # Time/step extrapolation inspection (relative numeric index, never assuming calendar timestamps)
    time_feat_name = next((c for c in ("Time", "step") if c in valid_profiles), None)
    time_diag = next((row for row in feature_diagnostics if row["Feature"] == time_feat_name), None) if time_feat_name else None
    if time_diag is not None and time_feat_name is not None:
        ref_t = valid_profiles[time_feat_name]
        t_arr = pd.to_numeric(df[time_feat_name], errors="coerce").to_numpy(dtype=float)
        t_finite = np.isfinite(t_arr)
        above_q99_cnt = int((t_finite & (t_arr > ref_t["q99"])).sum())
        extrapolated = time_diag["Out of Ref Range"] > 0
        time_extrapolation = {
            "evaluated": True,
            "feature_name": time_feat_name,
            "extrapolation_detected": extrapolated,
            "incoming_min": time_diag["Incoming Min"],
            "incoming_max": time_diag["Incoming Max"],
            "ref_min": round(float(ref_t["min"]), 4),
            "ref_max": round(float(ref_t["max"]), 4),
            "below_ref_min_count": time_diag["Below Ref Min"],
            "above_ref_max_count": time_diag["Above Ref Max"],
            "outside_ref_range_count": time_diag["Out of Ref Range"],
            "outside_ref_range_pct": time_diag["Out of Ref Range (%)"],
            "above_ref_q99_count": above_q99_cnt,
            "above_ref_q99_pct": round((above_q99_cnt / batch_rows) * 100.0, 2),
            "note": (
                f"{time_diag['Out of Ref Range']:,} transactions ({time_diag['Out of Ref Range (%)']:.2f}%) "
                f"have relative {time_feat_name} values outside the training reference bounds [{ref_t['min']:.0f}, {ref_t['max']:.0f}]."
                if extrapolated
                else f"All evaluated {time_feat_name} values fall within training reference bounds [{ref_t['min']:.0f}, {ref_t['max']:.0f}]."
            ),
        }
    else:
        time_extrapolation = {
            "evaluated": False,
            "extrapolation_detected": False,
            "incoming_min": None,
            "incoming_max": None,
            "ref_min": None,
            "ref_max": None,
            "below_ref_min_count": 0,
            "above_ref_max_count": 0,
            "outside_ref_range_count": 0,
            "outside_ref_range_pct": 0.0,
            "above_ref_q99_count": 0,
            "above_ref_q99_pct": 0.0,
            "note": "Time extrapolation check unavailable for this batch.",
        }

    ood_tx_count = int(ood_row_mask.sum())
    ood_tx_pct = round((ood_tx_count / batch_rows) * 100.0, 2)
    tail_tx_count = int(extreme_tail_row_mask.sum())
    tail_tx_pct = round((tail_tx_count / batch_rows) * 100.0, 2)
    shifted_count = moderate_count + significant_count
    small_batch = batch_rows < SMALL_BATCH_THRESHOLD

    if significant_count > 0 or ood_tx_pct >= 5.0 or (time_extrapolation["outside_ref_range_pct"] >= 5.0):
        overall_status = "Significant Drift"
        severity_level = "significant"
    elif moderate_count > 0 or ood_tx_count > 0:
        overall_status = "Moderate Shift"
        severity_level = "moderate"
    else:
        overall_status = "Healthy (Low Shift)"
        severity_level = "healthy"

    recommendations: list[str] = []
    if small_batch:
        recommendations.append(
            f"Small batch notice ({batch_rows} rows < {SMALL_BATCH_THRESHOLD}): quantile PSI estimates can "
            "fluctuate substantially on small batches; interpret severity alongside OOD counts."
        )
    if significant_count > 0:
        sig_names = ", ".join(r["Feature"] for r in feature_diagnostics if r["Severity"] == "Significant")
        recommendations.append(
            f"Significant distribution shift detected in {sig_names} (PSI >= 0.25). Review fraud predictions "
            "carefully and verify incoming feature scaling/units match training data."
        )
    elif moderate_count > 0:
        mod_names = ", ".join(r["Feature"] for r in feature_diagnostics if r["Severity"] == "Moderate")
        recommendations.append(
            f"Moderate distribution shift observed in {mod_names} (0.10 <= PSI < 0.25). Monitor precision "
            "on flagged alerts; predictions remain non-blocking."
        )
    if time_extrapolation["extrapolation_detected"]:
        recommendations.append(
            "Relative Time extrapolation detected beyond training bounds. Prior audits showed precision sensitivity "
            "under temporal extrapolation; treat flagged probabilities conservatively without assuming confirmed fraud."
        )
    if ood_tx_count > 0 and significant_count == 0 and not time_extrapolation["extrapolation_detected"]:
        recommendations.append(
            f"{ood_tx_count:,} transactions fall outside training min/max or contain non-finite entries. Statistical "
            "outliers are not confirmed fraud and should be reviewed in context."
        )
    if not recommendations:
        recommendations.append(
            "Monitored features lie within expected training PSI (< 0.10) and min/max bounds. Operational "
            "warning checks remain informational only and do not guarantee prediction accuracy."
        )

    status_summary = (
        f"{overall_status} — {shifted_count} of {evaluated_count} monitored features shifted "
        f"({significant_count} significant, {moderate_count} moderate); "
        f"{ood_tx_count:,} transactions ({ood_tx_pct:.2f}%) outside training bounds or non-finite."
    )

    return {
        "overall_status": overall_status,
        "severity_level": severity_level,
        "status_summary": status_summary,
        "batch_rows": batch_rows,
        "small_batch_caveat": small_batch,
        "monitored_feature_count": len(monitored_features),
        "evaluated_feature_count": evaluated_count,
        "shifted_feature_count": shifted_count,
        "moderate_feature_count": moderate_count,
        "significant_feature_count": significant_count,
        "ood_transaction_count": ood_tx_count,
        "ood_transaction_pct": ood_tx_pct,
        "extreme_tail_transaction_count": tail_tx_count,
        "extreme_tail_transaction_pct": tail_tx_pct,
        "feature_diagnostics": feature_diagnostics,
        "time_extrapolation": time_extrapolation,
        "missing_reference_warnings": missing_warnings,
        "recommendations": recommendations,
    }
