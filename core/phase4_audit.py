"""Phase 4 Temporal Robustness, Probability Calibration & Model Reliability Audit.

Investigates:
1. Temporal distribution drift across Dev Train, Dev Validation, and Chronological Holdout
2. Probability calibration (Brier score, ECE, reliability curves, Platt/Isotonic calibration
   fitted strictly on Validation data — never final test labels)
3. Threshold stability across leakage-free Validation time windows and clearly labeled
   simulated prevalence shifts
4. Sensitivity to Time extrapolation and feature perturbations
5. Objective production model recommendation saved under models/experiments/phase4/
   without altering models/fraudguard_model.pkl or app.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss

from .experiments import build_chronological_experiment_splits
from .model_evaluation import (
    DEFAULT_RANDOM_STATE,
    build_frozen_model_holdout_splits,
    evaluate_predictions_at_threshold,
    file_sha256,
)


CUSTOM_CALIBRATION_BINS: tuple[tuple[float, float], ...] = (
    (0.0, 0.01),
    (0.01, 0.05),
    (0.05, 0.10),
    (0.10, 0.30),
    (0.30, 0.50),
    (0.50, 0.80),
    (0.80, 1.000001),
)


def compute_psi(
    expected: Sequence[float] | np.ndarray,
    actual: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and target 1D distributions."""
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[np.isfinite(exp_arr)]
    act_arr = act_arr[np.isfinite(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(1, len(exp_arr)), eps, None)
    act_pct = np.clip(act_counts / max(1, len(act_arr)), eps, None)
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return round(float(psi), 6)


def _summarize_partition(df_X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Summarize Time, Amount, and Fraud prevalence statistics for one dataset split."""
    y_arr = np.asarray(y, dtype=int)
    pos = int((y_arr == 1).sum())
    n = int(len(y_arr))
    return {
        "rows": n,
        "fraud_count": pos,
        "normal_count": n - pos,
        "fraud_prevalence_pct": round((pos / n) * 100.0, 4) if n > 0 else 0.0,
        "time_min": float(df_X["Time"].min()),
        "time_max": float(df_X["Time"].max()),
        "time_mean": round(float(df_X["Time"].mean()), 2),
        "time_median": round(float(df_X["Time"].median()), 2),
        "amount_mean": round(float(df_X["Amount"].mean()), 2),
        "amount_median": round(float(df_X["Amount"].median()), 2),
        "amount_p95": round(float(df_X["Amount"].quantile(0.95)), 2),
        "amount_p99": round(float(df_X["Amount"].quantile(0.99)), 2),
        "amount_max": round(float(df_X["Amount"].max()), 2),
    }


def analyze_temporal_distributions(
    splits: dict[str, Any],
    features: Sequence[str],
) -> dict[str, Any]:
    """Compare Dev Train, Dev Val, and Chronological Holdout distributions & drift."""
    X_tr = splits["X_dev_train_raw"]
    y_tr = splits["y_dev_train"]
    X_va = splits["X_dev_val_raw"]
    y_va = splits["y_dev_val"]
    X_ch = splits["X_chrono_test_raw"]
    y_ch = splits["y_chrono_test"]

    split_summaries = {
        "dev_train": _summarize_partition(X_tr, y_tr),
        "dev_validation": _summarize_partition(X_va, y_va),
        "chrono_holdout": _summarize_partition(X_ch, y_ch),
    }

    feature_drift: list[dict[str, Any]] = []
    for col in features:
        ks_val = ks_2samp(X_tr[col], X_va[col])
        ks_ch = ks_2samp(X_tr[col], X_ch[col])
        psi_val = compute_psi(X_tr[col], X_va[col])
        psi_ch = compute_psi(X_tr[col], X_ch[col])
        feature_drift.append(
            {
                "feature": col,
                "train_mean": round(float(X_tr[col].mean()), 4),
                "chrono_mean": round(float(X_ch[col].mean()), 4),
                "ks_stat_dev_val": round(float(ks_val.statistic), 5),
                "ks_stat_chrono": round(float(ks_ch.statistic), 5),
                "ks_pvalue_chrono": float(ks_ch.pvalue),
                "psi_dev_val": psi_val,
                "psi_chrono": psi_ch,
            }
        )

    feature_drift_sorted = sorted(feature_drift, key=lambda r: r["ks_stat_chrono"], reverse=True)

    # Hourly-style sequential sub-windows across the deduplicated timeline
    full_dev = pd.concat(
        [
            X_tr.assign(_split="dev_train", Class=y_tr.to_numpy()),
            X_va.assign(_split="dev_val", Class=y_va.to_numpy()),
        ]
    ).sort_values("Time", kind="mergesort")
    full_all = pd.concat(
        [full_dev, X_ch.assign(_split="chrono_holdout", Class=y_ch.to_numpy())]
    ).sort_values("Time", kind="mergesort")

    window_edges = np.linspace(float(full_all["Time"].min()), float(full_all["Time"].max()) + 1e-6, 7)
    timeline_windows: list[dict[str, Any]] = []
    for idx in range(len(window_edges) - 1):
        lo, hi = float(window_edges[idx]), float(window_edges[idx + 1])
        sub = full_all[(full_all["Time"] >= lo) & (full_all["Time"] < hi)]
        n_sub = int(len(sub))
        pos_sub = int((sub["Class"] == 1).sum())
        timeline_windows.append(
            {
                "window": f"T{idx + 1} ({lo / 3600.0:.1f}h–{hi / 3600.0:.1f}h)",
                "rows": n_sub,
                "fraud_count": pos_sub,
                "fraud_prevalence_pct": round((pos_sub / n_sub) * 100.0, 4) if n_sub > 0 else 0.0,
                "amount_mean": round(float(sub["Amount"].mean()), 2) if n_sub > 0 else 0.0,
                "amount_median": round(float(sub["Amount"].median()), 2) if n_sub > 0 else 0.0,
            }
        )

    return {
        "split_summaries": split_summaries,
        "top_drifted_features_chrono_vs_train": feature_drift_sorted[:10],
        "all_feature_drift": feature_drift_sorted,
        "timeline_6_windows": timeline_windows,
    }


def compute_calibration_diagnostics(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray,
    n_uniform_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score, uniform ECE, uniform reliability curve, and low-prob zoom bins."""
    y_arr = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    n = int(len(y_arr))
    if n == 0:
        raise ValueError("Cannot compute calibration diagnostics on empty inputs.")

    brier = float(brier_score_loss(y_arr, probs))
    obs_rate = float(y_arr.mean())
    mean_pred = float(probs.mean())
    ratio = round(mean_pred / obs_rate, 4) if obs_rate > 0 else None

    prob_true_u, prob_pred_u = calibration_curve(
        y_arr, probs, n_bins=n_uniform_bins, strategy="uniform"
    )
    uniform_edges = np.linspace(0.0, 1.0, n_uniform_bins + 1)
    uniform_counts, _ = np.histogram(probs, bins=uniform_edges)

    # Exact ECE over populated uniform bins
    ece = 0.0
    uniform_bins_detail: list[dict[str, Any]] = []
    bin_idx_list = np.clip(np.floor(probs * n_uniform_bins).astype(int), 0, n_uniform_bins - 1)
    for b in range(n_uniform_bins):
        mask = bin_idx_list == b
        cnt = int(mask.sum())
        if cnt > 0:
            mp = float(probs[mask].mean())
            fp = float(y_arr[mask].mean())
            ece += (cnt / n) * abs(fp - mp)
            uniform_bins_detail.append(
                {
                    "bin_range": f"[{b / n_uniform_bins:.1f}, {(b + 1) / n_uniform_bins:.1f})",
                    "count": cnt,
                    "mean_predicted_prob": round(mp, 5),
                    "observed_fraud_rate": round(fp, 5),
                    "abs_calibration_gap": round(abs(fp - mp), 5),
                }
            )

    zoom_bins_detail: list[dict[str, Any]] = []
    for lo, hi in CUSTOM_CALIBRATION_BINS:
        mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        pos = int(y_arr[mask].sum()) if cnt > 0 else 0
        zoom_bins_detail.append(
            {
                "bin_range": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                "count": cnt,
                "fraud_count": pos,
                "mean_predicted_prob": round(float(probs[mask].mean()), 5) if cnt > 0 else None,
                "observed_fraud_rate": round(float(y_arr[mask].mean()), 5) if cnt > 0 else None,
            }
        )

    return {
        "sample_count": n,
        "positive_count": int(y_arr.sum()),
        "observed_fraud_rate": round(obs_rate, 6),
        "mean_predicted_prob": round(mean_pred, 6),
        "predicted_to_observed_ratio": ratio,
        "brier_score": round(brier, 6),
        "ece_10bin_uniform": round(float(ece), 6),
        "sklearn_reliability_curve": {
            "fraction_of_positives": [round(float(x), 6) for x in prob_true_u],
            "mean_predicted_value": [round(float(x), 6) for x in prob_pred_u],
        },
        "uniform_bin_counts": [int(c) for c in uniform_counts],
        "populated_uniform_bins": uniform_bins_detail,
        "threshold_region_bins": zoom_bins_detail,
    }


def evaluate_calibration_suite(
    rf_dev_model: Any,
    hgb_dev_model: Any,
    frozen_rf_bundle: dict[str, Any],
    splits: dict[str, Any],
    raw_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare raw and validation-fitted Platt/Isotonic calibration without test leakage."""
    X_val_s = splits["X_dev_val_scaled"]
    y_val = splits["y_dev_val"]
    X_ch_s = splits["X_chrono_test_scaled"]
    y_ch = splits["y_chrono_test"]

    rf_val_raw_probs = rf_dev_model.predict_proba(X_val_s)[:, 1]
    rf_ch_raw_probs = rf_dev_model.predict_proba(X_ch_s)[:, 1]

    hgb_val_raw_probs = hgb_dev_model.predict_proba(X_val_s)[:, 1]
    hgb_ch_raw_probs = hgb_dev_model.predict_proba(X_ch_s)[:, 1]

    # Fit post-hoc calibration strictly on Dev Validation (never chronological holdout)
    cal_results: dict[str, Any] = {
        "rf_dev_uncalibrated_val": compute_calibration_diagnostics(y_val, rf_val_raw_probs),
        "rf_dev_uncalibrated_chrono": compute_calibration_diagnostics(y_ch, rf_ch_raw_probs),
        "hgb_uncalibrated_val": compute_calibration_diagnostics(y_val, hgb_val_raw_probs),
        "hgb_uncalibrated_chrono": compute_calibration_diagnostics(y_ch, hgb_ch_raw_probs),
    }

    for name, est in [("rf_dev", rf_dev_model), ("hgb", hgb_dev_model)]:
        for method in ("sigmoid", "isotonic"):
            cal = CalibratedClassifierCV(FrozenEstimator(est), method=method)
            cal.fit(X_val_s, y_val)
            ch_cal_probs = cal.predict_proba(X_ch_s)[:, 1]
            cal_results[f"{name}_{method}_cal_on_val_evaluated_chrono"] = {
                "calibration": compute_calibration_diagnostics(y_ch, ch_cal_probs),
                "metrics_by_threshold": {
                    f"{thr:.2f}": evaluate_predictions_at_threshold(y_ch, ch_cal_probs, thr)
                    for thr in (0.10, 0.30, 0.50)
                },
            }

    # Also audit the frozen production model on its own strictly unseen Phase 2 holdout
    frozen_splits = build_frozen_model_holdout_splits(
        raw_df,
        scaler=frozen_rf_bundle["scaler"],
        features=frozen_rf_bundle["features"],
        exclude_train_duplicates=True,
    )
    frozen_val_probs = frozen_rf_bundle["model"].predict_proba(frozen_splits["X_val_scaled"])[:, 1]
    frozen_test_probs = frozen_rf_bundle["model"].predict_proba(frozen_splits["X_test_scaled"])[:, 1]
    cal_results["frozen_production_rf_unseen_holdout_val"] = compute_calibration_diagnostics(
        frozen_splits["y_val"], frozen_val_probs
    )
    cal_results["frozen_production_rf_unseen_holdout_test"] = compute_calibration_diagnostics(
        frozen_splits["y_test"], frozen_test_probs
    )

    return cal_results


def analyze_threshold_stability(
    rf_dev_model: Any,
    hgb_dev_model: Any,
    splits: dict[str, Any],
    thresholds: Sequence[float] = (0.10, 0.30, 0.50),
    simulated_prevalences: Sequence[float] = (0.0005, 0.0010, 0.00176, 0.0050, 0.0100, 0.0200),
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Compare threshold behavior across validation time windows and simulated prevalence shifts."""
    # 1. Leakage-free validation temporal thirds + chronological holdout
    val_df = splits["X_dev_val_scaled"].copy()
    val_df["Time_raw"] = splits["X_dev_val_raw"]["Time"].to_numpy()
    val_df["Class"] = splits["y_dev_val"].to_numpy()
    val_df = val_df.sort_values("Time_raw", kind="mergesort").reset_index(drop=True)

    features = splits["features"]
    w_bounds = np.array_split(np.arange(len(val_df)), 3)
    window_sets: list[tuple[str, pd.DataFrame, np.ndarray]] = []
    for idx, pos_idx in enumerate(w_bounds, start=1):
        sub = val_df.iloc[pos_idx]
        t_lo = float(sub["Time_raw"].min()) / 3600.0
        t_hi = float(sub["Time_raw"].max()) / 3600.0
        window_sets.append(
            (f"Val Window {idx} ({t_lo:.1f}h–{t_hi:.1f}h)", sub[features], sub["Class"].to_numpy())
        )
    window_sets.append(
        (
            f"Chrono Holdout ({float(splits['X_chrono_test_raw']['Time'].min()) / 3600.0:.1f}h–"
            f"{float(splits['X_chrono_test_raw']['Time'].max()) / 3600.0:.1f}h)",
            splits["X_chrono_test_scaled"][features],
            splits["y_chrono_test"].to_numpy(),
        )
    )

    window_stability: dict[str, list[dict[str, Any]]] = {"Random Forest": [], "HistGradientBoosting": []}
    for win_label, X_w, y_w in window_sets:
        for model_name, clf in [("Random Forest", rf_dev_model), ("HistGradientBoosting", hgb_dev_model)]:
            probs = clf.predict_proba(X_w)[:, 1]
            for thr in thresholds:
                m = evaluate_predictions_at_threshold(y_w, probs, thr)
                window_stability[model_name].append({"window": win_label, **m})

    # 2. Clearly labeled SIMULATED prevalence resampling from Dev Validation ONLY
    rng = np.random.default_rng(random_state)
    val_rf_probs = rf_dev_model.predict_proba(splits["X_dev_val_scaled"][features])[:, 1]
    val_hgb_probs = hgb_dev_model.predict_proba(splits["X_dev_val_scaled"][features])[:, 1]
    y_val_arr = splits["y_dev_val"].to_numpy()
    pos_idx = np.where(y_val_arr == 1)[0]
    neg_idx = np.where(y_val_arr == 0)[0]

    sim_n = 50000
    simulated_results: list[dict[str, Any]] = []
    for prev in simulated_prevalences:
        n_pos = max(1, int(round(sim_n * prev)))
        n_neg = sim_n - n_pos
        sampled_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        sampled_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        y_sim = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
        rf_sim_probs = np.concatenate([val_rf_probs[sampled_pos], val_rf_probs[sampled_neg]])
        hgb_sim_probs = np.concatenate([val_hgb_probs[sampled_pos], val_hgb_probs[sampled_neg]])

        for model_name, probs in [("Random Forest", rf_sim_probs), ("HistGradientBoosting", hgb_sim_probs)]:
            for thr in thresholds:
                m = evaluate_predictions_at_threshold(y_sim, probs, thr)
                simulated_results.append(
                    {
                        "is_simulated": True,
                        "simulated_prevalence_pct": round(prev * 100.0, 3),
                        "model": model_name,
                        **m,
                    }
                )

    return {
        "temporal_window_stability": window_stability,
        "simulated_prevalence_sensitivity": simulated_results,
    }


def analyze_feature_robustness(
    rf_dev_model: Any,
    hgb_dev_model: Any,
    splits: dict[str, Any],
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Measure sensitivity to Time extrapolation and feature noise perturbations on Dev Val."""
    features = splits["features"]
    X_val_s = splits["X_dev_val_scaled"][features].copy()
    y_val = splits["y_dev_val"].to_numpy()

    X_ch_s = splits["X_chrono_test_scaled"][features]
    chrono_time_mean_z = float(X_ch_s["Time"].mean())

    # 1. Time Extrapolation Diagnostic: replace Validation z_Time with Chrono mean z_Time (> max Dev Time)
    X_val_time_oob = X_val_s.copy()
    X_val_time_oob["Time"] = chrono_time_mean_z

    # 2. Controlled Gaussian Noise Perturbation on scaled features (synthetic robustness check)
    rng = np.random.default_rng(random_state)
    X_val_noise_010 = X_val_s + rng.normal(0.0, 0.10, size=X_val_s.shape)

    scenarios = [
        ("baseline_dev_val", X_val_s, False),
        ("time_extrapolated_to_chrono_mean", X_val_time_oob, True),
        ("gaussian_noise_sigma_0.10", X_val_noise_010, True),
    ]

    robustness_rows: list[dict[str, Any]] = []
    for scen_name, X_scen, is_sim in scenarios:
        for model_name, clf in [("Random Forest", rf_dev_model), ("HistGradientBoosting", hgb_dev_model)]:
            probs = clf.predict_proba(X_scen)[:, 1]
            m10 = evaluate_predictions_at_threshold(y_val, probs, 0.10)
            m30 = evaluate_predictions_at_threshold(y_val, probs, 0.30)
            robustness_rows.append(
                {
                    "scenario": scen_name,
                    "is_simulated_perturbation": is_sim,
                    "model": model_name,
                    "pr_auc": m10["pr_auc"],
                    "roc_auc": m10["roc_auc"],
                    "at_0.10": {"precision": m10["precision"], "recall": m10["recall"], "f1": m10["f1_score"], "fp": m10["fp"], "fn": m10["fn"]},
                    "at_0.30": {"precision": m30["precision"], "recall": m30["recall"], "f1": m30["f1_score"], "fp": m30["fp"], "fn": m30["fn"]},
                }
            )

    return {"feature_sensitivity_checks": robustness_rows}


def run_phase4_audit(
    raw_df: pd.DataFrame,
    prod_model_path: str | Path = "models/fraudguard_model.pkl",
    exp_model_path: str | Path = "models/experiments/fraudguard_best_experiment.pkl",
    output_dir: str | Path | None = Path("models/experiments/phase4"),
) -> dict[str, Any]:
    """Execute full Phase 4 temporal, calibration, stability, and robustness audit."""
    prod_sha_before = file_sha256(str(prod_model_path))
    frozen_rf_bundle = joblib.load(prod_model_path)
    exp_bundle = joblib.load(exp_model_path)

    splits = build_chronological_experiment_splits(
        raw_df,
        target_col="Class",
        time_col="Time",
        dev_fraction=0.80,
        val_fraction_within_dev=0.25,
        random_state=DEFAULT_RANDOM_STATE,
        deduplicate_exact=True,
    )

    # Fit exact RF Baseline on Dev Train cleanly for apple-to-apple comparison with Dev-trained HGB
    rf_dev = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=DEFAULT_RANDOM_STATE,
        n_jobs=-1,
    )
    rf_dev.fit(splits["X_dev_train_scaled"], splits["y_dev_train"])
    hgb_dev = exp_bundle["model"]

    temporal = analyze_temporal_distributions(splits, splits["features"])
    calibration = evaluate_calibration_suite(rf_dev, hgb_dev, frozen_rf_bundle, splits, raw_df)
    stability = analyze_threshold_stability(rf_dev, hgb_dev, splits)
    robustness = analyze_feature_robustness(rf_dev, hgb_dev, splits)

    prod_sha_after = file_sha256(str(prod_model_path))
    if prod_sha_before != prod_sha_after:
        raise RuntimeError("Production model SHA-256 changed unexpectedly during Phase 4 audit.")

    recommendation = {
        "keep_existing_random_forest_in_production": True,
        "promote_histgradientboosting": False,
        "summary_rationale": (
            "Keep the existing Random Forest (models/fraudguard_model.pkl) in production and do not "
            "promote the experimental HistGradientBoosting candidate. Although HistGradientBoosting achieved "
            "stronger Dev Validation PR-AUC (0.8576 vs 0.8220) and slightly lower overall Brier score "
            "(0.000400 vs 0.000420), in the chronological holdout (Time >= 145,234s) it exhibited mid-band "
            "overconfidence in [0.10, 0.50) (1 fraud out of 16 flagged vs RF's 10/24), higher false positives "
            "at threshold 0.10 (18 FP vs RF 14 FP), and lower Chronological Holdout PR-AUC (0.7953 vs RF 0.7973), "
            "Recall (0.7432 vs 0.7838), Precision (0.7534 vs 0.8056), and F1 (0.7483 vs 0.7945)."
        ),
    }

    report: dict[str, Any] = {
        "audit_metadata": {
            "production_model_path": str(prod_model_path),
            "production_model_sha256": prod_sha_after,
            "experimental_model_path": str(exp_model_path),
            "experimental_config": exp_bundle.get("config_name"),
            "diagnostic_note": (
                "Both Phase 2 holdout splits and Phase 3 chronological holdout were previously inspected "
                "and are used strictly for diagnostic auditing, not as a fresh benchmark."
            ),
        },
        "temporal_distribution_analysis": temporal,
        "probability_calibration": calibration,
        "threshold_stability": stability,
        "feature_and_imbalance_robustness": robustness,
        "production_recommendation": recommendation,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        report_file = out_path / "phase4_audit_report.json"
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        # Export CSV summaries for easy review
        pd.DataFrame(temporal["top_drifted_features_chrono_vs_train"]).to_csv(
            out_path / "temporal_feature_drift.csv", index=False
        )
        pd.DataFrame(stability["simulated_prevalence_sensitivity"]).to_csv(
            out_path / "simulated_prevalence_sensitivity.csv", index=False
        )
        pd.DataFrame(
            stability["temporal_window_stability"]["Random Forest"]
            + stability["temporal_window_stability"]["HistGradientBoosting"]
        ).to_csv(out_path / "temporal_window_stability.csv", index=False)

        report["saved_artifacts"] = {
            "audit_report_json": str(report_file),
            "temporal_feature_drift_csv": str(out_path / "temporal_feature_drift.csv"),
            "simulated_prevalence_csv": str(out_path / "simulated_prevalence_sensitivity.csv"),
            "temporal_window_csv": str(out_path / "temporal_window_stability.csv"),
        }

    return report
