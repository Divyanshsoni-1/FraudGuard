"""Controlled model experimentation & validation module for FraudGuard (Phase 3).

Implements:
- Deduplicated chronological development vs. untouched chronological final holdout splits
- Strict per-fold StandardScaler fitting inside Stratified K-Fold CV on training data only
- Controlled multi-algorithm comparison across:
    1. Existing Random Forest baseline
    2. Extra Trees Classifier
    3. HistGradientBoosting Classifier
    4. Logistic Regression baseline
- Validation-only hyperparameter & threshold selection prioritizing PR-AUC and fraud recall
  while monitoring precision and false positives (never optimizing accuracy alone)
- Single-pass evaluation on the untouched chronological test fold
- Isolated serialization under models/experiments/ without modifying models/fraudguard_model.pkl
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .model_evaluation import (
    DEFAULT_RANDOM_STATE,
    SCALE_COLUMNS,
    count_exact_feature_duplicates_across_splits,
    evaluate_predictions_at_threshold,
)


CANDIDATE_THRESHOLDS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


@dataclass(frozen=True)
class CandidateSpec:
    """Named model + hyperparameter configuration evaluated in controlled CV."""

    family: str
    config_name: str
    params: dict[str, Any]
    builder: Callable[[dict[str, Any]], Any]


def build_candidate_catalog(random_state: int = DEFAULT_RANDOM_STATE) -> list[CandidateSpec]:
    """Return the controlled hyperparameter grid across all 4 candidate algorithms."""

    def _build_rf(params: dict[str, Any]) -> RandomForestClassifier:
        return RandomForestClassifier(random_state=random_state, n_jobs=-1, **params)

    def _build_et(params: dict[str, Any]) -> ExtraTreesClassifier:
        return ExtraTreesClassifier(random_state=random_state, n_jobs=-1, **params)

    def _build_hgb(params: dict[str, Any]) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(random_state=random_state, **params)

    def _build_lr(params: dict[str, Any]) -> LogisticRegression:
        return LogisticRegression(random_state=random_state, **params)

    return [
        # 1. Existing Random Forest Baseline & tuned variant
        CandidateSpec(
            family="Random Forest",
            config_name="rf_baseline_exact",
            params={"n_estimators": 100, "class_weight": "balanced_subsample"},
            builder=_build_rf,
        ),
        CandidateSpec(
            family="Random Forest",
            config_name="rf_100_leaf2_balanced",
            params={"n_estimators": 100, "class_weight": "balanced_subsample", "min_samples_leaf": 2},
            builder=_build_rf,
        ),
        # 2. Extra Trees Classifier variants
        CandidateSpec(
            family="Extra Trees",
            config_name="et_100_balanced_sub",
            params={"n_estimators": 100, "class_weight": "balanced_subsample", "min_samples_leaf": 1},
            builder=_build_et,
        ),
        CandidateSpec(
            family="Extra Trees",
            config_name="et_100_leaf2_balanced",
            params={"n_estimators": 100, "class_weight": "balanced_subsample", "min_samples_leaf": 2},
            builder=_build_et,
        ),
        # 3. HistGradientBoosting Classifier variants (both calibrated & class-weighted)
        CandidateSpec(
            family="HistGradientBoosting",
            config_name="hgb_unweighted_lr05_leaves31",
            params={
                "learning_rate": 0.05,
                "max_iter": 200,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "class_weight": None,
            },
            builder=_build_hgb,
        ),
        CandidateSpec(
            family="HistGradientBoosting",
            config_name="hgb_unweighted_lr03_leaves63",
            params={
                "learning_rate": 0.03,
                "max_iter": 300,
                "max_leaf_nodes": 63,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "class_weight": None,
            },
            builder=_build_hgb,
        ),
        CandidateSpec(
            family="HistGradientBoosting",
            config_name="hgb_weighted10_lr05_leaves31",
            params={
                "learning_rate": 0.05,
                "max_iter": 200,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "class_weight": {0: 1.0, 1: 10.0},
            },
            builder=_build_hgb,
        ),
        # 4. Logistic Regression Baseline variants
        CandidateSpec(
            family="Logistic Regression",
            config_name="lr_balanced_c1",
            params={"class_weight": "balanced", "C": 1.0, "max_iter": 1000},
            builder=_build_lr,
        ),
        CandidateSpec(
            family="Logistic Regression",
            config_name="lr_balanced_c01",
            params={"class_weight": "balanced", "C": 0.1, "max_iter": 1000},
            builder=_build_lr,
        ),
    ]


def build_chronological_experiment_splits(
    df: pd.DataFrame,
    target_col: str = "Class",
    time_col: str = "Time",
    dev_fraction: float = 0.80,
    val_fraction_within_dev: float = 0.25,
    random_state: int = DEFAULT_RANDOM_STATE,
    deduplicate_exact: bool = True,
) -> dict[str, Any]:
    """Create a genuinely untouched chronological final holdout + Dev Train/Val splits.

    Pipeline:
      1. Optionally remove exact duplicate rows globally before splitting so identical
         feature vectors cannot appear in both development and chronological final test.
      2. Sort chronologically by ``time_col`` (stable mergesort) and cut at strict
         timestamp boundary ``Time >= t_cut`` for the final chronological holdout (~20%)
         and ``Time < t_cut`` for the earlier development pool (~80%).
      3. Partition the development pool via stratified split into ``Dev Train`` (75% of dev
         = ~60% overall, used for 5-fold CV & model fitting) and ``Dev Validation`` (25% of
         dev = ~20% overall, used exclusively for threshold & final model selection).
      4. Fit ``StandardScaler`` strictly on ``Dev Train`` ['Time', 'Amount'] for final refits
         (CV folds fit their own per-fold scalers independently).
    """
    if target_col not in df.columns or time_col not in df.columns:
        raise ValueError(f"Both '{target_col}' and '{time_col}' must exist in DataFrame.")

    working = df.drop_duplicates().copy() if deduplicate_exact else df.copy()
    working = working.sort_values(time_col, kind="mergesort").reset_index(drop=True)

    cut_idx = int(len(working) * dev_fraction)
    t_cut = float(working.iloc[cut_idx][time_col])

    dev_df = working[working[time_col] < t_cut].copy()
    chrono_test_df = working[working[time_col] >= t_cut].copy()

    X_dev = dev_df.drop(columns=[target_col])
    y_dev = dev_df[target_col]

    X_dev_train_raw, X_dev_val_raw, y_dev_train, y_dev_val = train_test_split(
        X_dev,
        y_dev,
        test_size=val_fraction_within_dev,
        random_state=random_state,
        stratify=y_dev,
    )

    X_chrono_test_raw = chrono_test_df.drop(columns=[target_col])
    y_chrono_test = chrono_test_df[target_col]

    dev_scaler = StandardScaler()
    X_dev_train_scaled = X_dev_train_raw.copy()
    X_dev_val_scaled = X_dev_val_raw.copy()
    X_chrono_test_scaled = X_chrono_test_raw.copy()

    X_dev_train_scaled.loc[:, list(SCALE_COLUMNS)] = dev_scaler.fit_transform(
        X_dev_train_raw[list(SCALE_COLUMNS)]
    )
    X_dev_val_scaled.loc[:, list(SCALE_COLUMNS)] = dev_scaler.transform(
        X_dev_val_raw[list(SCALE_COLUMNS)]
    )
    X_chrono_test_scaled.loc[:, list(SCALE_COLUMNS)] = dev_scaler.transform(
        X_chrono_test_raw[list(SCALE_COLUMNS)]
    )

    return {
        "features": X_dev.columns.tolist(),
        "time_cutoff_seconds": t_cut,
        "deduplicated": deduplicate_exact,
        "raw_row_count": int(len(df)),
        "unique_row_count": int(len(working)),
        "X_dev_train_raw": X_dev_train_raw,
        "X_dev_train_scaled": X_dev_train_scaled,
        "y_dev_train": y_dev_train,
        "X_dev_val_raw": X_dev_val_raw,
        "X_dev_val_scaled": X_dev_val_scaled,
        "y_dev_val": y_dev_val,
        "X_chrono_test_raw": X_chrono_test_raw,
        "X_chrono_test_scaled": X_chrono_test_scaled,
        "y_chrono_test": y_chrono_test,
        "dev_scaler": dev_scaler,
        "leakage_audit": {
            "dev_train_rows": int(len(X_dev_train_raw)),
            "dev_train_frauds": int((y_dev_train == 1).sum()),
            "dev_val_rows": int(len(X_dev_val_raw)),
            "dev_val_frauds": int((y_dev_val == 1).sum()),
            "chrono_test_rows": int(len(X_chrono_test_raw)),
            "chrono_test_frauds": int((y_chrono_test == 1).sum()),
            "dev_train_val_overlap": len(set(X_dev_train_raw.index) & set(X_dev_val_raw.index)),
            "dev_chrono_test_overlap": len(set(X_dev.index) & set(X_chrono_test_raw.index)),
            "dev_vs_chrono_exact_feature_duplicates": count_exact_feature_duplicates_across_splits(
                X_dev, X_chrono_test_raw
            ),
        },
    }


def evaluate_stratified_cv(
    spec: CandidateSpec,
    X_raw: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
    threshold_reference: float = 0.50,
) -> dict[str, Any]:
    """Run leakage-free Stratified K-Fold CV fitting StandardScaler inside every fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_arr = np.asarray(y, dtype=int)
    oof_probs = np.zeros(len(X_raw), dtype=float)
    fold_metrics: list[dict[str, Any]] = []
    warnings_captured: list[str] = []

    estimator_proto = spec.builder(spec.params)
    total_fit_time = 0.0

    for fold_idx, (tr_pos, va_pos) in enumerate(skf.split(X_raw, y_arr), start=1):
        X_tr = X_raw.iloc[tr_pos].copy()
        X_va = X_raw.iloc[va_pos].copy()
        y_tr = y_arr[tr_pos]
        y_va = y_arr[va_pos]

        fold_scaler = StandardScaler()
        X_tr.loc[:, list(SCALE_COLUMNS)] = fold_scaler.fit_transform(X_tr[list(SCALE_COLUMNS)])
        X_va.loc[:, list(SCALE_COLUMNS)] = fold_scaler.transform(X_va[list(SCALE_COLUMNS)])

        clf = clone(estimator_proto)
        t_fit0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(X_tr, y_tr)
        fit_secs = round(float(time.perf_counter() - t_fit0), 3)
        total_fit_time += fit_secs

        for w in caught:
            warnings_captured.append(f"fold_{fold_idx}:{w.category.__name__}:{w.message}")

        probs = clf.predict_proba(X_va)[:, 1]
        oof_probs[va_pos] = probs

        metrics = evaluate_predictions_at_threshold(y_va, probs, threshold_reference)
        metrics["fold"] = fold_idx
        metrics["fit_time_seconds"] = fit_secs
        fold_metrics.append(metrics)

    oof_summary = evaluate_predictions_at_threshold(y_arr, oof_probs, threshold_reference)
    return {
        "family": spec.family,
        "config_name": spec.config_name,
        "params": spec.params,
        "n_splits": n_splits,
        "completed_folds": len(fold_metrics),
        "failed_folds": int(n_splits - len(fold_metrics)),
        "min_fold_positives": int(min(m["positive_count"] for m in fold_metrics)) if fold_metrics else 0,
        "cv_fit_time_seconds": round(float(total_fit_time), 3),
        "warnings_captured": warnings_captured,
        "fold_metrics": fold_metrics,
        "mean_fold_pr_auc": round(float(np.mean([m["pr_auc"] for m in fold_metrics])), 6),
        "std_fold_pr_auc": round(float(np.std([m["pr_auc"] for m in fold_metrics])), 6),
        "mean_fold_roc_auc": round(float(np.mean([m["roc_auc"] for m in fold_metrics])), 6),
        "mean_fold_recall_at_050": round(float(np.mean([m["recall"] for m in fold_metrics])), 6),
        "mean_fold_precision_at_050": round(float(np.mean([m["precision"] for m in fold_metrics])), 6),
        "mean_fold_f1_at_050": round(float(np.mean([m["f1_score"] for m in fold_metrics])), 6),
        "oof_summary_at_050": oof_summary,
        "oof_probabilities": oof_probs,
    }


def select_validation_threshold_recall_priority(
    y_val: Sequence[int] | np.ndarray | pd.Series,
    val_probabilities: Sequence[float] | np.ndarray,
    candidate_thresholds: Sequence[float] = CANDIDATE_THRESHOLDS,
    min_precision_guard: float = 0.80,
) -> dict[str, Any]:
    """Select decision threshold strictly on validation data.

    Prioritizes Fraud Recall while preserving a precision floor (default >= 0.80)
    to avoid excessive false-positive alert fatigue, breaking ties via F1 and lower FP.
    Falls back to maximum F1 across thresholds if no threshold achieves the precision floor.
    """
    evaluations = [
        evaluate_predictions_at_threshold(y_val, val_probabilities, thr)
        for thr in candidate_thresholds
    ]
    qualified = [row for row in evaluations if row["precision"] >= min_precision_guard]

    if qualified:
        selection_rule = f"max_recall_with_precision_ge_{min_precision_guard:.2f}"
        winner = max(
            qualified,
            key=lambda row: (row["recall"], row["f1_score"], -row["fp"]),
        )
    else:
        selection_rule = "fallback_max_f1_precision_floor_unmet"
        winner = max(
            evaluations,
            key=lambda row: (row["f1_score"], row["recall"], -row["fp"]),
        )

    return {
        "selection_rule": selection_rule,
        "min_precision_guard": min_precision_guard,
        "selected_threshold": float(winner["threshold"]),
        "selected_validation_metrics": winner,
        "all_thresholds": evaluations,
    }


def run_controlled_experiments(
    df: pd.DataFrame,
    n_cv_splits: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
    save_experiment_dir: str | Path | None = Path("models/experiments"),
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute full Phase 3 CV + Validation selection + untouched Chronological Test pipeline."""
    pipeline_t0 = time.perf_counter()
    splits = build_chronological_experiment_splits(
        df,
        target_col="Class",
        time_col="Time",
        dev_fraction=0.80,
        val_fraction_within_dev=0.25,
        random_state=random_state,
        deduplicate_exact=True,
    )

    catalog = build_candidate_catalog(random_state=random_state)

    # Phase 3 Step A: Stratified CV exclusively inside Dev Train
    cv_results: list[dict[str, Any]] = []
    for idx, spec in enumerate(catalog, start=1):
        if progress_callback is not None:
            progress_callback(
                f"[CV {idx}/{len(catalog)}] Evaluating {spec.config_name} ({n_cv_splits}-fold)..."
            )
        res = evaluate_stratified_cv(
            spec,
            splits["X_dev_train_raw"],
            splits["y_dev_train"],
            n_splits=n_cv_splits,
            random_state=random_state,
        )
        # Drop large OOF array before storing serializable summary
        res_clean = {k: v for k, v in res.items() if k != "oof_probabilities"}
        cv_results.append(res_clean)

    # Pick best config per algorithm family strictly by mean CV PR-AUC (always keeping baseline RF)
    best_by_family: dict[str, CandidateSpec] = {}
    best_cv_by_family: dict[str, dict[str, Any]] = {}
    spec_lookup = {s.config_name: s for s in catalog}

    for family in ("Random Forest", "Extra Trees", "HistGradientBoosting", "Logistic Regression"):
        fam_rows = [r for r in cv_results if r["family"] == family]
        top_row = max(fam_rows, key=lambda r: (r["mean_fold_pr_auc"], r["mean_fold_recall_at_050"]))
        best_cv_by_family[family] = top_row
        best_by_family[family] = spec_lookup[top_row["config_name"]]

    # Also evaluate exact RF baseline explicitly if tuned RF differed
    eval_specs: list[tuple[str, CandidateSpec]] = [
        ("Random Forest (Baseline)", spec_lookup["rf_baseline_exact"]),
    ]
    if best_by_family["Random Forest"].config_name != "rf_baseline_exact":
        eval_specs.append(("Random Forest (Tuned)", best_by_family["Random Forest"]))
    for family in ("Extra Trees", "HistGradientBoosting", "Logistic Regression"):
        eval_specs.append((family, best_by_family[family]))

    # Phase 3 Step B: Fit shortlisted models on Dev Train, tune threshold on Dev Validation ONLY
    fitted_candidates: dict[str, Any] = {}
    validation_results: dict[str, Any] = {}

    for label, spec in eval_specs:
        clf = spec.builder(spec.params)
        t_refit0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as refit_caught:
            warnings.simplefilter("always")
            clf.fit(splits["X_dev_train_scaled"], splits["y_dev_train"])
        refit_secs = round(float(time.perf_counter() - t_refit0), 3)
        fitted_candidates[label] = clf

        val_probs = clf.predict_proba(splits["X_dev_val_scaled"])[:, 1]
        val_sel = select_validation_threshold_recall_priority(
            splits["y_dev_val"],
            val_probs,
            candidate_thresholds=CANDIDATE_THRESHOLDS,
            min_precision_guard=0.80,
        )
        validation_results[label] = {
            "family": spec.family,
            "config_name": spec.config_name,
            "params": spec.params,
            "refit_time_seconds": refit_secs,
            "refit_warnings": [f"{w.category.__name__}:{w.message}" for w in refit_caught],
            "cv_mean_pr_auc": next(
                r["mean_fold_pr_auc"] for r in cv_results if r["config_name"] == spec.config_name
            ),
            **val_sel,
        }

    # Select winning experimental model & threshold strictly on Dev Validation
    # Prioritize PR-AUC and recall with >=0.80 precision guard (via F1 tie-break & low FP).
    winning_label = max(
        validation_results.keys(),
        key=lambda lbl: (
            validation_results[lbl]["selected_validation_metrics"]["pr_auc"],
            validation_results[lbl]["selected_validation_metrics"]["recall"]
            if validation_results[lbl]["selected_validation_metrics"]["precision"] >= 0.80
            else 0.0,
            validation_results[lbl]["selected_validation_metrics"]["f1_score"],
        ),
    )
    winning_info = validation_results[winning_label]

    # Phase 4: Single-pass evaluation on untouched Chronological Final Holdout
    chrono_test_results: dict[str, Any] = {}
    for label, clf in fitted_candidates.items():
        chosen_thr = float(validation_results[label]["selected_threshold"])
        test_probs = clf.predict_proba(splits["X_chrono_test_scaled"])[:, 1]
        metrics_by_thr = {}
        for thr in sorted({chosen_thr, 0.30, 0.50}):
            metrics_by_thr[f"{thr:.2f}"] = evaluate_predictions_at_threshold(
                splits["y_chrono_test"], test_probs, thr
            )
        chrono_test_results[label] = {
            "config_name": validation_results[label]["config_name"],
            "validation_selected_threshold": chosen_thr,
            "selected_test_metrics": evaluate_predictions_at_threshold(
                splits["y_chrono_test"], test_probs, chosen_thr
            ),
            "reference_thresholds": metrics_by_thr,
        }

    report: dict[str, Any] = {
        "split_strategy": {
            "type": "Deduplicated Chronological Holdout + Stratified Dev Train/Val + 5-Fold Stratified CV",
            "random_state": random_state,
            "n_cv_splits": n_cv_splits,
            "time_cutoff_seconds": splits["time_cutoff_seconds"],
            "raw_rows": splits["raw_row_count"],
            "deduplicated_rows": splits["unique_row_count"],
            "duplicates_removed": splits["raw_row_count"] - splits["unique_row_count"],
            "leakage_audit": splits["leakage_audit"],
        },
        "cv_results_on_dev_train": cv_results,
        "validation_selection_results": validation_results,
        "winning_candidate": {
            "label": winning_label,
            "family": winning_info["family"],
            "config_name": winning_info["config_name"],
            "params": winning_info["params"],
            "selected_threshold": winning_info["selected_threshold"],
            "validation_metrics": winning_info["selected_validation_metrics"],
        },
        "chronological_final_test_results": chrono_test_results,
        "total_runtime_seconds": round(float(time.perf_counter() - pipeline_t0), 3),
    }

    if save_experiment_dir is not None:
        exp_dir = Path(save_experiment_dir)
        exp_dir.mkdir(parents=True, exist_ok=True)

        winner_bundle = {
            "model": fitted_candidates[winning_label],
            "scaler": splits["dev_scaler"],
            "features": splits["features"],
            "recommended_threshold": winning_info["selected_threshold"],
            "experiment_label": winning_label,
            "config_name": winning_info["config_name"],
            "params": winning_info["params"],
            "evaluation_note": (
                "Experimental Phase 3 candidate saved separately; production models/fraudguard_model.pkl untouched."
            ),
        }
        model_out = exp_dir / "fraudguard_best_experiment.pkl"
        report_out = exp_dir / "phase3_experiment_report.json"
        joblib.dump(winner_bundle, model_out)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["saved_artifacts"] = {
            "experimental_model": str(model_out),
            "experiment_report": str(report_out),
        }

    return report
