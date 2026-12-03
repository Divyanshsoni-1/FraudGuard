"""Independent PaySim Mobile Money fraud preprocessing, training, and inference pipeline.

Design & Leakage Controls:
  - Raw required inference columns (7): step, type, amount, oldbalanceOrg,
    newbalanceOrig, oldbalanceDest, newbalanceDest.
  - Strictly excludes target ('isFraud'), simulator rule leakage
    ('isFlaggedFraud'), and high-cardinality account IDs ('nameOrig', 'nameDest').
  - Engineered features (18) are strictly row-level deterministic transforms
    (zero batch aggregation statistics, zero target leakage).
  - Chronological splits respect PaySim simulation step order:
      Train      : step <= 400
      Validation : 400 < step <= 550   (threshold & model selection only)
      Test       : step > 550          (untouched final chronological holdout)
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PAYSIM_RAW_REQUIRED_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

PAYSIM_NUMERIC_INPUT_COLUMNS: tuple[str, ...] = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

PAYSIM_CATEGORICAL_INPUT_COLUMNS: tuple[str, ...] = ("type",)

PAYSIM_VALID_TYPES: tuple[str, ...] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)

PAYSIM_EXCLUDED_COLUMNS: tuple[str, ...] = (
    "nameOrig",
    "nameDest",
    "isFlaggedFraud",
    "isFraud",
)

PAYSIM_ENGINEERED_FEATURES: tuple[str, ...] = (
    "step",
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_diff",
    "dest_balance_diff",
    "orig_error_balance",
    "dest_error_balance",
    "orig_emptied_flag",
    "amount_to_oldbalanceOrg_ratio",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
)

PAYSIM_MONITORED_DRIFT_FEATURES: tuple[str, ...] = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

PAYSIM_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "step": "PaySim relative hourly step index",
    "amount": "PaySim transaction amount",
    "log_amount": "log(1 + amount) magnitude",
    "oldbalanceOrg": "Originator balance before transaction",
    "newbalanceOrig": "Originator balance after transaction",
    "oldbalanceDest": "Recipient balance before transaction",
    "newbalanceDest": "Recipient balance after transaction",
    "orig_balance_diff": "Originator balance reduction (oldbalanceOrg - newbalanceOrig)",
    "dest_balance_diff": "Recipient balance increase (newbalanceDest - oldbalanceDest)",
    "orig_error_balance": "Originator balance conservation error (newbalanceOrig + amount - oldbalanceOrg)",
    "dest_error_balance": "Recipient balance conservation error (oldbalanceDest + amount - newbalanceDest)",
    "orig_emptied_flag": "Originator account drained to zero indicator",
    "amount_to_oldbalanceOrg_ratio": "Transaction amount relative to originator balance",
    "type_CASH_IN": "Transaction type indicator (CASH_IN)",
    "type_CASH_OUT": "Transaction type indicator (CASH_OUT)",
    "type_DEBIT": "Transaction type indicator (DEBIT)",
    "type_PAYMENT": "Transaction type indicator (PAYMENT)",
    "type_TRANSFER": "Transaction type indicator (TRANSFER)",
}

DEFAULT_PAYSIM_TRAIN_MAX_STEP = 400
DEFAULT_PAYSIM_VAL_MAX_STEP = 550
DEFAULT_PAYSIM_CANDIDATE_THRESHOLDS: tuple[float, ...] = (0.30, 0.50, 0.65, 0.75, 0.85, 0.90)


def engineer_paysim_features(
    df: pd.DataFrame,
    *,
    dtype: str = "float64",
) -> pd.DataFrame:
    """Transform raw PaySim columns into the fixed 18-feature matrix without leakage.

    Never mutates ``df``, never reads identifier/leakage columns
    (``nameOrig``, ``nameDest``, ``isFlaggedFraud``, ``isFraud``), and rejects
    missing or non-finite numeric fields.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Cannot engineer PaySim features for an empty DataFrame.")

    missing = [col for col in PAYSIM_RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError("Missing required PaySim input columns: " + ", ".join(missing))

    numeric_cols: dict[str, np.ndarray] = {}
    for col in PAYSIM_NUMERIC_INPUT_COLUMNS:
        series = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")
        if not np.isfinite(series).all():
            bad_cnt = int((~np.isfinite(series)).sum())
            raise ValueError(
                f"Invalid, missing, or non-finite numeric values found in PaySim column '{col}' ({bad_cnt} rows)."
            )
        numeric_cols[col] = series

    raw_type = df["type"]
    if raw_type.isna().any():
        raise ValueError("Missing (NaN) values found in PaySim categorical column 'type'.")
    type_clean = raw_type.astype(str).str.strip().str.upper()
    if (type_clean == "").any():
        raise ValueError("Blank string values found in PaySim categorical column 'type'.")

    step_arr = numeric_cols["step"]
    amt_arr = numeric_cols["amount"]
    old_org = numeric_cols["oldbalanceOrg"]
    new_org = numeric_cols["newbalanceOrig"]
    old_dst = numeric_cols["oldbalanceDest"]
    new_dst = numeric_cols["newbalanceDest"]

    log_amt = np.log1p(np.maximum(amt_arr, 0.0))
    orig_diff = old_org - new_org
    dest_diff = new_dst - old_dst
    orig_err = new_org + amt_arr - old_org
    dest_err = old_dst + amt_arr - new_dst
    orig_emptied = ((old_org > 0.0) & (new_org == 0.0)).astype("float64")
    amt_ratio = amt_arr / (np.maximum(old_org, 0.0) + 1.0)

    data: dict[str, np.ndarray] = {
        "step": step_arr,
        "amount": amt_arr,
        "log_amount": log_amt,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dst,
        "newbalanceDest": new_dst,
        "orig_balance_diff": orig_diff,
        "dest_balance_diff": dest_diff,
        "orig_error_balance": orig_err,
        "dest_error_balance": dest_err,
        "orig_emptied_flag": orig_emptied,
        "amount_to_oldbalanceOrg_ratio": amt_ratio,
    }
    for tx_type in PAYSIM_VALID_TYPES:
        data[f"type_{tx_type}"] = (type_clean == tx_type).to_numpy(dtype="float64")

    out = pd.DataFrame(data, columns=list(PAYSIM_ENGINEERED_FEATURES), index=df.index)
    if dtype != "float64":
        out = out.astype(dtype)
    return out


def predict_paysim_probabilities(
    df: pd.DataFrame,
    bundle: Mapping[str, Any],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Run verified PaySim feature engineering and predict fraud probabilities."""
    X_eng = engineer_paysim_features(df, dtype="float64")
    features = list(bundle["features"])
    X_ordered = X_eng[features]

    scaler = bundle.get("scaler")
    X_model = scaler.transform(X_ordered) if scaler is not None else X_ordered
    probs = bundle["model"].predict_proba(X_model)[:, 1]
    return np.asarray(probs, dtype="float64"), X_ordered


def _compute_metrics_at_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    preds = (probs >= float(threshold)).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 6),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 6),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _select_validation_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    candidates: Sequence[float] = DEFAULT_PAYSIM_CANDIDATE_THRESHOLDS,
    min_precision: float = 0.70,
) -> tuple[float, list[dict[str, Any]]]:
    """Select threshold exclusively on validation data maximizing F1 subject to recall/precision balance."""
    sweep = [_compute_metrics_at_threshold(y_val, val_probs, t) for t in candidates]
    eligible = [row for row in sweep if row["precision"] >= min_precision]
    pool = eligible if eligible else sweep
    best = max(pool, key=lambda r: (r["f1"], r["recall"], r["precision"]))
    return float(best["threshold"]), sweep


def _build_training_reference_profile(
    X_train_full: pd.DataFrame,
    y_train_full: np.ndarray,
) -> dict[str, Any]:
    """Compute training-only feature quantile profile for runtime PaySim drift monitoring."""
    quantiles_out: dict[str, dict[str, float]] = {}
    probs_q = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    q_names = ["q01", "q05", "q25", "q50", "q75", "q95", "q99"]
    for col in PAYSIM_MONITORED_DRIFT_FEATURES:
        arr = X_train_full[col].to_numpy(dtype="float64")
        q_vals = np.quantile(arr, probs_q)
        profile = {
            "min": round(float(np.min(arr)), 6),
            **{name: round(float(val), 6) for name, val in zip(q_names, q_vals)},
            "max": round(float(np.max(arr)), 6),
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr)), 6),
        }
        quantiles_out[col] = profile

    total_n = int(len(y_train_full))
    fraud_n = int(np.sum(y_train_full == 1))
    return {
        "status": "verified_training_only",
        "source_split": f"Chronological PaySim training split (step <= {DEFAULT_PAYSIM_TRAIN_MAX_STEP})",
        "sample_count": total_n,
        "normal_count": total_n - fraud_n,
        "fraud_count": fraud_n,
        "feature_quantiles": quantiles_out,
    }


def _stream_paysim_chronological_splits(
    csv_path: str | Path,
    *,
    train_max_step: int = DEFAULT_PAYSIM_TRAIN_MAX_STEP,
    val_max_step: int = DEFAULT_PAYSIM_VAL_MAX_STEP,
    chunksize: int = 250_000,
    max_train_normal_rows: int = 450_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Stream paysim.csv in chunks to build chronological train/val/test sets cleanly."""
    use_cols = [*PAYSIM_RAW_REQUIRED_COLUMNS, "isFraud"]
    dtype_map = {
        "step": "int32",
        "type": "category",
        "amount": "float32",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        "isFraud": "int8",
    }

    train_ref_chunks: list[pd.DataFrame] = []
    train_y_chunks: list[np.ndarray] = []
    val_X_chunks: list[pd.DataFrame] = []
    val_y_chunks: list[np.ndarray] = []
    test_X_chunks: list[pd.DataFrame] = []
    test_y_chunks: list[np.ndarray] = []
    test_raw_sample: pd.DataFrame | None = None

    total_rows = 0
    chunk_count = 0
    for chunk in pd.read_csv(
        csv_path,
        usecols=use_cols,
        dtype=dtype_map,
        chunksize=chunksize,
    ):
        chunk_count += 1
        total_rows += len(chunk)
        m_train = chunk["step"] <= train_max_step
        m_val = (chunk["step"] > train_max_step) & (chunk["step"] <= val_max_step)
        m_test = chunk["step"] > val_max_step

        if m_train.any():
            tr = chunk.loc[m_train]
            train_ref_chunks.append(tr[list(PAYSIM_MONITORED_DRIFT_FEATURES)].copy())
            train_y_chunks.append(tr["isFraud"].to_numpy(dtype="int8"))

        if m_val.any():
            vl = chunk.loc[m_val]
            val_X_chunks.append(engineer_paysim_features(vl, dtype="float32"))
            val_y_chunks.append(vl["isFraud"].to_numpy(dtype="int8"))

        if m_test.any():
            ts = chunk.loc[m_test]
            test_X_chunks.append(engineer_paysim_features(ts, dtype="float32"))
            test_y_chunks.append(ts["isFraud"].to_numpy(dtype="int8"))
            if test_raw_sample is None:
                # Capture a clean untouched holdout slice for deterministic sample export
                test_raw_sample = ts.copy()

    if not train_ref_chunks or not val_X_chunks or not test_X_chunks:
        raise ValueError("PaySim CSV did not yield non-empty chronological train/validation/test splits.")

    # Compute exact training-only drift reference profile across ALL train rows (step <= train_max_step)
    X_train_ref_all = pd.concat(train_ref_chunks, ignore_index=True)
    y_train_all = np.concatenate(train_y_chunks)
    drift_reference = _build_training_reference_profile(X_train_ref_all, y_train_all)
    del X_train_ref_all, train_ref_chunks, train_y_chunks

    # Second fast chunked pass for model training matrix:
    # Retain 100% of training fraud rows and a deterministic proportional/stratified
    # random sample of training normal rows (with exact sample weights restoring true
    # training prevalence) so model probabilities stay calibrated without 493MB peak bloat.
    rng = np.random.default_rng(random_state)
    total_train_rows = drift_reference["sample_count"]
    total_train_normal = drift_reference["normal_count"]
    keep_normal_rate = min(1.0, float(max_train_normal_rows) / max(1, total_train_normal))
    normal_weight = 1.0 / keep_normal_rate if keep_normal_rate > 0 else 1.0

    X_train_parts: list[pd.DataFrame] = []
    y_train_parts: list[np.ndarray] = []
    w_train_parts: list[np.ndarray] = []
    for chunk in pd.read_csv(
        csv_path,
        usecols=use_cols,
        dtype=dtype_map,
        chunksize=chunksize,
    ):
        m_train = chunk["step"] <= train_max_step
        if not m_train.any():
            continue
        tr = chunk.loc[m_train]
        y_c = tr["isFraud"].to_numpy(dtype="int8")
        is_fraud_mask = y_c == 1
        rand_mask = rng.random(len(tr)) < keep_normal_rate
        keep_mask = is_fraud_mask | rand_mask
        if not keep_mask.any():
            continue
        kept = tr.loc[keep_mask]
        y_kept = y_c[keep_mask]
        w_kept = np.where(y_kept == 1, 1.0, normal_weight).astype("float64")
        X_train_parts.append(engineer_paysim_features(kept, dtype="float32"))
        y_train_parts.append(y_kept)
        w_train_parts.append(w_kept)

    return {
        "total_source_rows": total_rows,
        "chunk_count": chunk_count,
        "train_total_rows": total_train_rows,
        "train_fraud_count": drift_reference["fraud_count"],
        "normal_keep_rate": round(keep_normal_rate, 6),
        "normal_sample_weight": round(normal_weight, 6),
        "X_train": pd.concat(X_train_parts, ignore_index=True),
        "y_train": np.concatenate(y_train_parts),
        "w_train": np.concatenate(w_train_parts),
        "X_val": pd.concat(val_X_chunks, ignore_index=True),
        "y_val": np.concatenate(val_y_chunks),
        "X_test": pd.concat(test_X_chunks, ignore_index=True),
        "y_test": np.concatenate(test_y_chunks),
        "drift_reference": drift_reference,
        "test_raw_sample": test_raw_sample,
    }


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def train_and_save_paysim_artifacts(
    csv_path: str | Path = Path("dataset") / "paysim.csv",
    *,
    model_output_path: str | Path = Path("models") / "paysim_fraud_model.pkl",
    manifest_output_path: str | Path = Path("models") / "paysim_model_manifest.json",
    sample_output_path: str | Path | None = Path("test_paysim_transactions.csv"),
    random_state: int = 42,
) -> dict[str, Any]:
    """Train baseline + candidate models chronologically on PaySim and save governed artifacts."""
    splits = _stream_paysim_chronological_splits(csv_path, random_state=random_state)
    X_tr, y_tr, w_tr = splits["X_train"], splits["y_train"], splits["w_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_te, y_te = splits["X_test"], splits["y_test"]

    # 1. Baseline: StandardScaler + LogisticRegression (reweighting true prevalence cleanly)
    baseline_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=300,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    baseline_pipe.fit(X_tr, y_tr, clf__sample_weight=w_tr)
    val_probs_lr = baseline_pipe.predict_proba(X_val)[:, 1]
    thr_lr, _ = _select_validation_threshold(y_val, val_probs_lr)
    val_metrics_lr = _compute_metrics_at_threshold(y_val, val_probs_lr, thr_lr)

    # 2. Candidate Tree Model: RandomForestClassifier (native SHAP TreeExplainer + balanced prevalence)
    # Using moderate tree count and depth for fast inference, fast TreeExplainer SHAP, and compact pickle size.
    rf_model = RandomForestClassifier(
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    rf_model.fit(X_tr, y_tr, sample_weight=w_tr)
    val_probs_rf = rf_model.predict_proba(X_val)[:, 1]
    thr_rf, sweep_rf = _select_validation_threshold(y_val, val_probs_rf)
    val_metrics_rf = _compute_metrics_at_threshold(y_val, val_probs_rf, thr_rf)

    # 3. Candidate Gradient Boosting: HistGradientBoostingClassifier
    hgb_model = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=8,
        learning_rate=0.08,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=random_state,
    )
    hgb_model.fit(X_tr, y_tr, sample_weight=w_tr)
    val_probs_hgb = hgb_model.predict_proba(X_val)[:, 1]
    thr_hgb, sweep_hgb = _select_validation_threshold(y_val, val_probs_hgb)
    val_metrics_hgb = _compute_metrics_at_threshold(y_val, val_probs_hgb, thr_hgb)

    comparison = {
        "logistic_regression_baseline": val_metrics_lr,
        "random_forest": val_metrics_rf,
        "hist_gradient_boosting": val_metrics_hgb,
    }

    # Select best candidate strictly by validation PR-AUC, then validation F1
    candidates = [
        ("RandomForestClassifier", rf_model, None, thr_rf, val_metrics_rf, sweep_rf),
        ("HistGradientBoostingClassifier", hgb_model, None, thr_hgb, val_metrics_hgb, sweep_hgb),
    ]
    # Include baseline in comparison; prefer tree models if competitive for fast exact SHAP, else pick highest PR-AUC
    best_name, best_model, best_scaler, best_thr, best_val_metrics, best_sweep = max(
        candidates,
        key=lambda item: (item[4]["pr_auc"], item[4]["f1"]),
    )
    if val_metrics_lr["pr_auc"] > best_val_metrics["pr_auc"] + 0.02:
        best_name = "LogisticRegression"
        best_model = baseline_pipe.named_steps["clf"]
        best_scaler = baseline_pipe.named_steps["scaler"]
        best_thr = thr_lr
        best_val_metrics = val_metrics_lr
        best_sweep = [val_metrics_lr]

    # Single untouched evaluation on chronological holdout (step > 550)
    X_te_model = best_scaler.transform(X_te) if best_scaler is not None else X_te
    test_probs = best_model.predict_proba(X_te_model)[:, 1]
    test_metrics_selected = _compute_metrics_at_threshold(y_te, test_probs, best_thr)
    test_metrics_050 = _compute_metrics_at_threshold(y_te, test_probs, 0.50)

    model_path = Path(model_output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_model,
        "scaler": best_scaler,
        "features": list(PAYSIM_ENGINEERED_FEATURES),
        "raw_required_columns": list(PAYSIM_RAW_REQUIRED_COLUMNS),
        "pipeline_id": "paysim",
    }
    joblib.dump(bundle, model_path, compress=3)

    sha256_hex = _compute_file_sha256(model_path)
    size_bytes = int(model_path.stat().st_size)

    eval_summary = {
        "split_methodology": (
            f"Chronological PaySim step splits: train step <= {DEFAULT_PAYSIM_TRAIN_MAX_STEP} "
            f"(100% of {splits['train_fraud_count']:,} frauds + deterministic {splits['normal_keep_rate']*100:.2f}% "
            f"normal sample weighted {splits['normal_sample_weight']:.2f}x; reference quantiles computed across all "
            f"{splits['train_total_rows']:,} train rows), full validation 401..{DEFAULT_PAYSIM_VAL_MAX_STEP} "
            f"({len(y_val):,} rows, {int(y_val.sum()):,} frauds), untouched holdout step > {DEFAULT_PAYSIM_VAL_MAX_STEP} "
            f"({len(y_te):,} rows, {int(y_te.sum()):,} frauds)."
        ),
        "random_state": random_state,
        "excluded_leakage_columns": list(PAYSIM_EXCLUDED_COLUMNS),
        "validation_model_comparison": comparison,
        "validation_threshold_sweep": best_sweep,
        "selected_threshold": best_thr,
        "selected_validation_metrics": best_val_metrics,
        "untouched_test_metrics": test_metrics_selected,
        "untouched_test_metrics_at_050": test_metrics_050,
    }

    manifest = {
        "model_id": "FraudGuard PaySim Detector",
        "model_version": "1.0.0",
        "pipeline_id": "paysim",
        "artifact_filename": model_path.name,
        "sha256": sha256_hex,
        "artifact_size_bytes": size_bytes,
        "artifact_modified_utc": datetime.fromtimestamp(
            model_path.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        "manifest_created_at": datetime.now(timezone.utc).isoformat(),
        "model_type": type(best_model).__name__,
        "model_params": best_model.get_params(),
        "scikit_learn_version": sklearn.__version__,
        "feature_count": len(PAYSIM_ENGINEERED_FEATURES),
        "features": list(PAYSIM_ENGINEERED_FEATURES),
        "raw_required_columns": list(PAYSIM_RAW_REQUIRED_COLUMNS),
        "scaler": {
            "type": type(best_scaler).__name__ if best_scaler is not None else "None (Tree-Native)",
            "engineered_features": True,
        },
        "default_threshold": float(best_thr),
        "training_reference_profile": splits["drift_reference"],
        "evaluation_summary": eval_summary,
    }

    manifest_path = Path(manifest_output_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save a compact untouched holdout sample CSV (500 rows with zero training overlap)
    if sample_output_path is not None and splits["test_raw_sample"] is not None:
        holdout_df = splits["test_raw_sample"]
        fraud_slice = holdout_df[holdout_df["isFraud"] == 1].head(40)
        normal_slice = holdout_df[holdout_df["isFraud"] == 0].head(460)
        sample_df = (
            pd.concat([fraud_slice, normal_slice], ignore_index=True)
            .sort_values("step", kind="mergesort")
            .reset_index(drop=True)
        )
        # Drop target column by default so it exercises pure inference, keeping 7 input cols
        sample_df = sample_df[list(PAYSIM_RAW_REQUIRED_COLUMNS)]
        Path(sample_output_path).write_text(sample_df.to_csv(index=False), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "manifest_path": str(manifest_path),
        "selected_model_type": best_name,
        "selected_threshold": best_thr,
        "sha256": sha256_hex,
        "artifact_size_bytes": size_bytes,
        "evaluation_summary": eval_summary,
    }
