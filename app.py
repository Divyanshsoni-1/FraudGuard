"""FraudGuard – Animated Fintech Dashboard for Credit Card Fraud Detection."""

from pathlib import Path
import hashlib
import html
import io
import json
import math
import os
import numpy as np
import pandas as pd
import streamlit as st

from core.csv_security import dataframe_to_safe_csv_bytes
from core.data_quality import analyze_data_quality, analyze_target_distribution
from core.database import DEFAULT_DB_PATH, DatabaseError
from core.dataset_registry import (
    CREDITCARD_FEATURES,
    DEFAULT_PIPELINE_ID,
    DatasetPipelineSpec,
    detect_matching_pipeline_ids,
    get_pipeline_spec,
    list_dataset_pipelines,
    load_pipeline_artifacts,
    score_batch_with_pipeline,
)
from core.drift_monitoring import analyze_runtime_drift
from core.model_governance import (
    ModelVerificationError,
    load_verified_model_bundle,
)
from core.explainability import (
    ShapUnavailableError,
    compute_global_shap,
    create_tree_explainer,
    explain_transaction_shap,
    is_shap_available,
)
from core.monitoring import (
    ALERT_STATUSES,
    RESOLVED_STATUSES,
    compute_monitoring_kpis,
    filter_and_sort_alerts,
    sync_alerts_with_results,
    update_alert_status,
)
from core.pdf_report import (
    REPORT_SECTIONS,
    build_report_preview_summary,
    compute_batch_model_evaluation,
    generate_pdf_report,
    sanitize_pdf_filename,
)
from core.repository import FraudGuardRepository, sanitize_source_filename
from core.risk_scoring import explain_transaction_risk, score_transactions
from core.schema_compatibility import (
    build_upload_signature,
    inspect_uploaded_dataset,
)
from core.trend_analysis import (
    analyze_transaction_trends,
    detect_amount_column,
    detect_temporal_column,
    detect_transaction_type_column,
    extract_transaction_type_options,
    get_temporal_range_bounds,
)
from ui.charts import (
    build_alert_severity_chart,
    build_alert_status_chart,
    build_amount_trend_chart,
    build_amount_vs_probability_scatter,
    build_distribution_donut,
    build_feature_importance_chart,
    build_fraud_by_type_chart,
    build_fraud_rate_trend_chart,
    build_fraud_vs_normal_trend_chart,
    build_global_shap_chart,
    build_local_shap_chart,
    build_missing_values_chart,
    build_outlier_rates_chart,
    build_probability_chart,
    build_risk_category_chart,
    build_risk_category_trend_chart,
    build_risk_score_vs_probability_chart,
    build_target_imbalance_donut,
    build_transaction_feature_profile,
    build_volume_over_time_chart,
)
from ui.styles import get_global_css

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="FraudGuard | Intelligent Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODEL_PATH = BASE_DIR / "models" / "fraudguard_model.pkl"
MANIFEST_PATH = BASE_DIR / "models" / "model_manifest.json"
EXPECTED_MODEL_FEATURES: tuple[str, ...] = CREDITCARD_FEATURES

NAV_PAGES = [
    "Overview",
    "Analyse Transactions",
    "Data Quality",
    "Transaction Trend Analysis",
    "Fraud Monitoring Center",
    "Transaction History",
    "Model Performance",
    "Explainable AI",
    "PDF Reports & Analytics",
    "About FraudGuard",
]


# ---------------- STYLES ----------------

st.markdown(get_global_css(ASSETS_DIR), unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def _load_pipeline_cached(pipeline_id: str):
    """Verify manifest, SHA-256, size, feature schema, and sklearn compatibility for any registered pipeline."""
    return load_pipeline_artifacts(pipeline_id)


@st.cache_resource
def _load_governed_artifacts():
    """Verify and load the default Credit Card Random Forest model and manifest."""
    bundle_cc, verification_cc, _ = _load_pipeline_cached(DEFAULT_PIPELINE_ID)
    return bundle_cc, verification_cc


@st.cache_resource
def load_model():
    """Load the cryptographically verified Random Forest model, StandardScaler, and feature list."""
    verified_bundle, _ = _load_governed_artifacts()
    return verified_bundle


try:
    bundle, model_verification = _load_governed_artifacts()
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]
    for _gov_warn in model_verification.get("warnings", []):
        st.warning(f"Model runtime notice: {_gov_warn}")
except ModelVerificationError as exc:
    st.error(f"Model integrity verification failed: {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


def _extract_amount_baseline(
    target_scaler=None,
    *,
    manifest_data: dict | None = None,
    amount_field: str = "Amount",
) -> tuple[float, float] | None:
    """Safely extract training baseline (mean, scale/std) from scaler or verified manifest."""
    active_scaler = target_scaler if target_scaler is not None else scaler
    if active_scaler is not None:
        scaler_cols = list(getattr(active_scaler, "feature_names_in_", ["Time", "Amount"]))
        if amount_field in scaler_cols and hasattr(active_scaler, "mean_") and hasattr(active_scaler, "scale_"):
            idx = scaler_cols.index(amount_field)
            return float(active_scaler.mean_[idx]), float(active_scaler.scale_[idx])

    ref = (manifest_data or {}).get("training_reference_profile")
    if isinstance(ref, dict):
        qmap = ref.get("feature_quantiles", {})
        if isinstance(qmap, dict) and amount_field in qmap and isinstance(qmap[amount_field], dict):
            mean_val = qmap[amount_field].get("mean")
            std_val = qmap[amount_field].get("std")
            if mean_val is not None and std_val is not None and float(std_val) > 0:
                return float(mean_val), float(std_val)
    return None


AMOUNT_BASELINE = _extract_amount_baseline()
FEATURE_IMPORTANCE_MAP = (
    {col: float(imp) for col, imp in zip(features, model.feature_importances_)}
    if hasattr(model, "feature_importances_")
    else None
)
MANIFEST_DATA = model_verification.get("manifest") or {}
DEFAULT_PRODUCTION_THRESHOLD = float(MANIFEST_DATA.get("default_threshold", 0.30))


def _get_pipeline_runtime(pipeline_id: str | None = None) -> dict:
    """Resolve runtime artifacts, manifest, baseline, and spec for the active dataset pipeline."""
    resolved_id = str(pipeline_id or st.session_state.get("active_pipeline_id") or DEFAULT_PIPELINE_ID).strip().lower()
    if resolved_id == DEFAULT_PIPELINE_ID:
        spec = get_pipeline_spec(DEFAULT_PIPELINE_ID)
        return {
            "pipeline_id": DEFAULT_PIPELINE_ID,
            "spec": spec,
            "bundle": bundle,
            "verification": model_verification,
            "manifest": MANIFEST_DATA,
            "model": model,
            "scaler": scaler,
            "features": list(features),
            "amount_baseline": AMOUNT_BASELINE,
            "feature_importances": FEATURE_IMPORTANCE_MAP,
        }

    p_bundle, p_verif, p_spec = _load_pipeline_cached(resolved_id)
    p_model = p_bundle["model"]
    p_scaler = p_bundle.get("scaler")
    p_features = list(p_bundle["features"])
    p_manifest = p_verif.get("manifest") or {}
    p_imp = (
        {col: float(imp) for col, imp in zip(p_features, p_model.feature_importances_)}
        if hasattr(p_model, "feature_importances_")
        else None
    )
    return {
        "pipeline_id": resolved_id,
        "spec": p_spec,
        "bundle": p_bundle,
        "verification": p_verif,
        "manifest": p_manifest,
        "model": p_model,
        "scaler": p_scaler,
        "features": p_features,
        "amount_baseline": _extract_amount_baseline(
            p_scaler,
            manifest_data=p_manifest,
            amount_field=p_spec.amount_field,
        ),
        "feature_importances": p_imp,
    }


def _format_algorithm_label(model_type: str) -> str:
    if model_type == "RandomForestClassifier":
        return "Random Forest"
    if model_type == "HistGradientBoostingClassifier":
        return "HistGradientBoosting"
    return model_type


def _get_production_model_display_config(pipeline_id: str | None = None) -> dict:
    """Return verified production model configuration from manifest and loaded artifacts."""
    try:
        rt = _get_pipeline_runtime(pipeline_id)
    except Exception:
        rt = _get_pipeline_runtime(DEFAULT_PIPELINE_ID)
    manifest = rt["manifest"]
    spec = rt["spec"]
    active_model = rt["model"]
    active_scaler = rt["scaler"]
    model_type = str(manifest.get("model_type") or type(active_model).__name__)
    algorithm_label = _format_algorithm_label(model_type)
    scaler_meta = manifest.get("scaler")
    if isinstance(scaler_meta, dict) and scaler_meta.get("type"):
        preprocessing_label = str(scaler_meta.get("type"))
    elif active_scaler is not None:
        preprocessing_label = type(active_scaler).__name__
    else:
        preprocessing_label = spec.preprocessing_label
    feature_count = int(manifest.get("feature_count") or len(rt["features"]))
    return {
        "pipeline_id": rt["pipeline_id"],
        "pipeline_label": spec.display_name,
        "short_label": spec.short_label,
        "algorithm": algorithm_label,
        "preprocessing": preprocessing_label,
        "input_features": feature_count,
        "required_raw_columns": len(spec.required_raw_columns),
        "active_threshold": float(st.session_state.get("threshold", spec.default_threshold_fallback)),
    }


# ---------------- PERSISTENCE REPOSITORY ----------------


def _get_db_path() -> Path | str:
    env_path = os.environ.get("FRAUDGUARD_DB_PATH", "").strip()
    return env_path if env_path else DEFAULT_DB_PATH


def _get_repository() -> FraudGuardRepository | None:
    """Return initialized SQLite repository, safely suppressing internal DB details on failure."""
    try:
        return FraudGuardRepository(db_path=_get_db_path())
    except DatabaseError:
        st.session_state["persistence_notice"] = (
            "Local persistence storage is temporarily unavailable; operating in session-only mode."
        )
        return None


def _restore_persisted_history_if_needed() -> None:
    """Restore latest persisted compatible batch on fresh app startup/session."""
    if st.session_state.get("persisted_restored"):
        return
    st.session_state["persisted_restored"] = True
    if st.session_state.get("results") is not None:
        return
    repo = _get_repository()
    if repo is None:
        return
    try:
        restored = repo.load_latest_compatible_batch()
    except DatabaseError:
        st.session_state["persistence_notice"] = (
            "Unable to restore prior transaction history from local storage."
        )
        return
    if restored is None:
        return
    restored_dataset_type = str(restored["batch"].get("dataset_type") or DEFAULT_PIPELINE_ID).strip().lower()
    if restored_dataset_type in {s.pipeline_id for s in list_dataset_pipelines()}:
        st.session_state["active_pipeline_id"] = restored_dataset_type
    if restored["batch"].get("active_threshold") is not None:
        st.session_state["threshold"] = float(restored["batch"]["active_threshold"])
    st.session_state["results"] = restored["results_df"]
    st.session_state["alerts_df"] = restored["alerts_df"]
    st.session_state["alert_notes"] = restored.get("analyst_notes", {})
    st.session_state["active_batch_id"] = restored["batch"]["batch_id"]
    st.session_state["alerts_batch_fingerprint"] = f"persisted:{restored['batch']['batch_id']}"
    st.session_state["analyzed_filename"] = restored["batch"]["source_filename"]


# ---------------- SESSION STATE ----------------

def _init_session_state() -> None:
    defaults = {
        "results": None,
        "raw_data": None,
        "raw_probabilities": None,
        "risk_details": None,
        "alerts_df": None,
        "alerts_batch_fingerprint": None,
        "analyzed_filename": None,
        "active_batch_id": None,
        "alert_notes": {},
        "persisted_restored": False,
        "persistence_notice": None,
        "uploaded_df": None,
        "uploaded_filename": None,
        "uploaded_signature": None,
        "uploaded_compatibility": None,
        "tx_uploader_nonce": 0,
        "active_pipeline_id": DEFAULT_PIPELINE_ID,
        "pipeline_auto_notice": None,
        "threshold": DEFAULT_PRODUCTION_THRESHOLD,
        "active_page": "Overview",
        "about_focus": "About FraudGuard",
        "dq_report": None,
        "dq_filename": None,
        "dq_df": None,
        "dq_signature": None,
        "dq_target_column": None,
        "dq_target_source": "none",
        "dq_target_nonce": 0,
        "drift_report": None,
        "_scroll_top": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    _restore_persisted_history_if_needed()


NO_TARGET_OPTION = "None (Skip Target Analysis)"


def _clear_prediction_state() -> None:
    """Clear all ML prediction, risk scoring, monitoring, and batch provenance state."""
    st.session_state["results"] = None
    st.session_state["raw_data"] = None
    st.session_state["raw_probabilities"] = None
    st.session_state["risk_details"] = None
    st.session_state["alerts_df"] = None
    st.session_state["alerts_batch_fingerprint"] = None
    st.session_state["analyzed_filename"] = None
    st.session_state["active_batch_id"] = None
    st.session_state["alert_notes"] = {}
    st.session_state["persisted_restored"] = True


def _clear_upload_and_dq_state() -> None:
    """Clear uploaded DataFrame, schema compatibility, drift, and Data Quality state."""
    st.session_state["uploaded_df"] = None
    st.session_state["uploaded_filename"] = None
    st.session_state["uploaded_signature"] = None
    st.session_state["uploaded_compatibility"] = None
    st.session_state["dq_report"] = None
    st.session_state["dq_filename"] = None
    st.session_state["dq_df"] = None
    st.session_state["dq_signature"] = None
    st.session_state["dq_target_column"] = None
    st.session_state["dq_target_source"] = "none"
    st.session_state["dq_target_nonce"] = int(st.session_state.get("dq_target_nonce", 0)) + 1
    st.session_state["drift_report"] = None


def _reset_all_dataset_state() -> None:
    """Clear uploaded dataset, Universal Data Quality state, target selection, and all ML downstream outputs."""
    _clear_prediction_state()
    _clear_upload_and_dq_state()
    st.session_state["pipeline_auto_notice"] = None


def _switch_active_pipeline(new_pipeline_id: str, *, clear_notice: bool = True) -> None:
    """Switch the active fraud detection pipeline without mixing feature spaces or predictions."""
    rt = _get_pipeline_runtime(new_pipeline_id)
    spec = rt["spec"]
    st.session_state["active_pipeline_id"] = rt["pipeline_id"]
    st.session_state["threshold"] = float(rt["manifest"].get("default_threshold", spec.default_threshold_fallback))
    if clear_notice:
        st.session_state["pipeline_auto_notice"] = None
    _clear_prediction_state()

    uploaded_df = st.session_state.get("uploaded_df")
    uploaded_filename = st.session_state.get("uploaded_filename")
    if uploaded_df is not None and uploaded_filename is not None:
        compat = inspect_uploaded_dataset(
            uploaded_df,
            uploaded_filename,
            spec.required_raw_columns,
            categorical_features=spec.categorical_columns,
            pipeline_id=spec.pipeline_id,
            pipeline_label=spec.display_name,
        )
        st.session_state["uploaded_compatibility"] = compat
        st.session_state["drift_report"] = (
            analyze_runtime_drift(
                uploaded_df,
                manifest=rt["manifest"],
                monitored_features=spec.monitored_drift_features,
            )
            if compat["schema_compatible"] and not uploaded_df.empty
            else None
        )
    else:
        st.session_state["uploaded_compatibility"] = None
        st.session_state["drift_report"] = None


def _get_active_dataset_context() -> dict:
    """Return a single centralized snapshot of the active dataset and analysis state across all pages."""
    uploaded_df = st.session_state.get("uploaded_df")
    compat = st.session_state.get("uploaded_compatibility")
    results = st.session_state.get("results")
    raw_data = st.session_state.get("raw_data")
    batch_id = st.session_state.get("active_batch_id")
    active_pid = str(st.session_state.get("active_pipeline_id") or DEFAULT_PIPELINE_ID)
    try:
        spec = get_pipeline_spec(active_pid)
    except ValueError:
        spec = get_pipeline_spec(DEFAULT_PIPELINE_ID)
        active_pid = spec.pipeline_id
    scored = results is not None and not results.empty
    has_raw_features = raw_data is not None and not raw_data.empty

    if uploaded_df is not None and compat is not None:
        compat_desc = (
            f"Compatible ({spec.short_label} · {len(spec.required_raw_columns)}/{len(spec.required_raw_columns)})"
            if compat.get("schema_compatible")
            else "Incompatible (Universal Analysis Only)"
        )
        return {
            "mode": "active_upload",
            "pipeline_id": active_pid,
            "pipeline_label": spec.display_name,
            "short_label": spec.short_label,
            "filename": str(compat.get("dataset_name") or st.session_state.get("uploaded_filename") or "Uploaded Dataset"),
            "batch_id": str(batch_id) if batch_id else ("Pending Scoring" if compat.get("ml_ready") else "Universal DQ Only"),
            "row_count": int(compat.get("total_rows", len(uploaded_df))),
            "column_count": int(compat.get("total_columns", len(uploaded_df.columns))),
            "schema_compatible": bool(compat.get("schema_compatible", False)),
            "ml_ready": bool(compat.get("ml_ready", False)),
            "compat_label": compat_desc,
            "scored": scored,
            "has_raw_features": has_raw_features,
        }

    if scored:
        return {
            "mode": "restored_history",
            "pipeline_id": active_pid,
            "pipeline_label": spec.display_name,
            "short_label": spec.short_label,
            "filename": str(st.session_state.get("analyzed_filename") or "Restored Historical Batch"),
            "batch_id": str(batch_id or "Historical Batch"),
            "row_count": int(len(results)),
            "column_count": None,
            "schema_compatible": True,
            "ml_ready": False,
            "compat_label": f"Restored SQLite Batch ({spec.short_label} · Privacy Mode)",
            "scored": True,
            "has_raw_features": False,
        }

    return {
        "mode": "empty",
        "pipeline_id": active_pid,
        "pipeline_label": spec.display_name,
        "short_label": spec.short_label,
        "filename": None,
        "batch_id": None,
        "row_count": 0,
        "column_count": None,
        "schema_compatible": False,
        "ml_ready": False,
        "compat_label": "No Active Dataset",
        "scored": False,
        "has_raw_features": False,
    }


def _render_active_dataset_banner() -> dict:
    """Render a consistent read-only banner showing the centralized active dataset context."""
    ctx = _get_active_dataset_context()
    if ctx["mode"] == "empty":
        return ctx

    dims = (
        f"{ctx['row_count']:,} rows × {ctx['column_count']:,} cols"
        if ctx["column_count"] is not None
        else f"{ctx['row_count']:,} rows"
    )
    if ctx["mode"] == "restored_history":
        sync_label = "Persisted Summary Restored (Raw Transaction Inputs Not Stored)"
    elif not ctx["schema_compatible"]:
        sync_label = "Universal Data Quality Active · ML Scoring Disabled"
    elif ctx["scored"]:
        sync_label = "Scored · Predictions, Risk, Drift & SHAP Synchronized"
    else:
        sync_label = "Uploaded · Ready to Run Analyze Transactions"

    st.markdown(
        f"""
        <div class="fg-hero-meta" style="margin-bottom:0.85rem;padding:0.55rem 0.9rem;border-radius:10px;border:1px solid rgba(255,255,255,0.08);background:rgba(15,17,26,0.55);">
            <div>Pipeline: <span>{html.escape(ctx['short_label'])}</span></div>
            <div>Active Dataset: <span>{html.escape(str(ctx['filename']))}</span></div>
            <div>Batch ID: <span>{html.escape(str(ctx['batch_id']))}</span></div>
            <div>Rows: <span>{html.escape(dims)}</span></div>
            <div>Schema: <span>{html.escape(ctx['compat_label'])}</span></div>
            <div>State: <span>{html.escape(sync_label)}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return ctx


def _initialize_dq_state(df: pd.DataFrame, filename: str, signature: str) -> dict:
    """Run Universal Data Quality with auto target detection and reset prior target selection."""
    report = analyze_data_quality(df)
    target_info = report.get("target_imbalance", {})
    st.session_state["dq_report"] = report
    st.session_state["dq_filename"] = filename
    st.session_state["dq_df"] = df
    st.session_state["dq_signature"] = signature
    st.session_state["dq_target_column"] = target_info.get("target_column")
    st.session_state["dq_target_source"] = target_info.get("selection_source", "none")
    st.session_state["dq_target_nonce"] = int(st.session_state.get("dq_target_nonce", 0)) + 1
    return report


def _apply_target_selection(active_df: pd.DataFrame | None, selected_option: str) -> None:
    """Update target distribution diagnostics when the user selects or skips a target column."""
    chosen_col = None if selected_option == NO_TARGET_OPTION else selected_option
    source = "none" if chosen_col is None else "manual"
    st.session_state["dq_target_column"] = chosen_col
    st.session_state["dq_target_source"] = source

    if active_df is not None and st.session_state.get("dq_report") is not None:
        target_info = analyze_target_distribution(
            active_df,
            target_column=chosen_col,
            selection_source=source,
        )
        updated_report = dict(st.session_state["dq_report"])
        updated_report["target_imbalance"] = target_info
        st.session_state["dq_report"] = updated_report


def _on_target_selector_change(widget_key: str, active_df: pd.DataFrame | None) -> None:
    """Sync target column selection immediately when dropdown value changes."""
    selected = st.session_state.get(widget_key, NO_TARGET_OPTION)
    _apply_target_selection(active_df, str(selected))


_init_session_state()


# ---------------- HELPERS ----------------

def _navigate_to(page: str, about_focus: str | None = None) -> None:
    """Switch active dashboard page while preserving uploaded data and results."""
    st.session_state["active_page"] = page
    if about_focus is not None:
        st.session_state["about_focus"] = about_focus
    st.session_state["_scroll_top"] = True


def _build_results_dataframe(
    raw_data: pd.DataFrame,
    probabilities,
    threshold: float,
    risk_details: pd.DataFrame | None = None,
    pipeline_id: str | None = None,
) -> pd.DataFrame:
    """Construct prediction results DataFrame preserving Prediction, Risk Level, and Risk Score."""
    predictions = (probabilities >= threshold).astype(int)
    results = raw_data.copy()
    results.insert(0, "Transaction ID", range(1, len(raw_data) + 1))
    results["Prediction"] = ["Fraud" if p == 1 else "Normal" for p in predictions]
    results["Fraud Probability (%)"] = (probabilities * 100).round(2)
    # Preserve existing 3-tier Risk Level for backward compatibility.
    results["Risk Level"] = results["Fraud Probability (%)"].apply(
        lambda x: "High" if x >= 75 else "Medium" if x >= 30 else "Low"
    )

    if risk_details is None:
        rt = _get_pipeline_runtime(pipeline_id)
        risk_details = score_transactions(
            raw_data,
            probabilities,
            expected_features=rt["features"],
            feature_importances=rt["feature_importances"],
            amount_baseline=rt["amount_baseline"],
        )

    for col in [
        "Risk Score (0-100)",
        "Risk Category",
        "Indicator Score",
        "Active Indicators",
        "Unavailable Indicators",
        "Amount Baseline Source",
        "Risk Factors",
    ]:
        results[col] = risk_details[col].to_numpy()

    return results


def _sync_results_alert_status(
    results_df: pd.DataFrame | None,
    alerts_df: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Ensure results_df reflects current Alert Status values per Transaction ID."""
    if results_df is None or results_df.empty:
        return results_df
    updated = results_df.copy()
    status_map: dict[int, str] = {}
    if alerts_df is not None and not alerts_df.empty:
        status_map = {
            int(r["Transaction ID"]): str(r["Alert Status"])
            for _, r in alerts_df.iterrows()
        }
    updated["Alert Status"] = [
        status_map.get(int(tx_id), "None") for tx_id in updated["Transaction ID"]
    ]
    return updated


def _persist_compatible_batch(
    results_df: pd.DataFrame,
    alerts_df: pd.DataFrame | None,
    *,
    filename: str | None,
    fingerprint: str,
    threshold: float,
    batch_id: str | None = None,
    pipeline_id: str | None = None,
) -> None:
    """Persist compatible batch predictions and alerts to SQLite safely."""
    repo = _get_repository()
    if repo is None:
        return
    rt = _get_pipeline_runtime(pipeline_id)
    rt_manifest = rt["manifest"]
    try:
        saved = repo.save_analysis_batch(
            results_df=results_df,
            alerts_df=alerts_df,
            source_filename=filename,
            dataset_fingerprint=fingerprint,
            active_threshold=float(threshold),
            model_id=str(rt_manifest.get("model_id") or rt["spec"].display_name),
            model_version=str(rt_manifest.get("model_version") or "1.0.0"),
            model_artifact_hash=str(rt_manifest.get("sha256") or ""),
            batch_id=batch_id,
            dataset_type=rt["pipeline_id"],
        )
        st.session_state["active_batch_id"] = saved["batch_id"]
        st.session_state["persistence_notice"] = None
    except DatabaseError:
        st.session_state["persistence_notice"] = (
            "Analysis completed in memory, but saving to local persistence storage failed."
        )


def _sync_threshold(new_threshold: float) -> None:
    """Update threshold and recompute Prediction only; Risk Score and Risk Category remain invariant."""
    st.session_state["threshold"] = float(new_threshold)
    if (
        st.session_state["raw_data"] is not None
        and st.session_state["raw_probabilities"] is not None
    ):
        active_pid = str(st.session_state.get("active_pipeline_id") or DEFAULT_PIPELINE_ID)
        rt = _get_pipeline_runtime(active_pid)
        if st.session_state.get("risk_details") is None:
            st.session_state["risk_details"] = score_transactions(
                st.session_state["raw_data"],
                st.session_state["raw_probabilities"],
                expected_features=rt["features"],
                feature_importances=rt["feature_importances"],
                amount_baseline=rt["amount_baseline"],
            )
        updated_results = _build_results_dataframe(
            st.session_state["raw_data"],
            st.session_state["raw_probabilities"],
            st.session_state["threshold"],
            risk_details=st.session_state["risk_details"],
            pipeline_id=active_pid,
        )
        if st.session_state.get("alerts_df") is not None:
            st.session_state["alerts_df"] = sync_alerts_with_results(
                updated_results,
                existing_alerts=st.session_state["alerts_df"],
            )
        updated_results = _sync_results_alert_status(
            updated_results,
            st.session_state.get("alerts_df"),
        )
        st.session_state["results"] = updated_results
        if st.session_state.get("active_batch_id"):
            fp = st.session_state.get("uploaded_signature") or _fingerprint_dataframe(st.session_state["raw_data"])
            _persist_compatible_batch(
                updated_results,
                st.session_state.get("alerts_df"),
                filename=st.session_state.get("analyzed_filename"),
                fingerprint=str(fp),
                threshold=st.session_state["threshold"],
                batch_id=st.session_state["active_batch_id"],
                pipeline_id=active_pid,
            )


def _on_threshold_slider_change() -> None:
    """Sync threshold state immediately when the threshold slider moves."""
    _sync_threshold(float(st.session_state["threshold_slider"]))


def _compute_summary(results: pd.DataFrame | None) -> tuple[int, int, int, float]:
    """Return (total, fraud, normal, fraud_rate) from current results."""
    if results is None or results.empty:
        return 0, 0, 0, 0.0
    total = len(results)
    fraud = int((results["Prediction"] == "Fraud").sum())
    normal = int((results["Prediction"] == "Normal").sum())
    fraud_rate = (fraud / total * 100.0) if total > 0 else 0.0
    return total, fraud, normal, fraud_rate


def _render_section_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="fg-section-head">
            <div class="fg-section-kicker">{html.escape(kicker)}</div>
            <h2 class="fg-section-title">{html.escape(title)}</h2>
            <div class="fg-section-desc">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _maybe_scroll_to_top() -> None:
    """Smoothly scroll main viewport to top after cross-page navigation clicks."""
    if st.session_state.pop("_scroll_top", False):
        st.html(
            """
            <script>
            try {
                const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
                const target = document.querySelector('[data-testid="stAppViewContainer"]') || window;
                target.scrollTo({ top: 0, behavior: reduceMotion ? 'auto' : 'smooth' });
            } catch (e) {}
            </script>
            """,
            unsafe_allow_javascript=True,
        )


# ---------------- TOP NAVIGATION BAR ----------------

def render_navbar() -> None:
    """Render responsive top glassmorphic navigation bar."""
    with st.container(key="top_navbar"):
        st.markdown(
            f"""
            <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.75rem;margin-bottom:0.6rem;">
                <div class="fg-brand-wrap" style="height:auto;">
                    <div class="fg-brand-icon" aria-hidden="true">
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                            <path d="m9 12 2 2 4-4"/>
                        </svg>
                    </div>
                    <span class="fg-brand-name">FraudGuard</span>
                </div>
                <div style="display:flex;align-items:center;font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#A1A1AA;">
                    <span>Threshold: {st.session_state['threshold']:.2f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active = st.session_state["active_page"]
        row1_cols = st.columns([0.76, 1.30, 0.90, 1.56, 1.38])
        for idx in range(5):
            page_name = NAV_PAGES[idx]
            with row1_cols[idx]:
                st.button(
                    page_name,
                    key=f"nav_btn_{idx}",
                    type="primary" if active == page_name else "secondary",
                    width="stretch",
                    on_click=_navigate_to,
                    args=(page_name,),
                )
        row2_cols = st.columns([1.30, 1.24, 1.04, 1.44, 1.14])
        for idx in range(5, len(NAV_PAGES)):
            page_name = NAV_PAGES[idx]
            with row2_cols[idx - 5]:
                st.button(
                    page_name,
                    key=f"nav_btn_{idx}",
                    type="primary" if active == page_name else "secondary",
                    width="stretch",
                    on_click=_navigate_to,
                    args=(page_name,),
                )


def render_sidebar() -> None:
    """Provide compact synchronized sidebar navigation and active threshold readout."""
    prod_cfg = _get_production_model_display_config()
    with st.sidebar:
        st.markdown("### FraudGuard")
        st.caption(f"Pipeline: {prod_cfg['short_label']}")
        st.caption(f"Algorithm: {prod_cfg['algorithm']}")
        st.caption(f"Threshold: {prod_cfg['active_threshold']:.2f}")
        st.divider()
        for page_name in NAV_PAGES:
            st.button(
                page_name,
                key=f"side_nav_{page_name}",
                type="primary" if st.session_state["active_page"] == page_name else "secondary",
                width="stretch",
                on_click=_navigate_to,
                args=(page_name,),
            )


# ---------------- SECTION RENDERERS ----------------

def _to_json_safe(obj):
    """Recursively convert NumPy/non-finite values into strict RFC-8259 JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    return obj


def _build_dq_column_table(report: dict) -> pd.DataFrame:
    """Build a unified column-wise quality summary DataFrame from analyze_data_quality output."""
    empty_set = set(report["empty_columns"])
    const_set = set(report["constant_columns"])
    neg_info = report["negative_value_columns"]
    iqr_info = report["iqr_outliers"]
    missing_info = report["missing_values"]

    rows = []
    for col, dtype in report["column_dtypes"].items():
        m = missing_info.get(col, {})
        n = neg_info.get(col, {})
        o = iqr_info.get(col, {})
        rows.append(
            {
                "Column": col,
                "Data Type": dtype,
                "Missing Count": m.get("missing_count", 0),
                "Missing (%)": m.get("missing_percentage", 0.0),
                "Empty": col in empty_set,
                "Constant": col in const_set,
                "Negative Count": n.get("negative_count", 0),
                "Negative (%)": n.get("negative_percentage", 0.0),
                "Min Value": n.get("min_value"),
                "IQR Outlier Count": o.get("outlier_count", 0),
                "IQR Outlier (%)": o.get("outlier_percentage", 0.0),
                "Q1": o.get("q1"),
                "Q3": o.get("q3"),
                "IQR": o.get("iqr"),
                "Lower Bound": o.get("lower_bound"),
                "Upper Bound": o.get("upper_bound"),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Column",
            "Data Type",
            "Missing Count",
            "Missing (%)",
            "Empty",
            "Constant",
            "Negative Count",
            "Negative (%)",
            "Min Value",
            "IQR Outlier Count",
            "IQR Outlier (%)",
            "Q1",
            "Q3",
            "IQR",
            "Lower Bound",
            "Upper Bound",
        ],
    )


def _render_target_distribution_section(
    report: dict,
    active_df: pd.DataFrame | None,
    key_prefix: str,
) -> None:
    """Render configurable target-column selector and fraud/general/skipped distribution diagnostics."""
    st.subheader("Target Class Distribution & Imbalance")

    target = report.get("target_imbalance", {})
    nonce = int(st.session_state.get("dq_target_nonce", 0))
    widget_key = f"{key_prefix}_target_selector_{nonce}"

    available_cols = [str(col) for col in active_df.columns] if active_df is not None else []
    if not available_cols and target.get("target_column"):
        available_cols = [str(target["target_column"])]

    options = [NO_TARGET_OPTION, *available_cols]
    current_col = st.session_state.get("dq_target_column")
    if current_col is None and target.get("detected") and target.get("target_column") in available_cols:
        if st.session_state.get("dq_target_source") != "none":
            current_col = target.get("target_column")

    default_option = current_col if current_col in available_cols else NO_TARGET_OPTION
    default_idx = options.index(default_option)

    ctrl_left, ctrl_right = st.columns([1.4, 1.8])
    with ctrl_left:
        st.selectbox(
            "Target Column (Auto-Detected or Manual)",
            options=options,
            index=default_idx,
            key=widget_key,
            disabled=active_df is None or len(available_cols) == 0,
            on_change=_on_target_selector_change,
            args=(widget_key, active_df),
            help=(
                "Auto-detects common fraud (Class, isFraud, fraud, is_fraud) and general classification "
                "targets (Churn, target, label, outcome, Exited, Survived), or lets you select any column manually."
            ),
        )

    # Refresh target reference in case on_change updated dq_report
    report = st.session_state.get("dq_report") or report
    target = report.get("target_imbalance", {})
    analysis_type = target.get("analysis_type") or ("none" if not target.get("detected") else "general")
    analysis_label = target.get("analysis_label") or (
        "No Target Selected" if analysis_type == "none" else "General Classification Target Analysis"
    )
    source_tag = (
        "Auto-detected"
        if target.get("selection_source") == "auto_detected"
        else "Manually selected"
        if target.get("selection_source") == "manual"
        else "Skipped"
    )

    with ctrl_right:
        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        if analysis_type == "fraud":
            st.info(
                f"**{analysis_label}** ({source_tag}) — `{target['target_column']}` matches a recognized fraud label column."
            )
        elif analysis_type == "general":
            st.info(
                f"**{analysis_label}** ({source_tag}) — `{target['target_column']}` is evaluated as a general "
                "classification target (never assumed to represent fraud)."
            )
        else:
            st.info(
                "**No Target Selected** — No supported fraud (`Class`, `isFraud`, `fraud`, `is_fraud`, `fraud_bool`) or general "
                "classification (`Churn`, `target`, `label`, `outcome`, `Exited`, `Survived`) target column was found or selected. "
                "Target imbalance analysis is skipped."
            )

    if not target.get("detected"):
        return

    if not target.get("class_distribution"):
        st.warning(
            f"Target column '{target['target_column']}' contains no non-null values "
            f"({target.get('missing_count', 0):,} missing). Class distribution cannot be computed."
        )
        return

    if int(target.get("missing_count", 0)) > 0:
        st.caption(
            f"Excluded {target['missing_count']:,} missing (`NaN`) target values; percentages reflect "
            f"{target.get('non_null_count', 0):,} non-null records."
        )

    if target.get("high_cardinality"):
        st.warning(
            f"High-cardinality column selected (`{target['target_column']}` has "
            f"{target['unique_class_count']:,} unique values). It may be an identifier or continuous numeric feature "
            "rather than a discrete classification target."
        )

    t_left, t_right = st.columns([1.25, 1.0])
    with t_left:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Target Column", str(target["target_column"]))
        t2.metric("Unique Classes", f"{target.get('unique_class_count', len(target['class_distribution'])):,}")
        t3.metric(
            "Minority Share",
            f"{target['minority_percentage']:.2f}%" if target["minority_percentage"] is not None else "N/A",
        )
        t4.metric(
            "Imbalance Ratio",
            f"{target['imbalance_ratio']}:1" if target["imbalance_ratio"] is not None else "N/A",
        )

        status_text = target.get("imbalance_status") or ("Imbalanced" if target.get("is_imbalanced") else "Balanced")
        st.caption(f"**Imbalance Status:** {status_text} · **Analysis Scope:** {analysis_label}")

        dist_df = pd.DataFrame(
            [
                {
                    "Class": cls,
                    "Count": info["count"],
                    "Percentage (%)": info["percentage"],
                }
                for cls, info in target["class_distribution"].items()
            ]
        )
        if target.get("classes_truncated"):
            st.caption(f"Showing top {len(dist_df):,} classes out of {target['unique_class_count']:,} unique values.")
        st.dataframe(dist_df, width="stretch", hide_index=True)

    with t_right:
        with st.container(border=True):
            st.markdown("#### Class Distribution")
            chart_dist = target.get("chart_distribution") or target["class_distribution"]
            st.plotly_chart(
                build_target_imbalance_donut(chart_dist),
                key=f"{key_prefix}_target_donut_{nonce}_{target['target_column']}",
                width="stretch",
                config={"displayModeBar": False},
            )


def render_data_quality() -> None:
    """Render Universal Data Quality diagnostics from the centralized active dataset."""
    _render_section_header(
        "Dataset Diagnostics",
        "Data Quality",
        "Inspect structural health, missingness, duplicates, outliers, and configurable target balance on the active dataset.",
    )
    ctx = _render_active_dataset_banner()

    uploaded_df = st.session_state.get("uploaded_df")
    if uploaded_df is not None and st.session_state.get("dq_report") is None:
        _initialize_dq_state(
            uploaded_df,
            str(st.session_state.get("uploaded_filename") or "Uploaded CSV"),
            str(st.session_state.get("uploaded_signature") or ""),
        )

    report = st.session_state["dq_report"]
    if report is None:
        if ctx["mode"] == "restored_history":
            st.info(
                f"Historical batch **{ctx['filename']}** (`{ctx['batch_id']}`) was restored from SQLite in privacy mode "
                "(raw CSV columns are not persisted). Upload a CSV on **Analyse Transactions** to inspect full structural "
                "Data Quality diagnostics."
            )
        else:
            st.markdown(
                """
                <div class="fg-animated-border">
                    <h4 style="margin:0 0 0.4rem 0;">No Active Dataset Uploaded</h4>
                    <p style="margin:0;color:#A1A1AA;line-height:1.6;">
                        Upload any CSV file on <strong>Analyse Transactions</strong> to inspect dataset completeness,
                        duplicate rows, constant or empty columns, negative numeric values, IQR outliers, column types,
                        and configurable target class balance across the entire dashboard.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.button(
            "Go to Analyse Transactions  →",
            key="dq_goto_analyse",
            type="primary",
            on_click=_navigate_to,
            args=("Analyse Transactions",),
        )
        return

    filename = st.session_state.get("dq_filename") or st.session_state.get("uploaded_filename") or "Uploaded CSV"
    if report["is_empty"]:
        st.warning(
            f"'{filename}' contains {report['total_rows']} rows and {report['total_columns']} columns. "
            "Add transaction records to evaluate statistical quality metrics."
        )
    else:
        st.success(f"Quality analysis complete for {filename} ({report['total_rows']:,} rows, {report['total_columns']:,} columns).")

    # Primary KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Data Quality Score", f"{report['data_quality_score']:.2f}/100")
    k2.metric("Total Rows", f"{report['total_rows']:,}")
    k3.metric("Total Columns", f"{report['total_columns']:,}")
    k4.metric(
        "Missing Cells",
        f"{report['total_missing_cells']:,} ({report['overall_missing_percentage']:.2f}%)",
    )
    k5.metric(
        "Duplicate Rows",
        f"{report['duplicate_rows']:,} ({report['duplicate_percentage']:.2f}%)",
    )

    st.caption(report["score_disclaimer"])

    # Score Penalty Breakdown & Structural Flags
    b_left, b_right = st.columns([1.15, 1.0])
    with b_left:
        breakdown = report["quality_score_breakdown"]
        with st.container(border=True):
            st.markdown("#### Quality Score Breakdown")
            st.caption("Points deducted from a 100-point structural baseline:")
            breakdown_df = pd.DataFrame(
                [
                    {"Component": "Missingness Penalty (max 35)", "Points Deducted": breakdown["missing_penalty"]},
                    {"Component": "Duplicate Rows Penalty (max 20)", "Points Deducted": breakdown["duplicate_penalty"]},
                    {"Component": "Empty Columns Penalty (max 20)", "Points Deducted": breakdown["empty_columns_penalty"]},
                    {"Component": "Constant Columns Penalty (max 15)", "Points Deducted": breakdown["constant_columns_penalty"]},
                    {"Component": "IQR Outlier Penalty (max 10)", "Points Deducted": breakdown["outlier_penalty"]},
                ]
            )
            st.dataframe(breakdown_df, width="stretch", hide_index=True)

    with b_right:
        empty_cols_txt = ", ".join(report["empty_columns"]) if report["empty_columns"] else "None detected"
        const_cols_txt = ", ".join(report["constant_columns"]) if report["constant_columns"] else "None detected"
        st.markdown(
            f"""
            <div class="fg-glass-card">
                <h4 style="margin-top:0;">Structural Column Flags</h4>
                <div style="margin-bottom:0.85rem;">
                    <div style="font-size:0.75rem;color:#71717A;text-transform:uppercase;letter-spacing:0.05em;">
                        Empty Columns ({len(report['empty_columns'])})
                    </div>
                    <div style="color:#F4F4F5;font-family:'JetBrains Mono',monospace;font-size:0.86rem;margin-top:0.2rem;">
                        {html.escape(empty_cols_txt)}
                    </div>
                </div>
                <div>
                    <div style="font-size:0.75rem;color:#71717A;text-transform:uppercase;letter-spacing:0.05em;">
                        Constant Columns ({len(report['constant_columns'])})
                    </div>
                    <div style="color:#F4F4F5;font-family:'JetBrains Mono',monospace;font-size:0.86rem;margin-top:0.2rem;">
                        {html.escape(const_cols_txt)}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # Column-Wise Quality & Data Types Table + Missing Values Chart
    col_table = _build_dq_column_table(report)
    has_missing = any(v["missing_count"] > 0 for v in report["missing_values"].values())

    if has_missing:
        m_left, m_right = st.columns([1.35, 1.0])
        with m_left:
            st.subheader("Column Data Types & Quality Summary")
            st.dataframe(
                col_table[
                    [
                        "Column",
                        "Data Type",
                        "Missing Count",
                        "Missing (%)",
                        "Empty",
                        "Constant",
                        "Negative Count",
                        "IQR Outlier Count",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        with m_right:
            with st.container(border=True):
                st.markdown("#### Missing Values by Column (%)")
                st.plotly_chart(
                    build_missing_values_chart(report["missing_values"]),
                    width="stretch",
                    config={"displayModeBar": False},
                )
    else:
        st.subheader("Column Data Types & Quality Summary")
        if col_table.empty:
            st.info("No columns available to display for this dataset.")
        else:
            st.dataframe(
                col_table[
                    [
                        "Column",
                        "Data Type",
                        "Missing Count",
                        "Missing (%)",
                        "Empty",
                        "Constant",
                        "Negative Count",
                        "IQR Outlier Count",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

    st.divider()

    # Negative Values & IQR Outliers
    neg_col, out_col = st.columns([1.0, 1.35])
    with neg_col:
        st.subheader("Negative Value Analysis")
        if report["negative_value_columns"]:
            neg_df = pd.DataFrame(
                [
                    {
                        "Column": col,
                        "Negative Count": info["negative_count"],
                        "Negative (%)": info["negative_percentage"],
                        "Min Value": info["min_value"],
                    }
                    for col, info in report["negative_value_columns"].items()
                ]
            ).sort_values("Negative Count", ascending=False)
            st.dataframe(neg_df, width="stretch", hide_index=True)
        else:
            st.info("No negative values detected across numeric columns.")

    with out_col:
        st.subheader("IQR Outlier Analysis")
        outliers_with_hits = {
            k: v for k, v in report["iqr_outliers"].items() if v["outlier_count"] > 0
        }
        if outliers_with_hits:
            with st.container(border=True):
                st.markdown("#### Top Columns by IQR Outlier Rate (%)")
                st.plotly_chart(
                    build_outlier_rates_chart(report["iqr_outliers"]),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        elif report["iqr_outliers"]:
            st.info("No potential IQR outliers detected in numeric columns.")
        else:
            st.info("No numeric columns available for IQR outlier analysis.")

    if report["iqr_outliers"]:
        with st.expander("View Full IQR Outlier Bounds Table"):
            iqr_df = pd.DataFrame(
                [
                    {
                        "Column": col,
                        "Q1": info["q1"],
                        "Q3": info["q3"],
                        "IQR": info["iqr"],
                        "Lower Bound": info["lower_bound"],
                        "Upper Bound": info["upper_bound"],
                        "Outlier Count": info["outlier_count"],
                        "Outlier (%)": info["outlier_percentage"],
                    }
                    for col, info in report["iqr_outliers"].items()
                ]
            ).sort_values("Outlier Count", ascending=False)
            st.dataframe(iqr_df, width="stretch", hide_index=True)

    st.divider()

    # Target Class Distribution & Imbalance (Auto-Detected or User-Configured)
    active_dq_df = st.session_state.get("dq_df")
    if active_dq_df is None:
        active_dq_df = st.session_state.get("uploaded_df")
    _render_target_distribution_section(report, active_dq_df, key_prefix="dq")

    st.divider()

    # Downloadable Reports (Column CSV + Complete JSON)
    st.subheader("Export Data Quality Reports")
    d1, d2, _ = st.columns([1.45, 1.45, 2.1])
    with d1:
        csv_bytes = dataframe_to_safe_csv_bytes(col_table)
        st.download_button(
            "Download Column Quality CSV",
            data=csv_bytes,
            file_name="FraudGuard_Data_Quality_Report.csv",
            mime="text/csv",
            width="stretch",
            disabled=col_table.empty,
        )
    with d2:
        safe_payload = _to_json_safe(
            {
                "dataset_name": filename,
                **report,
            }
        )
        json_bytes = json.dumps(safe_payload, indent=2, allow_nan=False).encode("utf-8")
        st.download_button(
            "Download Full Quality JSON",
            data=json_bytes,
            file_name="FraudGuard_Data_Quality_Report.json",
            mime="application/json",
            width="stretch",
        )


def render_trend_analysis() -> None:
    """Render dynamic temporal, monetary, risk-tier, and transaction-type trend analytics."""
    _render_section_header(
        "Sequential & Batch Analytics",
        "Transaction Trend Analysis",
        "Explore fraud rates, transaction volumes, amounts, and risk-tier movements across analysed records.",
    )
    ctx = _render_active_dataset_banner()

    results = st.session_state["results"]
    if results is None or results.empty:
        if ctx["mode"] == "active_upload" and ctx["ml_ready"]:
            st.info(
                f"Active compatible dataset **{ctx['filename']}** is loaded. Run **Analyze Transactions** "
                "to generate prediction-based trend analytics."
            )
        elif ctx["mode"] == "active_upload":
            st.info(
                f"Active dataset **{ctx['filename']}** does not match the 30-feature fraud schema, so fraud trend charts "
                "are unavailable. Inspect structural health and target balance on **Data Quality**."
            )
        else:
            st.info(
                "No analysed transactions available yet. Upload and analyse a CSV on "
                "**Analyse Transactions** to inspect transaction trends."
            )
        st.button(
            "Go to Analyse Transactions  →",
            key="trend_goto_analyse",
            type="primary",
            on_click=_navigate_to,
            args=("Analyse Transactions",),
        )
        return

    temporal_spec = detect_temporal_column(results)
    type_col = detect_transaction_type_column(results)
    type_values = extract_transaction_type_options(results, type_col)
    temporal_bounds = get_temporal_range_bounds(temporal_spec)

    if temporal_spec.kind in ("sequence_time", "sequence_step"):
        st.caption(
            f"Temporal axis uses '{temporal_spec.column}' as a relative sequence index "
            "(not calendar timestamps or live bank monitoring)."
        )
    elif temporal_spec.kind == "datetime":
        st.caption(f"Temporal axis uses detected datetime column '{temporal_spec.column}'.")

    # Filters
    with st.container(border=True):
        st.markdown("#### Trend Filters")
        f_cols = st.columns([1.1, 1.1, 1.1, 0.9])
        with f_cols[0]:
            pred_filter = st.selectbox(
                "Prediction",
                ["All", "Fraud", "Normal"],
                key="trend_pred_filter",
            )
        with f_cols[1]:
            cat_filter = st.selectbox(
                "Risk Category",
                ["All", "Critical", "High", "Medium", "Low"],
                key="trend_cat_filter",
            )
        with f_cols[2]:
            if type_col is not None:
                type_filter = st.selectbox(
                    f"Transaction Type ({type_col})",
                    ["All", *type_values],
                    key="trend_type_filter",
                )
            else:
                type_filter = "All"
                st.selectbox(
                    "Transaction Type",
                    ["Not available"],
                    disabled=True,
                    key="trend_type_disabled",
                )
        with f_cols[3]:
            num_bins = st.selectbox(
                "Sequence Bins",
                [6, 8, 10, 12],
                index=2,
                key="trend_num_bins",
                disabled=not temporal_spec.has_trend,
            )

        temporal_range = None
        if temporal_spec.has_trend and temporal_spec.column is not None and temporal_bounds is not None:
            min_bound, max_bound = temporal_bounds
            slider_key = "trend_dt_range" if temporal_spec.kind == "datetime" else "trend_num_range"
            temporal_range = st.slider(
                f"{temporal_spec.column} Range",
                min_value=min_bound,
                max_value=max_bound,
                value=(min_bound, max_bound),
                key=slider_key,
            )

    trend_bundle = analyze_transaction_trends(
        results,
        temporal_range=temporal_range,
        prediction=pred_filter,
        risk_category=cat_filter,
        transaction_type=type_filter,
        num_bins=int(num_bins),
    )
    amount_col = trend_bundle["amount_column"]
    filtered = trend_bundle["filtered_df"]
    kpis = trend_bundle["kpis"]
    trend_df = trend_bundle["trend_df"]
    type_df = trend_bundle["type_df"]
    insights = trend_bundle["insights"]

    # Trend KPIs
    r1_1, r1_2, r1_3, r1_4 = st.columns(4)
    r1_1.metric("Total Transaction Volume", f"{kpis['total_volume']:,}")
    r1_2.metric("Predicted Fraud Count", f"{kpis['fraud_count']:,}")
    r1_3.metric("Predicted Fraud (%)", f"{kpis['fraud_percentage']:.2f}%")
    r1_4.metric(
        "Average Risk Score",
        f"{kpis['avg_risk_score']:.2f}" if kpis["avg_risk_score"] is not None else "N/A",
    )

    r2_1, r2_2, r2_3, r2_4 = st.columns(4)
    r2_1.metric(
        "Total Transaction Amount",
        f"{kpis['total_amount']:,.2f}" if kpis["total_amount"] is not None else "N/A",
    )
    r2_2.metric(
        "Average Transaction Amount",
        f"{kpis['avg_amount']:,.2f}" if kpis["avg_amount"] is not None else "N/A",
    )
    r2_3.metric("High Risk Count", f"{kpis['high_risk_count']:,}")
    r2_4.metric("Critical Risk Count", f"{kpis['critical_risk_count']:,}")

    # Automated Insights Card
    insights_html = "".join(
        f"<li style='margin-bottom:0.32rem;'>{html.escape(line)}</li>"
        for line in insights
    )
    st.markdown(
        f"""
        <div class="fg-glass-card">
            <div style="font-size:0.74rem;color:#FF5A5F;font-family:'JetBrains Mono',monospace;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.4rem;">
                Automated Trend Insights (Observed Batch Patterns · Predicted Fraud Only)
            </div>
            <ul style="margin:0;padding-left:1.15rem;color:#E4E4E7;font-size:0.9rem;line-height:1.58;">
                {insights_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.warning("No transactions match the selected filters.")
        return

    st.divider()

    # Temporal Charts
    if not temporal_spec.has_trend:
        st.info(temporal_spec.reason or "No valid temporal column available for time-based trends.")
    elif trend_df.empty:
        st.info(
            "Filtered subset does not span multiple distinct temporal periods for time-series charting."
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("#### Transaction Volume Over Time")
                st.plotly_chart(
                    build_volume_over_time_chart(trend_df, temporal_spec.axis_label),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        with c2:
            with st.container(border=True):
                st.markdown("#### Fraud vs Normal Trends")
                st.plotly_chart(
                    build_fraud_vs_normal_trend_chart(trend_df, temporal_spec.axis_label),
                    width="stretch",
                    config={"displayModeBar": False},
                )

        c3, c4 = st.columns(2)
        with c3:
            with st.container(border=True):
                st.markdown("#### Fraud Rate Over Time")
                st.plotly_chart(
                    build_fraud_rate_trend_chart(trend_df, temporal_spec.axis_label),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        with c4:
            with st.container(border=True):
                st.markdown("#### Risk Category Trends")
                st.plotly_chart(
                    build_risk_category_trend_chart(trend_df, temporal_spec.axis_label),
                    width="stretch",
                    config={"displayModeBar": False},
                )

        if amount_col is not None and trend_df["Avg Amount"].notna().any():
            with st.container(border=True):
                st.markdown("#### Transaction Amount Trends")
                st.plotly_chart(
                    build_amount_trend_chart(trend_df, temporal_spec.axis_label),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        else:
            st.info("No valid numeric Amount column available for transaction amount trend charting.")

    # Transaction Type Distribution (when valid type column exists)
    if type_col is not None and not type_df.empty:
        st.divider()
        t_left, t_right = st.columns([1.3, 1.0])
        with t_left:
            with st.container(border=True):
                st.markdown(f"#### Fraud Distribution by Transaction Type (`{type_col}`)")
                st.plotly_chart(
                    build_fraud_by_type_chart(type_df),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        with t_right:
            st.subheader("Transaction Type Summary")
            st.dataframe(type_df, width="stretch", hide_index=True)


def _apply_monitoring_action(alerts_df: pd.DataFrame, alert_id: str, action: str) -> None:
    """Apply workflow transition in session state, persist to SQLite, and record audit trail."""
    updated_alerts = update_alert_status(alerts_df, alert_id, action)
    st.session_state["alerts_df"] = updated_alerts
    st.session_state["results"] = _sync_results_alert_status(
        st.session_state.get("results"),
        updated_alerts,
    )
    batch_id = st.session_state.get("active_batch_id")
    if batch_id:
        repo = _get_repository()
        if repo is not None:
            try:
                repo.transition_alert_status(
                    batch_id=str(batch_id),
                    alert_id=str(alert_id),
                    action=action,
                )
            except (DatabaseError, ValueError):
                st.session_state["persistence_notice"] = (
                    "Status updated in session, but saving transition to local storage failed."
                )


def render_fraud_monitoring_center() -> None:
    """Render alert generation, KPI monitoring, workflow management, and investigation."""
    _render_section_header(
        "SOC Triage & Operations",
        "Fraud Monitoring Center",
        "Triage alerts generated from analysed transaction predictions and Risk Categories.",
    )
    st.caption(
        "Alerts, analyst triage transitions, and audit events are persisted locally in SQLite "
        "(single-tenant local storage, not live bank stream monitoring)."
    )
    ctx = _render_active_dataset_banner()
    if st.session_state.get("persistence_notice"):
        st.warning(html.escape(str(st.session_state["persistence_notice"])))

    results = st.session_state["results"]
    if results is None or results.empty:
        if ctx["mode"] == "active_upload" and ctx["ml_ready"]:
            st.info(
                f"Active compatible dataset **{ctx['filename']}** is loaded. Run **Analyze Transactions** "
                "to generate fraud monitoring alerts."
            )
        elif ctx["mode"] == "active_upload":
            st.info(
                f"Active dataset **{ctx['filename']}** is incompatible with the 30-feature fraud schema, "
                "so fraud monitoring alerts are not generated."
            )
        else:
            st.info(
                "No analysed transactions available to monitor. Upload and analyse a CSV on "
                "**Analyse Transactions** to generate monitoring alerts."
            )
        st.button(
            "Go to Analyse Transactions  →",
            key="fmc_goto_analyse",
            type="primary",
            on_click=_navigate_to,
            args=("Analyse Transactions",),
        )
        return

    # Synchronize alerts once per batch / rerun without overwriting restored persisted statuses.
    raw_data = st.session_state["raw_data"]
    if raw_data is not None and not raw_data.empty:
        current_fp = _fingerprint_dataframe(raw_data)
        if (
            st.session_state["alerts_df"] is None
            or st.session_state["alerts_batch_fingerprint"] != current_fp
        ):
            st.session_state["alerts_df"] = sync_alerts_with_results(
                results,
                existing_alerts=st.session_state.get("alerts_df"),
            )
            st.session_state["alerts_batch_fingerprint"] = current_fp
    elif st.session_state["alerts_df"] is None:
        st.session_state["alerts_df"] = sync_alerts_with_results(results, existing_alerts=None)
        st.session_state["alerts_batch_fingerprint"] = (
            f"persisted:{st.session_state.get('active_batch_id') or len(results)}"
        )
    else:
        st.session_state["alerts_df"] = sync_alerts_with_results(
            results,
            existing_alerts=st.session_state["alerts_df"],
        )

    alerts_df = st.session_state["alerts_df"]
    kpis = compute_monitoring_kpis(results, alerts_df)

    # Monitoring Dashboard KPIs
    k1, k2, k3 = st.columns(3)
    k1.metric("Total Transactions Monitored", f"{kpis['total_transactions_monitored']:,}")
    k2.metric("Total Alerts", f"{kpis['total_alerts']:,}")
    k3.metric("Critical Alerts", f"{kpis['critical_alerts']:,}")

    k4, k5, k6 = st.columns(3)
    k4.metric("High Alerts", f"{kpis['high_alerts']:,}")
    k5.metric("Under Review", f"{kpis['under_review']:,}")
    k6.metric("Resolved Alerts", f"{kpis['resolved_alerts']:,}")

    st.divider()

    # Monitoring Visualizations
    _, fraud_count, normal_count, _ = _compute_summary(results)
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        with st.container(border=True):
            st.markdown("#### Alert Severity Distribution")
            st.plotly_chart(
                build_alert_severity_chart(alerts_df),
                width="stretch",
                config={"displayModeBar": False},
            )
    with ch2:
        with st.container(border=True):
            st.markdown("#### Alert Status Distribution")
            st.plotly_chart(
                build_alert_status_chart(alerts_df),
                width="stretch",
                config={"displayModeBar": False},
            )
    with ch3:
        with st.container(border=True):
            st.markdown("#### Fraud vs Normal Transactions")
            st.plotly_chart(
                build_distribution_donut(normal_count, fraud_count),
                width="stretch",
                config={"displayModeBar": False},
            )

    if alerts_df.empty:
        st.success(
            "No alerts were triggered for the current batch (all transactions are Low-risk Normal)."
        )
        return

    st.divider()

    # Filters, Search, and Sorting
    st.subheader("Alert Queue & Triage Filters")
    f1, f2, f3 = st.columns([1.2, 1.0, 1.0])
    with f1:
        tx_search = st.text_input(
            "Search Transaction ID / Alert ID",
            placeholder="e.g. 82 or ALT-0082",
            key="fmc_tx_search",
        )
    with f2:
        sev_filter = st.selectbox(
            "Severity Filter",
            ["All", "Critical", "High", "Watch"],
            key="fmc_sev_filter",
        )
    with f3:
        status_filter = st.selectbox(
            "Status Filter",
            ["All", *ALERT_STATUSES],
            key="fmc_status_filter",
        )

    f4, f5, f6 = st.columns([1.0, 1.0, 1.2])
    with f4:
        pred_filter = st.selectbox(
            "Prediction Filter",
            ["All", "Fraud", "Normal"],
            key="fmc_pred_filter",
        )
    with f5:
        cat_filter = st.selectbox(
            "Risk Category Filter",
            ["All", "Critical", "High", "Medium", "Low"],
            key="fmc_cat_filter",
        )
    with f6:
        sort_by = st.selectbox(
            "Sort Alerts",
            ["Highest Risk Score", "Newest Alert"],
            key="fmc_sort_by",
        )

    filtered_alerts = filter_and_sort_alerts(
        alerts_df,
        severity=sev_filter,
        status=status_filter,
        tx_query=tx_search,
        prediction=pred_filter,
        risk_category=cat_filter,
        sort_by=sort_by,
    )

    st.caption(f"Showing {len(filtered_alerts):,} of {len(alerts_df):,} alerts")
    st.dataframe(filtered_alerts, width="stretch", hide_index=True)

    # Alert CSV Exports
    ex1, ex2, _ = st.columns([1.45, 1.55, 2.0])
    with ex1:
        st.download_button(
            "Download All Alerts CSV",
            data=dataframe_to_safe_csv_bytes(alerts_df),
            file_name="FraudGuard_All_Alerts.csv",
            mime="text/csv",
            width="stretch",
        )
    with ex2:
        st.download_button(
            "Download Filtered Alerts CSV",
            data=dataframe_to_safe_csv_bytes(filtered_alerts),
            file_name="FraudGuard_Filtered_Alerts.csv",
            mime="text/csv",
            width="stretch",
            disabled=filtered_alerts.empty,
        )

    st.divider()

    # Alert Workflow Management & Transaction Investigation
    st.subheader("Alert Workflow & Transaction Investigation")
    selectable_alerts = filtered_alerts if not filtered_alerts.empty else alerts_df
    alert_ids = selectable_alerts["Alert ID"].tolist()
    selected_alert_id = st.selectbox(
        "Select Alert to Investigate",
        alert_ids,
        key="fmc_alert_selector",
    )

    alert_row = alerts_df[alerts_df["Alert ID"] == selected_alert_id].iloc[0]
    current_status = str(alert_row["Alert Status"])
    is_resolved = current_status in RESOLVED_STATUSES
    can_reopen = is_resolved or current_status == "Escalated"

    status_badge_cls = "fg-badge-normal" if is_resolved else "fg-badge-fraud"
    st.markdown(
        f"""
        <div class="fg-glass-card">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.75rem;">
                <div>
                    <span style="font-family:'JetBrains Mono',monospace;color:#A1A1AA;font-size:0.88rem;">
                        {html.escape(selected_alert_id)} · TRANSACTION #{int(alert_row['Transaction ID'])} · SEVERITY: {html.escape(str(alert_row['Severity']).upper())}
                    </span>
                    <div style="margin-top:0.35rem;color:#F4F4F5;font-size:0.93rem;">
                        {html.escape(str(alert_row['Alert Reason']))}
                    </div>
                </div>
                <span class="{status_badge_cls}">STATUS: {html.escape(current_status.upper())}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action Buttons
    a1, a2, a3, a4, a5 = st.columns(5)
    with a1:
        if st.button(
            "Review Alert",
            key="fmc_btn_review",
            width="stretch",
            disabled=current_status == "Under Review",
        ):
            _apply_monitoring_action(alerts_df, selected_alert_id, "review")
            st.rerun()
    with a2:
        if st.button(
            "Escalate Alert",
            key="fmc_btn_escalate",
            width="stretch",
            disabled=current_status == "Escalated",
        ):
            _apply_monitoring_action(alerts_df, selected_alert_id, "escalate")
            st.rerun()
    with a3:
        if st.button(
            "Resolve: Fraud",
            key="fmc_btn_resolve_fraud",
            type="primary",
            width="stretch",
            disabled=current_status == "Resolved – Confirmed Fraud",
        ):
            _apply_monitoring_action(alerts_df, selected_alert_id, "resolve_fraud")
            st.rerun()
    with a4:
        if st.button(
            "Resolve: Legitimate",
            key="fmc_btn_resolve_legit",
            width="stretch",
            disabled=current_status == "Resolved – Legitimate",
        ):
            _apply_monitoring_action(alerts_df, selected_alert_id, "resolve_legitimate")
            st.rerun()
    with a5:
        if st.button(
            "Reopen Alert",
            key="fmc_btn_reopen",
            width="stretch",
            disabled=not can_reopen,
        ):
            _apply_monitoring_action(alerts_df, selected_alert_id, "reopen")
            st.rerun()

    # Persisted Analyst Notes for Selected Alert
    alert_notes_map = st.session_state.get("alert_notes") or {}
    existing_note = str(alert_notes_map.get(selected_alert_id, ""))
    note_col1, note_col2 = st.columns([4.2, 1.0])
    with note_col1:
        draft_note = st.text_input(
            "Analyst Note",
            value=existing_note,
            key=f"fmc_note_input_{selected_alert_id}",
            placeholder="Record brief investigation context for the audit log...",
            max_chars=500,
        )
    with note_col2:
        st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if st.button("Save Note", key="fmc_save_note_btn", width="stretch"):
            batch_id = st.session_state.get("active_batch_id")
            if batch_id:
                repo = _get_repository()
                if repo is not None:
                    try:
                        repo.update_alert_note(
                            batch_id=str(batch_id),
                            alert_id=str(selected_alert_id),
                            note=draft_note,
                        )
                    except (DatabaseError, ValueError):
                        st.session_state["persistence_notice"] = "Unable to save analyst note to local storage."
            updated_notes = dict(alert_notes_map)
            updated_notes[selected_alert_id] = draft_note.strip()
            st.session_state["alert_notes"] = updated_notes
            st.success("Analyst note saved.")

    # Transaction Investigation Panel
    tx_id = int(alert_row["Transaction ID"])
    tx_matches = results[results["Transaction ID"] == tx_id]
    if tx_matches.empty:
        st.warning(f"Transaction #{tx_id} is no longer present in the active results table.")
        return

    tx_row = tx_matches.iloc[0]
    risk_info = explain_transaction_risk(tx_row, threshold=st.session_state["threshold"])
    threshold_pct = st.session_state["threshold"] * 100.0
    tx_amt_display = (
        f"{float(tx_row['Amount']):.2f}"
        if "Amount" in tx_row and pd.notna(tx_row["Amount"])
        else "Not persisted"
    )
    tx_time_display = (
        f"{float(tx_row['Time']):.1f}"
        if "Time" in tx_row and pd.notna(tx_row["Time"])
        else "Not persisted"
    )

    st.markdown("#### Transaction Investigation Context")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Model Fraud Probability", f"{risk_info['model_probability_pct']:.2f}%")
    m2.metric("Prediction", str(tx_row["Prediction"]))
    m3.metric("Classification Threshold", f"{threshold_pct:.0f}%")
    m4.metric("Risk Score (0–100)", f"{risk_info['risk_score']:.2f}")
    m5.metric("Risk Category", risk_info["risk_category"])

    inv_left, inv_right = st.columns([1.05, 1.35])
    with inv_left:
        heuristic_items = "".join(
            f"<li style='margin-bottom:0.28rem;'>{html.escape(item)}</li>"
            for item in risk_info["risk_factors"]
        )
        st.markdown(
            f"""
            <div class="fg-glass-card">
                <div style="font-size:0.74rem;color:#FF5A5F;font-family:'JetBrains Mono',monospace;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.45rem;">
                    Heuristic Risk Factors (Contextual Indicators)
                </div>
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.65rem;margin-bottom:0.85rem;padding-bottom:0.75rem;border-bottom:1px solid rgba(255,255,255,0.08);">
                    <div>
                        <div style="font-size:0.70rem;color:#71717A;text-transform:uppercase;">Amount</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:600;color:#FFFFFF;">{html.escape(tx_amt_display)}</div>
                    </div>
                    <div>
                        <div style="font-size:0.70rem;color:#71717A;text-transform:uppercase;">Time</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:600;color:#FFFFFF;">{html.escape(tx_time_display)}</div>
                    </div>
                    <div>
                        <div style="font-size:0.70rem;color:#71717A;text-transform:uppercase;">Alert Created</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:#E4E4E7;">{html.escape(str(alert_row['Creation Time']))}</div>
                    </div>
                </div>
                <div style="font-size:0.75rem;color:#A1A1AA;margin-bottom:0.35rem;">
                    Active Indicators: <code>{html.escape(risk_info['active_indicators'])}</code> ·
                    Baseline: <code>{html.escape(risk_info['amount_baseline_source'])}</code>
                </div>
                <ul style="margin:0;padding-left:1.15rem;font-size:0.84rem;color:#D4D4D8;">
                    {heuristic_items}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with inv_right:
        with st.container(border=True):
            st.markdown("#### Model-Level SHAP Feature Contributions")
            st.caption(
                "SHAP values explain the Random Forest probability output directly (distinct from heuristic Risk Factors)."
            )
            if raw_data is None or raw_data.empty or tx_id < 1 or tx_id > len(raw_data):
                st.info("Raw model input features are unavailable for SHAP computation on this transaction.")
            elif not is_shap_available():
                st.info("SHAP package is not installed; model-level SHAP explanations are unavailable.")
            else:
                try:
                    raw_row_df = raw_data.iloc[[tx_id - 1]]
                    row_fp = _fingerprint_dataframe(raw_row_df)
                    local_shap = _compute_cached_local_shap(row_fp, raw_row_df)
                    st.caption(local_shap["summary_text"])
                    st.plotly_chart(
                        build_local_shap_chart(local_shap["contributions_df"], top_n=10),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                except Exception as exc:
                    st.warning(f"SHAP explanation unavailable for this transaction: {exc}")

    active_batch_id = st.session_state.get("active_batch_id")
    if active_batch_id:
        repo = _get_repository()
        if repo is not None:
            try:
                audit_events = repo.list_audit_events(batch_id=str(active_batch_id), limit=200)
            except DatabaseError:
                audit_events = []
            if audit_events:
                with st.expander("Persisted Audit Event Trail (SQLite)", expanded=False):
                    audit_df = pd.DataFrame(audit_events)[
                        ["created_at", "event_type", "entity_type", "entity_id", "previous_value", "new_value", "details"]
                    ]
                    st.dataframe(audit_df, width="stretch", hide_index=True)


def render_overview() -> None:
    """Render the Vexor-inspired framed Hero CTA card and live overview analytics."""
    total, fraud, normal, fraud_rate = _compute_summary(st.session_state["results"])
    threshold = st.session_state["threshold"]

    with st.container(key="hero_frame"):
        video_path = ASSETS_DIR / "hero_bg.mp4"
        if video_path.exists():
            import base64
            v_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
            st.markdown(
                f"""
                <video class="hero-video-bg" autoplay loop muted playsinline
                       style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:0.42;z-index:0;pointer-events:none;">
                    <source src="data:video/mp4;base64,{v_b64}" type="video/mp4" />
                </video>
                """,
                unsafe_allow_html=True,
            )

        prod_cfg = _get_production_model_display_config()
        st.markdown(
            f"""
            <div class="fg-hero-pill">
                <span class="fg-hero-dot"></span>
                AI Transaction Security · {html.escape(prod_cfg['algorithm'])} ({html.escape(prod_cfg['short_label'])})
            </div>
            <h1 class="fg-hero-title"><span>Intelligent Fraud Detection</span></h1>
            <p class="fg-hero-sub">
                Monitor transactions. Detect suspicious activity. Protect financial operations with machine learning.
            </p>
            """,
            unsafe_allow_html=True,
        )

        cta_cols = st.columns([1.85, 1.65, 2.5])
        with cta_cols[0]:
            st.button(
                "Analyse Transactions  →",
                key="hero_cta_btn",
                type="primary",
                width="stretch",
                on_click=_navigate_to,
                args=("Analyse Transactions",),
            )
        with cta_cols[1]:
            st.button(
                "Model Performance",
                key="hero_model_btn",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Model Performance",),
            )

        st.markdown(
            f"""
            <div class="fg-hero-meta">
                <div>Pipeline: <span>{html.escape(prod_cfg['short_label'])}</span></div>
                <div>Algorithm: <span>{html.escape(prod_cfg['algorithm'])}</span></div>
                <div>Preprocessing: <span>{html.escape(prod_cfg['preprocessing'])}</span></div>
                <div>Input Features: <span>{prod_cfg['input_features']}</span></div>
                <div>Active Fraud Threshold: <span>{prod_cfg['active_threshold']:.2f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _render_section_header(
        "Live Telemetry",
        "Transaction Monitoring Overview",
        "Real-time summary metrics computed directly from your analysed CSV dataset.",
    )
    _render_active_dataset_banner()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Detected", f"{fraud:,}")
    c3.metric("Normal Transactions", f"{normal:,}")
    c4.metric("Fraud Percentage", f"{fraud_rate:.2f}%")

    results = st.session_state["results"]
    if results is not None:
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        _render_section_header(
            "Severity Breakdown",
            "Risk Classification",
            "Four-category triage based on composite Risk Score (0–100), independent of classification threshold.",
        )

        critical_risk = int((results["Risk Category"] == "Critical").sum())
        high_risk = int((results["Risk Category"] == "High").sum())
        medium_risk = int((results["Risk Category"] == "Medium").sum())
        low_risk = int((results["Risk Category"] == "Low").sum())
        avg_risk_score = float(results["Risk Score (0-100)"].mean()) if not results.empty else 0.0

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Critical (85–100)", f"{critical_risk:,}")
        r2.metric("High (65–84.99)", f"{high_risk:,}")
        r3.metric("Medium (30–64.99)", f"{medium_risk:,}")
        r4.metric("Low (0–29.99)", f"{low_risk:,}")
        r5.metric("Avg Risk Score", f"{avg_risk_score:.2f}")

        st.divider()

        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown("#### Transaction Distribution")
                st.plotly_chart(
                    build_distribution_donut(normal, fraud),
                    width="stretch",
                    config={"displayModeBar": False},
                )

        with right:
            with st.container(border=True):
                st.markdown("#### Fraud Probability Visualization")
                st.plotly_chart(
                    build_probability_chart(results, threshold),
                    width="stretch",
                    config={"displayModeBar": False},
                )

        rk_left, rk_right = st.columns(2)
        with rk_left:
            with st.container(border=True):
                st.markdown("#### Four-Category Risk Distribution")
                st.plotly_chart(
                    build_risk_category_chart(results),
                    width="stretch",
                    config={"displayModeBar": False},
                )

        with rk_right:
            with st.container(border=True):
                st.markdown("#### Model Probability vs. Risk Score")
                st.plotly_chart(
                    build_risk_score_vs_probability_chart(results, threshold),
                    width="stretch",
                    config={"displayModeBar": False},
                )

        st.divider()

        head_col, btn_col = st.columns([4, 1.3])
        with head_col:
            st.subheader("Recent Transactions")
        with btn_col:
            st.button(
                "Full History  →",
                key="overview_to_history",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Transaction History",),
            )

        st.dataframe(results.tail(5), width="stretch", hide_index=True)
    else:
        st.markdown(
            """
            <div class="fg-animated-border">
                <h4 style="margin:0 0 0.55rem 0;">Ready to Screen Transactions</h4>
                <p style="margin:0 0 0.65rem 0;color:#A1A1AA;line-height:1.6;">
                    No transaction batch has been analysed yet.
                </p>
                <p style="margin:0 0 0.65rem 0;color:#A1A1AA;line-height:1.6;">
                    Upload a CSV file in <strong>Analyse Transactions</strong> to inspect its data quality,
                    identify target distributions, and review dataset diagnostics.
                </p>
                <p style="margin:0 0 0.75rem 0;color:#A1A1AA;line-height:1.6;">
                    If your dataset matches either FraudGuard's 30-feature Credit Card schema
                    (<code>Time</code>, <code>V1</code>–<code>V28</code>, <code>Amount</code>) or the PaySim
                    Mobile Money schema (<code>step</code>, <code>type</code>, <code>amount</code>, account balances),
                    you can also generate fraud probabilities, risk tiers, SHAP explainability insights,
                    and exportable reports.
                </p>
                <p style="margin:0;font-size:0.84rem;color:#71717A;line-height:1.5;">
                    Universal data analysis is supported for general CSV files. Fraud prediction requires
                    compatibility with the production model's input schema.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open CSV Upload & Analysis  →",
            key="empty_goto_analyse",
            type="primary",
            on_click=_navigate_to,
            args=("Analyse Transactions",),
        )


def _on_pipeline_selector_change() -> None:
    """Switch active model/dataset pipeline cleanly when the analyst changes selection."""
    chosen = str(st.session_state.get("pipeline_selector") or DEFAULT_PIPELINE_ID)
    _switch_active_pipeline(chosen)


def render_analyse_transactions() -> None:
    """Render dataset pipeline selector, threshold configuration, universal CSV upload, and ML inference."""
    _render_section_header(
        "Multi-Dataset CSV & Batch Screening",
        "Analyse Transactions",
        "Upload any CSV for universal Data Quality diagnostics, or screen transactions with independent Credit Card and PaySim fraud models.",
    )

    registered_specs = list_dataset_pipelines()
    pipeline_options = [s.pipeline_id for s in registered_specs]
    pipeline_labels = {s.pipeline_id: s.display_name for s in registered_specs}

    current_pid = str(st.session_state.get("active_pipeline_id") or DEFAULT_PIPELINE_ID)
    if current_pid not in pipeline_options:
        current_pid = DEFAULT_PIPELINE_ID
        st.session_state["active_pipeline_id"] = current_pid
    if st.session_state.get("pipeline_selector") != current_pid:
        st.session_state["pipeline_selector"] = current_pid

    # Dataset Pipeline & Threshold Configuration Card
    with st.container(border=True):
        p_col, t_left, t_mid, t_right = st.columns([1.85, 2.0, 0.95, 0.95])
        with p_col:
            st.selectbox(
                "Fraud Detection Pipeline",
                options=pipeline_options,
                format_func=lambda pid: pipeline_labels.get(pid, pid),
                key="pipeline_selector",
                on_change=_on_pipeline_selector_change,
                help="Each dataset pipeline uses its own verified model artifact, preprocessing, threshold, SHAP explainer, and training drift baseline.",
            )
        with t_left:
            st.slider(
                "Fraud Detection Threshold",
                min_value=0.05,
                max_value=0.95,
                value=float(st.session_state["threshold"]),
                step=0.05,
                key="threshold_slider",
                on_change=_on_threshold_slider_change,
                help="Lower thresholds flag more suspicious transactions; higher thresholds require stronger model confidence.",
            )
        with t_mid:
            st.metric("Active Threshold", f"{st.session_state['threshold']:.2f}")
        with t_right:
            st.markdown("<div style='height:1.15rem'></div>", unsafe_allow_html=True)
            if st.button("Clear Results", key="clear_results_btn", width="stretch"):
                _clear_prediction_state()
                st.success("Analysis results cleared.")
                st.rerun()

    rt = _get_pipeline_runtime(current_pid)
    spec: DatasetPipelineSpec = rt["spec"]
    auto_notice = st.session_state.get("pipeline_auto_notice")
    if auto_notice:
        st.info(auto_notice)

    uploader_key = f"tx_csv_uploader_{st.session_state['tx_uploader_nonce']}"
    uploaded_file = st.file_uploader(
        "Upload CSV Dataset (Universal Data Analysis + Supported Fraud Screening Pipelines)",
        type=["csv"],
        key=uploader_key,
        help="Any valid CSV is retained for Universal Data Quality inspection. FraudGuard detects whether the CSV matches Credit Card (30 PCA features) or PaySim Mobile Money (step, type, amount, balances).",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        upload_sig = build_upload_signature(uploaded_file.name, raw_bytes)
        if upload_sig != st.session_state.get("uploaded_signature"):
            # Clear all stale downstream state from any previous dataset before loading the new CSV.
            _reset_all_dataset_state()
            st.session_state["uploaded_signature"] = upload_sig
            try:
                with st.spinner(f"Reading '{uploaded_file.name}' and running universal schema & quality checks..."):
                    data = pd.read_csv(io.BytesIO(raw_bytes))
                    matched_pipelines = detect_matching_pipeline_ids(data)
                    resolved_pid = current_pid
                    auto_switched = False
                    if not data.empty and current_pid not in matched_pipelines and len(matched_pipelines) == 1:
                        resolved_pid = matched_pipelines[0]
                        auto_switched = True
                        rt = _get_pipeline_runtime(resolved_pid)
                        spec = rt["spec"]
                        st.session_state["active_pipeline_id"] = resolved_pid
                        st.session_state["threshold"] = float(
                            rt["manifest"].get("default_threshold", spec.default_threshold_fallback)
                        )
                        st.session_state["pipeline_auto_notice"] = (
                            f"Auto-selected **{spec.display_name}** to match the uploaded CSV schema."
                        )

                    compat = inspect_uploaded_dataset(
                        data,
                        uploaded_file.name,
                        spec.required_raw_columns,
                        categorical_features=spec.categorical_columns,
                        pipeline_id=spec.pipeline_id,
                        pipeline_label=spec.display_name,
                    )
                    _initialize_dq_state(data, uploaded_file.name, upload_sig)
                    drift_report = (
                        analyze_runtime_drift(
                            data,
                            manifest=rt["manifest"],
                            monitored_features=spec.monitored_drift_features,
                        )
                        if compat["schema_compatible"] and not data.empty
                        else None
                    )
                st.session_state["uploaded_df"] = data
                st.session_state["uploaded_filename"] = uploaded_file.name
                st.session_state["uploaded_compatibility"] = compat
                st.session_state["drift_report"] = drift_report
                if not compat["schema_compatible"] and not data.empty:
                    repo = _get_repository()
                    if repo is not None:
                        try:
                            repo.record_incompatible_batch(
                                source_filename=uploaded_file.name,
                                row_count=int(len(data)),
                                dataset_fingerprint=upload_sig,
                                dataset_type="incompatible",
                            )
                        except DatabaseError:
                            st.session_state["persistence_notice"] = (
                                "Incompatible CSV ready for Data Quality inspection (audit log unavailable)."
                            )
                if auto_switched:
                    st.rerun()
            except pd.errors.EmptyDataError:
                safe_name = sanitize_source_filename(uploaded_file.name)
                st.error(
                    f"'{safe_name}' is empty or contains no parseable CSV header/rows. "
                    "Previous predictions and reports have been cleared."
                )
                return
            except (pd.errors.ParserError, UnicodeDecodeError):
                safe_name = sanitize_source_filename(uploaded_file.name)
                st.error(
                    f"Could not parse '{safe_name}' as a valid UTF-8 CSV file. "
                    "Previous predictions and reports have been cleared."
                )
                return
            except Exception:
                safe_name = sanitize_source_filename(uploaded_file.name)
                st.error(
                    f"CSV reading failed for '{safe_name}'. Verify file encoding and delimiters. "
                    "Previous predictions and reports have been cleared."
                )
                return

    data = st.session_state.get("uploaded_df")
    compat = st.session_state.get("uploaded_compatibility")
    dq_report = st.session_state.get("dq_report")

    if data is None or compat is None:
        st.markdown(
            f"""
            <div class="fg-animated-border">
                <h4 style="margin:0 0 0.4rem 0;">Upload Any CSV Dataset</h4>
                <p style="margin:0;color:#A1A1AA;line-height:1.6;">
                    Upload any structured CSV file above. FraudGuard retains your uploaded DataFrame for
                    <strong>Universal Data Analysis</strong> (schema, data types, missingness, duplicates, outliers,
                    and Data Quality Score) and validates against the active <strong>{html.escape(spec.display_name)}</strong>
                    schema (<code>{html.escape(", ".join(spec.required_raw_columns[:6]))}</code>{", ..." if len(spec.required_raw_columns) > 6 else ""}),
                    auto-matching supported Credit Card or PaySim fraud datasets when detected.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Retained Dataset Summary Header
    hdr_left, hdr_right = st.columns([4.2, 1.0])
    with hdr_left:
        if compat["ml_ready"]:
            st.success(
                f"CSV uploaded and retained: **{compat['dataset_name']}** "
                f"({compat['total_rows']:,} rows × {compat['total_columns']:,} columns) · "
                "Universal Analysis Ready & ML Model Compatible."
            )
        else:
            st.info(
                f"CSV uploaded and retained: **{compat['dataset_name']}** "
                f"({compat['total_rows']:,} rows × {compat['total_columns']:,} columns) · "
                "Universal Data Analysis Ready (ML Fraud Prediction unavailable for this schema)."
            )
    with hdr_right:
        if st.button("Unload CSV", key="unload_csv_btn", width="stretch"):
            _reset_all_dataset_state()
            st.session_state["tx_uploader_nonce"] += 1
            st.rerun()

    # Core Uploaded Dataset Profile KPIs
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Uploaded Dataset", compat["dataset_name"] if len(compat["dataset_name"]) <= 24 else compat["dataset_name"][:21] + "...")
    s2.metric("Rows", f"{compat['total_rows']:,}")
    s3.metric("Columns", f"{compat['total_columns']:,}")
    s4.metric(
        "ML Model Status",
        f"Compatible ({len(spec.required_raw_columns)}/{len(spec.required_raw_columns)})" if compat["ml_ready"] else "Universal Only",
    )

    dtype_counts = compat["dtype_counts"]
    st.caption(
        f"Dataset: `{compat['dataset_name']}` · Detected Column Types — "
        f"Numeric: **{dtype_counts.get('numeric', 0)}**, "
        f"Text / Categorical: **{dtype_counts.get('text / categorical', 0)}**, "
        f"Datetime: **{dtype_counts.get('datetime', 0)}**, "
        f"Boolean: **{dtype_counts.get('boolean', 0)}**"
    )

    # Preview & Column Schema Inspector
    st.markdown("#### Dataset Preview")
    if data.empty:
        st.info("The uploaded CSV contains 0 data rows. Column headers are shown in the schema table below.")
    else:
        st.dataframe(data.head(), width="stretch")

    with st.expander(
        f"Detected Column Data Types & Schema Breakdown ({compat['total_columns']} columns)",
        expanded=not compat["ml_ready"],
    ):
        if compat["column_profile"]:
            st.dataframe(
                pd.DataFrame(compat["column_profile"]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No columns detected in uploaded CSV.")

    st.divider()

    # Clearly Separate Universal Data Analysis vs ML Fraud Prediction
    univ_col, ml_col = st.columns(2)

    with univ_col:
        with st.container(border=True):
            st.markdown("#### Universal Data Analysis")
            st.caption("Schema-agnostic inspection active for any uploaded CSV (no ML assumptions).")
            if dq_report is not None:
                u1, u2, u3 = st.columns(3)
                u1.metric("Quality Score", f"{dq_report['data_quality_score']:.2f}/100")
                u2.metric(
                    "Missing Cells",
                    f"{dq_report['total_missing_cells']:,} ({dq_report['overall_missing_percentage']:.2f}%)",
                )
                u3.metric(
                    "Duplicate Rows",
                    f"{dq_report['duplicate_rows']:,} ({dq_report['duplicate_percentage']:.2f}%)",
                )
                target_info = dq_report.get("target_imbalance", {})
                if target_info.get("detected"):
                    st.caption(
                        f"**{target_info.get('analysis_label', 'Target Analysis')}:** "
                        f"`{target_info['target_column']}` "
                        f"({target_info.get('unique_class_count', len(target_info.get('class_distribution', {})))} unique classes)."
                    )
                else:
                    st.caption(
                        "**No Target Selected** — no standard fraud or classification target detected yet; "
                        "select one below to inspect class distribution."
                    )
            else:
                st.info("Universal Data Quality report unavailable for this file.")

            dq_btn_1, dq_btn_2 = st.columns(2)
            with dq_btn_1:
                st.button(
                    "Open Data Quality Page  →",
                    key="analyse_to_dq",
                    type="secondary" if compat["ml_ready"] else "primary",
                    width="stretch",
                    on_click=_navigate_to,
                    args=("Data Quality",),
                )
            with dq_btn_2:
                st.button(
                    "PDF Reports & Analytics  →",
                    key="analyse_to_pdf",
                    type="secondary",
                    width="stretch",
                    on_click=_navigate_to,
                    args=("PDF Reports & Analytics",),
                )

    with ml_col:
        with st.container(border=True):
            st.markdown(f"#### ML Fraud Prediction Engine · {spec.short_label}")
            req_preview = (
                "`Time`, `V1`–`V28`, `Amount` (30 inputs)"
                if spec.pipeline_id == "creditcard"
                else f"`{'`, `'.join(spec.required_raw_columns)}` ({len(spec.required_raw_columns)} inputs)"
            )
            st.caption(f"Active pipeline `{spec.display_name}` requires: {req_preview}.")

            if compat["status"] == "compatible":
                st.success(f"**{compat['status_label']}**")
                st.write(compat["explanation"])
                if compat["extra_columns"]:
                    st.caption(
                        f"Additional context columns preserved safely alongside model inputs: "
                        f"`{', '.join(compat['extra_columns'][:6])}`"
                        + (f" (+{len(compat['extra_columns']) - 6} more)" if len(compat["extra_columns"]) > 6 else "")
                    )
                if st.button("Analyze Transactions", key="run_analysis_btn", type="primary", width="stretch"):
                    loading_slot = st.empty()
                    algo_name = _format_algorithm_label(str(rt["manifest"].get("model_type") or type(rt["model"]).__name__))
                    loading_slot.markdown(
                        f"""
                        <div class="fg-loading-banner">
                            <div style="font-weight:600;color:#FFFFFF;">
                                Running FraudGuard Inference Pipeline ({html.escape(spec.short_label)})...
                            </div>
                            <div style="font-size:0.85rem;color:#D4D4D8;margin-top:0.2rem;">
                                Preprocessing {len(spec.model_features)} model features and scoring transactions with {html.escape(algo_name)}.
                            </div>
                            <div class="fg-loading-bar"></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    try:
                        with st.spinner("Scoring transactions..."):
                            probabilities, X_model_df = score_batch_with_pipeline(
                                data,
                                rt["bundle"],
                                spec,
                            )
                            threshold = st.session_state["threshold"]

                            risk_details = score_transactions(
                                data,
                                probabilities,
                                expected_features=rt["features"],
                                feature_importances=rt["feature_importances"],
                                amount_baseline=rt["amount_baseline"],
                            )
                            st.session_state["raw_data"] = data.copy()
                            st.session_state["raw_probabilities"] = probabilities
                            st.session_state["risk_details"] = risk_details
                            st.session_state["analyzed_filename"] = compat["dataset_name"]
                            results_df = _build_results_dataframe(
                                data,
                                probabilities,
                                threshold,
                                risk_details=risk_details,
                                pipeline_id=spec.pipeline_id,
                            )
                            data_fp = st.session_state.get("uploaded_signature") or _fingerprint_dataframe(data)
                            alerts_df = sync_alerts_with_results(
                                results_df,
                                existing_alerts=None,
                            )
                            results_df = _sync_results_alert_status(results_df, alerts_df)
                            st.session_state["alerts_batch_fingerprint"] = _fingerprint_dataframe(data)
                            st.session_state["alerts_df"] = alerts_df
                            st.session_state["results"] = results_df
                            st.session_state["alert_notes"] = {}
                            _persist_compatible_batch(
                                results_df,
                                alerts_df,
                                filename=compat["dataset_name"],
                                fingerprint=str(data_fp),
                                threshold=threshold,
                                pipeline_id=spec.pipeline_id,
                            )
                            loading_slot.empty()
                            st.success("Transaction analysis completed!")
                            st.rerun()
                    except ValueError as val_exc:
                        loading_slot.empty()
                        st.error(str(val_exc))
                    except Exception:
                        loading_slot.empty()
                        st.error("Prediction failed due to a data or runtime processing error.")

            elif compat["status"] == "incompatible_schema":
                st.warning(f"**{compat['status_label']}**")
                st.write(compat["explanation"])
                st.markdown(
                    f"**Matched Required Inputs:** `{len(compat['present_features'])} / {compat['expected_feature_count']}` · "
                    f"**Missing Required Inputs ({len(compat['missing_features'])}):** "
                    f"`{compat['missing_features_summary']}`"
                )
                with st.expander("View exact missing required inputs", expanded=False):
                    st.code(", ".join(compat["missing_features"]), language="text")
                st.caption(
                    "Fraud Prediction, SHAP Explainability, and Alert Monitoring are disabled for incompatible datasets "
                    "to prevent feature-space contamination. Use Universal Data Quality diagnostics on the left to inspect this CSV safely."
                )

            elif compat["status"] == "invalid_values":
                st.error(f"**{compat['status_label']}**")
                st.write(compat["explanation"])
                if compat.get("invalid_numeric_columns"):
                    st.dataframe(
                        pd.DataFrame(compat["invalid_numeric_columns"]),
                        width="stretch",
                        hide_index=True,
                    )

            else:
                st.warning(f"**{compat['status_label']}**")
                st.write(compat["explanation"])

    if compat["schema_compatible"] and not data.empty:
        drift_report = st.session_state.get("drift_report")
        if drift_report is None:
            drift_report = analyze_runtime_drift(
                data,
                manifest=rt["manifest"],
                monitored_features=spec.monitored_drift_features,
            )
            st.session_state["drift_report"] = drift_report

        st.divider()
        with st.container(border=True):
            st.markdown("#### Runtime Data Drift & Out-of-Distribution Monitoring")
            st.caption(
                f"Compares compatible batch distributions against the training-only reference quantiles in "
                f"`models/{spec.manifest_path.name}` (non-blocking warning signal only; never alters predictions or flags fraud)."
            )

            sev = drift_report["severity_level"]
            if sev == "significant":
                st.warning(f"**{drift_report['overall_status']}** — {drift_report['status_summary']}")
            elif sev == "moderate":
                st.warning(f"**{drift_report['overall_status']}** — {drift_report['status_summary']}")
            elif sev == "healthy":
                st.success(f"**{drift_report['overall_status']}** — {drift_report['status_summary']}")
            else:
                st.info(f"**{drift_report['overall_status']}** — {drift_report['status_summary']}")

            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Overall Status", drift_report["overall_status"])
            d2.metric(
                "Monitored Features",
                f"{drift_report['evaluated_feature_count']} / {drift_report['monitored_feature_count']}",
            )
            d3.metric("Shifted Features", f"{drift_report['shifted_feature_count']}")
            d4.metric(
                "PSI Severity Summary",
                f"{drift_report['significant_feature_count']} Sig / {drift_report['moderate_feature_count']} Mod",
            )
            d5.metric(
                "OOD Transactions",
                f"{drift_report['ood_transaction_count']:,} ({drift_report['ood_transaction_pct']:.2f}%)",
            )

            time_ext = drift_report["time_extrapolation"]
            if time_ext.get("evaluated"):
                if time_ext.get("extrapolation_detected"):
                    st.warning(f"Time Extrapolation Warning: {time_ext['note']}")
                else:
                    st.caption(f"Time Range Check: {time_ext['note']}")

            for warn_msg in drift_report.get("missing_reference_warnings", []):
                st.info(f"Reference Notice: {warn_msg}")

            for rec in drift_report.get("recommendations", []):
                st.caption(f"• {rec}")

            with st.expander("View Feature-Level Drift & OOD Diagnostics", expanded=False):
                if drift_report["feature_diagnostics"]:
                    st.dataframe(
                        pd.DataFrame(drift_report["feature_diagnostics"]),
                        width="stretch",
                        hide_index=True,
                    )

    if dq_report is not None:
        st.divider()
        _render_target_distribution_section(dq_report, data, key_prefix="analyse")

    # Show quick summary only for the active dataset's completed ML results
    if st.session_state["results"] is not None:
        st.divider()
        total, fraud, normal, fraud_rate = _compute_summary(st.session_state["results"])
        analyzed_name = st.session_state.get("analyzed_filename") or "Uploaded Dataset"
        st.subheader(f"Latest Batch Result — {analyzed_name}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Transactions", f"{total:,}")
        m2.metric("Fraud Detected", f"{fraud:,}")
        m3.metric("Normal Transactions", f"{normal:,}")
        m4.metric("Fraud Percentage", f"{fraud_rate:.2f}%")

        nav_c1, nav_c2, _ = st.columns([1.4, 1.4, 2.2])
        with nav_c1:
            st.button(
                "Inspect Transaction History  →",
                key="analysis_to_history",
                type="primary",
                width="stretch",
                on_click=_navigate_to,
                args=("Transaction History",),
            )
        with nav_c2:
            st.button(
                "View Dashboard Overview",
                key="analysis_to_overview",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Overview",),
            )


def render_transaction_history() -> None:
    """Render searchable, filterable transaction table, detail inspector, and CSV exports."""
    _render_section_header(
        "Audit & Forensics",
        "Transaction History",
        "Search, filter, inspect individual predictions, and export detailed CSV reports.",
    )
    ctx = _render_active_dataset_banner()
    if st.session_state.get("persistence_notice"):
        st.warning(html.escape(str(st.session_state["persistence_notice"])))

    repo = _get_repository()
    persisted_batches: list[dict] = []
    if repo is not None:
        try:
            persisted_batches = repo.list_batches(compatible_only=True, limit=25)
        except DatabaseError:
            persisted_batches = []

    if persisted_batches:
        batch_labels = {
            b["batch_id"]: (
                f"{b['batch_id']} · [{str(b.get('dataset_type') or DEFAULT_PIPELINE_ID).upper()}] "
                f"{b['source_filename']} "
                f"({int(b['row_count']):,} rows, {int(b['fraud_count']):,} fraud, thr={float(b['active_threshold'] or 0.3):.2f})"
            )
            for b in persisted_batches
        }
        batch_ids = list(batch_labels.keys())
        active_id = st.session_state.get("active_batch_id")
        default_idx = batch_ids.index(active_id) if active_id in batch_ids else 0
        with st.container(border=True):
            b_col1, b_col2 = st.columns([3.8, 1.2])
            with b_col1:
                chosen_batch_id = st.selectbox(
                    "Persisted Analysis Batches (SQLite)",
                    batch_ids,
                    index=default_idx,
                    format_func=lambda bid: batch_labels[bid],
                    key="hist_batch_selector",
                )
            with b_col2:
                st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
                if st.button("Load Selected Batch", key="hist_load_batch_btn", width="stretch"):
                    if repo is not None:
                        if chosen_batch_id == st.session_state.get("active_batch_id") and st.session_state.get("raw_data") is not None:
                            st.info("This batch is already active in memory.")
                        else:
                            loaded = repo.load_batch(chosen_batch_id)
                            if loaded is not None:
                                _clear_upload_and_dq_state()
                                st.session_state["tx_uploader_nonce"] = int(st.session_state.get("tx_uploader_nonce", 0)) + 1
                                loaded_dtype = str(loaded["batch"].get("dataset_type") or DEFAULT_PIPELINE_ID).strip().lower()
                                if loaded_dtype in {s.pipeline_id for s in list_dataset_pipelines()}:
                                    st.session_state["active_pipeline_id"] = loaded_dtype
                                if loaded["batch"].get("active_threshold") is not None:
                                    st.session_state["threshold"] = float(loaded["batch"]["active_threshold"])
                                st.session_state["results"] = loaded["results_df"]
                                st.session_state["alerts_df"] = loaded["alerts_df"]
                                st.session_state["alert_notes"] = loaded.get("analyst_notes", {})
                                st.session_state["active_batch_id"] = chosen_batch_id
                                st.session_state["alerts_batch_fingerprint"] = f"persisted:{chosen_batch_id}"
                                st.session_state["analyzed_filename"] = loaded["batch"]["source_filename"]
                                st.session_state["raw_data"] = None
                                st.session_state["raw_probabilities"] = None
                                st.session_state["risk_details"] = None
                                st.rerun()

    results = st.session_state["results"]
    if results is None or results.empty:
        if ctx["mode"] == "active_upload" and ctx["ml_ready"]:
            st.info(
                f"Active compatible dataset **{ctx['filename']}** is loaded. Run **Analyze Transactions** "
                "to populate scored transaction history."
            )
        elif ctx["mode"] == "active_upload":
            st.info(
                f"Active dataset **{ctx['filename']}** does not match the active `{ctx['pipeline_label']}` input schema, "
                "so fraud transaction history is unavailable."
            )
        else:
            st.info("No analysed transactions yet. Upload and analyse a CSV file first.")
        st.button(
            "Go to Analyse Transactions  →",
            key="history_goto_analyse",
            type="primary",
            on_click=_navigate_to,
            args=("Analyse Transactions",),
        )
        return

    total, fraud, normal, fraud_rate = _compute_summary(results)
    avg_risk = float(results["Risk Score (0-100)"].mean()) if not results.empty else 0.0
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Detected", f"{fraud:,}")
    c3.metric("Normal Transactions", f"{normal:,}")
    c4.metric("Fraud Percentage", f"{fraud_rate:.2f}%")
    c5.metric("Avg Risk Score", f"{avg_risk:.2f}")

    st.divider()

    # Search and Filters
    f1, f2, f3, f4 = st.columns([2.0, 1.0, 1.05, 1.25])
    with f1:
        search_query = st.text_input(
            "Search Transactions",
            placeholder="Transaction ID, Prediction, Risk Category, Amount...",
        ).strip()
    with f2:
        pred_filter = st.selectbox("Prediction Filter", ["All", "Fraud", "Normal"])
    with f3:
        risk_filter = st.selectbox(
            "Risk Category Filter",
            ["All", "Critical", "High", "Medium", "Low"],
        )
    with f4:
        sort_by = st.selectbox(
            "Sort Order",
            [
                "Transaction ID",
                "Highest Risk Score",
                "Highest Fraud Probability",
                "Highest Amount",
            ],
        )

    filtered = results.copy()
    hist_amt_col = detect_amount_column(filtered)
    if pred_filter != "All":
        filtered = filtered[filtered["Prediction"] == pred_filter]
    if risk_filter != "All":
        filtered = filtered[filtered["Risk Category"] == risk_filter]
    if search_query:
        q = search_query.lower()
        mask = (
            filtered["Transaction ID"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["Prediction"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["Risk Category"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["Risk Level"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["Risk Factors"].astype(str).str.lower().str.contains(q, regex=False)
        )
        if hist_amt_col is not None:
            mask = mask | filtered[hist_amt_col].astype(str).str.lower().str.contains(q, regex=False)
        filtered = filtered[mask]

    if sort_by == "Highest Risk Score":
        filtered = filtered.sort_values("Risk Score (0-100)", ascending=False)
    elif sort_by == "Highest Fraud Probability":
        filtered = filtered.sort_values("Fraud Probability (%)", ascending=False)
    elif sort_by == "Highest Amount" and hist_amt_col is not None:
        filtered = filtered.sort_values(hist_amt_col, ascending=False)
    else:
        filtered = filtered.sort_values("Transaction ID", ascending=True)

    st.caption(f"Showing {len(filtered):,} of {len(results):,} transactions")
    st.dataframe(filtered, width="stretch", hide_index=True)

    # Download Controls
    dl1, dl2, _ = st.columns([1.4, 1.5, 2.1])
    with dl1:
        full_csv = dataframe_to_safe_csv_bytes(results)
        st.download_button(
            "Download Full CSV Report",
            data=full_csv,
            file_name="FraudGuard_Report.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        filtered_csv = dataframe_to_safe_csv_bytes(filtered)
        st.download_button(
            "Download Filtered CSV Report",
            data=filtered_csv,
            file_name="FraudGuard_Filtered_Report.csv",
            mime="text/csv",
            width="stretch",
            disabled=filtered.empty,
        )

    st.divider()

    # Individual Transaction Details Inspector
    st.subheader("Individual Transaction Details")
    selectable_df = filtered if not filtered.empty else results
    tx_ids = selectable_df["Transaction ID"].tolist()
    selected_tx_id = st.selectbox("Select Transaction ID to Inspect", tx_ids)

    tx_row = results[results["Transaction ID"] == selected_tx_id].iloc[0]
    pred_label = str(tx_row["Prediction"])
    badge_cls = "fg-badge-fraud" if pred_label == "Fraud" else "fg-badge-normal"
    explanation = explain_transaction_risk(tx_row, threshold=st.session_state["threshold"])
    margin = explanation["decision_margin_pct"]
    margin_text = (
        f"{margin:+.2f}% vs. threshold ({explanation['classification_threshold_pct']:.0f}%)"
        if margin is not None
        else "N/A"
    )
    factors_html = "".join(
        f"<li style='margin-bottom:0.28rem;'>{html.escape(item)}</li>"
        for item in explanation["risk_factors"]
    )

    hist_rt = _get_pipeline_runtime()
    hist_spec = hist_rt["spec"]
    hist_amt_val = (
        f"{float(tx_row[hist_amt_col]):.2f}"
        if hist_amt_col is not None and hist_amt_col in tx_row and pd.notna(tx_row[hist_amt_col])
        else "Not persisted"
    )
    if "Time" in tx_row and pd.notna(tx_row["Time"]):
        hist_time_label = "Time"
        hist_time_val = f"{float(tx_row['Time']):.1f}"
    elif "step" in tx_row and pd.notna(tx_row["step"]):
        hist_time_label = "Step (hr)"
        hist_time_val = f"{float(tx_row['step']):.0f}"
    else:
        hist_time_label = hist_spec.temporal_field_label
        hist_time_val = "Not persisted"

    has_raw_inputs = all(col in tx_row.index and pd.notna(tx_row[col]) for col in hist_spec.required_raw_columns)
    engineered_row_series: pd.Series | None = None
    if has_raw_inputs:
        if hist_spec.preprocess_fn is not None:
            try:
                engineered_row_series = hist_spec.preprocess_fn(pd.DataFrame([tx_row])).iloc[0]
            except Exception:
                engineered_row_series = None
        else:
            engineered_row_series = tx_row

    det_left, det_right = st.columns([1.15, 1.45])
    with det_left:
        st.markdown(
            f"""
            <div class="fg-glass-card">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.85rem;">
                    <span style="font-family:'JetBrains Mono',monospace;font-size:0.9rem;color:#A1A1AA;">
                        TRANSACTION #{int(tx_row['Transaction ID'])}
                    </span>
                    <span class="{badge_cls}">{html.escape(pred_label.upper())}</span>
                </div>
                <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:0.9rem;margin-bottom:0.95rem;">
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">Model Probability</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.75rem;font-weight:700;color:#FFFFFF;">
                            {explanation['model_probability_pct']:.2f}%
                        </div>
                        <div style="font-size:0.76rem;color:#A1A1AA;">{html.escape(margin_text)}</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">Risk Score (0–100)</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.75rem;font-weight:700;color:#FF5A5F;">
                            {explanation['risk_score']:.2f}
                        </div>
                        <div style="font-size:0.76rem;color:#FDA4AF;">Category: {html.escape(explanation['risk_category'])}</div>
                    </div>
                </div>
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.75rem;border-top:1px solid rgba(255,255,255,0.08);padding-top:0.85rem;">
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">Risk Level (Legacy)</div>
                        <div style="font-weight:600;color:#FFFFFF;margin-top:0.15rem;">{html.escape(explanation['risk_level'])}</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">Amount</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:600;color:#FFFFFF;margin-top:0.15rem;">{html.escape(hist_amt_val)}</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">{html.escape(hist_time_label)}</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:600;color:#FFFFFF;margin-top:0.15rem;">{html.escape(hist_time_val)}</div>
                    </div>
                </div>
                <div style="border-top:1px solid rgba(255,255,255,0.08);margin-top:0.9rem;padding-top:0.8rem;">
                    <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;margin-bottom:0.4rem;">
                        Explainable Risk Factors · Active Indicators: {html.escape(explanation['active_indicators'])}
                    </div>
                    <ul style="margin:0;padding-left:1.15rem;font-size:0.84rem;color:#D4D4D8;">
                        {factors_html}
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if has_raw_inputs:
            with st.expander(f"View All Raw & Model Inputs for This Transaction ({hist_spec.short_label})"):
                raw_table = pd.DataFrame(
                    {
                        "Input Column": list(hist_spec.required_raw_columns),
                        "Raw Value": [str(tx_row[c]) for c in hist_spec.required_raw_columns],
                    }
                )
                st.dataframe(raw_table, width="stretch", hide_index=True)
                if hist_spec.preprocess_fn is not None and engineered_row_series is not None:
                    st.caption(f"Deterministic Engineered Features ({len(hist_rt['features'])} features):")
                    eng_table = pd.DataFrame(
                        {
                            "Engineered Feature": hist_rt["features"],
                            "Value": [float(engineered_row_series[f]) for f in hist_rt["features"]],
                        }
                    )
                    st.dataframe(eng_table, width="stretch", hide_index=True)

    with det_right:
        with st.container(border=True):
            profile_title = (
                "#### Top Feature Magnitudes (V1–V28)"
                if hist_spec.pca_enabled
                else "#### Top Engineered Feature Magnitudes"
            )
            st.markdown(profile_title)
            if has_raw_inputs and engineered_row_series is not None:
                profile_features = [
                    c for c in hist_rt["features"] if c not in ("Time", "Amount", "step", "amount")
                ]
                st.plotly_chart(
                    build_transaction_feature_profile(engineered_row_series, profile_features),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.info(
                    "Raw transaction inputs are not persisted in SQLite for privacy. "
                    "Re-upload a compatible CSV on **Analyse Transactions** to inspect raw feature magnitudes."
                )

    active_batch_id = st.session_state.get("active_batch_id")
    if active_batch_id and repo is not None:
        try:
            batch_events = repo.list_audit_events(batch_id=str(active_batch_id), limit=200)
        except DatabaseError:
            batch_events = []
        if batch_events:
            with st.expander("Batch Audit History (SQLite)", expanded=False):
                audit_df = pd.DataFrame(batch_events)[
                    ["created_at", "event_type", "entity_type", "entity_id", "previous_value", "new_value", "details"]
                ]
                st.dataframe(audit_df, width="stretch", hide_index=True)


def render_model_performance() -> None:
    """Render live model introspection, feature importance, and dataset-specific benchmarks."""
    rt = _get_pipeline_runtime()
    spec = rt["spec"]
    active_model = rt["model"]
    active_scaler = rt["scaler"]
    active_features = rt["features"]
    manifest = rt["manifest"]
    prod_cfg = _get_production_model_display_config()

    _render_section_header(
        "ML Architecture",
        f"Model Performance & Diagnostics · {spec.short_label}",
        "Inspect the active verified model artifact, preprocessing specification, and dataset-isolated evaluation metrics.",
    )
    _render_active_dataset_banner()

    if spec.pipeline_id == "creditcard":
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Algorithm", prod_cfg["algorithm"])
        m2.metric("Estimators", str(getattr(active_model, "n_estimators", "N/A")))
        m3.metric("Input Features", str(prod_cfg["input_features"]))
        m4.metric("Active Fraud Threshold", f"{prod_cfg['active_threshold']:.2f}")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.subheader("Documented Test-Split Benchmark (Credit Card Fraud)")
        st.caption(
            "Metrics recorded from evaluate_model.py on the stratified 80/20 test split (default classifier threshold)."
        )

        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Accuracy", "99.95%")
        b2.metric("Precision (Fraud)", "96.00%")
        b3.metric("Recall (Fraud)", "73.47%")
        b4.metric("F1-Score (Fraud)", "83.24%")
        b5.metric("ROC-AUC", "95.29%")

        st.divider()

        left, right = st.columns([1.35, 1.0])
        with left:
            if hasattr(active_model, "feature_importances_"):
                with st.container(border=True):
                    st.markdown("#### Top 15 Feature Importances")
                    st.plotly_chart(
                        build_feature_importance_chart(
                            active_features,
                            active_model.feature_importances_,
                            top_n=15,
                        ),
                        width="stretch",
                        config={"displayModeBar": False},
                    )

        with right:
            scaler_type = type(active_scaler).__name__ if active_scaler is not None else "None"
            st.markdown(
                f"""
                <div class="fg-glass-card">
                    <h4 style="margin-top:0;">Inference Pipeline Specification</h4>
                    <ul style="line-height:1.8;padding-left:1.2rem;margin-bottom:0.8rem;">
                        <li><strong>Dataset Scope:</strong> <code>{html.escape(spec.display_name)}</code></li>
                        <li><strong>Model Type:</strong> <code>{html.escape(type(active_model).__name__)}</code></li>
                        <li><strong>Scaler:</strong> <code>{html.escape(scaler_type)}</code> (applied to <code>Time</code>, <code>Amount</code>)</li>
                        <li><strong>Scoring Method:</strong> <code>predict_proba()[:, 1]</code></li>
                        <li><strong>Class Weighting:</strong> <code>{html.escape(str(getattr(active_model, "class_weight", "N/A")))}</code></li>
                        <li><strong>Current Decision Rule:</strong> <code>probability ≥ {st.session_state['threshold']:.2f}</code></li>
                    </ul>
                    <p style="font-size:0.86rem;color:#A1A1AA;margin-bottom:0;">
                        All 30 model features (<code>Time</code>, <code>V1</code>–<code>V28</code>, <code>Amount</code>)
                        are verified against <code>models/model_manifest.json</code>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        eval_summary = manifest.get("evaluation_summary") or {}
        test_metrics = eval_summary.get("untouched_test_metrics") or {}
        val_comp = eval_summary.get("validation_model_comparison") or {}
        split_policy = eval_summary.get("split_policy") or {}

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Algorithm", prod_cfg["algorithm"])
        m2.metric("Raw Inputs → Features", f"{len(spec.required_raw_columns)} → {len(active_features)}")
        m3.metric("Max Iterations / Depth", f"{getattr(active_model, 'max_iter', 'N/A')} / {getattr(active_model, 'max_depth', 'N/A')}")
        m4.metric("Active Fraud Threshold", f"{prod_cfg['active_threshold']:.2f}")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.subheader("Verified Chronological Holdout Benchmark (PaySim Test Split: step > 550)")
        st.caption(
            "Recorded on 196,601 unseen PaySim holdout transactions (step > 550; 2,148 fraud / 194,453 normal) "
            "after chronological training (step <= 400) and validation selection (400 < step <= 550)."
        )

        b1, b2, b3, b4, b5, b6 = st.columns(6)
        b1.metric("Accuracy", f"{float(test_metrics.get('accuracy', 0.0)) * 100:.3f}%")
        b2.metric("Precision (Fraud)", f"{float(test_metrics.get('precision', 0.0)) * 100:.2f}%")
        b3.metric("Recall (Fraud)", f"{float(test_metrics.get('recall', 0.0)) * 100:.2f}%")
        b4.metric("F1-Score (Fraud)", f"{float(test_metrics.get('f1', 0.0)) * 100:.2f}%")
        b5.metric("ROC-AUC", f"{float(test_metrics.get('roc_auc', 0.0)) * 100:.3f}%")
        b6.metric("PR-AUC", f"{float(test_metrics.get('pr_auc', 0.0)) * 100:.4f}%")

        st.info(
            "Honest Evaluation Caveat: PaySim is a synthetic mobile-money simulator whose fraud cases follow structured "
            "balance-draining rules in TRANSFER and CASH_OUT transactions. Strong holdout metrics reflect PaySim's "
            "deterministic rules and should not be interpreted directly as real-world banking accuracy."
        )

        st.divider()

        left, right = st.columns([1.35, 1.0])
        with left:
            with st.container(border=True):
                st.markdown("#### Validation Split Model Comparison (400 < step <= 550)")
                comp_rows = []
                label_map = {
                    "logistic_regression_baseline": "Logistic Regression Baseline",
                    "random_forest": "Random Forest (Class-Weighted)",
                    "hist_gradient_boosting": "HistGradientBoosting (Selected)",
                }
                for key_name, metrics_dict in val_comp.items():
                    if isinstance(metrics_dict, dict):
                        comp_rows.append(
                            {
                                "Candidate": label_map.get(key_name, key_name),
                                "Val Thr": metrics_dict.get("threshold"),
                                "Precision": round(float(metrics_dict.get("precision", 0.0)), 4),
                                "Recall": round(float(metrics_dict.get("recall", 0.0)), 4),
                                "F1": round(float(metrics_dict.get("f1", 0.0)), 4),
                                "ROC-AUC": round(float(metrics_dict.get("roc_auc", 0.0)), 6),
                                "PR-AUC": round(float(metrics_dict.get("pr_auc", 0.0)), 6),
                                "FP": metrics_dict.get("fp"),
                                "FN": metrics_dict.get("fn"),
                            }
                        )
                if comp_rows:
                    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
                st.caption(
                    f"Holdout Confusion Matrix @ 0.30/0.50: TN={int(test_metrics.get('tn', 0)):,}, "
                    f"FP={int(test_metrics.get('fp', 0)):,}, FN={int(test_metrics.get('fn', 0)):,}, "
                    f"TP={int(test_metrics.get('tp', 0)):,}. "
                    "Feature attributions for tree-histogram splits are computed via SHAP on the Explainable AI page."
                )

        with right:
            excluded_cols = ", ".join(eval_summary.get("excluded_leakage_columns", ["nameOrig", "nameDest", "isFlaggedFraud", "isFraud"]))
            st.markdown(
                f"""
                <div class="fg-glass-card">
                    <h4 style="margin-top:0;">PaySim Pipeline Specification</h4>
                    <ul style="line-height:1.8;padding-left:1.2rem;margin-bottom:0.8rem;">
                        <li><strong>Dataset Scope:</strong> <code>{html.escape(spec.display_name)}</code></li>
                        <li><strong>Model Type:</strong> <code>{html.escape(type(active_model).__name__)}</code></li>
                        <li><strong>Preprocessing:</strong> <code>18 deterministic behavioral &amp; balance features</code></li>
                        <li><strong>Leakage Excluded:</strong> <code>{html.escape(excluded_cols)}</code></li>
                        <li><strong>Scoring Method:</strong> <code>predict_proba()[:, 1]</code></li>
                        <li><strong>Split Policy:</strong> <code>{html.escape(str(split_policy.get('train', 'step <= 400')))}</code></li>
                        <li><strong>Current Decision Rule:</strong> <code>probability ≥ {st.session_state['threshold']:.2f}</code></li>
                    </ul>
                    <p style="font-size:0.86rem;color:#A1A1AA;margin-bottom:0;">
                        Verified against <code>models/paysim_model_manifest.json</code> independently of Credit Card artifacts.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    results = st.session_state["results"]
    if results is not None and not results.empty:
        perf_amt_col = detect_amount_column(results)
        if perf_amt_col is not None:
            scatter_df = results if perf_amt_col == "Amount" else results.rename(columns={perf_amt_col: "Amount"})
            st.divider()
            with st.container(border=True):
                st.markdown("#### Uploaded Batch: Amount vs. Fraud Probability")
                st.plotly_chart(
                    build_amount_vs_probability_scatter(scatter_df, st.session_state["threshold"]),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        else:
            st.divider()
            st.info(
                "Raw transaction amounts are not persisted in SQLite history for privacy. "
                "Re-upload a compatible CSV on **Analyse Transactions** to view the Amount vs. Probability scatter."
            )


@st.cache_resource
def _get_shap_explainer(pipeline_id: str, _model):
    """Cache the SHAP TreeExplainer instance across reruns per dataset pipeline."""
    return create_tree_explainer(_model)


@st.cache_data(show_spinner=False)
def _compute_cached_global_shap(
    pipeline_id: str, data_fingerprint: str, max_samples: int, _raw_data: pd.DataFrame
) -> dict:
    """Compute and cache global SHAP feature importances keyed on pipeline + dataset content."""
    rt = _get_pipeline_runtime(pipeline_id)
    explainer = _get_shap_explainer(pipeline_id, rt["model"])
    return compute_global_shap(
        _raw_data,
        rt["model"],
        rt["scaler"],
        rt["features"],
        max_samples=max_samples,
        explainer=explainer,
        feature_transform=rt["spec"].preprocess_fn,
    )


@st.cache_data(show_spinner=False)
def _compute_cached_local_shap(pipeline_id: str, row_fingerprint: str, _raw_row_df: pd.DataFrame) -> dict:
    """Compute and cache local SHAP explanation for a single transaction row."""
    rt = _get_pipeline_runtime(pipeline_id)
    explainer = _get_shap_explainer(pipeline_id, rt["model"])
    return explain_transaction_shap(
        _raw_row_df,
        rt["model"],
        rt["scaler"],
        rt["features"],
        explainer=explainer,
        feature_transform=rt["spec"].preprocess_fn,
    )


def _fingerprint_dataframe(df: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()


def render_explainable_ai() -> None:
    """Render global and per-transaction SHAP explanations for analysed transactions."""
    rt = _get_pipeline_runtime()
    spec = rt["spec"]
    active_model = rt["model"]
    active_scaler = rt["scaler"]
    active_features = rt["features"]
    algo_label = _format_algorithm_label(str(rt["manifest"].get("model_type") or type(active_model).__name__))

    _render_section_header(
        "Model Interpretability",
        f"Explainable AI (SHAP) · {spec.short_label}",
        f"Inspect global {algo_label} feature impact and per-transaction SHAP contributions for {spec.display_name}.",
    )
    ctx = _render_active_dataset_banner()

    results = st.session_state["results"]
    raw_data = st.session_state["raw_data"]
    if results is None or results.empty or raw_data is None or raw_data.empty:
        if results is not None and not results.empty and (raw_data is None or raw_data.empty):
            st.info(
                "Persisted transaction history was restored from SQLite without raw feature inputs "
                "(privacy safeguard). Re-upload and analyse a compatible CSV on **Analyse Transactions** "
                "to compute live SHAP explanations."
            )
        elif ctx["mode"] == "active_upload" and ctx["ml_ready"]:
            st.info(
                f"Active compatible dataset **{ctx['filename']}** is loaded. Click **Analyze Transactions** "
                "on **Analyse Transactions** to generate predictions and live SHAP explanations."
            )
        elif ctx["mode"] == "active_upload":
            st.info(
                f"Active dataset **{ctx['filename']}** is incompatible with the `{spec.display_name}` schema, "
                "so SHAP fraud explanations are unavailable."
            )
        else:
            st.info(
                "No analysed transactions available yet. Upload and analyse a CSV on "
                "**Analyse Transactions** to generate SHAP explanations."
            )
        st.button(
            "Go to Analyse Transactions  →",
            key="xai_goto_analyse",
            type="primary",
            on_click=_navigate_to,
            args=("Analyse Transactions",),
        )
        return

    if not is_shap_available():
        st.error(
            "SHAP is not installed in the active environment (`shap` package missing). "
            "Install `shap` to enable TreeExplainer explanations."
        )
        return

    try:
        with st.spinner("Computing SHAP TreeExplainer values..."):
            fp = _fingerprint_dataframe(raw_data)
            global_shap = _compute_cached_global_shap(rt["pipeline_id"], fp, 500, raw_data)
    except ShapUnavailableError as exc:
        st.error(f"SHAP TreeExplainer unavailable: {exc}")
        return
    except Exception as exc:
        st.error(f"Failed to compute SHAP explanations: {exc}")
        return

    # -------- 1. Global Model Explainability --------
    st.subheader("Global Model Explainability")
    sampled_note = (
        f"Evaluated on the first {global_shap['evaluated_rows']:,} of {global_shap['total_rows']:,} analysed transactions."
        if global_shap["sampled"]
        else f"Evaluated across all {global_shap['evaluated_rows']:,} analysed transactions."
    )
    space_note = "probability" if 0.0 <= float(global_shap["base_value"]) <= 1.0 else "log-odds margin"
    st.caption(
        f"{sampled_note} Values measure each feature's average shift on the {algo_label} Fraud-class "
        f"(class index {global_shap['fraud_class_index']}) {space_note} starting from base value {global_shap['base_value']:.4f}."
    )

    importance_df = global_shap["importance_df"]
    g_left, g_right = st.columns([1.35, 1.0])
    with g_left:
        with st.container(border=True):
            st.markdown("#### Global SHAP Feature Importance (Top 15)")
            st.plotly_chart(
                build_global_shap_chart(importance_df, top_n=15),
                width="stretch",
                config={"displayModeBar": False},
            )

    with g_right:
        top3 = importance_df.head(3)["Feature"].tolist()
        top3_txt = ", ".join(top3)
        feature_note_html = (
            "Note: Components <code>V1</code>–<code>V28</code> are anonymized PCA transformations; "
            "<code>Time</code> and <code>Amount</code> are evaluated after applying the trained <code>StandardScaler</code>."
            if spec.pca_enabled
            else "Note: PaySim SHAP contributions are evaluated across the 18 deterministic balance &amp; behavioral features derived from raw inputs (zero identifier/target leakage)."
        )
        st.markdown(
            f"""
            <div class="fg-glass-card">
                <h4 style="margin-top:0;">How Features Drive Predictions</h4>
                <p style="line-height:1.65;">
                    Across the analysed batch, the strongest global {html.escape(algo_label)} drivers are
                    <strong>{html.escape(top3_txt)}</strong>.
                    <strong>Mean |SHAP|</strong> reflects how strongly a feature shifts the Fraud {space_note}
                    regardless of direction, while <strong>Mean Signed SHAP</strong> shows
                    whether the feature typically pushes predictions toward Fraud (<code>+</code>) or Normal (<code>-</code>).
                </p>
                <p style="font-size:0.84rem;color:#A1A1AA;margin-bottom:0;">
                    {feature_note_html}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(importance_df.head(10), width="stretch", hide_index=True)

    st.divider()

    # -------- 2. Individual Transaction Explanation --------
    st.subheader("Individual Transaction Explanation")
    tx_ids = results["Transaction ID"].tolist()
    selected_tx_id = st.selectbox(
        "Select Transaction ID to Explain",
        tx_ids,
        key="xai_tx_selector",
    )
    tx_pos = int(selected_tx_id) - 1
    tx_row = results.iloc[tx_pos]
    raw_row_df = raw_data.iloc[[tx_pos]]

    try:
        if tx_pos < global_shap["evaluated_rows"]:
            local_shap = explain_transaction_shap(
                raw_row_df,
                active_model,
                active_scaler,
                active_features,
                precomputed_shap_vector=global_shap["shap_matrix"][tx_pos],
                precomputed_transformed_row=global_shap["transformed_inputs"].iloc[tx_pos],
                base_value=global_shap["base_value"],
                feature_transform=spec.preprocess_fn,
            )
        else:
            row_fp = _fingerprint_dataframe(raw_row_df)
            local_shap = _compute_cached_local_shap(rt["pipeline_id"], row_fp, raw_row_df)
    except Exception as exc:
        st.error(f"Unable to compute local SHAP explanation for Transaction #{selected_tx_id}: {exc}")
        return

    # -------- 4. Separated Prediction Context --------
    threshold_pct = st.session_state["threshold"] * 100.0
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Model Fraud Probability", f"{float(tx_row['Fraud Probability (%)']):.2f}%")
    p2.metric("Prediction", str(tx_row["Prediction"]))
    p3.metric("Classification Threshold", f"{threshold_pct:.0f}%")
    p4.metric("Risk Score (0–100)", f"{float(tx_row['Risk Score (0-100)']):.2f}")
    p5.metric("Risk Category", str(tx_row["Risk Category"]))

    st.markdown(
        f"""
        <div class="fg-glass-card">
            <div style="font-size:0.74rem;color:#FF5A5F;font-family:'JetBrains Mono',monospace;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.35rem;">
                SHAP Model Explanation · Transaction #{int(selected_tx_id)}
            </div>
            <p style="margin:0 0 0.5rem 0;color:#F4F4F5;line-height:1.62;">
                {html.escape(local_shap['summary_text'])}
            </p>
            <div style="font-size:0.8rem;color:#A1A1AA;font-family:'JetBrains Mono',monospace;">
                SHAP Base Value: {local_shap['base_value']:.4f} · Net SHAP Shift: {local_shap['net_shap_shift']:+.4f} ·
                SHAP Output Sum: {local_shap['shap_output_sum']:.4f} (distinct from Risk Score {float(tx_row['Risk Score (0-100)']):.2f}/100)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_chart, c_tables = st.columns([1.3, 1.0])
    with c_chart:
        with st.container(border=True):
            st.markdown("#### Local SHAP Feature Contributions (Top 12)")
            st.plotly_chart(
                build_local_shap_chart(local_shap["contributions_df"], top_n=12),
                width="stretch",
                config={"displayModeBar": False},
            )

    with c_tables:
        with st.container(border=True):
            st.markdown("#### Pushing Towards Fraud (+SHAP)")
            if local_shap["top_positive"].empty:
                st.info("No features pushed this prediction towards Fraud.")
            else:
                st.dataframe(
                    local_shap["top_positive"][["Feature", "Raw Value", "SHAP Value"]].head(6),
                    width="stretch",
                    hide_index=True,
                )

            st.markdown("#### Pushing Towards Normal (-SHAP)")
            if local_shap["top_negative"].empty:
                st.info("No features pushed this prediction towards Normal.")
            else:
                st.dataframe(
                    local_shap["top_negative"][["Feature", "Raw Value", "SHAP Value"]].head(6),
                    width="stretch",
                    hide_index=True,
                )

    with st.expander(f"View All {len(active_features)} SHAP Feature Contributions for This Transaction"):
        st.dataframe(local_shap["contributions_df"], width="stretch", hide_index=True)


@st.cache_data(show_spinner=False)
def _generate_cached_pdf(
    cache_key: str,
    _results_df: pd.DataFrame | None,
    _dq_report: dict | None,
    _alerts_df: pd.DataFrame | None,
    _global_shap: dict | None,
    _local_shap: dict | None,
    selected_tx_id: int | None,
    model_info: dict,
    model_eval: dict | None,
    threshold: float,
    dataset_filename: str | None,
    selected_sections: tuple[str, ...],
    dataset_type_label: str | None = None,
) -> bytes:
    """Generate and cache ReportLab PDF bytes keyed on session content fingerprints."""
    return generate_pdf_report(
        results_df=_results_df,
        dq_report=_dq_report,
        alerts_df=_alerts_df,
        global_shap=_global_shap,
        local_shap=_local_shap,
        selected_tx_id=selected_tx_id,
        model_info=model_info,
        model_eval=model_eval,
        threshold=threshold,
        dataset_filename=dataset_filename,
        selected_sections=selected_sections,
        dataset_type_label=dataset_type_label,
    )


def render_pdf_reports() -> None:
    """Render report configuration, live preview summary, and ReportLab PDF download."""
    _render_section_header(
        "Executive Reporting",
        "PDF Reports & Analytics",
        "Configure, preview, and download multi-page ReportLab fraud analytics reports from active session data.",
    )
    _render_active_dataset_banner()

    results = st.session_state["results"]
    raw_data = st.session_state["raw_data"]
    raw_probs = st.session_state["raw_probabilities"]
    dq_report = st.session_state["dq_report"]
    alerts_df = st.session_state["alerts_df"]
    threshold = float(st.session_state["threshold"])

    has_tx = results is not None and not results.empty
    has_dq = dq_report is not None

    if not has_tx and not has_dq:
        st.info(
            "No analysed transaction predictions or Data Quality diagnostics are available yet. "
            "Run **Analyse Transactions** or **Data Quality** first so the report reflects real session data."
        )
        c1, c2, _ = st.columns([1.4, 1.2, 2.4])
        with c1:
            st.button(
                "Go to Analyse Transactions  →",
                key="pdf_goto_analyse",
                type="primary",
                width="stretch",
                on_click=_navigate_to,
                args=("Analyse Transactions",),
            )
        with c2:
            st.button(
                "Go to Data Quality",
                key="pdf_goto_dq",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Data Quality",),
            )
        return

    dataset_name = (
        st.session_state.get("analyzed_filename")
        or st.session_state.get("dq_filename")
        or "Analysed Session Dataset"
    )

    # Report Configuration
    with st.container(border=True):
        st.markdown("#### Report Configuration")
        cfg_left, cfg_right = st.columns([1.2, 1.0])
        with cfg_left:
            report_mode = st.radio(
                "Report Scope",
                ["Complete Report (All Sections)", "Custom Section Selection"],
                horizontal=True,
                key="pdf_report_mode",
            )
            if report_mode == "Complete Report (All Sections)":
                selected_sections = list(REPORT_SECTIONS)
            else:
                selected_sections = st.multiselect(
                    "Select Sections to Include",
                    list(REPORT_SECTIONS),
                    default=list(REPORT_SECTIONS),
                    key="pdf_selected_sections",
                )

        with cfg_right:
            raw_filename = st.text_input(
                "Report Filename",
                value="FraudGuard_Analytics_Report",
                key="pdf_filename_input",
                help="Special characters and path separators are automatically sanitized.",
            )
            safe_filename = sanitize_pdf_filename(raw_filename)
            st.caption(f"Output filename: `{safe_filename}`")

            selected_tx_id = None
            if has_tx and "Explainable AI Report" in selected_sections:
                sorted_tx_ids = (
                    results.sort_values("Risk Score (0-100)", ascending=False)["Transaction ID"]
                    .astype(int)
                    .tolist()
                )
                selected_tx_id = st.selectbox(
                    "Transaction for Individual SHAP Explanation",
                    sorted_tx_ids,
                    key="pdf_tx_selector",
                )

    if not selected_sections:
        st.warning("Select at least one report section to preview and download the PDF.")
        return

    # Gather real optional SHAP & model evaluation metrics (never fabricated)
    pdf_rt = _get_pipeline_runtime()
    pdf_spec = pdf_rt["spec"]
    pdf_model = pdf_rt["model"]
    pdf_scaler = pdf_rt["scaler"]
    pdf_features = pdf_rt["features"]

    global_shap = None
    local_shap = None
    shap_note = "Unavailable (not requested or no analysed batch)"
    if has_tx and raw_data is not None and not raw_data.empty and "Explainable AI Report" in selected_sections:
        if not is_shap_available():
            shap_note = "Unavailable (`shap` package not installed)"
        else:
            try:
                fp = _fingerprint_dataframe(raw_data)
                global_shap = _compute_cached_global_shap(pdf_rt["pipeline_id"], fp, 500, raw_data)
                if selected_tx_id is not None:
                    tx_pos = int(selected_tx_id) - 1
                    raw_row_df = raw_data.iloc[[tx_pos]]
                    if tx_pos < global_shap["evaluated_rows"]:
                        local_shap = explain_transaction_shap(
                            raw_row_df,
                            pdf_model,
                            pdf_scaler,
                            pdf_features,
                            precomputed_shap_vector=global_shap["shap_matrix"][tx_pos],
                            precomputed_transformed_row=global_shap["transformed_inputs"].iloc[tx_pos],
                            base_value=global_shap["base_value"],
                            feature_transform=pdf_spec.preprocess_fn,
                        )
                    else:
                        row_fp = _fingerprint_dataframe(raw_row_df)
                        local_shap = _compute_cached_local_shap(pdf_rt["pipeline_id"], row_fp, raw_row_df)
                shap_note = f"Ready ({global_shap['evaluated_rows']:,} rows evaluated)"
            except Exception as exc:
                shap_note = f"Unavailable ({exc})"

    model_eval = compute_batch_model_evaluation(raw_data, results, raw_probs)
    model_info = {
        "model_type": type(pdf_model).__name__,
        "n_estimators": getattr(pdf_model, "n_estimators", getattr(pdf_model, "max_iter", "N/A")),
        "n_features": len(pdf_features),
        "dataset_pipeline": pdf_spec.display_name,
    }

    preview = build_report_preview_summary(
        results_df=results,
        dq_report=dq_report,
        alerts_df=alerts_df,
        threshold=threshold,
        dataset_filename=dataset_name,
        global_shap=global_shap,
        model_eval=model_eval,
        dataset_type_label=pdf_spec.display_name,
    )

    # Preview Summary Before Downloading
    st.subheader("Report Preview Summary")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Analysed Transactions", f"{preview['total_transactions']:,}")
    p2.metric(
        "Predicted Fraud",
        f"{preview['fraud_count']:,} ({preview['fraud_percentage']:.2f}%)",
    )
    p3.metric("Avg Risk Score", f"{preview['avg_risk_score']:.2f}")
    p4.metric(
        "Data Quality Score",
        f"{preview['data_quality_score']:.2f}/100"
        if preview["data_quality_score"] is not None
        else "Unavailable",
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Alerts", f"{preview['alert_kpis']['total_alerts']:,}")
    s2.metric("Critical / High Risk", f"{preview['risk_categories']['Critical']} / {preview['risk_categories']['High']}")
    s3.metric("SHAP Explainability", "Ready" if global_shap is not None else "Unavailable")
    s4.metric("Live Model Eval", "Computed" if model_eval is not None else "No Labels")

    st.caption(
        f"Sections selected ({len(selected_sections)}): {', '.join(selected_sections)} · "
        f"SHAP status: {shap_note} · "
        + (
            "Model evaluation computed from ground-truth labels in dataset."
            if model_eval is not None
            else "Live model evaluation unavailable (no ground-truth labels in analysed batch; hardcoded benchmarks are omitted)."
        )
    )

    # Build & cache PDF in memory
    results_fp = _fingerprint_dataframe(results) if has_tx else "none"
    alerts_fp = (
        _fingerprint_dataframe(alerts_df)
        if alerts_df is not None and not alerts_df.empty
        else "none"
    )
    dq_target_col = (
        dq_report.get("target_imbalance", {}).get("target_column")
        if dq_report is not None
        else None
    )
    dq_key = (
        f"{dq_report['total_rows']}:{dq_report['total_columns']}:{dq_report['data_quality_score']}:"
        f"{dq_report['total_missing_cells']}:{dq_report['duplicate_rows']}:{dq_target_col or 'none'}"
        if dq_report is not None
        else "none"
    )
    upload_sig = st.session_state.get("uploaded_signature") or "none"
    cache_key = f"{pdf_rt['pipeline_id']}|{results_fp}|{alerts_fp}|{dq_key}|{upload_sig}|{selected_tx_id}|{threshold}|{dataset_name}|{global_shap is not None}|{model_eval is not None}"

    try:
        with st.spinner("Generating ReportLab PDF report..."):
            pdf_bytes = _generate_cached_pdf(
                cache_key,
                results,
                dq_report,
                alerts_df,
                global_shap,
                local_shap,
                selected_tx_id,
                model_info,
                model_eval,
                threshold,
                dataset_name,
                tuple(selected_sections),
                dataset_type_label=pdf_spec.display_name,
            )
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=safe_filename,
            mime="application/pdf",
            type="primary",
            key="pdf_download_btn",
        )
        st.caption(f"PDF generated in memory ({len(pdf_bytes) / 1024:.1f} KB) and ready to download.")
    except Exception:
        st.error("PDF generation failed due to an unexpected formatting or rendering error.")


def render_about_fraudguard() -> None:
    """Render About FraudGuard, Technology Stack, and Project Information."""
    focus = st.session_state.get("about_focus", "About FraudGuard")
    _render_section_header(
        "System Documentation",
        "About FraudGuard",
        f"Architecture, technology stack, and project notes · Focused: {focus}",
    )

    c1, c2 = st.columns(2)
    with c1:
        about_cls = "fg-animated-border" if focus == "About FraudGuard" else "fg-glass-card"
        st.markdown(
            f"""
            <div class="{about_cls}">
                <h4 style="margin-top:0;">About FraudGuard</h4>
                <p style="line-height:1.68;">
                    <strong>FraudGuard</strong> is a multi-dataset analyst-assisted fraud detection and universal CSV diagnostics
                    platform supporting both Credit Card PCA batches (30 features) and PaySim Mobile Money batches
                    (7 raw transactional inputs expanded into 18 deterministic balance/behavioral features).
                </p>
                <p style="line-height:1.68;margin-bottom:0;">
                    Analysts can tune decision thresholds dynamically, inspect SHAP explanations, triage alerts with
                    local SQLite persistence and append-only audit logs, and export protected CSV and PDF reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        tech_cls = "fg-animated-border" if focus == "Technology Stack" else "fg-glass-card"
        st.markdown(
            f"""
            <div class="{tech_cls}">
                <h4 style="margin-top:0;">Technology Stack</h4>
                <ul style="line-height:1.85;padding-left:1.2rem;margin-bottom:0;">
                    <li><strong>Frontend &amp; App Runtime:</strong> Streamlit, Custom CSS &amp; Plotly</li>
                    <li><strong>Machine Learning &amp; XAI:</strong> Scikit-learn (RandomForestClassifier + StandardScaler for Credit Card; HistGradientBoostingClassifier for PaySim) &amp; SHAP TreeExplainer</li>
                    <li><strong>Governance &amp; Security:</strong> SHA-256 Model Manifest, CSV Formula &amp; PDF XML Escaping</li>
                    <li><strong>Persistence &amp; Reporting:</strong> SQLite (WAL + Append-Only Audit Log) &amp; ReportLab PDFs</li>
                    <li><strong>Data &amp; Offline Audits:</strong> Pandas, NumPy, SciPy, Matplotlib &amp; Seaborn</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    proj_cls = "fg-animated-border" if focus == "Project Information" else "fg-glass-card"
    st.markdown(
        f"""
        <div class="{proj_cls}">
            <h4 style="margin-top:0;">Project Information &amp; Responsible Use</h4>
            <p style="line-height:1.68;">
                The Credit Card Random Forest classifier is trained on anonymized PCA features (<code>V1</code>–<code>V28</code>)
                with scaled <code>Time</code> and <code>Amount</code>. The PaySim Mobile Money HistGradientBoosting classifier
                is trained chronologically on <code>step &lt;= 400</code> with strict exclusion of identifier/leakage fields
                (<code>nameOrig</code>, <code>nameDest</code>, <code>isFlaggedFraud</code>, <code>isFraud</code>).
                Raw training dataset records are never exposed in the dashboard UI.
            </p>
            <p style="line-height:1.68;margin-bottom:0.4rem;">
                <strong>Disclaimer:</strong> Fraud probability scores are model outputs intended for
                educational and demonstration workflows, not standalone real-world financial authorization.
            </p>
            <div style="font-size:0.85rem;color:#A1A1AA;">
                Author: <strong>Divyansh Soni</strong> · B.Tech – Computer Science Engineering (AI &amp; Data Science)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------- FOOTER ----------------

def render_footer() -> None:
    """Render minimal Vexor-inspired footer with working navigation buttons."""
    with st.container(key="fg_footer"):
        f_left, f_right = st.columns([1.6, 3.4])
        with f_left:
            st.markdown(
                """
                <div class="fg-footer-brand">FraudGuard</div>
                <div class="fg-footer-tagline">"Smarter Detection. Safer Transactions."</div>
                """,
                unsafe_allow_html=True,
            )
        with f_right:
            b1, b2, b3 = st.columns(3)
            with b1:
                st.button(
                    "About FraudGuard",
                    key="footer_about_btn",
                    width="stretch",
                    on_click=_navigate_to,
                    args=("About FraudGuard", "About FraudGuard"),
                )
            with b2:
                st.button(
                    "Technology Stack",
                    key="footer_tech_btn",
                    width="stretch",
                    on_click=_navigate_to,
                    args=("About FraudGuard", "Technology Stack"),
                )
            with b3:
                st.button(
                    "Project Information",
                    key="footer_info_btn",
                    width="stretch",
                    on_click=_navigate_to,
                    args=("About FraudGuard", "Project Information"),
                )

        st.markdown(
            '<div class="fg-footer-copy">Copyright © 2026 FraudGuard.</div>',
            unsafe_allow_html=True,
        )


# ---------------- MAIN ROUTING ----------------

render_sidebar()
render_navbar()

active_page = st.session_state["active_page"]
if active_page == "Overview":
    render_overview()
elif active_page == "Analyse Transactions":
    render_analyse_transactions()
elif active_page == "Data Quality":
    render_data_quality()
elif active_page == "Transaction Trend Analysis":
    render_trend_analysis()
elif active_page == "Fraud Monitoring Center":
    render_fraud_monitoring_center()
elif active_page == "Transaction History":
    render_transaction_history()
elif active_page == "Model Performance":
    render_model_performance()
elif active_page == "Explainable AI":
    render_explainable_ai()
elif active_page == "PDF Reports & Analytics":
    render_pdf_reports()
elif active_page == "About FraudGuard":
    render_about_fraudguard()

render_footer()
_maybe_scroll_to_top()
