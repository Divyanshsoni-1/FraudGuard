"""Shared Streamlit runtime services (pipelines, persistence, SHAP, PDF, and page switching) for FraudGuard views."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core.data_quality import analyze_target_distribution
from core.database import DEFAULT_DB_PATH, DatabaseError
from core.dataset_registry import (
    DEFAULT_PIPELINE_ID,
    load_pipeline_artifacts,
    verify_pipeline_artifact,
)
from core.explainability import (
    compute_global_shap,
    create_tree_explainer,
    explain_transaction_shap,
)
from core.model_governance import ModelVerificationError
from core.monitoring import sync_alerts_with_results, update_alert_status
from core.pdf_report import generate_pdf_report
from core.privacy_mode import (
    MODE_AUTHENTICATED,
    resolve_deployment_mode,
    resolve_persistence_context,
    resolve_upload_limits,
)
from core.repository import FraudGuardRepository
from core.risk_scoring import score_transactions
from ui.state import (
    NO_TARGET_OPTION,
    get_active_dataset_context,
    on_target_selector_change,
    reset_all_dataset_state,
    restore_persisted_batch_into_state,
)

BASE_DIR: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = BASE_DIR / "assets"

PAGE_SPECS: tuple[dict[str, str], ...] = (
    {"title": "Dashboard", "path": "views/dashboard.py", "url_path": "dashboard", "icon": ":material/space_dashboard:"},
    {"title": "Analyse Transactions", "path": "views/analyse_transactions.py", "url_path": "analyse-transactions", "icon": ":material/upload_file:"},
    {"title": "Data Quality", "path": "views/data_quality.py", "url_path": "data-quality", "icon": ":material/fact_check:"},
    {"title": "Analytics", "path": "views/analytics.py", "url_path": "analytics", "icon": ":material/query_stats:"},
    {"title": "Transaction History", "path": "views/transaction_history.py", "url_path": "transaction-history", "icon": ":material/history:"},
    {"title": "Model Insights", "path": "views/model_insights.py", "url_path": "model-insights", "icon": ":material/psychology:"},
    {"title": "Reports", "path": "views/reports.py", "url_path": "reports", "icon": ":material/description:"},
    {"title": "Settings", "path": "views/settings.py", "url_path": "settings", "icon": ":material/tune:"},
)

PAGE_TITLE_TO_PATH: dict[str, str] = {spec["title"]: spec["path"] for spec in PAGE_SPECS}
PAGE_TITLES: list[str] = [spec["title"] for spec in PAGE_SPECS]


def switch_to_page(page_title: str, about_focus: str | None = None) -> None:
    """Switch to any of the 8 registered FraudGuard pages cleanly using st.switch_page."""
    if about_focus is not None:
        st.session_state["about_focus"] = about_focus
    st.session_state["active_page"] = page_title
    st.session_state["_scroll_top"] = True
    target_path = PAGE_TITLE_TO_PATH.get(page_title)
    if target_path:
        st.switch_page(target_path)


@st.cache_resource
def load_pipeline_cached(pipeline_id: str):
    """Verify and cache model bundle, verification metadata, and pipeline spec."""
    return load_pipeline_artifacts(pipeline_id)


def get_default_threshold() -> float:
    """Read the verified default threshold without exposing internal filenames."""
    try:
        _, verif, spec = load_pipeline_cached(DEFAULT_PIPELINE_ID)
        manifest = verif.get("manifest") or {}
        return float(manifest.get("default_threshold", spec.default_threshold_fallback))
    except ModelVerificationError:
        return 0.30
    except Exception:
        return 0.30


def extract_amount_baseline(
    target_scaler=None,
    *,
    manifest_data: dict[str, Any] | None = None,
    amount_field: str = "Amount",
) -> tuple[float, float] | None:
    """Safely extract training baseline (mean, scale/std) from scaler or verified manifest."""
    if target_scaler is not None:
        scaler_cols = list(getattr(target_scaler, "feature_names_in_", ["Time", "Amount"]))
        if amount_field in scaler_cols and hasattr(target_scaler, "mean_") and hasattr(target_scaler, "scale_"):
            idx = scaler_cols.index(amount_field)
            return float(target_scaler.mean_[idx]), float(target_scaler.scale_[idx])

    ref = (manifest_data or {}).get("training_reference_profile")
    if isinstance(ref, dict):
        qmap = ref.get("feature_quantiles", {})
        if isinstance(qmap, dict) and amount_field in qmap and isinstance(qmap[amount_field], dict):
            mean_val = qmap[amount_field].get("mean")
            std_val = qmap[amount_field].get("std")
            if mean_val is not None and std_val is not None and float(std_val) > 0:
                return float(mean_val), float(std_val)
    return None


def get_pipeline_runtime(pipeline_id: str | None = None) -> dict[str, Any]:
    """Resolve verified artifacts, manifest, and amount baseline for an internal pipeline ID."""
    resolved_id = str(pipeline_id or st.session_state.get("active_pipeline_id") or DEFAULT_PIPELINE_ID).strip().lower()
    bundle_obj, verif, spec = load_pipeline_cached(resolved_id)
    active_model = bundle_obj["model"]
    active_scaler = bundle_obj.get("scaler")
    active_features = list(bundle_obj["features"])
    manifest = verif.get("manifest") or {}
    imp_map = (
        {col: float(imp) for col, imp in zip(active_features, active_model.feature_importances_)}
        if hasattr(active_model, "feature_importances_")
        else None
    )
    return {
        "pipeline_id": resolved_id,
        "spec": spec,
        "bundle": bundle_obj,
        "verification": verif,
        "manifest": manifest,
        "model": active_model,
        "scaler": active_scaler,
        "features": active_features,
        "amount_baseline": extract_amount_baseline(
            active_scaler,
            manifest_data=manifest,
            amount_field=spec.amount_field,
        ),
        "feature_importances": imp_map,
    }


def get_public_status_summary() -> dict[str, Any]:
    """Return strictly dataset-agnostic status telemetry for shared navigation/chrome."""
    ctx = get_active_dataset_context()
    if ctx["mode"] == "empty":
        screening_status = "Awaiting CSV Upload"
    elif ctx["mode"] == "restored_history":
        screening_status = "Historical Session Restored"
    elif ctx["ml_ready"] and ctx["scored"]:
        screening_status = "Fraud Screening Complete"
    elif ctx["ml_ready"]:
        screening_status = "Automated Screening Ready"
    else:
        screening_status = "Universal Diagnostics Only"
    return {
        "screening_status": screening_status,
        "active_threshold": float(st.session_state.get("threshold", 0.30)),
    }


def verify_all_internal_engines() -> dict[str, Any]:
    """Verify integrity across all internal registered engines cleanly without leaking names."""
    all_ok = True
    checked_count = 0
    for pid in ("creditcard", "paysim"):
        checked_count += 1
        try:
            v = verify_pipeline_artifact(pid)
            if not v.get("verified", False):
                all_ok = False
        except Exception:
            all_ok = False
    return {
        "all_verified": all_ok,
        "engine_count": checked_count,
    }


# ---------------- PERSISTENCE & DEPLOYMENT PRIVACY ----------------

def _get_runtime_secrets() -> Any:
    """Return st.secrets safely without raising when secrets.toml is absent or unreadable."""
    try:
        return getattr(st, "secrets", None)
    except Exception:
        return None


def get_upload_limits() -> dict[str, Any]:
    """Resolve active upload byte/row bounds (25 MB / 100k cloud default, 200 MB / 500k local)."""
    return resolve_upload_limits(secrets=_get_runtime_secrets())


def get_persistence_status() -> dict[str, Any]:
    """Resolve current deployment persistence policy safely from verified server-side context."""
    secrets = _get_runtime_secrets()
    st_user = None
    request_headers = None
    if resolve_deployment_mode(secrets=secrets) == MODE_AUTHENTICATED:
        try:
            st_user = getattr(st, "user", None)
        except Exception:
            st_user = None
        try:
            ctx_obj = getattr(st, "context", None)
            request_headers = getattr(ctx_obj, "headers", None) if ctx_obj is not None else None
        except Exception:
            request_headers = None
    return resolve_persistence_context(
        st_user=st_user,
        request_headers=request_headers,
        secrets=secrets,
    )


def get_db_path() -> Path | str | None:
    """Return active authorized SQLite path, or None when persistence is disabled."""
    return get_persistence_status().get("db_path")


def _enforce_authenticated_session_boundary(p_ctx: dict[str, Any]) -> None:
    """Clear in-session analytical data if authenticated identity changes inside the same tab."""
    if p_ctx.get("configured_mode") != MODE_AUTHENTICATED:
        return
    current_ns = p_ctx.get("user_namespace")
    prior_ns = st.session_state.get("_auth_user_namespace", "__unset__")
    if prior_ns != "__unset__" and prior_ns != current_ns:
        reset_all_dataset_state()
        st.session_state.pop("_backup_snapshot_bytes", None)
    st.session_state["_auth_user_namespace"] = current_ns


def get_repository() -> FraudGuardRepository | None:
    """Return isolated SQLite repository when enabled, or None in Restricted Ephemeral Mode."""
    p_ctx = get_persistence_status()
    _enforce_authenticated_session_boundary(p_ctx)
    if not p_ctx.get("persistence_enabled") or p_ctx.get("db_path") is None:
        return None
    try:
        return FraudGuardRepository(db_path=p_ctx["db_path"])
    except DatabaseError:
        st.session_state["persistence_notice"] = (
            "Local persistence storage is temporarily unavailable; operating in session-only mode."
        )
        return None


def restore_persisted_history_if_needed() -> None:
    """Restore latest batch on startup ONLY in isolated authenticated or local single-user modes."""
    p_ctx = get_persistence_status()
    _enforce_authenticated_session_boundary(p_ctx)
    if not p_ctx.get("persistence_enabled"):
        st.session_state["persisted_restored"] = True
        return
    if st.session_state.get("persisted_restored"):
        return
    st.session_state["persisted_restored"] = True
    if st.session_state.get("results") is not None:
        return
    repo = get_repository()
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
    restore_persisted_batch_into_state(restored)


# ---------------- SCORING, ALERTS & THRESHOLD ----------------

def fingerprint_dataframe(df: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()


def build_results_dataframe(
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
    results["Risk Level"] = results["Fraud Probability (%)"].apply(
        lambda x: "High" if x >= 75 else "Medium" if x >= 30 else "Low"
    )

    if risk_details is None:
        rt = get_pipeline_runtime(pipeline_id)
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


def sync_results_alert_status(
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


def persist_compatible_batch(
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
    repo = get_repository()
    if repo is None:
        return
    rt = get_pipeline_runtime(pipeline_id)
    rt_manifest = rt["manifest"]
    try:
        saved = repo.save_analysis_batch(
            results_df=results_df,
            alerts_df=alerts_df,
            source_filename=filename,
            dataset_fingerprint=fingerprint,
            active_threshold=float(threshold),
            model_id=str(rt_manifest.get("model_id") or "FraudGuard Screening Engine"),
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


def sync_threshold(new_threshold: float) -> None:
    """Update threshold and recompute Prediction only; Risk Score and Risk Category remain invariant."""
    st.session_state["threshold"] = float(new_threshold)
    if (
        st.session_state.get("raw_data") is not None
        and st.session_state.get("raw_probabilities") is not None
    ):
        active_pid = str(st.session_state.get("active_pipeline_id") or DEFAULT_PIPELINE_ID)
        rt = get_pipeline_runtime(active_pid)
        if st.session_state.get("risk_details") is None:
            st.session_state["risk_details"] = score_transactions(
                st.session_state["raw_data"],
                st.session_state["raw_probabilities"],
                expected_features=rt["features"],
                feature_importances=rt["feature_importances"],
                amount_baseline=rt["amount_baseline"],
            )
        updated_results = build_results_dataframe(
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
        updated_results = sync_results_alert_status(
            updated_results,
            st.session_state.get("alerts_df"),
        )
        st.session_state["results"] = updated_results
        if st.session_state.get("active_batch_id"):
            fp = st.session_state.get("uploaded_signature") or fingerprint_dataframe(st.session_state["raw_data"])
            persist_compatible_batch(
                updated_results,
                st.session_state.get("alerts_df"),
                filename=st.session_state.get("analyzed_filename"),
                fingerprint=str(fp),
                threshold=st.session_state["threshold"],
                batch_id=st.session_state["active_batch_id"],
                pipeline_id=active_pid,
            )


def on_threshold_slider_change(widget_key: str = "threshold_slider") -> None:
    """Sync threshold state immediately when a threshold slider changes."""
    if widget_key in st.session_state:
        sync_threshold(float(st.session_state[widget_key]))


def apply_monitoring_action(alerts_df: pd.DataFrame, alert_id: str, action: str) -> None:
    """Apply alert triage transition in session state, persist to SQLite, and log audit event."""
    updated_alerts = update_alert_status(alerts_df, alert_id, action)
    st.session_state["alerts_df"] = updated_alerts
    st.session_state["results"] = sync_results_alert_status(
        st.session_state.get("results"),
        updated_alerts,
    )
    batch_id = st.session_state.get("active_batch_id")
    if batch_id:
        repo = get_repository()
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


def compute_summary(results: pd.DataFrame | None) -> tuple[int, int, int, float]:
    """Return (total, fraud, normal, fraud_rate) from current results."""
    if results is None or results.empty:
        return 0, 0, 0, 0.0
    total = len(results)
    fraud = int((results["Prediction"] == "Fraud").sum())
    normal = int((results["Prediction"] == "Normal").sum())
    fraud_rate = (fraud / total * 100.0) if total > 0 else 0.0
    return total, fraud, normal, fraud_rate


def to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/non-finite values into strict RFC-8259 JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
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
        return [to_json_safe(v) for v in obj.tolist()]
    return obj


# ---------------- SHAP & PDF CACHING ----------------

@st.cache_resource
def get_shap_explainer(pipeline_id: str, _model):
    """Cache the SHAP TreeExplainer instance across reruns per internal pipeline."""
    return create_tree_explainer(_model)


@st.cache_data(show_spinner=False, max_entries=16, ttl=3600)
def compute_cached_global_shap(
    pipeline_id: str, data_fingerprint: str, max_samples: int, _raw_data: pd.DataFrame
) -> dict[str, Any]:
    """Compute and cache global SHAP feature importances keyed on pipeline + dataset content."""
    rt = get_pipeline_runtime(pipeline_id)
    explainer = get_shap_explainer(pipeline_id, rt["model"])
    return compute_global_shap(
        _raw_data,
        rt["model"],
        rt["scaler"],
        rt["features"],
        max_samples=max_samples,
        explainer=explainer,
        feature_transform=rt["spec"].preprocess_fn,
    )


@st.cache_data(show_spinner=False, max_entries=32, ttl=3600)
def compute_cached_local_shap(
    pipeline_id: str, row_fingerprint: str, _raw_row_df: pd.DataFrame
) -> dict[str, Any]:
    """Compute and cache local SHAP explanation for a single transaction row."""
    rt = get_pipeline_runtime(pipeline_id)
    explainer = get_shap_explainer(pipeline_id, rt["model"])
    return explain_transaction_shap(
        _raw_row_df,
        rt["model"],
        rt["scaler"],
        rt["features"],
        explainer=explainer,
        feature_transform=rt["spec"].preprocess_fn,
    )


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def generate_cached_pdf(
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


# ---------------- SHARED TARGET SELECTOR BLOCK ----------------

def render_target_distribution_section(
    report: dict,
    active_df: pd.DataFrame | None,
    key_prefix: str,
    build_target_donut_fn,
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
            on_change=on_target_selector_change,
            args=(widget_key, active_df),
            help=(
                "Auto-detects common fraud and general classification targets, "
                "or lets you choose any discrete column manually."
            ),
        )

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
                "**No Target Selected** — No supported fraud or general classification target column was found or selected. "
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
                build_target_donut_fn(chart_dist),
                key=f"{key_prefix}_target_donut_{nonce}_{target['target_column']}",
                width="stretch",
                config={"displayModeBar": False},
            )
