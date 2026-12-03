"""Centralized Streamlit session-state and active-dataset state management for FraudGuard."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd
import streamlit as st

from core.data_quality import analyze_data_quality, analyze_target_distribution
from core.dataset_registry import DEFAULT_PIPELINE_ID, get_pipeline_spec, list_dataset_pipelines

NO_TARGET_OPTION = "None (Skip Target Analysis)"


def build_session_defaults(
    *,
    default_pipeline_id: str = DEFAULT_PIPELINE_ID,
    default_threshold: float = 0.30,
    default_page: str = "Analyse Transactions",
) -> dict[str, Any]:
    """Return the canonical initial session-state dictionary for FraudGuard."""
    return {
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
        "active_pipeline_id": default_pipeline_id,
        "uploaded_route": None,
        "pipeline_auto_notice": None,
        "threshold": float(default_threshold),
        "active_page": default_page,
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


def init_session_state(
    *,
    default_pipeline_id: str = DEFAULT_PIPELINE_ID,
    default_threshold: float = 0.30,
    default_page: str = "Analyse Transactions",
    restore_fn: Callable[[], None] | None = None,
) -> None:
    """Safely initialize missing session-state keys without overwriting active user state."""
    defaults = build_session_defaults(
        default_pipeline_id=default_pipeline_id,
        default_threshold=default_threshold,
        default_page=default_page,
    )
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if restore_fn is not None:
        restore_fn()


def navigate_to(page: str, about_focus: str | None = None) -> None:
    """Switch the active page while preserving uploaded dataset and analysis state."""
    st.session_state["active_page"] = page
    if about_focus is not None:
        st.session_state["about_focus"] = about_focus
    st.session_state["_scroll_top"] = True


def consume_scroll_top_flag() -> bool:
    """Pop and return whether the viewport should scroll to top on this rerun."""
    return bool(st.session_state.pop("_scroll_top", False))


def clear_prediction_state() -> None:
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


def clear_upload_and_dq_state() -> None:
    """Clear uploaded DataFrame, schema compatibility, drift, and Data Quality state."""
    st.session_state["uploaded_df"] = None
    st.session_state["uploaded_filename"] = None
    st.session_state["uploaded_signature"] = None
    st.session_state["uploaded_compatibility"] = None
    st.session_state["uploaded_route"] = None
    st.session_state["dq_report"] = None
    st.session_state["dq_filename"] = None
    st.session_state["dq_df"] = None
    st.session_state["dq_signature"] = None
    st.session_state["dq_target_column"] = None
    st.session_state["dq_target_source"] = "none"
    st.session_state["dq_target_nonce"] = int(st.session_state.get("dq_target_nonce", 0)) + 1
    st.session_state["drift_report"] = None


def reset_all_dataset_state() -> None:
    """Clear uploaded dataset, Universal Data Quality state, target selection, and ML downstream outputs."""
    clear_prediction_state()
    clear_upload_and_dq_state()
    st.session_state["pipeline_auto_notice"] = None


def restore_persisted_batch_into_state(restored: dict[str, Any]) -> None:
    """Hydrate session state from a persisted SQLite compatible batch record (privacy mode)."""
    batch = restored["batch"]
    restored_dataset_type = str(batch.get("dataset_type") or DEFAULT_PIPELINE_ID).strip().lower()
    if restored_dataset_type in {s.pipeline_id for s in list_dataset_pipelines()}:
        st.session_state["active_pipeline_id"] = restored_dataset_type
    if batch.get("active_threshold") is not None:
        st.session_state["threshold"] = float(batch["active_threshold"])
    st.session_state["results"] = restored["results_df"]
    st.session_state["alerts_df"] = restored["alerts_df"]
    st.session_state["alert_notes"] = restored.get("analyst_notes", {})
    st.session_state["active_batch_id"] = batch["batch_id"]
    st.session_state["alerts_batch_fingerprint"] = f"persisted:{batch['batch_id']}"
    st.session_state["analyzed_filename"] = batch["source_filename"]


def initialize_dq_state(df: pd.DataFrame, filename: str, signature: str) -> dict[str, Any]:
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


def apply_target_selection(active_df: pd.DataFrame | None, selected_option: str) -> None:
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


def on_target_selector_change(widget_key: str, active_df: pd.DataFrame | None) -> None:
    """Sync target column selection immediately when dropdown value changes."""
    selected = st.session_state.get(widget_key, NO_TARGET_OPTION)
    apply_target_selection(active_df, str(selected))


def get_active_dataset_context() -> dict[str, Any]:
    """Return a centralized snapshot of the active dataset and analysis state across all pages."""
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
            f"Screening Ready ({len(spec.required_raw_columns)} validated inputs)"
            if compat.get("ml_ready")
            else "Schema Matched — Invalid Feature Values"
            if compat.get("schema_compatible")
            else "Universal Diagnostics Only"
        )
        return {
            "mode": "active_upload",
            "pipeline_id": active_pid,
            "filename": str(
                compat.get("dataset_name") or st.session_state.get("uploaded_filename") or "Uploaded Dataset"
            ),
            "batch_id": str(batch_id)
            if batch_id
            else ("Pending Screening" if compat.get("ml_ready") else "Universal DQ Only"),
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
            "filename": str(st.session_state.get("analyzed_filename") or "Restored Historical Batch"),
            "batch_id": str(batch_id or "Historical Batch"),
            "row_count": int(len(results)),
            "column_count": None,
            "schema_compatible": True,
            "ml_ready": False,
            "compat_label": "Restored Local History (Privacy Mode)",
            "scored": True,
            "has_raw_features": False,
        }

    return {
        "mode": "empty",
        "pipeline_id": active_pid,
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
