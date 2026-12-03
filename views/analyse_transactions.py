"""Analyse Transactions view: focused landing experience, single CSV upload, routing, and screening."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.auto_router import (
    inspect_and_route_dataset,
    run_routed_inference,
)
from core.csv_loader import load_csv_safely
from core.database import DatabaseError
from core.dataset_registry import DEFAULT_PIPELINE_ID
from core.drift_monitoring import analyze_runtime_drift
from core.monitoring import sync_alerts_with_results
from core.repository import sanitize_source_filename
from core.risk_scoring import score_transactions
from core.schema_compatibility import build_upload_signature
from ui.charts import build_target_imbalance_donut
from ui.components import render_loading_banner
from ui.runtime import (
    build_results_dataframe,
    compute_summary,
    fingerprint_dataframe,
    get_pipeline_runtime,
    get_repository,
    get_upload_limits,
    on_threshold_slider_change,
    persist_compatible_batch,
    render_target_distribution_section,
    sync_results_alert_status,
)
from ui.state import (
    clear_prediction_state,
    initialize_dq_state,
    reset_all_dataset_state,
)


def _process_uploaded_file(uploaded_file, *, limits: dict | None = None) -> tuple[bool, str | None]:
    """Validate uploaded CSV bytes safely, build compatibility/DQ diagnostics, and persist state.

    Returns ``(changed, error_message)``.
    """
    raw_bytes = uploaded_file.getvalue()
    upload_sig = build_upload_signature(uploaded_file.name, raw_bytes)
    if upload_sig == st.session_state.get("uploaded_signature"):
        return False, None

    active_limits = limits or get_upload_limits()
    reset_all_dataset_state()
    st.session_state["uploaded_signature"] = upload_sig
    safe_name = sanitize_source_filename(uploaded_file.name)
    try:
        with st.spinner(f"Reading '{safe_name}' and checking dataset structure..."):
            load_res = load_csv_safely(
                raw_bytes,
                filename=uploaded_file.name,
                max_bytes=int(active_limits["max_bytes"]),
                max_rows=int(active_limits["max_rows"]),
            )
            if not load_res["success"] or load_res["dataframe"] is None:
                return False, str(load_res["message"])

            data = load_res["dataframe"]
            route = inspect_and_route_dataset(data, dataset_name=uploaded_file.name, verify_model=True)
            initialize_dq_state(data, uploaded_file.name, upload_sig)

            internal_pid = route["internal"].get("pipeline_id")
            if internal_pid:
                st.session_state["active_pipeline_id"] = internal_pid
                if route.get("default_threshold") is not None:
                    st.session_state["threshold"] = float(route["default_threshold"])
            else:
                st.session_state["active_pipeline_id"] = DEFAULT_PIPELINE_ID

            drift_report = None
            if route["ml_ready"] and internal_pid:
                rt = get_pipeline_runtime(internal_pid)
                drift_report = analyze_runtime_drift(
                    data,
                    manifest=rt["manifest"],
                    monitored_features=rt["spec"].monitored_drift_features,
                )

        st.session_state["uploaded_df"] = data
        st.session_state["uploaded_filename"] = uploaded_file.name
        st.session_state["uploaded_route"] = route
        st.session_state["uploaded_compatibility"] = route.get("compatibility_details") or {
            "dataset_name": uploaded_file.name,
            "total_rows": int(len(data)),
            "total_columns": int(len(data.columns)),
            "schema_compatible": bool(route.get("compatible")),
            "ml_ready": bool(route.get("ml_ready")),
            "status": route.get("route_status"),
            "status_label": route.get("public_status_label"),
            "explanation": route.get("public_message"),
            "dtype_counts": {},
            "column_profile": [],
            "extra_columns": route.get("context_columns", []),
            "missing_features": [],
            "missing_features_summary": "",
            "present_features": route.get("required_input_columns", []),
            "expected_feature_count": len(route.get("required_input_columns", [])),
            "invalid_numeric_columns": [],
        }
        st.session_state["drift_report"] = drift_report

        if not route["ml_ready"] and not data.empty:
            repo = get_repository()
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
                        "Dataset ready for universal quality inspection (audit log unavailable)."
                    )
        return True, None
    except Exception:
        return False, (
            f"We couldn't process '{safe_name}'. Please verify that it is a valid CSV file with named headers."
        )


def _render_landing_header() -> None:
    """Render concise, professional welcome heading without heavy decorative clutter."""
    st.markdown(
        """
        <div class="fg-landing-head">
            <div class="fg-landing-kicker">FraudGuard &middot; CSV Upload &amp; Screening</div>
            <h1 class="fg-landing-title">Analyse Transactions</h1>
            <p class="fg-landing-desc">
                Upload a CSV file once to screen compatible financial transactions automatically and inspect
                structured data quality across any tabular dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render() -> None:
    """Render focused Analyse Transactions workspace: clean upload flow first, results once processed."""
    data = st.session_state.get("uploaded_df")
    compat = st.session_state.get("uploaded_compatibility")
    has_active_upload = data is not None and compat is not None

    uploader_key = f"tx_csv_uploader_{st.session_state['tx_uploader_nonce']}"
    upload_err = None
    limits = get_upload_limits()
    limit_mb_txt = f"{limits['max_mb']:.0f} MB"
    limit_rows_txt = f"{limits['max_rows']:,} rows"

    if not has_active_upload:
        _, layout_col, _ = st.columns([0.55, 3.0, 0.55])
    else:
        layout_col = st.container()

    with layout_col:
        _render_landing_header()
        uploaded_file = st.file_uploader(
            "Upload Transaction or Dataset CSV" if not has_active_upload else "Replace Active CSV File",
            type=["csv"],
            key=uploader_key,
            help=f"Drag and drop or browse for a CSV file (up to {limit_mb_txt} and {limit_rows_txt}).",
        )
        if not has_active_upload:
            st.markdown(
                f"""
                <div class="fg-upload-meta">
                    <div><span>Supported Format:</span> CSV (UTF-8, CP1252, UTF-16)</div>
                    <div><span>Size Limits:</span> Up to {limit_mb_txt} &middot; {limit_rows_txt}</div>
                    <div><span>Workflow:</span> Upload once &middot; Automatic check &middot; Analyse</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if uploaded_file is not None:
            changed, upload_err = _process_uploaded_file(uploaded_file, limits=limits)
            if changed and upload_err is None:
                st.rerun()

        if upload_err:
            st.error(upload_err)

        data = st.session_state.get("uploaded_df")
        compat = st.session_state.get("uploaded_compatibility")
        if data is None or compat is None:
            st.button(
                "Analyze Transactions",
                key="run_analysis_btn_empty",
                type="primary",
                width="stretch",
                disabled=True,
            )
            st.caption("Select a CSV file above to validate your dataset and enable analysis.")
            return

    # -------- 2. ACTIVE UPLOAD WORKSPACE (UPLOAD FEEDBACK, SCREENING & RESULTS) --------
    route = st.session_state.get("uploaded_route")
    dq_report = st.session_state.get("dq_report")

    hdr_left, hdr_right = st.columns([3.7, 1.3])
    with hdr_left:
        if compat["ml_ready"]:
            st.success(
                f"Dataset validated: **{compat['dataset_name']}** "
                f"({compat['total_rows']:,} rows × {compat['total_columns']:,} columns) — "
                "ready for fraud screening and quality analysis."
            )
        else:
            st.info(
                f"Dataset loaded: **{compat['dataset_name']}** "
                f"({compat['total_rows']:,} rows × {compat['total_columns']:,} columns) — "
                "universal data quality diagnostics available."
            )
    with hdr_right:
        if st.button("Unload CSV", key="unload_csv_btn", width="stretch"):
            reset_all_dataset_state()
            st.session_state["tx_uploader_nonce"] += 1
            st.rerun()

    k1, k2, k3, k4 = st.columns(4)
    disp_name = compat["dataset_name"] if len(compat["dataset_name"]) <= 24 else compat["dataset_name"][:21] + "..."
    k1.metric("Uploaded Dataset", disp_name)
    k2.metric("Rows", f"{compat['total_rows']:,}")
    k3.metric("Columns", f"{compat['total_columns']:,}")
    k4.metric("Screening Status", "Ready to Score" if compat["ml_ready"] else "Diagnostics Only")

    route_status = (route or {}).get("route_status") or (
        "compatible" if compat.get("ml_ready") else "universal_only"
    )
    public_label = (route or {}).get("public_status_label") or (
        "Automated Screening Ready" if compat.get("ml_ready") else "Universal Diagnostics Only"
    )
    public_msg = (route or {}).get("public_message") or (
        "Dataset structure validated. Click Analyze Transactions below to score records."
        if compat.get("ml_ready")
        else "This file does not match a supported transaction schema for fraud prediction. Universal data quality diagnostics remain available."
    )

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    # Primary Screening Action & Compatibility Feedback
    if route_status == "compatible" and compat["ml_ready"]:
        act_col, cal_col = st.columns([2.2, 1.8])
        with act_col:
            if st.button("Analyze Transactions", key="run_analysis_btn", type="primary", width="stretch"):
                loading_slot = st.empty()
                render_loading_banner(
                    loading_slot,
                    "Running Automated Fraud Screening...",
                    "Validating input alignment, scoring transactions, and computing risk indicators.",
                )
                try:
                    with st.spinner("Screening transactions..."):
                        active_thr = float(st.session_state["threshold"])
                        routed_res = run_routed_inference(
                            data,
                            dataset_name=compat["dataset_name"],
                            threshold=active_thr,
                        )
                        if not routed_res["scored"]:
                            loading_slot.empty()
                            st.error(routed_res["route"]["public_message"])
                        else:
                            internal_pid = routed_res["route"]["internal"]["pipeline_id"]
                            rt = get_pipeline_runtime(internal_pid)
                            probabilities = routed_res["probabilities"]
                            risk_details = score_transactions(
                                data,
                                probabilities,
                                expected_features=rt["features"],
                                feature_importances=rt["feature_importances"],
                                amount_baseline=rt["amount_baseline"],
                            )
                            st.session_state["active_pipeline_id"] = internal_pid
                            st.session_state["raw_data"] = data.copy()
                            st.session_state["raw_probabilities"] = probabilities
                            st.session_state["risk_details"] = risk_details
                            st.session_state["analyzed_filename"] = compat["dataset_name"]
                            results_df = build_results_dataframe(
                                data,
                                probabilities,
                                active_thr,
                                risk_details=risk_details,
                                pipeline_id=internal_pid,
                            )
                            data_fp = st.session_state.get("uploaded_signature") or fingerprint_dataframe(data)
                            alerts_df = sync_alerts_with_results(results_df, existing_alerts=None)
                            results_df = sync_results_alert_status(results_df, alerts_df)
                            st.session_state["alerts_batch_fingerprint"] = fingerprint_dataframe(data)
                            st.session_state["alerts_df"] = alerts_df
                            st.session_state["results"] = results_df
                            st.session_state["alert_notes"] = {}
                            persist_compatible_batch(
                                results_df,
                                alerts_df,
                                filename=compat["dataset_name"],
                                fingerprint=str(data_fp),
                                threshold=active_thr,
                                pipeline_id=internal_pid,
                            )
                            loading_slot.empty()
                            st.success("Transaction screening completed successfully!")
                            st.rerun()
                except Exception:
                    loading_slot.empty()
                    st.error("We couldn't complete screening on this dataset. Verify column formats and retry.")

        with cal_col:
            with st.expander(f"Decision Threshold ({float(st.session_state['threshold']):.2f}) & Reset", expanded=False):
                st.slider(
                    "Fraud Decision Threshold",
                    min_value=0.05,
                    max_value=0.95,
                    value=float(st.session_state["threshold"]),
                    step=0.05,
                    key="threshold_slider",
                    on_change=on_threshold_slider_change,
                    args=("threshold_slider",),
                    help="Adjust classification sensitivity; Risk Score (0–100) stays invariant.",
                )
                if st.button("Clear Screening Results", key="clear_results_btn", width="stretch"):
                    clear_prediction_state()
                    st.success("Analysis results cleared.")
                    st.rerun()

    elif route_status == "invalid_values" or compat.get("status") == "invalid_values":
        st.error(f"**{public_label}** — {public_msg}")
        if compat.get("invalid_numeric_columns"):
            st.dataframe(
                pd.DataFrame(compat["invalid_numeric_columns"]),
                width="stretch",
                hide_index=True,
            )

    elif route_status in ("ambiguous_schema", "duplicate_columns", "verification_failed"):
        st.error(f"**{public_label}** — {public_msg}")

    else:
        st.warning(f"**{public_label}** — {public_msg}")
        st.caption(
            "Fraud predictions, alerts, and explainability remain disabled so no unsupported scores are produced."
        )

    # -------- 3. SCREENED RESULTS (SHOWN ONLY AFTER SUCCESSFUL SCREENING) --------
    active_results = st.session_state.get("results")
    if active_results is not None and not active_results.empty and st.session_state.get("raw_data") is not None:
        st.divider()
        total, fraud, normal, fraud_rate = compute_summary(active_results)
        analyzed_name = st.session_state.get("analyzed_filename") or compat["dataset_name"]
        st.subheader(f"Screening Results — {analyzed_name}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Transactions", f"{total:,}")
        m2.metric("Fraud Detected", f"{fraud:,}")
        m3.metric("Normal Transactions", f"{normal:,}")
        m4.metric("Fraud Percentage", f"{fraud_rate:.2f}%")

        preview_cols = [
            c
            for c in (
                "Transaction ID",
                "Prediction",
                "Fraud Probability (%)",
                "Risk Score (0-100)",
                "Risk Category",
                "Risk Factors",
            )
            if c in active_results.columns
        ]
        st.dataframe(active_results[preview_cols].head(25), width="stretch", hide_index=True)
        st.caption(
            "Use the sidebar to explore **Dashboard**, **Data Quality**, **Analytics**, **Transaction History**, **Model Insights**, and **Reports**."
        )

    # -------- 4. STRUCTURED QUALITY & OPTIONAL DIAGNOSTICS --------
    if dq_report is not None and not compat.get("ml_ready"):
        st.divider()
        st.subheader("Universal Data Quality Summary")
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
        render_target_distribution_section(
            dq_report,
            data,
            key_prefix="analyse",
            build_target_donut_fn=build_target_imbalance_donut,
        )

    with st.expander(
        f"Dataset Preview & Schema Breakdown ({compat['total_columns']} columns)",
        expanded=False,
    ):
        if data.empty:
            st.info("The uploaded CSV contains 0 data rows.")
        else:
            st.dataframe(data.head(15), width="stretch", hide_index=True)
        if compat.get("column_profile"):
            st.dataframe(pd.DataFrame(compat["column_profile"]), width="stretch", hide_index=True)

    if compat.get("ml_ready") and not data.empty:
        drift_report = st.session_state.get("drift_report")
        if drift_report is None:
            rt = get_pipeline_runtime()
            drift_report = analyze_runtime_drift(
                data,
                manifest=rt["manifest"],
                monitored_features=rt["spec"].monitored_drift_features,
            )
            st.session_state["drift_report"] = drift_report

        with st.expander(f"Distribution Drift Summary — {drift_report['overall_status']}", expanded=False):
            d1, d2, d3 = st.columns(3)
            d1.metric("Overall Status", drift_report["overall_status"])
            d2.metric("Shifted Fields", f"{drift_report['shifted_feature_count']} / {drift_report['monitored_feature_count']}")
            d3.metric(
                "OOD Transactions",
                f"{drift_report['ood_transaction_count']:,} ({drift_report['ood_transaction_pct']:.2f}%)",
            )
            if drift_report["feature_diagnostics"]:
                st.dataframe(pd.DataFrame(drift_report["feature_diagnostics"]), width="stretch", hide_index=True)

        if dq_report is not None:
            with st.expander("Target Class Distribution & Imbalance", expanded=False):
                render_target_distribution_section(
                    dq_report,
                    data,
                    key_prefix="analyse",
                    build_target_donut_fn=build_target_imbalance_donut,
                )


render()