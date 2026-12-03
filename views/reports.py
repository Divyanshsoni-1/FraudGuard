"""Reports view: configurable multi-page ReportLab PDF generation and safe CSV exports."""

from __future__ import annotations

import streamlit as st

from core.csv_security import dataframe_to_safe_csv_bytes
from core.explainability import explain_transaction_shap, is_shap_available
from core.pdf_report import (
    REPORT_SECTIONS,
    build_report_preview_summary,
    compute_batch_model_evaluation,
    sanitize_pdf_filename,
)
from ui.components import render_active_dataset_banner, render_section_header
from ui.runtime import (
    compute_cached_global_shap,
    compute_cached_local_shap,
    fingerprint_dataframe,
    generate_cached_pdf,
    get_pipeline_runtime,
    switch_to_page,
)


def render() -> None:
    """Render report configuration, live factual preview summary, PDF download, and CSV downloads."""
    render_section_header(
        "Executive & Audit Reporting",
        "Reports",
        "Configure, preview, and download multi-page PDF analytics reports and protected CSV exports.",
    )
    ctx = render_active_dataset_banner()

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
            "Upload and inspect a CSV in **Analyse Transactions** or **Data Quality** first."
        )
        c1, c2, _ = st.columns([1.4, 1.2, 2.4])
        with c1:
            if st.button("Go to Analyse Transactions  →", key="pdf_goto_analyse", type="primary", width="stretch"):
                switch_to_page("Analyse Transactions")
        with c2:
            if st.button("Go to Data Quality", key="pdf_goto_dq", type="secondary", width="stretch"):
                switch_to_page("Data Quality")
        return

    dataset_name = (
        st.session_state.get("analyzed_filename")
        or st.session_state.get("dq_filename")
        or "Analysed Session Dataset"
    )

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

    if has_tx:
        pdf_rt = get_pipeline_runtime(ctx["pipeline_id"])
        pdf_rt_id = pdf_rt["pipeline_id"]
        pdf_spec = pdf_rt["spec"]
        pdf_model = pdf_rt["model"]
        pdf_scaler = pdf_rt["scaler"]
        pdf_features = pdf_rt["features"]
    else:
        pdf_rt = None
        pdf_rt_id = "universal_only"
        pdf_spec = None
        pdf_model = None
        pdf_scaler = None
        pdf_features = []

    global_shap = None
    local_shap = None
    shap_note = (
        "Not applicable (Universal Data Quality mode only)"
        if not has_tx
        else "Unavailable (not requested or raw input rows absent)"
    )
    if (
        has_tx
        and pdf_rt is not None
        and pdf_spec is not None
        and raw_data is not None
        and not raw_data.empty
        and "Explainable AI Report" in selected_sections
    ):
        if not is_shap_available():
            shap_note = "Unavailable (SHAP package not installed)"
        else:
            try:
                fp = fingerprint_dataframe(raw_data)
                global_shap = compute_cached_global_shap(pdf_rt_id, fp, 500, raw_data)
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
                        row_fp = fingerprint_dataframe(raw_row_df)
                        local_shap = compute_cached_local_shap(pdf_rt_id, row_fp, raw_row_df)
                shap_note = f"Ready ({global_shap['evaluated_rows']:,} rows evaluated)"
            except Exception:
                shap_note = "Unavailable for the current batch"

    model_eval = compute_batch_model_evaluation(raw_data, results, raw_probs) if has_tx else None
    neutral_scope_label = (
        "Historical Screened Batch (Privacy Mode)"
        if has_tx and ctx["mode"] == "restored_history"
        else "Automated Fraud Screening Pipeline"
        if has_tx
        else "Universal Data Quality Inspection"
    )
    model_info = {
        "model_type": "Verified Tree-Based Classifier" if has_tx else "Not Applied (Universal Diagnostics)",
        "n_estimators": getattr(pdf_model, "n_estimators", getattr(pdf_model, "max_iter", "N/A")) if has_tx else "N/A",
        "n_features": len(pdf_features) if has_tx else 0,
        "dataset_pipeline": neutral_scope_label,
    }

    preview = build_report_preview_summary(
        results_df=results,
        dq_report=dq_report,
        alerts_df=alerts_df,
        threshold=threshold,
        dataset_filename=dataset_name,
        global_shap=global_shap,
        model_eval=model_eval,
        dataset_type_label=neutral_scope_label,
    )

    st.subheader("Report Preview Summary")
    if has_tx:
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
            f"Scope: **{neutral_scope_label}** · Sections selected ({len(selected_sections)}): {', '.join(selected_sections)} · "
            f"SHAP status: {shap_note} · "
            + (
                "Model evaluation computed from ground-truth labels in dataset."
                if model_eval is not None
                else "Live model evaluation unavailable (no ground-truth labels in analysed batch)."
            )
        )
    else:
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Inspected Rows", f"{int(dq_report.get('total_rows', 0)):,}")
        u2.metric("Inspected Columns", f"{int(dq_report.get('total_columns', 0)):,}")
        u3.metric(
            "Data Quality Score",
            f"{float(dq_report['data_quality_score']):.2f}/100"
            if dq_report and dq_report.get("data_quality_score") is not None
            else "Unavailable",
        )
        u4.metric("Screening Status", "Universal Diagnostics Only")
        st.caption(
            f"Scope: **{neutral_scope_label}** · Sections selected ({len(selected_sections)}): {', '.join(selected_sections)} · "
            "Fraud statistics, alerts, and model metrics are omitted because no fraud screening schema applies to this dataset."
        )

    results_fp = fingerprint_dataframe(results) if has_tx else "none"
    alerts_fp = (
        fingerprint_dataframe(alerts_df)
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
    sections_key = ",".join(selected_sections)
    cache_key = (
        f"{pdf_rt_id}|{neutral_scope_label}|{sections_key}|{results_fp}|{alerts_fp}|{dq_key}|{upload_sig}|"
        f"{selected_tx_id}|{threshold}|{dataset_name}|{global_shap is not None}|{model_eval is not None}"
    )

    dl_col1, dl_col2, _ = st.columns([1.4, 1.4, 2.2])
    with dl_col1:
        try:
            with st.spinner("Generating ReportLab PDF report..."):
                pdf_bytes = generate_cached_pdf(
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
                    dataset_type_label=neutral_scope_label,
                )
            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name=safe_filename,
                mime="application/pdf",
                type="primary",
                key="pdf_download_btn",
                width="stretch",
            )
            st.caption(f"PDF generated in memory ({len(pdf_bytes) / 1024:.1f} KB).")
        except Exception:
            st.error("PDF generation failed due to an unexpected rendering error.")

    with dl_col2:
        if has_tx:
            st.download_button(
                "Download Screened Results CSV",
                data=dataframe_to_safe_csv_bytes(results),
                file_name="FraudGuard_Screened_Results.csv",
                mime="text/csv",
                key="reports_results_csv_btn",
                width="stretch",
            )


render()
