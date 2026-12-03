"""Transaction History view: searchable persisted history, per-row forensic inspection, and safe CSV export."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core.csv_security import dataframe_to_safe_csv_bytes
from core.database import DatabaseError
from core.risk_scoring import explain_transaction_risk
from core.trend_analysis import detect_amount_column
from ui.charts import build_transaction_feature_profile
from ui.components import render_active_dataset_banner, render_section_header
from ui.runtime import (
    compute_summary,
    get_persistence_status,
    get_pipeline_runtime,
    get_repository,
    switch_to_page,
)
from ui.state import clear_upload_and_dq_state, restore_persisted_batch_into_state


def render() -> None:
    """Render searchable, filterable transaction table, detail inspector, and CSV exports."""
    render_section_header(
        "Audit & Forensics",
        "Transaction History",
        "Search, filter, inspect individual predictions, and export protected CSV reports.",
    )
    ctx = render_active_dataset_banner()
    if st.session_state.get("persistence_notice"):
        st.warning(html.escape(str(st.session_state["persistence_notice"])))

    p_status = get_persistence_status()
    repo = get_repository()
    persisted_batches: list[dict] = []
    if repo is not None:
        try:
            persisted_batches = repo.list_batches(compatible_only=True, limit=25)
        except DatabaseError:
            persisted_batches = []
    elif not p_status.get("persistence_enabled"):
        st.caption(
            f"{p_status['public_mode_label']}: history is isolated strictly to your current browser session."
        )

    if persisted_batches:
        batch_labels = {
            b["batch_id"]: (
                f"{b['batch_id']} · {b['source_filename']} "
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
                                clear_upload_and_dq_state()
                                st.session_state["tx_uploader_nonce"] = int(st.session_state.get("tx_uploader_nonce", 0)) + 1
                                restore_persisted_batch_into_state(loaded)
                                st.session_state["raw_data"] = None
                                st.session_state["raw_probabilities"] = None
                                st.session_state["risk_details"] = None
                                st.rerun()

    results = st.session_state["results"]
    if results is None or results.empty:
        if ctx["mode"] == "active_upload" and ctx["ml_ready"]:
            st.info(
                f"Active compatible dataset **{ctx['filename']}** is loaded. Start screening "
                "on **Analyse Transactions** to populate screened transaction history."
            )
        elif ctx["mode"] == "active_upload":
            st.info(
                f"Active dataset **{ctx['filename']}** supports universal data quality diagnostics only, "
                "so screened fraud transaction history is unavailable."
            )
        else:
            st.info("No screened transactions yet. Upload and analyse a CSV file first.")
        if st.button("Go to Analyse Transactions  →", key="history_goto_analyse", type="primary"):
            switch_to_page("Analyse Transactions")
        return

    total, fraud, normal, fraud_rate = compute_summary(results)
    avg_risk = float(results["Risk Score (0-100)"].mean()) if not results.empty else 0.0
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Detected", f"{fraud:,}")
    c3.metric("Normal Transactions", f"{normal:,}")
    c4.metric("Fraud Percentage", f"{fraud_rate:.2f}%")
    c5.metric("Avg Risk Score", f"{avg_risk:.2f}")

    st.divider()

    f1, f2, f3, f4 = st.columns([2.0, 1.0, 1.05, 1.25])
    with f1:
        search_query = st.text_input(
            "Search Transactions",
            placeholder="Transaction ID, Prediction, Risk Category, Amount...",
        ).strip()
    with f2:
        pred_filter = st.selectbox("Prediction Filter", ["All", "Fraud", "Normal"])
    with f3:
        risk_filter = st.selectbox("Risk Category Filter", ["All", "Critical", "High", "Medium", "Low"])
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

    st.subheader("Individual Transaction Details")
    selectable_df = filtered if not filtered.empty else results
    tx_ids = selectable_df["Transaction ID"].tolist()
    selected_tx_id = st.selectbox("Select Transaction ID to Inspect", tx_ids)

    tx_row = results[results["Transaction ID"] == selected_tx_id].iloc[0]
    pred_label = str(tx_row["Prediction"])
    badge_cls = "fg-badge-fraud" if pred_label == "Fraud" else "fg-badge-normal"
    explanation = explain_transaction_risk(tx_row, threshold=float(st.session_state["threshold"]))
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

    hist_rt = get_pipeline_runtime(ctx["pipeline_id"])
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
        hist_time_label = "Sequence"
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
            with st.expander("View All Validated Input Features for This Transaction"):
                raw_table = pd.DataFrame(
                    {
                        "Input Column": list(hist_spec.required_raw_columns),
                        "Raw Value": [str(tx_row[c]) for c in hist_spec.required_raw_columns],
                    }
                )
                st.dataframe(raw_table, width="stretch", hide_index=True)
                if hist_spec.preprocess_fn is not None and engineered_row_series is not None:
                    st.caption(f"Derived Model Inputs ({len(hist_rt['features'])} features):")
                    eng_table = pd.DataFrame(
                        {
                            "Model Input Feature": hist_rt["features"],
                            "Value": [float(engineered_row_series[f]) for f in hist_rt["features"]],
                        }
                    )
                    st.dataframe(eng_table, width="stretch", hide_index=True)

    with det_right:
        with st.container(border=True):
            st.markdown("#### Top Feature Magnitudes")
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


render()
