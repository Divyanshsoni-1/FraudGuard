"""Analytics view: Transaction Trend Analysis + Fraud Alert Monitoring & Triage."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core.csv_security import dataframe_to_safe_csv_bytes
from core.database import DatabaseError
from core.dataset_registry import DEFAULT_PIPELINE_ID
from core.explainability import is_shap_available
from core.monitoring import (
    ALERT_STATUSES,
    RESOLVED_STATUSES,
    compute_monitoring_kpis,
    filter_and_sort_alerts,
    sync_alerts_with_results,
)
from core.risk_scoring import explain_transaction_risk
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
    build_distribution_donut,
    build_fraud_by_type_chart,
    build_fraud_rate_trend_chart,
    build_fraud_vs_normal_trend_chart,
    build_local_shap_chart,
    build_risk_category_trend_chart,
    build_volume_over_time_chart,
)
from ui.components import render_active_dataset_banner, render_section_header
from ui.runtime import (
    apply_monitoring_action,
    compute_cached_local_shap,
    compute_summary,
    fingerprint_dataframe,
    get_persistence_status,
    get_repository,
    switch_to_page,
)


def _render_trends_tab(results: pd.DataFrame) -> None:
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

    with st.container(border=True):
        st.markdown("#### Trend Filters")
        f_cols = st.columns([1.1, 1.1, 1.1, 0.9])
        with f_cols[0]:
            pred_filter = st.selectbox("Prediction", ["All", "Fraud", "Normal"], key="trend_pred_filter")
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
                st.selectbox("Transaction Type", ["Not available"], disabled=True, key="trend_type_disabled")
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

    if not temporal_spec.has_trend:
        st.info(temporal_spec.reason or "No valid temporal column available for time-based trends.")
    elif trend_df.empty:
        st.info("Filtered subset does not span multiple distinct temporal periods for time-series charting.")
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


def _render_monitoring_tab(results: pd.DataFrame) -> None:
    p_status = get_persistence_status()
    if p_status.get("persistence_enabled"):
        st.caption(
            f"{p_status['public_mode_label']}: alerts, triage transitions, and audit events persist safely "
            "within your authorized storage scope."
        )
    else:
        st.caption(
            f"{p_status['public_mode_label']}: alerts and triage transitions are isolated strictly to your current browser session."
        )
    if st.session_state.get("persistence_notice"):
        st.warning(html.escape(str(st.session_state["persistence_notice"])))

    raw_data = st.session_state["raw_data"]
    if raw_data is not None and not raw_data.empty:
        current_fp = fingerprint_dataframe(raw_data)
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

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Transactions Monitored", f"{kpis['total_transactions_monitored']:,}")
    k2.metric("Total Alerts", f"{kpis['total_alerts']:,}")
    k3.metric("Critical Alerts", f"{kpis['critical_alerts']:,}")

    k4, k5, k6 = st.columns(3)
    k4.metric("High Alerts", f"{kpis['high_alerts']:,}")
    k5.metric("Under Review", f"{kpis['under_review']:,}")
    k6.metric("Resolved Alerts", f"{kpis['resolved_alerts']:,}")

    st.divider()

    _, fraud_count, normal_count, _ = compute_summary(results)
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
        st.success("No alerts were triggered for the current batch (all transactions are Low-risk Normal).")
        return

    st.divider()

    st.subheader("Alert Queue & Triage Filters")
    f1, f2, f3 = st.columns([1.2, 1.0, 1.0])
    with f1:
        tx_search = st.text_input(
            "Search Transaction ID / Alert ID",
            placeholder="e.g. 82 or ALT-0082",
            key="fmc_tx_search",
        )
    with f2:
        sev_filter = st.selectbox("Severity Filter", ["All", "Critical", "High", "Watch"], key="fmc_sev_filter")
    with f3:
        status_filter = st.selectbox("Status Filter", ["All", *ALERT_STATUSES], key="fmc_status_filter")

    f4, f5, f6 = st.columns([1.0, 1.0, 1.2])
    with f4:
        pred_filter = st.selectbox("Prediction Filter", ["All", "Fraud", "Normal"], key="fmc_pred_filter")
    with f5:
        cat_filter = st.selectbox(
            "Risk Category Filter",
            ["All", "Critical", "High", "Medium", "Low"],
            key="fmc_cat_filter",
        )
    with f6:
        sort_by = st.selectbox("Sort Alerts", ["Highest Risk Score", "Newest Alert"], key="fmc_sort_by")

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

    st.subheader("Alert Workflow & Transaction Investigation")
    selectable_alerts = filtered_alerts if not filtered_alerts.empty else alerts_df
    alert_ids = selectable_alerts["Alert ID"].tolist()
    selected_alert_id = st.selectbox("Select Alert to Investigate", alert_ids, key="fmc_alert_selector")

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

    a1, a2, a3, a4, a5 = st.columns(5)
    with a1:
        if st.button("Review Alert", key="fmc_btn_review", width="stretch", disabled=current_status == "Under Review"):
            apply_monitoring_action(alerts_df, selected_alert_id, "review")
            st.rerun()
    with a2:
        if st.button("Escalate Alert", key="fmc_btn_escalate", width="stretch", disabled=current_status == "Escalated"):
            apply_monitoring_action(alerts_df, selected_alert_id, "escalate")
            st.rerun()
    with a3:
        if st.button("Resolve: Fraud", key="fmc_btn_resolve_fraud", type="primary", width="stretch", disabled=current_status == "Resolved – Confirmed Fraud"):
            apply_monitoring_action(alerts_df, selected_alert_id, "resolve_fraud")
            st.rerun()
    with a4:
        if st.button("Resolve: Legitimate", key="fmc_btn_resolve_legit", width="stretch", disabled=current_status == "Resolved – Legitimate"):
            apply_monitoring_action(alerts_df, selected_alert_id, "resolve_legitimate")
            st.rerun()
    with a5:
        if st.button("Reopen Alert", key="fmc_btn_reopen", width="stretch", disabled=not can_reopen):
            apply_monitoring_action(alerts_df, selected_alert_id, "reopen")
            st.rerun()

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
                repo = get_repository()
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

    tx_id = int(alert_row["Transaction ID"])
    tx_matches = results[results["Transaction ID"] == tx_id]
    if tx_matches.empty:
        st.warning(f"Transaction #{tx_id} is no longer present in the active results table.")
        return

    tx_row = tx_matches.iloc[0]
    risk_info = explain_transaction_risk(tx_row, threshold=float(st.session_state["threshold"]))
    threshold_pct = float(st.session_state["threshold"]) * 100.0
    amt_col = detect_amount_column(results)
    tx_amt_display = (
        f"{float(tx_row[amt_col]):.2f}"
        if amt_col is not None and amt_col in tx_row and pd.notna(tx_row[amt_col])
        else "Not persisted"
    )
    if "Time" in tx_row and pd.notna(tx_row["Time"]):
        time_label = "Time"
        tx_time_display = f"{float(tx_row['Time']):.1f}"
    elif "step" in tx_row and pd.notna(tx_row["step"]):
        time_label = "Step (hr)"
        tx_time_display = f"{float(tx_row['step']):.0f}"
    else:
        time_label = "Sequence"
        tx_time_display = "Not persisted"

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
                        <div style="font-size:0.70rem;color:#71717A;text-transform:uppercase;">{html.escape(time_label)}</div>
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
                "SHAP values explain the screening model's probability output directly (distinct from heuristic Risk Factors)."
            )
            if raw_data is None or raw_data.empty or tx_id < 1 or tx_id > len(raw_data):
                st.info("Raw model input features are unavailable for SHAP computation on this transaction.")
            elif not is_shap_available():
                st.info("SHAP package is not installed; model-level SHAP explanations are unavailable.")
            else:
                try:
                    raw_row_df = raw_data.iloc[[tx_id - 1]]
                    row_fp = fingerprint_dataframe(raw_row_df)
                    active_pid = str(st.session_state.get("active_pipeline_id") or DEFAULT_PIPELINE_ID)
                    local_shap = compute_cached_local_shap(active_pid, row_fp, raw_row_df)
                    st.caption(local_shap["summary_text"])
                    st.plotly_chart(
                        build_local_shap_chart(local_shap["contributions_df"], top_n=10),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                except Exception:
                    st.warning("Model-level SHAP explanation could not be computed for this transaction.")

    active_batch_id = st.session_state.get("active_batch_id")
    if active_batch_id:
        repo = get_repository()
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


def render() -> None:
    """Render consolidated Analytics workspace (Transaction Trends + Alert Monitoring)."""
    render_section_header(
        "Operational Analytics & Triage",
        "Analytics",
        "Explore sequential transaction trends and manage persisted fraud alerts for screened datasets.",
    )
    ctx = render_active_dataset_banner()

    results = st.session_state["results"]
    if results is None or results.empty:
        if ctx["mode"] == "active_upload" and ctx["ml_ready"]:
            st.info(
                f"Active compatible dataset **{ctx['filename']}** is loaded. Start screening on **Analyse Transactions** "
                "to populate trend analytics and alert triage."
            )
        elif ctx["mode"] == "active_upload":
            st.info(
                f"Active dataset **{ctx['filename']}** supports universal data quality diagnostics only, "
                "so fraud trend analytics and monitoring alerts are unavailable."
            )
        else:
            st.info("No analysed transactions available yet. Upload and analyse a CSV on **Analyse Transactions** first.")
        if st.button("Go to Analyse Transactions  →", key="analytics_goto_analyse", type="primary"):
            switch_to_page("Analyse Transactions")
        return

    tab_trends, tab_alerts = st.tabs(["Transaction Trends", "Alert Monitoring & Triage"])
    with tab_trends:
        _render_trends_tab(results)
    with tab_alerts:
        _render_monitoring_tab(results)


render()
