"""Dashboard view: high-level telemetry, risk classification overview, and quick actions."""

from __future__ import annotations

import base64
import html

import streamlit as st

from ui.charts import (
    build_distribution_donut,
    build_probability_chart,
    build_risk_category_chart,
    build_risk_score_vs_probability_chart,
)
from ui.components import (
    render_active_dataset_banner,
    render_empty_state_card,
    render_section_header,
)
from ui.runtime import (
    ASSETS_DIR,
    compute_summary,
    get_public_status_summary,
    get_upload_limits,
    switch_to_page,
)


def render() -> None:
    """Render the framed Hero CTA card and live FraudGuard overview telemetry."""
    results = st.session_state["results"]
    total, fraud, normal, fraud_rate = compute_summary(results)
    threshold = float(st.session_state["threshold"])
    alerts_df = st.session_state.get("alerts_df")
    alert_count = int(len(alerts_df)) if alerts_df is not None and not alerts_df.empty else 0
    pub_status = get_public_status_summary()
    limits = get_upload_limits()

    with st.container(key="hero_frame"):
        video_path = ASSETS_DIR / "hero_bg.mp4"
        if video_path.exists():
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

        st.markdown(
            """
            <div class="fg-hero-pill">
                <span class="fg-hero-dot"></span>
                Universal CSV Diagnostics &amp; Automated Fraud Screening
            </div>
            <h1 class="fg-hero-title"><span>Intelligent Fraud Detection</span></h1>
            <p class="fg-hero-sub">
                Upload any transaction or tabular CSV. FraudGuard inspects data quality automatically and activates governed fraud screening whenever your schema is compatible.
            </p>
            """,
            unsafe_allow_html=True,
        )

        cta_cols = st.columns([1.85, 1.55, 1.4, 1.2])
        with cta_cols[0]:
            if st.button("Analyse Transactions  →", key="hero_cta_btn", type="primary", width="stretch"):
                switch_to_page("Analyse Transactions")
        with cta_cols[1]:
            if st.button("Model Insights", key="hero_model_btn", type="secondary", width="stretch"):
                switch_to_page("Model Insights")
        with cta_cols[2]:
            if st.button("Reports", key="hero_reports_btn", type="secondary", width="stretch"):
                switch_to_page("Reports")

        st.markdown(
            f"""
            <div class="fg-hero-meta">
                <div>Status: <span>{html.escape(pub_status['screening_status'])}</span></div>
                <div>Decision Threshold: <span>{pub_status['active_threshold']:.2f}</span></div>
                <div>Active Alerts: <span>{alert_count:,}</span></div>
                <div>CSV Limit: <span>{limits['max_mb']:.0f} MB / {limits['max_rows']:,} rows</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header(
        "Live Telemetry",
        "Transaction Monitoring Dashboard",
        "Real-time operational metrics computed directly from your uploaded dataset and active analysis state.",
    )
    ctx = render_active_dataset_banner()

    if results is not None and not results.empty:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Transactions", f"{total:,}")
        c2.metric("Fraud Detected", f"{fraud:,}")
        c3.metric("Normal Transactions", f"{normal:,}")
        c4.metric("Fraud Percentage", f"{fraud_rate:.2f}%")
        c5.metric("Fraud Alerts", f"{alert_count:,}")

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        render_section_header(
            "Severity Breakdown",
            "Risk Classification",
            "Four-category triage based on composite Risk Score (0–100), independent of decision threshold.",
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

        head_col, btn_col1, btn_col2 = st.columns([3.4, 1.3, 1.3])
        with head_col:
            st.subheader("Recent Analysis Activity")
        with btn_col1:
            if st.button("Transaction History  →", key="overview_to_history", type="secondary", width="stretch"):
                switch_to_page("Transaction History")
        with btn_col2:
            if st.button("Open Reports  →", key="overview_to_reports", type="primary", width="stretch"):
                switch_to_page("Reports")

        st.dataframe(results.tail(5), width="stretch", hide_index=True)

    elif ctx["mode"] == "active_upload":
        dq_report = st.session_state.get("dq_report") or {}
        dq_score = dq_report.get("data_quality_score")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Uploaded Rows", f"{ctx['row_count']:,}")
        m2.metric("Columns", f"{ctx['column_count']:,}" if ctx["column_count"] is not None else "N/A")
        m3.metric("Data Quality Score", f"{dq_score:.2f}/100" if dq_score is not None else "N/A")
        m4.metric("Screening Status", "Ready to Score" if ctx["ml_ready"] else "Diagnostics Only")

        if ctx["ml_ready"]:
            st.info(
                f"**{ctx['filename']}** has been validated for automated fraud screening. "
                "Open **Analyse Transactions** to run risk scoring, alerts, and reporting."
            )
            c_btn1, c_btn2, _ = st.columns([1.4, 1.4, 2.2])
            with c_btn1:
                if st.button("Run Analysis  →", key="dash_run_analyse", type="primary", width="stretch"):
                    switch_to_page("Analyse Transactions")
            with c_btn2:
                if st.button("View Data Quality", key="dash_view_dq_ready", type="secondary", width="stretch"):
                    switch_to_page("Data Quality")
        else:
            render_empty_state_card(
                "Universal Data Quality Active",
                [
                    f"Dataset <strong>{html.escape(str(ctx['filename']))}</strong> is loaded for structural inspection and target distribution analysis.",
                    "Automated fraud prediction is unavailable for this dataset schema, so no synthetic fraud alerts or risk tiers were generated.",
                ],
                muted_footer_html="Explore completeness, outliers, and downloadable quality reports on Data Quality or Reports.",
                cta_label="Open Data Quality  →",
                cta_key="dash_goto_dq",
                on_cta_click=switch_to_page,
                cta_args=("Data Quality",),
            )
    else:
        render_empty_state_card(
            "Ready to Screen Transactions",
            [
                "No transaction dataset has been uploaded or restored yet.",
                "Upload your CSV file in <strong>Analyse Transactions</strong> to inspect its data quality, evaluate missingness and outliers, and identify target class distributions.",
                "When your uploaded dataset matches a verified screening schema, FraudGuard automatically activates fraud probability scoring, composite risk classification, runtime drift alerts, SHAP explanations, and PDF reporting.",
            ],
            muted_footer_html="Universal data quality inspection works cleanly on arbitrary structured CSVs; fraud prediction requires a compatible transaction schema.",
            cta_label="Upload CSV & Start Analysis  →",
            cta_key="empty_goto_analyse",
            on_cta_click=switch_to_page,
            cta_args=("Analyse Transactions",),
        )


render()
