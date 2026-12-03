"""Data Quality view: universal CSV completeness, duplicates, outliers, types, and target analysis."""

from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from core.csv_security import dataframe_to_safe_csv_bytes
from ui.charts import (
    build_missing_values_chart,
    build_outlier_rates_chart,
    build_target_imbalance_donut,
)
from ui.components import (
    render_active_dataset_banner,
    render_empty_state_card,
    render_section_header,
)
from ui.runtime import (
    render_target_distribution_section,
    switch_to_page,
    to_json_safe,
)
from ui.state import initialize_dq_state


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


def render() -> None:
    """Render Universal Data Quality diagnostics from the centralized active dataset."""
    render_section_header(
        "Dataset Diagnostics",
        "Data Quality",
        "Inspect structural health, missingness, duplicates, outliers, and configurable target balance on the active dataset.",
    )
    ctx = render_active_dataset_banner()

    uploaded_df = st.session_state.get("uploaded_df")
    if uploaded_df is not None and st.session_state.get("dq_report") is None:
        initialize_dq_state(
            uploaded_df,
            str(st.session_state.get("uploaded_filename") or "Uploaded CSV"),
            str(st.session_state.get("uploaded_signature") or ""),
        )

    report = st.session_state["dq_report"]
    if report is None:
        if ctx["mode"] == "restored_history":
            st.info(
                f"Historical batch **{ctx['filename']}** (`{ctx['batch_id']}`) was restored in privacy mode "
                "(raw CSV columns are not persisted). Upload a CSV on **Analyse Transactions** to inspect full structural "
                "Data Quality diagnostics."
            )
            if st.button("Go to Analyse Transactions  →", key="dq_goto_analyse", type="primary"):
                switch_to_page("Analyse Transactions")
        else:
            render_empty_state_card(
                "No Active Dataset Uploaded",
                [
                    "Upload any CSV file on <strong>Analyse Transactions</strong> to inspect dataset completeness, duplicate rows, constant or empty columns, negative numeric values, IQR outliers, column types, and target class balance.",
                ],
                cta_label="Go to Analyse Transactions  →",
                cta_key="dq_goto_analyse",
                on_cta_click=switch_to_page,
                cta_args=("Analyse Transactions",),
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

    active_dq_df = st.session_state.get("dq_df")
    if active_dq_df is None:
        active_dq_df = st.session_state.get("uploaded_df")
    render_target_distribution_section(
        report,
        active_dq_df,
        key_prefix="dq",
        build_target_donut_fn=build_target_imbalance_donut,
    )

    st.divider()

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
        safe_payload = to_json_safe(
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


render()
