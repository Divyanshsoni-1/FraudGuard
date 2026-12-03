"""Model Insights view: validated engine performance metrics, live evaluation, and SHAP explainability."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core.explainability import (
    ShapUnavailableError,
    explain_transaction_shap,
    is_shap_available,
)
from core.pdf_report import compute_batch_model_evaluation
from core.trend_analysis import detect_amount_column
from ui.charts import (
    build_amount_vs_probability_scatter,
    build_feature_importance_chart,
    build_global_shap_chart,
    build_local_shap_chart,
)
from ui.components import (
    render_active_dataset_banner,
    render_empty_state_card,
    render_section_header,
)
from ui.runtime import (
    compute_cached_global_shap,
    compute_cached_local_shap,
    fingerprint_dataframe,
    get_pipeline_runtime,
    switch_to_page,
)


def _render_reference_performance(rt: dict, ctx: dict) -> None:
    """Display pre-deployment metrics & live batch metrics cleanly without exposing internal model names."""
    spec = rt["spec"]
    active_model = rt["model"]
    active_features = rt["features"]
    manifest = rt["manifest"]
    active_thr = float(st.session_state["threshold"])

    # Context clarification card distinguishing Reference vs Current vs Restored metrics
    context_label = (
        "Active Compatible Batch Scored"
        if ctx["mode"] == "active_upload" and ctx["scored"]
        else "Compatible Batch Validated (Awaiting Scoring)"
        if ctx["mode"] == "active_upload" and ctx["ml_ready"]
        else "Historical SQLite Batch Restored (Privacy Mode)"
    )
    st.caption(
        f"**Context:** {context_label} · Decision Threshold: `{active_thr:.2f}` · "
        f"Validated Input Count: `{len(spec.required_raw_columns)}` → Model Features: `{len(active_features)}`"
    )

    # 1. Live Batch Evaluation ONLY if ground-truth labels exist in active upload
    raw_data = st.session_state.get("raw_data")
    results = st.session_state.get("results")
    raw_probs = st.session_state.get("raw_probabilities")
    live_eval = compute_batch_model_evaluation(raw_data, results, raw_probs)
    if live_eval is not None:
        st.subheader("Current Uploaded Dataset Evaluation (Live Ground-Truth Labels)")
        st.caption(
            f"Computed directly against binary ground-truth target `{live_eval['target_column']}` across "
            f"{live_eval['sample_count']:,} rows in your active batch at threshold `{active_thr:.2f}`."
        )
        l1, l2, l3, l4, l5 = st.columns(5)
        l1.metric("Accuracy", f"{live_eval['accuracy_pct']:.2f}%")
        l2.metric("Precision", f"{live_eval['precision_pct']:.2f}%")
        l3.metric("Recall", f"{live_eval['recall_pct']:.2f}%")
        l4.metric("F1-Score", f"{live_eval['f1_pct']:.2f}%")
        l5.metric("ROC-AUC", f"{live_eval['roc_auc_pct']:.2f}%")
        st.divider()
    elif ctx["mode"] == "restored_history":
        st.info(
            "Live Batch Evaluation Unavailable: Restored SQLite records omit raw input features and labels for "
            "privacy. Only the pre-deployment reference holdout benchmark for this screening schema is shown below."
        )
    elif ctx["scored"]:
        st.info(
            "Live Batch Evaluation Unavailable: Your analysed dataset does not include a binary ground-truth target "
            "column with both normal and fraud labels. FraudGuard does not fabricate live accuracy scores."
        )

    # 2. Validated Pre-Deployment Benchmark (strictly tied to active matched engine, neutral wording)
    st.subheader("Validated Reference Holdout Benchmark")
    eval_summary = manifest.get("evaluation_summary") or {}
    if isinstance(eval_summary.get("untouched_test_metrics"), dict):
        tm = eval_summary["untouched_test_metrics"]
        st.caption(
            "Recorded offline on the chronological untouched holdout split prior to deployment "
            "(benchmark scope applies strictly to datasets matching this schema, not arbitrary datasets)."
        )
        b1, b2, b3, b4, b5, b6 = st.columns(6)
        b1.metric("Accuracy", f"{float(tm.get('accuracy', 0.0)) * 100:.3f}%")
        b2.metric("Precision", f"{float(tm.get('precision', 0.0)) * 100:.2f}%")
        b3.metric("Recall", f"{float(tm.get('recall', 0.0)) * 100:.2f}%")
        b4.metric("F1-Score", f"{float(tm.get('f1', 0.0)) * 100:.2f}%")
        b5.metric("ROC-AUC", f"{float(tm.get('roc_auc', 0.0)) * 100:.3f}%")
        b6.metric("PR-AUC", f"{float(tm.get('pr_auc', 0.0)) * 100:.4f}%")
        st.info(
            "Evaluation Note: High holdout precision/recall on structured simulation inputs reflects deterministic "
            "balance rules in the reference benchmark and should not be assumed to generalize to unverified external data."
        )
    else:
        st.caption(
            "Recorded offline on the stratified 80/20 reference holdout split at reference threshold `0.50` "
            "(note: active runtime default threshold is `0.30`; reference data also contains 344 cross-split duplicate rows "
            "and does not establish generalization to external datasets)."
        )
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Accuracy", "99.95%")
        b2.metric("Precision", "96.00%")
        b3.metric("Recall", "73.47%")
        b4.metric("F1-Score", "83.24%")
        b5.metric("ROC-AUC", "95.29%")
        st.info(
            "Evaluation Note: Metrics above reflect offline stratified holdout evaluation at threshold 0.50 on "
            "schema-matched reference data only and do not guarantee real-world or cross-dataset accuracy."
        )

    st.divider()

    left, right = st.columns([1.35, 1.0])
    with left:
        if hasattr(active_model, "feature_importances_"):
            with st.container(border=True):
                st.markdown("#### Top 15 Screening Feature Importances")
                st.plotly_chart(
                    build_feature_importance_chart(
                        active_features,
                        active_model.feature_importances_,
                        top_n=15,
                    ),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        else:
            st.info(
                "Per-feature impact magnitudes for this screening engine are computed via exact TreeExplainer "
                "SHAP attributions below once transactions are scored."
            )

    with right:
        st.markdown(
            f"""
            <div class="fg-glass-card">
                <h4 style="margin-top:0;">Screening Engine Specification</h4>
                <ul style="line-height:1.8;padding-left:1.2rem;margin-bottom:0.8rem;">
                    <li><strong>Validated Raw Inputs:</strong> <code>{len(spec.required_raw_columns)}</code></li>
                    <li><strong>Model Feature Space:</strong> <code>{len(active_features)}</code></li>
                    <li><strong>Scoring Method:</strong> <code>predict_proba()[:, 1]</code></li>
                    <li><strong>Artifact Verification:</strong> <code>SHA-256 &amp; Manifest Verified</code></li>
                    <li><strong>Current Decision Rule:</strong> <code>probability ≥ {active_thr:.2f}</code></li>
                </ul>
                <p style="font-size:0.86rem;color:#A1A1AA;margin-bottom:0;">
                    All input columns are verified before prediction; unrelated context columns are excluded from scoring.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if results is not None and not results.empty:
        perf_amt_col = detect_amount_column(results)
        if perf_amt_col is not None:
            scatter_df = results if perf_amt_col == "Amount" else results.rename(columns={perf_amt_col: "Amount"})
            st.divider()
            with st.container(border=True):
                st.markdown("#### Uploaded Batch: Amount vs. Fraud Probability")
                st.plotly_chart(
                    build_amount_vs_probability_scatter(scatter_df, active_thr),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        else:
            st.divider()
            st.info(
                "Raw transaction amounts are not persisted in SQLite history for privacy. "
                "Re-upload a compatible CSV on **Analyse Transactions** to inspect Amount vs. Probability plots."
            )


def _render_explainability_section(rt: dict, ctx: dict) -> None:
    st.divider()
    st.subheader("Explainable AI (SHAP Feature Attributions)")

    results = st.session_state["results"]
    raw_data = st.session_state["raw_data"]
    if results is None or results.empty or raw_data is None or raw_data.empty:
        if results is not None and not results.empty and (raw_data is None or raw_data.empty):
            st.info(
                "Persisted transaction history was restored from local storage without raw input features "
                "(privacy safeguard). Re-upload and score a compatible CSV on **Analyse Transactions** to compute live SHAP explanations."
            )
        else:
            st.info(
                "Run fraud screening on **Analyse Transactions** with a compatible CSV to compute global and per-transaction SHAP explanations."
            )
        return

    if not is_shap_available():
        st.error("SHAP package is unavailable in the active runtime environment.")
        return

    spec = rt["spec"]
    active_model = rt["model"]
    active_scaler = rt["scaler"]
    active_features = rt["features"]

    try:
        with st.spinner("Computing SHAP TreeExplainer values..."):
            fp = fingerprint_dataframe(raw_data)
            global_shap = compute_cached_global_shap(rt["pipeline_id"], fp, 500, raw_data)
    except ShapUnavailableError as exc:
        st.error(f"SHAP explainability unavailable: {exc}")
        return
    except Exception:
        st.error("Unable to compute SHAP explanations for this batch.")
        return

    sampled_note = (
        f"Evaluated on the first {global_shap['evaluated_rows']:,} of {global_shap['total_rows']:,} screened transactions."
        if global_shap["sampled"]
        else f"Evaluated across all {global_shap['evaluated_rows']:,} screened transactions."
    )
    space_note = "probability" if 0.0 <= float(global_shap["base_value"]) <= 1.0 else "log-odds margin"
    st.caption(
        f"{sampled_note} Values measure each feature's average shift on the Fraud-class {space_note} "
        f"starting from base value {global_shap['base_value']:.4f}."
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
        top3_txt = ", ".join(importance_df.head(3)["Feature"].tolist())
        st.markdown(
            f"""
            <div class="fg-glass-card">
                <h4 style="margin-top:0;">How Features Drive Screening Decisions</h4>
                <p style="line-height:1.65;">
                    Across the analysed batch, the strongest global contributors are
                    <strong>{html.escape(top3_txt)}</strong>.
                    <strong>Mean |SHAP|</strong> measures overall contribution magnitude, while
                    <strong>Mean Signed SHAP</strong> indicates whether the feature pushes predictions
                    toward Fraud (<code>+</code>) or Normal (<code>-</code>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(importance_df.head(10), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Individual Transaction Explanation")
    tx_ids = results["Transaction ID"].tolist()
    selected_tx_id = st.selectbox("Select Transaction ID to Explain", tx_ids, key="xai_tx_selector")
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
            row_fp = fingerprint_dataframe(raw_row_df)
            local_shap = compute_cached_local_shap(rt["pipeline_id"], row_fp, raw_row_df)
    except Exception:
        st.error(f"Unable to compute local SHAP explanation for Transaction #{selected_tx_id}.")
        return

    threshold_pct = float(st.session_state["threshold"]) * 100.0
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
                Base Value: {local_shap['base_value']:.4f} · Net SHAP Shift: {local_shap['net_shap_shift']:+.4f} ·
                Model Output Sum: {local_shap['shap_output_sum']:.4f}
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


def render() -> None:
    """Render consolidated Model Insights (Evaluation Benchmarks + SHAP Explainability)."""
    render_section_header(
        "Model Diagnostics & Interpretability",
        "Model Insights",
        "Inspect validated screening performance, live ground-truth metrics (when labels exist), and SHAP feature attributions.",
    )
    ctx = render_active_dataset_banner()

    # Only display model-specific evaluation or explanations when verified relevant context exists
    has_relevant_model_context = bool(ctx["scored"] or ctx["ml_ready"])
    if not has_relevant_model_context:
        if ctx["mode"] == "active_upload":
            st.info(
                f"No fraud screening model applies to **{ctx['filename']}** because it does not match a verified "
                "transaction screening schema. FraudGuard does not fabricate model accuracy metrics for general CSV files."
            )
            if st.button("Open Data Quality  →", key="mi_goto_dq", type="primary"):
                switch_to_page("Data Quality")
        else:
            render_empty_state_card(
                "No Active Screening Model Applied",
                [
                    "Upload a transaction CSV file in <strong>Analyse Transactions</strong> to inspect validated performance metrics, live evaluation scores (if ground-truth labels exist), and SHAP feature explanations.",
                    "Model insights activate automatically when a compatible dataset is validated.",
                ],
                cta_label="Go to Analyse Transactions  →",
                cta_key="mi_goto_analyse",
                on_cta_click=switch_to_page,
                cta_args=("Analyse Transactions",),
            )
        return

    rt = get_pipeline_runtime(ctx["pipeline_id"])
    _render_reference_performance(rt, ctx)
    _render_explainability_section(rt, ctx)


render()
