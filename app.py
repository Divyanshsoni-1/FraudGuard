"""FraudGuard – Animated Fintech Dashboard for Credit Card Fraud Detection."""

from pathlib import Path
import html
import joblib
import pandas as pd
import streamlit as st

from ui.charts import (
    build_amount_vs_probability_scatter,
    build_distribution_donut,
    build_feature_importance_chart,
    build_probability_chart,
    build_transaction_feature_profile,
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

NAV_PAGES = [
    "Overview",
    "Analyse Transactions",
    "Transaction History",
    "Model Performance",
    "About FraudGuard",
]


# ---------------- STYLES ----------------

st.markdown(get_global_css(ASSETS_DIR), unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    """Load the pre-trained Random Forest model, StandardScaler, and feature list."""
    return joblib.load(MODEL_PATH)


try:
    bundle = load_model()
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]
except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


# ---------------- SESSION STATE ----------------

def _init_session_state() -> None:
    defaults = {
        "results": None,
        "raw_data": None,
        "raw_probabilities": None,
        "threshold": 0.3,
        "active_page": "Overview",
        "about_focus": "About FraudGuard",
        "_scroll_top": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_session_state()


# ---------------- HELPERS ----------------

def _navigate_to(page: str, about_focus: str | None = None) -> None:
    """Switch active dashboard page while preserving uploaded data and results."""
    st.session_state["active_page"] = page
    if about_focus is not None:
        st.session_state["about_focus"] = about_focus
    st.session_state["_scroll_top"] = True


def _build_results_dataframe(
    raw_data: pd.DataFrame, probabilities, threshold: float
) -> pd.DataFrame:
    """Construct prediction results DataFrame from model probabilities and threshold."""
    predictions = (probabilities >= threshold).astype(int)
    results = raw_data.copy()
    results.insert(0, "Transaction ID", range(1, len(raw_data) + 1))
    results["Prediction"] = ["Fraud" if p == 1 else "Normal" for p in predictions]
    results["Fraud Probability (%)"] = (probabilities * 100).round(2)
    results["Risk Level"] = results["Fraud Probability (%)"].apply(
        lambda x: "High" if x >= 75 else "Medium" if x >= 30 else "Low"
    )
    return results


def _sync_threshold(new_threshold: float) -> None:
    """Update threshold and recompute predictions if probabilities are cached."""
    st.session_state["threshold"] = float(new_threshold)
    if (
        st.session_state["raw_data"] is not None
        and st.session_state["raw_probabilities"] is not None
    ):
        st.session_state["results"] = _build_results_dataframe(
            st.session_state["raw_data"],
            st.session_state["raw_probabilities"],
            st.session_state["threshold"],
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
                <div style="display:flex;align-items:center;gap:0.6rem;font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#A1A1AA;">
                    <span style="display:inline-flex;align-items:center;gap:0.35rem;padding:0.2rem 0.55rem;border-radius:999px;background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.32);color:#6EE7B7;">
                        ● ML Model Ready
                    </span>
                    <span>Threshold: {st.session_state['threshold']:.2f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active = st.session_state["active_page"]
        cols = st.columns([0.9, 1.45, 1.45, 1.45, 1.35])
        for idx, page_name in enumerate(NAV_PAGES):
            with cols[idx]:
                st.button(
                    page_name,
                    key=f"nav_btn_{idx}",
                    type="primary" if active == page_name else "secondary",
                    width="stretch",
                    on_click=_navigate_to,
                    args=(page_name,),
                )


def render_sidebar() -> None:
    """Provide compact synchronized sidebar status and quick threshold access."""
    with st.sidebar:
        st.markdown("### FraudGuard Control")
        st.caption("AI Security Pipeline")
        st.success("ML Model Loaded")
        st.caption(f"Algorithm: {type(model).__name__}")
        st.caption(f"Threshold: {st.session_state['threshold']:.2f}")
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

        st.markdown(
            """
            <div class="fg-hero-pill">
                <span class="fg-hero-dot"></span>
                AI Transaction Security · Random Forest Engine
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
                <div>Pipeline: <span>StandardScaler + RandomForest</span></div>
                <div>Features: <span>{len(features)}</span></div>
                <div>Active Threshold: <span>{threshold:.2f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _render_section_header(
        "Live Telemetry",
        "Transaction Monitoring Overview",
        "Real-time summary metrics computed directly from your analysed CSV dataset.",
    )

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
            "Transactions categorized by predicted fraud probability score.",
        )

        high_risk = int((results["Risk Level"] == "High").sum())
        medium_risk = int((results["Risk Level"] == "Medium").sum())
        low_risk = int((results["Risk Level"] == "Low").sum())

        r1, r2, r3 = st.columns(3)
        r1.metric("High Risk (≥ 75%)", f"{high_risk:,}")
        r2.metric("Medium Risk (30–74.9%)", f"{medium_risk:,}")
        r3.metric("Low Risk (< 30%)", f"{low_risk:,}")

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
                <h4 style="margin:0 0 0.4rem 0;">Ready to Screen Transactions</h4>
                <p style="margin:0;color:#A1A1AA;">
                    No transaction batch has been analysed yet. Upload a CSV containing
                    <code>Time</code>, <code>V1</code>–<code>V28</code>, and <code>Amount</code>
                    in <strong>Analyse Transactions</strong> to generate fraud probabilities, risk tiers, and exportable reports.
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


def render_analyse_transactions() -> None:
    """Render threshold configuration, CSV upload, validation, and ML inference."""
    _render_section_header(
        "Batch Screening",
        "Analyse Transactions",
        "Configure the classification threshold and upload transaction CSV records for Random Forest scoring.",
    )

    # Threshold Configuration Card
    with st.container(border=True):
        t_left, t_mid, t_right = st.columns([2.6, 1.1, 1.1])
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
                st.session_state["results"] = None
                st.session_state["raw_data"] = None
                st.session_state["raw_probabilities"] = None
                st.success("Analysis results cleared.")
                st.rerun()

    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.success(f"File uploaded successfully: {len(data):,} transactions detected.")

            st.markdown("#### Dataset Preview")
            st.dataframe(data.head(), width="stretch")

            missing_columns = [col for col in features if col not in data.columns]

            if missing_columns:
                st.error("Missing required columns: " + ", ".join(missing_columns))
            elif data.empty:
                st.warning("Uploaded file is empty.")
            else:
                if st.button("Analyze Transactions", key="run_analysis_btn", type="primary"):
                    loading_slot = st.empty()
                    loading_slot.markdown(
                        """
                        <div class="fg-loading-banner">
                            <div style="font-weight:600;color:#FFFFFF;">
                                Running FraudGuard Inference Pipeline...
                            </div>
                            <div style="font-size:0.85rem;color:#D4D4D8;margin-top:0.2rem;">
                                Scaling Time &amp; Amount features and scoring transactions with Random Forest.
                            </div>
                            <div class="fg-loading-bar"></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    try:
                        with st.spinner("Scoring transactions..."):
                            X = data[features].copy()
                            for col in features:
                                X[col] = pd.to_numeric(X[col], errors="coerce")

                            if X.isnull().any().any():
                                loading_slot.empty()
                                st.error("Invalid or missing numeric values found.")
                            else:
                                X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
                                probabilities = model.predict_proba(X)[:, 1]
                                threshold = st.session_state["threshold"]

                                st.session_state["raw_data"] = data.copy()
                                st.session_state["raw_probabilities"] = probabilities
                                st.session_state["results"] = _build_results_dataframe(
                                    data, probabilities, threshold
                                )
                                loading_slot.empty()
                                st.success("Transaction analysis completed!")
                                st.rerun()
                    except Exception as exc:
                        loading_slot.empty()
                        st.error(f"Prediction failed: {exc}")
        except Exception as exc:
            st.error(f"CSV reading failed: {exc}")

    # Show quick summary if results already exist
    if st.session_state["results"] is not None:
        st.divider()
        total, fraud, normal, fraud_rate = _compute_summary(st.session_state["results"])
        st.subheader("Latest Batch Result")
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

    results = st.session_state["results"]
    if results is None or results.empty:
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
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Detected", f"{fraud:,}")
    c3.metric("Normal Transactions", f"{normal:,}")
    c4.metric("Fraud Percentage", f"{fraud_rate:.2f}%")

    st.divider()

    # Search and Filters
    f1, f2, f3, f4 = st.columns([2.0, 1.0, 1.0, 1.2])
    with f1:
        search_query = st.text_input(
            "Search Transactions",
            placeholder="Transaction ID, Prediction, Risk Level, or Amount...",
        ).strip()
    with f2:
        pred_filter = st.selectbox("Prediction Filter", ["All", "Fraud", "Normal"])
    with f3:
        risk_filter = st.selectbox("Risk Level Filter", ["All", "High", "Medium", "Low"])
    with f4:
        sort_by = st.selectbox(
            "Sort Order",
            [
                "Transaction ID",
                "Highest Fraud Probability",
                "Highest Amount",
            ],
        )

    filtered = results.copy()
    if pred_filter != "All":
        filtered = filtered[filtered["Prediction"] == pred_filter]
    if risk_filter != "All":
        filtered = filtered[filtered["Risk Level"] == risk_filter]
    if search_query:
        q = search_query.lower()
        mask = (
            filtered["Transaction ID"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["Prediction"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["Risk Level"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["Amount"].astype(str).str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]

    if sort_by == "Highest Fraud Probability":
        filtered = filtered.sort_values("Fraud Probability (%)", ascending=False)
    elif sort_by == "Highest Amount":
        filtered = filtered.sort_values("Amount", ascending=False)
    else:
        filtered = filtered.sort_values("Transaction ID", ascending=True)

    st.caption(f"Showing {len(filtered):,} of {len(results):,} transactions")
    st.dataframe(filtered, width="stretch", hide_index=True)

    # Download Controls
    dl1, dl2, _ = st.columns([1.4, 1.5, 2.1])
    with dl1:
        full_csv = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full CSV Report",
            data=full_csv,
            file_name="FraudGuard_Report.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        filtered_csv = filtered.to_csv(index=False).encode("utf-8")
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
    prob_val = float(tx_row["Fraud Probability (%)"])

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
                <div style="font-family:'JetBrains Mono',monospace;font-size:2rem;font-weight:700;color:#FFFFFF;margin-bottom:0.25rem;">
                    {prob_val:.2f}%
                </div>
                <div style="font-size:0.82rem;color:#A1A1AA;margin-bottom:1rem;">
                    Model Fraud Probability Score (Threshold: {st.session_state['threshold']*100:.0f}%)
                </div>
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.75rem;border-top:1px solid rgba(255,255,255,0.08);padding-top:0.85rem;">
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">Risk Level</div>
                        <div style="font-weight:600;color:#FFFFFF;margin-top:0.15rem;">{html.escape(str(tx_row['Risk Level']))}</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">Amount</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:600;color:#FFFFFF;margin-top:0.15rem;">{float(tx_row['Amount']):.2f}</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem;color:#71717A;text-transform:uppercase;">Time (s)</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:600;color:#FFFFFF;margin-top:0.15rem;">{float(tx_row['Time']):.1f}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("View All 30 Input Features for This Transaction"):
            feature_table = pd.DataFrame(
                {
                    "Feature": features,
                    "Value": [float(tx_row[f]) for f in features],
                }
            )
            st.dataframe(feature_table, width="stretch", hide_index=True)

    with det_right:
        with st.container(border=True):
            st.markdown("#### Top Feature Magnitudes (V1–V28)")
            st.plotly_chart(
                build_transaction_feature_profile(tx_row, features),
                width="stretch",
                config={"displayModeBar": False},
            )


def render_model_performance() -> None:
    """Render live model introspection, feature importance, and documented benchmark metrics."""
    _render_section_header(
        "ML Architecture",
        "Model Performance & Diagnostics",
        "Inspect the active Random Forest model, preprocessing pipeline, and feature importances.",
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algorithm", "Random Forest")
    m2.metric("Estimators", str(getattr(model, "n_estimators", "N/A")))
    m3.metric("Input Features", str(len(features)))
    m4.metric("Active Threshold", f"{st.session_state['threshold']:.2f}")

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.subheader("Documented Test-Split Benchmark")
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
        if hasattr(model, "feature_importances_"):
            with st.container(border=True):
                st.markdown("#### Top 15 Feature Importances")
                st.plotly_chart(
                    build_feature_importance_chart(features, model.feature_importances_, top_n=15),
                    width="stretch",
                    config={"displayModeBar": False},
                )

    with right:
        st.markdown(
            f"""
            <div class="fg-glass-card">
                <h4 style="margin-top:0;">Inference Pipeline Specification</h4>
                <ul style="line-height:1.8;padding-left:1.2rem;margin-bottom:0.8rem;">
                    <li><strong>Model Type:</strong> <code>{html.escape(type(model).__name__)}</code></li>
                    <li><strong>Scaler:</strong> <code>{html.escape(type(scaler).__name__)}</code> (applied to <code>Time</code>, <code>Amount</code>)</li>
                    <li><strong>Scoring Method:</strong> <code>predict_proba()[:, 1]</code></li>
                    <li><strong>Class Weighting:</strong> <code>{html.escape(str(getattr(model, "class_weight", "N/A")))}</code></li>
                    <li><strong>Current Decision Rule:</strong> <code>probability ≥ {st.session_state['threshold']:.2f}</code></li>
                </ul>
                <p style="font-size:0.86rem;color:#A1A1AA;margin-bottom:0;">
                    All 30 model features (<code>Time</code>, <code>V1</code>–<code>V28</code>, <code>Amount</code>)
                    are preserved exactly as saved in <code>models/fraudguard_model.pkl</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    results = st.session_state["results"]
    if results is not None and not results.empty:
        st.divider()
        with st.container(border=True):
            st.markdown("#### Uploaded Batch: Amount vs. Fraud Probability")
            st.plotly_chart(
                build_amount_vs_probability_scatter(results, st.session_state["threshold"]),
                width="stretch",
                config={"displayModeBar": False},
            )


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
                    <strong>FraudGuard</strong> is a machine learning-based credit card fraud detection
                    system built to screen transaction batches, compute calibrated model probability scores,
                    and surface high-risk anomalies through an interactive security dashboard.
                </p>
                <p style="line-height:1.68;margin-bottom:0;">
                    Operators can adjust classification thresholds dynamically, inspect individual
                    transaction feature profiles, filter suspicious records, and export audit-ready CSV reports.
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
                    <li><strong>Machine Learning:</strong> Scikit-learn (RandomForestClassifier, StandardScaler)</li>
                    <li><strong>Data Processing:</strong> Pandas &amp; NumPy</li>
                    <li><strong>Model Serialization:</strong> Joblib (<code>models/fraudguard_model.pkl</code>)</li>
                    <li><strong>Offline Diagnostics:</strong> Matplotlib &amp; Seaborn evaluation scripts</li>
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
                The Random Forest classifier is trained on anonymized PCA-transformed credit card
                transaction features (<code>V1</code>–<code>V28</code>) along with scaled <code>Time</code>
                and <code>Amount</code> fields using a stratified train-test split.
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
elif active_page == "Transaction History":
    render_transaction_history()
elif active_page == "Model Performance":
    render_model_performance()
elif active_page == "About FraudGuard":
    render_about_fraudguard()

render_footer()
_maybe_scroll_to_top()
