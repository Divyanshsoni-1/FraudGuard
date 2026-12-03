"""FraudGuard – Dataset-Agnostic 8-Page Fraud Screening & Universal CSV Diagnostics Platform."""

from __future__ import annotations

import streamlit as st

from core.dataset_registry import DEFAULT_PIPELINE_ID
from core.model_governance import ModelVerificationError
from ui.components import (
    maybe_scroll_to_top,
    render_footer,
    render_sidebar_navigation,
)
from ui.runtime import (
    ASSETS_DIR,
    PAGE_SPECS,
    PAGE_TITLES,
    get_default_threshold,
    get_pipeline_runtime,
    get_public_status_summary,
    restore_persisted_history_if_needed,
    switch_to_page,
)
from ui.state import init_session_state
from ui.styles import get_global_css

st.set_page_config(
    page_title="FraudGuard | Intelligent Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_global_css(ASSETS_DIR), unsafe_allow_html=True)

# Verify default production artifact integrity on startup without exposing internals.
try:
    _startup_rt = get_pipeline_runtime(DEFAULT_PIPELINE_ID)
    for _gov_warn in _startup_rt["verification"].get("warnings", []):
        st.warning(f"Model runtime notice: {_gov_warn}")
except ModelVerificationError:
    st.error("Startup integrity check failed for a required internal screening artifact.")
    st.stop()
except Exception:
    st.error("FraudGuard encountered a startup initialization error.")
    st.stop()

init_session_state(
    default_pipeline_id=DEFAULT_PIPELINE_ID,
    default_threshold=get_default_threshold(),
    default_page="Analyse Transactions",
    restore_fn=restore_persisted_history_if_needed,
)


def _on_chrome_navigate(page_title: str, about_focus: str | None = None) -> None:
    switch_to_page(page_title, about_focus=about_focus)


pages = [
    st.Page(
        spec["path"],
        title=spec["title"],
        icon=spec["icon"],
        url_path=spec["url_path"],
        default=(spec["title"] == "Analyse Transactions"),
    )
    for spec in PAGE_SPECS
]

current_pg = st.navigation(pages, position="sidebar")

render_sidebar_navigation(
    PAGE_TITLES,
    active_page=current_pg.title,
    prod_cfg=get_public_status_summary(),
    on_navigate=_on_chrome_navigate,
)

current_pg.run()

if current_pg.title != "Analyse Transactions" or st.session_state.get("uploaded_df") is not None:
    render_footer(_on_chrome_navigate)
maybe_scroll_to_top()
