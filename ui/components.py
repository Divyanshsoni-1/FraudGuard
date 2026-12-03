"""Reusable Streamlit UI components for FraudGuard headers, navigation, banners, cards, and footer."""

from __future__ import annotations

import html
from typing import Any, Callable, Mapping, Sequence

import streamlit as st

from ui.state import consume_scroll_top_flag, get_active_dataset_context


def render_section_header(kicker: str, title: str, subtitle: str) -> None:
    """Render a standardized glassmorphic section heading banner."""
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


def render_metric_strip(
    items: Sequence[tuple[str, str]],
    *,
    widths: Sequence[float] | None = None,
) -> None:
    """Render a row of Streamlit metric cards with optional proportional column widths."""
    if not items:
        return
    cols = st.columns(list(widths) if widths is not None else len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def render_status_notice(level: str, message: str) -> None:
    """Render a standardized status banner escaping dynamic message text cleanly."""
    normalized = str(level or "info").strip().lower()
    if normalized == "success":
        st.success(message)
    elif normalized == "warning":
        st.warning(message)
    elif normalized == "error":
        st.error(message)
    else:
        st.info(message)


def render_empty_state_card(
    title: str,
    paragraphs_html: Sequence[str],
    *,
    muted_footer_html: str | None = None,
    cta_label: str | None = None,
    cta_key: str | None = None,
    on_cta_click: Callable[..., Any] | None = None,
    cta_args: tuple[Any, ...] = (),
) -> None:
    """Render an animated-border empty-state card with an optional navigation button."""
    body_blocks = "".join(
        f'<p style="margin:0 0 0.65rem 0;color:#A1A1AA;line-height:1.6;">{p}</p>'
        for p in paragraphs_html
    )
    footer_block = (
        f'<p style="margin:0;font-size:0.84rem;color:#71717A;line-height:1.5;">{muted_footer_html}</p>'
        if muted_footer_html
        else ""
    )
    st.markdown(
        f"""
        <div class="fg-animated-border">
            <h4 style="margin:0 0 0.55rem 0;">{html.escape(title)}</h4>
            {body_blocks}
            {footer_block}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if cta_label and cta_key and on_cta_click is not None:
        st.button(
            cta_label,
            key=cta_key,
            type="primary",
            on_click=on_cta_click,
            args=cta_args,
        )


def render_loading_banner(container_slot: Any, title: str, subtitle: str) -> None:
    """Render an animated loading progress banner inside a provided `st.empty()` slot."""
    container_slot.markdown(
        f"""
        <div class="fg-loading-banner">
            <div style="font-weight:600;color:#FFFFFF;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.85rem;color:#D4D4D8;margin-top:0.2rem;">
                {html.escape(subtitle)}
            </div>
            <div class="fg-loading-bar"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_active_dataset_banner() -> dict[str, Any]:
    """Render a read-only banner summarizing the centralized active dataset context."""
    ctx = get_active_dataset_context()
    if ctx["mode"] == "empty":
        return ctx

    dims = (
        f"{ctx['row_count']:,} rows × {ctx['column_count']:,} cols"
        if ctx["column_count"] is not None
        else f"{ctx['row_count']:,} rows"
    )
    if ctx["mode"] == "restored_history":
        sync_label = "Persisted Summary Restored (Raw Inputs Not Stored)"
    elif not ctx["ml_ready"]:
        sync_label = "Universal Data Quality Active · Fraud Screening Unavailable"
    elif ctx["scored"]:
        sync_label = "Screened · Predictions, Risk, Drift & Insights Ready"
    else:
        sync_label = "Validated · Ready to Screen Transactions"

    st.markdown(
        f"""
        <div class="fg-hero-meta" style="margin-bottom:0.85rem;padding:0.55rem 0.9rem;border-radius:10px;border:1px solid rgba(255,255,255,0.08);background:rgba(15,17,26,0.55);">
            <div>Active Dataset: <span>{html.escape(str(ctx['filename']))}</span></div>
            <div>Batch ID: <span>{html.escape(str(ctx['batch_id']))}</span></div>
            <div>Rows: <span>{html.escape(dims)}</span></div>
            <div>Mode: <span>{html.escape(ctx['compat_label'])}</span></div>
            <div>State: <span>{html.escape(sync_label)}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return ctx


def render_navbar(
    pages: Sequence[str],
    *,
    active_page: str,
    threshold: float,
    on_navigate: Callable[..., Any],
) -> None:
    """Render the responsive top glassmorphic application header and 8-page navigation bar."""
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
                <div style="display:flex;align-items:center;font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#A1A1AA;">
                    <span>Decision Threshold: {float(threshold):.2f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Render 4 buttons per row cleanly for 8 pages (or fallback proportionally if != 8)
        split_at = 4 if len(pages) == 8 else 5
        row1_cols = st.columns(min(split_at, len(pages)))
        for idx in range(min(split_at, len(pages))):
            page_name = pages[idx]
            with row1_cols[idx]:
                if st.button(
                    page_name,
                    key=f"nav_btn_{idx}",
                    type="primary" if active_page == page_name else "secondary",
                    width="stretch",
                ):
                    on_navigate(page_name)
        if len(pages) > split_at:
            remaining = len(pages) - split_at
            row2_cols = st.columns(remaining)
            for idx in range(split_at, len(pages)):
                page_name = pages[idx]
                with row2_cols[idx - split_at]:
                    if st.button(
                        page_name,
                        key=f"nav_btn_{idx}",
                        type="primary" if active_page == page_name else "secondary",
                        width="stretch",
                    ):
                        on_navigate(page_name)


def render_sidebar_navigation(
    pages: Sequence[str],
    *,
    active_page: str,
    prod_cfg: Mapping[str, Any],
    on_navigate: Callable[..., Any],
) -> None:
    """Render FraudGuard brand header and compact operational status in the collapsible sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="fg-sidebar-brand">
                <div class="fg-brand-icon" aria-hidden="true">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                        <path d="m9 12 2 2 4-4"/>
                    </svg>
                </div>
                <div>
                    <div class="fg-brand-name">FraudGuard</div>
                    <div class="fg-sidebar-sub">Fraud Screening &amp; Diagnostics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown(
            f"""
            <div class="fg-sidebar-status">
                <div class="fg-sidebar-kicker">Active Workspace</div>
                <div class="fg-sidebar-active">{html.escape(active_page)}</div>
                <div class="fg-sidebar-meta">Status: {html.escape(str(prod_cfg.get('screening_status', 'Ready')))}</div>
                <div class="fg-sidebar-meta">Threshold: {float(prod_cfg['active_threshold']):.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_footer(on_navigate: Callable[..., Any]) -> None:
    """Render minimal footer without duplicating sidebar navigation links."""
    with st.container(key="fg_footer"):
        st.markdown(
            """
            <div class="fg-footer-row">
                <div>
                    <span class="fg-footer-brand">FraudGuard</span>
                    <span class="fg-footer-tagline"> &middot; &ldquo;Smarter Detection. Safer Transactions.&rdquo;</span>
                </div>
                <div class="fg-footer-copy" style="margin-top:0;">Copyright &copy; 2026 FraudGuard.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def maybe_scroll_to_top() -> None:
    """Smoothly scroll main viewport to top after cross-page navigation clicks."""
    if consume_scroll_top_flag():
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
