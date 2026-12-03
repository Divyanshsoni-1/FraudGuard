"""Settings view: detection sensitivity controls, persistence/privacy tools, and product information."""

from __future__ import annotations

from pathlib import Path
import tempfile

import streamlit as st

from core.database import DatabaseError, backup_database
from ui.components import render_section_header
from ui.runtime import (
    get_default_threshold,
    get_persistence_status,
    get_repository,
    get_upload_limits,
    on_threshold_slider_change,
    sync_threshold,
    verify_all_internal_engines,
)
from ui.state import reset_all_dataset_state


def render() -> None:
    """Render application configuration, persistence controls, and About FraudGuard documentation."""
    focus = st.session_state.get("about_focus", "About FraudGuard")
    render_section_header(
        "Configuration & System Information",
        "Settings",
        "Manage detection threshold sensitivity, local SQLite privacy controls, and product documentation.",
    )

    # 1. Operational Detection Sensitivity & Resource Bounds
    s_left, s_right = st.columns(2)
    with s_left:
        with st.container(border=True):
            st.markdown("#### Decision Threshold Calibration")
            st.caption(
                "Adjust how strictly Fraud probability scores map to Fraud vs. Normal labels across the session."
            )
            st.slider(
                "Default Decision Threshold",
                min_value=0.05,
                max_value=0.95,
                value=float(st.session_state["threshold"]),
                step=0.05,
                key="settings_threshold_slider",
                on_change=on_threshold_slider_change,
                args=("settings_threshold_slider",),
            )
            default_thr = get_default_threshold()
            if st.button("Reset to Verified Default (0.30)", key="settings_reset_thr_btn", width="stretch"):
                sync_threshold(default_thr)
                st.success(f"Threshold restored to {default_thr:.2f}.")
                st.rerun()

    with s_right:
        with st.container(border=True):
            st.markdown("#### Governance & Upload Boundaries")
            health = verify_all_internal_engines()
            st.metric(
                "Internal Engine Integrity",
                "Verified" if health["all_verified"] else "Verification Warning",
            )
            limits = get_upload_limits()
            st.caption(
                f"Configured CSV limits ({'Cloud Constrained' if limits['cloud_constrained'] else 'Local Workstation'}): "
                f"up to **{limits['max_mb']:.0f} MB** and **{limits['max_rows']:,} rows** per upload (zero silent truncation)."
            )
            for cfg_warn in limits.get("warnings", []):
                st.warning(cfg_warn)
            if st.button("Clear Active Dataset & Session Results", key="settings_clear_session_btn", width="stretch"):
                reset_all_dataset_state()
                st.session_state.pop("_backup_snapshot_bytes", None)
                st.session_state["tx_uploader_nonce"] = int(st.session_state.get("tx_uploader_nonce", 0)) + 1
                st.success("Active in-memory dataset and analysis state cleared.")
                st.rerun()

    st.divider()

    # 2. Deployment Privacy Mode, Persistence & Consistent Snapshot Backup
    p_status = get_persistence_status()
    with st.container(border=True):
        st.markdown("#### Deployment Privacy Mode & Storage")
        st.info(f"**Active Mode:** {p_status['public_mode_label']} — {p_status['public_mode_description']}")
        st.caption(
            "FraudGuard never writes full uploaded CSV payloads or raw transaction feature vectors to disk. "
            "Persistent SQLite storage activates only in verified user-scoped storage or explicit local single-user mode."
        )
        repo = get_repository()
        if repo is None or not p_status.get("persistence_enabled"):
            st.metric("Session Persistence Scope", "Ephemeral Session Only")
            st.caption(
                "Cross-session history restoration and database backup downloads are disabled in this mode to prevent "
                "any shared persistence across visitors."
            )
        else:
            batch_count = 0
            try:
                batch_count = len(repo.list_batches(compatible_only=False, limit=500))
            except DatabaseError:
                batch_count = 0

            st.metric("Persisted Batches in Authorized Storage", f"{batch_count:,}")
            if str(repo.db_path) != ":memory:":
                if st.button("Prepare Consistent SQLite Snapshot", key="settings_prep_backup_btn"):
                    try:
                        with tempfile.TemporaryDirectory() as tmpdir:
                            snap_path = Path(tmpdir) / "fraudguard_backup.db"
                            backup_database(repo.db_path, snap_path)
                            st.session_state["_backup_snapshot_bytes"] = snap_path.read_bytes()
                            st.success("Database snapshot prepared and ready for download.")
                    except DatabaseError:
                        st.error("Unable to prepare local SQLite snapshot.")

                snap_bytes = st.session_state.get("_backup_snapshot_bytes")
                if snap_bytes:
                    st.download_button(
                        "Download SQLite Backup (.db)",
                        data=snap_bytes,
                        file_name="fraudguard_backup.db",
                        mime="application/octet-stream",
                        key="settings_dl_backup_btn",
                    )

    st.divider()

    # 3. Preserved Product Information Cards (Dataset-Agnostic Public Copy)
    c1, c2 = st.columns(2)
    with c1:
        about_cls = "fg-animated-border" if focus == "About FraudGuard" else "fg-glass-card"
        st.markdown(
            f"""
            <div class="{about_cls}">
                <h4 style="margin-top:0;">About FraudGuard</h4>
                <p style="line-height:1.68;">
                    <strong>FraudGuard</strong> is a single-tenant, analyst-assisted fraud detection and universal
                    CSV diagnostics platform. Users upload any structured transaction or tabular CSV once, and
                    FraudGuard automatically inspects structural quality while routing compatible transaction
                    schemas through verified internal fraud screening pipelines.
                </p>
                <p style="line-height:1.68;margin-bottom:0;">
                    Analysts can adjust decision thresholds dynamically, inspect SHAP attributions, triage alerts with
                    local SQLite persistence and append-only audit logs, and export protected CSV and PDF reports.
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
                    <li><strong>Frontend &amp; Runtime:</strong> Streamlit Multi-Page Navigation, Custom Dark CSS &amp; Plotly</li>
                    <li><strong>Screening &amp; Explainability:</strong> Scikit-learn Verified Tree Classifiers &amp; SHAP TreeExplainer</li>
                    <li><strong>Governance &amp; Security:</strong> Pre-Load SHA-256 Verification, CSV Formula &amp; PDF XML Escaping</li>
                    <li><strong>Persistence &amp; Reporting:</strong> SQLite (WAL + Append-Only Audit Log) &amp; ReportLab PDFs</li>
                    <li><strong>Data &amp; Statistics:</strong> Pandas, NumPy, SciPy &amp; Matplotlib</li>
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
                FraudGuard strictly validates input schemas before running inference so unsupported or malformed CSVs
                never receive fabricated predictions. Raw training data is never exposed in the dashboard UI.
            </p>
            <p style="line-height:1.68;margin-bottom:0.4rem;">
                <strong>Disclaimer:</strong> Fraud probability scores and risk tiers are analyst decision-support signals
                intended for supervised review and demonstration workflows, not standalone financial authorization.
            </p>
            <div style="font-size:0.85rem;color:#A1A1AA;">
                Author: <strong>Divyansh Soni</strong> · B.Tech – Computer Science Engineering (AI &amp; Data Science)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


render()
