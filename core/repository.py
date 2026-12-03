"""Repository layer for FraudGuard SQLite persistence and append-only audit history.

All SQL queries are parameterized, execute inside explicit transaction
boundaries, and avoid persisting full uploaded CSVs or raw 30-feature vectors.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sqlite3
from typing import Any
import uuid

import pandas as pd

from core.database import (
    DEFAULT_DB_PATH,
    DatabaseError,
    connect_database,
    initialize_database,
    transaction,
)
from core.monitoring import ALERT_COLUMNS, ALERT_STATUSES, RESOLVED_STATUSES

_ACTION_TO_STATUS: dict[str, str] = {
    "review": "Under Review",
    "escalate": "Escalated",
    "resolve_fraud": "Resolved – Confirmed Fraud",
    "resolve_legitimate": "Resolved – Legitimate",
    "reopen": "Under Review",
}

_ACTION_TO_EVENT_TYPE: dict[str, str] = {
    "review": "STATUS_CHANGED",
    "escalate": "ALERT_ESCALATED",
    "resolve_fraud": "ALERT_RESOLVED",
    "resolve_legitimate": "ALERT_RESOLVED",
    "reopen": "ALERT_REOPENED",
}

RESULT_HISTORY_COLUMNS: list[str] = [
    "Transaction ID",
    "Prediction",
    "Fraud Probability (%)",
    "Risk Level",
    "Risk Score (0-100)",
    "Risk Category",
    "Indicator Score",
    "Active Indicators",
    "Unavailable Indicators",
    "Amount Baseline Source",
    "Risk Factors",
    "Alert Status",
    "Created At",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _new_event_id() -> str:
    return f"EVT-{uuid.uuid4().hex[:16].upper()}"


def sanitize_source_filename(filename: str | None, default: str = "uploaded_dataset.csv") -> str:
    """Strip directory traversal and control characters from source CSV filenames."""
    raw = str(filename or "").strip()
    if not raw:
        return default
    base = raw.replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", "", base).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return default
    return cleaned[:120]


def _sanitize_text_field(value: Any, *, max_len: int = 1000) -> str:
    text = str(value if value is not None else "")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", "", text).strip()
    return text[:max_len]


def build_deterministic_batch_id(
    dataset_fingerprint: str,
    *,
    schema_compatible: bool,
    model_artifact_hash: str | None = None,
    dataset_type: str = "creditcard",
) -> str:
    """Return a deterministic batch identifier for repeatable, idempotent persistence."""
    norm_type = str(dataset_type or "creditcard").strip().lower()
    payload = f"{norm_type}|{dataset_fingerprint}|{int(bool(schema_compatible))}|{model_artifact_hash or 'none'}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12].upper()
    prefix = "BATCH" if schema_compatible else "INCOMPAT"
    return f"{prefix}-{digest}"


def _build_run_key(
    *,
    batch_id: str,
    schema_compatible: bool,
    active_threshold: float | None,
    row_count: int,
    fraud_count: int,
    dataset_type: str = "creditcard",
) -> str:
    thr_part = f"{float(active_threshold):.6f}" if active_threshold is not None else "none"
    norm_type = str(dataset_type or "creditcard").strip().lower()
    raw = f"{norm_type}|{batch_id}|{int(bool(schema_compatible))}|{thr_part}|{int(row_count)}|{int(fraud_count)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class FraudGuardRepository:
    """Single-tenant repository managing batches, transactions, alerts, and audit log."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        *,
        auto_init: bool = True,
    ) -> None:
        self.db_path = db_path if str(db_path) == ":memory:" else Path(db_path)
        if auto_init:
            initialize_database(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return connect_database(self.db_path)

    def _append_audit_event(
        self,
        conn: sqlite3.Connection,
        *,
        batch_id: str | None,
        entity_type: str,
        entity_id: str,
        event_type: str,
        previous_value: str | None = None,
        new_value: str | None = None,
        actor: str = "analyst",
        details: str = "",
        created_at: str | None = None,
    ) -> str:
        event_id = _new_event_id()
        ts = created_at or _utc_now_iso()
        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, batch_id, entity_type, entity_id, event_type,
                previous_value, new_value, actor, details, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                batch_id,
                str(entity_type),
                str(entity_id),
                str(event_type),
                str(previous_value) if previous_value is not None else None,
                str(new_value) if new_value is not None else None,
                _sanitize_text_field(actor, max_len=64) or "analyst",
                _sanitize_text_field(details, max_len=500),
                ts,
            ),
        )
        return event_id

    def save_analysis_batch(
        self,
        *,
        results_df: pd.DataFrame,
        alerts_df: pd.DataFrame | None,
        source_filename: str | None,
        dataset_fingerprint: str,
        active_threshold: float,
        model_id: str | None,
        model_version: str | None,
        model_artifact_hash: str | None,
        batch_id: str | None = None,
        actor: str = "analyst",
        dataset_type: str = "creditcard",
    ) -> dict[str, Any]:
        """Persist a completed compatible analysis batch, minimal tx history, alerts, and audit trail."""
        if results_df is None or results_df.empty:
            raise ValueError("Cannot persist an empty compatible analysis batch.")

        required_cols = {
            "Transaction ID",
            "Prediction",
            "Fraud Probability (%)",
            "Risk Level",
            "Risk Score (0-100)",
            "Risk Category",
        }
        missing = [c for c in required_cols if c not in results_df.columns]
        if missing:
            raise ValueError("Missing required prediction columns for persistence: " + ", ".join(missing))

        norm_type = str(dataset_type or "creditcard").strip().lower()
        safe_filename = sanitize_source_filename(source_filename)
        resolved_batch_id = batch_id or build_deterministic_batch_id(
            dataset_fingerprint,
            schema_compatible=True,
            model_artifact_hash=model_artifact_hash,
            dataset_type=norm_type,
        )

        row_count = int(len(results_df))
        fraud_count = int((results_df["Prediction"] == "Fraud").sum())
        critical_count = int((results_df["Risk Category"] == "Critical").sum())
        high_count = int((results_df["Risk Category"] == "High").sum())
        medium_count = int((results_df["Risk Category"] == "Medium").sum())
        low_count = int((results_df["Risk Category"] == "Low").sum())
        run_key = _build_run_key(
            batch_id=resolved_batch_id,
            schema_compatible=True,
            active_threshold=float(active_threshold),
            row_count=row_count,
            fraud_count=fraud_count,
            dataset_type=norm_type,
        )

        now_iso = _utc_now_iso()
        conn = self._connect()
        try:
            with transaction(conn):
                existing_run = conn.execute(
                    "SELECT batch_id FROM analysis_batches WHERE run_key = ?;",
                    (run_key,),
                ).fetchone()
                if existing_run is not None:
                    # Idempotent rerun guard: still refresh upload_timestamp only? No — keep zero writes on exact rerun!
                    return {
                        "batch_id": str(existing_run["batch_id"]),
                        "created": False,
                        "duplicate_skipped": True,
                    }

                existing_batch = conn.execute(
                    "SELECT batch_id, active_threshold FROM analysis_batches WHERE batch_id = ?;",
                    (resolved_batch_id,),
                ).fetchone()

                # Map alert status per Transaction ID so transaction_history stores current alert status.
                alert_status_by_tx: dict[int, str] = {}
                existing_alerts_rows = conn.execute(
                    "SELECT alert_id, transaction_id, alert_status, analyst_notes, created_at FROM alerts WHERE batch_id = ?;",
                    (resolved_batch_id,),
                ).fetchall()
                prior_alerts_by_tx = {
                    int(r["transaction_id"]): dict(r)
                    for r in existing_alerts_rows
                }

                if alerts_df is not None and not alerts_df.empty:
                    for _, arow in alerts_df.iterrows():
                        tx_id = int(arow["Transaction ID"])
                        prior = prior_alerts_by_tx.get(tx_id)
                        alert_status_by_tx[tx_id] = (
                            str(prior["alert_status"]) if prior is not None else str(arow["Alert Status"])
                        )

                if existing_batch is None:
                    conn.execute(
                        """
                        INSERT INTO analysis_batches (
                            batch_id, upload_timestamp, source_filename, row_count, schema_compatible,
                            dataset_type, model_id, model_version, model_artifact_hash, active_threshold,
                            fraud_count, critical_count, high_count, medium_count, low_count,
                            dataset_fingerprint, run_key, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            resolved_batch_id,
                            now_iso,
                            safe_filename,
                            row_count,
                            norm_type,
                            model_id,
                            model_version,
                            model_artifact_hash,
                            float(active_threshold),
                            fraud_count,
                            critical_count,
                            high_count,
                            medium_count,
                            low_count,
                            str(dataset_fingerprint),
                            run_key,
                            now_iso,
                            now_iso,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE analysis_batches
                        SET upload_timestamp = ?,
                            source_filename = ?,
                            dataset_type = ?,
                            active_threshold = ?,
                            fraud_count = ?,
                            critical_count = ?,
                            high_count = ?,
                            medium_count = ?,
                            low_count = ?,
                            run_key = ?,
                            updated_at = ?
                        WHERE batch_id = ?;
                        """,
                        (
                            now_iso,
                            safe_filename,
                            norm_type,
                            float(active_threshold),
                            fraud_count,
                            critical_count,
                            high_count,
                            medium_count,
                            low_count,
                            run_key,
                            now_iso,
                            resolved_batch_id,
                        ),
                    )

                tx_params: list[tuple[Any, ...]] = []
                for _, row in results_df.iterrows():
                    tx_id = int(row["Transaction ID"])
                    tx_params.append(
                        (
                            resolved_batch_id,
                            tx_id,
                            str(row["Prediction"]),
                            round(float(row["Fraud Probability (%)"]), 4),
                            round(float(row["Risk Score (0-100)"]), 4),
                            str(row["Risk Category"]),
                            str(row["Risk Level"]),
                            round(float(row.get("Indicator Score", 0.0)), 4),
                            _sanitize_text_field(row.get("Active Indicators", "None"), max_len=250),
                            _sanitize_text_field(row.get("Unavailable Indicators", "None"), max_len=250),
                            _sanitize_text_field(row.get("Amount Baseline Source", "Unavailable"), max_len=120),
                            _sanitize_text_field(row.get("Risk Factors", ""), max_len=600),
                            alert_status_by_tx.get(tx_id),
                            now_iso,
                            now_iso,
                        )
                    )

                conn.executemany(
                    """
                    INSERT INTO transaction_history (
                        batch_id, transaction_id, prediction, fraud_probability_pct,
                        risk_score, risk_tier, risk_level, indicator_score,
                        active_indicators, unavailable_indicators, amount_baseline_source,
                        risk_factors, current_alert_status, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(batch_id, transaction_id) DO UPDATE SET
                        prediction = excluded.prediction,
                        fraud_probability_pct = excluded.fraud_probability_pct,
                        risk_score = excluded.risk_score,
                        risk_tier = excluded.risk_tier,
                        risk_level = excluded.risk_level,
                        indicator_score = excluded.indicator_score,
                        active_indicators = excluded.active_indicators,
                        unavailable_indicators = excluded.unavailable_indicators,
                        amount_baseline_source = excluded.amount_baseline_source,
                        risk_factors = excluded.risk_factors,
                        current_alert_status = COALESCE(
                            transaction_history.current_alert_status,
                            excluded.current_alert_status
                        ),
                        updated_at = excluded.updated_at;
                    """,
                    tx_params,
                )

                created_alerts_count = self._upsert_alerts_in_tx(
                    conn,
                    batch_id=resolved_batch_id,
                    alerts_df=alerts_df,
                    prior_alerts_by_tx=prior_alerts_by_tx,
                    now_iso=now_iso,
                    actor=actor,
                )

                if existing_batch is None:
                    self._append_audit_event(
                        conn,
                        batch_id=resolved_batch_id,
                        entity_type="batch",
                        entity_id=resolved_batch_id,
                        event_type="BATCH_ANALYSIS_COMPLETED",
                        previous_value=None,
                        new_value=f"rows={row_count}, fraud={fraud_count}, threshold={float(active_threshold):.2f}",
                        actor=actor,
                        details=f"Source: {safe_filename} | Alerts created: {created_alerts_count}",
                        created_at=now_iso,
                    )
                else:
                    prev_thr = existing_batch["active_threshold"]
                    self._append_audit_event(
                        conn,
                        batch_id=resolved_batch_id,
                        entity_type="batch",
                        entity_id=resolved_batch_id,
                        event_type="THRESHOLD_UPDATED",
                        previous_value=f"{float(prev_thr):.2f}" if prev_thr is not None else None,
                        new_value=f"{float(active_threshold):.2f}",
                        actor=actor,
                        details=f"Fraud count updated to {fraud_count}",
                        created_at=now_iso,
                    )

                return {
                    "batch_id": resolved_batch_id,
                    "created": existing_batch is None,
                    "duplicate_skipped": False,
                    "alerts_created": created_alerts_count,
                }
        finally:
            conn.close()

    def _upsert_alerts_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        batch_id: str,
        alerts_df: pd.DataFrame | None,
        prior_alerts_by_tx: dict[int, dict[str, Any]],
        now_iso: str,
        actor: str,
    ) -> int:
        active_tx_ids: set[int] = set()
        created_count = 0
        if alerts_df is not None and not alerts_df.empty:
            for _, row in alerts_df.iterrows():
                tx_id = int(row["Transaction ID"])
                active_tx_ids.add(tx_id)
                alert_id = str(row["Alert ID"])
                severity = str(row["Severity"])
                prediction = str(row["Prediction"])
                prob_pct = round(float(row["Fraud Probability (%)"]), 4)
                risk_score = round(float(row["Risk Score (0-100)"]), 4)
                risk_tier = str(row["Risk Category"])
                alert_reason = _sanitize_text_field(row["Alert Reason"], max_len=400)
                requested_status = str(row["Alert Status"])
                if requested_status not in ALERT_STATUSES:
                    raise ValueError(f"Unsupported alert status: {requested_status!r}")
                creation_time = _sanitize_text_field(row.get("Creation Time") or now_iso, max_len=40)

                prior = prior_alerts_by_tx.get(tx_id)
                if prior is None:
                    conn.execute(
                        """
                        INSERT INTO alerts (
                            batch_id, alert_id, transaction_id, severity, prediction,
                            fraud_probability_pct, risk_score, risk_tier, alert_reason,
                            alert_status, analyst_notes, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?);
                        """,
                        (
                            batch_id,
                            alert_id,
                            tx_id,
                            severity,
                            prediction,
                            prob_pct,
                            risk_score,
                            risk_tier,
                            alert_reason,
                            requested_status,
                            creation_time,
                            now_iso,
                        ),
                    )
                    conn.execute(
                        """
                        UPDATE transaction_history
                        SET current_alert_status = ?, updated_at = ?
                        WHERE batch_id = ? AND transaction_id = ?;
                        """,
                        (requested_status, now_iso, batch_id, tx_id),
                    )
                    self._append_audit_event(
                        conn,
                        batch_id=batch_id,
                        entity_type="alert",
                        entity_id=alert_id,
                        event_type="ALERT_CREATED",
                        previous_value=None,
                        new_value=requested_status,
                        actor=actor,
                        details=f"Tx #{tx_id} ({severity})",
                        created_at=now_iso,
                    )
                    created_count += 1
                else:
                    preserved_status = str(prior["alert_status"])
                    conn.execute(
                        """
                        UPDATE alerts
                        SET severity = ?,
                            prediction = ?,
                            fraud_probability_pct = ?,
                            risk_score = ?,
                            risk_tier = ?,
                            alert_reason = ?,
                            updated_at = ?
                        WHERE batch_id = ? AND transaction_id = ?;
                        """,
                        (
                            severity,
                            prediction,
                            prob_pct,
                            risk_score,
                            risk_tier,
                            alert_reason,
                            now_iso,
                            batch_id,
                            tx_id,
                        ),
                    )
                    conn.execute(
                        """
                        UPDATE transaction_history
                        SET current_alert_status = ?, updated_at = ?
                        WHERE batch_id = ? AND transaction_id = ?;
                        """,
                        (preserved_status, now_iso, batch_id, tx_id),
                    )

        # Remove only untriaged 'New' alerts that no longer trigger after a threshold update
        for prior_tx_id, prior in prior_alerts_by_tx.items():
            if prior_tx_id not in active_tx_ids and str(prior["alert_status"]) == "New":
                conn.execute(
                    "DELETE FROM alerts WHERE batch_id = ? AND transaction_id = ? AND alert_status = 'New';",
                    (batch_id, prior_tx_id),
                )
                conn.execute(
                    "UPDATE transaction_history SET current_alert_status = NULL, updated_at = ? WHERE batch_id = ? AND transaction_id = ?;",
                    (now_iso, batch_id, prior_tx_id),
                )

        return created_count

    def record_incompatible_batch(
        self,
        *,
        source_filename: str | None,
        row_count: int,
        dataset_fingerprint: str,
        batch_id: str | None = None,
        actor: str = "analyst",
        dataset_type: str = "incompatible",
    ) -> dict[str, Any]:
        """Log metadata for an incompatible CSV upload without creating fraud prediction rows."""
        safe_filename = sanitize_source_filename(source_filename)
        norm_type = str(dataset_type or "incompatible").strip().lower()
        resolved_batch_id = batch_id or build_deterministic_batch_id(
            dataset_fingerprint,
            schema_compatible=False,
            model_artifact_hash=None,
            dataset_type=norm_type,
        )
        run_key = _build_run_key(
            batch_id=resolved_batch_id,
            schema_compatible=False,
            active_threshold=None,
            row_count=int(row_count),
            fraud_count=0,
            dataset_type=norm_type,
        )
        now_iso = _utc_now_iso()

        conn = self._connect()
        try:
            with transaction(conn):
                existing = conn.execute(
                    "SELECT batch_id FROM analysis_batches WHERE run_key = ?;",
                    (run_key,),
                ).fetchone()
                if existing is not None:
                    return {
                        "batch_id": str(existing["batch_id"]),
                        "created": False,
                        "duplicate_skipped": True,
                    }

                conn.execute(
                    """
                    INSERT INTO analysis_batches (
                        batch_id, upload_timestamp, source_filename, row_count, schema_compatible,
                        dataset_type, model_id, model_version, model_artifact_hash, active_threshold,
                        fraud_count, critical_count, high_count, medium_count, low_count,
                        dataset_fingerprint, run_key, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, 0, ?, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, ?, ?, ?, ?);
                    """,
                    (
                        resolved_batch_id,
                        now_iso,
                        safe_filename,
                        int(row_count),
                        norm_type,
                        str(dataset_fingerprint),
                        run_key,
                        now_iso,
                        now_iso,
                    ),
                )
                self._append_audit_event(
                    conn,
                    batch_id=resolved_batch_id,
                    entity_type="batch",
                    entity_id=resolved_batch_id,
                    event_type="INCOMPATIBLE_UPLOAD_LOGGED",
                    previous_value=None,
                    new_value="schema_compatible=0",
                    actor=actor,
                    details=f"Universal DQ only for {safe_filename} ({int(row_count)} rows)",
                    created_at=now_iso,
                )
                return {
                    "batch_id": resolved_batch_id,
                    "created": True,
                    "duplicate_skipped": False,
                }
        finally:
            conn.close()

    def transition_alert_status(
        self,
        *,
        batch_id: str,
        alert_id: str,
        action: str,
        actor: str = "analyst",
        note: str | None = None,
    ) -> dict[str, Any]:
        """Persist an analyst status transition and append a corresponding audit event."""
        if action not in _ACTION_TO_STATUS:
            raise ValueError(f"Unsupported alert workflow action: {action!r}.")

        target_status = _ACTION_TO_STATUS[action]
        event_type = _ACTION_TO_EVENT_TYPE[action]
        now_iso = _utc_now_iso()

        conn = self._connect()
        try:
            with transaction(conn):
                row = conn.execute(
                    """
                    SELECT alert_id, transaction_id, alert_status, analyst_notes
                    FROM alerts
                    WHERE batch_id = ? AND alert_id = ?;
                    """,
                    (str(batch_id), str(alert_id)),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Alert '{alert_id}' not found in batch '{batch_id}'.")

                prev_status = str(row["alert_status"])
                tx_id = int(row["transaction_id"])
                if action == "reopen" and prev_status not in RESOLVED_STATUSES and prev_status != "Escalated":
                    raise ValueError("Only Resolved or Escalated alerts can be reopened.")

                if prev_status == target_status and note is None:
                    return {
                        "batch_id": str(batch_id),
                        "alert_id": str(alert_id),
                        "previous_status": prev_status,
                        "new_status": target_status,
                        "changed": False,
                    }

                updated_note = (
                    _sanitize_text_field(note, max_len=2000)
                    if note is not None
                    else str(row["analyst_notes"])
                )
                conn.execute(
                    """
                    UPDATE alerts
                    SET alert_status = ?, analyst_notes = ?, updated_at = ?
                    WHERE batch_id = ? AND alert_id = ?;
                    """,
                    (target_status, updated_note, now_iso, str(batch_id), str(alert_id)),
                )
                conn.execute(
                    """
                    UPDATE transaction_history
                    SET current_alert_status = ?, updated_at = ?
                    WHERE batch_id = ? AND transaction_id = ?;
                    """,
                    (target_status, now_iso, str(batch_id), tx_id),
                )

                event_id = None
                if prev_status != target_status:
                    event_id = self._append_audit_event(
                        conn,
                        batch_id=str(batch_id),
                        entity_type="alert",
                        entity_id=str(alert_id),
                        event_type=event_type,
                        previous_value=prev_status,
                        new_value=target_status,
                        actor=actor,
                        details=f"Action '{action}' on Tx #{tx_id}",
                        created_at=now_iso,
                    )

                if note is not None and updated_note != str(row["analyst_notes"]):
                    self._append_audit_event(
                        conn,
                        batch_id=str(batch_id),
                        entity_type="alert",
                        entity_id=str(alert_id),
                        event_type="ANALYST_NOTE_UPDATED",
                        previous_value=str(row["analyst_notes"]),
                        new_value=updated_note,
                        actor=actor,
                        details=f"Updated note on {alert_id}",
                        created_at=now_iso,
                    )

                return {
                    "batch_id": str(batch_id),
                    "alert_id": str(alert_id),
                    "previous_status": prev_status,
                    "new_status": target_status,
                    "changed": prev_status != target_status,
                    "event_id": event_id,
                }
        finally:
            conn.close()

    def update_alert_note(
        self,
        *,
        batch_id: str,
        alert_id: str,
        note: str,
        actor: str = "analyst",
    ) -> bool:
        """Persist analyst investigation notes for an alert and append an audit event if changed."""
        cleaned_note = _sanitize_text_field(note, max_len=2000)
        now_iso = _utc_now_iso()
        conn = self._connect()
        try:
            with transaction(conn):
                row = conn.execute(
                    "SELECT analyst_notes FROM alerts WHERE batch_id = ? AND alert_id = ?;",
                    (str(batch_id), str(alert_id)),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Alert '{alert_id}' not found in batch '{batch_id}'.")

                prev_note = str(row["analyst_notes"])
                if prev_note == cleaned_note:
                    return False

                conn.execute(
                    """
                    UPDATE alerts
                    SET analyst_notes = ?, updated_at = ?
                    WHERE batch_id = ? AND alert_id = ?;
                    """,
                    (cleaned_note, now_iso, str(batch_id), str(alert_id)),
                )
                self._append_audit_event(
                    conn,
                    batch_id=str(batch_id),
                    entity_type="alert",
                    entity_id=str(alert_id),
                    event_type="ANALYST_NOTE_UPDATED",
                    previous_value=prev_note,
                    new_value=cleaned_note,
                    actor=actor,
                    details=f"Analyst notes updated on {alert_id}",
                    created_at=now_iso,
                )
                return True
        finally:
            conn.close()

    def list_batches(
        self,
        *,
        compatible_only: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List persisted analysis batches ordered from newest to oldest."""
        conn = self._connect()
        try:
            where_clause = "WHERE schema_compatible = 1" if compatible_only else ""
            rows = conn.execute(
                f"""
                SELECT *
                FROM analysis_batches
                {where_clause}
                ORDER BY upload_timestamp DESC, updated_at DESC, rowid DESC
                LIMIT ?;
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def load_batch(self, batch_id: str) -> dict[str, Any] | None:
        """Load a persisted batch, its transaction history DataFrame, alerts, notes, and audit events."""
        conn = self._connect()
        try:
            batch_row = conn.execute(
                "SELECT * FROM analysis_batches WHERE batch_id = ?;",
                (str(batch_id),),
            ).fetchone()
            if batch_row is None:
                return None

            tx_rows = conn.execute(
                """
                SELECT
                    transaction_id, prediction, fraud_probability_pct, risk_level,
                    risk_score, risk_tier, indicator_score, active_indicators,
                    unavailable_indicators, amount_baseline_source, risk_factors,
                    current_alert_status, created_at
                FROM transaction_history
                WHERE batch_id = ?
                ORDER BY transaction_id ASC;
                """,
                (str(batch_id),),
            ).fetchall()

            results_records = [
                {
                    "Transaction ID": int(r["transaction_id"]),
                    "Prediction": str(r["prediction"]),
                    "Fraud Probability (%)": round(float(r["fraud_probability_pct"]), 2),
                    "Risk Level": str(r["risk_level"]),
                    "Risk Score (0-100)": round(float(r["risk_score"]), 2),
                    "Risk Category": str(r["risk_tier"]),
                    "Indicator Score": round(float(r["indicator_score"]), 2),
                    "Active Indicators": str(r["active_indicators"]),
                    "Unavailable Indicators": str(r["unavailable_indicators"]),
                    "Amount Baseline Source": str(r["amount_baseline_source"]),
                    "Risk Factors": str(r["risk_factors"]),
                    "Alert Status": str(r["current_alert_status"]) if r["current_alert_status"] else "None",
                    "Created At": str(r["created_at"]),
                }
                for r in tx_rows
            ]
            results_df = (
                pd.DataFrame(results_records, columns=RESULT_HISTORY_COLUMNS)
                if results_records
                else pd.DataFrame(columns=RESULT_HISTORY_COLUMNS)
            )

            alert_rows = conn.execute(
                """
                SELECT
                    alert_id, transaction_id, severity, prediction, fraud_probability_pct,
                    risk_score, risk_tier, alert_reason, alert_status, analyst_notes, created_at
                FROM alerts
                WHERE batch_id = ?
                ORDER BY transaction_id ASC;
                """,
                (str(batch_id),),
            ).fetchall()

            alerts_records = [
                {
                    "Alert ID": str(r["alert_id"]),
                    "Transaction ID": int(r["transaction_id"]),
                    "Severity": str(r["severity"]),
                    "Prediction": str(r["prediction"]),
                    "Fraud Probability (%)": round(float(r["fraud_probability_pct"]), 2),
                    "Risk Score (0-100)": round(float(r["risk_score"]), 2),
                    "Risk Category": str(r["risk_tier"]),
                    "Alert Reason": str(r["alert_reason"]),
                    "Alert Status": str(r["alert_status"]),
                    "Creation Time": str(r["created_at"]),
                }
                for r in alert_rows
            ]
            alerts_df = (
                pd.DataFrame(alerts_records, columns=ALERT_COLUMNS)
                if alerts_records
                else pd.DataFrame(columns=ALERT_COLUMNS)
            )
            analyst_notes = {
                str(r["alert_id"]): str(r["analyst_notes"])
                for r in alert_rows
            }

            audit_rows = conn.execute(
                """
                SELECT *
                FROM audit_events
                WHERE batch_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 500;
                """,
                (str(batch_id),),
            ).fetchall()

            return {
                "batch": dict(batch_row),
                "results_df": results_df,
                "alerts_df": alerts_df,
                "analyst_notes": analyst_notes,
                "audit_events": [dict(r) for r in audit_rows],
            }
        finally:
            conn.close()

    def load_latest_compatible_batch(self) -> dict[str, Any] | None:
        """Restore the most recent compatible analysis batch on application startup."""
        batches = self.list_batches(compatible_only=True, limit=1)
        if not batches:
            return None
        return self.load_batch(str(batches[0]["batch_id"]))

    def list_audit_events(
        self,
        *,
        batch_id: str | None = None,
        entity_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Query append-only audit events safely with optional filters."""
        conn = self._connect()
        try:
            clauses: list[str] = []
            params: list[Any] = []
            if batch_id is not None:
                clauses.append("batch_id = ?")
                params.append(str(batch_id))
            if entity_id is not None:
                clauses.append("entity_id = ?")
                params.append(str(entity_id))
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(int(limit))
            rows = conn.execute(
                f"""
                SELECT *
                FROM audit_events
                {where_sql}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?;
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
