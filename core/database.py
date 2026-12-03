"""SQLite database connection, schema management, and migrations for FraudGuard.

Single-tenant local persistence storing normalized analysis batches, minimal
transaction analytics history, monitoring alerts, and an append-only audit log.
Raw 30-feature inputs and full uploaded CSV files are intentionally excluded.

Backup & Recovery Considerations:
  - Uses SQLite WAL (Write-Ahead Logging) mode for resilient single-tenant
    writes across Streamlit reruns; companion ``-wal`` and ``-shm`` files live
    alongside ``data/fraudguard.db``.
  - To take a consistent online backup while FraudGuard is running, use
    ``backup_database(source_path, destination_path)`` (which delegates to
    ``sqlite3.Connection.backup()``) rather than copying raw files mid-write.
  - Because ``audit_events`` enforces append-only triggers (no UPDATE/DELETE)
    and foreign keys use ``ON DELETE RESTRICT``, historical audit records stay
    referentially intact unless explicitly restored from a backup snapshot.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Callable, Iterator

DEFAULT_DB_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "fraudguard.db"
CURRENT_SCHEMA_VERSION: int = 2


class DatabaseError(RuntimeError):
    """Domain-safe database error that avoids leaking SQL internals to the UI."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_data_directory(db_path: str | Path) -> Path | None:
    """Safely create the parent directory for file-backed SQLite databases."""
    raw = str(db_path)
    if raw == ":memory:" or raw.startswith("file::memory:"):
        return None
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def connect_database(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    timeout: float = 15.0,
) -> sqlite3.Connection:
    """Open a configured SQLite connection safe for Streamlit reruns."""
    try:
        ensure_data_directory(db_path)
        conn = sqlite3.connect(
            str(db_path),
            timeout=timeout,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        if str(db_path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn
    except sqlite3.Error as exc:
        raise DatabaseError("Unable to open local persistence database.") from exc


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Execute SQL statements inside an explicit atomic transaction boundary."""
    started_here = not conn.in_transaction
    try:
        if started_here:
            conn.execute("BEGIN IMMEDIATE;")
        yield conn
        if started_here and conn.in_transaction:
            conn.commit()
    except Exception as exc:
        if started_here and conn.in_transaction:
            conn.rollback()
        if isinstance(exc, (DatabaseError, ValueError)):
            raise
        if isinstance(exc, sqlite3.Error):
            raise DatabaseError("Local database operation failed safely and rolled back.") from exc
        raise


def _apply_migration_v1(conn: sqlite3.Connection) -> None:
    """Create initial normalized schema for batches, history, alerts, and audit log."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_batches (
            batch_id TEXT PRIMARY KEY,
            upload_timestamp TEXT NOT NULL,
            source_filename TEXT NOT NULL,
            row_count INTEGER NOT NULL CHECK (row_count >= 0),
            schema_compatible INTEGER NOT NULL CHECK (schema_compatible IN (0, 1)),
            model_id TEXT,
            model_version TEXT,
            model_artifact_hash TEXT,
            active_threshold REAL,
            fraud_count INTEGER NOT NULL DEFAULT 0 CHECK (fraud_count >= 0),
            critical_count INTEGER NOT NULL DEFAULT 0 CHECK (critical_count >= 0),
            high_count INTEGER NOT NULL DEFAULT 0 CHECK (high_count >= 0),
            medium_count INTEGER NOT NULL DEFAULT 0 CHECK (medium_count >= 0),
            low_count INTEGER NOT NULL DEFAULT 0 CHECK (low_count >= 0),
            dataset_fingerprint TEXT NOT NULL,
            run_key TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS transaction_history (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            transaction_id INTEGER NOT NULL CHECK (transaction_id >= 1),
            prediction TEXT NOT NULL CHECK (prediction IN ('Fraud', 'Normal')),
            fraud_probability_pct REAL NOT NULL,
            risk_score REAL NOT NULL,
            risk_tier TEXT NOT NULL CHECK (risk_tier IN ('Critical', 'High', 'Medium', 'Low')),
            risk_level TEXT NOT NULL CHECK (risk_level IN ('High', 'Medium', 'Low')),
            indicator_score REAL NOT NULL DEFAULT 0.0,
            active_indicators TEXT NOT NULL DEFAULT 'None',
            unavailable_indicators TEXT NOT NULL DEFAULT 'None',
            amount_baseline_source TEXT NOT NULL DEFAULT 'Unavailable',
            risk_factors TEXT NOT NULL DEFAULT '',
            current_alert_status TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (batch_id, transaction_id),
            FOREIGN KEY (batch_id) REFERENCES analysis_batches(batch_id) ON DELETE RESTRICT
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            alert_record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            alert_id TEXT NOT NULL,
            transaction_id INTEGER NOT NULL,
            severity TEXT NOT NULL CHECK (severity IN ('Critical', 'High', 'Watch')),
            prediction TEXT NOT NULL CHECK (prediction IN ('Fraud', 'Normal')),
            fraud_probability_pct REAL NOT NULL,
            risk_score REAL NOT NULL,
            risk_tier TEXT NOT NULL CHECK (risk_tier IN ('Critical', 'High', 'Medium', 'Low')),
            alert_reason TEXT NOT NULL,
            alert_status TEXT NOT NULL CHECK (
                alert_status IN (
                    'New',
                    'Under Review',
                    'Escalated',
                    'Resolved – Confirmed Fraud',
                    'Resolved – Legitimate'
                )
            ),
            analyst_notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (batch_id, alert_id),
            UNIQUE (batch_id, transaction_id),
            FOREIGN KEY (batch_id) REFERENCES analysis_batches(batch_id) ON DELETE RESTRICT,
            FOREIGN KEY (batch_id, transaction_id)
                REFERENCES transaction_history(batch_id, transaction_id)
                ON DELETE RESTRICT
        );
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_events (
            event_id TEXT PRIMARY KEY,
            batch_id TEXT,
            entity_type TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            previous_value TEXT,
            new_value TEXT,
            actor TEXT NOT NULL DEFAULT 'analyst',
            details TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (batch_id) REFERENCES analysis_batches(batch_id) ON DELETE RESTRICT
        );
        """
    )

    # Append-only protection on audit_events
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_update
        BEFORE UPDATE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'audit_events is append-only');
        END;
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_delete
        BEFORE DELETE ON audit_events
        BEGIN
            SELECT RAISE(ABORT, 'audit_events is append-only');
        END;
        """
    )

    # Useful query indexes
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_batches_compat_ts ON analysis_batches(schema_compatible, upload_timestamp DESC);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_batches_fingerprint ON analysis_batches(dataset_fingerprint);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tx_batch_risk ON transaction_history(batch_id, risk_score DESC);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tx_batch_pred ON transaction_history(batch_id, prediction);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_alerts_batch_status ON alerts(batch_id, alert_status);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_alerts_batch_severity ON alerts(batch_id, severity);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_events(entity_type, entity_id, created_at DESC);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_audit_batch ON audit_events(batch_id, created_at DESC);"
    )


def _apply_migration_v2(conn: sqlite3.Connection) -> None:
    """Add dataset_type pipeline identifier to analysis_batches for multi-dataset support."""
    existing_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(analysis_batches);").fetchall()
    }
    if "dataset_type" not in existing_cols:
        conn.execute(
            "ALTER TABLE analysis_batches ADD COLUMN dataset_type TEXT NOT NULL DEFAULT 'creditcard';"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_batches_dataset_type ON analysis_batches(dataset_type, schema_compatible, upload_timestamp DESC);"
    )


_MIGRATIONS: tuple[tuple[int, str, Callable[[sqlite3.Connection], None]], ...] = (
    (1, "Initial normalized schema for batches, transaction history, alerts, and append-only audit log", _apply_migration_v1),
    (2, "Add dataset_type column to analysis_batches for independent multi-dataset pipelines", _apply_migration_v2),
)


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied schema version, or 0 if uninitialized."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations';"
    ).fetchone()
    if row is None:
        return 0
    ver_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_ver FROM schema_migrations;").fetchone()
    return int(ver_row["max_ver"]) if ver_row is not None else 0


def initialize_database(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    conn: sqlite3.Connection | None = None,
    migrations: tuple[tuple[int, str, Callable[[sqlite3.Connection], None]], ...] | None = None,
) -> int:
    """Initialize SQLite schema and apply pending migrations atomically."""
    own_conn = conn is None
    active_conn = connect_database(db_path) if own_conn else conn
    assert active_conn is not None
    migration_plan = _MIGRATIONS if migrations is None else migrations

    try:
        with transaction(active_conn):
            active_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                """
            )
            current_ver = get_schema_version(active_conn)
            for version, description, fn in sorted(migration_plan, key=lambda item: item[0]):
                if version > current_ver:
                    fn(active_conn)
                    active_conn.execute(
                        """
                        INSERT INTO schema_migrations (version, description, applied_at)
                        VALUES (?, ?, ?);
                        """,
                        (int(version), str(description), _utc_now_iso()),
                    )
                    current_ver = int(version)
            return current_ver
    finally:
        if own_conn:
            active_conn.close()


def backup_database(
    source_path: str | Path = DEFAULT_DB_PATH,
    destination_path: str | Path = Path("data") / "fraudguard_backup.db",
) -> Path:
    """Create a transactionally consistent backup using SQLite's online backup API."""
    src = Path(source_path)
    if not src.exists():
        raise DatabaseError("Source database file does not exist for backup.")
    dest = Path(destination_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_conn = connect_database(src)
    dest_conn = connect_database(dest)
    try:
        src_conn.backup(dest_conn)
        return dest
    except sqlite3.Error as exc:
        raise DatabaseError("Database backup failed.") from exc
    finally:
        dest_conn.close()
        src_conn.close()
