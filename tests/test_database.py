"""Unit tests for FraudGuard SQLite database schema, migrations, transactions, and integrity."""

from pathlib import Path
import sqlite3
import tempfile
import unittest

from core.database import (
    CURRENT_SCHEMA_VERSION,
    DatabaseError,
    backup_database,
    connect_database,
    get_schema_version,
    initialize_database,
    transaction,
)


class TestDatabaseLayer(unittest.TestCase):
    def test_initialization_directory_creation_pragmas_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nested" / "data" / "fraudguard.db"
            self.assertFalse(db_path.parent.exists())

            ver = initialize_database(db_path)
            self.assertEqual(ver, CURRENT_SCHEMA_VERSION)
            self.assertTrue(db_path.exists())

            conn = connect_database(db_path)
            try:
                self.assertEqual(get_schema_version(conn), CURRENT_SCHEMA_VERSION)
                fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
                self.assertEqual(int(fk_row[0]), 1)
                jm_row = conn.execute("PRAGMA journal_mode;").fetchone()
                self.assertEqual(str(jm_row[0]).lower(), "wal")

                tables = {
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table';"
                    ).fetchall()
                }
                self.assertTrue(
                    {
                        "schema_migrations",
                        "analysis_batches",
                        "transaction_history",
                        "alerts",
                        "audit_events",
                    }.issubset(tables)
                )

                indexes = {
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'index';"
                    ).fetchall()
                }
                self.assertIn("idx_tx_batch_risk", indexes)
                self.assertIn("idx_alerts_batch_status", indexes)
                self.assertIn("idx_audit_entity", indexes)
            finally:
                conn.close()

    def test_schema_versioning_and_forward_migration_preserves_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "migrate.db"
            v_cur = initialize_database(db_path)
            self.assertEqual(v_cur, CURRENT_SCHEMA_VERSION)
            self.assertEqual(v_cur, 2)

            conn = connect_database(db_path)
            try:
                cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(analysis_batches);").fetchall()
                }
                self.assertIn("dataset_type", cols)

                with transaction(conn):
                    conn.execute(
                        """
                        INSERT INTO analysis_batches (
                            batch_id, upload_timestamp, source_filename, row_count,
                            schema_compatible, dataset_type, dataset_fingerprint, run_key, created_at, updated_at
                        )
                        VALUES ('BATCH-1', '2026-12-03T00:00:00+00:00', 'sample.csv', 5, 1, 'paysim', 'fp1', 'rk1', '2026-12-03T00:00:00+00:00', '2026-12-03T00:00:00+00:00');
                        """
                    )

                def _migrate_v3(c: sqlite3.Connection) -> None:
                    c.execute("ALTER TABLE analysis_batches ADD COLUMN retention_tag TEXT DEFAULT 'standard';")

                from core.database import _apply_migration_v1, _apply_migration_v2

                v3 = initialize_database(
                    db_path,
                    conn=conn,
                    migrations=(
                        (1, "v1", _apply_migration_v1),
                        (2, "v2", _apply_migration_v2),
                        (3, "add retention_tag", _migrate_v3),
                    ),
                )
                self.assertEqual(v3, 3)
                self.assertEqual(get_schema_version(conn), 3)
                row = conn.execute(
                    "SELECT batch_id, dataset_type, retention_tag FROM analysis_batches WHERE batch_id = 'BATCH-1';"
                ).fetchone()
                self.assertEqual(row["dataset_type"], "paysim")
                self.assertEqual(row["retention_tag"], "standard")
            finally:
                conn.close()

    def test_foreign_keys_rollback_and_append_only_audit_triggers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "integrity.db"
            initialize_database(db_path)

            conn = connect_database(db_path)
            try:
                # Foreign key violation rejected cleanly
                with self.assertRaises(DatabaseError):
                    with transaction(conn):
                        conn.execute(
                            """
                            INSERT INTO transaction_history (
                                batch_id, transaction_id, prediction, fraud_probability_pct,
                                risk_score, risk_tier, risk_level, created_at, updated_at
                            )
                            VALUES ('MISSING-BATCH', 1, 'Normal', 1.0, 1.0, 'Low', 'Low', '2026-12-03T00:00:00Z', '2026-12-03T00:00:00Z');
                            """
                        )

                # Explicit transaction rollback leaves zero partial inserts
                with self.assertRaises(RuntimeError):
                    with transaction(conn):
                        conn.execute(
                            """
                            INSERT INTO analysis_batches (
                                batch_id, upload_timestamp, source_filename, row_count,
                                schema_compatible, dataset_fingerprint, run_key, created_at, updated_at
                            )
                            VALUES ('BATCH-ROLLBACK', '2026-12-03T00:00:00Z', 'rb.csv', 1, 1, 'fp_rb', 'rk_rb', '2026-12-03T00:00:00Z', '2026-12-03T00:00:00Z');
                            """
                        )
                        raise RuntimeError("Simulated mid-transaction failure")

                cnt = conn.execute(
                    "SELECT COUNT(*) FROM analysis_batches WHERE batch_id = 'BATCH-ROLLBACK';"
                ).fetchone()[0]
                self.assertEqual(cnt, 0)

                # Append-only triggers block UPDATE and DELETE on audit_events
                with transaction(conn):
                    conn.execute(
                        """
                        INSERT INTO audit_events (
                            event_id, batch_id, entity_type, entity_id, event_type, created_at
                        )
                        VALUES ('EVT-1', NULL, 'system', 'sys', 'TEST_EVENT', '2026-12-03T00:00:00Z');
                        """
                    )
                with self.assertRaises(DatabaseError):
                    with transaction(conn):
                        conn.execute("UPDATE audit_events SET event_type = 'TAMPERED' WHERE event_id = 'EVT-1';")
                with self.assertRaises(DatabaseError):
                    with transaction(conn):
                        conn.execute("DELETE FROM audit_events WHERE event_id = 'EVT-1';")
            finally:
                conn.close()

            backup_path = backup_database(db_path, Path(tmpdir) / "backup" / "fraudguard_bak.db")
            self.assertTrue(backup_path.exists())
            bak_conn = connect_database(backup_path)
            try:
                evt_cnt = bak_conn.execute("SELECT COUNT(*) FROM audit_events;").fetchone()[0]
                self.assertEqual(evt_cnt, 1)
            finally:
                bak_conn.close()


if __name__ == "__main__":
    unittest.main()
