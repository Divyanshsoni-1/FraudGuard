"""Dedicated privacy, fail-closed persistence, and multi-user isolation tests (Phase 8)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from core.monitoring import sync_alerts_with_results
from core.pdf_report import build_report_preview_summary, generate_pdf_report
from core.privacy_mode import (
    CLOUD_DEFAULT_MAX_CSV_BYTES,
    CLOUD_DEFAULT_MAX_CSV_ROWS,
    LOCAL_DEFAULT_MAX_CSV_BYTES,
    LOCAL_DEFAULT_MAX_CSV_ROWS,
    MODE_AUTHENTICATED,
    MODE_EPHEMERAL,
    MODE_LOCAL,
    build_user_db_path,
    resolve_deployment_mode,
    resolve_persistence_context,
    resolve_runtime_setting,
    resolve_upload_limits,
    resolve_verified_user_identity,
)
from core.repository import FraudGuardRepository
import ui.runtime as ui_runtime
import ui.state as ui_state


class _FakeOidcUser:
    def __init__(self, *, is_logged_in: bool, sub: str = "", email: str = "") -> None:
        self.is_logged_in = is_logged_in
        self.sub = sub
        self.email = email


class _SessionDict(dict):
    """Minimal dictionary mimicking st.session_state for headless isolation tests."""


def _sample_results(fraud_count: int = 1, total_rows: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(1, total_rows + 1):
        is_fraud = i <= fraud_count
        rows.append(
            {
                "Transaction ID": i,
                "Prediction": "Fraud" if is_fraud else "Normal",
                "Fraud Probability (%)": 92.5 if is_fraud else 4.2,
                "Risk Level": "High" if is_fraud else "Low",
                "Risk Score (0-100)": 87.0 if is_fraud else 10.0,
                "Risk Category": "Critical" if is_fraud else "Low",
                "Indicator Score": 80.0 if is_fraud else 5.0,
                "Active Indicators": "High Probability" if is_fraud else "None",
                "Unavailable Indicators": "None",
                "Amount Baseline Source": "Manifest",
                "Risk Factors": "High score" if is_fraud else "Baseline",
                "Alert Status": "New" if is_fraud else "None",
            }
        )
    return pd.DataFrame(rows)


class TestPhase8PrivacyIsolation(unittest.TestCase):
    def test_default_mode_is_ephemeral_and_fail_closed_without_verified_auth(self) -> None:
        self.assertEqual(resolve_deployment_mode({}), MODE_EPHEMERAL)
        self.assertEqual(resolve_deployment_mode({"FRAUDGUARD_DEPLOYMENT_MODE": "unknown"}), MODE_EPHEMERAL)
        self.assertEqual(resolve_deployment_mode({"FRAUDGUARD_DEPLOYMENT_MODE": "local"}), MODE_LOCAL)
        self.assertEqual(resolve_deployment_mode({"FRAUDGUARD_DEPLOYMENT_MODE": "authenticated"}), MODE_AUTHENTICATED)

        # Authenticated mode WITHOUT logged-in user or trusted proxy secret MUST fail closed to ephemeral
        fail_ctx = resolve_persistence_context(
            st_user=_FakeOidcUser(is_logged_in=False),
            request_headers={"X-Forwarded-User": "attacker@evil.com"},
            environ={"FRAUDGUARD_DEPLOYMENT_MODE": "authenticated"},
        )
        self.assertEqual(fail_ctx["effective_mode"], MODE_EPHEMERAL)
        self.assertFalse(fail_ctx["persistence_enabled"])
        self.assertIsNone(fail_ctx["db_path"])
        self.assertEqual(fail_ctx["fallback_reason"], "unauthenticated_fail_closed")

        # Short or missing shared secret also fails closed even if proxy auth is enabled
        forged_ctx = resolve_persistence_context(
            request_headers={
                "X-Forwarded-User": "alice@corp.local",
                "X-FraudGuard-Proxy-Secret": "wrong-secret-value",
            },
            environ={
                "FRAUDGUARD_DEPLOYMENT_MODE": "authenticated",
                "FRAUDGUARD_TRUST_PROXY_AUTH": "true",
                "FRAUDGUARD_PROXY_SHARED_SECRET": "super-strong-proxy-secret-32chars",
            },
        )
        self.assertEqual(forged_ctx["effective_mode"], MODE_EPHEMERAL)
        self.assertFalse(forged_ctx["persistence_enabled"])

    def test_path_traversal_rejected_on_user_namespace(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for bad_ns in ("../../etc/passwd", "alice", "", "0123", "../abc0123456789abcdef"):
                with self.assertRaises(ValueError):
                    build_user_db_path(bad_ns, users_dir=tmpdir)

    def test_new_session_privacy_never_inherits_shared_db_in_ephemeral_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shared_db = Path(tmpdir) / "shared_prod.db"
            # Pre-populate shared DB as if created previously in local mode
            seeded_repo = FraudGuardRepository(shared_db)
            seeded_res = _sample_results(fraud_count=2, total_rows=4)
            seeded_alerts = sync_alerts_with_results(seeded_res)
            seeded_repo.save_analysis_batch(
                results_df=seeded_res,
                alerts_df=seeded_alerts,
                source_filename="sensitive_local_pilot.csv",
                dataset_fingerprint="fp_sensitive_1",
                active_threshold=0.30,
                model_id="internal_cc",
                model_version="1.0.0",
                model_artifact_hash="hash_1",
                dataset_type="creditcard",
            )
            self.assertEqual(len(seeded_repo.list_batches()), 1)

            # Default deployment mode (ephemeral): new visitor MUST NOT get repository or restore shared batch
            visitor_state = _SessionDict(ui_state.build_session_defaults())
            env_patch = {
                "FRAUDGUARD_DEPLOYMENT_MODE": "ephemeral",
                "FRAUDGUARD_DB_PATH": str(shared_db),
            }
            with patch.dict(os.environ, env_patch, clear=False), patch.object(ui_runtime, "st") as mock_rt_st, patch.object(ui_state, "st") as mock_state_st:
                mock_rt_st.session_state = visitor_state
                mock_state_st.session_state = visitor_state

                p_status = ui_runtime.get_persistence_status()
                self.assertFalse(p_status["persistence_enabled"])
                self.assertEqual(p_status["effective_mode"], MODE_EPHEMERAL)
                self.assertIsNone(ui_runtime.get_repository())

                ui_runtime.restore_persisted_history_if_needed()
                self.assertIsNone(visitor_state["results"])
                self.assertIsNone(visitor_state["alerts_df"])
                self.assertIsNone(visitor_state["analyzed_filename"])
                self.assertEqual(ui_state.get_active_dataset_context()["mode"], "empty")

            # Existing shared_prod.db records MUST remain untouched
            self.assertEqual(len(seeded_repo.list_batches()), 1)

    def test_two_authenticated_users_isolated_across_batches_history_alerts_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            users_dir = Path(tmpdir) / "users"
            shared_db = Path(tmpdir) / "shared_never_used.db"

            alice_user = _FakeOidcUser(is_logged_in=True, sub="sub-alice-001", email="alice@org.test")
            bob_user = _FakeOidcUser(is_logged_in=True, sub="sub-bob-002", email="bob@org.test")

            base_env = {
                "FRAUDGUARD_DEPLOYMENT_MODE": "authenticated",
                "FRAUDGUARD_USERS_DB_DIR": str(users_dir),
                "FRAUDGUARD_DB_PATH": str(shared_db),
            }

            alice_state = _SessionDict(ui_state.build_session_defaults())
            bob_state = _SessionDict(ui_state.build_session_defaults())

            # ---- Visitor A (Alice) creates & triages a batch ----
            with patch.dict(os.environ, base_env, clear=False), patch.object(ui_runtime, "st") as mock_rt_st, patch.object(ui_state, "st") as mock_state_st:
                mock_rt_st.session_state = alice_state
                mock_state_st.session_state = alice_state
                mock_rt_st.user = alice_user

                alice_p = ui_runtime.get_persistence_status()
                self.assertTrue(alice_p["persistence_enabled"])
                self.assertEqual(alice_p["auth_source"], "oidc")
                self.assertFalse(alice_p["shared_db"])

                alice_repo = ui_runtime.get_repository()
                self.assertIsNotNone(alice_repo)
                alice_res = _sample_results(fraud_count=2, total_rows=5)
                alice_alerts = sync_alerts_with_results(alice_res)
                saved_alice = alice_repo.save_analysis_batch(
                    results_df=alice_res,
                    alerts_df=alice_alerts,
                    source_filename="alice_q4_ledger.csv",
                    dataset_fingerprint="fp_alice",
                    active_threshold=0.30,
                    model_id="internal_cc",
                    model_version="1.0.0",
                    model_artifact_hash="hash_cc",
                    dataset_type="creditcard",
                )
                first_alert_id = str(alice_alerts.iloc[0]["Alert ID"])
                alice_repo.transition_alert_status(
                    batch_id=saved_alice["batch_id"],
                    alert_id=first_alert_id,
                    action="escalate",
                )
                ui_runtime.restore_persisted_history_if_needed()
                self.assertEqual(alice_state["analyzed_filename"], "alice_q4_ledger.csv")
                self.assertEqual(len(alice_state["alerts_df"]), 2)

            # ---- Visitor B (Bob) signs in — MUST see zero of Alice's data anywhere ----
            with patch.dict(os.environ, base_env, clear=False), patch.object(ui_runtime, "st") as mock_rt_st, patch.object(ui_state, "st") as mock_state_st:
                mock_rt_st.session_state = bob_state
                mock_state_st.session_state = bob_state
                mock_rt_st.user = bob_user

                bob_p = ui_runtime.get_persistence_status()
                self.assertTrue(bob_p["persistence_enabled"])
                self.assertNotEqual(bob_p["user_namespace"], alice_p["user_namespace"])
                self.assertNotEqual(Path(bob_p["db_path"]), Path(alice_p["db_path"]))

                ui_runtime.restore_persisted_history_if_needed()
                # Bob inherits NOTHING from Alice
                self.assertIsNone(bob_state["results"])
                self.assertIsNone(bob_state["alerts_df"])
                self.assertIsNone(bob_state["analyzed_filename"])
                self.assertEqual(ui_state.get_active_dataset_context()["mode"], "empty")

                bob_repo = ui_runtime.get_repository()
                self.assertEqual(bob_repo.list_batches(compatible_only=False), [])
                self.assertIsNone(bob_repo.load_batch(saved_alice["batch_id"]))
                self.assertEqual(bob_repo.list_audit_events(batch_id=saved_alice["batch_id"]), [])

                # Bob runs his own batch & generates his own report cleanly
                bob_res = _sample_results(fraud_count=1, total_rows=2)
                bob_alerts = sync_alerts_with_results(bob_res)
                saved_bob = bob_repo.save_analysis_batch(
                    results_df=bob_res,
                    alerts_df=bob_alerts,
                    source_filename="bob_jan_tx.csv",
                    dataset_fingerprint="fp_bob",
                    active_threshold=0.50,
                    model_id="internal_ps",
                    model_version="1.0.0",
                    model_artifact_hash="hash_ps",
                    dataset_type="paysim",
                )
                bob_preview = build_report_preview_summary(
                    results_df=bob_res,
                    alerts_df=bob_alerts,
                    dataset_filename="bob_jan_tx.csv",
                )
                bob_pdf = generate_pdf_report(
                    results_df=bob_res,
                    alerts_df=bob_alerts,
                    dataset_filename="bob_jan_tx.csv",
                )
                self.assertEqual(bob_preview["total_transactions"], 2)
                self.assertEqual(bob_preview["dataset_filename"], "bob_jan_tx.csv")
                self.assertTrue(bob_pdf.startswith(b"%PDF-1."))
                self.assertEqual(len(bob_repo.list_batches()), 1)

            # Confirm Alice's isolated DB still holds ONLY Alice's batch and alerts
            alice_repo_check = FraudGuardRepository(alice_p["db_path"])
            alice_batches = alice_repo_check.list_batches()
            self.assertEqual(len(alice_batches), 1)
            self.assertEqual(alice_batches[0]["source_filename"], "alice_q4_ledger.csv")
            self.assertIsNone(alice_repo_check.load_batch(saved_bob["batch_id"]))
            self.assertFalse(shared_db.exists())

    def test_verified_reverse_proxy_and_local_single_user_modes(self) -> None:
        # Verified reverse proxy identity requires trusted flag + shared secret match
        ident = resolve_verified_user_identity(
            request_headers={
                "X-Forwarded-User": "Analyst.One@bank.internal",
                "X-FraudGuard-Proxy-Secret": "0123456789abcdef_secret",
            },
            environ={
                "FRAUDGUARD_DEPLOYMENT_MODE": "authenticated",
                "FRAUDGUARD_TRUST_PROXY_AUTH": "true",
                "FRAUDGUARD_PROXY_SHARED_SECRET": "0123456789abcdef_secret",
            },
        )
        self.assertTrue(ident["authenticated"])
        self.assertEqual(ident["auth_source"], "verified_proxy")

        # Local single-user mode preserves persistent startup restoration across restarts
        with tempfile.TemporaryDirectory() as tmpdir:
            local_db = Path(tmpdir) / "local_pilot.db"
            res_df = _sample_results(fraud_count=1, total_rows=3)
            alerts_df = sync_alerts_with_results(res_df)
            repo = FraudGuardRepository(local_db)
            repo.save_analysis_batch(
                results_df=res_df,
                alerts_df=alerts_df,
                source_filename="local_batch.csv",
                dataset_fingerprint="fp_local_1",
                active_threshold=0.30,
                model_id="internal_cc",
                model_version="1.0.0",
                model_artifact_hash="hash_cc",
                dataset_type="creditcard",
            )

            restored_state = _SessionDict(ui_state.build_session_defaults())
            env_local = {
                "FRAUDGUARD_DEPLOYMENT_MODE": "local",
                "FRAUDGUARD_DB_PATH": str(local_db),
            }
            with patch.dict(os.environ, env_local, clear=False), patch.object(ui_runtime, "st") as mock_rt_st, patch.object(ui_state, "st") as mock_state_st:
                mock_rt_st.session_state = restored_state
                mock_state_st.session_state = restored_state

                p_status = ui_runtime.get_persistence_status()
                self.assertEqual(p_status["effective_mode"], MODE_LOCAL)
                self.assertTrue(p_status["persistence_enabled"])

                ui_runtime.restore_persisted_history_if_needed()
                self.assertIsNotNone(restored_state["results"])
                self.assertEqual(restored_state["analyzed_filename"], "local_batch.csv")

    def test_streamlit_secrets_fallback_and_broken_secrets_safety(self) -> None:
        # Both top-level and nested [fraudguard] st.secrets keys resolve when os.environ omits them
        top_secrets = {"FRAUDGUARD_DEPLOYMENT_MODE": "ephemeral", "FRAUDGUARD_MAX_UPLOAD_MB": "15"}
        self.assertEqual(
            resolve_runtime_setting("FRAUDGUARD_MAX_UPLOAD_MB", environ={}, secrets=top_secrets),
            "15",
        )
        nested_secrets = {"fraudguard": {"FRAUDGUARD_MAX_CSV_ROWS": "40000"}}
        self.assertEqual(
            resolve_runtime_setting("FRAUDGUARD_MAX_CSV_ROWS", environ={}, secrets=nested_secrets),
            "40000",
        )
        # os.environ overrides st.secrets
        self.assertEqual(
            resolve_runtime_setting(
                "FRAUDGUARD_MAX_UPLOAD_MB",
                environ={"FRAUDGUARD_MAX_UPLOAD_MB": "50"},
                secrets=top_secrets,
            ),
            "50",
        )

        # Broken/unreadable st.secrets proxy must fail safely without crashing startup
        class _BrokenSecrets:
            def __contains__(self, _key):
                raise PermissionError("secrets.toml missing")

            def __getitem__(self, _key):
                raise FileNotFoundError("secrets.toml missing")

        self.assertEqual(resolve_deployment_mode(environ={}, secrets=_BrokenSecrets()), MODE_EPHEMERAL)

    def test_cloud_vs_local_upload_limits_and_safe_overrides(self) -> None:
        # Cloud / default ephemeral mode enforces conservative 25 MB / 100k rows caps
        cloud_limits = resolve_upload_limits(environ={})
        self.assertTrue(cloud_limits["cloud_constrained"])
        self.assertEqual(cloud_limits["max_bytes"], CLOUD_DEFAULT_MAX_CSV_BYTES)
        self.assertEqual(cloud_limits["max_rows"], CLOUD_DEFAULT_MAX_CSV_ROWS)

        # Explicit local mode preserves full 200 MB / 500k rows caps
        local_limits = resolve_upload_limits(environ={"FRAUDGUARD_DEPLOYMENT_MODE": "local"})
        self.assertFalse(local_limits["cloud_constrained"])
        self.assertEqual(local_limits["max_bytes"], LOCAL_DEFAULT_MAX_CSV_BYTES)
        self.assertEqual(local_limits["max_rows"], LOCAL_DEFAULT_MAX_CSV_ROWS)

        # Secrets / env overrides apply safely, and invalid overrides fall back cleanly with warnings
        custom_limits = resolve_upload_limits(
            environ={},
            secrets={"fraudguard": {"FRAUDGUARD_MAX_UPLOAD_MB": "40", "FRAUDGUARD_MAX_CSV_ROWS": "75000"}},
        )
        self.assertEqual(custom_limits["max_bytes"], 40 * 1024 * 1024)
        self.assertEqual(custom_limits["max_rows"], 75_000)
        self.assertEqual(custom_limits["warnings"], [])

        bad_limits = resolve_upload_limits(
            environ={"FRAUDGUARD_MAX_UPLOAD_MB": "abc", "FRAUDGUARD_MAX_CSV_ROWS": "9999999"},
        )
        self.assertEqual(bad_limits["max_bytes"], CLOUD_DEFAULT_MAX_CSV_BYTES)
        self.assertEqual(bad_limits["max_rows"], CLOUD_DEFAULT_MAX_CSV_ROWS)
        self.assertEqual(len(bad_limits["warnings"]), 2)


if __name__ == "__main__":
    unittest.main()
