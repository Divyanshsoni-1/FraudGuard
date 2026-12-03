"""Deployment privacy architecture, identity validation, and persistence scoping for FraudGuard.

Enforces three explicit server-side persistence modes without modifying production
database schemas or trusting untrusted client inputs:

1. ``ephemeral`` (default when unset or unrecognized — fail-closed safe for public demos):
   Disables shared SQLite persistence, cross-session history restoration, and database
   backup downloads. Every visitor stays strictly isolated inside ephemeral Streamlit
   session memory.

2. ``authenticated`` (multi-user hosting with verified server-side identity):
   Activates isolated per-user SQLite storage (``data/users/<sha256_namespace>.db``)
   ONLY when either Streamlit OIDC login (``st.user.is_logged_in``) or a verified
   reverse-proxy shared secret + identity header is confirmed. Untrusted query params
   and unverified headers are ignored, and unauthenticated requests fail closed to
   ``ephemeral`` mode.

3. ``local`` (explicit local single-user pilot mode):
   Preserves legacy single-user SQLite persistence in ``data/fraudguard.db`` (or
   ``FRAUDGUARD_DB_PATH``) for trusted single-analyst local workstations.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import re
from typing import Any, Mapping

from core.database import DEFAULT_DB_PATH

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_USERS_DB_DIR: Path = BASE_DIR / "data" / "users"

DEPLOYMENT_MODE_ENV = "FRAUDGUARD_DEPLOYMENT_MODE"
DB_PATH_ENV = "FRAUDGUARD_DB_PATH"
USERS_DB_DIR_ENV = "FRAUDGUARD_USERS_DB_DIR"
TRUST_PROXY_AUTH_ENV = "FRAUDGUARD_TRUST_PROXY_AUTH"
PROXY_SHARED_SECRET_ENV = "FRAUDGUARD_PROXY_SHARED_SECRET"
PROXY_SECRET_HEADER_ENV = "FRAUDGUARD_PROXY_SECRET_HEADER"
PROXY_USER_HEADER_ENV = "FRAUDGUARD_PROXY_USER_HEADER"
MAX_UPLOAD_MB_ENV = "FRAUDGUARD_MAX_UPLOAD_MB"
MAX_CSV_ROWS_ENV = "FRAUDGUARD_MAX_CSV_ROWS"
CLOUD_CONSTRAINED_ENV = "FRAUDGUARD_CLOUD_CONSTRAINED"

MODE_EPHEMERAL = "ephemeral"
MODE_AUTHENTICATED = "authenticated"
MODE_LOCAL = "local"

LOCAL_DEFAULT_MAX_CSV_BYTES: int = 200 * 1024 * 1024
LOCAL_DEFAULT_MAX_CSV_ROWS: int = 500_000
CLOUD_DEFAULT_MAX_CSV_BYTES: int = 25 * 1024 * 1024
CLOUD_DEFAULT_MAX_CSV_ROWS: int = 100_000

MIN_PROXY_SECRET_LEN = 16
_NAMESPACE_RE = re.compile(r"^[0-9a-f]{16,64}$")
_TRUE_VALUES = {"1", "true", "yes", "on"}


def resolve_runtime_setting(
    key: str,
    *,
    environ: Mapping[str, str] | None = None,
    secrets: Any = None,
    default: str = "",
) -> str:
    """Read configuration from os.environ first, falling back safely to Streamlit st.secrets."""
    env = os.environ if environ is None else environ
    env_val = env.get(key)
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()

    if secrets is not None:
        try:
            if key in secrets:
                val = secrets[key]
                if val is not None and str(val).strip() != "":
                    return str(val).strip()
        except Exception:
            pass
        try:
            if "fraudguard" in secrets:
                nested = secrets["fraudguard"]
                if isinstance(nested, Mapping) and key in nested:
                    val = nested[key]
                    if val is not None and str(val).strip() != "":
                        return str(val).strip()
        except Exception:
            pass

    return str(default)


def resolve_deployment_mode(
    environ: Mapping[str, str] | None = None,
    *,
    secrets: Any = None,
) -> str:
    """Resolve configured deployment mode, defaulting fail-closed to ``ephemeral``."""
    raw = resolve_runtime_setting(
        DEPLOYMENT_MODE_ENV,
        environ=environ,
        secrets=secrets,
        default="",
    ).lower()
    if raw in ("local", "local_single_user", "single_user"):
        return MODE_LOCAL
    if raw in ("authenticated", "multi_user", "auth"):
        return MODE_AUTHENTICATED
    return MODE_EPHEMERAL


def resolve_upload_limits(
    *,
    environ: Mapping[str, str] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Return environment-aware CSV size/row caps (conservative 25 MB / 100k rows in cloud)."""
    mode = resolve_deployment_mode(environ=environ, secrets=secrets)
    cloud_flag = resolve_runtime_setting(
        CLOUD_CONSTRAINED_ENV,
        environ=environ,
        secrets=secrets,
        default="",
    ).lower()
    env_map = os.environ if environ is None else environ
    sharing_active = bool(str(env_map.get("STREAMLIT_SHARING_MODE", "")).strip())
    is_cloud_constrained = (mode != MODE_LOCAL) or (cloud_flag in _TRUE_VALUES) or sharing_active

    default_bytes = CLOUD_DEFAULT_MAX_CSV_BYTES if is_cloud_constrained else LOCAL_DEFAULT_MAX_CSV_BYTES
    default_rows = CLOUD_DEFAULT_MAX_CSV_ROWS if is_cloud_constrained else LOCAL_DEFAULT_MAX_CSV_ROWS
    profile_name = "cloud_constrained" if is_cloud_constrained else "local_workstation"

    max_bytes = default_bytes
    max_rows = default_rows
    warnings: list[str] = []

    raw_mb = resolve_runtime_setting(MAX_UPLOAD_MB_ENV, environ=environ, secrets=secrets, default="")
    if raw_mb:
        try:
            mb_val = int(raw_mb)
            if 1 <= mb_val <= 200:
                max_bytes = mb_val * 1024 * 1024
            else:
                warnings.append(f"Ignored out-of-range {MAX_UPLOAD_MB_ENV}={raw_mb!r}; using default.")
        except ValueError:
            warnings.append(f"Ignored non-integer {MAX_UPLOAD_MB_ENV}={raw_mb!r}; using default.")

    raw_rows = resolve_runtime_setting(MAX_CSV_ROWS_ENV, environ=environ, secrets=secrets, default="")
    if raw_rows:
        try:
            row_val = int(raw_rows)
            if 1 <= row_val <= LOCAL_DEFAULT_MAX_CSV_ROWS:
                max_rows = row_val
            else:
                warnings.append(f"Ignored out-of-range {MAX_CSV_ROWS_ENV}={raw_rows!r}; using default.")
        except ValueError:
            warnings.append(f"Ignored non-integer {MAX_CSV_ROWS_ENV}={raw_rows!r}; using default.")

    return {
        "profile": profile_name,
        "cloud_constrained": is_cloud_constrained,
        "max_bytes": int(max_bytes),
        "max_mb": round(max_bytes / (1024 * 1024), 1),
        "max_rows": int(max_rows),
        "warnings": warnings,
    }


def _header_lookup_ci(headers: Mapping[str, Any] | None, target_name: str) -> str:
    """Read an HTTP header value case-insensitively without assuming dict subclassing."""
    if not headers:
        return ""
    target_lower = target_name.strip().lower()
    for key, val in dict(headers).items():
        if str(key).strip().lower() == target_lower:
            return str(val or "").strip()
    return ""


def compute_user_namespace(auth_source: str, user_identifier: str) -> str:
    """Return deterministic, traversal-free hex namespace for a verified user."""
    normalized_source = str(auth_source or "").strip().lower()
    normalized_user = str(user_identifier or "").strip().lower()
    if not normalized_source or not normalized_user:
        raise ValueError("Verified auth_source and user_identifier are required.")
    payload = f"{normalized_source}:{normalized_user}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def build_user_db_path(
    user_namespace: str,
    *,
    users_dir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    secrets: Any = None,
) -> Path:
    """Resolve a per-user SQLite database path strictly confined to the users DB directory."""
    if not _NAMESPACE_RE.match(str(user_namespace or "")):
        raise ValueError("Invalid user namespace format.")
    env_dir = resolve_runtime_setting(USERS_DB_DIR_ENV, environ=environ, secrets=secrets, default="")
    base_dir = Path(users_dir) if users_dir is not None else (Path(env_dir) if env_dir else DEFAULT_USERS_DB_DIR)
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / f"fg_user_{user_namespace}.db").resolve()
    if candidate.parent != resolved_base:
        raise ValueError("Resolved database path escapes authorized user storage directory.")
    return candidate


def resolve_verified_user_identity(
    *,
    st_user: Any = None,
    request_headers: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Verify server-side user identity via OIDC (`st.user`) or shared-secret proxy headers.

    Never accepts URL query parameters or unverified client headers.
    """
    # 1. Native Streamlit OIDC authentication (when enabled on the hosting server)
    if st_user is not None:
        is_logged_in = False
        raw_sub = ""
        try:
            is_logged_in = bool(getattr(st_user, "is_logged_in", False))
            if is_logged_in:
                if hasattr(st_user, "get"):
                    raw_sub = str(st_user.get("sub") or st_user.get("email") or "").strip()
                else:
                    raw_sub = str(
                        getattr(st_user, "sub", None) or getattr(st_user, "email", None) or ""
                    ).strip()
        except Exception:
            is_logged_in = False
            raw_sub = ""

        if is_logged_in and raw_sub:
            return {
                "authenticated": True,
                "auth_source": "oidc",
                "user_id": raw_sub,
                "user_namespace": compute_user_namespace("oidc", raw_sub),
            }

    # 2. Trusted Reverse-Proxy Authentication ONLY when explicitly enabled + shared-secret verified
    trust_proxy = resolve_runtime_setting(
        TRUST_PROXY_AUTH_ENV, environ=environ, secrets=secrets, default=""
    ).lower() in _TRUE_VALUES
    expected_secret = resolve_runtime_setting(
        PROXY_SHARED_SECRET_ENV, environ=environ, secrets=secrets, default=""
    )
    if trust_proxy and len(expected_secret) >= MIN_PROXY_SECRET_LEN and request_headers is not None:
        secret_header = (
            resolve_runtime_setting(PROXY_SECRET_HEADER_ENV, environ=environ, secrets=secrets, default="")
            or "X-FraudGuard-Proxy-Secret"
        )
        user_header = (
            resolve_runtime_setting(PROXY_USER_HEADER_ENV, environ=environ, secrets=secrets, default="")
            or "X-Forwarded-User"
        )
        provided_secret = _header_lookup_ci(request_headers, secret_header)
        provided_user = _header_lookup_ci(request_headers, user_header)
        if (
            provided_secret
            and provided_user
            and hmac.compare_digest(provided_secret, expected_secret)
        ):
            return {
                "authenticated": True,
                "auth_source": "verified_proxy",
                "user_id": provided_user,
                "user_namespace": compute_user_namespace("verified_proxy", provided_user),
            }

    return {
        "authenticated": False,
        "auth_source": None,
        "user_id": None,
        "user_namespace": None,
    }


def resolve_persistence_context(
    *,
    st_user: Any = None,
    request_headers: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Compute effective persistence policy, isolation scope, and DB path cleanly."""
    configured_mode = resolve_deployment_mode(environ=environ, secrets=secrets)

    if configured_mode == MODE_LOCAL:
        raw_db_path = resolve_runtime_setting(DB_PATH_ENV, environ=environ, secrets=secrets, default="")
        db_path: Path | str = raw_db_path if raw_db_path else DEFAULT_DB_PATH
        return {
            "configured_mode": configured_mode,
            "effective_mode": MODE_LOCAL,
            "persistence_enabled": True,
            "shared_db": True,
            "authenticated": False,
            "auth_source": "local_workstation",
            "user_namespace": None,
            "db_path": db_path,
            "fallback_reason": None,
            "public_mode_label": "Local Single-User Storage",
            "public_mode_description": (
                "Batch summaries, alert workflows, and append-only audit events persist locally across restarts "
                "for trusted single-analyst use. Do not enable local mode on shared multi-user hosting."
            ),
        }

    if configured_mode == MODE_AUTHENTICATED:
        ident = resolve_verified_user_identity(
            st_user=st_user,
            request_headers=request_headers,
            environ=environ,
            secrets=secrets,
        )
        if ident["authenticated"] and ident["user_namespace"]:
            user_db = build_user_db_path(ident["user_namespace"], environ=environ, secrets=secrets)
            return {
                "configured_mode": configured_mode,
                "effective_mode": MODE_AUTHENTICATED,
                "persistence_enabled": True,
                "shared_db": False,
                "authenticated": True,
                "auth_source": ident["auth_source"],
                "user_namespace": ident["user_namespace"],
                "db_path": user_db,
                "fallback_reason": None,
                "public_mode_label": "Authenticated User-Scoped Storage",
                "public_mode_description": (
                    "Persistent history, alerts, and database snapshots are isolated strictly inside your "
                    "verified account storage namespace."
                ),
            }

        # Fail closed cleanly when configured for authenticated mode without verified identity
        return {
            "configured_mode": configured_mode,
            "effective_mode": MODE_EPHEMERAL,
            "persistence_enabled": False,
            "shared_db": False,
            "authenticated": False,
            "auth_source": None,
            "user_namespace": None,
            "db_path": None,
            "fallback_reason": "unauthenticated_fail_closed",
            "public_mode_label": "Restricted Ephemeral Mode (Unauthenticated Fail-Closed)",
            "public_mode_description": (
                "No verified user identity was detected; persistent storage, history restoration, and backup downloads "
                "are disabled to prevent cross-user data exposure."
            ),
        }

    # Default fail-closed public deployment posture: Restricted Ephemeral Mode
    return {
        "configured_mode": configured_mode,
        "effective_mode": MODE_EPHEMERAL,
        "persistence_enabled": False,
        "shared_db": False,
        "authenticated": False,
        "auth_source": None,
        "user_namespace": None,
        "db_path": None,
        "fallback_reason": None,
        "public_mode_label": "Restricted Ephemeral Mode",
        "public_mode_description": (
            "Shared SQLite persistence, cross-session history restoration, and database backup downloads are disabled "
            "to keep each visitor's uploads, alerts, and reports strictly isolated in session memory."
        ),
    }
