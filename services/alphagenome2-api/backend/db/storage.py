"""SQLite persistence layer for AlphaGenome 2 Drug Target Studio.

Manages local storage under ``backend/data/alphagenome2.db`` for external API
caches, high-throughput VCF batch screening jobs, custom few-shot scRNA-seq
conditioning profiles, user accounts, team workspaces, shareable snapshots,
token revocations, and API usage telemetry.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import threading
import time
from typing import Any, Iterator
import uuid

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "alphagenome2.db"
CURRENT_SCHEMA_VERSION = 2
_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[str] = set()

_USAGE_BUFFER_LOCK = threading.Lock()
_USAGE_BUFFER: dict[str, list[tuple[str, str, str, str, int, float, str]]] = {}
_USAGE_LAST_FLUSH: dict[str, float] = {}
_USAGE_FLUSH_BATCH_SIZE = 20
_USAGE_FLUSH_INTERVAL_SEC = 5.0


def get_db_path() -> Path:
    """Return the active SQLite database file path."""
    override = os.environ.get("ALPHAGENOME2_DB_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_DB_PATH


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row[1] == column for row in rows)


def _configure_connection(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA temp_store = MEMORY;")


def init_db(db_path: Path | None = None) -> Path:
    """Ensure the database directory, tables, safe migrations, and indexes exist."""
    target_path = (db_path or get_db_path()).resolve()
    key = str(target_path)

    with _INIT_LOCK:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if key in _INITIALIZED_PATHS and target_path.exists():
            return target_path

        conn = sqlite3.connect(str(target_path), timeout=15.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            _configure_connection(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    gene_symbol TEXT,
                    payload_json TEXT NOT NULL,
                    is_live INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_api_cache_gene
                    ON api_cache (gene_symbol);
                CREATE INDEX IF NOT EXISTS idx_api_cache_expires
                    ON api_cache (expires_at);

                CREATE TABLE IF NOT EXISTS batch_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    target_cell_state TEXT NOT NULL,
                    disease_context TEXT NOT NULL,
                    vcf_text TEXT NOT NULL,
                    total_variants INTEGER NOT NULL,
                    completed_variants INTEGER NOT NULL,
                    results_json TEXT NOT NULL,
                    owner_user_id TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_batch_jobs_created
                    ON batch_jobs (created_at DESC);

                CREATE TABLE IF NOT EXISTS custom_scrna_profiles (
                    profile_id TEXT PRIMARY KEY,
                    profile_name TEXT NOT NULL,
                    tissue TEXT NOT NULL,
                    gene_symbol TEXT,
                    marker_expression_json TEXT NOT NULL,
                    matched_states_json TEXT NOT NULL,
                    predicted_effect_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_custom_scrna_created
                    ON custom_scrna_profiles (created_at DESC);

                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'researcher',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_users_email
                    ON users (email);

                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    is_team_shared INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_workspaces_owner
                    ON workspaces (owner_user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS workspace_members (
                    workspace_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'editor',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, user_id),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_workspace_members_user
                    ON workspace_members (user_id);

                CREATE TABLE IF NOT EXISTS workspace_items (
                    item_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    gene_symbol TEXT NOT NULL,
                    variant_id TEXT NOT NULL,
                    cell_state_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    snapshot_json TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_workspace_items_ws
                    ON workspace_items (workspace_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS shared_analyses (
                    share_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    gene_symbol TEXT NOT NULL,
                    variant_id TEXT NOT NULL,
                    cell_state_id TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_by TEXT NOT NULL DEFAULT 'guest',
                    owner_user_id TEXT,
                    view_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                );

                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    expires_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expires
                    ON revoked_tokens (expires_at);

                CREATE TABLE IF NOT EXISTS usage_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    endpoint TEXT NOT NULL,
                    actor_type TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    data_provenance TEXT NOT NULL DEFAULT 'n/a',
                    status_code INTEGER NOT NULL DEFAULT 200,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_usage_logs_created
                    ON usage_logs (created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_usage_logs_created_endpoint
                    ON usage_logs (created_at DESC, endpoint);
                """
            )

            # Progressive schema versioning via PRAGMA user_version (idempotent)
            current_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            if current_ver < 1 or not _column_exists(conn, "batch_jobs", "owner_user_id"):
                if not _column_exists(conn, "batch_jobs", "owner_user_id"):
                    conn.execute("ALTER TABLE batch_jobs ADD COLUMN owner_user_id TEXT;")
                if not _column_exists(conn, "shared_analyses", "expires_at"):
                    conn.execute("ALTER TABLE shared_analyses ADD COLUMN expires_at TEXT;")
            if current_ver < 2 or not _column_exists(conn, "shared_analyses", "owner_user_id"):
                if not _column_exists(conn, "shared_analyses", "owner_user_id"):
                    conn.execute("ALTER TABLE shared_analyses ADD COLUMN owner_user_id TEXT;")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_batch_jobs_owner ON batch_jobs (owner_user_id, created_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_shared_analyses_owner ON shared_analyses (owner_user_id, created_at DESC);"
            )
            if current_ver < CURRENT_SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")
            conn.commit()
            _INITIALIZED_PATHS.add(key)
        finally:
            conn.close()

    return target_path


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with Row factory and pragmas enabled."""
    target_path = init_db(db_path)
    conn = sqlite3.connect(str(target_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _configure_connection(conn)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_cached_api_response(
    cache_key: str,
    *,
    ignore_expiry: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Fetch a cached JSON payload from ``api_cache`` if present and unexpired."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT cache_key, source, gene_symbol, payload_json, is_live, created_at, expires_at
            FROM api_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()

    if row is None:
        return None

    if not ignore_expiry and row["expires_at"]:
        try:
            expires_at = datetime.fromisoformat(row["expires_at"])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires_at:
                return None
        except ValueError:
            pass

    try:
        payload = json.loads(row["payload_json"])
    except json.JSONDecodeError:
        return None

    return {
        "cache_key": row["cache_key"],
        "source": row["source"],
        "gene_symbol": row["gene_symbol"],
        "payload": payload,
        "is_live": bool(row["is_live"]),
        "created_at": row["created_at"],
        "expires_at": row["expires_at"],
    }


def set_cached_api_response(
    cache_key: str,
    source: str,
    payload: dict[str, Any],
    *,
    gene_symbol: str | None = None,
    is_live: bool = False,
    ttl_hours: float = 24.0,
    db_path: Path | None = None,
) -> None:
    """Upsert an external API or fallback knowledge payload into ``api_cache``."""
    now = datetime.now(timezone.utc)
    expires_at = (now + timedelta(hours=ttl_hours)).isoformat() if ttl_hours > 0 else None
    serialized = json.dumps(payload, ensure_ascii=False)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO api_cache (
                cache_key, source, gene_symbol, payload_json, is_live, created_at, expires_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                source = excluded.source,
                gene_symbol = excluded.gene_symbol,
                payload_json = excluded.payload_json,
                is_live = excluded.is_live,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at
            """,
            (
                cache_key,
                source,
                gene_symbol.upper() if gene_symbol else None,
                serialized,
                1 if is_live else 0,
                now.isoformat(),
                expires_at,
            ),
        )


def save_batch_job(job: dict[str, Any], *, db_path: Path | None = None) -> None:
    """Persist or update a batch VCF screening job record."""
    results_json = json.dumps(job.get("results", []), ensure_ascii=False)
    owner_user_id = job.get("owner_user_id")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO batch_jobs (
                job_id, status, created_at, target_cell_state, disease_context,
                vcf_text, total_variants, completed_variants, results_json, owner_user_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status = excluded.status,
                target_cell_state = excluded.target_cell_state,
                disease_context = excluded.disease_context,
                vcf_text = excluded.vcf_text,
                total_variants = excluded.total_variants,
                completed_variants = excluded.completed_variants,
                results_json = excluded.results_json,
                owner_user_id = COALESCE(excluded.owner_user_id, batch_jobs.owner_user_id)
            """,
            (
                job["job_id"],
                job["status"],
                job["created_at"],
                job["target_cell_state"],
                job["disease_context"],
                job.get("vcf_text", ""),
                int(job.get("total_variants", 0)),
                int(job.get("completed_variants", 0)),
                results_json,
                owner_user_id,
            ),
        )


def _row_to_batch_job(row: sqlite3.Row) -> dict[str, Any]:
    try:
        results = json.loads(row["results_json"])
    except json.JSONDecodeError:
        results = []

    record: dict[str, Any] = {
        "job_id": row["job_id"],
        "status": row["status"],
        "created_at": row["created_at"],
        "target_cell_state": row["target_cell_state"],
        "disease_context": row["disease_context"],
        "total_variants": row["total_variants"],
        "completed_variants": row["completed_variants"],
        "results": results,
    }
    if "owner_user_id" in row.keys():
        record["owner_user_id"] = row["owner_user_id"]
    return record


def get_batch_job_record(
    job_id: str,
    *,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Retrieve a single batch screening job by ``job_id``."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT job_id, status, created_at, target_cell_state, disease_context,
                   total_variants, completed_variants, results_json, owner_user_id
            FROM batch_jobs
            WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()

    if row is None:
        return None
    return _row_to_batch_job(row)


def list_batch_job_records(
    limit: int = 50,
    *,
    owner_user_id: str | None = None,
    anonymous_only: bool = False,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List persisted batch screening jobs ordered from newest to oldest."""
    with get_connection(db_path) as conn:
        if anonymous_only:
            rows = conn.execute(
                """
                SELECT job_id, status, created_at, target_cell_state, disease_context,
                       total_variants, completed_variants, results_json, owner_user_id
                FROM batch_jobs
                WHERE owner_user_id IS NULL
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        elif owner_user_id is not None:
            rows = conn.execute(
                """
                SELECT job_id, status, created_at, target_cell_state, disease_context,
                       total_variants, completed_variants, results_json, owner_user_id
                FROM batch_jobs
                WHERE owner_user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (owner_user_id, max(1, limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT job_id, status, created_at, target_cell_state, disease_context,
                       total_variants, completed_variants, results_json, owner_user_id
                FROM batch_jobs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()

    return [_row_to_batch_job(row) for row in rows]


def save_custom_scrna_profile(
    profile: dict[str, Any],
    *,
    db_path: Path | None = None,
) -> str:
    """Persist a custom few-shot scRNA-seq conditioning profile."""
    profile_id = str(profile.get("profile_id") or f"scrna_{int(datetime.now(timezone.utc).timestamp() * 1000)}")
    created_at = str(profile.get("created_at") or _utc_now_iso())

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO custom_scrna_profiles (
                profile_id, profile_name, tissue, gene_symbol,
                marker_expression_json, matched_states_json, predicted_effect_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(profile_id) DO UPDATE SET
                profile_name = excluded.profile_name,
                tissue = excluded.tissue,
                gene_symbol = excluded.gene_symbol,
                marker_expression_json = excluded.marker_expression_json,
                matched_states_json = excluded.matched_states_json,
                predicted_effect_json = excluded.predicted_effect_json
            """,
            (
                profile_id,
                str(profile.get("profile_name", "Custom Profile")),
                str(profile.get("tissue", "Unknown")),
                profile.get("gene_symbol"),
                json.dumps(profile.get("marker_expression", {}), ensure_ascii=False),
                json.dumps(profile.get("matched_reference_states", []), ensure_ascii=False),
                json.dumps(profile.get("predicted_target_effect", {}), ensure_ascii=False),
                created_at,
            ),
        )
    return profile_id


def _row_to_scrna_profile(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "profile_id": row["profile_id"],
        "profile_name": row["profile_name"],
        "tissue": row["tissue"],
        "gene_symbol": row["gene_symbol"],
        "marker_expression": json.loads(row["marker_expression_json"]),
        "matched_reference_states": json.loads(row["matched_states_json"]),
        "predicted_target_effect": json.loads(row["predicted_effect_json"]),
        "created_at": row["created_at"],
    }


def get_custom_scrna_profile(
    profile_id: str,
    *,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Retrieve a saved custom scRNA-seq conditioning profile."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT profile_id, profile_name, tissue, gene_symbol,
                   marker_expression_json, matched_states_json, predicted_effect_json, created_at
            FROM custom_scrna_profiles
            WHERE profile_id = ?
            """,
            (profile_id,),
        ).fetchone()
    return _row_to_scrna_profile(row) if row is not None else None


def list_custom_scrna_profiles(
    limit: int = 50,
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List saved custom scRNA-seq conditioning profiles ordered newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT profile_id, profile_name, tissue, gene_symbol,
                   marker_expression_json, matched_states_json, predicted_effect_json, created_at
            FROM custom_scrna_profiles
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (max(1, limit),),
        ).fetchall()
    return [_row_to_scrna_profile(row) for row in rows]


# ---------------------------------------------------------------------------
# v3.0 Users, Token Revocation, Workspaces, Shareable Snapshots & Telemetry
# ---------------------------------------------------------------------------


def count_users(*, db_path: Path | None = None) -> int:
    """Return total registered users count."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
    return int(row["cnt"]) if row is not None else 0


def create_user(
    email: str,
    display_name: str,
    password_hash: str,
    salt: str,
    role: str = "researcher",
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create a new user account and default personal workspace."""
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    norm_email = email.strip().lower()
    now_iso = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO users (user_id, email, display_name, password_hash, salt, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, norm_email, display_name.strip(), password_hash, salt, role, now_iso),
        )
        default_ws_id = f"ws_{uuid.uuid4().hex[:10]}"
        conn.execute(
            """
            INSERT INTO workspaces (
                workspace_id, owner_user_id, name, description, is_team_shared, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                default_ws_id,
                user_id,
                "我的藥物靶點工作區",
                "預設個人研究與標靶收藏空間",
                0,
                now_iso,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO workspace_members (workspace_id, user_id, role, created_at)
            VALUES (?, ?, 'owner', ?)
            """,
            (default_ws_id, user_id, now_iso),
        )
    return {
        "user_id": user_id,
        "email": norm_email,
        "display_name": display_name.strip(),
        "role": role,
        "created_at": now_iso,
    }


def create_user_atomic(
    email: str,
    display_name: str,
    password_hash: str,
    salt: str,
    *,
    admin_email: str = "",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Atomically register a user in a BEGIN IMMEDIATE transaction (TOCTOU-safe)."""
    target_path = init_db(db_path)
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    norm_email = email.strip().lower()
    norm_admin = (admin_email or "").strip().lower()
    now_iso = _utc_now_iso()

    conn = sqlite3.connect(str(target_path), timeout=15.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _configure_connection(conn)
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute("SELECT 1 FROM users WHERE email = ?", (norm_email,)).fetchone()
        if existing is not None:
            conn.execute("ROLLBACK")
            raise ValueError("此電子郵件已註冊 (Email already registered).")

        user_count = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
        is_admin = (user_count == 0) or (bool(norm_admin) and norm_email == norm_admin)
        role = "admin" if is_admin else "researcher"

        conn.execute(
            """
            INSERT INTO users (user_id, email, display_name, password_hash, salt, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, norm_email, display_name.strip(), password_hash, salt, role, now_iso),
        )
        default_ws_id = f"ws_{uuid.uuid4().hex[:10]}"
        conn.execute(
            """
            INSERT INTO workspaces (
                workspace_id, owner_user_id, name, description, is_team_shared, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                default_ws_id,
                user_id,
                "我的藥物靶點工作區",
                "預設個人研究與標靶收藏空間",
                0,
                now_iso,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO workspace_members (workspace_id, user_id, role, created_at)
            VALUES (?, ?, 'owner', ?)
            """,
            (default_ws_id, user_id, now_iso),
        )
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    return {
        "user_id": user_id,
        "email": norm_email,
        "display_name": display_name.strip(),
        "role": role,
        "created_at": now_iso,
    }


def revoke_token_jti(
    jti: str,
    expires_at: str,
    *,
    db_path: Path | None = None,
) -> None:
    """Record a revoked JWT ``jti`` until its natural expiration timestamp."""
    if not jti:
        return
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO revoked_tokens (jti, expires_at)
            VALUES (?, ?)
            ON CONFLICT(jti) DO UPDATE SET expires_at = excluded.expires_at
            """,
            (jti, expires_at),
        )


def is_token_revoked(
    jti: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Return True if ``jti`` has been revoked."""
    if not jti:
        return False
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM revoked_tokens WHERE jti = ?",
            (jti,),
        ).fetchone()
    return row is not None


def get_user_by_email(email: str, *, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch user record (including credentials) by normalized email."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT user_id, email, display_name, password_hash, salt, role, created_at
            FROM users
            WHERE email = ?
            """,
            (email.strip().lower(),),
        ).fetchone()
    return dict(row) if row is not None else None


def get_user_by_id(user_id: str, *, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch public user metadata by user_id."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT user_id, email, display_name, role, created_at
            FROM users
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def create_workspace(
    owner_user_id: str,
    name: str,
    description: str = "",
    is_team_shared: bool = False,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create a new personal or team-shared research workspace."""
    workspace_id = f"ws_{uuid.uuid4().hex[:10]}"
    now_iso = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO workspaces (
                workspace_id, owner_user_id, name, description, is_team_shared, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workspace_id,
                owner_user_id,
                name.strip(),
                description.strip(),
                1 if is_team_shared else 0,
                now_iso,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO workspace_members (workspace_id, user_id, role, created_at)
            VALUES (?, ?, 'owner', ?)
            """,
            (workspace_id, owner_user_id, now_iso),
        )
    return {
        "workspace_id": workspace_id,
        "owner_user_id": owner_user_id,
        "name": name.strip(),
        "description": description.strip(),
        "is_team_shared": bool(is_team_shared),
        "item_count": 0,
        "created_at": now_iso,
        "updated_at": now_iso,
    }


def add_workspace_member(
    workspace_id: str,
    user_id: str,
    role: str = "editor",
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Add or update a member role (owner/editor/viewer) in a workspace."""
    norm_role = role.strip().lower() if role else "editor"
    if norm_role not in {"owner", "editor", "viewer"}:
        raise ValueError(f"Unsupported workspace member role: {role}")
    now_iso = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO workspace_members (workspace_id, user_id, role, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(workspace_id, user_id) DO UPDATE SET role = excluded.role
            """,
            (workspace_id, user_id, norm_role, now_iso),
        )
    return {
        "workspace_id": workspace_id,
        "user_id": user_id,
        "role": norm_role,
        "created_at": now_iso,
    }


def get_workspace_role(
    workspace_id: str,
    user_id: str,
    *,
    db_path: Path | None = None,
) -> str | None:
    """Return a user's effective role in a workspace ('owner', 'editor', 'viewer', or None)."""
    with get_connection(db_path) as conn:
        ws = conn.execute(
            "SELECT owner_user_id FROM workspaces WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()
        if ws is None:
            return None
        if ws["owner_user_id"] == user_id:
            return "owner"
        member = conn.execute(
            "SELECT role FROM workspace_members WHERE workspace_id = ? AND user_id = ?",
            (workspace_id, user_id),
        ).fetchone()
    return str(member["role"]) if member is not None else None


def list_workspace_members(
    workspace_id: str,
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List members and roles associated with a workspace."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT m.workspace_id, m.user_id, m.role, m.created_at,
                   u.email, u.display_name
            FROM workspace_members m
            LEFT JOIN users u ON u.user_id = m.user_id
            WHERE m.workspace_id = ?
            ORDER BY m.created_at ASC
            """,
            (workspace_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def remove_workspace_member(
    workspace_id: str,
    user_id: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Remove a non-owner member from a workspace and return True if removed."""
    with get_connection(db_path) as conn:
        ws = conn.execute(
            "SELECT owner_user_id FROM workspaces WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()
        if ws is None or ws["owner_user_id"] == user_id:
            return False
        cursor = conn.execute(
            "DELETE FROM workspace_members WHERE workspace_id = ? AND user_id = ?",
            (workspace_id, user_id),
        )
        return cursor.rowcount > 0


def update_workspace(
    workspace_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    is_team_shared: bool | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Update workspace metadata fields and return the updated record."""
    now_iso = _utc_now_iso()
    with get_connection(db_path) as conn:
        existing = conn.execute(
            """
            SELECT workspace_id, owner_user_id, name, description, is_team_shared, created_at, updated_at
            FROM workspaces
            WHERE workspace_id = ?
            """,
            (workspace_id,),
        ).fetchone()
        if existing is None:
            return None

        new_name = name.strip() if (name is not None and name.strip()) else existing["name"]
        new_desc = description.strip() if description is not None else existing["description"]
        new_shared = (1 if is_team_shared else 0) if is_team_shared is not None else int(existing["is_team_shared"])

        conn.execute(
            """
            UPDATE workspaces
            SET name = ?, description = ?, is_team_shared = ?, updated_at = ?
            WHERE workspace_id = ?
            """,
            (new_name, new_desc, new_shared, now_iso, workspace_id),
        )
    return {
        "workspace_id": workspace_id,
        "owner_user_id": existing["owner_user_id"],
        "name": new_name,
        "description": new_desc,
        "is_team_shared": bool(new_shared),
        "created_at": existing["created_at"],
        "updated_at": now_iso,
    }


def delete_workspace(
    workspace_id: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Delete a workspace along with its items and memberships."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM workspace_items WHERE workspace_id = ?", (workspace_id,))
        conn.execute("DELETE FROM workspace_members WHERE workspace_id = ?", (workspace_id,))
        cursor = conn.execute("DELETE FROM workspaces WHERE workspace_id = ?", (workspace_id,))
        return cursor.rowcount > 0


def list_workspaces_for_user(
    user_id: str,
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List workspaces owned by the user, joined via membership, or team-shared."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT w.workspace_id, w.owner_user_id, w.name, w.description,
                   w.is_team_shared, w.created_at, w.updated_at,
                   COUNT(DISTINCT i.item_id) AS item_count
            FROM workspaces w
            LEFT JOIN workspace_items i ON i.workspace_id = w.workspace_id
            LEFT JOIN workspace_members m ON m.workspace_id = w.workspace_id AND m.user_id = ?
            WHERE w.owner_user_id = ? OR w.is_team_shared = 1 OR m.user_id IS NOT NULL
            GROUP BY w.workspace_id
            ORDER BY w.updated_at DESC
            """,
            (user_id, user_id),
        ).fetchall()
    return [
        {
            "workspace_id": row["workspace_id"],
            "owner_user_id": row["owner_user_id"],
            "name": row["name"],
            "description": row["description"],
            "is_team_shared": bool(row["is_team_shared"]),
            "item_count": int(row["item_count"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def get_workspace(workspace_id: str, *, db_path: Path | None = None) -> dict[str, Any] | None:
    """Retrieve single workspace metadata."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT workspace_id, owner_user_id, name, description, is_team_shared, created_at, updated_at
            FROM workspaces
            WHERE workspace_id = ?
            """,
            (workspace_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "workspace_id": row["workspace_id"],
        "owner_user_id": row["owner_user_id"],
        "name": row["name"],
        "description": row["description"],
        "is_team_shared": bool(row["is_team_shared"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def add_workspace_item(
    workspace_id: str,
    *,
    title: str,
    gene_symbol: str,
    variant_id: str,
    cell_state_id: str,
    direction: str,
    notes: str,
    snapshot: dict[str, Any],
    created_by: str,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Save an analysis snapshot into a workspace."""
    item_id = f"wsi_{uuid.uuid4().hex[:10]}"
    now_iso = _utc_now_iso()
    snapshot_json = json.dumps(snapshot, ensure_ascii=False)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO workspace_items (
                item_id, workspace_id, title, gene_symbol, variant_id, cell_state_id,
                direction, notes, snapshot_json, created_by, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item_id,
                workspace_id,
                title.strip(),
                gene_symbol.strip().upper(),
                variant_id.strip(),
                cell_state_id.strip(),
                direction.strip(),
                notes.strip(),
                snapshot_json,
                created_by,
                now_iso,
            ),
        )
        conn.execute(
            "UPDATE workspaces SET updated_at = ? WHERE workspace_id = ?",
            (now_iso, workspace_id),
        )
    return {
        "item_id": item_id,
        "workspace_id": workspace_id,
        "title": title.strip(),
        "gene_symbol": gene_symbol.strip().upper(),
        "variant_id": variant_id.strip(),
        "cell_state_id": cell_state_id.strip(),
        "direction": direction.strip(),
        "notes": notes.strip(),
        "snapshot": snapshot,
        "created_by": created_by,
        "created_at": now_iso,
    }


def list_workspace_items(
    workspace_id: str,
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List saved analysis snapshots in a workspace."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT item_id, workspace_id, title, gene_symbol, variant_id, cell_state_id,
                   direction, notes, snapshot_json, created_by, created_at
            FROM workspace_items
            WHERE workspace_id = ?
            ORDER BY created_at DESC
            """,
            (workspace_id,),
        ).fetchall()
    items: list[dict[str, Any]] = []
    for row in rows:
        try:
            snap = json.loads(row["snapshot_json"])
        except json.JSONDecodeError:
            snap = {}
        items.append(
            {
                "item_id": row["item_id"],
                "workspace_id": row["workspace_id"],
                "title": row["title"],
                "gene_symbol": row["gene_symbol"],
                "variant_id": row["variant_id"],
                "cell_state_id": row["cell_state_id"],
                "direction": row["direction"],
                "notes": row["notes"],
                "snapshot": snap,
                "created_by": row["created_by"],
                "created_at": row["created_at"],
            }
        )
    return items


def delete_workspace_item(
    workspace_id: str,
    item_id: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Delete an item from a workspace and return True if deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM workspace_items WHERE workspace_id = ? AND item_id = ?",
            (workspace_id, item_id),
        )
        return cursor.rowcount > 0


def create_shared_analysis(
    *,
    title: str,
    gene_symbol: str,
    variant_id: str,
    cell_state_id: str,
    snapshot: dict[str, Any],
    created_by: str = "guest",
    owner_user_id: str | None = None,
    ttl_days: int | None = 30,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create a public short-ID shareable analysis snapshot."""
    share_id = f"ag2-{secrets.token_urlsafe(6).replace('_', '').replace('-', '')[:8].lower()}"
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    expires_at = (now + timedelta(days=ttl_days)).isoformat() if (ttl_days and ttl_days > 0) else None
    snapshot_json = json.dumps(snapshot, ensure_ascii=False)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO shared_analyses (
                share_id, title, gene_symbol, variant_id, cell_state_id,
                snapshot_json, created_by, owner_user_id, view_count, created_at, expires_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                share_id,
                title.strip(),
                gene_symbol.strip().upper(),
                variant_id.strip(),
                cell_state_id.strip(),
                snapshot_json,
                created_by,
                owner_user_id,
                now_iso,
                expires_at,
            ),
        )
    return {
        "share_id": share_id,
        "title": title.strip(),
        "gene_symbol": gene_symbol.strip().upper(),
        "variant_id": variant_id.strip(),
        "cell_state_id": cell_state_id.strip(),
        "created_by": created_by,
        "owner_user_id": owner_user_id,
        "view_count": 0,
        "created_at": now_iso,
        "expires_at": expires_at,
        "snapshot": snapshot,
    }


def get_shared_analysis(
    share_id: str,
    *,
    increment_views: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Retrieve a shared analysis snapshot and atomically increment view_count."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT share_id, title, gene_symbol, variant_id, cell_state_id,
                   snapshot_json, created_by, owner_user_id, view_count, created_at, expires_at
            FROM shared_analyses
            WHERE share_id = ?
            """,
            (share_id,),
        ).fetchone()
        if row is None:
            return None

        if row["expires_at"]:
            try:
                exp = datetime.fromisoformat(row["expires_at"])
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) > exp:
                    return None
            except ValueError:
                pass

        new_views = int(row["view_count"])
        if increment_views:
            updated = conn.execute(
                "UPDATE shared_analyses SET view_count = view_count + 1 WHERE share_id = ? RETURNING view_count",
                (share_id,),
            ).fetchone()
            if updated is not None:
                new_views = int(updated["view_count"])

    try:
        snapshot = json.loads(row["snapshot_json"])
    except json.JSONDecodeError:
        snapshot = {}
    return {
        "share_id": row["share_id"],
        "title": row["title"],
        "gene_symbol": row["gene_symbol"],
        "variant_id": row["variant_id"],
        "cell_state_id": row["cell_state_id"],
        "created_by": row["created_by"],
        "owner_user_id": row["owner_user_id"],
        "view_count": new_views,
        "created_at": row["created_at"],
        "expires_at": row["expires_at"],
        "snapshot": snapshot,
    }


def delete_shared_analysis(
    share_id: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Delete a shared analysis snapshot by ``share_id``."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM shared_analyses WHERE share_id = ?", (share_id,))
        return cursor.rowcount > 0


def flush_usage_logs(*, db_path: Path | None = None) -> int:
    """Flush buffered usage telemetry rows into SQLite in a single transaction."""
    target_key = str((db_path or get_db_path()).resolve()) if db_path is not None else None
    batches: list[tuple[Path, list[tuple[str, str, str, str, int, float, str]]]] = []

    with _USAGE_BUFFER_LOCK:
        keys = [target_key] if target_key is not None else list(_USAGE_BUFFER.keys())
        now_mono = time.monotonic()
        for key in keys:
            rows = _USAGE_BUFFER.pop(key, None)
            _USAGE_LAST_FLUSH[key] = now_mono
            if rows:
                batches.append((Path(key), rows))

    flushed = 0
    for path, rows in batches:
        try:
            with get_connection(path) as conn:
                conn.executemany(
                    """
                    INSERT INTO usage_logs (
                        endpoint, actor_type, actor_id, data_provenance, status_code, latency_ms, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            flushed += len(rows)
        except Exception:
            # Re-queue on transient failure if path still exists
            if path.parent.exists():
                with _USAGE_BUFFER_LOCK:
                    _USAGE_BUFFER.setdefault(str(path), []).extend(rows)
    return flushed


atexit.register(flush_usage_logs)


def record_usage_log(
    endpoint: str,
    actor_type: str,
    actor_id: str,
    *,
    data_provenance: str = "n/a",
    status_code: int = 200,
    latency_ms: float = 0.0,
    db_path: Path | None = None,
) -> None:
    """Buffer API usage telemetry record and flush in batches (20 rows or 5s)."""
    target_path = (db_path or get_db_path()).resolve()
    key = str(target_path)
    row = (
        endpoint,
        actor_type,
        actor_id,
        data_provenance,
        int(status_code),
        round(float(latency_ms), 2),
        _utc_now_iso(),
    )

    should_flush = False
    now_mono = time.monotonic()
    with _USAGE_BUFFER_LOCK:
        buf = _USAGE_BUFFER.setdefault(key, [])
        buf.append(row)
        last = _USAGE_LAST_FLUSH.get(key, now_mono)
        if key not in _USAGE_LAST_FLUSH:
            _USAGE_LAST_FLUSH[key] = now_mono
        if len(buf) >= _USAGE_FLUSH_BATCH_SIZE or (now_mono - last) >= _USAGE_FLUSH_INTERVAL_SEC:
            should_flush = True

    if should_flush:
        flush_usage_logs(db_path=target_path)


def get_usage_summary(*, db_path: Path | None = None) -> dict[str, Any]:
    """Flush pending usage logs and return platform telemetry summary."""
    target_path = (db_path or get_db_path()).resolve()
    flush_usage_logs(db_path=target_path)

    with get_connection(target_path) as conn:
        total_requests = int(conn.execute("SELECT COUNT(*) FROM usage_logs").fetchone()[0])
        prov_rows = conn.execute(
            "SELECT data_provenance, COUNT(*) AS cnt FROM usage_logs GROUP BY data_provenance"
        ).fetchall()
        actor_rows = conn.execute(
            "SELECT actor_type, COUNT(*) AS cnt FROM usage_logs GROUP BY actor_type"
        ).fetchall()
        users_count = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
        workspaces_count = int(conn.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0])
        shares_count = int(conn.execute("SELECT COUNT(*) FROM shared_analyses").fetchone()[0])
        cache_live_count = int(
            conn.execute("SELECT COUNT(*) FROM api_cache WHERE is_live = 1").fetchone()[0]
        )
        recent_rows = conn.execute(
            """
            SELECT log_id, endpoint, actor_type, actor_id, data_provenance, status_code, latency_ms, created_at
            FROM usage_logs
            ORDER BY log_id DESC
            LIMIT 30
            """
        ).fetchall()

    return {
        "total_requests": total_requests,
        "provenance_breakdown": {row["data_provenance"]: int(row["cnt"]) for row in prov_rows},
        "actor_breakdown": {row["actor_type"]: int(row["cnt"]) for row in actor_rows},
        "users_count": users_count,
        "workspaces_count": workspaces_count,
        "shares_count": shares_count,
        "live_cache_entries": cache_live_count,
        "recent_logs": [dict(row) for row in recent_rows],
    }


def cleanup_expired_records(
    *,
    usage_log_retention_days: int = 30,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Purge expired cache rows, revoked tokens, expired shares, and stale usage logs."""
    target_path = (db_path or get_db_path()).resolve()
    flush_usage_logs(db_path=target_path)
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    log_cutoff = (now - timedelta(days=max(1, usage_log_retention_days))).isoformat()

    with get_connection(target_path) as conn:
        c_cache = conn.execute(
            "DELETE FROM api_cache WHERE expires_at IS NOT NULL AND expires_at < ?",
            (now_iso,),
        ).rowcount
        c_tokens = conn.execute(
            "DELETE FROM revoked_tokens WHERE expires_at < ?",
            (now_iso,),
        ).rowcount
        c_shares = conn.execute(
            "DELETE FROM shared_analyses WHERE expires_at IS NOT NULL AND expires_at < ?",
            (now_iso,),
        ).rowcount
        c_logs = conn.execute(
            "DELETE FROM usage_logs WHERE created_at < ?",
            (log_cutoff,),
        ).rowcount

    return {
        "expired_api_cache": int(c_cache or 0),
        "expired_revoked_tokens": int(c_tokens or 0),
        "expired_shared_analyses": int(c_shares or 0),
        "stale_usage_logs": int(c_logs or 0),
    }


def check_db_health(*, db_path: Path | None = None) -> dict[str, Any]:
    """Verify SQLite read/write readiness, schema version, and free disk space."""
    target_path = (db_path or get_db_path()).resolve()
    disk_free_mb = 0.0
    disk_total_mb = 0.0
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(target_path.parent)
        disk_free_mb = round(usage.free / (1024 * 1024), 1)
        disk_total_mb = round(usage.total / (1024 * 1024), 1)
    except Exception:
        pass

    try:
        with get_connection(target_path) as conn:
            ok = conn.execute("SELECT 1").fetchone()[0] == 1
            schema_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0])
        return {
            "db_ok": bool(ok),
            "db_path": str(target_path),
            "schema_version": schema_ver,
            "disk_free_mb": disk_free_mb,
            "disk_total_mb": disk_total_mb,
            "error": None,
        }
    except Exception as exc:
        return {
            "db_ok": False,
            "db_path": str(target_path),
            "schema_version": 0,
            "disk_free_mb": disk_free_mb,
            "disk_total_mb": disk_total_mb,
            "error": str(exc),
        }


def checkpoint_and_backup(
    dest_path: Path | str,
    *,
    db_path: Path | None = None,
) -> Path:
    """Flush usage logs, truncate WAL journal, and create a consistent online SQLite backup."""
    src_path = init_db(db_path)
    flush_usage_logs(db_path=src_path)
    target = Path(dest_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    src_conn = sqlite3.connect(str(src_path), timeout=15.0)
    dst_conn = sqlite3.connect(str(target), timeout=15.0)
    try:
        src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        src_conn.backup(dst_conn)
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()
    return target
