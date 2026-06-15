from pathlib import Path
from contextlib import contextmanager
from typing import Any
import sqlite3
import logging
import json


logger = logging.getLogger(__name__)


# ============================================================
# Audit DB Path
# ============================================================
# backend/app/database/audit_db.py
# parents[0] = database
# parents[1] = app
# parents[2] = backend
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUDIT_DB_DIR = PROJECT_ROOT / "data" / "db"
AUDIT_DB_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_DB_PATH = AUDIT_DB_DIR / "audit_log.db"


# ============================================================
# Connection / Session
# ============================================================

def get_audit_connection() -> sqlite3.Connection:
    """
    Create SQLite connection for audit log database.

    This database is separated from main business DB.
    """

    conn = sqlite3.connect(AUDIT_DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")

    return conn


@contextmanager
def audit_db_session():
    """
    Audit database transaction context manager.
    """

    conn = get_audit_connection()

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Audit database transaction failed")
        raise

    finally:
        conn.close()


# ============================================================
# JSON Helpers
# ============================================================

def _json_dumps(value: Any) -> str | None:
    if value is None:
        return None

    return json.dumps(value, ensure_ascii=False)


def _json_loads(value: str | None) -> Any:
    if value is None:
        return None

    try:
        return json.loads(value)
    except Exception:
        return value


# ============================================================
# Init Audit DB
# ============================================================

def init_audit_db():
    """
    Initialize audit log database.

    Audit logs are stored separately from the main application database.
    """

    with audit_db_session() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id TEXT PRIMARY KEY,

            actor_user_id TEXT,
            actor_email TEXT,
            actor_role TEXT,

            action TEXT NOT NULL,

            target_type TEXT,
            target_id TEXT,

            ip_address TEXT,
            user_agent TEXT,

            metadata_json TEXT,

            created_at TEXT NOT NULL
        )
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_audit_logs_actor_user_id
        ON audit_logs(actor_user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_audit_logs_actor_email
        ON audit_logs(actor_email)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_audit_logs_actor_role
        ON audit_logs(actor_role)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_audit_logs_action
        ON audit_logs(action)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_audit_logs_target
        ON audit_logs(target_type, target_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_audit_logs_ip_address
        ON audit_logs(ip_address)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at
        ON audit_logs(created_at)
        """)

    logger.info("Audit database initialized successfully: %s", AUDIT_DB_PATH)


# ============================================================
# Audit Log CRUD
# ============================================================

def create_audit_log(log_data: dict[str, Any]):
    """
    Create audit log.

    Used for:
    - admin role changes
    - user activation/deactivation
    - developer review actions
    - security-sensitive operations

    Important:
    - Do not store passwords, tokens, or full sensitive payloads.
    - Store only necessary metadata.
    """

    with audit_db_session() as conn:
        conn.execute("""
        INSERT INTO audit_logs (
            id,
            actor_user_id,
            actor_email,
            actor_role,
            action,
            target_type,
            target_id,
            ip_address,
            user_agent,
            metadata_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            log_data["id"],
            log_data.get("actor_user_id"),
            log_data.get("actor_email"),
            log_data.get("actor_role"),
            log_data["action"],
            log_data.get("target_type"),
            log_data.get("target_id"),
            log_data.get("ip_address"),
            log_data.get("user_agent"),
            _json_dumps(log_data.get("metadata")),
            log_data["created_at"],
        ))


def list_audit_logs(
    *,
    action: str | None = None,
    actor_user_id: str | None = None,
    target_type: str | None = None,
    target_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """
    List audit logs.

    Admin-only API should call this.
    """

    query = """
    SELECT *
    FROM audit_logs
    WHERE 1 = 1
    """

    params: list[Any] = []

    if action is not None:
        query += " AND action = ?"
        params.append(action)

    if actor_user_id is not None:
        query += " AND actor_user_id = ?"
        params.append(actor_user_id)

    if target_type is not None:
        query += " AND target_type = ?"
        params.append(target_type)

    if target_id is not None:
        query += " AND target_id = ?"
        params.append(target_id)

    query += """
    ORDER BY created_at DESC
    LIMIT ?
    """

    params.append(limit)

    with audit_db_session() as conn:
        rows = conn.execute(query, params).fetchall()

        results: list[dict[str, Any]] = []

        for row in rows:
            data = dict(row)
            data["metadata"] = _json_loads(data.get("metadata_json"))
            data.pop("metadata_json", None)
            results.append(data)

        return results