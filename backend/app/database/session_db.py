from pathlib import Path
from contextlib import contextmanager
from typing import Any
import sqlite3
import logging


logger = logging.getLogger(__name__)


# ============================================================
# Session DB Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SESSION_DB_DIR = PROJECT_ROOT / "data" / "db"
SESSION_DB_DIR.mkdir(parents=True, exist_ok=True)

SESSION_DB_PATH = SESSION_DB_DIR / "session.db"


# ============================================================
# Connection / Session
# ============================================================

def get_session_connection() -> sqlite3.Connection:
    """
    Create SQLite connection for sessions and refresh tokens.
    """

    conn = sqlite3.connect(SESSION_DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")

    return conn


@contextmanager
def session_db_session():
    """
    Session database transaction context manager.
    """

    conn = get_session_connection()

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Session database transaction failed")
        raise

    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None

    return dict(row)


# ============================================================
# Init Session DB
# ============================================================

def init_session_db():
    """
    Initialize session.db.

    This DB stores token hashes only. Never store plaintext access or refresh
    tokens in sessions, refresh_tokens, login_attempts, logs, or audit records.
    """

    with session_db_session() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            session_token_hash TEXT NOT NULL UNIQUE,
            device_name TEXT,
            ip_address TEXT,
            user_agent TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            last_used_at TEXT,
            expires_at TEXT NOT NULL,
            revoked_at TEXT,
            revoked_reason TEXT
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS refresh_tokens (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            refresh_token_hash TEXT NOT NULL UNIQUE,
            is_revoked INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            last_used_at TEXT,
            revoked_at TEXT,
            replaced_by_token_id TEXT
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS login_attempts (
            id TEXT PRIMARY KEY,
            email TEXT,
            user_id TEXT,
            success INTEGER NOT NULL,
            failure_reason TEXT,
            ip_address TEXT,
            user_agent TEXT,
            created_at TEXT NOT NULL
        )
        """)

        for sql in [
            "CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)",
            "CREATE INDEX IF NOT EXISTS idx_sessions_is_active ON sessions(is_active)",
            "CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at)",
            "CREATE INDEX IF NOT EXISTS idx_sessions_session_token_hash ON sessions(session_token_hash)",
            "CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user_id ON refresh_tokens(user_id)",
            "CREATE INDEX IF NOT EXISTS idx_refresh_tokens_session_id ON refresh_tokens(session_id)",
            "CREATE INDEX IF NOT EXISTS idx_refresh_tokens_hash ON refresh_tokens(refresh_token_hash)",
            "CREATE INDEX IF NOT EXISTS idx_refresh_tokens_is_revoked ON refresh_tokens(is_revoked)",
            "CREATE INDEX IF NOT EXISTS idx_refresh_tokens_expires_at ON refresh_tokens(expires_at)",
            "CREATE INDEX IF NOT EXISTS idx_login_attempts_email ON login_attempts(email)",
            "CREATE INDEX IF NOT EXISTS idx_login_attempts_user_id ON login_attempts(user_id)",
            "CREATE INDEX IF NOT EXISTS idx_login_attempts_ip_address ON login_attempts(ip_address)",
            "CREATE INDEX IF NOT EXISTS idx_login_attempts_created_at ON login_attempts(created_at)",
            "CREATE INDEX IF NOT EXISTS idx_login_attempts_success ON login_attempts(success)",
        ]:
            conn.execute(sql)

    logger.info("Session database initialized successfully: %s", SESSION_DB_PATH)


# ============================================================
# Sessions
# ============================================================

def create_session(session_data: dict[str, Any]):
    with session_db_session() as conn:
        conn.execute("""
        INSERT INTO sessions (
            id,
            user_id,
            session_token_hash,
            device_name,
            ip_address,
            user_agent,
            is_active,
            created_at,
            last_used_at,
            expires_at,
            revoked_at,
            revoked_reason
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_data["id"],
            session_data["user_id"],
            session_data["session_token_hash"],
            session_data.get("device_name"),
            session_data.get("ip_address"),
            session_data.get("user_agent"),
            session_data.get("is_active", 1),
            session_data["created_at"],
            session_data.get("last_used_at"),
            session_data["expires_at"],
            session_data.get("revoked_at"),
            session_data.get("revoked_reason"),
        ))


def get_session_by_id(session_id: str) -> dict[str, Any] | None:
    with session_db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM sessions
        WHERE id = ?
        """, (session_id,)).fetchone()

        return _row_to_dict(row)


def get_session_by_token_hash(session_token_hash: str) -> dict[str, Any] | None:
    with session_db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM sessions
        WHERE session_token_hash = ?
        """, (session_token_hash,)).fetchone()

        return _row_to_dict(row)


def list_user_sessions(
    user_id: str,
    active_only: bool = True,
    limit: int = 100,
) -> list[dict[str, Any]]:
    query = """
    SELECT *
    FROM sessions
    WHERE user_id = ?
    """
    params: list[Any] = [user_id]

    if active_only:
        query += " AND is_active = 1 AND revoked_at IS NULL"

    query += """
    ORDER BY created_at DESC
    LIMIT ?
    """
    params.append(limit)

    with session_db_session() as conn:
        rows = conn.execute(query, params).fetchall()

        return [dict(row) for row in rows]


def revoke_session(
    session_id: str,
    revoked_at: str,
    reason: str | None = None,
):
    with session_db_session() as conn:
        conn.execute("""
        UPDATE sessions
        SET
            is_active = 0,
            revoked_at = COALESCE(revoked_at, ?),
            revoked_reason = COALESCE(?, revoked_reason)
        WHERE id = ?
        """, (revoked_at, reason, session_id))


def revoke_all_user_sessions(
    user_id: str,
    revoked_at: str,
    reason: str | None = None,
):
    with session_db_session() as conn:
        conn.execute("""
        UPDATE sessions
        SET
            is_active = 0,
            revoked_at = COALESCE(revoked_at, ?),
            revoked_reason = COALESCE(?, revoked_reason)
        WHERE user_id = ?
        """, (revoked_at, reason, user_id))


# ============================================================
# Refresh Tokens
# ============================================================

def create_refresh_token(token_data: dict[str, Any]):
    with session_db_session() as conn:
        conn.execute("""
        INSERT INTO refresh_tokens (
            id,
            user_id,
            session_id,
            refresh_token_hash,
            is_revoked,
            created_at,
            expires_at,
            last_used_at,
            revoked_at,
            replaced_by_token_id
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            token_data["id"],
            token_data["user_id"],
            token_data["session_id"],
            token_data["refresh_token_hash"],
            token_data.get("is_revoked", 0),
            token_data["created_at"],
            token_data["expires_at"],
            token_data.get("last_used_at"),
            token_data.get("revoked_at"),
            token_data.get("replaced_by_token_id"),
        ))


def get_refresh_token_by_hash(refresh_token_hash: str) -> dict[str, Any] | None:
    with session_db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM refresh_tokens
        WHERE refresh_token_hash = ?
        """, (refresh_token_hash,)).fetchone()

        return _row_to_dict(row)


def revoke_refresh_token(
    token_id: str,
    revoked_at: str,
    replaced_by_token_id: str | None = None,
):
    with session_db_session() as conn:
        conn.execute("""
        UPDATE refresh_tokens
        SET
            is_revoked = 1,
            revoked_at = COALESCE(revoked_at, ?),
            replaced_by_token_id = COALESCE(?, replaced_by_token_id)
        WHERE id = ?
        """, (revoked_at, replaced_by_token_id, token_id))


def revoke_all_user_refresh_tokens(user_id: str, revoked_at: str):
    with session_db_session() as conn:
        conn.execute("""
        UPDATE refresh_tokens
        SET
            is_revoked = 1,
            revoked_at = COALESCE(revoked_at, ?)
        WHERE user_id = ?
        """, (revoked_at, user_id))


def revoke_refresh_tokens_by_session_id(session_id: str, revoked_at: str):
    with session_db_session() as conn:
        conn.execute("""
        UPDATE refresh_tokens
        SET
            is_revoked = 1,
            revoked_at = COALESCE(revoked_at, ?)
        WHERE session_id = ?
        """, (revoked_at, session_id))


def update_refresh_token_last_used(token_id: str, last_used_at: str):
    with session_db_session() as conn:
        conn.execute("""
        UPDATE refresh_tokens
        SET last_used_at = ?
        WHERE id = ?
        """, (last_used_at, token_id))

        conn.execute("""
        UPDATE sessions
        SET last_used_at = ?
        WHERE id = (
            SELECT session_id
            FROM refresh_tokens
            WHERE id = ?
        )
        """, (last_used_at, token_id))


# ============================================================
# Login Attempts
# ============================================================

def create_login_attempt(attempt_data: dict[str, Any]):
    with session_db_session() as conn:
        conn.execute("""
        INSERT INTO login_attempts (
            id,
            email,
            user_id,
            success,
            failure_reason,
            ip_address,
            user_agent,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            attempt_data["id"],
            attempt_data.get("email"),
            attempt_data.get("user_id"),
            1 if attempt_data.get("success") else 0,
            attempt_data.get("failure_reason"),
            attempt_data.get("ip_address"),
            attempt_data.get("user_agent"),
            attempt_data["created_at"],
        ))


def list_login_attempts(
    email: str | None = None,
    user_id: str | None = None,
    ip_address: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    query = """
    SELECT *
    FROM login_attempts
    WHERE 1 = 1
    """
    params: list[Any] = []

    if email is not None:
        query += " AND lower(email) = lower(?)"
        params.append(email)

    if user_id is not None:
        query += " AND user_id = ?"
        params.append(user_id)

    if ip_address is not None:
        query += " AND ip_address = ?"
        params.append(ip_address)

    query += """
    ORDER BY created_at DESC
    LIMIT ?
    """
    params.append(limit)

    with session_db_session() as conn:
        rows = conn.execute(query, params).fetchall()

        return [dict(row) for row in rows]
