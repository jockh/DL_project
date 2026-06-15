from pathlib import Path
from contextlib import contextmanager
from typing import Any
import sqlite3
import logging


logger = logging.getLogger(__name__)


# ============================================================
# Auth DB Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUTH_DB_DIR = PROJECT_ROOT / "data" / "db"
AUTH_DB_DIR.mkdir(parents=True, exist_ok=True)

AUTH_DB_PATH = AUTH_DB_DIR / "auth.db"


# ============================================================
# Connection / Session
# ============================================================

def get_auth_connection() -> sqlite3.Connection:
    """
    Create SQLite connection for auth database.

    auth.db is the only source of truth for user accounts, roles,
    password hashes, and account status.
    """

    conn = sqlite3.connect(AUTH_DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")

    return conn


@contextmanager
def auth_db_session():
    """
    Auth database transaction context manager.
    """

    conn = get_auth_connection()

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Auth database transaction failed")
        raise

    finally:
        conn.close()


# ============================================================
# Helpers
# ============================================================

def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None

    return dict(row)


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
      AND name = ?
    """, (table_name,)).fetchone()

    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    if not _table_exists(conn, table_name):
        return set()

    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _add_column_if_missing(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_type: str,
):
    columns = _table_columns(conn, table_name)

    if column_name not in columns:
        conn.execute(
            f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"
        )
        logger.info(
            "Added missing column: %s.%s %s",
            table_name,
            column_name,
            column_type,
        )


# ============================================================
# Init Auth DB
# ============================================================

def init_auth_db():
    """
    Initialize auth.db tables and indexes.

    Safe to call repeatedly at app startup. Legacy food_app.db user migration
    is handled by an explicit script and is not run automatically.
    """

    with auth_db_session() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,

            email TEXT NOT NULL UNIQUE,
            username TEXT UNIQUE,
            full_name TEXT,

            password_hash TEXT NOT NULL,

            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            is_verified INTEGER NOT NULL DEFAULT 0,

            created_at TEXT NOT NULL,
            updated_at TEXT,
            last_login_at TEXT
        )
        """)

        user_columns = {
            "username": "TEXT",
            "full_name": "TEXT",
            "role": "TEXT NOT NULL DEFAULT 'user'",
            "is_active": "INTEGER NOT NULL DEFAULT 1",
            "is_verified": "INTEGER NOT NULL DEFAULT 0",
            "updated_at": "TEXT",
            "last_login_at": "TEXT",
        }

        for column_name, column_type in user_columns.items():
            _add_column_if_missing(conn, "users", column_name, column_type)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_users_email
        ON users(email)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_users_username
        ON users(username)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_users_role
        ON users(role)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_users_is_active
        ON users(is_active)
        """)

    logger.info(
        "auth database initialized successfully: %s",
        AUTH_DB_PATH,
    )


# ============================================================
# Users
# ============================================================

def create_user(user_data: dict[str, Any]):
    with auth_db_session() as conn:
        conn.execute("""
        INSERT INTO users (
            id,
            email,
            username,
            full_name,
            password_hash,
            role,
            is_active,
            is_verified,
            created_at,
            updated_at,
            last_login_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_data["id"],
            user_data["email"],
            user_data.get("username"),
            user_data.get("full_name"),
            user_data["password_hash"],
            user_data.get("role", "user"),
            user_data.get("is_active", 1),
            user_data.get("is_verified", 0),
            user_data["created_at"],
            user_data.get("updated_at"),
            user_data.get("last_login_at"),
        ))


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    with auth_db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM users
        WHERE id = ?
        """, (user_id,)).fetchone()

        return _row_to_dict(row)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with auth_db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM users
        WHERE lower(email) = lower(?)
        """, (email,)).fetchone()

        return _row_to_dict(row)


def get_user_by_username(username: str) -> dict[str, Any] | None:
    with auth_db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM users
        WHERE lower(username) = lower(?)
        """, (username,)).fetchone()

        return _row_to_dict(row)


def update_user_last_login(user_id: str, last_login_at: str):
    with auth_db_session() as conn:
        conn.execute("""
        UPDATE users
        SET last_login_at = ?
        WHERE id = ?
        """, (last_login_at, user_id))


def update_user_password(
    user_id: str,
    password_hash: str,
    updated_at: str,
):
    with auth_db_session() as conn:
        conn.execute("""
        UPDATE users
        SET
            password_hash = ?,
            updated_at = ?
        WHERE id = ?
        """, (password_hash, updated_at, user_id))


def update_user_role(
    user_id: str,
    role: str,
    updated_at: str,
):
    allowed_roles = {"user", "developer", "admin"}

    if role not in allowed_roles:
        raise ValueError(f"Invalid role: {role}")

    with auth_db_session() as conn:
        conn.execute("""
        UPDATE users
        SET
            role = ?,
            updated_at = ?
        WHERE id = ?
        """, (role, updated_at, user_id))


def set_user_active_status(
    user_id: str,
    is_active: bool,
    updated_at: str,
):
    with auth_db_session() as conn:
        conn.execute("""
        UPDATE users
        SET
            is_active = ?,
            updated_at = ?
        WHERE id = ?
        """, (1 if is_active else 0, updated_at, user_id))


def update_user_profile(
    user_id: str,
    username: str | None = None,
    full_name: str | None = None,
    updated_at: str | None = None,
):
    with auth_db_session() as conn:
        conn.execute("""
        UPDATE users
        SET
            username = COALESCE(?, username),
            full_name = COALESCE(?, full_name),
            updated_at = COALESCE(?, updated_at)
        WHERE id = ?
        """, (username, full_name, updated_at, user_id))


def list_users(
    role: str | None = None,
    is_active: bool | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    query = """
    SELECT *
    FROM users
    WHERE 1 = 1
    """

    params: list[Any] = []

    if role is not None:
        query += " AND role = ?"
        params.append(role)

    if is_active is not None:
        query += " AND is_active = ?"
        params.append(1 if is_active else 0)

    query += """
    ORDER BY created_at DESC
    LIMIT ?
    """

    params.append(limit)

    with auth_db_session() as conn:
        rows = conn.execute(query, params).fetchall()

        return [_row_to_dict(row) for row in rows]

