from pathlib import Path
from contextlib import contextmanager
from typing import Any
import sqlite3
import logging


logger = logging.getLogger(__name__)


# ============================================================
# Request Log DB Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUEST_LOG_DB_DIR = PROJECT_ROOT / "data" / "db"
REQUEST_LOG_DB_DIR.mkdir(parents=True, exist_ok=True)

REQUEST_LOG_DB_PATH = REQUEST_LOG_DB_DIR / "request_log.db"


# ============================================================
# Connection / Session
# ============================================================

def get_request_log_connection() -> sqlite3.Connection:
    """
    Create SQLite connection for request logging.
    """

    conn = sqlite3.connect(REQUEST_LOG_DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")

    return conn


@contextmanager
def request_log_db_session():
    """
    Request log database transaction context manager.
    """

    conn = get_request_log_connection()

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Request log database transaction failed")
        raise

    finally:
        conn.close()


# ============================================================
# Init Request Log DB
# ============================================================

def init_request_log_db():
    """
    Initialize request_log.db.

    Request logs intentionally store metadata only. Do not store request body,
    passwords, tokens, or other sensitive payloads here.
    """

    with request_log_db_session() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS request_logs (
            id TEXT PRIMARY KEY,

            user_id TEXT,

            method TEXT NOT NULL,
            path TEXT NOT NULL,
            status_code INTEGER,

            ip_address TEXT,
            user_agent TEXT,
            request_id TEXT,
            process_time_ms REAL,

            created_at TEXT NOT NULL
        )
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_request_logs_user_id
        ON request_logs(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_request_logs_ip_address
        ON request_logs(ip_address)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_request_logs_path
        ON request_logs(path)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_request_logs_status_code
        ON request_logs(status_code)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_request_logs_created_at
        ON request_logs(created_at)
        """)

    logger.info("Request log database initialized successfully: %s", REQUEST_LOG_DB_PATH)


# ============================================================
# Request Log CRUD
# ============================================================

def create_request_log(log_data: dict[str, Any]):
    with request_log_db_session() as conn:
        conn.execute("""
        INSERT INTO request_logs (
            id,
            user_id,
            method,
            path,
            status_code,
            ip_address,
            user_agent,
            request_id,
            process_time_ms,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            log_data["id"],
            log_data.get("user_id"),
            log_data["method"],
            log_data["path"],
            log_data.get("status_code"),
            log_data.get("ip_address"),
            log_data.get("user_agent"),
            log_data.get("request_id"),
            log_data.get("process_time_ms"),
            log_data["created_at"],
        ))


def list_request_logs(
    user_id: str | None = None,
    ip_address: str | None = None,
    path: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    query = """
    SELECT *
    FROM request_logs
    WHERE 1 = 1
    """

    params: list[Any] = []

    if user_id is not None:
        query += " AND user_id = ?"
        params.append(user_id)

    if ip_address is not None:
        query += " AND ip_address = ?"
        params.append(ip_address)

    if path is not None:
        query += " AND path = ?"
        params.append(path)

    query += """
    ORDER BY created_at DESC
    LIMIT ?
    """

    params.append(limit)

    with request_log_db_session() as conn:
        rows = conn.execute(query, params).fetchall()

        return [dict(row) for row in rows]
