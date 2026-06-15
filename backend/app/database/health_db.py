from pathlib import Path
from contextlib import contextmanager
import sqlite3
import logging


logger = logging.getLogger(__name__)


# ============================================================
# Health DB Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HEALTH_DB_DIR = PROJECT_ROOT / "data" / "db"
HEALTH_DB_DIR.mkdir(parents=True, exist_ok=True)

HEALTH_DB_PATH = HEALTH_DB_DIR / "health_data.db"


# ============================================================
# Connection / Session
# ============================================================

def get_health_connection() -> sqlite3.Connection:
    """
    Create SQLite connection for sensitive health data.
    """

    conn = sqlite3.connect(HEALTH_DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")

    return conn


@contextmanager
def health_db_session():
    """
    Health database transaction context manager.
    """

    conn = get_health_connection()

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Health database transaction failed")
        raise

    finally:
        conn.close()


# ============================================================
# Init Health DB
# ============================================================

def init_health_db():
    """
    Initialize health_data.db schema.

    Future APIs over this database must require login and strict owner checks.
    """

    with health_db_session() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS health_profiles (
            id TEXT PRIMARY KEY,

            user_id TEXT NOT NULL UNIQUE,

            sex TEXT,
            birth_date TEXT,
            height_cm REAL,
            activity_level TEXT,
            dietary_preference TEXT,

            created_at TEXT NOT NULL,
            updated_at TEXT
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS body_metrics (
            id TEXT PRIMARY KEY,

            user_id TEXT NOT NULL,

            weight_kg REAL,
            body_fat_percent REAL,
            muscle_mass_kg REAL,

            measured_at TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS health_goals (
            id TEXT PRIMARY KEY,

            user_id TEXT NOT NULL,

            goal_type TEXT NOT NULL,
            target_calories REAL,
            target_protein_g REAL,
            target_carbs_g REAL,
            target_fat_g REAL,

            start_date TEXT,
            end_date TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,

            created_at TEXT NOT NULL,
            updated_at TEXT
        )
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_health_profiles_user_id
        ON health_profiles(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_body_metrics_user_id
        ON body_metrics(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_body_metrics_measured_at
        ON body_metrics(measured_at)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_health_goals_user_id
        ON health_goals(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_health_goals_is_active
        ON health_goals(is_active)
        """)

    logger.info("Health database initialized successfully: %s", HEALTH_DB_PATH)
