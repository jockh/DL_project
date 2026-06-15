from pathlib import Path
from contextlib import contextmanager
from typing import Any
import sqlite3
import logging
import json


logger = logging.getLogger(__name__)


# ============================================================
# Project / DB Path
# ============================================================
# backend/app/database/db.py
# parents[0] = database
# parents[1] = app
# parents[2] = backend
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_DIR = PROJECT_ROOT / "data" / "db"
DB_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DB_DIR / "food_app.db"


# ============================================================
# Connection / Session
# ============================================================

def get_connection() -> sqlite3.Connection:
    """
    Create SQLite connection.

    Notes:
    - row_factory allows rows to be converted into dict.
    - foreign_keys enables FK constraints.
    - WAL improves local read/write concurrency.
    """

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")

    return conn


@contextmanager
def db_session():
    """
    Database transaction context manager.
    """

    conn = get_connection()

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Database transaction failed")
        raise

    finally:
        conn.close()


# ============================================================
# JSON Helpers
# ============================================================

def _json_dumps(value: Any) -> str | None:
    """
    Store dict/list as JSON string.
    """

    if value is None:
        return None

    return json.dumps(value, ensure_ascii=False)


def _json_loads(value: str | None) -> Any:
    """
    Load JSON string from DB.
    """

    if value is None:
        return None

    try:
        return json.loads(value)
    except Exception:
        return value


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """
    Convert sqlite row to dict.
    """

    if row is None:
        return None

    return dict(row)


def _decode_inference_result_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """
    Convert inference_results row into API-friendly dict.

    inference_results:
    - one job
    - one row
    - full pipeline/debug output stored as JSON
    """

    if row is None:
        return None

    data = dict(row)

    data["summary"] = _json_loads(data.get("summary_json"))
    data["detections"] = _json_loads(data.get("detections_json"))
    data["crops"] = _json_loads(data.get("crops_json"))
    data["skipped_crops"] = _json_loads(data.get("skipped_crops_json"))
    data["classifications"] = _json_loads(data.get("classifications_json"))
    data["raw"] = _json_loads(data.get("raw_json"))

    data.pop("summary_json", None)
    data.pop("detections_json", None)
    data.pop("crops_json", None)
    data.pop("skipped_crops_json", None)
    data.pop("classifications_json", None)
    data.pop("raw_json", None)

    return data


def _decode_food_result_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """
    Convert food_results row into API-friendly dict.

    food_results:
    - one job
    - one row
    - summary + items stored as compact JSON for user display
    """

    if row is None:
        return None

    data = dict(row)

    data["summary"] = _json_loads(data.get("summary_json"))
    data["items"] = _json_loads(data.get("items_json"))

    data.pop("summary_json", None)
    data.pop("items_json", None)

    return data


def _decode_job_event_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """
    Convert job_events row into API-friendly dict.
    """

    if row is None:
        return None

    data = dict(row)
    data["metadata"] = _json_loads(data.get("metadata_json"))
    data.pop("metadata_json", None)

    return data


# ============================================================
# Migration Helpers
# ============================================================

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


def _column_is_not_null(conn: sqlite3.Connection, table_name: str, column_name: str) -> bool:
    if not _table_exists(conn, table_name):
        return False

    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    for row in rows:
        if row["name"] == column_name:
            return bool(row["notnull"])

    return False


def _add_column_if_missing(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_type: str,
):
    """
    Add column if it does not exist.

    SQLite ALTER TABLE supports ADD COLUMN.
    """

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


def _has_user_foreign_key(conn: sqlite3.Connection, table_name: str) -> bool:
    if not _table_exists(conn, table_name):
        return False

    rows = conn.execute(f"PRAGMA foreign_key_list({table_name})").fetchall()
    return any(row["table"] == "users" for row in rows)


def _rebuild_table(
    conn: sqlite3.Connection,
    table_name: str,
    create_sql: str,
):
    backup_name = f"{table_name}_old_user_fk"
    temp_name = f"{table_name}_new"

    old_columns = _table_columns(conn, table_name)

    conn.execute(f"DROP TABLE IF EXISTS {temp_name}")
    conn.execute(create_sql.replace(table_name, temp_name, 1))

    new_columns = _table_columns(conn, temp_name)
    copy_columns = [
        column
        for column in old_columns
        if column in new_columns
    ]

    if copy_columns:
        columns_sql = ", ".join(copy_columns)
        conn.execute(f"""
        INSERT INTO {temp_name} ({columns_sql})
        SELECT {columns_sql}
        FROM {table_name}
        """)

    conn.execute(f"DROP TABLE IF EXISTS {backup_name}")
    conn.execute(f"ALTER TABLE {table_name} RENAME TO {backup_name}")
    conn.execute(f"ALTER TABLE {temp_name} RENAME TO {table_name}")
    conn.execute(f"DROP TABLE IF EXISTS {backup_name}")

    logger.info("Rebuilt %s without users foreign key.", table_name)


def _remove_user_foreign_keys(conn: sqlite3.Connection):
    """
    Existing main DB files may still have FK constraints to users.

    Users now live in auth_db.py, and SQLite cannot enforce foreign keys
    across separate database files. Keep user_id as a plain ownership column.
    """

    table_sql = {
        "images": """
        CREATE TABLE IF NOT EXISTS images (
            id TEXT PRIMARY KEY,

            user_id TEXT,

            original_filename TEXT NOT NULL,
            storage_path TEXT NOT NULL,
            content_type TEXT NOT NULL,
            original_content_type TEXT,

            file_hash TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            width INTEGER,
            height INTEGER,

            created_at TEXT NOT NULL
        )
        """,
        "inference_jobs": """
        CREATE TABLE IF NOT EXISTS inference_jobs (
            id TEXT PRIMARY KEY,

            user_id TEXT,
            image_id TEXT NOT NULL,

            status TEXT NOT NULL DEFAULT 'queued',
            error_message TEXT,
            request_ip TEXT,
            user_agent TEXT,
            queue_backend TEXT,
            queue_job_id TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            retry_of_job_id TEXT,
            inference_duration_ms REAL,

            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,

            FOREIGN KEY (image_id) REFERENCES images(id)
        )
        """,
        "inference_results": """
        CREATE TABLE IF NOT EXISTS inference_results (
            id TEXT PRIMARY KEY,

            job_id TEXT NOT NULL UNIQUE,
            user_id TEXT,
            image_id TEXT NOT NULL,

            summary_json TEXT,
            detections_json TEXT,
            crops_json TEXT,
            skipped_crops_json TEXT,
            classifications_json TEXT,
            raw_json TEXT,

            created_at TEXT NOT NULL,

            FOREIGN KEY (job_id) REFERENCES inference_jobs(id),
            FOREIGN KEY (image_id) REFERENCES images(id)
        )
        """,
        "food_results": """
        CREATE TABLE IF NOT EXISTS food_results (
            id TEXT PRIMARY KEY,

            job_id TEXT NOT NULL UNIQUE,
            user_id TEXT,
            image_id TEXT NOT NULL,

            summary_json TEXT,
            items_json TEXT,

            created_at TEXT NOT NULL,
            updated_at TEXT,

            FOREIGN KEY (job_id) REFERENCES inference_jobs(id),
            FOREIGN KEY (image_id) REFERENCES images(id)
        )
        """,
    }

    tables_to_rebuild = [
        table_name
        for table_name in table_sql
        if _has_user_foreign_key(conn, table_name)
    ]

    if not tables_to_rebuild:
        return

    conn.execute("PRAGMA foreign_keys = OFF")

    try:
        for table_name in tables_to_rebuild:
            _rebuild_table(conn, table_name, table_sql[table_name])

    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def _ensure_food_results_schema(conn: sqlite3.Connection):
    """
    Ensure food_results is the compact one-row-per-job table.

    Old table design:
    - one crop = one row
    - columns: food_name, confidence, bbox_x1...

    New table design:
    - one job = one row
    - columns: summary_json, items_json

    If old incompatible food_results table exists, rename it to:
    - food_results_legacy
    """

    if not _table_exists(conn, "food_results"):
        return

    columns = _table_columns(conn, "food_results")

    new_schema_columns = {
        "id",
        "job_id",
        "image_id",
        "summary_json",
        "items_json",
        "created_at",
        "updated_at",
    }

    if new_schema_columns.issubset(columns):
        return

    legacy_name = "food_results_legacy"

    if not _table_exists(conn, legacy_name):
        conn.execute("""
        ALTER TABLE food_results
        RENAME TO food_results_legacy
        """)
        logger.warning(
            "Old food_results table renamed to food_results_legacy."
        )
    else:
        conn.execute("DROP TABLE IF EXISTS food_results")
        logger.warning(
            "Dropped incompatible old food_results table because food_results_legacy already exists."
        )


def _ensure_job_events_schema(conn: sqlite3.Connection):
    """
    Allow system/admin lifecycle events that are not tied to one inference job.
    """

    if not _table_exists(conn, "job_events"):
        return

    if not _column_is_not_null(conn, "job_events", "job_id"):
        return

    create_sql = """
    CREATE TABLE IF NOT EXISTS job_events (
        id TEXT PRIMARY KEY,

        job_id TEXT,
        user_id TEXT,

        event_type TEXT NOT NULL,
        message TEXT,
        metadata_json TEXT,

        created_at TEXT NOT NULL,

        FOREIGN KEY (job_id) REFERENCES inference_jobs(id)
    )
    """
    _rebuild_table(conn, "job_events", create_sql)
    logger.info("Rebuilt job_events with nullable job_id for system events.")


def init_meal_history_schema(conn: sqlite3.Connection) -> None:
    """
    Create meal history tables.

    users live in auth.db, while this database is food_app.db. SQLite cannot
    enforce cross-database foreign keys reliably here, so meals.user_id is kept
    as the owner id and every query must filter by it. job_id and image_id can
    reference tables in this same database.
    """

    conn.execute("""
    CREATE TABLE IF NOT EXISTS meals (
        id TEXT PRIMARY KEY,

        user_id TEXT NOT NULL,
        job_id TEXT NOT NULL UNIQUE,
        image_id TEXT NOT NULL,

        meal_date TEXT NOT NULL,
        meal_number INTEGER NOT NULL,
        meal_type TEXT,
        recorded_at TEXT NOT NULL,

        total_calories_kcal REAL NOT NULL DEFAULT 0 CHECK(total_calories_kcal >= 0),
        total_weight_g REAL NOT NULL DEFAULT 0 CHECK(total_weight_g >= 0),
        calories_min_kcal REAL NOT NULL DEFAULT 0 CHECK(calories_min_kcal >= 0),
        calories_max_kcal REAL NOT NULL DEFAULT 0 CHECK(calories_max_kcal >= 0),

        total_protein_g REAL NOT NULL DEFAULT 0 CHECK(total_protein_g >= 0),
        total_fat_g REAL NOT NULL DEFAULT 0 CHECK(total_fat_g >= 0),
        total_carbohydrate_g REAL NOT NULL DEFAULT 0 CHECK(total_carbohydrate_g >= 0),

        meal_summary TEXT,
        nutritional_summary TEXT,
        balance_level TEXT,

        positive_aspects_json TEXT,
        main_concerns_json TEXT,
        recommendations_json TEXT,
        disclaimer TEXT,

        nutrition_status TEXT NOT NULL DEFAULT 'pending',
        nutrition_method TEXT,

        created_at TEXT NOT NULL,
        updated_at TEXT,

        UNIQUE(user_id, meal_date, meal_number),
        FOREIGN KEY (job_id) REFERENCES inference_jobs(id),
        FOREIGN KEY (image_id) REFERENCES images(id)
    )
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS meal_items (
        id TEXT PRIMARY KEY,
        meal_id TEXT NOT NULL,
        detection_index INTEGER NOT NULL,

        food_name TEXT NOT NULL,
        display_name TEXT,
        decision_status TEXT,
        recognition_confidence REAL,

        estimated_area_cm2 REAL CHECK(estimated_area_cm2 IS NULL OR estimated_area_cm2 >= 0),
        area_method TEXT,
        area_status TEXT,
        estimated_volume_cm3 REAL CHECK(estimated_volume_cm3 IS NULL OR estimated_volume_cm3 >= 0),
        volume_min_cm3 REAL CHECK(volume_min_cm3 IS NULL OR volume_min_cm3 >= 0),
        volume_max_cm3 REAL CHECK(volume_max_cm3 IS NULL OR volume_max_cm3 >= 0),
        volume_confidence REAL CHECK(volume_confidence IS NULL OR (volume_confidence >= 0 AND volume_confidence <= 1)),
        volume_status TEXT,
        volume_error_code TEXT,

        estimated_weight_g REAL CHECK(estimated_weight_g IS NULL OR estimated_weight_g >= 0),
        weight_min_g REAL CHECK(weight_min_g IS NULL OR weight_min_g >= 0),
        weight_max_g REAL CHECK(weight_max_g IS NULL OR weight_max_g >= 0),

        preparation TEXT,

        calories_kcal REAL NOT NULL DEFAULT 0 CHECK(calories_kcal >= 0),
        calories_min_kcal REAL NOT NULL DEFAULT 0 CHECK(calories_min_kcal >= 0),
        calories_max_kcal REAL NOT NULL DEFAULT 0 CHECK(calories_max_kcal >= 0),

        protein_g REAL NOT NULL DEFAULT 0 CHECK(protein_g >= 0),
        fat_g REAL NOT NULL DEFAULT 0 CHECK(fat_g >= 0),
        carbohydrate_g REAL NOT NULL DEFAULT 0 CHECK(carbohydrate_g >= 0),

        nutrition_confidence REAL,
        assumptions_json TEXT,

        include_in_total INTEGER NOT NULL DEFAULT 1,
        exclusion_reason TEXT,

        created_at TEXT NOT NULL,
        updated_at TEXT,

        UNIQUE(meal_id, detection_index),
        FOREIGN KEY (meal_id) REFERENCES meals(id) ON DELETE CASCADE
    )
    """)

    conn.execute("""
    CREATE INDEX IF NOT EXISTS idx_meals_user_date
    ON meals(user_id, meal_date)
    """)
    conn.execute("""
    CREATE INDEX IF NOT EXISTS idx_meals_user_recorded_at
    ON meals(user_id, recorded_at)
    """)
    conn.execute("""
    CREATE INDEX IF NOT EXISTS idx_meals_job_id
    ON meals(job_id)
    """)
    conn.execute("""
    CREATE INDEX IF NOT EXISTS idx_meals_image_id
    ON meals(image_id)
    """)
    conn.execute("""
    CREATE INDEX IF NOT EXISTS idx_meal_items_meal_id
    ON meal_items(meal_id)
    """)
    conn.execute("""
    CREATE INDEX IF NOT EXISTS idx_meal_items_food_name
    ON meal_items(food_name)
    """)

    _add_column_if_missing(conn, "meal_items", "volume_confidence", "REAL")
    _add_column_if_missing(conn, "meal_items", "volume_status", "TEXT")
    _add_column_if_missing(conn, "meal_items", "volume_error_code", "TEXT")
    _add_column_if_missing(conn, "meal_items", "area_method", "TEXT")
    _add_column_if_missing(conn, "meal_items", "area_status", "TEXT")
    _add_column_if_missing(conn, "meals", "total_weight_g", "REAL NOT NULL DEFAULT 0")


# ============================================================
# Init DB
# ============================================================

def init_db():
    """
    Initialize database tables and indexes.
    Safe to call repeatedly at app startup.
    """

    with db_session() as conn:
        _remove_user_foreign_keys(conn)
        _ensure_job_events_schema(conn)

        # ------------------------------
        # Uploaded images
        # user_id links image ownership.
        # ------------------------------
        conn.execute("""
        CREATE TABLE IF NOT EXISTS images (
            id TEXT PRIMARY KEY,

            user_id TEXT,

            original_filename TEXT NOT NULL,
            storage_path TEXT NOT NULL,
            content_type TEXT NOT NULL,
            original_content_type TEXT,

            file_hash TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            width INTEGER,
            height INTEGER,

            created_at TEXT NOT NULL
        )
        """)

        # ------------------------------
        # Inference jobs
        # One job means one inference execution.
        # user_id links job ownership.
        # ------------------------------
        conn.execute("""
        CREATE TABLE IF NOT EXISTS inference_jobs (
            id TEXT PRIMARY KEY,

            user_id TEXT,
            image_id TEXT NOT NULL,

            status TEXT NOT NULL DEFAULT 'queued',
            error_message TEXT,
            request_ip TEXT,
            user_agent TEXT,
            queue_backend TEXT,
            queue_job_id TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            retry_of_job_id TEXT,
            inference_duration_ms REAL,

            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,

            FOREIGN KEY (image_id) REFERENCES images(id)
        )
        """)

        # ------------------------------
        # Inference results
        # Full engineering/debug result.
        # One job stores exactly one result row.
        # ------------------------------
        conn.execute("""
        CREATE TABLE IF NOT EXISTS inference_results (
            id TEXT PRIMARY KEY,

            job_id TEXT NOT NULL UNIQUE,
            user_id TEXT,
            image_id TEXT NOT NULL,

            summary_json TEXT,
            detections_json TEXT,
            crops_json TEXT,
            skipped_crops_json TEXT,
            classifications_json TEXT,
            raw_json TEXT,

            created_at TEXT NOT NULL,

            FOREIGN KEY (job_id) REFERENCES inference_jobs(id),
            FOREIGN KEY (image_id) REFERENCES images(id)
        )
        """)

        # ------------------------------
        # Handle old food_results table before creating new one.
        # ------------------------------
        _ensure_food_results_schema(conn)

        # ------------------------------
        # Food results
        # User-facing compact result.
        # One job stores exactly one compact result row.
        # ------------------------------
        conn.execute("""
        CREATE TABLE IF NOT EXISTS food_results (
            id TEXT PRIMARY KEY,

            job_id TEXT NOT NULL UNIQUE,
            user_id TEXT,
            image_id TEXT NOT NULL,

            summary_json TEXT,
            items_json TEXT,

            created_at TEXT NOT NULL,
            updated_at TEXT,

            FOREIGN KEY (job_id) REFERENCES inference_jobs(id),
            FOREIGN KEY (image_id) REFERENCES images(id)
        )
        """)

        # ------------------------------
        # Job events
        # Lightweight lifecycle log for inference jobs.
        # ------------------------------
        conn.execute("""
        CREATE TABLE IF NOT EXISTS job_events (
            id TEXT PRIMARY KEY,

            job_id TEXT,
            user_id TEXT,

            event_type TEXT NOT NULL,
            message TEXT,
            metadata_json TEXT,

            created_at TEXT NOT NULL,

            FOREIGN KEY (job_id) REFERENCES inference_jobs(id)
        )
        """)

        init_meal_history_schema(conn)

        # ------------------------------
        # Migrations for ownership columns
        # ------------------------------
        ownership_columns = {
            "images": {
                "user_id": "TEXT",
            },
            "inference_jobs": {
                "user_id": "TEXT",
            },
            "inference_results": {
                "user_id": "TEXT",
            },
            "food_results": {
                "user_id": "TEXT",
            },
        }

        for table_name, columns in ownership_columns.items():
            for column_name, column_type in columns.items():
                _add_column_if_missing(
                    conn,
                    table_name=table_name,
                    column_name=column_name,
                    column_type=column_type,
                )

        # ------------------------------
        # Migrations for request metadata on jobs
        # ------------------------------
        job_columns = {
            "request_ip": "TEXT",
            "user_agent": "TEXT",
            "queue_backend": "TEXT",
            "queue_job_id": "TEXT",
            "cancel_requested": "INTEGER NOT NULL DEFAULT 0",
            "retry_of_job_id": "TEXT",
            "inference_duration_ms": "REAL",
        }

        for column_name, column_type in job_columns.items():
            _add_column_if_missing(
                conn,
                table_name="inference_jobs",
                column_name=column_name,
                column_type=column_type,
            )

        # ------------------------------
        # Migrations for inference_results
        # ------------------------------
        inference_result_columns = {
            "summary_json": "TEXT",
            "detections_json": "TEXT",
            "crops_json": "TEXT",
            "skipped_crops_json": "TEXT",
            "classifications_json": "TEXT",
            "raw_json": "TEXT",
        }

        for column_name, column_type in inference_result_columns.items():
            _add_column_if_missing(
                conn,
                table_name="inference_results",
                column_name=column_name,
                column_type=column_type,
            )

        # ------------------------------
        # Migrations for compact food_results
        # ------------------------------
        food_result_columns = {
            "image_id": "TEXT",
            "summary_json": "TEXT",
            "items_json": "TEXT",
            "updated_at": "TEXT",
        }

        for column_name, column_type in food_result_columns.items():
            _add_column_if_missing(
                conn,
                table_name="food_results",
                column_name=column_name,
                column_type=column_type,
            )

        # ------------------------------
        # Indexes: images
        # ------------------------------
        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_images_hash
        ON images(file_hash)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_images_user_id
        ON images(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_images_created_at
        ON images(created_at)
        """)

        # ------------------------------
        # Indexes: jobs
        # ------------------------------
        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_jobs_image_id
        ON inference_jobs(image_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_jobs_user_id
        ON inference_jobs(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_jobs_status
        ON inference_jobs(status)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_jobs_created_at
        ON inference_jobs(created_at)
        """)

        # ------------------------------
        # Indexes: inference_results
        # ------------------------------
        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_inference_results_job_id
        ON inference_results(job_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_inference_results_user_id
        ON inference_results(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_inference_results_image_id
        ON inference_results(image_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_inference_results_created_at
        ON inference_results(created_at)
        """)

        # ------------------------------
        # Indexes: food_results
        # ------------------------------
        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_food_results_job_id
        ON food_results(job_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_food_results_user_id
        ON food_results(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_food_results_image_id
        ON food_results(image_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_food_results_created_at
        ON food_results(created_at)
        """)

        # ------------------------------
        # Indexes: job_events
        # ------------------------------
        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_job_events_job_id
        ON job_events(job_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_job_events_user_id
        ON job_events(user_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_job_events_event_type
        ON job_events(event_type)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_job_events_created_at
        ON job_events(created_at)
        """)

    logger.info("Database initialized successfully: %s", DB_PATH)


# ============================================================
# Images
# ============================================================

def insert_image(image_data: dict[str, Any]):
    """
    Insert uploaded image metadata.

    user_id:
    - required after login integration
    - nullable for legacy old rows
    """

    with db_session() as conn:
        conn.execute("""
        INSERT INTO images (
            id,
            user_id,
            original_filename,
            storage_path,
            content_type,
            original_content_type,
            file_hash,
            file_size,
            width,
            height,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            image_data["id"],
            image_data.get("user_id"),
            image_data["original_filename"],
            image_data["storage_path"],
            image_data["content_type"],
            image_data.get("original_content_type"),
            image_data["file_hash"],
            image_data["file_size"],
            image_data.get("width"),
            image_data.get("height"),
            image_data["created_at"],
        ))


def get_image_by_id(image_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM images
        WHERE id = ?
        """, (image_id,)).fetchone()

        return _row_to_dict(row)


def get_image_by_hash(file_hash: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM images
        WHERE file_hash = ?
        """, (file_hash,)).fetchone()

        return _row_to_dict(row)


def get_images_by_user_id(
    user_id: str,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """
    Get uploaded images owned by a user.
    """

    with db_session() as conn:
        rows = conn.execute("""
        SELECT *
        FROM images
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT ?
        """, (
            user_id,
            limit,
        )).fetchall()

        return [_row_to_dict(row) for row in rows]


# ============================================================
# Inference Jobs
# ============================================================

def create_inference_job(job_data: dict[str, Any]):
    """
    Create inference job.

    user_id:
    - owner of this job
    """

    with db_session() as conn:
        conn.execute("""
        INSERT INTO inference_jobs (
            id,
            user_id,
            image_id,
            status,
            request_ip,
            user_agent,
            queue_backend,
            queue_job_id,
            cancel_requested,
            retry_of_job_id,
            inference_duration_ms,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            job_data["id"],
            job_data.get("user_id"),
            job_data["image_id"],
            job_data.get("status", "queued"),
            job_data.get("request_ip"),
            job_data.get("user_agent"),
            job_data.get("queue_backend"),
            job_data.get("queue_job_id"),
            1 if job_data.get("cancel_requested") else 0,
            job_data.get("retry_of_job_id"),
            job_data.get("inference_duration_ms"),
            job_data["created_at"],
        ))


def update_job_status(
    job_id: str,
    status: str,
    error_message: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
):
    """
    Update inference job status.
    """

    with db_session() as conn:
        conn.execute("""
        UPDATE inference_jobs
        SET
            status = ?,
            error_message = COALESCE(?, error_message),
            started_at = COALESCE(?, started_at),
            finished_at = COALESCE(?, finished_at)
        WHERE id = ?
        """, (
            status,
            error_message,
            started_at,
            finished_at,
            job_id,
        ))


def get_inference_job(job_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM inference_jobs
        WHERE id = ?
        """, (job_id,)).fetchone()

        return _row_to_dict(row)


def get_latest_job_by_image_id(image_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM inference_jobs
        WHERE image_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """, (image_id,)).fetchone()

        return _row_to_dict(row)


def get_jobs_by_user_id(
    user_id: str,
    *,
    limit: int = 100,
    offset: int = 0,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """
    Get inference jobs owned by a user.
    """

    query = """
    SELECT *
    FROM inference_jobs
    WHERE user_id = ?
    """
    params: list[Any] = [user_id]

    if status is not None:
        query += " AND status = ?"
        params.append(status)

    query += """
    ORDER BY created_at DESC
    LIMIT ?
    OFFSET ?
    """
    params.extend([limit, offset])

    with db_session() as conn:
        rows = conn.execute(query, params).fetchall()

        return [_row_to_dict(row) for row in rows]


def count_jobs_by_user_id_since(user_id: str, since_time: str) -> int:
    """
    Count all jobs created by one user since an ISO timestamp.
    """

    return count_recent_jobs_by_user_id(user_id, since_time)


def mark_job_cancel_requested(job_id: str):
    """
    Mark a running job as having a soft cancel request.
    """

    with db_session() as conn:
        conn.execute("""
        UPDATE inference_jobs
        SET cancel_requested = 1
        WHERE id = ?
        """, (job_id,))


def update_job_queue_info(
    job_id: str,
    queue_backend: str | None,
    queue_job_id: str | None,
):
    """
    Store queue backend metadata for an inference job.
    """

    with db_session() as conn:
        conn.execute("""
        UPDATE inference_jobs
        SET
            queue_backend = ?,
            queue_job_id = ?
        WHERE id = ?
        """, (
            queue_backend,
            queue_job_id,
            job_id,
        ))


def update_job_duration(job_id: str, inference_duration_ms: float):
    """
    Store measured inference duration for a completed or failed job.
    """

    with db_session() as conn:
        conn.execute("""
        UPDATE inference_jobs
        SET inference_duration_ms = ?
        WHERE id = ?
        """, (
            inference_duration_ms,
            job_id,
        ))


def count_active_jobs_by_user_id(user_id: str) -> int:
    """
    Count queued/processing jobs for one user.
    """

    with db_session() as conn:
        row = conn.execute("""
        SELECT COUNT(*) AS count
        FROM inference_jobs
        WHERE user_id = ?
          AND status IN ('queued', 'processing')
        """, (user_id,)).fetchone()

        return int(row["count"] if row is not None else 0)


def count_recent_jobs_by_user_id(user_id: str, since_time: str) -> int:
    """
    Count jobs created by one user since an ISO timestamp.
    """

    with db_session() as conn:
        row = conn.execute("""
        SELECT COUNT(*) AS count
        FROM inference_jobs
        WHERE user_id = ?
          AND created_at >= ?
        """, (
            user_id,
            since_time,
        )).fetchone()

        return int(row["count"] if row is not None else 0)


# ============================================================
# Inference Results
# Full engineering/debug result
# ============================================================

def insert_inference_result(result_data: dict[str, Any]):
    """
    Insert one full result row for one inference job.

    One job should have only one row in inference_results.
    """

    with db_session() as conn:
        conn.execute("""
        INSERT INTO inference_results (
            id,
            job_id,
            user_id,
            image_id,
            summary_json,
            detections_json,
            crops_json,
            skipped_crops_json,
            classifications_json,
            raw_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result_data["id"],
            result_data["job_id"],
            result_data.get("user_id"),
            result_data["image_id"],
            _json_dumps(result_data.get("summary")),
            _json_dumps(result_data.get("detections")),
            _json_dumps(result_data.get("crops")),
            _json_dumps(result_data.get("skipped_crops")),
            _json_dumps(result_data.get("classifications")),
            _json_dumps(result_data.get("raw")),
            result_data["created_at"],
        ))


def upsert_inference_result(result_data: dict[str, Any]):
    """
    Insert or update full inference result.

    One job = one full engineering/debug result row.
    """

    with db_session() as conn:
        conn.execute("""
        INSERT INTO inference_results (
            id,
            job_id,
            user_id,
            image_id,
            summary_json,
            detections_json,
            crops_json,
            skipped_crops_json,
            classifications_json,
            raw_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(job_id) DO UPDATE SET
            user_id = excluded.user_id,
            image_id = excluded.image_id,
            summary_json = excluded.summary_json,
            detections_json = excluded.detections_json,
            crops_json = excluded.crops_json,
            skipped_crops_json = excluded.skipped_crops_json,
            classifications_json = excluded.classifications_json,
            raw_json = excluded.raw_json,
            created_at = excluded.created_at
        """, (
            result_data["id"],
            result_data["job_id"],
            result_data.get("user_id"),
            result_data["image_id"],
            _json_dumps(result_data.get("summary")),
            _json_dumps(result_data.get("detections")),
            _json_dumps(result_data.get("crops")),
            _json_dumps(result_data.get("skipped_crops")),
            _json_dumps(result_data.get("classifications")),
            _json_dumps(result_data.get("raw")),
            result_data["created_at"],
        ))


def get_inference_result_by_job_id(job_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM inference_results
        WHERE job_id = ?
        """, (job_id,)).fetchone()

        return _decode_inference_result_row(row)


def get_inference_results_by_image_id(image_id: str) -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("""
        SELECT *
        FROM inference_results
        WHERE image_id = ?
        ORDER BY created_at DESC
        """, (image_id,)).fetchall()

        return [
            _decode_inference_result_row(row)
            for row in rows
        ]


def get_latest_inference_result_by_image_id(image_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM inference_results
        WHERE image_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """, (image_id,)).fetchone()

        return _decode_inference_result_row(row)


def get_inference_results_by_user_id(
    user_id: str,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """
    Get full inference results owned by a user.
    """

    with db_session() as conn:
        rows = conn.execute("""
        SELECT *
        FROM inference_results
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT ?
        """, (
            user_id,
            limit,
        )).fetchall()

        return [
            _decode_inference_result_row(row)
            for row in rows
        ]


# ============================================================
# Food Results
# User-facing compact result
# One job = one row
# ============================================================

def upsert_food_result(result_data: dict[str, Any]):
    """
    Insert or update one user-facing compact food result row.

    food_results:
    - one job
    - one row
    - summary_json contains counts
    - items_json contains display-ready food items
    """

    with db_session() as conn:
        conn.execute("""
        INSERT INTO food_results (
            id,
            job_id,
            user_id,
            image_id,
            summary_json,
            items_json,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(job_id) DO UPDATE SET
            user_id = excluded.user_id,
            image_id = excluded.image_id,
            summary_json = excluded.summary_json,
            items_json = excluded.items_json,
            updated_at = excluded.updated_at
        """, (
            result_data["id"],
            result_data["job_id"],
            result_data.get("user_id"),
            result_data["image_id"],
            _json_dumps(result_data.get("summary")),
            _json_dumps(result_data.get("items")),
            result_data["created_at"],
            result_data.get("updated_at"),
        ))


def get_food_result_by_job_id(job_id: str) -> dict[str, Any] | None:
    """
    Get one user-facing compact food result by job_id.
    """

    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM food_results
        WHERE job_id = ?
        """, (job_id,)).fetchone()

        return _decode_food_result_row(row)


def get_food_results_by_image_id(image_id: str) -> list[dict[str, Any]]:
    """
    Get all user-facing compact food results for an image.
    """

    with db_session() as conn:
        rows = conn.execute("""
        SELECT *
        FROM food_results
        WHERE image_id = ?
        ORDER BY created_at DESC
        """, (image_id,)).fetchall()

        return [
            _decode_food_result_row(row)
            for row in rows
        ]


def get_latest_food_result_by_image_id(image_id: str) -> dict[str, Any] | None:
    """
    Get latest user-facing compact food result for an image.
    """

    with db_session() as conn:
        row = conn.execute("""
        SELECT *
        FROM food_results
        WHERE image_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """, (image_id,)).fetchone()

        return _decode_food_result_row(row)


def get_food_results_by_user_id(
    user_id: str,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """
    Get compact food results owned by a user.
    """

    with db_session() as conn:
        rows = conn.execute("""
        SELECT *
        FROM food_results
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT ?
        OFFSET ?
        """, (
            user_id,
            limit,
            offset,
        )).fetchall()

        return [
            _decode_food_result_row(row)
            for row in rows
        ]


# ============================================================
# Job Events
# ============================================================

def create_job_event(event_data: dict[str, Any]):
    """
    Append a lifecycle event for an inference job.
    """

    with db_session() as conn:
        conn.execute("""
        INSERT INTO job_events (
            id,
            job_id,
            user_id,
            event_type,
            message,
            metadata_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            event_data["id"],
            event_data.get("job_id"),
            event_data.get("user_id"),
            event_data["event_type"],
            event_data.get("message"),
            _json_dumps(event_data.get("metadata")),
            event_data["created_at"],
        ))


def get_job_events_by_job_id(job_id: str) -> list[dict[str, Any]]:
    """
    Get lifecycle events for one inference job.
    """

    with db_session() as conn:
        rows = conn.execute("""
        SELECT *
        FROM job_events
        WHERE job_id = ?
        ORDER BY created_at ASC
        """, (job_id,)).fetchall()

        return [
            _decode_job_event_row(row)
            for row in rows
        ]


# ============================================================
# Backward Compatibility Aliases
# These prevent old imports from breaking.
# New code should use:
# - upsert_food_result()
# - get_food_result_by_job_id()
# ============================================================

def insert_food_result(result_data: dict[str, Any]):
    """
    Deprecated alias.

    Old code used insert_food_result() per crop.
    New design uses upsert_food_result() per job.
    """

    logger.warning(
        "insert_food_result() is deprecated. "
        "Use upsert_food_result() with one compact result per job."
    )

    upsert_food_result(result_data)


def get_results_by_job_id(job_id: str) -> list[dict[str, Any]]:
    """
    Deprecated compatibility function.

    Old code expected a list.
    New compact food_results returns one row, so this wraps it in a list.
    """

    result = get_food_result_by_job_id(job_id)

    if result is None:
        return []

    return [result]
