from __future__ import annotations

from app.database.db import db_session


def migrate() -> None:
    with db_session() as conn:
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(meal_items)").fetchall()
        }
        if "volume_confidence" not in columns:
            conn.execute("ALTER TABLE meal_items ADD COLUMN volume_confidence REAL")
        if "volume_status" not in columns:
            conn.execute("ALTER TABLE meal_items ADD COLUMN volume_status TEXT")
        if "volume_error_code" not in columns:
            conn.execute("ALTER TABLE meal_items ADD COLUMN volume_error_code TEXT")


if __name__ == "__main__":
    migrate()
