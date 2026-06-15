from __future__ import annotations

import sqlite3


def upgrade(conn: sqlite3.Connection) -> None:
    columns = {
        row["name"] if hasattr(row, "keys") else row[1]
        for row in conn.execute("PRAGMA table_info(meal_items)").fetchall()
    }
    if "area_method" not in columns:
        conn.execute("ALTER TABLE meal_items ADD COLUMN area_method TEXT")
    if "area_status" not in columns:
        conn.execute("ALTER TABLE meal_items ADD COLUMN area_status TEXT")


def downgrade(conn: sqlite3.Connection) -> None:
    pass
