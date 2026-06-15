import sqlite3
from pathlib import Path

conn = sqlite3.connect("data/db/food_app.db")
conn.row_factory = sqlite3.Row

rows = conn.execute("SELECT id, storage_path FROM images ORDER BY created_at DESC").fetchall()

for row in rows:
    path = Path(row["storage_path"])
    print("id:", row["id"])
    print("storage_path:", row["storage_path"])
    print("exists:", path.exists())
    print("-" * 50)

conn.close()