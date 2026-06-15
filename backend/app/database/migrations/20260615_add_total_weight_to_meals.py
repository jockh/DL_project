from pathlib import Path
import sys


CURRENT_FILE = Path(__file__).resolve()
BACKEND_ROOT = CURRENT_FILE.parents[3]

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database.db import db_session  # noqa: E402


def upgrade() -> None:
    with db_session() as conn:
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(meals)").fetchall()
        }
        if "total_weight_g" not in columns:
            conn.execute("ALTER TABLE meals ADD COLUMN total_weight_g REAL NOT NULL DEFAULT 0")


def downgrade() -> None:
    # SQLite cannot drop columns safely without rebuilding the table.
    pass


if __name__ == "__main__":
    upgrade()
    print("add total_weight_g to meals migration applied")
