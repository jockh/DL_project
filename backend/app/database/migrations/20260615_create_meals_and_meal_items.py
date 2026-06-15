from pathlib import Path
import sys


CURRENT_FILE = Path(__file__).resolve()
BACKEND_ROOT = CURRENT_FILE.parents[3]

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database.db import db_session, init_meal_history_schema  # noqa: E402


def upgrade() -> None:
    """Create meals and meal_items tables for nutrition history."""

    with db_session() as conn:
        init_meal_history_schema(conn)


def downgrade() -> None:
    """Drop meal history tables without touching food_results."""

    with db_session() as conn:
        conn.execute("DROP TABLE IF EXISTS meal_items")
        conn.execute("DROP TABLE IF EXISTS meals")


if __name__ == "__main__":
    upgrade()
    print("meal history migration applied")
