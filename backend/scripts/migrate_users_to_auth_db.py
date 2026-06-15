from pathlib import Path
import sqlite3


BACKEND_ROOT = Path(__file__).resolve().parents[1]
DATA_DB_DIR = BACKEND_ROOT / "data" / "db"
FOOD_DB_PATH = DATA_DB_DIR / "food_app.db"
AUTH_DB_PATH = DATA_DB_DIR / "auth.db"


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
      AND name = ?
    """, (table_name,)).fetchone()

    return row is not None


def init_auth_users_table(conn: sqlite3.Connection):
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

    conn.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_users_username ON users(username)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_users_role ON users(role)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_users_is_active ON users(is_active)")


def main() -> int:
    if not FOOD_DB_PATH.exists():
        print(f"food_app.db not found: {FOOD_DB_PATH}")
        return 1

    DATA_DB_DIR.mkdir(parents=True, exist_ok=True)

    food_conn = sqlite3.connect(FOOD_DB_PATH)
    food_conn.row_factory = sqlite3.Row

    auth_conn = sqlite3.connect(AUTH_DB_PATH)
    auth_conn.row_factory = sqlite3.Row

    migrated = 0
    skipped = 0

    try:
        if not table_exists(food_conn, "users"):
            print("No legacy users table found in food_app.db.")
            return 0

        init_auth_users_table(auth_conn)

        rows = food_conn.execute("SELECT * FROM users").fetchall()

        for row in rows:
            user = dict(row)
            email = user["email"]

            existing = auth_conn.execute("""
            SELECT id
            FROM users
            WHERE lower(email) = lower(?)
            """, (email,)).fetchone()

            if existing is not None:
                skipped += 1
                continue

            auth_conn.execute("""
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
                user["id"],
                user["email"],
                user.get("username"),
                user.get("full_name"),
                user["password_hash"],
                user.get("role", "user"),
                user.get("is_active", 1),
                user.get("is_verified", 0),
                user["created_at"],
                user.get("updated_at"),
                user.get("last_login_at"),
            ))

            migrated += 1

        auth_conn.commit()

    finally:
        food_conn.close()
        auth_conn.close()

    print(f"migrated={migrated} skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
