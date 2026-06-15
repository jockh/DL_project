"""
Deprecated migration placeholder.

The current architecture uses auth.db as the only source of truth for users.
Do not migrate auth.db back to user_account.db.
"""


def main() -> int:
    print(
        "Deprecated: auth.db is the canonical users database. "
        "No migration to user_account.db was performed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
