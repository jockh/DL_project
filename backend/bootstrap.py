from datetime import datetime

from app.database.user_account_db import (
    get_user_by_email,
    update_user_role,
)

ADMIN_EMAIL = "admin@example.com"


def main():
    user = get_user_by_email(ADMIN_EMAIL)

    if user is None:
        print("User not found")
        return

    update_user_role(
        user["id"],
        role="admin",
        updated_at=datetime.now().isoformat(),
    )

    print("Updated to admin. Please login again.")


if __name__ == "__main__":
    main()