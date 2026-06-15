"""
Backward-compatible user account database wrapper.

New code should import user/account functions from app.database.auth_db.
This module intentionally forwards to auth_db so auth.db remains the only
source of truth for users.
"""

from app.database.auth_db import *  # noqa: F401,F403
from app.database.auth_db import AUTH_DB_PATH, init_auth_db


USER_ACCOUNT_DB_PATH = AUTH_DB_PATH
init_user_account_db = init_auth_db
