"""
Backward-compatible auth DB imports.

New code should import user/account functions from app.database.auth_db.
This module remains only to avoid breaking older imports during migration.
"""

from app.database.auth_db import *  # noqa: F401,F403
