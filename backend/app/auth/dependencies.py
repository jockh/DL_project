from typing import Callable
from datetime import datetime

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError

from app.auth.security import decode_access_token
from app.database.session_db import get_session_by_id
from app.database.auth_db import get_user_by_id


# ============================================================
# HTTP Bearer Scheme
# ============================================================
# Frontend should send:
#
# Authorization: Bearer <access_token>
#
# auto_error=False:
# - We manually control the error response format.
# ============================================================

bearer_scheme = HTTPBearer(auto_error=False)


def _session_is_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return True

    try:
        return datetime.fromisoformat(expires_at) <= datetime.utcnow()
    except ValueError:
        return True


# ============================================================
# Public User Sanitizer
# ============================================================

def sanitize_user(user: dict) -> dict:
    """
    Remove sensitive fields before returning user data.

    Never expose:
    - password_hash
    """

    return {
        "id": user.get("id"),
        "email": user.get("email"),
        "username": user.get("username"),
        "full_name": user.get("full_name"),
        "role": user.get("role"),
        "is_active": bool(user.get("is_active")),
        "is_verified": bool(user.get("is_verified")),
        "created_at": user.get("created_at"),
        "updated_at": user.get("updated_at"),
        "last_login_at": user.get("last_login_at"),
    }


# ============================================================
# Current User Dependency
# ============================================================

def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict:
    """
    Get current authenticated user from JWT access token.

    Steps:
    1. Read Authorization header.
    2. Decode JWT access token.
    3. Extract user_id from token sub.
    4. Query user from database.
    5. Check whether role in token matches current DB role.
    6. Check user is active.
    7. Return user dict.

    Enterprise rule:
    - If user's role in DB changed after token was issued,
      the old token becomes invalid.
    - User must login again to get a new access token.
    """

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "NotAuthenticated",
                "stage": "auth",
                "message": "Authentication credentials were not provided",
                "hint": "Please login and send Authorization: Bearer <access_token>.",
            },
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    token = credentials.credentials

    try:
        payload = decode_access_token(token)

    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "InvalidAccessToken",
                "stage": "auth",
                "message": "Access token is invalid or expired",
                "hint": "Please login again to get a new access token.",
            },
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    user_id = payload.get("sub")

    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "InvalidTokenPayload",
                "stage": "auth",
                "message": "Token payload does not contain user id",
                "hint": "Please login again.",
            },
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    user = get_user_by_id(str(user_id))

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "UserNotFound",
                "stage": "auth",
                "message": "User referenced by token does not exist",
                "user_id": str(user_id),
                "hint": "The account may have been deleted. Please login again.",
            },
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    # ------------------------------------------------------------
    # Require re-login after role change
    # ------------------------------------------------------------
    # Example:
    # token role = user
    # DB role    = developer
    #
    # This means the user's permission changed after token was issued.
    # The old token should not be trusted anymore.
    # ------------------------------------------------------------

    token_role = payload.get("role")
    current_db_role = user.get("role")

    if token_role != current_db_role:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "RoleChangedPleaseLoginAgain",
                "stage": "auth",
                "message": "User role has changed. Please login again to refresh your access token.",
                "token_role": token_role,
                "current_role": current_db_role,
                "hint": "Logout on the client side, login again, and use the new access token.",
            },
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    session_id = payload.get("sid")

    if session_id is not None:
        session = get_session_by_id(str(session_id))

        if (
            session is None
            or not bool(session.get("is_active"))
            or session.get("revoked_at") is not None
            or _session_is_expired(session.get("expires_at"))
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "error_type": "SessionRevokedPleaseLoginAgain",
                    "stage": "auth",
                    "message": "Session is no longer active. Please login again.",
                    "hint": "The session may have been logged out or revoked.",
                },
                headers={
                    "WWW-Authenticate": "Bearer",
                },
            )

    if not bool(user.get("is_active")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_type": "InactiveUser",
                "stage": "auth",
                "message": "User account is inactive",
                "user_id": user.get("id"),
                "hint": "Please contact administrator.",
            },
        )

    return user


# ============================================================
# Optional Current User
# ============================================================

def get_optional_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict | None:
    """
    Optional authentication.

    Use this for APIs that can work both:
    - logged in
    - anonymous

    If token is missing, invalid, expired, inactive, or role has changed,
    return None instead of raising error.
    """

    if credentials is None:
        return None

    try:
        payload = decode_access_token(credentials.credentials)
        user_id = payload.get("sub")

        if user_id is None:
            return None

        user = get_user_by_id(str(user_id))

        if user is None:
            return None

        token_role = payload.get("role")
        current_db_role = user.get("role")

        if token_role != current_db_role:
            return None

        session_id = payload.get("sid")

        if session_id is not None:
            session = get_session_by_id(str(session_id))

            if (
                session is None
                or not bool(session.get("is_active"))
                or session.get("revoked_at") is not None
                or _session_is_expired(session.get("expires_at"))
            ):
                return None

        if not bool(user.get("is_active")):
            return None

        return user

    except Exception:
        return None


# ============================================================
# Role-Based Access Control
# ============================================================

def require_role(
    allowed_roles: list[str] | set[str],
) -> Callable:
    """
    Require current user to have one of allowed roles.

    Example:
        @router.get("/samples")
        def list_samples(
            current_user: dict = Depends(require_role({"developer", "admin"}))
        ):
            ...

    Roles:
        user
        developer
        admin
    """

    allowed_roles_set = set(allowed_roles)

    def dependency(
        current_user: dict = Depends(get_current_user),
    ) -> dict:
        user_role = current_user.get("role")

        if user_role not in allowed_roles_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_type": "PermissionDenied",
                    "stage": "auth",
                    "message": "You do not have permission to access this resource",
                    "required_roles": sorted(allowed_roles_set),
                    "current_role": user_role,
                    "hint": "This endpoint is restricted by role-based access control.",
                },
            )

        return current_user

    return dependency


def require_developer_or_admin() -> Callable:
    """
    Shortcut for developer tools.

    Use for:
    - Review API
    - Model debug API
    - Internal model monitoring tools
    """

    return require_role({"developer", "admin"})


def require_admin() -> Callable:
    """
    Shortcut for admin-only APIs.

    Use for:
    - User management
    - Role management
    - System configuration
    """

    return require_role({"admin"})


# ============================================================
# Resource Ownership Helper
# ============================================================

def assert_user_can_access_resource(
    *,
    current_user: dict,
    owner_user_id: str | None,
):
    """
    Check resource ownership.

    Rule:
    - admin can access everything
    - normal user can only access own resources

    Future use:
    - images.user_id
    - inference_jobs.user_id
    - food_results.user_id

    For now, if resource table does not have owner_user_id,
    this helper can be used later after adding user_id columns.
    """

    role = current_user.get("role")
    current_user_id = current_user.get("id")

    if role == "admin":
        return

    if owner_user_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_type": "MissingResourceOwner",
                "stage": "auth",
                "message": "Resource owner is missing, access denied",
                "hint": "Add user_id to this resource table for ownership checks.",
            },
        )

    if str(owner_user_id) != str(current_user_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_type": "ResourceAccessDenied",
                "stage": "auth",
                "message": "You can only access your own resource",
                "current_user_id": current_user_id,
                "owner_user_id": owner_user_id,
            },
        )
