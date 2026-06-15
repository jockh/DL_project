from datetime import datetime, timedelta
from typing import Any
import sqlite3
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, EmailStr, Field

from app.auth.dependencies import get_current_user, sanitize_user
from app.auth.security import (
    REFRESH_TOKEN_EXPIRE_DAYS,
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_token,
    rehash_password_if_needed,
    verify_password,
)
from app.database.session_db import (
    create_login_attempt,
    create_refresh_token,
    create_session,
    get_refresh_token_by_hash,
    get_session_by_id,
    list_user_sessions,
    revoke_all_user_refresh_tokens,
    revoke_all_user_sessions,
    revoke_refresh_token,
    revoke_refresh_tokens_by_session_id,
    revoke_session,
    update_refresh_token_last_used,
)
from app.database.auth_db import (
    create_user,
    get_user_by_email,
    get_user_by_id,
    get_user_by_username,
    update_user_last_login,
    update_user_password,
)
from app.utils.request_info import get_client_ip, get_user_agent


router = APIRouter()


# ============================================================
# Request / Response Schemas
# ============================================================

class RegisterRequest(BaseModel):
    email: EmailStr = Field(..., description="User email")
    password: str = Field(..., min_length=8, description="User password")
    username: str | None = Field(None, description="Optional username")
    full_name: str | None = Field(None, description="Optional full name")


class LoginRequest(BaseModel):
    email: EmailStr = Field(..., description="User email")
    password: str = Field(..., description="User password")


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., description="Refresh token")


class LogoutRequest(BaseModel):
    refresh_token: str = Field(..., description="Refresh token")


class AuthResponse(BaseModel):
    success: bool
    message: str
    data: dict[str, Any]
    error: Any | None = None


# ============================================================
# Helpers
# ============================================================

def _now() -> datetime:
    return datetime.utcnow()


def _is_expired(value: str | None) -> bool:
    if not value:
        return True

    try:
        return datetime.fromisoformat(value) <= _now()
    except ValueError:
        return True


def validate_password_strength(password: str):
    if len(password) < 8:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "WeakPassword",
                "stage": "auth",
                "message": "Password must be at least 8 characters long",
            },
        )

    has_letter = any(ch.isalpha() for ch in password)
    has_digit = any(ch.isdigit() for ch in password)

    if not has_letter or not has_digit:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "WeakPassword",
                "stage": "auth",
                "message": "Password must contain at least one letter and one number",
            },
        )


def normalize_email(email: str) -> str:
    return email.strip().lower()


def _record_login_attempt(
    *,
    request: Request,
    email: str,
    user_id: str | None,
    success: bool,
    failure_reason: str | None = None,
):
    create_login_attempt({
        "id": str(uuid.uuid4()),
        "email": email,
        "user_id": user_id,
        "success": success,
        "failure_reason": failure_reason,
        "ip_address": get_client_ip(request),
        "user_agent": get_user_agent(request),
        "created_at": _now().isoformat(),
    })


def _create_access_token_for_user(
    user: dict[str, Any],
    session_id: str | None = None,
) -> str:
    extra_claims = {"email": user.get("email")}

    if session_id:
        extra_claims["sid"] = session_id

    return create_access_token(
        subject=user["id"],
        role=user.get("role", "user"),
        extra_claims=extra_claims,
    )


def _create_session_login_payload(
    *,
    user: dict[str, Any],
    request: Request,
) -> dict[str, Any]:
    now = _now()
    expires_at = (now + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)).isoformat()
    refresh_token = generate_refresh_token()
    refresh_token_hash = hash_token(refresh_token)
    session_id = str(uuid.uuid4())

    create_session({
        "id": session_id,
        "user_id": user["id"],
        "session_token_hash": refresh_token_hash,
        "device_name": None,
        "ip_address": get_client_ip(request),
        "user_agent": get_user_agent(request),
        "is_active": 1,
        "created_at": now.isoformat(),
        "last_used_at": now.isoformat(),
        "expires_at": expires_at,
    })

    create_refresh_token({
        "id": str(uuid.uuid4()),
        "user_id": user["id"],
        "session_id": session_id,
        "refresh_token_hash": refresh_token_hash,
        "is_revoked": 0,
        "created_at": now.isoformat(),
        "expires_at": expires_at,
        "last_used_at": now.isoformat(),
    })

    return {
        "access_token": _create_access_token_for_user(user, session_id=session_id),
        "refresh_token": refresh_token,
        "session": {
            "id": session_id,
            "expires_at": expires_at,
        },
    }


def _sanitize_session(session: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": session.get("id"),
        "user_id": session.get("user_id"),
        "device_name": session.get("device_name"),
        "ip_address": session.get("ip_address"),
        "user_agent": session.get("user_agent"),
        "is_active": bool(session.get("is_active")),
        "created_at": session.get("created_at"),
        "last_used_at": session.get("last_used_at"),
        "expires_at": session.get("expires_at"),
        "revoked_at": session.get("revoked_at"),
        "revoked_reason": session.get("revoked_reason"),
    }


# ============================================================
# Auth Routes
# ============================================================

@router.post("/register")
def register(request: RegisterRequest):
    email = normalize_email(request.email)

    validate_password_strength(request.password)

    existing_user = get_user_by_email(email)

    if existing_user is not None:
        raise HTTPException(
            status_code=409,
            detail={
                "error_type": "EmailAlreadyRegistered",
                "stage": "auth",
                "message": "Email is already registered",
                "email": email,
            },
        )

    if request.username:
        existing_username = get_user_by_username(request.username)

        if existing_username is not None:
            raise HTTPException(
                status_code=409,
                detail={
                    "error_type": "UsernameAlreadyTaken",
                    "stage": "auth",
                    "message": "Username is already taken",
                    "username": request.username,
                },
            )

    now = _now().isoformat()

    user_data = {
        "id": str(uuid.uuid4()),
        "email": email,
        "username": request.username,
        "full_name": request.full_name,
        "password_hash": hash_password(request.password),
        "role": "user",
        "is_active": 1,
        "is_verified": 0,
        "created_at": now,
        "updated_at": now,
        "last_login_at": None,
    }

    try:
        create_user(user_data)
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail={
                "error_type": "UserAlreadyExists",
                "stage": "auth",
                "message": "User already exists",
                "hint": "Email or username may already be used.",
            },
        )

    user = get_user_by_email(email)

    if user is None:
        raise HTTPException(
            status_code=500,
            detail={
                "error_type": "UserCreateFailed",
                "stage": "auth",
                "message": "User was created but could not be loaded",
            },
        )

    return {
        "success": True,
        "message": "User registered successfully",
        "data": {"user": sanitize_user(user)},
        "error": None,
    }


@router.post("/login")
def login(payload: LoginRequest, request: Request):
    email = normalize_email(payload.email)
    user = get_user_by_email(email)

    if user is None:
        _record_login_attempt(
            request=request,
            email=email,
            user_id=None,
            success=False,
            failure_reason="invalid_credentials",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "InvalidCredentials",
                "stage": "auth",
                "message": "Invalid email or password",
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not bool(user.get("is_active")):
        _record_login_attempt(
            request=request,
            email=email,
            user_id=user.get("id"),
            success=False,
            failure_reason="inactive_user",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_type": "InactiveUser",
                "stage": "auth",
                "message": "User account is inactive",
                "hint": "Please contact administrator.",
            },
        )

    password_ok = verify_password(
        plain_password=payload.password,
        password_hash=user["password_hash"],
    )

    if not password_ok:
        _record_login_attempt(
            request=request,
            email=email,
            user_id=user.get("id"),
            success=False,
            failure_reason="invalid_credentials",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "InvalidCredentials",
                "stage": "auth",
                "message": "Invalid email or password",
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    now = _now().isoformat()
    new_hash = rehash_password_if_needed(
        plain_password=payload.password,
        password_hash=user["password_hash"],
    )

    if new_hash:
        update_user_password(user["id"], password_hash=new_hash, updated_at=now)
        user["password_hash"] = new_hash
        user["updated_at"] = now

    update_user_last_login(user_id=user["id"], last_login_at=now)
    user["last_login_at"] = now

    session_payload = _create_session_login_payload(user=user, request=request)
    _record_login_attempt(
        request=request,
        email=email,
        user_id=user.get("id"),
        success=True,
    )

    return {
        "success": True,
        "message": "Login successful",
        "data": {
            "access_token": session_payload["access_token"],
            "refresh_token": session_payload["refresh_token"],
            "token_type": "bearer",
            "user": sanitize_user(user),
            "session": session_payload["session"],
        },
        "error": None,
    }


@router.post("/refresh")
def refresh(payload: RefreshRequest):
    token_record = get_refresh_token_by_hash(hash_token(payload.refresh_token))

    if (
        token_record is None
        or bool(token_record.get("is_revoked"))
        or _is_expired(token_record.get("expires_at"))
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "InvalidRefreshToken",
                "stage": "auth",
                "message": "Refresh token is invalid or expired",
            },
        )

    session = get_session_by_id(token_record["session_id"])

    if (
        session is None
        or not bool(session.get("is_active"))
        or session.get("revoked_at") is not None
        or _is_expired(session.get("expires_at"))
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "InvalidSession",
                "stage": "auth",
                "message": "Session is invalid or expired",
            },
        )

    user = get_user_by_id(token_record["user_id"])

    if user is None or not bool(user.get("is_active")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error_type": "InvalidUser",
                "stage": "auth",
                "message": "User is inactive or does not exist",
            },
        )

    now = _now()
    expires_at = (now + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)).isoformat()
    new_refresh_token = generate_refresh_token()
    new_refresh_token_id = str(uuid.uuid4())

    create_refresh_token({
        "id": new_refresh_token_id,
        "user_id": user["id"],
        "session_id": session["id"],
        "refresh_token_hash": hash_token(new_refresh_token),
        "is_revoked": 0,
        "created_at": now.isoformat(),
        "expires_at": expires_at,
        "last_used_at": now.isoformat(),
    })

    revoke_refresh_token(
        token_record["id"],
        revoked_at=now.isoformat(),
        replaced_by_token_id=new_refresh_token_id,
    )
    update_refresh_token_last_used(new_refresh_token_id, now.isoformat())

    return {
        "success": True,
        "message": "Token refreshed successfully",
        "data": {
            "access_token": _create_access_token_for_user(
                user,
                session_id=session["id"],
            ),
            "refresh_token": new_refresh_token,
            "token_type": "bearer",
            "user": sanitize_user(user),
        },
        "error": None,
    }


@router.get("/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return {
        "success": True,
        "message": "Current user retrieved successfully",
        "data": {"user": sanitize_user(current_user)},
        "error": None,
    }


@router.post("/logout")
def logout(
    payload: LogoutRequest,
    current_user: dict = Depends(get_current_user),
):
    token_record = get_refresh_token_by_hash(hash_token(payload.refresh_token))
    now = _now().isoformat()

    if token_record and token_record.get("user_id") == current_user.get("id"):
        revoke_refresh_token(token_record["id"], revoked_at=now)
        revoke_session(
            token_record["session_id"],
            revoked_at=now,
            reason="logout",
        )

    return {
        "success": True,
        "message": "Logout successful",
        "data": {"user_id": current_user.get("id")},
        "error": None,
    }


@router.post("/logout-all")
def logout_all(current_user: dict = Depends(get_current_user)):
    now = _now().isoformat()
    revoke_all_user_sessions(current_user["id"], revoked_at=now, reason="logout_all")
    revoke_all_user_refresh_tokens(current_user["id"], revoked_at=now)

    return {
        "success": True,
        "message": "All sessions logged out successfully",
        "data": {"user_id": current_user.get("id")},
        "error": None,
    }


@router.get("/sessions")
def get_my_sessions(current_user: dict = Depends(get_current_user)):
    sessions = list_user_sessions(
        current_user["id"],
        active_only=False,
        limit=100,
    )

    return {
        "success": True,
        "message": "Sessions retrieved successfully",
        "data": {
            "count": len(sessions),
            "sessions": [_sanitize_session(session) for session in sessions],
        },
        "error": None,
    }


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: str,
    current_user: dict = Depends(get_current_user),
):
    session = get_session_by_id(session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "SessionNotFound",
                "stage": "auth",
                "message": "Session not found",
            },
        )

    can_revoke = (
        current_user.get("role") == "admin"
        or session.get("user_id") == current_user.get("id")
    )

    if not can_revoke:
        raise HTTPException(
            status_code=403,
            detail={
                "error_type": "SessionAccessDenied",
                "stage": "auth",
                "message": "You can only revoke your own sessions",
            },
        )

    now = _now().isoformat()
    revoke_session(session_id, revoked_at=now, reason="session_revoked")
    revoke_refresh_tokens_by_session_id(session_id, revoked_at=now)

    return {
        "success": True,
        "message": "Session revoked successfully",
        "data": {"session_id": session_id},
        "error": None,
    }
