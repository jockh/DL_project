from datetime import datetime
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException, Depends, Query, Request
from pydantic import BaseModel, Field

from app.auth.dependencies import require_admin, sanitize_user

from app.database.auth_db import (
    get_user_by_id,
    list_users,
    update_user_role,
    set_user_active_status,
)

from app.database.audit_db import (
    create_audit_log,
    list_audit_logs,
)
from app.database.db import create_job_event
from app.services.temp_cleanup_service import TempCleanupService

from app.utils.request_info import (
    get_client_ip,
    get_user_agent,
)
from app.jobs.queue import get_queue_status


router = APIRouter()


# ============================================================
# Request Schemas
# ============================================================

class UpdateUserRoleRequest(BaseModel):
    role: str = Field(
        ...,
        description="New user role: user / developer / admin",
    )
    reason: str | None = Field(
        None,
        description="Reason for role change",
    )


class UpdateUserActiveStatusRequest(BaseModel):
    is_active: bool = Field(
        ...,
        description="Enable or disable user account",
    )
    reason: str | None = Field(
        None,
        description="Reason for active status change",
    )


class TempCleanupRequest(BaseModel):
    max_age_hours: int = Field(
        24,
        ge=0,
        le=24 * 30,
        description="Remove temp directories older than this many hours",
    )
    dry_run: bool = Field(
        True,
        description="Only list cleanup candidates without deleting them",
    )


# ============================================================
# Helper
# ============================================================

def write_admin_audit_log(
    *,
    request: Request,
    current_user: dict[str, Any],
    action: str,
    target_type: str,
    target_id: str,
    metadata: dict[str, Any] | None = None,
):
    """
    Write audit log for admin operations.

    Stored in:
        backend/data/db/audit_log.db

    Do not store:
    - passwords
    - access tokens
    - refresh tokens
    - full private payloads
    """

    create_audit_log({
        "id": str(uuid.uuid4()),

        "actor_user_id": current_user.get("id"),
        "actor_email": current_user.get("email"),
        "actor_role": current_user.get("role"),

        "action": action,

        "target_type": target_type,
        "target_id": target_id,

        "ip_address": get_client_ip(request),
        "user_agent": get_user_agent(request),

        "metadata": metadata or {},

        "created_at": datetime.now().isoformat(),
    })


def write_admin_system_event(
    *,
    current_user: dict[str, Any],
    event_type: str,
    message: str,
    metadata: dict[str, Any] | None = None,
):
    create_job_event({
        "id": str(uuid.uuid4()),
        "job_id": None,
        "user_id": current_user.get("id"),
        "event_type": event_type,
        "message": message,
        "metadata": metadata or {},
        "created_at": datetime.now().isoformat(),
    })


def get_user_or_404(user_id: str) -> dict[str, Any]:
    """
    Get user by id or raise 404.
    """

    user = get_user_by_id(user_id)

    if user is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "UserNotFound",
                "stage": "admin",
                "message": "User not found",
                "user_id": user_id,
            },
        )

    return user


# ============================================================
# Admin Routes
# ============================================================

@router.get("/users")
def admin_list_users(
    role: str | None = Query(
        None,
        description="Filter by role: user / developer / admin",
    ),
    is_active: bool | None = Query(
        None,
        description="Filter by account active status",
    ),
    limit: int = Query(
        100,
        ge=1,
        le=500,
        description="Maximum number of users to return",
    ),
    current_user: dict = Depends(require_admin()),
):
    """
    Admin-only: list users.

    Required role:
    - admin
    """

    users = list_users(
        role=role,
        is_active=is_active,
        limit=limit,
    )

    return {
        "success": True,
        "message": "Users retrieved successfully",
        "data": {
            "count": len(users),
            "users": [
                sanitize_user(user)
                for user in users
            ],
            "requested_by": {
                "user_id": current_user.get("id"),
                "email": current_user.get("email"),
                "role": current_user.get("role"),
            },
        },
        "error": None,
    }


@router.get("/users/{user_id}")
def admin_get_user(
    user_id: str,
    current_user: dict = Depends(require_admin()),
):
    """
    Admin-only: get one user.

    Required role:
    - admin
    """

    user = get_user_or_404(user_id)

    return {
        "success": True,
        "message": "User retrieved successfully",
        "data": {
            "user": sanitize_user(user),
            "requested_by": {
                "user_id": current_user.get("id"),
                "email": current_user.get("email"),
                "role": current_user.get("role"),
            },
        },
        "error": None,
    }


@router.patch("/users/{user_id}/role")
def admin_update_user_role(
    user_id: str,
    payload: UpdateUserRoleRequest,
    request: Request,
    current_user: dict = Depends(require_admin()),
):
    """
    Admin-only: update user role.

    Allowed roles:
    - user
    - developer
    - admin

    Security behavior:
    - Writes audit log.
    - User must login again after role change.
    - Old JWT token will fail because dependencies.py checks token role vs DB role.
    """

    allowed_roles = {
        "user",
        "developer",
        "admin",
    }

    if payload.role not in allowed_roles:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InvalidRole",
                "stage": "admin",
                "message": "Invalid role",
                "role": payload.role,
                "allowed_roles": sorted(allowed_roles),
            },
        )

    target_user = get_user_or_404(user_id)

    old_role = target_user.get("role")
    new_role = payload.role

    if old_role == new_role:
        return {
            "success": True,
            "message": "User role unchanged",
            "data": {
                "user": sanitize_user(target_user),
                "old_role": old_role,
                "new_role": new_role,
                "requires_relogin": False,
            },
            "error": None,
        }

    update_user_role(
        user_id,
        role=new_role,
        updated_at=datetime.now().isoformat(),
    )

    updated_user = get_user_by_id(user_id)

    write_admin_audit_log(
        request=request,
        current_user=current_user,
        action="admin_update_user_role",
        target_type="user",
        target_id=user_id,
        metadata={
            "old_role": old_role,
            "new_role": new_role,
            "reason": payload.reason,
        },
    )

    return {
        "success": True,
        "message": "User role updated successfully. User must login again to refresh access token.",
        "data": {
            "user": sanitize_user(updated_user),
            "old_role": old_role,
            "new_role": new_role,
            "requires_relogin": True,
        },
        "error": None,
    }


@router.patch("/users/{user_id}/active")
def admin_update_user_active_status(
    user_id: str,
    payload: UpdateUserActiveStatusRequest,
    request: Request,
    current_user: dict = Depends(require_admin()),
):
    """
    Admin-only: enable or disable user account.

    Required role:
    - admin
    """

    target_user = get_user_or_404(user_id)

    old_status = bool(target_user.get("is_active"))
    new_status = payload.is_active

    if old_status == new_status:
        return {
            "success": True,
            "message": "User active status unchanged",
            "data": {
                "user": sanitize_user(target_user),
                "old_is_active": old_status,
                "new_is_active": new_status,
            },
            "error": None,
        }

    set_user_active_status(
        user_id,
        is_active=new_status,
        updated_at=datetime.now().isoformat(),
    )

    updated_user = get_user_by_id(user_id)

    write_admin_audit_log(
        request=request,
        current_user=current_user,
        action="admin_update_user_active_status",
        target_type="user",
        target_id=user_id,
        metadata={
            "old_is_active": old_status,
            "new_is_active": new_status,
            "reason": payload.reason,
        },
    )

    return {
        "success": True,
        "message": "User active status updated successfully",
        "data": {
            "user": sanitize_user(updated_user),
            "old_is_active": old_status,
            "new_is_active": new_status,
        },
        "error": None,
    }


@router.get("/audit-logs")
def admin_list_audit_logs(
    action: str | None = Query(
        None,
        description="Filter by action",
    ),
    actor_user_id: str | None = Query(
        None,
        description="Filter by actor user id",
    ),
    target_type: str | None = Query(
        None,
        description="Filter by target type",
    ),
    target_id: str | None = Query(
        None,
        description="Filter by target id",
    ),
    limit: int = Query(
        100,
        ge=1,
        le=500,
        description="Maximum number of audit logs to return",
    ),
    current_user: dict = Depends(require_admin()),
):
    """
    Admin-only: list audit logs.

    Required role:
    - admin

    Audit logs are stored in:
        backend/data/db/audit_log.db
    """

    logs = list_audit_logs(
        action=action,
        actor_user_id=actor_user_id,
        target_type=target_type,
        target_id=target_id,
        limit=limit,
    )

    return {
        "success": True,
        "message": "Audit logs retrieved successfully",
        "data": {
            "count": len(logs),
            "logs": logs,
            "requested_by": {
                "user_id": current_user.get("id"),
                "email": current_user.get("email"),
                "role": current_user.get("role"),
            },
        },
        "error": None,
    }


@router.get("/system/worker-status")
def admin_get_worker_status(
    current_user: dict = Depends(require_admin()),
):
    """
    Admin-only: inspect queue/worker status.
    """

    return {
        "success": True,
        "message": "Worker status retrieved successfully",
        "data": {
            "queue": get_queue_status(),
            "requested_by": {
                "user_id": current_user.get("id"),
                "email": current_user.get("email"),
                "role": current_user.get("role"),
            },
        },
        "error": None,
    }


@router.post("/system/cleanup/temp")
def admin_cleanup_temp(
    payload: TempCleanupRequest,
    request: Request,
    current_user: dict = Depends(require_admin()),
):
    """
    Admin-only: list or remove old temp directories under data/temp.
    """

    started_metadata = {
        "max_age_hours": payload.max_age_hours,
        "dry_run": payload.dry_run,
    }
    write_admin_audit_log(
        request=request,
        current_user=current_user,
        action="admin_temp_cleanup_started",
        target_type="system",
        target_id="data/temp",
        metadata=started_metadata,
    )
    write_admin_system_event(
        current_user=current_user,
        event_type="admin_temp_cleanup_started",
        message="Admin temp cleanup started",
        metadata=started_metadata,
    )

    try:
        cleanup_result = TempCleanupService().cleanup_old_temp_files(
            max_age_hours=payload.max_age_hours,
            dry_run=payload.dry_run,
        )
        cleanup_result["dry_run"] = payload.dry_run
        cleanup_result["max_age_hours"] = payload.max_age_hours

        write_admin_audit_log(
            request=request,
            current_user=current_user,
            action="admin_temp_cleanup_done",
            target_type="system",
            target_id="data/temp",
            metadata=cleanup_result,
        )
        write_admin_system_event(
            current_user=current_user,
            event_type="admin_temp_cleanup_done",
            message="Admin temp cleanup completed",
            metadata=cleanup_result,
        )

        return {
            "success": True,
            "message": "Temp cleanup completed",
            "data": cleanup_result,
            "error": None,
        }
    except Exception as exc:
        error_metadata = {
            "max_age_hours": payload.max_age_hours,
            "dry_run": payload.dry_run,
            "error": str(exc) or type(exc).__name__,
        }
        write_admin_audit_log(
            request=request,
            current_user=current_user,
            action="admin_temp_cleanup_failed",
            target_type="system",
            target_id="data/temp",
            metadata=error_metadata,
        )
        write_admin_system_event(
            current_user=current_user,
            event_type="admin_temp_cleanup_failed",
            message=str(exc) or type(exc).__name__,
            metadata=error_metadata,
        )
        raise HTTPException(
            status_code=500,
            detail={
                "error_type": type(exc).__name__,
                "stage": "admin_cleanup",
                "message": str(exc) or type(exc).__name__,
            },
        ) from exc
