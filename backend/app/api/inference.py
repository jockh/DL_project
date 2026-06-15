from datetime import datetime, timedelta
from typing import Any
import traceback
import uuid

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
)
from pydantic import BaseModel, Field

from app.auth.dependencies import (
    assert_user_can_access_resource,
    get_current_user,
)
from app.database.db import (
    count_active_jobs_by_user_id,
    count_recent_jobs_by_user_id,
    create_job_event,
    create_inference_job,
    get_food_result_by_job_id,
    get_food_results_by_user_id,
    get_image_by_id,
    get_inference_job,
    get_inference_result_by_job_id,
    get_job_events_by_job_id,
    get_jobs_by_user_id,
    mark_job_cancel_requested,
    update_job_status,
    update_job_queue_info,
)
from app.jobs.exceptions import QueueEnqueueError, QueueUnavailableError
from app.jobs.queue import enqueue_inference_job
from app.jobs.queue_config import QUEUE_BACKEND
from app.jobs.inference_tasks import run_inference_job
from app.schemas.plate import PlateSizeInput
from app.services.temp_cleanup_service import TempCleanupService
from app.services.visualization_service import VisualizationService
from app.utils.request_info import get_client_ip, get_user_agent


router = APIRouter()


VALID_JOB_STATUSES = {
    "queued",
    "processing",
    "done",
    "failed",
    "cancelled",
}
ACTIVE_JOB_STATUSES = {"queued", "processing"}
MAX_ACTIVE_JOBS_PER_USER = 3
MAX_JOBS_PER_MINUTE_PER_USER = 10
FREE_USER_DAILY_JOB_LIMIT = 20


class CreateInferenceJobRequest(BaseModel):
    image_id: str = Field(..., description="Uploaded image ID")
    plate: PlateSizeInput | None = Field(
        default=None,
        description="Optional plate size used for area/volume estimation",
    )


def _sanitize_job(job: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Return job fields suitable for ordinary frontend responses.
    """

    if job is None:
        return None

    return {
        "id": job.get("id"),
        "user_id": job.get("user_id"),
        "image_id": job.get("image_id"),
        "status": job.get("status"),
        "error_message": job.get("error_message"),
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "queue_backend": job.get("queue_backend"),
        "queue_job_id": job.get("queue_job_id"),
        "cancel_requested": bool(job.get("cancel_requested")),
        "retry_of_job_id": job.get("retry_of_job_id"),
        "inference_duration_ms": job.get("inference_duration_ms"),
    }


def _write_job_event(
    *,
    job_id: str,
    user_id: str | None,
    event_type: str,
    message: str | None = None,
    metadata: dict[str, Any] | None = None,
):
    create_job_event({
        "id": str(uuid.uuid4()),
        "job_id": job_id,
        "user_id": user_id,
        "event_type": event_type,
        "message": message,
        "metadata": metadata,
        "created_at": datetime.now().isoformat(),
    })


def _target_user_id_or_403(
    *,
    current_user: dict[str, Any],
    requested_user_id: str | None,
) -> str:
    if requested_user_id is None:
        return current_user["id"]

    if current_user.get("role") != "admin" and requested_user_id != current_user["id"]:
        raise HTTPException(
            status_code=403,
            detail={
                "error_type": "ResourceAccessDenied",
                "stage": "auth",
                "message": "You can only access your own inference records",
            },
        )

    return requested_user_id


def _enforce_user_job_limits(current_user: dict[str, Any]):
    if current_user.get("role") == "admin":
        return
    if current_user.get("role") == "developer":
        return

    user_id = current_user["id"]
    active_jobs = count_active_jobs_by_user_id(user_id)

    if active_jobs >= MAX_ACTIVE_JOBS_PER_USER:
        raise HTTPException(
            status_code=429,
            detail={
                "error_type": "TooManyActiveJobs",
                "stage": "inference",
                "message": "You have too many active inference jobs",
                "max_active_jobs": MAX_ACTIVE_JOBS_PER_USER,
                "active_jobs": active_jobs,
            },
        )

    since_time = (datetime.now() - timedelta(seconds=60)).isoformat()
    recent_jobs = count_recent_jobs_by_user_id(user_id, since_time)

    if recent_jobs >= MAX_JOBS_PER_MINUTE_PER_USER:
        raise HTTPException(
            status_code=429,
            detail={
                "error_type": "TooManyRequests",
                "stage": "inference",
                "message": "You are creating inference jobs too quickly",
                "max_jobs_per_minute": MAX_JOBS_PER_MINUTE_PER_USER,
                "recent_jobs": recent_jobs,
            },
        )

    today_start = datetime.now().replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    ).isoformat()
    daily_jobs = count_recent_jobs_by_user_id(user_id, today_start)

    if daily_jobs >= FREE_USER_DAILY_JOB_LIMIT:
        raise HTTPException(
            status_code=429,
            detail={
                "error_type": "DailyQuotaExceeded",
                "stage": "inference",
                "message": "Daily inference job quota exceeded",
                "daily_limit": FREE_USER_DAILY_JOB_LIMIT,
                "daily_jobs": daily_jobs,
            },
        )


def get_job_or_404_and_check_owner(
    *,
    job_id: str,
    current_user: dict[str, Any],
) -> dict[str, Any]:
    """
    Get inference job and check ownership.

    Normal users can only access their own jobs; admins can access all jobs.
    """

    job = get_inference_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "InferenceJobNotFound",
                "stage": "database",
                "message": "Inference job not found",
                "job_id": job_id,
                "hint": "Check whether the job_id comes from POST /api/inference/jobs response data.job.id.",
            },
        )

    assert_user_can_access_resource(
        current_user=current_user,
        owner_user_id=job.get("user_id"),
    )

    return job


@router.post("/jobs")
def create_job(
    request_data: CreateInferenceJobRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user),
):
    """
    Queue an inference job and return immediately.

    The actual model run is executed by FastAPI BackgroundTasks. Clients should
    poll GET /api/inference/jobs/{job_id} until status is done or failed.
    """

    image_record = get_image_by_id(request_data.image_id)

    if image_record is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "ImageRecordNotFound",
                "stage": "database",
                "message": "Image record not found in database",
                "image_id": request_data.image_id,
                "hint": "Check whether the image_id comes from POST /api/uploads/image response data.id.",
            },
        )

    assert_user_can_access_resource(
        current_user=current_user,
        owner_user_id=image_record.get("user_id"),
    )
    _enforce_user_job_limits(current_user)

    job_id = str(uuid.uuid4())
    created_at = datetime.now().isoformat()

    create_inference_job({
        "id": job_id,
        "user_id": current_user["id"],
        "image_id": request_data.image_id,
        "status": "queued",
        "request_ip": get_client_ip(request),
        "user_agent": get_user_agent(request),
        "created_at": created_at,
    })
    _write_job_event(
        job_id=job_id,
        user_id=current_user["id"],
        event_type="job_created",
        message="Inference job created",
        metadata={"image_id": request_data.image_id},
    )
    _write_job_event(
        job_id=job_id,
        user_id=current_user["id"],
        event_type="job_queued",
        message="Inference job queued",
    )

    queue_info = {
        "backend": "background",
        "queue_name": None,
        "rq_job_id": None,
        "enqueued": False,
    }

    if QUEUE_BACKEND == "redis":
        try:
            queue_info = enqueue_inference_job(
                job_id=job_id,
                image_id=request_data.image_id,
                user_id=current_user["id"],
                plate=request_data.plate.model_dump() if request_data.plate else None,
            )
            update_job_queue_info(
                job_id,
                queue_info.get("backend"),
                queue_info.get("rq_job_id"),
            )
        except QueueUnavailableError as exc:
            update_job_status(
                job_id=job_id,
                status="failed",
                error_message="Queue unavailable",
                finished_at=datetime.now().isoformat(),
            )
            _write_job_event(
                job_id=job_id,
                user_id=current_user["id"],
                event_type="job_failed",
                message="Queue unavailable",
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "error_type": "QueueUnavailable",
                    "stage": "queue",
                    "message": str(exc),
                },
            ) from exc
        except QueueEnqueueError as exc:
            update_job_status(
                job_id=job_id,
                status="failed",
                error_message="Queue enqueue failed",
                finished_at=datetime.now().isoformat(),
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "error_type": "QueueEnqueueError",
                    "stage": "queue",
                    "message": str(exc),
                },
            ) from exc
    else:
        update_job_queue_info(job_id, "background", None)
        background_tasks.add_task(
            run_inference_job,
            job_id=job_id,
            image_id=request_data.image_id,
            user_id=current_user["id"],
            plate=request_data.plate.model_dump() if request_data.plate else None,
        )

    return {
        "success": True,
        "message": "Inference job queued successfully",
        "data": {
            "job": _sanitize_job(get_inference_job(job_id)),
            "queue": queue_info,
        },
        "error": None,
    }


@router.get("/me/jobs")
def get_my_inference_jobs(
    status: str | None = Query(None, description="queued / processing / done / failed / cancelled"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user_id: str | None = Query(None, description="Admin-only user id filter"),
    current_user: dict = Depends(get_current_user),
):
    if status is not None and status not in VALID_JOB_STATUSES:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InvalidJobStatus",
                "stage": "query",
                "message": "Invalid job status",
                "allowed_statuses": sorted(VALID_JOB_STATUSES),
                "status": status,
            },
        )

    target_user_id = _target_user_id_or_403(
        current_user=current_user,
        requested_user_id=user_id,
    )
    jobs = get_jobs_by_user_id(
        target_user_id,
        limit=limit,
        offset=offset,
        status=status,
    )

    return {
        "success": True,
        "message": "My inference jobs retrieved successfully",
        "data": {
            "count": len(jobs),
            "jobs": [_sanitize_job(job) for job in jobs],
        },
        "error": None,
    }


@router.get("/me/food-results")
def get_my_food_results(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user_id: str | None = Query(None, description="Admin-only user id filter"),
    current_user: dict = Depends(get_current_user),
):
    target_user_id = _target_user_id_or_403(
        current_user=current_user,
        requested_user_id=user_id,
    )
    food_results = get_food_results_by_user_id(
        target_user_id,
        limit=limit,
        offset=offset,
    )

    return {
        "success": True,
        "message": "My food results retrieved successfully",
        "data": {
            "count": len(food_results),
            "food_results": food_results,
        },
        "error": None,
    }


@router.get("/jobs/{job_id}")
def get_job_result(
    job_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    Get one inference job and any results already written for it.

    queued and processing are normal states, so missing result rows are
    returned as null instead of treated as errors.
    """

    job = get_job_or_404_and_check_owner(
        job_id=job_id,
        current_user=current_user,
    )

    return {
        "success": True,
        "message": "Inference job retrieved successfully",
        "data": {
            "job": _sanitize_job(job),
            "result": get_inference_result_by_job_id(job_id),
            "food_result": get_food_result_by_job_id(job_id),
            "events": get_job_events_by_job_id(job_id),
        },
        "error": None,
    }


@router.post("/jobs/{job_id}/cancel")
def cancel_inference_job(
    job_id: str,
    current_user: dict = Depends(get_current_user),
):
    job = get_job_or_404_and_check_owner(
        job_id=job_id,
        current_user=current_user,
    )
    status = job.get("status")

    if status == "queued":
        now = datetime.now().isoformat()
        update_job_status(
            job_id=job_id,
            status="cancelled",
            finished_at=now,
        )
        _write_job_event(
            job_id=job_id,
            user_id=job.get("user_id"),
            event_type="job_cancelled",
            message="Inference job cancelled by user",
        )
        try:
            cleanup_result = TempCleanupService().cleanup_job_temp_files(job_id)
            _write_job_event(
                job_id=job_id,
                user_id=job.get("user_id"),
                event_type="job_temp_cleanup_done",
                message="Inference job temp cleanup completed after cancellation",
                metadata=cleanup_result,
            )
        except Exception as cleanup_error:
            _write_job_event(
                job_id=job_id,
                user_id=job.get("user_id"),
                event_type="job_temp_cleanup_failed",
                message=str(cleanup_error) or type(cleanup_error).__name__,
            )

        return {
            "success": True,
            "message": "Inference job cancelled successfully",
            "data": {
                "job": _sanitize_job(get_inference_job(job_id)),
            },
            "error": None,
        }

    if status == "processing":
        mark_job_cancel_requested(job_id)
        _write_job_event(
            job_id=job_id,
            user_id=job.get("user_id"),
            event_type="job_cancel_requested",
            message="Cancel requested while job was processing",
        )
        return {
            "success": True,
            "message": "Inference job cancel requested successfully",
            "data": {
                "job": _sanitize_job(get_inference_job(job_id)),
            },
            "error": None,
        }

    raise HTTPException(
        status_code=400,
        detail={
            "error_type": "JobAlreadyFinished",
            "stage": "inference",
            "message": "Only queued jobs can be cancelled",
            "job_id": job_id,
            "status": status,
        },
    )


@router.post("/jobs/{job_id}/retry")
def retry_inference_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    old_job = get_job_or_404_and_check_owner(
        job_id=job_id,
        current_user=current_user,
    )

    if old_job.get("status") not in {"failed", "cancelled"}:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "JobRetryNotAllowed",
                "stage": "inference",
                "message": "Only failed or cancelled jobs can be retried",
                "job_id": job_id,
                "status": old_job.get("status"),
            },
        )

    _enforce_user_job_limits(current_user)

    new_job_id = str(uuid.uuid4())
    image_id = old_job["image_id"]
    created_at = datetime.now().isoformat()

    create_inference_job({
        "id": new_job_id,
        "user_id": current_user["id"],
        "image_id": image_id,
        "status": "queued",
        "request_ip": get_client_ip(request),
        "user_agent": get_user_agent(request),
        "retry_of_job_id": old_job["id"],
        "created_at": created_at,
    })
    _write_job_event(
        job_id=old_job["id"],
        user_id=old_job.get("user_id"),
        event_type="job_retry_requested",
        message="Retry requested",
        metadata={"new_job_id": new_job_id},
    )
    _write_job_event(
        job_id=new_job_id,
        user_id=current_user["id"],
        event_type="job_created",
        message="Retry inference job created",
        metadata={"retry_of_job_id": old_job["id"]},
    )

    queue_info = {
        "backend": "background",
        "queue_name": None,
        "rq_job_id": None,
        "enqueued": False,
    }

    if QUEUE_BACKEND == "redis":
        try:
            queue_info = enqueue_inference_job(
                job_id=new_job_id,
                image_id=image_id,
                user_id=current_user["id"],
                plate=None,
            )
            update_job_queue_info(
                new_job_id,
                queue_info.get("backend"),
                queue_info.get("rq_job_id"),
            )
        except QueueUnavailableError as exc:
            update_job_status(
                job_id=new_job_id,
                status="failed",
                error_message="Queue unavailable",
                finished_at=datetime.now().isoformat(),
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "error_type": "QueueUnavailable",
                    "stage": "queue",
                    "message": str(exc),
                },
            ) from exc
    else:
        update_job_queue_info(new_job_id, "background", None)
        background_tasks.add_task(
            run_inference_job,
            job_id=new_job_id,
            image_id=image_id,
            user_id=current_user["id"],
            plate=None,
        )

    return {
        "success": True,
        "message": "Inference job retry queued successfully",
        "data": {
            "old_job": _sanitize_job(old_job),
            "new_job": _sanitize_job(get_inference_job(new_job_id)),
            "queue": queue_info,
        },
        "error": None,
    }


@router.get("/jobs/{job_id}/food-result")
def get_user_food_result(
    job_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    Get compact user-facing food result once the background job is done.
    """

    job = get_job_or_404_and_check_owner(
        job_id=job_id,
        current_user=current_user,
    )

    status = job.get("status")

    if status in {"queued", "processing"}:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InferenceJobNotReady",
                "stage": "database",
                "message": "Inference job is not completed yet",
                "job_id": job_id,
                "status": status,
            },
        )

    if status == "failed":
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InferenceJobFailed",
                "stage": "pipeline",
                "message": "Inference job failed",
                "job_id": job_id,
                "error_message": job.get("error_message"),
            },
        )

    if status == "cancelled":
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InferenceJobCancelled",
                "stage": "database",
                "message": "Inference job was cancelled",
                "job_id": job_id,
                "status": status,
            },
        )

    food_result = get_food_result_by_job_id(job_id)

    if food_result is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "FoodResultNotFound",
                "stage": "database",
                "message": "Food result not found for this job",
                "job_id": job_id,
                "hint": "The job may have failed before writing food_results, or the database was reset.",
            },
        )

    return {
        "success": True,
        "message": "Food result retrieved successfully",
        "data": {
            "job": {
                "id": job.get("id"),
                "user_id": job.get("user_id"),
                "image_id": job.get("image_id"),
                "status": job.get("status"),
                "created_at": job.get("created_at"),
                "started_at": job.get("started_at"),
                "finished_at": job.get("finished_at"),
            },
            "food_result": {
                "id": food_result.get("id"),
                "job_id": food_result.get("job_id"),
                "user_id": food_result.get("user_id"),
                "image_id": food_result.get("image_id"),
                "summary": food_result.get("summary"),
                "items": food_result.get("items"),
                "created_at": food_result.get("created_at"),
                "updated_at": food_result.get("updated_at"),
            },
        },
        "error": None,
    }


@router.get("/jobs/{job_id}/visualization")
def create_job_visualization(
    job_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    Create visualization image for one completed inference job.
    """

    job = get_job_or_404_and_check_owner(
        job_id=job_id,
        current_user=current_user,
    )

    if job.get("status") != "done":
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InferenceJobNotReady",
                "stage": "database",
                "message": "Inference job is not completed yet",
                "job_id": job_id,
                "status": job.get("status"),
                "hint": "Run this endpoint after the inference job status becomes done.",
            },
        )

    image_id = job.get("image_id")
    image_record = get_image_by_id(image_id)

    if image_record is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "ImageRecordNotFound",
                "stage": "database",
                "message": "Image record not found for this job",
                "job_id": job_id,
                "image_id": image_id,
                "hint": "Check whether the image record still exists in images table.",
            },
        )

    food_result = get_food_result_by_job_id(job_id)

    if food_result is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "FoodResultNotFound",
                "stage": "database",
                "message": "Food result not found for this job",
                "job_id": job_id,
                "hint": "The job may have failed before writing food_results, or the database was reset.",
            },
        )

    try:
        service = VisualizationService()
        visualization = service.create_job_visualization(
            job_id=job_id,
            image_record=image_record,
            food_result=food_result,
        )

        return {
            "success": True,
            "message": "Visualization created successfully",
            "data": {
                "job": {
                    "id": job.get("id"),
                    "user_id": job.get("user_id"),
                    "image_id": job.get("image_id"),
                    "status": job.get("status"),
                },
                "visualization": visualization,
            },
            "error": None,
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "VisualizationFileNotFound",
                "stage": "visualization",
                "message": str(exc),
                "job_id": job_id,
                "image_id": image_id,
                "storage_path": image_record.get("storage_path"),
                "hint": "The image record exists, but the physical image file was not found.",
            },
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "error_type": type(exc).__name__,
                "stage": "visualization",
                "message": "Visualization failed",
                "job_id": job_id,
                "image_id": image_id,
                "hint": "Visualization failed. Check visualization_service.py, image path, bbox format, and output directory permissions.",
            },
        ) from exc
