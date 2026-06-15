from typing import Any

from fastapi import APIRouter, HTTPException, Query, Depends
from pydantic import BaseModel, Field

from app.services.review_service import ReviewService
from app.auth.dependencies import require_developer_or_admin


router = APIRouter()


class UpdateReviewLabelRequest(BaseModel):
    manual_label: str = Field(..., description="Correct food label")
    review_status: str = Field(
        "labeled",
        description="pending / labeled / ignored",
    )
    note: str | None = Field(
        None,
        description="Optional review note",
    )


@router.get("/samples")
def list_review_samples(
    status: str | None = Query(
        None,
        description="Filter by review_status: pending / labeled / ignored",
    ),
    decision_status: str | None = Query(
        None,
        description="Filter by decision_status group: unknown / controversial",
    ),
    limit: int = Query(
        100,
        ge=1,
        le=500,
        description="Maximum number of samples to return",
    ),
    current_user: dict = Depends(require_developer_or_admin()),
):
    """
    List review samples.

    Developer-only endpoint.

    Required role:
    - developer
    - admin
    """

    service = ReviewService()

    samples = service.list_samples(
        status=status,
        decision_status=decision_status,
        limit=limit,
    )

    return {
        "success": True,
        "message": "Review samples retrieved successfully",
        "data": {
            "count": len(samples),
            "samples": samples,
            "requested_by": {
                "user_id": current_user.get("id"),
                "email": current_user.get("email"),
                "role": current_user.get("role"),
            },
        },
        "error": None,
    }


@router.get("/samples/{sample_id}")
def get_review_sample(
    sample_id: str,
    current_user: dict = Depends(require_developer_or_admin()),
):
    """
    Get one review sample.

    Developer-only endpoint.

    sample_id format:
    - unknown:{job_id}:{crop_id}
    - controversial:{job_id}:{crop_id}
    """

    service = ReviewService()

    sample = service.get_sample(sample_id)

    if sample is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "ReviewSampleNotFound",
                "stage": "review",
                "message": "Review sample not found",
                "sample_id": sample_id,
                "hint": "Use GET /api/review/samples to find valid sample_id values.",
            },
        )

    return {
        "success": True,
        "message": "Review sample retrieved successfully",
        "data": {
            "sample": sample,
            "requested_by": {
                "user_id": current_user.get("id"),
                "email": current_user.get("email"),
                "role": current_user.get("role"),
            },
        },
        "error": None,
    }


@router.patch("/samples/{sample_id}/label")
def update_review_sample_label(
    sample_id: str,
    request: UpdateReviewLabelRequest,
    current_user: dict = Depends(require_developer_or_admin()),
):
    """
    Update manual label for a review sample.

    Developer-only endpoint.

    Example body:
    {
      "manual_label": "braised_pork_rice",
      "review_status": "labeled",
      "note": "Actually rice with pork."
    }
    """

    allowed_status = {
        "pending",
        "labeled",
        "ignored",
    }

    if request.review_status not in allowed_status:
        raise HTTPException(
            status_code=400,
            detail={
                "error_type": "InvalidReviewStatus",
                "stage": "review",
                "message": "Invalid review_status",
                "review_status": request.review_status,
                "allowed_status": sorted(allowed_status),
            },
        )

    service = ReviewService()

    note = request.note

    if note:
        note = f"{note} | reviewed_by={current_user.get('email')}"
    else:
        note = f"reviewed_by={current_user.get('email')}"

    sample = service.update_sample_label(
        sample_id=sample_id,
        manual_label=request.manual_label,
        review_status=request.review_status,
        note=note,
    )

    if sample is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error_type": "ReviewSampleNotFound",
                "stage": "review",
                "message": "Review sample not found",
                "sample_id": sample_id,
                "hint": "Use GET /api/review/samples to find valid sample_id values.",
            },
        )

    return {
        "success": True,
        "message": "Review sample label updated successfully",
        "data": {
            "sample": sample,
            "reviewed_by": {
                "user_id": current_user.get("id"),
                "email": current_user.get("email"),
                "role": current_user.get("role"),
            },
        },
        "error": None,
    }