from typing import Any
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.auth.dependencies import get_current_user
from app.config import get_nutrition_settings
from app.schemas.meal import MealDetailResponse, MealListQuery, MealListResponse
from app.schemas.nutrition import NutritionResult
from app.services.meal_history_service import MealHistoryService
from app.services.nutrition_input_builder import build_nutrition_input
from app.services.openai_nutrition_service import OpenAINutritionService
from app.utils.exceptions import MealNotFoundError, MealValidationError, NutritionParseError, NutritionServiceError


router = APIRouter()


class NutritionEstimateRequest(BaseModel):
    detections: list[dict[str, Any]] = Field(..., min_length=1)


def _history_service() -> MealHistoryService:
    return MealHistoryService()


@router.get("/history", response_model=MealListResponse)
def list_my_nutrition_history(
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    meal_type: str | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    sort_order: str = Query("desc", pattern="^(asc|desc)$"),
    current_user: dict = Depends(get_current_user),
):
    """List current user's nutrition history via the nutrition namespace."""

    try:
        query = MealListQuery(
            date_from=date_from,
            date_to=date_to,
            meal_type=meal_type,
            page=page,
            page_size=page_size,
            sort_order=sort_order,
        )
        return _history_service().list_user_meals(
            user_id=current_user["id"],
            date_from=query.date_from,
            date_to=query.date_to,
            meal_type=query.meal_type,
            page=query.page,
            page_size=query.page_size,
            sort_order=query.sort_order,
        )
    except (MealValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/history/{meal_id}", response_model=MealDetailResponse)
def get_nutrition_history_detail(
    meal_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Return one current-user meal detail via the nutrition namespace."""

    try:
        return _history_service().get_user_meal_detail(
            user_id=current_user["id"],
            meal_id=meal_id,
        )
    except MealNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Meal not found.") from exc


@router.post(
    "/estimate",
    response_model=NutritionResult,
)
def estimate_nutrition(request: NutritionEstimateRequest):
    """Estimate nutrition from existing detection results."""

    settings = get_nutrition_settings()

    if not settings.nutrition_enabled:
        raise HTTPException(
            status_code=503,
            detail="Nutrition estimation is disabled.",
        )

    if not settings.has_api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured.",
        )

    if not settings.has_model:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_NUTRITION_MODEL is not configured.",
        )

    nutrition_input = build_nutrition_input(
        request.detections,
        include_uncertain=settings.nutrition_include_uncertain,
        minimum_confidence=settings.nutrition_min_confidence,
    )

    if not nutrition_input.get("foods"):
        raise HTTPException(
            status_code=400,
            detail="No eligible food detections were provided.",
        )

    try:
        return OpenAINutritionService(settings=settings).evaluate(nutrition_input)
    except NutritionParseError as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "code": getattr(exc, "code", "openai_response_invalid"),
                "message": str(exc) or "OpenAI returned invalid nutrition data.",
                "validation_issue_count": getattr(exc, "validation_issue_count", 0),
                "validation_issues": getattr(exc, "validation_issues", []),
            },
        ) from exc
    except NutritionServiceError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc) or "OpenAI nutrition service failed.",
        ) from exc
