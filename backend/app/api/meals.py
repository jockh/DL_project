from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError

from app.auth.dependencies import get_current_user
from app.schemas.meal import (
    CalorieTrendResponse,
    MealDeleteResponse,
    MealDetailResponse,
    MealListQuery,
    MealListResponse,
    MealUpdateRequest,
    TodayNutritionSummaryResponse,
)
from app.services.meal_history_service import MealHistoryService
from app.utils.exceptions import MealNotFoundError, MealValidationError


router = APIRouter()


def _service() -> MealHistoryService:
    return MealHistoryService()


def _parse_query_or_400(**kwargs) -> MealListQuery:
    try:
        return MealListQuery(**kwargs)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("", response_model=MealListResponse)
def list_my_meals(
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    meal_type: str | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    sort_order: str = Query("desc", pattern="^(asc|desc)$"),
    current_user: dict = Depends(get_current_user),
):
    """List current user's nutrition history."""

    query = _parse_query_or_400(
        date_from=date_from,
        date_to=date_to,
        meal_type=meal_type,
        page=page,
        page_size=page_size,
        sort_order=sort_order,
    )
    try:
        return _service().list_user_meals(
            user_id=current_user["id"],
            date_from=query.date_from,
            date_to=query.date_to,
            meal_type=query.meal_type,
            page=query.page,
            page_size=query.page_size,
            sort_order=query.sort_order,
        )
    except MealValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/calorie-trend", response_model=CalorieTrendResponse)
def get_calorie_trend(
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    group_by: str = Query("meal", pattern="^(meal|day)$"),
    current_user: dict = Depends(get_current_user),
):
    """Return chart-ready calorie trend points."""

    try:
        return _service().get_user_calorie_trend(
            user_id=current_user["id"],
            date_from=date_from,
            date_to=date_to,
            group_by=group_by,
        )
    except MealValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/today-summary", response_model=TodayNutritionSummaryResponse)
def get_today_summary(current_user: dict = Depends(get_current_user)):
    """Return today's nutrition summary for the current user."""

    return _service().get_today_nutrition_summary(user_id=current_user["id"])


@router.get("/{meal_id}", response_model=MealDetailResponse)
def get_meal_detail(
    meal_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Return one current-user meal detail."""

    try:
        return _service().get_user_meal_detail(
            user_id=current_user["id"],
            meal_id=meal_id,
        )
    except MealNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Meal not found.") from exc


@router.patch("/{meal_id}", response_model=MealDetailResponse)
def update_meal(
    meal_id: str,
    request: MealUpdateRequest,
    current_user: dict = Depends(get_current_user),
):
    """Update the current user's meal type."""

    try:
        return _service().update_user_meal(
            user_id=current_user["id"],
            meal_id=meal_id,
            meal_type=request.meal_type,
        )
    except MealNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Meal not found.") from exc
    except MealValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{meal_id}", response_model=MealDeleteResponse)
def delete_meal(
    meal_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Delete the current user's meal without deleting image/job/food_results."""

    try:
        return _service().delete_user_meal(
            user_id=current_user["id"],
            meal_id=meal_id,
        )
    except MealNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Meal not found.") from exc
