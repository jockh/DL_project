from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo
import json
import logging
import sqlite3
import time
import uuid

from app.database.db import db_session
from app.repositories.meal_repository import MealRepository
from app.utils.exceptions import (
    DuplicateMealError,
    MealNotFoundError,
    MealPersistenceError,
    MealValidationError,
)


logger = logging.getLogger(__name__)

TAIPEI_TZ = ZoneInfo("Asia/Taipei")
VALID_MEAL_TYPES = {"breakfast", "lunch", "dinner", "snack", "other", None}

MEAL_TYPE_DISPLAY = {
    "breakfast": "早餐",
    "lunch": "午餐",
    "dinner": "晚餐",
    "snack": "點心",
    "other": "其他",
    None: "未分類",
}

BALANCE_LEVEL_DISPLAY = {
    "balanced": "均衡",
    "slightly_unbalanced": "稍不均衡",
    "unbalanced": "不均衡",
    "high": "偏高",
    "medium": "中等",
    "low": "偏低",
    None: "未評估",
}


class MealHistoryService:
    """Application service for user nutrition history."""

    def __init__(self, repository: MealRepository | None = None):
        self.repository = repository or MealRepository()

    def create_meal_from_nutrition_result(
        self,
        *,
        user_id: str,
        job_id: str,
        image_id: str,
        detections: list[dict[str, Any]],
        nutrition_result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """
        Persist a succeeded nutrition result as one meal.

        Failed/unavailable nutrition results are intentionally not persisted as
        meal rows, keeping the ordinary history list focused on usable records.
        """

        if nutrition_result.get("status") != "succeeded":
            return None

        recorded_at = self._now_taipei()
        meal_date = recorded_at.date().isoformat()
        detection_by_index: dict[int, dict[str, Any]] = {}
        for det in detections:
            if not isinstance(det, dict) or det.get("detection_index") is None:
                continue
            detection_by_index[int(det["detection_index"])] = det
        items = nutrition_result.get("items") or []
        if not items:
            return None

        last_error: Exception | None = None
        for _attempt in range(3):
            try:
                with db_session() as conn:
                    existing = self.repository.get_meal_by_job_id(conn, job_id)
                    if existing is not None:
                        return {
                            "meal_id": existing["id"],
                            "meal_date": existing["meal_date"],
                            "meal_number": existing["meal_number"],
                            "already_exists": True,
                        }

                    meal_number = self.repository.next_meal_number(
                        conn,
                        user_id=user_id,
                        meal_date=meal_date,
                    )
                    meal_id = str(uuid.uuid4())
                    now_iso = recorded_at.isoformat()
                    meal = self._build_meal_row(
                        meal_id=meal_id,
                        user_id=user_id,
                        job_id=job_id,
                        image_id=image_id,
                        meal_date=meal_date,
                        meal_number=meal_number,
                        recorded_at=now_iso,
                        nutrition_result=nutrition_result,
                    )
                    self.repository.insert_meal(conn, meal)

                    for item in items:
                        detection = detection_by_index.get(int(item.get("detection_index")))
                        self.repository.insert_meal_item(
                            conn,
                            self._build_meal_item_row(
                                meal_id=meal_id,
                                item=item,
                                detection=detection or {},
                                now_iso=now_iso,
                            ),
                        )

                    logger.info(
                        "Meal history created: user_id=%s job_id=%s meal_id=%s meal_date=%s meal_number=%s item_count=%s",
                        user_id,
                        job_id,
                        meal_id,
                        meal_date,
                        meal_number,
                        len(items),
                    )
                    return {
                        "meal_id": meal_id,
                        "meal_date": meal_date,
                        "meal_number": meal_number,
                        "already_exists": False,
                    }
            except sqlite3.IntegrityError as exc:
                last_error = exc
                message = str(exc).lower()
                if "meals.job_id" in message or "job_id" in message:
                    existing = self._wait_for_existing_meal(job_id)
                    if existing is not None:
                        return {
                            "meal_id": existing["id"],
                            "meal_date": existing["meal_date"],
                            "meal_number": existing["meal_number"],
                            "already_exists": True,
                        }
                    raise DuplicateMealError("Meal already exists for this job.") from exc
                if "user_id" in message and "meal_date" in message:
                    continue
                continue
            except Exception as exc:
                raise MealPersistenceError("Failed to create meal history.") from exc

        raise MealPersistenceError("Failed to allocate a unique meal number.") from last_error

    def _wait_for_existing_meal(self, job_id: str) -> dict[str, Any] | None:
        for _ in range(5):
            with db_session() as conn:
                existing = self.repository.get_meal_by_job_id(conn, job_id)
            if existing is not None:
                return existing
            time.sleep(0.01)
        return None

    def list_user_meals(
        self,
        *,
        user_id: str,
        date_from: date | None = None,
        date_to: date | None = None,
        meal_type: str | None = None,
        page: int = 1,
        page_size: int = 20,
        sort_order: str = "desc",
    ) -> dict[str, Any]:
        """List succeeded meals for one user."""

        self._validate_filters(date_from, date_to, meal_type)
        rows, total = self.repository.list_user_meals(
            user_id=user_id,
            date_from=date_from,
            date_to=date_to,
            meal_type=meal_type,
            page=page,
            page_size=page_size,
            sort_order=sort_order,
        )
        total_pages = (total + page_size - 1) // page_size if total else 0
        return {
            "items": [self._format_meal_list_item(row) for row in rows],
            "pagination": {
                "page": page,
                "page_size": page_size,
                "total_items": total,
                "total_pages": total_pages,
                "has_next": page < total_pages,
                "has_previous": page > 1 and total_pages > 0,
            },
            "filters": {
                "date_from": date_from.isoformat() if date_from else None,
                "date_to": date_to.isoformat() if date_to else None,
                "meal_type": meal_type,
                "sort_order": sort_order,
            },
        }

    def get_user_meal_detail(self, *, user_id: str, meal_id: str) -> dict[str, Any]:
        """Get a meal detail owned by a user."""

        meal = self.repository.get_user_meal(user_id=user_id, meal_id=meal_id)
        if meal is None:
            raise MealNotFoundError("Meal not found.")

        items = self.repository.get_meal_items(meal_id)
        return self._format_meal_detail(meal, items)

    def update_user_meal(
        self,
        *,
        user_id: str,
        meal_id: str,
        meal_type: str | None,
    ) -> dict[str, Any]:
        """Update the user-editable meal type."""

        if meal_type not in VALID_MEAL_TYPES:
            raise MealValidationError("Invalid meal_type.")

        updated = self.repository.update_user_meal(
            user_id=user_id,
            meal_id=meal_id,
            meal_type=meal_type,
            updated_at=self._now_taipei().isoformat(),
        )
        if not updated:
            raise MealNotFoundError("Meal not found.")
        return self.get_user_meal_detail(user_id=user_id, meal_id=meal_id)

    def delete_user_meal(self, *, user_id: str, meal_id: str) -> dict[str, Any]:
        """Delete a user-owned meal."""

        deleted = self.repository.delete_user_meal(user_id=user_id, meal_id=meal_id)
        if not deleted:
            raise MealNotFoundError("Meal not found.")
        return {"status": "deleted", "meal_id": meal_id}

    def get_user_calorie_trend(
        self,
        *,
        user_id: str,
        date_from: date | None,
        date_to: date | None,
        group_by: str = "meal",
    ) -> dict[str, Any]:
        """Return chart-ready calorie trend data."""

        if group_by not in {"meal", "day"}:
            raise MealValidationError("Invalid group_by.")

        if date_to is None:
            date_to = self._today_taipei()
        if date_from is None:
            date_from = date_to - timedelta(days=6)
        self._validate_filters(date_from, date_to, None)

        date_from_str = date_from.isoformat()
        date_to_str = date_to.isoformat()

        if group_by == "day":
            rows = self.repository.calorie_trend_by_day(
                user_id=user_id,
                date_from=date_from_str,
                date_to=date_to_str,
            )
            points = [self._format_daily_point(row) for row in rows]
            return {
                "group_by": "day",
                "date_from": date_from_str,
                "date_to": date_to_str,
                "points": points,
                "summary": None,
            }

        rows = self.repository.calorie_trend_by_meal(
            user_id=user_id,
            date_from=date_from_str,
            date_to=date_to_str,
        )
        points = [self._format_meal_trend_point(row) for row in rows]
        calories = [point["calories_kcal"] for point in points]
        return {
            "group_by": "meal",
            "date_from": date_from_str,
            "date_to": date_to_str,
            "points": points,
            "summary": {
                "point_count": len(points),
                "average_calories_kcal": round(sum(calories) / len(calories), 2) if calories else 0,
                "minimum_calories_kcal": min(calories) if calories else 0,
                "maximum_calories_kcal": max(calories) if calories else 0,
            },
        }

    def get_today_nutrition_summary(self, *, user_id: str) -> dict[str, Any]:
        """Return today's nutrition summary using Asia/Taipei date."""

        today = self._today_taipei().isoformat()
        meals = self.repository.today_summary(user_id=user_id, meal_date=today)
        return {
            "date": today,
            "meal_count": len(meals),
            "total_calories_kcal": round(sum(self._float(row.get("total_calories_kcal")) for row in meals), 2),
            "total_protein_g": round(sum(self._float(row.get("total_protein_g")) for row in meals), 2),
            "total_fat_g": round(sum(self._float(row.get("total_fat_g")) for row in meals), 2),
            "total_carbohydrate_g": round(sum(self._float(row.get("total_carbohydrate_g")) for row in meals), 2),
            "meals": [
                {
                    "meal_id": row["id"],
                    "meal_number": row["meal_number"],
                    "meal_type": row.get("meal_type"),
                    "total_calories_kcal": self._float(row.get("total_calories_kcal")),
                }
                for row in meals
            ],
        }

    def _build_meal_row(
        self,
        *,
        meal_id: str,
        user_id: str,
        job_id: str,
        image_id: str,
        meal_date: str,
        meal_number: int,
        recorded_at: str,
        nutrition_result: dict[str, Any],
    ) -> dict[str, Any]:
        totals = nutrition_result.get("totals") or {}
        advice = nutrition_result.get("meal_advice") or {}
        return {
            "id": meal_id,
            "user_id": user_id,
            "job_id": job_id,
            "image_id": image_id,
            "meal_date": meal_date,
            "meal_number": meal_number,
            "meal_type": None,
            "recorded_at": recorded_at,
            "total_calories_kcal": self._nonnegative(totals.get("calories_kcal")),
            "total_weight_g": self._nonnegative(totals.get("estimated_weight_g")),
            "calories_min_kcal": self._nonnegative(totals.get("calories_min_kcal")),
            "calories_max_kcal": self._nonnegative(totals.get("calories_max_kcal")),
            "total_protein_g": self._nonnegative(totals.get("protein_g")),
            "total_fat_g": self._nonnegative(totals.get("fat_g")),
            "total_carbohydrate_g": self._nonnegative(totals.get("carbohydrate_g")),
            "meal_summary": advice.get("meal_summary"),
            "nutritional_summary": advice.get("nutritional_summary"),
            "balance_level": advice.get("balance_level"),
            "positive_aspects_json": self._json_dumps(advice.get("positive_aspects") or []),
            "main_concerns_json": self._json_dumps(advice.get("main_concerns") or []),
            "recommendations_json": self._json_dumps(advice.get("recommendations") or []),
            "disclaimer": advice.get("disclaimer"),
            "nutrition_status": "succeeded",
            "nutrition_method": nutrition_result.get("method"),
            "created_at": recorded_at,
            "updated_at": recorded_at,
        }

    def _build_meal_item_row(
        self,
        *,
        meal_id: str,
        item: dict[str, Any],
        detection: dict[str, Any],
        now_iso: str,
    ) -> dict[str, Any]:
        volume_raw = detection.get("volume")
        area_raw = detection.get("area")
        weight_raw = detection.get("weight")
        classification_raw = detection.get("classification")
        decision_raw = detection.get("decision")
        volume: dict[str, Any] = volume_raw if isinstance(volume_raw, dict) else {}
        area: dict[str, Any] = area_raw if isinstance(area_raw, dict) else {}
        weight: dict[str, Any] = weight_raw if isinstance(weight_raw, dict) else {}
        classification: dict[str, Any] = classification_raw if isinstance(classification_raw, dict) else {}
        decision: dict[str, Any] = decision_raw if isinstance(decision_raw, dict) else {}
        detection_index = item.get("detection_index")
        if detection_index is None:
            raise MealPersistenceError("Nutrition item is missing detection_index.")

        return {
            "id": str(uuid.uuid4()),
            "meal_id": meal_id,
            "detection_index": int(detection_index),
            "food_name": item.get("food_name") or detection.get("food_name") or classification.get("food_name") or "unknown_food",
            "display_name": item.get("display_name_zh") or detection.get("display_name"),
            "decision_status": item.get("decision_status") or detection.get("decision_status") or decision.get("decision_status"),
            "recognition_confidence": self._optional_float(
                detection.get("classification_confidence")
                or detection.get("confidence")
                or classification.get("confidence")
            ),
            "estimated_area_cm2": self._optional_float(
                detection.get("estimated_area_cm2") or area.get("estimated_area_cm2")
            ),
            "area_method": detection.get("area_method") or area.get("method"),
            "area_status": detection.get("area_status") or area.get("status"),
            "estimated_volume_cm3": self._optional_float(
                item.get("estimated_volume_cm3")
                or volume.get("estimated_volume_cm3")
                or detection.get("estimated_volume_cm3")
            ),
            "volume_min_cm3": self._optional_float(volume.get("volume_min_cm3")),
            "volume_max_cm3": self._optional_float(volume.get("volume_max_cm3")),
            "volume_confidence": self._optional_float(
                item.get("volume_confidence")
                or detection.get("volume_confidence")
                or volume.get("confidence")
            ),
            "volume_status": item.get("volume_status") or detection.get("volume_status") or volume.get("status"),
            "volume_error_code": (
                item.get("volume_error_code")
                or detection.get("volume_error_code")
                or ((volume.get("error") or {}).get("code") if isinstance(volume.get("error"), dict) else None)
            ),
            "estimated_weight_g": self._optional_float(
                item.get("estimated_weight_g")
                or weight.get("estimated_weight_g")
                or detection.get("estimated_weight_g")
            ),
            "weight_min_g": self._optional_float(weight.get("weight_min_g")),
            "weight_max_g": self._optional_float(weight.get("weight_max_g")),
            "preparation": detection.get("preparation") or item.get("preparation"),
            "calories_kcal": self._nonnegative(item.get("calories_kcal")),
            "calories_min_kcal": self._nonnegative(item.get("calories_min_kcal")),
            "calories_max_kcal": self._nonnegative(item.get("calories_max_kcal")),
            "protein_g": self._nonnegative(item.get("protein_g")),
            "fat_g": self._nonnegative(item.get("fat_g")),
            "carbohydrate_g": self._nonnegative(item.get("carbohydrate_g")),
            "nutrition_confidence": self._optional_float(item.get("nutrition_confidence")),
            "assumptions_json": self._json_dumps(item.get("assumptions") or []),
            "include_in_total": bool(item.get("include_in_total", True)),
            "exclusion_reason": item.get("exclusion_reason"),
            "created_at": now_iso,
            "updated_at": now_iso,
        }

    def _format_meal_list_item(self, row: dict[str, Any]) -> dict[str, Any]:
        food_names = [
            name
            for name in str(row.get("food_names") or "").split("||")
            if name
        ]
        return {
            "meal_id": row["id"],
            "meal_date": row["meal_date"],
            "meal_number": row["meal_number"],
            "meal_label": f"第 {row['meal_number']} 餐",
            "meal_type": row.get("meal_type"),
            "meal_type_display": MEAL_TYPE_DISPLAY.get(row.get("meal_type"), "未分類"),
            "recorded_at": row["recorded_at"],
            "food_count": int(row.get("food_count") or 0),
            "food_names": food_names,
            "total_calories_kcal": self._float(row.get("total_calories_kcal")),
            "total_weight_g": self._float(row.get("total_weight_g")),
            "calories_min_kcal": self._float(row.get("calories_min_kcal")),
            "calories_max_kcal": self._float(row.get("calories_max_kcal")),
            "total_protein_g": self._float(row.get("total_protein_g")),
            "total_fat_g": self._float(row.get("total_fat_g")),
            "total_carbohydrate_g": self._float(row.get("total_carbohydrate_g")),
            "balance_level": row.get("balance_level"),
            "balance_level_display": BALANCE_LEVEL_DISPLAY.get(row.get("balance_level"), "未評估"),
        }

    def _format_meal_detail(
        self,
        meal: dict[str, Any],
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "meal_id": meal["id"],
            "meal_date": meal["meal_date"],
            "meal_number": meal["meal_number"],
            "meal_label": f"第 {meal['meal_number']} 餐",
            "meal_type": meal.get("meal_type"),
            "meal_type_display": MEAL_TYPE_DISPLAY.get(meal.get("meal_type"), "未分類"),
            "recorded_at": meal["recorded_at"],
            "totals": {
                "calories_kcal": self._float(meal.get("total_calories_kcal")),
                "estimated_weight_g": self._float(meal.get("total_weight_g")),
                "calories_min_kcal": self._float(meal.get("calories_min_kcal")),
                "calories_max_kcal": self._float(meal.get("calories_max_kcal")),
                "protein_g": self._float(meal.get("total_protein_g")),
                "fat_g": self._float(meal.get("total_fat_g")),
                "carbohydrate_g": self._float(meal.get("total_carbohydrate_g")),
            },
            "items": [self._format_meal_item(item) for item in items],
            "meal_advice": {
                "meal_summary": meal.get("meal_summary"),
                "nutritional_summary": meal.get("nutritional_summary"),
                "balance_level": meal.get("balance_level"),
                "positive_aspects": self._json_load_list(meal.get("positive_aspects_json")),
                "main_concerns": self._json_load_list(meal.get("main_concerns_json")),
                "recommendations": self._json_load_list(meal.get("recommendations_json")),
                "disclaimer": meal.get("disclaimer"),
            },
        }

    def _format_meal_item(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "meal_item_id": item["id"],
            "detection_index": item["detection_index"],
            "food_name": item["food_name"],
            "display_name": item.get("display_name"),
            "decision_status": item.get("decision_status"),
            "recognition_confidence": self._optional_float(item.get("recognition_confidence")),
            "estimated_area_cm2": self._optional_float(item.get("estimated_area_cm2")),
            "area_method": item.get("area_method"),
            "area_status": item.get("area_status"),
            "estimated_volume_cm3": self._optional_float(item.get("estimated_volume_cm3")),
            "volume_min_cm3": self._optional_float(item.get("volume_min_cm3")),
            "volume_max_cm3": self._optional_float(item.get("volume_max_cm3")),
            "volume_confidence": self._optional_float(item.get("volume_confidence")),
            "volume_status": item.get("volume_status"),
            "volume_error_code": item.get("volume_error_code"),
            "estimated_weight_g": self._optional_float(item.get("estimated_weight_g")),
            "calories_kcal": self._float(item.get("calories_kcal")),
            "calories_min_kcal": self._float(item.get("calories_min_kcal")),
            "calories_max_kcal": self._float(item.get("calories_max_kcal")),
            "protein_g": self._float(item.get("protein_g")),
            "fat_g": self._float(item.get("fat_g")),
            "carbohydrate_g": self._float(item.get("carbohydrate_g")),
            "nutrition_confidence": self._optional_float(item.get("nutrition_confidence")),
            "assumptions": self._json_load_list(item.get("assumptions_json")),
            "include_in_total": bool(item.get("include_in_total")),
            "exclusion_reason": item.get("exclusion_reason"),
        }

    def _format_meal_trend_point(self, row: dict[str, Any]) -> dict[str, Any]:
        month_day = self._month_day(row["meal_date"])
        return {
            "meal_id": row["id"],
            "date": row["meal_date"],
            "recorded_at": row["recorded_at"],
            "meal_number": row["meal_number"],
            "meal_type": row.get("meal_type"),
            "label": f"{month_day} 第{row['meal_number']}餐",
            "calories_kcal": self._float(row.get("total_calories_kcal")),
            "calories_min_kcal": self._float(row.get("calories_min_kcal")),
            "calories_max_kcal": self._float(row.get("calories_max_kcal")),
        }

    def _format_daily_point(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "date": row["meal_date"],
            "label": self._month_day(row["meal_date"]),
            "total_calories_kcal": self._float(row.get("total_calories_kcal")),
            "total_protein_g": self._float(row.get("total_protein_g")),
            "total_fat_g": self._float(row.get("total_fat_g")),
            "total_carbohydrate_g": self._float(row.get("total_carbohydrate_g")),
            "meal_count": int(row.get("meal_count") or 0),
        }

    def _validate_filters(
        self,
        date_from: date | None,
        date_to: date | None,
        meal_type: str | None,
    ) -> None:
        if date_from and date_to and date_from > date_to:
            raise MealValidationError("date_from cannot be later than date_to.")
        if meal_type not in VALID_MEAL_TYPES:
            raise MealValidationError("Invalid meal_type.")

    def _now_taipei(self) -> datetime:
        return datetime.now(timezone.utc).astimezone(TAIPEI_TZ)

    def _today_taipei(self) -> date:
        return self._now_taipei().date()

    def _json_dumps(self, value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    def _json_load_list(self, value: str | None) -> list[str]:
        if not value:
            return []
        try:
            decoded = json.loads(value)
        except Exception:
            logger.warning("Broken meal history JSON list encountered")
            return []
        if not isinstance(decoded, list):
            return []
        return [str(item) for item in decoded]

    def _float(self, value: Any) -> float:
        try:
            return round(float(value), 2)
        except (TypeError, ValueError):
            return 0.0

    def _nonnegative(self, value: Any) -> float:
        return max(0.0, self._float(value))

    def _optional_float(self, value: Any) -> float | None:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if numeric >= 0 else None

    def _month_day(self, date_text: str) -> str:
        try:
            parsed = date.fromisoformat(date_text)
            return f"{parsed.month}/{parsed.day}"
        except ValueError:
            return date_text
