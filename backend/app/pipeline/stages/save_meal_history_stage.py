from time import perf_counter
from typing import Any
import logging

from app.services.meal_history_service import MealHistoryService


logger = logging.getLogger(__name__)


class SaveMealHistoryStage:
    """Persist succeeded nutrition output into structured meal history."""

    name = "meal_history"

    def __init__(self, service: MealHistoryService | None = None):
        self.service = service or MealHistoryService()

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Save meal history without failing the completed inference result."""

        started = perf_counter()
        nutrition = context.get("nutrition") or {}
        job_id = context.get("job_id")
        user_id = context.get("user_id")
        image_id = context.get("image_id")

        if nutrition.get("status") != "succeeded":
            return self._finish(
                context,
                started,
                status="skipped",
                reason="nutrition_not_succeeded",
            )

        try:
            result = self.service.create_meal_from_nutrition_result(
                user_id=str(user_id),
                job_id=str(job_id),
                image_id=str(image_id),
                detections=context.get("detections") or [],
                nutrition_result=nutrition,
            )
            if result is None:
                return self._finish(
                    context,
                    started,
                    status="skipped",
                    reason="no_persistable_nutrition",
                )

            payload = {
                "status": "succeeded",
                "meal_id": result["meal_id"],
                "meal_date": result["meal_date"],
                "meal_number": result["meal_number"],
                "item_count": len(nutrition.get("items") or []),
                "error": None,
                "already_exists": bool(result.get("already_exists")),
            }
            self._attach_payload(context, payload)
            context.setdefault("stages", {})[self.name] = {
                "stage": self.name,
                "status": "succeeded",
                "latency_ms": round((perf_counter() - started) * 1000, 2),
                "item_count": payload["item_count"],
            }
            logger.info(
                "Meal history saved: user_id=%s job_id=%s meal_id=%s",
                user_id,
                job_id,
                payload["meal_id"],
            )
            return context
        except Exception as exc:
            logger.exception(
                "Meal history save failed: user_id=%s job_id=%s",
                user_id,
                job_id,
            )
            return self._finish(
                context,
                started,
                status="failed",
                error={
                    "code": "nutrition_storage_failed",
                    "message": "Nutrition was estimated, but saving nutrition history failed.",
                },
                internal_error_type=type(exc).__name__,
            )

    def _finish(
        self,
        context: dict[str, Any],
        started: float,
        *,
        status: str,
        reason: str | None = None,
        error: dict[str, str] | None = None,
        internal_error_type: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "meal_id": None,
            "item_count": 0,
            "error": error,
        }
        if reason:
            payload["reason"] = reason

        self._attach_payload(context, payload)
        context.setdefault("stages", {})[self.name] = {
            "stage": self.name,
            "status": status,
            "reason": reason,
            "error": error,
            "internal_error_type": internal_error_type,
            "latency_ms": round((perf_counter() - started) * 1000, 2),
        }
        return context

    def _attach_payload(self, context: dict[str, Any], payload: dict[str, Any]) -> None:
        context["meal_history"] = payload
        context["nutrition_storage"] = payload
        context.setdefault("summary", {})["meal_history"] = payload
        context.setdefault("summary", {})["nutrition_storage"] = payload
