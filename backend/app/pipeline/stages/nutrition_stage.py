from time import perf_counter
from typing import Any
import logging

from app.config import get_nutrition_settings
from app.services.openai_nutrition_service import METHOD, OpenAINutritionService
from app.utils.exceptions import NutritionParseError, NutritionServiceError, NutritionUnavailableError


logger = logging.getLogger(__name__)


class NutritionStage:
    """Evaluate nutrition and merge estimates back into detections."""

    name = "nutrition"

    def __init__(
        self,
        *,
        service: OpenAINutritionService | None = None,
    ):
        self.settings = get_nutrition_settings()
        self.service = service

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Add nutrition result to context without failing the inference job."""

        started = perf_counter()
        nutrition_input = context.get("nutrition_input") or {
            "foods": [],
            "metadata": {},
            "skipped_items": [],
        }
        input_item_count = len(nutrition_input.get("foods") or [])
        input_status_counts = self._input_status_counts(nutrition_input.get("foods") or [])

        if not self.settings.nutrition_enabled:
            return self._finish_with_status(
                context,
                started,
                status="disabled",
                input_item_count=input_item_count,
                provider_called=False,
                error={
                    "code": "openai_nutrition_disabled",
                    "message": "Nutrition estimation is disabled. Set OPENAI_NUTRITION_ENABLED=true and configure an OpenAI API key to enable it.",
                },
            )

        if not self.settings.has_api_key and self.service is None:
            return self._finish_with_status(
                context,
                started,
                status="unavailable",
                input_item_count=input_item_count,
                provider_called=False,
                error={
                    "code": "openai_api_key_missing",
                    "message": "OPENAI_NUTRITION_ENABLED is true, but OPENAI_API_KEY is not configured.",
                },
            )

        if not self.settings.has_model and self.service is None:
            return self._finish_with_status(
                context,
                started,
                status="unavailable",
                input_item_count=input_item_count,
                provider_called=False,
                error={
                    "code": "openai_model_not_configured",
                    "message": "OPENAI_NUTRITION_ENABLED is true, but OPENAI_NUTRITION_MODEL is not configured.",
                },
            )

        try:
            service = self.service or OpenAINutritionService(settings=self.settings)
            result = service.evaluate(nutrition_input)
            result_payload = result.model_dump()
            context["nutrition"] = {
                "status": "succeeded",
                "provider": "openai",
                "model": self.settings.openai_nutrition_model or None,
                "request_count": 1 if self.service is None else None,
                "warnings": [],
                "error": None,
                **result_payload,
            }
            self._merge_items_into_detections(context, result_payload["items"])
            context.setdefault("summary", {})["nutrition"] = {
                "status": "succeeded",
                "totals": result_payload["totals"],
                "meal_advice": result_payload["meal_advice"],
                "method": result_payload["method"],
            }

            latency_ms = round((perf_counter() - started) * 1000, 2)
            context.setdefault("stages", {})[self.name] = {
                "stage": self.name,
                "status": "succeeded",
                "latency_ms": latency_ms,
                "started": True,
                "effective_enabled": True,
                "input_item_count": input_item_count,
                **input_status_counts,
                "provider_response_item_count": len(result_payload["items"]),
                "provider_called": True,
                "request_count": 1 if self.service is None else None,
                "duration_ms": latency_ms,
                "included_item_count": result.totals.included_item_count,
                "excluded_item_count": result.totals.excluded_item_count,
            }
            logger.info(
                "Nutrition stage succeeded: job_id=%s included=%s excluded=%s",
                context.get("job_id"),
                result.totals.included_item_count,
                result.totals.excluded_item_count,
            )
            return context
        except NutritionUnavailableError as exc:
            return self._finish_with_status(
                context,
                started,
                status="unavailable",
                input_item_count=input_item_count,
                provider_called=True,
                error=self._error_payload(exc),
            )
        except (NutritionParseError, NutritionServiceError) as exc:
            logger.warning(
                "Nutrition stage failed without failing job: job_id=%s error=%s",
                context.get("job_id"),
                type(exc).__name__,
            )
            return self._finish_with_status(
                context,
                started,
                status="failed",
                input_item_count=input_item_count,
                provider_called=True,
                error=self._error_payload(exc),
            )
        except Exception:
            logger.exception(
                "Unexpected nutrition stage failure: job_id=%s",
                context.get("job_id"),
            )
            return self._finish_with_status(
                context,
                started,
                status="failed",
                input_item_count=input_item_count,
                provider_called=True,
                error={
                    "code": "openai_response_invalid",
                    "message": "Nutrition estimation failed unexpectedly.",
                },
            )

    def _merge_items_into_detections(
        self,
        context: dict[str, Any],
        items: list[dict[str, Any]],
    ) -> None:
        detections = context.get("detections") or []
        detection_by_index = {
            detection.get("detection_index"): detection
            for detection in detections
            if isinstance(detection, dict)
        }

        for item in items:
            detection = detection_by_index.get(item.get("detection_index"))
            if detection is None:
                continue
            existing = detection.get("nutrition")
            nutrition = existing.copy() if isinstance(existing, dict) else {}
            nutrition.update(item)
            nutrition.setdefault("status", "succeeded")
            nutrition.setdefault("error", None)
            detection["nutrition"] = nutrition

    def _finish_with_status(
        self,
        context: dict[str, Any],
        started: float,
        *,
        status: str,
        input_item_count: int = 0,
        provider_called: bool = False,
        error: Any | None = None,
    ) -> dict[str, Any]:
        latency_ms = round((perf_counter() - started) * 1000, 2)
        payload = {
            "status": status,
            "provider": "openai",
            "model": self.settings.openai_nutrition_model or None,
            "method": METHOD,
            "items": [],
            "totals": None,
            "meal_advice": None,
            "warnings": [],
            "error": error,
        }

        context["nutrition"] = payload
        self._mark_detections_with_nutrition_status(
            context,
            status=status,
            error=error,
        )
        context.setdefault("summary", {})["nutrition"] = payload
        context.setdefault("stages", {})[self.name] = {
            "stage": self.name,
            "status": status,
            "latency_ms": latency_ms,
            "started": True,
            "effective_enabled": self.settings.effectively_enabled,
            "input_item_count": input_item_count,
            **self._input_status_counts((context.get("nutrition_input") or {}).get("foods") or []),
            "provider_response_item_count": 0,
            "provider_called": provider_called,
            "request_count": 0,
            "duration_ms": latency_ms,
            "error": error,
        }

        logger.info(
            "Nutrition stage completed with status: job_id=%s status=%s",
            context.get("job_id"),
            status,
        )
        return context

    def _error_payload(self, exc: Exception) -> dict[str, str]:
        message = str(exc) or type(exc).__name__
        code = getattr(exc, "code", None)
        if not code and isinstance(exc, NutritionUnavailableError):
            if "API_KEY" in message:
                code = "openai_api_key_missing"
            elif "MODEL" in message:
                code = "openai_model_not_configured"
            else:
                code = "openai_nutrition_disabled"
        if not code and isinstance(exc, NutritionParseError):
            code = "openai_response_invalid"
        if not code:
            code = "openai_response_invalid"

        return {
            "code": code,
            "message": message,
            **(
                {"validation_issue_count": getattr(exc, "validation_issue_count")}
                if hasattr(exc, "validation_issue_count")
                else {}
            ),
        }

    def _mark_detections_with_nutrition_status(
        self,
        context: dict[str, Any],
        *,
        status: str,
        error: Any | None,
    ) -> None:
        detections = context.get("detections") or []
        error_code = error.get("code") if isinstance(error, dict) else None
        for detection in detections:
            if not isinstance(detection, dict):
                continue
            existing = detection.get("nutrition")
            nutrition = existing.copy() if isinstance(existing, dict) else {}
            nutrition["status"] = status
            nutrition["error"] = error
            if error_code:
                nutrition["nutrition_unavailable_reason"] = error_code
            detection["nutrition"] = nutrition

    def _input_status_counts(self, foods: list[dict[str, Any]]) -> dict[str, int]:
        counts = {"classified_count": 0, "controversial_count": 0, "unknown_count": 0}
        for food in foods:
            status = food.get("decision_status")
            if status == "classified":
                counts["classified_count"] += 1
            elif status == "controversial":
                counts["controversial_count"] += 1
            elif status == "unknown":
                counts["unknown_count"] += 1
        return counts
