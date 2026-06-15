from time import perf_counter
from typing import Any
import logging

from app.config import get_nutrition_settings
from app.services.nutrition_input_builder import build_nutrition_input


logger = logging.getLogger(__name__)


class NutritionInputStage:
    """Build nutrition input from pipeline detections."""

    name = "nutrition_input"

    def __init__(
        self,
        *,
        include_uncertain: bool | None = None,
        minimum_confidence: float | None = None,
    ):
        settings = get_nutrition_settings()
        self.include_uncertain = (
            settings.nutrition_include_uncertain
            if include_uncertain is None
            else include_uncertain
        )
        self.minimum_confidence = (
            settings.nutrition_min_confidence
            if minimum_confidence is None
            else minimum_confidence
        )

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Add nutrition_input to the pipeline context."""

        started = perf_counter()
        detections = context.get("detections") or []
        nutrition_input = build_nutrition_input(
            detections=detections,
            include_uncertain=self.include_uncertain,
            minimum_confidence=self.minimum_confidence,
        )

        context["nutrition_input"] = nutrition_input
        metadata = nutrition_input.get("metadata", {})
        latency_ms = round((perf_counter() - started) * 1000, 2)

        status = {
            "stage": self.name,
            "status": "succeeded",
            "latency_ms": latency_ms,
            "included_food_count": metadata.get("included_food_count", 0),
            "skipped_food_count": metadata.get("skipped_food_count", 0),
        }

        logger.info(
            "Nutrition input built: job_id=%s foods=%s skipped=%s",
            context.get("job_id"),
            status["included_food_count"],
            status["skipped_food_count"],
        )

        context.setdefault("stages", {})[self.name] = status
        return context
