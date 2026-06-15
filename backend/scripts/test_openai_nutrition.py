from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from dataclasses import replace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_nutrition_settings  # noqa: E402
from app.schemas.nutrition import MealAdvice, NutritionItemEstimate, NutritionResult, NutritionTotals  # noqa: E402
from app.services.openai_nutrition_service import OpenAINutritionService  # noqa: E402
from app.services.openai_network_diagnostics import connection_diagnostic_payload  # noqa: E402
from app.utils.exceptions import NutritionServiceError  # noqa: E402


class _ParsedMessage:
    def __init__(self, parsed):
        self.parsed = parsed


class _Choice:
    def __init__(self, parsed):
        self.message = _ParsedMessage(parsed)


class _Response:
    def __init__(self, parsed):
        self.choices = [_Choice(parsed)]


class _MockParser:
    def parse(self, **kwargs):
        return _Response(
            NutritionResult(
                items=[
                    NutritionItemEstimate(
                        detection_index=0,
                        food_name="fried_rice",
                        display_name_zh="fried rice",
                        decision_status="classified",
                        recognition_reliability="high",
                        portion_basis="standard_portion_estimate",
                        estimated_volume_cm3=185.2,
                        estimated_weight_g=180.0,
                        calories_kcal=320.0,
                        calories_min_kcal=260.0,
                        calories_max_kcal=390.0,
                        protein_g=9.0,
                        fat_g=11.0,
                        carbohydrate_g=48.0,
                        nutrition_confidence=0.72,
                        assumptions=[],
                    ),
                ],
                totals=NutritionTotals(),
                meal_advice=MealAdvice(meal_summary="mock", nutritional_summary="mock"),
            ),
        )


class _MockClient:
    class _Beta:
        class _Chat:
            completions = _MockParser()

        chat = _Chat()

    beta = _Beta()


def _sample_input():
    return {
        "foods": [
            {
                "detection_index": 0,
                "food_name": "fried_rice",
                "decision_status": "classified",
                "recognition_confidence": 0.88,
                "estimated_area_cm2": 92.4,
                "area_status": "succeeded",
                "area_method": "plate_mask_reference",
                "volume_cm3": 185.2,
                "volume_status": "succeeded_with_correction",
                "volume_confidence": 0.57,
                "include_in_total": True,
            },
        ],
        "metadata": {"source": "smoke"},
        "skipped_items": [],
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Smoke test OpenAI nutrition integration.")
    parser.add_argument("--live", action="store_true", help="Call the configured OpenAI API.")
    args = parser.parse_args()

    settings = get_nutrition_settings()
    status = {
        "enabled": settings.nutrition_enabled,
        "api_key_configured": settings.has_api_key,
        "model_configured": settings.has_model,
        "timeout_seconds": settings.nutrition_timeout_seconds,
        "max_retries": settings.nutrition_max_retries,
        "temperature": settings.nutrition_temperature,
        "openai_ca_bundle_configured": bool(settings.openai_ca_bundle),
    }

    if not args.live:
        mock_settings = replace(
            settings,
            nutrition_enabled=True,
            openai_api_key="mock-key",
            openai_nutrition_model="mock-model",
        )
        result = OpenAINutritionService(settings=mock_settings, client=_MockClient()).evaluate(_sample_input())
        print(json.dumps({"mode": "mock", "settings": status, "result": result.model_dump()}, ensure_ascii=False, indent=2))
        return 0

    if not settings.nutrition_enabled:
        print(json.dumps({"mode": "live", "skipped": "openai_nutrition_disabled", "settings": status}, indent=2))
        return 0
    if not settings.has_api_key:
        print(json.dumps({"mode": "live", "skipped": "openai_api_key_not_configured", "settings": status}, indent=2))
        return 0
    if not settings.has_model:
        print(json.dumps({"mode": "live", "skipped": "openai_model_not_configured", "settings": status}, indent=2))
        return 0

    try:
        result = OpenAINutritionService(settings=settings).evaluate(_sample_input())
    except NutritionServiceError as exc:
        diagnostics = getattr(exc, "connection_diagnostics", None) or connection_diagnostic_payload()
        print(json.dumps({
            "mode": "live",
            "status": "failed",
            "verified": False,
            "error": {
                "code": getattr(exc, "code", "openai_response_invalid"),
                "message": str(exc) or type(exc).__name__,
                "exception_class": getattr(exc, "exception_class", type(exc).__name__),
                "safe_exception_summary": getattr(exc, "safe_exception_summary", str(exc) or type(exc).__name__),
                "validation_issue_count": getattr(exc, "validation_issue_count", 0),
                "validation_issues": getattr(exc, "validation_issues", []),
            },
            "diagnostics": diagnostics,
            "settings": status,
        }, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps({
        "mode": "live",
        "status": "succeeded",
        "verified": True,
        "settings": status,
        "result": result.model_dump(),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
