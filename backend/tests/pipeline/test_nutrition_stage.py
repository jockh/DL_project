from app.schemas.nutrition import MealAdvice, NutritionItemEstimate, NutritionResult, NutritionTotals
from app.pipeline.stages.nutrition_stage import NutritionStage
from app.utils.exceptions import NutritionServiceError


class FailingService:
    def evaluate(self, nutrition_input):
        raise NutritionServiceError("mock failure")


class SuccessfulService:
    def evaluate(self, nutrition_input):
        return NutritionResult(
            items=[
                NutritionItemEstimate(
                    detection_index=0,
                    food_name="pizza",
                    display_name_zh="披薩",
                    decision_status="classified",
                    recognition_reliability="high",
                    portion_basis="standard_portion_estimate",
                    estimated_volume_cm3=None,
                    estimated_weight_g=150,
                    calories_kcal=390,
                    calories_min_kcal=300,
                    calories_max_kcal=500,
                    protein_g=16,
                    fat_g=15,
                    carbohydrate_g=48,
                    nutrition_confidence=0.7,
                    assumptions=[],
                    include_in_total=True,
                    exclusion_reason=None,
                ),
            ],
            totals=NutritionTotals(
                calories_kcal=390,
                calories_min_kcal=300,
                calories_max_kcal=500,
                protein_g=16,
                fat_g=15,
                carbohydrate_g=48,
                included_item_count=1,
                excluded_item_count=0,
            ),
            meal_advice=MealAdvice(meal_summary="測試", nutritional_summary="測試"),
        )


def _context():
    return {
        "job_id": "job-1",
        "detections": [
            {
                "detection_index": 0,
                "food_name": "pizza",
                "unchanged": "keep-me",
                "nutrition": {"estimated_calories": None},
            },
        ],
        "nutrition_input": {
            "foods": [
            {
                "detection_index": 0,
                "food_name": "pizza",
                "decision_status": "classified",
                "include_in_total": True,
            },
            {
                "detection_index": 1,
                "food_name": "pizza",
                "decision_status": "controversial",
                "include_in_total": True,
            },
            {
                "detection_index": 2,
                "food_name": "unknown_food",
                "decision_status": "unknown",
                "include_in_total": True,
            },
        ],
        },
        "summary": {},
        "stages": {},
    }


def test_openai_failure_does_not_fail_pipeline_job(monkeypatch):
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "true")
    monkeypatch.setenv("OPENAI_NUTRITION_MODEL", "test-model")
    context = NutritionStage(service=FailingService()).run(_context())

    assert context["nutrition"]["status"] == "failed"
    assert context["stages"]["nutrition"]["started"] is True
    assert context["stages"]["nutrition"]["provider_called"] is True
    assert context["stages"]["nutrition"]["input_item_count"] == 3
    assert context["stages"]["nutrition"]["classified_count"] == 1
    assert context["stages"]["nutrition"]["controversial_count"] == 1
    assert context["stages"]["nutrition"]["unknown_count"] == 1
    assert context["detections"][0]["unchanged"] == "keep-me"


def test_nutrition_merges_back_by_detection_index(monkeypatch):
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "true")
    monkeypatch.setenv("OPENAI_NUTRITION_MODEL", "test-model")
    context = NutritionStage(service=SuccessfulService()).run(_context())

    assert context["nutrition"]["status"] == "succeeded"
    assert context["nutrition"]["provider"] == "openai"
    assert context["stages"]["nutrition"]["started"] is True
    assert context["stages"]["nutrition"]["effective_enabled"] is True
    assert context["stages"]["nutrition"]["provider_called"] is True
    assert context["stages"]["nutrition"]["input_item_count"] == 3
    assert context["stages"]["nutrition"]["provider_response_item_count"] == 1
    assert context["detections"][0]["unchanged"] == "keep-me"
    assert context["detections"][0]["nutrition"]["display_name_zh"] == "披薩"
    assert context["detections"][0]["nutrition"]["status"] == "succeeded"
    assert context["detections"][0]["nutrition"]["error"] is None
    assert context["summary"]["nutrition"]["totals"]["calories_kcal"] == 390
