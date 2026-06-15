from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import nutrition
from app.schemas.nutrition import MealAdvice, NutritionItemEstimate, NutritionResult, NutritionTotals


def _client():
    app = FastAPI()
    app.include_router(nutrition.router, prefix="/api/nutrition")
    return TestClient(app)


def test_endpoint_returns_503_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "true")
    monkeypatch.setenv("OPENAI_NUTRITION_MODEL", "test-model")

    response = _client().post(
        "/api/nutrition/estimate",
        json={
            "detections": [
                {
                    "detection_index": 0,
                    "food_name": "pizza",
                    "decision_status": "classified",
                    "confidence": 0.9,
                },
            ],
        },
    )

    assert response.status_code == 503


def test_endpoint_uses_mocked_service(monkeypatch):
    class MockService:
        def __init__(self, settings):
            self.settings = settings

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

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "true")
    monkeypatch.setenv("OPENAI_NUTRITION_MODEL", "test-model")
    monkeypatch.setattr(nutrition, "OpenAINutritionService", MockService)

    response = _client().post(
        "/api/nutrition/estimate",
        json={
            "detections": [
                {
                    "detection_index": 0,
                    "food_name": "pizza",
                    "decision_status": "classified",
                    "confidence": 0.9,
                },
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["items"][0]["display_name_zh"] == "披薩"
