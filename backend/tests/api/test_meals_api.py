from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import meals
from app.auth.dependencies import get_current_user
from app.database import db as dbmod
from app.services.meal_history_service import MealHistoryService


TAIPEI = ZoneInfo("Asia/Taipei")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "food_app_test.db")
    dbmod.init_db()
    app = FastAPI()
    app.include_router(meals.router, prefix="/api/meals")
    app.dependency_overrides[get_current_user] = lambda: {"id": "u1", "role": "user"}
    return TestClient(app)


def seed_job(user_id, job_id, image_id):
    dbmod.insert_image({
        "id": image_id,
        "user_id": user_id,
        "original_filename": "food.jpg",
        "storage_path": f"data/uploads/{image_id}.jpg",
        "content_type": "image/jpeg",
        "original_content_type": "image/jpeg",
        "file_hash": f"hash-{image_id}",
        "file_size": 123,
        "width": 100,
        "height": 100,
        "created_at": "2026-06-15T01:00:00+08:00",
    })
    dbmod.create_inference_job({
        "id": job_id,
        "user_id": user_id,
        "image_id": image_id,
        "status": "done",
        "created_at": "2026-06-15T01:00:00+08:00",
    })


def nutrition(calories=390, food="pizza"):
    return {
        "status": "succeeded",
        "items": [{
            "detection_index": 0,
            "food_name": food,
            "display_name_zh": "披薩" if food == "pizza" else "沙拉",
            "decision_status": "classified",
            "estimated_weight_g": 150,
            "calories_kcal": calories,
            "calories_min_kcal": calories - 40,
            "calories_max_kcal": calories + 60,
            "protein_g": 16,
            "fat_g": 15,
            "carbohydrate_g": 48,
            "nutrition_confidence": 0.72,
            "assumptions": ["標準份量"],
            "include_in_total": True,
            "exclusion_reason": None,
        }],
        "totals": {
            "calories_kcal": calories,
            "calories_min_kcal": calories - 40,
            "calories_max_kcal": calories + 60,
            "protein_g": 16,
            "fat_g": 15,
            "carbohydrate_g": 48,
        },
        "meal_advice": {
            "meal_summary": "測試餐",
            "nutritional_summary": "測試摘要",
            "balance_level": "balanced",
            "positive_aspects": [],
            "main_concerns": [],
            "recommendations": [],
            "disclaimer": "僅供參考",
        },
        "method": "openai_structured_nutrition_estimation",
    }


def create_meal(user_id="u1", job_id="job-1", image_id="image-1", calories=390, meal_type=None):
    seed_job(user_id, job_id, image_id)
    service = MealHistoryService()
    result = service.create_meal_from_nutrition_result(
        user_id=user_id,
        job_id=job_id,
        image_id=image_id,
        detections=[{"detection_index": 0, "food_name": "pizza", "classification_confidence": 0.9}],
        nutrition_result=nutrition(calories=calories),
    )
    if meal_type is not None:
        service.update_user_meal(user_id=user_id, meal_id=result["meal_id"], meal_type=meal_type)
    return result


def test_list_meals_pagination_and_ownership(client):
    create_meal("u1", "job-1", "image-1")
    create_meal("u2", "job-2", "image-2")

    response = client.get("/api/meals?page=1&page_size=10")
    assert response.status_code == 200
    body = response.json()
    assert body["pagination"]["total_items"] == 1
    assert body["items"][0]["meal_label"] == "第 1 餐"


def test_get_detail_for_other_user_returns_404(client):
    other = create_meal("u2", "job-2", "image-2")
    response = client.get(f"/api/meals/{other['meal_id']}")
    assert response.status_code == 404


def test_patch_meal_type_and_filter(client):
    meal = create_meal("u1", "job-1", "image-1")
    response = client.patch(f"/api/meals/{meal['meal_id']}", json={"meal_type": "lunch"})
    assert response.status_code == 200
    assert response.json()["meal_type"] == "lunch"

    filtered = client.get("/api/meals?meal_type=lunch")
    assert filtered.status_code == 200
    assert filtered.json()["pagination"]["total_items"] == 1


def test_invalid_meal_type_returns_422(client):
    meal = create_meal("u1", "job-1", "image-1")
    response = client.patch(f"/api/meals/{meal['meal_id']}", json={"meal_type": "midnight"})
    assert response.status_code == 422


def test_delete_meal(client):
    meal = create_meal("u1", "job-1", "image-1")
    response = client.delete(f"/api/meals/{meal['meal_id']}")
    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    assert client.get(f"/api/meals/{meal['meal_id']}").status_code == 404


def test_calorie_trend_routes_are_not_captured_by_meal_id(client):
    create_meal("u1", "job-1", "image-1", calories=390)
    create_meal("u1", "job-2", "image-2", calories=500)

    response = client.get("/api/meals/calorie-trend?group_by=meal")
    assert response.status_code == 200
    body = response.json()
    assert body["group_by"] == "meal"
    assert [point["meal_number"] for point in body["points"]] == [1, 2]


def test_daily_trend_aggregates_in_database(client):
    create_meal("u1", "job-1", "image-1", calories=390)
    create_meal("u1", "job-2", "image-2", calories=500)

    response = client.get("/api/meals/calorie-trend?group_by=day")
    assert response.status_code == 200
    points = response.json()["points"]
    assert points[0]["total_calories_kcal"] == 890
    assert points[0]["meal_count"] == 2


def test_today_summary(client):
    create_meal("u1", "job-1", "image-1", calories=390)
    response = client.get("/api/meals/today-summary")
    assert response.status_code == 200
    body = response.json()
    assert body["meal_count"] == 1
    assert body["total_calories_kcal"] == 390


def test_date_range_error(client):
    response = client.get("/api/meals?date_from=2026-06-16&date_to=2026-06-15")
    assert response.status_code == 400


def test_user_id_query_does_not_change_owner(client):
    create_meal("u1", "job-1", "image-1")
    create_meal("u2", "job-2", "image-2")
    response = client.get("/api/meals?user_id=u2")
    assert response.status_code == 200
    assert response.json()["pagination"]["total_items"] == 1
