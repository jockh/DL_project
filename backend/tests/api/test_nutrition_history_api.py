from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.api import nutrition
from app.auth.dependencies import get_current_user
from app.database import db as dbmod
from app.services.meal_history_service import MealHistoryService


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "food_app_test.db")
    dbmod.init_db()
    app = FastAPI()
    app.include_router(nutrition.router, prefix="/api/nutrition")
    app.dependency_overrides[get_current_user] = lambda: {"id": "u1", "role": "user"}
    return TestClient(app)


def seed_job(user_id: str, job_id: str, image_id: str) -> None:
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


def create_meal(user_id: str, job_id: str, image_id: str) -> dict:
    seed_job(user_id, job_id, image_id)
    return MealHistoryService().create_meal_from_nutrition_result(
        user_id=user_id,
        job_id=job_id,
        image_id=image_id,
        detections=[{
            "detection_index": 0,
            "food_name": "pizza",
            "classification_confidence": 0.9,
            "area": {"estimated_area_cm2": 10.0, "method": "plate_mask_reference", "status": "succeeded"},
            "volume": {"estimated_volume_cm3": 55.0, "status": "succeeded_with_correction"},
        }],
        nutrition_result={
            "status": "succeeded",
            "items": [{
                "detection_index": 0,
                "food_name": "pizza",
                "display_name_zh": "pizza",
                "decision_status": "classified",
                "estimated_weight_g": 150,
                "calories_kcal": 390,
                "calories_min_kcal": 350,
                "calories_max_kcal": 450,
                "protein_g": 16,
                "fat_g": 15,
                "carbohydrate_g": 48,
                "nutrition_confidence": 0.72,
                "assumptions": [],
                "include_in_total": True,
            }],
            "totals": {
                "calories_kcal": 390,
                "calories_min_kcal": 350,
                "calories_max_kcal": 450,
                "protein_g": 16,
                "fat_g": 15,
                "carbohydrate_g": 48,
            },
            "meal_advice": {
                "meal_summary": "test",
                "nutritional_summary": "test",
                "balance_level": "balanced",
                "positive_aspects": [],
                "main_concerns": [],
                "recommendations": [],
                "disclaimer": "",
            },
            "method": "mock",
        },
    )


def test_nutrition_history_alias_filters_by_current_user(client):
    own = create_meal("u1", "job-1", "image-1")
    other = create_meal("u2", "job-2", "image-2")

    listing = client.get("/api/nutrition/history")
    assert listing.status_code == 200
    assert listing.json()["pagination"]["total_items"] == 1

    detail = client.get(f"/api/nutrition/history/{own['meal_id']}")
    assert detail.status_code == 200
    assert detail.json()["meal_id"] == own["meal_id"]
    assert detail.json()["items"][0]["estimated_volume_cm3"] == 55.0

    forbidden = client.get(f"/api/nutrition/history/{other['meal_id']}")
    assert forbidden.status_code == 404
