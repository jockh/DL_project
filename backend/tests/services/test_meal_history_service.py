from datetime import datetime
from zoneinfo import ZoneInfo
import sqlite3

import pytest

from app.database import db as dbmod
from app.services.meal_history_service import MealHistoryService
from app.utils.exceptions import MealPersistenceError


TAIPEI = ZoneInfo("Asia/Taipei")


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "food_app_test.db"
    monkeypatch.setattr(dbmod, "DB_PATH", db_path)
    dbmod.init_db()
    return db_path


def seed_job(user_id="user-1", job_id="job-1", image_id="image-1"):
    dbmod.insert_image({
        "id": image_id,
        "user_id": user_id,
        "original_filename": "food.jpg",
        "storage_path": "data/uploads/test.jpg",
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


def nutrition_result():
    return {
        "status": "succeeded",
        "items": [
            {
                "detection_index": 0,
                "food_name": "pizza",
                "display_name_zh": "披薩",
                "decision_status": "classified",
                "estimated_volume_cm3": 185.2,
                "estimated_weight_g": 142.7,
                "calories_kcal": 390,
                "calories_min_kcal": 320,
                "calories_max_kcal": 470,
                "protein_g": 16,
                "fat_g": 15,
                "carbohydrate_g": 48,
                "nutrition_confidence": 0.72,
                "assumptions": ["依影像估算份量"],
                "include_in_total": True,
                "exclusion_reason": None,
            },
            {
                "detection_index": 1,
                "food_name": "container",
                "display_name_zh": "大框",
                "decision_status": "unknown",
                "estimated_weight_g": 100,
                "calories_kcal": 1000,
                "calories_min_kcal": 900,
                "calories_max_kcal": 1100,
                "protein_g": 1,
                "fat_g": 1,
                "carbohydrate_g": 1,
                "nutrition_confidence": 0.2,
                "assumptions": [],
                "include_in_total": False,
                "exclusion_reason": "large_overlapping_detection",
            },
        ],
        "totals": {
            "estimated_weight_g": 142.7,
            "calories_kcal": 390,
            "calories_min_kcal": 320,
            "calories_max_kcal": 470,
            "protein_g": 16,
            "fat_g": 15,
            "carbohydrate_g": 48,
        },
        "meal_advice": {
            "meal_summary": "本餐以披薩為主。",
            "nutritional_summary": "脂肪偏高。",
            "balance_level": "slightly_unbalanced",
            "positive_aspects": ["含蛋白質"],
            "main_concerns": ["蔬菜不足"],
            "recommendations": ["增加蔬菜"],
            "disclaimer": "僅供參考。",
        },
        "method": "openai_structured_nutrition_estimation",
    }


def detections():
    return [
        {
            "detection_index": 0,
            "food_name": "pizza",
            "decision_status": "classified",
            "classification_confidence": 0.85,
            "volume": {
                "status": "succeeded",
                "estimated_volume_cm3": 185.2,
                "volume_min_cm3": 150,
                "volume_max_cm3": 220,
                "confidence": 0.63,
            },
            "weight": {"estimated_weight_g": 142.7, "weight_min_g": 120, "weight_max_g": 170},
        },
        {
            "detection_index": 1,
            "food_name": "container",
            "decision_status": "unknown",
            "include_in_total": False,
        },
    ]


def test_create_meal_and_items_from_successful_nutrition(temp_db):
    seed_job()
    service = MealHistoryService()

    result = service.create_meal_from_nutrition_result(
        user_id="user-1",
        job_id="job-1",
        image_id="image-1",
        detections=detections(),
        nutrition_result=nutrition_result(),
    )

    assert result["meal_number"] == 1
    detail = service.get_user_meal_detail(user_id="user-1", meal_id=result["meal_id"])
    assert detail["totals"]["calories_kcal"] == 390
    assert detail["totals"]["estimated_weight_g"] == 142.7
    assert detail["items"][0]["detection_index"] == 0
    assert detail["items"][0]["estimated_volume_cm3"] == 185.2
    assert detail["items"][0]["volume_min_cm3"] == 150
    assert detail["items"][0]["volume_max_cm3"] == 220
    assert detail["items"][0]["volume_confidence"] == 0.63
    assert detail["items"][0]["volume_status"] == "succeeded"
    assert detail["items"][0]["estimated_weight_g"] == 142.7
    assert detail["items"][1]["include_in_total"] is False
    listed = service.list_user_meals(user_id="user-1")
    assert listed["items"][0]["total_weight_g"] == 142.7
    assert detail["meal_advice"]["recommendations"] == ["增加蔬菜"]


def test_meal_items_schema_contains_volume_status_columns(temp_db):
    with dbmod.db_session() as conn:
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(meal_items)").fetchall()
        }

    assert "volume_confidence" in columns
    assert "volume_status" in columns
    assert "volume_error_code" in columns


def test_meals_schema_contains_total_weight_column(temp_db):
    with dbmod.db_session() as conn:
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(meals)").fetchall()
        }

    assert "total_weight_g" in columns


def test_same_job_is_idempotent(temp_db):
    seed_job()
    service = MealHistoryService()
    first = service.create_meal_from_nutrition_result(
        user_id="user-1",
        job_id="job-1",
        image_id="image-1",
        detections=detections(),
        nutrition_result=nutrition_result(),
    )
    second = service.create_meal_from_nutrition_result(
        user_id="user-1",
        job_id="job-1",
        image_id="image-1",
        detections=detections(),
        nutrition_result=nutrition_result(),
    )

    assert second["meal_id"] == first["meal_id"]
    assert second["already_exists"] is True


def test_meal_number_per_user_and_date(temp_db, monkeypatch):
    service = MealHistoryService()
    monkeypatch.setattr(service, "_now_taipei", lambda: datetime(2026, 6, 15, 8, tzinfo=TAIPEI))
    seed_job(job_id="job-1", image_id="image-1", user_id="u1")
    seed_job(job_id="job-2", image_id="image-2", user_id="u1")
    seed_job(job_id="job-3", image_id="image-3", user_id="u2")

    one = service.create_meal_from_nutrition_result(user_id="u1", job_id="job-1", image_id="image-1", detections=detections(), nutrition_result=nutrition_result())
    two = service.create_meal_from_nutrition_result(user_id="u1", job_id="job-2", image_id="image-2", detections=detections(), nutrition_result=nutrition_result())
    other_user = service.create_meal_from_nutrition_result(user_id="u2", job_id="job-3", image_id="image-3", detections=detections(), nutrition_result=nutrition_result())

    assert one["meal_number"] == 1
    assert two["meal_number"] == 2
    assert other_user["meal_number"] == 1


def test_taipei_cross_day_resets_meal_number(temp_db, monkeypatch):
    service = MealHistoryService()
    seed_job(job_id="job-1", image_id="image-1", user_id="u1")
    seed_job(job_id="job-2", image_id="image-2", user_id="u1")

    monkeypatch.setattr(service, "_now_taipei", lambda: datetime(2026, 6, 15, 23, 50, tzinfo=TAIPEI))
    first = service.create_meal_from_nutrition_result(user_id="u1", job_id="job-1", image_id="image-1", detections=detections(), nutrition_result=nutrition_result())

    monkeypatch.setattr(service, "_now_taipei", lambda: datetime(2026, 6, 16, 0, 5, tzinfo=TAIPEI))
    second = service.create_meal_from_nutrition_result(user_id="u1", job_id="job-2", image_id="image-2", detections=detections(), nutrition_result=nutrition_result())

    assert first["meal_date"] == "2026-06-15"
    assert second["meal_date"] == "2026-06-16"
    assert second["meal_number"] == 1


def test_failed_nutrition_is_not_persisted(temp_db):
    seed_job()
    service = MealHistoryService()
    result = service.create_meal_from_nutrition_result(
        user_id="user-1",
        job_id="job-1",
        image_id="image-1",
        detections=[],
        nutrition_result={"status": "failed"},
    )
    assert result is None


def test_rollback_when_item_insert_fails(temp_db):
    seed_job()
    service = MealHistoryService()
    broken = nutrition_result()
    broken["items"][0]["detection_index"] = None

    with pytest.raises(MealPersistenceError):
        service.create_meal_from_nutrition_result(
            user_id="user-1",
            job_id="job-1",
            image_id="image-1",
            detections=detections(),
            nutrition_result=broken,
        )

    with dbmod.db_session() as conn:
        count = conn.execute("SELECT COUNT(*) AS count FROM meals").fetchone()["count"]
    assert count == 0


def test_delete_cascades_meal_items(temp_db):
    seed_job()
    service = MealHistoryService()
    result = service.create_meal_from_nutrition_result(
        user_id="user-1",
        job_id="job-1",
        image_id="image-1",
        detections=detections(),
        nutrition_result=nutrition_result(),
    )
    service.delete_user_meal(user_id="user-1", meal_id=result["meal_id"])
    with dbmod.db_session() as conn:
        item_count = conn.execute("SELECT COUNT(*) AS count FROM meal_items").fetchone()["count"]
    assert item_count == 0
