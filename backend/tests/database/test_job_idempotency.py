from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

import pytest

from app.database import db as dbmod
from app.repositories.meal_repository import MealRepository
from app.services.meal_history_service import MealHistoryService


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "food_app_test.db")
    dbmod.init_db()


def seed_job():
    dbmod.insert_image({
        "id": "image-1",
        "user_id": "user-1",
        "original_filename": "food.jpg",
        "storage_path": "data/uploads/food.jpg",
        "content_type": "image/jpeg",
        "original_content_type": "image/jpeg",
        "file_hash": "hash-image-1",
        "file_size": 123,
        "width": 10,
        "height": 10,
        "created_at": "2026-06-15T01:00:00+08:00",
    })
    dbmod.create_inference_job({
        "id": "job-1",
        "user_id": "user-1",
        "image_id": "image-1",
        "status": "done",
        "created_at": "2026-06-15T01:00:00+08:00",
    })


def nutrition_result():
    return {
        "status": "succeeded",
        "items": [{
            "detection_index": 0,
            "food_name": "pizza",
            "decision_status": "classified",
            "estimated_weight_g": 150,
            "calories_kcal": 300,
            "calories_min_kcal": 250,
            "calories_max_kcal": 350,
            "protein_g": 10,
            "fat_g": 12,
            "carbohydrate_g": 30,
            "nutrition_confidence": 0.8,
            "assumptions": [],
            "include_in_total": True,
        }],
        "totals": {
            "calories_kcal": 300,
            "calories_min_kcal": 250,
            "calories_max_kcal": 350,
            "protein_g": 10,
            "fat_g": 12,
            "carbohydrate_g": 30,
        },
        "meal_advice": {},
        "method": "test",
    }


class BarrierRepository(MealRepository):
    def __init__(self, barrier: Barrier):
        super().__init__()
        self.barrier = barrier
        self.lock = Lock()
        self.wait_count = 0

    def get_meal_by_job_id(self, conn, job_id):
        row = super().get_meal_by_job_id(conn, job_id)
        should_wait = False
        with self.lock:
            if row is None and self.wait_count < 2:
                self.wait_count += 1
                should_wait = True
        if should_wait:
            self.barrier.wait(timeout=5)
        return row


def test_concurrent_same_job_save_is_idempotent(temp_db):
    seed_job()
    repository = BarrierRepository(Barrier(2))
    service = MealHistoryService(repository=repository)

    def save():
        return service.create_meal_from_nutrition_result(
            user_id="user-1",
            job_id="job-1",
            image_id="image-1",
            detections=[{"detection_index": 0, "food_name": "pizza"}],
            nutrition_result=nutrition_result(),
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: save(), range(2)))

    assert len({result["meal_id"] for result in results}) == 1
    with dbmod.db_session() as conn:
        meal_count = conn.execute("SELECT COUNT(*) AS count FROM meals").fetchone()["count"]
        item_count = conn.execute("SELECT COUNT(*) AS count FROM meal_items").fetchone()["count"]
    assert meal_count == 1
    assert item_count == 1
