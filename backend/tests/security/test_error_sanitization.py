from datetime import datetime

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import inference
from app.auth.dependencies import get_current_user
from app.database import db as dbmod


def test_visualization_generic_error_response_is_sanitized(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "food_app_test.db")
    dbmod.init_db()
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
        "created_at": datetime.now().isoformat(),
    })
    dbmod.create_inference_job({
        "id": "job-1",
        "user_id": "user-1",
        "image_id": "image-1",
        "status": "done",
        "created_at": datetime.now().isoformat(),
    })
    dbmod.upsert_food_result({
        "id": "food-result-1",
        "job_id": "job-1",
        "user_id": "user-1",
        "image_id": "image-1",
        "summary": {},
        "items": [],
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
    })

    class ExplodingVisualizationService:
        def create_job_visualization(self, **kwargs):
            raise RuntimeError(
                r"boom sk-test-secret Bearer abc C:\\Users\\user\\secret.txt",
            )

    monkeypatch.setattr(
        inference,
        "VisualizationService",
        ExplodingVisualizationService,
    )
    app = FastAPI()
    app.include_router(inference.router, prefix="/api/inference")
    app.dependency_overrides[get_current_user] = lambda: {"id": "user-1", "role": "user"}
    response = TestClient(app).get("/api/inference/jobs/job-1/visualization")

    assert response.status_code == 500
    body = response.json()
    serialized = str(body)
    assert "traceback" not in serialized.lower()
    assert "sk-test-secret" not in serialized
    assert "Bearer abc" not in serialized
    assert "C:\\\\Users" not in serialized
    assert body["detail"]["message"] == "Visualization failed"
