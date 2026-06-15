from app.pipeline.stages.save_meal_history_stage import SaveMealHistoryStage


class SuccessfulService:
    def create_meal_from_nutrition_result(self, **kwargs):
        return {
            "meal_id": "meal-1",
            "meal_date": "2026-06-15",
            "meal_number": 1,
        }


class FailingService:
    def create_meal_from_nutrition_result(self, **kwargs):
        raise RuntimeError("database exploded")


def _context(status="succeeded"):
    return {
        "job_id": "job-1",
        "user_id": "user-1",
        "image_id": "image-1",
        "detections": [{"detection_index": 0, "food_name": "pizza"}],
        "nutrition": {"status": status, "items": [{"detection_index": 0}]},
        "summary": {},
        "stages": {},
    }


def test_stage_saves_successful_nutrition():
    context = SaveMealHistoryStage(service=SuccessfulService()).run(_context())
    assert context["meal_history"]["status"] == "succeeded"
    assert context["meal_history"]["meal_id"] == "meal-1"
    assert context["nutrition_storage"]["status"] == "succeeded"
    assert context["nutrition_storage"]["meal_id"] == "meal-1"
    assert context["nutrition_storage"]["item_count"] == 1
    assert context["detections"][0]["food_name"] == "pizza"


def test_stage_skips_failed_nutrition():
    context = SaveMealHistoryStage(service=SuccessfulService()).run(_context("failed"))
    assert context["meal_history"]["status"] == "skipped"
    assert context["nutrition_storage"]["status"] == "skipped"


def test_stage_failure_does_not_raise():
    context = SaveMealHistoryStage(service=FailingService()).run(_context())
    assert context["meal_history"]["status"] == "failed"
    assert context["nutrition_storage"]["error"]["code"] == "nutrition_storage_failed"
    assert context["nutrition"]["status"] == "succeeded"
