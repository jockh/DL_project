from app.pipeline.stages.nutrition_stage import NutritionStage


def test_missing_openai_key_is_unavailable_without_failing_job(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "true")
    monkeypatch.setenv("OPENAI_NUTRITION_MODEL", "test-model")

    context = {
        "job_id": "job-no-key",
        "detections": [{"detection_index": 0, "unchanged": "keep-me"}],
        "nutrition_input": {"foods": []},
        "summary": {},
        "stages": {},
    }

    result = NutritionStage().run(context)

    assert result["nutrition"]["status"] == "unavailable"
    assert result["nutrition"]["error"]["code"] == "openai_api_key_missing"
    assert result["nutrition"]["items"] == []
    assert result["nutrition"]["totals"] is None
    assert result["detections"][0]["unchanged"] == "keep-me"
    assert result["detections"][0]["nutrition"]["status"] == "unavailable"
    assert result["detections"][0]["nutrition"]["nutrition_unavailable_reason"] == "openai_api_key_missing"


def test_disabled_nutrition_does_not_require_key_or_model(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_NUTRITION_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "false")

    result = NutritionStage().run({
        "job_id": "job-disabled",
        "detections": [{"detection_index": 0, "unchanged": "keep-me"}],
        "nutrition_input": {"foods": []},
        "summary": {},
        "stages": {},
    })

    assert result["nutrition"]["status"] == "disabled"
    assert result["nutrition"]["error"]["code"] == "openai_nutrition_disabled"
    assert result["detections"][0]["unchanged"] == "keep-me"
    assert result["detections"][0]["nutrition"]["status"] == "disabled"
