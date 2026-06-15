from fastapi.testclient import TestClient

from app.main import app


def test_health_reports_openai_nutrition_configuration_without_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-key")
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "true")
    monkeypatch.setenv("OPENAI_NUTRITION_MODEL", "test-model")

    response = TestClient(app).get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["openai_nutrition"] == {
        "enabled": True,
        "api_key_configured": True,
        "model_configured": True,
        "client_initialized": False,
    }
    assert payload["features"]["openai_nutrition"] == {
        "configured_enabled": True,
        "effective_enabled": True,
        "api_key_configured": True,
        "model_configured": True,
        "model": "test-model",
        "client_initialized": False,
        "effective_disabled_reason": None,
    }
    assert "test-secret-key" not in response.text


def test_health_reports_effective_disabled_reason(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_NUTRITION_ENABLED", "true")
    monkeypatch.setenv("OPENAI_NUTRITION_MODEL", "test-model")

    response = TestClient(app).get("/health")

    assert response.status_code == 200
    feature = response.json()["features"]["openai_nutrition"]
    assert feature["configured_enabled"] is True
    assert feature["effective_enabled"] is False
    assert feature["effective_disabled_reason"] == "api_key_missing"
