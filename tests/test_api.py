import pytest
from fastapi.testclient import TestClient

from rst_forecast.main import app, create_app
from rst_forecast.settings import get_settings

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health", headers={"X-Request-ID": "test-request"})

    assert response.status_code == 200
    assert response.json() == {
        "status": "UP",
        "service": "rst-forecast",
        "version": "1.0.0-uat.1",
    }
    assert response.headers["X-Request-ID"] == "test-request"


def test_monthly_forecast_rejects_short_history() -> None:
    response = client.post(
        "/api/v1/forecasts/monthly",
        json={
            "history": [],
            "future": [],
        },
    )

    assert response.status_code == 422


_MONTHLY_BODY = {
    "history": [
        {
            "date_month": "2026-11-01",
            "actual_volume": 1,
            "work_days": 20,
            "weekend_days": 10,
        }
    ],
    "future": [
        {
            "date_month": "2026-12-01",
            "work_days": 20,
            "weekend_days": 11,
        }
    ],
}


def _explode(_request: object, _settings: object) -> None:
    raise RuntimeError("secret-bug")


def test_unhandled_error_omits_traceback_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORECAST_API_KEY", "")
    monkeypatch.delenv("RST_FORECAST_EXPOSE_ERRORS", raising=False)
    get_settings.cache_clear()
    monkeypatch.setattr("rst_forecast.main.forecast_monthly", _explode)
    with TestClient(create_app(), raise_server_exceptions=False) as local:
        response = local.post("/api/v1/forecasts/monthly", json=_MONTHLY_BODY)

    assert response.status_code == 500
    assert "Traceback" not in response.text
    assert "secret-bug" not in response.text
    get_settings.cache_clear()


def test_unhandled_error_includes_traceback_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORECAST_API_KEY", "")
    monkeypatch.setenv("RST_FORECAST_EXPOSE_ERRORS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr("rst_forecast.main.forecast_monthly", _explode)
    with TestClient(create_app(), raise_server_exceptions=False) as local:
        response = local.post("/api/v1/forecasts/monthly", json=_MONTHLY_BODY)

    assert response.status_code == 500
    payload = response.json()
    assert payload["detail"] == "RuntimeError: secret-bug"
    assert "Traceback (most recent call last):" in payload["trace"]
    assert "secret-bug" in payload["trace"]
    get_settings.cache_clear()
