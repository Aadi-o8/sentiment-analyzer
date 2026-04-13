# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


def make_mock_predictor():
    mock = MagicMock()
    mock.predict.return_value = (["positive"], [0.95])
    return mock


@pytest.fixture
def client():
    with patch("src.api.main.predictor", make_mock_predictor()):
        from src.api.main import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ── Health ───────────────────────────────────────────────────────────────────

def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ── Models listing ───────────────────────────────────────────────────────────

def test_list_models_returns_three(client):
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 3
    versions = {m["version"] for m in data}
    assert versions == {"baseline", "lstm", "bert"}


def test_get_model_info_bert(client):
    response = client.get("/models/bert")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "bert"
    assert "test_accuracy" in data
    assert "description" in data


def test_get_model_info_invalid_version(client):
    response = client.get("/models/nonexistent")
    assert response.status_code == 422  # FastAPI validation error for invalid enum


# ── Single prediction ────────────────────────────────────────────────────────

def test_predict_returns_correct_schema(client):
    payload = {"text": "This movie was great!", "model_version": "bert"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "sentiment" in data
    assert "confidence" in data
    assert "inference_time_ms" in data
    assert "model_version" in data
    assert data["sentiment"] in ["positive", "negative"]


def test_predict_defaults_to_bert(client):
    payload = {"text": "Great film!"}  # no model_version
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["model_version"] == "bert"


def test_predict_empty_text_rejected(client):
    payload = {"text": "", "model_version": "bert"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Pydantic min_length=1 validation


def test_predict_all_model_versions(client):
    for version in ["baseline", "lstm", "bert"]:
        payload = {"text": "Decent film.", "model_version": version}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, f"Failed for version: {version}"


# ── Batch prediction ─────────────────────────────────────────────────────────

def make_batch_mock_predictor(n: int):
    mock = MagicMock()
    mock.predict.return_value = (["positive"] * n, [0.9] * n)
    return mock


def test_batch_predict_returns_all_results(client):
    texts = ["Great film!", "Terrible movie", "It was okay"]
    with patch("src.api.main.predictor", make_batch_mock_predictor(3)):
        from src.api.main import app
        with TestClient(app) as c:
            response = c.post("/predict/batch", json={"texts": texts, "model_version": "bert"})
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 3
    assert "total_inference_time_ms" in data


def test_batch_predict_empty_list_rejected(client):
    response = client.post("/predict/batch", json={"texts": [], "model_version": "bert"})
    # Empty list hits our explicit 400 check in the route
    assert response.status_code in [400, 422]


def test_batch_predict_too_many_texts(client):
    # max_length=32 on the texts field
    texts = [f"review {i}" for i in range(33)]
    response = client.post("/predict/batch", json={"texts": texts, "model_version": "bert"})
    assert response.status_code == 422


# ── Rate limiting ────────────────────────────────────────────────────────────

def test_rate_limit_triggers_after_threshold():
    from src.api.limiter import RateLimiter
    from starlette.testclient import TestClient
    from starlette.requests import Request
    from fastapi import FastAPI

    limiter = RateLimiter(max_requests=3, window_seconds=60)
    test_app = FastAPI()

    @test_app.get("/test")
    def test_route(request: Request):
        limiter.check(request)
        return {"ok": True}

    with TestClient(test_app) as c:
        for _ in range(3):
            r = c.get("/test")
            assert r.status_code == 200
        # 4th request should be rate limited
        r = c.get("/test")
        assert r.status_code == 429
        assert "retry_after_seconds" in r.json()["detail"]