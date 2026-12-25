from fastapi.testclient import TestClient

from ufo_backend import app

client = TestClient(app)


def test_health_and_model_card():
    health = client.get("/health")
    model = client.get("/model")

    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert 0 < health.json()["accuracy_top1"] < 1
    assert model.status_code == 200
    assert model.json()["test_rows"] > 10_000


def test_sighting_prediction_returns_calibrated_top_five():
    response = client.post(
        "/predict",
        json={
            "country": "United States",
            "region": "California",
            "season": "Summer",
            "year": 2010,
            "month": 7,
            "hour": 21,
            "latitude": 34.05,
            "longitude": -118.24,
            "encounter_seconds": 300,
        },
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["ok"] is True
    assert payload["predicted_shape"]
    assert len(payload["top5"]) == 5
    assert 0 <= payload["confidence"] <= 1
    assert abs(sum(item["probability"] for item in payload["top5"]) - 1.0) < 0.35


def test_invalid_hour_is_rejected():
    response = client.post("/predict", json={"hour": 25})

    assert response.status_code == 422
