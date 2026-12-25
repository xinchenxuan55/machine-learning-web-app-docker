from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import app

client = TestClient(app)


def test_health_describes_loaded_model():
    response = client.get("/health")
    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "healthy"
    assert payload["test_accuracy"] > 0.97
    assert payload["robustness"]["normalized_pipeline_accuracy"] > payload["robustness"]["naive_resize_accuracy"]


def test_uploaded_canvas_returns_ten_probabilities():
    # Draw a thick vertical 1-like mark on a large black canvas.
    canvas = Image.new("RGB", (320, 320), "black")
    pixels = canvas.load()
    for y in range(70, 250):
        for x in range(145, 180):
            pixels[x, y] = (255, 255, 255)
    buffer = BytesIO()
    canvas.save(buffer, format="PNG")

    response = client.post(
        "/predict",
        files={"img": ("canvas.png", buffer.getvalue(), "image/png")},
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["ok"] is True
    assert payload["prediction"] in range(10)
    assert len(payload["probabilities"]) == 10
    assert abs(sum(payload["probabilities"]) - 1.0) < 1e-4
    assert len(payload["top3"]) == 3


def test_blank_canvas_is_safe():
    canvas = Image.new("RGB", (200, 200), "black")
    buffer = BytesIO()
    canvas.save(buffer, format="PNG")
    response = client.post(
        "/predict",
        files={"img": ("blank.png", buffer.getvalue(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert response.json()["error"] == "blank_canvas"


def test_normalized_endpoint_validates_size():
    response = client.post("/predict/normalized", json={"image": [0.0] * 10})

    assert response.status_code == 422
