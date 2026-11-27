import io

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app


def make_jpeg():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(image, "test", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return io.BytesIO(encoded.tobytes())


def test_health_and_mock_image():
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert "note" in health.json()
        upload = make_jpeg()
        response = client.post("/api/v1/analyze/image", files={"file": ("test.jpg", upload, "image/jpeg")})
        assert response.status_code == 200
        body = response.json()
        assert "vehicles" in body
        assert body["vehicles"][0]["plate"]["bbox"][0] >= 0


def test_image_accepted_without_browser_mime():
    with TestClient(app) as client:
        upload = make_jpeg()
        response = client.post(
            "/api/v1/analyze/image",
            files={"file": ("capture.bin", upload, "application/octet-stream")},
        )
        assert response.status_code == 200
