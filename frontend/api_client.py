import os
from pathlib import Path

import httpx


class APIClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None):
        self.base_url = (base_url or os.getenv("ALPR_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        key = api_key if api_key is not None else os.getenv("ALPR_API_KEY", "")
        self.headers = {"X-API-Key": key} if key else {}

    def _request(self, method: str, path: str, timeout: float = 30.0, **kwargs) -> httpx.Response:
        response = httpx.request(method, f"{self.base_url}{path}", headers=self.headers, timeout=timeout, **kwargs)
        if response.is_success:
            return response
        message = response.text
        try:
            payload = response.json()
            detail = payload.get("detail", payload)
            if isinstance(detail, dict):
                message = detail.get("error", {}).get("message") or str(detail)
            else:
                message = str(detail)
        except ValueError:
            pass
        raise RuntimeError(message)

    def health(self) -> dict:
        return self._request("GET", "/api/v1/health", timeout=8).json()

    def get(self, path: str):
        return self._request("GET", path).json()

    def file_url(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        return f"{self.base_url}{path}"

    def post_image(
        self,
        file_bytes: bytes,
        filename: str,
        persist: bool = True,
        debug: bool = False,
        vehicle_conf: float | None = None,
        plate_conf: float | None = None,
        enhance: bool | None = None,
        skip_vehicle_detection: bool = False,
    ) -> dict:
        data = {
            "persist": str(persist).lower(),
            "debug": str(debug).lower(),
            "skip_vehicle_detection": str(skip_vehicle_detection).lower(),
        }
        if vehicle_conf is not None:
            data["vehicle_conf"] = str(vehicle_conf)
        if plate_conf is not None:
            data["plate_conf"] = str(plate_conf)
        if enhance is not None:
            data["enhance"] = str(enhance).lower()
        mime = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
        if filename.lower().endswith(".webp"):
            mime = "image/webp"
        return self._request(
            "POST",
            "/api/v1/analyze/image",
            timeout=180.0,
            files={"file": (filename, file_bytes, mime)},
            data=data,
        ).json()

    def post_video(
        self,
        file_path: str,
        annotate_video: bool = False,
        frame_step: int = 0,
        interval_seconds: float = 1.0,
    ) -> dict:
        path = Path(file_path)
        data = {
            "annotate_video": str(annotate_video).lower(),
            "frame_step": str(frame_step),
            "interval_seconds": str(interval_seconds),
        }
        return self._request(
            "POST",
            "/api/v1/analyze/video",
            timeout=180.0,
            files={"file": (path.name, path.read_bytes(), "video/mp4")},
            data=data,
        ).json()

    def get_job(self, job_id: str) -> dict:
        return self._request("GET", f"/api/v1/jobs/{job_id}", timeout=15).json()

    def download(self, path: str) -> bytes:
        return self._request("GET", path, timeout=60).content

    def watchlist(self) -> list[dict]:
        return self._request("GET", "/api/v1/watchlist").json()

    def add_watch(self, plate: str, reason: str, severity: str, notes: str) -> dict:
        return self._request(
            "POST",
            "/api/v1/watchlist",
            json={"plate": plate, "reason": reason, "severity": severity, "notes": notes},
        ).json()

    def delete_watch(self, item_id: int) -> dict:
        return self._request("DELETE", f"/api/v1/watchlist/{item_id}").json()

    def alerts(self) -> list[dict]:
        return self._request("GET", "/api/v1/alerts").json()

    def set_alert_status(self, alert_id: int, status: str) -> dict:
        return self._request("PATCH", f"/api/v1/alerts/{alert_id}", json={"status": status}).json()

    def detections(self) -> list[dict]:
        return self._request("GET", "/api/v1/detections").json()
