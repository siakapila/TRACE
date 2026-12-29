"""Thin HTTP client for the TRACE FastAPI backend."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

DEFAULT_API_URL = os.environ.get("TRACE_API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    pass


class TraceClient:
    def __init__(self, base_url: str = DEFAULT_API_URL, timeout: float = 30.0) -> None:
        self.base = base_url.rstrip("/") + "/api/v1"
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            resp = httpx.request(method, self.base + path, timeout=kwargs.pop("timeout", self.timeout), **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"Cannot reach the TRACE API at {self.base}: {exc.__class__.__name__}") from exc
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise ApiError(str(detail))
        return resp

    def health(self) -> dict[str, Any] | None:
        try:
            return self._request("GET", "/health", timeout=3).json()
        except ApiError:
            return None

    def create_job(self, filename: str, data: bytes, config: dict[str, Any]) -> dict[str, Any]:
        files = {"file": (filename, data, "application/octet-stream")}
        return self._request("POST", "/jobs", files=files, data={"config": json.dumps(config)}, timeout=600).json()

    def job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/jobs/{job_id}").json()

    def jobs(self) -> list[dict[str, Any]]:
        return self._request("GET", "/jobs").json()

    def results(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/jobs/{job_id}/results", timeout=60).json()

    def artifact(self, job_id: str, name: str) -> bytes:
        return self._request("GET", f"/jobs/{job_id}/artifacts/{name}", timeout=300).content

    def debug_frame(
        self,
        job_id: str,
        time_s: float | None = None,
        frame: int | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if time_s is not None:
            params["time_s"] = time_s
        if frame is not None:
            params["frame"] = frame
        if confidence is not None:
            params["confidence"] = confidence
        if iou is not None:
            params["iou"] = iou
        if imgsz is not None:
            params["imgsz"] = imgsz
        return self._request("GET", f"/jobs/{job_id}/debug/frame", params=params, timeout=120).json()

    def delete(self, job_id: str) -> None:
        self._request("DELETE", f"/jobs/{job_id}")

    # Live RTSP / Real-time monitoring
    def live_start(self, config: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/live/start", json=config, timeout=30).json()

    def live_stop(self) -> dict[str, Any]:
        return self._request("POST", "/live/stop", timeout=15).json()

    def live_status(self) -> dict[str, Any]:
        return self._request("GET", "/live/status", timeout=5).json()

    def live_frame(self) -> bytes | None:
        try:
            return self._request("GET", "/live/frame.jpg", timeout=5).content
        except ApiError:
            return None
