import json
import time

import pytest
from conftest import make_video
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.jobs import JobManager
from app.services.pipeline import VideoAnalyzer


@pytest.fixture
def client(tmp_path, scripted_factory):
    settings = Settings(data_dir=tmp_path / "data", max_upload_mb=1)
    manager = JobManager(settings.jobs_dir, VideoAnalyzer(scripted_factory))
    with TestClient(create_app(settings, manager)) as c:
        yield c


def wait_for(client, job_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def upload(client, path, config=None, name=None):
    data = {"config": json.dumps(config)} if config is not None else {}
    with open(path, "rb") as fh:
        return client.post("/api/v1/jobs", files={"file": (name or path.name, fh, "video/mp4")}, data=data)


def test_health(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok" and body["device"] == "cpu"


def test_upload_process_and_fetch_results(client, video_path):
    config = {"line": {"name": "Door", "start": [0.5, 0.05], "end": [0.5, 0.95]}, "min_track_frames": 3}
    resp = upload(client, video_path, config)
    assert resp.status_code == 202, resp.text
    job = resp.json()
    assert job["status"] in ("queued", "processing") and job["video"]["width"] == 320

    done = wait_for(client, job["job_id"])
    assert done["status"] == "completed", done
    assert done["progress"] == 1.0

    results = client.get(f"/api/v1/jobs/{job['job_id']}/results").json()
    assert results["summary"]["confirmed_people"] == 2
    assert results["line"]["exits"] == 1

    heat = client.get(f"/api/v1/jobs/{job['job_id']}/artifacts/heatmap")
    assert heat.status_code == 200 and heat.headers["content-type"] == "image/png"
    video = client.get(f"/api/v1/jobs/{job['job_id']}/artifacts/annotated_video")
    assert video.status_code == 200 and len(video.content) > 1000

    assert any(j["job_id"] == job["job_id"] for j in client.get("/api/v1/jobs").json())
    assert client.delete(f"/api/v1/jobs/{job['job_id']}").status_code == 204
    assert client.get(f"/api/v1/jobs/{job['job_id']}").status_code == 404


def test_rejects_unsupported_extension(client, tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    resp = upload(client, p)
    assert resp.status_code == 422 and "Unsupported" in resp.json()["detail"]


def test_rejects_corrupt_video_and_cleans_up(client, tmp_path):
    p = tmp_path / "broken.mp4"
    p.write_bytes(b"\x00\x01garbage" * 500)
    resp = upload(client, p)
    assert resp.status_code == 422
    assert client.get("/api/v1/jobs").json() == []
    assert list((tmp_path / "data" / "jobs").iterdir()) == []


def test_rejects_oversized_upload(client, tmp_path):
    p = tmp_path / "big.mp4"
    p.write_bytes(b"0" * (1024 * 1024 + 10))
    assert upload(client, p).status_code == 413


def test_rejects_invalid_config(client, video_path):
    resp = upload(client, video_path, {"zones": [{"name": "Z", "points": [[0, 0], [2, 2], [0, 1]]}]})
    assert resp.status_code == 422 and "zones" in resp.json()["detail"]
    with open(video_path, "rb") as fh:
        resp = client.post("/api/v1/jobs", files={"file": ("a.mp4", fh)}, data={"config": "{not json"})
    assert resp.status_code == 400


def test_unknown_job_and_path_traversal(client):
    assert client.get("/api/v1/jobs/0123456789ab").status_code == 404
    assert client.get("/api/v1/jobs/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/v1/jobs/not-a-job/results").status_code == 404


def test_unknown_artifact(client, video_path):
    job_id = upload(client, video_path).json()["job_id"]
    wait_for(client, job_id)
    assert client.get(f"/api/v1/jobs/{job_id}/artifacts/secrets").status_code == 404


def test_debug_frame_endpoint(client, video_path):
    job_id = upload(client, video_path).json()["job_id"]
    wait_for(client, job_id)
    resp = client.get(f"/api/v1/jobs/{job_id}/debug/frame", params={"time_s": 1.0, "confidence": 0.3, "imgsz": 640})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["job_id"] == job_id
    assert body["frame"] == 10
    assert body["tracked_people"] == 2
    assert body["raw_people"] == 2
    assert body["untracked_people"] == 0
    assert len(body["detections"]) == 2
    assert len(body["image_b64"]) > 500


def test_live_stream_endpoints_reject_invalid_source_and_run_simulated(client, video_path, monkeypatch):
    # Reject invalid source scheme
    bad = client.post("/api/v1/live/start", json={"source": "ftp://invalid"})
    assert bad.status_code == 400

    # Use our local synthetic test video for deterministic simulated live monitoring
    from app.services import live_stream

    monkeypatch.setattr(live_stream, "_probe_rtsp", lambda *a, **kw: False)
    monkeypatch.setattr(live_stream, "_ensure_sample_video", lambda: video_path)

    started = client.post("/api/v1/live/start", json={"source": "simulated", "detection_mode": "multi_class"})
    assert started.status_code == 200, started.text
    assert started.json()["running"] is True

    deadline = time.time() + 10
    st = {}
    while time.time() < deadline:
        st = client.get("/api/v1/live/status").json()
        if st["frames_processed"] >= 2:
            break
        time.sleep(0.1)
    assert st["state"] == "running" and st["frames_processed"] >= 2
    assert st["people_in_frame"] == 2
    assert st["is_demo"] is True

    frame_resp = client.get("/api/v1/live/frame.jpg")
    assert frame_resp.status_code == 200 and frame_resp.headers["content-type"] == "image/jpeg"
    assert len(frame_resp.content) > 500

    stopped = client.post("/api/v1/live/stop").json()
    assert stopped["running"] is False and stopped["state"] == "idle"


def test_live_stream_sanitizes_rtsp_credentials_and_marks_real_camera(client, monkeypatch):
    from app.services import live_stream

    # Verify credential injection & sanitization helpers directly
    injected = live_stream._inject_credentials("rtsp://192.168.1.20:554/stream1", "admin", "p@ss:word/1")
    assert injected == "rtsp://admin:p%40ss%3Aword%2F1@192.168.1.20:554/stream1"
    sanitized = live_stream._sanitize_source(injected)
    assert sanitized == "rtsp://192.168.1.20:554/stream1"
    assert "admin" not in sanitized and "p@ss" not in sanitized and "p%40ss" not in sanitized

    # Simulate an unreachable real camera and ensure secret credentials never leak into status or errors
    monkeypatch.setattr(live_stream, "_probe_rtsp", lambda *a, **kw: False)
    started = client.post(
        "/api/v1/live/start",
        json={
            "source": "rtsp://192.168.1.99:554/h264",
            "username": "camuser",
            "password": "supersecretpassword",
            "detection_mode": "person_only",
        },
    )
    assert started.status_code == 200
    assert started.json()["is_demo"] is False
    assert "supersecretpassword" not in json.dumps(started.json())

    deadline = time.time() + 5
    st = {}
    while time.time() < deadline:
        st = client.get("/api/v1/live/status").json()
        if st["state"] == "error":
            break
        time.sleep(0.1)
    assert st["state"] == "error"
    assert st["is_demo"] is False
    assert "supersecretpassword" not in json.dumps(st)
    assert "camuser" not in json.dumps(st)
    assert "rtsp://192.168.1.99:554/h264" in (st.get("error") or "")


def test_inspect_endpoint(client, tmp_path):
    path = make_video(tmp_path / "clip.avi", frames=12)
    with open(path, "rb") as fh:
        meta = client.post("/api/v1/videos/inspect", files={"file": ("clip.avi", fh)}).json()
    assert meta["frame_count"] == 12 and meta["filename"] == "clip.avi"


def test_failed_job_reports_error(tmp_path, video_path):
    class Boom:
        name = "boom"

        def update(self, frame):
            raise RuntimeError("model exploded")

    settings = Settings(data_dir=tmp_path / "d2")
    manager = JobManager(settings.jobs_dir, VideoAnalyzer(lambda c, f: Boom()))
    with TestClient(create_app(settings, manager)) as c:
        job_id = upload(c, video_path).json()["job_id"]
        job = wait_for(c, job_id)
        assert job["status"] == "failed" and "model exploded" in job["error"]
        assert c.get(f"/api/v1/jobs/{job_id}/results").status_code == 409
