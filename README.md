# TRACE

**Real-time spatial video analytics and multi-object tracking.**

![Python 3.11](https://img.shields.io/badge/Python-3.11-C45418?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-DF862A?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-3F7D58?style=flat-square&logo=streamlit&logoColor=white)
![YOLO + ByteTrack](https://img.shields.io/badge/YOLO11n%20%2B%20YOLO--World-ByteTrack-231914?style=flat-square)

TRACE is a computer vision application I built to analyse both **live RTSP CCTV feeds** and **recorded video clips** on CPU. It detects and tracks people using YOLO + ByteTrack, counts unique individuals, measures directional line crossings and polygon zone dwell times, builds presence heatmaps and trajectories, and exports browser-playable H.264 annotated videos.

> **Privacy note:** TRACE only assigns temporary numeric tracking IDs to moving bounding boxes. It does not perform facial recognition or identity recognition.

---

## What It Does

- **Live RTSP Monitoring** — Connects to any `rtsp://` IP camera feed (or a local FFmpeg + MediaMTX simulated CCTV stream) and renders live bounding boxes, class labels, confidence scores, rolling occupancy charts, and MJPEG output.
- **Recorded Video Analysis** — Upload `MP4`, `AVI`, or `MOV` clips (or try the built-in pedestrian sample) to run asynchronous background analysis with progress tracking and downloadable H.264 annotated exports.
- **Three Detection Modes**
  - **Person Tracking (`YOLO11n + ByteTrack`)** — fast CPU person detection with two-stage ByteTrack occlusion recovery.
  - **Multi-Class COCO (`YOLO11n`)** — tracks people with IDs while also detecting `car`, `bicycle`, `motorcycle`, `bus`, `truck`, `backpack`, `handbag`, `suitcase`, `knife`, `scissors`, and `baseball bat`.
  - **Open-Vocabulary / Custom Objects (`YOLO-World v2`)** — detects custom text-prompted objects (e.g. `knife`, `gun`, `pistol`, `scissors`, `nail cutter`, `box cutter`, `blade`) and logs timestamped alerts for flagged items.
- **Spatial Analytics**
  - **Entry / Exit Counting Lines** with signed-distance hysteresis bands to avoid jitter double-counts.
  - **Polygon Occupancy Zones** tracking peak occupancy, unique confirmed visitors, and average/max dwell time.
  - **Presence Heatmaps & Movement Trajectories** rendered over a median-extracted clean background plate.
- **Raw vs. Tracked Debug Inspector** — Compares raw YOLO detections against active ByteTrack tracks per frame and lets you inspect any timestamp with live `confidence`, `NMS IoU`, and `imgsz` overrides.

---

## Architecture

```text
Streamlit UI (Live Monitor · Video Analysis · Analytics · Settings)
        │
        │  HTTP / JSON  (/api/v1/*)
        ▼
FastAPI Backend
  ├── LiveStreamManager  ──► RTSP / FFmpeg+MediaMTX ──► YOLO + ByteTrack ──► MJPEG / JPEG + Telemetry
  └── JobManager         ──► Async VideoAnalyzer    ──► LineCounter · Zones · Heatmap · H.264 MP4
```

More design notes are in [docs/architecture.md](docs/architecture.md).

---

## Project Layout

```text
TRACE/
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # REST + live stream endpoints (/api/v1)
│   │   ├── core/                  # Config, exceptions, logging
│   │   ├── models/schemas.py      # Pydantic request/response models
│   │   ├── services/              # YOLO/ByteTrack, RTSP stream, geometry,
│   │   │                          # line counter, zones, heatmap, pipeline
│   │   └── main.py
│   └── tests/                     # 50+ unit, API, live stream & YOLO tests
├── frontend/
│   ├── views/                     # live.py, analyze.py, results.py, settings_history.py
│   ├── api_client.py
│   ├── charts.py
│   ├── theme.py
│   └── app.py
├── docker/                        # Nginx, MediaMTX config & container entrypoint
├── docs/                          # architecture.md & deployment.md
├── scripts/
│   ├── download_assets.py         # Downloads YOLO weights & sample clip
│   ├── run_local.py               # Starts FastAPI + Streamlit together
│   └── start_rtsp_sim.py          # Starts local MediaMTX + FFmpeg RTSP stream
├── Dockerfile
├── packages.txt
├── pytest.ini
└── requirements.txt
```

---

## Quick Start (Local)

### 1. Set up Python 3.11 environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download weights and sample video

```powershell
python scripts/download_assets.py
```

### 3. Run TRACE

```powershell
python scripts/run_local.py
```

Open **http://localhost:8501** for the app and **http://127.0.0.1:8000/docs** for the FastAPI Swagger docs.

### 4. Optional: Run the simulated RTSP CCTV stream

In a second terminal:

```powershell
python scripts/start_rtsp_sim.py
```

This starts MediaMTX and publishes a looping H.264 stream at `rtsp://127.0.0.1:8554/trace`. Open **Live Monitor** in TRACE and click **Start Live Feed**.

---

## API Endpoints (`/api/v1`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Engine health, device, and loaded weights |
| `POST` | `/api/v1/live/start` | Start live RTSP or simulated monitoring |
| `POST` | `/api/v1/live/stop` | Stop active live stream |
| `GET` | `/api/v1/live/status` | Live people counts, FPS, classes, and alerts |
| `GET` | `/api/v1/live/frame.jpg` | Latest annotated live frame (JPEG) |
| `GET` | `/api/v1/live/stream.mjpg` | Continuous annotated MJPEG stream |
| `POST` | `/api/v1/videos/inspect` | Validate video and return metadata |
| `POST` | `/api/v1/jobs` | Upload video + JSON config (`202 Accepted`) |
| `GET` | `/api/v1/jobs/{job_id}` | Poll job progress (`0.0–1.0`) |
| `GET` | `/api/v1/jobs/{job_id}/results` | Fetch computed analytics JSON |
| `GET` | `/api/v1/jobs/{job_id}/artifacts/{name}` | Download `annotated_video`, `heatmap`, `trajectories`, `background`, or `results` |
| `GET` | `/api/v1/jobs/{job_id}/debug/frame` | Inspect raw YOLO vs. ByteTrack detections at a timestamp |
| `DELETE` | `/api/v1/jobs/{job_id}` | Remove a job and its stored outputs |

---

## Testing

```powershell
# Fast unit, geometry, pipeline, API, live stream & frontend tests
pytest -m "not slow" -v

# Full suite including real YOLO11n & YOLO-World inference tests
pytest -v
```

---

## Deployment

TRACE runs on **Streamlit Community Cloud** (using `packages.txt`, CPU-only PyTorch wheels in `requirements.txt`, and automatic embedded FastAPI startup in `frontend/app.py`) as well as in **Docker** (`Dockerfile` with Nginx routing `/` to Streamlit and `/api/*`, `/docs` to FastAPI).

GitHub Actions (`.github/workflows/ci-deploy.yml`) runs the test suite and startup smoke test on every push and pull request. See [docs/deployment.md](docs/deployment.md) for deployment details.
