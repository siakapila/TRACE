<div align="center">

# TRACE

**Real-time video tracking, spatial analytics, and live CCTV monitoring.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-C45418?style=for-the-badge)](https://744nyxcmqmn57fuhvfk69x.streamlit.app)
[![CI](https://github.com/siakapila/TRACE/actions/workflows/ci-deploy.yml/badge.svg)](https://github.com/siakapila/TRACE/actions/workflows/ci-deploy.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-231914?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-DF862A?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-2F7A4D?style=flat-square&logo=streamlit&logoColor=white)
![YOLO + ByteTrack](https://img.shields.io/badge/YOLO11n%20%2B%20YOLO--World-ByteTrack-6B594D?style=flat-square)

</div>

---

TRACE is a computer vision application I built to analyse both **recorded videos** and **live RTSP/IP camera streams** on CPU. It detects and tracks people with **YOLO + ByteTrack**, counts unique individuals, measures directional line crossings and polygon zone dwell times, generates movement heatmaps and trajectories, and exports browser-playable H.264 annotated videos.

The interface is designed so anyone can open it on a laptop or phone, choose **Upload a video** or **Connect a camera**, and get clear visual results immediately — with advanced detection and spatial controls tucked away until needed.

> **Privacy & integrity:** TRACE assigns anonymous numeric tracking IDs only. It does not perform facial recognition or identity recognition, and every count, alert, and chart is computed directly from real model output.

---

## Highlights

- **Two Simple Modes** — **Upload a video** (`MP4`, `AVI`, `MOV`) for full offline analytics and H.264 export, or **Connect a camera** for real-time RTSP/IP monitoring and built-in demo feeds.
- **Responsive Design** — Clean warm cream/orange interface built for both laptop and mobile screens, with video playback front and center.
- **Real CCTV & Street Demo Clips** — Includes verified sample clips (`vtest.avi`, `cctv_knife_person.mp4`, `cctv_gun_person.mp4`, `traffic_cyclists.mp4`, `motorcycles_crowd.mp4`, `cyclist_road.mp4`) usable in both **Video** and **Camera → Demo feed**.
- **Secure Camera Connection** — Supports optional RTSP `username` and `password` fields that are URL-encoded in memory only and stripped from status responses, logs, and error messages. Clearly separates **Demo feed** from **Live camera** status.
- **Spatial Analytics** — Entry/exit counting lines with hysteresis bands, polygonal occupancy zones with dwell time stats, presence heatmaps, and movement trajectories.
- **Raw vs. Tracked Diagnostics** — Built-in Frame Inspector to compare raw YOLO person detections against active ByteTrack tracks at any timestamp with live confidence, IoU, and image-size overrides.

---

## Detection Modes

| UI Mode | Model | What It Detects |
| --- | --- | --- |
| **People & objects** | `YOLO11n` + ByteTrack | Tracks people with IDs + detects `car`, `bicycle`, `motorcycle`, `bus`, `truck`, `backpack`, `handbag`, `suitcase`, `knife`, `scissors`, `baseball bat` |
| **People only** | `YOLO11n` + ByteTrack | Fast CPU person tracking with two-stage ByteTrack occlusion recovery |
| **Safety & custom items** | `YOLO-World v2` + ByteTrack | Open-vocabulary text-prompted detection (e.g. `knife`, `gun`, `pistol`, `scissors`, `nail cutter`, `blade`) with red bounding boxes and timestamped safety alerts |

---

## Architecture

```text
Streamlit UI (Home · Video · Camera · Results · History)
        │
        │  HTTP / JSON  (/api/v1/*)
        ▼
FastAPI Backend
  ├── LiveStreamManager  ──► RTSP / HTTP / Demo Feed ──► YOLO + ByteTrack ──► MJPEG / JPEG + Telemetry
  └── JobManager         ──► Async VideoAnalyzer     ──► LineCounter · Zones · Heatmap · H.264 MP4
```

More details on tracking calibration, geometry, and job lifecycle are in [docs/architecture.md](docs/architecture.md).

---

## Quick Start (Local)

### 1. Install dependencies (Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download weights and pedestrian sample

```powershell
python scripts/download_assets.py
```

### 3. Run TRACE

```powershell
python scripts/run_local.py
```

- **App:** `http://localhost:8501`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`

### 4. Connecting a Camera (Optional)

- **IP / CCTV camera (same Wi-Fi):** Go to **Camera → Connect camera**, paste your `rtsp://` URL (e.g. `rtsp://192.168.1.50:554/stream1`), add optional username/password, and click **Connect Camera**.
- **Phone as a live camera:** On Android (**IP Webcam**), paste `http://<phone-ip>:8080/video`; on iPhone (any RTSP broadcaster app), paste its `rtsp://...` URL.
- **Local RTSP simulator:** Run `python scripts/start_rtsp_sim.py` in a second terminal to publish a looping H.264 stream at `rtsp://127.0.0.1:8554/trace` via MediaMTX + FFmpeg.

---

## Project Structure

```text
TRACE/
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # REST + live stream endpoints (/api/v1)
│   │   ├── core/                  # Settings, custom exceptions, logging
│   │   ├── models/schemas.py      # Pydantic request/response schemas
│   │   ├── services/              # YOLO/ByteTrack, RTSP manager, geometry,
│   │   │                          # line counter, zones, heatmap, pipeline
│   │   └── main.py
│   └── tests/                     # 57 tests (52 fast unit/API/UI + 5 real model tests)
├── frontend/
│   ├── views/                     # home.py, analyze.py, live.py, results.py, settings_history.py
│   ├── api_client.py
│   ├── charts.py
│   ├── theme.py                   # Warm cream/orange theme + mobile CSS
│   └── app.py
├── sample_videos/                 # Verified CCTV & street demo clips
├── docker/                        # Nginx, MediaMTX config & container entrypoint
├── docs/                          # architecture.md & deployment.md
├── scripts/                       # download_assets.py, run_local.py, start_rtsp_sim.py
├── Dockerfile
├── packages.txt
├── pytest.ini
└── requirements.txt
```

---

## API Overview (`/api/v1`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Engine status, device, and loaded weights |
| `POST` | `/api/v1/live/start` | Start RTSP, HTTP, or demo live stream (credentials handled in memory only) |
| `POST` | `/api/v1/live/stop` | Stop active live stream |
| `GET` | `/api/v1/live/status` | Live counts, FPS, classes, alerts, and demo/live indicator |
| `GET` | `/api/v1/live/frame.jpg` | Latest annotated JPEG frame |
| `GET` | `/api/v1/live/stream.mjpg` | Continuous annotated MJPEG stream |
| `POST` | `/api/v1/videos/inspect` | Validate video and return resolution/FPS/duration |
| `POST` | `/api/v1/jobs` | Upload video + JSON config (`202 Accepted`) |
| `GET` | `/api/v1/jobs/{job_id}` | Poll processing progress (`0.0–1.0`) |
| `GET` | `/api/v1/jobs/{job_id}/results` | Computed analytics JSON |
| `GET` | `/api/v1/jobs/{job_id}/artifacts/{name}` | Download `annotated_video`, `heatmap`, `trajectories`, `background`, or `results` |
| `GET` | `/api/v1/jobs/{job_id}/debug/frame` | Compare raw YOLO vs. ByteTrack detections at a timestamp |
| `DELETE` | `/api/v1/jobs/{job_id}` | Delete a job and its outputs |

---

## Testing

```powershell
# Fast unit, geometry, pipeline, API, live stream & frontend tests (52 tests)
pytest -m "not slow" -v

# Full suite including real YOLO11n & YOLO-World inference tests (57 tests)
pytest -v
```

---

## Deployment

- **Streamlit Community Cloud:** Live at [744nyxcmqmn57fuhvfk69x.streamlit.app](https://744nyxcmqmn57fuhvfk69x.streamlit.app), using `packages.txt`, CPU-only PyTorch wheels in `requirements.txt`, and embedded FastAPI startup in `frontend/app.py`.
- **Docker:** `Dockerfile` packages FastAPI + Streamlit behind Nginx (`/` → UI, `/api/*` & `/docs` → FastAPI) for Railway, Render, or self-hosting.
- **CI:** `.github/workflows/ci-deploy.yml` runs the test suite and startup smoke checks on every push. See [docs/deployment.md](docs/deployment.md) for details.

---

*Built by Sia Kapila.*
