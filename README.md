# TRACE — Intelligent Video Tracking & Spatial Analytics

**TRACE** is an end-to-end computer vision platform for automated video analytics. Upload MP4, AVI, or MOV footage to detect and track people, count unique individuals, measure directional entry/exit line flow, monitor polygonal occupancy zones, generate spatial presence heatmaps and movement trajectories, and export H.264 annotated videos.

> **Privacy & Ethics**: TRACE assigns temporary, anonymous numeric track IDs to moving bounding boxes. It performs **no facial recognition** and **no identity recognition**. Every metric shown in the dashboard is computed directly from model detections and tracking data.

---

## Key Features

- **People Detection & Multi-Object Tracking**: Pretrained Ultralytics YOLO (`yolo11n.pt`) paired with **ByteTrack** for persistent person tracking IDs on CPU, plus an optional **multi-class detection mode** (`person`, `car`, `bicycle`, `motorcycle`, `bus`, `truck`) with colour-coded bounding boxes, class labels, and confidence scores.
- **Unique Tracked-Person Counting**: Separates raw tracker IDs from *confirmed people* (tracks observed for at least `min_track_frames` processed frames) to filter transient false positives.
- **Directional Entry / Exit Line Counting**: Resolution-independent virtual lines with signed-distance hysteresis bands to prevent double counting from bounding-box jitter.
- **Polygon Occupancy Zones**: Up to 8 user-defined polygons tracking per-frame occupancy, peak occupancy + timestamp, unique confirmed visitors, and average/max dwell time.
- **Movement Trajectories & Presence Heatmaps**: Median-filtered background plate extraction, Gaussian-smoothed presence density heatmaps, and per-track path visualisations (both rendered PNGs and interactive Plotly charts).
- **Annotated Video Export**: Browser-playable H.264 MP4 output (transcoded via `ffmpeg`) with bounding boxes, track trails, virtual lines, occupancy zones, and a live HUD overlay.
- **REST API + Dark Analytics Dashboard**: FastAPI backend with OpenAPI Swagger docs (`/docs`) and a deep-navy/charcoal Streamlit + Plotly interface.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                       Nginx / Reverse Proxy (Docker)                 │
│           /  ──► Streamlit UI (:8501)    /api, /docs ──► FastAPI (:8000)
└──────────────────────────────────────────────────────────────────────┘
                                 │
          ┌──────────────────────┴──────────────────────┐
          ▼                                             ▼
┌─────────────────────┐                     ┌──────────────────────────┐
│ Streamlit Dashboard │ ◄─── HTTP / JSON ──►│     FastAPI Service      │
│  • New analysis     │                     │  • Upload & validation   │
│  • Results & charts │                     │  • Async JobManager      │
│  • Job history      │                     │  • Artifact streaming    │
└─────────────────────┘                     └────────────┬─────────────┘
                                                         │
                                                         ▼
                                            ┌──────────────────────────┐
                                            │   VideoAnalyzer Pipeline │
                                            │  YOLO11n + ByteTrack     │
                                            │  LineCounter · Zones     │
                                            │  Trajectories · Heatmap  │
                                            │  Annotator + H.264 MP4   │
                                            └──────────────────────────┘
```

See [docs/architecture.md](docs/architecture.md) for detailed design notes.

---

## Repository Structure

```text
TRACE/
├── backend/
│   ├── app/
│   │   ├── api/routes.py           # FastAPI v1 endpoints
│   │   ├── core/                   # Settings, exceptions, logging
│   │   ├── models/schemas.py       # Pydantic request/response models
│   │   ├── services/               # Pipeline, YOLO+ByteTrack, geometry,
│   │   │                           # line counter, zones, heatmap, jobs
│   │   └── main.py                 # FastAPI app factory
│   └── tests/                      # Unit, API, frontend & YOLO tests
├── frontend/
│   ├── views/                      # analyze.py, results.py, history.py
│   ├── api_client.py               # HTTP client for FastAPI backend
│   ├── charts.py                   # Plotly scene/overlay helpers
│   ├── theme.py                    # Deep navy/charcoal UI theme
│   ├── utils.py                    # Frame preview & formatting helpers
│   └── app.py                      # Streamlit entrypoint
├── docker/                         # Nginx config & container entrypoint
├── docs/architecture.md            # Engineering & CV pipeline design
├── scripts/
│   ├── download_assets.py          # Fetches yolo11n.pt & sample clip
│   └── run_local.py                # Launches FastAPI + Streamlit together
├── Dockerfile                      # Single-container production image
├── pyproject.toml
└── requirements.txt
```

---

## Local Setup (Python 3.11)

### 1. Create / activate the virtual environment

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install CPU dependencies

```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 3. Download YOLO weights and sample pedestrian video

```bash
python scripts/download_assets.py
```

This downloads `weights/yolo11n.pt` (5.6 MB) and `sample_videos/vtest.avi` (8.1 MB, OpenCV's public pedestrian clip).

### 4. Run TRACE locally

**Option A — Single command (recommended):**

```bash
python scripts/run_local.py
```

**Option B — Two terminals:**

```bash
# Terminal 1: FastAPI backend
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit dashboard
streamlit run frontend/app.py
```

Open:
- **Dashboard**: `http://localhost:8501`
- **FastAPI Interactive Docs**: `http://localhost:8000/docs`

---

## API Overview (`/api/v1`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Service status, active device, model availability |
| `POST` | `/api/v1/videos/inspect` | Validate a video file and return metadata without running inference |
| `POST` | `/api/v1/jobs` | Upload MP4/AVI/MOV + optional JSON `config`; returns `202 Accepted` with `job_id` |
| `GET` | `/api/v1/jobs` | List all recorded jobs (newest first) |
| `GET` | `/api/v1/jobs/{job_id}` | Poll job status and progress (`0.0`–`1.0`) |
| `GET` | `/api/v1/jobs/{job_id}/results` | Retrieve complete computed analytics JSON |
| `GET` | `/api/v1/jobs/{job_id}/artifacts/{name}` | Download `annotated_video`, `heatmap`, `trajectories`, `background`, or `results` |
| `GET` | `/api/v1/jobs/{job_id}/debug/frame` | Inspect a single timestamp comparing raw YOLO person detections vs. active ByteTrack tracks |
| `DELETE` | `/api/v1/jobs/{job_id}` | Delete a completed/failed job and its artefacts |

---

## Configuration

Copy `.env.example` to `.env` to override defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRACE_DEVICE` | `cpu` | PyTorch inference device (`cpu`, `cuda`) |
| `TRACE_YOLO_WEIGHTS` | `weights/yolo11n.pt` | Path or Ultralytics model identifier |
| `TRACE_DATA_DIR` | `outputs` | Directory where job inputs, JSON results and artefacts are stored |
| `TRACE_MAX_UPLOAD_MB` | `500` | Maximum video upload size in MB |
| `TRACE_MAX_CONCURRENT_JOBS` | `1` | Background worker pool size |
| `TRACE_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the Streamlit frontend |

---

## Running Tests

```bash
# Fast unit, geometry, pipeline, API & frontend tests (no model download needed)
pytest -m "not slow"

# Full test suite including real YOLO11n + ByteTrack integration test
pytest -v
```

---

## Docker, CI/CD & Cloud Deployment

Build and run the unified production container (Nginx on port `7860` routing to FastAPI + Streamlit):

```bash
docker build -t trace .
docker run -p 7860:7860 trace
```

Then open `http://localhost:7860` (dashboard) and `http://localhost:7860/docs` (FastAPI Swagger UI).

### Automatic Deployment via GitHub Actions

[`.github/workflows/ci-deploy.yml`](.github/workflows/ci-deploy.yml) runs the automated test suite on every pull request and push to `main`. Pushing to `main` automatically deploys to **Hugging Face Spaces (Docker SDK)** via [`scripts/deploy_hf_space.py`](scripts/deploy_hf_space.py) **only when all tests pass**, and verifies the live HTTPS health endpoints afterward.

See [docs/deployment.md](docs/deployment.md) for the one-time GitHub Secrets setup (`HF_TOKEN`, `HF_SPACE_ID`), persistent `/data` storage configuration, and exact commands for making future updates.
