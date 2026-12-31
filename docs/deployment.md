# Deployment & CI Notes

TRACE can be deployed on **Streamlit Community Cloud** (connected to `main`) or run in **Docker** (Nginx + FastAPI + Streamlit).

## 1. Streamlit Community Cloud

### How it runs
- `frontend/app.py` starts the FastAPI backend in a background thread on `127.0.0.1:8000` when no external backend is running, keeping memory usage within free-tier limits.
- `packages.txt` installs `ffmpeg` and OpenCV system libraries (`libgl1`, `libglib2.0-0`, `libsm6`, `libxext6`).
- `requirements.txt` uses direct CPU-only PyTorch wheel URLs so `uv` and `pip` skip CUDA packages.
- `backend/app/core/config.py` falls back to `/tmp/trace_outputs` if the repo mount is read-only.

### Setup
1. Sign in at https://share.streamlit.io with GitHub.
2. Click **Create app** -> **Deploy a public app from GitHub**.
3. Set:
   - **Repository**: `siakapila/TRACE`
   - **Branch**: `main`
   - **Main file path**: `frontend/app.py`
   - **Python version**: `3.11`
4. Click **Deploy**.

## 2. CI Workflow

`.github/workflows/ci-deploy.yml` runs on PRs and pushes to `main`:
1. Installs Python 3.11, `ffmpeg`, OpenCV libs, and `requirements.txt` via `uv`.
2. Runs the fast test suite (`pytest -m "not slow" -v`).
3. Runs a startup check verifying `frontend/app.py` boots with embedded FastAPI and `/api/v1/health` returns `200 OK`.

## 3. Pushing Updates

```powershell
.venv\Scripts\python.exe -m pytest -m "not slow" -v
git status
git add .
git commit -m "Describe your update"
git push origin main
```

## 4. Docker

```bash
docker build -t trace .
docker run -p 7860:7860 trace
```

`docker/start.sh` stores outputs in `/data/outputs` when a persistent volume is mounted at `/data`.
