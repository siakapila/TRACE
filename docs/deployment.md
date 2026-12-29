# Production Deployment & GitHub CI/CD Guide

TRACE supports **zero-cost automatic deployment on Streamlit Community Cloud** (connected directly to GitHub `main`) as well as unified **Docker deployment** (Nginx + FastAPI + Streamlit) for Cloud Run, Railway, or Hugging Face PRO.

---

## 1. Streamlit Community Cloud Deployment (Recommended — 100% Free)

### How FastAPI + Streamlit Run Together
- When deployed on Streamlit Community Cloud (`streamlit run frontend/app.py`), `frontend/app.py` automatically detects that no external backend is running and starts the **FastAPI backend** (`backend/app/main.py`) in a background daemon thread on `http://127.0.0.1:8000` (sharing the process memory space to stay well within free-tier RAM limits).
- All video validation, async job processing, YOLO + ByteTrack tracking, occupancy analytics, and artifact streaming continue flowing through the exact same FastAPI REST API (`/api/v1/*`).
- `packages.txt` installs `ffmpeg` and OpenCV system libraries (`libgl1`, `libglib2.0-0`, `libsm6`, `libxext6`).
- `requirements.txt` pins lightweight CPU-only PyTorch (`torch==2.6.0+cpu`, `torchvision==0.21.0+cpu` via `--extra-index-url https://download.pytorch.org/whl/cpu`) so builds finish quickly without downloading CUDA binaries.
- `backend/app/core/config.py` automatically falls back to `/tmp/trace_outputs` if the repository mount is read-only.
- The built-in sample clip (`vtest.avi`) and `yolo11n.pt` weights download automatically on first use if not pre-cached.

### One-Time Setup on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository**: `siakapila/TRACE`
   - **Branch**: `main`
   - **Main file path**: `frontend/app.py`
   - **Advanced settings → Python version**: `3.11`
4. Click **Deploy!**

Streamlit Community Cloud will build the app from `packages.txt` and `requirements.txt`, give you a permanent public HTTPS URL (`https://<your-app>.streamlit.app`), and **automatically redeploy whenever you push commits to `main`**.

---

## 2. CI Workflow & Branch Protection (Prevent Deploying Failing Tests)

[`.github/workflows/ci-deploy.yml`](../.github/workflows/ci-deploy.yml) runs automatically on every Pull Request and every push to `main`:
1. Installs Python 3.11, `ffmpeg`, OpenCV libraries, CPU PyTorch, and `requirements.txt`.
2. Runs all 50 fast automated tests (`pytest -m "not slow" -v`).
3. Runs an embedded FastAPI + Streamlit startup smoke test verifying `frontend/app.py` boots cleanly and `/api/v1/health` responds `200 OK`.

**Recommended GitHub safeguard**: In `https://github.com/siakapila/TRACE/settings/branches`, add a branch protection rule on `main` requiring the status check **`Automated Tests (Python 3.11)`** to pass before merging PRs. That guarantees broken code can never reach `main` or trigger a broken live redeploy.

---

## 3. Day-to-Day Update Workflow (Local → GitHub → Live Website)

```powershell
# 1. Edit code locally, then run the automated test suite
.venv\Scripts\python.exe -m pytest -m "not slow" -v

# 2. (Optional) Preview locally before pushing
.venv\Scripts\python.exe scripts\run_local.py

# 3. Review your changes
git status
git diff --stat

# 4. Commit and push to main -> triggers GitHub Actions CI + automatic Streamlit Cloud redeploy
git add .
git commit -m "Describe your update"
git push origin main
```

---

## 4. Alternative: Unified Docker Deployment (Cloud Run / Railway / HF PRO)

For platforms supporting Docker containers (including public FastAPI `/docs` alongside Streamlit on port `7860`):

```bash
docker build -t trace .
docker run -p 7860:7860 trace
```

`docker/start.sh` automatically stores job outputs in `/data/outputs` whenever a persistent volume is mounted at `/data`.
