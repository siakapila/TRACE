# Production Deployment & GitHub CI/CD Guide

TRACE is packaged for unified production deployment on **Hugging Face Spaces (Docker SDK)** with automated testing and continuous deployment via **GitHub Actions**.

---

## 1. Why Hugging Face Spaces (Docker SDK)?

| Requirement | Why HF Spaces Fits TRACE |
| --- | --- |
| **PyTorch + YOLO11n + YOLO-World + OpenCV** | Free `cpu-basic` tier includes **16 GB RAM, 2 vCPUs, and 50 GB disk** (free 512 MB tiers on Render/Fly OOM on PyTorch + YOLO). |
| **FastAPI + Streamlit Together** | Single Docker container runs Nginx on port `7860` routing `/` (with WebSockets) → Streamlit (`:8501`) and `/api/*`, `/docs` → FastAPI (`:8000`). |
| **Public HTTPS URL** | Provides a permanent HTTPS endpoint (`https://<hf-user>-trace.hf.space`) with zero reverse-proxy or SSL maintenance. |
| **Persistent Storage** | `docker/start.sh` automatically stores job outputs in `/data/outputs` whenever Hugging Face Persistent Storage is enabled, falling back cleanly to `/app/outputs`. |

---

## 2. How Automatic CI/CD Works

The workflow in [`.github/workflows/ci-deploy.yml`](../.github/workflows/ci-deploy.yml) runs automatically on every pull request and every push to `main`:

1. **`test` job (runs on PRs and pushes to `main`)**:
   - Sets up Python 3.11 + `ffmpeg` + OpenCV system libraries.
   - Installs CPU PyTorch and `requirements.txt`.
   - Executes `pytest -m "not slow" -v` (all unit, geometry, line counter, occupancy zone, heatmap, pipeline, multi-class, weapon alert, API, debug-frame, and frontend utility tests).
   - **If any test fails, the workflow stops immediately and deployment is blocked.**
2. **`deploy` job (runs only on `main` after `test` passes)**:
   - Runs `python scripts/deploy_hf_space.py` using repository secrets `HF_TOKEN` and `HF_SPACE_ID`.
   - Stages a clean build copy (excluding `.git`, `.venv`, local `outputs/`, and large media), injects the Hugging Face Spaces Docker YAML metadata into the Space's `README.md` (without touching GitHub's `README.md`), and uploads to the Space.
   - Waits for the Space Docker build to reach `RUNNING` and verifies both `GET /api/v1/health` and `GET /_stcore/health` return `200 OK` over HTTPS.

---

## 3. One-Time Setup (Connecting GitHub → Hugging Face Spaces)

1. **Create a Hugging Face Write token**:
   - Go to https://huggingface.co/settings/tokens → **New token** → Role: **Write**.
2. **Add two GitHub repository secrets** in `https://github.com/siakapila/TRACE/settings/secrets/actions`:
   - `HF_TOKEN` → paste your Hugging Face Write token.
   - `HF_SPACE_ID` → `<your-hf-username>/trace` (for example `siakapila/trace`).
3. *(Optional)* **Enable Persistent Storage** on your Space (in Space **Settings → Persistent Storage**):
   - Once attached at `/data`, TRACE automatically detects `/data` on startup (`docker/start.sh`) and persists uploaded videos, `job.json`, `results.json`, and annotated artefacts across container restarts.

---

## 4. Day-to-Day Update Workflow (Local → GitHub → Live Website)

Whenever you edit TRACE locally, run tests, commit, and push to `main`. GitHub Actions will automatically test your changes and redeploy the live HTTPS site if all tests pass:

```powershell
# 1. Make your code changes locally and test them
.venv\Scripts\python.exe -m pytest -m "not slow" -v

# 2. (Optional) Preview locally before pushing
.venv\Scripts\python.exe scripts\run_local.py

# 3. Review changed files
git status
git diff --stat

# 4. Stage and commit cleanly
git add .
git commit -m "Describe your change clearly"

# 5. Push to main -> triggers GitHub Actions tests + automatic live deployment
git push origin main
```

You can watch live test & deployment logs in your GitHub repository under the **Actions** tab (`CI & Production Deploy`). If a test fails, the live production site remains untouched on the previous working release.
