#!/usr/bin/env bash
set -euo pipefail

export TRACE_API_URL="${TRACE_API_URL:-http://127.0.0.1:8000}"
export TRACE_PUBLIC_DOCS_URL="${TRACE_PUBLIC_DOCS_URL:-/docs}"
export TRACE_DEVICE="${TRACE_DEVICE:-cpu}"

# Automatically use persistent /data volume when mounted (e.g., Hugging Face Spaces persistent storage)
if [ -z "${TRACE_DATA_DIR:-}" ]; then
    if [ -d /data ] && [ -w /data ]; then
        export TRACE_DATA_DIR="/data/outputs"
    else
        export TRACE_DATA_DIR="/app/outputs"
    fi
fi

mkdir -p "${TRACE_DATA_DIR}/jobs"
echo "[TRACE] Data directory: ${TRACE_DATA_DIR}"

echo "[TRACE] Starting FastAPI backend on 127.0.0.1:8000..."
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 &
API_PID=$!

for i in $(seq 1 30); do
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=2)" 2>/dev/null; then
        echo "[TRACE] FastAPI backend is healthy."
        break
    fi
    sleep 1
done

echo "[TRACE] Starting Streamlit frontend on 127.0.0.1:8501..."
streamlit run frontend/app.py \
    --server.address 127.0.0.1 \
    --server.port 8501 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &
UI_PID=$!

for i in $(seq 1 30); do
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)" 2>/dev/null; then
        echo "[TRACE] Streamlit frontend is healthy."
        break
    fi
    sleep 1
done

echo "[TRACE] Starting Nginx reverse proxy on 0.0.0.0:7860..."
nginx -e /dev/stderr -c /app/docker/nginx.conf -g "daemon off;" &
NGINX_PID=$!

trap 'kill -TERM $API_PID $UI_PID $NGINX_PID 2>/dev/null || true' INT TERM
wait -n $API_PID $UI_PID $NGINX_PID
EXIT_CODE=$?
kill -TERM $API_PID $UI_PID $NGINX_PID 2>/dev/null || true
exit $EXIT_CODE
