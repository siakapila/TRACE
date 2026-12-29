"""Launch TRACE locally (FastAPI backend + Streamlit dashboard).

Usage:
    python scripts/run_local.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wait_for_health(url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    api_port = os.environ.get("TRACE_API_PORT", "8000")
    ui_port = os.environ.get("TRACE_UI_PORT", "8501")
    api_url = f"http://127.0.0.1:{api_port}"

    env = os.environ.copy()
    env.setdefault("TRACE_API_URL", api_url)
    env.setdefault("TRACE_PUBLIC_DOCS_URL", f"{api_url}/docs")

    api_cmd = [
        sys.executable, "-m", "uvicorn", "app.main:app",
        "--app-dir", str(ROOT / "backend"),
        "--host", "127.0.0.1", "--port", api_port,
    ]
    ui_cmd = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "frontend" / "app.py"),
        "--server.port", ui_port,
    ]

    print(f"[TRACE] Starting FastAPI backend on {api_url} ...")
    api_proc = subprocess.Popen(api_cmd, cwd=ROOT, env=env)
    if not wait_for_health(f"{api_url}/api/v1/health"):
        print("[TRACE] Backend failed to become healthy.", file=sys.stderr)
        api_proc.terminate()
        return 1

    print(f"[TRACE] Starting Streamlit dashboard on http://localhost:{ui_port} ...")
    ui_proc = subprocess.Popen(ui_cmd, cwd=ROOT, env=env)

    try:
        while True:
            if api_proc.poll() is not None or ui_proc.poll() is not None:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[TRACE] Shutting down...")
    finally:
        for p in (ui_proc, api_proc):
            if p.poll() is None:
                p.terminate()
        for p in (ui_proc, api_proc):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
