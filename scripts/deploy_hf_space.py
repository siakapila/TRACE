"""Deploy TRACE to a Hugging Face Docker Space and verify its live HTTPS endpoint.

Used automatically by GitHub Actions (.github/workflows/ci-deploy.yml) after tests pass,
and can also be invoked manually once HF_TOKEN (or `hf auth login`) is configured.

Environment variables:
    HF_TOKEN      Hugging Face token with Write access (optional if `hf auth login` was run)
    HF_SPACE_ID   Target Space repo id, e.g. "your-username/trace" (defaults to "<whoami>/trace")
    WAIT_FOR_LIVE Set to "0" to skip polling until RUNNING (default "1")
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]

SPACE_README_HEADER = """---
title: TRACE — Spatial Video Analytics
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

"""

EXCLUDE_DIRS = {
    ".git",
    ".github",
    ".venv",
    ".pytest_cache",
    "__pycache__",
    "outputs",
    "weights",
    "sample_videos",
}
EXCLUDE_FILES = {".env", "Thumbs.db", ".DS_Store"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".mp4", ".avi", ".mov", ".pt", ".onnx"}


def stage_workspace(staging_dir: Path) -> None:
    """Copy deployable source files into a clean folder with HF Spaces README metadata."""
    for item in ROOT.iterdir():
        if item.name in EXCLUDE_DIRS or item.name in EXCLUDE_FILES:
            continue
        if item.is_file() and item.suffix.lower() in EXCLUDE_SUFFIXES:
            continue
        dst = staging_dir / item.name
        if item.is_dir():
            shutil.copytree(
                item,
                dst,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", "*.pyo", ".DS_Store", "Thumbs.db", ".pytest_cache"
                ),
            )
        else:
            shutil.copy2(item, dst)

    readme_path = staging_dir / "README.md"
    existing = readme_path.read_text(encoding="utf-8") if readme_path.exists() else "# TRACE\n"
    if not existing.lstrip().startswith("---"):
        readme_path.write_text(SPACE_README_HEADER + existing, encoding="utf-8")


def space_public_url(space_id: str) -> str:
    owner, name = space_id.split("/", 1)
    slug = f"{owner}-{name}".lower().replace("_", "-")
    return f"https://{slug}.hf.space"


def wait_for_space(api: Any, space_id: str, timeout_s: int = 900) -> str:
    """Wait until the Space runtime reaches RUNNING and verify its HTTPS health endpoint."""
    url = space_public_url(space_id)
    deadline = time.time() + timeout_s
    last_stage = None

    while time.time() < deadline:
        runtime = api.get_space_runtime(space_id)
        stage = str(runtime.stage)
        if stage != last_stage:
            print(f"[deploy] Space stage: {stage}")
            last_stage = stage
        if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            raise RuntimeError(f"Space entered error state: {stage}")
        if stage == "RUNNING":
            # Probe the live FastAPI health endpoint through the public Nginx HTTPS URL
            for _ in range(18):
                try:
                    resp = httpx.get(f"{url}/api/v1/health", timeout=15, follow_redirects=True)
                    if resp.status_code == 200 and resp.json().get("status") == "ok":
                        print(f"[deploy] Live API health verified: {resp.json()}")
                        ui_resp = httpx.get(f"{url}/_stcore/health", timeout=15, follow_redirects=True)
                        if ui_resp.status_code == 200 and ui_resp.text.strip() == "ok":
                            print("[deploy] Live Streamlit health verified: ok")
                            return url
                except Exception as exc:
                    print(f"[deploy] Waiting for public HTTPS endpoint ({exc.__class__.__name__})...")
                time.sleep(5)
            raise RuntimeError(f"Space reached RUNNING, but {url}/api/v1/health did not return 200 OK")
        time.sleep(10)

    raise TimeoutError(f"Timed out waiting for Space '{space_id}' to become RUNNING")


def normalize_space_id(raw: str | None, username: str) -> str:
    """Normalize HF_SPACE_ID (handles full URLs, leading slashes or bare Space names)."""
    val = (raw or "").strip().strip("/")
    for prefix in ("https://huggingface.co/spaces/", "http://huggingface.co/spaces/", "huggingface.co/spaces/", "spaces/"):
        if val.lower().startswith(prefix):
            val = val[len(prefix):].strip("/")
    if not val:
        return f"{username}/trace"
    if "/" not in val:
        return f"{username}/{val}"
    return val


def _emit_error(msg: str, token: str | None = None) -> None:
    safe = msg.replace(token, "***") if token else msg
    safe = " ".join(safe.splitlines())
    print(f"::error::{safe}", flush=True)
    print(f"[error] {safe}", file=sys.stderr, flush=True)


def main() -> int:
    from huggingface_hub import HfApi

    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except Exception as exc:
        _emit_error(
            f"Hugging Face authentication failed ({type(exc).__name__}: {exc}). "
            "Verify HF_TOKEN is a valid Write token from https://huggingface.co/settings/tokens.",
            token,
        )
        return 1

    username = who["name"]
    space_id = normalize_space_id(os.environ.get("HF_SPACE_ID"), username)
    print(f"[deploy] Authenticated as '{username}'. Target Space: {space_id}", flush=True)

    try:
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="docker", exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="trace-hf-stage-") as tmp:
            stage_dir = Path(tmp)
            stage_workspace(stage_dir)
            commit_sha = os.environ.get("GITHUB_SHA", "")[:8]
            commit_msg = f"Deploy TRACE ({commit_sha})" if commit_sha else "Deploy TRACE"
            print(f"[deploy] Uploading files to https://huggingface.co/spaces/{space_id} ...", flush=True)
            api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=space_id,
                repo_type="space",
                commit_message=commit_msg,
                delete_patterns=["*"],
            )

        print(f"[deploy] Upload complete: https://huggingface.co/spaces/{space_id}", flush=True)
        if os.environ.get("WAIT_FOR_LIVE", "1") != "0":
            live_url = wait_for_space(api, space_id)
            print(f"[deploy] VERIFIED PUBLIC URL: {live_url}", flush=True)
            print(f"[deploy] API DOCS URL:        {live_url}/docs", flush=True)
        return 0
    except Exception as exc:
        _emit_error(f"Deployment to '{space_id}' failed ({type(exc).__name__}: {exc})", token)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
