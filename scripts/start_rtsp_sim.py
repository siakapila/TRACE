"""Start a real simulated RTSP CCTV stream using MediaMTX + FFmpeg.

Publishes a looping H.264 stream at:
    rtsp://127.0.0.1:8554/trace

Usage:
    python scripts/start_rtsp_sim.py
    python scripts/start_rtsp_sim.py --video sample_videos/vtest.avi
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools" / "mediamtx"
DEFAULT_VIDEO = ROOT / "sample_videos" / "vtest.avi"
MEDIAMTX_CFG = ROOT / "docker" / "mediamtx.yml"
RTSP_URL = "rtsp://127.0.0.1:8554/trace"


def get_ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError("ffmpeg not found. Install imageio-ffmpeg or add ffmpeg to PATH.")


def ensure_mediamtx() -> Path:
    exe_name = "mediamtx.exe" if platform.system() == "Windows" else "mediamtx"
    local_bin = TOOLS_DIR / exe_name
    if local_bin.exists():
        return local_bin
    sys_bin = shutil.which(exe_name)
    if sys_bin:
        return Path(sys_bin)

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    os_name = {"Windows": "windows", "Linux": "linux", "Darwin": "darwin"}.get(platform.system(), "linux")
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "amd64"
    ext = ".zip" if os_name == "windows" else ".tar.gz"

    print("[RTSP] Fetching latest MediaMTX release metadata from GitHub...")
    req = urllib.request.Request(
        "https://api.github.com/repos/bluenviron/mediamtx/releases/latest",
        headers={"User-Agent": "TRACE-RTSP-Sim"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))

    target_suffix = f"_{os_name}_{arch}{ext}"
    asset_url = next((a["browser_download_url"] for a in rel.get("assets", []) if a["name"].endswith(target_suffix)), None)
    if not asset_url:
        raise RuntimeError(f"Could not find MediaMTX release asset ending with {target_suffix}")

    print(f"[RTSP] Downloading MediaMTX: {asset_url}")
    with urllib.request.urlopen(asset_url, timeout=120) as resp:
        archive_bytes = resp.read()

    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
            for member in zf.namelist():
                if Path(member).name == exe_name:
                    local_bin.write_bytes(zf.read(member))
                    break
    else:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if Path(member.name).name == exe_name:
                    f = tf.extractfile(member)
                    if f:
                        local_bin.write_bytes(f.read())
                        local_bin.chmod(0o755)
                        break

    if not local_bin.exists():
        raise RuntimeError("MediaMTX binary was not found in downloaded archive.")
    print(f"[RTSP] MediaMTX ready: {local_bin}")
    return local_bin


def wait_port(host: str, port: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Start MediaMTX + FFmpeg simulated RTSP CCTV stream.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Video file to stream in a loop")
    args = parser.parse_args()

    if not args.video.exists():
        print(f"[RTSP] Video not found: {args.video}. Run `python scripts/download_assets.py` first.", file=sys.stderr)
        return 1

    mediamtx = ensure_mediamtx()
    ffmpeg = get_ffmpeg()

    print(f"[RTSP] Starting MediaMTX server on :8554 ...")
    mtx_cmd = [str(mediamtx), str(MEDIAMTX_CFG)] if MEDIAMTX_CFG.exists() else [str(mediamtx)]
    mtx_proc = subprocess.Popen(mtx_cmd, cwd=TOOLS_DIR)

    if not wait_port("127.0.0.1", 8554):
        print("[RTSP] MediaMTX failed to bind port 8554.", file=sys.stderr)
        mtx_proc.terminate()
        return 1

    ff_cmd = [
        ffmpeg,
        "-loglevel", "warning",
        "-re",
        "-stream_loop", "-1",
        "-i", str(args.video),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-tune", "zerolatency",
        "-pix_fmt", "yuv420p",
        "-an",
        "-f", "rtsp",
        "-rtsp_transport", "tcp",
        RTSP_URL,
    ]
    print(f"[RTSP] Publishing {args.video.name} -> {RTSP_URL} (Ctrl+C to stop)")
    ff_proc = subprocess.Popen(ff_cmd, cwd=ROOT)

    try:
        while True:
            if mtx_proc.poll() is not None or ff_proc.poll() is not None:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[RTSP] Stopping simulated RTSP stream...")
    finally:
        for p in (ff_proc, mtx_proc):
            if p.poll() is None:
                p.terminate()
        for p in (ff_proc, mtx_proc):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
