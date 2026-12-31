"""Download pretrained YOLO weights and verified sample videos.

Usage:  python scripts/download_assets.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"User-Agent": "TRACE/1.0 (https://github.com/siakapila/TRACE)"}

ASSETS = {
    ROOT / "weights" / "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    ROOT / "weights" / "yolov8s-worldv2.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt",
    # OpenCV pedestrian & parked cars sample (768x576, 10 FPS)
    ROOT / "sample_videos" / "vtest.avi": "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi",
}

# Wikimedia Commons CC/public-domain clips trimmed and transcoded to compact H.264 MP4s
COMMONS_CLIPS: list[tuple[Path, str, int, int]] = [
    (
        ROOT / "sample_videos" / "traffic_cyclists.mp4",
        "https://upload.wikimedia.org/wikipedia/commons/3/31/Cyclist-controlled_traffic_light_phases.webm",
        0,
        15,
    ),
    (
        ROOT / "sample_videos" / "knife_cutting.mp4",
        "https://upload.wikimedia.org/wikipedia/commons/3/3f/Krups_Type_378_C_in_action.webm",
        2,
        12,
    ),
    (
        ROOT / "sample_videos" / "scissors_cutting.mp4",
        "https://upload.wikimedia.org/wikipedia/commons/c/c5/Aerra%27s_Films_of_the_Ordinary_IV_--_Scissors_Cutting_Card_Stock.webm",
        0,
        12,
    ),
]


def _get_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.relative_to(ROOT)} already exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    print(f"[ ok ] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.2f} MB)")


def download_and_trim(url: str, dest: Path, start_s: int, dur_s: int) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.relative_to(ROOT)} already exists")
        return
    ffmpeg = _get_ffmpeg()
    if not ffmpeg:
        print(f"[skip] {dest.name}: ffmpeg not found for transcode", file=sys.stderr)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[get ] {dest.name} <- {url}")
    req = urllib.request.Request(url, headers=HEADERS)
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tf:
        tmp = Path(tf.name)
        with urllib.request.urlopen(req, timeout=120) as resp:
            while chunk := resp.read(1 << 19):
                tf.write(chunk)
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-ss", str(start_s), "-t", str(dur_s), "-i", str(tmp),
                "-vf", "scale='min(960,iw)':-2",
                "-r", "15", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                "-pix_fmt", "yuv420p", "-an", str(dest),
            ],
            check=True,
        )
        print(f"[ ok ] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.2f} MB)")
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    failed = 0
    for dest, url in ASSETS.items():
        try:
            download(url, dest)
        except Exception as exc:
            failed += 1
            print(f"[fail] {dest.name}: {exc}", file=sys.stderr)
    for dest, url, start_s, dur_s in COMMONS_CLIPS:
        try:
            download_and_trim(url, dest, start_s, dur_s)
        except Exception as exc:
            failed += 1
            print(f"[fail] {dest.name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
