"""Download pretrained YOLO weights and a sample pedestrian video.

Usage:  python scripts/download_assets.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ASSETS = {
    ROOT / "weights" / "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    ROOT / "weights" / "yolov8s-worldv2.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt",
    # OpenCV's public pedestrian test clip (768x576, ~80 s at 10 FPS)
    ROOT / "sample_videos" / "vtest.avi": "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi",
}


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.relative_to(ROOT)} already exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {url}")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    print(f"[ ok ] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    failed = 0
    for dest, url in ASSETS.items():
        try:
            download(url, dest)
        except Exception as exc:  # network errors etc.
            failed += 1
            print(f"[fail] {dest.name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
