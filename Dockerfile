FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

# System libraries for OpenCV, H.264 transcoding (ffmpeg), CLIP install (git) and Nginx reverse proxy
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    nginx \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user \
    && mkdir -p /var/log/nginx /var/lib/nginx \
    && chown -R user:user /var/log/nginx /var/lib/nginx
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /app/requirements.txt \
    && pip install --no-deps git+https://github.com/ultralytics/CLIP.git

COPY --chown=user:user . /app
RUN sed -i 's/\r$//' /app/docker/start.sh \
    && chmod +x /app/docker/start.sh \
    && mkdir -p /app/outputs/jobs /app/weights /app/sample_videos /tmp/Ultralytics \
    && chown -R user:user /app /tmp/Ultralytics

USER user

# Pre-download YOLO11n, YOLO-World v2 weights, sample video and CLIP text encoder into the image
RUN python scripts/download_assets.py \
    && python -c "from ultralytics import YOLOWorld; m = YOLOWorld('weights/yolov8s-worldv2.pt'); m.set_classes(['person', 'knife', 'gun'])"

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/v1/health', timeout=3)" || exit 1

CMD ["/app/docker/start.sh"]
