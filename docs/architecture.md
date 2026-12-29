# TRACE Architecture & Design Notes

## 1. Separation of Concerns

TRACE splits the system into three cleanly isolated layers:

1. **Computer Vision & Spatial Analytics (`backend/app/services/`)**:
   - Pure Python/NumPy/OpenCV modules with no HTTP or UI dependencies.
   - `PersonTracker` is a `typing.Protocol`, allowing `YoloByteTracker` in production and deterministic `ScriptedTracker` fixtures in unit tests.
2. **REST API & Job Orchestration (`backend/app/api/`, `backend/app/services/jobs.py`)**:
   - Asynchronous upload handling (`POST /api/v1/jobs` returns `202 Accepted` immediately).
   - `JobManager` runs CPU inference in a bounded `ThreadPoolExecutor` and persists `job.json` + `results.json` to disk per job ID, recovering cleanly if the server restarts.
3. **Interactive Dashboard (`frontend/`)**:
   - Stateless Streamlit + Plotly UI communicating exclusively over HTTP (`TraceClient`).
   - Can be deployed alongside the API in a single container behind Nginx, or scaled independently by setting `TRACE_API_URL`.

---

## 2. Computer Vision Pipeline Details

### Detection vs. Tracking
- **YOLO (`yolo11n.pt`)** detects bounding boxes independently on each processed frame (COCO class `0` `person` in person-only mode, or selected COCO vehicle classes alongside `person` in multi-class mode).
- **Two-Stage ByteTrack**: `YoloByteTracker` runs a single YOLO forward pass at `min(0.10, confidence)` and feeds person boxes directly into Ultralytics' `BYTETracker` with `track_high_thresh = confidence`, `new_track_thresh = confidence`, and `track_low_thresh = min(0.10, confidence / 2)`. High-confidence detections initiate and match tracks, while low-confidence detections (`0.10..confidence`) recover already-active tracks through partial occlusions without spawning noisy new tracks.
- Because raw post-NMS person detections (`>= confidence`) and active ByteTrack outputs come from the same pass, TRACE records both `people` (tracked) and `raw_people` (raw YOLO) per frame for debugging, and exposes `GET /api/v1/jobs/{job_id}/debug/frame` to visually compare solid tracked boxes against dashed untracked raw detections.
- Each person is represented spatially by their **foot anchor** `(cx, y2)` — the bottom centre of their bounding box — which corresponds much more closely to their floor position than the box centre.

### Confirmed People vs. Raw Track IDs
Short 1–2 frame detections (flicker or partial occlusions) can inflate raw track ID counts. TRACE computes and reports **both**:
- `unique_track_ids`: every distinct integer ID emitted by ByteTrack.
- `confirmed_people`: tracks observed for at least `min_track_frames` processed frames (default `5`).

### Normalised Coordinates
Counting lines and polygon zones are supplied in normalised `[0, 1]` coordinates relative to frame width and height. This keeps analytics configurations resolution-independent across different cameras and preview sizes.

### Virtual Line Counting with Hysteresis
A track is counted as crossing line `A -> B` only when:
1. Its anchor moves from one side of the infinite line to the opposite side, **outside** a perpendicular dead-band (`margin_px = max(2, 0.5% of frame diagonal)`) that filters bounding-box jitter while standing near the line.
2. The movement segment `(prev_pos -> curr_pos)` intersects the finite line segment `A-B` (walking around the endpoints does not trigger a crossing).

### Occupancy Zones & Dwell Time
Point-in-polygon tests use ray casting with explicit edge inclusion. Per zone, TRACE computes:
- Per-frame occupancy time series, peak occupancy, peak timestamp, and average occupancy.
- Unique confirmed visitors and average/maximum dwell time (`frames_inside * (frame_stride / fps)`).

### Median Background Plate & Presence Heatmap
`BackgroundSampler` captures up to 25 evenly spaced frames and computes their per-pixel median to obtain a clean "empty scene" backdrop without moving pedestrians. `HeatmapAccumulator` increments a down-scaled density grid at every anchor observation, applies Gaussian smoothing, normalises to `[0, 1]`, and composites a Turbo colourmap onto the darkened background plate.

### Browser-Playable Annotated Video
OpenCV's built-in `mp4v` writer produces MPEG-4 Part 2 streams that HTML5 `<video>` elements in modern browsers cannot decode. When `ffmpeg` is available (via system `ffmpeg` or `imageio-ffmpeg`), TRACE transcodes the output to H.264 (`libx264`, `yuv420p`, `+faststart`) so annotated videos play natively inside the dashboard.
