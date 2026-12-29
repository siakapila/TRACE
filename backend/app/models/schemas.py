"""Pydantic schemas shared by the processing pipeline and the API.

Geometry supplied by clients (lines, zones) uses *normalised* coordinates in
the range [0, 1], where (0, 0) is the top-left corner of the frame and (1, 1)
is the bottom-right. This keeps configurations resolution-independent.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Point = tuple[float, float]

# Supported pretrained COCO classes (IDs match Ultralytics YOLO COCO weights).
SUPPORTED_CLASSES: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "backpack": 24,
    "handbag": 26,
    "suitcase": 28,
    "baseball bat": 34,
    "knife": 43,
    "scissors": 76,
}
DEFAULT_MULTI_CLASSES: list[str] = ["person", "car", "bicycle", "motorcycle", "knife", "scissors"]
DEFAULT_OPEN_VOCAB_CLASSES: list[str] = [
    "person",
    "knife",
    "gun",
    "pistol",
    "scissors",
    "nail cutter",
    "box cutter",
    "blade",
    "car",
    "bicycle",
    "motorcycle",
]

ALERT_KEYWORDS: tuple[str, ...] = (
    "knife",
    "gun",
    "pistol",
    "handgun",
    "rifle",
    "firearm",
    "weapon",
    "scissors",
    "nail cutter",
    "nail clipper",
    "box cutter",
    "blade",
    "razor",
    "dagger",
    "machete",
    "sword",
    "baseball bat",
    "axe",
    "crowbar",
    "sharp",
)


def is_alert_class(class_name: str) -> bool:
    """Return True if ``class_name`` represents a weapon or sharp object."""
    low = class_name.strip().lower()
    return any(kw in low for kw in ALERT_KEYWORDS)


def _check_normalised(points: list[Point]) -> list[Point]:
    for x, y in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"Coordinates must be normalised to [0, 1]; got ({x}, {y})")
    return points


def _shoelace_area(points: list[Point]) -> float:
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


# --------------------------------------------------------------------------- #
# Processing configuration
# --------------------------------------------------------------------------- #
class LineConfig(BaseModel):
    """A virtual counting line from ``start`` to ``end``.

    A crossing is counted as **IN** when a person moves onto the right-hand
    side of the directed line start -> end (as seen on screen) and **OUT**
    when they move to the left-hand side.
    """

    name: str = Field("Line", min_length=1, max_length=40)
    start: Point
    end: Point

    @model_validator(mode="after")
    def _validate(self) -> "LineConfig":
        _check_normalised([self.start, self.end])
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        if (dx * dx + dy * dy) ** 0.5 < 0.01:
            raise ValueError("Line start and end points are too close together")
        return self


class ZoneConfig(BaseModel):
    """A polygonal occupancy zone."""

    name: str = Field(..., min_length=1, max_length=40)
    points: list[Point] = Field(..., min_length=3, max_length=32)

    @field_validator("points")
    @classmethod
    def _validate_points(cls, v: list[Point]) -> list[Point]:
        _check_normalised(v)
        if _shoelace_area(v) < 1e-4:
            raise ValueError("Zone polygon has (almost) zero area")
        return v


class ProcessingConfig(BaseModel):
    detection_mode: Literal["person_only", "multi_class", "open_vocab"] = Field(
        "person_only",
        description="Person-only tracking, COCO multi-class detection, or open-vocabulary YOLO-World detection",
    )
    classes: list[str] = Field(
        default_factory=lambda: list(DEFAULT_MULTI_CLASSES),
        description="Enabled COCO classes when detection_mode='multi_class' ('person' is always included)",
    )
    custom_classes: list[str] = Field(
        default_factory=lambda: list(DEFAULT_OPEN_VOCAB_CLASSES),
        max_length=25,
        description="Text-prompted classes when detection_mode='open_vocab' ('person' is always index 0)",
    )
    confidence: float = Field(0.25, ge=0.05, le=0.95, description="Detection confidence threshold")
    iou: float = Field(0.5, ge=0.1, le=0.95, description="NMS IoU threshold")
    imgsz: int = Field(640, ge=320, le=1280, description="Inference image size (multiple of 32)")
    frame_stride: int = Field(1, ge=1, le=10, description="Process every Nth frame")
    max_frames: int | None = Field(None, ge=1, description="Stop after this many processed frames")
    min_track_frames: int = Field(
        5, ge=1, le=300, description="Minimum processed frames for a track to count as a person"
    )
    trail_length: int = Field(40, ge=0, le=300, description="Trail length (frames) in exported video")
    export_video: bool = True
    show_raw_detections: bool = Field(
        False, description="Draw untracked raw YOLO person detections (dashed boxes) in exported video"
    )
    line: LineConfig | None = None
    zones: list[ZoneConfig] = Field(default_factory=list, max_length=8)

    @field_validator("classes")
    @classmethod
    def _validate_classes(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in v:
            name = raw.strip().lower()
            if name not in SUPPORTED_CLASSES:
                supported = ", ".join(SUPPORTED_CLASSES)
                raise ValueError(f"Unsupported class '{raw}'. Supported: {supported}")
            if name not in cleaned:
                cleaned.append(name)
        if "person" not in cleaned:
            cleaned.insert(0, "person")
        return cleaned

    @field_validator("custom_classes")
    @classmethod
    def _validate_custom_classes(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in v:
            name = " ".join(raw.strip().lower().split())
            if not name:
                continue
            if len(name) > 40:
                raise ValueError(f"Custom class '{name[:20]}...' exceeds 40 characters")
            if name not in cleaned:
                cleaned.append(name)
        if "person" in cleaned:
            cleaned.remove("person")
        cleaned.insert(0, "person")
        return cleaned

    def active_classes(self) -> list[str]:
        if self.detection_mode == "person_only":
            return ["person"]
        if self.detection_mode == "open_vocab":
            return list(self.custom_classes)
        return list(self.classes)

    def active_class_ids(self) -> list[int]:
        if self.detection_mode == "open_vocab":
            return list(range(len(self.custom_classes)))
        return [SUPPORTED_CLASSES[c] for c in self.active_classes()]

    @field_validator("imgsz")
    @classmethod
    def _multiple_of_32(cls, v: int) -> int:
        if v % 32:
            raise ValueError("imgsz must be a multiple of 32")
        return v

    @field_validator("zones")
    @classmethod
    def _unique_zone_names(cls, v: list[ZoneConfig]) -> list[ZoneConfig]:
        names = [z.name for z in v]
        if len(names) != len(set(names)):
            raise ValueError("Zone names must be unique")
        return v


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
class VideoMetadata(BaseModel):
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int | None = Field(None, description="Reported by the container; may be None")
    duration_s: float | None = None
    codec: str | None = None
    fps_estimated: bool = Field(False, description="True if the container reported no valid FPS")


class ProcessingInfo(BaseModel):
    frames_read: int
    frames_processed: int
    frame_stride: int
    elapsed_s: float
    processing_fps: float
    model: str
    device: str
    tracker: str
    detection_mode: str = "person_only"
    classes: list[str] = Field(default_factory=lambda: ["person"])
    annotated_codec: str | None = None


class ClassSummary(BaseModel):
    class_name: str
    total_detections: int
    peak_in_frame: int
    avg_in_frame: float


class AlertEvent(BaseModel):
    class_name: str
    frame: int
    time_s: float
    confidence: float
    bbox: list[float]


class Summary(BaseModel):
    unique_track_ids: int = Field(..., description="All distinct tracker IDs ever assigned")
    confirmed_people: int = Field(
        ..., description="Tracks observed for at least `min_track_frames` processed frames"
    )
    min_track_frames: int
    peak_people: int
    peak_people_time_s: float | None
    avg_people: float
    peak_raw_people: int | None = None
    peak_raw_people_time_s: float | None = None
    avg_raw_people: float | None = None
    analysed_duration_s: float


class CrossingEvent(BaseModel):
    track_id: int
    direction: Literal["in", "out"]
    frame: int
    time_s: float


class LineResult(BaseModel):
    name: str
    start: Point
    end: Point
    entries: int
    exits: int
    net: int
    events: list[CrossingEvent]


class ZoneResult(BaseModel):
    name: str
    points: list[Point]
    peak_occupancy: int
    peak_time_s: float | None
    avg_occupancy: float
    unique_visitors: int = Field(..., description="Confirmed tracks that entered the zone")
    avg_dwell_s: float
    max_dwell_s: float


class TimeSeriesPoint(BaseModel):
    frame: int
    time_s: float
    people: int
    raw_people: int | None = None
    zones: dict[str, int] = Field(default_factory=dict)


class TrackSummary(BaseModel):
    track_id: int
    first_frame: int
    last_frame: int
    first_time_s: float
    last_time_s: float
    duration_s: float
    frames_observed: int
    mean_confidence: float
    path_length_px: float
    avg_speed_px_s: float
    confirmed: bool
    points: list[Point] = Field(
        default_factory=list, description="Down-sampled anchor path in pixel coordinates"
    )


class AnalyticsResult(BaseModel):
    job_id: str
    created_at: datetime
    video: VideoMetadata
    config: ProcessingConfig
    processing: ProcessingInfo
    summary: Summary
    class_counts: list[ClassSummary] = Field(default_factory=list)
    alert_events: list[AlertEvent] = Field(default_factory=list)
    line: LineResult | None = None
    zones: list[ZoneResult] = Field(default_factory=list)
    timeseries: list[TimeSeriesPoint] = Field(default_factory=list)
    tracks: list[TrackSummary] = Field(default_factory=list)
    heatmap_grid: list[list[float]] = Field(
        default_factory=list, description="Coarse, normalised (0-1) presence density grid"
    )
    artifacts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class JobRecord(BaseModel):
    job_id: str
    status: JobStatus
    filename: str
    progress: float = Field(0.0, ge=0.0, le=1.0)
    message: str = ""
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    video: VideoMetadata | None = None
    config: ProcessingConfig | None = None


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    device: str
    weights: str
    weights_available: bool


class DebugDetection(BaseModel):
    status: Literal["tracked", "raw_only"]
    track_id: int | None = None
    class_name: str = "person"
    confidence: float
    bbox: list[float]


class FrameDebugResult(BaseModel):
    job_id: str
    frame: int
    time_s: float
    confidence: float
    iou: float
    imgsz: int
    raw_people: int
    tracked_people: int
    untracked_people: int
    detections: list[DebugDetection]
    image_b64: str


# --------------------------------------------------------------------------- #
# Live RTSP / Real-time monitoring
# --------------------------------------------------------------------------- #
class LiveStreamConfig(BaseModel):
    source: str = Field(
        "simulated",
        min_length=1,
        max_length=512,
        description="RTSP URL (e.g. rtsp://127.0.0.1:8554/trace) or 'simulated' for built-in real-time feed",
    )
    detection_mode: Literal["person_only", "multi_class", "open_vocab"] = "multi_class"
    classes: list[str] = Field(default_factory=lambda: list(DEFAULT_MULTI_CLASSES))
    custom_classes: list[str] = Field(default_factory=lambda: list(DEFAULT_OPEN_VOCAB_CLASSES), max_length=25)
    confidence: float = Field(0.25, ge=0.05, le=0.95)
    iou: float = Field(0.5, ge=0.1, le=0.95)
    imgsz: int = Field(640, ge=320, le=1280)
    min_track_frames: int = Field(3, ge=1, le=120)
    trail_length: int = Field(30, ge=0, le=200)
    show_raw_detections: bool = False

    def to_processing_config(self) -> ProcessingConfig:
        return ProcessingConfig(
            detection_mode=self.detection_mode,
            classes=self.classes,
            custom_classes=self.custom_classes,
            confidence=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            min_track_frames=self.min_track_frames,
            trail_length=self.trail_length,
            export_video=False,
            show_raw_detections=self.show_raw_detections,
        )


class LiveHistoryPoint(BaseModel):
    time_s: float
    people: int
    raw_people: int


class LiveStreamStatus(BaseModel):
    running: bool
    state: Literal["idle", "connecting", "running", "reconnecting", "error"]
    source: str = ""
    source_kind: str = ""
    model: str = ""
    detection_mode: str = "multi_class"
    classes: list[str] = Field(default_factory=list)
    people_in_frame: int = 0
    raw_people_in_frame: int = 0
    confirmed_people: int = 0
    unique_track_ids: int = 0
    peak_people: int = 0
    fps: float = 0.0
    frames_processed: int = 0
    uptime_s: float = 0.0
    current_classes: dict[str, int] = Field(default_factory=dict)
    total_class_detections: dict[str, int] = Field(default_factory=dict)
    recent_alerts: list[AlertEvent] = Field(default_factory=list)
    history: list[LiveHistoryPoint] = Field(default_factory=list)
    error: str | None = None
