"""End-to-end video analysis pipeline.

For each processed frame:

    decode -> detect + track -> update trajectories / heatmap / line / zones
           -> annotate -> write frame

Everything reported in :class:`AnalyticsResult` is computed from what the
tracker actually returned; nothing is estimated or synthesised.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import cv2

from app.core.exceptions import InvalidVideoError
from app.models.schemas import (
    AlertEvent,
    AnalyticsResult,
    ClassSummary,
    LineResult,
    ProcessingConfig,
    ProcessingInfo,
    Summary,
    TimeSeriesPoint,
    is_alert_class,
)
from app.services.annotator import Annotator
from app.services.geometry import to_pixels
from app.services.heatmap import HeatmapAccumulator
from app.services.line_counter import LineCounter
from app.services.tracking import PERSON_CLASS_ID, PersonTracker
from app.services.trajectories import TrajectoryStore
from app.services.video_io import BackgroundSampler, probe_video, transcode_to_h264
from app.services.zones import ZoneMonitor

logger = logging.getLogger(__name__)

# (config, effective_fps) -> tracker
TrackerFactory = Callable[[ProcessingConfig, float], PersonTracker]
ProgressCallback = Callable[[float, str], None]

ARTIFACT_FILES = {
    "annotated_video": "annotated.mp4",
    "heatmap": "heatmap.png",
    "trajectories": "trajectories.png",
    "background": "background.jpg",
    "results": "results.json",
}


class VideoAnalyzer:
    def __init__(self, tracker_factory: TrackerFactory, device: str = "cpu") -> None:
        self.tracker_factory = tracker_factory
        self.device = device

    def run(
        self,
        video_path: Path,
        config: ProcessingConfig,
        output_dir: Path,
        job_id: str,
        filename: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> AnalyticsResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        report = progress or (lambda frac, msg: None)
        meta = probe_video(video_path, filename)
        w, h, fps = meta.width, meta.height, meta.fps
        stride = config.frame_stride
        warnings: list[str] = []
        if meta.fps_estimated:
            warnings.append(f"Video did not report a valid frame rate; assumed {fps} FPS for timings.")

        report(0.0, "Loading model")
        tracker = self.tracker_factory(config, fps / stride)

        # --- analytics components -------------------------------------------
        diag = (w * w + h * h) ** 0.5
        line_counter = None
        if config.line:
            a, b = to_pixels([config.line.start, config.line.end], w, h)
            line_counter = LineCounter(a, b, config.line.name, margin_px=max(2.0, 0.005 * diag))
        zones = [ZoneMonitor(z.name, to_pixels(z.points, w, h), z.points) for z in config.zones]
        zone_geoms = [(z.name, z.polygon) for z in zones]
        trajectories = TrajectoryStore()
        heatmap = HeatmapAccumulator(w, h)
        background = BackgroundSampler(meta.frame_count)
        annotator = Annotator(w, h)
        timeseries: list[TimeSeriesPoint] = []
        class_totals: Counter[str] = Counter()
        class_peaks: Counter[str] = Counter()
        alert_events: list[AlertEvent] = []
        max_alert_events = 500

        # Total frames we expect to *read*, used for progress only.
        expected = meta.frame_count
        if config.max_frames:
            cap_frames = config.max_frames * stride
            expected = min(expected, cap_frames) if expected else cap_frames

        raw_video = output_dir / "annotated_raw.mp4"
        writer = None
        if config.export_video:
            writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
            if not writer.isOpened():
                writer = None
                warnings.append("Annotated video could not be written on this system.")

        cap = cv2.VideoCapture(str(video_path))
        frame_idx = -1
        processed = 0
        last_reported = -1.0
        started = time.perf_counter()
        report(0.0, "Processing frames")
        try:
            while True:
                if config.max_frames and processed >= config.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % stride:
                    continue
                if frame.shape[0] != h or frame.shape[1] != w:
                    frame = cv2.resize(frame, (w, h))
                t = frame_idx / fps

                detections = tracker.update(frame)
                raw_people = getattr(tracker, "last_raw_people", None)
                untracked_people = getattr(tracker, "last_untracked_people", [])
                frame_classes = Counter(d.class_name for d in detections)
                for cname, cnt in frame_classes.items():
                    class_totals[cname] += cnt
                    if cnt > class_peaks[cname]:
                        class_peaks[cname] = cnt

                frame_alerts = 0
                for d in detections:
                    if is_alert_class(d.class_name):
                        frame_alerts += 1
                        if len(alert_events) < max_alert_events:
                            alert_events.append(
                                AlertEvent(
                                    class_name=d.class_name,
                                    frame=frame_idx,
                                    time_s=round(t, 3),
                                    confidence=round(d.confidence, 3),
                                    bbox=[round(v, 1) for v in d.bbox],
                                )
                            )

                person_dets = [d for d in detections if d.class_id == PERSON_CLASS_ID and d.track_id is not None]
                raw_count = len(raw_people) if raw_people is not None else len(person_dets)
                anchors = {d.track_id: d.anchor for d in person_dets if d.track_id is not None}
                trajectories.update(frame_idx, t, person_dets)
                heatmap.add(anchors.values())
                background.offer(frame_idx, frame)
                if line_counter:
                    line_counter.update(frame_idx, t, anchors)
                zone_counts = {z.name: z.update(t, anchors) for z in zones}
                timeseries.append(
                    TimeSeriesPoint(
                        frame=frame_idx,
                        time_s=round(t, 3),
                        people=len(person_dets),
                        raw_people=raw_count,
                        zones=zone_counts,
                    )
                )

                if writer is not None:
                    trails = {
                        d.track_id: trajectories.recent_points(d.track_id, config.trail_length)
                        for d in person_dets
                        if d.track_id is not None
                    }
                    if zone_geoms:
                        annotator.draw_zones(frame, zone_geoms, zone_counts)
                    if line_counter:
                        annotator.draw_line(
                            frame,
                            line_counter.start,
                            line_counter.end,
                            line_counter.name,
                            line_counter.entries,
                            line_counter.exits,
                        )
                    if config.show_raw_detections and untracked_people:
                        annotator.draw_raw_detections(frame, untracked_people)
                    annotator.draw_tracks(frame, detections, trails)
                    hud = [
                        ("Time", f"{t:6.1f}s"),
                        ("People", str(len(person_dets))),
                        ("Tracks", str(len(trajectories))),
                    ]
                    if config.show_raw_detections:
                        hud.append(("Raw YOLO", str(raw_count)))
                    if config.detection_mode in ("multi_class", "open_vocab"):
                        other_count = len(detections) - len(person_dets)
                        hud.append(("Other obj", str(other_count)))
                    if frame_alerts > 0 or len(alert_events) > 0:
                        hud.append(("Flagged", f"{frame_alerts} ({len(alert_events)} tot)"))
                    if line_counter:
                        hud.append(("In / Out", f"{line_counter.entries} / {line_counter.exits}"))
                    annotator.draw_hud(frame, hud)
                    writer.write(frame)

                processed += 1
                if expected:
                    frac = min(0.99, (frame_idx + 1) / expected)
                    if frac - last_reported >= 0.01:
                        last_reported = frac
                        report(frac * 0.95, f"Processed {processed} frames")
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        elapsed = time.perf_counter() - started
        if processed == 0:
            raise InvalidVideoError("No frames could be decoded from the video.")
        frames_read = frame_idx + 1

        # --- artefacts ------------------------------------------------------
        report(0.96, "Rendering artefacts")
        artifacts: list[str] = []
        annotated_codec = None
        if writer is not None and raw_video.exists():
            final = output_dir / ARTIFACT_FILES["annotated_video"]
            if transcode_to_h264(raw_video, final):
                raw_video.unlink(missing_ok=True)
                annotated_codec = "h264"
            else:
                raw_video.replace(final)
                annotated_codec = "mp4v"
                warnings.append("ffmpeg unavailable: annotated video saved as MPEG-4 (may not play in browsers).")
            artifacts.append("annotated_video")

        plate = background.plate()
        if plate is not None:
            cv2.imwrite(str(output_dir / ARTIFACT_FILES["background"]), plate, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(output_dir / ARTIFACT_FILES["heatmap"]), heatmap.render(plate))
            confirmed_paths = trajectories.paths(config.min_track_frames)
            traj_img = annotator.render_trajectories(plate, confirmed_paths)
            if zone_geoms:
                annotator.draw_zones(traj_img, zone_geoms)
            if line_counter:
                annotator.draw_line(traj_img, line_counter.start, line_counter.end, line_counter.name)
            cv2.imwrite(str(output_dir / ARTIFACT_FILES["trajectories"]), traj_img)
            artifacts += ["background", "heatmap", "trajectories"]

        # --- metrics --------------------------------------------------------
        confirmed = trajectories.confirmed_ids(config.min_track_frames)
        people_counts = [p.people for p in timeseries]
        raw_counts = [p.raw_people if p.raw_people is not None else p.people for p in timeseries]
        peak = max(people_counts)
        peak_raw = max(raw_counts)
        seconds_per_processed = stride / fps

        line_result = None
        if line_counter and config.line:
            line_result = LineResult(
                name=line_counter.name,
                start=config.line.start,
                end=config.line.end,
                entries=line_counter.entries,
                exits=line_counter.exits,
                net=line_counter.entries - line_counter.exits,
                events=line_counter.events,
            )

        class_counts = [
            ClassSummary(
                class_name=cname,
                total_detections=total,
                peak_in_frame=class_peaks[cname],
                avg_in_frame=round(total / processed, 3),
            )
            for cname, total in sorted(class_totals.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        result = AnalyticsResult(
            job_id=job_id,
            created_at=datetime.now(timezone.utc),
            video=meta,
            config=config,
            processing=ProcessingInfo(
                frames_read=frames_read,
                frames_processed=processed,
                frame_stride=stride,
                elapsed_s=round(elapsed, 2),
                processing_fps=round(processed / elapsed, 2) if elapsed > 0 else 0.0,
                model=getattr(tracker, "name", type(tracker).__name__),
                device=self.device,
                tracker="ByteTrack",
                detection_mode=config.detection_mode,
                classes=config.active_classes(),
                annotated_codec=annotated_codec,
            ),
            summary=Summary(
                unique_track_ids=len(trajectories),
                confirmed_people=len(confirmed),
                min_track_frames=config.min_track_frames,
                peak_people=peak,
                peak_people_time_s=timeseries[people_counts.index(peak)].time_s if peak > 0 else None,
                avg_people=round(sum(people_counts) / len(people_counts), 3),
                peak_raw_people=peak_raw,
                peak_raw_people_time_s=timeseries[raw_counts.index(peak_raw)].time_s if peak_raw > 0 else None,
                avg_raw_people=round(sum(raw_counts) / len(raw_counts), 3),
                analysed_duration_s=round(frames_read / fps, 3),
            ),
            class_counts=class_counts,
            alert_events=alert_events,
            line=line_result,
            zones=[z.summary(seconds_per_processed, confirmed) for z in zones],
            timeseries=timeseries,
            tracks=trajectories.summaries(config.min_track_frames),
            heatmap_grid=heatmap.coarse_grid() if heatmap.samples else [],
            artifacts=artifacts + ["results"],
            warnings=warnings,
        )
        (output_dir / ARTIFACT_FILES["results"]).write_text(result.model_dump_json(indent=2), encoding="utf-8")
        report(1.0, "Completed")
        logger.info(
            "Job %s: %d frames in %.1fs (%.1f fps), %d confirmed people",
            job_id, processed, elapsed, result.processing.processing_fps, len(confirmed),
        )
        return result


def load_result(path: Path) -> AnalyticsResult:
    return AnalyticsResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
