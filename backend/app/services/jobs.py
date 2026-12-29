"""Background job management.

Uploads are processed asynchronously in a small thread pool so the API stays
responsive. Each job lives in ``<data_dir>/jobs/<job_id>/`` with:

* ``input.<ext>``      the uploaded video
* ``job.json``         status record (survives API restarts)
* ``results.json`` and rendered artefacts once completed
"""

from __future__ import annotations

import logging
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from app.core.exceptions import (
    ArtifactNotFoundError,
    JobNotFoundError,
    JobNotReadyError,
    TraceError,
)
from app.models.schemas import AnalyticsResult, JobRecord, JobStatus, ProcessingConfig, VideoMetadata
from app.services.pipeline import ARTIFACT_FILES, VideoAnalyzer, load_result

logger = logging.getLogger(__name__)

_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobManager:
    def __init__(self, jobs_dir: Path, analyzer: VideoAnalyzer, max_workers: int = 1) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.analyzer = analyzer
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="trace-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._recover()

    # ------------------------------------------------------------------ utils
    def _job_dir(self, job_id: str) -> Path:
        if not _JOB_ID_RE.match(job_id):  # also blocks path traversal
            raise JobNotFoundError(f"Job '{job_id}' not found")
        return self.jobs_dir / job_id

    def _persist(self, record: JobRecord) -> None:
        path = self.jobs_dir / record.job_id / "job.json"
        if path.parent.exists():
            path.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    def _update(self, job_id: str, **changes) -> JobRecord:
        with self._lock:
            record = self._jobs[job_id].model_copy(update={**changes, "updated_at": _now()})
            self._jobs[job_id] = record
            self._persist(record)
            return record

    def _recover(self) -> None:
        """Load job records from disk; jobs interrupted by a restart are marked failed."""
        for path in self.jobs_dir.glob("*/job.json"):
            try:
                record = JobRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if record.status in (JobStatus.queued, JobStatus.processing):
                record = record.model_copy(update={
                    "status": JobStatus.failed, "error": "Interrupted by server restart", "updated_at": _now(),
                })
                path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            self._jobs[record.job_id] = record

    # ------------------------------------------------------------------- API
    def new_job_dir(self) -> tuple[str, Path]:
        job_id = uuid.uuid4().hex[:12]
        path = self.jobs_dir / job_id
        path.mkdir(parents=True)
        return job_id, path

    def discard(self, job_id: str) -> None:
        shutil.rmtree(self._job_dir(job_id), ignore_errors=True)

    def submit(self, job_id: str, video_path: Path, filename: str, metadata: VideoMetadata, config: ProcessingConfig) -> JobRecord:
        now = _now()
        record = JobRecord(
            job_id=job_id, status=JobStatus.queued, filename=filename, message="Queued",
            created_at=now, updated_at=now, video=metadata, config=config,
        )
        with self._lock:
            self._jobs[job_id] = record
            self._persist(record)
        self._executor.submit(self._run, job_id, video_path, filename, config)
        return record

    def _run(self, job_id: str, video_path: Path, filename: str, config: ProcessingConfig) -> None:
        self._update(job_id, status=JobStatus.processing, message="Starting")

        def progress(frac: float, message: str) -> None:
            self._update(job_id, progress=round(min(max(frac, 0.0), 1.0), 4), message=message)

        try:
            self.analyzer.run(video_path, config, self._job_dir(job_id), job_id, filename, progress)
            self._update(job_id, status=JobStatus.completed, progress=1.0, message="Completed")
        except TraceError as exc:
            logger.warning("Job %s failed: %s", job_id, exc.message)
            self._update(job_id, status=JobStatus.failed, error=exc.message, message="Failed")
        except Exception as exc:  # unexpected - keep the server alive, report it
            logger.exception("Job %s crashed", job_id)
            self._update(job_id, status=JobStatus.failed, error=f"Processing error: {exc}", message="Failed")

    def get(self, job_id: str) -> JobRecord:
        self._job_dir(job_id)
        with self._lock:
            record = self._jobs.get(job_id)
        if record is None:
            raise JobNotFoundError(f"Job '{job_id}' not found")
        return record

    def list(self) -> list[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)

    def results(self, job_id: str) -> AnalyticsResult:
        record = self.get(job_id)
        if record.status != JobStatus.completed:
            raise JobNotReadyError(f"Job '{job_id}' is {record.status.value}; results are not available")
        return load_result(self._job_dir(job_id) / ARTIFACT_FILES["results"])

    def artifact_path(self, job_id: str, name: str) -> Path:
        record = self.get(job_id)
        if name not in ARTIFACT_FILES:
            raise ArtifactNotFoundError(f"Unknown artefact '{name}'. Options: {', '.join(ARTIFACT_FILES)}")
        if record.status != JobStatus.completed:
            raise JobNotReadyError(f"Job '{job_id}' is {record.status.value}")
        path = self._job_dir(job_id) / ARTIFACT_FILES[name]
        if not path.exists():
            raise ArtifactNotFoundError(f"Artefact '{name}' was not produced for this job")
        return path

    def input_video_path(self, job_id: str) -> Path:
        job_dir = self._job_dir(job_id)
        self.get(job_id)
        for p in job_dir.glob("input.*"):
            if p.is_file():
                return p
        raise ArtifactNotFoundError(f"Stored input video for job '{job_id}' was not found")

    def delete(self, job_id: str) -> None:
        record = self.get(job_id)
        if record.status in (JobStatus.queued, JobStatus.processing):
            raise JobNotReadyError("Cannot delete a job that is still running")
        with self._lock:
            self._jobs.pop(job_id, None)
        self.discard(job_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
