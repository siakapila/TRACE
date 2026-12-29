"""Domain exceptions. The API layer maps these to HTTP status codes."""


class TraceError(Exception):
    """Base class for all expected, user-facing TRACE errors."""

    status_code: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidVideoError(TraceError):
    """The uploaded file is not a readable video in a supported format."""

    status_code = 422


class UploadTooLargeError(TraceError):
    status_code = 413


class JobNotFoundError(TraceError):
    status_code = 404


class JobNotReadyError(TraceError):
    """Results were requested for a job that has not completed."""

    status_code = 409


class ArtifactNotFoundError(TraceError):
    status_code = 404
