class VolumeEstimationError(Exception):
    """Base exception for recoverable volume estimation failures."""


class VolumeModelUnavailable(VolumeEstimationError):
    """Raised when a configured model path or optional dependency is missing."""

    code = "model_not_found"

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code


class UnsupportedVolumeModelType(VolumeEstimationError):
    """Raised when configuration asks for an unsupported adapter type."""
