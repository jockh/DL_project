class QueueUnavailableError(RuntimeError):
    """Raised when the configured queue backend cannot accept work."""


class QueueEnqueueError(RuntimeError):
    """Raised when a queue backend fails while enqueueing work."""
