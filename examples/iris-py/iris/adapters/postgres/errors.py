"""Typed Postgres adapter errors.

These errors are part of the adapter's public surface: callers (the core loop and
host adapters such as the Lambda handler) can distinguish a retryable storage
failure from a programming error without importing psycopg exceptions.

TransientStoreError subclasses IrisError, so generic iris error handling also
catches it.
"""

from iris.core.errors import IrisError


class TransientStoreError(IrisError):
    """Retryable storage failure (connection exhaustion, shutdown, reset, serialization).

    The operation did not complete and the caller may retry with backoff. Host
    adapters should map this error to a retryable 503 (or 429 with Retry-After)
    rather than an opaque 500. "retryable" is always True today; it is carried as
    an explicit attribute so clients can branch on it.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        """Store the message and retryability flag."""
        self.retryable = retryable
        super().__init__(message)
