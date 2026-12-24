"""Recording Scheduler: captures wakes instead of arming timers."""


class InMemoryScheduler:
    """Scheduler port that records scheduled wakes for assertions."""

    def __init__(self) -> None:
        """Create an empty wake list."""
        self.wakes: list[tuple[str, str, str]] = []

    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        """Record one wake request."""
        self.wakes.append((session_id, wake_id, wake_at))
