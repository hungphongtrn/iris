"""Deterministic Clock and IdGen implementations for tests."""

from datetime import UTC, datetime, timedelta


class FixedClock:
    """A clock that only moves when a test advances it."""

    def __init__(self, now: datetime | None = None) -> None:
        """Start at `now` (2026-12-23T00:00:00Z by default)."""
        self._now = now or datetime(2026, 12, 23, tzinfo=UTC)

    def now(self) -> datetime:
        """Return the current fixed (aware UTC) time."""
        return self._now

    def advance(self, seconds: float) -> None:
        """Move the clock forward by `seconds`."""
        self._now = self._now + timedelta(seconds=seconds)

    def set(self, moment: datetime) -> None:
        """Jump to an explicit moment."""
        self._now = moment


class SeqIdGen:
    """Deterministic per-kind counter ids: `{kind}-{n}`."""

    def __init__(self) -> None:
        """Create a generator at counter zero."""
        self._counts: dict[str, int] = {}

    def new_id(self, kind: str) -> str:
        """Return the next id for `kind`."""
        self._counts[kind] = self._counts.get(kind, 0) + 1
        return f"{kind}-{self._counts[kind]}"
