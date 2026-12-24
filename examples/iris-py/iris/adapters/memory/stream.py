"""In-memory StreamSink backed by the journal's transactional outbox."""

from typing import override

from iris.adapters.memory.journal import InMemoryJournal
from iris.core.protocols import StreamSink
from iris.core.types import StreamPage


class InMemoryStreamSink(StreamSink):
    """Read-only client stream view: literally the journal's outbox rows."""

    def __init__(self, journal: InMemoryJournal) -> None:
        """Bind the sink to the journal whose outbox it exposes."""
        self._journal = journal

    @override
    def read(self, stream_id: str, offset: int) -> StreamPage:
        """Return every available event from `offset` (one catch-up page)."""
        return self._journal.read_stream(stream_id, offset, limit=1_000_000)
