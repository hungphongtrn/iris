"""One HTTP exchange read on a worker thread, so the caller is free while it waits.

httpx reads block. The worker feeds a queue; the calling thread takes from it at its own
pace and is the only thread that ever runs a caller's hook. Leaving the `with` block
stops the worker, shutting its socket down when nothing else would wake it.
"""

import contextlib
import queue
import socket
import threading
from types import TracebackType
from typing import Any, Self

import httpx

_GRACE_S = 0.1
_JOIN_S = 1.0
_HTTP_CLIENT_ERROR = 400
_OPENED = (".connect_tcp.complete", ".connect_unix_socket.complete", ".start_tls.complete")


class Exchange:
    """A POST in flight.

    `take()` yields, in order: `("head", (status, retry_after, whole))`, then `("line", str)`
    per line of a successful streamed reply or one `("body", bytes)`, then `("end", None)`.
    `whole` marks a successful reply that says it is one JSON document, streamed or not.
    `("error", exception)` ends the exchange instead, wherever it failed.
    """

    def __init__(  # noqa: PLR0913  # the parts of one request
        self,
        http: httpx.Client,
        url: str,
        *,
        content: bytes,
        headers: dict[str, str],
        timeout: httpx.Timeout,
        lines: bool,
    ) -> None:
        """Describe the request; `lines` asks for a successful reply line by line."""
        self._http = http
        self._url = url
        self._content = content
        self._headers = headers
        self._timeout = timeout
        self._lines = lines
        self._items: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._socket: socket.socket | None = None
        self._thread = threading.Thread(target=self._run, name="iris-model-read", daemon=True)

    def __enter__(self) -> Self:
        """Send the request."""
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop the worker and wait for it, for a bounded time."""
        self._stop.set()
        self._thread.join(_GRACE_S)
        if self._thread.is_alive():
            self._shut_down()
            self._thread.join(_JOIN_S)

    def take(self, wait_s: float) -> tuple[str, Any] | None:
        """The next item, or None when nothing arrived within `wait_s`."""
        try:
            return self._items.get(timeout=wait_s)
        except queue.Empty:
            return None

    def _run(self) -> None:
        try:
            with self._http.stream(
                "POST",
                self._url,
                content=self._content,
                headers=self._headers,
                timeout=self._timeout,
                extensions={"trace": self._trace},
            ) as response:
                self._watch(response.extensions.get("network_stream"))
                status = response.status_code
                kind = response.headers.get("content-type", "").partition(";")[0]
                ok = status < _HTTP_CLIENT_ERROR
                whole = ok and kind.strip().lower() == "application/json"
                retry_after = response.headers.get("retry-after")
                self._items.put(("head", (status, retry_after, whole)))
                if self._lines and ok and not whole:
                    for line in response.iter_lines():
                        self._items.put(("line", line))
                        if self._stop.is_set() or line.rstrip() == "data: [DONE]":
                            break
                else:
                    self._items.put(("body", response.read()))
            self._items.put(("end", None))
        except BaseException as exc:  # noqa: BLE001  # re-raised on the calling thread
            self._items.put(("error", exc))

    def _trace(self, name: str, info: dict[str, Any]) -> None:
        """Learn the socket of a new connection, before any reply has arrived on it."""
        if name.endswith(_OPENED):
            self._watch(info.get("return_value"))

    def _watch(self, stream: Any) -> None:  # noqa: ANN401  # httpcore's NetworkStream, if any
        found = None if stream is None else stream.get_extra_info("socket")
        if found is not None:
            self._socket = found
            if self._stop.is_set():
                self._shut_down()

    def _shut_down(self) -> None:
        """Wake a blocked read and tell the server we are gone."""
        if self._socket is None:
            return
        # The plain-socket method: `SSLSocket.shutdown` would drop its TLS state under the
        # reader's feet. OSError: already closed.
        with contextlib.suppress(OSError):
            socket.socket.shutdown(self._socket, socket.SHUT_RDWR)
