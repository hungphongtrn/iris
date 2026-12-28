"""Streaming and cancellation against a real local HTTP server that answers slowly."""

from __future__ import annotations

import contextlib
import json
import select
import threading
import time
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, override

import httpx
import pytest

from iris.adapters.openrouter import OpenRouterClient
from iris.core.errors import ModelCallError
from iris.core.types import ChatMessage, ChatRequest

if TYPE_CHECKING:
    import socket
    from collections.abc import Callable, Iterator

_SILENCE_S = 5.0


class SlowServer:
    """Serves one scripted SSE reply and records when the client went away."""

    def __init__(self) -> None:
        self.pieces = ["one ", "two ", "three"]
        self.gap_s = 0.3
        self.silent_after: int | None = None
        """Send this many pieces and then nothing (-1: not even the headers)."""
        self.status = 200
        self.retry_after = "30"
        self.script: Callable[[BaseHTTPRequestHandler], None] | None = None
        """Writes the whole reply itself, instead of the scripted SSE one."""
        self.requests = 0
        self.stream_options_seen = False
        self.gone = threading.Event()
        self.finished = threading.Event()
        self.url = ""

    def silence(self, connection: socket.socket) -> None:
        """Stay quiet until the client hangs up."""
        readable, _, _ = select.select([connection], [], [], _SILENCE_S)
        if readable:
            self.gone.set()


def _handler(server: SlowServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        @override
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests += 1
            server.stream_options_seen = "stream_options" in body
            self.close_connection = True
            if server.script is not None:
                with contextlib.suppress(OSError):  # the client hung up
                    server.script(self)
                return
            if server.silent_after == -1:
                server.silence(self.connection)
                return
            self.send_response(server.status)
            if server.status != 200:
                self.send_header("Retry-After", server.retry_after)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for index, piece in enumerate(server.pieces):
                if index == server.silent_after:
                    server.silence(self.connection)
                    return
                if index:
                    time.sleep(server.gap_s)
                self._event({"choices": [{"index": 0, "delta": {"content": piece}}]})
            server.finished.set()
            self._event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self._event({"choices": [], "usage": {"prompt_tokens": 1, "cost": 0.5}})
            self.wfile.write(b"data: [DONE]\n\n")

        def _event(self, chunk: object) -> None:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()

    return Handler


@pytest.fixture(autouse=True)
def _forbid_real_network() -> None:
    """Replace the adapters' guard: these tests talk to their own server on 127.0.0.1."""


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[SlowServer]:
    monkeypatch.setenv("IRIS_ALLOW_NETWORK", "1")
    slow = SlowServer()
    http_server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(slow))
    thread = threading.Thread(target=http_server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    slow.url = f"http://127.0.0.1:{http_server.server_port}"
    yield slow
    http_server.shutdown()
    http_server.server_close()


@pytest.fixture
def http() -> Iterator[httpx.Client]:
    with httpx.Client(trust_env=False) as client:
        yield client


def _client(
    server: SlowServer,
    http: httpx.Client,
    *,
    commit_interval_s: float = 0.2,
    busy_limit_s: float = 300.0,
) -> OpenRouterClient:
    return OpenRouterClient(
        http,
        api_key="k",
        base_url=server.url,
        commit_interval_s=commit_interval_s,
        busy_limit_s=busy_limit_s,
    )


_REQUEST = ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")], stream=True)


def _after(delay_s: float) -> Callable[[], bool]:
    at = time.monotonic() + delay_s
    return lambda: time.monotonic() >= at


def _reader_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "iris-model-read"]


def test_pieces_arrive_before_the_reply_is_complete(server: SlowServer, http: httpx.Client) -> None:
    seen: list[tuple[str, bool]] = []
    result = _client(server, http).complete(
        _REQUEST, on_text=lambda text: seen.append((text, server.finished.is_set()))
    )

    assert seen[0] == ("one ", False)
    assert "".join(text for text, _ in seen) == "one two three"
    assert result.response.choices[0].message.content == "one two three"
    assert result.cost_usd == 0.5
    assert "stream_chunks" not in result.raw_response
    assert not server.stream_options_seen
    assert _reader_threads() == []


def test_later_pieces_are_joined_until_the_interval_passes(
    server: SlowServer, http: httpx.Client
) -> None:
    server.gap_s = 0.01
    seen: list[str] = []
    _client(server, http, commit_interval_s=60).complete(_REQUEST, on_text=seen.append)

    assert seen == ["one ", "two three"]


def test_held_text_is_handed_over_while_the_upstream_is_silent(
    server: SlowServer, http: httpx.Client
) -> None:
    server.gap_s = 0.01
    server.silent_after = 2
    seen: list[str] = []
    with pytest.raises(ModelCallError, match="cancelled"):
        _client(server, http).complete(
            _REQUEST, on_text=seen.append, cancelled=lambda: "".join(seen) == "one two "
        )

    assert seen == ["one ", "two "]


@pytest.mark.parametrize("silent_after", [-1, 1], ids=["before-headers", "mid-stream"])
def test_cancel_during_silence_closes_the_upstream_call(
    server: SlowServer, http: httpx.Client, silent_after: int
) -> None:
    server.silent_after = silent_after
    started = time.monotonic()
    with pytest.raises(ModelCallError, match="cancelled"):
        _client(server, http).complete(_REQUEST, cancelled=_after(0.2))

    assert time.monotonic() - started < 1.5
    assert server.gone.wait(1)
    assert server.requests == 1
    assert _reader_threads() == []


def test_cancel_during_retry_backoff(server: SlowServer, http: httpx.Client) -> None:
    server.status = 429
    started = time.monotonic()
    with pytest.raises(ModelCallError, match="cancelled"):
        _client(server, http).complete(_REQUEST, cancelled=_after(0.2))

    assert time.monotonic() - started < 1.5
    assert server.requests == 1


@pytest.mark.parametrize("hook", ["on_text", "cancelled"])
def test_a_hook_error_closes_the_call_and_passes_through(
    server: SlowServer, http: httpx.Client, hook: str
) -> None:
    server.silent_after = 1
    error = RuntimeError("journal is gone")

    def fail(*_args: object) -> bool:
        raise error

    options: dict[str, Any] = {hook: fail}
    with pytest.raises(RuntimeError) as raised:
        _client(server, http).complete(_REQUEST, **options)

    assert raised.value is error
    assert server.gone.wait(1)
    assert server.requests == 1
    assert _reader_threads() == []


def _start(handler: BaseHTTPRequestHandler, status: int, content_type: str) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.end_headers()


def _trickle(handler: BaseHTTPRequestHandler, data: bytes) -> None:
    for _ in range(int(_SILENCE_S / 0.05)):
        handler.wfile.write(data)
        handler.wfile.flush()
        time.sleep(0.05)


def _silent_mid_stream(handler: BaseHTTPRequestHandler) -> None:
    _start(handler, 200, "text/event-stream")
    handler.wfile.write(b'data: {"choices": [{"index": 0, "delta": {"content": "one"}}]}\n\n')
    handler.wfile.flush()
    time.sleep(_SILENCE_S)


def _no_newline(handler: BaseHTTPRequestHandler) -> None:
    _start(handler, 200, "text/event-stream")
    _trickle(handler, b"d")


def _trickling_500(handler: BaseHTTPRequestHandler) -> None:
    _start(handler, 500, "application/json")
    _trickle(handler, b" ")


@pytest.mark.parametrize("script", [_silent_mid_stream, _no_newline, _trickling_500])
@pytest.mark.parametrize("hooks", [{}, {"cancelled": lambda: False}], ids=["plain", "with-hooks"])
def test_the_deadline_ends_a_reply_that_stalls_or_trickles(
    server: SlowServer,
    http: httpx.Client,
    script: Callable[[BaseHTTPRequestHandler], None],
    hooks: dict[str, Any],
) -> None:
    server.script = script
    started = time.monotonic()
    with pytest.raises(ModelCallError, match="deadline"):
        _client(server, http).complete(
            _REQUEST, deadline_at=datetime.now(UTC) + timedelta(seconds=0.8), **hooks
        )

    assert time.monotonic() - started < 1.3
    assert server.requests == 1
    assert _reader_threads() == []


def test_a_json_reply_to_a_streaming_request_is_read_whole(
    server: SlowServer, http: httpx.Client
) -> None:
    def reply(handler: BaseHTTPRequestHandler) -> None:
        message = {"role": "assistant", "content": "all at once"}
        _start(handler, 200, "application/json; charset=utf-8")
        handler.wfile.write(
            json.dumps({"choices": [{"index": 0, "message": message}]}, indent=1).encode()
        )

    server.script = reply
    seen: list[str] = []
    result = _client(server, http).complete(_REQUEST, on_text=seen.append)

    assert result.response.choices[0].message.content == "all at once"
    assert seen == []
    assert server.requests == 1


@pytest.mark.parametrize("mode", ["stream", "no-stream"])
@pytest.mark.parametrize(
    "case",
    [
        ({"error": {"message": "boom", "code": 502}}, "boom", True),
        ({"error": {"message": "bad", "code": 400}, "choices": []}, "bad", False),
        ({"error": "boom"}, "OpenRouter stream error", True),
    ],
    ids=["retryable", "non-retryable", "non-object"],
)
def test_an_error_in_a_200_json_reply_is_raised(
    server: SlowServer,
    http: httpx.Client,
    mode: str,
    case: tuple[dict[str, Any], str, bool],
) -> None:
    payload, match, retryable = case
    stream = mode == "stream"

    def reply(handler: BaseHTTPRequestHandler) -> None:
        _start(handler, 200, "application/json")
        handler.wfile.write(json.dumps(payload).encode())

    server.script = reply
    with pytest.raises(ModelCallError, match=match) as raised:
        _client(server, http, busy_limit_s=0).complete(
            _REQUEST.model_copy(update={"stream": stream})
        )

    assert raised.value.retryable is retryable
    assert raised.value.raw_request is not None
    assert raised.value.raw_request["stream"] is stream
    assert raised.value.raw_response == payload
    assert server.requests == 1
