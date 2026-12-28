"""A busy service is waited for: which failures, for how long, and where the wait ends."""

from __future__ import annotations

import itertools
import json
import traceback
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import TYPE_CHECKING, override

import httpx
import pytest

from iris.adapters.memory import FixedClock
from iris.adapters.openrouter import (
    ErrorStep,
    MockOpenRouter,
    OpenRouterClient,
    RawStep,
    StreamDropStep,
    TextStep,
)
from iris.core.errors import ModelCallError
from iris.core.loop import drive
from iris.core.types import (
    ChatMessage,
    ChatRequest,
    ResumeDelay,
    TurnDone,
    TurnParked,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, make_harness

if TYPE_CHECKING:
    from collections.abc import Iterator

    from iris.adapters.openrouter.mock_server import MockScriptItem

START = datetime(2026, 12, 23, tzinfo=UTC)
_REQUEST = ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")], stream=True)


class _Time:
    """A clock moved only by the client's sleeps."""

    def __init__(self) -> None:
        self.clock = FixedClock(START)
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.clock.advance(seconds)

    @property
    def waited(self) -> float:
        return (self.clock.now() - START).total_seconds()


def _client(transport: httpx.BaseTransport, time: _Time) -> OpenRouterClient:
    return OpenRouterClient(
        httpx.Client(transport=transport),
        api_key="k",
        sleep=time.sleep,
        now=time.clock.now,
    )


def _sse(*chunks: object, done: bool = False) -> RawStep:
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return RawStep(
        body=body + ("data: [DONE]\n\n" if done else ""),
        headers={"content-type": "text/event-stream"},
    )


_ROLE = {"id": "g", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}


def _complete(*script: MockScriptItem) -> tuple[str | None, MockOpenRouter, _Time]:
    server, time = MockOpenRouter(script), _Time()
    result = _client(server.transport(), time).complete(_REQUEST)
    return result.response.choices[0].message.content, server, time


def _fail(*script: MockScriptItem) -> tuple[ModelCallError, MockOpenRouter, _Time]:
    server, time = MockOpenRouter(script), _Time()
    with pytest.raises(ModelCallError) as raised:
        _client(server.transport(), time).complete(_REQUEST)
    return raised.value, server, time


def _unreachable(request: httpx.Request) -> httpx.Response:
    msg = "no route"
    raise httpx.ConnectError(msg, request=request)


@pytest.mark.parametrize(
    "busy",
    [
        ErrorStep(status_code=408),
        ErrorStep(status_code=409),
        ErrorStep(status_code=429),
        ErrorStep(status_code=529),
        _unreachable,
        _sse({"error": {"message": "full", "code": 429}}),
        _sse({"error": {"message": "full", "code": "503"}}),
        _sse({"error": {"message": "full", "code": "overloaded_error"}}),
        _sse(_ROLE, {"error": {"message": "full", "code": "rate_limit_exceeded"}}),
        RawStep(body={"error": {"message": "full", "code": "server_error"}}),
        RawStep(body={"error": {"message": "full", "code": 502}}),
    ],
)
def test_a_busy_service_is_asked_again_with_the_same_body(busy: MockScriptItem) -> None:
    text, server, time = _complete(*[busy] * 6, TextStep(text="at last"))

    assert text == "at last"
    assert len(server.requests) == 7
    assert len({request.content for request in server.requests}) == 1
    assert time.waited > 0
    assert max(time.sleeps) <= 0.5


@pytest.mark.parametrize(
    "refusal",
    [
        ErrorStep(status_code=400),
        ErrorStep(status_code=401),
        ErrorStep(status_code=402),
        ErrorStep(status_code=403),
        ErrorStep(status_code=404),
        ErrorStep(status_code=429, error_type="insufficient_quota"),
        ErrorStep(status_code=429, error_type="billing_error"),
        RawStep(status_code=429, body={"error": {"code": "insufficient_quota"}}),
        _sse({"error": {"message": "no", "code": 401}}),
        _sse({"error": {"message": "no", "code": 429, "type": "billing_error"}}),
        _sse({"error": {"message": "no", "code": "insufficient_quota"}}),
    ],
)
def test_what_waiting_cannot_mend_fails_at_once(refusal: MockScriptItem) -> None:
    error, server, time = _fail(refusal, TextStep(text="unused"))

    assert error.retryable is False
    assert len(server.requests) == 1
    assert time.sleeps == []


def test_an_error_of_unknown_kind_is_left_to_the_caller() -> None:
    error, server, _ = _fail(_sse({"error": "boom"}), TextStep(text="unused"))

    assert error.retryable is True
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "arrived",
    [
        {"content": "par"},
        {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "execute"}}]},
    ],
)
@pytest.mark.parametrize("error", [None, {"error": {"message": "full", "code": 429}}])
def test_a_reply_that_has_begun_to_arrive_is_never_asked_for_again(
    arrived: dict[str, object], error: object
) -> None:
    chunks: list[object] = [{"choices": [{"index": 0, "delta": arrived}]}]
    if error is not None:
        chunks.append(error)

    failure, server, _ = _fail(_sse(*chunks), TextStep(text="unused"))

    assert failure.retryable is True
    assert len(server.requests) == 1


def test_a_reply_cut_with_nothing_to_show_is_asked_for_three_times() -> None:
    error, server, _ = _fail(*[StreamDropStep(partial_text="")] * 4)

    assert error.retryable is False
    assert len(server.requests) == 3


def test_a_stream_with_no_chunk_at_all_is_not_counted_as_billed() -> None:
    text, server, _ = _complete(*[_sse()] * 5, TextStep(text="ok"))

    assert text == "ok"
    assert len(server.requests) == 6


def test_the_wait_gives_up_at_the_limit_for_good() -> None:
    error, server, time = _fail(*[ErrorStep(status_code=529)] * 40)

    assert error.retryable is False
    assert "529" in str(error)
    assert 270 < time.waited <= 300
    assert 20 <= len(server.requests) <= 40


@pytest.mark.parametrize(("dice", "expected"), [(0.0, [0.25, 0.5, 1.0]), (1.0, [0.5, 1.0, 2.0])])
def test_pauses_double_within_half_and_the_whole_of_the_step(
    dice: float, expected: list[float]
) -> None:
    server, time = MockOpenRouter([*[ErrorStep()] * 3, TextStep(text="ok")]), _Time()
    ends: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        ends.append(time.waited)
        return server.transport().handle_request(request)

    client = OpenRouterClient(
        httpx.Client(transport=httpx.MockTransport(answer)),
        api_key="k",
        sleep=time.sleep,
        now=time.clock.now,
        random=lambda: dice,
    )
    client.complete(_REQUEST)

    assert [b - a for a, b in itertools.pairwise(ends)] == expected


def test_no_pause_is_longer_than_fifteen_seconds_unless_asked() -> None:
    _, _, time = _complete(*[ErrorStep()] * 8, TextStep(text="ok"))

    steps = [0.5, 1, 2, 4, 8, 15, 15, 15]
    assert sum(steps) / 2 <= time.waited <= sum(steps)


@pytest.mark.parametrize(
    "headers",
    [
        {"Retry-After": "40"},
        {"retry-after-ms": "40000"},
        {"Retry-After": format_datetime(START + timedelta(seconds=40), usegmt=True)},
    ],
    ids=["seconds", "milliseconds", "date"],
)
def test_the_wait_the_service_asks_for_is_kept(headers: dict[str, str]) -> None:
    _, _, time = _complete(ErrorStep(status_code=429, headers=headers), TextStep(text="ok"))

    assert 40 <= time.waited <= 40.5


def test_cancel_is_asked_within_a_pause() -> None:
    server, time = MockOpenRouter([ErrorStep(headers={"Retry-After": "60"})]), _Time()

    with pytest.raises(ModelCallError, match="cancelled") as raised:
        _client(server.transport(), time).complete(_REQUEST, cancelled=lambda: time.waited >= 2)

    assert raised.value.retryable is False
    assert time.waited == 2


def test_a_busy_model_at_the_deadline_pauses_the_run_instead_of_failing_it() -> None:
    harness = make_harness()
    healthy = False

    def answer(request: httpx.Request) -> httpx.Response:
        step = TextStep(text="done") if healthy else busy
        return MockOpenRouter([step]).transport().handle_request(request)

    busy = ErrorStep(status_code=429, headers={"Retry-After": "60"})
    server = MockOpenRouter([answer] * 4)
    client = OpenRouterClient(
        httpx.Client(transport=server.transport()),
        api_key="k",
        sleep=harness.clock.advance,
        now=harness.clock.now,
    )
    deps = replace(harness.deps(), model=client)
    message = UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id="m1")

    def window() -> datetime:
        return harness.clock.now() + timedelta(seconds=10)

    deadline = window()
    parked = drive("s1", message, deps, deadline_at=deadline)

    assert isinstance(parked, TurnParked), parked
    assert parked.reason == "deadline"
    assert harness.clock.now() == deadline
    assert len(server.requests) == 1
    healthy = True
    outcome = drive("s1", ResumeDelay(wake_id=parked.wake_id), deps, deadline_at=window())
    assert isinstance(outcome, TurnDone), outcome


def _raising(
    kind: type[httpx.TransportError], message: str = "boom"
) -> tuple[list[httpx.Request], httpx.MockTransport]:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        raise kind(message, request=request)

    return seen, httpx.MockTransport(answer)


@pytest.mark.parametrize(
    "kind",
    [httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError, httpx.WriteError],
)
def test_a_request_that_was_sent_and_lost_is_tried_three_times(
    kind: type[httpx.TransportError],
) -> None:
    seen, transport = _raising(kind)

    with pytest.raises(ModelCallError) as raised:
        _client(transport, _Time()).complete(_REQUEST)

    assert len(seen) == 3
    assert raised.value.retryable is False


class _LostBody(httpx.SyncByteStream):
    @override
    def __iter__(self) -> Iterator[bytes]:
        msg = "boom"
        raise httpx.ReadError(msg)


def test_a_refusal_whose_body_is_lost_is_tried_three_times() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(529, stream=_LostBody())

    with pytest.raises(ModelCallError):
        _client(httpx.MockTransport(answer), _Time()).complete(_REQUEST)

    assert len(seen) == 3


@pytest.mark.parametrize("kind", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout])
def test_a_request_that_never_left_is_waited_for_up_to_the_limit(
    kind: type[httpx.TransportError],
) -> None:
    seen, transport = _raising(kind)

    with pytest.raises(ModelCallError):
        _client(transport, _Time()).complete(_REQUEST)

    assert len(seen) > 3


@pytest.mark.parametrize("kind", [httpx.UnsupportedProtocol, httpx.LocalProtocolError])
def test_a_fault_in_our_own_request_fails_at_once_and_quotes_no_header(
    kind: type[httpx.TransportError],
) -> None:
    seen, transport = _raising(kind, "Illegal header value b'Bearer sk-secret\\n'")
    time = _Time()

    with pytest.raises(ModelCallError) as raised:
        _client(transport, time).complete(_REQUEST)

    assert (len(seen), time.sleeps, raised.value.retryable) == (1, [], False)
    assert "sk-secret" not in "".join(traceback.format_exception(raised.value))


def test_a_key_no_header_can_carry_fails_as_a_model_error() -> None:
    server, time = MockOpenRouter([TextStep(text="unused")]), _Time()
    client = OpenRouterClient(
        httpx.Client(transport=server.transport()), api_key="sk-sécret", sleep=time.sleep
    )

    with pytest.raises(ModelCallError) as raised:
        client.complete(_REQUEST)

    assert raised.value.retryable is False
    assert "é" not in "".join(traceback.format_exception(raised.value))
