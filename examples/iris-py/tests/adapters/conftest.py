"""Shared guards for adapter tests: forbid real HTTP transports."""

from __future__ import annotations

import httpx
import pytest


def _deny_sync_request(_self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
    msg = f"real network call attempted in tests: {request.method} {request.url}"
    raise AssertionError(msg)


def _deny_async_request(_self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
    msg = f"real network call attempted in tests: {request.method} {request.url}"
    raise AssertionError(msg)


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that reaches a real httpx transport."""
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _deny_sync_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _deny_async_request)
