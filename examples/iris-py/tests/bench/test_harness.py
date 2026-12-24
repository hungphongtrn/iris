"""Smoke tests for the bench harness (memory backend, fake sandbox, tiny N)."""

import json
from pathlib import Path
from typing import cast

from bench.harness import main


def _run(tmp_path: Path, *args: str) -> dict[str, object]:
    out = tmp_path / "result.json"
    code = main(
        [
            "--backend",
            "memory",
            "--sandbox",
            "fake",
            "--out",
            str(out),
            *args,
        ]
    )
    assert code == 0
    return cast("dict[str, object]", json.loads(out.read_text()))


def test_chat_smoke(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        "--scenario",
        "chat",
        "--sessions",
        "2",
        "--turns",
        "2",
        "--concurrency",
        "2",
    )
    assert result["invariants"] == {"ok": True, "violations": []}
    assert result["outcomes"] == {"turn.done": 4}
    assert cast("dict[str, object]", result["meta"])["drives"] == 4


def test_tool_smoke(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        "--scenario",
        "tool",
        "--sessions",
        "2",
        "--turns",
        "1",
        "--concurrency",
        "2",
    )
    assert result["invariants"] == {"ok": True, "violations": []}
    assert result["outcomes"] == {"turn.done": 2}


def test_approval_smoke(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        "--scenario",
        "approval",
        "--sessions",
        "1",
        "--turns",
        "1",
        "--concurrency",
        "1",
    )
    assert result["invariants"] == {"ok": True, "violations": []}
    assert result["outcomes"] == {"turn.done": 1, "turn.parked": 1}
    assert cast("dict[str, object]", result["meta"])["drives"] == 2


def test_hot_session_contention(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        "--scenario",
        "hot_session",
        "--sessions",
        "4",
        "--turns",
        "2",
        "--concurrency",
        "4",
        "--llm-latency-ms",
        "10,10",
    )
    assert result["invariants"] == {"ok": True, "violations": []}
    busy = cast("dict[str, object]", result["session_busy"])
    assert cast("int", busy["count"]) >= 1
