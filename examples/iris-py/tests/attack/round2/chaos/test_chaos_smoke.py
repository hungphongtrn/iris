"""Seeded chaos smoke test: worker kills, duplicate delivery, short deadlines.

Runs a short, deterministic-ish ChaosRunner soak against a throwaway Postgres
schema (no docker faults) and requires the harness-level properties to hold.
Known findings that the chaos soak reproduces are asserted by their own strict
xfail tests; the allowlist below only tolerates those documented patterns so a
NEW invariant violation still fails this smoke test.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from urllib.parse import quote

import pytest

from tests.attack.round2.chaos.scripts.chaos import ChaosConfig, ChaosRunner

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.pg

PG_DSN = os.environ.get("IRIS_PG_DSN", "postgresql://iris:iris@localhost:55432/iris")

KNOWN_INVARIANT_PATTERNS = (
    # SPEC 5.6 mandates retrying a tool after Pending(wake_at); bench/invariants
    # counts that retry as a second unsafe dispatch (documented in the report).
    "unsafe step",
    # R2-CHAOS-01: a redelivered user message abandons an approval park
    # (tests/attack/round2/chaos/test_duplicate_message_park.py).
    "ended by user.message",
)


def test_seeded_chaos_smoke(pg_schema: str, tmp_path: Path) -> None:
    """A short seeded soak survives kills/duplicates with only known violations."""
    scoped = f"{PG_DSN}?options={quote(f'-c search_path={pg_schema}')}"
    config = ChaosConfig(
        dsn=scoped,
        seed=11,
        workers=2,
        sessions=3,
        seconds=8.0,
        duplicate_rate=0.5,
        kill_interval_s=2.5,
        deadline_ms_min=800,
        deadline_ms_max=2500,
        final_recovery_s=12.0,
        chat_turns=1,
        artifact_dir=str(tmp_path / "artifacts"),
    )
    report = ChaosRunner(config).run()
    assert report.drives >= 10
    assert report.status_500 == 0
    assert report.other_statuses == {}
    assert report.sap_violations == []
    assert report.bricked_sessions == []
    unknown = [
        violation
        for violation in report.invariant_violations
        if not any(pattern in violation for pattern in KNOWN_INVARIANT_PATTERNS)
    ]
    assert unknown == []
