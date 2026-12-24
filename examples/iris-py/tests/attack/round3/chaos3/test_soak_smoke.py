"""Short seeded soak of the round-3 runner (throwaway schema on the local Postgres).

All worker kills are off so the run cannot hit the crash windows of the xfailed
recovery defects in test_recovery_bugs.py; scheduler failures, duplicate and early
wakes, short deadlines and compaction stay on.
"""

from __future__ import annotations

import os

import psycopg
import pytest

from tests.attack.round3.chaos3.scripts.soak import Config, Soak

pytestmark = pytest.mark.pg

DSN = os.environ.get("IRIS_PG_DSN", "postgresql://iris:iris@localhost:55432/iris")


def test_short_soak_keeps_every_session_live() -> None:
    try:
        psycopg.connect(DSN, connect_timeout=2).close()
    except psycopg.OperationalError:
        pytest.skip("Postgres is not reachable")
    config = Config(
        dsn=DSN,
        seed=11,
        workers=2,
        sessions=4,
        seconds=8.0,
        messages_per_session=2,
        kill_interval_s=1e9,
        deadline_ms=(300, 2500),
        model_latency_s=0.05,
        sched_kill=0.0,
        park_kill=0.0,
        commit_kill=0.0,
        sweep_s=60.0,
    )

    report = Soak(config).run()

    assert report["violations"] == []
    assert report["stranded"] == []
    assert report["probe_stuck"] == []
