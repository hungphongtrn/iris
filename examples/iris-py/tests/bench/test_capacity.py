"""Capacity model tests: assumption parsing, monotonic tiers and measured inputs."""

import json
import math
from pathlib import Path

from bench.capacity import (
    Assumptions,
    Measured,
    compute_tier,
    load_assumptions,
    load_measured,
    render,
    result_paths,
)

ROOT = Path(__file__).resolve().parents[2]
ASSUMPTIONS = ROOT / "bench" / "assumptions.json"


def _measured() -> Measured:
    return Measured(
        cpu_ms=10.0,
        sandbox_ms=5.0,
        db_txn_ms=8.0,
        db_queries=6.0,
        writes_per_turn=20.0,
        wal_bytes_per_turn=10_000.0,
        bytes_per_turn=5_000.0,
        rss_mb=100.0,
        local_turns_per_s=100.0,
        local_peak_connections=8,
        local_latency_p50_ms=20.0,
    )


def _assumptions() -> Assumptions:
    return load_assumptions(ASSUMPTIONS)


def test_assumptions_load() -> None:
    assumptions = _assumptions()
    assert assumptions.tiers == [10, 100, 1000, 10000, 100000]
    assert assumptions.instances
    assert assumptions.llm_latency_p50_ms > 0


def test_tier_math() -> None:
    assumptions = _assumptions()
    measured = _measured()
    small = compute_tier(10, measured, assumptions)
    large = compute_tier(10_000, measured, assumptions)
    assert large.peak_turns_s > small.peak_turns_s
    assert large.storage_gb_month > small.storage_gb_month
    assert large.iops > small.iops
    expected_peak = 10 * assumptions.turns_per_session_day / 86_400 * assumptions.peak_to_average
    assert math.isclose(small.peak_turns_s, expected_peak)
    assert small.lambda_memory_mb % assumptions.memory_step_mb == 0
    assert small.lambda_memory_mb >= assumptions.memory_min_mb
    assert large.peak_concurrency >= math.ceil(large.peak_turns_s * large.turn_duration_s)
    assert large.total_cost > small.total_cost
    assert large.llm_cost > small.llm_cost


def test_result_paths_expand_directory(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.txt").write_text("{}")
    paths = result_paths([str(tmp_path)])
    assert [path.name for path in paths] == ["a.json"]


def test_load_measured_reads_result(tmp_path: Path) -> None:
    document = {
        "meta": {"drives": 10, "scenario": "chat"},
        "thread_cpu_ms": {"p95": 12.0},
        "sandbox_ms": {"p95": 3.0},
        "db": {
            "txn_ms": {"p95": 7.0},
            "queries": {"mean": 4.0},
            "delta": {"tup_inserted": 100, "wal_bytes": 50_000},
            "rows_per_drive": 11.0,
            "bytes_per_completed_turn": 2_000.0,
            "peak_connections": 5,
        },
        "throughput": {"turns_per_s": 42.0},
        "rss_peak_mb": 80.0,
        "latency_ms": {"p50": 9.0},
    }
    path = tmp_path / "r.json"
    path.write_text(json.dumps(document))
    measured = load_measured([path])
    assert measured.cpu_ms == 12.0
    assert measured.writes_per_turn == 10.0
    assert measured.wal_bytes_per_turn == 5_000.0
    assert measured.bytes_per_turn == 2_000.0
    assert measured.local_turns_per_s == 42.0


def test_render_contains_every_tier() -> None:
    assumptions = _assumptions()
    measured = _measured()
    tiers = [compute_tier(tier, measured, assumptions) for tier in assumptions.tiers]
    document = render(measured, assumptions, tiers, [], len(tiers))
    for tier in assumptions.tiers:
        assert f"{tier:,}" in document
    assert "RDS Proxy" in document
    assert "Caveats" in document
