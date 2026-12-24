"""Capacity model: measured per-turn cost -> per-tier AWS sizing and cost.

Reads one or more harness result JSON files plus assumptions (prices, LLM latency,
workload shape) and renders a capacity report (summarized in PERFORMANCE.md).
All prices are approximate us-east-1 list prices and all unmeasured quantities are
explicit assumptions; see the generated document's caveats section.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

SECONDS_PER_DAY = 86_400.0
"""Seconds in a day."""

DAYS_PER_MONTH = 30.0
"""Billing days assumed per month."""

HOURS_PER_MONTH = 730.0
"""Billing hours assumed per month."""

SECONDS_PER_MINUTE = 60.0
"""Seconds in a minute."""

MS_PER_SECOND = 1000.0
"""Milliseconds per second."""

BYTES_PER_GB = 1_000_000_000.0
"""Decimal GB used for storage pricing."""

BYTES_PER_MB = 1_000_000.0
"""Decimal MB used for throughput pricing."""

MB_PER_GB = 1024.0
"""MiB per GiB for Lambda memory."""

MIN_TIMEOUT_S = 30
"""Floor for the Lambda timeout recommendation."""

TIMEOUT_DURATION_FACTOR = 3
"""Timeout headroom over the mean turn duration."""

PROVIDER_TPM_ASSUMED = 1_000_000.0
"""Assumed LLM provider tokens-per-minute quota (for the bottleneck ranking)."""

ROUND1_NOTES = """\
- **Storage is now O(turns), not O(turns^2).** `llm.request` stores only the message delta plus a
  chained digest, so the per-turn stored bytes are ~constant. Measured 100-turn request bytes fell
  from 1,481,450 to 70,708; round-1 runs store ~2.9-4.1 KB per turn. The storage column below is
  therefore a linear model, and WAL follows it.
- **Connections are pool-capped per container.** The process-local pool is capped at 16
  connections (PgJournal and PgStreamSink share it), and the measured peak at 128-way
  concurrency was 16, not 128. RDS Proxy is still required once concurrent invocations pass the
  proxy threshold because Lambda serves one drive per container.
- **Fewer SQL round trips.** One-statement lease upsert and a merged append lowered wire
  statements to ~11 per chat drive (was 22), ~14 per approval drive, and ~21-29 per tool drive
  (was 64) including the merged inserts.
- **Compaction is wired by default**, so the capacity vector excludes the two deliberately
  compaction-disabled long-history runs (10k/50k units). They remain in PERFORMANCE.md as the
  pathology of running with compaction off; with an anchor, rehydration is ~1.2 ms at every size.
- **Stream pollers were measured separately** (1k outbox reads): connection opens stay at the pool
  cap but throughput is flat past ~8 pollers because the path is GIL-bound.
- **RDS sizing no longer uses the uncompacted pathology.** Round 0 sized the 100k tier at 43 DB
  vCPU (269% of a 16-vCPU instance) from the 928 ms DB transaction p95 of a compaction-disabled
  run. With compaction on and the round-1 fixes, the worst DB transaction p95 across the ladder
  is 100 ms, and the 100k tier needs 5 DB vCPU.
- **RDS Proxy moves to the 100k tier.** The 10k tier's peak concurrency is 46 invocations, below
  the 100-connection proxy threshold; at 100k it is 452 and RDS Proxy is still required.
- **Peak RSS input excludes the long-history seeding high-water.** Those single-drive runs seed
  their history in-process, so their RSS is dominated by seeding, not by the driven turn; their
  latency/memory numbers are in PERFORMANCE.md instead.
"""


ROUND2_NOTES = """\
- **Inputs are the round-2 ladder** (`bench/results/round2/`, code c191844). Back-to-back repeats
  against the round-1 code show no regression above 10% (see PERFORMANCE.md).
- **Tiers are now up to 1M sessions**, with r6g.8xlarge/16xlarge added. RDS `max_connections` is
  capped at the RDS default formula limit of 5,000, and the gp3 ceiling is RDS's 64,000 IOPS
  (volumes of 400 GB and up).
- **LLM token-rate bug fixed in the model.** Earlier versions divided tokens per *second* by a
  per-*minute* quota, understating provider load 60x. The provider quota is now the first limit
  from the 10k tier up.
"""

ROUND3_NOTES = """\
- **Inputs are the round-3 ladder** (`bench/results/round3/`, code 97169c3). Back-to-back repeats
  against the round-2 code show no regression above 10% (see PERFORMANCE.md).
- **Stored bytes fell** with the simple `llm.request` record: chat ~2.8 KB/turn (was 3.4), tool
  8.2 KB (was 9.2), approval 12.4 KB (was 13.7).
- **Disk overhead is now measured**: heap, TOAST and indexes are 1.8-2.3x the payload bytes (was
  an assumed 1.6x), so `storage_overhead_factor` is 2.3. About a third is `idempotency_keys`,
  which only shrinks if the prune job runs.
"""

LARGE_TIER_SESSIONS = 1_000_000
"""Extra tier sized from round 2 on."""

PROVISIONED_USD_PER_GB_SECOND = 0.0000041667
"""Approximate provisioned-concurrency price (us-east-1 x86)."""

RECOMMENDED_TIMEOUT_S = 60
"""Lambda timeout recommended over the model floor: multi-call turns at LLM p95 pass 30 s."""


@dataclass(frozen=True, slots=True)
class Instance:
    """One candidate RDS instance class."""

    name: str
    vcpu: int
    ram_gb: float
    hourly_usd: float
    max_connections: int


@dataclass(frozen=True, slots=True)
class Assumptions:
    """Prices and workload assumptions loaded from assumptions.json."""

    tiers: list[int]
    turns_per_session_day: float
    peak_to_average: float
    llm_calls_per_turn: float
    llm_latency_p50_ms: float
    llm_latency_p95_ms: float
    prompt_tokens: float
    completion_tokens: float
    approval_ratio: float
    wake_ratio: float
    input_usd_per_million: float
    output_usd_per_million: float
    lambda_gb_second: float
    lambda_request: float
    cpu_vcpu_per_1769_mb: float
    cold_start_ms: float
    function_lifetime_s: float
    target_cpu_utilization: float
    memory_headroom: float
    memory_step_mb: int
    memory_min_mb: int
    account_concurrency: int
    quota_headroom: float
    instances: list[Instance]
    pool_max_connections: int
    db_cpu_fraction: float
    db_target_utilization: float
    proxy_usd_per_vcpu_hour: float
    proxy_threshold: int
    connections_per_db_vcpu: int
    gp3_usd_per_gb_month: float
    gp3_included_iops: float
    gp3_included_mbps: float
    gp3_usd_per_iops_month: float
    gp3_usd_per_mbps_month: float
    gp3_max_iops: float
    iops_per_insert: float
    storage_overhead: float
    read_replica_threshold: int
    scheduler_usd_per_million: float
    retention_months: float


@dataclass(frozen=True, slots=True)
class Measured:
    """Worst observed per-turn costs across the input result files."""

    cpu_ms: float
    sandbox_ms: float
    db_txn_ms: float
    db_queries: float
    writes_per_turn: float
    wal_bytes_per_turn: float
    bytes_per_turn: float
    rss_mb: float
    local_turns_per_s: float
    local_peak_connections: int
    local_latency_p50_ms: float


@dataclass(frozen=True, slots=True)
class PollerLevel:
    """One measured stream-poller concurrency level."""

    concurrency: int
    throughput_per_s: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    opens: int


@dataclass(frozen=True, slots=True)
class Tier:
    """Sizing and cost for one active-session tier."""

    sessions: int
    peak_turns_s: float
    turn_duration_s: float
    lambda_memory_mb: int
    lambda_timeout_s: int
    peak_concurrency: int
    cold_start_share: float
    quota_needed: int
    wakes_per_month: float
    instance: str
    db_vcpu: int
    rds_proxy: bool
    max_connections: int
    pool_connections: int
    storage_gb_month: float
    iops: float
    provisioned_iops: int
    write_mbps: float
    read_replicas: int
    bottleneck: str
    bottleneck_ratio: float
    lambda_cost: float
    db_cost: float
    proxy_cost: float
    storage_cost: float
    iops_cost: float
    scheduler_cost: float
    total_cost: float
    llm_cost: float


def _lookup(document: object, *keys: str) -> object:
    """Walk nested JSON mappings by key, returning None when a key is absent."""
    value: object = document
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _number(document: object, *keys: str, default: float = 0.0) -> float:
    """Read a numeric JSON field with a default."""
    value = _lookup(document, *keys)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _mapping(document: object, *keys: str) -> dict[str, object]:
    """Read a JSON object field (empty mapping when absent)."""
    value = _lookup(document, *keys)
    return cast("dict[str, object]", value) if isinstance(value, dict) else {}


def _load_json(path: Path) -> object:
    """Parse a JSON file into an untyped document."""
    return json.loads(path.read_text(encoding="utf-8"))


def _instances(raw: dict[str, object]) -> list[Instance]:
    """Parse the instance price table."""
    items = raw.get("instances")
    if not isinstance(items, list):
        return []
    instances: list[Instance] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        instances.append(
            Instance(
                name=str(item.get("name", "unknown")),
                vcpu=max(1, int(_number(item, "vcpu", default=1))),
                ram_gb=_number(item, "ram_gb"),
                hourly_usd=_number(item, "hourly_usd"),
                max_connections=max(1, int(_number(item, "max_connections", default=100))),
            )
        )
    return sorted(instances, key=lambda instance: instance.hourly_usd)


def load_assumptions(path: Path) -> Assumptions:
    """Load prices and workload assumptions.

    Args:
        path: assumptions.json path.

    Returns:
        Parsed assumptions.
    """
    document = _load_json(path)
    workload = _mapping(document, "workload")
    pricing = _mapping(document, "llm_pricing")
    lambda_raw = _mapping(document, "lambda")
    postgres = _mapping(document, "postgres")
    scheduler = _mapping(document, "scheduler")
    tiers_raw = _lookup(document, "tiers")
    tiers = (
        [int(item) for item in cast("list[object]", tiers_raw) if isinstance(item, int)]
        if isinstance(tiers_raw, list)
        else [10, 100, 1000, 10_000, 100_000]
    )
    return Assumptions(
        tiers=tiers,
        turns_per_session_day=_number(workload, "turns_per_session_per_day", default=20),
        peak_to_average=_number(workload, "peak_to_average_ratio", default=4),
        llm_calls_per_turn=_number(workload, "llm_calls_per_turn", default=1.5),
        llm_latency_p50_ms=_number(workload, "llm_latency_p50_ms", default=3000),
        llm_latency_p95_ms=_number(workload, "llm_latency_p95_ms", default=12000),
        prompt_tokens=_number(workload, "prompt_tokens_per_call", default=2000),
        completion_tokens=_number(workload, "completion_tokens_per_call", default=300),
        approval_ratio=_number(workload, "approval_ratio", default=0.05),
        wake_ratio=_number(workload, "wake_ratio", default=0.02),
        input_usd_per_million=_number(pricing, "input_usd_per_million", default=3),
        output_usd_per_million=_number(pricing, "output_usd_per_million", default=15),
        lambda_gb_second=_number(lambda_raw, "usd_per_gb_second", default=0.0000166667),
        lambda_request=_number(lambda_raw, "usd_per_million_requests", default=0.2),
        cpu_vcpu_per_1769_mb=_number(lambda_raw, "cpu_vcpu_per_1769_mb", default=1),
        cold_start_ms=_number(lambda_raw, "cold_start_ms", default=1200),
        function_lifetime_s=_number(lambda_raw, "function_lifetime_s", default=300),
        target_cpu_utilization=_number(lambda_raw, "target_cpu_utilization", default=0.6),
        memory_headroom=_number(lambda_raw, "memory_headroom", default=1.5),
        memory_step_mb=int(_number(lambda_raw, "memory_step_mb", default=128)),
        memory_min_mb=int(_number(lambda_raw, "memory_min_mb", default=512)),
        account_concurrency=int(_number(lambda_raw, "default_account_concurrency", default=1000)),
        quota_headroom=_number(lambda_raw, "quota_headroom", default=1.5),
        instances=_instances(postgres),
        pool_max_connections=int(_number(postgres, "pool_max_connections", default=16)),
        db_cpu_fraction=_number(postgres, "db_cpu_fraction_of_txn", default=0.3),
        db_target_utilization=_number(postgres, "target_utilization", default=0.6),
        proxy_usd_per_vcpu_hour=_number(postgres, "proxy_usd_per_vcpu_hour", default=0.015),
        proxy_threshold=int(_number(postgres, "proxy_connection_threshold", default=100)),
        connections_per_db_vcpu=int(_number(postgres, "connections_per_db_vcpu", default=25)),
        gp3_usd_per_gb_month=_number(postgres, "gp3_usd_per_gb_month", default=0.08),
        gp3_included_iops=_number(postgres, "gp3_included_iops", default=3000),
        gp3_included_mbps=_number(postgres, "gp3_included_throughput_mbps", default=125),
        gp3_usd_per_iops_month=_number(postgres, "gp3_usd_per_iops_month", default=0.005),
        gp3_usd_per_mbps_month=_number(postgres, "gp3_usd_per_mbps_month", default=0.04),
        gp3_max_iops=_number(postgres, "gp3_max_iops", default=16000),
        iops_per_insert=_number(postgres, "iops_per_insert", default=2),
        storage_overhead=_number(postgres, "storage_overhead_factor", default=1.6),
        read_replica_threshold=int(
            _number(postgres, "read_replica_threshold_sessions", default=10_000)
        ),
        scheduler_usd_per_million=_number(scheduler, "usd_per_million_invocations", default=1),
        retention_months=_number(workload, "retention_days", default=90) / DAYS_PER_MONTH,
    )


def result_paths(items: list[str]) -> list[Path]:
    """Expand files and directories into a sorted list of result JSON paths.

    Args:
        items: CLI paths (files or directories).

    Returns:
        Existing JSON file paths.
    """
    paths: list[Path] = []
    for item in items:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.json")))
        elif path.suffix == ".json":
            paths.append(path)
    return paths


def load_measured(paths: list[Path]) -> Measured:
    """Take the worst observed per-turn cost across result files.

    Args:
        paths: Result JSON files.

    Returns:
        Conservative measured input vector.
    """
    cpu_ms = 0.0
    sandbox_ms = 0.0
    db_txn_ms = 0.0
    db_queries = 0.0
    writes = 0.0
    wal_bytes = 0.0
    bytes_per_turn = 0.0
    rss_mb = 0.0
    throughput = 0.0
    peak_connections = 0
    latency_p50 = 0.0
    for path in paths:
        document = _load_json(path)
        if _lookup(document, "meta", "scenario") is None:
            continue
        drives = max(1.0, _number(document, "meta", "drives", default=1))
        cpu_ms = max(cpu_ms, _number(document, "thread_cpu_ms", "p95"))
        sandbox_ms = max(sandbox_ms, _number(document, "sandbox_ms", "p95"))
        db_txn_ms = max(db_txn_ms, _number(document, "db", "txn_ms", "p95"))
        db_queries = max(db_queries, _number(document, "db", "queries", "mean"))
        inserted = _number(document, "db", "delta", "tup_inserted") / drives
        rows = _number(document, "db", "rows_per_drive")
        writes = max(writes, inserted if inserted > 0 else rows * 0.5)
        wal = _number(document, "db", "delta", "wal_bytes") / drives
        wal_bytes = max(wal_bytes, wal if wal > 0 else _number(document, "db", "bytes_per_drive"))
        bytes_per_turn = max(
            bytes_per_turn,
            _number(document, "db", "bytes_per_completed_turn"),
            _number(document, "db", "bytes_per_drive"),
        )
        rss_mb = max(rss_mb, _number(document, "rss_peak_mb"))
        throughput = max(throughput, _number(document, "throughput", "turns_per_s"))
        peak_connections = max(peak_connections, int(_number(document, "db", "peak_connections")))
        latency_p50 = max(latency_p50, _number(document, "latency_ms", "p50"))
    return Measured(
        cpu_ms=cpu_ms,
        sandbox_ms=sandbox_ms,
        db_txn_ms=db_txn_ms,
        db_queries=db_queries,
        writes_per_turn=writes,
        wal_bytes_per_turn=wal_bytes,
        bytes_per_turn=bytes_per_turn,
        rss_mb=rss_mb,
        local_turns_per_s=throughput,
        local_peak_connections=peak_connections,
        local_latency_p50_ms=latency_p50,
    )


def load_pollers(path: Path | None) -> list[PollerLevel]:
    """Load stream-poller measurements (empty when no file was given).

    Args:
        path: Optional bench/stream_pollers.py result JSON.

    Returns:
        One PollerLevel per measured concurrency.
    """
    if path is None or not path.exists():
        return []
    document = _load_json(path)
    levels = _lookup(document, "levels")
    if not isinstance(levels, list):
        return []
    return [
        PollerLevel(
            concurrency=int(_number(item, "concurrency")),
            throughput_per_s=_number(item, "throughput_per_s"),
            p50_ms=_number(item, "p50_ms"),
            p95_ms=_number(item, "p95_ms"),
            p99_ms=_number(item, "p99_ms"),
            opens=int(_number(item, "opens")),
        )
        for item in levels
        if isinstance(item, dict)
    ]


def thread_peak_connections(paths: list[Path]) -> int:
    """Highest measured connection peak among single-process (thread) runs.

    Args:
        paths: Result JSON files.

    Returns:
        Peak simultaneous connections, or 0 when no thread run is present.
    """
    peak = 0
    for path in paths:
        document = _load_json(path)
        if _lookup(document, "meta", "workers") != "threads":
            continue
        peak = max(peak, int(_number(document, "db", "peak_connections")))
    return peak


def _pick_instance(vcpu: int, connections: int, instances: list[Instance]) -> Instance:
    """Choose the cheapest instance meeting vCPU and connection needs."""
    if not instances:
        return Instance(
            name="db.r6g.large",
            vcpu=2,
            ram_gb=16,
            hourly_usd=0.24,
            max_connections=1800,
        )
    capable = [instance for instance in instances if instance.vcpu >= vcpu]
    if not capable:
        return max(instances, key=lambda item: (item.vcpu, item.max_connections))
    for instance in sorted(capable, key=lambda item: item.hourly_usd):
        if instance.max_connections >= connections:
            return instance
    return max(capable, key=lambda item: item.max_connections)


def compute_tier(tier: int, measured: Measured, assumptions: Assumptions) -> Tier:
    """Size Lambda and RDS for one active-session tier.

    Args:
        tier: Active sessions.
        measured: Measured per-turn costs.
        assumptions: Prices and workload shape.

    Returns:
        Tier sizing and costs.
    """
    turns_day = tier * assumptions.turns_per_session_day
    peak_turns_s = turns_day / SECONDS_PER_DAY * assumptions.peak_to_average
    cpu_s = (measured.cpu_ms + measured.sandbox_ms) / MS_PER_SECOND
    db_s = measured.db_txn_ms / MS_PER_SECOND
    turn_duration_s = (
        assumptions.llm_calls_per_turn * assumptions.llm_latency_p50_ms / MS_PER_SECOND
        + cpu_s
        + db_s
    )
    memory_mb = int(
        math.ceil(
            max(
                assumptions.memory_min_mb,
                measured.rss_mb * assumptions.memory_headroom,
            )
            / assumptions.memory_step_mb
        )
        * assumptions.memory_step_mb
    )
    vcpu_per_function = memory_mb / 1769.0 * assumptions.cpu_vcpu_per_1769_mb
    required_vcpu = peak_turns_s * cpu_s / assumptions.target_cpu_utilization
    concurrency = max(
        1,
        math.ceil(max(peak_turns_s * turn_duration_s, required_vcpu / vcpu_per_function)),
    )
    cold_start_s = assumptions.cold_start_ms / MS_PER_SECOND
    cold_start_share = (
        min(1.0, cold_start_s * (concurrency / assumptions.function_lifetime_s) / peak_turns_s)
        if peak_turns_s > 0
        else 0.0
    )
    quota_needed = math.ceil(concurrency * assumptions.quota_headroom)
    timeout_s = max(
        MIN_TIMEOUT_S,
        math.ceil(turn_duration_s * TIMEOUT_DURATION_FACTOR + cold_start_s),
    )
    wakes_month = turns_day * DAYS_PER_MONTH * (assumptions.approval_ratio + assumptions.wake_ratio)
    db_vcpu = max(
        1,
        math.ceil(
            peak_turns_s * db_s * assumptions.db_cpu_fraction / assumptions.db_target_utilization
        ),
    )
    unpooled_connections = concurrency
    rds_proxy = unpooled_connections > assumptions.proxy_threshold
    pool_target = (
        min(unpooled_connections, db_vcpu * assumptions.connections_per_db_vcpu) if rds_proxy else 0
    )
    instance = _pick_instance(db_vcpu, pool_target, assumptions.instances)
    pool_connections = min(
        unpooled_connections, instance.vcpu * assumptions.connections_per_db_vcpu
    )
    iops = measured.writes_per_turn * peak_turns_s * assumptions.iops_per_insert
    provisioned_iops = max(0, math.ceil(iops - assumptions.gp3_included_iops))
    storage_gb = (
        measured.bytes_per_turn
        * turns_day
        * DAYS_PER_MONTH
        * assumptions.storage_overhead
        / BYTES_PER_GB
    )
    write_mbps = measured.wal_bytes_per_turn * peak_turns_s / BYTES_PER_MB
    read_replicas = 1 if tier >= assumptions.read_replica_threshold else 0
    lambda_cost = (
        turns_day
        * DAYS_PER_MONTH
        * turn_duration_s
        * (memory_mb / MB_PER_GB)
        * assumptions.lambda_gb_second
        + turns_day * DAYS_PER_MONTH / 1_000_000 * assumptions.lambda_request
    )
    db_cost = instance.hourly_usd * HOURS_PER_MONTH
    proxy_cost = (
        instance.vcpu * assumptions.proxy_usd_per_vcpu_hour * HOURS_PER_MONTH if rds_proxy else 0.0
    )
    storage_cost = storage_gb * assumptions.gp3_usd_per_gb_month
    iops_cost = (
        provisioned_iops * assumptions.gp3_usd_per_iops_month
        + max(0.0, write_mbps - assumptions.gp3_included_mbps) * assumptions.gp3_usd_per_mbps_month
    )
    scheduler_cost = wakes_month * assumptions.scheduler_usd_per_million / 1_000_000
    total_cost = lambda_cost + db_cost + proxy_cost + storage_cost + iops_cost + scheduler_cost
    llm_cost = (
        turns_day
        * DAYS_PER_MONTH
        * assumptions.llm_calls_per_turn
        * (
            assumptions.prompt_tokens * assumptions.input_usd_per_million
            + assumptions.completion_tokens * assumptions.output_usd_per_million
        )
        / 1_000_000
    )
    ratios = {
        "Lambda concurrency quota": concurrency / assumptions.account_concurrency,
        "RDS connections": (pool_connections if rds_proxy else unpooled_connections)
        / instance.max_connections,
        "gp3 IOPS": iops / assumptions.gp3_max_iops,
        "LLM provider TPM": (
            peak_turns_s
            * assumptions.llm_calls_per_turn
            * (assumptions.prompt_tokens + assumptions.completion_tokens)
        )
        * SECONDS_PER_MINUTE
        / PROVIDER_TPM_ASSUMED,
        "DB vCPU": db_vcpu / instance.vcpu,
    }
    bottleneck = max(ratios, key=lambda name: ratios[name])
    return Tier(
        sessions=tier,
        peak_turns_s=peak_turns_s,
        turn_duration_s=turn_duration_s,
        lambda_memory_mb=memory_mb,
        lambda_timeout_s=timeout_s,
        peak_concurrency=concurrency,
        cold_start_share=cold_start_share,
        quota_needed=quota_needed,
        wakes_per_month=wakes_month,
        instance=instance.name,
        db_vcpu=db_vcpu,
        rds_proxy=rds_proxy,
        max_connections=instance.max_connections,
        pool_connections=pool_connections,
        storage_gb_month=storage_gb,
        iops=iops,
        provisioned_iops=provisioned_iops,
        write_mbps=write_mbps,
        read_replicas=read_replicas,
        bottleneck=bottleneck,
        bottleneck_ratio=ratios[bottleneck],
        lambda_cost=lambda_cost,
        db_cost=db_cost,
        proxy_cost=proxy_cost,
        storage_cost=storage_cost,
        iops_cost=iops_cost,
        scheduler_cost=scheduler_cost,
        total_cost=total_cost,
        llm_cost=llm_cost,
    )


def _money(value: float) -> str:
    """Format a dollar amount."""
    return "$" + (f"{value:,.0f}" if value >= 1 else f"{value:,.2f}")


def _validation_rows(paths: list[Path]) -> list[tuple[str, float, float, float]]:
    """Predict p50 drive latency per run from its own components and compare.

    Returns:
        Rows of (label, injected LLM p50 ms, predicted ms, measured ms).
    """
    rows: list[tuple[str, float, float, float]] = []
    for path in paths:
        document = _load_json(path)
        if _lookup(document, "meta", "scenario") is None:
            continue
        meta = _mapping(document, "meta")
        latency = _lookup(document, "meta", "llm_latency_ms")
        first = cast("list[object]", latency)[0] if isinstance(latency, list) and latency else 0.0
        llm_p50 = float(first) if isinstance(first, (int, float)) else 0.0
        predicted = (
            llm_p50
            + _number(document, "thread_cpu_ms", "p50")
            + _number(document, "db", "txn_ms", "p50")
            + _number(document, "sandbox_ms", "p50")
        )
        measured = _number(document, "latency_ms", "p50")
        label = (
            f"{path.stem} ({meta.get('scenario', '?')}, {meta.get('backend', '?')},"
            f" {meta.get('sandbox', '?')})"
        )
        rows.append((label, llm_p50, predicted, measured))
    return rows


def _database_row(tier: Tier) -> str:
    """Render one row of the database sizing table."""
    proxy = "yes" if tier.rds_proxy else "no"
    return (
        f"| {tier.sessions:,} | {tier.instance} | {tier.db_vcpu} | {proxy}"
        f" | {tier.max_connections:,} | {tier.pool_connections:,}"
        f" | {tier.storage_gb_month:,.1f} | {tier.iops:,.0f}"
        f" | {tier.provisioned_iops:,} | {tier.write_mbps:,.2f}"
        f" | {tier.read_replicas} | {tier.bottleneck} ({tier.bottleneck_ratio:.0%}) |"
    )


def _spec_section(tiers: list[Tier], assumptions: Assumptions) -> list[str]:
    """Render the per-tier deployment spec (1k sessions and up)."""
    lines = [
        "## Deployment spec per tier",
        "",
        (
            "| Sessions | Lambda memory / timeout | Reserved concurrency | Provisioned (optional,"
            " $/mo) | Postgres | max_connections | RDS Proxy | gp3 storage (90 days) / IOPS |"
            " AWS $/mo | First limit |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tier in tiers:
        if tier.sessions < 1_000:  # noqa: PLR2004  # smallest tier worth a deployment spec
            continue
        warm = math.ceil(tier.peak_concurrency / assumptions.peak_to_average)
        warm_usd = (
            warm
            * (tier.lambda_memory_mb / MB_PER_GB)
            * HOURS_PER_MONTH
            * 3600
            * PROVISIONED_USD_PER_GB_SECOND
        )
        retained_gb = tier.storage_gb_month * assumptions.retention_months
        iops = max(tier.iops, assumptions.gp3_included_iops)
        retained_usd = retained_gb * assumptions.gp3_usd_per_gb_month
        total = tier.total_cost - tier.storage_cost + retained_usd
        lines.append(
            f"| {tier.sessions:,} | {tier.lambda_memory_mb} MB / {RECOMMENDED_TIMEOUT_S} s"
            f" | {tier.quota_needed:,} | {warm:,} ({_money(warm_usd)}) | {tier.instance}"
            f" | {tier.max_connections:,} | {'required' if tier.rds_proxy else 'no'}"
            f" | {max(20.0, retained_gb):,.0f} GB / {iops:,.0f}"
            f" | {_money(total)} | {tier.bottleneck} ({tier.bottleneck_ratio:.0%}) |"
        )
    lines.extend(
        [
            "",
            "- AWS $/mo here includes 90 days of retained storage and excludes LLM tokens and",
            "  provisioned concurrency. The tables below price one month of storage growth.",
            "- `infra/template.yaml` defaults to reserved concurrency 10, timeout 60 s and",
            "  1024 MB. Raise reserved concurrency to the column above before going past 100",
            "  sessions. 512 MB (0.29 vCPU) is enough by RSS; use 1024 MB if tool-turn latency",
            "  matters, at about twice the Lambda cost.",
            "- The template caps the timeout at 70 s (`MaxValue`), so that the two async retries",
            "  of a failed wake outlast its lease. Keep 60 s. Longer turns pause at the",
            "  deadline and continue; timeouts above 70 s would need queue-based wake delivery.",
            "- Provisioned concurrency is not needed: cold starts are about 2% of turns and add",
            "  about 1 s to a turn that waits seconds on the model.",
            "- **1k sessions:** db.t4g.medium, no proxy. Nothing is near a limit (the DB vCPU",
            "  figure is the 1-vCPU floor on a 2-vCPU box). t4g is burstable; watch CPU credits.",
            "- **10k:** same database, no proxy. The first limit is the LLM provider's token",
            "  rate (about 1.9M tokens/min at peak), not AWS.",
            "- **100k:** db.r6g.2xlarge with RDS Proxy. Raise the 1,000 Lambda concurrency quota",
            "  for headroom (peak about 450, reserve about 680). About 19M tokens/min at peak.",
            "- **1M:** needs a Lambda quota of about 7,000, about 190M tokens/min, and more than",
            "  one database. The arithmetic answer is one r6g.16xlarge (about 49 vCPU, 20 MB/s",
            "  WAL), but local tests reached only about 1,370 chat and 250 tool turns/s against",
            "  a 926 turns/s peak. Shard journals by tenant (for example 4 x r6g.4xlarge, each",
            "  with its own proxy and 1-2 read replicas), and partition and archive the journal.",
            "  The model's 68k IOPS also exceeds one RDS gp3 volume (64,000). This tier is",
            "  extrapolation, not measurement.",
            "- **DB CPU cross-check (measured):** Postgres used 2.6-3.1 CPU-ms per chat turn",
            "  (container cgroup, 64-128 processes). By statement count a tool turn is about",
            "  8 ms (estimate). At the 100k peak that is under 1 core, at 1M about 3-8 cores.",
            "  The DB vCPU column, sized from transaction wall time on a loaded box, is therefore",
            "  several times conservative; connections, IOPS and storage bind before CPU.",
            "- Read replicas (the table below suggests one from 10k) are not in the monthly",
            "  cost; each adds about one more instance bill. From 400 GB, RDS gp3 includes",
            "  12,000 IOPS, so the 100k tier needs no provisioned IOPS in practice.",
            "",
        ]
    )
    return lines


def render(  # noqa: PLR0913, PLR0917  # one rendered document aggregates every section
    measured: Measured,
    assumptions: Assumptions,
    tiers: list[Tier],
    validation: list[tuple[str, float, float, float]],
    result_count: int,
    pollers: list[PollerLevel] | None = None,
    thread_peak: int = 0,
    round_notes: str = "",
    round_number: int = 1,
) -> str:
    """Render CAPACITY.md.

    Args:
        measured: Measured per-turn inputs.
        assumptions: Prices and workload shape.
        tiers: Computed tiers.
        validation: Predicted-vs-measured rows.
        result_count: Number of result files consumed.
        pollers: Optional stream-poller measurements.
        thread_peak: Measured peak connections in one multi-thread process.
        round_notes: Markdown bullets describing what changed since the previous round.
        round_number: Round being rendered; 2 and up adds the deployment spec.

    Returns:
        Markdown document.
    """
    lines = [
        "# Capacity estimation",
        "",
        (
            "Generated by `bench/capacity.py` from"
            f" {result_count} harness result file(s) and `bench/assumptions.json`."
        ),
        "Prices are **approximate us-east-1 list prices**; LLM latency and workload",
        "shape are explicit assumptions, not measurements. Refresh before purchasing.",
        "",
        "## Measured per-turn inputs (worst case across the input results)",
        "",
        "| Input | Value |",
        "|---|---|",
        f"| drive CPU time p95 | {measured.cpu_ms:.2f} ms |",
        f"| sandbox execute p95 | {measured.sandbox_ms:.2f} ms |",
        f"| DB transaction time p95 | {measured.db_txn_ms:.2f} ms |",
        f"| DB queries per drive | {measured.db_queries:.2f} |",
        f"| DB rows written per turn | {measured.writes_per_turn:.1f} |",
        f"| WAL bytes per turn | {measured.wal_bytes_per_turn:,.0f} |",
        f"| Stored bytes per completed turn | {measured.bytes_per_turn:,.0f} |",
        f"| Peak RSS | {measured.rss_mb:.1f} MiB |",
        f"| Local turns/s (best run) | {measured.local_turns_per_s:.1f} |",
        f"| Local peak DB connections | {measured.local_peak_connections} |",
        "",
    ]
    if round_notes:
        heading = f"## Round {round_number} changes vs round {round_number - 1}"
        lines.extend([heading, "", round_notes, ""])
    if round_number > 1:
        lines.extend(_spec_section(tiers, assumptions))
    lines.extend(
        [
            "## Assumptions",
            "",
            (
                f"- Workload: {assumptions.turns_per_session_day:g} turns/session/day,"
                f" peak/average {assumptions.peak_to_average:g},"
                f" {assumptions.llm_calls_per_turn:g} LLM calls/turn."
            ),
            (
                f"- LLM latency: p50 {assumptions.llm_latency_p50_ms / MS_PER_SECOND:g}s,"
                f" p95 {assumptions.llm_latency_p95_ms / MS_PER_SECOND:g}s"
                " (drives Lambda concurrency via Little's law)."
            ),
            (
                f"- Tokens: {assumptions.prompt_tokens:g} in / {assumptions.completion_tokens:g}"
                " out per call."
            ),
            (
                f"- Lambda: ${assumptions.lambda_gb_second:g}/GB-s,"
                f" ${assumptions.lambda_request:g}/M requests, 1 vCPU per 1769 MB,"
                f" cold start {assumptions.cold_start_ms / MS_PER_SECOND:g}s."
            ),
            (
                f"- Assumed account concurrency quota: {assumptions.account_concurrency:,}."
                f" Assumed provider TPM: {PROVIDER_TPM_ASSUMED:,.0f}."
            ),
            "- RDS Proxy, gp3 and instance prices are the approximate list values in",
            "  `bench/assumptions.json`; compute is sized from measured DB transaction time",
            "  with an assumed CPU fraction and target utilization.",
            "",
            "## Lambda sizing",
            "",
            (
                "| Tier (sessions) | Peak turns/s | Turn duration s | Memory MB | Timeout s |"
                " Peak concurrency | Cold-start share | Quota needed | Wakes/month | Monthly $ |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    lines.extend(
        f"| {tier.sessions:,} | {tier.peak_turns_s:.3f} | {tier.turn_duration_s:.2f}"
        f" | {tier.lambda_memory_mb} | {tier.lambda_timeout_s} | {tier.peak_concurrency:,}"
        f" | {tier.cold_start_share:.2%} | {tier.quota_needed:,}"
        f" | {tier.wakes_per_month:,.0f} | {_money(tier.lambda_cost)} |"
        for tier in tiers
    )
    lines.extend(
        [
            "",
            "## Database sizing",
            "",
            (
                "| Tier | RDS class | DB vCPU | RDS Proxy | max_connections | Pool conns |"
                " Storage GB/mo | IOPS | Provisioned IOPS | Write MB/s | Read replicas |"
                " First bottleneck |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    lines.extend(_database_row(tier) for tier in tiers)
    pool_peak = thread_peak or assumptions.pool_max_connections
    lines.extend(
        [
            "",
            "## Connection model",
            "",
            (
                f"- Process-local pool cap: {assumptions.pool_max_connections} connections per"
                " container (shared by PgJournal and PgStreamSink); measured peak in one"
                f" multi-thread process this round: {pool_peak}."
            ),
            (
                "- Above the cap, callers queue on the pool instead of opening more Postgres"
                " connections, so oversubscription shows up as tail latency, not connection"
                " errors."
            ),
            (
                "- Lambda serves one drive per container, so concurrent invocations still imply"
                " roughly one connection each; RDS Proxy remains required past the proxy"
                " threshold (and is what makes the pool safe under transaction pooling)."
            ),
            (
                "- Reads (stream pollers) share the same pool as writes in a process; a poller"
                " fleet should be sized against the pool, not against Postgres max_connections."
            ),
            "",
        ]
    )
    if pollers is not None and len(pollers) > 0:
        lines.extend(
            [
                "## Stream poller load (1k outbox reads)",
                "",
                (
                    "| Poller concurrency | Throughput /s | p50 ms | p95 ms | p99 ms"
                    " | Connections opened |"
                ),
                "|---|---|---|---|---|---|",
            ]
        )
        lines.extend(
            f"| {level.concurrency} | {level.throughput_per_s:,.0f} | {level.p50_ms:.2f}"
            f" | {level.p95_ms:.2f} | {level.p99_ms:.2f} | {level.opens} |"
            for level in pollers
        )
        lines.extend(
            [
                "",
                "Connection opens stay at the pool cap, but throughput is flat past ~8 pollers:",
                "the poller path is GIL-bound, not connection-bound. Scale pollers with processes",
                "or an async client, and treat p95 tail latency as queueing at the pool.",
                "",
            ]
        )
    lines.extend(
        [
            "",
            "## Monthly cost",
            "",
            (
                "| Tier | Lambda | RDS | RDS Proxy | Storage | IOPS/throughput | Scheduler |"
                " AWS total | LLM tokens (separate) |"
            ),
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    lines.extend(
        f"| {tier.sessions:,} | {_money(tier.lambda_cost)} | {_money(tier.db_cost)}"
        f" | {_money(tier.proxy_cost)} | {_money(tier.storage_cost)}"
        f" | {_money(tier.iops_cost)} | {_money(tier.scheduler_cost)}"
        f" | {_money(tier.total_cost)} | {_money(tier.llm_cost)} |"
        for tier in tiers
    )
    lines.extend(
        [
            "",
            "## Predicted vs measured (local)",
            "",
            "Prediction: injected LLM p50 + drive CPU p50 + DB transaction p50 + sandbox p50.",
            "Measured: drive() wall p50 from the same run. Local Postgres is on the same",
            "machine (no network RTT) and Monty runs in local subprocesses, so measured",
            "latency is a lower bound for RDS/Lambda.",
            "",
            "| Run | Injected LLM p50 ms | Predicted p50 ms | Measured p50 ms | Error |",
            "|---|---|---|---|---|",
        ]
    )
    for label, llm_p50, predicted, measured_ms in validation:
        error = (predicted - measured_ms) / measured_ms if measured_ms > 0 else 0.0
        lines.append(
            f"| {label} | {llm_p50:.0f} | {predicted:.2f} | {measured_ms:.2f} | {error:+.1%} |"
        )
    lines.extend(
        [
            "",
            "## Partitioning and retention advice",
            "",
            "- Hash-partition `journal_records` and `stream_events` by `session_id` once a",
            "  tier's storage passes ~100 GB or vacuum/autovacuum on the hot table becomes",
            "  visible; primary keys are already (session_id, offset).",
            "- Keep hot sessions on one partition and archive cold sessions: the journal is",
            "  append-only, so partition detach is the retention mechanism.",
            "- Retain journal + outbox for the audit window (90 days assumed), then export",
            "  to S3 and detach. Compaction records bound rehydration, not storage.",
            "- Prune `idempotency_keys` after the retry window (hours), not with the journal.",
            "- Use read replicas for stream reads and analytics once sessions pass ~10k;",
            "  writes stay on the primary.",
            "",
            "## Caveats",
            "",
            "- Local hardware: 16 threads on an AMD Ryzen 7 5700X, 30 GiB RAM, Postgres 16",
            "  in Docker on the same host. RDS adds network RTT, EBS latency and a different",
            "  CPU, so DB transaction times here are optimistic.",
            "- Concurrency is dominated by assumed LLM wait; the measured CPU/DB cost is the",
            "  part this bench can defend.",
            "- Per-turn costs are the worst observed across scenarios (conservative), not a",
            "  distribution per scenario.",
            "- Linear extrapolation from local runs is an assumption; the first bottleneck",
            "  column is the honest signal for where it breaks first.",
            "- Lambda memory is sized from local RSS + headroom, rounded to 128 MB; real",
            "  packages, the Lambda runtime and Postgres client buffers add overhead.",
            "- Prices are approximate us-east-1 list prices and exclude data transfer,",
            "  provisioned concurrency, backups, support and taxes.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="bench.capacity", description=__doc__)
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--assumptions", default="bench/assumptions.json")
    parser.add_argument("--pollers", default="")
    parser.add_argument("--round", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--out", default="bench/results/CAPACITY.md")
    args = parser.parse_args(argv)
    paths = result_paths(cast("list[str]", args.results))
    assumptions = load_assumptions(Path(cast("str", args.assumptions)))
    measured = load_measured(paths)
    extra = [LARGE_TIER_SESSIONS] if cast("int", args.round) > 1 else []
    tiers = [compute_tier(tier, measured, assumptions) for tier in [*assumptions.tiers, *extra]]
    pollers_path = Path(cast("str", args.pollers)) if cast("str", args.pollers) else None
    document = render(
        measured,
        assumptions,
        tiers,
        _validation_rows(paths),
        len(paths),
        load_pollers(pollers_path),
        thread_peak_connections(paths),
        {1: ROUND1_NOTES, 2: ROUND2_NOTES, 3: ROUND3_NOTES}[cast("int", args.round)],
        cast("int", args.round),
    )
    out = Path(cast("str", args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(document, encoding="utf-8")
    sys.stdout.write(f"wrote {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
