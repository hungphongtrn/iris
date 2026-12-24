# Performance and capacity

Final measurements of the Python reference implementation at `v0.1.0`, and the AWS sizing derived
from them. Everything here is local measurement plus an explicit cost model; the AWS figures are
estimates, not a deployment.

## Setup

- One box: AMD Ryzen 7 5700X (8 cores, 16 threads), 30 GiB RAM, Postgres 16 in Docker on the
  same host. RDS adds network round trips, EBS latency and a different CPU, so database times
  here are optimistic.
- The model is always scripted (no network). `llm0` / `llm50` in a run name mean 0 or 50 ms of
  simulated model latency per call; a real model call takes seconds and dominates a real turn.
- Heavy runs used a throwaway Postgres container, never the shared development one.

## Headline numbers

| Measure | Value |
|---|---|
| Chat turn, 1 caller, instant model | p50 16.9 ms, 56 turns/s |
| Tool turn (real Monty sandbox), 8 callers | p50 about 100 ms, 74 turns/s |
| Approval turn, 4 callers | p50 37.9 ms |
| Statements per drive | chat 11, approval 14, tool 21–29 |
| Stored bytes per completed turn | chat 2,798, tool 8,212, approval 12,360 |
| Peak throughput on this box | about 1,370 chat turns/s (64 single-threaded processes) |
| Stream reads | about 1.2k reads/s per process; 4 processes reach 4.4k/s |
| Failures and invariant violations across all runs | 0 |

## Long history

Time for one drive on a session that already holds N history units:

| History | Without compaction | With compaction |
|---|---|---|
| 100 | 31.9 ms | 21.4 ms |
| 1k | 101.8 ms | 18.8 ms |
| 10k | 1,329 ms | 18.5 ms |
| 50k | 7,009 ms | 17.5–18.7 ms (11 rows read) |

Compaction is on by default, so rehydration cost stays flat. One session grown organically to
2,000 chat turns (113 compactions) or 600 tool turns (57) kept a flat p50 (18 ms chat, 50 ms tool),
flat bytes per turn and an anchor under 11 KB.

## Storage growth

Per 1,000 turns, including indexes and TOAST:

| Scenario | Total | Journal | `idempotency_keys` | `stream_events` |
|---|---|---|---|---|
| chat | 5.7 MB | 3.2 MB | 1.9 MB | 0.6 MB |
| tool | 17.6 MB | 9.1 MB | 6.3 MB | 2.2 MB |
| approval | 21.1 MB | 13.7 MB | 5.0 MB | 2.3 MB |

Growth is linear; disk is 1.8–2.3x the payload bytes. `idempotency_keys` and `stream_events` are
reclaimable with `iris.adapters.postgres.retention.prune_expired`, which must be scheduled in
production.

## What saturates first

1. **Database connections.** Past about 97 usable connections (`max_connections=100`), drives fail
   with a retryable `TransientStoreError` (HTTP 503). With `max_connections=500` nothing failed.
   Use RDS Proxy, or cap Lambda concurrency below `max_connections`.
2. **Host CPU**, at about 1.37k chat turns/s. Postgres used only about 3 CPU-ms per chat turn
   (4.2 cores at the peak), so no database limit was reached.
3. **Stream reads** are limited per process (the GIL and event validation, 1.3 client cores at
   1.2k reads/s) while Postgres uses 0.3 cores. Scale readers out by process.
4. **Hot sessions.** One session does one turn at a time, so its ceiling is 1 / turn time (about
   48 turns/s with an instant model, about 0.2 with a 4.5 s model). Callers that retry with
   jittered backoff all complete exactly once; with 16 contending callers the slowest waits about
   2–5 s.

## AWS sizing (estimate)

From `bench/capacity.py` and `bench/assumptions.json` (approximate us-east-1 list prices; model
latency and workload shape are assumptions). AWS cost includes 90 days of retained storage and
excludes LLM tokens.

| Sessions | Lambda | Reserved concurrency | Postgres | RDS Proxy | AWS $/month | First limit |
|---|---|---|---|---|---|---|
| 1,000 | 512 MB / 60 s | 8 | db.t4g.medium | no | $77 | nothing close |
| 10,000 | 512 MB / 60 s | 69 | db.t4g.medium | no | $335 | LLM provider token rate (about 1.9M tokens/min at peak) |
| 100,000 | 512 MB / 60 s | 680 | db.r6g.2xlarge | required | $3,679 | LLM provider token rate (about 19M tokens/min) |
| 1,000,000 | 512 MB / 60 s | 6,794 | sharded, for example 4 x r6g.4xlarge | required | about $35,000 | LLM provider token rate; extrapolated, not measured |

- LLM tokens cost far more than AWS at every tier (about $9,450/month at 1k sessions under the
  default assumptions).
- `infra/template.yaml` defaults to reserved concurrency 10, a 60 s timeout and 1024 MB. Raise
  the reserved concurrency before going past about 100 sessions. 512 MB is enough by memory;
  use 1024 MB if tool-turn latency matters, at about twice the Lambda cost.
- The timeout is capped at 70 s so that the two async retries of a failed wake outlast its lease.
  Longer turns pause at the deadline and continue.
- Provisioned concurrency is not needed: cold starts are about 2% of turns and add about 1 s to a
  turn that waits seconds on the model.
- Retention: prune `idempotency_keys` after the retry window (hours). Keep the journal and stream
  for the audit window, then export and detach partitions; primary keys are already
  `(session_id, offset)`, ready for hash partitioning by session.

## Reproducing

```bash
# One harness run (scenarios: see bench/scenarios.py)
IRIS_PG_DSN=postgresql://iris:iris@localhost:55432/iris timeout 900 \
  uv run python -m bench.harness --scenario long_history --sessions 1 --turns 1 \
  --concurrency 1 --backend pg --sandbox fake --history 50000 --compaction \
  --out bench/results/lh50k.json

# Hot session, pollers, processes, growth and long-session runs (use a throwaway Postgres)
uv run python -m bench.extra hot --dsn DSN --out bench/results/hot.json

# Capacity tables from a directory of harness results
uv run python -m bench.capacity --results bench/results --round 3 --out bench/results/CAPACITY.md
```

`bench/results/` is ignored by git.