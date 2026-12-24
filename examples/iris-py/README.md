# iris-py: the Python reference implementation of iris

This directory is the Python implementation of the language-agnostic iris spec in
[`../../spec/`](../../spec/). Run every command below from `examples/iris-py/`.

> **Status: beta, v0.2.0.** 1053 tests pass, including every conformance vector in `../../spec/conformance/`.

What iris is and why it is built this way: [the root README](../../README.md) and
[DECISIONS.md](../../DECISIONS.md). This implementation uses Pydantic v2 models for
every record, pydantic-monty as the `execute` sandbox, Postgres as the journal, OpenRouter's wire
format for model calls, and AWS Lambda as the host.

- Specification and wire contracts: [spec/SPEC.md](../../spec/SPEC.md),
  [spec/schema.json](../../spec/schema.json), [spec/conformance/](../../spec/conformance/)
- Porting to another language: [PORTING.md](PORTING.md)
- Writing scripts for `execute`: [CODEMODE.md](CODEMODE.md)
- Measurements and AWS sizing: [PERFORMANCE.md](PERFORMANCE.md)
- `iris/core/` is frozen with the spec: change it only with a real failure trace (see the root
  [DECISIONS.md](../../DECISIONS.md), "Changing the spec").
## Architecture

```text
                         ┌──────────────────────────── AWS Lambda (iris container) ───────────────────────────┐
  HTTP (IAM Function URL)│  handler(event, context)                                                              │
  plain invoke envelope  │    └─ Pydantic envelope (drive | read_stream | wake | create_session | fork)          │
  or API GW proxy event ─┼──▶   └─ deadline_at = context.remaining_time - margin                               │
                         │        └─ runtime.py (single composition root, one module-level Runtime per warm box) │
                         │             ├─ journal/stream ──▶ RDS Proxy ──▶ Postgres (RDS)                         │
                         │             ├─ artifacts       ──▶ local /tmp (dev) or S3 bucket                       │
                         │             ├─ model           ──▶ OpenRouter client (mock transport in tests/demo)    │
                         │             ├─ sandbox         ──▶ MontySandbox (pydantic-monty)                       │
                         │             ├─ registry        ──▶ IRIS_AGENT package (tools + skills)                 │
                         │             └─ scheduler       ──▶ EventBridge Scheduler ──▶ future op=wake invoke     │
                         │        └─ drive() ──▶ Outcome JSON + next client stream page                           │
                         └───────────────────────────────────────────────────────────────────────────────────────┘
                                       │                                   ▲
                                       │ Outbox stream (read_stream)       │ wake at wake_at (ResumeDelay)
                                       ▼                                   │
                                  Clients / UI                     EventBridge Scheduler
```

Core and adapters live under `iris/`; the reference demo agent is the mock SAP order agent
under `examples/sap_agent/`, made of tools + skills only.

## Quickstart

```bash
cd examples/iris-py

# Start Postgres (and the Lambda RIE container when you use the demo)
docker compose up -d

# Run tests (Postgres-dependent tests skip if Postgres is unreachable;
# RIE e2e tests skip if docker is unavailable)
uv run pytest -q
```

`docker compose up -d` starts:

- `postgres` — Postgres 16 on `localhost:55432` (user/password/db: `iris`/`iris`/`iris`)
- `lambda` — [docker/Dockerfile.lambda](docker/Dockerfile.lambda) based on
  `public.ecr.aws/lambda/python:3.12` with the Runtime Interface Emulator on `localhost:9000`,
  pointed at Postgres with `IRIS_MODEL_MODE=mock`.

## Demo: mock SAP order agent via RIE

The demo agent (`examples/sap_agent`) exposes four tools plus the `sap_order_change` skill:

| Tool | Policy | Behaviour |
|---|---|---|
| `sap.get_order` | safe | Fetch one order |
| `sap.list_orders` | safe | Large results spill to an `ArtifactRef` (read with `artifacts.read`) |
| `sap.change_order` | unsafe + approval (`sap:approve`) | Mock SAP may time out **after applying** → unconfirmed; may return `Pending(wake_at)` when busy |
| `sap.order_status` | safe | Verify quantity/revision after an unconfirmed change |

State lives in the `sap_orders` table in the same Postgres database, so it survives across Lambda
invocations. Seeded flakiness is deterministic: order `4711` times out after applying on the first
change attempt, order `4712` is busy on the first attempt (returns `Pending`, parks for a delay
wake, then succeeds on retry). Configure with `IRIS_SAP_SEED`, `IRIS_SAP_TIMEOUT_RATE`,
`IRIS_SAP_BUSY_RATE`, `IRIS_SAP_BUSY_DELAY_S`, `IRIS_SAP_FORCE_TIMEOUT_FIRST`,
`IRIS_SAP_FORCE_BUSY_FIRST`.

The mock LLM scenario is wire-level OpenRouter served by
`iris.adapters.openrouter.mock_server.MockOpenRouter`, and its `execute` tool calls contain real
Monty code using `tools.call(...)` and `skills.load(...)`.

RIE endpoint: `POST http://localhost:9000/2015-03-31/functions/function/invocations`

```bash
URL=http://localhost:9000/2015-03-31/functions/function/invocations

# 1. User asks to change order 4711 to quantity 20 -> parks for approval
curl -s "$URL" -H 'content-type: application/json' -d '{
  "op": "drive",
  "session_id": "demo-4711",
  "input": {
    "type": "user.message",
    "principal": {"tenant_id": "acme", "actor_id": "alice", "scopes": ["sap:request"]},
    "text": "Please change the quantity on order 4711 to 20."
  }
}'
# Response: {"ok": true, "op": "drive", "session_id": "demo-4711",
#            "outcome": {"type": "turn.parked", "reason": "approval", "call_id": "<CALL_ID>", ...},
#            "stream": {"events": [tool.started, tool.completed, tool.parked,
#                                  approval.requested, turn.parked], "next_offset": 5, ...}}

# 2. Manager approves with scope sap:approve -> SAP applies then times out ->
#    unconfirmed -> agent verifies with sap.order_status -> reports done
curl -s "$URL" -H 'content-type: application/json' -d '{
  "op": "drive",
  "session_id": "demo-4711",
  "stream_offset": 5,
  "input": {
    "type": "approval.decision",
    "call_id": "<CALL_ID>",
    "approved": true,
    "approver": {"tenant_id": "acme", "actor_id": "manager", "scopes": ["sap:approve"]}
  }
}'
# Response: outcome turn.done (assistant), stream contains tool.completed(unconfirmed)
# for sap.change_order, sap.order_status verification, final text.delta and turn.done.

# 3. Read the client-safe stream from the beginning
curl -s "$URL" -H 'content-type: application/json' -d '{
  "op": "read_stream", "session_id": "demo-4711", "offset": 0
}'

# 4. Delay-park + wake demo (order 4712 is busy on first change attempt)
curl -s "$URL" -H 'content-type: application/json' -d '{
  "op": "drive",
  "session_id": "demo-4712",
  "input": {
    "type": "user.message",
    "principal": {"tenant_id": "acme", "actor_id": "alice", "scopes": ["sap:request"]},
    "text": "Please change the quantity on order 4712 to 9."
  }
}'
# Approve using the returned call_id as in step 2 -> outcome turn.parked reason=delay
# with wake_id + wake_at. Then:
curl -s "$URL" -H 'content-type: application/json' -d '{
  "op": "wake", "session_id": "demo-4712", "wake_id": "<WAKE_ID>"
}'
```

In the local RIE container `IRIS_SCHEDULER_MODE=recording` records scheduled wakes instead of
calling EventBridge; the response includes `wake_scheduled: true` and the handle can be invoked
with `op: wake` (or `ResumeDelay`). In AWS the runtime uses EventBridge Scheduler to invoke the
same Lambda with `{"op":"wake","session_id":...,"wake_id":...}` at `wake_at`.
The deployed function is `handler.entrypoint`: a wake it could not process (session busy,
transient or server error) fails the invocation, so Lambda retries it and then dead-letters it.
A deadline pause is scheduled the same way, a few seconds out; redelivering the message (same
`request_id`) also resumes it, and whichever arrives second is a `noop`.

### Lambda event envelope

Plain invocations and API Gateway/Function URL proxy events (JSON body) share one Pydantic
tagged union on `op`:

| `op` | Fields | Behaviour |
|---|---|---|
| `drive` | `session_id, input: Input, stream_offset=0, budget?` | One `drive()` step; returns outcome + stream page |
| `read_stream` | `session_id, offset=0` | One client stream page |
| `wake` | `session_id, wake_id, stream_offset=0` | Maps to `ResumeDelay(wake_id)` |
| `create_session` | `session_id?, input?, stream_offset=0` | Allocate/ensure a session id; drives `input` when provided |
| `fork` | `source_session_id, at_offset, new_session_id` | Journal fork without copying rows |

Invalid input returns a 400-style error (`{"ok":false,"status":400,"error":{...}}` for plain
invokes; `{"statusCode":400,"body":...}` for proxy events) and never crashes the handler.
Identifiers (`session_id`, `wake_id`, fork ids, `call_id`, tenant/actor/scope strings) are validated
at this boundary (bounded length, conservative charset, no NUL/control characters).

### Trust boundary

- **Proxy events (Function URL / API Gateway).** The request body is untrusted. The caller
  `Principal` is derived from the authenticated request context: IAM caller ARN mapped through
  `IRIS_PRINCIPAL_MAP`, JWT claims (`tenant_id`/`custom:tenant_id`, `sub`, `scope`), or a Lambda
  authorizer context. Body-supplied principals are replaced by the resolved identity; if no identity
  can be resolved the request is rejected (401) instead of trusting the body. The dev-only flag
  `IRIS_TRUST_BODY_PRINCIPAL=1` opts back into body principals for mock/local runs and must never be
  enabled in production. IAM callers not listed in `IRIS_PRINCIPAL_MAP` fail closed.
- **Direct invokes.** These are trusted internal callers (EventBridge Scheduler wakes, a chat
  platform backend) and may carry `principal`/`approver` in the envelope body. Do not expose a
  direct-invoke path to end users.
- **Tenant isolation.** A session belongs to the tenant on its first `user.message`
  (`session.created`). `drive`, `read_stream`, `fork` and `wake` reject a caller from another tenant
  (403); approvals require the approver's `required_scope` **and** the same tenant. Unknown/empty
  sessions have no owner yet, so a first message establishes it.
- **Redelivery.** The envelope accepts an optional `request_id`; it is forwarded into
  `UserMessage.message_id`, so at-least-once Lambda redelivery is deduplicated. Callers that need
  this MUST supply one: a message without it always starts a new run.
- **Overload is retryable.** Connection exhaustion, broken connections and transient store errors
  return HTTP 503 (plain: `{"ok":false,"status":503,"retryable":true,"retry_after_ms":...}`); a held
  session lease returns 409 with the same retry hint. The warm DB connection is discarded so the
  next invocation reconnects.

## Runtime configuration (Lambda)

| Variable | Meaning |
|---|---|
| `IRIS_PG_DSN` | Direct Postgres DSN (local/dev) — mutually exclusive with the secret path |
| `IRIS_RDS_SECRET_ARN` | Secrets Manager secret JSON (`username`, `password`; optional `host/port/dbname`) |
| `IRIS_PG_HOST`, `IRIS_PG_PORT`, `IRIS_PG_DATABASE` | Host/port/db fallbacks when using the RDS secret path |
| `IRIS_MODEL_MODE` | `mock` (default; scripted OpenRouter wire mock) or `openrouter` (live, requires `IRIS_ALLOW_NETWORK=1`) |
| `IRIS_MODEL` | OpenRouter model id |
| `IRIS_OPENROUTER_API_KEY` | OpenRouter API key |
| `IRIS_AGENT` | Agent package exposing `build_agent(context)` (default `examples.sap_agent`) |
| `IRIS_ARTIFACTS_BUCKET` / `IRIS_ARTIFACT_DIR` | S3 artifact bucket or local disk directory |
| `IRIS_SCHEDULER_MODE` | `recording` (local) or `eventbridge` (`IRIS_EB_TARGET_ARN`, `IRIS_EB_ROLE_ARN`, `IRIS_EB_SCHEDULE_GROUP`, optional `IRIS_EB_DLQ_ARN`) |
| `IRIS_APPROVAL_TTL_S`, `IRIS_DEADLINE_MARGIN_MS` | Approval expiry TTL and deadline safety margin |
| `IRIS_MAX_CLOCK_SKEW_MS` | Largest clock difference between workers and the journal to tolerate (default 2000). The lease outlives `deadline_at` by `IRIS_DEADLINE_MARGIN_MS` + this + 1 s, so it expires after Lambda's hard kill (SPEC §5.11) |
| `IRIS_COMPACT_ENABLED`, `IRIS_COMPACT_TOKEN_THRESHOLD`, `IRIS_COMPACT_MAX_SUMMARY_CHARS` | Default compaction policy (on by default; threshold is projected tokens, ~chars/4) |
| `IRIS_PRINCIPAL_MAP` | JSON IAM-caller-ARN glob -> `{"tenant_id", "scopes", "actor_id"}` mapping for proxy identity |
| `IRIS_TRUST_BODY_PRINCIPAL` | Dev-only: `1` trusts the principal in the body of proxy events (default off) |
| `IRIS_RETRY_AFTER_MS` | Retry hint returned with retryable 409/503 responses |
| `IRIS_AUDIT_LLM_REQUESTS` | `1` stores each full model request as an artifact (default off; turn on in production) |
| `IRIS_ARTIFACTS_PREFIX` | Key prefix inside `IRIS_ARTIFACTS_BUCKET` (default none) |
| `IRIS_OPENROUTER_BASE_URL` | OpenRouter API base URL (default `https://openrouter.ai/api/v1`) |
| `IRIS_DB_IDLE_PING_S` | Ping the warm Postgres connection after this many idle seconds (default 5) |
| `IRIS_MOCK_SCENARIO` | Demo only: which scripted model scenario mock mode serves (default `router`) |
| `IRIS_SAP_LIST_SPILL_BYTES` | Demo only: size above which `sap.list_orders` results spill to an artifact |

The runtime reuses **one** Postgres connection per warm container (lazy, reconnect on failure,
autocommit + no prepared statements + no session state for RDS Proxy compatibility).

## Deployment template (not deployed)

[infra/template.yaml](infra/template.yaml) is an AWS SAM template containing the Lambda container
function (memory/timeout parameters, private subnets), Function URL with IAM auth, RDS Postgres in
private subnets (optional Aurora Serverless v2), RDS Proxy, Secrets Manager secret, security
groups, S3 artifacts bucket, EventBridge Scheduler schedule group, and roles/permissions for wake
invokes. Parameters cover VPC id, private subnets, image URI, sizes and model settings.

Validate without deploying:

```bash
sam validate --lint -t infra/template.yaml   # if AWS SAM CLI is installed
uvx cfn-lint infra/template.yaml             # works without SAM CLI
```

## Implementation notes

Choices specific to this implementation (the spec does not require them):

- **Monty and `fork()`.** pydantic-monty's process-global runtime does not survive `fork()`. In a
  forked child, `MontySandbox` runs each pass in an exec'd helper interpreter with host calls
  proxied over a pipe (about 127 ms once per helper). Lambda never forks. Always run the test
  suite under `timeout` with `-o faulthandler_timeout=120`.
- **Postgres.** One table per concern with `(session_id, offset)` primary keys, ready for hash
  partitioning by session. The adapter sets no session state and uses no prepared statements, so
  it works behind RDS Proxy. Its connection pool is fork-safe. Fork segments are read with
  `LATERAL` joins so a compacted 50k-record session reads 11 rows.
- **Wakes on AWS.** Every `schedule_wake` creates a new EventBridge schedule (wake id digest plus
  a random suffix), so an already-fired schedule never counts as armed. A failed schedule adds
  `retryable: true` to an otherwise successful response; a direct `op=wake` that could not finish
  raises `WakeRetryError` so Lambda retries it and then dead-letters it.
- **Lambda timeout is capped at 70 s** in `infra/template.yaml`, so that Lambda's two async
  retries of a failed wake (about 180 s in total) outlast the wake's lease. Longer turns pause at
  the deadline and continue.

## Before production

- Schedule `iris.adapters.postgres.retention.prune_expired`, and add `created_at` indexes to
  `idempotency_keys` and `stream_events`; both tables grow until pruned.
- Send a `request_id` with every request that might be redelivered; it becomes the message's
  `message_id`.
- Turn on `IRIS_AUDIT_LLM_REQUESTS` so failure traces include the full model request.
- Use RDS Proxy, or keep Lambda concurrency below the database's `max_connections`.
- Monitor parked sessions, `step.unconfirmed` records and the wake dead-letter queue (there is no
  redrive tool yet).
- An MCP or other external tool adapter must map tool names to the ASCII name rule or reject them.

## Strict gate

The project uses uv, ruff (`select = ["ALL"]`), ty (all rules as errors) and pytest with
`-W error --strict-markers --strict-config`. No `type: ignore`; suppressions carry a rule code and
reason.

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check --error-on-warning
timeout 1500 uv run pytest -q -p no:cacheprovider -o faulthandler_timeout=120
uvx cfn-lint infra/template.yaml
```

Targeted runs:

```bash
uv run pytest -q tests/lambda            # handler unit tests (in-memory + pg)
uv run pytest -q tests/e2e/test_rie.py   # full SAP story through docker compose + RIE (-m e2e)
uv run pytest -q -m "not pg and not e2e" # everything that needs no services
```

Postgres tests use `IRIS_PG_DSN` (default `postgresql://iris:iris@localhost:55432/iris`) and skip
if unreachable. The RIE e2e test runs `docker compose up -d --build lambda`, POSTs invocations to
`localhost:9000`, checks outcomes, stream events, journal records and `sap_orders` final state,
and skips cleanly when docker is unavailable.

## Repository layout

```text
../../spec/              SPEC.md, schema.json, conformance vectors (shared, repo root)
iris/core/               pure state machine: types, protocols, canonical JSON, projection, bridge, loop
iris/adapters/memory/    InMemoryJournal/StreamSink/ArtifactStore/Registry, FakeSandbox, mocks
iris/adapters/postgres/  PgJournal (CAS + lease + outbox + fork), PgStreamSink, schema.sql
iris/adapters/monty/     MontySandbox (pydantic-monty, snapshots on approval park)
iris/adapters/openrouter/ OpenRouter wire client + MockOpenRouter scripted SSE/JSON server
iris/adapters/artifacts/ LocalDiskArtifactStore, S3ArtifactStore
iris/adapters/lambda_/   handler.py, events.py, runtime.py (composition root), scheduler.py
examples/sap_agent/      mock SAP backend (in-memory/Postgres), tools, skill markdown, mock scenarios
docker/                  Dockerfile.lambda (public.ecr.aws/lambda/python:3.12 + RIE)
docker-compose.yml       postgres + lambda (RIE on :9000)
infra/template.yaml      AWS SAM template (Lambda, RDS Proxy/Postgres, Scheduler, S3, Function URL)
tests/                   core, memory, conformance, contract, pg, adapters, lambda, e2e,
                         attack/ (regression guards from the hardening rounds)
CODEMODE.md              sandbox contract for execute scripts
PERFORMANCE.md           measurements and AWS sizing
scripts/                 export_schema.py (writes ../../spec/schema.json)
bench/                   load harness, scenarios, capacity model
```
