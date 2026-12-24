# iris Specification

Version 0.1.0 (beta). Every record and event in this version carries wire-format version `v: 1`
(§6).

iris is a tiny, spec-first, serverless-first durable agent core. It consists of:

1. **Data-only contracts** (tagged JSON unions; see `spec/schema.json`) for journal records,
   inputs, outcomes, client stream events, model events, sandbox results and OpenAI/OpenRouter
   wire messages.
2. **Narrow traits (ports)**: `Journal`, `StreamSink`, `Sandbox` (+ `HostBridge`),
   `ModelClient`, `ArtifactStore`, plus seams `ToolRegistry`, `Clock`, `IdGen`,
   `Scheduler`, `Summarizer`.
3. **One pure state machine**: `drive(session_id, input, deps, budget, deadline_at) -> Outcome`.
   It is synchronous, never sleeps, never owns timers, and never imports database/HTTP/SDK code.
4. **Canonical JSON** (iris profile of RFC 8785/JCS) for stable hashing across language ports.

This document is normative and technology-neutral. The Python reference implementation lives in
`examples/iris-py` (core in `iris/core`); it is the model to read and is named in places as an
example only. Ports in other languages are validated mechanically against `spec/conformance/*.json`
and `spec/schema.json` (§6; the runner contract is `spec/conformance/README.md`).

---

## 1. Design invariants

- **Data-only boundaries.** Everything persisted or streamed is a tagged JSON object with a
  `type` discriminator; tagged union members carry `v: 1`. No classes/closures/pickle in state.
- **Narrow traits, small loop.** Core depends only on the traits below. No database queries, HTTP, cloud,
  threads, `sleep()`, background tasks, or filesystem I/O inside the core.
- **Timer-free parking.** Waiting (human approval, delayed retry, deadline) is persisted state:
  `drive()` commits a park record and returns immediately with zero compute held. Host adapters
  arm wakeups and re-invoke `drive()`.
- **Single static tool + frozen prefix.** Every LLM request declares exactly one tool,
  `execute` (CodeMode). The system prompt and tools array are frozen for the lifetime of a
  session, preserving upstream KV-cache prefixes. Tools and skills are discovered dynamically via
  host functions and announced in append-only `<runtime-update>` delta messages.
- **Intent-first journaling.** Every side effect (`tools.call`) is recorded as `step.started`
  with `tool` and `args_hash` *before* dispatch, then `step.completed` (or `step.pending` /
  `step.unconfirmed`) after.
- **Fail closed on ambiguity.** Unsafe interrupted calls are never blindly retried; the model
  receives an enriched `Unconfirmed` result and reconciles via a verification read. Any path that
  ends or abandons a run, or aborts an execute pass on `replay_diverged`, first marks every unsafe
  in-flight step (`step.started` with no result) `step.unconfirmed`, in the same atomic append.
- **Additive versioning.** Readers ignore unknown fields. Records are never deleted or mutated
  (except the Journal's own offset/lease bookkeeping). Compaction is a record, not a truncation.

### Explicit non-goals

- Sub-agents, agent graphs, multi-agent orchestration, or workflow DAG engines.
- Scheduling/cron inside the core (Scheduler is a host port; no timers in `drive()`).
- Memory/RAG pipelines, vector stores, embeddings.
- UI presence, multiplayer live steering, presence/typing indicators.
- Long-lived stateful workspace/container sandboxes. A persistent filesystem must be exposed as a
  normal tool behind `tools.call` (with `replay: "unsafe"` or verified idempotency keys).
- Authentication/authorization providers and secret storage (adapters supply `Principal` and
  credentials; the core only checks `required_scope` on approvals).
- Sub-500 ms full-duplex voice loops; deterministic workflow engines.
- Provider-specific prompt/response features beyond the OpenRouter/OpenAI chat-completions wire
  shape (store raw wire JSON for audit; ignore extra response fields).

---

## 2. Data model conventions

- **Version and type.** Every journal record, input, outcome, client stream event, model event and
  sandbox result has `v: 1` and a literal `type` discriminator. Embedded value objects
  (`Principal`, `ToolPolicy`, `ArtifactRef`, `ExecBudget`, wire models, etc.) are plain frozen
  objects without `v`/`type`.
- **Unknown fields.** A reader MUST ignore unknown object members and MUST NOT reject them. This
  is required for rolling upgrades across versions. Unknown members are not preserved when a value
  is written again, so a hash or idempotency payload computed after a round trip through an older
  reader can differ from the original.
- **Timestamps.** RFC 3339 UTC strings ending in `Z`, e.g. `2026-12-23T00:14:02Z`. `Clock.now()`
  returns an instant in UTC; the core formats it to this string. Writers emit
  `YYYY-MM-DDTHH:MM:SS[.ffffff]Z`: the fractional part is present only when the instant has a
  non-zero sub-second part. For `Pending.wake_at` a reader accepts any RFC 3339 offset and
  normalises to UTC (§5.4). Timestamps are not hashed, except inside the idempotency payload
  (§5.13).
- **Offsets.** 0-based, contiguous per session. A record returned by `Journal.read` carries its
  `offset`. `tail_offset` is the next free offset.
- **Step keys.** Host tool calls get deterministic keys `{run_id}.t{turn}.c{n}`:
  `turn` is the 0-based LLM turn index within the run; `n` is the 0-based sequential
  `tools.call` index across all execute passes in that LLM turn. Only `tools.call` consumes a
  step number; discovery host calls do not. A call consumes its number even when nothing is
  journaled for it (unknown or unavailable tool, invalid arguments), so each execute pass
  records the next free number on its `execute.result` (`next_step_index`) and a later pass of
  the turn continues from the highest one, never below the count of steps already journaled.
- **Ids.** §2.9 says which id formats are normative.
- **Run.** A run starts with a `user.message` record and ends with `turn.done` or
  `turn.failed`. `run_id` (on records) groups one run. Approval/delay/deadline resumes continue
  the same run.
- **LLM steps.** Each LLM call in a run is at turn `t` and has `generation_id` from `IdGen`;
  retries of the same turn get a new `generation_id` and increment `attempt`.

### 2.1 Value objects

| Object | Fields | Notes |
|---|---|---|
| `Principal` | `tenant_id, actor_id, scopes[]` | External identity (tools, audit, correlation). Journaled, **never** streamed to clients. It carries no credentials, and a stored copy does not authorize anything by itself (§5.8). |
| `ToolPolicy` | `replay: "safe" or "unsafe" (default "unsafe"), approval: "none" or "required" (default "none"), required_scope: str? ` | Orthogonal replay and approval flags. |
| `ToolSpec` | `name, description, input_schema, policy, verify_with?, reconcile_note?` | Registry metadata. `verify_with`/`reconcile_note` enrich `Unconfirmed`. `name` must match the safe identifier rule (§2.8). |
| `SkillSpec` | `name, description, content` | Markdown SOP loaded via `skills.load`. `name` must match the safe identifier rule (§2.8). |
| `Manifest` | `tools: ToolSpec[], skills: SkillSpec[]` | Announced capability snapshot. |
| `ManifestDiff` | added/removed/changed tool and skill names | Computed by canonical-comparing specs by name. |
| `ArtifactRef` | `artifact_id, mime_type, size_bytes, sha256` | Opaque reference into `ArtifactStore`. |
| `ExecBudget` | `max_llm_turns=8, max_tool_calls_per_turn=16, max_cost_usd=1.0, restart_limit=3, max_wakeups=3, max_deadline_continuations=8, max_output_bytes=32768` | Explicit input to `drive()`. Limits apply per **run**; counters survive compaction (§5.3). |
| `RunCounters` | `llm_turns, cost_usd, delay_parks, attempts{turn: n}, deadline_pauses` | Cumulative per-run budget counters checkpointed at compaction. |
| `Usage` | `prompt_tokens, completion_tokens, total_tokens, cost?` | From OpenRouter response usage. |
| `ChatMessage` | `role, content?, tool_calls?, tool_call_id?, name?` | OpenAI wire message. |
| `ToolCall` | `id, type="function", function{name, arguments}` | `arguments` is a JSON-encoded string. Model-supplied `id`s are normalized to unique non-empty ids (§5.9). |
| `ChatRequest` / `ChatResponse` | wire chat body / choices + usage | Single static tool `execute` in `tools`. |

### 2.2 Tool return signals

Tool handler result may be any JSON value, an `ArtifactRef`, or:

- `Pending { status: "pending", wake_at, note? }` — tool asks to park and retry at `wake_at`.
- `Unconfirmed { status: "unconfirmed", correlation_id, verify_with?, reconcile_note? }` — kernel
  result; `correlation_id` equals the call's `step_key`.

Other kernel-generated JSON results returned to the script/model:

- `{ "status": "rejected", "call_id": ..., "reason": ... }` — approval rejected or expired.
- `ReplayDiverged { status: "replay_diverged", step_key, tool?, detail?, unconfirmed: [Unconfirmed] }`.
- `WaitLimitExceeded { status: "wait_limit_exceeded", note? }`.
- `{ "status": "error", "code": "restart_limit_exceeded" | "max_tool_calls_per_turn" | "unknown_tool" | "tool_unavailable" | "invalid_arguments" | "invalid_result" | "invalid_output", ... }`.

### 2.3 Inputs (`Input` union)

| `type` | Fields | Meaning |
|---|---|---|
| `user.message` | `principal, text, attachments[], message_id?` | Starts a run; supersedes any active park. `message_id` is an optional caller dedupe key for at-least-once delivery (§5.2). |
| `approval.decision` | `call_id, approved, approver, reason?` | Human decision; `approver` checked against `required_scope`. |
| `resume.delay` | `wake_id` | Host wakeup for a delay/deadline park (also expires approval parks). |
| `cancel` | `principal?, reason?` | Cooperative cancel for a parked or open run. |

Inputs carry no audit marks: the core sets `sanitized`/`raw_sha256` on the journaled record (§2.8),
and a caller-supplied value is an ignored unknown field.

### 2.4 Outcomes (`Outcome` union)

| `type` | Fields | Meaning |
|---|---|---|
| `turn.done` | `session_id?, stop_reason: "assistant" or "budget_exhausted" or "cancelled"` | Run finished. |
| `turn.parked` | `reason: "approval" or "delay" or "deadline", wake_id, wake_at?, call_id?, session_id?` | Parked, zero compute held. |
| `turn.failed` | `error, code?, session_id?` | Fatal error; no retry. |
| `session.busy` | `session_id?, reason?` | Lease held / CAS race / concurrent input; retry later. |
| `noop` | `session_id?, reason?, park_reason?, wake_id?, wake_at?` | Stale or irrelevant input; nothing appended. The last three name the active park (§5.2). |
| `input.rejected` | `code, error, session_id?` | Input refused; nothing appended, session unchanged. `code="forbidden"` (§5.7); an HTTP edge answers 403. |

`TurnParked`: for `approval`, `call_id` is set and `wake_at` equals `expires_at`; for `delay`,
`wake_at` is when to call `ResumeDelay(wake_id)`; for `deadline`, `wake_at` is `None`.

### 2.5 Journal records (`JournalRecord` union)

All records also have optional `offset`, `ts` and `run_id`.

| `type` | Fields | Semantics |
|---|---|---|
| `session.created` | `session_id, manifest, system_prompt, principal?, model?, agent_id?` | First record. Freezes identity, initial announced manifest, system prompt. |
| `user.message` | `principal, text, attachments[], message_id?, session_id?, sanitized?, raw_sha256?` | Accepted user input. `session_id` names the session the run started in (§5.8 fork). |
| `runtime.update` | `diff: ManifestDiff, announced_manifest, rendered_text` | Append-only capability delta announced to the model. |
| `llm.request` | `generation_id, request, turn, attempt, message_count, messages_sha256, audit?` | Written before calling the model. `request` holds the wire request without its messages (model, settings, tool definitions). `message_count` and `messages_sha256` (§4 canonical JSON, SHA-256) describe the full message list sent; `audit` is an `ArtifactRef` to the full request when request auditing is on (§5.3). |
| `llm.response` | `generation_id, response (raw wire JSON), usage?, cost_usd, model?, finish_reason?, sanitized?, raw_sha256?` | Raw wire audit plus usage/cost. |
| `assistant.message` | `generation_id?, text, tool_calls[]` | Normalized assistant output. |
| `step.started` | `step_key, tool, args_hash, attempt, pass_id?` | Intent-first record before tool dispatch. |
| `step.completed` | `step_key, result?, artifact?, pass_id?, sanitized?, raw_sha256?` | Tool result JSON, or an ArtifactRef when spilled/returned. |
| `step.pending` | `step_key, tool, wake_at, note?, attempt, pass_id?, sanitized?, raw_sha256?` | Tool returned `Pending`; retried after `wake.consumed`. |
| `step.unconfirmed` | `step_key, tool, args_hash, unconfirmed, reason?, pass_id?` | Unsafe outcome unknown; fail closed with enriched result. `pass_id` is the tool-call id (`tc{seq}`, §5.9) of the `execute` call that made the step, as on the other `step.*` records and `tool.parked`. |
| `tool.parked` | `call_id, step_key, tool, args, state_blob (base64 str, "" if none), expires_at?, required_scope?, wake_id, stdout, pass_id?, sanitized?, raw_sha256?` | Approval gate with optional sandbox snapshot. `stdout` is what the call printed before the park. |
| `approval.decided` | `call_id, decision (approved/rejected), decided_at, approver?, reason?, sanitized?, raw_sha256?` | `approver=None` only for system auto-expiry (`reason="expired"`). |
| `approval.superseded` | `call_id, reason` | Pending approval abandoned by new input/cancel. |
| `turn.parked` | `reason (approval/delay), wake_id, wake_at?, call_id?` | Park fence record. |
| `turn.paused` | `reason="deadline", wake_id, deadline_at?` | Graceful deadline preemption fence. |
| `wake.consumed` | `wake_id, reason?` | Accepted delay/deadline wake (or retirement of a wake). |
| `turn.done` | `stop_reason` | Run terminal record. |
| `turn.failed` | `error, code?, sanitized?, raw_sha256?` | Run terminal failure record. |
| `cancel.requested` | `principal?, reason?, sanitized?, raw_sha256?` | Cooperative cancel flag. |
| `compaction` | `anchor_version, compacted_up_to_offset, summary_messages[], manifest_snapshot, run_counters?, recent_message_ids[], open_run_message_id, open_run_principal, open_run_session_id?, open_run_approval_call_id?, open_run_wake_id?, system_prompt, next_call_seq` | Summary anchor; rows are never deleted. `anchor_version` is `2` (§5.8). `open_run_principal` is the `Principal` of the open run's `user.message`, `null` when there is no open run. `open_run_message_id` is the `message_id` of the `user.message` that started the open run; it is present and `null` when there is no open run or that message had no id. `run_counters` carries the open run's budget counters across the anchor; `recent_message_ids` carries the bounded horizon of accepted `message_id`s so at-least-once dedupe survives compaction. `system_prompt` is the session's frozen prompt and `next_call_seq` the number of the next tool-call id. The three `open_run_*` identifiers are the open run's origin session, latest approval park and latest wake, when it has them. |
| `execute.result` | `tool_call_id, content, status, artifact?, next_step_index?, sanitized?, raw_sha256?` | Exact tool-result string fed back to the model for an execute call. `next_step_index` is the step number after the pass's last `tools.call` (§2), null when no pass ran. |

### 2.6 Client stream events (`ClientStreamEvent` union)

Client-safe only. Never include raw wire JSON, sandbox `state_blob`, internal `step.completed`
results, `Principal`, or tool errors' internals.

| `type` | Fields |
|---|---|
| `text.delta` | `generation_id, delta` |
| `generation.aborted` | `generation_id, reason?` |
| `tool.started` | `step_key, tool` |
| `tool.completed` | `step_key, tool, status (ok/error/unconfirmed), call_id?` |
| `tool.parked` | `call_id, step_key, tool, wake_id, expires_at?` |
| `approval.requested` | `call_id, step_key, tool, args, required_scope?, expires_at?, wake_id?` |
| `turn.done` | `stop_reason` |
| `turn.parked` | `reason (approval/delay/deadline), wake_id, wake_at?, call_id?` |
| `turn.failed` | `error, code?` |

Stream events carry an optional `offset` assigned by the outbox. Clients resume from
`StreamPage.next_offset`; `up_to_date=true` means caught up for now, `closed=true` means no future
events will ever be appended (not used in this version; always `false` from reference adapters).

### 2.7 Sandbox results and control signals

`SandboxResult = Completed(output, stdout, new_state_blob) | Parked(pending_call, state_blob) |
Failed(error, stdout, state_blob)`. A state blob is an opaque byte string in memory and standard
base64 (RFC 4648 §4, with padding) text in `tool.parked`. Its content is private to the sandbox
implementation (§3.3).

Two host-side control signals cross the bridge boundary. Each is raised as an exception or the
language's equivalent non-local exit; the names below identify the signal and are not types a port
must define:

- `ParkExecutionError(pending_call)` — raised by `HostBridge.call` when a tool needs approval.
  The sandbox adapter MUST catch it at the host-call boundary (never deliver to script code),
  snapshot if supported, and return `Parked(pending_call, state_blob)`.
- `AbortPassError(reason, payload?)` — raised to stop a pass immediately: `delay_park`,
  `unconfirmed`, `replay_diverged`, `lease_lost`, tool-call budget exceeded. Adapters MUST NOT let
  script code catch it; it should propagate out of `execute()` (or, if impossible, return
  `Failed(error="abort:<reason>")`).

### 2.8 Safe text and identifiers

Every text field that carries identity or configuration (ids, names, principals, tool and
skill descriptions, the system prompt) is a **safe string**: NUL (U+0000) and lone surrogates
are rejected when a contract value is decoded or constructed. The edge adapter maps invalid input
to HTTP 400, and `drive()` also validates its `session_id` argument this way. The canonical JSON
encoder rejects the same characters. `spec/schema.json` can express the NUL rule but not the
lone-surrogate rule, which implementations enforce at the decode layer and
`spec/conformance/schema_cases.json` pins.

Tool and skill names are **identifiers**: the whole name matches the ASCII pattern
`^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$`, where `$` is the end of the string (a trailing newline does
not match). `ToolSpec`/`SkillSpec`
validation enforces this at registration, and `<runtime-update>` rendering additionally XML-escapes
every name and description (defense in depth for manifests read from older journals).

**Untrusted content** (user text, decision and cancel reasons, model replies and errors,
sandbox output and errors, tool arguments, results and notes) is **sanitized**, never
rejected, by the core where it enters, so no client or adapter has to do it. The one
replacement rule, applied to every string and object key:

1. U+0000 becomes U+FFFD.
2. A surrogate code unit (U+D800–U+DFFF) that is not part of a high-then-low pair becomes
   U+FFFD, one for one. A high-then-low pair is the character it encodes.
3. Nothing else changes.

If two keys of one object become equal, the later one wins. Hashes (`args_hash`,
`messages_sha256`), dedupe and replay all use the sanitized text. A record holding text the
rule changed carries `sanitized: true` and `raw_sha256`, an audit digest of the value as
received; its format is not part of replay. For a model reply the mark is on `llm.response`.

**Value boundary.** Values from scripts, tools and sandboxes must be JSON values: null,
boolean, finite number, string, array or object (structured values in their JSON form, §2.10), nested
at most 128 levels. No other type is converted (dates, identifiers and sets are rejected).
Strings and keys are sanitized. Anything else never reaches the journal and
never makes `drive()` raise:

| Untrusted value | Result |
|---|---|
| `tools.call` arguments | The script receives `{"status":"error","code":"invalid_arguments","tool","detail"}`; nothing is journaled or dispatched. |
| Handler return, `replay == "safe"` | `step.completed` with `{"status":"error","code":"invalid_result","step_key","detail"}` (stream `tool.completed(status="error")`). |
| Handler return, `replay == "unsafe"` | The effect may have happened: `step.unconfirmed(reason="invalid_result: <detail>")` with the usual `Unconfirmed`; the pass aborts. |
| `Completed.output` | `execute.result` with `{"status":"error","code":"invalid_output","detail","stdout"}`, `status="error"`. |

`detail` names the offending type and its path (for example `set at $.items[0]`).

### 2.9 Identifiers

Normative formats (other implementations rely on them when reading a journal):

- **Step key** `{run_id}.t{turn}.c{n}`: `turn` and `n` are decimal integers without padding
  (§2). It is stored in `step.*` and `tool.parked` records and is the
  `Unconfirmed.correlation_id` and the `ToolContext.correlation_id` of the call. A reader MUST NOT recover `run_id` by parsing a step key. It may
  take `n` from the text after the last `.c`.
- **Tool-call id** `tc{seq}` (§5.9): the decimal `seq` is zero-padded to a minimum width of 7
  digits (`tc0000000`); a larger `seq` is written with more digits and no truncation.
- **Fixed reason and code strings** used in this document (`reason="expired"`, `code="forbidden"`
  and so on) are exact.

Implementation-defined (opaque to every reader): `session_id` (chosen by the caller),
`run_id`, `wake_id`, `call_id`, `generation_id` (from `IdGen.new_id(kind)`), `message_id`
(caller-chosen dedupe key), `artifact_id`, and the `idempotency_key` of an append. An id is a safe
string (§2.8) and is never parsed. `IdGen` MUST NOT return a `run_id` containing `.`, because
step-key prefixes `{run_id}.t{turn}` would then be ambiguous between runs (`a` and `a.t0`).
The reference generator returns `{kind}-{32 lowercase hex digits of a random UUID}` (a counter
`{kind}-{n}` in tests), which contains no `.`.
The `idempotency_key` MUST be a pure function of the session, the expected offset, the lease
token and the logical action, so retries of one ambiguous commit get the same key and a worker
with another lease token never does (§5.1, §5.11). Two implementations sharing one store must
not compete for one session.

### 2.10 Optional values, wire JSON and hash inputs

JSON `null` and an absent member are different values in canonical JSON, so every hash input is
fixed here.

- **Stored form.** Journal records, stream events, outcomes, sandbox results and every structured
  value this document names (`ToolSpec`, `ArtifactRef`, `Unconfirmed`, ...) are written with their
  full field set: a field that has no value is written as `null`, and a defaulted field is written
  with its default. This is also the form canonicalized for the idempotency payload (§5.13), for
  `ToolSpec`/`SkillSpec` equality in manifest diffs (§5.3 step A) and for results handed to a
  script (`tools.search`, `tools.describe`, an `ArtifactRef`).
  A reader accepts a member that is absent where the stored form has `null`.
- **Wire form.** Values that go to or come from the model provider (`ChatRequest`, `ChatMessage`,
  `ToolCall`, the request body, `llm.request.request`) are written with `null` members omitted
  at every depth. `messages_sha256` is the SHA-256 (§4) of the array of messages in this form,
  and `llm.request.request` is the request in this form without its `messages` member.
- **`args_hash`** covers `{"tool": tool, "args": args}` (§4) with the sanitized (§2.8) tool name
  and arguments exactly as the script supplied them; `null` members inside `args` are kept.
- **`raw_sha256`** is an audit digest of the unsanitized value. Its input format is
  implementation-defined and plays no part in replay or in any other hash.

---

## 3. Traits (ports)

### 3.1 `Journal`

Durable append-only log with fenced lease, CAS, idempotency, transactional outbox and fork.

- `acquire_lease(session_id, ttl_s, now) -> LeaseToken`: creates the session record if absent;
  returns a token unless another unexpired lease is held (else `LeaseError`). The lease is a
  field of the session record itself, never a separate lock service or advisory lock. TTL in
  `drive()` is the seconds from `now` to `deadline_at` (floored at 0) plus 5.
- `append(session_id, expected_offset, lease_token, idempotency_key, records, stream_events?) ->
  AppendResult`: in **one transaction**: check lease token matches and is unexpired; check
  idempotency key (same payload returns stored `AppendResult(replayed=true)`; different payload
  raises `IdempotentReplayError`); check `tail_offset == expected_offset` (else `ConflictError`);
  assign offsets; insert records and stream events (outbox) with consecutive per-stream offsets;
  advance tail; commit. `records` may be empty only when `stream_events` is non-empty.
- `release_lease(session_id, lease_token)`: releases only if token is current; stale tokens raise
  `LeaseError` (callers treat release errors as benign).
- `read(session_id, from_offset=0) -> JournalRead(records, tail_offset)`.
- `fork(source, at_offset, new_session_id)`: new session inherits source records with
  `offset < at_offset` by pointer (no row copies); its tail starts at `at_offset`. Raises
  `ConflictError` if the target exists or `at_offset` is out of range. Inherited compactions
  remain visible. A fork starts with no active waits: the core closes an inherited open run
  before acting on the fork's first input (§5.8).
- `read_from_latest_compaction(session_id) -> Rehydration(compaction?, records, tail_offset)`:
  latest `CompactionRecord` with `offset < tail`; `records` are those with
  `offset > compaction.offset` (all records if none). O(tail) rehydration.
- `read_stream(session_id, offset, limit=100) -> StreamPage`: outbox reader.

Errors: `ConflictError`, `LeaseError`, `IdempotentReplayError`. These name error kinds; a port
maps each to its own error type.

### 3.2 `StreamSink`

Read-only in the core design: `read(stream_id, offset) -> StreamPage(events, next_offset,
up_to_date, closed)`. There is **no** fire-and-forget publish: stream events are written through
`Journal.append(stream_events=...)` in the same transaction as journal records (transactional
outbox), eliminating journal/stream split-brain. Stream id is `session_id` in this version.

### 3.3 `Sandbox`, `SandboxSession`, `HostBridge`

- `Sandbox.supports_snapshot: bool`.
- `Sandbox.open(context: SandboxContext) -> SandboxSession`: a scoped session that is closed
  after use; context carries `session_id`, `host_functions` (logical names) and `ExecLimits`.
  Sessions are disposable; no script state may survive `close()` or leak across opens.
- `SandboxSession.execute(code, bridge, state_blob=None) -> SandboxResult`.
- `HostBridge.call(fn_name, args) -> JSON value` — every host call crosses here; calls are strictly
  sequential in this version (no concurrent fan-out inside replayable scripts).

**Snapshot vs replay.** With a sandbox that supports snapshots (`supports_snapshot=true`), approval parking snapshots
at the host call and resume executes from the snapshot. With `supports_snapshot=false`, resume
replays the script from line 1 and the bridge serves cached completed steps by `step_key`
(verifying tool + `args_hash`; mismatch → `replay_diverged`).

**Host functions** (logical names in `DEFAULT_HOST_FUNCTIONS`; adapters translate script syntax
into `bridge.call(logical_name, args)`):

| Name | `args` | Result |
|---|---|---|
| `tools.call` | `{"name": string, "args": object}` | Journaled tool result (below). |
| `tools.search` | `{"query": string}` | Matching ToolSpecs (sorted by name); not journaled. |
| `tools.describe` | `{"name": string}` | ToolSpec or error object; not journaled. |
| `skills.load` | `{"name": string}` | SkillSpec (content) or error object; not journaled. |
| `artifacts.read` | `{"artifact_id": string}` | UTF-8 string if decodable, else `{"encoding":"base64","data":...}`. |

Only `tools.call` is journaled, policy-checked, counted and given a step_key.

#### CodeMode sandbox

A sandbox runs the script of an `execute` call. Whatever language it runs, it MUST guarantee:

1. **Deterministic replay.** Running the same script again, with the same results served by the
   bridge for the same calls, makes the same host calls (same function, same arguments) in the
   same order. A script that diverges from the journal ends the pass with `replay_diverged`
   (§5.4). So the clock a script sees is frozen or absent, and its randomness is seeded from the
   session or absent.
2. **No ambient I/O.** A script reaches the outside world only through the host functions above.
   It has no filesystem, network, environment or process access.
3. **JSON-only results.** The script result and every host-call result are JSON values (§2.8);
   anything else is rejected at the value boundary.
4. **Statelessness.** Nothing survives between passes except through the journal or a
   `state_blob`. Each pass starts from a fresh interpreter.
5. **Sequential host calls** (above), and delivery of `ParkExecutionError` and `AbortPassError`
   only to the host, never to script code (§2.7).

Limits (time, memory, depth, output size) are implementation-defined.

The script language is implementation-defined for each deployment. The Python reference runs a
Python subset (`examples/iris-py/CODEMODE.md`). Because the model writes the script, the
`execute` tool description MUST state the language and the host functions to the model. That
description is part of the frozen prefix (§1), so two deployments with different languages or
descriptions are not prompt-compatible.

**`state_blob`.** A `state_blob` is private to the sandbox implementation that wrote it. An
implementation that cannot decode a blob MUST NOT resume from it. It SHOULD treat the blob as
absent and replay the pass from the start, served by the cached steps (§5.2 "Otherwise"); it MAY
instead return `Failed` for the pass. Either way no tool is dispatched twice. The Python
reference returns `Failed`.

**Journal interchange.** Record shapes, ids, hashes and the step-key and replay rules are
normative so a journal written by one implementation can be continued by another. That works
only if both use the same script language, the same tool registry (names, arguments, and
policies) and the same prompt configuration. Without that, replay ends in `replay_diverged` or
the model sees an unfamiliar conversation.

### 3.4 `ModelClient`

`complete(request: ChatRequest) -> ModelResult(raw_request, raw_response, response, events,
cost_usd?)`. Must send exactly the request's wire form (§2.10: `null` members omitted) as the
body (transport headers are free), never stream directly to clients, and return text deltas as
`ModelEvent` (`model.text_delta`, `model.generation_aborted`) so the loop stamps
`generation_id` and commits stream events atomically. Failures raise `ModelCallError` carrying
any raw payloads, partial events and `retryable`.

### 3.5 `ToolRegistry`, `ToolHandler`, `ArtifactStore`

- `ToolRegistry`: `manifest()`, `get_tool(name)`, `get_handler(name)`, `search_tools(query)`,
  `list_skills()`, `get_skill(name)`. May change between turns.
- `ToolHandler = (args: JSON object, ctx: ToolContext) -> JSON value | Pending | ArtifactRef`;
  `ToolContext(principal, correlation_id=step_key, session_id?)`.
- `ArtifactStore`: `put(bytes, mime_type) -> ArtifactRef`, `get(artifact_id) -> bytes`.

### 3.6 Seams

- `Clock.now() -> instant` (UTC).
- `IdGen.new_id(kind) -> str` with kinds `"session" | "run" | "wake" | "call" | "generation"`.
- `Scheduler.schedule_wake(session_id, wake_id, wake_at)`: host adapter arms a persistent wakeup
  when `TurnParked(reason="delay")` is returned. The host MUST likewise arrange a continuation
  (`ResumeDelay(wake_id)`), as soon as possible, for every `TurnParked(reason="deadline")`.
  The first of that continuation or a redelivery of the run's message wins; the other is a
  `NoOp`. Stale wakes are harmless (fenced by wake_id). `IdGen` MUST never repeat a `wake` id.
- **Wake liveness** (host obligation). The host MUST keep a wake scheduled for every active
  `delay` or `deadline` park, with bounded retries and dead-lettering. Arming the same
  `wake_id` again MUST be harmless. A host MUST NOT count an existing timer as armed if that
  timer may already have fired. Whenever an outcome reports
  an active `delay` or `deadline` park (`TurnParked`, or a `NoOp` carrying it, §5.2) the
  host MUST ensure its wake is scheduled. A failure to schedule MUST be reported, and a wake
  delivery that hits one counts as retryable. Committing a park and scheduling its wake are not atomic: a worker
  dying in that gap is recovered only by a redelivered message or a repeated wake reaching
  the session, which re-reports the park. A core or host is not required to sweep for parks
  with no wake.
- **Host liveness contract** (an obligation on the host/adapter, not a guarantee of the core
  state machine). For every delay or deadline continuation the host MUST retry delivery of
  `ResumeDelay(wake_id)` with backoff while the attempt is busy or retryable: session busy, a
  transient storage error, a scheduling failure, or a worker that died before returning an
  outcome. Retrying ends when the turn reaches a terminal state or an external wait (approval
  or delay park). Retries MUST be bounded and exhausted deliveries dead-lettered, so a poison
  input cannot retry forever. Repeated delivery is safe because of wake fencing and the
  recovery rule in §5.2.
- `Summarizer.summarize(messages: array of ChatMessage) -> array of ChatMessage`: wire-valid summary
  messages (system/user/assistant only, no tool_calls/tool messages, non-empty content).

---

## 4. Canonical JSON and hashing

iris uses an RFC 8785/JCS-style canonical JSON profile (verified by
`spec/conformance/canonical.json`). It differs from RFC 8785 in the number rule (rule 3).

1. **Objects.** Keys are sorted by comparing their **UTF-16 code unit** sequences. There is no
   whitespace; the separators are `,` and `:`. (A character outside the BMP sorts by its
   surrogate pair, so `U+10000` sorts before `U+E000`.)
2. **Strings.** The text is `"`, the escaped characters, `"`, written as UTF-8. Exactly these
   are escaped: `"` as `\"`, `\` as `\\`, U+0008 `\b`, U+0009 `\t`, U+000A `\n`, U+000C `\f`,
   U+000D `\r`, and every other character below U+0020 as `\u00XX` with two lowercase hex
   digits. Nothing else is escaped: not `/`, not U+007F (DEL), not U+2028/U+2029, and not any
   non-ASCII character.
3. **Numbers.**
   - A value with an integer type is written exactly, in base 10, with no leading zeros, no
     `+`, no fraction and no exponent, at any magnitude (`9007199254740993`, or a 40-digit
     number). It MUST NOT pass through binary floating point. Integer zero is `0`.
   - A decoder reading JSON text keeps a numeral with no fraction and no exponent as an exact
     integer. A numeral with a fraction or an exponent (`1.0`, `1e2`) is an IEEE-754 double.
   - A double is written like ECMAScript `Number::toString`, from the shortest digits that
     round-trip: `1.0 → "1"`, `-0.0 → "0"`, `2.5 → "2.5"`, `1e-7 → "1e-7"`,
     `0.000001 → "0.000001"`, `1e20 → "100000000000000000000"`, `1e21 → "1e+21"`. An integral
     double is written without fraction, so `1` and `1.0` hash alike. Past 2^53 an integer and
     the double of the same mathematical value can differ (`9223372036854775808` against
     `9223372036854775808.0`, which is written `9223372036854776000`); the type decides.
   - NaN, Infinity and -Infinity are rejected, as is a numeral that overflows a double
     (`1e999`).
4. **Arrays** preserve order. Only JSON values (null, boolean, number, string, array, object
   with string keys) and the structured values of §2.10 (in their stored form) are accepted.
   Anything else is rejected.
5. **Unsafe text.** A string or object key containing NUL (`\u0000`) or a lone surrogate is
   rejected: such text cannot be stored by common journal backends or encoded as UTF-8.
   Untrusted model/tool text is sanitized before it is canonicalized (§2.8). The rejection is an
   error of the "invalid argument" kind.

`sha256_hex(value) = sha256(utf8(canonical_json(value)))`, as lowercase hex.

`args_hash(tool, args) = sha256_hex({"tool": tool, "args": args})`.

`spec/conformance/canonical.json` holds `vectors` (value or JSON text, expected canonical text and
digest) and `reject` (inputs that must fail). Vectors whose number text matters give `input` as
JSON text, which a runner must decode with exact integers.

`sha256_hex(value) = sha256(utf8(canonical_json(value)))`.

`args_hash(tool, args) = sha256_hex({"tool": tool, "args": args})`.

---

## 5. `drive()` state machine

```
drive(session_id, input, deps, budget, deadline_at) -> Outcome
```

`deps` bundles the ports (`journal, sandbox, registry, model, artifacts, clock, ids, summarizer,
system_prompt, model_config, approval_ttl_s`). `deadline_at` is an instant in UTC.
Each invocation is one synchronous step; it never sleeps and never waits for a human.

### 5.1 Entry, lease and rehydration

1. `now = clock.now()`; `token = journal.acquire_lease(session_id, ttl_s, now)` where
   `ttl_s = max(seconds from now to deadline_at, 0) + 5`. On `LeaseError` return
   `SessionBusy(reason="lease_held")`.
2. In a `finally`, release the lease (ignore `LeaseError`).
3. Load `Rehydration = journal.read_from_latest_compaction(session_id)`; derive session state
   from `compaction` (if any: `announced_manifest = compaction.manifest_snapshot`, baseline
   messages = `compaction.summary_messages`) plus `records`:
   - `announced_manifest`: last of `session.created.manifest`, `runtime.update.announced_manifest`.
   - open run: latest `run_id` without a following `turn.done`/`turn.failed`. A compaction
     anchor is written mid-run and its `run_id` names the open run even if nothing follows it.
   - active park: determine from the latest park record (`turn.parked` / `turn.paused`) that has
     not been cleared by a later `wake.consumed`, `approval.decided`, `approval.superseded`,
     `user.message`, `cancel.requested`, `turn.done` or `turn.failed`.
   - open-run budget counters: start from `compaction.run_counters`, then add one LLM turn per `llm.request`, its `cost_usd`
     per `llm.response` (negative costs clamp to 0; non-finite costs count as the full budget),
     one delay park per `turn.parked(reason="delay")`, and the highest `attempt` per turn.
   - frozen values: the system prompt (`session.created.system_prompt`) and the tool-call
     counter are session-wide. A compaction anchor carries both (`system_prompt`,
     `next_call_seq`); nothing behind the anchor is ever read, and the currently configured
     prompt is never substituted.
4. Any `ConflictError`, `LeaseError` or `IdempotentReplayError` during appends returns
   `SessionBusy`; nothing is left half-committed because every commit is atomic.
5. Append calls use deterministic `idempotency_key` values derived from
   **session/offset/lease token/action**, so retries of an ambiguous commit dedupe while a
   stale worker whose lease was fenced can never have its append deduped against the new
   worker's commit. A fenced replay of a `step.started` append aborts the pass as
   `SessionBusy(reason="lease_lost")` without dispatching the step.

### 5.2 Input dispatch

**`NoOp` and the active park.** Every `NoOp` returned while the session has an active park
carries it: `park_reason` (`approval`, `delay` or `deadline`), `wake_id` and `wake_at` (null
for `deadline`; the expiry for `approval`). Without an active park all three are null.
`reason` still says why the input was ignored.

**Empty session (no records).** A session with a compaction anchor is not empty, even when no
record follows the anchor. Only `UserMessage` is accepted: in one atomic append write
`session.created(session_id, manifest=registry.manifest(), system_prompt=deps.system_prompt,
principal=principal, model=deps.model_config.model, agent_id=...)` and `user.message`, then start
a new run (`run_id = ids.new_id("run")`). Other inputs return `NoOp(reason="unknown_session")`
with no append.

**Existing session, `UserMessage`:**
- If active park is `approval`: append `approval.superseded(call_id, reason="user_message")`
  (fences the pending call so it can never execute later).
- If active park is `delay` or `deadline`: retire the wake (append `wake.consumed(wake_id,
  reason="superseded")`); stale `ResumeDelay` becomes `NoOp`.
- Append `user.message` with a fresh `run_id` and start a new run (abandon rule, §1).
- At-least-once delivery needs `message_id`: a message without one always starts a new run, even
  if identical to the open run's. Callers needing redelivery safety MUST supply it. When one is
  supplied and a `user.message` with that id was already accepted, append nothing for it. If its
  run is still open mid-pass (no terminal record and no active park, i.e. the worker crashed), the
  redelivered message resumes that run; if the run is paused at a `deadline`, the redelivered
  message resumes it like a crashed run, under the session lease: first append
  `wake.consumed(wake_id, reason="deadline")` (as `ResumeDelay` does, so a scheduled continuation
  for that `wake_id` becomes a stale `NoOp`), then continue; completed steps are never
  re-dispatched (`step_key`). If the run is terminal or parked for `approval` or `delay`, return
  `NoOp(reason="duplicate_message")`: only the matching `ApprovalDecision`, the approval-expiry
  wake or the delay's `wake_id` advances it. A resumed run whose final (tool-free) assistant
  message is already journaled is closed with `turn.done` without another model call. A `step_key`
  never gets a second `tool.parked` while its first is undecided. Accepted ids survive compaction:
  each `compaction` anchor carries the most recent ids (`recent_message_ids`, a bounded horizon
  defaulting to 256 and configurable via `DriveDeps.message_id_horizon`), so a redelivery whose
  `user.message` is no longer in the rehydrated tail is still a NoOp. An id older than the horizon
  may be processed again. Only the anchor's `open_run_message_id` resumes a run whose
  `user.message` is behind the anchor, under the rules above; any other accepted id, including a
  previous run's, is a `NoOp(duplicate_message)`.

**Existing session, `ResumeDelay(wake_id)`:**
- Acts on the active park when that park is `delay`, `deadline`, or an expired `approval` and
  its `wake_id` matches. A wake whose approval park was already cleared by a committed
  decision recovers that decided call instead (same rule as the redelivered
  `ApprovalDecision`).
- **Repeated wake (crash recovery).** A delay or deadline `wake_id` that was already consumed
  resumes the run only when all hold: (a) its park belongs to the open run; (b) that park is
  the run's most recent park or pause (`approval`, `delay` or `deadline`), even if the record
  is behind a compaction anchor; (c) the run is open and not parked (the worker died). Nothing
  is appended for the repeat (no second `wake.consumed`), and completed steps are never
  re-dispatched.
- Otherwise return `NoOp(reason="stale_wake")` (no append).
- `delay` park: if `now < wake_at - 2s` (early wake tolerance 2 seconds), return the same
  `TurnParked(reason="delay", wake_id, wake_at)` without appending (re-park). Otherwise append
  `wake.consumed(wake_id, reason="delay")` and resume the parked run's execute pass.
- `deadline` park: append `wake.consumed(wake_id, reason="deadline")` and resume the run under
  the new invocation's `deadline_at`/`budget`.
- `approval` park with `now >= expires_at`: append `approval.decided(call_id, decision=
  "rejected", approver=None, reason="expired", decided_at=now)` and resume with the rejection
  result. Before expiry return the same `TurnParked(reason="approval", ...)` unchanged.

**Existing session, `ApprovalDecision(call_id, approved, approver, reason?)`:**
- A decision acts only on its own approval (`call_id`). It never resumes a `deadline` or
  `delay` park and is not a generic resume.
- **Redelivered decision (crash recovery).** It acts only if the run is open and not parked,
  `approval.decided` exists, and `call_id` is the call of that run's latest approval park (an
  anchor names it in `open_run_approval_call_id`). A decision for an earlier park or another
  run never changes anything. It then resumes the run exactly as the first delivery would
  have: the execute pass is re-entered (§5.4), an approved call that has not started is
  dispatched once, completed steps are not re-dispatched, an interrupted `unsafe` step
  becomes `step.unconfirmed`, the script continues and the run loop goes on. Recovery never
  closes the run by itself. Otherwise `NoOp(reason="stale_approval")`.
- A decision or wake acts only for the open run: an approval whose run was superseded or
  finished is never dispatched.
- If active park is not an `approval` for `call_id`: `NoOp(reason="stale_approval")`.
- If expired (`now >= expires_at`): append `approval.decided(decision="rejected",
  approver=None, reason="expired")`; resume the run (the tool call resolves as rejected).
- Else authorize (§5.7).
- Append `approval.decided(call_id, approver=approver, decision="approved" if approved else
  "rejected", decided_at=now, reason=reason)` and resume the parked run's execute pass.

**Existing session, `Cancel`:**
- If idle (no open run and no active park): `NoOp(reason="idle")`.
- Else append `cancel.requested(principal, reason)` (abandon rule, §1); if an approval park is
  active append `approval.superseded(call_id, reason="cancel")`; if delay/deadline park is active
  append `wake.consumed(wake_id, reason="cancel")`; then append `turn.done(stop_reason="cancelled")`
  (+ stream `turn.done`), return `TurnDone(stop_reason="cancelled")`.

A wake whose approval park was cleared by a committed decision follows the redelivered
decision rule above.

**Resuming a parked execute pass.** The loop re-enters the execute pass for the `execute`
tool call identified by the active park (the assistant message's tool call has no
`execute.result` yet). It uses:
- Snapshot: when `sandbox.supports_snapshot` and the `state_blob` of the call's most recent
  decided park is non-empty, decode base64 into `state_blob` for `session.execute()`. This
  holds for every later pass of that call (after a delay or a crash too). The script continues
  at the parked call, so the bridge takes its cursor from that park's `step_key` (§5.4), and
  `stdout` printed before the park (`tool.parked.stdout`) is prepended to the pass's output.
- Otherwise `state_blob=None`: replay from line 1 with cached step results.

For an approved call, the bridge executes the approved step (no second approval). For a
rejected/expired call, the bridge returns the rejection JSON to the script without dispatching.

### 5.3 Run loop

A run alternates **LLM turns** and **execute passes**. Before each LLM call and each execute
pass (and before each retry dispatch):

- **Cancel check:** if the current run already contains `cancel.requested`, append
  `turn.done(stop_reason="cancelled")` + stream `turn.done`, return `TurnDone`.
- **Deadline check:** if `now >= deadline_at` and the run's `deadline_pauses` counter is
  already `>= budget.max_deadline_continuations`, do not pause again: append
  `turn.failed(error="deadline_continuations_exceeded", code="deadline_continuations_exceeded")`
  + stream `turn.failed` and return `TurnFailed`. `deadline_pauses` counts consecutive
  `turn.paused` records without progress: it is reset to 0 by `llm.response`,
  `step.completed`, `step.unconfirmed`, `step.pending` and `execute.result`, starts at 0
  for a new run and is carried in `RunCounters` across compaction.
  Otherwise, if `now >= deadline_at`, append `turn.paused(reason="deadline",
  wake_id=ids.new_id("wake"), deadline_at=deadline_at as a timestamp (§2))` + stream
  `turn.parked(reason="deadline", wake_id)`, return `TurnParked(reason="deadline", wake_id,
  wake_at=None)`. Work done so far is durable; resuming replays from the journal.
- **Budget checks** (turn and cost budgets gate model calls only; an execute pass already
  authorised by a model reply runs under the sandbox and execution limits):
  - LLM turns: let `t` and `cost` be the current run's cumulative counters (§5.1 step 3:
    anchor checkpoint + tail, so compaction never resets them). If `t >= budget.max_llm_turns`
    or `cost >= budget.max_cost_usd`, append `turn.done(stop_reason="budget_exhausted")` +
    stream `turn.done`, return `TurnDone(stop_reason="budget_exhausted")`. A call's cost is
    known only after it returns, so a run can overshoot `max_cost_usd` by at most one model
    call. A response cost that is negative counts as 0; NaN/infinity counts as the full budget.
  - Host calls: each execute pass allows at most `budget.max_tool_calls_per_turn` `tools.call`
    invocations; exceeding it aborts the pass with an error execute.result (see 5.6).

#### Step A — Runtime update (before each LLM call)

Compute `current = registry.manifest()`. Diff against `announced_manifest` by name and canonical
spec equality:
- removed = names in announced but not current; added = names in current but not announced;
  changed = names in both whose canonical ToolSpec/SkillSpec differs.

If the diff is non-empty:

1. Render `rendered_text` (deterministic, append-only, e.g. a `<runtime-update>` block with
   `<tools added="..." removed="..." changed="..."/>` and `<skills .../>` plus one-line
   descriptions for added/changed items; exact formatting is delegated to `manifest.py` but must
   be stable canonical-input → stable output).
2. Append `runtime.update(diff, announced_manifest=current, rendered_text)` (one atomic append).
3. `announced_manifest = current`. Projection renders `rendered_text` as an appended
   `role="user"` delta message at its journal position (never mutates the system prompt or prior
   messages; never uses a mid-thread `system` role).

#### Step B — LLM call

1. Build `ChatRequest` with frozen prefix: system prompt from `session.created.system_prompt`,
   `tools=[execute ToolDef]`, plus projected messages (5.9) including any pending runtime update.
2. `t` is one past the last turn that got a response, or the same turn on a retry. When a
   compaction anchor hides every earlier request, `t` continues after the turns counted in
   `run_counters.attempts`, so step keys are never reused.
   `generation_id = ids.new_id("generation")`; `attempt =` highest attempt recorded for
   this run and turn (from the counters) + 1. If `attempt > budget.restart_limit` (same step
   key `{run_id}.t{t}.llm`), append `turn.failed(error="restart_limit_exceeded",
   code="restart_limit_exceeded")` + stream `turn.failed`, return `TurnFailed`.
3. Append `llm.request(generation_id, request, turn=t, attempt=attempt, message_count,
   messages_sha256, audit?)` **before** dispatch. `request` is the wire request without
   `messages`; `message_count` is the length of the message list and `messages_sha256` the
   SHA-256 of the canonical JSON of the whole list. Messages are not stored again: the list is
   the projection (§5.9) of the records preceding this one, so it can be rebuilt from the
   journal and checked against the hash, and the record's size does not grow with history.
   Full-request audit is a host setting, off by default. When on, the canonical JSON of the
   whole wire request is stored in the `ArtifactStore` first and `audit` refers to it; a failed
   store fails the invocation as a failed output spill does (nothing is appended and the model
   is not called).
4. Call `model.complete(request)`.
   - On `ModelCallError`: append (records may be empty) stream `generation.aborted(
     generation_id, reason=message)`. If `error.retryable` and `attempt < restart_limit`, retry
     this LLM turn (new `generation_id`, attempt+1). Otherwise append `turn.failed(error=message,
     code="llm_error")` + stream `turn.failed`, return `TurnFailed`.
   - On success: `ModelTextDelta` events become `text.delta`; `ModelGenerationAborted` becomes
     `generation.aborted`. Append in one atomic commit: `llm.response(generation_id,
     response=raw_response, usage=response.usage, cost_usd=cost, model=response.model,
     finish_reason=...)`, `assistant.message(generation_id, text, tool_calls)`, and the stream
     events. `cost` = `ModelResult.cost_usd` if set else `usage.cost` else `0.0`.
5. If `assistant.message.tool_calls` is empty: append `turn.done(stop_reason="assistant")` +
   stream `turn.done`, return `TurnDone(stop_reason="assistant")`.
6. Otherwise process each tool call in order. Only `execute` is valid:
   - Unknown tool name: append `execute.result(tool_call_id, content=canonical_json({"status":"error",
     "code":"unknown_tool", "tool": <the called name>}), status="error")`.
   - `execute` arguments are a JSON object `{"code": "<script source>"}` in the deployment's
     script language (§3.3). Invalid JSON/shape:
     append `execute.result(..., status="error")` with `code="invalid_arguments"`.
   - The `code` string is sanitized (§2.8) before it runs.
   - Valid `execute`: run an execute pass (5.4–5.6) for that tool call. Multiple tool calls in
     one assistant message are processed sequentially; the host-call counter `n` continues across
     them within the same LLM turn.
7. After all tool calls have an `execute.result`, loop to the next LLM turn.

#### Step C — Execute pass lifecycle

1. Check cancel and deadline (above). Turn and cost budgets do not apply to a pass.
2. Open a sandbox session with `SandboxContext(session_id, host_functions=<the five names of
   §3.3>, limits=...)`, call `execute(code, bridge, state_blob)` on it, and close it.
   - `state_blob` is the snapshot decoded from `tool.parked.state_blob` when resuming an
     approval park on a snapshot sandbox; otherwise `None`.
   - `ParkExecutionError` escaping a non-conforming adapter is treated as
     `Parked(exc.pending_call, state_blob=None)`.
   - `AbortPassError` is handled by `reason` (5.6).
   - `Completed(output, stdout, _)`: if `output` is not a JSON value, apply the value boundary
     (§2.8). Otherwise build the model-facing envelope
     `envelope = canonical_json({"output": output, "stdout": stdout})` (UTF-8 JSON text).
     If the UTF-8 byte length of `envelope` is at most `budget.max_output_bytes`: append
     `execute.result(tool_call_id, content=envelope, status="ok")`.
     Else spill: `ref = artifacts.put(envelope bytes, "application/json")`; preview =
     first 1024 characters of `envelope`; `content = canonical_json({"truncated": true,
     "artifact": ref, "original_bytes": n, "preview": preview})`; append
     `execute.result(tool_call_id, content=content, status="ok", artifact=ref)`. Continue the
     run loop.
   - `Failed(error, stdout, _)`: the content is
     `canonical_json({"status":"error","error":error,"stdout":stdout})`, `status="error"`,
     capped and spilled exactly like a `Completed` envelope; continue the run loop (the model
     sees the error).
   - `Parked(pending_call, state_blob)`: approval parking (5.7).
3. After a normal `Completed` pass (not failed/parked): verify replay completeness — every
   journaled step_key of this execute call, from the pass's starting cursor on (§5.4), must have
   been visited by the bridge in this pass. If the script skipped an earlier journaled step, fail closed: write execute.result with
   `ReplayDiverged` (status `"replay_diverged"`), continue the run loop.

### 5.4 Host bridge: `tools.call` step resolution

**Step cursor `n`.** A pass that starts at line 1 begins after every number consumed by the
turn's other execute calls: past every step record of theirs (`step.started`, `step.pending`,
`step.unconfirmed`, `tool.parked`, `step.completed`) and at least the highest
`execute.result.next_step_index` of the turn. A missing or null `next_step_index` (older
records) is ignored. Replaying the same execute call starts at the same number, so a number
consumed before a crash is met again as that same step and never given to another call. A pass
resumed from a snapshot takes `n` from the parked call's `step_key`: the parked call is `n`
and the next call is `n+1`, whatever unknown, invalid or completed calls came before it.
Those earlier steps count as already visited.

All host calls are sequential. For `fn_name != "tools.call"`, serve directly from the registry /
artifact store (pure reads, not journaled). For `fn_name == "tools.call"`:

```
args = {"name": tool_name, "args": tool_args}
step_key = "{run_id}.t{turn}.c{n}"   # n increments for every tools.call in this turn
args_hash = args_hash(tool_name, tool_args)  # canonical; see section 4
```

Look up records for `step_key` in the current run/turn. Every `step.started` of the key, with
or without a result, MUST match the recomputed tool and `args_hash`; otherwise fail closed
`replay_diverged` (raise `AbortPassError`) without dispatching. Then act in this order:

1. **Completed** (`step.completed` exists): return the latest cached result, or the `artifact`
   reference as a JSON object if `artifact` is set.
2. **Unconfirmed** (`step.unconfirmed` exists): raise `AbortPassError("unconfirmed",
   payload=unconfirmed)` (never re-dispatch).
3. **Pending** (`step.pending` exists; for an `unsafe` tool, a `step.started` after the latest
   `step.pending` means the retry itself was interrupted and rule 4 applies):
   - If a `wake.consumed(reason="delay")` for a delay park recorded after `step.pending`
     follows it: that wake fired (a deadline or unrelated wake never does); retry
     dispatch as the attempt after the highest one already journaled for the step (`step.pending`
     or a `step.started` left by a crashed retry), subject to `restart_limit`: if exceeded, append
     `step.completed(result={"status":"error","code":"restart_limit_exceeded",...})` and return
     it. Otherwise append new `step.started(attempt)` before dispatch.
   - Otherwise: raise `AbortPassError("delay_park", payload={"step_key", "wake_at", "note"})`
     without dispatching (idempotent re-park after a crash).
4. **Interrupted in-flight** (`step.started` exists with no completion/pending/unconfirmed):
   - `attempts = number of step.started records for step_key` (plus pending attempts).
   - `replay == "safe"`: if `attempts >= budget.restart_limit`, append
     `step.completed(result={"status":"error","code":"restart_limit_exceeded",...})` and return
     it. Otherwise append a new `step.started(attempt=attempts+1)` + stream `tool.started` and
     dispatch.
   - `replay == "unsafe"` (default): append `step.unconfirmed(step_key, tool, args_hash,
     Unconfirmed(correlation_id=step_key, verify_with=spec.verify_with,
     reconcile_note=spec.reconcile_note), reason="worker_interrupted")` + stream
     `tool.completed(status="unconfirmed")`; raise `AbortPassError("unconfirmed",
     payload=unconfirmed)`. Never re-dispatch.
5. **Parked / fresh** (no step record, or only `tool.parked` for `step_key`):
   - Resolve `ToolSpec` and handler; unknown tool or missing handler returns an error JSON
     without journaling `step.started`.
   - If `policy.approval == "required"`: look for `tool.parked` for `step_key`.
     - No parked record yet (fresh call): raise `ParkExecutionError(PendingHostCall(
       fn="tools.call", args={"name": tool_name, "args": tool_args}, step_key=step_key))`.
     - Parked record exists with an `approval.decided`:
       - `approved`: verify `tool.parked.tool/args` match the replayed call (mismatch →
         `replay_diverged`), then dispatch as a fresh step (`step.started(attempt=1)` before
         dispatch; policy approval is already satisfied for this step_key).
       - `rejected`: return `{"status":"rejected","call_id":call_id,"reason":...}` without
         dispatch and without `step.started`.
     - Parked record exists with no decision: if `now >= expires_at`, loop resolves expiry first
       (5.7); otherwise raise `ParkExecutionError` again with the parked args.
   - Fresh dispatch (`approval == "none"` or approved):
     1. Append `step.started(step_key=step_key, tool=tool_name, args_hash=args_hash,
        attempt=attempt)` + stream `tool.started` **before** calling the handler.
     2. Call `handler(tool_args, ToolContext(principal, correlation_id=step_key,
        session_id=session_id))`.
     Before every retry dispatch the deadline is checked again (§5.3); past it, the pass
     pauses and nothing is dispatched.
     3. Interpret the return:
        - `Pending(wake_at, note)`: `wake_at` is normalised to UTC (without a timezone it is
          read as UTC). If it cannot be parsed, journal `step.completed` with
          `{"status":"error","code":"invalid_wake_at","step_key"}` and return it. Else if
          `budget.max_wakeups` delay parks are already recorded in
          this run, do not park: append `step.completed(result=WaitLimitExceeded(note))` + stream
          `tool.completed(status="ok")` and return that JSON. Otherwise append
          `step.pending(step_key, tool, wake_at, note, attempt)` and raise
          `AbortPassError("delay_park", payload={"step_key", "wake_at", "note"})`.
        - `ArtifactRef`: append `step.completed(step_key, artifact=ref)` + stream
          `tool.completed(status="ok")`; return the reference as a JSON object (§2.10 stored form).
        - Anything that is not a JSON value: apply the value boundary (§2.8).
        - Any other JSON value: append `step.completed(step_key, result=value)` + stream
          `tool.completed(status="ok")`; return value.
        - Exception: `replay == "unsafe"` → append `step.unconfirmed(..., reason=
          "tool_exception")` + stream `tool.completed(status="unconfirmed")`, raise
          `AbortPassError("unconfirmed", payload=unconfirmed)`. `replay == "safe"` → retry
          dispatch (new `step.started(attempt+1)`) while `attempt < restart_limit`, else append
          `step.completed(result={"status":"error","code":"restart_limit_exceeded",...})` +
          stream `tool.completed(status="error")` and return the error JSON.

### 5.5 Replay rules summary

| Journal state for `step_key` | Tool policy | Action |
|---|---|---|
| `step.completed` | any | Return cached result after verifying tool + args_hash; mismatch → `replay_diverged`. |
| `step.unconfirmed` | any | Abort pass with the stored Unconfirmed; never re-dispatch. |
| `step.pending` + later `wake.consumed` | any | Retry dispatch as attempt+1 (restart_limit bounded). |
| `step.pending`, then `step.started` with no result (crash in the retry) | `unsafe` | Append `step.unconfirmed`; abort pass with enriched `Unconfirmed`. |
| `step.pending` without `wake.consumed` | any | Re-park (`delay_park`) without dispatch. |
| `step.started` only (crash) | `safe` | Re-execute as attempt+1; at restart_limit return restart_limit error. |
| `step.started` only (crash) | `unsafe` | Append `step.unconfirmed`; abort pass with enriched `Unconfirmed`. |
| `tool.parked`, approved | any | Dispatch as a normal journaled step. |
| `tool.parked`, rejected/expired | any | Return rejection JSON to script; no dispatch. |
| none | `approval="required"` | Park for approval (`ParkExecutionError`). |
| none | `approval="none"` | Dispatch with `step.started` first. |

`Unconfirmed = {"status":"unconfirmed","correlation_id":step_key,"verify_with":spec.verify_with,
"reconcile_note":spec.reconcile_note}`. The correlation id is passed to tools as
`ToolContext.correlation_id` so observability-capable tools can stamp it into external backends
and verification reads can trace it.

### 5.6 Handling `AbortPassError` in the execute loop

- `reason="delay_park"`: allocate `wake_id = ids.new_id("wake")`; append in one commit
  `turn.parked(reason="delay", wake_id, wake_at)` + stream `turn.parked(reason="delay",
  wake_id, wake_at)`; return `TurnParked(reason="delay", wake_id, wake_at)`. (The
  `step.pending` record was already committed by the bridge.)
- `reason="unconfirmed"`: append `execute.result(tool_call_id, content=canonical_json(
  payload), status="unconfirmed")`; continue the run loop so the LLM can verify.
- `reason="replay_diverged"`: append `execute.result(tool_call_id, content=canonical_json(
  ReplayDiverged(...)), status="replay_diverged")`; continue the run loop. `unconfirmed` lists the
  pass's unconfirmed steps, those marked by this abort (§1) included.
- Tool-call budget exceeded: append `execute.result(tool_call_id, content=canonical_json({"status":
  "error","code":"max_tool_calls_per_turn"}), status="error")`; continue the run loop.

### 5.7 Parking, approval and wake fencing

**Approval park** (`SandboxResult.Parked`):
1. Determine the pending tool call from `pending_call`: `tool = args["name"]`, `tool_args =
   args["args"]`, validated against `ToolSpec` (missing spec → `AbortPassError("replay_diverged")`).
2. `call_id = ids.new_id("call")`; `wake_id = ids.new_id("wake")`; `expires_at = now +
   approval_ttl_s` (host config; default 24 h if unset).
3. `state_blob_b64` = standard base64 (RFC 4648 §4, padded) of `state_blob`, or `""` if there is
   none.
4. In one atomic append write `tool.parked(call_id, step_key, tool, tool_args, state_blob_b64,
   expires_at, required_scope, wake_id, stdout)` and `turn.parked(reason="approval", wake_id,
   wake_at=expires_at, call_id)`, plus stream events `tool.parked`, `approval.requested`
   (with args + required_scope + expires_at) and `turn.parked(reason="approval", wake_id,
   wake_at=expires_at, call_id)`.
5. Return `TurnParked(reason="approval", wake_id, wake_at=expires_at, call_id)`.

**Wake fencing.** Every park and pause gets a fresh, unique `wake_id` that is never reused by a
later pause (re-announcing the same undecided approval keeps its id: it is the same wait).
`ResumeDelay` and `ApprovalDecision` inputs are accepted only if they match the currently
active park, or recover a crashed resume under the rules of §5.2; otherwise they return `NoOp`
with no append. A replayed wake of an earlier pause never attaches to a newer wait. Stale host
timers or queued wakes are therefore harmless. Early delay wakes (< wake_at − 2 s)
re-park without appending. `max_wakeups` bounds delay parks per run; approval/deadline parks do
not consume it. Deadline pauses are bounded separately by `max_deadline_continuations`
(consecutive pauses without progress, §5.3).

**Approval expiry.** An approval park is expired when `now >= expires_at`. Expiry is resolved
when an `ApprovalDecision`, `ResumeDelay` for its wake_id, or a resume path encounters it:
append `approval.decided(call_id, decision="rejected", approver=None, reason="expired",
decided_at=now)` and resume the pass; the bridge returns the rejection JSON. Expired approvals
never execute. A `UserMessage` or `Cancel` while parked simply supersedes the approval.

**Authorization.** A set `required_scope` must be present in `approver.scopes`; otherwise append
nothing and return `InputRejected(code="forbidden", error="approver lacks required scope",
session_id)`. The session stays parked and a later valid decision resumes it.

### 5.8 Compaction and rehydration

- `CompactionRecord.run_counters` checkpoints the open run's budget counters on the anchor.
- The anchor (`anchor_version` 2) carries everything a reader needs from before it, so no
  input ever reads records behind the latest anchor.
- `CompactionRecord` is appended as a normal record at offset `C`, normally with
  `compacted_up_to_offset = C - 1`. It summarizes all records with
  `offset <= compacted_up_to_offset`.
- `recent_message_ids` carries the accepted `user.message` ids past the anchor (bounded by
  `DriveDeps.message_id_horizon`) so delivery dedupe is not lost when the tail is rehydrated.
- `open_run_principal` preserves the open run's caller identity past the anchor: tools receive
  it as `ToolContext.principal`. It is identity only, for tools, audit and correlation. It
  holds no token, secret or expiry and does not authorize by itself: approval scope checks use
  the deciding input's `approver`, and any credential, expiry or revocation check MUST run
  against current state at dispatch.
- A reader MUST fail explicitly, appending nothing, when the latest anchor's `anchor_version`
  is missing or not `2`, or lacks a field that version requires. Anchors are not migrated.
- **Fork.** A fork inherits no active wait. If its open run started in another session
  (`user.message.session_id`, or `open_run_session_id` on an anchor), the fork's first input
  closes it in one append before anything else: `approval.superseded` and `wake.consumed`
  with reason `fork_parent_in_flight`, an `execute.result` for every unanswered execute call
  (`status="error"`, content `{"status":"superseded","code":"forked_in_flight","detail",
  "in_flight":[{step_key, tool}]}`; an unconfirmed step's entry adds its `Unconfirmed`
  fields), then `turn.failed(error="fork_closed_inherited_run",
  code="fork_closed_inherited_run")` (+ stream `turn.failed`).
  The input is then handled against the closed run: nothing of the parent's is executed on the
  fork, and the status does not say any effect was rolled back. A redelivered `message_id`
  of the inherited run is a duplicate `NoOp`, so a fork cannot replay a crashed run; send a
  new message instead.
- Rows are **never deleted or updated**. `fork()` and audit rely on the full log.
- Within one drive, once an anchor is appended the projection starts at that anchor (the
  anchor's summary stands in for everything before it), so later turns do not re-walk
  compacted-away history; each drive therefore projects the history at most once per turn
  window instead of once per record.
- Rehydration loads `Rehydration` from `Journal.read_from_latest_compaction`: start from
  `summary_messages` + `manifest_snapshot` and replay only records with `offset >
  compaction.offset`.
- The trigger policy is pluggable (e.g. a token threshold); `Summarizer` produces the wire-valid
  `summary_messages`. In-drive compaction runs under the drive's lease.
- A compactor outside `drive()` MUST NOT hold the session lease while `Summarizer.summarize()` runs.
  It reads, summarizes, then takes a brief lease and appends the anchor with `expected_offset` set
  to the tail it read. If the lease is held or the tail moved, it retries from a fresh read a
  bounded number of times or gives up, which is harmless.
- After compaction, the next runtime diff compares against `manifest_snapshot` (unless a later
  `runtime.update` exists in the tail).
- Forked sessions inherit compactions in their prefix; a fork at `at_offset` sees only
  compactions with `offset < at_offset`.

### 5.9 Projection to wire messages (invariants)

`project_to_messages(rehydration, records)` is a pure function that must always produce a
wire-valid OpenRouter request:

1. First message: `role="system"` with the frozen session system prompt. Next the static
   single `execute` tool definition (frozen for the session's lifetime).
2. If compacted: prepend `summary_messages` after the system message.
3. Map records to messages in order:
   - `user.message` → `user` message with `text` (non-empty; placeholder if empty).
   - `runtime.update` → `user` message whose content is `rendered_text` (never a mid-thread
     `system` message).
   - `assistant.message` → `assistant` message with non-empty `text` content and/or
     `tool_calls`; if text is empty and tool_calls exist, `content` is omitted/None; never an
     empty-string content assistant message without tool_calls.
   - `execute.result` → `tool` message with matching `tool_call_id` and its `content`.
4. Every assistant `tool_call` must be immediately followed by exactly one matching `tool`
   message. Dangling calls (crash/cancel/deadline/superseded approval) are closed with a
   synthetic non-empty tool result: `{"status":"interrupted"}` normally, `{"status":"superseded"}`
   when the call was approval-superseded, or the stored `Unconfirmed` JSON for
   `step.unconfirmed`. Extra orphan tool messages are dropped.
5. No empty content blocks/messages. Consecutive same-role messages are allowed (OpenRouter
   providers merge them); roles never alternate illegally around tool results.
6. Entire (compacted) conversation history is projected so the model sees prior user turns.
   Tool call ids are stable across projection. Model-supplied tool-call ids are opaque and
   may be empty or repeated, so none is journaled on `assistant.message`: each call is given
   `tc{seq:07d}`, where `seq` is a per-session counter starting at 0 that advances once per
   journaled tool call and is carried across compaction by `next_call_seq`. Ids are therefore
   unique without reading history (the width rule is in §2.9); the model's own ids remain in
   `llm.response`. Records from
   other sources may still repeat an id, so projection pairs occurrence N of an id with the
   Nth `execute.result` for it in journal order and synthesizes a result for a dangling call.
   A dangling call takes only its own `step.unconfirmed` (same `pass_id`; a record without
   `pass_id` only when the assistant message has a single call).

### 5.10 Artifact storage and output cap

- `execute` output envelope is capped at `budget.max_output_bytes` (default 32768 bytes). Larger
  envelopes are stored in `ArtifactStore` and replaced by an `execute.result` whose content is a
  small JSON preview containing an `ArtifactRef`; the script/model can fetch full content via the
  `artifacts.read` host function.
- Tools may return `ArtifactRef` directly; `step.completed.artifact` records it.
- Artifact bytes are content-addressed and immutable; `ArtifactRef.sha256` is the lowercase hex
  SHA-256 of the stored bytes.

### 5.11 Lease, CAS and serverless concurrency

- Every invocation holds a fenced session lease for its duration; every append passes both
  `expected_offset` and `lease_token`. Two concurrent invocations for the same session cannot both
  execute: the second gets `LeaseError` at `acquire_lease` (or `ConflictError` on CAS) →
  `SessionBusy`. The host edge may queue or return 409/429.
- Leases are fields of the session record with an expiry, never advisory locks or held connections (safe under
  connection pooling in transaction mode).
- An implementation must not share a live storage connection across processes.
- A worker that freezes past its TTL loses the lease: its later appends fail with `LeaseError`
  and cannot corrupt state. Idempotency keys include the lease token, so a stale worker's
  append can never be answered as a replay of the new lease holder's commit; a replayed
  `step.started` aborts the pass (`SessionBusy(reason="lease_lost")`) instead of
  re-dispatching an unsafe tool.

### 5.12 Client streaming (outbox)

Stream events are committed atomically inside `Journal.append`. Mapping of core milestones to
stream events:

| Commit | Client stream events |
|---|---|
| `llm.response` (+ `assistant.message`) | `text.delta` per model delta (with `generation_id`), `generation.aborted` for aborted model events |
| LLM failure retry/terminal | `generation.aborted` / `turn.failed` |
| `step.started` | `tool.started` |
| `step.completed` / `step.unconfirmed` | `tool.completed` (`status` ok/error/unconfirmed) |
| `tool.parked` + `turn.parked(approval)` | `tool.parked`, `approval.requested`, `turn.parked` |
| `turn.parked(delay)` / `turn.paused(deadline)` | `turn.parked` |
| `turn.done` / `turn.failed` | `turn.done` / `turn.failed` |

Clients resume via `StreamSink.read(stream_id, next_offset)`. Partial generations are discarded
by `generation_id` on `generation.aborted`. Private journal data never appears in stream events.

### 5.13 Journal backend semantics (shared contract)

All Journal implementations must agree on these points; the shared
contract suite enforces them:

- **Idempotency payload.** The dedupe payload is the canonical JSON of the object
  `{"records": [...], "stream_events": [...]}` only, each element in its stored form (§2.10) as
  the caller submitted it, before the journal assigns `offset` or fills `ts`. `expected_offset` and the lease token are not part of it, so an
  at-least-once retry after an ambiguous commit replays even if the caller recomputed the
  offset. Same key + identical payload returns the stored `AppendResult` with
  `replayed=True`; same key + different payload raises `IdempotentReplayError`.
- **Fork errors.** `fork()` raises `ConflictError` for an unknown source session, an
  out-of-range offset, or an existing target (the protocol's single fork failure type).
- **Fork stream.** A fork inherits journal history by pointer but **not** the outbox: its
  client stream starts at offset 0.
- **Stream-only appends.** An append with no records leaves `tail_offset` unchanged and only
  extends the outbox; several such appends at the same expected offset are legal and get
  consecutive stream offsets.
- **Stream page flags.** `StreamPage.up_to_date` is true when no further events are currently
  available, including when the returned page is exactly `limit` events long.
- **Lease TTL.** `ttl_s = 0` is accepted and yields an already-expired lease (a later append
  raises `LeaseError`); negative TTLs are rejected as an invalid argument.

---

## 6. Versioning and evolution

- Every tagged union member has `v: 1`. Adding optional fields is backward compatible because all
  readers ignore unknown members (§2) and new fields must be optional with defaults.
- Tightening validation, changing field meaning/type, or adding a new `type` discriminator value
  to an existing union is breaking: bump `v` (and schema major version) or introduce a new
  record/union type handled explicitly.
- `spec/schema.json` is generated from the reference models by
  `examples/iris-py/scripts/export_schema.py`; the reference's tests fail when the committed
  file is stale. Every tagged union member requires `type` and `v` on the wire. Names under
  `$defs` are informative; the wire `type` discriminator and member names are normative. Every
  `pattern` is valid in both ECMA-262 and Rust's `regex` syntax: it is anchored with `^...$`
  (`$` is end of input) and uses no lookahead. Safe strings exclude NUL by pattern; the
  lone-surrogate exclusion is the prose rule of §2.8, not a pattern.
  `spec/conformance/schema_cases.json` holds the values every port must accept or reject
  (`valid`), and where the schema alone differs, its own verdict (`schema_valid`).
- Conformance suites live in `spec/conformance/`, shared across ports; the runner contract is
  `spec/conformance/README.md`:
  - `canonical.json`: canonical JSON and hash vectors, and inputs that must be rejected (§4).
  - `schema_cases.json`: text and identifier constraints (§2.8).
  - `vectors.json`: `drive()` scenarios (journal in, input, expected outcome and records).
  - `journal.json`: the `Journal` contract (§3.1, §5.13).

---

## 7. Non-goals recap

Agents are defined by pure data: tools, skills, prompts, budgets. Sub-agents, cron/scheduling,
RAG/memory, UI presence, persistent workspace containers, provider-specific wire features and
control-plane auth are deliberately outside `iris.core`; implement them as tools behind
`HostBridge`, records, or host adapters.
