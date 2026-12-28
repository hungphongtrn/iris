# iris Specification

Version 0.5.0 (beta). Every record and event in this version carries wire-format version `v: 1`
(§6).

iris is a tiny, spec-first, serverless-first durable agent core. It consists of:

1. **Data-only contracts** (tagged JSON unions; see `spec/schema.json`) for journal records,
   inputs, outcomes, client stream events, model events, sandbox results and OpenAI/OpenRouter
   wire messages.
2. **Narrow traits (ports)**: `Journal`, `StreamSink`, `Sandbox` (+ `HostBridge`),
   `ModelClient`, `ArtifactStore`, plus seams `ToolRegistry`, `Clock`, `IdGen`,
   `Scheduler`, `Summarizer`.
3. **One pure state machine**: `drive(session_id, input, deps, budget, deadline_at) -> Outcome`.
   Each call is one bounded step (§5); it never owns timers and never imports database/HTTP/SDK
   code.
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
  arm wakeups and re-invoke `drive()` (§3.6).
- **Single static tool + frozen prefix.** Every LLM request declares exactly one tool,
  `execute` (CodeMode). The tools array and the `execute` description are frozen for the lifetime
  of a session, preserving upstream KV-cache prefixes. Tools and skills are discovered
  dynamically via host functions and announced in append-only `<runtime-update>` delta messages.
  The system prompt is frozen for a run and changes only between runs (§5.2). Each change costs
  one uncached request, so change it rarely and never put the time or a counter in it.
- **Intent-first journaling.** Every side effect (`tools.call`) is recorded as `step.started`
  with `tool` and `args_hash` *before* dispatch, then `step.completed` (or `step.pending` /
  `step.unconfirmed`) after.
- **Fail closed on ambiguity.** Unsafe interrupted calls are never blindly retried; the model
  receives an enriched `Unconfirmed` result and reconciles via a verification read. Any path that
  ends or abandons a run, or ends an execute pass with an error result (`replay_diverged`, a
  failed script, an exceeded tool-call limit), first marks every unsafe in-flight step
  (`step.started` with no result) `step.unconfirmed`, in the same atomic append as that result,
  and the error result lists them (§5.3 Step C, §5.6).
- **Additive versioning.** Readers ignore unknown fields. Records are never deleted or mutated
  (except the Journal's own offset/lease bookkeeping). Compaction is a record, not a truncation.

### Explicit non-goals

- Sub-agents, agent graphs, multi-agent orchestration, or workflow DAG engines.
- Scheduling/cron inside the core (Scheduler is a host port; no timers in `drive()`).
- Memory/RAG pipelines, vector stores, embeddings.
- UI presence, multiplayer live steering, presence/typing indicators.
- Managing the life of a sandbox or a computer. The **sandbox** runs the model's script and keeps
  nothing between passes except the snapshot (§3.3). A **computer**, a machine with files and
  commands, is a tool behind `tools.call` (with `replay: "unsafe"` or verified idempotency keys).
  When such a tool reports that a command finished, the files the command wrote MUST be durable:
  they survive losing the machine right after.
- A message queue. A busy session is answered `session.busy`; queueing is the host's.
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
  step number; discovery host calls do not. A call consumes its number whether or not it is
  dispatched, including a call answered with an error (unknown or unavailable tool, invalid
  arguments; §5.4). Each execute pass records the next free number on its `execute.result`
  (`next_step_index`). A later pass that starts at line 1 begins at the highest `next_step_index`
  of the turn or one past the highest step number journaled, whichever is greater (§5.4).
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
| `ToolPolicy` | `replay: "safe" or "unsafe" (default "unsafe"), approval: "none" or "required" (default "none"), required_scope: str? ` | Orthogonal replay and approval flags. `required_scope` is valid only with `approval="required"`: a policy with `approval="none"` and a `required_scope` is invalid and MUST be rejected when it is constructed or registered, because nothing would ever check the scope. |
| `ToolSpec` | `name, description, input_schema, policy, verify_with?, reconcile_note?` | Registry metadata. `verify_with`/`reconcile_note` enrich `Unconfirmed`. `name` must match the safe identifier rule (§2.8). |
| `SkillSpec` | `name, description, content` | Markdown SOP loaded via `skills.load`. `name` must match the safe identifier rule (§2.8). |
| `Manifest` | `tools: ToolSpec[], skills: SkillSpec[]` | Announced capability snapshot. |
| `ManifestDiff` | added/removed/changed tool and skill names | Computed by canonical-comparing specs by name. |
| `ArtifactRef` | `artifact_id, mime_type, size_bytes, sha256` | Opaque reference into `ArtifactStore`. The element type of `user.message.attachments`. |
| `ExecBudget` | `max_llm_turns=8, max_tool_calls_per_turn=16, max_cost_usd=1.0, restart_limit=3, max_wakeups=3, max_deadline_continuations=8, max_output_bytes=32768` | Explicit input to `drive()`. Limits apply per **run**; counters survive compaction (§5.3). The exception is `max_tool_calls_per_turn`: it limits the `tools.call`s of one `execute` call, across its resumes (§5.3). |
| `RunCounters` | `llm_turns, cost_usd, delay_parks, attempts{turn: n}, deadline_pauses` | Cumulative per-run budget counters checkpointed at compaction. |
| `Usage` | `prompt_tokens, completion_tokens, total_tokens, cost?, cached_tokens?` | From the provider's reported usage. `prompt_tokens` counts all input; `cached_tokens` is the part of it read from the provider's prompt cache, absent when the provider does not report it (never `0` as a stand-in). |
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
| `user.message` | `principal, text, attachments: ArtifactRef[], message_id?` | Starts a run; supersedes any active park. `message_id` is the caller's dedupe key for at-least-once delivery (§5.2); hosts always set it (§3.6). |
| `approval.decision` | `call_id, approved, approver, reason?` | Human decision; `approver` checked against the run's tenant and `required_scope` (§5.7). |
| `resume.delay` | `wake_id` | Host wakeup for the active park: ends a delay or deadline wait, or expires an approval. |
| `cancel` | `principal?, reason?, run_id?` | Cooperative cancel for a parked or open run. With `run_id`, only that run (§5.2). |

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
`wake_at` is when the delay ends; for `deadline`, `wake_at` is `None`. §3.6 says when the host
calls `ResumeDelay(wake_id)`.

### 2.5 Journal records (`JournalRecord` union)

All records also have optional `offset`, `ts` and `run_id`.

| `type` | Fields | Semantics |
|---|---|---|
| `session.created` | `session_id, manifest, system_prompt, principal?, model?, agent_id?` | First record. Freezes identity. Records the first announced manifest and system prompt. |
| `user.message` | `principal, text, attachments: ArtifactRef[], message_id?, session_id?, sanitized?, raw_sha256?` | Accepted user input. `attachments` are journal-only: never projected to the model (§5.9). `session_id` names the session the run started in (§5.8 fork). A writer MUST set it; the schema keeps it optional so that older records stay readable, and a reader falls back as §5.8 says. |
| `runtime.update` | `diff: ManifestDiff, announced_manifest, rendered_text, system_prompt?` | Append-only change: the capability delta announced to the model, and the new system prompt when it changed (§5.2). `rendered_text` is empty when the manifest did not change. |
| `llm.request` | `generation_id, request, turn, attempt, message_count, messages_sha256, audit?` | Written before calling the model. `request` holds the wire request without its messages (model, settings, tool definitions). `message_count` and `messages_sha256` (§4 canonical JSON, SHA-256) describe the full message list sent; `audit` is an `ArtifactRef` to the full request when request auditing is on (§5.3). |
| `llm.response` | `generation_id, response (raw wire JSON), usage?, cost_usd, model?, finish_reason?, sanitized?, raw_sha256?` | Raw wire audit plus usage/cost. `cost_usd` is finite and never negative: a reported cost is normalised before it is stored (§5.3 B.4). |
| `assistant.message` | `generation_id?, text, tool_calls[], interrupted: bool = false` | Normalized assistant output. `interrupted` marks the part of a reply that stood when the user interrupted the run (§5.3 Step B). |
| `step.started` | `step_key, tool, args_hash, attempt, pass_id?` | Intent-first record before tool dispatch. |
| `step.completed` | `step_key, result?, artifact?, result_artifact?, pass_id?, tool?, args_hash?, sanitized?, raw_sha256?` | Tool result JSON; `artifact` when the tool returned a reference; `result_artifact` when the core spilled a large result (§5.10). `tool` is set only on a call answered with an error without being dispatched (no `step.started`; §5.4): `args_hash` is then the call's hash, or null when its arguments were not a JSON value. |
| `step.pending` | `step_key, tool, wake_at, note?, attempt, pass_id?, sanitized?, raw_sha256?` | Tool returned `Pending`; retried after `wake.consumed`. |
| `step.unconfirmed` | `step_key, tool, args_hash, unconfirmed, reason?, pass_id?` | Unsafe outcome unknown; fail closed with enriched result. `pass_id` is the tool-call id (`tc{seq}`, §5.9) of the `execute` call that made the step, as on the other `step.*` records and `tool.parked`. |
| `tool.parked` | `call_id, step_key, tool, args, state_blob (base64 str, "" if none or spilled), state_artifact?, expires_at?, required_scope?, wake_id, stdout, pass_id?, sanitized?, raw_sha256?` | Approval gate with optional sandbox snapshot, inline or in `state_artifact` (§5.10). `stdout` is everything the `execute` call printed before the park, across its passes (§5.2). |
| `approval.decided` | `call_id, decision (approved/rejected), decided_at, approver?, reason?, sanitized?, raw_sha256?` | `approver=None` only for system auto-expiry (`reason="expired"`). |
| `approval.superseded` | `call_id, reason` | Pending approval abandoned by new input/cancel. |
| `turn.parked` | `reason (approval/delay), wake_id, wake_at?, call_id?` | Park fence record. |
| `turn.paused` | `reason="deadline", wake_id, deadline_at?` | Graceful deadline preemption fence. |
| `wake.consumed` | `wake_id, reason?` | Accepted delay/deadline wake (or retirement of a wake). |
| `turn.done` | `stop_reason` | Run terminal record. |
| `turn.failed` | `error, code?, sanitized?, raw_sha256?` | Run terminal failure record. |
| `cancel.requested` | `principal?, reason?, sanitized?, raw_sha256?` | The run was cancelled. `principal` and `reason` are null when the cancel flag ended it (§5.3). |
| `compaction` | `anchor_version, compacted_up_to_offset, summary_messages[], manifest_snapshot, run_counters?, recent_message_ids[], open_run_message_id, open_run_principal, open_run_session_id?, open_run_approval_call_id?, open_run_wake_id?, system_prompt, next_call_seq` | Summary anchor; rows are never deleted. `anchor_version` is `2` (§5.8). `open_run_principal` is the `Principal` of the open run's `user.message`, `null` when there is no open run. `open_run_message_id` is the `message_id` of the `user.message` that started the open run; it is present and `null` when there is no open run or that message had no id. `run_counters` carries the open run's budget counters across the anchor; `recent_message_ids` carries the bounded horizon of accepted `message_id`s so at-least-once dedupe survives compaction. `system_prompt` is the prompt in force and `next_call_seq` the number of the next tool-call id. The three `open_run_*` identifiers are the open run's origin session, latest approval park and latest wake, when it has them. `open_run_approval_call_id` is set only while that park's `execute` call has no `execute.result` (§5.2). |
| `execute.result` | `tool_call_id, content, status, artifact?, next_step_index?, sanitized?, raw_sha256?` | Exact tool-result string fed back to the model for an execute call, including the calls a cancel or a new message leaves unanswered (§5.2). `next_step_index` is the step number after the pass's last `tools.call` (§2), null when no pass ran. |

### 2.6 Client stream events (`ClientStreamEvent` union)

Client-safe only. Never include raw wire JSON, sandbox `state_blob`, internal `step.completed`
results, `Principal`, or tool errors' internals.

| `type` | Fields |
|---|---|
| `turn.started` | `run_id, message_id?, text, attachments: ArtifactRef[]` |
| `text.delta` | `generation_id, delta` |
| `generation.aborted` | `generation_id, reason?` |
| `tool.started` | `step_key, tool` |
| `tool.completed` | `step_key, tool, status (ok/error/unconfirmed), call_id?` |
| `tool.parked` | `call_id, step_key, tool, wake_id, expires_at?` |
| `approval.requested` | `call_id, step_key, tool, args, required_scope?, expires_at?, wake_id?` |
| `turn.done` | `stop_reason` |
| `turn.parked` | `reason (approval/delay/deadline), wake_id, wake_at?, call_id?` |
| `turn.failed` | `error, code?` |

`turn.started` announces the `user.message` that starts a run, with its sanitized `text`. It is
committed in the append that writes that record, after any other events of that append, and is not
repeated on redelivery. It also tells clients that an earlier open run is over. A message still
waiting in a host's queue has no event. `generation.aborted` tells clients to discard the text of
that generation (§5.12).

Stream events carry an optional `offset` assigned by the outbox. Clients resume from
`StreamPage.next_offset`; `up_to_date=true` means caught up for now, `closed=true` means no future
events will ever be appended (not used in this version; always `false` from reference adapters).
A position whose event was deleted is answered with `StreamPositionGoneError`, never with later
events (§5.13).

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
  `unconfirmed`, `replay_diverged`, `lease_lost`, `cancelled`, `deadline`, `artifact_failed`,
  tool-call budget exceeded. Adapters MUST NOT let script code catch it; it should propagate out of
  `execute()` (or, if impossible, return `Failed(error="abort:<reason>")`).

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

If two keys of one object become equal after this replacement, the entry whose **original** key
sorts greatest by UTF-16 code units (§4 rule 1) wins and the others are dropped, whatever order
the members arrived in. Hashes (`args_hash`,
`messages_sha256`), dedupe and replay all use the sanitized text. A record holding text the
rule changed carries `sanitized: true` and `raw_sha256`, an audit digest of the value as
received; its format is not part of replay. For a model reply the mark is on `llm.response`; an
interrupted reply (§5.3 Step B) has no `llm.response` and carries no mark.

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
  field of the session record itself, never a separate lock service or advisory lock. §5.1
  gives the TTL `drive()` asks for. A journal MAY grant the lease before `ttl_s` of the previous
  holder has passed when it can guarantee that the holder can no longer append (for example a host
  that runs one live instance per session, whose earlier instance is gone). That does not stop requests the dead
  holder already sent: `Unconfirmed` and tool-side deduplication (§5.11 rule 2) still apply.
- `append(session_id, expected_offset, lease_token, idempotency_key, records, stream_events?) ->
  AppendResult`: in **one transaction**: check lease token matches and is unexpired; check
  idempotency key (same payload returns stored `AppendResult(replayed=true)`; different payload
  raises `IdempotentReplayError`); check `tail_offset == expected_offset` (else `ConflictError`);
  assign offsets; insert records and stream events (outbox) with consecutive per-stream offsets;
  advance tail; commit. `records` may be empty only when `stream_events` is non-empty.
- `release_lease(session_id, lease_token)`: releases only if token is current; stale tokens raise
  `LeaseError` (callers treat release errors as benign).
- `read(session_id, from_offset=0) -> JournalRead(records, tail_offset)`.
- `fork(source, at_offset, new_session_id)`: the new session reads the source's records with
  `offset < at_offset` unchanged; later appends to either session are invisible to the other. Its
  tail starts at `at_offset` and its stream at 0. Whether rows are shared or copied is not fixed.
  Raises `ConflictError` if the target exists or `at_offset` is out of range. Inherited
  compactions remain visible. Cancel flags are not inherited. A fork starts with no active waits:
  the core closes an inherited open run when the fork accepts its first user message (§5.8).
- `read_from_latest_compaction(session_id) -> Rehydration(compaction?, records, tail_offset)`:
  latest `CompactionRecord` with `offset < tail`; `records` are those with
  `offset > compaction.offset` (all records if none). O(tail) rehydration.
- `read_stream(session_id, offset, limit=100) -> StreamPage`: outbox reader. Raises
  `StreamPositionGoneError(offset, earliest_offset)` when `offset` is before the earliest event
  still kept (§5.13).
- `request_cancel(session_id, run_id)`: durably sets the cancel flag of that run. One small write:
  it needs no lease, does not wait for the lease holder, and touches no record, offset, stream or
  lease. Idempotent. An unknown session or a run that is over: no effect (not an error, creates no
  session). The flag survives a dead worker and MAY be discarded once the run has ended. It is one
  flag per run, not a queue: nothing else can be put there.
- `cancel_requested(session_id, run_id) -> bool`: lease-free read of that flag.

Errors: `ConflictError`, `LeaseError`, `IdempotentReplayError`, `StreamPositionGoneError`. These
name error kinds; a port maps each to its own error type.

### 3.2 `StreamSink`

Read-only in the core design: `read(stream_id, offset) -> StreamPage(events, next_offset,
up_to_date, closed)`. There is **no** fire-and-forget publish: stream events are written through
`Journal.append(stream_events=...)` in the same transaction as journal records (transactional
outbox), eliminating journal/stream split-brain. Stream id is `session_id` in this version.
`read` raises `StreamPositionGoneError` in the same case as `read_stream` (§3.1).

### 3.3 `Sandbox`, `SandboxSession`, `HostBridge`

- `Sandbox.supports_snapshot: bool`.
- `Sandbox.open(context: SandboxContext) -> SandboxSession`: a scoped session that is closed
  after use; context carries `session_id`, `host_functions` (logical names), `ExecLimits` and an optional
  `deadline_at` (timestamp, §2). A session MUST NOT keep executing a pass past `deadline_at`; it
  shortens its wall-time limit to the time left before it, and ends the pass as `Failed` when it
  cannot finish in time.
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

`complete(request: ChatRequest, deadline_at?, on_text?, cancelled?) -> ModelResult(raw_request,
raw_response, response, events, cost_usd?)`. `deadline_at` is the invocation's deadline (absent
when it has none); a client that honors it ends the whole call, retries and backoff sleeps
included, before that instant and otherwise fails with a retryable `ModelCallError` instead of
starting a call that cannot finish. The deadline is not part of the wire request. A client that
takes no deadline is called without one (the §5.11 condition then rests on its own timeouts). Must
send exactly the request's wire form (§2.10: `null` members omitted) as the body (transport headers
are free) and never stream directly to clients. Failures raise `ModelCallError` carrying any raw
payloads and `retryable`; events it carries are discarded.

**Live text.**

- `on_text(piece)`: the client hands over each piece of reply text, in order, as it is produced.
  The core commits it at once (§5.3 Step B). A client MAY join received pieces to save commits, but
  SHOULD NOT hold text longer than about a second. A client that cannot stream hands over nothing;
  the core then commits the whole text with `llm.response`.
- `cancelled() -> bool`: true once the run's cancel flag is set. The client MUST ask after each
  piece and at least about once a second while it waits; when true it closes the upstream call and
  fails with any `ModelCallError`.
- An error raised by a hook (for example a lost lease) is not the client's to handle: it closes the
  upstream call and lets the error through.
- After handing over text a client MUST NOT retry on its own; it raises a retryable
  `ModelCallError`.
- For a streamed reply `raw_response` is the reply assembled from the chunks. Chunks are not
  stored.

`ModelResult.events`: a `model.text_delta` there is ignored (text comes from `on_text` and the
reply). A client that reports `model.generation_aborted` with a reply gets it committed as
`generation.aborted`, after the remaining `text.delta`.

One narrow exception to "exactly the request's wire form": a client whose provider requires
alternating roles MAY merge adjacent messages of the same role before sending (§5.9 rule 5). It
joins their `content` in order, separated by one blank line (`"\n\n"`). It merges only `system`,
`user` and `assistant` messages without `tool_calls`, never a `tool` message. Every hash, including
`messages_sha256`, is computed on the unmerged request, so merging never changes the journal.

Two more: a client whose provider needs an option to report usage in a streamed reply (so that cost
is still reported) adds it to the body it sends, and a client that cannot stream sends
`stream: false`.

**Prompt cache.** The frozen prefix and append-only history (§1) exist so that a provider can reuse
its work on the unchanged start of each request.

- Where a provider caches a prompt only when asked, the client MUST ask by default, for the history
  as well as the system prompt. A deployment MAY turn this off. What the client adds for this (a
  body field or a marker on a message) is a further exception to "exactly the request's wire form":
  it changes no text, role or order, and every hash is computed on the request without it.
- A client never sends a caching option to a provider that would refuse it.
- When the provider reports how many input tokens it read from its cache, the client SHOULD return
  the number as `usage.cached_tokens`, so that a cache that has stopped working can be noticed.

### 3.5 `ToolRegistry`, `ToolHandler`, `ArtifactStore`

- `ToolRegistry`: `manifest()`, `get_tool(name)`, `get_handler(name)`, `search_tools(query)`,
  `list_skills()`, `get_skill(name)`. May change between turns.
- `ToolHandler = (args: JSON object, ctx: ToolContext) -> JSON value | Pending | ArtifactRef`;
  `ToolContext(principal, correlation_id=step_key, session_id?, deadline_at?)`; `deadline_at` is the
  invocation's deadline, absent when it has none (§5.11).
- `ArtifactStore`: `put(bytes, mime_type) -> ArtifactRef`, `get(artifact_id) -> bytes`.

### 3.6 Seams

- `Clock.now() -> instant` (UTC).
- `IdGen.new_id(kind) -> str` with kinds `"session" | "run" | "wake" | "call" | "generation"`.
- `Scheduler.schedule_wake(session_id, wake_id, wake_at)`: host adapter arms a persistent wakeup
  that delivers `ResumeDelay(wake_id)`. `IdGen` MUST never repeat a `wake` id; stale wakes are
  harmless (fenced by `wake_id`).
- **Liveness** (an obligation on the host, not a guarantee of the core state machine). For every
  accepted run and every active park (`approval`, `delay`, `deadline`) the host MUST guarantee
  progress without further client input, by durable delivery or redelivery, alarms, or a watchdog.
  The means is the host's choice.
  - A run whose invocation died is driven again by redelivering its message, so hosts MUST give
    every message a `message_id`.
  - An `approval` park gets a wake at `expires_at`, a `delay` park at `wake_at`, a `deadline` park
    as soon as possible. For a deadline pause, the first of that wake or a redelivery of the run's
    message wins; the other is a `NoOp`.
  - Whenever an outcome reports an active park (`TurnParked`, or a `NoOp` carrying it, §5.2) the
    host MUST ensure its wake is scheduled. Arming the same `wake_id` again MUST be harmless. A
    host MUST NOT count an existing timer as armed if that timer may already have fired. A failure
    to schedule MUST be reported, and a wake delivery that hits one counts as retryable.
  - Committing a park and scheduling its wake are not atomic. A committed park whose wake was never
    scheduled (the worker died in that gap) is covered by this obligation too.
  - A delivery that is busy or retryable (session busy, a transient storage error, a scheduling
    failure, or a worker that died before returning an outcome) MUST be retried with backoff.
    Retrying ends when the turn reaches a terminal state or an external wait. Retries MUST be
    bounded and exhausted deliveries dead-lettered, so a poison input cannot retry forever.
    Repeated delivery is safe because of wake fencing and the recovery rules in §5.2.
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
     (`1e999`). A cost reported by a model is normalised before it is stored (§5.3 B.4), so the
     journal never holds one.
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
digest), `reject` (inputs that must fail) and `sanitize` (inputs that §2.8 sanitizes before they
are canonicalized). Vectors whose number text matters give `input` as JSON text, which a runner
must decode with exact integers.

---

## 5. `drive()` state machine

```
drive(session_id, input, deps, budget, deadline_at) -> Outcome
```

`deps` bundles the ports (`journal, sandbox, registry, model, artifacts, clock, ids, summarizer`)
and the host settings (`system_prompt`, `model_config`, `approval_ttl_s`, `lease_padding_s`,
`inline_limit_bytes`, `max_snapshot_bytes`, `frozen_system_prompt`). `system_prompt` may be
absent: the deployment then names none. An empty string is a prompt. `frozen_system_prompt`
(default false) records no prompt change, so a session keeps the prompt it has. `deadline_at` is an
instant in UTC.

Each invocation is one bounded step: it returns when the run has ended or parked, or the input is a
no-op, busy or rejected. It leaves no work of its own running, never owns timers and never waits
for a human. Whether its code is blocking or async is not fixed. `drive()` is single-flight per
session: never two at once and never re-entered, also when written with async/await; only
`request_cancel` (§3.1) may run beside it.

### 5.1 Entry, lease and rehydration

1. `now = clock.now()`; `token = journal.acquire_lease(session_id, ttl_s, now)` where
   `ttl_s = max(seconds from now to deadline_at, 0) + lease_padding_s` (`lease_padding_s` is a host
   setting, default 5 seconds; without a `deadline_at` the TTL is 300 seconds). On `LeaseError` return
   `SessionBusy(reason="lease_held")`. (§3.1 says when a journal may grant a lease early; §5.11
   gives the safety condition.)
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
   - open-run budget counters: start from `compaction.run_counters`, then add one LLM turn per distinct turn index that received an `llm.response` (the turn is that of the `llm.request` with the same `generation_id`; retries of the same turn count once), the stored `cost_usd`
     of each `llm.response` (already finite and not negative, §5.3 B.4),
     one delay park per `turn.parked(reason="delay")`, the highest `attempt` per turn, and
     `deadline_pauses` (one per `turn.paused`, back to 0 at the progress records of §5.3).
   - system prompt in force: last of `session.created.system_prompt` and
     `runtime.update.system_prompt`. A request is never built from the currently configured
     prompt, only from the recorded one.
   - session-wide values: a compaction anchor carries the prompt in force and the tool-call
     counter (`system_prompt`, `next_call_seq`); nothing behind the anchor is ever read.
4. A `ConflictError` or `LeaseError` during appends returns `SessionBusy`; nothing is left
   half-committed because every commit is atomic. An `IdempotentReplayError` (an idempotency key
   reused with a different payload) is not a busy session: the key carries the lease token (step
   5), so a fenced worker never produces it. It means the core was not deterministic or the
   journal is faulty, and a retry would fail the same way. `drive()` then raises a distinct
   integrity error (`JournalIntegrityError`, code `journal_integrity`), neither retryable nor
   mapped to an outcome, after releasing the lease. A host maps it to a failure it does not
   retry and logs it as an error.
5. Append calls use deterministic `idempotency_key` values derived from
   **session/offset/lease token/action**, so retries of an ambiguous commit dedupe while a
   stale worker whose lease was fenced can never have its append deduped against the new
   worker's commit. A live-text append (§5.3 Step B) has the action
   `text.delta:{generation_id}:{chunk_seq}`: stream-only appends do not move the offset, so the
   action must differ. A fenced replay of a `step.started` append aborts the pass as
   `SessionBusy(reason="lease_lost")` without dispatching the step.

### 5.2 Input dispatch

**`NoOp` and the active park.** Every `NoOp` returned while the session has an active park
carries it: `park_reason` (`approval`, `delay` or `deadline`), `wake_id` and `wake_at` (null
for `deadline`; the expiry for `approval`). Without an active park all three are null.
`reason` still says why the input was ignored.

**Empty session (no records).** A session with a compaction anchor is not empty, even when no
record follows the anchor. Only `UserMessage` is accepted: in one atomic append write
`session.created(session_id, manifest=registry.manifest(), system_prompt=deps.system_prompt,
principal=principal, model=deps.model_config.model, agent_id=...)` and `user.message` (stream
`turn.started`), then start a new run (`run_id = ids.new_id("run")`). When the deployment names no
system prompt, `""` is recorded. Other inputs return `NoOp(reason="unknown_session")`
with no append.

**Ending an unfinished run.** A run is cancelled (by a `Cancel` input or by its flag, §5.3) or
superseded (by a new `UserMessage`) in one atomic append that holds, in this order:

1. for a cancel, `cancel.requested`;
2. the fence of an active park: for `approval`, `approval.superseded(call_id, reason="cancel" or
   "user_message")`; for `delay` or `deadline`, `wake.consumed(wake_id, reason="cancel" or
   "superseded")`, so a later `ResumeDelay` is a `NoOp`;
3. `step.unconfirmed` for every unsafe step left in flight (§1);
4. one `execute.result` for each unanswered `execute` call of the run's last assistant message, in
   call order, with `status="error"`, `next_step_index` null and the ended run's `run_id`. Such a
   call never runs, including one that had not started;
5. `turn.done(stop_reason="cancelled")`, or for a supersede the new run's `user.message`.

Its stream events are `generation.aborted` when the run's latest `llm.request` has no
`llm.response` (§5.12), the `tool.completed(status="unconfirmed")` events of item 3, and then
`turn.done` or `turn.started`.

The content of each such `execute.result` is a pure function of the journal:

```
{"status": "cancelled" | "superseded",
 "completed_calls": [{"step_key", "tool", "result"} ...],
 "unconfirmed": [Unconfirmed ...]}
```

`completed_calls` lists the call's steps that have `step.completed`, in step order, and is always
present (possibly empty). `tool` comes from `step.started`, or from `step.completed.tool`. An entry
has `"artifact": ArtifactRef` instead of `result` when the step has `artifact` or
`result_artifact`. `unconfirmed` is present only when the call has unconfirmed steps, and lists all
of them as in §5.3 Step C. The content is capped at `max_output_bytes` and spilled like other
results (§5.3 Step C); the capped content then keeps at its top level `status`, `unconfirmed`, and
`completed_calls` reduced to `{step_key, tool}`.

**Existing session, `UserMessage`:**
- Append `user.message` with a fresh `run_id` and start a new run. An open or parked run is
  superseded in that same append (above).
- **A changed system prompt** is taken up here and nowhere else. When the deployment names a
  prompt that differs from the one in force and `frozen_system_prompt` is false, the same append
  holds one `runtime.update` directly after `user.message`: `system_prompt` is the new prompt,
  and `diff`, `announced_manifest` and `rendered_text` describe the current manifest
  (`rendered_text` is `""` when it is unchanged). Step A then has nothing left to announce. A
  run that is resumed, redelivered, woken, approved or recovered keeps the prompt in force,
  whatever is deployed. A message that supersedes an open or parked run starts a new run, so it
  takes up the new prompt. A redelivery never appends the record again.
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
  `approval.decided` exists, `call_id` is the call of that run's latest approval park (an
  anchor names it in `open_run_approval_call_id`) and that park's `execute` tool call has no
  `execute.result` yet. A decision for an earlier park, for a call that already has its
  result, or for another run never changes anything. It then resumes the run exactly as the first delivery would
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

**Existing session, `Cancel(principal?, reason?, run_id?)`:**
- If idle (no open run and no active park), or `run_id` is set and is not the open run:
  `NoOp(reason="idle")`.
- Else end the run as cancelled (above), with `cancel.requested(principal, reason)`, and return
  `TurnDone(stop_reason="cancelled")`.

**Interrupting a running turn.** `drive(Cancel)` is lease-fenced like every input, so it is
`SessionBusy` while the lease is held. A host calls `journal.request_cancel(s, r)` and then delivers
`Cancel(run_id=r)`, redelivering while busy as for any busy input. The flag stops a live driver;
the input ends a run that is parked or whose worker died. Neither can touch a later run. The client
learns `run_id` from `turn.started` (§2.6).

A wake whose approval park was cleared by a committed decision follows the redelivered
decision rule above.

**Resuming a parked execute pass.** The loop re-enters the execute pass for the `execute`
tool call identified by the active park (the assistant message's tool call has no
`execute.result` yet). It uses:
- Snapshot: when `sandbox.supports_snapshot` and the call's most recent decided park has a
  snapshot (a non-empty `state_blob`, or `state_artifact`), pass its bytes (decoded from base64, or
  loaded as §5.10 says) as `state_blob` to `session.execute()`. This
  holds for every later pass of that call (after a delay or a crash too). The script continues
  at the parked call, so the bridge takes its cursor from that park's `step_key` (§5.4), and
  the call's earlier stdout (`tool.parked.stdout` of that park, which already holds everything
  printed since the call began) is prepended, with no separator, to the output of the resumed
  pass. A second `tool.parked` of the same call (§5.7) and the final `execute.result` therefore
  carry the text of all passes. Without a snapshot nothing is prepended: the replayed script
  prints its earlier text again.
- Otherwise `state_blob=None`: replay from line 1 with cached step results.

For an approved call, the bridge executes the approved step (no second approval). For a
rejected/expired call, the bridge returns the rejection JSON to the script without dispatching.

### 5.3 Run loop

A run alternates **LLM turns** and **execute passes**. Before each LLM call and each execute
pass (and before each retry dispatch):

- **Cancel check:** if the current run already contains `cancel.requested`, append
  `turn.done(stop_reason="cancelled")` + stream `turn.done`, return `TurnDone`. Otherwise, if the
  run's cancel flag is set (`cancel_requested`, §3.1), end the run as a `Cancel` input does (§5.2),
  with `cancel.requested(principal=null, reason=null)`, and return
  `TurnDone(stop_reason="cancelled")`.
- **Deadline check:** if `now >= deadline_at` and the run's `deadline_pauses` counter is
  already `>= budget.max_deadline_continuations`, do not pause again: append
  `turn.failed(error="deadline_continuations_exceeded", code="deadline_continuations_exceeded")`
  + stream `turn.failed` and return `TurnFailed`. `deadline_pauses` counts consecutive
  `turn.paused` records without progress: it is reset to 0 by `llm.response`,
  `step.completed`, `step.unconfirmed`, `step.pending` and `execute.result`, except a
  `step.completed` that carries `tool` (a call answered without dispatch, §5.4), which is not
  progress; it starts at 0
  for a new run and is carried in `RunCounters` across compaction.
  Otherwise, if `now >= deadline_at`, append `turn.paused(reason="deadline",
  wake_id=ids.new_id("wake"), deadline_at=deadline_at as a timestamp (§2))` + stream
  `turn.parked(reason="deadline", wake_id)`, return `TurnParked(reason="deadline", wake_id,
  wake_at=None)`. Work done so far is durable; resuming replays from the journal.
- **Budget checks** (turn and cost budgets gate model calls only; an execute pass already
  authorised by a model reply runs under the sandbox and execution limits):
  - LLM turns: let `t` and `cost` be the current run's cumulative counters (§5.1 step 3:
    anchor checkpoint + tail, so compaction never resets them). `t` is the number of distinct
    turn indexes that received an `llm.response`; the turn about to be requested is the active
    turn and is admitted while `t < max_llm_turns`. A request that got no response (a retryable
    `ModelCallError`, or a crash) does not consume a turn; retries are bounded by `restart_limit`
    instead. If `t >= budget.max_llm_turns`
    or `cost >= budget.max_cost_usd`, append `turn.done(stop_reason="budget_exhausted")` +
    stream `turn.done`, return `TurnDone(stop_reason="budget_exhausted")`. A call's cost is
    known only after it returns, so a run can overshoot `max_cost_usd` by at most one model
    call.   - Host calls: one `execute` call allows at most `budget.max_tool_calls_per_turn` `tools.call`
    invocations, counted across all its passes and resumes (a snapshot resume counts the calls its
    earlier passes made, a replay counts them again from line 1, so both give the same total; calls
    answered with an error count). It is not a per-run or per-LLM-turn limit: an assistant message
    with several `execute` calls allows that many for each. Exceeding it aborts the pass with an
    error execute.result (see 5.6).

**The cancel flag.** `drive()` polls the flag of the open run (not of a run a fork inherited, §5.8):
in the cancel check above; at the start of every `tools.call` and before every retry dispatch
(§5.4); before committing an approval or delay park (§5.6, §5.7), so no approval is asked after an
interrupt; and during a model call through `cancelled()` (Step B). A tool call under way completes
and its outcome is journaled; nothing further of that run starts. A flag first seen after a pass's
last call leaves that pass's `execute.result` as it completed; the run ends at the next check. A flag
that arrives when the final
answer is already complete changes nothing: that run ends `assistant`.

**Lost generations.** When an invocation resumes, cancels or supersedes a run whose latest
`llm.request` has no `llm.response`, the worker that made that request may have died after committing
text. The invocation emits `generation.aborted(generation_id, reason="worker_interrupted")`: when
resuming, as a stream-only append at the start of the run loop; otherwise in the append that ends or
supersedes the run. Never for an input answered `noop` or `input.rejected`, and never on a fork for an
inherited run. It may repeat an abort the dead worker already committed; clients treat a repeat as
nothing new. The invocation that itself reported the generation's error does not emit it again.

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
   messages; never uses a mid-thread `system` role). Step A never records a system prompt.

#### Step B — LLM call

1. Build `ChatRequest` with the system prompt in force (§5.1),
   `tools=[execute ToolDef]`, plus projected messages (5.9) including any pending runtime update.
   The request has `stream: true` and no `stream_options` (§3.4).
2. `t` is one past the last turn that got a response, or the same turn on a retry. When a
   compaction anchor hides every earlier request, `t` continues after the turns counted in
   `run_counters.attempts`, so step keys are never reused.
   `generation_id = ids.new_id("generation")`; `attempt =` highest attempt recorded for
   this run and turn (from the counters) + 1. If `attempt > budget.restart_limit`, append `turn.failed(error="restart_limit_exceeded",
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
4. Call `model.complete(request, deadline_at, on_text, cancelled)` (§3.4).
   - **Live text.** Each piece given to `on_text` is sanitized (§2.8) and committed at once as one
     stream-only append with one `text.delta(generation_id, delta)`. `chunk_seq` counts these
     appends from 0 per generation (§5.1 step 5). A high surrogate at the end of a piece is held back
     and joined to the next piece. An empty piece commits nothing.
   - **Interrupted by the user.** If `cancelled()` returned true and the call then failed, the
     invocation receiving the generation makes ONE append: `cancel.requested(principal=null,
     reason=null)`; then, if any text was committed, `assistant.message(generation_id,
     text=<committed text>, tool_calls=[], interrupted=true)`; then `turn.done(cancelled)` + stream
     `turn.done`. It returns `TurnDone(cancelled)`. There is no `generation.aborted`: the text
     stands. Only that invocation does this; after a crash the text is discarded even if the flag
     is set.
   - On any other `ModelCallError`: append (records may be empty) the stream-only event
     `generation.aborted(generation_id, reason=message)`, which marks the attempt as failed. If
     `error.retryable` and `attempt < restart_limit`, retry this LLM turn (new `generation_id`,
     attempt+1). Otherwise append `turn.failed(error=message, code="llm_error")` + stream
     `turn.failed`, return `TurnFailed`. Hence the terminal code depends on how the attempts ended:
     when attempt number `restart_limit` ends in a `ModelCallError` (non-retryable, or retryable
     with the limit reached) the code is `llm_error`; when the attempts ended without a recorded
     error (a crash after `llm.request`) and a redelivery computes `attempt > restart_limit`, the
     code is `restart_limit_exceeded`.
   - On success: `text` is the reply's `content` (sanitized), or empty when it has none; other reply
     fields (such as reasoning) are kept only in the raw `response`. The committed text MUST be a
     prefix of `text`; if not, treat the call as a retryable `ModelCallError("streamed text does
     not match the reply")`. Append in one atomic commit: `llm.response(generation_id,
     response=raw_response, usage=response.usage, cost_usd=cost, model=response.model,
     finish_reason=...)`, `assistant.message(generation_id, text, tool_calls)`, and the stream
     events, the remaining text (if any) being a last `text.delta`. So the deltas of a generation
     that has an `llm.response`, concatenated, equal `assistant.message.text`. A call that succeeds
     although the flag is set is journaled like this; the next cancel check ends the run if there
     is anything left to do.
     `cost` = `ModelResult.cost_usd` if set else `usage.cost` else `0.0`, then normalised before it
     is stored: NaN or an infinity (either sign) becomes `budget.max_cost_usd`, so the run stops at
     the next budget check; a negative value becomes `0.0`, so it cannot offset real spend. The
     stored `cost_usd` is the only value that counters (§5.1 step 3) and budget checks read.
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
   §3.3>, limits=..., deadline_at=<the invocation's deadline, when it has one>)`, call `execute(code, bridge, state_blob)` on it, and close it.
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
     sees the error). An execute pass that ends in an error `execute.result` (this one, an
     `invalid_output` envelope, or the tool-call limit of §5.6) first marks every unsafe step
     of that `execute` call that has `step.started` and no `step.completed`,
     `step.pending` or `step.unconfirmed` as `step.unconfirmed`, in the same append as the
     `execute.result`, before the model can act again. When there is at least one such step,
     the content carries a top-level member `"unconfirmed": [Unconfirmed, ...]`, one entry for
     each unconfirmed step of the call in step order (the shape of `ReplayDiverged.unconfirmed`,
     §5.6); with none, the member is absent. The envelope is capped as above, and when it is
     spilled the capped content keeps `unconfirmed` at its top level beside `truncated`, never
     only inside the artifact or the preview, so large output cannot hide it.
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

A `tools.call` first checks the cancel flag (§5.3): when set, raise `AbortPassError("cancelled")`.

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

1. **Completed** (`step.completed` exists): return the latest cached result (loaded from
   `result_artifact` if that is set, §5.10), or the `artifact` reference as a JSON object if
   `artifact` is set.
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
   - `attempts = number of step.started records for step_key`.
   - `replay == "safe"`: if `attempts >= budget.restart_limit`, append
     `step.completed(result={"status":"error","code":"restart_limit_exceeded",...})` and return
     it. Otherwise append a new `step.started(attempt=attempts+1)` + stream `tool.started` and
     dispatch.
   - `replay == "unsafe"` (default): append `step.unconfirmed(step_key, tool, args_hash,
     Unconfirmed(correlation_id=step_key, verify_with=spec.verify_with,
     reconcile_note=spec.reconcile_note), reason="worker_interrupted")`. Wherever an `Unconfirmed`
     is built, `verify_with` and `reconcile_note` are null when the tool is no longer registered,
     and such a tool counts as `unsafe`. + stream
     `tool.completed(status="unconfirmed")`; raise `AbortPassError("unconfirmed",
     payload=unconfirmed)`. Never re-dispatch.
5. **Parked / fresh** (no step record, or only `tool.parked` for `step_key`):
   - **A step with a `tool.parked` is resolved from its latest `tool.parked` and that
     park's decision first, before the tool registry or any `ToolPolicy` is consulted**, so a
     deployment change between park and resume (a tool removed, or its approval flag dropped)
     changes nothing a human decided:
     - No `approval.decided` for it: if `now >= expires_at`, the loop resolves expiry first
       (5.7); otherwise raise `ParkExecutionError` again with the parked args, whatever the
       tool's current policy says.
     - Decided, `approved` or `rejected` (expiry is a rejection with `reason="expired"`): the
       replayed tool and `args_hash` MUST equal those of the latest `tool.parked`; otherwise
       fail closed `replay_diverged`, on both branches.
       - `rejected`: return `{"status":"rejected","call_id":call_id,"reason":...}` without
         dispatch and without `step.started`. The live registry and policy are not consulted,
         so a tool removed since is still answered with the recorded rejection.
       - `approved`: resolve the `ToolSpec` and handler now. An unknown tool or missing handler
         returns its error JSON without `step.started` (below). Otherwise dispatch as a fresh
         step (`step.started(attempt=1)` before dispatch; approval is already satisfied for this
         step_key, whatever the policy says now).
   - A step with no `tool.parked`: resolve the `ToolSpec` and handler; an unknown tool or
     missing handler returns its error JSON without `step.started` (below). If
     `policy.approval == "required"`, raise `ParkExecutionError(PendingHostCall(fn="tools.call",
     args={"name": tool_name, "args": tool_args}, step_key=step_key))`.
   - Fresh dispatch (`approval == "none"` or approved):
     1. Append `step.started(step_key=step_key, tool=tool_name, args_hash=args_hash,
        attempt=attempt)` + stream `tool.started` **before** calling the handler.
     2. Call `handler(tool_args, ToolContext(principal, correlation_id=step_key,
        session_id=session_id))`.
     Before every retry dispatch the cancel flag and the deadline are checked again (§5.3); with
     the flag set, raise `AbortPassError("cancelled")`; past the deadline, the pass pauses.
     Either way nothing is dispatched.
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

**Calls answered without dispatch.** A `tools.call` answered with `unknown_tool`,
`tool_unavailable` or `invalid_arguments` (arguments that are not a JSON value, §2.8) has
consumed its step number (§2) and is journaled so that a replay returns the same error even if
the registry has changed meanwhile: append `step.completed(step_key, result=<the error JSON>,
tool=tool_name, args_hash=..., pass_id)`, with no `step.started`. `args_hash` is the call's hash,
or null when the arguments cannot be canonicalised. No stream event is emitted (as before, the
client stream shows nothing for these calls). Such a record is not a dispatch: it is not an
attempt, and it is not progress for `deadline_pauses` (§5.3). On replay of a step key with such
a record, the replayed tool MUST equal `tool` and the replayed `args_hash` MUST equal the
recorded one (a null one requires the replayed arguments to still not be a JSON value), else
`replay_diverged`; the recorded `result` is returned and the tool is not resolved again. If the
step key has any other `step.*` or `tool.parked` record and the replayed arguments are not a
JSON value, that is `replay_diverged`, not `invalid_arguments`.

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
| `tool.parked`, undecided | any, now | Expiry (5.7) or re-park; the live policy is not consulted. |
| `tool.parked`, approved | any, now | Verify tool + args_hash (mismatch → `replay_diverged`); dispatch as a normal journaled step, or the missing-tool error. |
| `tool.parked`, rejected/expired | any, now | Verify tool + args_hash (mismatch → `replay_diverged`); return rejection JSON to script; no dispatch; the live registry is not consulted. |
| `step.completed` with `tool` | any, now | Verify tool + args_hash (null: arguments still not JSON); return the recorded error; no dispatch. |
| none | `approval="required"` | Park for approval (`ParkExecutionError`). |
| none | `approval="none"` | Dispatch with `step.started` first. |

`Unconfirmed = {"status":"unconfirmed","correlation_id":step_key,"verify_with":spec.verify_with,
"reconcile_note":spec.reconcile_note}`. The correlation id is passed to tools as
`ToolContext.correlation_id` so observability-capable tools can stamp it into external backends
and verification reads can trace it.

### 5.6 Handling `AbortPassError` in the execute loop

- `reason="cancelled"`: end the run as the cancel check does (§5.3).
- `reason="delay_park"`: if the cancel flag is set, end the run the same way instead. Else allocate `wake_id = ids.new_id("wake")`; append in one commit
  `turn.parked(reason="delay", wake_id, wake_at)` + stream `turn.parked(reason="delay",
  wake_id, wake_at)`; return `TurnParked(reason="delay", wake_id, wake_at)`. (The
  `step.pending` record was already committed by the bridge.)
- `reason="deadline"` (a retry was not dispatched because `deadline_at` has passed): run the checks
  of §5.3. The call stays unanswered and the run pauses.
- `reason="artifact_failed"` (the `ArtifactStore` failed during a host call, §5.10): fail the
  invocation and append nothing.
- `reason="unconfirmed"`: append `execute.result(tool_call_id, content=canonical_json(
  payload), status="unconfirmed")`; continue the run loop so the LLM can verify.
- `reason="replay_diverged"`: append `execute.result(tool_call_id, content=canonical_json(
  ReplayDiverged(...)), status="replay_diverged")`; continue the run loop. `unconfirmed` lists the
  pass's unconfirmed steps, those marked by this abort (§1) included.
- Tool-call budget exceeded (or any other abort reason not listed above): append
  `execute.result(tool_call_id, content=canonical_json({"status":"error",
  "code":"max_tool_calls_per_turn"}), status="error")`; continue the run loop. As for `Failed`
  (§5.3 Step C), each unsafe step of the call left in flight is first marked
  `step.unconfirmed` (`reason="pass_failed"`) in the same append, and the content carries the
  top-level `unconfirmed` array.

### 5.7 Parking, approval and wake fencing

**Approval park** (`SandboxResult.Parked`):
1. If the cancel flag is set, end the run as the cancel check does (§5.3); nothing is parked.
   If the snapshot has more than `max_snapshot_bytes` bytes (§5.10), ask no approval and park
   nothing: append `turn.failed(error="snapshot_too_large", code="snapshot_too_large")` + stream
   `turn.failed` and return `TurnFailed`. The script never sees this as a tool error.
   Then determine the pending tool call from `pending_call`: `tool = args["name"]`, `tool_args =
   args["args"]`, validated against `ToolSpec` (missing spec → `AbortPassError("replay_diverged")`).
2. `call_id = ids.new_id("call")`; `wake_id = ids.new_id("wake")`; `expires_at = now +
   approval_ttl_s` (host config; default 24 h if unset).
3. `state_blob_b64` = standard base64 (RFC 4648 §4, padded) of `state_blob`, or `""` if there is
   none. If that text exceeds `inline_limit_bytes`, store the raw bytes first (§5.10), set
   `state_artifact` to the reference and `state_blob_b64` to `""`.
4. In one atomic append write `tool.parked(call_id, step_key, tool, tool_args, state_blob_b64,
   state_artifact, expires_at, required_scope, wake_id, stdout)` (`stdout` is the call's stdout so far: what
   earlier passes printed (§5.2) followed by what this pass printed) and `turn.parked(reason="approval", wake_id,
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

**Authorization.** A decision for a live approval park is authorized only when both hold:
1. `approver.tenant_id` equals the tenant of the open run's principal (the principal of the
   run's `user.message`, or the anchor's `open_run_principal` when that message is behind it).
   A run whose principal is unknown fails this check. A host MAY opt out (`allow_cross_tenant_approval`,
   default off) for platform administrators who decide across tenants.
2. A set `required_scope` is present in `approver.scopes`.

Otherwise append nothing and return `InputRejected(code="forbidden", error, session_id)` with
`error="tenant_mismatch"` when check 1 fails (it is evaluated first) and
`error="approver lacks required scope"` when check 2 fails. The session stays parked and a later
valid decision resumes it. A host edge that binds approver identities may check the tenant again
before calling `drive()`; the core check does not depend on it.

### 5.8 Compaction and rehydration

- `CompactionRecord.run_counters` checkpoints the open run's budget counters on the anchor.
- **Boundary.** A compaction anchor MAY be appended only when the session is idle or strictly
  between completed turns: there is no active park or pause (approval, delay or deadline), no
  `execute` tool call without its `execute.result`, no final assistant answer without its
  `turn.done`, no `step.started` or `step.pending` without a result, no `llm.request`
  without its `llm.response`, and no `cancel.requested`, all judged on the open run. Every compactor, in
  `drive()` or outside it, MUST check this on the records it read and append with `expected_offset` set to that tail (the reference exposes the check
  as `compaction_allowed`). One exception: a drive that compacts right before appending its
  own next `llm.request` supersedes an unanswered earlier request, a crashed or failed
  attempt, so that request does not block it. An anchor outside this boundary hides
  `tool.parked`, `step.*` and assistant records that a later input still needs.
- The anchor (`anchor_version` 2) carries what a reader needs about the closed history behind
  it (summary, manifest, system prompt, counters, accepted message ids, the open run's identity), so
  no input reads records behind the latest anchor. It carries no park, step or pending-call state, which
  is why the boundary above is required.
- `CompactionRecord` is appended as a normal record at offset `C`, normally with
  `compacted_up_to_offset = C - 1`. It summarizes all records with
  `offset <= compacted_up_to_offset`.
- `recent_message_ids` carries the accepted `user.message` ids past the anchor (bounded by
  `DriveDeps.message_id_horizon`) so delivery dedupe is not lost when the tail is rehydrated.
- `open_run_principal` preserves the open run's caller identity past the anchor: tools receive
  it as `ToolContext.principal`. It is identity only, for tools, audit and correlation. It
  holds no token, secret or expiry and does not authorize by itself: approval scope checks use
  the deciding input's `approver` (tenant and scope, §5.7), and any credential, expiry or revocation check MUST run
  against current state at dispatch.
- A reader MUST fail explicitly, appending nothing, when the latest anchor's `anchor_version`
  is missing or not `2`, or lacks a field that version requires. Anchors are not migrated.
- **Fork.** A fork inherits no active wait. If its open run started in another session
  (`user.message.session_id`, or `open_run_session_id` on an anchor), the fork owns nothing of
  it (its cancel flag included), so only a new `UserMessage` acts on it. `ResumeDelay`, `ApprovalDecision` and `Cancel`
  return `NoOp` (`stale_wake`, `stale_approval` and `idle`), and a `UserMessage` whose
  `message_id` was already accepted returns `NoOp(duplicate_message)`; each of these appends
  nothing, evaluates no authorization, and reports no park (`park_reason`, `wake_id` and
  `wake_at` are null even though the inherited log shows one). The fork's first other
  `UserMessage` closes the inherited run in one append, before its own `user.message`: `approval.superseded` and `wake.consumed`
  with reason `fork_parent_in_flight`, an `execute.result` for every unanswered execute call
  (`status="error"`, content `{"status":"superseded","code":"forked_in_flight","detail",
  "in_flight":[{step_key, tool}]}`; an unconfirmed step's entry adds its `Unconfirmed`
  fields), then `turn.failed(error="fork_closed_inherited_run",
  code="fork_closed_inherited_run")` (+ stream `turn.failed`).
  A writer MUST set `user.message.session_id` (§2.5). A reader that finds it missing on the
  open run's `user.message` MUST use the session id of the log's `session.created` record
  instead; a fork's log starts with its parent's `session.created`, so the run then reads as
  inherited and is closed rather than executed (a run the fork itself started, by a writer that
  omitted the field, is closed too: the fail-safe direction).
  Then the message is handled against the closed run (it appends its `user.message` and starts its
  own run). Nothing of the parent's is executed on the fork, and the status does not say any
  effect was rolled back. A fork cannot replay a crashed run: a redelivered `message_id` of the
  inherited run is a no-write `NoOp`; send a new message instead.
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
  compactions with `offset < at_offset`. Its prompt in force is read from the records it sees:
  a fork taken before a prompt change has the old prompt, and its next message takes up the
  deployed one.

### 5.9 Projection to wire messages (invariants)

`project_to_messages(rehydration, records)` is a pure function that must always produce a
wire-valid OpenRouter request:

1. First message: `role="system"` with the system prompt in force. It starts as that of
   `session.created`; a `runtime.update` with a `system_prompt` replaces it, and every later
   message stays where it is. Next the static
   single `execute` tool definition (frozen for the session's lifetime).
2. If compacted: the system message holds the anchor's `system_prompt`, and
   `summary_messages` follow it. Only messages with role
   `system`, `user` or `assistant`, no tool calls and non-empty content are kept.
3. Map records to messages in order:
   - `user.message` → `user` message with `text` (the placeholder when it is empty). Its
     `attachments` are journal-only references: they are never projected to the model in this
     version.
   - `runtime.update` → `user` message whose content is `rendered_text` (never a mid-thread
     `system` message). A `runtime.update` with a `system_prompt` also replaces the first
     message (rule 1) and gives a `user` message only when `rendered_text` is not empty.
   - `assistant.message` → `assistant` message with non-empty `text` content and/or
     `tool_calls`; if text is empty and tool_calls exist, `content` is omitted/None; never an
     empty-string content assistant message without tool_calls. With `interrupted`, `content` is
     `text` followed by exactly `"\n\n[interrupted by the user]"`.
   - `execute.result` → `tool` message with matching `tool_call_id` and its `content`.
4. Every assistant `tool_call` must be immediately followed by exactly one matching `tool`
   message. A call with no `execute.result` (a run that is still open or ended in `turn.failed`,
   or an older journal's cancelled or superseded run) is closed with a synthetic non-empty tool
   result: `{"status":"interrupted"}` normally, `{"status":"superseded"}` when the call was
   approval-superseded, or the stored `Unconfirmed` JSON for `step.unconfirmed`. Extra orphan tool
   messages are dropped.
5. No empty content blocks/messages. Consecutive same-role messages are allowed and are not
   merged by the projection: a `user.message` followed by its `runtime.update`, or two
   `user.message` records with no reply between them (a run abandoned before its first reply),
   give two `user` messages in a row. `message_count`, `messages_sha256` and every other hash are
   computed on this unmerged list. A `ModelClient` MAY merge adjacent same-role messages in the
   body it sends when its provider requires alternation; that is the narrow exception to "exactly
   the request's wire form" stated in §3.4. Roles never alternate illegally around tool results.

   **Placeholders.** These exact texts replace empty content, byte for byte, and are part of
   `messages_sha256`:

   | Empty field | Message content |
   |---|---|
   | system prompt | `(empty)` |
   | `user.message.text` | `(empty message)` |
   | `runtime.update.rendered_text` | `(runtime update)` |
   | `execute.result.content` | `{}` |

   An `assistant.message` with no text and no tool calls produces no message. A tool call with an
   empty id gets `call_<i>` and a repeated id gets `<id>-<n>` (`n` from 2, the smallest unused
   suffix), where `i` is the 0-based position of its `assistant.message` in the records being
   projected plus the call's 0-based position in that message; the core never writes such ids
   (rule 6) so this concerns only records from other sources.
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

**Large values leave the record.** Two host settings: `inline_limit_bytes` (default 262144) and
`max_snapshot_bytes` (default none). The spill itself is not a host choice.

- A snapshot whose base64 text exceeds `inline_limit_bytes`: the raw snapshot bytes
  (`application/octet-stream`) are put in the `ArtifactStore` before the append and
  `tool.parked.state_artifact` refers to them (§5.7). Resume loads them; script and outcome are the
  same as inline. `max_snapshot_bytes` caps the raw bytes (§5.7).
- A tool result whose canonical JSON (UTF-8) exceeds `inline_limit_bytes`: that JSON
  (`application/json`) is put in the store, `step.completed.result_artifact` refers to it and
  `result` is null. This is invisible to the script: on every pass, the first one included, it
  gets the full value as parsed from that canonical JSON, so object keys are in canonical order.
  It differs from `artifact`, a reference the TOOL returned and the script sees as a
  reference.
- A failed put or get fails the invocation like a failed output spill (nothing is appended). Loaded
  bytes are checked against `sha256`.
- Spilled artifacts must live as long as the session's journal.

### 5.11 Lease, CAS and serverless concurrency

- Every `drive()` invocation holds a fenced session lease for its duration (only the cancel flag
  of §3.1 is written without one); every append passes both
  `expected_offset` and `lease_token`. Two concurrent invocations for the same session cannot both
  execute: the second gets `LeaseError` at `acquire_lease` (or `ConflictError` on CAS) →
  `SessionBusy`. The host edge may queue or return 409/429.
- Leases are fields of the session record with an expiry, never advisory locks or held connections (safe under
  connection pooling in transaction mode).
- An implementation must not share a live storage connection across processes.
- **Lease safety.** A lease protects the journal, not the world: it stops a stale worker's
  appends, never a request that worker has already sent. Safe use rests on two rules.
  1. A worker MUST stop touching the world before its lease can expire: lease expiry
     (`deadline_at` + `lease_padding_s`) MUST be later than the worker's hard kill time plus the
     maximum clock skew between workers and the journal. Every model, tool and sandbox call MUST
     be bounded by the time left before `deadline_at`; `deadline_at` reaches them as `ModelClient`
     (§3.4), `ToolContext` (§3.5) and `SandboxContext` (§3.3) `deadline_at`. A host whose
     `deadline_at` is the hard kill time minus `margin` therefore sets
     `lease_padding_s > margin + max_clock_skew`. A journal that grants a lease early (§3.1) is
     not covered by this rule for requests already sent; rule 2 is.
  2. An unsafe tool that needs exactly-once effects MUST deduplicate on `correlation_id` itself:
     if a worker is paused or killed past the rule above, a second worker can dispatch the same
     step while the first request is still in flight. A call the model issues again after
     `Unconfirmed` is a new intent with a new `correlation_id`; the core never reuses the old one.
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
| `user.message` | `turn.started` (last in its append) |
| stream-only append during a model call | `text.delta` |
| `llm.response` (+ `assistant.message`) | a last `text.delta` with the text not yet committed, if any |
| model call failed, or a lost generation (§5.3) | `generation.aborted` |
| `step.started` | `tool.started` |
| `step.completed` / `step.unconfirmed` | `tool.completed` (`status` ok/error/unconfirmed) |
| `tool.parked` + `turn.parked(approval)` | `tool.parked`, `approval.requested`, `turn.parked` |
| `turn.parked(delay)` / `turn.paused(deadline)` | `turn.parked` |
| `turn.done` / `turn.failed` | `turn.done` / `turn.failed` |

Clients resume via `StreamSink.read(stream_id, next_offset)`. Reply text arrives while the model is
still producing it when the client streams (§3.4). A client keeps the `text.delta`s of a generation
unless `generation.aborted` names it, and then discards them; every generation whose text will not be
kept gets one. The text of an interrupted reply is kept. Private journal data never appears in stream
events.

**Delivery is the deployment's choice.** iris guarantees the stream, not how it travels: events are
numbered from 0 without holes, ordered by offset, and a reader that continues from `next_offset`
misses nothing. If that position is no longer kept, the reader is told so. A deployment MAY deliver
the stream in any way that keeps the offsets and passes this answer on. Examples, none of them
required: WebSocket, long polling, server-sent events (SSE), Durable Streams.

**When the position is gone.** On `StreamPositionGoneError` a client discards what it built from the
stream, loads the conversation from the host, and continues reading from `earliest_offset`. If that
position is gone too by then, it starts over. How a host serves the conversation is its own choice,
but a host that deletes stream events MUST offer it, with everything a client would otherwise build
from the stream: the messages, the tool calls, and an open run with its pending approval, each with
the ids its stream events carry (`run_id`, `message_id`, `generation_id`, `step_key`, `call_id`,
`wake_id`). Kept events can repeat what was loaded, and MUST NOT duplicate or undo it: the client
ignores the `text.delta`s of a generation whose message it loaded, and a finished tool call,
approval or run stays finished. If a run was open when the conversation was loaded, the first part
of its current reply may be among the deleted events, so the client loads once more when that run
ends or parks.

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
- **Fork stream.** A fork inherits journal history but **not** the outbox: its client stream
  starts at offset 0.
- **Stream-only appends.** An append with no records leaves `tail_offset` unchanged and only
  extends the outbox; several such appends at the same expected offset are legal and get
  consecutive stream offsets.
- **Stream page flags.** `StreamPage.up_to_date` is true when no further events are currently
  available, including when the returned page is exactly `limit` events long.
- **Lease TTL.** `ttl_s = 0` is accepted and yields an already-expired lease (a later append
  raises `LeaseError`); negative TTLs are rejected as an invalid argument.
- **Stream retention.** A host MAY delete old stream events; the journal records stay. It deletes
  from the oldest event on, so the kept events have no hole, and the numbering never restarts. The
  earliest position is the offset of the oldest kept event, or the tail (the next offset to be
  assigned) when none is kept. A read before it raises `StreamPositionGoneError` with that
  `earliest_offset`; it MUST NOT return later events or an empty page. A read at or past the tail is
  a normal page: no events, `up_to_date=true`, `next_offset` equal to the requested offset. A stream
  that never had an event has no gone position.

---

## 6. Versioning and evolution

- Every tagged union member has `v: 1`. Adding optional fields is backward compatible because all
  readers ignore unknown members (§2) and new fields must be optional with defaults.
- Tightening validation, changing field meaning/type, or adding a new `type` discriminator value
  to an existing union is breaking: bump `v` (and schema major version) or introduce a new
  record/union type handled explicitly.
- Before 1.0 a minor spec version may make a breaking change without raising `v`; `DECISIONS.md`
  lists each one. 0.2 and 0.3 workers MUST NOT share sessions (a 0.2 reader ignores
  `result_artifact`); 0.3 reads 0.2 journals. 0.3 and 0.4 workers may share sessions (journal
  records are unchanged), but a 0.3 reader still skips deleted events silently, and a 0.3
  retention job can leave holes, so stop it when upgrading. 0.5 reads 0.4 journals. 0.4 and
  0.5 workers MUST NOT share sessions while prompts change: a 0.4 reader ignores
  `runtime.update.system_prompt`, keeps sending the old prompt, writes it into its anchors and
  shows an update with no text as `(runtime update)`. To upgrade step by step, set
  `frozen_system_prompt` until every worker runs 0.5.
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
  - `canonical.json`: canonical JSON and hash vectors, inputs that must be rejected, and inputs
    that are sanitized first (§2.8, §4).
  - `schema_cases.json`: text and identifier constraints (§2.8).
  - `vectors.json`: `drive()` scenarios (journal in, input, expected outcome and records).
  - `journal.json`: the `Journal` contract (§3.1, §5.13).
  - `host.json`: host liveness scenarios (§3.6).

---

## 7. Non-goals recap

Agents are defined by pure data: tools, skills, prompts, budgets. Sub-agents, cron/scheduling,
RAG/memory, UI presence, message queues, the life of a sandbox or computer, provider-specific wire
features and control-plane auth are deliberately outside `iris.core`; implement them as tools behind
`HostBridge`, records, or host adapters.
