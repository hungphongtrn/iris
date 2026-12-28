# iris conformance suite: runner contract

This directory holds language-neutral test data. This file says how to turn the data into a test
runner in any language without reading the Python reference implementation. The normative
behaviour is in `../SPEC.md`; the data files only pin it down with examples. Where this file and
SPEC.md disagree, SPEC.md wins and this file has a bug.

| File | What it checks | Section |
|---|---|---|
| `canonical.json` | Canonical JSON and SHA-256, sanitization (SPEC §4, §2.8) | 2 |
| `schema_cases.json` | Safe-string and identifier rules of the wire models (SPEC §2.8) | 3 |
| `vectors.json` | `drive()` behaviour against scripted fakes (SPEC §5) | 4 to 9 |
| `journal.json` | `Journal` backend contract (SPEC §3.1, §5.13) | 12 |
| `host.json` | Host liveness: every accepted run and park progresses without client input (SPEC §3.6) | 13 |

## 1. Files, versioning, results

- Every file is JSON (UTF-8) with a top-level `v` (currently `1`) and a `description`.
- A runner reports one pass or fail per entry (a canonical vector, a schema case, a `drive()`
  vector). A port conforms when every entry passes.
- `v` changes only when the meaning of an existing key changes incompatibly. New vectors and new
  keys are added without bumping `v`, so a runner MUST fail on any key it does not know (any
  vector key, step key, tool key, behaviour type or model-script kind not defined below) instead
  of ignoring it. An ignored assertion is a silently passing test.
- Entry names are unique within a file and are the identifiers to report.
- Not checkable with JSON data, so not covered here: delivery backoff and dead-lettering by the
  host (SPEC §3.6), the `Summarizer` and `ModelClient` wire contracts, a compactor running outside
  `drive()` (SPEC §5.8), `ToolPolicy` validation at registration (SPEC §2.1), the lease padding and
  the propagation of `deadline_at` to models, tools and sandboxes (SPEC §5.11), and
  database-specific behaviour.

## 2. `canonical.json`

`vectors[]` entries have `name`, either `value` (a JSON value) or `input` (JSON text), `canonical`
and `sha256`. For `input`, decode the text yourself so the number rules hold:

- a numeral without fraction or exponent is an exact integer of any magnitude (use a big-integer
  type where needed; `-0` is the integer 0);
- every other numeral is an IEEE-754 double.

`value` entries are ordinary JSON; their numerals follow the same two rules, so decode the file
with a decoder that keeps them (or take the numbers from `input` entries only). The check is:

1. `canonical_json(decoded) == canonical` (exact text comparison);
2. `lowercase_hex(sha256(utf8(canonical))) == sha256`.

`reject[]` entries each give `input` (JSON text) or `construct` (`NaN`, `Infinity` or `-Infinity`:
build that non-finite double directly). The entry passes when decoding and canonicalizing fails at
some step and no canonical text is produced. A decoder that cannot decode the text at all (for
example one that refuses a lone surrogate or a double overflow) satisfies the entry.

`sanitize[]` entries each give `name`, `input` (JSON text), `canonical` and `sha256`. Decode `input`
so that NUL and lone surrogates survive (the same care as in section 3), apply the sanitization of
SPEC §2.8 to every string and object key, then canonicalize: U+0000 and each lone surrogate become
U+FFFD, and when keys of one object become equal the entry whose original key sorts greatest by
UTF-16 code units wins, whatever the order of the members in `input`. The entry passes when the
canonical text equals `canonical` and its SHA-256 equals `sha256`.

## 3. `schema_cases.json`

`cases[]` entries have `def` (a type name), `field`, `value` (a string) and `valid`, and
sometimes `schema_valid`. Each case is checked twice.

**Schema verdict.** Take the property schema `spec/schema.json` → `$defs[def].properties[field]` and
validate `value` with a JSON Schema draft 2020-12 validator. Patterns use the ECMA-262 dialect and
must match the whole string: `$` must not match before a trailing newline, and a pattern engine
that lets it (Python `re.search`, PCRE with default flags) has to be configured or wrapped to
anchor with `\z`. Expected verdict: `schema_valid` when present, else `valid`.

**Model verdict.** Build the object `{field: value}` plus the siblings the type requires, decode
it with the port's own model/decoder for `def`, and expect acceptance exactly when `valid` is
true. Fixture siblings:

| `def` | Added members |
|---|---|
| `UserMessage` | `principal = {"tenant_id": "t", "actor_id": "a"}`, and `text = "x"` when `field` is not `text` |
| `ToolSpec` | `name = "x"` when `field` is not `name` |
| `SkillSpec` | none |

Add the envelope members the port's decoder demands (`type`, `v`). `valid` means "the model
accepts the value as built". `UserMessage.text` containing NUL is `valid: true` because that field
is untrusted input that the core sanitizes (SPEC §2.8) instead of rejecting.

**Characters a JSON decoder may not keep.** `value` strings contain NUL (`\u0000`, which every
decoder handles) and one lone surrogate (`\ud800`). Python's `json` and JavaScript's `JSON.parse`
keep a lone surrogate; Go's `encoding/json` silently replaces it with U+FFFD, which turns the case
into a different one; Rust's `serde_json` refuses the whole text. Such a runner must read that value
through a path that preserves the code unit (a custom string deserializer, or a code-unit array
fed to the model), or else verify the case at the point where the port's string type cannot even
represent the value (the case then passes only if its verdict is a rejection, which is
`valid: false` here). Do not let a replacement character stand in for the surrogate.

The same applies to `vectors.json`: one vector splits a surrogate pair over two streamed pieces, as
the lone escapes `\ud83d` and `\ude00`.

## 4. `vectors.json`: structure

A vector is a self-contained scenario: a deployment (tools, skills, scripted model, sandbox,
budgets) and a list of steps. Each step makes one `drive()` call and states what must be true
afterwards. Vector keys:

| Key | Meaning |
|---|---|
| `name`, `description` | Identifier and prose (`description` is not checked). |
| `tools` | Tool definitions (section 7). Default `[]`. |
| `skills` | Skills `{name, description, content}` registered in the registry. Default `[]`. |
| `model` | Scripted model replies, consumed in order (section 6). |
| `steps` | The steps (section 8). |
| `budget` | `ExecBudget` overrides, any of `max_llm_turns`, `max_tool_calls_per_turn`, `max_cost_usd`, `restart_limit`, `max_wakeups`, `max_deadline_continuations`, `max_output_bytes`. Others keep their defaults (8, 16, 1.0, 3, 3, 8, 32768). |
| `deadline_after_s` | The initial `deadline_at` is the clock start plus this many seconds. Default: no deadline. |
| `approval_ttl_s` | Approval time to live in seconds. Default `3600` (the fixture sets it; the SPEC default of 24 hours applies only when the host sets nothing). |
| `compaction_threshold` | Enables compaction (section 5). Absent: no compaction policy and no summarizer. |
| `sandbox` | `"snapshot"` selects the snapshot-capable fake sandbox; otherwise the fake sandbox has `supports_snapshot = false`. |
| `sandbox_result` | The sandbox ignores the script and returns this result (section 6.2). |
| `inline_limit_bytes` | Host setting of SPEC §5.10. Default 262144. |
| `max_snapshot_bytes` | Host setting of SPEC §5.10. Default none. |
| `frozen_system_prompt` | Host setting of SPEC §5: `true` keeps a session on the system prompt it has. Default `false`. |
| `expect_final_record_types` | After the last step, every listed record type appears at least once in the journal of the session of the last step. |

## 5. Fixture: the deployment every vector runs in

Create fresh state for each vector and run it from step 0. State that survives a simulated crash
(section 8.3) is all of it except the in-flight invocation: journal, clock, id generator, artifact
store, the model script position, tool handler state (a `sequence` keeps its position) and call
counters.

- **Clock.** A fake UTC clock that starts at `2026-12-23T00:00:00Z` and moves only through
  `advance_s` (and a tool's `advance_s`). Timestamps in the journal are rendered as RFC 3339 UTC with
  a `Z` suffix and no fractional seconds when there are none (`2026-12-23T00:01:00Z`).
- **Ids.** `IdGen.new_id(kind)` returns `{kind}-{n}` where `n` counts per kind from 1:
  `run-1`, `wake-1`, `call-1`, `generation-1`, `wake-2`, and so on. The core asks only for the kinds
  `run`, `wake`, `call` and `generation`, so call order inside the core fixes every value in the
  vectors (`run-1.t0.c0`, `call-1`, `wake-1`).
- **Session id.** `conf-session`. A step may name another session (section 8.1).
- **Deployment values.** `system_prompt = "You are an iris test agent. Use execute to call tools."`,
  `agent_id = "test-agent"`, model name `mock/model`, `message_id_horizon` 256, request audit off.
- **Principals.** User messages and cancels come from `{tenant_id: "tenant-1", actor_id: "user-1",
  scopes: ["sap:approve"]}`. The approver of an `approval.decision` is `user-1` of tenant
  `approver_tenant` of the input (default `tenant-1`) with `scopes = approver_scopes` of the input
  (default `["sap:approve"]`).
- **Journal.** Any implementation of the Journal contract, using the fake clock for lease expiry.
  A port's runner may run each vector against several backends.
- **Artifact store.** Content-addressed and in memory; the `artifact_id` of stored bytes is their
  lowercase hex SHA-256 (also `ArtifactRef.sha256`).
- **Registry.** In memory. `manifest()` lists tools sorted by name, then skills sorted by name.
  Registering a name again replaces the tool. `search_tools(query)` matches tools whose name or
  description contains the query, ignoring ASCII case; the bridge sorts results by name.
- **Compaction** (only with `compaction_threshold = T`). The policy compacts when the request
  message list that is about to be sent (system message included) has `floor(chars / 4) >= T`,
  where `chars` is the sum over messages of the number of Unicode code points of `content`
  (absent counts 0) plus, for every tool call, the code points of `function.arguments`. The summarizer
  ignores its input and returns exactly one message, `{role: "assistant", content: "(summary of
  earlier turns)"}`.
- **Budget and deadline.** Per the vector; the invocation's `deadline_at` is the harness's
  current deadline (section 8.2).

## 6. Scripted model and sandbox

### 6.1 Model script (`model`)

Each element answers one model call, in order. A call made after the script ran out fails with a
non-retryable `ModelCallError("no scripted model response left")`. Elements:

| `kind` | Fields | The fake model |
|---|---|---|
| `text` | `content`, optional `cost` | A client that does not stream: hands over no pieces and returns an assistant message with that text and no tool calls. Its events hold one `model.text_delta` when the text is non-empty, which the core ignores (SPEC §3.4). |
| `stream` | `pieces`, optional `cost`, `calls`, `content`, and at most one of `request_cancel_after`, `error_after` (with `message`, `retryable`), `crash_after` | A streaming client, see below. |
| `tool_calls` | `calls`, optional `cost` | Returns an assistant message with no text and the listed tool calls; no delta event. |
| `error` | `message`, `retryable` (default `true`) | Raises `ModelCallError(message, retryable)`. |
| `aborted` | `content`, optional `reason` | Returns a message with that text and the events `model.text_delta(content)` then `model.generation_aborted(reason)`. |

A `stream` element plays `pieces` (a list of strings) through the hooks of SPEC §3.4. For each `k`
from 0 to the number of pieces, in order:

1. if `k > 0`, call `on_text(pieces[k-1])`;
2. if `crash_after == k`, the worker dies (`simulated_crash`, section 8.3);
3. if `error_after == k`, raise `ModelCallError(message, retryable)` (`retryable` default `true`);
4. if `request_cancel_after == k`, set the cancel flag of the open run;
5. call `cancelled()`; if it returns true, raise a `ModelCallError`.

So the fake asks `cancelled()` before the first piece and after each one. If nothing stopped it, it
returns an assistant message whose text is `content` (default: the joined pieces) with the tool calls
of `calls` (as for `tool_calls`; default none). A `content` that does not continue the pieces tests
the mismatch rule of SPEC §5.3 Step B.

`cost`, when present, is the response's `usage.cost` (reported cost in USD); otherwise the response
has no usage. Every response has id `mock-response`, model `mock/model` and one choice. Raw request
and response payloads are not asserted.

A `tool_calls` entry in `calls` is `{id, code}`, an `execute` call whose `arguments` string is the
JSON text of `{"code": <code>}` written as follows: one space after the colon, non-ASCII characters
escaped as `\uXXXX` (lowercase hex, UTF-16 code units), `"` and `\` escaped, `\n \r \t \b \f` in
their short forms, other control characters as `\u00xx`. This exact text appears in
`expect_projection`. A runner MAY compare `arguments` as parsed JSON instead of as text. The call
may instead be `{id, name?, arguments}` where `arguments` is used verbatim as the arguments text and
`name` (default `execute`) is the function name; this expresses malformed calls. The ids the model
chooses are opaque; the core rewrites them (`tc0000000`, `tc0000001`, ...; SPEC §5.9).

### 6.2 Sandbox program and `sandbox_result`

The fake sandbox executes a line-oriented program. It is not a scripting language. Algorithm for
`execute(code, bridge, state_blob)`:

1. Split `code` into lines at `\n` (also `\r\n`). Drop lines that are empty after trimming
   whitespace or whose first non-space character is `#`. Trim the rest. The remaining list is
   indexed from 0.
2. Start at index 0, or at the integer in `state_blob` (ASCII decimal text) when one is given.
   Keep `results = []` and `stdout = []`.
3. For each line from the start index on:
   - `raise <text>`: stop and return `Failed(error = <text> trimmed, stdout = join(stdout, "\n"))`.
     (The prefix is the word `raise` followed by one space.)
   - `stdout <text>`: append `<text>` to `stdout` and continue.
   - Otherwise it is a host call: `<fn> <json>`. `fn` is the text before the first space; `<json>`
     is the rest, or `{}` when blank. Decode it with a lenient JSON decoder that also accepts the
     literals `NaN`, `Infinity` and `-Infinity` as non-finite numbers (two vectors rely on that to
     hand a non-JSON argument to a tool). It must decode to an object. Call
     `bridge.call(fn, object)` and append the returned value to `results`.
   - If the bridge raises the approval-park control signal (`ParkExecutionError`), return
     `Parked(pending_call, state_blob, stdout)` where `state_blob` is `str(index)` as ASCII bytes
     when the sandbox is the snapshot variant (none otherwise) and `stdout` is `join(stdout, "\n")`,
     the text printed so far in this pass. Any other bridge exception
     (the abort signal `AbortPassError`) propagates out of `execute` untouched.
4. After the last line return `Completed(output = results, stdout = join(stdout, "\n"))`.

On resume with a snapshot, execution restarts at the parked line itself (the bridge then serves the
approved call) and `results` and `stdout` start empty; the core prepends the earlier stdout (SPEC
§5.2). `Completed.output` is therefore the list of the return values of the host calls made in
this pass, one per call, including discovery calls.

Host functions the programs use: `tools.call` (`{"name", "args"}`), `tools.search` (`{"query"}`),
`tools.describe` (`{"name"}`), `skills.load` (`{"name"}`), `artifacts.read` (`{"artifact_id"}`).
See SPEC §3.3.

`sandbox_result` replaces the program: `execute` ignores `code`, `bridge` and `state_blob` and
returns the given result, a JSON object with `type` (`completed`, `failed` or `parked`) and that
result's fields (`output`, `stdout`, `error`, ...). Anywhere inside it, the object `{"$nonjson":
"nan"}` stands for a floating-point NaN, a value no JSON text can carry, so a vector can have the
sandbox return a non-JSON output.

## 7. Tools (`tools`)

A tool entry has `name`, `behaviour` and optionally `replay` (`safe` or `unsafe`, default
`unsafe`), `approval` (`none` or `required`, default `none`), `required_scope`, `verify_with`,
`reconcile_note` and `description` (default: the tool's name). It registers a `ToolSpec` with
those values, an empty `input_schema`, and `policy = {replay, approval, required_scope}`, plus a
handler that runs the behaviour. Every handler invocation, including each retry and re-execution,
increments a counter for the tool name; `expect_tool_calls` reads these counters.

`behaviour.type` values:

| `type` | Fields | Handler returns |
|---|---|---|
| `echo` | | `{"echo": <args>, "correlation_id": <ToolContext.correlation_id>}` |
| `constant` | `value` (default null) | `value` |
| `principal` | | The calling principal as JSON: `{"tenant_id", "actor_id", "scopes"}` |
| `not_json` | | A value that is not JSON (NaN) |
| `raise` | `message` (default `"tool exploded"`) | Does not return; throws an error with that message |
| `pending` | `wake_at`, optional `note` | A `Pending(wake_at, note)` result (null note when absent) |
| `artifact` | `data` (UTF-8 text) or `data_base64`, optional `mime_type` (default `text/plain`) | An `ArtifactRef` to bytes stored in the artifact store when the tool is registered |
| `sequence` | `values` (list of behaviours) | The k-th call (counting from 0) runs `values[min(k, len - 1)]`; the counter is per registered tool |

Any behaviour may carry `advance_s`: before the handler body runs, the fake clock moves forward
by that many seconds (it is added on top of the tool, outside the behaviour). Any behaviour may
carry `request_cancel: true`: while the handler runs, it sets the cancel flag of the open run (the
`run_id` of the session's latest `user.message`).

## 8. Steps and the runner algorithm

State: `session` (starts as `conf-session`), `env` (starts empty), the harness (deployment above,
`deadline_at`, a mutable `system_prompt`, which may be none, a mutable compaction policy).

For each step, in order:

1. **Select the session.** If `fork_to` is set: fork the current session at its tail offset into
   a new session named `fork_to` (a journal `fork(session, tail, fork_to)`), then `session = fork_to`.
   Otherwise if `session` is set, `session = <that value>`. The selected session stays selected for
   later steps.
2. **Clock and deadline.** If `advance_s`, advance the clock. If `clear_deadline`, set
   `deadline_at` to none. If `deadline_after_s`, set `deadline_at` to now (after the advance) plus
   that many seconds.
3. **Deployment and journal changes**, in this order, all before the call: `set_system_prompt`
   (the deployment's system prompt from this step on, section 8.1); `add_tools` (register
   each tool as in section 7, replacing a tool of the same name); `remove_tools` (unregister
   those names); `stop_compacting` (no compaction policy from now on); `sandbox_result`
   (from this step on the sandbox returns that result, as for the vector-level key of
   section 6.2); `crash_after_record`;
   `replay_append_of`; `conflicting_replay_of`; `tamper_anchor_version`.
4. **Snapshot** the number of records in `session`'s journal and of its client stream events.
   Assertions on "records of this step" and "stream of this step" cover everything appended after
   this point (so the `tamper_anchor_version` record from step 3 is not in the slice, while the
   `tamper_step_key` record from step 8 is).
5. **Build the input** from `input` (section 8.4), after substituting placeholders (section 8.5).
   If `request_cancel` is set, call the journal's `request_cancel(session, <its value>)` now.
6. If `pre_lease`: acquire a lease on `session` for 60 seconds from now and hold it during the call.
7. **Call** `drive(session, input, deps, budget, deadline_at)`. If `crash_at` is set, give the
   core a crash hook for this call (section 8.3). Catch the simulated crash and the unsupported
   anchor error (below). Release the `pre_lease` lease afterwards, whatever happened.
8. If `tamper_step_key`: tamper with the journal (section 8.3).
9. **Assert**, in this order (a failure fails the vector, naming the step index): `expect_artifact_spill`,
   the record/stream sequence checks, `expect_projection`, `expect_system_prompt`,
   `expect_unique_call_ids`, `expect_execute_contents`, `expect_step_result`, `expect_record_fields`,
   `expect_stream_fields` and `expect_execute_content_fields`, `expect_outcome`, `expect_step_keys`,
   `expect_execute_statuses`, `expect_sanitized`, `expect_tool_calls`, and finally the invariants
   (section 10). The order does not change verdicts; it only decides which failure is reported.
10. **Update `env`** when the call returned `TurnParked` (section 8.5).

After the last step, check `expect_final_record_types`.

**`expect_raise`.** A step either returns an outcome or raises. If `drive()` raises an error that
has a code in the table below and `expect_raise` equals that code, the step has no outcome
(`expect_outcome` is skipped; records and stream assertions still run). If it raises anything
else, or raises a different code, the vector fails. If `expect_raise` is present and `drive()`
returned, the vector fails.

| Code | Raised when |
|---|---|
| `simulated_crash` | The injected worker death of `crash_at`, `crash_after_record` or a `stream` element's `crash_after` (sections 6.1, 8.3). |
| `unsupported_anchor` | The latest compaction anchor's `anchor_version` is missing or not 2 (SPEC §5.8): the drive fails explicitly and appends nothing. |
| `journal_integrity` | An append was rejected as an idempotency key reused with a different payload (SPEC §5.1 step 4): `drive()` fails with an integrity error and returns no outcome. |

### 8.1 Step keys: scenario control

| Key | Value | Effect |
|---|---|---|
| `input` | object | Required. The input to deliver (section 8.4). |
| `session` | string | Run this step, and later ones, on that session id (created by its first user message). |
| `fork_to` | string | Fork the current session at its tail into this id and run this step, and later ones, on the fork. |
| `advance_s` | number | Advance the clock by this many seconds before the call. |
| `deadline_after_s` | number | Set the invocation deadline to now plus this many seconds. |
| `clear_deadline` | `true` | Remove the deadline. |
| `request_cancel` | run id | Set that run's cancel flag before the call (SPEC §3.1). |
| `pre_lease` | `true` | Another party holds the session lease for the duration of the call (the call must return `session.busy`). |
| `set_system_prompt` | string or `null` | The system prompt the deployment names from this step on. `null`: it names none. A message that starts a run takes up a changed prompt (SPEC §5.2), unless the vector sets `frozen_system_prompt`. |
| `stop_compacting` | `true` | Remove the compaction policy. |
| `add_tools` | list of tool entries | Register or replace tools before the call (manifest changes; SPEC §5.3 Step A). |
| `remove_tools` | list of names | Unregister tools before the call. |
| `sandbox_result` | object | From this step on the sandbox ignores the script and returns this result (section 6.2). It models a sandbox that fails on a later pass, for example after a worker crash. |
| `save_wake_as` | string | When the call returns `TurnParked`, also store its `wake_id` in `env` under this name (placeholder `$<name>`). |

### 8.2 Deadline

`deadline_at` starts as `deadline_after_s` of the vector (or none) measured from the clock start,
and persists across steps until a step changes it.

### 8.3 Fault injection and tampering

A port needs a way to make the worker die at a chosen point and a way to change the stored journal
between calls. Both can be implemented at the journal or core boundary.

**Crash mechanism.** A simulated crash MUST (a) abort the `drive()` call, (b) not be catchable by
the core, a sandbox adapter or a tool handler (it is not an ordinary error: it is not converted
into a tool error or a failed turn), and (c) reach the runner as the `simulated_crash` code. It
fires once. Anything committed before it stays committed; nothing the dying invocation held in
memory survives. The lease is released or expired by the time the next step runs.

| Key | Value | Effect |
|---|---|---|
| `crash_at` | `"after_step.started"` | Crash once the `step.started` record of a tool dispatch is committed and before the handler runs (SPEC §5.4). The point `before_step.completed` (handler returned, completion not yet committed) is also defined by the reference implementation but no vector uses it. |
| `crash_after_record` | record type, e.g. `"compaction"` | Wrap the session's journal: the first append made after this step starts that contains a record of that type is committed in full, then the call crashes. The wrapper stays installed and never fires again. |
| `replay_append_of` | record type, e.g. `"step.started"` | Wrap the journal: the first append containing a record of that type is not committed; the journal answers it exactly as if an earlier commit with the same idempotency key already existed (`replayed = true`, nothing written). This models a worker whose lease was fenced (SPEC §5.1, §5.11). Fires once. |
| `conflicting_replay_of` | record type, e.g. `"step.started"` | Wrap the journal: the first append containing a record of that type is not committed; the journal rejects it as an idempotency key reused with a different payload (`IdempotentReplayError`, SPEC §5.1 step 4). Fires once. Pair it with `expect_raise: "journal_integrity"`. |
| `tamper_step_key` | `true` | After the call, append to the session (under a fresh lease, with a unique idempotency key) one `step.started` with the same `step_key`, `tool`, `run_id` and `pass_id` as the latest `step.started`, with `attempt` 2 and `args_hash` equal to 64 `f` characters. The next replay must see an identity mismatch. |
| `tamper_anchor_version` | integer or null | Before the call, append a copy of the latest `compaction` record with `anchor_version` set to the value (`null` removes it) and its `offset` cleared, so it becomes the latest anchor. |

### 8.4 Inputs (`input.type`)

| `type` | Other fields | Built input |
|---|---|---|
| `user.message` | `text`, optional `message_id`, `attachments` (list of artifact refs) | `UserMessage` from the default principal |
| `approval.decision` | `call_id`, `approved` (default `true`), `approver_scopes`, `approver_tenant`, optional `reason` | `ApprovalDecision` with the approver of section 5 |
| `resume.delay` | `wake_id` | `ResumeDelay(wake_id)` |
| `cancel` | optional `reason`, `run_id` | `Cancel` from the default principal |

### 8.5 Placeholders and `env`

Any string value in `input`, `expect_outcome`, `expect_record_fields` and `expect_stream_fields`
that starts with `$` is
replaced by `env[<rest of string>]` before use. `env` is read as it stood at the start of the step
and updated after the step's assertions: whenever the call returned `TurnParked`, set
`park.wake_id` to its `wake_id`, `park.call_id` to its `call_id` (empty string when none), and
`<name>` to its `wake_id` when the step has `save_wake_as`. A placeholder with no entry fails the
vector.

## 9. Assertions

"The slice" is the records (or stream events) appended since the snapshot of step 4. Types are
the `type` strings of the wire records and events (SPEC §2; the schema lists them). Unless stated,
a list is compared whole and in order. A run's `user.message` also puts `turn.started` on the
stream (SPEC §2.6), so it appears in every `expect_stream` that covers one.

| Key | Semantics |
|---|---|
| `expect_outcome` | Object. `type` must equal the outcome's `type` (`turn.done`, `turn.parked`, `turn.failed`, `session.busy`, `input.rejected`, `noop`). Every other key is a field that must equal the outcome's field (`stop_reason`, `reason`, `wake_id`, `wake_at`, `call_id`, `park_reason`, `code`, `error`, `session_id`); a field the outcome leaves empty is `null` (vectors name only fields that the outcome type has). Containment: fields not listed are not checked. For `turn.parked` the outcome's `wake_id` must also be non-empty. |
| `expect_records` | Exact list of the slice's record types, in order (`[]` means nothing appended). |
| `expect_stream` | Exact list of the slice's client stream event types. |
| `expect_records_contain` | Each listed type occurs somewhere in the slice (containment). |
| `expect_no_records` | None of the listed types occurs in the slice. |
| `expect_stream_contain` | Each listed type occurs in the stream slice (containment). |
| `expect_tool_calls` | Object name → count: the handler counter of each named tool, accumulated from the start of the vector (not per step), must equal the count. Unlisted tools are not checked; a tool that never ran has 0. |
| `expect_step_keys` | Exact list of `step_key` of every `step.started` record in the whole session journal, in order (a retried step repeats its key). |
| `expect_execute_statuses` | Exact list of `status` of every `execute.result` in the whole journal. |
| `expect_execute_contents` | Exact list of `content` text of every `execute.result` in the whole journal. |
| `expect_execute_content_fields` | A list with one entry per `execute.result` in the whole journal (same length). An entry is `null` (skip) or an object path → value: parse the result's `content` as JSON and require the value at each path to equal the given one. Paths and equality as for `expect_record_fields`. Containment: other fields are not checked. |
| `expect_step_result` | The `result` of the latest `step.completed` in the whole journal equals this JSON value. |
| `expect_system_prompt` | The content of the first (system) message of the latest model request equals this text. |
| `expect_unique_call_ids` | When `true`: the tool-call ids over all `assistant.message` records of the journal are pairwise distinct. |
| `expect_artifact_spill` | When `true`: the latest `execute.result` has an artifact reference. |
| `expect_sanitized` | Exact list of the types of the records in the whole journal that carry `sanitized: true`, in order. |
| `expect_projection` | Exact list of wire messages: the SPEC §5.9 projection of the whole session journal given no system prompt (so there is no system message unless a `runtime.update` carries one), each message as JSON with null members omitted (`role`, `content`, `tool_calls`, `tool_call_id`; a tool call is `{id, type: "function", function: {name, arguments}}`). Objects compare by member, not by order. `arguments` and `content` are texts compared exactly. The vectors that use it contain no compaction record. |
| `expect_record_fields` | List of checks `{type, index?, fields}`. Take the records of that `type` in the whole session journal in order; `index` (default 0, negative counts from the end) selects one, and it must exist. `fields` maps a path to an expected value. The record is the full JSON form of the record (every field, null ones included). A path is dot-separated members; a numeric segment indexes an array (`approver.scopes.0`, `diff.added_tools`). A path that does not exist reads as `null`. Values compare as JSON equality (array order matters, object members do not). Containment: other fields are not checked. String values may be placeholders (section 8.5). |
| `expect_stream_fields` | Like `expect_record_fields`, over the client stream events of the session: `index` counts events of that `type` in the whole session stream. |
| `expect_final_record_types` | Vector-level. See section 4. |

Exact-versus-containment summary: `expect_records`, `expect_stream`, `expect_step_keys`,
`expect_execute_statuses`, `expect_execute_contents`, `expect_sanitized` and `expect_projection`
compare whole lists. `expect_outcome`, `expect_record_fields`, `expect_stream_fields`, `expect_execute_content_fields`,
`expect_records_contain`, `expect_stream_contain` and `expect_no_records` check only what they
name.

`expect_record_fields` is how vectors pin values that must be identical in every port: ids
(`call-1`, `wake-1`, `generation-1`), step keys (`run-1.t0.c0`), `expires_at`, `required_scope`,
`args_hash` (SHA-256 of the canonical JSON of `{"tool", "args"}`, SPEC §4) and the SHA-256 of the
request message list (`messages_sha256`).

## 10. Invariants

After every step the runner checks these for the session, whether or not the vector mentions them.

**Request reconstruction and wire validity.** For every `llm.request` record in the session
journal: rebuild the message list by projecting the records before it (SPEC §5.9, starting at the
latest compaction anchor before it; the first message is the `system_prompt` of `session.created`, or
of that anchor, until a later `runtime.update` with a `system_prompt` replaces it). Then:

1. `message_count` equals the list length and `messages_sha256` equals `sha256_hex` of the list,
   where each message is serialized as in `expect_projection` (null members omitted) (SPEC §5.4,
   Step B).
2. The list is wire-valid:
   - it is non-empty, and its first message has role `system` and non-empty content;
   - an `assistant` message has non-empty content or at least one tool call; the message at
     position `i + 1 + k` after it exists for every tool call `k` (0-based), has role `tool`, has
     `tool_call_id` equal to that call's id and non-empty content;
   - a `tool` message belongs to the nearest preceding message that is not a `tool` message; that
     message must be an `assistant` message and list the tool message's `tool_call_id` among its
     calls;
   - any other message has non-empty content.

**No private data on the client stream.** Serialize every client stream event of the session as
JSON text and concatenate. The text must contain none of the substrings `tenant-1`, `user-1`,
`state_blob`, `raw_response`, `system_prompt` (the principal, snapshot, raw model payload and system
prompt all stay in the journal; SPEC §5.12). Vectors avoid these words in their own texts.

## 11. What a port may normalise

- Error and outcome spelling: use the codes above for `expect_raise`; a port may map them from its
  own error types. Outcome and record types use the wire strings.
- The text of an `arguments` string may be compared as parsed JSON (section 6.1).
- The representation of numbers, NaN, absent versus null, and lone surrogates (sections 2, 3, 6.2)
  is the port's own, within the rules stated there.
- The JSON key order of anything is irrelevant, except where a vector compares text
  (`expect_execute_contents`, `expect_projection` `content`, canonical JSON), which must match
  byte for byte.
- Everything else is exact: ids, timestamps, hashes, record and stream event order, tool call
  counts, step keys and the verbatim error envelopes in `expect_execute_contents` and
  `expect_projection`.

## 12. Journal contract vectors

Backend-level checks (leases, compare-and-swap, idempotency, outbox, fork) are not drive
scenarios. They live in `journal.json` and are documented in `journal.md`.

## 13. Host liveness (`host.json`)

This suite tests a host, not the core alone (SPEC §3.6). The runner puts the **host under test**
(its entry point, its delivery and its timers) around the fixture of section 5. Everything after the
first message must come from the host; the only other client input is the cancel a vector asks for.

The file has `v`, `description` and `vectors[]`. Vector keys:

| Key | Meaning |
|---|---|
| `name`, `description` | Identifier and prose. |
| `tools` | As in section 7, with `name`, `replay`, `approval`, `required_scope` and `behaviour` only. |
| `model` | The model script of section 6.1. |
| `approval_ttl_s` | As in section 4. Default `3600`. |
| `crash_after_record` | As in section 8.3: the worker dies once, right after committing the first append that holds a record of this type. What the host stored durably survives. |
| `cancel_after_s` | This many seconds after the start the client asks the host to cancel `run-1`. |
| `expect_stream_end` | Partial event objects that match the last events of the whole client stream, in order. |
| `expect_tool_calls` | Tool name → number of handler calls, compared exactly. |

Algorithm:

1. At `2026-12-23T00:00:00Z` deliver one `user.message` with text `go` to session `conf-session`.
   Each invocation has 300 seconds. A client request is delivered once, even if the worker dies.
2. Take the next due timer or client cancel in time order, advance the clock to it and deliver it. A
   timer delivery that fails or crashes is delivered again, at most 3 attempts in all.
3. Stop when nothing is left. More than 20 deliveries fail the vector.
4. Check that the stream holds exactly one `turn.done`, then the two `expect_*` keys.
