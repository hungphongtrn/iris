# Design decisions

[`spec/SPEC.md`](spec/SPEC.md) defines what iris does. This file explains the choices behind
it, the limits this version accepts on purpose, and how the spec may change. If the two ever disagree, the
spec wins and this file is the one to fix.

## Changing the spec

- The spec is frozen at `v0.2.0`. A change to `spec/**` (SPEC.md, `schema.json`, conformance
  vectors) needs a real failure trace (journal records from an actual agent) or a script that
  reproduces the failure against the reference, attached to a new entry in this file, and a
  conformance vector that pins the fix. A hypothetical scenario is not enough.
- The same rule covers each implementation's core state machine (for Python,
  `examples/iris-py/iris/core/`). Adapters, infrastructure, benchmarks and docs may change
  freely, under the implementation's own test gate.
- Regression tests that pin spec behaviour change only together with an approved spec change.
- After real traffic, one clean-up pass will remove special cases (see "Spec clean-up plan"
  below).

### Exception: port readiness (approved by the maintainer, no trace)

Before the first public release the spec was made portable without changing behaviour. Every
new rule describes what the Python reference already did; the full Python gate passed unchanged.

- SPEC: exact canonical JSON (integers of any size, escapes, rejected values); a normative
  CodeMode sandbox section; `state_blob` private to its writer; journal interchange; which ids
  are normative (§2.9); null vs omitted per hash input (§2.10); `unknown_tool` results carry
  `tool`; neutral wording in place of Python terms; §6 lists the actual suites.
- `schema.json`: patterns valid in ECMA-262 and Rust `regex` (the surrogate exclusion is now
  prose plus `schema_cases.json`), per-property titles removed, `$defs` names informative.
- Conformance: `README.md` (runner contract), portable `expect_raise` codes, new drive vectors
  and field pins in `vectors.json`, `journal.json`/`journal.md` (journal contract), more
  `canonical.json` cases and a `reject` list.

### Exception: 0.2.0 safety fixes (approved by the maintainer; traces are reproductions)

An external review found safety gaps. Each was reproduced against the reference with the
in-memory adapters, and each fix is pinned by a regression test and a conformance vector.
Behaviour changes on purpose:

- **Parked calls resolve first (§5.4, §5.5).** A step with a `tool.parked` is answered from its
  park before the live registry or policy, and the tool and arguments must match on both the
  approved and rejected branches. Before, a policy changed to no approval while parked let a
  rejected call run.
- **Failed passes report unconfirmed steps (§1, §5.3).** Every error `execute.result` marks the
  call's unsafe started steps `step.unconfirmed` (`reason="pass_failed"`) in the same append and
  lists them in a top-level `unconfirmed` array, kept outside any capped preview. Before, the
  model saw only `error` and could repeat the call. This removes the "late unconfirmed
  warning" limit.
- **Non-dispatch errors are journaled (§5.4).** `unknown_tool`, `tool_unavailable` and
  `invalid_arguments` answers are written as `step.completed` with `tool` and `args_hash`, so a
  replay after a crash, delay or deadline cannot dispatch a tool that was unknown the first
  time. Step numbering is unchanged.
- **Compaction boundary (§5.8).** An anchor may be appended only when idle or between completed
  turns; every compactor must check it. Before, an outside compactor could hide an open park,
  and the decision or wake that followed was silently dropped.
- **Stale decisions (§5.2).** A redelivered decision recovers a run only while its call has no
  `execute.result`; otherwise it is `NoOp(stale_approval)`.
- **`user.message.session_id` (§2.5, §5.8)** must be written; readers fall back to the
  `session.created` session id, so a record without it reads as inherited on a fork.

Anchors written by 0.1.0 that name an already answered approval can still recover a stale
decision; 0.1.0 had no production deployments.
### Exception: 0.2.0 correctness fixes (approved by the maintainer; traces are reproductions)

- **LLM turns count responses (§5.1, §5.3).** `max_llm_turns` counts turns that received an
  `llm.response`; retries of one turn are bounded by `restart_limit` only.
- **Lease safety (§3, §5.1, §5.11).** The lease padding is a setting; lease expiry must exceed
  the worker's kill time plus clock skew, and every model, tool and sandbox call gets
  `deadline_at` and must finish before it. No lease stops a request already sent, so unsafe tools
  that need exactly-once effects deduplicate on `correlation_id`.
- **Forks (§5.8).** Only a new `UserMessage` closes an inherited run; other inputs on a fork are
  `NoOp` with no writes.
- **Policies (§2.1).** `required_scope` without `approval="required"` is invalid.
- **Integrity errors (§5.1).** A replayed append with a different payload raises a
  non-retryable `journal_integrity` error instead of `SessionBusy`.
- **Tenants (§5.7).** An approver must belong to the open run's tenant unless the deployment
  opts in to cross-tenant approval.

## Road to 1.0

The spec is not reopened by review. Between releases a change needs a real trace or a
reproduction against the reference, and it lands with a conformance vector so it cannot regress.
Anything else goes to "Deferred" below and does not block a release.

1.0 ships when all of these hold:

1. **Large values leave the record.** `step.completed.result` and `tool.parked.state_blob` spill
   to the `ArtifactStore` above a size limit. This changes the record shape, so it must land
   before 1.0.
2. **Every deferred item is decided**, where "not in 1.0" is a decision.
3. **A second implementation** in another language passes every suite in `spec/conformance/`.
4. **Real traffic.** A few weeks of real agent traffic produce no new P0.

After 1.0, changes follow §6: additive ones in 1.x, breaking ones in a new major version.

### Deferred

- **Token streaming.** This version streams nothing during a model call (§5.12).
- **Closing superseded runs.** A run replaced by a new message gets no terminal record.
- **Merging consecutive user messages** in projection rather than in the model client (§5.9).
- **Integer range.** Canonical JSON keeps integers exact at any size; capping at 64 bits is open.
- **Integrity-error wakes.** The Lambda reference neither redelivers nor dead-letters a wake that
  hits `journal_integrity`; it only logs it. Dead-lettering it would keep the wake for redrive.
- **Fork vs. cancel.** A fork writes explicit `execute.result` records for unanswered calls,
  while cancel and supersede synthesize them in projection. Both are deterministic and
  wire-valid; this stays unless a trace shows a problem.
## Core design

- **No workflow engine.** iris keeps its own append-only journal in the host's database. A
  durable-execution engine (Temporal, DBOS and similar) would add a server or a runtime that has
  to own the process, which a serverless host cannot give it. `drive()` is a pure step: it never
  sleeps, never owns a timer and never imports database, HTTP or SDK code.
- **Waiting is data.** An approval, a delayed retry and a deadline are all parks written to the
  journal. The compute is released, and the host arms a wake-up that calls `drive()` again.
- **One `execute` tool.** The model gets a single static CodeMode tool and calls real tools from
  a sandboxed script, so adding a tool or skill never changes the tool list or the cached prompt.
- **One writer per session.** Each session has a fenced lease, and every append is a
  compare-and-swap on the journal offset. Client stream events are written in the same append
  (transactional outbox), so the stream can never show something the journal does not have.
  A busy session is a retryable answer; there is no per-session queue.
- **Canonical JSON** (an RFC 8785 profile) is used for every hash, so step keys and argument
  hashes match across language implementations.

## Side effects fail closed

- **Intent first.** `step.started` is committed before a tool is dispatched. A safe tool whose
  result was lost is re-run up to `restart_limit`. An unsafe tool is never re-dispatched: its
  result becomes an enriched `unconfirmed`, and the model checks the outcome with a read tool.
- **Abandoning a run still warns.** Every run end (`turn.done`, `turn.failed`, a new message, a
  cancel, a fork closing an inherited run) and every `replay_diverged` abort marks each unsafe
  step that has a `step.started` and no result as `step.unconfirmed`, in the same append. A tool
  missing from the registry counts as unsafe.
- **Replay is checked.** Tool name and `args_hash` are verified for every `step.started`, with a
  result or without one; a mismatch is `replay_diverged`, never a re-run.
- **Approval resume.** A resumed pass uses the sandbox snapshot of the call's most recent decided
  park. A redelivered decision or wake that recovers a run always re-enters the pass and the run
  loop.

## Delivery

- **Inputs arrive at least once.** A `UserMessage` is deduplicated only by `message_id`. A
  message without one always starts a new run, so hosts must send an id with any message they
  might redeliver. Accepted ids survive compaction in a bounded horizon on the anchor.
- **Redelivery.** A redelivered id resumes a crashed open run, and also resumes a deadline pause.
  On an approval or delay park it returns `NoOp` carrying `park_reason`, `wake_id` and `wake_at`,
  so the host can re-arm the wake.
- **`NoOp` versus `InputRejected`.** Stale approvals, stale wakes, unknown sessions and an idle
  cancel are normal at-least-once noise and return `NoOp`. `InputRejected` is only for a real
  refusal, such as an approver without the required scope: nothing is appended and the
  park stays open.
- **Wake liveness.** The host keeps a wake armed for every delay and deadline park. Arming the
  same `wake_id` again must be harmless, and a host must not count an existing timer as armed if
  that timer may already have fired.
- **Bounded waits.** Every loop has a per-run counter that survives compaction:
  `max_wakeups` for delay parks and `max_deadline_continuations` for deadline pauses without
  progress.

## History and compaction

- **Append-only, frozen prefix.** The journal is never rewritten. A compaction anchor is a
  checkpoint holding everything later drives need (frozen system prompt, counters, the open
  run's principal, origin, latest approval and latest wake), so no code path reads behind it. An
  anchor with an unknown `anchor_version` fails instead of being guessed at.
- **Tool-call ids are iris's own.** Model-supplied ids are replaced at ingress by `tc{seq}` from a
  session counter (the model's id stays in `llm.response`), so ids are unique without a history
  scan.
- **`llm.request` stores the wire fields, the message count and a SHA-256 of the message list**,
  not the messages. Full-request audit is an optional host setting.

## Values and names

- Tool results and script output are strict JSON; anything else is a tool error, and a non-JSON
  result from an unsafe tool is unconfirmed because the effect may have happened.
- Untrusted text (user text, tool and sandbox output, model text) is sanitized once, on entry:
  NUL and unpaired surrogates become U+FFFD. Only core sets `sanitized` and `raw_sha256`;
  callers' values are ignored. Identity and configuration fields are rejected, not repaired.
- Tool and skill names are ASCII, `^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$`. Adapters for external
  tool sources (for example MCP) must map or reject other names.
- `schema.json` uses only portable regular expressions; `schema_cases.json` holds the values
  every implementation must accept or reject.

## Budgets and forks

- Turn and cost budgets gate model calls; execution limits belong to the sandbox. The cost limit
  is checked before each model call (`cost >= max_cost_usd`), so a run may overshoot by at most
  one call.
- A fork starts with no active parks. An inherited open run is closed on the fork's first input
  with `turn.failed` (`fork_closed_inherited_run`), and inherited in-flight calls are answered
  `forked_in_flight`. A crashed session cannot be replayed on a fork by redelivering its
  `message_id`.

## Known limits

Accepted on purpose; each is fixed only if a real trace shows it.

- **Compaction inside `drive()` holds the lease** while the summarizer runs, so with a model
  summarizer the session is busy for that call. External compactors summarize off-lease (§5.8).
- **Hot sessions.** One writer per session and no queue: a session does at most one turn at a
  time, and contending callers retry with backoff.
- **Unreadable snapshots fail the pass.** A sandbox that cannot decode a `state_blob` may
  return `Failed` instead of replaying from the start (§3.3); the Python reference does.
- **Lease expiry instant** is unspecified: whether a lease is still held at exactly
  `expires_at`. The journal vectors avoid that instant; Postgres treats it as expired.
- **Dead-lettered wakes** have no redrive tool; the next message or wake re-arms the park through
  the `NoOp` park fields.

## Spec clean-up plan

A proposal, not part of the spec. After real traffic, one pass may remove the special cases below.
Each removal is a spec change and follows the rule above.

### Axioms the spec should reduce to

| # | Axiom |
|---|---|
| A1 | **One writer.** Each session has one fenced lease; every append is atomic, checks token and offset, and carries its own stream events. |
| A2 | **Intent first.** Every side effect is journaled before dispatch; an interrupted unsafe effect becomes `unconfirmed`, is never retried, and stays visible to the model even if its run is abandoned. |
| A3 | **One wait, one key.** Each park has a unique `wake_id` (approval: also `call_id`), and only that key, or an explicit supersede or cancel, ends it. No timers in the core. |
| A4 | **At least once.** An input is applied once; redelivering the input that was driving a crashed run resumes it; anything else is a `NoOp`. |
| A5 | **Every loop is bounded** by a per-run counter that survives compaction. |
| A6 | **Append-only history.** The prefix is frozen, and a compaction anchor holds everything needed to never read behind it. |
| A7 | **Clean boundary.** Untrusted values are sanitized to strict JSON once, on entry; unsafe identity and configuration are rejected. |

### Candidates

Already done in v0.1.0: the no-`message_id` resume heuristic is gone (a message without an id
always starts a new run), abandoning a run marks in-flight unsafe steps unconfirmed, and the
separate `run.counters` record is removed.

| Rank | Candidate | Replace with | Removes | Risk |
|---|---|---|---|---|
| 1 | Turn-wide step numbering | `step_key = {run_id}.{tool_call_id}.c{n}`, counting from 0 in each execute call (call ids are already unique) | the cross-pass step cursor, `execute.result.next_step_index`, snapshot cursor arithmetic | low semantics, medium churn; tool `correlation_id` format changes |
| 2 | A duplicate message resumes a deadline pause | a duplicate id on any park returns `NoOp` with the park, and the host re-arms the wake | the only input that ends a wait without its key (restores A3), a second `wake.consumed` path | medium-low; recovery waits for the scheduled wake (about a minute) |
| 3 | Legacy tolerance | tool-call and pass ids are unique by construction; anything else is an invalid journal | `pass_id`-missing fallbacks, repeated-id pairing in projection | low |
| 4 | Undecided-park re-fencing | `tool.parked` and `turn.parked` are one atomic append, so an undecided park without its fence is a corrupt journal (keep a fail-closed check) | the re-announce path | low |
| 5 | Cancel check inside the loop | `Cancel` is one atomic append including `turn.done`; the lease already stops it racing a drive | the half-cancelled state | low |
| — | Snapshot resume | always replay from line 1 with cached steps, as delay, deadline and crash recovery already do | `state_blob`, `supports_snapshot`, stdout carry-over, a second cursor rule | high: drops a feature and requires deterministic scripts |

Checked and kept: repeated-wake recovery and redelivered-decision recovery (real A4 cases; they
could share one "the key that last advanced the run resumes it" anchor field), the 2 s early-wake
tolerance, reading a naive `wake_at` as UTC, and NUL replacement.