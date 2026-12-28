# Design decisions

[`spec/SPEC.md`](spec/SPEC.md) defines what iris does. This file explains the choices behind
it, the limits this version accepts on purpose, and how the spec may change. If the two ever disagree, the
spec wins and this file is the one to fix.

## Changing the spec

- The spec is frozen at `v0.5.0`. A change to `spec/**` (SPEC.md, `schema.json`, conformance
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

## 0.3.0

The findings come from a port of iris to another host. Each behaviour change was reproduced against
v0.2.0 with the in-memory adapters. A per-session message queue was considered and rejected for the
core: which messages wait, merge, replace one another or expire is the host's policy, and the
outbox cannot be written without the lease, so the core could not even announce a queued message.
A busy session stays `session.busy`.

### Interrupt

- **Changed.** Lease-free `request_cancel` / `cancel_requested` on the `Journal` (one flag per run);
  `Cancel.run_id`; a live driver polls the flag. A cancelled or superseded run's unanswered calls get
  an `execute.result` listing `completed_calls` and `unconfirmed` (SPEC §3.1, §5.2, §5.3).
- **Why.** A user could not stop a running turn, and the model was not told what had already run.
- **Reproduction.** Deliver `cancel` while a slow tool runs: `session.busy` (`lease_held`). The
  script's next call still starts and no `cancel.requested` is journaled. The slow tool's result is
  journaled but the model is told only `{"status":"unconfirmed",...}` or `{"status":"interrupted"}`.
- **Vectors.** `flag_during_a_tool_call_stops_before_the_next_call`,
  `flag_before_an_approval_requiring_call_asks_no_approval`, `flag_of_another_run_is_ignored`,
  `cancel_naming_another_run_is_a_noop`, `flag_on_a_crashed_run_ends_it_on_redelivery`,
  `cancel_while_parked_keeps_completed_calls`, `supersede_while_parked_keeps_completed_calls`,
  `cancel_after_a_crash_lists_completed_and_unconfirmed_calls`,
  `large_completed_result_on_cancel_spills_and_keeps_status_and_calls`,
  `flag_during_a_generation_records_interrupted_text`,
  `flag_with_no_text_yet_records_no_assistant_message`,
  `crash_mid_generation_records_no_interrupted_text_even_when_flagged`,
  `fork_ignores_a_flag_for_the_inherited_run`, `flag_ends_a_run_behind_a_compaction_anchor`;
  `journal.json`:
  `request-cancel-while-leased-changes-nothing-else`, `request-cancel-is-per-run-and-idempotent`,
  `request-cancel-of-unknown-session-is-ignored`, `fork-does-not-inherit-the-cancel-flag`.

### Host liveness

- **Changed.** The host guarantees progress for every accepted run and every park, approvals
  included, without further client input; hosts give every message a `message_id` (SPEC §3.6). The
  rule that no sweep for unwoken parks is required is gone.
- **Why.** Nothing moved a session whose client had gone.
- **Reproduction.** An hour past a 60 s approval expiry the run is still parked. An hour after a
  worker crash the last record is `llm.request` and the turn is open.
- **Vectors.** `host.json`.

### Early lease takeover (wording only)

- **Changed.** A journal may grant a lease before the previous TTL has passed when the holder can
  no longer append (SPEC §3.1).
- **Why.** A host that knows the old worker is gone should not stay busy until the TTL ends.
- **Reproduction.** After a worker is killed, a redelivery 0 s or 299 s later is `session.busy`; one
  301 s later is `turn.done`.
- **Vectors.** None.

### Live text

- **Changed.** `ModelClient.complete` takes `on_text` and `cancelled`; each piece is committed as a
  `text.delta`; lost generations get `generation.aborted`; an interrupted reply is journaled and
  projected (SPEC §3.4, §5.3, §5.12).
- **Why.** Users saw nothing during a model call, and could not stop one and keep what they had read.
- **Reproduction.** Nine seconds into a model call the client has 0 events, then one `text.delta` of
  812 characters. After a crash in the model call and a redelivery the stream is `text.delta`,
  `turn.done` with no `generation.aborted`. A partial answer the user read is not in the next
  request.
- **Vectors.** `several_pieces_give_several_text_deltas_that_join_to_the_answer`,
  `surrogate_pair_split_across_pieces_is_joined`,
  `reply_text_that_does_not_match_the_pieces_is_retried`,
  `error_after_pieces_aborts_the_generation_and_retries`,
  `crash_mid_generation_emits_generation_aborted`,
  `superseding_a_crashed_generation_aborts_it_in_the_same_append`.

### Bounded step (wording only)

- **Changed.** "Synchronous" became "one bounded step", single-flight per session; blocking or async
  code is not fixed (SPEC §5).
- **Why.** The old word ruled out hosts that have only asynchronous I/O.
- **Reproduction.** Not reproducible by running: on such a host a synchronous `drive()` cannot call
  a model or a tool.
- **Vectors.** None.

### Large values

- **Changed.** Snapshots and tool results above `inline_limit_bytes` go to the `ArtifactStore`
  (`tool.parked.state_artifact`, `step.completed.result_artifact`); `max_snapshot_bytes` fails the
  run with `snapshot_too_large` (SPEC §5.10).
- **Why.** One record could be too large for the journal's store.
- **Reproduction.** A script holding about 8 MB in a variable parks with a 10,673,644-byte
  `state_blob` in one record. A store with a row limit refuses the append and the park is lost.
- **Vectors.** `snapshot_past_the_inline_limit_spills_and_resumes`, `snapshot_too_large_fails_the_turn`,
  `large_tool_result_spills_and_the_script_sees_it_in_full`.

### Computer files (wording only)

- **Changed.** iris does not manage the life of a sandbox or a computer; files a finished command
  wrote must be durable (SPEC §1).
- **Why.** The old non-goal did not say what a tool backed by a machine must keep.
- **Reproduction.** A file tool acknowledged a write; its machine was removed right after the turn
  and the files were lost.
- **Vectors.** None.

### `turn.started`

- **Changed.** A stream event with the run id, message id, text and attachments of the message that
  starts a run (SPEC §2.6).
- **Why.** Clients could not show the user's message from the stream, or learn the `run_id` to
  cancel.
- **Reproduction.** The client events of a whole turn are `text.delta`, `turn.done`; none carries
  the user's message or its id.
- **Vectors.** `turn_started_carries_the_sanitized_message_once`.

### Fork storage (wording only)

- **Changed.** A fork reads the source's records below `at_offset`; whether rows are shared or
  copied is not fixed (SPEC §3.1).
- **Why.** Sharing rows by pointer is not possible in every store.
- **Reproduction.** With one private store per session rows cannot be shared by pointer. Copying
  1000 small records took about 45 ms and met every isolation rule.
- **Vectors.** None new; the fork vectors of `journal.json` apply.

### Breaking changes in 0.3.0

The wire `v` stays 1 (SPEC §6).

- **`Journal` port:** `request_cancel` and `cancel_requested` are required.
- **`ModelClient` port:** `complete` takes `on_text` and `cancelled`; the request has
  `stream: true`; `model.text_delta` events are ignored; a streamed reply's `raw_response` holds no
  chunks.
- **Sandbox port:** `AbortPassError` has new reasons, `cancelled` and `artifact_failed`.
- **Wire shape:** `step.completed.result_artifact` (with `result` null), `tool.parked.state_artifact`
  (with `state_blob` empty), `assistant.message.interrupted`, `cancel.run_id`.
- **Client stream:** new `turn.started`; many `text.delta` per generation, during the model call;
  clients must discard the text of a generation named by `generation.aborted`.
- **Journaled and projected content:** cancel and supersede write `execute.result` records with
  `completed_calls`; an interrupted reply is projected with a cue.
- **Outcomes:** new failure code `snapshot_too_large`.
- **Host obligations:** liveness including approval expiry and dead workers; a `message_id` on every
  message; single-flight `drive()`; durable files after a finished command; artifacts kept as long
  as the journal.
- **Deployment:** 0.2 and 0.3 workers must not share sessions; 0.3 reads 0.2 journals.

## 0.4.0

A host may delete old stream events. The spec did not say what a reader gets for an offset whose
event is gone.

### A deleted stream position

- **Changed.** A read before the earliest kept event raises `StreamPositionGoneError`
  (`stream_position_gone`) with `earliest_offset`; a read at or past the tail is unchanged.
  Deletion takes only a prefix of a stream and never moves its tail (SPEC §2.6, §3.1, §3.2,
  §5.13). The Lambda host answers `read_stream` with 410; a response of a committed operation
  keeps its status and carries `stream: null` with `stream_error`. `prune_outbox` /
  `prune_expired` now stop at a stream's first event that is not older than the cutoff. The
  Postgres reader also ends a page before a hole that an earlier version's prune left, so the next
  read says the position is gone. SPEC §5.12 says what a client does then, and a host that deletes
  stream events must let clients load the conversation.
- **Why.** A client that had fallen behind lost events without knowing it, and showed a
  conversation with a part missing as complete.
- **Reproduction.** Against v0.3.0 with the Postgres adapters, each stream read from offset 0
  after `prune_expired`: (a) two events, the first older than the cutoff; (b) two events, both
  older; (c) three events, the second written by a worker whose clock is behind.

  ```text
  (a) [(1, 'two')] next_offset=2 up_to_date=True
  (b) [] next_offset=0 up_to_date=True
  (c) [(0, 'one'), (2, 'three')] next_offset=3 up_to_date=True
  ```

  The in-memory journal could not delete events; with events removed from its list by hand it
  returned later events, and numbered the next event from the length of what was left.
- **Vectors.** `stream-read-before-earliest-is-gone`,
  `stream-read-from-earliest-returns-kept-events`,
  `stream-all-deleted-is-gone-before-the-tail`,
  `stream-append-after-all-deleted-continues-numbering`, `stream-read-at-or-past-tail-is-empty`,
  `fork-of-pruned-session-stream-is-not-gone`. The runner op `delete_stream_events` stands in for
  a retention policy.

### Delivery (wording only)

- **Changed.** SPEC §5.12 says that how the stream travels is the deployment's choice.
- **Why.** The stream's guarantees (offsets without holes, resume, a clear answer when the position
  is gone) are what a client builds on; the transport is not part of them.
- **Reproduction.** None; no behaviour changes.
- **Vectors.** None.

### Related work (wording only)

- **Changed.** The README credits Durable Streams, which answers the same need on the delivery side.
- **Why.** Readers should know of it. iris includes no adapter and does not claim compatibility.
- **Reproduction.** None; no behaviour changes.
- **Vectors.** None.

### Breaking changes in 0.4.0

Yes, 0.4.0 breaks:

- **`Journal` / `StreamSink` ports** whose stream events can be deleted must raise
  `StreamPositionGoneError`.
- **Clients and hosts** must handle it. Lambda responses can carry `stream: null` with
  `stream_error`.
- **Hosts that delete stream events** must let clients load the conversation, with pending
  approvals and ids (SPEC §5.12).
- **Unchanged:** wire `v`, journal records, `schema.json`. No database migration. A deployment that
  never deletes stream events sees no difference in reads.

## 0.4.1

### The prompt cache is used by default

- **Changed.** A `ModelClient` whose provider caches only on request MUST ask by default, for the
  history as well as the system prompt, and may add what the provider needs to the body it sends.
  `Usage` gains the optional `cached_tokens` (SPEC §2.1, §3.4). In the Python reference,
  `anthropic_cache` is now on by default and uses the request-level `cache_control`, which covers
  the whole history; before, it was off and marked only the system message.
- **Why.** The frozen prefix exists for the provider's cache (§1), but nothing said that the cache
  must be used. "Exactly the request's wire form" (§3.4) even ruled out the marker some providers
  need. A host could follow every rule and still pay full price for the same input on each call.
- **Reproduction.** In an implementation that followed the 0.4.0 text, one answer of 8 model calls
  read none of its input from the cache. The same shape with made-up text (8 calls in one growing
  conversation, a model that caches only on request):

  ```text
  not asked   input 42193  cached     0  cost $0.004694
  asked       input 42193  cached 34104  cost $0.001548
  ```

- **Vectors.** None: the shared suites use a scripted model and never build a provider's request.
  `tests/adapters/openrouter/test_client.py` pins the reference: asked by default, only for models
  that need it, unchanged earlier messages between calls, and `cached_tokens` read or left absent.
- **Breaking.** No. The new field is optional; the wire `v` and existing journals are unchanged. A
  0.4.0 client keeps working but does not meet the new default.

### Fixes to the reference after 0.4.1

The spec text and `schema.json` are unchanged; three vectors are new. The faults were met in real
deployments of iris, then reproduced against the Python reference at v0.4.1. Every test named here
fails on that version.

- **A host call's error could get lost (§3.3, §5.4).** A script that caught a store error in `try` and
  called again ran an unsafe tool twice, and the turn ended as done. A sandbox that swallowed a
  divergence, a park or a cancel had the same effect. The bridge now remembers the first error, repeats
  it for every later call, and closes with the script; that error outranks what the script or the
  sandbox made of it. What a model hook raised, for example a lost lease, outranks what the client
  did with it, and a failed lease release never replaces the outcome
  (`tests/core/test_raised_errors.py`).

  ```text
  before  pay ran 2 times, turn.done
  after   pay ran 1 time, the store error reaches the host; redelivered: step.unconfirmed
  ```

- **Only budgets end a run (§5.3).** The reference stopped after 1,000 rounds, a limit the spec does not
  have, and wrote nothing, so the run stayed open. The limit is gone. A round that appends nothing would
  repeat for ever, so it fails the run with `turn.failed` ("drive stalled").
- **A retried call whose tool is gone (§5.5)** got a second `step.started` that was never completed. It is
  now answered first. Vector: `a_tool_removed_before_its_wake_is_answered_without_a_new_start`.
- **Nothing is converted on the way in (§2.8, §4.4).** The tool name `123` ran the tool "123", `NaN`
  passed as JSON, `"yes"` approved a call, and an object with the keys `1` and `"1"` lost one of
  them. All are refused. Vector: `execute_arguments_with_nan_or_an_infinity_are_not_json`.
- **A replay sees what the first pass saw (§5.5).** Postgres `jsonb` returned the double `1e21` as an
  integer, so an approved call with that argument ended as `replay_diverged` and never ran; it also
  reorders object keys, so a script that took the first key of a result diverged. Doubles are now
  written so that they stay doubles, and a script gets every tool result with its keys in canonical
  order, the first time too. Vector: `an_approved_call_with_a_large_double_runs_once`.
- **Host defaults.** The model client gave up on a busy service within seconds; it now waits up to 5
  minutes within the deadline, pauses the run at the deadline, and fails at once when waiting cannot
  help. The Lambda host compacted from 2,000 tokens at any moment, even before a session's first
  request, and dropped the user's last words and all tool results; it now compacts from 48,000 tokens,
  only when a run is about to start, and keeps both.
- **Cache markers.** The request-level `cache_control` is replaced by two block markers, on the system
  prompt and on the last message. Some providers behind a router refuse the request-level field, and it
  gave a second session nothing of the shared prompt. Two sessions of four turns each, Claude Haiku:

  ```text
  request-level  input 92880  cached 67044 (72%)  cost $0.004378
  two markers    input 92880  cached 76424 (82%)  cost $0.003206
  ```

- **Breaking, reference only.** `OpenRouterClient(max_retries=...)` is now `busy_limit_s=...` (seconds, 0
  never waits) and `DEFAULT_MAX_RETRIES` is `DEFAULT_BUSY_LIMIT_S`. `MAX_ITERATIONS` is gone. Journals
  need no migration.

## 0.5.0

### A changed system prompt is taken up by the next message

- **Changed.** A `UserMessage` that starts a new run on an existing session compares the deployment's
  system prompt with the one the session recorded. If they differ, one `runtime.update` with the new
  `system_prompt` goes into the same append, directly after `user.message`. A tool change at that moment
  shares the record. In projection the record replaces the system message; later messages stay where they
  are. Every other input keeps the prompt its run started with (SPEC §1, §2.5, §5.2, §5.3, §5.8, §5.9,
  §6). A host that names no prompt changes nothing. `frozen_system_prompt` keeps the 0.4 behaviour.
- **Why.** The prompt was fixed by `session.created`. A host that corrected an agent's instructions could
  not reach any open conversation, and nothing in the journal said that the two differed.
- **Reproduction.** Against the Python reference at v0.4.1: a session opened with the prompt `v1`, the
  host redeployed with `v2`, then a new message.

  ```text
  system message of the second request: v1
  records: session.created user.message llm.request llm.response assistant.message turn.done user.message llm.request llm.response assistant.message turn.done
  ```

- **Why only between runs.** A run under way has already acted on its instructions, and a resumed or
  recovered pass must replay against the same input. A change of prompt also costs one uncached request,
  so it should be rare: never put the time or a counter in the prompt.
- **Vectors.** `system_prompt_change_is_taken_up_by_the_next_message`,
  `system_prompt_change_shares_the_record_with_a_manifest_change`,
  `system_prompt_change_waits_out_an_approval`, `system_prompt_change_waits_out_a_wake`,
  `system_prompt_change_waits_out_a_redelivery`,
  `system_prompt_change_is_taken_up_by_a_superseding_message`,
  `system_prompt_change_survives_compaction`, `system_prompt_change_and_forks`,
  `system_prompt_change_and_a_fork_of_a_changed_session`,
  `system_prompt_change_survives_a_crash_after_the_record`,
  `system_prompt_change_waits_out_a_deadline_pause`,
  `system_prompt_change_waits_out_a_compacted_redelivery`,
  `system_prompt_change_waits_out_a_compaction_after_an_approval`,
  `system_prompt_change_is_not_recorded_by_an_input_that_starts_no_run`,
  `system_prompt_change_is_taken_up_by_a_message_that_closes_a_forks_open_run`,
  `system_prompt_change_is_taken_up_by_a_message_that_supersedes_a_wait`,
  `a_deployment_that_names_no_system_prompt_changes_nothing`, `an_empty_system_prompt_is_a_prompt` and
  `a_change_back_to_the_old_system_prompt_is_a_change`. The new vector key `frozen_system_prompt` keeps
  `system_prompt_is_frozen_across_compaction` as it was, and `set_system_prompt` may be null.
- **Breaking.** Yes.
  - An open session takes up a changed prompt with its next message, unless `frozen_system_prompt` is set.
  - A reader that projects a journal must read `runtime.update.system_prompt`.
  - 0.4 and 0.5 workers must not share sessions while prompts change: a 0.4 reader ignores the field,
    keeps sending the old prompt, writes it into its anchors and shows an empty update as
    "(runtime update)". To upgrade step by step, set `frozen_system_prompt` until every worker runs 0.5.
  - In the Python reference, `DriveDeps.system_prompt` now defaults to `None`: no prompt named.

  The wire `v` and `anchor_version` 2 are unchanged. 0.4 journals need no migration.

## Road to 1.0

The spec is not reopened by review. Between releases a change needs a real trace or a
reproduction against the reference, and it lands with a conformance vector so it cannot regress.
Anything else goes to "Deferred" below and does not block a release.

1.0 ships when all of these hold:

1. **Large values leave the record.** Done in 0.3.0 (SPEC §5.10).
2. **Every deferred item is decided**, where "not in 1.0" is a decision.
3. **A second implementation** in another language passes every suite in `spec/conformance/`.
4. **Real traffic.** A few weeks of real agent traffic produce no new P0.

After 1.0, changes follow §6: additive ones in 1.x, breaking ones in a new major version.

### Deferred

- **Results after a failed run.** A run ending in `turn.failed` still gets a synthesized tool result
  in projection, without its completed calls.
- **Other large record fields**, such as `tool.parked.stdout` and `llm.response`, are not spilled.
- **Closing superseded runs.** A run replaced by a new message gets no terminal record.
- **Merging consecutive user messages** in projection rather than in the model client (§5.9).
- **Integer range.** Canonical JSON keeps integers exact at any size; capping at 64 bits is open.
- **Integrity-error wakes.** The Lambda reference neither redelivers nor dead-letters a wake that
  hits `journal_integrity`; it only logs it. Dead-lettering it would keep the wake for redrive.

## Core design

- **No workflow engine.** iris keeps its own append-only journal in the host's database. A
  durable-execution engine (Temporal, DBOS and similar) would add a server or a runtime that has
  to own the process, which a serverless host cannot give it. `drive()` is one bounded step: it
  never owns a timer and never imports database, HTTP or SDK code.
- **Waiting is data.** An approval, a delayed retry and a deadline are all parks written to the
  journal. The compute is released, and the host arms a wake-up that calls `drive()` again.
- **One `execute` tool.** The model gets a single static CodeMode tool and calls real tools from
  a sandboxed script, so adding a tool or skill never changes the tool list or the cached prompt.
  The system prompt is fixed for a run and changes only between runs, when the host deploys a new one.
- **One writer per session.** Each session has a fenced lease, and every append is a
  compare-and-swap on the journal offset. Client stream events are written in the same append
  (transactional outbox), so the stream can never show something the journal does not have.
  A busy session is a retryable answer; there is no per-session queue. The one write beside the
  lease holder is the cancel flag, which is not part of the journal.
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
- **Liveness is the host's.** It drives every accepted run and every park, approvals included, to
  progress without the client. Arming the same `wake_id` again must be harmless, and a host must not
  count an existing timer as armed if that timer may already have fired.
- **Interrupting** is a flag plus a `Cancel` input: the flag stops a live driver, the input ends a
  parked or dead run, and both name one run.
- **Bounded waits.** Every loop has a per-run counter that survives compaction:
  `max_wakeups` for delay parks and `max_deadline_continuations` for deadline pauses without
  progress.

## History and compaction

- **Append-only journal, stable prefix.** The journal is never rewritten. A compaction anchor is a
  checkpoint holding everything later drives need (the system prompt in force, counters, the open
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
- A fork starts with no active parks. An inherited open run is closed on the fork's first user message
  with `turn.failed` (`fork_closed_inherited_run`), and inherited in-flight calls are answered
  `forked_in_flight`. A crashed session cannot be replayed on a fork by redelivering its
  `message_id`.

## Known limits

Accepted on purpose; each is fixed only if a real trace shows it.

- **Compaction inside `drive()` holds the lease** while the summarizer runs, so with a model
  summarizer the session is busy for that call. External compactors summarize off-lease (§5.8).
  An interrupt is seen only after that call, which may wait for a busy model for up to half of the
  time left.
- **An interrupt waits for a tool call under way.** The call completes and is journaled first.
- **The cost of an interrupted model call is not recorded.** The call ends before its usage is known;
  the run is over, so no budget check depends on it.
- **One stream row per piece.** Live text adds an append and an outbox row for each piece a client
  hands over; a client may join pieces.
- **Hot sessions.** One writer per session and no queue: a session does at most one turn at a
  time, and contending callers retry with backoff.
- **Computing after a slow host call can pass the deadline** in the Python reference. Monty's time limit
  counts only the script's own computing and is fixed when the pass starts. A script is stopped when a
  host call returns after `deadline_at`, but if the call returned just before, the computing that follows
  can overrun by at most the time spent in host calls, and never by more than the 5 s limit.
- **Very long integers.** The Python reference refuses integers of more than 4,300 digits as invalid
  values, the language's own limit.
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
| A1 | **One writer.** Each session has one fenced lease; every append is atomic, checks token and offset, and carries its own stream events. The cancel flag is not part of the journal. |
| A2 | **Intent first.** Every side effect is journaled before dispatch; an interrupted unsafe effect becomes `unconfirmed`, is never retried, and stays visible to the model even if its run is abandoned. |
| A3 | **One wait, one key.** Each park has a unique `wake_id` (approval: also `call_id`), and only that key, or an explicit supersede or cancel, ends it. No timers in the core. |
| A4 | **At least once.** An input is applied once; redelivering the input that was driving a crashed run resumes it; anything else is a `NoOp`. |
| A5 | **Every loop is bounded** by a per-run counter that survives compaction. |
| A6 | **Append-only history.** The journal is never rewritten, the prefix is fixed for a run, and a compaction anchor holds everything needed to never read behind it. |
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
| 5 | Cancel check inside the loop | `Cancel` is one atomic append including `turn.done`; the lease already stops it racing a drive | the half-cancelled state (the cancel flag check stays) | low |
| — | Snapshot resume | always replay from line 1 with cached steps, as delay, deadline and crash recovery already do | `state_blob`, `state_artifact`, `supports_snapshot`, stdout carry-over, a second cursor rule | high: drops a feature and requires deterministic scripts |

Checked and kept: repeated-wake recovery and redelivered-decision recovery (real A4 cases; they
could share one "the key that last advanced the run resumes it" anchor field), the 2 s early-wake
tolerance, reading a naive `wake_at` as UTC, and NUL replacement.