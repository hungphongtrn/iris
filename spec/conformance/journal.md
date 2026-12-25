# Journal conformance vectors

`journal.json` is a language-neutral test suite for the `Journal` contract in
[SPEC.md](../SPEC.md) §3.1, §5.11–§5.13, the lease-free cancel flag included. A runner executes each vector's steps in order
against a fresh journal and checks every step's expected outcome. The Python runner is
`examples/iris-py/tests/conformance/test_journal_vectors.py`; it runs every vector against
the in-memory and Postgres journals.

## File layout

```json
{
  "format": "iris-journal-vectors",
  "version": 1,
  "initial_clock": "2026-01-01T12:00:00Z",
  "vectors": [
    { "id": "...", "description": "...", "spec": ["SPEC.md:259-260 acquire_lease"], "steps": [ ... ] }
  ]
}
```

- `id`: unique, stable, kebab-case. Use it as the test name.
- `description`: the behaviour under test.
- `spec`: SPEC.md line ranges and section names the vector enforces (line numbers refer to
  `spec/SPEC.md` at the time of writing; the section names are authoritative).
- `steps`: operations executed in order. A failing step fails the vector; later steps are
  not run.

## Runner model

For each vector, and for each journal implementation under test:

1. Create a fresh journal (or one whose session ids cannot collide with other data).
2. Create a controllable clock set to `initial_clock`, and make the journal use it for lease
   expiry checks. The journal's own notion of "now" and the `now` argument passed to
   `acquire_lease` must both come from this clock. Time only moves on `advance_clock`.
3. Map each vector-local **session name** (`"s"`, `"fork"`, ...) to a session id unique to this
   run, for example `"<vector-id>-<random>-<name>"`. Session names are never reused across
   vectors.
4. Keep a table of **token names** to lease tokens. Tokens are opaque; the runner only stores
   and passes them back.
5. Execute the steps.

Every record and stream event in `journal.json` is a minimal valid wire object per
`spec/schema.json` (`JournalRecord` / `ClientStreamEvent`, including `"v": 1`). A runner may
validate them against the schema before running. The journal assigns `offset` itself and
may stamp `ts`; the vectors never set these.

## Steps

Every step is a JSON object with an `op` and an `expect`. `expect` is one of:

| `expect` | Meaning |
|---|---|
| `"ok"` | The operation succeeds; its result is not checked. |
| `{"error": "<code>"}` | The operation fails with exactly this portable error code (below). Nothing is written. |
| `{"ok": {...}}` (append only) | The operation succeeds and the result contains this object. |
| `{...}` (read ops) | The operation succeeds and the result contains this object. |

### Operations

| `op` | Fields | Journal call | Result shape (for `expect`) |
|---|---|---|---|
| `acquire_lease` | `session`, `ttl_s` (number, seconds), `bind?` | `acquire_lease(session, ttl_s, now)` with `now` = current clock | none. If `bind` is set, store the returned token under that name. |
| `release_lease` | `session`, `token` (name) | `release_lease(session, token)` | none |
| `append` | `session`, `token`, `expected_offset`, `idempotency_key`, `records[]`, `stream_events[]?` | `append(...)`; absent `stream_events` means none | `{next_offset, offsets[], replayed}` |
| `read` | `session`, `from_offset?` (default 0) | `read(session, from_offset)` | `{records[], tail_offset}` |
| `read_from_latest_compaction` | `session` | same name | `{compaction, records[], tail_offset}`; `compaction` is the anchor record or `null` |
| `read_stream` | `session`, `offset`, `limit?` (default 100) | `read_stream(session, offset, limit)` | `{events[], next_offset, up_to_date, closed}` |
| `fork` | `source`, `at_offset`, `new_session` | `fork(source, at_offset, new_session)` | none |
| `request_cancel` | `session`, `run_id` | `request_cancel(session, run_id)` | none |
| `cancel_requested` | `session`, `run_id` | `cancel_requested(session, run_id)` | `{requested}` (boolean) |
| `advance_clock` | `seconds` | none: move the test clock forward | none (no `expect`) |
| `delete_stream_events` | `session`, `before_offset` | runner hook, see below | none |

`delete_stream_events` is **not** a `Journal` method. The runner deletes that session's stream
events with offset < `before_offset`, as a retention policy would, by whatever means the journal
under test offers. A port whose journal never deletes stream events may skip the vectors that use
it.

Result objects use the field names of the SPEC types (`JournalRead`, `AppendResult`,
`Rehydration`, `StreamPage`). Records and stream events in results use the wire form of
§2.5/§2.6 (`type`, `offset`, fields...). A runner that models these differently must map
them to this shape before comparing.

### Error codes

| Code | Raised when (SPEC) |
|---|---|
| `lease_error` | Lease token missing, stale, released, expired, or another unexpired lease is held (`LeaseError`). |
| `conflict` | CAS offset mismatch on append, or any `fork` failure: unknown source, existing target, `at_offset` beyond the source tail (`ConflictError`). |
| `idempotent_replay_mismatch` | An idempotency key was reused with a different payload (`IdempotentReplayError`). |
| `invalid_argument` | A malformed request: negative `ttl_s`, or an append with no records and no stream events (`ValueError` in the Python reference). |
| `stream_position_gone` | A stream read before the earliest event still kept (`StreamPositionGoneError`, §5.13). |

For `stream_position_gone` the `expect` also has `earliest_offset`, which the error must carry:
`{"error": "stream_position_gone", "earliest_offset": 2}`. Otherwise vectors check only the code,
not message text or extra error fields such as the offsets carried by a CAS conflict.

## Matching rules for `expect`

The expected value is compared to the actual result as follows:

- **Object**: every key in the expected object must be present in the actual object and match
  recursively. Extra keys in the actual object are ignored. This is why records appear as
  `{"offset": 0, "type": "step.started", "step_key": "run.t0.c0"}`: fields such as `ts`, `attempt`,
  `run_id` and `v` are not constrained.
- **Array**: lengths must be equal and elements match pairwise in order. An expected `[]`
  means the actual array is empty.
- **Scalar**: equal values of the same JSON type (`1` does not match `true`).
- **`null`**: the actual value must be null (or absent from the runner's model of the result,
  where a language has no null).

## Time

The clock starts at `initial_clock`. A lease acquired with `ttl_s` at clock time `T` expires at
`T + ttl_s`. Vectors never test the exact boundary instant: they use `ttl_s = 0` (expired on
creation, SPEC §5.13 "Lease TTL") or advance the clock strictly past (or strictly short of) the
expiry. A journal whose expiry is decided by a database clock must be configurable to use the
test clock, or its runner must translate `advance_clock` into a real delay with margins.

## What is not covered

- Concurrent writers (SPEC §5.11 threads or processes): the vectors are sequential. Implementations
  should add their own concurrency test: N workers racing for the lease and appending, after which
  offsets are contiguous, no record is lost, and the outbox length equals the number of commits.
- Exact boundary instants of lease expiry and negative fork offsets.
- The content of error messages and error detail fields other than `earliest_offset`.
- Which events a retention policy deletes (that it deletes only from the oldest on, §5.13).
- `closed` is only checked on an empty unknown session (`false`; SPEC §2.6).

## Adding vectors

Keep each vector to one behaviour, name sessions `"s"` and forks `"fork"`/`"fN"`, give every
append a distinct `idempotency_key` unless replay is the point, cite SPEC lines in `spec`, and
run it against both Python journals before committing. If a rule in SPEC and the reference
implementations disagree, leave the vector out and report the disagreement instead.
