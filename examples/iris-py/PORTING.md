# Porting iris from the Python reference

Read this with [the spec](../../spec/SPEC.md); it does not repeat it. It tells you where each
contract lives in this implementation and which Python-isms hide behaviour.

Fastest way in: read [`tests/core/test_walkthrough.py`](tests/core/test_walkthrough.py) (three
scenarios, journal asserted step by step), then `grep -rn "SPEC §5.7" iris/core`. Every function
or class that implements a spec section names it in its docstring.

## 1. Spec section to code

All paths are under `iris/core/`.

| SPEC | Where |
|---|---|
| §2.1–2.6 data model, records, events | `types.py` (one frozen model per type; unions at the end, discriminator `type`) |
| §2.7 control exceptions | `errors.py` (`ParkExecutionError`, `AbortPassError`) |
| §2.8 safe text, sanitizing, value boundary | `types.py` (`SafeStr`, `SanitizedStr`, `Identifier`, `Sanitizing*`, `MarkedInput`), `canonical.py` (`sanitize_*`, `json_value`) |
| §3 traits | `protocols.py` (one `Protocol` per trait) |
| §4 canonical JSON, hashing | `canonical.py` (`canonical_json`, `sha256_hex`, `args_hash`) |
| §5.1 entry, lease, rehydration | `loop.py`: `drive`, `_drive_locked`, `_StateTracker` |
| §5.2 input dispatch | `loop.py`: `_dispatch_input`, `_on_user_message`, `_on_duplicate_message`, `_on_cancel`; `interrupt.py` (what ending a run early appends); `_fork_refusal`, `_close_inherited_run` (§5.8 fork) |
| §5.3 run loop, steps A/B/C | `loop.py`: `_run_loop`, `_pre_checks`, `_runtime_update`, `_llm_turn`, `_commit_model_result`, `_execute_pass`, `_on_completed`; `generation.py` (model hooks, live text, cancel flag); `manifest.py` |
| §5.4 `tools.call` step resolution | `bridge.py`: `JournalBridge._tool_call`, `_resolve_fresh`, `_resolve_parked`, `_answer_without_dispatch`, `_dispatch`, `_record_result` |
| §5.5 replay rules | `bridge.py`: `_replay_completed`, `_replay_pending`, `_replay_interrupted`, `_unconfirm`; `loop.py`: `_unconfirm_in_flight` |
| §5.6 handling `AbortPassError` | `loop.py`: `_handle_abort` |
| §5.7 parking, approval, wake fencing | `loop.py`: `_park_approval`, `_park_delay`, `_rearm_park`, `_on_approval`, `_approval_forbidden`, `_on_resume_delay`, `_resume_park`, `_recover_wake`; `bridge.py`: `_resolve_parked`, `_record_pending` |
| §5.8 compaction | `loop.py`: `_maybe_compact`, `compaction_allowed` (the boundary every compactor must check); `projection.py`: `reconstruct_request_messages` |
| §5.9 projection to wire messages | `projection.py`: `project_to_messages` |
| §5.10 artifacts, output cap, spilled values | `spill.py`; `loop.py`: `_append_capped`; `bridge.py`: `_read_artifact` |
| §5.11 lease, CAS | `loop.py`: `drive` (error mapping); `errors.py` |
| §5.12 client stream | events are appended together with records through `SessionLog.append` |
| §5.13 journal semantics | contract in `protocols.py:Journal`; reference in `iris/adapters/memory/journal.py` |

## 2. Control flow: two exceptions, one catch site

`drive()` is a pure function of (journal, input). Almost everything is a plain return value; only
two situations use exceptions, and both stay inside one execute pass:

```text
sandbox.execute(code, bridge)
   └─ script calls tools.call
        └─ JournalBridge.call(...)            raises ParkExecutionError(pending_call)   approval needed
                                              raises AbortPassError(reason, payload)    stop the pass now
   sandbox adapter: catches ParkExecutionError, returns Parked(pending_call, state_blob)
                    lets AbortPassError propagate (or returns Failed("abort:<reason>"))
_execute_pass:  except AbortPassError  -> _handle_abort(reason)  -> Outcome | None
                except ParkExecutionError -> Parked(...)         (fallback only)
                Completed / Failed / Parked -> journal records
```

`_execute_pass` and `_handle_abort` return `Outcome | None`. `None` means "the pass wrote its
`execute.result`; keep looping" and a value means "stop `drive()` with this outcome" (a park, or
`SessionBusy` for `lease_lost`).

Model it without exceptions. The bridge is the only producer, so give `HostBridge.call` a result
type and let the sandbox adapter, not the loop, interpret it:

- Rust: `enum BridgeSignal { Park(PendingHostCall), Abort { reason: AbortReason, payload: Option<Value> } }`
  and `fn call(..) -> Result<Value, BridgeSignal>`. `?` propagates it out of your sandbox. Make
  `AbortReason` an enum (`DelayPark | Deadline | Unconfirmed | ReplayDiverged | LeaseLost |
  MaxToolCalls`);
  Python uses the string constants `ABORT_*` in `bridge.py`.
- TypeScript: `type BridgeSignal = {kind:"park", pending} | {kind:"abort", reason, payload?}`; the
  bridge returns `{ok:true,value} | {ok:false,signal}`. If your sandbox must unwind script code,
  throw a private class and catch it at the host-call boundary, never in script-visible code.

Whatever you choose, script code must never observe either signal (SPEC §2.7), and neither a script nor
a sandbox may make one disappear. `JournalBridge` therefore remembers the first error any host call
raised, including storage errors, and repeats it for every later call. `_run_script` closes the bridge
when the script is over and raises that error whatever the sandbox returned; only a `Parked` result for
a park is kept, for its snapshot. `LiveGeneration` does the same for the model hooks `on_text` and
`cancelled`. Without this, a script that catches a storage error can run an unsafe tool twice.

Real storage errors
(`ConflictError`, `LeaseError`, `IdempotentReplayError`) are also exceptions in Python, caught once
in `drive()`: the first two map to `SessionBusy`, the third to a raised `JournalIntegrityError`
(SPEC §5.1 step 4); use a `Result`/typed error from the journal port.

## 3. `_Drive`: per-call state and lifecycle

`_Drive` (`loop.py`) is a mutable bag created once in `_drive_locked` after the lease is held and
dropped when `drive()` returns. It is never persisted; a new invocation rebuilds all of it from the
journal. It carries:

| Field | Meaning |
|---|---|
| `log: SessionLog` | The journal snapshot read at entry plus every record appended since. Holds the tail offset for CAS appends and lookup indexes (by step key, pass id, call id). Every append goes through it. |
| `deps`, `budget`, `deadline_at` | Ports and limits for this invocation. |
| `anchor`, `anchor_index` | Latest compaction record and its position, if any. |
| `tracker: _StateTracker` | Folds records into `_State` (open run, active park, announced manifest, run counters). `update(records)` is incremental. |
| `principals`, `call_seq`, `system_prompt` | Lazily filled caches. `call_seq` is the next tool-call id number. |

`_run_loop` has no round limit: budgets end a run. A round that appends nothing fails it with
`turn.failed` ("drive stalled"), since it would repeat for ever.

Lifecycle: acquire lease → read from latest compaction → build `SessionLog` → build tracker/state →
`_fork_refusal` / `_close_inherited_run` (a fork's inherited run, SPEC §5.8) → dispatch the input → `_run_loop` → release
the lease. Treat the `SessionLog` indexes as an optimization: the only required behaviour is that
lookups see every record appended during the call, in offset order. The tracker is likewise only a
fold: re-deriving state from the records each time is correct, just slower.

`JournalBridge` is created per execute pass (`_execute_pass`), with a `BridgeContext` (run, turn,
pass id, principal, budgets) and a `visited` set of step keys for replay-divergence checks.

## 4. Behaviour hidden in Pydantic

A serde derive or a zod schema gives you shapes only. You must also replicate:

1. **Tagged unions.** Discriminator `type`, plus version tag `v` (default 1). Unknown fields are
   ignored (`extra="ignore"`), unknown `type` values are errors. Models are frozen.
2. **Safe strings** (`SafeStr`, §2.8). Reject NUL and lone surrogates on construction of identity or
   configuration fields. JSON from a Rust or TypeScript parser may never contain lone surrogates
   if the library rejects them; test the escaped form `"\ud800"` explicitly.
3. **Identifiers** (`Identifier`). The ASCII pattern from §2.8 on tool and skill names.
4. **Sanitizing, not rejecting** (`SanitizedStr`, `SanitizingSource`, `MarkedInput`, `sanitize_json`).
   Untrusted text is rewritten by the one rule in §2.8, and the model that holds it is stamped
   `sanitized: true` plus `raw_sha256`:
   - `SanitizingSource` (a `mode="before"` validator): inspects the raw input dict named by the
     class's `untrusted_fields` (for example `Pending.note`, `Completed.output`/`stdout`) and fills
     the two mark fields before the fields are sanitized.
   - `MarkedInput` (a `mode="wrap"` validator): for caller inputs (`UserMessage.text`,
     `ApprovalDecision.reason`, `Cancel.reason`). The mark is a private attribute, not a field, so a
     caller cannot set or clear it, and the loop copies it onto the journal record.
   In a port: sanitize in one function applied at construction or at the point the loop journals the
   value, and compute the mark from the value *as received*, before replacement.
5. **Strict numbers.** `allow_inf_nan=False`; the canonical encoder separately rejects non-finite
   floats and non-JSON values (`json_value`, nesting limit 128).
   Booleans are strict where they decide something (`ApprovalDecision.approved`), object keys must be
   strings, and `NaN` and the infinities in model-written JSON are refused (`json.loads` accepts them).
6. **Bytes as base64** in JSON (`ser_json_bytes`, `val_json_bytes`): state blobs are base64 on the wire.
7. **Defaults and optional fields.** `spec/schema.json`, not the Python defaults, is authoritative. Timestamps are serialized by
   `format_timestamp` (RFC 3339 UTC with `Z`).

8. **Values that change in the store.** A replay must give the script what the first pass gave it. Check
   that your store keeps a double a double (`1e21`; JSON parsers and `jsonb` may turn it into an integer)
   and an integer exact. Key order and `-0.0` do not survive most stores, so `canonical_order` fixes both
   before a tool result reaches the script, the first time and on replay.

## 5. Required versus reference-only

Required for a conforming port: everything in `iris/core/` (types, canonical JSON, loop, bridge,
projection, manifest, errors, protocols) and the semantics of `spec/schema.json`.

Reference-only, to be replaced by your own host:

| Path | What it is |
|---|---|
| `iris/adapters/memory/` | Test doubles. Read them as the executable definition of each trait (the journal in particular, §5.13). Port them for your own tests. |
| `iris/adapters/postgres/` | One `Journal` and stream implementation. Any store honoring §5.13 will do. |
| `iris/adapters/monty/` | The `Sandbox` for the Python script language. A port needs its own script engine, or a fake like the in-memory one. |
| `iris/adapters/openrouter/` | One `ModelClient`. |
| `iris/adapters/artifacts/` | Local-disk and object-store `ArtifactStore`s. |
| `iris/adapters/lambda_/` | The serverless host: envelope parsing, deadlines, and `liveness.py` (wakes, recovery, redelivery). The host liveness obligations in SPEC §3.6 are yours to meet; `host.json` checks them. |

## 6. Running the conformance suites

The suites in [`../../spec/conformance/`](../../spec/conformance/) are language-neutral JSON; their
format and the runner contract are in
[`spec/conformance/README.md`](../../spec/conformance/README.md). The Python runners are
`tests/conformance/test_vectors.py`, `test_schema_constraints.py` and `test_host_vectors.py`:

```bash
uv run pytest tests/conformance -q
```

`canonical.json` covers canonical JSON and hashing; `schema_cases.json` covers validation and
sanitizing; `vectors.json` drives `drive()` scenarios against memory adapters;
`host.json` drives the host with a fake clock and no client input. Run them early:
canonical JSON first, then the data model, then `drive()`.

`tests/core/` holds the finer behavioural tests (`test_parking.py`, `test_wake_recovery.py`,
`test_redelivery.py`, `test_abandon.py`); port them as you reach each section. `tests/attack/`
holds adversarial inputs worth replaying.
