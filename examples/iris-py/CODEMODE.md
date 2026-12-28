# CodeMode sandbox contract

What a script passed to the single `execute` tool can do, as implemented by the reference sandbox
(`iris/adapters/monty`, pydantic-monty 1.7.0) and the host bridge (`iris/core/bridge.py`). The
normative rules are in [spec/SPEC.md](../spec/SPEC.md) §3.3 and §5.

## Execution model

- **Stateless.** Every `execute` call runs in a fresh VM. Variables, functions, imports and files do
  not carry over to the next call. To keep something, return or print it (the model sees it and
  writes it into the next script), or keep it behind a tool.
- **Sequential.** One host call runs at a time; there is no fan-out.
- **Snapshot and replay.** An approval gate dumps the suspended VM into the journal
  (`tool.parked.state_blob`); after the decision the script continues at that call. Every other
  interruption (delay park, deadline pause, worker crash) runs the script again from line 1, or from
  the call's latest approval snapshot if it has one. Calls already made are answered from the
  journal, not dispatched again. A large approval snapshot goes to an artifact
  (`tool.parked.state_artifact`); one over the host's `max_snapshot_bytes` fails the run. Replay checks each call's tool name and arguments: a mismatch ends
  the pass with `replay_diverged`.
- A pass can be cut short at a tool call (approval, delay, `unconfirmed`, divergence, call budget,
  cancel, deadline, a journal error). A `try` in the script does not help: the pass ends there and no
  later call runs.

## Language and limits

A Python subset. Classes, functions, closures, lambdas, f-strings, `try`, `match`, `eval`/`exec`
and top-level `return` work. `yield`, `del` and async comprehensions do not.

| Imports (tried; a list, not a guarantee of full modules) | |
|---|---|
| Work | `asyncio base64 collections copy dataclasses datetime decimal functools hashlib itertools json math os pathlib random re sys time typing` |
| Missing | `enum secrets socket string subprocess uuid` |

No filesystem, network, environment or process access: `open`, `os.getenv` and `os.urandom` raise
`PermissionError`. The clock is frozen at 2026-01-01 00:00 UTC, `time.sleep` returns at once and
`random` is seeded from the session id, so each run of a script draws the same sequence.

Per pass: 5 s of the script's own computing (time in host calls does not count), 64 MiB of memory, recursion depth 200, 1000 suspensions (fixed
defaults; `drive()` does not configure them), and `ExecBudget.max_tool_calls_per_turn` (16)
`tools.call` invocations. When the invocation has a deadline, the 5 s shrink to the time left at the
start of the pass, and a host call that returns after the deadline ends the pass as failed. Error
messages name the script's own line numbers.

## Host calls

The modules `tools`, `skills` and `artifacts` are pre-imported. Arguments are positional or keyword.

```python
result = tools.call("sap.get_order", {"order_id": "4711"})  # name: str, args: dict, both required
tools.search("order")  # matching tool specs
tools.describe("sap.get_order")
skills.load("sap_order_change")
artifacts.read(artifact_id)  # text, or {"encoding": "base64", "data": ...}
```

Only `tools.call` is journaled. Problems with a call mostly come back as values
(`{"status": "error", "code": ...}`, or `rejected` for a refused approval), so check the result.
A wrong argument shape raises `TypeError` in the script.
A result's keys come in canonical (sorted) order, so a replay sees the same order.

## Result and output

- The result is the value of the last expression, or of a top-level `return`. It must be a JSON
  value (a tuple becomes a list; sets and bytes fail the pass).
- `print` output is captured separately. The model receives `{"output": ..., "stdout": ...}`, or
  `{"status": "error", "error": ..., "stdout": ...}` for a failed script.
- stdout is cut at 64 KiB with a marker; the rest is lost.
- An envelope over `ExecBudget.max_output_bytes` (32 KiB) is stored as an artifact. The model gets
  `{"truncated": true, "artifact": {...}, "original_bytes": n, "preview": <first 1024 characters>}`
  and can read the whole with `artifacts.read`.

## Non-deterministic values belong in tool handlers

Never build a tool-call argument from `uuid4()`, `datetime.now()` or `random`. Here they are
unavailable, frozen or repeating, so they are useless as identifiers or timestamps, and on a sandbox
where they vary, replay would diverge. Generate them inside the tool handler. For idempotency keys
and correlation, the handler gets `ctx.correlation_id` (`ToolContext`): the call's step key, the
same on every retry of that call. Pass it to the backend and verify with it after an `unconfirmed`
result. A call the model issues again after `unconfirmed` is a new call with a new id, so an unsafe
tool that needs exactly-once effects must deduplicate on the id itself. `ctx.deadline_at` is the
invocation's deadline when there is one; bound every blocking call by the time left before it.
