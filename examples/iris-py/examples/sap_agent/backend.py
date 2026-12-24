"""Mock SAP order backend with deterministic seeded flakiness.

Two implementations share the same contract:
  - InMemorySapBackend: dict-backed for unit tests and in-memory runtimes.
  - PostgresSapBackend: table-backed (sap_orders) so state survives across warm or
    cold Lambda invocations; the table is created idempotently.

`change_order` simulates real-world failure modes:
  - `busy`: returns Pending(wake_at) WITHOUT applying the change.
  - `timeout`: applies the change and commits, then raises TimeoutError so the core
    turns it into an Unconfirmed result the agent must verify with sap.order_status.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Literal, Protocol

from iris.core.types import Pending, format_timestamp

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from iris.adapters.postgres.stream import PgConnection
    from iris.core.protocols import Clock

type FaultKind = Literal["busy", "timeout"]

FILLER_ORDER_COUNT = 40
"""Extra catalog orders so sap.list_orders output spills to an ArtifactRef."""

DEFAULT_BUSY_DELAY_S = 1.0
"""Default delay for Pending(wake_at) in the delay-park demo story."""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sap_orders (
    order_id text PRIMARY KEY,
    item text NOT NULL,
    quantity integer NOT NULL,
    status text NOT NULL DEFAULT 'open',
    revision integer NOT NULL DEFAULT 0,
    change_attempts integer NOT NULL DEFAULT 0,
    last_correlation_id text,
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT sap_orders_quantity_positive CHECK (quantity > 0)
)
"""
"""Idempotent DDL for the mock SAP orders table (lives in the same database)."""

ORDER_COLUMNS = "order_id, item, quantity, status, revision, change_attempts, last_correlation_id"
"""Column order shared by SELECT/RETURNING queries and _row_to_order."""


@dataclass(frozen=True, slots=True)
class SapOrder:
    """One mock SAP sales order row."""

    order_id: str
    item: str
    quantity: int
    status: str = "open"
    revision: int = 0
    change_attempts: int = 0
    last_correlation_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Render the full order JSON returned by sap.get_order."""
        return {
            "order_id": self.order_id,
            "item": self.item,
            "quantity": self.quantity,
            "status": self.status,
            "revision": self.revision,
            "change_attempts": self.change_attempts,
            "last_correlation_id": self.last_correlation_id,
        }

    def status_dict(self) -> dict[str, object]:
        """Render the concise order status JSON returned by sap.order_status."""
        return {
            "order_id": self.order_id,
            "item": self.item,
            "quantity": self.quantity,
            "status": self.status,
            "revision": self.revision,
            "change_attempts": self.change_attempts,
        }


@dataclass(frozen=True, slots=True)
class SapConfig:
    """Configurable, seeded flakiness for the mock SAP backend."""

    seed: int = 7
    timeout_rate: float = 0.0
    busy_rate: float = 0.0
    busy_delay_s: float = DEFAULT_BUSY_DELAY_S
    force_timeout_first: frozenset[str] = frozenset({"4711"})
    force_busy_first: frozenset[str] = frozenset({"4712"})

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> SapConfig:
        """Parse SAP flakiness settings from environment variables."""
        seed = _int_env(env, "IRIS_SAP_SEED", 7)
        timeout_rate = _rate_env(env, "IRIS_SAP_TIMEOUT_RATE", 0.0)
        busy_rate = _rate_env(env, "IRIS_SAP_BUSY_RATE", 0.0)
        busy_delay_s = _float_env(env, "IRIS_SAP_BUSY_DELAY_S", DEFAULT_BUSY_DELAY_S)
        if busy_delay_s < 0:
            msg = "IRIS_SAP_BUSY_DELAY_S must be non-negative"
            raise ValueError(msg)
        return cls(
            seed=seed,
            timeout_rate=timeout_rate,
            busy_rate=busy_rate,
            busy_delay_s=busy_delay_s,
            force_timeout_first=_set_env(env, "IRIS_SAP_FORCE_TIMEOUT_FIRST", "4711"),
            force_busy_first=_set_env(env, "IRIS_SAP_FORCE_BUSY_FIRST", "4712"),
        )


def _int_env(env: Mapping[str, str], name: str, default: int) -> int:
    """Parse an integer env var or return default."""
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        msg = f"{name} must be an integer, got {raw!r}"
        raise ValueError(msg) from exc


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    """Parse a float env var or return default."""
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        msg = f"{name} must be a number, got {raw!r}"
        raise ValueError(msg) from exc


def _rate_env(env: Mapping[str, str], name: str, default: float) -> float:
    """Parse a probability in [0, 1] from env."""
    value = _float_env(env, name, default)
    if value < 0.0 or value > 1.0:
        msg = f"{name} must be between 0 and 1, got {value!r}"
        raise ValueError(msg)
    return value


def _set_env(env: Mapping[str, str], name: str, default: str) -> frozenset[str]:
    """Parse a comma-separated order id set from env (empty string => empty set)."""
    raw = env.get(name, default)
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


def deterministic_roll(seed: int, order_id: str, attempt: int) -> float:
    """Return a reproducible float in [0, 1) from (seed, order_id, attempt)."""
    digest = hashlib.sha256(f"{seed}:{order_id}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / float(1 << 32)


def decide_fault(config: SapConfig, order_id: str, attempt: int) -> FaultKind | None:
    """Choose the failure mode for a 1-based change attempt, deterministically.

    Explicit force sets win on attempt 1; otherwise configured probabilities are
    applied to a deterministic, seeded roll so replays and retries are reproducible.
    """
    if attempt == 1:
        if order_id in config.force_timeout_first:
            return "timeout"
        if order_id in config.force_busy_first:
            return "busy"
    if config.busy_rate <= 0.0 and config.timeout_rate <= 0.0:
        return None
    roll = deterministic_roll(config.seed, order_id, attempt)
    if roll < config.busy_rate:
        return "busy"
    if roll < config.busy_rate + config.timeout_rate:
        return "timeout"
    return None


def demo_orders() -> list[SapOrder]:
    """Return the deterministic demo catalog seeded on first use."""
    orders = [
        SapOrder(order_id="4711", item="Widget Alpha", quantity=5),
        SapOrder(order_id="4712", item="Widget Beta", quantity=3),
    ]
    orders.extend(
        SapOrder(
            order_id=str(5000 + index),
            item=f"Catalog Item {index:02d}",
            quantity=1 + (index % 5),
        )
        for index in range(FILLER_ORDER_COUNT)
    )
    return orders


class SapBackend(Protocol):
    """Backend operations behind the sap.* tools."""

    def get_order(self, order_id: str) -> dict[str, object] | None:
        """Return one order dict, or None when unknown."""

    def list_orders(self, query: str | None = None) -> list[dict[str, object]]:
        """Return matching orders sorted by order_id."""

    def order_status(self, order_id: str) -> dict[str, object] | None:
        """Return a concise status dict for one order, or None when unknown."""

    def change_order(
        self, order_id: str, quantity: int, *, correlation_id: str
    ) -> dict[str, object] | Pending:
        """Change quantity; returns Pending (busy) or a result, or raises TimeoutError."""


def _busy_pending(config: SapConfig, clock: Clock) -> Pending:
    """Build a Pending signal whose wake_at is busy_delay_s from now."""
    wake_at = format_timestamp(clock.now() + timedelta(seconds=config.busy_delay_s))
    return Pending(wake_at=wake_at, note="SAP is busy; retry after wake_at")


class InMemorySapBackend:
    """Dict-backed mock SAP backend for unit tests and in-memory runtimes."""

    def __init__(
        self,
        *,
        clock: Clock,
        config: SapConfig | None = None,
        seed_demo: bool = True,
    ) -> None:
        """Create the backend, optionally seeding the demo catalog."""
        self._clock = clock
        self._config = config or SapConfig()
        self._orders: dict[str, SapOrder] = {}
        if seed_demo:
            for order in demo_orders():
                self._orders[order.order_id] = order

    def get_order(self, order_id: str) -> dict[str, object] | None:
        """Return one order dict, or None when unknown."""
        order = self._orders.get(order_id)
        return order.to_dict() if order is not None else None

    def list_orders(self, query: str | None = None) -> list[dict[str, object]]:
        """Return orders sorted by order_id, optionally filtered by query."""
        orders = [self._orders[key] for key in sorted(self._orders)]
        if query is not None:
            needle = query.lower()
            orders = [
                order
                for order in orders
                if needle in order.order_id.lower() or needle in order.item.lower()
            ]
        return [order.to_dict() for order in orders]

    def order_status(self, order_id: str) -> dict[str, object] | None:
        """Return a concise status dict, or None when unknown."""
        order = self._orders.get(order_id)
        return order.status_dict() if order is not None else None

    def change_order(
        self, order_id: str, quantity: int, *, correlation_id: str
    ) -> dict[str, object] | Pending:
        """Apply a change with configured busy/timeout flakiness."""
        order = self._orders.get(order_id)
        if order is None:
            return {"status": "not_found", "order_id": order_id}
        attempt = order.change_attempts + 1
        fault = decide_fault(self._config, order_id, attempt)
        if fault == "busy":
            self._orders[order_id] = replace(order, change_attempts=attempt)
            return _busy_pending(self._config, self._clock)
        updated = replace(
            order,
            quantity=quantity,
            status="changed",
            revision=order.revision + 1,
            change_attempts=attempt,
            last_correlation_id=correlation_id,
        )
        self._orders[order_id] = updated
        if fault == "timeout":
            msg = f"sap.change_order timed out after applying order {order_id}"
            raise TimeoutError(msg)
        return updated.to_dict()


def _row_to_order(row: tuple[Any, ...]) -> SapOrder:
    """Map a positional sap_orders row to SapOrder."""
    last_correlation = row[6]
    return SapOrder(
        order_id=str(row[0]),
        item=str(row[1]),
        quantity=int(row[2]),
        status=str(row[3]),
        revision=int(row[4]),
        change_attempts=int(row[5]),
        last_correlation_id=None if last_correlation is None else str(last_correlation),
    )


def _insert_demo_rows(conn: PgConnection) -> None:
    """Insert demo orders idempotently inside the caller's transaction."""
    statement = (
        "INSERT INTO sap_orders (order_id, item, quantity) VALUES (%s, %s, %s)"
        " ON CONFLICT (order_id) DO NOTHING"
    )
    rows = [(order.order_id, order.item, order.quantity) for order in demo_orders()]
    with conn.cursor() as cursor:
        cursor.executemany(statement, rows)


def ensure_schema(conn: PgConnection) -> None:
    """Create the sap_orders table idempotently in one transaction."""
    with conn.transaction():
        conn.execute(SCHEMA_SQL)


def seed_demo_orders(conn: PgConnection) -> None:
    """Insert missing demo orders idempotently in one transaction."""
    with conn.transaction():
        _insert_demo_rows(conn)


class PostgresSapBackend:
    """Postgres-table-backed mock SAP backend (state survives invocations)."""

    def __init__(
        self,
        connect: Callable[[], PgConnection],
        *,
        clock: Clock,
        config: SapConfig | None = None,
    ) -> None:
        """Store the connection factory, clock and flakiness config."""
        self._connect = connect
        self._clock = clock
        self._config = config or SapConfig()
        self._initialized = False

    def _conn(self) -> PgConnection:
        """Borrow the host connection and ensure schema+seed once per process."""
        conn = self._connect()
        if not self._initialized:
            with conn.transaction():
                conn.execute(SCHEMA_SQL)
                _insert_demo_rows(conn)
            self._initialized = True
        return conn

    def get_order(self, order_id: str) -> dict[str, object] | None:
        """Return one order dict, or None when unknown."""
        conn = self._conn()
        with conn.transaction():
            row = conn.execute(
                f"SELECT {ORDER_COLUMNS} FROM sap_orders WHERE order_id = %s",  # noqa: S608  # static columns + parameterized value
                (order_id,),
            ).fetchone()
        return _row_to_order(row).to_dict() if row is not None else None

    def list_orders(self, query: str | None = None) -> list[dict[str, object]]:
        """Return orders sorted by order_id, optionally filtered by query."""
        conn = self._conn()
        with conn.transaction():
            rows = conn.execute(
                f"SELECT {ORDER_COLUMNS} FROM sap_orders ORDER BY order_id"  # noqa: S608  # static column list
            ).fetchall()
        orders = [_row_to_order(row) for row in rows]
        if query is not None:
            needle = query.lower()
            orders = [
                order
                for order in orders
                if needle in order.order_id.lower() or needle in order.item.lower()
            ]
        return [order.to_dict() for order in orders]

    def order_status(self, order_id: str) -> dict[str, object] | None:
        """Return a concise status dict, or None when unknown."""
        conn = self._conn()
        with conn.transaction():
            row = conn.execute(
                f"SELECT {ORDER_COLUMNS} FROM sap_orders WHERE order_id = %s",  # noqa: S608  # static columns + parameterized value
                (order_id,),
            ).fetchone()
        return _row_to_order(row).status_dict() if row is not None else None

    def change_order(
        self, order_id: str, quantity: int, *, correlation_id: str
    ) -> dict[str, object] | Pending:
        """Apply a change in one transaction; commit before simulating a timeout."""
        conn = self._conn()
        with conn.transaction():
            attempt_row = conn.execute(
                "UPDATE sap_orders SET change_attempts = change_attempts + 1"
                " WHERE order_id = %s RETURNING change_attempts",
                (order_id,),
            ).fetchone()
            if attempt_row is None:
                return {"status": "not_found", "order_id": order_id}
            attempt = int(attempt_row[0])
            fault = decide_fault(self._config, order_id, attempt)
            if fault == "busy":
                return _busy_pending(self._config, self._clock)
            updated_row = conn.execute(
                f"UPDATE sap_orders SET quantity = %s, status = 'changed',"  # noqa: S608  # static SQL fragments
                " revision = revision + 1, last_correlation_id = %s, updated_at = now()"
                f" WHERE order_id = %s RETURNING {ORDER_COLUMNS}",
                (quantity, correlation_id, order_id),
            ).fetchone()
            if updated_row is None:
                return {"status": "not_found", "order_id": order_id}
            order = _row_to_order(updated_row)
        if fault == "timeout":
            msg = f"sap.change_order timed out after applying order {order_id}"
            raise TimeoutError(msg)
        return order.to_dict()


__all__ = [
    "ORDER_COLUMNS",
    "SCHEMA_SQL",
    "FaultKind",
    "InMemorySapBackend",
    "PostgresSapBackend",
    "SapBackend",
    "SapConfig",
    "SapOrder",
    "decide_fault",
    "demo_orders",
    "deterministic_roll",
    "ensure_schema",
    "seed_demo_orders",
]
