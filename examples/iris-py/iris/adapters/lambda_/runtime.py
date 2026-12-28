"""Single composition root for the Lambda adapter: build Runtime deps from env.

Environment variables:
  - IRIS_PG_DSN or (IRIS_RDS_SECRET_ARN + optional IRIS_PG_HOST/PORT/DATABASE)
  - IRIS_MODEL_MODE=mock|openrouter (default mock), IRIS_MODEL, IRIS_OPENROUTER_API_KEY
  - IRIS_AGENT=examples.sap_agent (agent package exposing build_agent(context))
  - IRIS_ARTIFACTS_BUCKET (S3) or IRIS_ARTIFACT_DIR (local disk, default /tmp/iris-artifacts)
  - IRIS_SCHEDULER_MODE=recording|eventbridge and IRIS_EB_TARGET_ARN/ROLE_ARN/SCHEDULE_GROUP/DLQ_ARN
  - IRIS_APPROVAL_TTL_S, IRIS_DEADLINE_MARGIN_MS, IRIS_MAX_CLOCK_SKEW_MS
  - IRIS_AUDIT_LLM_REQUESTS (default off): store each full LLM request as an artifact
  - IRIS_FROZEN_SYSTEM_PROMPT (default off): never take up a changed system prompt
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast
from urllib.parse import quote

import httpx
import psycopg

from iris.adapters.artifacts import LocalDiskArtifactStore, S3ArtifactStore
from iris.adapters.lambda_.principal import PrincipalResolver, RequestContextPrincipalResolver
from iris.adapters.lambda_.scheduler import (
    EventBridgeScheduler,
    HostScheduler,
    RecordingScheduler,
)
from iris.adapters.lambda_.summarizer import (
    DEFAULT_MAX_DIGEST_CHARS,
    DEFAULT_MAX_SUMMARY_CHARS,
    BetweenRunsPolicy,
    DeterministicSummarizer,
    ModelSummarizer,
)
from iris.adapters.monty import MontySandbox
from iris.adapters.openrouter import DEFAULT_BASE_URL, OpenRouterClient
from iris.adapters.postgres import schema as pg_schema
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.stream import PgConnection, PgStreamSink
from iris.core.loop import (
    APPROVAL_DEFAULT_TTL_S,
    CompactionPolicy,
    DriveDeps,
    ModelConfig,
)
from iris.core.types import ExecBudget

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from iris.core.protocols import (
        ArtifactStore,
        Clock,
        IdGen,
        Journal,
        ModelClient,
        Sandbox,
        StreamSink,
        Summarizer,
        ToolRegistry,
    )

DEFAULT_AGENT_PACKAGE = "examples.sap_agent"
"""Agent package loaded when IRIS_AGENT is unset."""

DEFAULT_MODEL_ID = "anthropic/claude-sonnet-4.5"
"""Default OpenRouter model id (also the mock server's default model)."""

DEFAULT_ARTIFACT_DIR = f"{tempfile.gettempdir()}/iris-artifacts"
"""Local artifact directory inside the Lambda container's ephemeral /tmp."""

DEFAULT_DEADLINE_MARGIN_MS = 5000
"""Safety margin subtracted from Lambda's remaining time when deriving deadline_at."""

DEFAULT_MAX_CLOCK_SKEW_MS = 2000
"""Largest clock difference between two workers, or a worker and the journal, to tolerate."""

LEASE_SLACK_S = 1.0
"""Time the lease outlives Lambda's hard kill, on top of the clock skew."""

DEFAULT_COMPACT_TOKEN_THRESHOLD = 48_000
"""Projected-token threshold for the default compaction policy.

High on purpose: every compaction changes the start of the request and so throws the
provider's prompt cache away, and many models cache nothing below a few thousand tokens.
"""

DEFAULT_RETRY_AFTER_MS = 1000
"""Retry-After hint returned with a retryable 409/503 response."""


class SystemClock:
    """Wall-clock UTC implementation of the Clock seam."""

    def now(self) -> datetime:
        """Return the current timezone-aware UTC timestamp."""
        return datetime.now(UTC)


class UuidIdGen:
    """Globally unique id generator: `{kind}-{uuid4 hex}`."""

    def new_id(self, kind: str) -> str:
        """Return a fresh unique id for the given kind."""
        return f"{kind}-{uuid.uuid4().hex}"


class WarmConnection:
    """Lazily opened single Postgres connection reused for a warm container.

    No session state (no SET/search_path, no prepared statements) is used so the
    connection is compatible with RDS Proxy transaction pooling. The connection is
    re-opened when it is closed/broken or when an idle ping fails.
    """

    def __init__(
        self,
        dsn: str,
        *,
        on_connect: Callable[[PgConnection], None] | None = None,
        idle_ping_s: float = 5.0,
        connect_timeout: int = 5,
        dial: Callable[[str], PgConnection] | None = None,
    ) -> None:
        """Store the DSN and connection hooks."""
        self._dsn = dsn
        self._on_connect = on_connect
        self._idle_ping_s = idle_ping_s
        self._connect_timeout = connect_timeout
        self._dial = dial
        self._conn: PgConnection | None = None
        self._last_used = 0.0
        self._lock = threading.RLock()

    def _new_connection(self) -> PgConnection:
        """Open one connection and run the optional on_connect hook."""
        if self._dial is not None:
            conn = self._dial(self._dsn)
        else:
            conn = psycopg.connect(
                self._dsn,
                connect_timeout=self._connect_timeout,
                autocommit=True,
                prepare_threshold=None,
            )
        if self._on_connect is not None:
            try:
                self._on_connect(conn)
            except Exception:
                conn.close()
                raise
        return conn

    def _discard(self) -> None:
        """Close and forget the cached connection, ignoring close errors."""
        conn, self._conn = self._conn, None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()

    def __call__(self) -> PgConnection:
        """Return the live warm connection, reconnecting when needed."""
        with self._lock:
            now = time.monotonic()
            conn = self._conn
            if conn is None or conn.closed or conn.broken:
                self._discard()
                conn = self._new_connection()
                self._conn = conn
            elif self._idle_ping_s > 0 and now - self._last_used >= self._idle_ping_s:
                try:
                    with conn.transaction():
                        conn.execute("SELECT 1")
                except (psycopg.Error, OSError):
                    self._discard()
                    conn = self._new_connection()
                    self._conn = conn
            self._last_used = now
            return conn

    def invalidate(self) -> None:
        """Drop the cached connection so the next call reconnects."""
        with self._lock:
            self._discard()

    def close(self) -> None:
        """Close the cached connection (container shutdown/tests)."""
        with self._lock:
            self._discard()


@dataclass(slots=True)
class _RuntimeHolder:
    """Module-level runtime singleton guarded by a lock."""

    runtime: Runtime | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_holder = _RuntimeHolder()


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    """What an agent package contributes to the runtime: prompt + tool/skill registry."""

    agent_id: str
    system_prompt: str
    registry: ToolRegistry


@dataclass(frozen=True, slots=True)
class AgentBuildContext:
    """Host services handed to an agent package's build_agent(context)."""

    artifacts: ArtifactStore
    env: Mapping[str, str]
    clock: Clock
    connect: Callable[[], PgConnection] | None = None


class AgentBuilder(Protocol):
    """Callable contract implemented by an agent package's build_agent."""

    def __call__(self, context: AgentBuildContext) -> AgentDefinition:
        """Build the agent definition for this runtime."""


@dataclass(frozen=True, slots=True)
class Runtime:
    """Every dependency one Lambda invocation needs, composed once per container."""

    journal: Journal
    stream: StreamSink
    sandbox: Sandbox
    registry: ToolRegistry
    model: ModelClient
    artifacts: ArtifactStore
    scheduler: HostScheduler
    clock: Clock
    ids: IdGen
    system_prompt: str
    model_config: ModelConfig
    agent_id: str
    approval_ttl_s: float = APPROVAL_DEFAULT_TTL_S
    budget: ExecBudget = field(default_factory=ExecBudget)
    deadline_margin_ms: int = DEFAULT_DEADLINE_MARGIN_MS
    max_clock_skew_ms: int = DEFAULT_MAX_CLOCK_SKEW_MS
    summarizer: Summarizer | None = None
    compaction_policy: CompactionPolicy | None = None
    on_close: Callable[[], None] | None = None
    reconnect: Callable[[], None] | None = None
    principal_resolver: PrincipalResolver | None = None
    trust_body_principal: bool = False
    retry_after_ms: int = DEFAULT_RETRY_AFTER_MS
    audit_requests: bool = False
    frozen_system_prompt: bool = False

    def close(self) -> None:
        """Release host resources (the warm Postgres connection) when available."""
        if self.on_close is not None:
            self.on_close()

    @property
    def lease_padding_s(self) -> float:
        """Seconds the lease outlives `deadline_at`.

        `deadline_at` is the Lambda kill time minus `deadline_margin_ms`, so the lease
        expires `max_clock_skew_ms` plus one second after the kill (SPEC §3.1).
        """
        return (self.deadline_margin_ms + self.max_clock_skew_ms) / 1000.0 + LEASE_SLACK_S

    def drive_deps(self, deadline_at: datetime | None = None) -> DriveDeps:
        """Build DriveDeps for one drive() call from this runtime."""
        summarizer = self.summarizer
        if isinstance(summarizer, ModelSummarizer):
            summarizer = replace(summarizer, deadline_at=deadline_at, now=self.clock.now)
        return DriveDeps(
            journal=self.journal,
            sandbox=self.sandbox,
            registry=self.registry,
            model=self.model,
            artifacts=self.artifacts,
            clock=self.clock,
            ids=self.ids,
            scheduler=self.scheduler,
            summarizer=summarizer,
            system_prompt=self.system_prompt,
            frozen_system_prompt=self.frozen_system_prompt,
            model_config=self.model_config,
            approval_ttl_s=self.approval_ttl_s,
            compaction_policy=self.compaction_policy,
            audit_requests=self.audit_requests,
            agent_id=self.agent_id,
            lease_padding_s=self.lease_padding_s,
        )


def _int_env(env: Mapping[str, str], name: str, default: int) -> int:
    """Parse an integer environment variable or return the default."""
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        msg = f"{name} must be an integer, got {raw!r}"
        raise ValueError(msg) from exc


def _bool_env(env: Mapping[str, str], name: str, *, default: bool) -> bool:
    """Parse a boolean environment variable (1/true/yes/on are true)."""
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    msg = f"{name} must be a boolean, got {raw!r}"
    raise ValueError(msg)


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    """Parse a float environment variable or return the default."""
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        msg = f"{name} must be a number, got {raw!r}"
        raise ValueError(msg) from exc


def _fetch_rds_secret(secret_arn: str) -> str:
    """Fetch an RDS credential secret string via boto3 Secrets Manager (lazy import)."""
    try:
        module = importlib.import_module("boto3")
    except ImportError as exc:
        msg = "RDS secret loading requires boto3; install the optional 'aws' extra (iris[aws])"
        raise ImportError(msg) from exc
    factory = vars(module).get("client")
    if not callable(factory):
        msg = "boto3 module has no client factory"
        raise TypeError(msg)
    factory_callable = cast("Callable[[str], object]", factory)
    client = factory_callable("secretsmanager")
    getter = getattr(client, "get_secret_value", None)
    if not callable(getter):
        msg = "boto3 secretsmanager client has no get_secret_value"
        raise TypeError(msg)
    getter_callable = cast("Callable[..., object]", getter)
    response = getter_callable(SecretId=secret_arn)
    if not isinstance(response, dict):
        msg = "unexpected Secrets Manager response type"
        raise TypeError(msg)
    response_dict = cast("dict[str, object]", response)
    secret = response_dict.get("SecretString")
    if not isinstance(secret, str):
        msg = f"secret {secret_arn} has no SecretString"
        raise TypeError(msg)
    return secret


def dsn_from_secret(secret_text: str, env: Mapping[str, str]) -> str:
    """Build a Postgres DSN from an RDS secret JSON value plus host/port env fallbacks.

    Args:
        secret_text: Secrets Manager SecretString JSON with username/password and
            optionally host/port/dbname.
        env: Environment mapping used for IRIS_PG_HOST, IRIS_PG_PORT and IRIS_PG_DATABASE.

    Returns:
        A `postgresql://` DSN with percent-encoded credentials.

    Raises:
        ValueError: The secret JSON is missing required fields.
    """
    try:
        parsed = json.loads(secret_text)
    except ValueError as exc:
        msg = "RDS secret is not valid JSON"
        raise ValueError(msg) from exc
    if not isinstance(parsed, dict):
        msg = "RDS secret JSON must be an object"
        raise TypeError(msg)
    data = cast("dict[str, object]", parsed)
    username = data.get("username")
    password = data.get("password")
    if not isinstance(username, str) or not isinstance(password, str):
        msg = "RDS secret must contain string username and password"
        raise TypeError(msg)
    host = (
        data.get("host")
        if isinstance(data.get("host"), str)
        else env.get("IRIS_PG_HOST", "localhost")
    )
    port = (
        data.get("port")
        if isinstance(data.get("port"), (str, int))
        else env.get("IRIS_PG_PORT", "5432")
    )
    dbname = (
        data.get("dbname")
        if isinstance(data.get("dbname"), str)
        else env.get("IRIS_PG_DATABASE", "iris")
    )
    return (
        f"postgresql://{quote(username, safe='')}:{quote(password, safe='')}@{host}:{port}/{dbname}"
    )


def resolve_dsn(
    env: Mapping[str, str],
    *,
    load_secret: Callable[[str], str] | None = None,
) -> str:
    """Resolve the Postgres DSN from IRIS_PG_DSN or an RDS Secrets Manager secret.

    Args:
        env: Environment mapping.
        load_secret: Optional secret loader override for tests.

    Returns:
        A Postgres DSN.

    Raises:
        ValueError: Neither IRIS_PG_DSN nor IRIS_RDS_SECRET_ARN is configured.
    """
    direct = env.get("IRIS_PG_DSN", "").strip()
    if direct:
        return direct
    secret_arn = env.get("IRIS_RDS_SECRET_ARN", "").strip()
    if not secret_arn:
        msg = "IRIS_PG_DSN or IRIS_RDS_SECRET_ARN is required"
        raise ValueError(msg)
    loader = load_secret or _fetch_rds_secret
    return dsn_from_secret(loader(secret_arn), env)


def _build_artifacts(env: Mapping[str, str]) -> ArtifactStore:
    """Build the artifact store: S3 when IRIS_ARTIFACTS_BUCKET is set, else local disk."""
    bucket = env.get("IRIS_ARTIFACTS_BUCKET", "").strip()
    if bucket:
        return S3ArtifactStore(bucket, prefix=env.get("IRIS_ARTIFACTS_PREFIX", ""))
    return LocalDiskArtifactStore(env.get("IRIS_ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR))


def _build_scheduler(env: Mapping[str, str]) -> HostScheduler:
    """Build the wake scheduler from IRIS_SCHEDULER_MODE."""
    mode = env.get("IRIS_SCHEDULER_MODE", "recording").strip().lower()
    if mode == "eventbridge":
        return EventBridgeScheduler(
            target_arn=_require_env(env, "IRIS_EB_TARGET_ARN"),
            role_arn=_require_env(env, "IRIS_EB_ROLE_ARN"),
            group_name=env.get("IRIS_EB_SCHEDULE_GROUP", "iris-wakes"),
            dead_letter_arn=env.get("IRIS_EB_DLQ_ARN", "").strip() or None,
        )
    if mode in {"recording", "memory", "local", ""}:
        return RecordingScheduler()
    msg = f"unsupported IRIS_SCHEDULER_MODE: {mode!r}"
    raise ValueError(msg)


def _require_env(env: Mapping[str, str], name: str) -> str:
    """Return a non-empty required environment variable or raise ValueError."""
    value = env.get(name, "").strip()
    if not value:
        msg = f"{name} is required"
        raise ValueError(msg)
    return value


def _load_agent(package: str, context: AgentBuildContext) -> AgentDefinition:
    """Import an agent package and call its build_agent(context) function."""
    module = importlib.import_module(package)
    builder = getattr(module, "build_agent", None)
    if not callable(builder):
        msg = f"agent package {package!r} must expose build_agent(context)"
        raise TypeError(msg)
    result = cast("AgentBuilder", builder)(context)
    if not isinstance(result, AgentDefinition):
        msg = f"agent package {package!r} build_agent() must return AgentDefinition"
        raise TypeError(msg)
    return result


def _build_model(env: Mapping[str, str], agent_package: str) -> ModelClient:
    """Build the OpenRouter client in mock (scripted transport) or live mode."""
    mode = env.get("IRIS_MODEL_MODE", "mock").strip().lower()
    base_url = env.get("IRIS_OPENROUTER_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    if mode == "mock":
        scenario = importlib.import_module(f"{agent_package}.scenario")
        builder = getattr(scenario, "build_mock_transport", None)
        if not callable(builder):
            msg = f"{agent_package}.scenario must expose build_mock_transport(env)"
            raise TypeError(msg)
        builder_callable = cast("Callable[[Mapping[str, str]], httpx.BaseTransport]", builder)
        transport = builder_callable(env)
        http = httpx.Client(transport=transport)
        return OpenRouterClient(
            http,
            api_key=env.get("IRIS_OPENROUTER_API_KEY", "sk-mock"),
            base_url=base_url,
            busy_limit_s=0,
        )
    if mode in {"openrouter", "live"}:
        api_key = env.get("IRIS_OPENROUTER_API_KEY", "").strip()
        if not api_key:
            msg = "IRIS_OPENROUTER_API_KEY is required when IRIS_MODEL_MODE=openrouter"
            raise ValueError(msg)
        # httpx gives a read 5 s by default; a model may think far longer before its first byte.
        http = httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0))
        return OpenRouterClient(http, api_key=api_key, base_url=base_url)
    msg = f"unsupported IRIS_MODEL_MODE: {mode!r} (expected mock or openrouter)"
    raise ValueError(msg)


def _build_compaction(
    env: Mapping[str, str],
    *,
    model: ModelClient,
    model_id: str,
    model_mode: str,
) -> tuple[CompactionPolicy | None, Summarizer | None]:
    """Build the default compaction policy and summarizer from IRIS_COMPACT_* knobs."""
    if not _bool_env(env, "IRIS_COMPACT_ENABLED", default=True):
        return None, None
    threshold = _int_env(env, "IRIS_COMPACT_TOKEN_THRESHOLD", DEFAULT_COMPACT_TOKEN_THRESHOLD)
    if threshold <= 0:
        msg = "IRIS_COMPACT_TOKEN_THRESHOLD must be positive"
        raise ValueError(msg)
    default_chars = DEFAULT_MAX_DIGEST_CHARS if model_mode == "mock" else DEFAULT_MAX_SUMMARY_CHARS
    max_chars = _int_env(env, "IRIS_COMPACT_MAX_SUMMARY_CHARS", default_chars)
    if max_chars <= 0:
        msg = "IRIS_COMPACT_MAX_SUMMARY_CHARS must be positive"
        raise ValueError(msg)
    policy = cast("CompactionPolicy", BetweenRunsPolicy(threshold=threshold))
    summarizer: Summarizer
    if model_mode == "mock":
        summarizer = DeterministicSummarizer(max_chars=max_chars)
    else:
        summarizer = ModelSummarizer(model=model, model_id=model_id, max_chars=max_chars)
    return policy, summarizer


def build_runtime(env: Mapping[str, str] | None = None) -> Runtime:
    """Compose all runtime dependencies from environment variables.

    Args:
        env: Environment mapping; defaults to os.environ.

    Returns:
        A fully wired Runtime.
    """
    cfg: Mapping[str, str] = _environ() if env is None else env
    agent_package = cfg.get("IRIS_AGENT", DEFAULT_AGENT_PACKAGE).strip() or DEFAULT_AGENT_PACKAGE
    clock = SystemClock()
    ids = UuidIdGen()
    dsn = resolve_dsn(cfg)
    provider = WarmConnection(
        dsn,
        on_connect=pg_schema.migrate,
        idle_ping_s=_float_env(cfg, "IRIS_DB_IDLE_PING_S", 5.0),
    )
    journal = PgJournal(provider, clock=clock.now, close_connections=False)
    stream = PgStreamSink(provider, close_connections=False)
    artifacts = _build_artifacts(cfg)
    build_context = AgentBuildContext(artifacts=artifacts, env=cfg, clock=clock, connect=provider)
    agent = _load_agent(agent_package, build_context)
    model = _build_model(cfg, agent_package)
    scheduler = _build_scheduler(cfg)
    model_id = cfg.get("IRIS_MODEL", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    model_mode = cfg.get("IRIS_MODEL_MODE", "mock").strip().lower()
    approval_ttl_s = _float_env(cfg, "IRIS_APPROVAL_TTL_S", APPROVAL_DEFAULT_TTL_S)
    deadline_margin_ms = _int_env(cfg, "IRIS_DEADLINE_MARGIN_MS", DEFAULT_DEADLINE_MARGIN_MS)
    max_clock_skew_ms = _int_env(cfg, "IRIS_MAX_CLOCK_SKEW_MS", DEFAULT_MAX_CLOCK_SKEW_MS)
    if deadline_margin_ms < 0:
        msg = "IRIS_DEADLINE_MARGIN_MS must not be negative"
        raise ValueError(msg)
    if max_clock_skew_ms < 0:
        msg = "IRIS_MAX_CLOCK_SKEW_MS must not be negative"
        raise ValueError(msg)
    compaction_policy, summarizer = _build_compaction(
        cfg, model=model, model_id=model_id, model_mode=model_mode
    )
    retry_after_ms = _int_env(cfg, "IRIS_RETRY_AFTER_MS", DEFAULT_RETRY_AFTER_MS)
    if retry_after_ms <= 0:
        msg = "IRIS_RETRY_AFTER_MS must be positive"
        raise ValueError(msg)
    return Runtime(
        journal=journal,
        stream=stream,
        sandbox=MontySandbox(),
        registry=agent.registry,
        model=model,
        artifacts=artifacts,
        scheduler=scheduler,
        clock=clock,
        ids=ids,
        system_prompt=agent.system_prompt,
        model_config=ModelConfig(model=model_id),
        agent_id=agent.agent_id,
        approval_ttl_s=approval_ttl_s,
        deadline_margin_ms=deadline_margin_ms,
        max_clock_skew_ms=max_clock_skew_ms,
        summarizer=summarizer,
        compaction_policy=compaction_policy,
        on_close=provider.close,
        reconnect=provider.invalidate,
        principal_resolver=RequestContextPrincipalResolver.from_env(cfg),
        trust_body_principal=_bool_env(cfg, "IRIS_TRUST_BODY_PRINCIPAL", default=False),
        audit_requests=_bool_env(cfg, "IRIS_AUDIT_LLM_REQUESTS", default=False),
        frozen_system_prompt=_bool_env(cfg, "IRIS_FROZEN_SYSTEM_PROMPT", default=False),
        retry_after_ms=retry_after_ms,
    )


def _environ() -> Mapping[str, str]:
    """Return the process environment mapping."""
    return os.environ


def get_runtime() -> Runtime:
    """Return the module-level lazy runtime singleton (one per warm container)."""
    holder = _holder
    current = holder.runtime
    if current is not None:
        return current
    with holder.lock:
        current = holder.runtime
        if current is None:
            current = build_runtime()
            holder.runtime = current
        return current


def reset_runtime() -> None:
    """Drop the module-level runtime singleton (tests / local tooling)."""
    holder = _holder
    with holder.lock:
        holder.runtime = None


__all__ = [
    "DEFAULT_AGENT_PACKAGE",
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_DEADLINE_MARGIN_MS",
    "DEFAULT_MODEL_ID",
    "AgentBuildContext",
    "AgentDefinition",
    "Runtime",
    "SystemClock",
    "UuidIdGen",
    "WarmConnection",
    "build_runtime",
    "dsn_from_secret",
    "get_runtime",
    "reset_runtime",
    "resolve_dsn",
]
