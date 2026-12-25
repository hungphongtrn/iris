-- iris Postgres schema.
--
-- Every statement is idempotent (IF NOT EXISTS) so migrate() can re-apply it.
-- Tables are unqualified on purpose: deploy into a dedicated schema via the
-- connection search_path (tests use a throwaway schema per test).
--
-- Scale notes:
--   * Primary keys are (session_id, offset), so journal_records / stream_events can be
--     HASH-partitioned by session_id later without rewriting the primary key.
--   * The journal is append-only: offsets are assigned in ascending order, so heap
--     order correlates with the primary-key btree (a "clustered" offset scan in
--     practice) and the (session_id, offset) range scan is the only hot path.
--   * Reads are always bounded ranges anchored at a compaction offset; no query in
--     the adapter scans full history.
--   * Large payloads (raw wire JSON, base64 sandbox snapshots) live in the `payload`
--     jsonb column, which Postgres TOASTs out of line automatically. Indexes never
--     include payload, so index scans do not drag blobs through the hot path.

CREATE TABLE IF NOT EXISTS sessions (
    session_id text PRIMARY KEY,
    -- Fork pointer: this session inherits the source prefix [0, fork_offset) by
    -- reference (no row copies). NULL for root sessions.
    parent_session_id text,
    fork_offset bigint,
    -- Next free journal offset (CAS guard for append).
    tail_offset bigint NOT NULL DEFAULT 0,
    -- Next free outbox stream offset for this session's client stream.
    stream_offset bigint NOT NULL DEFAULT 0,
    -- Fenced single-writer lease (row-level, never advisory locks).
    lease_token text,
    lease_expires_at timestamptz,
    lease_epoch bigint NOT NULL DEFAULT 0,
    -- Highest compaction record offset visible in this session (own or inherited).
    latest_compaction_offset bigint,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT sessions_tail_nonnegative CHECK (tail_offset >= 0),
    CONSTRAINT sessions_stream_nonnegative CHECK (stream_offset >= 0),
    CONSTRAINT sessions_fork_pointer CHECK ((parent_session_id IS NULL) = (fork_offset IS NULL))
);

CREATE TABLE IF NOT EXISTS journal_records (
    session_id text NOT NULL,
    -- "offset" is quoted because OFFSET is a reserved keyword in Postgres.
    "offset" bigint NOT NULL,
    -- Denormalized discriminator/version for cheap filtering without touching payload.
    type text NOT NULL,
    v integer NOT NULL DEFAULT 1,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, "offset")
);

-- Fast "latest compaction below X" lookup (read_from_latest_compaction / fork).
CREATE INDEX IF NOT EXISTS journal_records_compaction_idx
    ON journal_records (session_id, "offset")
    WHERE type = 'compaction';

-- Dedupe of ambiguous commits. A row stores the committed AppendResult so a retry
-- with the same key + payload can be answered without touching the journal.
-- Rows can be pruned after the caller's retry window (see retention.py
-- prune_idempotency_keys / prune_expired); nothing reads them for state.
CREATE TABLE IF NOT EXISTS idempotency_keys (
    session_id text NOT NULL,
    idempotency_key text NOT NULL,
    payload_hash text NOT NULL,
    result jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, idempotency_key)
);

-- Transactional outbox for the client-safe stream. Written in the same transaction
-- as journal_records. stream_id == session_id in this version (per-session stream).
-- Retain only as long as client cursors need; prune old rows with
-- retention.py prune_outbox / prune_expired (no implicit delete on append).
-- Delete only from the oldest offset on: readers rely on the kept rows having no
-- hole, and take sessions.stream_offset as the tail (SPEC §5.13).
CREATE TABLE IF NOT EXISTS stream_events (
    stream_id text NOT NULL,
    "offset" bigint NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stream_id, "offset")
);

-- Cancel flags. Deliberately separate from sessions (and without a foreign key), so
-- request_cancel never waits on the session row a lease holder has locked.
CREATE TABLE IF NOT EXISTS cancel_requests (
    session_id text NOT NULL,
    run_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, run_id)
);
