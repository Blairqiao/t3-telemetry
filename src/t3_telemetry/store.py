"""Persistent store for native session telemetry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import Lock
from typing import TYPE_CHECKING

from t3_telemetry.reasoning import extract_model_reasoning_level

if TYPE_CHECKING:
    from t3_telemetry.quota_log import QuotaReading

SCHEMA_VERSION = 12
MAX_TEXT_CHARS = 2000
MAX_ITEM_CHARS = 300
QUOTA_RESET_JITTER_SECONDS = 5.0
WAL_SIZE_LIMIT = 64 * 1024 * 1024


@dataclass(slots=True)
class SessionRecord:
    session_key: str
    provider: str
    native_id: str
    parent_session_key: str | None = None
    title: str | None = None
    cwd: str | None = None
    model: str | None = None
    origin_hint: str = "unknown"
    first_ts: str | None = None
    last_ts: str | None = None
    reasoning_level: str | None = None
    speed: str | None = None
    host: str | None = None


@dataclass(slots=True)
class StepRecord:
    session_key: str
    event_id: str
    ts: str
    model: str | None = None
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    tool_names: list[str] = field(default_factory=list)
    turn_id: str | None = None
    reasoning_level: str | None = None
    user_turn_id: str | None = None
    speed: str | None = None
    cache_write_1h: int = 0


@dataclass(slots=True)
class TurnRecord:
    session_key: str
    turn_id: str
    kind: str = "provider_turn"
    started_at: str | None = None
    completed_at: str | None = None
    prompt: str | None = None
    prompt_truncated: bool = False
    reply: str | None = None
    reply_truncated: bool = False
    context_limit: int | None = None
    status: str | None = None


@dataclass(slots=True)
class ItemRecord:
    session_key: str
    item_id: str
    turn_id: str
    seq: int
    kind: str
    text: str = ""
    truncated: bool = False
    status: str = "completed"
    started_at: str | None = None
    completed_at: str | None = None
    tool_name: str | None = None
    fields: dict[str, str] = field(default_factory=dict)
    truncated_fields: list[str] = field(default_factory=list)


_ITEM_STATUS_RANK = {"running": 1, "completed": 2, "failed": 3}


def merge_item_record(items: dict[str, ItemRecord], record: ItemRecord) -> None:
    """Merge an ItemRecord into ``items`` by item_id with monotonic status."""
    existing = items.get(record.item_id)
    if existing is None:
        items[record.item_id] = record
        return
    if (existing.turn_id == "" and record.turn_id) or (
        existing.started_at is None and record.started_at is not None and record.turn_id
    ):
        existing.turn_id = record.turn_id
        existing.seq = record.seq
    if record.started_at is not None and (
        existing.started_at is None or record.started_at < existing.started_at
    ):
        existing.started_at = record.started_at
    if record.completed_at is not None and (
        existing.completed_at is None or record.completed_at > existing.completed_at
    ):
        existing.completed_at = record.completed_at
    existing_terminal = existing.status in ("completed", "failed")
    incoming_terminal = record.status in ("completed", "failed")
    if existing_terminal and not incoming_terminal:
        # Preserve terminal details; only fill missing start/identity metadata.
        if existing.kind == "tool" and record.kind != "tool":
            existing.kind = record.kind
        if not existing.text and record.text:
            existing.text = record.text
            existing.truncated = record.truncated
        if existing.tool_name is None and record.tool_name is not None:
            existing.tool_name = record.tool_name
        if not existing.fields and record.fields:
            existing.fields = record.fields
            existing.truncated_fields = record.truncated_fields
        return
    if existing.kind == "tool" and record.kind != "tool":
        existing.kind = record.kind
    elif incoming_terminal and record.kind != "tool":
        existing.kind = record.kind
    if record.text:
        existing.text = record.text
        existing.truncated = record.truncated
    if _ITEM_STATUS_RANK.get(record.status, 0) >= _ITEM_STATUS_RANK.get(existing.status, 0):
        existing.status = record.status
    if existing.tool_name is None and record.tool_name is not None:
        existing.tool_name = record.tool_name
    elif incoming_terminal and record.tool_name is not None:
        existing.tool_name = record.tool_name
    if record.fields:
        existing.fields = record.fields
        existing.truncated_fields = record.truncated_fields


@dataclass(slots=True)
class ParseResult:
    sessions: list[SessionRecord]
    steps: list[StepRecord]
    offset: int
    turns: list[TurnRecord] = field(default_factory=list)
    items: list[ItemRecord] = field(default_factory=list)


def bounded(text: str | None, limit: int) -> tuple[str | None, bool]:
    """Return bounded text and whether it was truncated; blanks become None."""
    if text is None or not text.strip():
        return None, False
    return text[:limit], len(text) > limit


def utc_iso(value: str | datetime) -> str:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
  path TEXT PRIMARY KEY, provider TEXT NOT NULL, size INTEGER NOT NULL,
  mtime_ns INTEGER NOT NULL, offset INTEGER NOT NULL, session_key TEXT,
  inode INTEGER
);
CREATE TABLE IF NOT EXISTS sessions (
  session_key TEXT PRIMARY KEY, provider TEXT NOT NULL, native_id TEXT NOT NULL,
  parent_session_key TEXT, title TEXT, cwd TEXT, model TEXT,
  origin_hint TEXT NOT NULL DEFAULT 'unknown', first_ts TEXT, last_ts TEXT, reasoning_level TEXT,
  speed TEXT, host TEXT
);
CREATE TABLE IF NOT EXISTS steps (
  session_key TEXT NOT NULL, event_id TEXT NOT NULL, ts TEXT NOT NULL, model TEXT,
  input_tokens INTEGER NOT NULL DEFAULT 0, cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_creation_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
  thinking_tokens INTEGER NOT NULL DEFAULT 0, tool_names TEXT NOT NULL DEFAULT '[]', turn_id TEXT,
  reasoning_level TEXT, user_turn_id TEXT, speed TEXT, cache_write_1h INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (session_key, event_id)
);
CREATE INDEX IF NOT EXISTS steps_ts ON steps(ts);
CREATE INDEX IF NOT EXISTS steps_session_ts ON steps(session_key, ts);
CREATE TABLE IF NOT EXISTS turns (
  session_key TEXT NOT NULL, turn_id TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'provider_turn',
  started_at TEXT, completed_at TEXT, prompt TEXT, prompt_truncated INTEGER NOT NULL DEFAULT 0,
  reply TEXT, reply_truncated INTEGER NOT NULL DEFAULT 0, context_limit INTEGER,
  status TEXT,
  PRIMARY KEY (session_key, turn_id)
);
CREATE INDEX IF NOT EXISTS turns_session_started ON turns(session_key, started_at, turn_id);
CREATE TABLE IF NOT EXISTS turn_items (
  session_key TEXT NOT NULL, item_id TEXT NOT NULL, turn_id TEXT NOT NULL, seq INTEGER NOT NULL,
  kind TEXT NOT NULL, text TEXT NOT NULL DEFAULT '', truncated INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'completed', started_at TEXT, completed_at TEXT, tool_name TEXT,
  fields_json TEXT NOT NULL DEFAULT '{}', truncated_fields_json TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY (session_key, item_id)
);
CREATE INDEX IF NOT EXISTS turn_items_turn ON turn_items(session_key, turn_id, seq);
CREATE INDEX IF NOT EXISTS turn_items_session_status_started ON turn_items(session_key, status, started_at, item_id);
CREATE INDEX IF NOT EXISTS turn_items_turn_status_started ON turn_items(session_key, turn_id, status, started_at, item_id);
CREATE TABLE IF NOT EXISTS t3_threads (
  thread_id TEXT PRIMARY KEY, title TEXT, parent_thread_id TEXT, root_thread_id TEXT,
  driver TEXT, provider_instance_id TEXT, created_at TEXT, updated_at TEXT,
  archived_at TEXT, deleted_at TEXT, settled_at TEXT, settled_override TEXT,
  unsettled_at TEXT, snoozed_until TEXT, host TEXT
);
CREATE TABLE IF NOT EXISTS t3_bindings (
  session_key TEXT PRIMARY KEY, thread_id TEXT NOT NULL, provider_thread_id TEXT
);
CREATE TABLE IF NOT EXISTS quota_readings (
  instance_id TEXT NOT NULL, pool TEXT NOT NULL, win TEXT NOT NULL,
  observed_at TEXT NOT NULL, used REAL NOT NULL, resets_at TEXT NOT NULL,
  source TEXT NOT NULL, bucket_id TEXT, host TEXT,
  PRIMARY KEY (instance_id, pool, win, observed_at, source)
);
CREATE INDEX IF NOT EXISTS quota_readings_key ON quota_readings(instance_id, pool, win, observed_at);
CREATE TABLE IF NOT EXISTS quota_files (
  path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, offset INTEGER NOT NULL
);
"""

_SYNC_CHANGE_KEYS = {
    "sessions": ("session_key", None),
    "steps": ("session_key", "event_id"),
    "turns": ("session_key", "turn_id"),
    "turn_items": ("session_key", "item_id"),
    "t3_threads": ("thread_id", None),
    "t3_bindings": ("session_key", None),
}


def _install_sync_change_tracking(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sync_changes (
          seq INTEGER PRIMARY KEY AUTOINCREMENT,
          table_name TEXT NOT NULL,
          record_key TEXT NOT NULL,
          sub_key TEXT NOT NULL DEFAULT '',
          UNIQUE(table_name, record_key, sub_key)
        )
    """)
    for table, (key, sub_key) in _SYNC_CHANGE_KEYS.items():
        record = f"NEW.{key}"
        sub_record = f"NEW.{sub_key}" if sub_key else "''"
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        changed = " OR ".join(f'OLD."{col}" IS NOT NEW."{col}"' for col in columns)
        for operation, suffix, condition in (
            ("INSERT", "ai", ""),
            ("UPDATE", "au", f"WHEN {changed}"),
        ):
            conn.execute(f"""
                CREATE TRIGGER IF NOT EXISTS sync_changes_{table}_{suffix}
                AFTER {operation} ON {table}
                {condition}
                BEGIN
                  DELETE FROM sync_changes
                  WHERE table_name = '{table}' AND record_key = {record} AND sub_key = {sub_record};
                  INSERT INTO sync_changes (table_name, record_key, sub_key)
                  VALUES ('{table}', {record}, {sub_record});
                END
            """)


class TelemetryStore:
    def __init__(self, path: Path, *, read_only: bool = False):
        path = Path(path)
        self.path = path.resolve()
        self.lock = Lock()
        if read_only:
            self.conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA busy_timeout=5000")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA busy_timeout=5000")
            # A checkpoint otherwise leaves the WAL at its largest size (hundreds of MB after a backfill).
            self.conn.execute(f"PRAGMA journal_size_limit={WAL_SIZE_LIMIT}")
            self.conn.executescript(_SCHEMA)
            with self.conn:
                self.conn.execute("BEGIN IMMEDIATE")
                row = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
                if row is not None and int(row[0]) < 2:
                    # v1 filed forked Codex subagent steps under the parent session; re-read Codex.
                    self.conn.execute("DELETE FROM steps WHERE session_key LIKE 'codex:%'")
                    self.conn.execute("DELETE FROM sessions WHERE provider='codex'")
                    self.conn.execute("DELETE FROM files WHERE provider='codex'")
                if row is not None and int(row[0]) < 3:
                    columns = {info[1] for info in self.conn.execute("PRAGMA table_info(steps)")}
                    if "turn_id" not in columns:
                        self.conn.execute("ALTER TABLE steps ADD COLUMN turn_id TEXT")
                    self.conn.execute("DELETE FROM files")
                if row is not None and int(row[0]) < 4:
                    self.conn.execute("DELETE FROM files WHERE provider='antigravity'")
                if row is not None and int(row[0]) < 5:
                    self.conn.execute("DELETE FROM files WHERE provider IN ('antigravity', 'claude')")
                    self.conn.execute("DELETE FROM steps WHERE model LIKE '<%'")
                    self.conn.execute("UPDATE sessions SET model=NULL WHERE model LIKE '<%'")
                if row is not None and int(row[0]) < 7:
                    session_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(sessions)")}
                    if "reasoning_level" not in session_columns:
                        self.conn.execute("ALTER TABLE sessions ADD COLUMN reasoning_level TEXT")
                    step_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(steps)")}
                    for column in ("reasoning_level", "user_turn_id"):
                        if column not in step_columns:
                            self.conn.execute(f"ALTER TABLE steps ADD COLUMN {column} TEXT")
                    updates = []
                    for key, event_id, model in self.conn.execute("""
                        SELECT session_key, event_id, model FROM steps
                        WHERE reasoning_level IS NULL AND model IS NOT NULL
                    """):
                        level = extract_model_reasoning_level(model)
                        if level is not None:
                            updates.append((level, key, event_id))
                    self._backfill_step_reasoning(updates)
                    self.conn.execute("DELETE FROM files")
                if row is not None and int(row[0]) < 8:
                    session_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(sessions)")}
                    if "speed" not in session_columns:
                        self.conn.execute("ALTER TABLE sessions ADD COLUMN speed TEXT")
                    step_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(steps)")}
                    if "speed" not in step_columns:
                        self.conn.execute("ALTER TABLE steps ADD COLUMN speed TEXT")
                    if "cache_write_1h" not in step_columns:
                        self.conn.execute("ALTER TABLE steps ADD COLUMN cache_write_1h INTEGER NOT NULL DEFAULT 0")
                    self.conn.execute("DELETE FROM files WHERE provider IN ('claude', 'codex', 'antigravity')")
                turn_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(turns)")}
                if "status" not in turn_columns:
                    self.conn.execute("ALTER TABLE turns ADD COLUMN status TEXT")
                    if row is not None and int(row[0]) >= 8:
                        self.conn.execute("DELETE FROM files WHERE provider IN ('claude', 'codex', 'antigravity')")
                if row is not None and int(row[0]) < 9:
                    session_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(sessions)")}
                    if "host" not in session_columns:
                        self.conn.execute("ALTER TABLE sessions ADD COLUMN host TEXT")
                    thread_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(t3_threads)")}
                    if "host" not in thread_columns:
                        self.conn.execute("ALTER TABLE t3_threads ADD COLUMN host TEXT")
                if row is not None and int(row[0]) < 10:
                    thread_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(t3_threads)")}
                    for col in ("archived_at", "deleted_at", "settled_at", "settled_override", "unsettled_at", "snoozed_until"):
                        if col not in thread_columns:
                            self.conn.execute(f"ALTER TABLE t3_threads ADD COLUMN {col} TEXT")
                    # Recreate sync_changes triggers on t3_threads so updates to the new columns are tracked.
                    self.conn.execute("DROP TRIGGER IF EXISTS sync_changes_t3_threads_ai")
                    self.conn.execute("DROP TRIGGER IF EXISTS sync_changes_t3_threads_au")
                quota_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(quota_readings)")}
                if "host" not in quota_columns:
                    # v11: synced readings remember their host; NULL is this machine.
                    self.conn.execute("ALTER TABLE quota_readings ADD COLUMN host TEXT")
                file_columns = {info[1] for info in self.conn.execute("PRAGMA table_info(files)")}
                if "inode" not in file_columns:
                    # v12: track inode so atomic file replacements reset byte offsets.
                    self.conn.execute("ALTER TABLE files ADD COLUMN inode INTEGER")
                _install_sync_change_tracking(self.conn)
                self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def upsert_sessions(self, records: list[SessionRecord]) -> None:
        with self.lock, self.conn:
            self._upsert_sessions(records)

    def _upsert_sessions(self, records: list[SessionRecord]) -> None:
        self.conn.executemany("""
            INSERT INTO sessions (session_key, provider, native_id, parent_session_key,
              title, cwd, model, origin_hint, first_ts, last_ts, reasoning_level, speed, host)
            VALUES (:session_key, :provider, :native_id, :parent_session_key,
              :title, :cwd, :model, :origin_hint, :first_ts, :last_ts, :reasoning_level, :speed, :host)
            ON CONFLICT(session_key) DO UPDATE SET
              provider=COALESCE(excluded.provider, sessions.provider),
              native_id=COALESCE(excluded.native_id, sessions.native_id),
              parent_session_key=COALESCE(excluded.parent_session_key, sessions.parent_session_key),
              title=COALESCE(excluded.title, sessions.title), cwd=COALESCE(excluded.cwd, sessions.cwd),
              model=COALESCE(excluded.model, sessions.model),
              reasoning_level=COALESCE(excluded.reasoning_level, sessions.reasoning_level),
              speed=COALESCE(excluded.speed, sessions.speed),
              host=COALESCE(excluded.host, sessions.host),
              origin_hint=CASE WHEN
                (CASE excluded.origin_hint WHEN 't3' THEN 3 WHEN 'cli' THEN 2 WHEN 'sdk' THEN 1 ELSE 0 END) >
                (CASE sessions.origin_hint WHEN 't3' THEN 3 WHEN 'cli' THEN 2 WHEN 'sdk' THEN 1 ELSE 0 END)
                THEN excluded.origin_hint ELSE sessions.origin_hint END,
              first_ts=CASE WHEN sessions.first_ts IS NULL THEN excluded.first_ts
                WHEN excluded.first_ts IS NULL THEN sessions.first_ts ELSE MIN(sessions.first_ts, excluded.first_ts) END,
              last_ts=CASE WHEN sessions.last_ts IS NULL THEN excluded.last_ts
                WHEN excluded.last_ts IS NULL THEN sessions.last_ts ELSE MAX(sessions.last_ts, excluded.last_ts) END
        """, [asdict(record) for record in records])

    def upsert_steps(self, records: list[StepRecord]) -> None:
        with self.lock, self.conn:
            self._upsert_steps(records)

    def _upsert_steps(self, records: list[StepRecord]) -> None:
        for record in records:
            row = self.conn.execute("SELECT tool_names FROM steps WHERE session_key=? AND event_id=?",
                                    (record.session_key, record.event_id)).fetchone()
            names = list(dict.fromkeys((json.loads(row[0]) if row else []) + record.tool_names))
            values = asdict(record)
            values["tool_names"] = json.dumps(names)
            self.conn.execute("""
                INSERT INTO steps (session_key, event_id, ts, model, input_tokens, cache_read_tokens,
                  cache_creation_tokens, output_tokens, thinking_tokens, tool_names, turn_id, reasoning_level,
                  user_turn_id, speed, cache_write_1h)
                VALUES (:session_key, :event_id, :ts, :model, :input_tokens,
                  :cache_read_tokens, :cache_creation_tokens, :output_tokens, :thinking_tokens, :tool_names, :turn_id,
                  :reasoning_level, :user_turn_id, :speed, :cache_write_1h)
                ON CONFLICT(session_key, event_id) DO UPDATE SET
                  ts=excluded.ts, model=excluded.model, input_tokens=excluded.input_tokens,
                  cache_read_tokens=excluded.cache_read_tokens, cache_creation_tokens=excluded.cache_creation_tokens,
                  output_tokens=excluded.output_tokens, thinking_tokens=excluded.thinking_tokens,
                  tool_names=excluded.tool_names, turn_id=COALESCE(excluded.turn_id, steps.turn_id),
                  reasoning_level=COALESCE(excluded.reasoning_level, steps.reasoning_level),
                  user_turn_id=COALESCE(excluded.user_turn_id, steps.user_turn_id),
                  speed=COALESCE(excluded.speed, steps.speed),
                  cache_write_1h=CASE
                    WHEN excluded.cache_write_1h > 0 THEN excluded.cache_write_1h
                    WHEN excluded.cache_creation_tokens >= steps.cache_write_1h THEN steps.cache_write_1h
                    ELSE excluded.cache_write_1h
                  END
            """, values)

    def null_reasoning_steps(self) -> list[sqlite3.Row]:
        """Return steps linked to T3 threads that have no reasoning level."""
        with self.lock:
            return self.conn.execute("""
                SELECT st.session_key, st.event_id, st.ts, b.thread_id
                FROM steps st JOIN t3_bindings b ON b.session_key = st.session_key
                WHERE st.reasoning_level IS NULL
                ORDER BY st.ts
            """).fetchall()

    def backfill_step_reasoning(self, updates: Iterable[tuple[str, str, str]]) -> int:
        """Apply (level, session key, event ID) updates to unlabeled steps."""
        with self.lock, self.conn:
            return self._backfill_step_reasoning(updates)

    def _backfill_step_reasoning(self, updates: Iterable[tuple[str, str, str]]) -> int:
        return self.conn.executemany("""
            UPDATE steps SET reasoning_level=?
            WHERE session_key=? AND event_id=? AND reasoning_level IS NULL
        """, updates).rowcount

    def null_speed_steps(self) -> list[sqlite3.Row]:
        """Return Codex steps linked to T3 threads that have no recorded speed."""
        with self.lock:
            return self.conn.execute("""
                SELECT st.session_key, st.event_id, st.ts, st.model, st.turn_id,
                       b.thread_id, b.provider_thread_id, s.provider
                FROM steps st
                JOIN sessions s ON s.session_key = st.session_key
                JOIN t3_bindings b ON b.session_key = st.session_key
                WHERE st.speed IS NULL AND s.provider = 'codex'
                ORDER BY st.ts
            """).fetchall()

    def backfill_step_speed(self, updates: Iterable[tuple[str, str, str]]) -> int:
        """Apply (speed, session key, event ID) updates to steps with NULL speed."""
        with self.lock, self.conn:
            return self.conn.executemany("""
                UPDATE steps SET speed=?
                WHERE session_key=? AND event_id=? AND speed IS NULL
            """, updates).rowcount

    def upsert_turns(self, records: list[TurnRecord]) -> None:
        with self.lock, self.conn:
            self._upsert_turns(records)

    def _upsert_turns(self, records: list[TurnRecord]) -> None:
        self.conn.executemany("""
            INSERT INTO turns (session_key, turn_id, kind, started_at, completed_at,
              prompt, prompt_truncated, reply, reply_truncated, context_limit, status)
            VALUES (:session_key, :turn_id, :kind, :started_at, :completed_at,
              :prompt, :prompt_truncated, :reply, :reply_truncated, :context_limit, :status)
            ON CONFLICT(session_key, turn_id) DO UPDATE SET
              kind=COALESCE(excluded.kind, turns.kind),
              started_at=CASE WHEN turns.started_at IS NULL THEN excluded.started_at
                WHEN excluded.started_at IS NULL THEN turns.started_at ELSE MIN(turns.started_at, excluded.started_at) END,
              completed_at=CASE WHEN turns.completed_at IS NULL THEN excluded.completed_at
                WHEN excluded.completed_at IS NULL THEN turns.completed_at ELSE MAX(turns.completed_at, excluded.completed_at) END,
              prompt_truncated=CASE WHEN turns.prompt IS NULL THEN excluded.prompt_truncated ELSE turns.prompt_truncated END,
              prompt=COALESCE(turns.prompt, excluded.prompt),
              reply_truncated=CASE WHEN excluded.reply IS NOT NULL THEN excluded.reply_truncated ELSE turns.reply_truncated END,
              reply=COALESCE(excluded.reply, turns.reply),
              context_limit=COALESCE(excluded.context_limit, turns.context_limit),
              status=CASE
                WHEN turns.status = 'failed' THEN 'failed'
                WHEN excluded.status = 'failed' THEN 'failed'
                WHEN turns.status = 'completed' THEN 'completed'
                WHEN excluded.status = 'completed' THEN 'completed'
                WHEN turns.status = 'running' THEN 'running'
                WHEN excluded.status = 'running' THEN 'running'
                ELSE COALESCE(excluded.status, turns.status)
              END
        """, [asdict(record) for record in records])

    def upsert_items(self, records: list[ItemRecord]) -> None:
        with self.lock, self.conn:
            self._upsert_items(records)

    def _upsert_items(self, records: list[ItemRecord]) -> None:
        values = []
        for record in records:
            item = asdict(record)
            item["fields_json"] = json.dumps(item.pop("fields"))
            item["truncated_fields_json"] = json.dumps(item.pop("truncated_fields"))
            values.append(item)
        self.conn.executemany("""
            INSERT INTO turn_items VALUES (:session_key, :item_id, :turn_id, :seq, :kind, :text,
              :truncated, :status, :started_at, :completed_at, :tool_name, :fields_json, :truncated_fields_json)
            ON CONFLICT(session_key, item_id) DO UPDATE SET
              turn_id=CASE
                WHEN turn_items.turn_id = '' AND excluded.turn_id != '' THEN excluded.turn_id
                WHEN turn_items.started_at IS NULL AND excluded.started_at IS NOT NULL AND excluded.turn_id != '' THEN excluded.turn_id
                ELSE turn_items.turn_id
              END,
              seq=CASE
                WHEN turn_items.turn_id = '' AND excluded.turn_id != '' THEN excluded.seq
                WHEN turn_items.started_at IS NULL AND excluded.started_at IS NOT NULL AND excluded.turn_id != '' THEN excluded.seq
                ELSE turn_items.seq
              END,
              kind=CASE
                WHEN turn_items.status IN ('completed', 'failed') AND excluded.status = 'running' THEN
                  CASE WHEN turn_items.kind = 'tool' AND excluded.kind != 'tool' THEN excluded.kind ELSE turn_items.kind END
                WHEN excluded.kind != 'tool' THEN excluded.kind
                ELSE COALESCE(turn_items.kind, excluded.kind)
              END,
              started_at=CASE
                WHEN turn_items.started_at IS NULL THEN excluded.started_at
                WHEN excluded.started_at IS NULL THEN turn_items.started_at
                ELSE MIN(turn_items.started_at, excluded.started_at)
              END,
              tool_name=CASE
                WHEN turn_items.status IN ('completed', 'failed') AND excluded.status = 'running' THEN
                  COALESCE(turn_items.tool_name, excluded.tool_name)
                ELSE COALESCE(excluded.tool_name, turn_items.tool_name)
              END,
              truncated=CASE
                WHEN turn_items.status IN ('completed', 'failed') AND excluded.status = 'running' THEN
                  CASE WHEN turn_items.text = '' AND excluded.text != '' THEN excluded.truncated ELSE turn_items.truncated END
                WHEN excluded.text != '' THEN excluded.truncated
                ELSE turn_items.truncated
              END,
              text=CASE
                WHEN turn_items.status IN ('completed', 'failed') AND excluded.status = 'running' THEN
                  CASE WHEN turn_items.text = '' AND excluded.text != '' THEN excluded.text ELSE turn_items.text END
                WHEN excluded.text != '' THEN excluded.text
                ELSE turn_items.text
              END,
              completed_at=CASE
                WHEN turn_items.completed_at IS NULL THEN excluded.completed_at
                WHEN excluded.completed_at IS NULL THEN turn_items.completed_at
                ELSE MAX(turn_items.completed_at, excluded.completed_at)
              END,
              status=CASE
                WHEN turn_items.status = 'failed' THEN 'failed'
                WHEN excluded.status = 'failed' THEN 'failed'
                WHEN turn_items.status = 'completed' THEN 'completed'
                WHEN excluded.status = 'completed' THEN 'completed'
                ELSE excluded.status
              END,
              fields_json=CASE
                WHEN turn_items.status IN ('completed', 'failed') AND excluded.status = 'running' THEN
                  CASE WHEN turn_items.fields_json = '{}' AND excluded.fields_json != '{}' THEN excluded.fields_json ELSE turn_items.fields_json END
                WHEN excluded.fields_json != '{}' THEN excluded.fields_json
                ELSE turn_items.fields_json
              END,
              truncated_fields_json=CASE
                WHEN turn_items.status IN ('completed', 'failed') AND excluded.status = 'running' THEN
                  CASE WHEN turn_items.fields_json = '{}' AND excluded.fields_json != '{}' THEN excluded.truncated_fields_json ELSE turn_items.truncated_fields_json END
                WHEN excluded.truncated_fields_json != '[]' THEN excluded.truncated_fields_json
                ELSE turn_items.truncated_fields_json
              END
        """, values)

    def get_meta(self, key: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def last_turn_id(self, session_key: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT turn_id FROM turns WHERE session_key=? ORDER BY started_at DESC, turn_id DESC LIMIT 1", (session_key,)).fetchone()
            return row[0] if row else None

    def _rows_for(self, session_keys: list[str], select: str, order: tuple) -> list[sqlite3.Row]:
        if not session_keys:
            return []
        session_keys = list(dict.fromkeys(session_keys))
        rows = []
        with self.lock:
            for start in range(0, len(session_keys), 500):
                chunk = session_keys[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(self.conn.execute(f"{select} WHERE {order[0]} IN ({placeholders})", chunk).fetchall())
        rows.sort(key=order[1])
        return rows

    def steps_for(self, session_keys: list[str]) -> list[sqlite3.Row]:
        return self._rows_for(session_keys, "SELECT steps.*, sessions.provider FROM steps JOIN sessions ON sessions.session_key=steps.session_key",
                              ("steps.session_key", lambda row: row["ts"]))

    def turns_for(self, session_keys: list[str]) -> list[sqlite3.Row]:
        return self._rows_for(session_keys, "SELECT * FROM turns",
                              ("session_key", lambda row: (row["started_at"] or "", row["turn_id"])))

    def items_for(self, session_keys: list[str]) -> list[sqlite3.Row]:
        return self._rows_for(session_keys, "SELECT * FROM turn_items",
                              ("session_key", lambda row: (
                                  row["session_key"],
                                  row["turn_id"],
                                  row["started_at"] or row["completed_at"] or "",
                                  row["seq"],
                                  row["item_id"],
                              )))

    def live_session_summaries(self) -> dict[str, tuple[str | None, str | None, str | None, str | None, str | None]]:
        """Return compact per-session summary tuples without reading payload columns.

        Maps ``session_key`` to ``(last_turn_status, last_turn_started_at, last_turn_completed_at,
        last_step_ts, last_model_step_completed_at)``.
        """
        # Mutable lists accumulated in one SQLite round-trip, then returned as tuples.
        acc: dict[str, list[str | None]] = {}
        sql = """
            SELECT 0, session_key, MAX(ts), NULL, NULL
            FROM steps GROUP BY session_key
            UNION ALL
            SELECT 1, session_key, status, started_at, completed_at
            FROM (
                SELECT session_key, status, started_at, completed_at,
                       ROW_NUMBER() OVER (PARTITION BY session_key ORDER BY started_at DESC, turn_id DESC) AS rn
                FROM turns
            ) WHERE rn = 1
            UNION ALL
            SELECT 2, session_key, MAX(completed_at), NULL, NULL
            FROM turns WHERE kind = 'model_step' AND completed_at IS NOT NULL GROUP BY session_key
        """
        with self.lock:
            cur = self.conn.cursor()
            cur.row_factory = None
            try:
                cur.execute(sql)
                while True:
                    batch = cur.fetchmany(2048)
                    if not batch:
                        break
                    for src, sk, v1, v2, v3 in batch:
                        slot = acc.get(sk)
                        if slot is None:
                            slot = [None, None, None, None, None]
                            acc[sk] = slot
                        if src == 0:
                            slot[3] = v1
                        elif src == 1:
                            slot[0] = v1
                            slot[1] = v2
                            slot[2] = v3
                        else:
                            slot[4] = v1
            finally:
                cur.close()
        return {sk: (s[0], s[1], s[2], s[3], s[4]) for sk, s in acc.items()}

    def live_turns_for(
        self, session_keys: list[str], *, limit_per_session: int = 4,
    ) -> dict[str, list[sqlite3.Row]]:
        """Return latest turn lifecycle rows per session without reading prompt/reply text."""
        grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
        if not session_keys or limit_per_session <= 0:
            return dict(grouped)
        unique_keys = list(dict.fromkeys(session_keys))
        branch = (
            "SELECT * FROM ("
            "SELECT session_key, turn_id, kind, started_at, completed_at, status "
            "FROM turns WHERE session_key = ? "
            "ORDER BY started_at DESC, turn_id DESC LIMIT ?"
            ")"
        )
        with self.lock:
            for start in range(0, len(unique_keys), 200):
                chunk = unique_keys[start:start + 200]
                sql = " UNION ALL ".join(branch for _ in chunk)
                params: list[object] = []
                for key in chunk:
                    params.append(key)
                    params.append(limit_per_session)
                for row in self.conn.execute(sql, params).fetchall():
                    grouped[row["session_key"]].append(row)
        for rows in grouped.values():
            rows.reverse()
        return dict(grouped)

    def live_steps_for(
        self, session_keys: list[str], *, limit_per_session: int = 8,
    ) -> dict[str, list[sqlite3.Row]]:
        """Return latest usage observation rows per session in insertion order."""
        grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
        if not session_keys or limit_per_session <= 0:
            return dict(grouped)
        unique_keys = list(dict.fromkeys(session_keys))
        branch = (
            "SELECT * FROM ("
            "SELECT session_key, event_id, ts, model, output_tokens, "
            "thinking_tokens, turn_id, user_turn_id, rowid AS row_ord "
            "FROM steps WHERE session_key = ? "
            "ORDER BY ts DESC, rowid DESC LIMIT ?"
            ")"
        )
        with self.lock:
            for start in range(0, len(unique_keys), 200):
                chunk = unique_keys[start:start + 200]
                sql = " UNION ALL ".join(branch for _ in chunk)
                params: list[object] = []
                for key in chunk:
                    params.append(key)
                    params.append(limit_per_session)
                for row in self.conn.execute(sql, params).fetchall():
                    grouped[row["session_key"]].append(row)
        for rows in grouped.values():
            rows.sort(key=lambda row: row["row_ord"])
        return dict(grouped)

    def live_items_for(
        self,
        session_keys: list[str],
        *,
        turn_ids_by_session: dict[str, str] | None = None,
        limit_per_session: int = 20,
    ) -> dict[str, list[sqlite3.Row]]:
        """Return bounded running and current-turn item metadata per session without payload text."""
        grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
        if not session_keys or limit_per_session <= 0:
            return dict(grouped)
        unique_keys = list(dict.fromkeys(session_keys))
        running_branch = (
            "SELECT * FROM ("
            "SELECT session_key, item_id, turn_id, seq, kind, status, "
            "started_at, completed_at, tool_name "
            "FROM turn_items WHERE session_key = ? AND status = 'running' "
            "ORDER BY started_at DESC, item_id DESC LIMIT ?"
            ")"
        )
        running_turn_branch = running_branch.replace(
            "AND status = 'running'", "AND turn_id = ? AND status = 'running'",
        )
        turn_branch = (
            "SELECT * FROM ("
            "SELECT session_key, item_id, turn_id, seq, kind, status, "
            "started_at, completed_at, tool_name "
            "FROM turn_items WHERE session_key = ? AND turn_id = ? "
            "ORDER BY seq DESC LIMIT ?"
            ")"
        )
        latest_turn_branch = (
            "SELECT * FROM ("
            "SELECT session_key, item_id, turn_id, seq, kind, status, "
            "started_at, completed_at, tool_name "
            "FROM turn_items WHERE session_key = ? AND turn_id = ("
            "SELECT turn_id FROM turns WHERE session_key = ? "
            "ORDER BY started_at DESC, turn_id DESC LIMIT 1"
            ") ORDER BY seq DESC LIMIT ?"
            ")"
        )
        seen_by_session: dict[str, set[str]] = defaultdict(set)
        with self.lock:
            for start in range(0, len(unique_keys), 100):
                chunk = unique_keys[start:start + 100]
                branches: list[str] = []
                params: list[object] = []
                for key in chunk:
                    turn_id = turn_ids_by_session.get(key) if turn_ids_by_session is not None else None
                    if turn_id:
                        branches.append(running_turn_branch)
                        params.extend((key, turn_id))
                    else:
                        branches.append(running_branch)
                        params.append(key)
                    params.append(limit_per_session)
                    if turn_ids_by_session is None:
                        branches.append(latest_turn_branch)
                        params.append(key)
                        params.append(key)
                        params.append(limit_per_session)
                    else:
                        if turn_id:
                            branches.append(turn_branch)
                            params.append(key)
                            params.append(turn_id)
                            params.append(limit_per_session)
                sql = " UNION ALL ".join(branches)
                for row in self.conn.execute(sql, params).fetchall():
                    key = row["session_key"]
                    item_id = row["item_id"]
                    if item_id in seen_by_session[key]:
                        continue
                    seen_by_session[key].add(item_id)
                    grouped[key].append(row)
        for rows in grouped.values():
            rows.sort(
                key=lambda row: (
                    row["turn_id"],
                    row["started_at"] or row["completed_at"] or "",
                    row["seq"],
                    row["item_id"],
                )
            )
        return dict(grouped)

    def sessions_by_key(self) -> dict[str, SessionRecord]:
        return {session.session_key: session for session in self.sessions()}

    def get_file(self, path: Path) -> tuple[int, int, int] | None:
        with self.lock:
            row = self.conn.execute("SELECT size, mtime_ns, offset FROM files WHERE path=?", (str(path),)).fetchone()
            return tuple(row) if row else None

    def get_file_state(self, path: Path) -> tuple[int, int, int, int | None] | None:
        with self.lock:
            try:
                row = self.conn.execute(
                    "SELECT size, mtime_ns, offset, inode FROM files WHERE path=?", (str(path),)
                ).fetchone()
            except sqlite3.OperationalError:
                row = self.conn.execute(
                    "SELECT size, mtime_ns, offset FROM files WHERE path=?", (str(path),)
                ).fetchone()
                return (row[0], row[1], row[2], None) if row else None
            return tuple(row) if row else None

    def get_file_session_key(self, path: Path) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT session_key FROM files WHERE path=?", (str(path),)).fetchone()
            return row[0] if row else None

    def set_file(self, path: Path, provider: str, size: int, mtime_ns: int, offset: int,
                 session_key: str | None, *, inode: int | None = None) -> None:
        with self.lock, self.conn:
            self._set_file(path, provider, size, mtime_ns, offset, session_key, inode=inode)

    def _set_file(self, path: Path, provider: str, size: int, mtime_ns: int, offset: int,
                  session_key: str | None, *, inode: int | None = None) -> None:
        self.conn.execute("""INSERT INTO files (path, provider, size, mtime_ns, offset, session_key, inode)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET provider=excluded.provider, size=excluded.size,
            mtime_ns=excluded.mtime_ns, offset=excluded.offset, session_key=excluded.session_key,
            inode=excluded.inode""",
            (str(path), provider, size, mtime_ns, offset, session_key, inode))

    def commit_file_batch(self, path: Path, provider: str, size: int, mtime_ns: int,
                          result: ParseResult, *, inode: int | None = None) -> None:
        """Atomically persist one file's parsed rows and its new file cursor."""
        key = result.sessions[0].session_key if result.sessions else None
        with self.lock, self.conn:
            self._upsert_sessions(result.sessions)
            self._upsert_steps(result.steps)
            self._upsert_turns(result.turns)
            self._upsert_items(result.items)
            self._set_file(path, provider, size, mtime_ns, result.offset, key, inode=inode)

    def insert_quota_readings(self, readings: Iterable[QuotaReading], *, min_gap_seconds: float = 300.0) -> int:
        ordered = sorted(readings, key=lambda reading: reading.observed_at)
        if not ordered:
            return 0
        with self.lock, self.conn:
            # Serialize the latest-row check with writes from other connections.
            self.conn.execute("BEGIN IMMEDIATE")
            return self._insert_quota_readings(ordered, min_gap_seconds=min_gap_seconds)

    def _insert_quota_readings(self, readings: Iterable[QuotaReading], *, min_gap_seconds: float = 300.0) -> int:
        ordered = sorted(readings, key=lambda reading: reading.observed_at)
        inserted = 0
        for reading in ordered:
            key = (reading.instance_id, reading.pool, reading.win)
            observed = utc_iso(reading.observed_at)
            reset = utc_iso(reading.resets_at)
            if min_gap_seconds > 0:
                # Compare against the same host's series: another machine's account may differ.
                latest = self.conn.execute("""
                    SELECT observed_at, used, resets_at FROM quota_readings
                    WHERE instance_id=? AND pool=? AND win=? AND host IS ?
                    ORDER BY observed_at DESC, rowid DESC LIMIT 1
                """, (*key, getattr(reading, "host", None))).fetchone()
                # Live clients report one reset a second or so apart from poll to poll.
                if (latest and latest["observed_at"] <= observed
                        and abs((datetime.fromisoformat(latest["resets_at"]) - datetime.fromisoformat(reset))
                                .total_seconds()) <= QUOTA_RESET_JITTER_SECONDS
                        and abs(latest["used"] - reading.used) <= 1e-12):
                    gap = datetime.fromisoformat(observed) - datetime.fromisoformat(latest["observed_at"])
                    if gap.total_seconds() < min_gap_seconds:
                        continue
            cursor = self.conn.execute("""
                INSERT OR IGNORE INTO quota_readings
                (instance_id, pool, win, observed_at, used, resets_at, source, bucket_id, host)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (*key, observed, reading.used, reset, reading.source, reading.bucket_id,
                  getattr(reading, "host", None)))
            inserted += cursor.rowcount
        return inserted

    def iter_quota_readings(
        self,
        since_utc: str | None = None,
        until_utc: str | None = None,
        *,
        batch_size: int = 2048,
    ) -> Iterator[tuple]:
        """Stream quota reading tuples ordered by (instance_id, pool, win, observed_at)."""
        sql = (
            "SELECT instance_id, pool, win, observed_at, used, resets_at, source, host "
            "FROM quota_readings"
        )
        clauses: list[str] = []
        params: list[str] = []
        if since_utc is not None:
            clauses.append("observed_at >= ?")
            params.append(utc_iso(since_utc))
        if until_utc is not None:
            clauses.append("observed_at <= ?")
            params.append(utc_iso(until_utc))
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY instance_id, pool, win, observed_at"
        with self.lock:
            cur = self.conn.cursor()
            cur.row_factory = None
            try:
                cur.execute(sql, params)
                while True:
                    batch = cur.fetchmany(batch_size)
                    if not batch:
                        break
                    yield from batch
            finally:
                cur.close()

    def quota_readings(self, since_utc: str | None = None) -> list[sqlite3.Row]:
        """Return rows ordered by instance, pool, window and observation time."""
        query = "SELECT * FROM quota_readings"
        params = ()
        if since_utc is not None:
            query += " WHERE observed_at >= ?"
            params = (utc_iso(since_utc),)
        with self.lock:
            return self.conn.execute(query + " ORDER BY instance_id, pool, win, observed_at", params).fetchall()

    def latest_quota_readings(self, since_utc: str) -> list[sqlite3.Row]:
        """Return the most recent quota reading per (instance_id, pool, win, host) since ``since_utc``."""
        with self.lock:
            return self.conn.execute("""
                SELECT instance_id, pool, win, observed_at, used, resets_at, source, host
                FROM (
                    SELECT instance_id, pool, win, observed_at, used, resets_at, source, host,
                           ROW_NUMBER() OVER (
                               PARTITION BY instance_id, pool, win, host
                               ORDER BY observed_at DESC, rowid DESC
                           ) AS rn
                    FROM quota_readings
                    WHERE observed_at >= ?
                )
                WHERE rn = 1
            """, (utc_iso(since_utc),)).fetchall()

    def get_quota_file(self, path: Path) -> tuple[int, int, int] | None:
        with self.lock:
            row = self.conn.execute("SELECT size, mtime_ns, offset FROM quota_files WHERE path=?",
                                    (str(path),)).fetchone()
            return tuple(row) if row else None

    def set_quota_file(self, path: Path, size: int, mtime_ns: int, offset: int) -> None:
        with self.lock, self.conn:
            self.conn.execute("""
                INSERT INTO quota_files VALUES (?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET size=excluded.size, mtime_ns=excluded.mtime_ns,
                    offset=excluded.offset
            """, (str(path), size, mtime_ns, offset))

    def session_files(self) -> dict[str, str]:
        """Map each session key to its lexicographically first source path."""
        with self.lock:
            return dict(self.conn.execute("""
                SELECT session_key, MIN(path) FROM files WHERE session_key IS NOT NULL GROUP BY session_key
            """).fetchall())

    def replace_t3_graph(
        self, threads: list[dict], bindings: list[dict], deleted: dict[str, str] | None = None
    ) -> None:
        with self.lock, self.conn:
            self._upsert_t3_graph(threads, bindings)
            if deleted:
                # T3 soft-deletes threads and then drops them from the live snapshot,
                # so without this the store keeps the last pre-delete row forever.
                self.conn.executemany(
                    "UPDATE t3_threads SET deleted_at=? WHERE thread_id=? AND deleted_at IS NULL",
                    [(deleted_at, tid) for tid, deleted_at in deleted.items()],
                )

    def _upsert_t3_graph(self, threads: list[dict], bindings: list[dict]) -> None:
        columns = (
            "thread_id", "title", "parent_thread_id", "root_thread_id", "driver",
            "provider_instance_id", "created_at", "updated_at",
            "archived_at", "deleted_at", "settled_at", "settled_override",
            "unsettled_at", "snoozed_until", "host",
        )
        for thread in threads:
            self.conn.execute("""
                INSERT INTO t3_threads (thread_id, title, parent_thread_id, root_thread_id, driver,
                  provider_instance_id, created_at, updated_at, archived_at, deleted_at,
                  settled_at, settled_override, unsettled_at, snoozed_until, host)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET title=excluded.title,
                  parent_thread_id=excluded.parent_thread_id, root_thread_id=excluded.root_thread_id,
                  driver=excluded.driver, provider_instance_id=excluded.provider_instance_id,
                  created_at=excluded.created_at, updated_at=excluded.updated_at,
                  archived_at=excluded.archived_at, deleted_at=excluded.deleted_at,
                  settled_at=excluded.settled_at, settled_override=excluded.settled_override,
                  unsettled_at=excluded.unsettled_at, snoozed_until=excluded.snoozed_until,
                  host=COALESCE(excluded.host, t3_threads.host)
                WHERE t3_threads.title IS NOT excluded.title
                  OR t3_threads.parent_thread_id IS NOT excluded.parent_thread_id
                  OR t3_threads.root_thread_id IS NOT excluded.root_thread_id
                  OR t3_threads.driver IS NOT excluded.driver
                  OR t3_threads.provider_instance_id IS NOT excluded.provider_instance_id
                  OR t3_threads.created_at IS NOT excluded.created_at
                  OR t3_threads.updated_at IS NOT excluded.updated_at
                  OR t3_threads.archived_at IS NOT excluded.archived_at
                  OR t3_threads.deleted_at IS NOT excluded.deleted_at
                  OR t3_threads.settled_at IS NOT excluded.settled_at
                  OR t3_threads.settled_override IS NOT excluded.settled_override
                  OR t3_threads.unsettled_at IS NOT excluded.unsettled_at
                  OR t3_threads.snoozed_until IS NOT excluded.snoozed_until
                  OR t3_threads.host IS NOT COALESCE(excluded.host, t3_threads.host)
            """, tuple(thread.get(c) for c in columns))
        for binding in bindings:
            self.conn.execute("""
                INSERT INTO t3_bindings (session_key, thread_id, provider_thread_id)
                VALUES (?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET thread_id=excluded.thread_id,
                  provider_thread_id=excluded.provider_thread_id
                WHERE t3_bindings.thread_id IS NOT excluded.thread_id
                  OR t3_bindings.provider_thread_id IS NOT excluded.provider_thread_id
            """, (binding["session_key"], binding["thread_id"], binding.get("provider_thread_id")))

    def mark_origin_under(self, root: Path, origin: str) -> int:
        """Assign the origin to sessions with an unknown origin and return the count."""
        prefix = str(root).rstrip("/") + "/"
        with self.lock, self.conn:
            return self.conn.execute("""UPDATE sessions SET origin_hint=? WHERE origin_hint='unknown' AND session_key IN
                (SELECT session_key FROM files WHERE substr(path, 1, ?)=?)""", (origin, len(prefix), prefix)).rowcount

    def first_prompts(self) -> dict[str, str]:
        """Each session's earliest recorded prompt, to name sessions that have no title."""
        with self.lock:
            # SQLite takes the bare column from the row that holds MIN().
            rows = self.conn.execute("""SELECT session_key, prompt, MIN(COALESCE(started_at, '')) FROM turns
                WHERE prompt IS NOT NULL AND TRIM(prompt) != '' GROUP BY session_key""").fetchall()
        return {row[0]: row[1] for row in rows}

    def earliest_step_ts(self) -> str | None:
        """Return the earliest step timestamp joined with sessions, or None."""
        with self.lock:
            row = self.conn.execute("""
                SELECT steps.ts FROM steps
                JOIN sessions ON sessions.session_key = steps.session_key
                ORDER BY steps.ts LIMIT 1
            """).fetchone()
            return row[0] if row else None

    def iter_usage_steps(
        self,
        start_utc: str | None = None,
        end_utc: str | None = None,
        *,
        batch_size: int = 2048,
    ) -> Iterator[tuple]:
        """Stream minimal usage step columns joined with provider as raw tuples, ordered by ts."""
        sql = (
            "SELECT steps.ts, sessions.provider, steps.session_key, steps.event_id, "
            "steps.model, steps.input_tokens, steps.cache_read_tokens, "
            "steps.cache_creation_tokens, steps.output_tokens, steps.thinking_tokens, "
            "steps.speed, steps.cache_write_1h "
            "FROM steps JOIN sessions ON sessions.session_key=steps.session_key"
        )
        params: tuple[str, ...] = ()
        if start_utc is not None and end_utc is not None:
            sql += " WHERE steps.ts >= ? AND steps.ts < ?"
            params = (start_utc, end_utc)
        elif start_utc is not None:
            sql += " WHERE steps.ts >= ?"
            params = (start_utc,)
        elif end_utc is not None:
            sql += " WHERE steps.ts < ?"
            params = (end_utc,)
        sql += " ORDER BY steps.ts"
        with self.lock:
            cur = self.conn.cursor()
            cur.row_factory = None
            try:
                cur.execute(sql, params)
                while True:
                    batch = cur.fetchmany(batch_size)
                    if not batch:
                        break
                    yield from batch
            finally:
                cur.close()

    def iter_reasoning_steps(
        self,
        start_utc: str | None = None,
        end_utc: str | None = None,
        *,
        provider: str | None = None,
        batch_size: int = 2048,
    ) -> Iterator[tuple]:
        """Stream minimal reasoning step columns joined with provider as raw tuples."""
        sql = (
            "SELECT steps.ts, sessions.provider, steps.session_key, steps.model, "
            "steps.input_tokens, steps.cache_read_tokens, steps.cache_creation_tokens, "
            "steps.output_tokens, steps.thinking_tokens, steps.turn_id, "
            "steps.reasoning_level, steps.user_turn_id, steps.speed, steps.cache_write_1h "
            "FROM steps JOIN sessions ON sessions.session_key=steps.session_key"
        )
        clauses: list[str] = []
        params: list[str] = []
        if start_utc is not None:
            clauses.append("steps.ts >= ?")
            params.append(start_utc)
        if end_utc is not None:
            clauses.append("steps.ts < ?")
            params.append(end_utc)
        if provider is not None:
            clauses.append("sessions.provider = ?")
            params.append(provider)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY steps.ts"
        with self.lock:
            cur = self.conn.cursor()
            cur.row_factory = None
            try:
                cur.execute(sql, params)
                while True:
                    batch = cur.fetchmany(batch_size)
                    if not batch:
                        break
                    yield from batch
            finally:
                cur.close()

    def steps_between(self, start_utc: str, end_utc: str) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute("""SELECT steps.*, sessions.provider FROM steps
                JOIN sessions ON sessions.session_key=steps.session_key
                WHERE steps.ts >= ? AND steps.ts < ? ORDER BY steps.ts""", (start_utc, end_utc)).fetchall()

    def all_steps(self) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute("""SELECT steps.*, sessions.provider FROM steps
                JOIN sessions ON sessions.session_key=steps.session_key ORDER BY steps.ts""").fetchall()

    def sessions(self) -> list[SessionRecord]:
        allowed = {f.name for f in fields(SessionRecord)}
        with self.lock:
            return [
                SessionRecord(**{k: v for k, v in dict(row).items() if k in allowed})
                for row in self.conn.execute("SELECT * FROM sessions")
            ]

    def bindings(self) -> dict[str, str]:
        with self.lock:
            return {row[0]: row[1] for row in self.conn.execute("SELECT session_key, thread_id FROM t3_bindings")}

    def t3_threads(self) -> dict[str, sqlite3.Row]:
        with self.lock:
            return {row["thread_id"]: row for row in self.conn.execute("SELECT * FROM t3_threads")}

    def live_bindings_and_threads(self) -> tuple[dict[str, str], dict[str, dict[str, str | None]]]:
        """Return (bindings, minimal t3_threads lineage rows) in a single query."""
        bindings: dict[str, str] = {}
        threads: dict[str, dict[str, str | None]] = {}
        with self.lock:
            rows = self.conn.execute("""
                SELECT 0 AS kind, session_key AS k1, thread_id AS k2, NULL AS k3, NULL AS k4
                FROM t3_bindings
                UNION ALL
                SELECT 1 AS kind, thread_id AS k1, parent_thread_id AS k2, root_thread_id AS k3, created_at AS k4
                FROM t3_threads
            """).fetchall()
        for row in rows:
            if row["kind"] == 0:
                bindings[row["k1"]] = row["k2"]
            else:
                threads[row["k1"]] = {
                    "thread_id": row["k1"],
                    "parent_thread_id": row["k2"],
                    "root_thread_id": row["k3"],
                    "created_at": row["k4"],
                }
        return bindings, threads


def attribute_session(session_key: str, sessions: dict[str, SessionRecord], bindings: dict[str, str], threads: dict) -> tuple[str, bool]:
    """Attribute a native session to its app root, or its native session root."""
    path: list[str] = []
    current = session_key
    while current in sessions and current not in path:
        path.append(current)
        if current in bindings:
            thread_id = bindings[current]
            thread_path: list[str] = []
            while thread_id in threads and thread_id not in thread_path:
                thread_path.append(thread_id)
                thread = threads[thread_id]
                parent = thread["root_thread_id"] or thread["parent_thread_id"]
                if not parent or parent == thread_id:
                    break
                thread_id = parent
            else:
                if thread_id in thread_path:
                    thread_id = min(thread_path[thread_path.index(thread_id):])
            return thread_id, current != session_key or thread_id != bindings[current]
        parent = sessions[current].parent_session_key
        if not parent or parent not in sessions:
            break
        current = parent
    else:
        if current in path:
            current = min(path[path.index(current):])
    return f"session:{current}", current != session_key


def session_rows(store: TelemetryStore, limit: int = 50) -> list[dict]:
    """Group native sessions by their root app thread or native session."""
    from .providers import family_label, provider_key
    from .usage import PROVIDER_ORDER

    sessions = store.sessions_by_key()
    bindings, threads = store.bindings(), store.t3_threads()
    groups: dict[str, list[str]] = defaultdict(list)
    for key in sessions:
        row_id, _ = attribute_session(key, sessions, bindings, threads)
        groups[row_id].append(key)

    token_names = ("input_tokens", "cache_read_tokens", "cache_creation_tokens", "output_tokens", "thinking_tokens")
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {name: 0 for name in token_names})
    step_models: dict[str, str] = {}
    if hasattr(store, "iter_usage_steps"):
        for _ts, _prov, key, _eid, model, inp, cr, cw, out, th, _spd, _cw1h in store.iter_usage_steps():
            bucket = totals[key]
            bucket["input_tokens"] += inp
            bucket["cache_read_tokens"] += cr
            bucket["cache_creation_tokens"] += cw
            bucket["output_tokens"] += out
            bucket["thinking_tokens"] += th
            if model:
                step_models.setdefault(key, model)
    else:
        for step in store.all_steps():
            key = step["session_key"]
            for name in token_names:
                totals[key][name] += step[name]
            if step["model"]:
                step_models.setdefault(key, step["model"])

    rows = []
    for row_id, keys in groups.items():
        is_thread = not row_id.startswith("session:")
        if is_thread:
            root_keys = [k for k in keys if bindings.get(k) == row_id]
            root_key = (root_keys or [k for k in keys if k in bindings] or keys)[0]
            thread = threads.get(row_id)
            title = (thread["title"] if thread else None) or row_id
            origin, thread_id = "T3", row_id
            child_threads = {bindings[k] for k in keys if k in bindings and bindings[k] != row_id}
            native_children = {k for k in keys if k not in bindings and sessions[k].parent_session_key}
            subagents = len(child_threads) + len(native_children)
        else:
            root_key = row_id[len("session:"):]
            root = sessions[root_key]
            title = root.title or (f"{Path(root.cwd).name} · {root.provider}" if root.cwd else root_key)
            origin = {"t3": "T3", "cli": "CLI", "sdk": "SDK"}.get(root.origin_hint, "unknown")
            thread_id = None
            subagents = len(keys) - 1
        root = sessions[root_key]
        labels = {family_label(provider_key(sessions[k].provider)) for k in keys}
        counts = {name: sum(totals[k][name] for k in keys) for name in token_names}
        last_active = max((sessions[k].last_ts for k in keys if sessions[k].last_ts), default=None)
        rows.append({
            "session_key": root_key, "thread_id": thread_id, "origin": origin,
            "provider": ", ".join(label for label in PROVIDER_ORDER if label in labels),
            "title": title, "model": root.model or step_models.get(root_key),
            "host": root.host,
            "last_active": last_active, "last_ts": last_active, "subagents": subagents,
            "tokens": sum(counts[name] for name in token_names[:4]), **counts,
        })
    rows.sort(key=lambda row: (row["last_active"] is not None, row["last_active"] or "", row["session_key"]), reverse=True)
    return rows[:limit] if limit is not None and limit > 0 else rows
