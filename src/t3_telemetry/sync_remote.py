"""Delta export, atomic ingest, and SSH push transport for multi-host telemetry sync."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import sqlite3
import subprocess
import zlib

from t3_telemetry.quota_log import QuotaReading
from t3_telemetry.store import (
    ItemRecord,
    SessionRecord,
    StepRecord,
    TelemetryStore,
    TurnRecord,
    utc_iso,
)

BUNDLE_VERSION = 1
OVERLAP_SECONDS = 120
PUSH_CURSOR_PREFIX = "push_cursor:"
PUSH_PENDING_PREFIX = "push_pending:"
PENDING_PUSH_TTL = timedelta(hours=1)
LAST_INGEST_PREFIX = "last_ingest_at:"
_SQL_CHUNK = 500

_BUNDLE_LIST_KEYS = (
    "sessions",
    "steps",
    "turns",
    "turn_items",
    "t3_threads",
    "t3_bindings",
    "quota_readings",
)


@dataclass(slots=True)
class IngestStats:
    source_host: str
    sessions: int = 0
    steps: int = 0
    turns: int = 0
    items: int = 0
    threads: int = 0
    bindings: int = 0
    quota_readings: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "source_host": self.source_host,
            "sessions": self.sessions,
            "steps": self.steps,
            "turns": self.turns,
            "items": self.items,
            "threads": self.threads,
            "bindings": self.bindings,
            "quota_readings": self.quota_readings,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "IngestStats":
        if not isinstance(data, dict):
            raise ValueError("IngestStats must be an object")
        source_host = data.get("source_host")
        if not isinstance(source_host, str) or not source_host.strip():
            raise ValueError("IngestStats requires a non-empty source_host")
        return cls(
            source_host=source_host,
            sessions=int(data.get("sessions", 0)),
            steps=int(data.get("steps", 0)),
            turns=int(data.get("turns", 0)),
            items=int(data.get("items", 0)),
            threads=int(data.get("threads", 0)),
            bindings=int(data.get("bindings", 0)),
            quota_readings=int(data.get("quota_readings", 0)),
        )


@dataclass(slots=True)
class PushResult:
    target: str
    source_host: str
    skipped: bool
    stats: IngestStats | None = None


def encode_bundle(payload: dict[str, object], *, compress: bool = True) -> bytes:
    """Serialize a telemetry bundle to UTF-8 JSON (gzip-compressed by default)."""
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw) if compress else raw


def _validate_bundle_header(data: object) -> dict[str, object]:
    if not isinstance(data, dict):
        raise ValueError("Telemetry bundle must be a JSON object")
    if data.get("version") != BUNDLE_VERSION:
        raise ValueError(f"Unsupported bundle version: {data.get('version')!r}")
    source_host = data.get("source_host")
    if not isinstance(source_host, str) or not source_host.strip():
        raise ValueError("Telemetry bundle missing non-empty 'source_host'")
    return data


def decode_bundle(raw: bytes) -> dict[str, object]:
    """Decode a plain or gzip-compressed telemetry bundle and validate its header."""
    if not raw:
        raise ValueError("Empty telemetry bundle")
    data_bytes = raw
    if raw[:2] == b"\x1f\x8b":
        try:
            data_bytes = gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError(f"Invalid gzip telemetry bundle: {exc}") from exc
    try:
        parsed = json.loads(data_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON telemetry bundle: {exc}") from exc
    return _validate_bundle_header(parsed)


def bundle_is_empty(payload: dict[str, object]) -> bool:
    """Return True when all seven record lists in the bundle are empty."""
    return all(not payload.get(key) for key in _BUNDLE_LIST_KEYS)


def _chunked(values: Iterable[str], size: int = _SQL_CHUNK) -> list[list[str]]:
    items = list(values)
    return [items[i : i + size] for i in range(0, len(items), size)]


def _select_by_keys(
    conn: sqlite3.Connection,
    sql_prefix: str,
    keys: Iterable[str],
    sql_suffix: str = "",
) -> list[sqlite3.Row]:
    rows: list[sqlite3.Row] = []
    for chunk in _chunked(keys):
        placeholders = ",".join("?" for _ in chunk)
        rows.extend(conn.execute(f"{sql_prefix} ({placeholders}) {sql_suffix}", chunk).fetchall())
    return rows


def _parse_cursor(raw: str | None) -> dict[str, object] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("last_exported_at"), str):
        return None
    return data


def _serialize_session(row: sqlite3.Row, source_host: str) -> dict[str, object]:
    data = dict(row)
    if not data.get("host"):
        data["host"] = source_host
    return data


def _serialize_step(row: sqlite3.Row) -> dict[str, object]:
    data = dict(row)
    raw_tools = data.get("tool_names")
    if isinstance(raw_tools, str):
        try:
            data["tool_names"] = json.loads(raw_tools)
        except json.JSONDecodeError:
            data["tool_names"] = []
    return data


def _serialize_turn(row: sqlite3.Row) -> dict[str, object]:
    data = dict(row)
    data["prompt_truncated"] = bool(data.get("prompt_truncated"))
    data["reply_truncated"] = bool(data.get("reply_truncated"))
    return data


def _serialize_item(row: sqlite3.Row) -> dict[str, object]:
    data = dict(row)
    data["truncated"] = bool(data.get("truncated"))
    fields_raw = data.pop("fields_json", "{}")
    trunc_raw = data.pop("truncated_fields_json", "[]")
    try:
        data["fields"] = json.loads(fields_raw) if isinstance(fields_raw, str) else dict(fields_raw)
    except json.JSONDecodeError:
        data["fields"] = {}
    try:
        data["truncated_fields"] = json.loads(trunc_raw) if isinstance(trunc_raw, str) else list(trunc_raw)
    except json.JSONDecodeError:
        data["truncated_fields"] = []
    return data


def _serialize_thread(row: sqlite3.Row, source_host: str) -> dict[str, object]:
    data = dict(row)
    if not data.get("host"):
        data["host"] = source_host
    return data


def _export_records(
    conn: sqlite3.Connection,
    source_host: str,
    prior_cursor: dict[str, object] | None,
) -> dict[str, list[dict[str, object]]]:
    if prior_cursor is None:
        session_rows = conn.execute(
            "SELECT * FROM sessions WHERE host IS NULL OR host = ?",
            (source_host,),
        ).fetchall()
        active_session_keys = {row["session_key"] for row in session_rows}
        step_rows = _select_by_keys(conn, "SELECT * FROM steps WHERE session_key IN", active_session_keys)
        turn_rows = _select_by_keys(conn, "SELECT * FROM turns WHERE session_key IN", active_session_keys)
        item_rows = _select_by_keys(conn, "SELECT * FROM turn_items WHERE session_key IN", active_session_keys)
        thread_rows = conn.execute(
            "SELECT * FROM t3_threads WHERE host IS NULL OR host = ?",
            (source_host,),
        ).fetchall()
        thread_ids = {row["thread_id"] for row in thread_rows}
        binding_map: dict[str, sqlite3.Row] = {}
        for row in _select_by_keys(conn, "SELECT * FROM t3_bindings WHERE session_key IN", active_session_keys):
            binding_map[row["session_key"]] = row
        for row in _select_by_keys(conn, "SELECT * FROM t3_bindings WHERE thread_id IN", thread_ids):
            binding_map[row["session_key"]] = row
        binding_rows = list(binding_map.values())
        quota_rows = conn.execute("SELECT * FROM quota_readings ORDER BY rowid").fetchall()
    else:
        last_exported_dt = datetime.fromisoformat(str(prior_cursor["last_exported_at"]).replace("Z", "+00:00"))
        if last_exported_dt.tzinfo is None:
            last_exported_dt = last_exported_dt.replace(tzinfo=timezone.utc)
        cutoff = utc_iso(last_exported_dt - timedelta(seconds=OVERLAP_SECONDS))
        last_step_rowid = int(prior_cursor.get("last_step_rowid", 0))
        last_quota_rowid = int(prior_cursor.get("last_quota_rowid", 0))
        raw_change_seq = prior_cursor.get("last_change_seq")
        last_change_seq = int(raw_change_seq) if raw_change_seq is not None else None

        local_session_keys = {
            row[0]
            for row in conn.execute(
                "SELECT session_key FROM sessions WHERE host IS NULL OR host = ?",
                (source_host,),
            ).fetchall()
        }

        changed_session_keys: set[str] = set()
        changed_step_pairs: list[tuple[str, str]] = []
        changed_turn_session_keys: set[str] = set()
        changed_item_session_keys: set[str] = set()
        changed_thread_ids: set[str] = set()
        changed_binding_keys: set[str] = set()
        if last_change_seq is not None:
            for row in conn.execute(
                "SELECT table_name, record_key, sub_key FROM sync_changes WHERE seq > ?",
                (last_change_seq,),
            ).fetchall():
                table = row["table_name"]
                rec_key = row["record_key"]
                sub_key = row["sub_key"]
                if table == "sessions":
                    if rec_key in local_session_keys:
                        changed_session_keys.add(rec_key)
                elif table == "steps":
                    if rec_key in local_session_keys:
                        changed_step_pairs.append((rec_key, sub_key))
                elif table == "turns":
                    if rec_key in local_session_keys:
                        changed_turn_session_keys.add(rec_key)
                elif table == "turn_items":
                    if rec_key in local_session_keys:
                        changed_item_session_keys.add(rec_key)
                elif table == "t3_threads":
                    changed_thread_ids.add(rec_key)
                elif table == "t3_bindings":
                    changed_binding_keys.add(rec_key)

        step_map: dict[tuple[str, str], sqlite3.Row] = {
            (row["session_key"], row["event_id"]): row
            for row in conn.execute(
                """
                SELECT st.* FROM steps st
                JOIN sessions s ON s.session_key = st.session_key
                WHERE (s.host IS NULL OR s.host = ?)
                  AND (st.rowid > ? OR st.ts >= ?)
                """,
                (source_host, last_step_rowid, cutoff),
            ).fetchall()
        }
        if changed_step_pairs:
            missing_step_pairs = [pair for pair in changed_step_pairs if pair not in step_map]
            for start in range(0, len(missing_step_pairs), 200):
                chunk = missing_step_pairs[start : start + 200]
                where = " OR ".join("(session_key = ? AND event_id = ?)" for _ in chunk)
                params = [val for pair in chunk for val in pair]
                for row in conn.execute(f"SELECT * FROM steps WHERE {where}", params).fetchall():
                    step_map[(row["session_key"], row["event_id"])] = row
        step_rows = list(step_map.values())

        recent_session_keys = {
            row[0]
            for row in conn.execute(
                "SELECT session_key FROM sessions WHERE (host IS NULL OR host = ?) AND last_ts >= ?",
                (source_host, cutoff),
            ).fetchall()
        }
        step_session_keys = {row["session_key"] for row in step_rows}

        updated_thread_map: dict[str, sqlite3.Row] = {
            row["thread_id"]: row
            for row in conn.execute(
                """
                SELECT * FROM t3_threads
                WHERE (host IS NULL OR host = ?)
                  AND (updated_at >= ? OR created_at >= ?)
                """,
                (source_host, cutoff, cutoff),
            ).fetchall()
        }
        missing_changed_threads = changed_thread_ids - set(updated_thread_map)
        if missing_changed_threads:
            for row in _select_by_keys(
                conn,
                "SELECT * FROM t3_threads WHERE thread_id IN",
                missing_changed_threads,
            ):
                if row["host"] is None or row["host"] == source_host:
                    updated_thread_map[row["thread_id"]] = row
        updated_thread_rows = list(updated_thread_map.values())
        updated_thread_ids = set(updated_thread_map)

        updated_binding_map: dict[str, sqlite3.Row] = {
            row["session_key"]: row
            for row in _select_by_keys(
                conn,
                "SELECT * FROM t3_bindings WHERE thread_id IN",
                updated_thread_ids,
            )
        }
        if changed_binding_keys:
            for row in _select_by_keys(
                conn,
                "SELECT * FROM t3_bindings WHERE session_key IN",
                changed_binding_keys,
            ):
                updated_binding_map[row["session_key"]] = row
        updated_thread_bindings = list(updated_binding_map.values())
        bound_local_session_keys = {
            row["session_key"]
            for row in updated_thread_bindings
            if row["session_key"] in local_session_keys
        }

        active_session_keys = (
            recent_session_keys
            | step_session_keys
            | bound_local_session_keys
            | changed_session_keys
            | changed_turn_session_keys
            | changed_item_session_keys
        )

        session_rows = _select_by_keys(
            conn,
            "SELECT * FROM sessions WHERE session_key IN",
            active_session_keys,
        )
        turn_rows = _select_by_keys(
            conn,
            "SELECT * FROM turns WHERE session_key IN",
            active_session_keys,
        )
        item_rows = _select_by_keys(
            conn,
            "SELECT * FROM turn_items WHERE session_key IN",
            active_session_keys,
        )
        binding_rows = _select_by_keys(
            conn,
            "SELECT * FROM t3_bindings WHERE session_key IN",
            active_session_keys,
        )
        binding_map = {row["session_key"]: row for row in updated_thread_bindings}
        binding_map.update((row["session_key"], row) for row in binding_rows)
        binding_rows = list(binding_map.values())
        bound_thread_ids = {row["thread_id"] for row in binding_rows}

        thread_map: dict[str, sqlite3.Row] = {row["thread_id"]: row for row in updated_thread_rows}
        missing_bound = bound_thread_ids - set(thread_map)
        if missing_bound:
            for row in _select_by_keys(
                conn,
                "SELECT * FROM t3_threads WHERE thread_id IN",
                missing_bound,
            ):
                if row["host"] is None or row["host"] == source_host:
                    thread_map[row["thread_id"]] = row

        # Walk ancestor parent_thread_id / root_thread_id chains for local threads.
        frontier = set(thread_map)
        while frontier:
            ancestors: set[str] = set()
            for tid in frontier:
                row = thread_map[tid]
                for col in ("parent_thread_id", "root_thread_id"):
                    anc = row[col]
                    if anc and anc not in thread_map:
                        ancestors.add(anc)
            if not ancestors:
                break
            next_frontier: set[str] = set()
            for row in _select_by_keys(
                conn,
                "SELECT * FROM t3_threads WHERE thread_id IN",
                ancestors,
            ):
                if row["host"] is None or row["host"] == source_host:
                    thread_map[row["thread_id"]] = row
                    next_frontier.add(row["thread_id"])
            frontier = next_frontier

        thread_rows = list(thread_map.values())
        quota_rows = conn.execute(
            "SELECT * FROM quota_readings WHERE rowid > ? ORDER BY rowid",
            (last_quota_rowid,),
        ).fetchall()

    # Keep bindings with unresolved endpoints, such as synthetic native children.
    # Exclude bindings that explicitly connect to another host's records.
    foreign_session_keys = {
        row["session_key"] for row in _select_by_keys(
            conn, "SELECT session_key, host FROM sessions WHERE session_key IN",
            {row["session_key"] for row in binding_rows},
        ) if row["host"] is not None and row["host"] != source_host
    }
    foreign_thread_ids = {
        row["thread_id"] for row in _select_by_keys(
            conn, "SELECT thread_id, host FROM t3_threads WHERE thread_id IN",
            {row["thread_id"] for row in binding_rows},
        ) if row["host"] is not None and row["host"] != source_host
    }
    binding_rows = [
        row for row in binding_rows
        if row["session_key"] not in foreign_session_keys and row["thread_id"] not in foreign_thread_ids
    ]
    return {
        "sessions": [_serialize_session(row, source_host) for row in session_rows],
        "steps": [_serialize_step(row) for row in step_rows],
        "turns": [_serialize_turn(row) for row in turn_rows],
        "turn_items": [_serialize_item(row) for row in item_rows],
        "t3_threads": [_serialize_thread(row, source_host) for row in thread_rows],
        "t3_bindings": [dict(row) for row in binding_rows],
        "quota_readings": [{**dict(row), "host": row["host"] or source_host} for row in quota_rows],
    }


def _records_digest(records: dict[str, list[dict[str, object]]]) -> str:
    # SQL row order is immaterial, including across different Python processes.
    digest = hashlib.sha256()
    for key in _BUNDLE_LIST_KEYS:
        digest.update(key.encode("ascii"))
        for row in sorted(json.dumps(row, sort_keys=True) for row in records[key]):
            digest.update(row.encode("ascii"))
    return digest.hexdigest()


def export_bundle(
    store: TelemetryStore,
    source_host: str,
    *,
    target: str | None = None,
    full: bool = False,
    now: datetime | None = None,
    reserve_floor: bool = False,
) -> tuple[dict[str, object], dict[str, object]]:
    """Export local telemetry records (full or incremental delta) and the next cursor."""
    if not source_host or not source_host.strip():
        raise ValueError("source_host must be a non-empty string")
    source_host = source_host.strip()
    exported_at = utc_iso(now or datetime.now(timezone.utc))

    with store.lock, store.conn:
        conn = store.conn
        conn.execute("BEGIN IMMEDIATE" if (reserve_floor and target) else "BEGIN")
        prior_cursor = None
        if target and not full:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (f"{PUSH_CURSOR_PREFIX}{target}",)).fetchone()
            prior_cursor = _parse_cursor(row[0] if row else None)
        records = _export_records(conn, source_host, prior_cursor)
        next_cursor: dict[str, object] = {
            "last_exported_at": exported_at,
            "last_step_rowid": conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM steps").fetchone()[0],
            "last_quota_rowid": conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM quota_readings").fetchone()[0],
            "last_change_seq": conn.execute("SELECT COALESCE(MAX(seq), 0) FROM sync_changes").fetchone()[0],
        }
        if reserve_floor and target:
            pending = {
                "last_change_seq": next_cursor["last_change_seq"],
                "started_at": utc_iso(datetime.now(timezone.utc)),
            }
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (f"{PUSH_PENDING_PREFIX}{target}", json.dumps(pending)),
            )
        if target and any(records.values()):
            if prior_cursor and prior_cursor.get("overlap_digest") == _records_digest(records):
                records = {key: [] for key in _BUNDLE_LIST_KEYS}
            elif prior_cursor is None or exported_at >= prior_cursor["last_exported_at"]:
                # The next overlap is a subset of the current bundle. Save its
                # fingerprint after acknowledgement so unchanged rows skip SSH.
                next_cursor["overlap_digest"] = _records_digest(_export_records(conn, source_host, next_cursor))

    payload: dict[str, object] = {
        "version": BUNDLE_VERSION,
        "source_host": source_host,
        "exported_at": exported_at,
        **records,
    }
    return payload, next_cursor


def _parse_iso_dt(value: object) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        raise ValueError(f"Expected ISO timestamp string, got {value!r}")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def ingest_bundle(
    store: TelemetryStore,
    payload: dict[str, object],
    *,
    now: datetime | None = None,
) -> IngestStats:
    """Atomically merge a decoded telemetry bundle into ``store``."""
    _validate_bundle_header(payload)
    source_host = str(payload["source_host"]).strip()

    entries = {}
    for key in _BUNDLE_LIST_KEYS:
        rows = payload.get(key, [])
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"Bundle field {key!r} must be a list of objects")
        entries[key] = rows

    raw_sessions = entries["sessions"]
    raw_steps = entries["steps"]
    raw_turns = entries["turns"]
    raw_items = entries["turn_items"]
    raw_threads = entries["t3_threads"]
    raw_bindings = entries["t3_bindings"]
    raw_quota = entries["quota_readings"]

    sessions = [
        SessionRecord(
            session_key=entry["session_key"],
            provider=entry["provider"],
            native_id=entry["native_id"],
            parent_session_key=entry.get("parent_session_key"),
            title=entry.get("title"),
            cwd=entry.get("cwd"),
            model=entry.get("model"),
            origin_hint=entry.get("origin_hint") or "unknown",
            first_ts=entry.get("first_ts"),
            last_ts=entry.get("last_ts"),
            reasoning_level=entry.get("reasoning_level"),
            speed=entry.get("speed"),
            host=entry.get("host") or source_host,
        )
        for entry in raw_sessions
    ]

    steps = []
    for entry in raw_steps:
        raw_tools = entry.get("tool_names")
        if isinstance(raw_tools, str):
            tool_names = json.loads(raw_tools)
        elif isinstance(raw_tools, list):
            tool_names = list(raw_tools)
        else:
            tool_names = []
        steps.append(
            StepRecord(
                session_key=entry["session_key"],
                event_id=entry["event_id"],
                ts=entry["ts"],
                model=entry.get("model"),
                input_tokens=int(entry.get("input_tokens", 0)),
                cache_read_tokens=int(entry.get("cache_read_tokens", 0)),
                cache_creation_tokens=int(entry.get("cache_creation_tokens", 0)),
                output_tokens=int(entry.get("output_tokens", 0)),
                thinking_tokens=int(entry.get("thinking_tokens", 0)),
                tool_names=tool_names,
                turn_id=entry.get("turn_id"),
                reasoning_level=entry.get("reasoning_level"),
                user_turn_id=entry.get("user_turn_id"),
                speed=entry.get("speed"),
                cache_write_1h=int(entry.get("cache_write_1h", 0)),
            )
        )

    turns = [
        TurnRecord(
            session_key=entry["session_key"],
            turn_id=entry["turn_id"],
            kind=entry.get("kind") or "provider_turn",
            started_at=entry.get("started_at"),
            completed_at=entry.get("completed_at"),
            prompt=entry.get("prompt"),
            prompt_truncated=bool(entry.get("prompt_truncated", False)),
            reply=entry.get("reply"),
            reply_truncated=bool(entry.get("reply_truncated", False)),
            context_limit=entry.get("context_limit"),
            status=entry.get("status"),
        )
        for entry in raw_turns
    ]

    items = []
    for entry in raw_items:
        fields_val = entry.get("fields")
        if fields_val is None and "fields_json" in entry:
            fields_val = json.loads(entry["fields_json"])
        trunc_val = entry.get("truncated_fields")
        if trunc_val is None and "truncated_fields_json" in entry:
            trunc_val = json.loads(entry["truncated_fields_json"])
        items.append(
            ItemRecord(
                session_key=entry["session_key"],
                item_id=entry["item_id"],
                turn_id=entry["turn_id"],
                seq=int(entry["seq"]),
                kind=entry["kind"],
                text=entry.get("text") or "",
                truncated=bool(entry.get("truncated", False)),
                status=entry.get("status") or "completed",
                started_at=entry.get("started_at"),
                completed_at=entry.get("completed_at"),
                tool_name=entry.get("tool_name"),
                fields=dict(fields_val or {}),
                truncated_fields=list(trunc_val or []),
            )
        )

    threads = [
        {**entry, "host": entry.get("host") or source_host}
        for entry in raw_threads
    ]
    bindings = [dict(entry) for entry in raw_bindings]

    quota_readings = [
        QuotaReading(
            instance_id=entry["instance_id"],
            pool=entry["pool"],
            win=entry["win"],
            used=float(entry["used"]),
            resets_at=_parse_iso_dt(entry["resets_at"]),
            observed_at=_parse_iso_dt(entry["observed_at"]),
            source=entry["source"],
            bucket_id=entry.get("bucket_id"),
            host=entry.get("host") or source_host,
        )
        for entry in raw_quota
    ]

    ingested_at = utc_iso(now or datetime.now(timezone.utc))
    with store.lock, store.conn:
        store.conn.execute("BEGIN IMMEDIATE")
        if sessions:
            store._upsert_sessions(sessions)
        if steps:
            store._upsert_steps(steps)
        if turns:
            store._upsert_turns(turns)
        if items:
            store._upsert_items(items)
        if threads or bindings:
            store._upsert_t3_graph(threads, bindings)
        quota_inserted = (
            store._insert_quota_readings(quota_readings, min_gap_seconds=0)
            if quota_readings
            else 0
        )
        store.conn.execute(
            "INSERT OR REPLACE INTO meta VALUES (?, ?)",
            (f"{LAST_INGEST_PREFIX}{source_host}", ingested_at),
        )

    return IngestStats(
        source_host=source_host,
        sessions=len(sessions),
        steps=len(steps),
        turns=len(turns),
        items=len(items),
        threads=len(threads),
        bindings=len(bindings),
        quota_readings=quota_inserted,
    )


def push_to_remote(
    store: TelemetryStore,
    target: str,
    *,
    source_host: str,
    remote_cmd: str = "t3-top --ingest",
    full: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    now: datetime | None = None,
) -> PushResult:
    """Export local telemetry deltas and pipe them over non-interactive SSH to ``target``."""
    import fcntl

    # Serialize export, delivery, and acknowledgment across shipper processes.
    # A SQLite transaction here would block collectors during network I/O.
    lock_path = store.path.with_name(f"{store.path.name}.push-lock")
    with lock_path.open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _push_locked(store, target, source_host, remote_cmd, full, runner, now)


def _push_locked(
    store: TelemetryStore,
    target: str,
    source_host: str,
    remote_cmd: str,
    full: bool,
    runner: Callable[..., subprocess.CompletedProcess] | None,
    now: datetime | None,
) -> PushResult:
    payload, next_cursor = export_bundle(
        store,
        source_host,
        target=target,
        full=full,
        now=now,
        reserve_floor=True,
    )
    pending_key = f"{PUSH_PENDING_PREFIX}{target}"
    pending_cleared = False
    try:
        if bundle_is_empty(payload):
            return PushResult(target=target, source_host=source_host, skipped=True, stats=None)

        encoded = encode_bundle(payload, compress=True)
        run = runner or subprocess.run
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", target, remote_cmd]
        proc = run(cmd, input=encoded, capture_output=True, check=False)

        if proc.returncode != 0:
            stderr = proc.stderr
            if isinstance(stderr, bytes):
                stderr_text = stderr.decode("utf-8", errors="replace").strip()
            else:
                stderr_text = str(stderr or "").strip()
            raise RuntimeError(
                f"SSH push to {target} failed (exit {proc.returncode})"
                + (f": {stderr_text}" if stderr_text else "")
            )

        stdout = proc.stdout
        stdout_text = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else str(stdout or "")
        try:
            stats = IngestStats.from_dict(json.loads(stdout_text))
            if stats.source_host != source_host.strip():
                raise ValueError("Ingest response identifies a different source host")
        except (ValueError, TypeError, OverflowError) as exc:
            raise RuntimeError(f"Invalid ingest response from {target}: {stdout_text!r}") from exc

        with store.lock, store.conn:
            store.conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (f"{PUSH_CURSOR_PREFIX}{target}", json.dumps(next_cursor)),
            )
            store.conn.execute("DELETE FROM meta WHERE key=?", (pending_key,))
        pending_cleared = True
        prune_sync_changes(store)
        return PushResult(target=target, source_host=source_host, skipped=False, stats=stats)
    finally:
        if not pending_cleared:
            with store.lock, store.conn:
                store.conn.execute("DELETE FROM meta WHERE key=?", (pending_key,))


def _parse_pending_floor(raw: str | None, cutoff: datetime) -> tuple[int | None, bool]:
    """Return ``(seq, expired)`` for a ``push_pending:*`` meta value."""
    if not raw:
        return None, True
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None, True
    if not isinstance(data, dict):
        return None, True
    seq = data.get("last_change_seq")
    started = data.get("started_at")
    if not isinstance(seq, int) or isinstance(seq, bool) or not isinstance(started, str):
        return None, True
    try:
        started_dt = _parse_iso_dt(started)
    except ValueError:
        return None, True
    if started_dt < cutoff:
        return None, True
    return seq, False


def prune_sync_changes(store: TelemetryStore, *, now: datetime | None = None) -> int:
    """Drop change-log rows every push target has acknowledged; return how many went.

    Only incremental exports read ``sync_changes``, from their cursor's
    ``last_change_seq`` on. A host with no cursors (a hub) needs none of it, and a new
    target's first push is a full export (protected while in flight by a
    ``push_pending:*`` floor). AUTOINCREMENT keeps later sequence numbers above the
    deleted ones.
    """
    cutoff = (now or datetime.now(timezone.utc)) - PENDING_PUSH_TTL
    with store.lock, store.conn:
        floors = []
        for (raw,) in store.conn.execute("SELECT value FROM meta WHERE key LIKE ?", (f"{PUSH_CURSOR_PREFIX}%",)):
            cursor = _parse_cursor(raw)
            seq = cursor.get("last_change_seq") if cursor is not None else None
            if isinstance(seq, int) and not isinstance(seq, bool):
                floors.append(seq)
        expired_pending: list[str] = []
        for key, raw in store.conn.execute("SELECT key, value FROM meta WHERE key LIKE ?", (f"{PUSH_PENDING_PREFIX}%",)):
            seq, expired = _parse_pending_floor(raw, cutoff)
            if expired:
                expired_pending.append(key)
            elif seq is not None:
                floors.append(seq)
        if expired_pending:
            store.conn.executemany("DELETE FROM meta WHERE key=?", [(key,) for key in expired_pending])
        if floors:
            return store.conn.execute("DELETE FROM sync_changes WHERE seq <= ?", (min(floors),)).rowcount
        return store.conn.execute("DELETE FROM sync_changes").rowcount
