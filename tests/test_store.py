from datetime import datetime, timedelta, timezone
import json

from t3_telemetry.store import SessionRecord, StepRecord, TelemetryStore, utc_iso


def test_utc_iso():
    assert utc_iso("2026-11-03T22:08:01.113Z") == "2026-11-03T22:08:01.113000Z"
    assert utc_iso("2026-11-04T00:08:01.113+02:00") == "2026-11-03T22:08:01.113000Z"
    assert utc_iso(datetime(2026, 11, 3, 22, 8, 1)) == "2026-11-03T22:08:01.000000Z"
    assert utc_iso(datetime(2026, 11, 4, 0, 8, 1, tzinfo=timezone(timedelta(hours=2)))) == "2026-11-03T22:08:01.000000Z"


def test_sessions_merge_and_origin(tmp_path):
    store = TelemetryStore(tmp_path / "nested" / "store.db")
    key = "claude:1"
    store.upsert_sessions([SessionRecord(key, "claude", "1", title="old", origin_hint="sdk", first_ts="2026-02", last_ts="2026-03")])
    store.upsert_sessions([SessionRecord(key, "claude", "1", cwd="/work", origin_hint="cli", first_ts="2026-01", last_ts="2026-04")])
    store.upsert_sessions([SessionRecord(key, "claude", "1", title="new", origin_hint="sdk", first_ts="2026-02", last_ts="2026-03")])
    session = store.sessions()[0]
    assert (session.title, session.cwd, session.first_ts, session.last_ts, session.origin_hint) == ("new", "/work", "2026-01", "2026-04", "cli")
    store.upsert_sessions([SessionRecord(key, "claude", "1", origin_hint="t3")])
    store.upsert_sessions([SessionRecord(key, "claude", "1", origin_hint="unknown")])
    assert store.sessions()[0].origin_hint == "t3"
    store.close()


def test_steps_merge_range_and_file(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_sessions([SessionRecord("codex:1", "codex", "1")])
    store.upsert_steps([StepRecord("codex:1", "a", "2026-01-01", model="old", input_tokens=1, tool_names=["read", "write"])])
    store.upsert_steps([StepRecord("codex:1", "a", "2026-01-01", model="new", input_tokens=2, tool_names=["write", "search"]),
                        StepRecord("codex:1", "b", "2026-01-02"), StepRecord("codex:1", "c", "2026-01-03")])
    rows = store.steps_between("2026-01-01", "2026-01-03")
    assert [r["event_id"] for r in rows] == ["a", "b"]
    assert (rows[0]["model"], rows[0]["input_tokens"], rows[0]["provider"]) == ("new", 2, "codex")
    assert json.loads(rows[0]["tool_names"]) == ["read", "write", "search"]
    path = tmp_path / "source"
    assert store.get_file(path) is None
    store.set_file(path, "codex", 10, 20, 5, "codex:1")
    assert store.get_file(path) == (10, 20, 5)
    store.close()


def test_graph_is_upsert_only(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    store.replace_t3_graph([{"thread_id": "t", "title": "first"}], [{"session_key": "claude:1", "thread_id": "t"}])
    store.replace_t3_graph([{"thread_id": "t", "title": "updated"}, {"thread_id": "other"}], [])
    store.replace_t3_graph([], [])
    assert store.bindings() == {"claude:1": "t"}
    assert store.t3_threads()["t"]["title"] == "updated"
    assert "other" in store.t3_threads()
    store.close()


def test_session_rows_seeded_origin_descendants_and_cycles(tmp_path):
    from t3_telemetry.store import session_rows

    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_sessions([
        SessionRecord("claude:root", "claude", "root", origin_hint="sdk", model="claude-3-5", first_ts="2026-11-01T00:00:00Z", last_ts="2026-11-04T12:00:00Z"),
        SessionRecord("claude:child1", "claude", "child1", parent_session_key="claude:root", origin_hint="sdk"),
        SessionRecord("claude:child2", "claude", "child2", parent_session_key="claude:child1", origin_hint="sdk"),
        SessionRecord("codex:standalone", "codex", "standalone", origin_hint="cli", cwd="/projects/my-app", first_ts="2026-11-02T00:00:00Z", last_ts="2026-11-05T12:00:00Z"),
        SessionRecord("antigravity:unbound", "antigravity", "ag1", title="AG Session", origin_hint="unknown", first_ts="2026-11-03T00:00:00Z", last_ts="2026-11-03T12:00:00Z"),
    ])
    store.replace_t3_graph([
        {"thread_id": "t1", "title": "T3 Bound Thread"},
    ], [
        {"session_key": "claude:root", "thread_id": "t1"},
    ])
    store.upsert_steps([
        StepRecord("claude:root", "step1", "2026-11-04T01:00:00Z", input_tokens=100, output_tokens=50),
        StepRecord("claude:child1", "step2", "2026-11-04T02:00:00Z", cache_read_tokens=20, output_tokens=30),
        StepRecord("claude:child2", "step3", "2026-11-04T03:00:00Z", input_tokens=10, cache_creation_tokens=5, thinking_tokens=8),
        StepRecord("codex:standalone", "step4", "2026-11-05T01:00:00Z", input_tokens=200, output_tokens=100),
    ])

    rows = session_rows(store)
    assert len(rows) == 3
    assert [r["session_key"] for r in rows] == ["codex:standalone", "claude:root", "antigravity:unbound"]

    # Check codex:standalone
    codex_row = rows[0]
    assert codex_row["origin"] == "CLI"
    assert codex_row["thread_id"] is None
    assert codex_row["title"] == "my-app · codex"
    assert codex_row["subagents"] == 0
    assert codex_row["tokens"] == 300
    assert codex_row["input_tokens"] == 200
    assert codex_row["output_tokens"] == 100

    # Check claude:root (bound to T3: origin should be "T3" even though origin_hint is "sdk")
    claude_row = rows[1]
    assert claude_row["origin"] == "T3"
    assert claude_row["thread_id"] == "t1"
    assert claude_row["title"] == "T3 Bound Thread"
    assert claude_row["subagents"] == 2
    assert claude_row["tokens"] == 215
    assert claude_row["input_tokens"] == 110
    assert claude_row["cache_read_tokens"] == 20
    assert claude_row["cache_creation_tokens"] == 5
    assert claude_row["output_tokens"] == 80
    assert claude_row["thinking_tokens"] == 8

    # Check antigravity:unbound
    ag_row = rows[2]
    assert ag_row["origin"] == "unknown"
    assert ag_row["title"] == "AG Session"
    assert ag_row["subagents"] == 0
    assert ag_row["tokens"] == 0

    store.close()


def test_session_rows_limit_and_cycle_guard(tmp_path):
    from t3_telemetry.store import session_rows

    store = TelemetryStore(tmp_path / "limit.db")
    records = [
        SessionRecord(f"s:{i:03d}", "claude", f"{i}", last_ts=f"2026-11-01T{i:02d}:00:00Z" if i < 24 else f"2026-11-02T{i-24:02d}:00:00Z")
        for i in range(60)
    ]
    records.append(SessionRecord("c:1", "claude", "c1", parent_session_key="s:000"))
    records.append(SessionRecord("c:2", "claude", "c2", parent_session_key="c:1"))
    store.upsert_sessions(records)
    # Update to create cycle between c:1 and c:2
    store.conn.execute("UPDATE sessions SET parent_session_key='c:2' WHERE session_key='c:1'")

    rows = session_rows(store, limit=50)
    assert len(rows) == 50
    store.close()


def test_v1_store_drops_codex_rows_for_reread(tmp_path):
    path = tmp_path / "store.sqlite"
    store = TelemetryStore(path)
    store.upsert_sessions([SessionRecord("codex:a", "codex", "a"), SessionRecord("claude:b", "claude", "b")])
    store.upsert_steps([StepRecord("codex:a", "r1", "2026-11-03T00:00:00.000000Z"),
                        StepRecord("claude:b", "m1", "2026-11-03T00:00:00.000000Z")])
    store.set_file(tmp_path / "x.jsonl", "codex", 1, 1, 1, "codex:a")
    with store.conn:
        store.conn.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
    store.close()
    store = TelemetryStore(path)
    assert [s.session_key for s in store.sessions()] == ["claude:b"]
    assert store.get_file(tmp_path / "x.jsonl") is None
    assert len(store.steps_between("2026", "2027")) == 1
    store.close()


def test_v2_migration_and_v3_reopen(tmp_path):
    import sqlite3

    path = tmp_path / "v2.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '2');
        CREATE TABLE files (path TEXT PRIMARY KEY, provider TEXT NOT NULL, size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL, offset INTEGER NOT NULL, session_key TEXT);
        INSERT INTO files VALUES ('old', 'claude', 1, 1, 1, NULL);
        CREATE TABLE steps (session_key TEXT NOT NULL, event_id TEXT NOT NULL, ts TEXT NOT NULL, model TEXT,
            input_tokens INTEGER NOT NULL DEFAULT 0, cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            cache_creation_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
            thinking_tokens INTEGER NOT NULL DEFAULT 0, tool_names TEXT NOT NULL DEFAULT '[]',
            PRIMARY KEY (session_key, event_id));
    """)
    conn.close()
    store = TelemetryStore(path)
    assert "turn_id" in {row[1] for row in store.conn.execute("PRAGMA table_info(steps)")}
    assert store.conn.execute("SELECT count(*) FROM files").fetchone()[0] == 0
    assert store.get_meta("schema_version") == "11"
    store.set_file(tmp_path / "new", "claude", 1, 2, 3, None)
    store.close()
    store = TelemetryStore(path)
    assert store.get_file(tmp_path / "new") == (1, 2, 3)
    store.close()


def test_sessions_resilient_to_unknown_columns(tmp_path):
    store = TelemetryStore(tmp_path / "extra.db")
    store.conn.execute("ALTER TABLE sessions ADD COLUMN future_col TEXT")
    store.upsert_sessions([SessionRecord("s1", "antigravity", "n1")])
    sessions = store.sessions()
    assert len(sessions) == 1
    assert sessions[0].session_key == "s1"
    store.close()


def test_v3_migration_through_v7_clears_file_checkpoints(tmp_path):
    path = tmp_path / "v3.sqlite"
    store = TelemetryStore(path)
    store.set_file(tmp_path / "agy.db", "antigravity", 10, 20, 0, "antigravity:1")
    store.set_file(tmp_path / "codex.jsonl", "codex", 10, 20, 0, "codex:1")
    with store.conn:
        store.conn.execute("UPDATE meta SET value='3' WHERE key='schema_version'")
    store.close()

    store = TelemetryStore(path)
    assert store.get_file(tmp_path / "agy.db") is None
    assert store.get_file(tmp_path / "codex.jsonl") is None
    assert store.get_meta("schema_version") == "11"
    store.close()


def test_v4_migration_cleans_claude_and_synthetic(tmp_path):
    from t3_telemetry.store import SessionRecord, StepRecord

    path = tmp_path / "v4.sqlite"
    store = TelemetryStore(path)
    store.set_file(tmp_path / "agy.db", "antigravity", 10, 20, 0, "antigravity:1")
    store.set_file(tmp_path / "c.jsonl", "claude", 10, 20, 0, "claude:1")
    store.upsert_sessions([SessionRecord("claude:s1", "claude", "s1", model="<synthetic>")])
    store.upsert_steps([
        StepRecord("claude:s1", "m1", "2026-01-01T00:00:00Z", model="<synthetic>"),
        StepRecord("claude:s1", "m2", "2026-01-01T00:00:01Z", model="claude-opus-5-5"),
    ])
    with store.conn:
        store.conn.execute("UPDATE meta SET value='4' WHERE key='schema_version'")
    store.close()

    store = TelemetryStore(path)
    assert store.get_file(tmp_path / "agy.db") is None
    assert store.get_file(tmp_path / "c.jsonl") is None
    assert store.sessions()[0].model is None
    remaining_steps = store.steps_for(["claude:s1"])
    assert len(remaining_steps) == 1
    assert remaining_steps[0]["model"] == "claude-opus-5-5"
    assert store.get_meta("schema_version") == "11"
    store.close()


def test_turn_merge_and_last_turn(tmp_path):
    from t3_telemetry.store import TurnRecord

    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_turns([TurnRecord("s", "one", started_at="02", completed_at="03", prompt="first",
                                   prompt_truncated=True, reply="old", context_limit=10)])
    store.upsert_turns([TurnRecord("s", "one", kind="model_step", started_at="01", completed_at="04",
                                   prompt="second", reply="new", reply_truncated=True, context_limit=20),
                        TurnRecord("s", "two", started_at="05")])
    row = store.turns_for(["s"])[0]
    assert (row["started_at"], row["completed_at"], row["prompt"], row["prompt_truncated"]) == ("01", "04", "first", 1)
    assert (row["reply"], row["reply_truncated"], row["kind"], row["context_limit"]) == ("new", 1, "model_step", 20)
    assert store.last_turn_id("s") == "two"
    assert store.last_turn_id("missing") is None
    store.close()


def test_item_merge(tmp_path):
    from t3_telemetry.store import ItemRecord

    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_items([ItemRecord("s", "i", "t", 7, "run", text="old", status="running", started_at="01",
                                   fields={"a": "b"}, truncated_fields=["a"])])
    store.upsert_items([ItemRecord("s", "i", "other", 0, "tool", text="new", truncated=True,
                                   status="failed", completed_at="02", tool_name="Bash")])
    store.upsert_items([ItemRecord("s", "i", "other", 0, "tool", status="completed", completed_at="03")])
    row = store.items_for(["s"])[0]
    assert (row["turn_id"], row["seq"], row["kind"], row["started_at"], row["tool_name"]) == ("t", 7, "run", "01", "Bash")
    assert (row["text"], row["truncated"], row["status"], row["completed_at"]) == ("new", 1, "failed", "03")
    assert json.loads(row["fields_json"]) == {"a": "b"}
    assert json.loads(row["truncated_fields_json"]) == ["a"]
    store.close()


def test_bounded_and_empty_steps(tmp_path):
    from t3_telemetry.store import bounded

    store = TelemetryStore(tmp_path / "store.db")
    assert store.steps_for([]) == []
    assert bounded("x" * 2001, 2000) == ("x" * 2000, True)
    assert bounded("  ", 2000) == (None, False)
    store.close()


def test_session_rows_group_app_threads_and_native_children(tmp_path):
    from t3_telemetry.store import session_rows

    store = TelemetryStore(tmp_path / "group.db")
    store.upsert_sessions([
        SessionRecord("claude:root", "claude", "root", model="root-model", last_ts="2026-01-01"),
        SessionRecord("codex:child", "codex", "child", last_ts="2026-01-03"),
        SessionRecord("codex:native", "codex", "native", parent_session_key="codex:child", last_ts="2026-01-04"),
        SessionRecord("unbound", "claude", "unbound", origin_hint="t3", last_ts="2026-01-02"),
    ])
    store.replace_t3_graph([
        {"thread_id": "root", "title": "Chat"},
        {"thread_id": "child", "parent_thread_id": "root"},
    ], [{"session_key": "claude:root", "thread_id": "root"},
        {"session_key": "codex:child", "thread_id": "child"}])
    store.upsert_steps([StepRecord("claude:root", "a", "2026-01-01", input_tokens=10),
                        StepRecord("codex:child", "b", "2026-01-03", output_tokens=20)])
    rows = session_rows(store)
    assert len(rows) == 2
    assert (rows[0]["session_key"], rows[0]["provider"], rows[0]["subagents"], rows[0]["tokens"], rows[0]["last_active"], rows[0]["model"]) == ("claude:root", "Claude, Codex", 2, 30, "2026-01-04", "root-model")
    assert rows[1]["origin"] == "T3"
    assert session_rows(store, limit=1) == rows[:1]
    store.close()


def test_quota_readings_deduplicate_and_throttle_unchanged_values(tmp_path):
    from dataclasses import replace

    from t3_telemetry.quota_log import QuotaReading

    store = TelemetryStore(tmp_path / "store.db")
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    reading = QuotaReading("codex", "all", "5h", 0.123456789012, now + timedelta(hours=5), now, "live")
    minute_later = replace(reading, used=reading.used + 1e-13, observed_at=now + timedelta(seconds=60))
    later = replace(reading, observed_at=now + timedelta(seconds=301))
    backfill = replace(reading, observed_at=now - timedelta(seconds=30), source="codex_rollout")
    changed = replace(minute_later, used=0.2)
    other = replace(reading, instance_id="a", win="weekly", source="t3_log")
    assert store.insert_quota_readings([later, minute_later, reading]) == 2
    assert store.insert_quota_readings([reading], min_gap_seconds=0) == 0
    assert store.insert_quota_readings([backfill, changed, other]) == 3
    assert store.insert_quota_readings([
        replace(later, used=0.4, observed_at=later.observed_at + timedelta(seconds=10)),
    ]) == 1
    rows = store.quota_readings()
    assert [r["instance_id"] for r in rows] == ["a", "codex", "codex", "codex", "codex", "codex"]
    assert [r["used"] for r in rows[1:]] == [reading.used, reading.used, changed.used, later.used, 0.4]
    assert [r["observed_at"] for r in store.quota_readings(utc_iso(later.observed_at))] == [
        utc_iso(later.observed_at), utc_iso(later.observed_at + timedelta(seconds=10)),
    ]
    store.close()


def test_quota_files_and_session_files_are_independent(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    first, last = tmp_path / "a.log", tmp_path / "z.log"
    store.set_file(last, "codex", 10, 20, 10, "codex:1")
    store.set_file(first, "codex", 10, 20, 10, "codex:1")
    store.set_file(tmp_path / "unbound.log", "codex", 1, 2, 1, None)
    assert store.session_files() == {"codex:1": str(first)}
    assert store.get_quota_file(first) is None
    store.set_quota_file(first, 10, 20, 8)
    store.set_quota_file(first, 12, 30, 10)
    assert store.get_quota_file(first) == (12, 30, 10)
    assert store.get_file(first) == (10, 20, 10)
    store.close()


def test_v6_migration_backfills_suffixes_and_preserves_history(tmp_path):
    path = tmp_path / "v6.sqlite"
    source = tmp_path / "old.db"
    store = TelemetryStore(path)
    key = "antigravity:1"
    store.upsert_sessions([SessionRecord(key, "antigravity", "1")])
    store.upsert_steps([
        StepRecord(key, "suffix", "2026-11-01", model="gemini-3.8-flash-high", turn_id="step:1"),
        StepRecord(key, "plain", "2026-11-02", model="gemini-4-hydrogen", input_tokens=8),
    ])
    store.set_file(source, "antigravity", 6, 12, 0, key)
    with store.conn:
        store.conn.execute("DROP TRIGGER sync_changes_sessions_au")
        store.conn.execute("DROP TRIGGER sync_changes_steps_au")
        store.conn.execute("ALTER TABLE sessions DROP COLUMN reasoning_level")
        store.conn.execute("ALTER TABLE steps DROP COLUMN reasoning_level")
        store.conn.execute("ALTER TABLE steps DROP COLUMN user_turn_id")
        store.conn.execute("UPDATE meta SET value='6' WHERE key='schema_version'")
    store.close()

    store = TelemetryStore(path)
    assert store.get_meta("schema_version") == "11"
    assert store.get_file(source) is None
    session, = store.sessions()
    assert (session.session_key, session.reasoning_level) == (key, None)
    rows = store.all_steps()
    assert [(row["event_id"], row["model"], row["reasoning_level"], row["user_turn_id"]) for row in rows] == [
        ("suffix", "gemini-3.8-flash-high", "high", None),
        ("plain", "gemini-4-hydrogen", None, None),
    ]
    assert rows[0]["turn_id"] == "step:1"
    assert rows[1]["input_tokens"] == 8
    store.close()


def test_reasoning_fields_merge_and_backfill(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    key = "codex:1"
    store.upsert_sessions([SessionRecord(key, "codex", "1", reasoning_level="low")])
    store.upsert_sessions([SessionRecord(key, "codex", "1")])
    assert store.sessions()[0].reasoning_level == "low"
    store.upsert_sessions([SessionRecord(key, "codex", "1", reasoning_level="high")])
    assert store.sessions()[0].reasoning_level == "high"

    store.upsert_steps([StepRecord(key, "labeled", "2026-11-01", reasoning_level="low", user_turn_id="turn:1")])
    store.upsert_steps([StepRecord(key, "labeled", "2026-11-01")])
    row, = store.all_steps()
    assert (row["reasoning_level"], row["user_turn_id"]) == ("low", "turn:1")
    store.upsert_steps([
        StepRecord(key, "labeled", "2026-11-01", reasoning_level="high", user_turn_id="turn:2"),
        StepRecord(key, "bound", "2026-11-02"),
        StepRecord("codex:unbound", "unbound", "2026-11-03"),
    ])
    store.replace_t3_graph([], [{"session_key": key, "thread_id": "thread"}])

    assert [tuple(row) for row in store.null_reasoning_steps()] == [(key, "bound", "2026-11-02", "thread")]
    assert store.backfill_step_reasoning([("medium", key, "bound"), ("medium", key, "labeled")]) == 1
    assert store.null_reasoning_steps() == []
    assert [(row["reasoning_level"], row["user_turn_id"]) for row in store.all_steps()] == [
        ("high", "turn:2"), ("medium", None),
    ]
    store.close()


def test_v7_to_v8_migration_twice_preserves_usage_and_quota(tmp_path):
    from t3_telemetry.quota_log import QuotaReading

    path = tmp_path / "v7.sqlite"
    source = tmp_path / "rollout.jsonl"
    quota_file = tmp_path / "events.log"
    store = TelemetryStore(path)
    store.upsert_sessions([SessionRecord("codex:old", "codex", "old", model="gpt-5.4")])
    store.upsert_steps([
        StepRecord("codex:old", "r1", "2026-11-01T00:00:00Z", model="gpt-5.4", input_tokens=42, output_tokens=7),
    ])
    store.set_file(source, "codex", 100, 200, 100, "codex:old")
    store.set_quota_file(quota_file, 50, 60, 50)
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    store.insert_quota_readings([QuotaReading("codex", "all", "5h", 0.25, now + timedelta(hours=5), now, "live")])
    with store.conn:
        store.conn.execute("DROP TRIGGER sync_changes_sessions_au")
        store.conn.execute("DROP TRIGGER sync_changes_steps_au")
        store.conn.execute("ALTER TABLE sessions DROP COLUMN speed")
        store.conn.execute("ALTER TABLE steps DROP COLUMN speed")
        store.conn.execute("ALTER TABLE steps DROP COLUMN cache_write_1h")
        store.conn.execute("UPDATE meta SET value='7' WHERE key='schema_version'")
    store.close()

    # First migration open: adds columns, invalidates file cursors, preserves usage and quota.
    store = TelemetryStore(path)
    assert store.get_meta("schema_version") == "11"
    assert store.get_file(source) is None
    assert store.get_quota_file(quota_file) == (50, 60, 50)
    assert len(store.quota_readings()) == 1
    row, = store.all_steps()
    assert (row["event_id"], row["input_tokens"], row["output_tokens"], row["speed"], row["cache_write_1h"]) == (
        "r1", 42, 7, None, 0,
    )
    store.set_file(source, "codex", 100, 200, 100, "codex:old")
    store.close()

    # Second open: already v8, idempotent and keeps new file cursor intact.
    store = TelemetryStore(path)
    assert store.get_meta("schema_version") == "11"
    assert store.get_file(source) == (100, 200, 100)
    assert len(store.all_steps()) == 1
    store.close()


def test_speed_and_cache_write_1h_merge_and_backfill_precedence(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    store.upsert_sessions([SessionRecord("codex:s", "codex", "s"), SessionRecord("claude:c", "claude", "c")])
    store.upsert_steps([
        StepRecord("codex:s", "native-std", "2026-11-01T00:00:00Z", speed="standard"),
        StepRecord("codex:s", "unlabeled", "2026-11-01T00:01:00Z"),
        StepRecord("claude:c", "m1", "2026-11-01T00:02:00Z", cache_creation_tokens=500, speed="fast", cache_write_1h=300),
    ])
    store.replace_t3_graph([], [{"session_key": "codex:s", "thread_id": "t1", "provider_thread_id": "pt1"}])

    # Backfill only touches NULL speed rows; explicit native standard is never overwritten.
    assert [row["event_id"] for row in store.null_speed_steps()] == ["unlabeled"]
    assert store.backfill_step_speed([("fast", "codex:s", "unlabeled"), ("fast", "codex:s", "native-std")]) == 1

    # Re-reading native standard overrides previously backfilled fast; omitting speed/1h preserves them.
    store.upsert_steps([
        StepRecord("codex:s", "unlabeled", "2026-11-01T00:01:00Z", speed="standard"),
        StepRecord("claude:c", "m1", "2026-11-01T00:02:00Z", cache_creation_tokens=500, speed=None, cache_write_1h=0),
    ])
    by_id = {row["event_id"]: row for row in store.all_steps()}
    assert by_id["native-std"]["speed"] == "standard"
    assert by_id["unlabeled"]["speed"] == "standard"
    assert (by_id["m1"]["speed"], by_id["m1"]["cache_write_1h"]) == ("fast", 300)
    store.close()


def test_monotonic_item_and_turn_lifecycle_never_reopens_terminal(tmp_path):
    from t3_telemetry.store import ItemRecord, TurnRecord

    store = TelemetryStore(tmp_path / "mono.db")
    store.upsert_turns([
        TurnRecord("s", "t1", started_at="01", status="running"),
        TurnRecord("s", "t2", started_at="02", completed_at="02"),
    ])
    store.upsert_turns([
        TurnRecord("s", "t1", completed_at="05", status="completed"),
        TurnRecord("s", "t2", started_at="02", status="failed"),
    ])
    # Replaying older running or timestamp-only TurnRecord never reopens terminal turns.
    store.upsert_turns([
        TurnRecord("s", "t1", started_at="01", status="running"),
        TurnRecord("s", "t1", started_at="01", status=None),
        TurnRecord("s", "t2", started_at="02", status="completed"),
    ])
    turns = {r["turn_id"]: r for r in store.turns_for(["s"])}
    assert turns["t1"]["status"] == "completed"
    assert turns["t2"]["status"] == "failed"

    # Item finish-first then start converges and never reopens completed/failed items.
    store.upsert_items([ItemRecord("s", "i1", "t1", 1, "tool", status="completed", completed_at="04")])
    store.upsert_items([ItemRecord("s", "i1", "t1", 1, "run", text="pytest", status="running", started_at="03", tool_name="Bash")])
    # Terminal details (text, kind, fields, tool_name) are preserved when a differing start replays.
    store.upsert_items([ItemRecord("s", "i2", "t1", 2, "run", text="final cmd", status="completed",
                                   completed_at="06", tool_name="RealTool", fields={"command": "final cmd"})])
    store.upsert_items([ItemRecord("s", "i2", "t1", 2, "tool", text="initial cmd", status="running",
                                   started_at="05", tool_name="OldTool", fields={"command": "initial cmd"})])
    rows = {r["item_id"]: r for r in store.items_for(["s"])}
    assert (rows["i1"]["kind"], rows["i1"]["text"], rows["i1"]["tool_name"], rows["i1"]["status"],
            rows["i1"]["started_at"], rows["i1"]["completed_at"]) == (
        "run", "pytest", "Bash", "completed", "03", "04",
    )
    assert (rows["i2"]["kind"], rows["i2"]["text"], rows["i2"]["tool_name"], rows["i2"]["status"],
            rows["i2"]["started_at"], rows["i2"]["completed_at"], json.loads(rows["i2"]["fields_json"])) == (
        "run", "final cmd", "RealTool", "completed", "05", "06", {"command": "final cmd"},
    )
    store.close()


def test_interim_v8_store_adds_turns_status_column_and_invalidates_files(tmp_path):
    path = tmp_path / "interim_v8.sqlite"
    source = tmp_path / "rollout.jsonl"
    store = TelemetryStore(path)
    store.set_file(source, "codex", 10, 20, 10, "codex:1")
    with store.conn:
        store.conn.execute("DROP TRIGGER sync_changes_turns_au")
        store.conn.execute("ALTER TABLE turns DROP COLUMN status")
        store.conn.execute("UPDATE meta SET value='8' WHERE key='schema_version'")
    store.close()

    store = TelemetryStore(path)
    assert "status" in {row[1] for row in store.conn.execute("PRAGMA table_info(turns)")}
    assert store.get_file(source) is None
    store.set_file(source, "codex", 10, 20, 10, "codex:1")
    store.close()

    store = TelemetryStore(path)
    assert store.get_file(source) == (10, 20, 10)
    store.close()


def test_live_batched_queries_exclude_payloads_and_keep_running_items(tmp_path):
    from t3_telemetry.store import ItemRecord, TurnRecord

    store = TelemetryStore(tmp_path / "live.db")
    store.upsert_sessions([SessionRecord("claude:s1", "claude", "s1")])
    store.upsert_turns([
        TurnRecord("claude:s1", "t1", started_at="2026-01-01T00:00:01Z", prompt="secret prompt", reply="secret reply", status="completed"),
        TurnRecord("claude:s1", "t2", started_at="2026-01-01T00:00:02Z", prompt="next prompt", status="running"),
    ])
    store.upsert_steps([
        StepRecord("claude:s1", "e1", "2026-01-01T00:00:01Z", model="claude-opus-4-6", output_tokens=10, turn_id="t1"),
        StepRecord("claude:s1", "e2", "2026-01-01T00:00:02Z", model="claude-opus-4-6", output_tokens=20, turn_id="t2"),
    ])
    items = [
        ItemRecord("claude:s1", f"done-{i}", "t2", i, "run", text=f"cmd {i}", status="completed",
                   started_at=f"2026-01-01T00:00:{10 + i:02d}Z", completed_at=f"2026-01-01T00:00:{11 + i:02d}Z",
                   tool_name="Bash", fields={"command": f"echo {i}"})
        for i in range(5)
    ]
    items.append(ItemRecord(
        "claude:s1", "live-1", "t2", 0, "run", text="secret command", status="running",
        started_at="2026-01-01T00:00:03Z", tool_name="Bash", fields={"command": "secret"},
    ))
    store.upsert_items(items)

    assert store.live_turns_for([]) == {}
    assert store.live_steps_for([]) == {}
    assert store.live_items_for([]) == {}

    turns = store.live_turns_for(["claude:s1"], limit_per_session=2)["claude:s1"]
    assert [t["turn_id"] for t in turns] == ["t1", "t2"]
    assert "prompt" not in turns[0].keys()
    assert "reply" not in turns[0].keys()

    steps = store.live_steps_for(["claude:s1"], limit_per_session=2)["claude:s1"]
    assert [s["event_id"] for s in steps] == ["e1", "e2"]

    live_items = store.live_items_for(["claude:s1"], limit_per_session=2)["claude:s1"]
    assert "live-1" in {i["item_id"] for i in live_items}
    assert "text" not in live_items[0].keys()
    assert "fields_json" not in live_items[0].keys()
    store.close()


def test_live_queries_use_indexes_bound_running_items_and_avoid_temp_btrees(tmp_path):
    from t3_telemetry.store import ItemRecord, TurnRecord

    store = TelemetryStore(tmp_path / "indexed.db")
    store.upsert_sessions([
        SessionRecord("claude:s1", "claude", "s1"),
        SessionRecord("claude:s2", "claude", "s2"),
    ])
    store.upsert_turns([
        TurnRecord("claude:s1", f"t{i:03d}", started_at=f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z", status="completed")
        for i in range(150)
    ])
    store.upsert_steps([
        StepRecord("claude:s1", f"e{i:03d}", f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
                   model="claude-opus-4-6", output_tokens=10, turn_id=f"t{i:03d}")
        for i in range(150)
    ])
    store.upsert_items([
        ItemRecord("claude:s1", f"run-{i:03d}", "t149", i, "run", status="running",
                   started_at=f"2026-01-01T01:{i // 60:02d}:{i % 60:02d}Z", tool_name="Bash")
        for i in range(50)
    ] + [
        ItemRecord("claude:s1", f"other-{i}", "t148", i, "run", status="running",
                   started_at=f"2026-01-01T02:00:{i:02d}Z", tool_name="Bash")
        for i in range(10)
    ] + [
        ItemRecord("claude:s1", f"done-{i}", "t149", 50 + i, "run", status="completed")
        for i in range(10)
    ])

    executed: list[str] = []
    store.conn.set_trace_callback(executed.append)
    turns = store.live_turns_for(["claude:s1", "claude:s2"], limit_per_session=4)
    steps = store.live_steps_for(["claude:s1", "claude:s2"], limit_per_session=8)
    items = store.live_items_for(
        ["claude:s1", "claude:s2"],
        turn_ids_by_session={"claude:s1": "t149"},
        limit_per_session=5,
    )
    store.conn.set_trace_callback(None)

    # Exactly 1 batched statement per live_* method.
    assert len(executed) == 3
    assert [t["turn_id"] for t in turns["claude:s1"]] == ["t146", "t147", "t148", "t149"]
    assert [s["event_id"] for s in steps["claude:s1"]] == [f"e{i:03d}" for i in range(142, 150)]
    # Running items are strictly bounded (never all 50).
    assert len(items["claude:s1"]) <= 10
    assert "run-049" in {i["item_id"] for i in items["claude:s1"]}
    assert {i["turn_id"] for i in items["claude:s1"]} == {"t149"}

    # Verify every executed live query uses indexed lookups with no temp B-tree sorts or full table scans.
    for sql in executed:
        plan_lines = [row[3] for row in store.conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()]
        plan_text = "\n".join(plan_lines)
        assert "TEMP B-TREE" not in plan_text, plan_text
        assert "SCAN turns" not in plan_text, plan_text
        assert "SCAN steps" not in plan_text, plan_text
        assert "SCAN turn_items" not in plan_text, plan_text
        assert "USING INDEX" in plan_text, plan_text
    store.close()


def test_v8_to_v9_migration_adds_host_columns_and_preserves_files(tmp_path):
    import sqlite3

    path = tmp_path / "v8.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '8');
        CREATE TABLE files (path TEXT PRIMARY KEY, provider TEXT NOT NULL, size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL, offset INTEGER NOT NULL, session_key TEXT);
        INSERT INTO files VALUES ('/logs/a.jsonl', 'claude', 100, 200, 100, 'claude:a');
        CREATE TABLE sessions (
            session_key TEXT PRIMARY KEY, provider TEXT NOT NULL, native_id TEXT NOT NULL,
            parent_session_key TEXT, title TEXT, cwd TEXT, model TEXT,
            origin_hint TEXT NOT NULL DEFAULT 'unknown', first_ts TEXT, last_ts TEXT,
            reasoning_level TEXT, speed TEXT
        );
        INSERT INTO sessions (session_key, provider, native_id, title) VALUES ('claude:a', 'claude', 'a', 'Alpha');
        CREATE TABLE turns (
            session_key TEXT NOT NULL, turn_id TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'provider_turn',
            started_at TEXT, completed_at TEXT, prompt TEXT, prompt_truncated INTEGER NOT NULL DEFAULT 0,
            reply TEXT, reply_truncated INTEGER NOT NULL DEFAULT 0, context_limit INTEGER,
            status TEXT, PRIMARY KEY (session_key, turn_id)
        );
        CREATE TABLE t3_threads (
            thread_id TEXT PRIMARY KEY, title TEXT, parent_thread_id TEXT, root_thread_id TEXT,
            driver TEXT, provider_instance_id TEXT, created_at TEXT, updated_at TEXT
        );
        INSERT INTO t3_threads (thread_id, title) VALUES ('t-old', 'Old Thread');
    """)
    conn.commit()
    conn.close()

    store = TelemetryStore(path)
    session_cols = {row[1] for row in store.conn.execute("PRAGMA table_info(sessions)")}
    thread_cols = {row[1] for row in store.conn.execute("PRAGMA table_info(t3_threads)")}
    assert "host" in session_cols
    assert "host" in thread_cols
    assert store.get_meta("schema_version") == "11"
    # Migration < 9 must NOT delete files checkpoints.
    assert [tuple(r) for r in store.conn.execute("SELECT path, offset FROM files").fetchall()] == [("/logs/a.jsonl", 100)]
    assert store.conn.execute("SELECT host FROM sessions WHERE session_key='claude:a'").fetchone()[0] is None
    assert store.conn.execute("SELECT host FROM t3_threads WHERE thread_id='t-old'").fetchone()[0] is None
    store.close()


def test_session_and_thread_host_coalesce_and_session_rows(tmp_path):
    from t3_telemetry.store import session_rows

    store = TelemetryStore(tmp_path / "host.db")
    store.upsert_sessions([
        SessionRecord("claude:m1", "claude", "m1", title="MacBook", host="macbook", last_ts="2026-11-10T10:00:00Z"),
        SessionRecord("claude:h1", "claude", "h1", title="Mini", host="mac-mini", last_ts="2026-11-10T11:00:00Z"),
    ])
    # Upserting with host=None must preserve existing host via COALESCE.
    store.upsert_sessions([
        SessionRecord("claude:m1", "claude", "m1", title="MacBook Updated", host=None),
    ])
    by_key = store.sessions_by_key()
    assert by_key["claude:m1"].host == "macbook"
    assert by_key["claude:m1"].title == "MacBook Updated"
    assert by_key["claude:h1"].host == "mac-mini"

    # Multi-host t3_threads must not clobber each other and must preserve host on None update.
    store.replace_t3_graph(
        [{"thread_id": "t-mb", "title": "MB Thread", "host": "macbook"}],
        [{"session_key": "claude:m1", "thread_id": "t-mb"}],
    )
    store.replace_t3_graph(
        [{"thread_id": "t-mini", "title": "Mini Thread", "host": "mac-mini"}],
        [{"session_key": "claude:h1", "thread_id": "t-mini"}],
    )
    store.replace_t3_graph([{"thread_id": "t-mb", "title": "MB Renamed", "host": None}], [])
    threads = store.t3_threads()
    assert threads["t-mb"]["host"] == "macbook"
    assert threads["t-mb"]["title"] == "MB Renamed"
    assert threads["t-mini"]["host"] == "mac-mini"

    rows = {r["session_key"]: r for r in session_rows(store)}
    assert rows["claude:m1"]["host"] == "macbook"
    assert rows["claude:h1"]["host"] == "mac-mini"
    store.close()


def test_paths_host_and_push_helpers(monkeypatch):
    from t3_telemetry import paths

    monkeypatch.delenv("T3_TELEMETRY_HOST", raising=False)
    monkeypatch.delenv("T3_TELEMETRY_PUSH_TARGET", raising=False)
    monkeypatch.delenv("T3_TELEMETRY_REMOTE_CMD", raising=False)
    monkeypatch.setattr(paths.socket, "gethostname", lambda: "my-macbook.local")

    assert paths.local_host() == "my-macbook"
    monkeypatch.setenv("T3_TELEMETRY_HOST", "env-host")
    assert paths.local_host() == "env-host"
    assert paths.local_host("flag-host") == "flag-host"

    assert paths.push_target() is None
    monkeypatch.setenv("T3_TELEMETRY_PUSH_TARGET", "mac-mini")
    assert paths.push_target() == "mac-mini"
    assert paths.push_target("other-hub") == "other-hub"

    assert paths.remote_ingest_cmd() == "t3-top --ingest"
    monkeypatch.setenv("T3_TELEMETRY_REMOTE_CMD", "/opt/t3-top --ingest")
    assert paths.remote_ingest_cmd() == "/opt/t3-top --ingest"
    assert paths.remote_ingest_cmd("/custom/t3-top --ingest") == "/custom/t3-top --ingest"


def test_v9_to_v10_migration_adds_thread_lifecycle_columns_and_rebuilds_triggers(tmp_path):
    import sqlite3

    path = tmp_path / "v9.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '9');
        CREATE TABLE t3_threads (
            thread_id TEXT PRIMARY KEY, title TEXT, parent_thread_id TEXT, root_thread_id TEXT,
            driver TEXT, provider_instance_id TEXT, created_at TEXT, updated_at TEXT, host TEXT
        );
        INSERT INTO t3_threads (thread_id, title, host) VALUES ('t-old', 'Old Thread', 'macbook');
        CREATE TABLE sync_changes (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name TEXT NOT NULL,
            record_key TEXT NOT NULL,
            sub_key TEXT NOT NULL DEFAULT '',
            UNIQUE(table_name, record_key, sub_key)
        );
        CREATE TRIGGER sync_changes_t3_threads_au
        AFTER UPDATE ON t3_threads
        WHEN OLD.title IS NOT NEW.title
        BEGIN
          INSERT INTO sync_changes (table_name, record_key, sub_key)
          VALUES ('t3_threads', NEW.thread_id, '');
        END;
    """)
    conn.commit()
    conn.close()

    store = TelemetryStore(path)
    thread_cols = {row[1] for row in store.conn.execute("PRAGMA table_info(t3_threads)")}
    for col in ("archived_at", "deleted_at", "settled_at", "settled_override", "unsettled_at", "snoozed_until"):
        assert col in thread_cols
    assert store.get_meta("schema_version") == "11"

    # Clear any prior sync_changes and verify updating settled_at triggers sync_changes.
    with store.conn:
        store.conn.execute("DELETE FROM sync_changes")
    store.replace_t3_graph(
        [{"thread_id": "t-old", "title": "Old Thread", "settled_at": "2026-11-30T00:00:00Z"}],
        [],
    )
    changes = store.conn.execute(
        "SELECT table_name, record_key FROM sync_changes WHERE table_name='t3_threads'"
    ).fetchall()
    assert [tuple(r) for r in changes] == [("t3_threads", "t-old")]
    store.close()


def test_quota_dedupe_compares_within_one_host(tmp_path):
    from datetime import datetime, timedelta, timezone
    from t3_telemetry.quota_log import QuotaReading

    store = TelemetryStore(tmp_path / "t.sqlite")
    now = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    reset = now + timedelta(hours=3)
    store.insert_quota_readings([QuotaReading("codex", "all", "5h", 0.4, reset, now, "live")])
    assert store.insert_quota_readings([
        QuotaReading("codex", "all", "5h", 0.4, reset, now + timedelta(minutes=1), "live", host="macbook"),
    ]) == 1
    assert store.insert_quota_readings([
        QuotaReading("codex", "all", "5h", 0.4, reset, now + timedelta(minutes=2), "live", host="macbook"),
    ]) == 0
    hosts = [r["host"] for r in store.quota_readings()]
    assert hosts == [None, "macbook"]
    store.close()


def test_v10_to_v11_migration_adds_quota_host_and_keeps_readings(tmp_path):
    from t3_telemetry.quota_log import QuotaReading

    path = tmp_path / "v10.sqlite"
    store = TelemetryStore(path)
    now = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
    store.insert_quota_readings([QuotaReading("codex", "all", "5h", 0.25, now + timedelta(hours=5), now, "live")])
    with store.conn:
        store.conn.execute("ALTER TABLE quota_readings DROP COLUMN host")
        store.conn.execute("UPDATE meta SET value='10' WHERE key='schema_version'")
    store.close()

    store = TelemetryStore(path)
    assert store.get_meta("schema_version") == "11"
    row, = store.quota_readings()
    assert (row["used"], row["host"]) == (0.25, None)
    store.close()


def test_streaming_iterators_and_live_session_summaries(tmp_path):
    from t3_telemetry.quota_log import QuotaReading
    from t3_telemetry.store import TurnRecord

    store = TelemetryStore(tmp_path / "stream.sqlite")
    store.upsert_sessions([SessionRecord("claude:s1", "claude", "s1", model="claude-sonnet-5-5")])
    store.upsert_turns([
        TurnRecord("claude:s1", "t1", kind="provider_turn", started_at="2026-11-01T10:00:00Z", status="completed"),
        TurnRecord("claude:s1", "t2", kind="model_step", started_at="2026-11-01T10:05:00Z",
                   completed_at="2026-11-01T10:06:00Z", status="failed"),
    ])
    store.upsert_steps([
        StepRecord("claude:s1", "e1", "2026-11-01T10:00:01Z", model="claude-sonnet-5-5",
                   input_tokens=10, output_tokens=5, reasoning_level="high"),
        StepRecord("claude:s1", "e2", "2026-11-01T10:05:30Z", model="claude-sonnet-5-5",
                   input_tokens=20, output_tokens=8, reasoning_level="medium"),
    ])
    now = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)
    store.insert_quota_readings([QuotaReading("claudeAgent", "all", "5h", 0.4, now + timedelta(hours=5), now, "live")])

    assert store.earliest_step_ts() == "2026-11-01T10:00:01Z"
    usage_rows = list(store.iter_usage_steps())
    assert len(usage_rows) == 2
    assert usage_rows[0][0] == "2026-11-01T10:00:01Z"
    assert usage_rows[0][5] == 10

    reasoning_rows = list(store.iter_reasoning_steps(provider="claude"))
    assert len(reasoning_rows) == 2
    assert reasoning_rows[0][10] == "high"

    quota_rows = list(store.iter_quota_readings())
    assert len(quota_rows) == 1
    assert quota_rows[0][4] == 0.4

    summaries = store.live_session_summaries()
    assert summaries["claude:s1"] == (
        "failed",
        "2026-11-01T10:05:00Z",
        "2026-11-01T10:06:00Z",
        "2026-11-01T10:05:30Z",
        "2026-11-01T10:06:00Z",
    )
    store.close()
